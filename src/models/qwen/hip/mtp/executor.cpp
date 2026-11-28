#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/memory_layout.hpp"
#include "src/models/qwen/hip/moe_ffn.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/hip/mtp/detail/allocation.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/moe.hpp"
#include "src/models/qwen/mtp_draft_vocab.hpp"

namespace gufo::hip {
namespace {

template<typename T>
void AllocateBuffer(T*& pointer, std::size_t elements) {
  pointer = static_cast<T*>(detail::AllocateDevice(elements * sizeof(T)));
}

}  // namespace

QwenMtpGpuExecutor::QwenMtpGpuExecutor(
    std::shared_ptr<const QwenMtpGpuModel> model, std::uint32_t max_context)
    : model_(std::move(model)),
      max_context_(max_context),
      h_last_hidden_(model_->GetConfig().hidden_size),
      h_logits_(model_->GetConfig().vocab_size) {
  try {
    Allocate();
    Reset();
  } catch (...) {
    Free();
    throw;
  }
}

QwenMtpGpuExecutor::~QwenMtpGpuExecutor() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
  }
  Free();
}

std::unique_ptr<QwenMtpGpuExecutor> QwenMtpGpuExecutor::Create(
    std::shared_ptr<const QwenMtpGpuModel> model, std::uint32_t max_context,
    std::string* error_msg) {
  if (model == nullptr || max_context == 0 ||
      max_context > model->GetConfig().context_length) {
    if (error_msg != nullptr) {
      *error_msg = "MTP GPU executor context is invalid";
    }
    return nullptr;
  }
  try {
    return std::unique_ptr<QwenMtpGpuExecutor>(
        new QwenMtpGpuExecutor(std::move(model), max_context));
  } catch (const std::exception& exception) {
    if (error_msg != nullptr) {
      *error_msg = exception.what();
    }
    return nullptr;
  }
}

void QwenMtpGpuExecutor::Allocate() {
  const auto& config = model_->GetConfig();
  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t intermediate = config.intermediate_size;
  const std::size_t total_kv =
      static_cast<std::size_t>(config.num_key_value_heads) * max_context_ *
      config.head_dim;

  const auto stream_error = hipStreamCreate(&stream_);
  if (stream_error != hipSuccess) {
    throw std::runtime_error(std::string("MTP stream creation failed: ") +
                             hipGetErrorString(stream_error));
  }
  AllocateBuffer(d_target_hidden_, hidden);
  AllocateBuffer(d_embedding_, hidden);
  AllocateBuffer(d_fusion_, 2 * hidden);
  AllocateBuffer(d_hidden_, hidden);
  AllocateBuffer(d_normed_, hidden);
  AllocateBuffer(d_qg_, 2 * attention);
  AllocateBuffer(d_q_, attention);
  AllocateBuffer(d_k_, kv);
  AllocateBuffer(d_v_, kv);
  AllocateBuffer(d_gate_, attention);
  AllocateBuffer(d_context_, attention);
  AllocateBuffer(d_attn_out_, hidden);
  AllocateBuffer(d_ffn_act_, std::max<std::size_t>(intermediate, 1));
  if (config.IsMoe()) {
    const std::size_t experts = config.num_experts;
    const std::size_t used = config.num_experts_used;
    const std::size_t ff = config.expert_ff;
    const std::size_t shared_ff = config.shared_expert_ff;
    const std::size_t total = experts + 1 + used + used + 1 + (used * ff) +
                              (used * hidden) + (3 * shared_ff) + hidden + 8;
    AllocateBuffer(d_moe_buffer_, total);
    float* cursor = d_moe_buffer_;
    const auto take = [&cursor](std::size_t count) {
      float* start = cursor;
      cursor += count;
      return start;
    };
    moe_.router_logits = take(experts);
    moe_.shared_logit = take(1);
    moe_.ids = reinterpret_cast<std::int32_t*>(take(used));
    moe_.weights = take(used);
    moe_.shared_weight = take(1);
    moe_.act = take(used * ff);
    moe_.down_out = take(used * hidden);
    moe_.shared_gate = take(shared_ff);
    moe_.shared_up = take(shared_ff);
    moe_.shared_act = take(shared_ff);
    moe_.shared_out = take(hidden);
    moe_.router_sync = reinterpret_cast<std::uint32_t*>(take(8));
    HIP_CHECK(hipMemset(moe_.router_sync, 0, 8 * sizeof(std::uint32_t)));
  }
  AllocateBuffer(d_ffn_out_, hidden);
  AllocateBuffer(d_feedback_hidden_, hidden);
  AllocateBuffer(d_logits_, config.vocab_size);
  if (!KeepsHalfKvOnly(config))
    AllocateBuffer(d_kv_cache_, 2 * total_kv);
  d_kv_cache_f16_ =
      detail::AllocateDevice(2 * total_kv * sizeof(std::uint16_t));
  split_k_scratch_elements_ = detail::DecodeAttentionScratchElements(
      config.num_attention_heads, config.head_dim);
  AllocateBuffer(d_split_k_scratch_, split_k_scratch_elements_);
  AllocateBuffer(d_out_token_, 1);
  const auto pinned_error =
      hipHostMalloc(&h_topk_pinned_, kMaxSharedScoreRows * kMaxMtpRowTopK *
                                         sizeof(MtpTopKCandidate));
  if (pinned_error != hipSuccess) {
    throw std::runtime_error(std::string("MTP top-k host buffer failed: ") +
                             hipGetErrorString(pinned_error));
  }
}

void QwenMtpGpuExecutor::Free() noexcept {
  const auto free_buffer = [](auto*& pointer) {
    detail::FreeDevice(pointer);
    pointer = nullptr;
  };
  free_buffer(d_target_hidden_);
  free_buffer(d_embedding_);
  free_buffer(d_fusion_);
  free_buffer(d_hidden_);
  free_buffer(d_normed_);
  free_buffer(d_qg_);
  free_buffer(d_q_);
  free_buffer(d_k_);
  free_buffer(d_v_);
  free_buffer(d_gate_);
  free_buffer(d_context_);
  free_buffer(d_attn_out_);
  free_buffer(d_ffn_act_);
  free_buffer(d_moe_buffer_);
  free_buffer(d_ffn_out_);
  free_buffer(d_feedback_hidden_);
  free_buffer(d_logits_);
  free_buffer(d_kv_cache_);
  free_buffer(d_kv_cache_f16_);
  free_buffer(d_split_k_scratch_);
  free_buffer(d_out_token_);
  free_buffer(d_shared_hidden_);
  free_buffer(d_shared_logits_);
  free_buffer(d_shared_tokens_);
  free_buffer(d_prime_tokens_);
  free_buffer(d_prime_buffer_);
  free_buffer(d_prime_bf16_);
  if (h_topk_pinned_ != nullptr) {
    (void)hipHostFree(h_topk_pinned_);
    h_topk_pinned_ = nullptr;
  }
  split_k_scratch_elements_ = 0;
  if (stream_ != nullptr) {
    (void)hipStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

void QwenMtpGpuExecutor::Reset() noexcept {
  // Attention only reads the valid prefix; new rows overwrite stale KV.
  next_position_ = 0;
}

void QwenMtpGpuExecutor::Rewind(std::uint32_t position) {
  if (position > next_position_) {
    throw std::out_of_range("MTP rewind position exceeds executed context");
  }
  next_position_ = position;
}

tokenization::TokenId QwenMtpGpuExecutor::ForwardTargetHidden(
    tokenization::TokenId input_token, std::span<const float> target_hidden,
    std::uint32_t position, bool compute_logits) {
  if (target_hidden.size() != model_->GetConfig().hidden_size) {
    throw std::invalid_argument("MTP target hidden width is invalid");
  }
  const auto copy_error = hipMemcpyAsync(d_target_hidden_, target_hidden.data(),
                                         target_hidden.size_bytes(),
                                         hipMemcpyHostToDevice, stream_);
  if (copy_error != hipSuccess) {
    throw std::runtime_error(std::string("MTP hidden copy failed: ") +
                             hipGetErrorString(copy_error));
  }
  return Run(input_token, d_target_hidden_, position, compute_logits);
}

void QwenMtpGpuExecutor::CommitTargetHidden(
    tokenization::TokenId input_token, std::span<const float> target_hidden,
    std::uint32_t position) {
  if (target_hidden.size() != model_->GetConfig().hidden_size) {
    throw std::invalid_argument("MTP target hidden width is invalid");
  }
  const auto copy_error = hipMemcpyAsync(d_target_hidden_, target_hidden.data(),
                                         target_hidden.size_bytes(),
                                         hipMemcpyHostToDevice, stream_);
  if (copy_error != hipSuccess) {
    throw std::runtime_error(std::string("MTP hidden copy failed: ") +
                             hipGetErrorString(copy_error));
  }
  (void)Run(input_token, d_target_hidden_, position, false, true);
  // The host buffer behind the queued copy belongs to the caller.
  HIP_CHECK(hipStreamSynchronize(stream_));
}

tokenization::TokenId QwenMtpGpuExecutor::ForwardFeedback(
    tokenization::TokenId input_token, std::uint32_t position,
    bool compute_logits) {
  return Run(input_token, d_feedback_hidden_, position, compute_logits);
}

tokenization::TokenId QwenMtpGpuExecutor::Run(tokenization::TokenId input_token,
                                              const float* hidden_input,
                                              std::uint32_t position,
                                              bool compute_logits,
                                              bool cache_only) {
  if (position != next_position_ || position >= max_context_) {
    throw std::out_of_range("MTP GPU position is not sequential");
  }
  const auto& weights = model_->GetWeights();
  const auto& config = weights.config;
  const auto& layer = weights.layer;
  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t total_kv =
      static_cast<std::size_t>(config.num_key_value_heads) * max_context_ *
      config.head_dim;

  LaunchEmbeddingLookup(weights.token_embedding.data,
                        weights.token_embedding.type, input_token, d_embedding_,
                        hidden, stream_);
  if (vision_input_)
    vision_input_->Inject(d_embedding_, position + 1, 1, hidden, 1, stream_);
  LaunchRMSNorm(d_embedding_,
                static_cast<const float*>(weights.embedding_norm.data),
                d_fusion_, hidden, 1.0e-6F, stream_);
  LaunchRMSNorm(hidden_input,
                static_cast<const float*>(weights.hidden_norm.data),
                d_fusion_ + hidden, hidden, 1.0e-6F, stream_);
  LaunchGEMV(weights.fusion_projection.data, weights.fusion_projection.type,
             d_fusion_, d_hidden_, hidden, 2 * hidden, stream_,
             models::qwen::QwenGemmMode::kHipMtp);

  LaunchRMSNorm(d_hidden_, static_cast<const float*>(layer.attn_norm.data),
                d_normed_, hidden, 1.0e-6F, stream_);
  LaunchFusedQKVProjections(
      layer.attn_q.data, layer.attn_q.type, layer.attn_k.data,
      layer.attn_k.type, layer.attn_v.data, layer.attn_v.type, d_normed_, d_qg_,
      d_k_, d_v_, 2 * attention, kv, hidden, stream_);
  LaunchUnpackQG(d_qg_, d_q_, d_gate_, config.num_attention_heads,
                 config.head_dim, stream_);
  LaunchPerHeadRMSNorm(d_q_, static_cast<const float*>(layer.attn_q_norm.data),
                       d_q_, config.num_attention_heads, config.head_dim,
                       1.0e-6F, stream_);
  LaunchPerHeadRMSNorm(d_k_, static_cast<const float*>(layer.attn_k_norm.data),
                       d_k_, config.num_key_value_heads, config.head_dim,
                       1.0e-6F, stream_);
  LaunchRoPE(d_q_, d_k_, config.num_attention_heads, config.num_key_value_heads,
             config.head_dim, config.rotary_dim, position, config.rope_theta,
             stream_, vision_input_ ? vision_input_->rope() : nullptr);
  if (cache_only) {
    // The rows above are the ones a full step writes; nothing after the
    // cache write outlives a step whose logits and hidden state go unused.
    LaunchDecodeKvWrite(
        d_k_, d_v_, d_kv_cache_,
        d_kv_cache_ != nullptr ? d_kv_cache_ + total_kv : nullptr,
        d_kv_cache_f16_,
        static_cast<std::uint16_t*>(d_kv_cache_f16_) + total_kv, 0, position,
        max_context_, config.num_key_value_heads, config.head_dim, stream_);
    ++next_position_;
    return 0;
  }
  LaunchAttention(
      d_q_, d_k_, d_v_, d_gate_, d_kv_cache_,
      d_kv_cache_ != nullptr ? d_kv_cache_ + total_kv : nullptr,
      d_kv_cache_f16_, static_cast<std::uint16_t*>(d_kv_cache_f16_) + total_kv,
      d_context_, 0, position, max_context_, config.num_attention_heads,
      config.num_key_value_heads, config.head_dim, stream_, d_split_k_scratch_);
  LaunchGEMV(layer.attn_output.data, layer.attn_output.type, d_context_,
             d_attn_out_, hidden, attention, stream_,
             models::qwen::QwenGemmMode::kHipMtp);
  LaunchResidualAdd(d_hidden_, d_attn_out_, d_hidden_, hidden, stream_);

  LaunchRMSNorm(d_hidden_, static_cast<const float*>(layer.ffn_norm.data),
                d_normed_, hidden, 1.0e-6F, stream_);
  if (config.IsMoe()) {
    MoeFfnDecodeToken(layer, config, moe_, d_normed_, d_ffn_out_, stream_);
  } else {
    LaunchFusedSwiGLUGEMV(layer.ffn_gate.data, layer.ffn_gate.type,
                          layer.ffn_up.data, layer.ffn_up.type, d_normed_,
                          d_ffn_act_, config.intermediate_size, hidden,
                          stream_);
    LaunchGEMV(layer.ffn_down.data, layer.ffn_down.type, d_ffn_act_, d_ffn_out_,
               hidden, config.intermediate_size, stream_,
               models::qwen::QwenGemmMode::kHipMtp);
  }
  LaunchResidualAdd(d_hidden_, d_ffn_out_, d_hidden_, hidden, stream_);
  LaunchRMSNorm(d_hidden_,
                static_cast<const float*>(weights.shared_head_norm.data),
                d_feedback_hidden_, hidden, 1.0e-6F, stream_);
  ++next_position_;

  host_logits_ready_ = false;
  return compute_logits ? ScoreLast() : 0;
}

tokenization::TokenId QwenMtpGpuExecutor::ScoreLast() {
  const auto& weights = model_->GetWeights();
  const auto& config = weights.config;
  const std::size_t hidden = config.hidden_size;
  const std::size_t scored = ScoredVocab();
  const auto& head = ScoreMatrix();
  host_logits_ready_ = false;
  LaunchGEMV(head.data, head.type, d_feedback_hidden_, d_logits_, scored,
             hidden, stream_, models::qwen::QwenGemmMode::kHipMtp);
  // The feed-forward output is dead after the residual add: its buffer holds
  // the per-tile maxima, so the vocabulary is scanned by parallel workgroups.
  LaunchBatchedGPUArgmax(d_logits_, d_out_token_, 1, scored,
                         std::span<float>(d_ffn_out_, hidden), stream_);
  tokenization::TokenId result = 0;
  const auto copy_error = hipMemcpyAsync(&result, d_out_token_, sizeof(result),
                                         hipMemcpyDeviceToHost, stream_);
  if (copy_error != hipSuccess || hipStreamSynchronize(stream_) != hipSuccess) {
    throw std::runtime_error("MTP GPU result synchronization failed");
  }
  return ScoredTokenId(CheckedSampleToken(result, scored));
}

void QwenMtpGpuExecutor::ScoreLastTopK(std::size_t k,
                                       std::vector<tokenization::TokenId>* ids,
                                       std::vector<float>* logits) {
  if (ids == nullptr || logits == nullptr) {
    throw std::invalid_argument("MTP top-k output vectors are required");
  }
  const auto& weights = model_->GetWeights();
  const auto& config = weights.config;
  const std::size_t hidden = config.hidden_size;
  const std::size_t scored = ScoredVocab();
  const auto& head = ScoreMatrix();
  host_logits_ready_ = false;
  LaunchGEMV(head.data, head.type, d_feedback_hidden_, d_logits_, scored,
             hidden, stream_, models::qwen::QwenGemmMode::kHipMtp);
  const std::size_t out_k = std::min({k, scored, kMaxMtpRowTopK});
  if (out_k == 0) {
    ids->clear();
    logits->clear();
    HIP_CHECK(hipStreamSynchronize(stream_));
    return;
  }
  const std::size_t out_floats = out_k * 2;
  if (split_k_scratch_elements_ < out_floats) {
    throw std::logic_error("MTP split-k scratch is smaller than top-k output");
  }
  // Attention scratch is dead after the MTP layer finishes; reuse it for the
  // compact top-k output and Wave32 partial keys with zero extra allocations.
  auto* const d_out = reinterpret_cast<MtpTopKCandidate*>(d_split_k_scratch_);
  const std::span<float> scratch(d_split_k_scratch_ + out_floats,
                                 split_k_scratch_elements_ - out_floats);
  LaunchMtpRowTopK(d_logits_, d_out, 1, scored, out_k, scratch, stream_);
  const auto copy_error =
      hipMemcpyAsync(h_topk_pinned_, d_out, out_k * sizeof(MtpTopKCandidate),
                     hipMemcpyDeviceToHost, stream_);
  if (copy_error != hipSuccess || hipStreamSynchronize(stream_) != hipSuccess) {
    throw std::runtime_error("MTP GPU top-k synchronization failed");
  }
  ids->resize(out_k);
  logits->resize(out_k);
  for (std::size_t i = 0; i < out_k; ++i) {
    (*ids)[i] = ScoredTokenId(h_topk_pinned_[i].id);
    (*logits)[i] = h_topk_pinned_[i].logit;
  }
}

void QwenMtpGpuExecutor::FinishStep() {
  HIP_CHECK(hipStreamSynchronize(stream_));
}

const models::QwenTensorRef& QwenMtpGpuExecutor::ScoreMatrix(
    bool whole) const noexcept {
  const auto& draft = model_->GetDraftVocab();
  return whole || draft.ids.empty() ? model_->GetWeights().output
                                    : draft.output;
}

bool QwenMtpGpuExecutor::NeedsWholeVocabulary(
    std::span<const tokenization::TokenId> history) const noexcept {
  const auto& draft = model_->GetDraftVocab();
  return !draft.ids.empty() &&
         speculative::MtpDraftNeedsWholeVocabulary(history, draft.listed);
}

bool QwenMtpGpuExecutor::SupportsSharedScore(bool whole) const noexcept {
  const auto type = ScoreMatrix(whole).type;
  return type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ8_K ||
         detail::IsNativeWmmaQuant(type);
}

std::vector<tokenization::TokenId> QwenMtpGpuExecutor::ScoreTogether(
    std::span<QwenMtpGpuExecutor* const> heads, bool keep_logits) {
  if (heads.size() < 2 || heads.size() > kMaxSharedScoreRows) {
    throw std::invalid_argument("MTP shared score takes two to eight heads");
  }
  QwenMtpGpuExecutor& lead = *heads.front();
  const auto& weights = lead.model_->GetWeights();
  const auto& config = weights.config;
  const std::size_t hidden = config.hidden_size;
  const std::size_t scored = lead.ScoredVocab();
  for (QwenMtpGpuExecutor* const head : heads) {
    if (head->model_ != lead.model_ || head->ScoredVocab() != scored ||
        !head->SupportsSharedScore()) {
      throw std::invalid_argument("MTP shared score mixes head configurations");
    }
  }
  lead.EnsureSharedScoreWorkspace();
  // Each head finished its layer on its own stream; the rows meet on the
  // leading head's.
  for (std::size_t row = 0; row < heads.size(); ++row) {
    HIP_CHECK(hipMemcpyAsync(
        lead.d_shared_hidden_ + (row * hidden), heads[row]->d_feedback_hidden_,
        hidden * sizeof(float), hipMemcpyDeviceToDevice, lead.stream_));
  }
  const auto& output = lead.ScoreMatrix();
  LaunchBatchedQuantGEMMFp32(output.type, output.data, lead.d_shared_hidden_,
                             lead.d_shared_logits_, heads.size(), scored,
                             hidden, lead.stream_);
  // The leading head's feed-forward output is dead: it holds the tile maxima.
  LaunchBatchedGPUArgmax(
      lead.d_shared_logits_, lead.d_shared_tokens_, heads.size(), scored,
      std::span<float>(lead.d_ffn_out_, hidden), lead.stream_);
  std::vector<std::uint32_t> raw(heads.size());
  HIP_CHECK(hipMemcpyAsync(raw.data(), lead.d_shared_tokens_,
                           raw.size() * sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, lead.stream_));
  for (std::size_t row = 0; row < heads.size(); ++row) {
    heads[row]->host_logits_ready_ = keep_logits;
    if (keep_logits) {
      HIP_CHECK(hipMemcpyAsync(
          heads[row]->h_logits_.data(), lead.d_shared_logits_ + (row * scored),
          scored * sizeof(float), hipMemcpyDeviceToHost, lead.stream_));
    }
  }
  HIP_CHECK(hipStreamSynchronize(lead.stream_));
  std::vector<tokenization::TokenId> tokens(heads.size());
  for (std::size_t row = 0; row < heads.size(); ++row) {
    tokens[row] = lead.ScoredTokenId(CheckedSampleToken(raw[row], scored));
  }
  return tokens;
}

void QwenMtpGpuExecutor::ScoreTogetherTopK(
    std::span<QwenMtpGpuExecutor* const> heads, std::size_t k,
    std::vector<std::vector<tokenization::TokenId>>* batch_ids,
    std::vector<std::vector<float>>* batch_logits, bool compute_argmax,
    std::vector<tokenization::TokenId>* argmax_out) {
  if (heads.size() < 2 || heads.size() > kMaxSharedScoreRows) {
    throw std::invalid_argument("MTP shared score takes two to eight heads");
  }
  if (batch_ids == nullptr || batch_logits == nullptr ||
      (compute_argmax && argmax_out == nullptr)) {
    throw std::invalid_argument("MTP shared top-k outputs are required");
  }
  QwenMtpGpuExecutor& lead = *heads.front();
  const auto& weights = lead.model_->GetWeights();
  const auto& config = weights.config;
  const std::size_t hidden = config.hidden_size;
  const std::size_t scored = lead.ScoredVocab();
  for (QwenMtpGpuExecutor* const head : heads) {
    if (head->model_ != lead.model_ || head->ScoredVocab() != scored ||
        !head->SupportsSharedScore()) {
      throw std::invalid_argument("MTP shared score mixes head configurations");
    }
  }
  lead.EnsureSharedScoreWorkspace();
  for (std::size_t row = 0; row < heads.size(); ++row) {
    HIP_CHECK(hipMemcpyAsync(
        lead.d_shared_hidden_ + (row * hidden), heads[row]->d_feedback_hidden_,
        hidden * sizeof(float), hipMemcpyDeviceToDevice, lead.stream_));
  }
  const auto& output = lead.ScoreMatrix();
  LaunchBatchedQuantGEMMFp32(output.type, output.data, lead.d_shared_hidden_,
                             lead.d_shared_logits_, heads.size(), scored,
                             hidden, lead.stream_);
  const std::size_t out_k = std::min({k, scored, kMaxMtpRowTopK});
  const std::size_t out_floats = heads.size() * out_k * 2;
  if (out_k > 0) {
    if (lead.split_k_scratch_elements_ < out_floats) {
      throw std::logic_error(
          "MTP split-k scratch is smaller than batched top-k output");
    }
    auto* const d_out =
        reinterpret_cast<MtpTopKCandidate*>(lead.d_split_k_scratch_);
    const std::span<float> scratch(lead.d_split_k_scratch_ + out_floats,
                                   lead.split_k_scratch_elements_ - out_floats);
    LaunchMtpRowTopK(lead.d_shared_logits_, d_out, heads.size(), scored, out_k,
                     scratch, lead.stream_);
    HIP_CHECK(hipMemcpyAsync(lead.h_topk_pinned_, d_out,
                             heads.size() * out_k * sizeof(MtpTopKCandidate),
                             hipMemcpyDeviceToHost, lead.stream_));
  }
  std::vector<std::uint32_t> raw;
  if (compute_argmax) {
    LaunchBatchedGPUArgmax(
        lead.d_shared_logits_, lead.d_shared_tokens_, heads.size(), scored,
        std::span<float>(lead.d_ffn_out_, hidden), lead.stream_);
    raw.resize(heads.size());
    HIP_CHECK(hipMemcpyAsync(raw.data(), lead.d_shared_tokens_,
                             raw.size() * sizeof(std::uint32_t),
                             hipMemcpyDeviceToHost, lead.stream_));
  }
  for (std::size_t row = 0; row < heads.size(); ++row) {
    heads[row]->host_logits_ready_ = false;
  }
  HIP_CHECK(hipStreamSynchronize(lead.stream_));

  batch_ids->resize(heads.size());
  batch_logits->resize(heads.size());
  for (std::size_t row = 0; row < heads.size(); ++row) {
    auto& row_ids = (*batch_ids)[row];
    auto& row_logits = (*batch_logits)[row];
    row_ids.resize(out_k);
    row_logits.resize(out_k);
    const MtpTopKCandidate* const src = lead.h_topk_pinned_ + (row * out_k);
    for (std::size_t i = 0; i < out_k; ++i) {
      row_ids[i] = lead.ScoredTokenId(src[i].id);
      row_logits[i] = src[i].logit;
    }
  }
  if (compute_argmax) {
    argmax_out->resize(heads.size());
    for (std::size_t row = 0; row < heads.size(); ++row) {
      (*argmax_out)[row] =
          lead.ScoredTokenId(CheckedSampleToken(raw[row], scored));
    }
  }
}

bool QwenMtpGpuExecutor::HoldsSharedScoreWorkspace() const noexcept {
  return d_shared_hidden_ != nullptr && d_shared_logits_ != nullptr &&
         d_shared_tokens_ != nullptr;
}

void QwenMtpGpuExecutor::EnsureSharedScoreWorkspace() {
  if (HoldsSharedScoreWorkspace()) {
    return;
  }
  const auto& config = model_->GetConfig();
  // The members change only once every buffer exists: a refused allocation
  // must not leave rows without their logits for the next pass to find.
  detail::PendingDeviceBuffers pending;
  auto* const hidden = pending.Allocate<float>(
      kMaxSharedScoreRows * config.hidden_size * sizeof(float));
  auto* const logits = pending.Allocate<float>(
      kMaxSharedScoreRows * config.vocab_size * sizeof(float));
  auto* const tokens = pending.Allocate<std::uint32_t>(kMaxSharedScoreRows *
                                                       sizeof(std::uint32_t));
  pending.Publish();
  d_shared_hidden_ = hidden;
  d_shared_logits_ = logits;
  d_shared_tokens_ = tokens;
}

bool QwenMtpGpuExecutor::HoldsPrimeScratch() const noexcept {
  return d_prime_buffer_ != nullptr && d_prime_tokens_ != nullptr &&
         d_prime_bf16_ != nullptr;
}

void QwenMtpGpuExecutor::EnsurePrimeScratch() {
  if (HoldsPrimeScratch()) {
    return;
  }
  const auto& config = model_->GetConfig();
  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t elements =
      kPrimeChunk * ((8 * hidden) + (3 * kv) + (2 * attention));
  // Published as one set, like the shared-score rows.
  detail::PendingDeviceBuffers pending;
  auto* const buffer = pending.Allocate<float>(elements * sizeof(float));
  auto* const tokens =
      pending.Allocate<std::uint32_t>(kPrimeChunk * sizeof(std::uint32_t));
  void* const bf16 =
      pending.Allocate(kPrimeChunk * 2 * hidden * sizeof(std::uint16_t));
  HIP_CHECK(hipMemset(buffer, 0, elements * sizeof(float)));
  pending.Publish();
  prime_buffer_elements_ = elements;
  d_prime_buffer_ = buffer;
  d_prime_tokens_ = tokens;
  d_prime_bf16_ = bf16;
}

void QwenMtpGpuExecutor::PrimeBatch(
    std::span<const tokenization::TokenId> tokens,
    std::span<const float> hidden_rows, std::uint32_t start_position) {
  const auto& weights = model_->GetWeights();
  const auto& config = weights.config;
  const auto& layer = weights.layer;
  const std::size_t hidden = config.hidden_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t total_kv =
      static_cast<std::size_t>(config.num_key_value_heads) * max_context_ *
      config.head_dim;
  if (start_position != next_position_ ||
      hidden_rows.size() != tokens.size() * hidden ||
      static_cast<std::size_t>(start_position) + tokens.size() > max_context_) {
    throw std::out_of_range("MTP batch priming range is invalid");
  }
  EnsurePrimeScratch();
  float* cursor = d_prime_buffer_;
  const auto take = [&cursor](std::size_t count) {
    float* start = cursor;
    cursor += count;
    return start;
  };
  float* emb = take(kPrimeChunk * hidden);
  float* hid = take(kPrimeChunk * hidden);
  float* en = take(kPrimeChunk * hidden);
  float* hn = take(kPrimeChunk * hidden);
  float* cat = take(kPrimeChunk * 2 * hidden);
  float* fused = take(kPrimeChunk * hidden);
  float* normed = take(kPrimeChunk * hidden);
  float* k = take(kPrimeChunk * kv);
  float* v = take(kPrimeChunk * kv);
  float* k_out = take(kPrimeChunk * kv);
  float* q = take(kPrimeChunk * attention);
  float* q_out = take(kPrimeChunk * attention);
  for (std::size_t offset = 0; offset < tokens.size(); offset += kPrimeChunk) {
    const std::size_t n = std::min(kPrimeChunk, tokens.size() - offset);
    const std::uint32_t position =
        start_position + static_cast<std::uint32_t>(offset);
    std::vector<std::uint32_t> host_tokens(tokens.begin() + offset,
                                           tokens.begin() + offset + n);
    HIP_CHECK(hipMemcpyAsync(d_prime_tokens_, host_tokens.data(),
                             n * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                             stream_));
    HIP_CHECK(hipMemcpyAsync(hid, hidden_rows.data() + (offset * hidden),
                             n * hidden * sizeof(float), hipMemcpyHostToDevice,
                             stream_));
    LaunchBatchedEmbeddingLookup(weights.token_embedding.data,
                                 weights.token_embedding.type, d_prime_tokens_,
                                 emb, n, hidden, stream_);
    if (vision_input_) {
      vision_input_->Inject(emb, position + 1, static_cast<std::uint32_t>(n),
                            hidden, 1, stream_);
    }
    LaunchBatchedRMSNorm(emb,
                         static_cast<const float*>(weights.embedding_norm.data),
                         en, nullptr, n, hidden, 1.0e-6F, stream_);
    LaunchBatchedRMSNorm(hid,
                         static_cast<const float*>(weights.hidden_norm.data),
                         hn, nullptr, n, hidden, 1.0e-6F, stream_);
    LaunchConcatRows(en, hn, cat, n, hidden, stream_);
    // Decode-equivalent FP32-activation GEMMs: the cache entries match what
    // the single-token path would have written.
    LaunchBatchedQuantGEMMFp32(weights.fusion_projection.type,
                               weights.fusion_projection.data, cat, fused, n,
                               hidden, 2 * hidden, stream_);
    LaunchBatchedRMSNorm(fused, static_cast<const float*>(layer.attn_norm.data),
                         normed, nullptr, n, hidden, 1.0e-6F, stream_);
    LaunchBatchedQuantGEMMFp32(layer.attn_k.type, layer.attn_k.data, normed, k,
                               n, kv, hidden, stream_);
    LaunchBatchedQuantGEMMFp32(layer.attn_v.type, layer.attn_v.data, normed, v,
                               n, kv, hidden, stream_);
    LaunchBatchedFusedQKNormRoPEKvWrite(
        q, k, v, static_cast<const float*>(layer.attn_q_norm.data),
        static_cast<const float*>(layer.attn_k_norm.data), q_out, k_out,
        d_kv_cache_, d_kv_cache_ != nullptr ? d_kv_cache_ + total_kv : nullptr,
        d_kv_cache_f16_,
        static_cast<std::uint16_t*>(d_kv_cache_f16_) + total_kv, 0, position, n,
        max_context_, config.num_attention_heads, config.num_key_value_heads,
        config.head_dim, config.rotary_dim, config.rope_theta, 1.0e-6F, stream_,
        vision_input_ ? vision_input_->rope() : nullptr);
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  next_position_ = start_position + static_cast<std::uint32_t>(tokens.size());
}

std::size_t QwenMtpGpuExecutor::StateBytes() const noexcept {
  return StateBytesAt(model_->GetConfig(), next_position_);
}

std::size_t QwenMtpGpuExecutor::StateBytesAt(const core::ModelConfig& config,
                                             std::uint32_t position) noexcept {
  const std::size_t value_bytes = KeepsHalfKvOnly(config)
                                      ? sizeof(std::uint16_t)
                                      : sizeof(float) + sizeof(std::uint16_t);
  return sizeof(std::uint32_t) + static_cast<std::size_t>(position) *
                                     config.num_key_value_heads *
                                     config.head_dim * 2 * value_bytes;
}

void QwenMtpGpuExecutor::SaveState(std::span<std::uint8_t> destination) const {
  if (destination.size() != StateBytes()) {
    throw std::invalid_argument("MTP state destination has the wrong size");
  }
  const auto& config = model_->GetConfig();
  const std::size_t head_values =
      static_cast<std::size_t>(next_position_) * config.head_dim;
  const std::size_t head_stride =
      static_cast<std::size_t>(max_context_) * config.head_dim;
  const std::size_t total_kv = config.num_key_value_heads * head_stride;
  std::uint8_t* out = destination.data();
  std::memcpy(out, &next_position_, sizeof(next_position_));
  out += sizeof(next_position_);
  HIP_CHECK(hipStreamSynchronize(stream_));
  if (d_kv_cache_ != nullptr) {
    // The FP32 cache is head-major: each head's valid prefix is its own run.
    for (std::size_t plane = 0; plane < 2; ++plane) {
      for (std::size_t head = 0; head < config.num_key_value_heads; ++head) {
        const std::size_t offset = (plane * total_kv) + (head * head_stride);
        HIP_CHECK(hipMemcpy(out, d_kv_cache_ + offset,
                            head_values * sizeof(float),
                            hipMemcpyDeviceToHost));
        out += head_values * sizeof(float);
      }
    }
  }
  // The FP16 cache is token-major: the valid prefix of each plane is one
  // contiguous run of positions.
  const std::size_t plane_values = config.num_key_value_heads * head_values;
  for (std::size_t plane = 0; plane < 2; ++plane) {
    HIP_CHECK(hipMemcpy(
        out,
        static_cast<const std::uint16_t*>(d_kv_cache_f16_) + (plane * total_kv),
        plane_values * sizeof(std::uint16_t), hipMemcpyDeviceToHost));
    out += plane_values * sizeof(std::uint16_t);
  }
}

void QwenMtpGpuExecutor::LoadState(std::span<const std::uint8_t> source) {
  if (source.size() < sizeof(std::uint32_t)) {
    throw std::invalid_argument("MTP state payload is truncated");
  }
  std::uint32_t position = 0;
  std::memcpy(&position, source.data(), sizeof(position));
  const auto& config = model_->GetConfig();
  const std::size_t expected = StateBytesAt(config, position);
  if (position > max_context_ || source.size() != expected) {
    throw std::invalid_argument("MTP state payload does not match the cache");
  }
  const std::size_t head_values =
      static_cast<std::size_t>(position) * config.head_dim;
  const std::size_t head_stride =
      static_cast<std::size_t>(max_context_) * config.head_dim;
  const std::size_t total_kv = config.num_key_value_heads * head_stride;
  const std::uint8_t* in = source.data() + sizeof(position);
  HIP_CHECK(hipStreamSynchronize(stream_));
  if (d_kv_cache_ != nullptr) {
    for (std::size_t plane = 0; plane < 2; ++plane) {
      for (std::size_t head = 0; head < config.num_key_value_heads; ++head) {
        const std::size_t offset = (plane * total_kv) + (head * head_stride);
        HIP_CHECK(hipMemcpy(d_kv_cache_ + offset, in,
                            head_values * sizeof(float),
                            hipMemcpyHostToDevice));
        in += head_values * sizeof(float);
      }
    }
  }
  const std::size_t plane_values = config.num_key_value_heads * head_values;
  for (std::size_t plane = 0; plane < 2; ++plane) {
    HIP_CHECK(hipMemcpy(
        static_cast<std::uint16_t*>(d_kv_cache_f16_) + (plane * total_kv), in,
        plane_values * sizeof(std::uint16_t), hipMemcpyHostToDevice));
    in += plane_values * sizeof(std::uint16_t);
  }
  next_position_ = position;
}

QwenGpuMemoryUsage QwenMtpGpuExecutor::EstimateMemoryUsage(
    const QwenMtpGpuModel& model, std::uint32_t max_context) {
  const auto& config = model.GetConfig();
  const auto layout = detail::ComputeQwenMtpHeadMemoryLayout(
      config, max_context, KeepsHalfKvOnly(config));
  // The reserved maximum. Any head of a pool can lead a shared score and
  // then keeps its rows, so each one reserves them.
  return {.request_state_bytes = layout.kv_bytes,
          .temporary_scratch_bytes = layout.ReservedScratchBytes()};
}

QwenGpuMemoryUsage QwenMtpGpuExecutor::GetMemoryUsage() const noexcept {
  const auto& config = model_->GetConfig();
  const auto layout = detail::ComputeQwenMtpHeadMemoryLayout(
      config, max_context_, KeepsHalfKvOnly(config));
  // What is allocated now: the lazily built workspaces count once they exist.
  return {.request_state_bytes = layout.kv_bytes,
          .temporary_scratch_bytes =
              layout.fixed_scratch_bytes +
              (HoldsPrimeScratch() ? layout.prime_scratch_bytes : 0) +
              (HoldsSharedScoreWorkspace() ? layout.shared_score_bytes : 0)};
}

std::span<const float> QwenMtpGpuExecutor::CopyLastHidden() {
  const auto error = hipMemcpyAsync(h_last_hidden_.data(), d_feedback_hidden_,
                                    h_last_hidden_.size() * sizeof(float),
                                    hipMemcpyDeviceToHost, stream_);
  if (error != hipSuccess || hipStreamSynchronize(stream_) != hipSuccess) {
    throw std::runtime_error("MTP hidden synchronization failed");
  }
  return h_last_hidden_;
}

std::size_t QwenMtpGpuExecutor::ScoredVocab() const noexcept {
  const auto& ids = model_->GetDraftVocab().ids;
  return (whole_vocab_ || ids.empty())
             ? static_cast<std::size_t>(model_->GetConfig().vocab_size)
             : ids.size();
}

tokenization::TokenId QwenMtpGpuExecutor::ScoredTokenId(
    std::size_t index) const noexcept {
  const auto& ids = model_->GetDraftVocab().ids;
  return (whole_vocab_ || ids.empty())
             ? static_cast<tokenization::TokenId>(index)
             : ids[index];
}

std::span<const float> QwenMtpGpuExecutor::CopyLastLogits() {
  const std::size_t scored = ScoredVocab();
  if (host_logits_ready_) {
    return std::span<const float>(h_logits_).first(scored);
  }
  const auto error =
      hipMemcpyAsync(h_logits_.data(), d_logits_, scored * sizeof(float),
                     hipMemcpyDeviceToHost, stream_);
  if (error != hipSuccess || hipStreamSynchronize(stream_) != hipSuccess) {
    throw std::runtime_error("MTP logit synchronization failed");
  }
  return std::span<const float>(h_logits_).first(scored);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
