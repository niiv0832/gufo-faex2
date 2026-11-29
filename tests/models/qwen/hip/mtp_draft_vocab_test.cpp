// The MTP draft vocabulary on real weights: the head scores only the rows of
// speculative::MtpDraftScoresToken. A Q4_K copy is checked against independent
// GGML CPU packing, logits, top-32 and probabilities. Switched to the
// whole vocabulary, the head returns that head's logits. Several heads scored
// in one pass get rows that do not depend on the other heads of the pass and
// equal the single-row pass bit for bit.
//
// qwen_mtp_draft_vocab_test [MODEL.gguf]
// Without an argument GUFO_QWEN_LAYERED_PREFILL_MODEL names the weights; the
// test is skipped without it, without an embedded MTP head, or when the head
// scores the whole vocabulary.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/mtp_draft_vocab.hpp"
#include "src/models/qwen/mtp_policy.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/npu_gemm.hpp"
#include "tests/models/qwen/hip/support/mtp_q4k_reference.hpp"

namespace {

using gufo::tokenization::TokenId;

constexpr std::uint32_t kContext = 1024;

void Expect(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<float> HiddenRows(std::size_t rows, std::size_t width) {
  std::vector<float> values(rows * width);
  std::uint64_t state = 0x9E3779B97F4A7C15ULL;
  for (auto& value : values) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    value = (static_cast<float>(state >> 40) / 8388608.0F) - 1.0F;
  }
  return values;
}

void CheckCpuProjection(const gufo::test::DraftQ4KReference& oracle,
                        std::span<gufo::hip::QwenMtpGpuExecutor* const> heads,
                        std::span<const TokenId> ids,
                        const std::vector<std::vector<float>>& single,
                        const std::vector<std::vector<float>>& together) {
  const auto scored = ids.size();
  const auto k = std::min<std::size_t>(32, scored);
  std::vector<std::vector<TokenId>> batch_ids;
  std::vector<std::vector<float>> batch_logits;
  gufo::hip::QwenMtpGpuExecutor::ScoreTogetherTopK(
      heads, 32, &batch_ids, &batch_logits, false, nullptr);
  for (std::size_t r = 0; r < heads.size(); ++r) {
    const auto expected = oracle.CpuLogits(heads[r]->CopyLastHidden());
    std::vector<std::size_t> order(scored);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(
        order.begin(), order.begin() + k, order.end(), [&](auto a, auto b) {
          return expected[a] != expected[b] ? expected[a] > expected[b]
                                            : ids[a] < ids[b];
        });
    const float temperature = r % 2 == 0 ? 1.0F : 0.7F;
    std::vector<double> mass(k);
    double sum = 0;
    for (std::size_t j = 0; j < k; ++j) {
      mass[j] =
          std::exp((expected[order[j]] - expected[order[0]]) / temperature);
      sum += mass[j];
    }
    std::vector<TokenId> scalar_ids;
    std::vector<float> scalar_logits;
    heads[r]->ScoreLastTopK(32, &scalar_ids, &scalar_logits);
    for (const bool batched : {false, true}) {
      const auto& top_ids = batched ? batch_ids[r] : scalar_ids;
      const auto& top_logits = batched ? batch_logits[r] : scalar_logits;
      const auto& all = batched ? together[r] : single[r];
      Expect(
          top_ids.size() == k && top_logits.size() == k && all.size() == scored,
          "unexpected score shape");
      std::vector<float> q;
      gufo::speculative::MtpTopKSoftmax(top_logits, temperature, &q);
      double worst_logit = 0, worst_q = 0;
      for (std::size_t j = 0; j < scored; ++j) {
        Expect(std::isfinite(all[j]), "nonfinite projection");
        worst_logit = std::max(worst_logit, std::abs(all[j] - expected[j]));
      }
      for (std::size_t j = 0; j < k; ++j) {
        Expect(top_ids[j] == ids[order[j]] && top_logits[j] == all[order[j]],
               "incorrect top-32 ID/logit");
        Expect(std::isfinite(q[j]), "nonfinite q");
        worst_q = std::max(worst_q, std::abs(q[j] - mass[j] / sum));
      }
      std::cout << "C" << (batched ? 4 : 1) << ",request=" << r
                << ",top32=MATCH,max_logit_error=" << worst_logit
                << ",max_q_error=" << worst_q << '\n';
      Expect(worst_logit <= 2e-4 && worst_q <= 1e-5,
             "projection/softmax differs from CPU");
    }
  }
}
}  // namespace
#endif

int main(int argc, char** argv) {
#if defined(ENGINE_ENABLE_HIP)
  if (argc > 2) {
    std::cerr << "Usage: qwen_mtp_draft_vocab_test [MODEL.gguf]\n";
    return 2;
  }
  const char* env = std::getenv("GUFO_QWEN_LAYERED_PREFILL_MODEL");
  const std::string path = argc > 1 ? argv[1] : env != nullptr ? env : "";
  if (path.empty()) {
    std::cerr << "GUFO_QWEN_LAYERED_PREFILL_MODEL is not set; skipping\n";
    return 77;
  }
  try {
    gufo::models::qwen38_flash_next::rocm::RegisterQwenMoePrefill();
    gufo::models::qwen38_flash_next::rocm::RegisterQwenNpuFfn();
    std::string error;
    auto reader_owner = gufo::core::GgufReader::OpenFile(path, &error);
    if (!reader_owner)
      throw std::runtime_error("open: " + error);
    const std::shared_ptr<const gufo::core::GgufReader> reader(
        std::move(reader_owner));
    const auto target = gufo::hip::QwenGpuModel::CreateFromGguf(reader, &error);
    if (!target)
      throw std::runtime_error("model: " + error);
    const auto mtp = gufo::hip::QwenMtpGpuModel::CreateEmbedded(target, &error);
    if (!mtp) {
      std::cerr << "no embedded MTP head (" << error << "); skipping\n";
      return 77;
    }
    const auto& config = mtp->GetConfig();
    const auto& ids = mtp->GetDraftVocab().ids;
    if (ids.empty()) {
      std::cerr << "this head scores the whole vocabulary; skipping\n";
      return 77;
    }
    const gufo::test::DraftQ4KReference oracle(*mtp);
    const auto& tokenizer = target->GetTokenizer();
    const std::size_t vocab = config.vocab_size;
    const std::size_t hidden = config.hidden_size;
    const auto& full_output = mtp->GetWeights().output;
    const auto& compact_output = mtp->GetDraftVocab().output;
    std::cout << "compact_type=" << gufo::core::ToString(compact_output.type)
              << ",full_type=" << gufo::core::ToString(full_output.type)
              << ",compact_bytes=" << mtp->GetPackedWeightBytes()
              << ",gather_seconds=" << mtp->GetPackTimeSeconds() << '\n';
    if (!oracle.Active()) {
      Expect(compact_output.type == full_output.type,
             "compact draft vocabulary changed quantization type");
      const std::size_t row_bytes =
          gufo::quant::QuantizedRowBytes(full_output.type, hidden);
      Expect(row_bytes > 0 &&
                 mtp->GetPackedWeightBytes() == ids.size() * row_bytes,
             "unexpected compact draft vocabulary byte size");
      std::vector<std::uint8_t> source_bytes(vocab * row_bytes);
      std::vector<std::uint8_t> compact_bytes(ids.size() * row_bytes);
      HIP_CHECK(hipMemcpy(source_bytes.data(), full_output.data,
                          source_bytes.size(), hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(compact_bytes.data(), compact_output.data,
                          compact_bytes.size(), hipMemcpyDeviceToHost));
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto* expected_row =
            source_bytes.data() +
            (static_cast<std::size_t>(ids[i]) * row_bytes);
        const auto* actual_row = compact_bytes.data() + (i * row_bytes);
        Expect(std::memcmp(expected_row, actual_row, row_bytes) == 0,
               "compact draft row bytes differ at slot " + std::to_string(i));
      }
      std::cout << "compact_row_bytes=MATCH,rows=" << ids.size()
                << ",row_bytes=" << row_bytes << '\n';
    }

    // The list is exactly the tokens the rule keeps, in ascending order.
    std::size_t kept = 0;
    for (std::size_t id = 0; id < vocab; ++id) {
      if (!gufo::speculative::MtpDraftScoresToken(
              tokenizer.DecodeToken(static_cast<TokenId>(id))))
        continue;
      Expect(
          kept < ids.size() && ids[kept] == static_cast<TokenId>(id),
          "draft vocabulary differs from the rule at id " + std::to_string(id));
      ++kept;
    }
    Expect(kept == ids.size() && kept < vocab,
           "draft vocabulary has ids the rule drops");
    // What a Russian and English deployment writes stays draftable.
    for (const char* text :
         {"Привет! Как дела? Сегодня хорошая погода, ёж съел щи.",
          "The quick brown fox — naïve café, 3.14 ≈ π, x → y.",
          "def main():\n    return {\"key\": [1, 2, 3]}\n",
          "<|im_end|>\n<|im_start|>assistant\n<tool_call>"}) {
      for (const TokenId token : tokenizer.Encode(text)) {
        Expect(gufo::speculative::MtpDraftScoresToken(
                   tokenizer.DecodeToken(token)),
               std::string("a token of this text is not draftable: ") + text);
      }
    }
    std::size_t dropped_cjk = 0;
    for (const TokenId token : tokenizer.Encode("今天天气很好，我们去公园。"))
      dropped_cjk +=
          gufo::speculative::MtpDraftScoresToken(tokenizer.DecodeToken(token))
              ? 0
              : 1;
    Expect(dropped_cjk > 0, "the rule keeps Chinese text");

    std::string head_error;
    auto head =
        gufo::hip::QwenMtpGpuExecutor::Create(mtp, kContext, &head_error);
    if (!head)
      throw std::runtime_error("MTP executor: " + head_error);
    Expect(head->ScoredVocab() == ids.size(), "the head scores another count");

    const auto tokens = tokenizer.Encode(
        "Inventory ledger. Entry 1 holds 12 units. Запись 2: семь штук.");
    const auto rows = HiddenRows(tokens.size(), hidden);
    float* d_hidden = nullptr;
    float* d_logits = nullptr;
    HIP_CHECK(hipMalloc(&d_hidden, hidden * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_logits, vocab * sizeof(float)));
    std::vector<float> full(vocab);
    bool passed = true;
    for (std::size_t position = 0; position < tokens.size(); ++position) {
      const TokenId drafted = head->ForwardTargetHidden(
          tokens[position], std::span(rows).subspan(position * hidden, hidden),
          static_cast<std::uint32_t>(position));
      const auto last_hidden = head->CopyLastHidden();
      const auto logits = head->CopyLastLogits();
      Expect(logits.size() == ids.size(), "the head returns another count");
      // The same head input through the target's whole LM head.
      HIP_CHECK(hipMemcpy(d_hidden, last_hidden.data(), hidden * sizeof(float),
                          hipMemcpyHostToDevice));
      const auto& output = mtp->GetWeights().output;
      gufo::hip::LaunchGEMV(output.data, output.type, d_hidden, d_logits, vocab,
                            hidden, nullptr,
                            gufo::models::qwen::QwenGemmMode::kHipMtp);
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(full.data(), d_logits, vocab * sizeof(float),
                          hipMemcpyDeviceToHost));
      const auto packed_logits = oracle.Active()
                                     ? oracle.DeviceLogits(last_hidden)
                                     : std::vector<float>{};
      std::size_t differing = 0;
      std::size_t best = 0;
      for (std::size_t i = 0; i < ids.size(); ++i) {
        const float reference = oracle.Active()
                                    ? packed_logits[i]
                                    : full[static_cast<std::size_t>(ids[i])];
        differing += std::memcmp(&reference, &logits[i], sizeof(float)) != 0;
        if (logits[i] > logits[best])
          best = i;
      }
      // Every other position repeats the step on the whole vocabulary.
      std::size_t whole_differing = 0;
      if (position % 2 == 1) {
        head->Rewind(static_cast<std::uint32_t>(position));
        head->ScoreWholeVocabulary(true);
        const TokenId whole_drafted = head->ForwardTargetHidden(
            tokens[position],
            std::span(rows).subspan(position * hidden, hidden),
            static_cast<std::uint32_t>(position));
        const auto whole = head->CopyLastLogits();
        Expect(whole.size() == vocab && head->ScoredVocab() == vocab,
               "the whole vocabulary has another count");
        std::size_t whole_best = 0;
        for (std::size_t id = 0; id < vocab; ++id) {
          whole_differing +=
              std::memcmp(&full[id], &whole[id], sizeof(float)) != 0;
          if (whole[id] > whole[whole_best])
            whole_best = id;
        }
        whole_differing += whole_drafted != static_cast<TokenId>(whole_best);
        head->ScoreWholeVocabulary(false);
      }
      differing += whole_differing;
      const bool ok = differing == 0 && drafted == ids[best];
      if (!ok || position == 0 || position + 1 == tokens.size()) {
        std::cout << "position=" << position << ",scored=" << ids.size()
                  << ",vocab=" << vocab << ",differing=" << differing
                  << ",drafted=" << drafted << ",expected=" << ids[best] << ','
                  << (ok ? "PASS" : "FAIL") << '\n';
      }
      passed = passed && ok;
    }
    HIP_CHECK(hipFree(d_hidden));
    HIP_CHECK(hipFree(d_logits));

    // Shared scoring: four heads with caches of their own.
    std::vector<std::unique_ptr<gufo::hip::QwenMtpGpuExecutor>> owned;
    std::vector<gufo::hip::QwenMtpGpuExecutor*> heads;
    const std::size_t primed = tokens.size() - 4;
    for (std::size_t index = 0; index < 4; ++index) {
      auto next =
          gufo::hip::QwenMtpGpuExecutor::Create(mtp, kContext, &head_error);
      if (!next)
        throw std::runtime_error("MTP executor: " + head_error);
      Expect(next->SupportsSharedScore(), "this LM head has no shared score");
      next->PrimeBatch(std::span(tokens).subspan(index, primed),
                       std::span(rows).subspan(index * hidden, primed * hidden),
                       0);
      heads.push_back(next.get());
      owned.push_back(std::move(next));
    }
    for (const bool whole : {false, true}) {
      const std::size_t scored = whole ? vocab : ids.size();
      std::vector<std::vector<float>> single(4), together(4), swapped(4);
      std::vector<TokenId> single_tokens(4);
      const auto step = [&](std::size_t index, bool logits) {
        heads[index]->Rewind(static_cast<std::uint32_t>(primed));
        heads[index]->ScoreWholeVocabulary(whole);
        const TokenId token = heads[index]->ForwardTargetHidden(
            tokens[index + primed],
            std::span(rows).subspan((index + primed) * hidden, hidden),
            static_cast<std::uint32_t>(primed), logits);
        heads[index]->FinishStep();
        return token;
      };
      for (std::size_t index = 0; index < 4; ++index) {
        single_tokens[index] = step(index, true);
        const auto logits = heads[index]->CopyLastLogits();
        single[index].assign(logits.begin(), logits.end());
      }
      for (std::size_t index = 0; index < 4; ++index)
        (void)step(index, false);
      const auto shared_tokens =
          gufo::hip::QwenMtpGpuExecutor::ScoreTogether(heads, true);
      for (std::size_t index = 0; index < 4; ++index) {
        const auto logits = heads[index]->CopyLastLogits();
        together[index].assign(logits.begin(), logits.end());
      }
      if (!whole && oracle.Active()) {
        CheckCpuProjection(oracle, heads, ids, single, together);
      } else {
        const auto expected_matrix = whole ? full_output : compact_output;
        for (std::size_t index = 0; index < 4; ++index) {
          Expect(heads[index]->ScoreMatrix().type == expected_matrix.type &&
                     heads[index]->ScoreMatrix().data == expected_matrix.data,
                 "head selected unexpected ScoreMatrix");
        }
        const std::size_t k = std::min<std::size_t>(32, scored);
        std::vector<std::vector<TokenId>> c1_ids(4), c4_ids;
        std::vector<std::vector<float>> c1_logits(4), c4_logits;
        std::vector<TokenId> c4_argmax;
        for (std::size_t index = 0; index < 4; ++index) {
          (void)step(index, false);
          heads[index]->ScoreLastTopK(k, &c1_ids[index], &c1_logits[index]);
        }
        for (std::size_t index = 0; index < 4; ++index)
          (void)step(index, false);
        gufo::hip::QwenMtpGpuExecutor::ScoreTogetherTopK(
            heads, k, &c4_ids, &c4_logits, true, &c4_argmax);
        for (std::size_t r = 0; r < 4; ++r) {
          std::vector<std::size_t> order(scored);
          std::iota(order.begin(), order.end(), 0);
          const auto global_id = [&](std::size_t slot) {
            return whole ? static_cast<TokenId>(slot) : ids[slot];
          };
          std::partial_sort(order.begin(), order.begin() + k, order.end(),
                            [&](std::size_t a, std::size_t b) {
                              return single[r][a] != single[r][b]
                                         ? single[r][a] > single[r][b]
                                         : global_id(a) < global_id(b);
                            });
          Expect(c1_ids[r].size() == k && c4_ids[r] == c1_ids[r] &&
                     c1_logits[r].size() == k && c4_logits[r].size() == k &&
                     std::memcmp(c1_logits[r].data(), c4_logits[r].data(),
                                 k * sizeof(float)) == 0 &&
                     c4_argmax[r] == shared_tokens[r],
                 "C1/C4 TopK mismatch on request " + std::to_string(r));
          for (std::size_t j = 0; j < k; ++j) {
            const float ref_logit = single[r][order[j]];
            Expect(c1_ids[r][j] == global_id(order[j]) &&
                       std::memcmp(&c1_logits[r][j], &ref_logit,
                                   sizeof(float)) == 0,
                   "TopK differs from full row at rank " + std::to_string(j));
          }
          const float temperature = r % 2 == 0 ? 1.0F : 0.7F;
          std::vector<float> q1, q4;
          gufo::speculative::MtpTopKSoftmax(c1_logits[r], temperature, &q1);
          gufo::speculative::MtpTopKSoftmax(c4_logits[r], temperature, &q4);
          Expect(q1.size() == k && q4.size() == k &&
                     std::memcmp(q1.data(), q4.data(), k * sizeof(float)) == 0,
                 "C1/C4 softmax probabilities differ");
        }
        std::cout << "topk,whole=" << whole
                  << ",type=" << gufo::core::ToString(expected_matrix.type)
                  << ",scored=" << scored << ",c1_c4_topk=MATCH\n";
      }
      // Another pass, led by another head, with two of the four rows.
      for (std::size_t index = 0; index < 4; ++index)
        (void)step(index, false);
      std::vector<gufo::hip::QwenMtpGpuExecutor*> pair{heads[2], heads[0]};
      const auto pair_tokens =
          gufo::hip::QwenMtpGpuExecutor::ScoreTogether(pair, true);
      for (const std::size_t index : {std::size_t{2}, std::size_t{0}}) {
        const auto logits = heads[index]->CopyLastLogits();
        swapped[index].assign(logits.begin(), logits.end());
      }
      float worst = 0.0F;
      std::size_t same_tokens = 0;
      bool ok = pair_tokens[0] == shared_tokens[2] &&
                pair_tokens[1] == shared_tokens[0];
      for (std::size_t index = 0; index < 4; ++index) {
        ok = ok && together[index].size() == scored &&
             single[index].size() == scored;
        std::size_t best = 0;
        for (std::size_t i = 0; i < scored && ok; ++i) {
          worst =
              std::max(worst, std::abs(together[index][i] - single[index][i]));
          if (together[index][i] > together[index][best])
            best = i;
        }
        ok = ok && shared_tokens[index] ==
                       (whole ? static_cast<TokenId>(best) : ids[best]);
        if (index == 0 || index == 2) {
          ok = ok && std::memcmp(together[index].data(), swapped[index].data(),
                                 scored * sizeof(float)) == 0;
        }
        ok = ok && std::memcmp(together[index].data(), single[index].data(),
                               scored * sizeof(float)) == 0;
        same_tokens += shared_tokens[index] == single_tokens[index];
      }
      // On this LM head the shared pass equals the single-row pass exactly.
      ok = ok && worst == 0.0F && same_tokens == 4;
      std::cout << "shared,whole=" << whole << ",scored=" << scored
                << ",max_abs_vs_single=" << worst
                << ",tokens_equal_single=" << same_tokens << "/4,"
                << (ok ? "PASS" : "FAIL") << '\n';
      passed = passed && ok;
    }
    return passed ? 0 : 1;
  } catch (const std::exception& failure) {
    std::cerr << "qwen_mtp_draft_vocab_test: " << failure.what() << '\n';
    return 1;
  }
#else
  (void)argc;
  (void)argv;
  std::cout << "HIP disabled, skipping Qwen MTP draft vocabulary test.\n";
  return 77;
#endif
}
