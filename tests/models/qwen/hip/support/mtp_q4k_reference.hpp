// Real-model companion of cpu/mtp_q4k_reference.py. Only the test process
// loads the independent ggml CPU teacher.
#ifndef GUFO_TESTS_MODELS_QWEN_HIP_SUPPORT_MTP_Q4K_REFERENCE_HPP_
#define GUFO_TESTS_MODELS_QWEN_HIP_SUPPORT_MTP_Q4K_REFERENCE_HPP_

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <thread>

#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace gufo::test {

class DraftQ4KReference {
public:
  explicit DraftQ4KReference(const hip::QwenMtpGpuModel& model)
      : width_(model.GetConfig().hidden_size) {
    const auto& head = model.GetWeights().output;
    const auto& draft = model.GetDraftVocab();
    if (draft.ids.empty() || head.type != core::GgmlType::kQ8_0 ||
        width_ % 256 != 0)
      return;
    if (draft.output.type != core::GgmlType::kQ4_K)
      throw std::runtime_error("compact output is not Q4_K");
    const char* library = std::getenv("GGML_REFERENCE_LIBRARY");
    ggml_.reset(
        dlopen(library ? library : "libggml-base.so", RTLD_NOW | RTLD_LOCAL));
    if (!ggml_)
      throw std::runtime_error(std::string("GGML_REFERENCE_LIBRARY: ") +
                               dlerror());
    const auto decode_q8 = Symbol<Decode>("dequantize_row_q8_0");
    const auto pack = Symbol<Pack>("quantize_row_q4_K_ref");
    decode_q4_ = Symbol<Decode>("dequantize_row_q4_K");

    const std::size_t src_stride = width_ / 32 * 34;
    stride_ = width_ / 256 * 144;
    std::vector<std::uint8_t> source(model.GetConfig().vocab_size * src_stride);
    HIP_CHECK(hipMemcpy(source.data(), head.data, source.size(),
                        hipMemcpyDeviceToHost));
    packed_.resize(draft.ids.size() * stride_);
    std::vector<std::jthread> workers;
    for (std::size_t worker = 0; worker < 8; ++worker) {
      workers.emplace_back([&, worker] {
        std::vector<float> row(width_);
        for (std::size_t i = worker; i < draft.ids.size(); i += 8) {
          decode_q8(source.data() + draft.ids[i] * src_stride, row.data(),
                    width_);
          pack(row.data(), packed_.data() + i * stride_, width_);
        }
      });
    }
    workers.clear();
    std::vector<std::uint8_t> actual(packed_.size());
    HIP_CHECK(hipMemcpy(actual.data(), draft.output.data, actual.size(),
                        hipMemcpyDeviceToHost));
    auto mismatch =
        std::mismatch(actual.begin(), actual.end(), packed_.begin());
    if (mismatch.first != actual.end()) {
      const auto offset =
          static_cast<std::size_t>(mismatch.first - actual.begin());
      throw std::runtime_error("Q4_K bytes differ: token=" +
                               std::to_string(draft.ids[offset / stride_]) +
                               ", byte=" + std::to_string(offset % stride_) +
                               ", GPU=" + std::to_string(*mismatch.first) +
                               ", CPU=" + std::to_string(*mismatch.second));
    }
    std::cout << "Q4_K CPU/GPU bytes=" << actual.size()
              << ", rows=" << draft.ids.size() << ", MATCH\n";
    device_ = DeviceBuffer<std::uint8_t>(packed_);
  }

  [[nodiscard]] bool Active() const { return !packed_.empty(); }

  // Reproduce the device reduction order on independently packed CPU weights
  // for the chain test's one-ULP probability and bitwise logit contracts.
  std::vector<float> DeviceLogits(std::span<const float> hidden) const {
    DeviceBuffer<float> input(hidden);
    DeviceBuffer<float> output(packed_.size() / stride_);
    hip::LaunchGEMV(device_.data(), core::GgmlType::kQ4_K, input.data(),
                    output.data(), output.size(), width_, nullptr,
                    models::qwen::QwenGemmMode::kHipMtp);
    return output.CopyToHost();
  }

  std::vector<double> CpuLogits(std::span<const float> hidden) const {
    std::vector<double> logits(packed_.size() / stride_);
    std::vector<float> weights(width_);
    for (std::size_t i = 0; i < logits.size(); ++i) {
      decode_q4_(packed_.data() + i * stride_, weights.data(), width_);
      double sum = 0;
      for (std::size_t j = 0; j < width_; ++j)
        sum += static_cast<double>(weights[j]) * hidden[j];
      logits[i] = sum;
    }
    return logits;
  }

private:
  using Decode = void (*)(const void*, float*, std::int64_t);
  using Pack = void (*)(const float*, void*, std::int64_t);
  template<typename F>
  F Symbol(const char* name) const {
    auto function = reinterpret_cast<F>(dlsym(ggml_.get(), name));
    if (!function)
      throw std::runtime_error(std::string("missing ggml reference: ") + name);
    return function;
  }
  struct Close {
    void operator()(void* ptr) const { dlclose(ptr); }
  };
  std::unique_ptr<void, Close> ggml_;
  Decode decode_q4_{};
  std::size_t width_, stride_{};
  std::vector<std::uint8_t> packed_;
  DeviceBuffer<std::uint8_t> device_;
};

}  // namespace gufo::test

#endif  // GUFO_TESTS_MODELS_QWEN_HIP_SUPPORT_MTP_Q4K_REFERENCE_HPP_
