#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

namespace {

constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kSharedKvHeads = 2;
constexpr std::uint32_t kHeadDim = 256;
constexpr std::size_t kWidth = static_cast<std::size_t>(kHeads) * kHeadDim;
constexpr std::size_t kRowScratch =
    gufo::hip::detail::DecodeAttentionScratchElements(kHeads, kHeadDim);
constexpr std::uint32_t kPairContext = 65538;

// Deterministic values in [-1, 1) with a wide spread of magnitudes, so the
// running maximum of the online softmax moves throughout a partition.
struct Generator {
  std::uint64_t state;
  float Next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const auto bits = static_cast<std::uint32_t>(state >> 40);
    return (static_cast<float>(bits) / 8388608.0F) - 1.0F;
  }
};

template<typename T>
T* DeviceAlloc(std::size_t count) {
  T* pointer = nullptr;
  HIP_CHECK(hipMalloc(&pointer, count * sizeof(T)));
  return pointer;
}

// One layer of token-major FP16 KV for `kv_heads` heads. Query head h of the
// shared geometry reads KV head h / 8; the unshared geometry stores that same
// head once per query head, which routes each query head through the
// independent one-head-per-workgroup kernel on identical operands.
std::vector<__half> BuildCache(std::uint32_t kv_heads, std::uint32_t context,
                               std::uint64_t seed) {
  std::vector<__half> shared(static_cast<std::size_t>(context) *
                             kSharedKvHeads * kHeadDim);
  Generator generator{seed};
  for (auto& value : shared) {
    const float magnitude = generator.Next();
    value = __float2half_rn(magnitude * magnitude * generator.Next() * 2.0F);
  }
  if (kv_heads == kSharedKvHeads) {
    return shared;
  }
  const std::uint32_t group = kHeads / kSharedKvHeads;
  std::vector<__half> expanded(static_cast<std::size_t>(context) * kv_heads *
                               kHeadDim);
  for (std::size_t token = 0; token < context; ++token) {
    for (std::uint32_t head = 0; head < kv_heads; ++head) {
      std::memcpy(&expanded[(token * kv_heads + head) * kHeadDim],
                  &shared[(token * kSharedKvHeads + head / group) * kHeadDim],
                  kHeadDim * sizeof(__half));
    }
  }
  return expanded;
}

struct Device {
  std::uint32_t kv_heads;
  std::uint32_t context;
  __half* keys;
  __half* values;
};

Device Upload(std::uint32_t kv_heads, std::uint32_t context) {
  const auto keys = BuildCache(kv_heads, context, 0x1234);
  const auto values = BuildCache(kv_heads, context, 0x9876);
  Device device{kv_heads, context, DeviceAlloc<__half>(keys.size()),
                DeviceAlloc<__half>(values.size())};
  HIP_CHECK(hipMemcpy(device.keys, keys.data(), keys.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(device.values, values.data(),
                      values.size() * sizeof(__half), hipMemcpyHostToDevice));
  return device;
}

std::vector<float> Run(const Device& device, const float* query,
                       const float* gate, float* output, float* scratch,
                       std::size_t scratch_elements, std::uint32_t start,
                       std::size_t rows) {
  gufo::hip::LaunchCausalDecodeAttention(
      query, gate, nullptr, nullptr, device.keys, device.values, output, 0,
      start, rows, device.context, kHeads, device.kv_heads, kHeadDim, nullptr,
      std::span<float>(scratch, scratch_elements));
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> host(rows * kWidth);
  HIP_CHECK(hipMemcpy(host.data(), output, host.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
  return host;
}

void CheckRow(std::string_view field, std::uint32_t length, std::size_t row,
              std::span<const float> actual, std::span<const float> reference) {
  if (std::memcmp(actual.data(), reference.data(), actual.size_bytes()) == 0) {
    return;
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (std::memcmp(&actual[i], &reference[i], sizeof(float)) != 0) {
      std::cerr << field << " differs at length " << length << ", row " << row
                << ", element " << i << "\n";
      std::abort();
    }
  }
}

// Compare the two-row operator with two scalar calls, each reading the same
// Q/K/V and ending at its own causal position. At multiples of 32 the extra
// token changes ceil(length / splits) and moves interior partition starts.
void TestPairMatchesScalar(const Device& device, const float* query,
                           const float* gate, float* output, float* scratch,
                           std::ofstream& dump) {
  constexpr std::uint32_t lengths[] = {126, 127, 128, 129,   511,   512,  513,
                                       543, 574, 607, 32768, 65536, 65537};
  std::vector<float> pair_scratch(2 * kRowScratch);
  std::vector<float> scalar_scratch(kRowScratch);
  for (const auto length : lengths) {
    HIP_CHECK(hipMemset(scratch, 0xa5, pair_scratch.size() * sizeof(float)));
    HIP_CHECK(hipMemset(output, 0xa5, 2 * kWidth * sizeof(float)));
    const auto pair = Run(device, query, gate, output, scratch,
                          pair_scratch.size(), length - 1, 2);
    HIP_CHECK(hipMemcpy(pair_scratch.data(), scratch,
                        pair_scratch.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    for (std::size_t row = 0; row < 2; ++row) {
      HIP_CHECK(hipMemset(scratch, 0x5a, kRowScratch * sizeof(float)));
      HIP_CHECK(hipMemset(output, 0x5a, kWidth * sizeof(float)));
      const auto scalar =
          Run(device, query + row * kWidth, gate + row * kWidth, output,
              scratch, kRowScratch, length - 1 + row, 1);
      const auto actual = std::span(pair).subspan(row * kWidth, kWidth);
      CheckRow("Attention output", length, row, actual, scalar);
      if (dump.is_open()) {
        dump.write(reinterpret_cast<const char*>(actual.data()),
                   actual.size_bytes());
      }
      constexpr auto threshold =
          gufo::hip::detail::kSplitKDecodeAttentionMinContext;
      if (length + row < threshold) {
        continue;
      }
      // When the pair straddles the split-K threshold the fallback submits
      // each row separately and writes the second row into the first slot.
      const auto slot = length < threshold ? 0 : row;
      HIP_CHECK(hipMemcpy(scalar_scratch.data(), scratch,
                          kRowScratch * sizeof(float), hipMemcpyDeviceToHost));
      const auto partials =
          std::span(pair_scratch).subspan(slot * kRowScratch, kRowScratch);
      CheckRow("Split-K scratch", length, row, partials, scalar_scratch);
      if (dump.is_open()) {
        dump.write(reinterpret_cast<const char*>(partials.data()),
                   partials.size_bytes());
      }
    }
  }
  std::cout << "Two-row outputs and split-K partials match scalar attention at "
            << std::size(lengths) << " causal lengths through 64K\n";
}

// Sixteen query heads over two KV heads must reproduce, bit for bit, the
// kernel that gives every query head its own workgroup and cache stream.
void TestSharedGroupMatchesIndependentHeads(std::ofstream& dump) {
  constexpr std::uint32_t max_start = 33001;
  constexpr std::size_t max_rows = 3;
  constexpr std::uint32_t context = max_start + max_rows + 8;
  constexpr std::uint32_t starts[] = {127,  510,  511,   512,   513,
                                      1000, 4097, 16383, 20011, max_start};

  const Device shared = Upload(kSharedKvHeads, kPairContext);
  const Device independent = Upload(kHeads, context);

  std::vector<float> host_query(max_rows * kWidth),
      host_gate(max_rows * kWidth);
  Generator generator{0x5555};
  for (auto& value : host_query) {
    value = generator.Next() * 3.0F;
  }
  for (auto& value : host_gate) {
    value = generator.Next() * 2.0F;
  }
  auto* query = DeviceAlloc<float>(host_query.size());
  auto* gate = DeviceAlloc<float>(host_gate.size());
  auto* output = DeviceAlloc<float>(max_rows * kWidth);
  const std::size_t scratch_elements = max_rows * kRowScratch;
  auto* scratch = DeviceAlloc<float>(scratch_elements);
  HIP_CHECK(hipMemcpy(query, host_query.data(),
                      host_query.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(gate, host_gate.data(), host_gate.size() * sizeof(float),
                      hipMemcpyHostToDevice));

  for (const std::uint32_t start : starts) {
    for (std::size_t rows = 1; rows <= max_rows; ++rows) {
      const auto candidate = Run(shared, query, gate, output, scratch,
                                 scratch_elements, start, rows);
      const auto reference = Run(independent, query, gate, output, scratch,
                                 scratch_elements, start, rows);
      bool nonzero = false;
      for (const float value : candidate) {
        nonzero = nonzero || value != 0.0F;
      }
      if (!nonzero || std::memcmp(candidate.data(), reference.data(),
                                  candidate.size() * sizeof(float)) != 0) {
        std::size_t first = 0;
        while (first < candidate.size() &&
               std::memcmp(&candidate[first], &reference[first],
                           sizeof(float)) == 0) {
          ++first;
        }
        std::cerr << "Shared eight-head attention differs at start " << start
                  << " rows " << rows << " element " << first << "\n";
        std::abort();
      }
    }
  }
  std::cout << "Sixteen-over-two decode attention is bit-identical to "
               "independent heads for "
            << std::size(starts) << " positions x " << max_rows << " rows\n";
  TestPairMatchesScalar(shared, query, gate, output, scratch, dump);
  for (void* pointer :
       {static_cast<void*>(shared.keys), static_cast<void*>(shared.values),
        static_cast<void*>(independent.keys),
        static_cast<void*>(independent.values), static_cast<void*>(query),
        static_cast<void*>(gate), static_cast<void*>(output),
        static_cast<void*>(scratch)}) {
    HIP_CHECK(hipFree(pointer));
  }
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen 16-over-2 decode attention ops test");
  if (device_status != gufo::test::kHipTestSuccess) {
    return device_status;
  }
  std::ofstream dump;
  if (argc == 3 && std::string_view(argv[1]) == "--dump-pairs") {
    dump.exceptions(std::ios::failbit | std::ios::badbit);
    dump.open(argv[2], std::ios::binary);
  } else if (argc != 1) {
    std::cerr << "Usage: " << argv[0] << " [--dump-pairs FILE]\n";
    return 1;
  }
  TestSharedGroupMatchesIndependentHeads(dump);
  if (dump.is_open()) {
    dump.close();
  }
  std::cout << "Qwen 16-over-2 decode attention ops test passed on gfx1151.\n";
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen 16-over-2 decode attention ops "
               "test.\n";
  return 77;
#endif
}
