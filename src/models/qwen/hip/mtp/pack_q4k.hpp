#ifndef GUFO_MODELS_QWEN_HIP_MTP_PACK_Q4K_HPP_
#define GUFO_MODELS_QWEN_HIP_MTP_PACK_Q4K_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip {
/// Each device ID selects a full Q8_0 row. cols is a positive multiple of 256.
void PackMtpQ4K(const void* q8, void* q4k, const std::uint32_t* ids,
                std::size_t rows, std::size_t cols, hipStream_t stream);
}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_MTP_PACK_Q4K_HPP_
