#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/kernels/attention_decode_split_k.hpp"
#include "src/models/qwen/hip/kernels/attention_decode_verify_wave64.hpp"

namespace gufo::hip::detail {
namespace {

// Split-K partials in wave64: two KV heads and their HeadsPerKv query heads
// each, sixteen lanes per head, four heads per wave; 192 threads per block for
// six heads per KV head and 256 for eight. The per-head arithmetic and scratch
// layout are SplitKAttentionHead's, as in
// QwenDecodeSplitKAttentionHalfPartialsKernel<6, 16>; the score tree
// runs on DPP row exchanges because a 16-lane head is one DPP row.
template<unsigned HeadsPerKv, unsigned RowsPerBlock = 1>
__launch_bounds__(HeadsPerKv * 32) __global__
    void QwenVerifySplitKAttentionHalfPartialsWave64Kernel(
        const float* __restrict__ q, const __half* __restrict__ k_cache,
        const __half* __restrict__ v_cache, float* __restrict__ scratch,
        std::uint32_t layer_idx, std::uint32_t pos, std::uint32_t max_context,
        std::uint32_t num_heads, std::uint32_t num_kv_heads,
        std::uint32_t split_count) {
  constexpr std::uint32_t lanes = 16;
  // Mixed-precision FMAs take the fp16 cache operands directly instead of
  // converting first (see DotHalf4); the products are unchanged.
  using Head = SplitKAttentionHead<lanes, true>;
  constexpr std::uint32_t head_dim = Head::kHeadDim;
  constexpr std::uint32_t heads_per_kv = HeadsPerKv;
  // The group8 block assigns its four waves to two KV heads of a single
  // row, or to one KV head shared by two consecutive verification rows.
  static_assert(RowsPerBlock == 1 || (RowsPerBlock == 2 && HeadsPerKv == 8));
  constexpr std::uint32_t kv_heads_per_block = 2 / RowsPerBlock;
  constexpr std::uint32_t heads_per_block = heads_per_kv * kv_heads_per_block;
  constexpr unsigned tile = 4 * RowsPerBlock;

  constexpr unsigned threads_per_row = heads_per_block * lanes;
  const unsigned row_in_block =
      RowsPerBlock == 1 ? 0 : threadIdx.x / threads_per_row;
  const std::size_t row = blockIdx.y * RowsPerBlock + row_in_block;
  q += row * num_heads * head_dim;
  scratch += row * num_heads * kSplitKDecodeAttentionMaxSplits * (head_dim + 2);
  pos += blockIdx.y * RowsPerBlock;

  const std::uint32_t local_head =
      (threadIdx.x - row_in_block * threads_per_row) / lanes;
  const std::uint32_t head = blockIdx.x * heads_per_block + local_head;
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t lane = threadIdx.x % lanes;
  if (head >= num_heads || split >= split_count) {
    return;
  }

  const std::uint32_t local_kv = local_head / heads_per_kv;
  const auto* query = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(head) * head_dim));
  const std::size_t kv_width =
      static_cast<std::size_t>(num_kv_heads) * head_dim;
  // Consecutive KV heads are adjacent inside every token row.
  const std::size_t cache_block_offset =
      (static_cast<std::size_t>(layer_idx) * max_context * kv_width) +
      (static_cast<std::size_t>(blockIdx.x) * kv_heads_per_block * head_dim);
  const auto first = SplitKDecodePartition(pos, split, split_count);
  const auto last =
      SplitKDecodePartition(pos + RowsPerBlock - 1, split, split_count);
  const auto partition = row_in_block == 0 ? first : last;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  Head state;
  state.LoadQuery(query, lane);
  const auto accumulate = [&](const __half* key, const __half* value) {
    const float score = RowSumDpp(state.Partial(key, lane)) * scale;
    state.Accumulate(score, value, lane);
  };

  // Stage the union of the two rows' partitions. Their starts can differ
  // when the extra token increases ceil(sequence_length / split_count).
  __shared__ __align__(16) __half keys[kv_heads_per_block][tile][head_dim];
  __shared__ __align__(16) __half values[kv_heads_per_block][tile][head_dim];
  constexpr unsigned vectors_per_token = kv_heads_per_block * head_dim / 8;
  const auto token_stride = static_cast<std::uint32_t>(kv_width);
  for (std::size_t begin = first.begin; begin < last.end; begin += tile) {
    const unsigned count =
        static_cast<unsigned>(min(std::size_t{tile}, last.end - begin));
    // Tiles are consecutive tokens: one wave-uniform base per tile keeps
    // each thread's offset at 32 bits.
    const std::size_t tile_offset = cache_block_offset + begin * kv_width;
    const __half* key_tile = k_cache + tile_offset;
    const __half* value_tile = v_cache + tile_offset;
    for (unsigned vector = threadIdx.x; vector < count * vectors_per_token;
         vector += threads_per_row * RowsPerBlock) {
      const unsigned token = vector / vectors_per_token;
      const unsigned element = (vector % vectors_per_token) * 8;
      const std::uint32_t offset = token * token_stride + element;
      __half* key_slot = keys[element / head_dim][token] + (element % head_dim);
      __half* value_slot =
          values[element / head_dim][token] + (element % head_dim);
      *reinterpret_cast<uint4*>(key_slot) =
          *reinterpret_cast<const uint4*>(key_tile + offset);
      *reinterpret_cast<uint4*>(value_slot) =
          *reinterpret_cast<const uint4*>(value_tile + offset);
    }
    __syncthreads();
    unsigned from = 0, to = count;
    if constexpr (RowsPerBlock == 2) {
      if (begin < partition.begin)
        from = static_cast<unsigned>(
            min(std::size_t{count}, partition.begin - begin));
      to = begin < partition.end
               ? static_cast<unsigned>(
                     min(std::size_t{count}, partition.end - begin))
               : 0;
    }
#pragma unroll 1
    for (unsigned token = from; token < to; ++token) {
      accumulate(keys[local_kv][token], values[local_kv][token]);
    }
    __syncthreads();
  }
  state.Store(scratch, num_heads, head, split, lane);
}

}  // namespace

void LaunchVerifySplitKAttentionHalfPartialsWave64(
    const float* q, const __half* k_cache, const __half* v_cache,
    float* scratch, std::uint32_t layer_idx, std::uint32_t start_pos,
    unsigned rows, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t splits, hipStream_t stream) {
  assert(num_kv_heads % 2 == 0 && "wave64 verification pairs KV heads");
  const dim3 grid(num_kv_heads / 2, rows, splits);
  if (num_heads == 6 * num_kv_heads) {
    QwenVerifySplitKAttentionHalfPartialsWave64Kernel<6>
        <<<grid, 192, 0, stream>>>(q, k_cache, v_cache, scratch, layer_idx,
                                   start_pos, max_context, num_heads,
                                   num_kv_heads, splits);
  } else if (rows == 2 && num_heads == 16 && num_kv_heads == 2) {
    QwenVerifySplitKAttentionHalfPartialsWave64Kernel<8, 2>
        <<<dim3(num_kv_heads, 1, splits), 256, 0, stream>>>(
            q, k_cache, v_cache, scratch, layer_idx, start_pos, max_context,
            num_heads, num_kv_heads, splits);
  } else {
    assert(num_heads == 8 * num_kv_heads && "six or eight heads per KV head");
    QwenVerifySplitKAttentionHalfPartialsWave64Kernel<8>
        <<<grid, 256, 0, stream>>>(q, k_cache, v_cache, scratch, layer_idx,
                                   start_pos, max_context, num_heads,
                                   num_kv_heads, splits);
  }
}

}  // namespace gufo::hip::detail
#endif  // defined(ENGINE_ENABLE_HIP)
