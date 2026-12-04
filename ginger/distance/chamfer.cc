// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ginger/distance/chamfer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/prefetch.h"
#include "absl/log/absl_check.h"
#include "absl/types/span.h"
#include "ginger/types.h"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "ginger/distance/chamfer.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

#ifndef GINGER_DISTANCE_CHAMFER_CC_
#define GINGER_DISTANCE_CHAMFER_CC_

namespace ginger {
constexpr size_t kBlockSize = 16;
constexpr size_t kBlockSize8 = 8;

namespace {
absl::Span<const float> DocSpan(const ChamferDataset& dataset,
                                GingerNodeId id) {
  const float* begin =
      static_cast<const float*>(dataset.tokens()[dataset.doc_offsets()[id]]);
  const float* end = static_cast<const float*>(
      dataset.tokens()[dataset.doc_offsets()[id + 1]]);
  return absl::MakeConstSpan(begin, end);
}
}  // namespace
}  // namespace ginger

#endif  // GINGER_DISTANCE_CHAMFER_CC_

HWY_BEFORE_NAMESPACE();
#include "ginger/turboquant/simd/vec_group-inl.h"
namespace ginger {
namespace HWY_NAMESPACE {

namespace {

namespace hn = hwy::HWY_NAMESPACE;
using HWY_NAMESPACE::ForIndex;

// Extend VEC_GROUP to 16 vectors.
#define VEC_GROUP_DEFINE_16(tag, name) \
  VEC_GROUP_DEFINE(tag, name##_lo);    \
  VEC_GROUP_DEFINE(tag, name##_hi)

#define VEC_GROUP_ACCESSOR_16(name)                                   \
  [&](auto _vg_idx) -> auto& {                                        \
    constexpr size_t _i = decltype(_vg_idx)::value;                   \
    static_assert(_i < 16, "Index out of range for 16-vector group"); \
    auto _acc_lo = VEC_GROUP_ACCESSOR(name##_lo);                     \
    auto _acc_hi = VEC_GROUP_ACCESSOR(name##_hi);                     \
    if constexpr (_i < 8)                                             \
      return _acc_lo(std::integral_constant<size_t, _i>{});           \
    else                                                              \
      return _acc_hi(std::integral_constant<size_t, _i - 8>{});       \
  }

// Computes query-document dot products for a tile of (NumBlocks x NumQueries)
// candidate/query pairs and writes the per-query max-over-lanes into
// out_scores (if kQ2D) and merges the per-token max-over-queries into
// out_d2q_max (if kD2Q).
//
// Each "block" is a BlockSize x dim matrix of document token embeddings
// stored in transposed layout (b_ptrs[b] points to BlockSize floats for
// each of the dim dimensions in turn).
//
// out_scores layout: out_scores[b * nq + (q_tile_start + q)] is the max dot
// product between query q and any token in block b.
//
// out_d2q_max layout: out_d2q_max[b * BlockSize + t] is the max dot product
// between token t of block b and any query scored so far.
//
// Instantiated with BlockSize=kBlockSize (16) for full blocks and
// BlockSize=kBlockSize8 (8) for micro-blocks.
template <size_t NumBlocks, size_t NumQueries, size_t BlockSize, bool kQ2D,
          bool kD2Q, class D>
HWY_INLINE void ScoreTransposedTile(D d_tag, absl::Span<const float> query,
                                    size_t dimensions,
                                    const float* const* HWY_RESTRICT block_ptrs,
                                    size_t query_tile_start,
                                    float* HWY_RESTRICT out_scores,
                                    float* HWY_RESTRICT out_d2q_max) {
  static_assert(NumBlocks <= 4 && NumQueries <= 4,
                "Tile dimensions must be <= 4");
  const size_t num_queries = query.size() / dimensions;
  const float* HWY_RESTRICT queries_ptr = query.data();
  const size_t lanes = hn::Lanes(d_tag);
  const auto neg_inf = hn::Set(d_tag, -std::numeric_limits<float>::infinity());

  // max_dot[b][q] = max over all token positions of dot(query_q, doc_token).
  // Indexed as b * NumQueries + q, reduced across SIMD lanes at the end.
  VEC_GROUP_DEFINE_16(d_tag, max_dot);
  auto MaxDot = VEC_GROUP_ACCESSOR_16(max_dot);
  ForIndex<NumBlocks * NumQueries>([&](auto i)
                                       HWY_ATTR { MaxDot(i) = neg_inf; });

  // Outer loop: SIMD-width-sized slices of the BlockSize token dimension.
  for (size_t token_slice_start = 0; token_slice_start < BlockSize;
       token_slice_start += lanes) {
    // Accumulate dot products for this lane slice over all embedding dims.
    VEC_GROUP_DEFINE_16(d_tag, dot);
    auto Dot = VEC_GROUP_ACCESSOR_16(dot);
    ForIndex<NumBlocks * NumQueries>(
        [&](auto i) HWY_ATTR { Dot(i) = hn::Zero(d_tag); });

    for (size_t dim_idx = 0; dim_idx < dimensions; ++dim_idx) {
      // Broadcast each query's dim_idx-th embedding scalar across all lanes.
      VEC_GROUP_DEFINE(d_tag, q_scalars);
      auto Q = VEC_GROUP_ACCESSOR(q_scalars);
      ForIndex<NumQueries>([&](auto q) HWY_ATTR {
        Q(q) = hn::Set(
            d_tag,
            queries_ptr[(query_tile_start + q.value) * dimensions + dim_idx]);
      });

      // Load BlockSize document token values at embedding dim dim_idx.
      VEC_GROUP_DEFINE(d_tag, doc_slice);
      auto B = VEC_GROUP_ACCESSOR(doc_slice);
      ForIndex<NumBlocks>([&](auto b) HWY_ATTR {
        B(b) = hn::LoadU(d_tag, block_ptrs[b.value] + dim_idx * BlockSize +
                                    token_slice_start);
      });

      // FMA: dot[b][q] += Q[q] * B[b]  for all (b, q) pairs.
      ForIndex<NumBlocks>([&](auto b) HWY_ATTR {
        ForIndex<NumQueries>([&](auto q) HWY_ATTR {
          constexpr size_t i = b.value * NumQueries + q.value;
          Dot(std::integral_constant<size_t, i>{}) =
              hn::MulAdd(Q(q), B(b), Dot(std::integral_constant<size_t, i>{}));
        });
      });
    }

    if constexpr (kQ2D) {
      ForIndex<NumBlocks * NumQueries>(
          [&](auto i) HWY_ATTR { MaxDot(i) = hn::Max(MaxDot(i), Dot(i)); });
    }
    if constexpr (kD2Q) {
      ForIndex<NumBlocks>([&](auto b) HWY_ATTR {
        float* d2q_ptr = out_d2q_max + b.value * BlockSize + token_slice_start;
        auto d2q_max = hn::LoadU(d_tag, d2q_ptr);
        ForIndex<NumQueries>([&](auto q) HWY_ATTR {
          constexpr size_t i = b.value * NumQueries + q.value;
          d2q_max = hn::Max(d2q_max, Dot(std::integral_constant<size_t, i>{}));
        });
        hn::StoreU(d2q_max, d_tag, d2q_ptr);
      });
    }
  }

  // Reduce across SIMD lanes and write results.
  if constexpr (kQ2D) {
    ForIndex<NumBlocks>([&](auto b) HWY_ATTR {
      ForIndex<NumQueries>([&](auto q) HWY_ATTR {
        constexpr size_t i = b.value * NumQueries + q.value;
        out_scores[b.value * num_queries + (query_tile_start + q.value)] =
            hn::ReduceMax(d_tag, MaxDot(std::integral_constant<size_t, i>{}));
      });
    });
  }
}

// Iterates over query tiles of size 4 and 1 to cover all num_queries.
template <size_t NumBlocks, size_t BlockSize, bool kQ2D, bool kD2Q, class D>
HWY_INLINE void ScoreBlocks(D d_tag, absl::Span<const float> query,
                            size_t dimensions,
                            const float* const* HWY_RESTRICT block_ptrs,
                            float* HWY_RESTRICT out_scores,
                            float* HWY_RESTRICT out_d2q_max) {
  const size_t num_queries = query.size() / dimensions;
  size_t query_idx = 0;
  for (; query_idx + 4 <= num_queries; query_idx += 4) {
    ScoreTransposedTile<NumBlocks, 4, BlockSize, kQ2D, kD2Q>(
        d_tag, query, dimensions, block_ptrs, query_idx, out_scores,
        out_d2q_max);
  }
  for (; query_idx < num_queries; ++query_idx) {
    ScoreTransposedTile<NumBlocks, 1, BlockSize, kQ2D, kD2Q>(
        d_tag, query, dimensions, block_ptrs, query_idx, out_scores,
        out_d2q_max);
  }
}

// Resolves the NumBlocks template from the runtime num_blocks value (1..4).
template <size_t BlockSize, bool kQ2D, bool kD2Q, class D>
HWY_INLINE void ScoreBlocksDispatch(size_t num_blocks, D d_tag,
                                    absl::Span<const float> query,
                                    size_t dimensions,
                                    const float* const* HWY_RESTRICT block_ptrs,
                                    float* HWY_RESTRICT out_scores,
                                    float* HWY_RESTRICT out_d2q_max) {
  switch (num_blocks) {
    case 4:
      return ScoreBlocks<4, BlockSize, kQ2D, kD2Q>(
          d_tag, query, dimensions, block_ptrs, out_scores, out_d2q_max);
    case 3:
      return ScoreBlocks<3, BlockSize, kQ2D, kD2Q>(
          d_tag, query, dimensions, block_ptrs, out_scores, out_d2q_max);
    case 2:
      return ScoreBlocks<2, BlockSize, kQ2D, kD2Q>(
          d_tag, query, dimensions, block_ptrs, out_scores, out_d2q_max);
    default:
      return ScoreBlocks<1, BlockSize, kQ2D, kD2Q>(
          d_tag, query, dimensions, block_ptrs, out_scores, out_d2q_max);
  }
}

// Batched horizontal reduction of 4 full-width accumulator vectors into a
// single quarter-width SIMD register containing the 4 scalar sums.
// Requires >= 16 lanes (AVX-512) so that quarter-width has 4 lanes.
//
// Reduction tree:
//   Step 1 (Fold in half):       h_i = LowerHalf(v_i) + UpperHalf(v_i)
//   Step 2 (Fold to quarter):    q_i = LowerHalf(h_i) + UpperHalf(h_i)
//   Step 3 (Interleave & Add):   s01 = InterleaveLo/Hi(q0, q1) -> add
//                                s23 = InterleaveLo/Hi(q2, q3) -> add
//   Step 4 (Final Packing):      res = InterleaveLo(s01, s23) +
//                                      InterleaveHi(s01, s23)
//
// Result: Lane indices [0, 1, 2, 3] hold sum(v0), sum(v2), sum(v1), sum(v3).
// (Permuted channel order is unpacked explicitly in ScoreTileRowMajor4.)
template <class D, class DH, class DQ>
HWY_INLINE hn::Vec<DQ> Reduce4Vectors(D d_tag, DH dh, DQ dq, hn::Vec<D> sum0,
                                      hn::Vec<D> sum1, hn::Vec<D> sum2,
                                      hn::Vec<D> sum3) {
  auto h0 = hn::Add(hn::LowerHalf(dh, sum0), hn::UpperHalf(dh, sum0));
  auto h1 = hn::Add(hn::LowerHalf(dh, sum1), hn::UpperHalf(dh, sum1));
  auto h2 = hn::Add(hn::LowerHalf(dh, sum2), hn::UpperHalf(dh, sum2));
  auto h3 = hn::Add(hn::LowerHalf(dh, sum3), hn::UpperHalf(dh, sum3));

  auto q0 = hn::Add(hn::LowerHalf(dq, h0), hn::UpperHalf(dq, h0));
  auto q1 = hn::Add(hn::LowerHalf(dq, h1), hn::UpperHalf(dq, h1));
  auto q2 = hn::Add(hn::LowerHalf(dq, h2), hn::UpperHalf(dq, h2));
  auto q3 = hn::Add(hn::LowerHalf(dq, h3), hn::UpperHalf(dq, h3));

  auto s01 =
      hn::Add(hn::InterleaveLower(dq, q0, q1), hn::InterleaveUpper(dq, q0, q1));
  auto s23 =
      hn::Add(hn::InterleaveLower(dq, q2, q3), hn::InterleaveUpper(dq, q2, q3));

  auto lo = hn::InterleaveLower(dq, s01, s23);
  auto hi = hn::InterleaveUpper(dq, s01, s23);
  return hn::Add(lo, hi);
}

// Scores all doc tokens against a single query using SIMD dot products.
// Maintains a running max over all token dot products in out_max[0] (if kQ2D)
// and a running max over queries per doc token in out_d2q_max (if kD2Q).
template <bool kQ2D, bool kD2Q, class D>
HWY_INLINE void ScoreTileRowMajor1(D d_tag, const float* HWY_RESTRICT query_ptr,
                                   size_t dimensions,
                                   absl::Span<const float> doc,
                                   float* HWY_RESTRICT out_max,
                                   float* HWY_RESTRICT out_d2q_max) {
  const size_t num_doc_tokens = doc.size() / dimensions;
  const float* HWY_RESTRICT doc_ptr = doc.data();
  const size_t lanes = hn::Lanes(d_tag);
  float max_score = kQ2D ? out_max[0] : 0.0f;

  for (size_t doc_token_idx = 0; doc_token_idx < num_doc_tokens;
       ++doc_token_idx) {
    const float* doc_tok = doc_ptr + doc_token_idx * dimensions;
    hn::Vec<D> sum0 = hn::Zero(d_tag);
    size_t dim_idx = 0;
    for (; dim_idx + lanes <= dimensions; dim_idx += lanes) {
      sum0 = hn::MulAdd(hn::LoadU(d_tag, query_ptr + dim_idx),
                        hn::LoadU(d_tag, doc_tok + dim_idx), sum0);
    }
    float dot0 = hn::ReduceSum(d_tag, sum0);
    for (; dim_idx < dimensions; ++dim_idx) {
      dot0 += query_ptr[dim_idx] * doc_tok[dim_idx];
    }
    max_score = std::max(max_score, dot0);
    if constexpr (kD2Q) {
      out_d2q_max[doc_token_idx] = std::max(out_d2q_max[doc_token_idx], dot0);
    }
  }
  if constexpr (kQ2D) out_max[0] = max_score;
}

// Scores doc tokens against 4 queries simultaneously. Updates
// out_max[0..3] with the maximum dot product per query (if kQ2D) and
// out_d2q_max with the maximum dot product per doc token (if kD2Q). Uses a
// 4-query x 4-doc GEMM tile for the inner loop to maximize FMA throughput, then
// falls back to 1-doc-at-a-time for the 0..3 remainder.
//
// When SIMD width >= 16 lanes (AVX-512), uses Reduce4Vectors for batched
// horizontal reduction (4 reductions in ~12 instructions instead of 16
// individual ReduceSum calls). Falls through to ScoreTileRowMajor1 on
// narrower targets (NEON, SSE, AVX2).
template <bool kQ2D, bool kD2Q, class D>
HWY_INLINE void ScoreTileRowMajor4(D d_tag,
                                   const float* HWY_RESTRICT queries_ptr,
                                   size_t dimensions,
                                   absl::Span<const float> doc,
                                   float* HWY_RESTRICT out_max,
                                   float* HWY_RESTRICT out_d2q_max) {
  const size_t num_doc_tokens = doc.size() / dimensions;
  const float* HWY_RESTRICT doc_ptr = doc.data();
  const size_t lanes = hn::Lanes(d_tag);
  const float* HWY_RESTRICT query_ptrs[4] = {
      queries_ptr + 0 * dimensions,
      queries_ptr + 1 * dimensions,
      queries_ptr + 2 * dimensions,
      queries_ptr + 3 * dimensions,
  };

  if (lanes == 16 && (dimensions % lanes == 0)) {
    const hn::Half<D> dh;
    const hn::Half<decltype(dh)> dq;
    auto max_perm = hn::Set(dq, -std::numeric_limits<float>::infinity());

    size_t doc_token_idx = 0;
    // Process 4 doc tokens at a time via 4 queries x 4 doc tokens GEMM tile.
    for (; doc_token_idx + 4 <= num_doc_tokens; doc_token_idx += 4) {
      const float* HWY_RESTRICT doc_ptrs[4] = {
          doc_ptr + (doc_token_idx + 0) * dimensions,
          doc_ptr + (doc_token_idx + 1) * dimensions,
          doc_ptr + (doc_token_idx + 2) * dimensions,
          doc_ptr + (doc_token_idx + 3) * dimensions,
      };

      VEC_GROUP_DEFINE_16(d_tag, acc);
      auto Acc = VEC_GROUP_ACCESSOR_16(acc);
      ForIndex<16>([&](auto i) HWY_ATTR { Acc(i) = hn::Zero(d_tag); });

      for (size_t dim_idx = 0; dim_idx < dimensions; dim_idx += lanes) {
        VEC_GROUP_DEFINE(d_tag, q_v);
        auto Q = VEC_GROUP_ACCESSOR(q_v);
        ForIndex<4>([&](auto q) HWY_ATTR {
          Q(q) = hn::LoadU(d_tag, query_ptrs[q.value] + dim_idx);
        });

        VEC_GROUP_DEFINE(d_tag, d_v);
        auto D_vec = VEC_GROUP_ACCESSOR(d_v);
        ForIndex<4>([&](auto d) HWY_ATTR {
          D_vec(d) = hn::LoadU(d_tag, doc_ptrs[d.value] + dim_idx);
        });

        ForIndex<4>([&](auto d) HWY_ATTR {
          ForIndex<4>([&](auto q) HWY_ATTR {
            constexpr size_t i = d.value * 4 + q.value;
            Acc(std::integral_constant<size_t, i>{}) = hn::MulAdd(
                Q(q), D_vec(d), Acc(std::integral_constant<size_t, i>{}));
          });
        });
      }

      ForIndex<4>([&](auto d) HWY_ATTR {
        constexpr size_t base = d.value * 4;
        auto dots = Reduce4Vectors(
            d_tag, dh, dq, Acc(std::integral_constant<size_t, base + 0>{}),
            Acc(std::integral_constant<size_t, base + 1>{}),
            Acc(std::integral_constant<size_t, base + 2>{}),
            Acc(std::integral_constant<size_t, base + 3>{}));
        max_perm = hn::Max(max_perm, dots);
        if constexpr (kD2Q) {
          float& d2q_max = out_d2q_max[doc_token_idx + d.value];
          d2q_max = std::max(d2q_max, hn::ReduceMax(dq, dots));
        }
      });
    }

    // Trailing 0..3 doc tokens.
    for (; doc_token_idx < num_doc_tokens; ++doc_token_idx) {
      const float* doc_tok = doc_ptr + doc_token_idx * dimensions;
      VEC_GROUP_DEFINE(d_tag, sum_v);
      auto Sum = VEC_GROUP_ACCESSOR(sum_v);
      ForIndex<4>([&](auto q) HWY_ATTR { Sum(q) = hn::Zero(d_tag); });

      for (size_t dim_idx = 0; dim_idx < dimensions; dim_idx += lanes) {
        const hn::Vec<D> d0 = hn::LoadU(d_tag, doc_tok + dim_idx);
        ForIndex<4>([&](auto q) HWY_ATTR {
          Sum(q) = hn::MulAdd(hn::LoadU(d_tag, query_ptrs[q.value] + dim_idx),
                              d0, Sum(q));
        });
      }

      auto dots = Reduce4Vectors(d_tag, dh, dq,
                                 Sum(std::integral_constant<size_t, 0>{}),
                                 Sum(std::integral_constant<size_t, 1>{}),
                                 Sum(std::integral_constant<size_t, 2>{}),
                                 Sum(std::integral_constant<size_t, 3>{}));
      max_perm = hn::Max(max_perm, dots);
      if constexpr (kD2Q) {
        out_d2q_max[doc_token_idx] =
            std::max(out_d2q_max[doc_token_idx], hn::ReduceMax(dq, dots));
      }
    }

    if constexpr (kQ2D) {
      alignas(16) float max_buf[4];
      hn::StoreU(max_perm, dq, max_buf);
      // Reduce4Vectors yields horizontal sums in permuted channel order [0, 2,
      // 1, 3].
      out_max[0] = std::max(out_max[0], max_buf[0]);  // Query 0
      out_max[1] = std::max(out_max[1], max_buf[2]);  // Query 1
      out_max[2] = std::max(out_max[2], max_buf[1]);  // Query 2
      out_max[3] = std::max(out_max[3], max_buf[3]);  // Query 3
    }
    return;
  }

  // Fallback for smaller vector widths or non-multiple dimensions.
  for (size_t q = 0; q < 4; ++q) {
    ScoreTileRowMajor1<kQ2D, kD2Q>(d_tag, query_ptrs[q], dimensions, doc,
                                   kQ2D ? out_max + q : nullptr, out_d2q_max);
  }
}

// Scores fewer than kBlockSize8 row-major doc tokens against all queries and
// returns the sum over doc tokens of the max dot product with any query (if
// kD2Q).
template <bool kQ2D, bool kD2Q, class D>
HWY_INLINE float ScoreRowMajorBlocks(D d_tag, absl::Span<const float> query,
                                     size_t dimensions,
                                     absl::Span<const float> doc,
                                     float* HWY_RESTRICT out_max) {
  const size_t num_queries = query.size() / dimensions;
  const float* HWY_RESTRICT queries_ptr = query.data();
  const size_t num_doc_tokens = doc.size() / dimensions;
  ABSL_DCHECK_LT(num_doc_tokens, kBlockSize8);
  float d2q_max[kBlockSize8];
  if constexpr (kD2Q) {
    std::fill_n(d2q_max, num_doc_tokens,
                -std::numeric_limits<float>::infinity());
  }
  size_t query_idx = 0;
  for (; query_idx + 4 <= num_queries; query_idx += 4) {
    ScoreTileRowMajor4<kQ2D, kD2Q>(
        d_tag, queries_ptr + query_idx * dimensions, dimensions, doc,
        kQ2D ? out_max + query_idx : nullptr, d2q_max);
  }
  for (; query_idx < num_queries; ++query_idx) {
    ScoreTileRowMajor1<kQ2D, kD2Q>(
        d_tag, queries_ptr + query_idx * dimensions, dimensions, doc,
        kQ2D ? out_max + query_idx : nullptr, d2q_max);
  }
  if constexpr (kD2Q) {
    return std::accumulate(d2q_max, d2q_max + num_doc_tokens, 0.0f);
  }
  return 0.0f;
}

HWY_INLINE float AverageSimilarity(const float* HWY_RESTRICT scores,
                                   size_t num_queries, float inv_num_queries) {
  float total = 0.0f;
  for (size_t query_idx = 0; query_idx < num_queries; ++query_idx) {
    total += scores[query_idx];
  }
  return total * inv_num_queries;
}

HWY_INLINE void MergeScores(float* HWY_RESTRICT accumulated_max_scores,
                            const float* HWY_RESTRICT new_scores,
                            size_t num_queries) {
  for (size_t query_idx = 0; query_idx < num_queries; ++query_idx) {
    accumulated_max_scores[query_idx] =
        std::max(accumulated_max_scores[query_idx], new_scores[query_idx]);
  }
}

// Issues cache prefetches across a document's token storage.
HWY_INLINE void PrefetchCandidate(const ChamferDataset& dataset,
                                  GingerNodeId id, size_t block_stride) {
  absl::Span<const float> doc = DocSpan(dataset, id);
  for (const float* ptr = doc.begin(); ptr < doc.end(); ptr += block_stride) {
    absl::PrefetchToLocalCache(ptr);
  }
}

// Maximum number of documents simultaneously in-flight during cross-doc
// batching. Each pending buffer holds up to 3 entries between flushes (the 4th
// triggers a flush). With two independent buffers (size-16 and size-8 blocks),
// up to 6 distinct docs can be pending. One additional slot is needed for the
// doc currently being processed before its first push triggers a flush.
static constexpr size_t kMaxInFlight = 7;

// Accumulates blocks from up to 4 documents for batched scoring.
struct PendingBuffer {
  const float* ptrs[4];
  uint8_t slots[4];
  uint8_t count = 0;

  void Push(const float* ptr, uint8_t slot) {
    ptrs[count] = ptr;
    slots[count] = slot;
    ++count;
  }
  bool IsFull() const { return count == 4; }
};

// Manages in-flight document state for cross-doc block batching.
// Uses caller-provided scratch buffers (sized by the number of queries and
// kMaxInFlight) and provides methods to allocate/free slots, push blocks,
// and flush pending batches.
template <bool kQ2D, bool kD2Q>
struct DocTracker {
  // Per-slot state.
  struct Slot {
    GingerNodeId neighbor_idx;
    uint16_t pending_count;
    size_t num_tokens;
    float d2q_sum;
  };

  // Context (constant for the entire scoring pass).
  absl::Span<const float> query;
  size_t dimensions;
  size_t num_queries;
  absl::Span<DistanceAndId> neighbors;
  absl::Span<float> d2q_out;
  float inv_num_queries;
  hn::CappedTag<float, 16> d_tag;
  hn::CappedTag<float, 8> d8_tag;

  // Scratch buffers, null unless kQ2D.
  float* scores;   // [4 * num_queries]
  float* doc_max;  // [kMaxInFlight * num_queries]

  // Slot management.
  Slot slots[kMaxInFlight];
  uint8_t free_stack[kMaxInFlight];
  uint8_t free_top;

  // Pending block buffers for cross-doc batching.
  PendingBuffer pending_16;
  PendingBuffer pending_8;

  void Init(absl::Span<const float> q, size_t dims,
            absl::Span<DistanceAndId> nbrs, absl::Span<float> d2q,
            float inv_total_queries, std::vector<float>& scratch) {
    query = q;
    dimensions = dims;
    num_queries = q.size() / dims;
    neighbors = nbrs;
    d2q_out = d2q;
    inv_num_queries = inv_total_queries;
    if constexpr (kQ2D) {
      if (scratch.size() < (4 + kMaxInFlight) * num_queries) {
        scratch.resize((4 + kMaxInFlight) * num_queries);
      }
      scores = scratch.data();
      doc_max = scores + 4 * num_queries;
    } else {
      scores = nullptr;
      doc_max = nullptr;
    }
    free_top = kMaxInFlight;
    for (size_t i = 0; i < kMaxInFlight; ++i) {
      free_stack[i] = kMaxInFlight - 1 - i;
    }
  }

  uint8_t AllocSlot(GingerNodeId neighbor_idx, uint16_t expected_blocks,
                    size_t num_tokens) {
    ABSL_DCHECK_GT(free_top, 0);
    const uint8_t slot = free_stack[--free_top];
    slots[slot] = {neighbor_idx, expected_blocks, num_tokens, 0.0f};
    if constexpr (kQ2D) {
      std::fill_n(doc_max + slot * num_queries, num_queries,
                  -std::numeric_limits<float>::infinity());
    }
    return slot;
  }

  float* SlotScores(uint8_t slot) { return doc_max + slot * num_queries; }

  // Scores a small doc (< 8 tokens) entirely in row-major layout.
  void ScoreSmallDoc(absl::Span<const float> doc, size_t neighbor_idx,
                     size_t num_tokens) {
    if constexpr (kQ2D) {
      std::fill_n(scores, num_queries, -std::numeric_limits<float>::infinity());
    }
    const float d2q_sum =
        ScoreRowMajorBlocks<kQ2D, kD2Q>(d_tag, query, dimensions, doc, scores);
    if constexpr (kQ2D) {
      neighbors[neighbor_idx].distance =
          AverageSimilarity(scores, num_queries, inv_num_queries);
    }
    if constexpr (kD2Q) {
      d2q_out[neighbor_idx] = -d2q_sum / static_cast<float>(num_tokens);
    }
  }

  // Scores remainder tokens (< 8) and merges into the slot's max scores.
  void ScoreRemainder(absl::Span<const float> doc, uint8_t slot) {
    const float d2q_sum = ScoreRowMajorBlocks<kQ2D, kD2Q>(
        d_tag, query, dimensions, doc, kQ2D ? SlotScores(slot) : nullptr);
    if constexpr (kD2Q) slots[slot].d2q_sum += d2q_sum;
  }

  void PushFullBlock(const float* ptr, uint8_t slot) {
    pending_16.Push(ptr, slot);
    if (pending_16.IsFull()) {
      Flush<kBlockSize>(d_tag, pending_16);
    }
  }

  void PushTailBlock(const float* ptr, uint8_t slot) {
    pending_8.Push(ptr, slot);
    if (pending_8.IsFull()) {
      Flush<kBlockSize8>(d8_tag, pending_8);
    }
  }

  void FlushAll() {
    Flush<kBlockSize>(d_tag, pending_16);
    Flush<kBlockSize8>(d8_tag, pending_8);
  }

 private:
  void FinalizeSlot(uint8_t slot) {
    const GingerNodeId neighbor_idx = slots[slot].neighbor_idx;
    if constexpr (kQ2D) {
      neighbors[neighbor_idx].distance =
          AverageSimilarity(SlotScores(slot), num_queries, inv_num_queries);
    }
    if constexpr (kD2Q) {
      d2q_out[neighbor_idx] =
          -slots[slot].d2q_sum / static_cast<float>(slots[slot].num_tokens);
    }
    free_stack[free_top++] = slot;
  }

  template <size_t BlockSize, class D>
  void Flush(D d, PendingBuffer& pending) {
    if (pending.count == 0) return;
    HWY_ALIGN float d2q_max[4 * kBlockSize];
    if constexpr (kD2Q) {
      std::fill_n(d2q_max, pending.count * BlockSize,
                  -std::numeric_limits<float>::infinity());
    }
    ScoreBlocksDispatch<BlockSize, kQ2D, kD2Q>(
        pending.count, d, query, dimensions, pending.ptrs, scores, d2q_max);
    for (size_t i = 0; i < pending.count; ++i) {
      const uint8_t slot = pending.slots[i];
      if constexpr (kQ2D) {
        MergeScores(SlotScores(slot), scores + i * num_queries, num_queries);
      }
      if constexpr (kD2Q) {
        auto d2q_sum = hn::Zero(d);
        for (size_t t = 0; t < BlockSize; t += hn::Lanes(d)) {
          d2q_sum = hn::Add(d2q_sum, hn::LoadU(d, d2q_max + i * BlockSize + t));
        }
        slots[slot].d2q_sum += hn::ReduceSum(d, d2q_sum);
      }
      if (--slots[slot].pending_count == 0) {
        FinalizeSlot(slot);
      }
    }
    pending.count = 0;
  }
};

}  // namespace

template <bool kQ2D, bool kD2Q>
void ScoreNeighbors(absl::Span<const float> query,
                    absl::Span<DistanceAndId> neighbors,
                    const ChamferDataset& dataset, float inv_total_queries,
                    absl::Span<float> d2q_out, std::vector<float>& scratch) {
  const size_t dimensions = dataset.dimensionality();

  DocTracker<kQ2D, kD2Q> tracker;
  tracker.Init(query, dimensions, neighbors, d2q_out, inv_total_queries,
               scratch);

  const size_t block_stride = kBlockSize * dimensions;

  constexpr size_t kPrefetchDistance = 8;
  for (size_t p = 0; p < kPrefetchDistance && p < neighbors.size(); ++p) {
    PrefetchCandidate(dataset, neighbors[p].id, block_stride);
  }

  for (size_t ni = 0; ni < neighbors.size(); ++ni) {
    if (ni + kPrefetchDistance < neighbors.size()) {
      PrefetchCandidate(dataset, neighbors[ni + kPrefetchDistance].id,
                        block_stride);
    }
    const GingerNodeId id = neighbors[ni].id;
    const size_t num_tokens = dataset.num_tokens(id);
    if (num_tokens == 0) {
      if constexpr (kQ2D) neighbors[ni].distance = 0.0f;
      if constexpr (kD2Q) d2q_out[ni] = 0.0f;
      continue;
    }

    absl::Span<const float> doc = DocSpan(dataset, id);

    if (num_tokens < kBlockSize8) {
      tracker.ScoreSmallDoc(doc, ni, num_tokens);
      continue;
    }

    const size_t num_full_blocks = num_tokens / kBlockSize;
    const bool has_tail = (num_tokens % kBlockSize) >= kBlockSize8;
    const uint16_t expected_blocks =
        static_cast<uint16_t>(num_full_blocks + (has_tail ? 1 : 0));

    const uint8_t slot = tracker.AllocSlot(static_cast<GingerNodeId>(ni),
                                           expected_blocks, num_tokens);

    // Score remainder, before pushing transposed blocks to pending.
    const size_t num_remainder = num_tokens % kBlockSize8;
    if (num_remainder > 0) {
      const size_t remainder_size = num_remainder * dimensions;
      tracker.ScoreRemainder(
          absl::MakeConstSpan(doc.end() - remainder_size, remainder_size),
          slot);
    }

    const float* doc_ptr = doc.data();
    for (size_t b = 0; b < num_full_blocks; ++b) {
      tracker.PushFullBlock(doc_ptr, slot);
      doc_ptr += block_stride;
    }

    if (has_tail) {
      tracker.PushTailBlock(doc_ptr, slot);
    }
  }

  tracker.FlushAll();
}

// Writes query-to-document distances to neighbors[i].distance if `want_q2d`
// and document-to-query distances to `d2q_out` unless it is empty.
void ChamferDistanceSimd(absl::Span<const float> query,
                         absl::Span<DistanceAndId> neighbors,
                         const ChamferDataset& dataset, float inv_total_queries,
                         bool want_q2d, absl::Span<float> d2q_out,
                         std::vector<float>& scratch) {
  if (want_q2d && !d2q_out.empty()) {
    ScoreNeighbors<true, true>(query, neighbors, dataset, inv_total_queries,
                               d2q_out, scratch);
  } else if (want_q2d) {
    ScoreNeighbors<true, false>(query, neighbors, dataset, inv_total_queries,
                                d2q_out, scratch);
  } else {
    ScoreNeighbors<false, true>(query, neighbors, dataset, inv_total_queries,
                                d2q_out, scratch);
  }
}

#undef VEC_GROUP_DEFINE_16
#undef VEC_GROUP_ACCESSOR_16

}  // namespace HWY_NAMESPACE
}  // namespace ginger

HWY_AFTER_NAMESPACE();
#if HWY_ONCE
namespace ginger {

HWY_EXPORT(ChamferDistanceSimd);

namespace {

void TransposeBlock(const float* HWY_RESTRICT src, float* HWY_RESTRICT dst,
                    size_t block_size, size_t dimensions) {
  for (size_t dim_idx = 0; dim_idx < dimensions; ++dim_idx) {
    for (size_t token_idx = 0; token_idx < block_size; ++token_idx) {
      dst[dim_idx * block_size + token_idx] =
          src[token_idx * dimensions + dim_idx];
    }
  }
}

// Per-thread scratch for the per-query maxima of the scoring kernel.
std::vector<float>& ThreadLocalScratch() {
  thread_local std::vector<float> scratch;
  return scratch;
}

}  // namespace

void ChamferDataset::SetDoc(GingerNodeId id,
                            absl::Span<const float> doc_tokens) {
  const size_t num_doc_tokens = num_tokens(id);
  const size_t dimensions = dimensionality();
  ABSL_DCHECK_EQ(doc_tokens.size(), num_doc_tokens * dimensions);
  float* dst = static_cast<float*>(tokens_[doc_offsets_[id]]);
  if (num_doc_tokens < kBlockSize8) {
    std::copy_n(doc_tokens.begin(), doc_tokens.size(), dst);
    return;
  }

  const float* src = doc_tokens.data();
  const size_t full_stride = kBlockSize * dimensions;

  for (size_t b = 0; b < num_doc_tokens / kBlockSize; ++b) {
    TransposeBlock(src, dst, kBlockSize, dimensions);
    src += full_stride;
    dst += full_stride;
  }

  if ((num_doc_tokens % kBlockSize) >= kBlockSize8) {
    const size_t tail_stride = kBlockSize8 * dimensions;
    TransposeBlock(src, dst, kBlockSize8, dimensions);
    src += tail_stride;
    dst += tail_stride;
  }

  const size_t remainder_tokens = num_doc_tokens % kBlockSize8;
  if (remainder_tokens > 0) {
    std::copy_n(src, remainder_tokens * dimensions, dst);
  }
}

void ChamferDataset::TransposeDoc(GingerNodeId id, absl::Span<float> scratch) {
  const size_t num_doc_tokens = num_tokens(id);
  if (num_doc_tokens < kBlockSize8) return;
  const size_t dimensions = dimensionality();
  const size_t full_stride = kBlockSize * dimensions;
  std::vector<float> owned_scratch;
  if (scratch.empty()) {
    owned_scratch.resize(full_stride);
    scratch = absl::MakeSpan(owned_scratch);
  }
  ABSL_DCHECK_GE(scratch.size(), full_stride);

  auto transpose_block = [&](float* block, size_t block_size) {
    const size_t stride = block_size * dimensions;
    TransposeBlock(block, scratch.data(), block_size, dimensions);
    std::copy_n(scratch.data(), stride, block);
  };

  float* ptr = static_cast<float*>(tokens_[doc_offsets_[id]]);
  for (size_t block_idx = 0; block_idx < num_doc_tokens / kBlockSize;
       ++block_idx) {
    transpose_block(ptr, kBlockSize);
    ptr += full_stride;
  }
  if ((num_doc_tokens % kBlockSize) >= kBlockSize8) {
    transpose_block(ptr, kBlockSize8);
  }
}

void ChamferDataset::PrepareTransposedBlocks() {
  const GingerNodeId num_docs = size();
  const size_t block_stride = kBlockSize * dimensionality();
  std::vector<float> scratch(block_stride);
  for (GingerNodeId id = 0; id < num_docs; ++id) {
    TransposeDoc(id, absl::MakeSpan(scratch));
  }
}

void ChamferDataset::ChamferDistance(
    absl::Span<const float> query, absl::Span<DistanceAndId> neighbors) const {
  if (neighbors.empty()) return;
  const size_t dimensions = dimensionality();
  const size_t num_queries =
      (dimensions == 0) ? 0 : (query.size() / dimensions);
  if (num_queries == 0) {
    for (DistanceAndId& neighbor : neighbors) neighbor.distance = 0.0f;
    return;
  }
  const float inv_total_queries = -1.0f / static_cast<float>(num_queries);
  HWY_DYNAMIC_DISPATCH(ChamferDistanceSimd)(
      query, neighbors, *this, inv_total_queries,
      /*want_q2d=*/true, /*d2q_out=*/{}, ThreadLocalScratch());
}

void ChamferDataset::ChamferDistance(absl::Span<const float> query,
                                     absl::Span<const GingerNodeId> doc_ids,
                                     absl::Span<float> q2d_out,
                                     absl::Span<float> d2q_out) const {
  ABSL_CHECK(q2d_out.empty() || q2d_out.size() == doc_ids.size());
  ABSL_CHECK(d2q_out.empty() || d2q_out.size() == doc_ids.size());
  if (q2d_out.empty() && d2q_out.empty()) return;
  const size_t dimensions = dimensionality();
  const size_t num_queries =
      (dimensions == 0) ? 0 : (query.size() / dimensions);
  if (num_queries == 0) {
    std::fill(q2d_out.begin(), q2d_out.end(), 0.0f);
    std::fill(d2q_out.begin(), d2q_out.end(), 0.0f);
    return;
  }
  const float inv_total_queries = -1.0f / static_cast<float>(num_queries);
  // The kernel reads ids from and writes query-to-document distances to
  // DistanceAndId entries, so score through a small on-stack batch.
  constexpr size_t kBatchSize = 256;
  DistanceAndId neighbors[kBatchSize];
  std::vector<float>& scratch = ThreadLocalScratch();
  for (size_t offset = 0; offset < doc_ids.size(); offset += kBatchSize) {
    const size_t batch_size = std::min(kBatchSize, doc_ids.size() - offset);
    for (size_t i = 0; i < batch_size; ++i) {
      neighbors[i].id = doc_ids[offset + i];
    }
    HWY_DYNAMIC_DISPATCH(ChamferDistanceSimd)(
        query, absl::MakeSpan(neighbors, batch_size), *this, inv_total_queries,
        !q2d_out.empty(),
        d2q_out.empty() ? d2q_out : d2q_out.subspan(offset, batch_size),
        scratch);
    if (!q2d_out.empty()) {
      for (size_t i = 0; i < batch_size; ++i) {
        q2d_out[offset + i] = neighbors[i].distance;
      }
    }
  }
}

}  // namespace ginger
#endif  // HWY_ONCE
