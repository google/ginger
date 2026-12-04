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

#include "ginger/turboquant/chamfer/chamfer_amx.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/types/span.h"
#include "ginger/turboquant/chamfer/point_cloud_query.h"
#include "ginger/turboquant/codebooks/codebooks.h"
#include "ginger/types.h"
#include "hwy/aligned_allocator.h"
#include "hwy/base.h"
#include "hwy/cache_control.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE \
  "ginger/turboquant/chamfer/chamfer_amx.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/targets.h"
// clang-format on

#ifndef GINGER_TURBOQUANT_CHAMFER_CHAMFER_AMX_CC_INTERNAL_
#define GINGER_TURBOQUANT_CHAMFER_CHAMFER_AMX_CC_INTERNAL_

namespace ginger::chamfer_internal {

// AMX provides 8 tile registers (1 KiB each). One int8 tile matmul (`tdpbsud`)
// multiplies a [16, 64] signed int8 A-tile by a [64, 16] unsigned uint8 B-tile
// (packed as 16 rows of 64 bytes in 4-wide VNNI layout) into a [16, 16] int32
// C-tile. A 32-query strip by a 2-panel pair uses all 8 tiles (4 C, 2 A, 2 B).
inline constexpr size_t kAmxRows = 16;
inline constexpr size_t kAmxInner = 64;
inline constexpr size_t kAmxCols = 16;
inline constexpr size_t kAmxTileBytes = kAmxRows * kAmxInner;
inline constexpr size_t kAmxTileElems = kAmxRows * kAmxCols;
inline constexpr size_t kStripRows = 2 * kAmxRows;
inline constexpr size_t kPairPanels = 2;
inline constexpr size_t kStripPanelElems = kStripRows * kAmxCols;
inline constexpr size_t kQuadElems = kPairPanels * kStripPanelElems;

// L2 byte budget for unpacked document panels per chunk (512 KiB).
inline constexpr size_t kChunkPanelBytes = 512 * 1024;
inline constexpr size_t kMinChunkPanels = 4;
inline constexpr size_t kMaxChunkPanels = 128;

// Sequential unpack prefetch distance, gated to chunks `>= 16 KiB` packed so
// short L2/L3-resident documents avoid fill-buffer contention.
inline constexpr size_t kUnpackPrefetchBytes = 12 * kAmxInner;
inline constexpr size_t kUnpackPrefetchMinBytes = 16 * 1024;

// Zero-point offset mapping signed int8 codebook values to unsigned uint8.
inline constexpr int32_t kCentroidZeroPoint = 128;

inline bool SupportsAmxLayout(const TurboQuantPointCloudQuery& query,
                              const PackedChamferPanels& panels) {
  const size_t dim = query.decoded_dimension();
  const bool weights_ok =
      (panels.panel_weights.empty() ||
       panels.panel_weights.size() == panels.panel_norms.size()) &&
      (panels.panel_match_weights.empty() ||
       panels.panel_match_weights.size() == panels.panel_norms.size());
  return dim >= kAmxInner && dim % kAmxInner == 0 &&
         panels.points_per_panel == kAmxCols &&
         panels.panel_bytes * 2 == dim * kAmxCols && weights_ok;
}

// Per-thread scratch resized outside `HWY_NOINLINE` tile functions so large
// buffers stay off the stack and no calls block hoisting a single `ldtilecfg`.
struct AmxScratch {
  hwy::AlignedVector<int32_t> c_tiles;  // Double-buffered [2, 32, 16] C-tiles
  hwy::AlignedVector<float> strip_min;  // [32, 16] per-lane q2d minimums
  hwy::AlignedVector<uint32_t> strip_idx;  // [32, 16] q2d winning chunk indices
  hwy::AlignedVector<float> chunk_d2q;     // [chunk_panels, 16] d2q minimums
  hwy::AlignedVector<float> chunk_d2q_mw;  // [chunk_panels, 16] d2q match wts
  hwy::AlignedVector<uint8_t> panel_buf;   // Unpacked uint8 panels (+1 pair)
  hwy::AlignedVector<float> neg_norms;     // Negated panel norm scales
  hwy::AlignedVector<int8_t> query_tail;   // Zero-padded [16, dim] tail A-tile
  std::vector<int32_t> query_bias;         // `kCentroidZeroPoint * byte_sums`
  std::vector<float> neg_query_scales;     // Negated query norm scales (d2q)
  std::vector<float> doc_min_dists;        // Cross-chunk q2d minimums
  std::vector<float> doc_min_mws;          // Cross-chunk q2d match weights
};

inline AmxScratch& GetAmxScratch() {
  thread_local AmxScratch scratch;
  return scratch;
}

}  // namespace ginger::chamfer_internal

#endif  // GINGER_TURBOQUANT_CHAMFER_CHAMFER_AMX_CC_INTERNAL_

HWY_BEFORE_NAMESPACE();
namespace ginger::chamfer_internal {
namespace HWY_NAMESPACE {
namespace {

#if defined(HWY_NATIVE_TILE_64B_MATMUL_I8) && HWY_NATIVE_TILE_64B_MATMUL_I8

namespace hn = hwy::HWY_NAMESPACE;

using DF = hn::FixedTag<float, kAmxCols>;
using VF = hn::Vec<DF>;
using MF = hn::Mask<DF>;
using DH = hn::Half<DF>;
using DQ = hn::Half<DH>;
using DI32 = hn::FixedTag<int32_t, kAmxCols>;
using DU32 = hn::FixedTag<uint32_t, kAmxCols>;
using VU = hn::Vec<DU32>;
using DI8 = hn::FixedTag<int8_t, kAmxInner>;
using DU8 = hn::FixedTag<uint8_t, kAmxInner>;

struct QueryView {
  const int8_t* HWY_RESTRICT data;
  const int8_t* HWY_RESTRICT tail;
  const int32_t* HWY_RESTRICT bias;
  const float* HWY_RESTRICT scales;
  const float* HWY_RESTRICT weights;
  const float* HWY_RESTRICT neg_scales;
  const float* HWY_RESTRICT match_weights;
  size_t num_queries;
  size_t decoded_dim;
};

struct ChunkView {
  const uint8_t* HWY_RESTRICT panels;
  const float* HWY_RESTRICT neg_norms;
  const float* HWY_RESTRICT doc_match_weights;
  size_t num_panels;
  size_t last_valid_len;
  bool single_chunk;
  bool first_chunk;
};

struct ScratchView {
  int32_t* c_tiles;
  float* HWY_RESTRICT strip_min;
  uint32_t* HWY_RESTRICT strip_idx;
  float* HWY_RESTRICT chunk_d2q;
  float* HWY_RESTRICT chunk_d2q_mw;
  float* HWY_RESTRICT doc_min_dists;
  float* HWY_RESTRICT doc_min_mws;
};

// Unpacks `num_panels` 4-bit panels at `first_panel` into uint8 centroids in
// `dst_panels` and writes negated panel norm scales to `dst_neg_norms`.
void UnpackPanelsAmx(const PackedChamferPanels& panels, size_t first_panel,
                     size_t num_panels, uint8_t* HWY_RESTRICT dst_panels,
                     float* HWY_RESTRICT dst_neg_norms) {
  const DU8 du8;
  const DF df;
  const size_t panel_bytes = panels.panel_bytes;
  ABSL_DCHECK_EQ(panel_bytes % (2 * kAmxInner), 0);
  ABSL_DCHECK_LE((first_panel + num_panels) * panel_bytes,
                 panels.transposed_panels.size());
  ABSL_DCHECK_LE((first_panel + num_panels) * kAmxCols,
                 panels.panel_norms.size());

  const size_t packed_vecs = panel_bytes / kAmxInner;
  const size_t total_bytes = num_panels * panel_bytes;
  const uint8_t* HWY_RESTRICT src =
      panels.transposed_panels.data() + first_panel * panel_bytes;
  const uint8_t* const prefetch_limit =
      total_bytes >= kUnpackPrefetchMinBytes
          ? src + total_bytes - (kUnpackPrefetchBytes + kAmxInner)
          : src;
  const float* HWY_RESTRICT src_norms =
      panels.panel_norms.data() + first_panel * kAmxCols;

  const auto low_mask = hn::Set(du8, uint8_t{0x0F});
  const auto centroids = hn::LoadDup128(
      du8, turboquant_codebooks::kTurboQuantCentroidsUint8.data());

  uint8_t* HWY_RESTRICT dst = dst_panels;
  for (size_t p = 0; p < num_panels; ++p) {
    for (size_t v = 0; v < packed_vecs;
         v += 2, src += 2 * kAmxInner, dst += 4 * kAmxInner) {
      if (src < prefetch_limit) {
        hwy::Prefetch(src + kUnpackPrefetchBytes);
        hwy::Prefetch(src + kUnpackPrefetchBytes + kAmxInner);
      }
      const auto p0 = hn::LoadU(du8, src);
      const auto p1 = hn::LoadU(du8, src + kAmxInner);
      hn::Store(hn::TableLookupBytes(centroids, hn::And(p0, low_mask)), du8,
                dst);
      hn::Store(hn::TableLookupBytes(centroids, hn::ShiftRight<4>(p0)), du8,
                dst + kAmxInner);
      hn::Store(hn::TableLookupBytes(centroids, hn::And(p1, low_mask)), du8,
                dst + 2 * kAmxInner);
      hn::Store(hn::TableLookupBytes(centroids, hn::ShiftRight<4>(p1)), du8,
                dst + 3 * kAmxInner);
    }
    hn::Store(hn::Neg(hn::LoadU(df, src_norms + p * kAmxCols)), df,
              dst_neg_norms + p * kAmxCols);
  }
}

// Multiplies 1 or 2 signed int8 query A-tile rows by 1 or 2 contiguous uint8
// document panels over `k_slices` 64-dim steps, interleaving `overlap_rows` of
// `overlap_fn(r0, r1)` alongside TMUL, and stores `[panel, 32, 16]` int32
// products into `c_out`.
template <bool kTwoRows, bool kTwoPanels, class OverlapFn>
HWY_INLINE void TileMatMulI8(const int8_t* HWY_RESTRICT a0,
                             const int8_t* HWY_RESTRICT a1, size_t a_stride,
                             const uint8_t* HWY_RESTRICT b0, size_t k_slices,
                             int32_t* HWY_RESTRICT c_out, size_t overlap_rows,
                             size_t rows_per_slice, OverlapFn overlap_fn) {
  const DI32 di32;
  const DI8 di8;
  const DU8 du8;
  constexpr size_t kTileStride = kAmxInner;
  const size_t panel_bytes = k_slices * kAmxTileBytes;
  const size_t pair_bytes = kPairPanels * panel_bytes;
  const uint8_t* HWY_RESTRICT b1 = b0 + panel_bytes;

  auto c00 = hn::MakeTile64B();
  auto c10 = hn::MakeTile64B();
  auto c01 = hn::MakeTile64B();
  auto c11 = hn::MakeTile64B();
  auto ta0 = hn::MakeTile64B();
  auto ta1 = hn::MakeTile64B();
  auto tb0 = hn::MakeTile64B();
  auto tb1 = hn::MakeTile64B();

  hn::Tile64BZero(&c00);
  if constexpr (kTwoRows) hn::Tile64BZero(&c10);
  if constexpr (kTwoPanels) {
    hn::Tile64BZero(&c01);
    if constexpr (kTwoRows) hn::Tile64BZero(&c11);
  }

  const uint8_t* const b0_end = b0 + panel_bytes;
  size_t row = 0;
#pragma clang loop unroll(disable)
  for (; b0 != b0_end; a0 += kAmxInner, b0 += kAmxTileBytes) {
    // Keep all 8 tiles simultaneously live at `tb1` so LLVM never aliases
    // `ta0`/`ta1` or `tb0`/`tb1`. `panel_buf` carries one pair of trailing
    // slack so the next-pair prefetch stays in bounds without loop peeling.
    if constexpr (kTwoPanels) hwy::Prefetch(b0 + pair_bytes);
    hn::Tile64BLoad(&tb0, b0, kTileStride);
    hn::Tile64BLoad(&ta0, a0, a_stride);
    if constexpr (kTwoRows) {
      hn::Tile64BLoad(&ta1, a1, a_stride);
      a1 += kAmxInner;
    }
    hn::Tile64BMatMul(di32, di8, du8, &c00, &ta0, &tb0);
    if constexpr (kTwoPanels) {
      hn::Tile64BLoad(&tb1, b1, kTileStride);
      b1 += kAmxTileBytes;
    }
    if constexpr (kTwoRows) {
      hn::Tile64BMatMul(di32, di8, du8, &c10, &ta1, &tb0);
    }
    if constexpr (kTwoPanels) {
      hn::Tile64BMatMul(di32, di8, du8, &c01, &ta0, &tb1);
      if constexpr (kTwoRows) {
        hn::Tile64BMatMul(di32, di8, du8, &c11, &ta1, &tb1);
      }
    }
    if (overlap_rows != 0) {
      const size_t row_end = std::min(overlap_rows, row + rows_per_slice);
      overlap_fn(row, row_end);
      row = row_end;
    }
  }

  hn::Tile64BStore(&c00, c_out, kTileStride);
  if constexpr (kTwoRows) {
    hn::Tile64BStore(&c10, c_out + kAmxTileElems, kTileStride);
  }
  if constexpr (kTwoPanels) {
    hn::Tile64BStore(&c01, c_out + kStripPanelElems, kTileStride);
    if constexpr (kTwoRows) {
      hn::Tile64BStore(&c11, c_out + kStripPanelElems + kAmxTileElems,
                       kTileStride);
    }
  }
  // Prevent LLVM from sinking tile stores across branches and spilling tiles.
  asm volatile("" ::: "memory");
}

template <bool kTwoRows, bool kTwoPanels>
HWY_INLINE void TileMatMulI8(const int8_t* HWY_RESTRICT a0,
                             const int8_t* HWY_RESTRICT a1, size_t a_stride,
                             const uint8_t* HWY_RESTRICT b0, size_t k_slices,
                             int32_t* HWY_RESTRICT c_out) {
  TileMatMulI8<kTwoRows, kTwoPanels>(a0, a1, a_stride, b0, k_slices, c_out, 0,
                                     0, [](size_t, size_t) {});
}

template <bool kTrackIdx>
HWY_INLINE void StoreQ2D(VF pmin, VU pidx, bool first, float* HWY_RESTRICT dst,
                         uint32_t* HWY_RESTRICT idst) {
  const DF df;
  if constexpr (kTrackIdx) {
    const DU32 du32;
    if (first) {
      hn::Store(pmin, df, dst);
      hn::Store(pidx, du32, idst);
    } else {
      const VF cur = hn::Load(df, dst);
      const MF lt = hn::Lt(pmin, cur);
      hn::Store(hn::IfThenElse(lt, pmin, cur), df, dst);
      hn::Store(
          hn::IfThenElse(hn::RebindMask(du32, lt), pidx, hn::Load(du32, idst)),
          du32, idst);
    }
  } else {
    hn::Store(first ? pmin : hn::Min(hn::Load(df, dst), pmin), df, dst);
  }
}

template <bool kTrackMw>
HWY_INLINE void UpdateD2Q(VF cand, float mw, VF& dmin, VF& dmw) {
  if constexpr (kTrackMw) {
    const MF lt = hn::Lt(cand, dmin);
    dmin = hn::IfThenElse(lt, cand, dmin);
    dmw = hn::IfThenElse(lt, hn::Set(DF(), mw), dmw);
  } else {
    dmin = hn::Min(dmin, cand);
  }
}

// Folds row `r` of a panel pair's dot products into `strip_min` (q2d) and/or
// `dmin0, dmin1` (d2q), factoring out query/doc norms until chunk end.
template <bool kQ2D, bool kD2Q, bool kFirstPair, bool kMaskSecond,
          bool kQ2DMatch, bool kD2QMatch>
HWY_INLINE void AccumulatePairRow(const int32_t* HWY_RESTRICT c_pair,
                                  const QueryView& q, size_t q0, VF neg_s0,
                                  VF neg_s1, MF second_mask, VF max_dist,
                                  uint32_t pair_base, size_t r,
                                  const ScratchView& s, VF& dmin0, VF& dmin1,
                                  VF& dmw0, VF& dmw1) {
  const DF df;
  const DI32 di32;
  const auto v_bias = hn::Set(di32, q.bias[q0 + r]);
  const VF f0 =
      hn::ConvertTo(df, hn::Sub(hn::Load(di32, c_pair + r * kAmxCols), v_bias));
  const VF f1 = hn::ConvertTo(
      df, hn::Sub(hn::Load(di32, c_pair + kStripPanelElems + r * kAmxCols),
                  v_bias));
  if constexpr (kQ2D) {
    const VF dist0 = hn::Mul(f0, neg_s0);
    VF dist1 = hn::Mul(f1, neg_s1);
    if constexpr (kMaskSecond) {
      dist1 = hn::IfThenElse(second_mask, dist1, max_dist);
    }
    if constexpr (kQ2DMatch) {
      const DU32 du32;
      const MF lt1 = hn::Lt(dist1, dist0);
      const VU pidx =
          hn::IfThenElse(hn::RebindMask(du32, lt1),
                         hn::Iota(du32, pair_base + uint32_t{kAmxCols}),
                         hn::Iota(du32, pair_base));
      StoreQ2D<true>(hn::IfThenElse(lt1, dist1, dist0), pidx, kFirstPair,
                     s.strip_min + r * kAmxCols, s.strip_idx + r * kAmxCols);
    } else {
      StoreQ2D<false>(hn::Min(dist0, dist1), hn::Undefined(DU32()), kFirstPair,
                      s.strip_min + r * kAmxCols, nullptr);
    }
  }
  if constexpr (kD2Q) {
    const VF neg_q = hn::Set(df, q.neg_scales[q0 + r]);
    const float mw = kD2QMatch ? q.match_weights[q0 + r] : 0.0f;
    UpdateD2Q<kD2QMatch>(hn::Mul(f0, neg_q), mw, dmin0, dmw0);
    UpdateD2Q<kD2QMatch>(hn::Mul(f1, neg_q), mw, dmin1, dmw1);
  }
}

template <bool kQ2D, bool kD2Q, bool kFirstPair, bool kMaskSecond, bool kExact4,
          bool kQ2DMatch, bool kD2QMatch>
HWY_INLINE void AccumulatePair(const int32_t* HWY_RESTRICT c_pair,
                               const QueryView& q, size_t q0, VF neg_s0,
                               VF neg_s1, MF second_mask, uint32_t pair_base,
                               size_t row_begin, size_t row_end,
                               const ScratchView& s, VF& dmin0, VF& dmin1,
                               VF& dmw0, VF& dmw1) {
  const VF max_dist = hn::Set(DF(), std::numeric_limits<float>::infinity());
  size_t r = row_begin;
  for (; r + (kExact4 ? 1 : 4) <= row_end; r += 4) {
#pragma clang loop unroll(full)
    for (size_t u = 0; u < 4; ++u) {
      AccumulatePairRow<kQ2D, kD2Q, kFirstPair, kMaskSecond, kQ2DMatch,
                        kD2QMatch>(c_pair, q, q0, neg_s0, neg_s1, second_mask,
                                   max_dist, pair_base, r + u, s, dmin0, dmin1,
                                   dmw0, dmw1);
    }
  }
  if constexpr (!kExact4) {
    for (; r < row_end; ++r) {
      AccumulatePairRow<kQ2D, kD2Q, kFirstPair, kMaskSecond, kQ2DMatch,
                        kD2QMatch>(c_pair, q, q0, neg_s0, neg_s1, second_mask,
                                   max_dist, pair_base, r, s, dmin0, dmin1,
                                   dmw0, dmw1);
    }
  }
}

template <bool kQ2D, bool kD2Q, bool kQ2DMatch, bool kD2QMatch>
HWY_INLINE void AccumulateSingle(const int32_t* HWY_RESTRICT c0,
                                 const QueryView& q, size_t q0,
                                 const float* HWY_RESTRICT neg_norms,
                                 bool is_first_panel, bool first_strip,
                                 MF panel_mask, uint32_t panel_base,
                                 size_t num_rows, const ScratchView& s) {
  const DF df;
  const DI32 di32;
  const VF max_dist = hn::Set(df, std::numeric_limits<float>::infinity());
  VF neg_s0 = hn::Undefined(df), dmin0 = hn::Undefined(df),
     dmw0 = hn::Undefined(df);
  if constexpr (kQ2D) neg_s0 = hn::Load(df, neg_norms);
  if constexpr (kD2Q) {
    dmin0 = first_strip ? max_dist : hn::Load(df, s.chunk_d2q + panel_base);
    if constexpr (kD2QMatch) {
      dmw0 = first_strip ? hn::Zero(df)
                         : hn::Load(df, s.chunk_d2q_mw + panel_base);
    }
  }
#pragma clang loop unroll(disable)
  for (size_t r = 0; r < num_rows; ++r) {
    const VF f0 = hn::ConvertTo(df, hn::Sub(hn::Load(di32, c0 + r * kAmxCols),
                                            hn::Set(di32, q.bias[q0 + r])));
    if constexpr (kQ2D) {
      const VF dist0 =
          hn::IfThenElse(panel_mask, hn::Mul(f0, neg_s0), max_dist);
      StoreQ2D<kQ2DMatch>(
          dist0,
          kQ2DMatch ? hn::Iota(DU32(), panel_base) : hn::Undefined(DU32()),
          is_first_panel, s.strip_min + r * kAmxCols,
          kQ2DMatch ? s.strip_idx + r * kAmxCols : nullptr);
    }
    if constexpr (kD2Q) {
      const float mw = kD2QMatch ? q.match_weights[q0 + r] : 0.0f;
      UpdateD2Q<kD2QMatch>(hn::Mul(f0, hn::Set(df, q.neg_scales[q0 + r])), mw,
                           dmin0, dmw0);
    }
  }
  if constexpr (kD2Q) {
    hn::Store(dmin0, df, s.chunk_d2q + panel_base);
    if constexpr (kD2QMatch) hn::Store(dmw0, df, s.chunk_d2q_mw + panel_base);
  }
}

// Horizontally folds four 16-lane float vectors into `[min(v0)..min(v3)]`.
HWY_INLINE hn::Vec<DQ> Reduce4Min(VF v0, VF v1, VF v2, VF v3) {
  const DH dh;
  const DQ dq;
  const auto h0 = hn::Min(hn::LowerHalf(dh, v0), hn::UpperHalf(dh, v0));
  const auto h1 = hn::Min(hn::LowerHalf(dh, v1), hn::UpperHalf(dh, v1));
  const auto h2 = hn::Min(hn::LowerHalf(dh, v2), hn::UpperHalf(dh, v2));
  const auto h3 = hn::Min(hn::LowerHalf(dh, v3), hn::UpperHalf(dh, v3));
  const auto q0 = hn::Min(hn::LowerHalf(dq, h0), hn::UpperHalf(dq, h0));
  const auto q1 = hn::Min(hn::LowerHalf(dq, h1), hn::UpperHalf(dq, h1));
  const auto q2 = hn::Min(hn::LowerHalf(dq, h2), hn::UpperHalf(dq, h2));
  const auto q3 = hn::Min(hn::LowerHalf(dq, h3), hn::UpperHalf(dq, h3));
  const auto m02 =
      hn::Min(hn::InterleaveLower(dq, q0, q2), hn::InterleaveUpper(dq, q0, q2));
  const auto m13 =
      hn::Min(hn::InterleaveLower(dq, q1, q3), hn::InterleaveUpper(dq, q1, q3));
  return hn::Min(hn::InterleaveLower(dq, m02, m13),
                 hn::InterleaveUpper(dq, m02, m13));
}

template <bool kQ2DMatch>
HWY_INLINE double FinalizeStripQ2D(const QueryView& q, size_t q0,
                                   const ChunkView& chunk, const ScratchView& s,
                                   size_t num_rows) {
  const DF df;
  const float* HWY_RESTRICT q_scales = q.scales + q0;
  const float* HWY_RESTRICT q_w =
      q.weights != nullptr ? q.weights + q0 : nullptr;
  float* HWY_RESTRICT doc_min =
      chunk.single_chunk ? nullptr : s.doc_min_dists + q0;
  if constexpr (kQ2DMatch) {
    const DU32 du32;
    constexpr uint32_t kNoIdx = std::numeric_limits<uint32_t>::max();
    double sum = 0.0;
    for (size_t r = 0; r < num_rows; ++r) {
      const VF v = hn::Load(df, s.strip_min + r * kAmxCols);
      const float cmin = hn::ReduceMin(df, v);
      const uint32_t idx = hn::ReduceMin(
          du32,
          hn::IfThenElse(hn::RebindMask(du32, hn::Eq(v, hn::Set(df, cmin))),
                         hn::Load(du32, s.strip_idx + r * kAmxCols),
                         hn::Set(du32, kNoIdx)));
      const float mw = idx != kNoIdx ? chunk.doc_match_weights[idx] : 0.0f;
      const float scaled = cmin * q_scales[r];
      if (chunk.single_chunk) {
        sum += (q_w != nullptr ? static_cast<double>(q_w[r]) : 1.0) *
               static_cast<double>(scaled) * static_cast<double>(mw);
      } else if (chunk.first_chunk || scaled < doc_min[r]) {
        doc_min[r] = scaled;
        s.doc_min_mws[q0 + r] = mw;
      }
    }
    return sum;
  }
  const DQ dq;
  const hn::FixedTag<double, 4> dd;
  auto sum_vec = hn::Zero(dd);
  size_t r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    const auto mins =
        Reduce4Min(hn::Load(df, s.strip_min + r * kAmxCols),
                   hn::Load(df, s.strip_min + (r + 1) * kAmxCols),
                   hn::Load(df, s.strip_min + (r + 2) * kAmxCols),
                   hn::Load(df, s.strip_min + (r + 3) * kAmxCols));
    const auto scaled = hn::Mul(mins, hn::LoadU(dq, q_scales + r));
    if (chunk.single_chunk) {
      const auto ds = hn::PromoteTo(dd, scaled);
      sum_vec = q_w != nullptr
                    ? hn::MulAdd(ds, hn::PromoteTo(dd, hn::LoadU(dq, q_w + r)),
                                 sum_vec)
                    : hn::Add(sum_vec, ds);
    } else {
      hn::StoreU(chunk.first_chunk
                     ? scaled
                     : hn::Min(hn::LoadU(dq, doc_min + r), scaled),
                 dq, doc_min + r);
    }
  }
  double sum = chunk.single_chunk ? hn::ReduceSum(dd, sum_vec) : 0.0;
  for (; r < num_rows; ++r) {
    const float scaled =
        hn::ReduceMin(df, hn::Load(df, s.strip_min + r * kAmxCols)) *
        q_scales[r];
    if (chunk.single_chunk) {
      sum += (q_w != nullptr ? static_cast<double>(q_w[r]) : 1.0) *
             static_cast<double>(scaled);
    } else {
      doc_min[r] = chunk.first_chunk ? scaled : std::min(doc_min[r], scaled);
    }
  }
  return sum;
}

template <bool kD2QMatch, bool kDocWeights>
HWY_INLINE double FinalizeChunkD2Q(const float* HWY_RESTRICT chunk_d2q,
                                   const float* HWY_RESTRICT chunk_d2q_mw,
                                   const float* HWY_RESTRICT neg_norms,
                                   const float* HWY_RESTRICT panel_weights,
                                   size_t num_panels, size_t last_valid_len) {
  ABSL_DCHECK_GT(num_panels, 0);
  const DF df;
  if constexpr (!kD2QMatch && !kDocWeights) {
    VF sum_vec = hn::Zero(df);
    for (size_t p = 0; p + 1 < num_panels; ++p) {
      sum_vec = hn::NegMulAdd(hn::Load(df, chunk_d2q + p * kAmxCols),
                              hn::Load(df, neg_norms + p * kAmxCols), sum_vec);
    }
    const size_t last = num_panels - 1;
    const VF last_neg_s =
        hn::IfThenElseZero(hn::FirstN(df, last_valid_len),
                           hn::Load(df, neg_norms + last * kAmxCols));
    return static_cast<double>(hn::ReduceSum(
        df, hn::NegMulAdd(hn::Load(df, chunk_d2q + last * kAmxCols), last_neg_s,
                          sum_vec)));
  }
  // Weighted sums accumulate in `double`; the last panel's padding lanes get a
  // zero norm scale so they contribute nothing.
  const hn::FixedTag<double, kAmxCols / 2> dd;
  auto sum_lo = hn::Zero(dd);
  auto sum_hi = hn::Zero(dd);
  for (size_t p = 0; p < num_panels; ++p) {
    const size_t off = p * kAmxCols;
    VF neg_s = hn::Load(df, neg_norms + off);
    if (p + 1 == num_panels) {
      neg_s = hn::IfThenElseZero(hn::FirstN(df, last_valid_len), neg_s);
    }
    const VF dist = hn::Mul(hn::Neg(hn::Load(df, chunk_d2q + off)), neg_s);
    auto lo = hn::PromoteLowerTo(dd, dist);
    auto hi = hn::PromoteUpperTo(dd, dist);
    if constexpr (kDocWeights) {
      const VF w = hn::LoadU(df, panel_weights + off);
      lo = hn::Mul(lo, hn::PromoteLowerTo(dd, w));
      hi = hn::Mul(hi, hn::PromoteUpperTo(dd, w));
    }
    if constexpr (kD2QMatch) {
      const VF mw = hn::Load(df, chunk_d2q_mw + off);
      lo = hn::Mul(lo, hn::PromoteLowerTo(dd, mw));
      hi = hn::Mul(hi, hn::PromoteUpperTo(dd, mw));
    }
    sum_lo = hn::Add(sum_lo, lo);
    sum_hi = hn::Add(sum_hi, hi);
  }
  return hn::ReduceSum(dd, hn::Add(sum_lo, sum_hi));
}

// Scores one query strip (`strip_rows` active rows in `[a0, a1]`) against
// `chunk`. When `num_panels >= 2`, `c_prev` holds pair 0 on entry; when
// `next_a0 != nullptr`, leaves the next two-row strip's pair 0 in `c_prev`.
template <bool kQ2D, bool kD2Q, bool kTwoRows, bool kExact4, bool kQ2DMatch,
          bool kD2QMatch>
HWY_INLINE double ScoreStrip(const int8_t* HWY_RESTRICT a0,
                             const int8_t* HWY_RESTRICT a1,
                             const int8_t* HWY_RESTRICT next_a0,
                             const int8_t* HWY_RESTRICT next_a1,
                             const QueryView& q, size_t q0, size_t strip_rows,
                             const ChunkView& chunk, int32_t*& c_prev,
                             int32_t*& c_curr, const ScratchView& s) {
  const DF df;
  const bool first_strip = q0 == 0;
  const size_t k_slices = q.decoded_dim / kAmxInner;
  const size_t panel_bytes = k_slices * kAmxTileBytes;
  const size_t pair_bytes = kPairPanels * panel_bytes;
  const size_t rows_per_slice =
      hwy::RoundUpTo(hwy::DivCeil(strip_rows, k_slices), size_t{4});
  const size_t num_pairs = chunk.num_panels / kPairPanels;
  const bool has_odd = (chunk.num_panels % kPairPanels) != 0;
  const MF last_mask = hn::FirstN(df, chunk.last_valid_len);
  const MF all_true = hn::FirstN(df, kAmxCols);
  const VF max_dist = hn::Set(df, std::numeric_limits<float>::infinity());

  auto load_d2q = [&](size_t off, VF& d0, VF& d1, VF& m0, VF& m1) {
    if constexpr (kD2Q) {
      d0 = first_strip ? max_dist : hn::Load(df, s.chunk_d2q + off);
      d1 = first_strip ? max_dist : hn::Load(df, s.chunk_d2q + off + kAmxCols);
      if constexpr (kD2QMatch) {
        m0 = first_strip ? hn::Zero(df) : hn::Load(df, s.chunk_d2q_mw + off);
        m1 = first_strip ? hn::Zero(df)
                         : hn::Load(df, s.chunk_d2q_mw + off + kAmxCols);
      }
    }
  };
  auto store_d2q = [&](size_t off, VF d0, VF d1, VF m0, VF m1) {
    if constexpr (kD2Q) {
      hn::Store(d0, df, s.chunk_d2q + off);
      hn::Store(d1, df, s.chunk_d2q + off + kAmxCols);
      if constexpr (kD2QMatch) {
        hn::Store(m0, df, s.chunk_d2q_mw + off);
        hn::Store(m1, df, s.chunk_d2q_mw + off + kAmxCols);
      }
    }
  };

  if (num_pairs == 0) {
    TileMatMulI8<kTwoRows, false>(a0, a1, q.decoded_dim, chunk.panels, k_slices,
                                  c_prev);
    AccumulateSingle<kQ2D, kD2Q, kQ2DMatch, kD2QMatch>(
        c_prev, q, q0, chunk.neg_norms, /*is_first_panel=*/true, first_strip,
        last_mask, 0, strip_rows, s);
  } else {
    auto step_pair = [&](auto first_tag, size_t pair) HWY_ATTR HWY_INLINE_ATTR {
      constexpr bool kFirstPair = decltype(first_tag)::value;
      const size_t prev_off = (pair - 1) * kPairPanels * kAmxCols;
      VF s0 = hn::Undefined(df), s1 = hn::Undefined(df);
      VF d0 = hn::Undefined(df), d1 = hn::Undefined(df);
      VF m0 = hn::Undefined(df), m1 = hn::Undefined(df);
      if constexpr (kQ2D) {
        s0 = hn::Load(df, chunk.neg_norms + prev_off);
        s1 = hn::Load(df, chunk.neg_norms + prev_off + kAmxCols);
      }
      load_d2q(prev_off, d0, d1, m0, m1);
      TileMatMulI8<kTwoRows, true>(
          a0, a1, q.decoded_dim, chunk.panels + pair * pair_bytes, k_slices,
          c_curr, strip_rows, rows_per_slice,
          [&](size_t r0, size_t r1) HWY_ATTR HWY_INLINE_ATTR {
            AccumulatePair<kQ2D, kD2Q, kFirstPair, false, kExact4, kQ2DMatch,
                           kD2QMatch>(c_prev, q, q0, s0, s1, all_true,
                                      static_cast<uint32_t>(prev_off), r0, r1,
                                      s, d0, d1, m0, m1);
          });
      store_d2q(prev_off, d0, d1, m0, m1);
      std::swap(c_prev, c_curr);
    };

    if (num_pairs >= 2) {
      step_pair(std::true_type{}, 1);
#pragma clang loop unroll(disable)
      for (size_t pair = 2; pair < num_pairs; ++pair) {
        step_pair(std::false_type{}, pair);
      }
    }

    const size_t last_off = (num_pairs - 1) * kPairPanels * kAmxCols;
    const MF end_mask = has_odd ? all_true : last_mask;
    VF s0 = hn::Undefined(df), s1 = hn::Undefined(df);
    VF d0 = hn::Undefined(df), d1 = hn::Undefined(df);
    VF m0 = hn::Undefined(df), m1 = hn::Undefined(df);
    if constexpr (kQ2D) {
      s0 = hn::Load(df, chunk.neg_norms + last_off);
      s1 = hn::Load(df, chunk.neg_norms + last_off + kAmxCols);
    }
    load_d2q(last_off, d0, d1, m0, m1);
    auto drain = [&](size_t r0, size_t r1) HWY_ATTR HWY_INLINE_ATTR {
      const uint32_t base = static_cast<uint32_t>(last_off);
      if (kQ2D && num_pairs == 1) {
        AccumulatePair<kQ2D, kD2Q, true, kQ2D, kExact4, kQ2DMatch, kD2QMatch>(
            c_prev, q, q0, s0, s1, end_mask, base, r0, r1, s, d0, d1, m0, m1);
      } else {
        AccumulatePair<kQ2D, kD2Q, false, kQ2D, kExact4, kQ2DMatch, kD2QMatch>(
            c_prev, q, q0, s0, s1, end_mask, base, r0, r1, s, d0, d1, m0, m1);
      }
    };

    if (has_odd) {
      const size_t odd = chunk.num_panels - 1;
      const size_t odd_off = odd * kAmxCols;
      TileMatMulI8<kTwoRows, false>(a0, a1, q.decoded_dim,
                                    chunk.panels + odd * panel_bytes, k_slices,
                                    c_curr, strip_rows, rows_per_slice, drain);
      store_d2q(last_off, d0, d1, m0, m1);
      AccumulateSingle<kQ2D, kD2Q, kQ2DMatch, kD2QMatch>(
          c_curr, q, q0, chunk.neg_norms + odd_off, /*is_first_panel=*/false,
          first_strip, last_mask, static_cast<uint32_t>(odd_off), strip_rows,
          s);
      if (next_a0 != nullptr) {
        TileMatMulI8<true, true>(next_a0, next_a1, q.decoded_dim, chunk.panels,
                                 k_slices, c_prev);
      }
    } else if (next_a0 != nullptr) {
      TileMatMulI8<true, true>(next_a0, next_a1, q.decoded_dim, chunk.panels,
                               k_slices, c_curr, strip_rows, rows_per_slice,
                               drain);
      store_d2q(last_off, d0, d1, m0, m1);
      std::swap(c_prev, c_curr);
    } else {
      drain(0, strip_rows);
      store_d2q(last_off, d0, d1, m0, m1);
    }
  }

  if constexpr (kQ2D) {
    return FinalizeStripQ2D<kQ2DMatch>(q, q0, chunk, s, strip_rows);
  }
  return 0.0;
}

// Scores all query strips against one unpacked document chunk under a single
// hoisted `ldtilecfg`, double-buffering C-tiles across panel pairs and strips.
template <bool kQ2D, bool kD2Q, bool kQ2DMatch, bool kD2QMatch>
HWY_NOINLINE double ScoreChunkAmx(const QueryView& q, const ChunkView& chunk,
                                  const ScratchView& s) {
  static_assert(kQ2D || kD2Q);
  const size_t k_slices = q.decoded_dim / kAmxInner;
  const size_t a1_off = kAmxRows * q.decoded_dim;
  const size_t full_queries = hwy::RoundDownTo(q.num_queries, kStripRows);
  const size_t rem = q.num_queries - full_queries;
  const bool has_two_row_tail = rem > kAmxRows;
  const bool has_pairs = chunk.num_panels >= kPairPanels;

  int32_t* c_prev = s.c_tiles;
  int32_t* c_curr = s.c_tiles + kQuadElems;
  double total_q2d = 0.0;

  if (has_pairs && (full_queries > 0 || has_two_row_tail)) {
    TileMatMulI8<true, true>(q.data,
                             full_queries > 0 ? q.data + a1_off : q.tail,
                             q.decoded_dim, chunk.panels, k_slices, c_prev);
  }

#pragma clang loop unroll(disable)
  for (size_t q0 = 0; q0 < full_queries; q0 += kStripRows) {
    const int8_t* a0 = q.data + q0 * q.decoded_dim;
    const size_t q_next = q0 + kStripRows;
    const int8_t* next_a0 = nullptr;
    const int8_t* next_a1 = nullptr;
    if (q_next < full_queries) {
      next_a0 = a0 + kStripRows * q.decoded_dim;
      next_a1 = next_a0 + a1_off;
    } else if (has_two_row_tail) {
      next_a0 = a0 + kStripRows * q.decoded_dim;
      next_a1 = q.tail;
    }
    total_q2d += ScoreStrip<kQ2D, kD2Q, true, true, kQ2DMatch, kD2QMatch>(
        a0, a0 + a1_off, next_a0, next_a1, q, q0, kStripRows, chunk, c_prev,
        c_curr, s);
  }

  if (has_two_row_tail) {
    total_q2d += ScoreStrip<kQ2D, kD2Q, true, false, kQ2DMatch, kD2QMatch>(
        q.data + full_queries * q.decoded_dim, q.tail, nullptr, nullptr, q,
        full_queries, rem, chunk, c_prev, c_curr, s);
  } else if (rem > 0) {
    const int8_t* a0 =
        rem == kAmxRows ? q.data + full_queries * q.decoded_dim : q.tail;
    if (has_pairs) {
      TileMatMulI8<false, true>(a0, nullptr, q.decoded_dim, chunk.panels,
                                k_slices, c_prev);
    }
    total_q2d += ScoreStrip<kQ2D, kD2Q, false, false, kQ2DMatch, kD2QMatch>(
        a0, nullptr, nullptr, nullptr, q, full_queries, rem, chunk, c_prev,
        c_curr, s);
  }

  hn::Tile64BRelease();
  return total_q2d;
}

template <bool kQ2D, bool kD2Q, bool kQ2DMatch, bool kD2QMatch>
void PrepareScratch(const TurboQuantPointCloudQuery& query,
                    size_t full_panel_bytes, size_t max_doc_panels,
                    size_t max_chunk_panels, AmxScratch& scratch) {
  const size_t num_queries = query.num_tokens();
  const size_t decoded_dim = query.decoded_dimension();
  const size_t needed_panels = std::min(max_doc_panels, max_chunk_panels);

  auto ensure = [](auto& buf, size_t min_size) {
    if (buf.size() < min_size) buf.resize(min_size);
  };
  ensure(scratch.c_tiles, 2 * kQuadElems);
  ensure(scratch.panel_buf, (needed_panels + kPairPanels) * full_panel_bytes);
  ensure(scratch.neg_norms, needed_panels * kAmxCols);
  if constexpr (kQ2D) {
    ensure(scratch.strip_min, kStripPanelElems);
    if (kQ2DMatch) ensure(scratch.strip_idx, kStripPanelElems);
    if (max_doc_panels > max_chunk_panels) {
      ensure(scratch.doc_min_dists, num_queries);
      if (kQ2DMatch) ensure(scratch.doc_min_mws, num_queries);
    }
  }
  if constexpr (kD2Q) {
    ensure(scratch.chunk_d2q, needed_panels * kAmxCols);
    if (kD2QMatch) ensure(scratch.chunk_d2q_mw, needed_panels * kAmxCols);
  }

  const size_t tail_queries = num_queries % kAmxRows;
  if (tail_queries != 0) {
    const size_t tile_bytes = kAmxRows * decoded_dim;
    ensure(scratch.query_tail, tile_bytes);
    const size_t tail_bytes = tail_queries * decoded_dim;
    std::memcpy(
        scratch.query_tail.data(),
        query.decoded_data() + (num_queries - tail_queries) * decoded_dim,
        tail_bytes);
    std::memset(scratch.query_tail.data() + tail_bytes, 0,
                tile_bytes - tail_bytes);
  }

  ensure(scratch.query_bias, num_queries);
  const int32_t* HWY_RESTRICT byte_sums = query.byte_sums();
  const float* HWY_RESTRICT scales = query.norm_scaling_factors();
  for (size_t q = 0; q < num_queries; ++q) {
    ABSL_DCHECK_GE(scales[q], 0.0f);
    scratch.query_bias[q] = kCentroidZeroPoint * byte_sums[q];
  }
  if constexpr (kD2Q) {
    ensure(scratch.neg_query_scales, num_queries);
    for (size_t q = 0; q < num_queries; ++q) {
      scratch.neg_query_scales[q] = -scales[q];
    }
  }
}

template <bool kQ2D, bool kD2Q, bool kQ2DMatch, bool kD2QMatch>
void ScoreDocsAmx(const TurboQuantPointCloudQuery& query,
                  const PackedChamferPanels& panels,
                  absl::Span<const GingerNodeId> doc_ids,
                  absl::Span<float> q2d_out, absl::Span<float> d2q_out,
                  size_t max_doc_panels) {
  static_assert(kQ2D || kD2Q);
  AmxScratch& scratch = GetAmxScratch();
  const size_t num_queries = query.num_tokens();
  const size_t full_panel_bytes = panels.panel_bytes * 2;
  const size_t max_chunk_panels = std::clamp(
      kChunkPanelBytes / full_panel_bytes, kMinChunkPanels, kMaxChunkPanels);
  const bool has_q_w = kQ2D && query.has_weights();
  const bool has_d_w = kD2Q && !panels.panel_weights.empty();
  static_assert(kQ2D || !kQ2DMatch);
  static_assert(kD2Q || !kD2QMatch);
  PrepareScratch<kQ2D, kD2Q, kQ2DMatch, kD2QMatch>(
      query, full_panel_bytes, max_doc_panels, max_chunk_panels, scratch);

  const float* const q_weights =
      has_q_w ? query.token_weights().data() : nullptr;
  const QueryView q_view = {
      .data = query.decoded_data(),
      .tail = scratch.query_tail.data(),
      .bias = scratch.query_bias.data(),
      .scales = query.norm_scaling_factors(),
      .weights = q_weights,
      .neg_scales = kD2Q ? scratch.neg_query_scales.data() : nullptr,
      .match_weights = kD2QMatch ? query.match_weights().data() : nullptr,
      .num_queries = num_queries,
      .decoded_dim = query.decoded_dimension(),
  };
  const ScratchView s_view = {
      .c_tiles = scratch.c_tiles.data(),
      .strip_min = kQ2D ? scratch.strip_min.data() : nullptr,
      .strip_idx = kQ2DMatch ? scratch.strip_idx.data() : nullptr,
      .chunk_d2q = kD2Q ? scratch.chunk_d2q.data() : nullptr,
      .chunk_d2q_mw = kD2QMatch ? scratch.chunk_d2q_mw.data() : nullptr,
      .doc_min_dists = kQ2D ? scratch.doc_min_dists.data() : nullptr,
      .doc_min_mws = kQ2DMatch ? scratch.doc_min_mws.data() : nullptr,
  };

  const double inv_nq = 1.0 / static_cast<double>(num_queries);
  for (size_t i = 0; i < doc_ids.size(); ++i) {
    const size_t doc_id = doc_ids[i];
    const size_t num_doc_tokens =
        panels.doc_offsets[doc_id + 1] - panels.doc_offsets[doc_id];
    if (num_doc_tokens == 0) {
      if constexpr (kQ2D) q2d_out[i] = 0.0f;
      if constexpr (kD2Q) d2q_out[i] = 0.0f;
      continue;
    }

    const size_t panel_start = panels.doc_panel_offsets[doc_id];
    const size_t num_doc_panels =
        panels.doc_panel_offsets[doc_id + 1] - panel_start;
    const size_t last_valid_len =
        num_doc_tokens - (num_doc_panels - 1) * kAmxCols;
    const bool single_chunk = num_doc_panels <= max_chunk_panels;

    double q2d_sum = 0.0;
    double d2q_sum = 0.0;
    for (size_t off = 0; off < num_doc_panels; off += max_chunk_panels) {
      const size_t chunk_panels =
          std::min(max_chunk_panels, num_doc_panels - off);
      const size_t chunk_last_valid =
          off + chunk_panels == num_doc_panels ? last_valid_len : kAmxCols;
      const size_t slot_off = (panel_start + off) * kAmxCols;
      UnpackPanelsAmx(panels, panel_start + off, chunk_panels,
                      scratch.panel_buf.data(), scratch.neg_norms.data());
      const ChunkView chunk = {
          .panels = scratch.panel_buf.data(),
          .neg_norms = scratch.neg_norms.data(),
          .doc_match_weights =
              kQ2DMatch ? panels.panel_match_weights.data() + slot_off
                        : nullptr,
          .num_panels = chunk_panels,
          .last_valid_len = chunk_last_valid,
          .single_chunk = single_chunk,
          .first_chunk = off == 0,
      };
      q2d_sum += ScoreChunkAmx<kQ2D, kD2Q, kQ2DMatch, kD2QMatch>(q_view, chunk,
                                                                 s_view);
      if constexpr (kD2Q) {
        auto finalize = [&](auto doc_weights_tag) {
          return FinalizeChunkD2Q<kD2QMatch, decltype(doc_weights_tag)::value>(
              scratch.chunk_d2q.data(), s_view.chunk_d2q_mw,
              scratch.neg_norms.data(),
              has_d_w ? panels.panel_weights.data() + slot_off : nullptr,
              chunk_panels, chunk_last_valid);
        };
        d2q_sum +=
            has_d_w ? finalize(std::true_type{}) : finalize(std::false_type{});
      }
    }
    if constexpr (kQ2D) {
      if (!single_chunk) {
        q2d_sum = 0.0;
        for (size_t q = 0; q < num_queries; ++q) {
          const double sw = has_q_w ? static_cast<double>(q_weights[q]) : 1.0;
          const double mw =
              kQ2DMatch ? static_cast<double>(scratch.doc_min_mws[q]) : 1.0;
          q2d_sum += sw * static_cast<double>(scratch.doc_min_dists[q]) * mw;
        }
      }
      q2d_out[i] = static_cast<float>(has_q_w ? q2d_sum : q2d_sum * inv_nq);
    }
    if constexpr (kD2Q) {
      d2q_out[i] = static_cast<float>(
          has_d_w ? d2q_sum : d2q_sum / static_cast<double>(num_doc_tokens));
    }
  }
}

#endif  // defined(HWY_NATIVE_TILE_64B_MATMUL_I8) &&
        // HWY_NATIVE_TILE_64B_MATMUL_I8

bool HaveChamferAmxImpl() {
#if defined(HWY_NATIVE_TILE_64B_MATMUL_I8) && HWY_NATIVE_TILE_64B_MATMUL_I8
  return hwy::HaveTile64BMatMulI8();
#else
  return false;
#endif
}

void ChamferDistanceAmxImpl(const TurboQuantPointCloudQuery& query,
                            const PackedChamferPanels& panels,
                            absl::Span<const GingerNodeId> doc_ids,
                            absl::Span<float> q2d_out,
                            absl::Span<float> d2q_out) {
#if defined(HWY_NATIVE_TILE_64B_MATMUL_I8) && HWY_NATIVE_TILE_64B_MATMUL_I8
  ABSL_CHECK(hwy::HaveTile64BMatMulI8());
  ABSL_CHECK(SupportsAmxLayout(query, panels));
  size_t max_doc_panels = 0;
  for (const GingerNodeId doc_id : doc_ids) {
    ABSL_DCHECK_GE(doc_id, 0);
    ABSL_DCHECK_LT(static_cast<size_t>(doc_id) + 1,
                   panels.doc_panel_offsets.size());
    max_doc_panels =
        std::max(max_doc_panels, panels.doc_panel_offsets[doc_id + 1] -
                                     panels.doc_panel_offsets[doc_id]);
  }
  if (max_doc_panels == 0) {
    std::fill(q2d_out.begin(), q2d_out.end(), 0.0f);
    std::fill(d2q_out.begin(), d2q_out.end(), 0.0f);
    return;
  }
  auto run = [&](auto q2d_tag, auto d2q_tag) {
    constexpr bool kQ = decltype(q2d_tag)::value, kD = decltype(d2q_tag)::value;
    auto score = [&](auto q2d_mw_tag, auto d2q_mw_tag) {
      ScoreDocsAmx<kQ, kD, decltype(q2d_mw_tag)::value,
                   decltype(d2q_mw_tag)::value>(query, panels, doc_ids, q2d_out,
                                                d2q_out, max_doc_panels);
    };
    // `std::bool_constant<kQ>` collapses to `false_type` when q2d is off, so
    // only valid combinations get instantiated.
    auto with_q2d_mw = [&](auto q2d_mw_tag) {
      if (kD && query.has_match_weights()) {
        score(q2d_mw_tag, std::bool_constant<kD>{});
      } else {
        score(q2d_mw_tag, std::false_type{});
      }
    };
    if (kQ && !panels.panel_match_weights.empty()) {
      with_q2d_mw(std::bool_constant<kQ>{});
    } else {
      with_q2d_mw(std::false_type{});
    }
  };
  if (!q2d_out.empty() && !d2q_out.empty()) {
    run(std::true_type{}, std::true_type{});
  } else if (!q2d_out.empty()) {
    run(std::true_type{}, std::false_type{});
  } else {
    ABSL_DCHECK(!d2q_out.empty());
    run(std::false_type{}, std::true_type{});
  }
#else
  (void)query, (void)panels, (void)doc_ids, (void)q2d_out, (void)d2q_out;
  HWY_ABORT("AMX-INT8 is not available");
#endif
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace ginger::chamfer_internal
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace ginger::chamfer_internal {

HWY_EXPORT(HaveChamferAmxImpl);
HWY_EXPORT(ChamferDistanceAmxImpl);

bool HaveChamferAmx() { return HWY_DYNAMIC_DISPATCH(HaveChamferAmxImpl)(); }

bool ChamferAmxSupports(const TurboQuantPointCloudQuery& query,
                        const PackedChamferPanels& panels) {
  return SupportsAmxLayout(query, panels);
}

void ChamferDistanceAmx(const TurboQuantPointCloudQuery& query,
                        const PackedChamferPanels& panels,
                        absl::Span<const GingerNodeId> doc_ids,
                        absl::Span<float> q2d_out, absl::Span<float> d2q_out) {
  ABSL_CHECK(HaveChamferAmx());
  ABSL_CHECK(q2d_out.empty() || q2d_out.size() == doc_ids.size());
  ABSL_CHECK(d2q_out.empty() || d2q_out.size() == doc_ids.size());
  if (doc_ids.empty() || (q2d_out.empty() && d2q_out.empty())) return;
  if (query.num_tokens() == 0) {
    std::fill(q2d_out.begin(), q2d_out.end(), 0.0f);
    std::fill(d2q_out.begin(), d2q_out.end(), 0.0f);
    return;
  }
  HWY_DYNAMIC_DISPATCH(ChamferDistanceAmxImpl)(query, panels, doc_ids, q2d_out,
                                               d2q_out);
}

}  // namespace ginger::chamfer_internal
#endif  // HWY_ONCE
