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

#include "ginger/turboquant/chamfer/chamfer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "ginger/internal/parallel_for_with_status.h"
#include "ginger/internal/per_worker.h"
#include "ginger/internal/validation.h"
#include "ginger/turboquant/chamfer/chamfer_amx.h"
#include "ginger/turboquant/chamfer/point_cloud_query.h"
#include "ginger/turboquant/codebooks/codebooks.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/layout/norm_storage.h"
#include "ginger/turboquant/types/distance_metric.h"
#include "ginger/types.h"
#include "ginger/internal/scheduler_reference_stub.h"
#include "parlay/parallel.h"

#undef HWY_TARGET_INCLUDE
// clang-format off
#define HWY_TARGET_INCLUDE "ginger/turboquant/chamfer/chamfer.cc"
// clang-format on
#include "hwy/aligned_allocator.h"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"

// Reinclude guard to prevent redefining ChamferWorkspace.
#ifndef GINGER_TURBOQUANT_CHAMFER_CHAMFER_CC_WORKSPACE_
#define GINGER_TURBOQUANT_CHAMFER_CHAMFER_CC_WORKSPACE_

namespace ginger {

// Reusable thread-local memory workspace used during Chamfer scoring.
struct ChamferWorkspace {
  // Candidate DB panel metadata for the current batch of neighbor documents.
  // Let `N = hn::Lanes(uint8)`. A panel is a group of `N/4` points. The GEMM
  // uses 4 dimensions per point in a panel because `SumOfMulQuadAccumulate`
  // takes N bytes and outputs N/4 int32 scores.
  std::vector<size_t> panel_indices;
  std::vector<uint32_t> panel_to_doc;
  std::vector<uint8_t> panel_valid_len;

  // Buffers for unpacking 4-bit indices into 8-bit codebook entries and
  // accumulating per-panel doc-to-query minimums within the current block.
  hwy::AlignedVector<uint8_t> panel_buf;
  hwy::AlignedVector<float> block_norms;
  hwy::AlignedVector<float> block_panel_mins;
  hwy::AlignedVector<float> block_panel_mws;

  // Row-major [batch_neighbors x num_queries] q2d minimums (and winning doc
  // match weights when `dataset.has_match_weights()`).
  std::vector<float> doc_min_dists;
  std::vector<float> doc_min_mws;

  // Per-document sum of doc-to-query minimum distances for the current batch.
  std::vector<double> doc_d2q_sums;

  // Resizes per-batch metadata and initializes active directional accumulators.
  template <bool kQ2D, bool kD2Q>
  void PrepareForBatch(size_t total_panels, size_t num_docs,
                       size_t num_query_tokens, bool has_doc_mw) {
    panel_indices.resize(total_panels);
    panel_to_doc.resize(total_panels);
    panel_valid_len.resize(total_panels);
    if constexpr (kQ2D) {
      doc_min_dists.assign(num_docs * num_query_tokens,
                           std::numeric_limits<float>::infinity());
      if (has_doc_mw) doc_min_mws.assign(num_docs * num_query_tokens, 0.0f);
    }
    if constexpr (kD2Q) {
      doc_d2q_sums.assign(num_docs, 0.0);
    }
  }
};

// Number of panels unpacked into scratch buffers per GEMM block.
constexpr size_t kPanelsPerBlock = 8;

// SIMD-target-dependent panel geometry for 4-bit Chamfer panels.
struct PanelGeometry {
  size_t lanes = 0;
  size_t num_dim_chunks = 0;
  size_t stride = 0;
  size_t points_per_panel = 0;
  size_t panel_bytes = 0;
  size_t full_panel_bytes = 0;
};

}  // namespace ginger

#endif  // GINGER_TURBOQUANT_CHAMFER_CHAMFER_CC_WORKSPACE_

HWY_BEFORE_NAMESPACE();

#include "ginger/turboquant/many_to_many/decode_db-inl.h"
#include "ginger/turboquant/many_to_many/decode_queries-inl.h"
#include "ginger/turboquant/many_to_many/gemm_loop-inl.h"

namespace ginger {

namespace HWY_NAMESPACE {
namespace {

namespace hn = hwy::HWY_NAMESPACE;
namespace rg = ::ginger::HWY_NAMESPACE;
using ::ginger::turboquant_codebooks::kTurboQuantCentroidsInt8;
using ::ginger::turboquant_codebooks::kTurboQuantCentroidsUint8;
using rg::DbPanelNumPoints;
using rg::DequantizeNibbles;
using rg::ForIndex;
using rg::RunQueryLoop;
using rg::TransposeToTiles;

// Returns SIMD-target-dependent panel geometry for `coded_bytes` per token.
PanelGeometry GetPanelGeometryImpl(size_t coded_bytes) {
  const size_t N = hn::Lanes(hn::ScalableTag<uint8_t>());
  const size_t num_dim_chunks = hwy::DivCeil(coded_bytes, N);
  const size_t points_per_panel = DbPanelNumPoints();
  const size_t tiles_per_chunk = N / 2;
  const size_t full_panel_bytes = num_dim_chunks * tiles_per_chunk * N;
  ABSL_CHECK_EQ((full_panel_bytes / N) % 2, 0);
  const size_t stride = num_dim_chunks * N;
  const size_t panel_bytes = full_panel_bytes / 2;
  ABSL_CHECK_EQ(panel_bytes, points_per_panel * stride);
  return PanelGeometry{
      .lanes = N,
      .num_dim_chunks = num_dim_chunks,
      .stride = stride,
      .points_per_panel = points_per_panel,
      .panel_bytes = panel_bytes,
      .full_panel_bytes = full_panel_bytes,
  };
}

// Transposes one panel of `points_per_panel` contiguous rows (stride =
// `num_dim_chunks * N`) in place into interleaved packed 4-bit tiles.
// `temp_panel` must have size at least `2 * points_per_panel * stride` and must
// not alias `panel`.
HWY_INLINE void TransposePanelInPlace(uint8_t* HWY_RESTRICT panel,
                                      size_t num_dim_chunks,
                                      uint8_t* HWY_RESTRICT temp_panel) {
  if (num_dim_chunks == 0) return;
  using Uint8 = hn::ScalableTag<uint8_t>;
  const Uint8 u8;
  const hn::ScalableTag<uint32_t> u32;
  const size_t N = hn::Lanes(u8);
  const size_t stride = num_dim_chunks * N;
  const size_t points_per_panel = N / 4;
  const size_t tiles_per_chunk = N / 2;
  const hn::Vec<Uint8> mask = hn::Set(u8, 0x0F);

  for (size_t point_idx = 0; point_idx < points_per_panel; point_idx += 4) {
    const size_t num_points = std::min(size_t{4}, points_per_panel - point_idx);
    for (size_t chunk_idx = 0; chunk_idx < num_dim_chunks; ++chunk_idx) {
      VEC_GROUP_DEFINE(u8, even_nibbles);
      VEC_GROUP_DEFINE(u8, odd_nibbles);
      ForIndex<4>([&](auto i) {
        if (i.value < num_points) {
          const uint8_t* token_ptr = panel + (point_idx + i.value) * stride;
          const hn::Vec<Uint8> packed_nibbles =
              hn::LoadU(u8, token_ptr + chunk_idx * N);
          VEC_GROUP_ACCESSOR(even_nibbles)(i) = hn::And(packed_nibbles, mask);
          VEC_GROUP_ACCESSOR(odd_nibbles)(i) =
              hn::ShiftRight<4>(packed_nibbles);
        } else {
          VEC_GROUP_ACCESSOR(even_nibbles)(i) = hn::Zero(u8);
          VEC_GROUP_ACCESSOR(odd_nibbles)(i) = hn::Zero(u8);
        }
      });
      const size_t chunk_byte_offset = chunk_idx * tiles_per_chunk * N;
      TransposeToTiles(u32, even_nibbles0, even_nibbles1, even_nibbles2,
                       even_nibbles3, temp_panel, chunk_byte_offset, N,
                       point_idx);
      TransposeToTiles(u32, odd_nibbles0, odd_nibbles1, odd_nibbles2,
                       odd_nibbles3, temp_panel,
                       chunk_byte_offset + points_per_panel * N, N, point_idx);
    }
  }

  // Pack consecutive pairs of 4-bit index tiles into single byte tiles.
  const size_t num_tile_pairs = (num_dim_chunks * tiles_per_chunk) / 2;
  for (size_t pair_idx = 0; pair_idx < num_tile_pairs; ++pair_idx) {
    const hn::Vec<Uint8> even_tile =
        hn::LoadU(u8, temp_panel + (2 * pair_idx) * N);
    const hn::Vec<Uint8> odd_tile =
        hn::LoadU(u8, temp_panel + (2 * pair_idx + 1) * N);
    hn::StoreU(hn::Or(even_tile, hn::ShiftLeft<4>(odd_tile)), u8,
               panel + pair_idx * N);
  }
}

// Exact inverse of `TransposeToTiles`: gathers 4 points' u32 words from tile
// rows and deinterleaves them back into 4 per-point byte vectors.
HWY_INLINE void UntransposeFromTiles(const hn::ScalableTag<uint32_t>& u32,
                                     const uint8_t* temp_panel,
                                     size_t tile_base, size_t N, size_t pi,
                                     hn::Vec<hn::ScalableTag<uint8_t>>& v0,
                                     hn::Vec<hn::ScalableTag<uint8_t>>& v1,
                                     hn::Vec<hn::ScalableTag<uint8_t>>& v2,
                                     hn::Vec<hn::ScalableTag<uint8_t>>& v3) {
  HWY_ALIGN uint32_t buf[HWY_MAX_LANES_D(hn::ScalableTag<uint32_t>) * 4];
  auto* dst = reinterpret_cast<uint8_t*>(buf);
  for (size_t g = 0; g < N / 4; ++g) {
    std::memcpy(dst + g * 16, temp_panel + tile_base + g * N + pi * 4, 16);
  }
  hn::Vec<hn::ScalableTag<uint32_t>> p0;
  hn::Vec<hn::ScalableTag<uint32_t>> p1;
  hn::Vec<hn::ScalableTag<uint32_t>> p2;
  hn::Vec<hn::ScalableTag<uint32_t>> p3;
  hn::LoadInterleaved4(u32, buf, p0, p1, p2, p3);
  const hn::ScalableTag<uint8_t> u8;
  v0 = hn::BitCast(u8, p0);
  v1 = hn::BitCast(u8, p1);
  v2 = hn::BitCast(u8, p2);
  v3 = hn::BitCast(u8, p3);
}

// Exact inverse of `TransposePanelInPlace`: unpacks paired 4-bit tiles from
// `src_panel` into `temp_panel`, then untransposes and repacks rows into
// `dst_rows`. `src_panel` and `dst_rows` may alias for in-place operation;
// `temp_panel` must not alias either buffer.
HWY_INLINE void UntransposePanel(const uint8_t* src_panel,
                                 size_t num_dim_chunks,
                                 uint8_t* HWY_RESTRICT temp_panel,
                                 uint8_t* dst_rows) {
  if (num_dim_chunks == 0) return;
  using Uint8 = hn::ScalableTag<uint8_t>;
  const Uint8 u8;
  const hn::ScalableTag<uint32_t> u32;
  const size_t N = hn::Lanes(u8);
  const size_t stride = num_dim_chunks * N;
  const size_t points_per_panel = N / 4;
  const size_t tiles_per_chunk = N / 2;
  const hn::Vec<Uint8> mask = hn::Set(u8, 0x0F);

  const size_t num_tile_pairs = (num_dim_chunks * tiles_per_chunk) / 2;
  for (size_t pair_idx = 0; pair_idx < num_tile_pairs; ++pair_idx) {
    const hn::Vec<Uint8> packed = hn::LoadU(u8, src_panel + pair_idx * N);
    hn::StoreU(hn::And(packed, mask), u8, temp_panel + (2 * pair_idx) * N);
    hn::StoreU(hn::ShiftRight<4>(packed), u8,
               temp_panel + (2 * pair_idx + 1) * N);
  }

  for (size_t point_idx = 0; point_idx < points_per_panel; point_idx += 4) {
    const size_t num_points = std::min(size_t{4}, points_per_panel - point_idx);
    for (size_t chunk_idx = 0; chunk_idx < num_dim_chunks; ++chunk_idx) {
      const size_t chunk_byte_offset = chunk_idx * tiles_per_chunk * N;
      VEC_GROUP_DEFINE(u8, even_nibbles);
      VEC_GROUP_DEFINE(u8, odd_nibbles);
      UntransposeFromTiles(u32, temp_panel, chunk_byte_offset, N, point_idx,
                           even_nibbles0, even_nibbles1, even_nibbles2,
                           even_nibbles3);
      UntransposeFromTiles(
          u32, temp_panel, chunk_byte_offset + points_per_panel * N, N,
          point_idx, odd_nibbles0, odd_nibbles1, odd_nibbles2, odd_nibbles3);
      ForIndex<4>([&](auto i) {
        if (i.value < num_points) {
          uint8_t* token_ptr = dst_rows + (point_idx + i.value) * stride;
          const hn::Vec<Uint8> packed =
              hn::Or(VEC_GROUP_ACCESSOR(even_nibbles)(i),
                     hn::ShiftLeft<4>(VEC_GROUP_ACCESSOR(odd_nibbles)(i)));
          hn::StoreU(packed, u8, token_ptr + chunk_idx * N);
        }
      });
    }
  }
}

void TransposePanelsInPlaceRangeImpl(uint8_t* data, size_t begin_panel,
                                     size_t end_panel, size_t panel_bytes,
                                     size_t num_dim_chunks,
                                     size_t points_per_panel,
                                     uint8_t* HWY_RESTRICT temp_panel) {
  ABSL_CHECK_EQ(points_per_panel, DbPanelNumPoints());
  for (size_t p = begin_panel; p < end_panel; ++p) {
    TransposePanelInPlace(data + p * panel_bytes, num_dim_chunks, temp_panel);
  }
}

void UntransposePanelsInPlaceRangeImpl(uint8_t* data, size_t begin_panel,
                                       size_t end_panel, size_t panel_bytes,
                                       size_t num_dim_chunks,
                                       size_t points_per_panel,
                                       uint8_t* HWY_RESTRICT temp_panel) {
  ABSL_CHECK_EQ(points_per_panel, DbPanelNumPoints());
  for (size_t p = begin_panel; p < end_panel; ++p) {
    uint8_t* panel_ptr = data + p * panel_bytes;
    UntransposePanel(panel_ptr, num_dim_chunks, temp_panel, panel_ptr);
  }
}

TurboQuantPointCloudQuery DecodeQueryFromDocImpl(
    const uint8_t* data, const float* panel_norms, size_t dimensionality,
    size_t coded_bytes, size_t panel_bytes, size_t points_per_panel,
    size_t panel_start, size_t num_doc_tokens, size_t num_selected,
    bool is_transposed, std::vector<float> selected_weights,
    std::vector<float> selected_match_weights) {
  using Int8 = hn::ScalableTag<int8_t>;
  using Uint8 = hn::ScalableTag<uint8_t>;
  using Int32 = hn::ScalableTag<int32_t>;
  const Int8 i8;
  const Uint8 u8;
  const Int32 i32;
  const size_t N = hn::Lanes(u8);
  ABSL_CHECK_EQ(points_per_panel, DbPanelNumPoints());

  const size_t num_dim_chunks = hwy::DivCeil(coded_bytes, N);
  const size_t stride = num_dim_chunks * N;
  const size_t decoded_dim = num_dim_chunks * 2 * N;
  const size_t num_full_chunks = coded_bytes / N;
  const size_t remainder = coded_bytes % N;

  hwy::AlignedVector<int8_t> decoded_data(num_selected * decoded_dim, 0);
  std::vector<int32_t> byte_sums(num_selected);
  std::vector<float> norm_scaling_factors(num_selected);

  thread_local hwy::AlignedVector<uint8_t> temp_panel;
  thread_local hwy::AlignedVector<uint8_t> panel_rows;
  if (is_transposed) {
    if (temp_panel.size() < panel_bytes * 2) {
      temp_panel.resize(panel_bytes * 2);
    }
    if (panel_rows.size() < panel_bytes) {
      panel_rows.resize(panel_bytes);
    }
  }

  const hn::Vec<Uint8> mask = hn::Set(u8, 0x0F);
  const hn::Vec<Int8> centroids =
      hn::LoadDup128(i8, kTurboQuantCentroidsInt8.data());
  const hn::Vec<Uint8> ones = hn::Set(u8, uint8_t{1});
  const auto valid_mask = remainder > 0
                              ? hn::RebindMask(i8, hn::FirstN(u8, remainder))
                              : hn::FirstN(i8, N);

  const size_t slot_base = panel_start * points_per_panel;
  size_t cached_panel = std::numeric_limits<size_t>::max();
  for (size_t i = 0; i < num_selected; ++i) {
    const size_t tok = (num_selected < num_doc_tokens)
                           ? (i * num_doc_tokens) / num_selected
                           : i;
    const uint8_t* row = nullptr;
    if (is_transposed) {
      const size_t panel_in_doc = tok / points_per_panel;
      if (panel_in_doc != cached_panel) {
        UntransposePanel(data + (panel_start + panel_in_doc) * panel_bytes,
                         num_dim_chunks, temp_panel.data(), panel_rows.data());
        cached_panel = panel_in_doc;
      }
      row = panel_rows.data() + (tok % points_per_panel) * stride;
    } else {
      row = data + (slot_base + tok) * stride;
    }

    int8_t* out = decoded_data.data() + i * decoded_dim;
    for (size_t c = 0; c < num_full_chunks; ++c) {
      const auto nibbles = hn::LoadU(u8, row + c * N);
      hn::Vec<Int8> q_even;
      hn::Vec<Int8> q_odd;
      DequantizeNibbles<Int8, Uint8>(i8, mask, centroids, nibbles, q_even,
                                     q_odd);
      hn::StoreU(q_even, i8, out + c * 2 * N);
      hn::StoreU(q_odd, i8, out + c * 2 * N + N);
    }
    if (remainder > 0) {
      const size_t c = num_full_chunks;
      const auto nibbles = hn::LoadU(u8, row + c * N);
      hn::Vec<Int8> q_even;
      hn::Vec<Int8> q_odd;
      DequantizeNibbles<Int8, Uint8>(i8, mask, centroids, nibbles, q_even,
                                     q_odd);
      hn::StoreU(hn::IfThenElseZero(valid_mask, q_even), i8, out + c * 2 * N);
      hn::StoreU(hn::IfThenElseZero(valid_mask, q_odd), i8,
                 out + c * 2 * N + N);
    }
    if (dimensionality > 0 && dimensionality % 2 != 0) {
      const size_t last_byte = coded_bytes - 1;
      const size_t chunk = last_byte / N;
      const size_t lane = last_byte % N;
      out[chunk * 2 * N + N + lane] = 0;
    }

    hn::Vec<Int32> accum = hn::Zero(i32);
    for (size_t j = 0; j < num_dim_chunks * 2; ++j) {
      const auto v = hn::LoadU(i8, out + j * N);
      accum = hn::SumOfMulQuadAccumulate(i32, ones, v, accum);
    }
    byte_sums[i] = hn::ReduceSum(i32, accum);
    norm_scaling_factors[i] = panel_norms[slot_base + tok];
  }

  return TurboQuantPointCloudQuery(
      std::move(decoded_data), std::move(byte_sums),
      std::move(norm_scaling_factors), num_selected, decoded_dim,
      std::move(selected_weights), std::move(selected_match_weights));
}

// Batched horizontal reduction of 4 full-width accumulator vectors into a
// single quarter-width SIMD register containing the 4 scalar minimums.
// Requires >= 16 lanes (AVX-512) so that quarter-width vectors have 4 lanes.
//
// Reduction tree algebra:
//   Step 1 (Fold in half):      h_i = Min(LowerHalf(v_i), UpperHalf(v_i))
//   Step 2 (Fold to quarter):   q_i = Min(LowerHalf(h_i), UpperHalf(h_i))
//   Step 3 (Interleave & Min):  s02 = Min(InterleaveLo/Hi(q0, q2))
//                               s13 = Min(InterleaveLo/Hi(q1, q3))
//   Step 4 (Final Packing):     res = Min(InterleaveLo(s02, s13),
//                                         InterleaveHi(s02, s13))
//
// Result: Lane indices [0, 1, 2, 3] directly hold min(v0), min(v1), min(v2),
// min(v3).
template <class D, class DH, class DQ>
HWY_INLINE hn::Vec<DQ> Reduce4VectorsMin(D d_tag, DH dh, DQ dq, hn::Vec<D> v0,
                                         hn::Vec<D> v1, hn::Vec<D> v2,
                                         hn::Vec<D> v3) {
  const hn::Vec<DH> half0 =
      hn::Min(hn::LowerHalf(dh, v0), hn::UpperHalf(dh, v0));
  const hn::Vec<DH> half1 =
      hn::Min(hn::LowerHalf(dh, v1), hn::UpperHalf(dh, v1));
  const hn::Vec<DH> half2 =
      hn::Min(hn::LowerHalf(dh, v2), hn::UpperHalf(dh, v2));
  const hn::Vec<DH> half3 =
      hn::Min(hn::LowerHalf(dh, v3), hn::UpperHalf(dh, v3));

  const hn::Vec<DQ> quarter0 =
      hn::Min(hn::LowerHalf(dq, half0), hn::UpperHalf(dq, half0));
  const hn::Vec<DQ> quarter1 =
      hn::Min(hn::LowerHalf(dq, half1), hn::UpperHalf(dq, half1));
  const hn::Vec<DQ> quarter2 =
      hn::Min(hn::LowerHalf(dq, half2), hn::UpperHalf(dq, half2));
  const hn::Vec<DQ> quarter3 =
      hn::Min(hn::LowerHalf(dq, half3), hn::UpperHalf(dq, half3));

  const hn::Vec<DQ> min_quarter_02 =
      hn::Min(hn::InterleaveLower(dq, quarter0, quarter2),
              hn::InterleaveUpper(dq, quarter0, quarter2));
  const hn::Vec<DQ> min_quarter_13 =
      hn::Min(hn::InterleaveLower(dq, quarter1, quarter3),
              hn::InterleaveUpper(dq, quarter1, quarter3));

  const hn::Vec<DQ> interleaved_lo =
      hn::InterleaveLower(dq, min_quarter_02, min_quarter_13);
  const hn::Vec<DQ> interleaved_hi =
      hn::InterleaveUpper(dq, min_quarter_02, min_quarter_13);
  return hn::Min(interleaved_lo, interleaved_hi);
}

// Unpacks up to `num_block_panels` pre-transposed 4-bit panels starting at
// `panel_block_start` into 8-bit quantized centroid values in
// `workspace.panel_buf` and copies corresponding panel norms into
// `workspace.block_norms`.
void UnpackPanelBlock(const TurboQuantChamferDataset& dataset,
                      size_t panel_block_start, size_t num_block_panels,
                      ChamferWorkspace& workspace) {
  using Int8 = hn::ScalableTag<int8_t>;
  using Uint8 = hn::ScalableTag<uint8_t>;
  const Int8 di8;
  const Uint8 du8;
  const size_t N = hn::Lanes(di8);
  const size_t points_per_panel = dataset.points_per_panel();
  const size_t panel_bytes = dataset.panel_bytes();
  const size_t full_panel_bytes = panel_bytes * 2;
  const size_t num_tile_pairs = full_panel_bytes / (2 * N);

  const uint8_t* HWY_RESTRICT all_panels = dataset.transposed_panels();
  const float* HWY_RESTRICT all_norms = dataset.panel_norms();
  const hn::Vec<Uint8> mask = hn::Set(du8, 0x0F);
  const hn::Vec<Uint8> centroids =
      hn::LoadDup128(du8, kTurboQuantCentroidsUint8.data());

  for (size_t panel_in_block = 0; panel_in_block < num_block_panels;
       ++panel_in_block) {
    const size_t panel_idx =
        workspace.panel_indices[panel_block_start + panel_in_block];
    const uint8_t* HWY_RESTRICT src = all_panels + panel_idx * panel_bytes;
    uint8_t* HWY_RESTRICT dst =
        workspace.panel_buf.data() + panel_in_block * full_panel_bytes;
    for (size_t pair_idx = 0; pair_idx < num_tile_pairs;
         ++pair_idx, src += N, dst += 2 * N) {
      const hn::Vec<Uint8> packed_indices = hn::LoadU(du8, src);
      hn::StoreU(hn::TableLookupBytes(centroids, hn::And(packed_indices, mask)),
                 du8, dst);
      hn::StoreU(
          hn::TableLookupBytes(centroids, hn::ShiftRight<4>(packed_indices)),
          du8, dst + N);
    }
    // Gather norm scaling factors for this panel.
    std::copy_n(
        all_norms + panel_idx * points_per_panel, points_per_panel,
        workspace.block_norms.begin() + panel_in_block * points_per_panel);
  }
}

// Reduces panel distance scores into per-query document minimums (`doc_min_row`
// when `kQ2D`) and/or per-lane panel minimums (`panel_min` when `kD2Q`),
// masking out invalid trailing lanes for q2d when `kMasked` is true.
template <size_t kQueriesPerBatch, bool kQ2D, bool kD2Q, bool kMasked,
          bool kQ2DMatch, bool kD2QMatch, class ScoresAccessor>
void ReducePanelScores(
    ScoresAccessor scores_accessor, float* HWY_RESTRICT doc_min_row,
    float* HWY_RESTRICT doc_mw_row, const float* HWY_RESTRICT panel_doc_mw,
    float* HWY_RESTRICT panel_min, float* HWY_RESTRICT panel_mw,
    const float* HWY_RESTRICT query_mw, size_t query_start_idx,
    size_t num_active_queries, size_t valid_len) {
  static_assert(kQ2D || kD2Q);
  using Float = hn::ScalableTag<float>;
  const Float df;

  if constexpr (kD2Q) {
    if constexpr (kD2QMatch) {
      hn::Vec<Float> dmin =
          query_start_idx == 0
              ? scores_accessor(std::integral_constant<size_t, 0>{})
              : hn::Load(df, panel_min);
      hn::Vec<Float> dmw = query_start_idx == 0 ? hn::Set(df, query_mw[0])
                                                : hn::Load(df, panel_mw);
      ForIndex<kQueriesPerBatch>([&](auto q_tag) HWY_ATTR {
        constexpr size_t q = decltype(q_tag)::value;
        if ((query_start_idx > 0 || q > 0) && q < num_active_queries) {
          const hn::Vec<Float> s = scores_accessor(q_tag);
          const hn::Mask<Float> lt = hn::Lt(s, dmin);
          dmin = hn::IfThenElse(lt, s, dmin);
          dmw = hn::IfThenElse(lt, hn::Set(df, query_mw[query_start_idx + q]),
                               dmw);
        }
      });
      hn::Store(dmin, df, panel_min);
      hn::Store(dmw, df, panel_mw);
    } else {
      hn::Vec<Float> batch_dmin;
      if constexpr (kQueriesPerBatch == 4) {
        if (num_active_queries == 4) {
          batch_dmin = hn::Min(
              hn::Min(scores_accessor(std::integral_constant<size_t, 0>{}),
                      scores_accessor(std::integral_constant<size_t, 1>{})),
              hn::Min(scores_accessor(std::integral_constant<size_t, 2>{}),
                      scores_accessor(std::integral_constant<size_t, 3>{})));
        }
      }
      if (kQueriesPerBatch != 4 || num_active_queries != 4) {
        batch_dmin = scores_accessor(std::integral_constant<size_t, 0>{});
        ForIndex<kQueriesPerBatch - 1>([&](auto tail_tag) HWY_ATTR {
          constexpr size_t q = 1 + decltype(tail_tag)::value;
          if (q < num_active_queries) {
            batch_dmin =
                hn::Min(batch_dmin,
                        scores_accessor(std::integral_constant<size_t, q>{}));
          }
        });
      }
      const hn::Vec<Float> updated =
          query_start_idx == 0 ? batch_dmin
                               : hn::Min(hn::Load(df, panel_min), batch_dmin);
      hn::Store(updated, df, panel_min);
    }
  }

  if constexpr (kQ2D) {
    const hn::Mask<Float> mask = hn::FirstN(df, valid_len);
    const hn::Vec<Float> inf =
        hn::Set(df, std::numeric_limits<float>::infinity());

    auto get_score = [&](auto query_idx_tag) HWY_ATTR -> hn::Vec<Float> {
      const hn::Vec<Float> raw_scores = scores_accessor(query_idx_tag);
      if constexpr (kMasked) {
        return hn::IfThenElse(mask, raw_scores, inf);
      } else {
        return raw_scores;
      }
    };

    if constexpr (kQ2DMatch) {
      ForIndex<kQueriesPerBatch>([&](auto q_tag) HWY_ATTR {
        constexpr size_t q = decltype(q_tag)::value;
        if (q < num_active_queries) {
          const hn::Vec<Float> s = get_score(q_tag);
          const hn::Vec<Float> vmin = hn::MinOfLanes(df, s);
          const float pmin = hn::GetLane(vmin);
          const size_t qi = query_start_idx + q;
          if (pmin < doc_min_row[qi]) {
            doc_min_row[qi] = pmin;
            const intptr_t lane = hn::FindFirstTrue(df, hn::Eq(s, vmin));
            doc_mw_row[qi] = lane >= 0 ? panel_doc_mw[lane] : 0.0f;
          }
        }
      });
      return;
    }

    auto reduce_single_query = [&](auto query_idx_tag) HWY_ATTR {
      constexpr size_t batch_offset = decltype(query_idx_tag)::value;
      if (batch_offset < num_active_queries) {
        const float panel_min_score =
            hn::GetLane(hn::MinOfLanes(df, get_score(query_idx_tag)));
        doc_min_row[query_start_idx + batch_offset] = std::min(
            doc_min_row[query_start_idx + batch_offset], panel_min_score);
      }
    };

    if constexpr (kQueriesPerBatch >= 4) {
      if (hn::Lanes(df) == 16 && num_active_queries >= 4) {
        const hn::Half<decltype(df)> dh;
        const hn::Half<decltype(dh)> dq;
        using DQ = decltype(dq);
        const hn::Vec<DQ> batch_min_scores = Reduce4VectorsMin(
            df, dh, dq, get_score(std::integral_constant<size_t, 0>{}),
            get_score(std::integral_constant<size_t, 1>{}),
            get_score(std::integral_constant<size_t, 2>{}),
            get_score(std::integral_constant<size_t, 3>{}));
        const hn::Vec<DQ> cur_min_scores =
            hn::LoadU(dq, doc_min_row + query_start_idx);
        hn::StoreU(hn::Min(cur_min_scores, batch_min_scores), dq,
                   doc_min_row + query_start_idx);

        ForIndex<kQueriesPerBatch - 4>([&](auto tail_idx_tag) HWY_ATTR {
          constexpr size_t tail_idx = decltype(tail_idx_tag)::value;
          reduce_single_query(std::integral_constant<size_t, 4 + tail_idx>{});
        });
        return;
      }
    }

    ForIndex<kQueriesPerBatch>(reduce_single_query);
  }
}

template <bool kQ2D, bool kD2Q, bool kQ2DMatch, bool kD2QMatch>
void ComputeMinDistances(const TurboQuantPointCloudQuery& query,
                         const TurboQuantChamferDataset& dataset,
                         ChamferWorkspace& workspace) {
  static_assert(kQ2D || kD2Q);
  using Int8 = hn::ScalableTag<int8_t>;
  using Float = hn::ScalableTag<float>;
  const Int8 di8;
  const Float df;
  const size_t N = hn::Lanes(di8);
  const size_t points_per_panel = dataset.points_per_panel();
  const size_t panel_bytes = dataset.panel_bytes();
  const size_t num_queries = query.num_tokens();
  const size_t num_panels = workspace.panel_indices.size();
  if (num_queries == 0 || num_panels == 0) return;

  const size_t full_panel_bytes = panel_bytes * 2;
  const size_t total_tiles = full_panel_bytes / N;
  const absl::Span<const float> all_doc_mw = dataset.panel_match_weights();
  const float* const query_mw =
      kD2QMatch ? query.match_weights().data() : nullptr;

  const DecodedQueryView decoded_query_view{
      .decoded_data = query.decoded_data(),
      .byte_sums = query.byte_sums(),
      .norm_scaling_factors = query.norm_scaling_factors(),
      .squared_norms = nullptr,
      .decoded_dimension = query.decoded_dimension(),
      .is_l2 = false,
  };

  for (size_t panel_block_start = 0; panel_block_start < num_panels;
       panel_block_start += kPanelsPerBlock) {
    const size_t num_block_panels =
        std::min(kPanelsPerBlock, num_panels - panel_block_start);
    UnpackPanelBlock(dataset, panel_block_start, num_block_panels, workspace);

    auto panel_ptr = [&](size_t panel_in_block) {
      return workspace.panel_buf.data() + panel_in_block * full_panel_bytes;
    };

    constexpr int kQueriesPerBatch = 4;
    auto score_consumer = [&](auto scores_accessor, size_t query_start_idx,
                              size_t num_active_queries,
                              size_t local_panel_base_idx) HWY_ATTR {
      float* HWY_RESTRICT panel_min =
          kD2Q ? workspace.block_panel_mins.data() + local_panel_base_idx
               : nullptr;
      float* HWY_RESTRICT panel_mw =
          kD2QMatch ? workspace.block_panel_mws.data() + local_panel_base_idx
                    : nullptr;
      if constexpr (!kQ2D) {
        ReducePanelScores<kQueriesPerBatch, false, true, false, false,
                          kD2QMatch>(
            scores_accessor, nullptr, nullptr, nullptr, panel_min, panel_mw,
            query_mw, query_start_idx, num_active_queries, points_per_panel);
      } else {
        const size_t global_panel_idx =
            panel_block_start + local_panel_base_idx / points_per_panel;
        const size_t doc_idx = workspace.panel_to_doc[global_panel_idx];
        const size_t valid_len = workspace.panel_valid_len[global_panel_idx];
        float* HWY_RESTRICT doc_min_row =
            workspace.doc_min_dists.data() + doc_idx * num_queries;
        float* HWY_RESTRICT doc_mw_row =
            kQ2DMatch ? workspace.doc_min_mws.data() + doc_idx * num_queries
                      : nullptr;
        const float* HWY_RESTRICT panel_doc_mw =
            kQ2DMatch ? all_doc_mw.data() +
                            workspace.panel_indices[global_panel_idx] *
                                points_per_panel
                      : nullptr;
        auto reduce = [&](auto mask_tag) HWY_ATTR {
          ReducePanelScores<kQueriesPerBatch, kQ2D, kD2Q,
                            decltype(mask_tag)::value, kQ2DMatch, kD2QMatch>(
              scores_accessor, doc_min_row, doc_mw_row, panel_doc_mw, panel_min,
              panel_mw, query_mw, query_start_idx, num_active_queries,
              valid_len);
        };
        if (valid_len == points_per_panel) {
          reduce(std::false_type{});
        } else {
          reduce(std::true_type{});
        }
      }
    };
    RunQueryLoop<kQueriesPerBatch>(
        decoded_query_view, num_queries, num_block_panels, total_tiles,
        workspace.block_norms.data(), nullptr, false, panel_ptr,
        [](size_t, size_t, const QueryBatch<kQueriesPerBatch>&) {},
        score_consumer, [](size_t, const QueryBatch<kQueriesPerBatch>&) {});

    if constexpr (kD2Q) {
      const absl::Span<const float> all_w = dataset.panel_weights();
      for (size_t p = 0; p < num_block_panels; ++p) {
        const size_t gp = panel_block_start + p;
        const size_t valid_len = workspace.panel_valid_len[gp];
        const float* pmin =
            workspace.block_panel_mins.data() + p * points_per_panel;
        double sum = 0.0;
        if (all_w.empty() && !kD2QMatch) {
          hn::Vec<Float> v = hn::Load(df, pmin);
          if (valid_len < points_per_panel) {
            v = hn::IfThenElseZero(hn::FirstN(df, valid_len), v);
          }
          sum = static_cast<double>(hn::ReduceSum(df, v));
        } else {
          const float* pmw = kD2QMatch ? workspace.block_panel_mws.data() +
                                             p * points_per_panel
                                       : nullptr;
          const float* pw = all_w.empty()
                                ? nullptr
                                : all_w.data() + workspace.panel_indices[gp] *
                                                     points_per_panel;
          for (size_t t = 0; t < valid_len; ++t) {
            sum += (pw != nullptr ? static_cast<double>(pw[t]) : 1.0) *
                   static_cast<double>(pmin[t]) *
                   (pmw != nullptr ? static_cast<double>(pmw[t]) : 1.0);
          }
        }
        workspace.doc_d2q_sums[workspace.panel_to_doc[gp]] += sum;
      }
    }
  }
}

// Gathers all candidate document panels for `doc_ids`, populates the panel
// mapping tables, and initializes active directional accumulators.
template <bool kQ2D, bool kD2Q>
void PrepareCandidatePanels(const TurboQuantChamferDataset& dataset,
                            absl::Span<const GingerNodeId> doc_ids,
                            size_t num_query_tokens, bool has_doc_mw,
                            ChamferWorkspace& workspace) {
  const auto doc_panel_offsets = dataset.doc_panel_offsets();
  const auto doc_offsets = dataset.doc_offsets();

  size_t total_panels = 0;
  for (const GingerNodeId doc_id : doc_ids) {
    total_panels += doc_panel_offsets[doc_id + 1] - doc_panel_offsets[doc_id];
  }

  const size_t points_per_panel = dataset.points_per_panel();
  workspace.PrepareForBatch<kQ2D, kD2Q>(total_panels, doc_ids.size(),
                                        num_query_tokens, has_doc_mw);

  size_t curr_panel = 0;
  for (size_t i = 0; i < doc_ids.size(); ++i) {
    const size_t doc_id = doc_ids[i];
    const size_t num_doc_tokens = doc_offsets[doc_id + 1] - doc_offsets[doc_id];
    const size_t panel_start = doc_panel_offsets[doc_id];
    const size_t panel_end = doc_panel_offsets[doc_id + 1];
    for (size_t panel_idx = panel_start; panel_idx < panel_end; ++panel_idx) {
      const size_t panel_in_doc = panel_idx - panel_start;
      workspace.panel_indices[curr_panel] = panel_idx;
      workspace.panel_to_doc[curr_panel] = static_cast<uint32_t>(i);
      // Safe cast: points_per_panel = SIMD_width / 4 <= 64 (even on SVE-2048),
      // so valid_len always fits in uint8_t.
      workspace.panel_valid_len[curr_panel] = static_cast<uint8_t>(std::min(
          points_per_panel, num_doc_tokens - panel_in_doc * points_per_panel));
      curr_panel++;
    }
  }
}

// Normalizes accumulated directional sums into final Chamfer distances.
template <bool kQ2D, bool kD2Q>
void FinalizeChamferDistances(const TurboQuantPointCloudQuery& query,
                              const TurboQuantChamferDataset& dataset,
                              const ChamferWorkspace& workspace,
                              absl::Span<const GingerNodeId> doc_ids,
                              absl::Span<float> q2d_out,
                              absl::Span<float> d2q_out) {
  static_assert(kQ2D || kD2Q);
  const auto doc_offsets = dataset.doc_offsets();
  const size_t num_query_tokens = query.num_tokens();
  const absl::Span<const float> query_weights = query.token_weights();
  const bool has_doc_weights = dataset.has_weights();
  const bool has_doc_mw = dataset.has_match_weights();
  const double inv_nq = 1.0 / static_cast<double>(num_query_tokens);
  for (size_t i = 0; i < doc_ids.size(); ++i) {
    const size_t doc_id = doc_ids[i];
    const size_t num_doc_tokens = doc_offsets[doc_id + 1] - doc_offsets[doc_id];
    if (num_doc_tokens == 0) {
      if constexpr (kQ2D) q2d_out[i] = 0.0f;
      if constexpr (kD2Q) d2q_out[i] = 0.0f;
      continue;
    }
    if constexpr (kQ2D) {
      const size_t row_off = i * num_query_tokens;
      const float* doc_min_row = workspace.doc_min_dists.data() + row_off;
      const float* doc_mw_row =
          has_doc_mw ? workspace.doc_min_mws.data() + row_off : nullptr;
      double sum = 0.0;
      for (size_t q = 0; q < num_query_tokens; ++q) {
        sum +=
            (query_weights.empty() ? 1.0
                                   : static_cast<double>(query_weights[q])) *
            static_cast<double>(doc_min_row[q]) *
            (doc_mw_row != nullptr ? static_cast<double>(doc_mw_row[q]) : 1.0);
      }
      q2d_out[i] =
          static_cast<float>(query_weights.empty() ? sum * inv_nq : sum);
    }
    if constexpr (kD2Q) {
      d2q_out[i] = static_cast<float>(
          has_doc_weights ? workspace.doc_d2q_sums[i]
                          : workspace.doc_d2q_sums[i] /
                                static_cast<double>(num_doc_tokens));
    }
  }
}

template <bool kQ2D, bool kD2Q, bool kQ2DMatch, bool kD2QMatch>
void RunChamferBatches(const TurboQuantPointCloudQuery& query,
                       const TurboQuantChamferDataset& dataset,
                       absl::Span<const GingerNodeId> doc_ids,
                       absl::Span<float> q2d_out, absl::Span<float> d2q_out,
                       ChamferWorkspace& workspace) {
  static_assert(kQ2D || kD2Q);
  const size_t num_query_tokens = query.num_tokens();
  const size_t full_panel_bytes = dataset.panel_bytes() * 2;
  const size_t block_points = kPanelsPerBlock * dataset.points_per_panel();
  if (workspace.panel_buf.size() < kPanelsPerBlock * full_panel_bytes) {
    workspace.panel_buf.resize(kPanelsPerBlock * full_panel_bytes);
  }
  if (workspace.block_norms.size() < block_points) {
    workspace.block_norms.resize(block_points);
  }
  if constexpr (kD2Q) {
    if (workspace.block_panel_mins.size() < block_points) {
      workspace.block_panel_mins.resize(block_points);
    }
    if (kD2QMatch && workspace.block_panel_mws.size() < block_points) {
      workspace.block_panel_mws.resize(block_points);
    }
  }

  // Process documents in bounded batches to keep `doc_min_dists` and panel
  // metadata small.
  constexpr size_t kMaxDocsPerBatch = 256;
  for (size_t offset = 0; offset < doc_ids.size(); offset += kMaxDocsPerBatch) {
    const size_t batch_size =
        std::min(kMaxDocsPerBatch, doc_ids.size() - offset);
    const absl::Span<const GingerNodeId> batch_ids =
        doc_ids.subspan(offset, batch_size);
    const absl::Span<float> batch_q2d =
        kQ2D ? q2d_out.subspan(offset, batch_size) : absl::Span<float>();
    const absl::Span<float> batch_d2q =
        kD2Q ? d2q_out.subspan(offset, batch_size) : absl::Span<float>();
    PrepareCandidatePanels<kQ2D, kD2Q>(dataset, batch_ids, num_query_tokens,
                                       kQ2DMatch, workspace);
    ComputeMinDistances<kQ2D, kD2Q, kQ2DMatch, kD2QMatch>(query, dataset,
                                                          workspace);
    FinalizeChamferDistances<kQ2D, kD2Q>(query, dataset, workspace, batch_ids,
                                         batch_q2d, batch_d2q);
  }
}

void ChamferKernelImpl(const TurboQuantPointCloudQuery& query,
                       const TurboQuantChamferDataset& dataset,
                       absl::Span<const GingerNodeId> doc_ids,
                       absl::Span<float> q2d_out, absl::Span<float> d2q_out,
                       ChamferWorkspace& workspace) {
  ABSL_DCHECK(!doc_ids.empty());
  ABSL_DCHECK_GT(query.num_tokens(), 0);
  auto run = [&](auto q2d_tag, auto d2q_tag) {
    constexpr bool kQ = decltype(q2d_tag)::value, kD = decltype(d2q_tag)::value;
    auto score = [&](auto q2d_mw_tag, auto d2q_mw_tag) {
      RunChamferBatches<kQ, kD, decltype(q2d_mw_tag)::value,
                        decltype(d2q_mw_tag)::value>(
          query, dataset, doc_ids, q2d_out, d2q_out, workspace);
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
    if (kQ && dataset.has_match_weights()) {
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
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace ginger

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace ginger {

HWY_EXPORT(GetPanelGeometryImpl);
HWY_EXPORT(TransposePanelsInPlaceRangeImpl);
HWY_EXPORT(UntransposePanelsInPlaceRangeImpl);
HWY_EXPORT(DecodeQueryFromDocImpl);
HWY_EXPORT(ChamferKernelImpl);

namespace {

constexpr size_t kPanelsPerParallelChunk = 64;

std::vector<size_t> BuildDocPanelOffsets(absl::Span<const size_t> doc_offsets,
                                         size_t points_per_panel) {
  const size_t num_docs = doc_offsets.empty() ? 0 : doc_offsets.size() - 1;
  std::vector<size_t> doc_panel_offsets(num_docs + 1, 0);
  size_t total_panels = 0;
  for (size_t doc_idx = 0; doc_idx < num_docs; ++doc_idx) {
    doc_panel_offsets[doc_idx] = total_panels;
    const size_t num_doc_tokens =
        doc_offsets[doc_idx + 1] - doc_offsets[doc_idx];
    total_panels += hwy::DivCeil(num_doc_tokens, points_per_panel);
  }
  doc_panel_offsets[num_docs] = total_panels;
  return doc_panel_offsets;
}

absl::StatusOr<hwy::AlignedVector<float>> BuildPanelWeights(
    absl::Span<const float> token_weights, absl::Span<const size_t> doc_offsets,
    absl::Span<const size_t> doc_panel_offsets, size_t points_per_panel) {
  if (token_weights.empty()) return hwy::AlignedVector<float>{};
  const size_t total_tokens = doc_offsets.empty() ? 0 : doc_offsets.back();
  ABSL_RETURN_IF_ERROR(internal::ValidateWeights(token_weights, total_tokens));
  const size_t num_docs = doc_offsets.empty() ? 0 : doc_offsets.size() - 1;
  const size_t total_panels =
      doc_panel_offsets.empty() ? 0 : doc_panel_offsets.back();
  hwy::AlignedVector<float> panel_weights(total_panels * points_per_panel,
                                          0.0f);
  for (size_t doc_idx = 0; doc_idx < num_docs; ++doc_idx) {
    const size_t doc_start = doc_offsets[doc_idx];
    const size_t doc_len = doc_offsets[doc_idx + 1] - doc_start;
    std::copy_n(
        token_weights.data() + doc_start, doc_len,
        panel_weights.data() + doc_panel_offsets[doc_idx] * points_per_panel);
  }
  return panel_weights;
}

size_t DocIndexForPanel(absl::Span<const size_t> doc_panel_offsets,
                        size_t panel_idx) {
  auto it = std::upper_bound(doc_panel_offsets.begin(), doc_panel_offsets.end(),
                             panel_idx);
  return static_cast<size_t>((it - doc_panel_offsets.begin()) - 1);
}

void ZeroSlotRow(uint8_t* data, size_t data_size, size_t slot, size_t num_slots,
                 size_t stride) {
  const size_t row_offset = slot * stride;
  const size_t row_bytes =
      (slot + 1 == num_slots) ? data_size - row_offset : stride;
  std::memset(data + row_offset, 0, row_bytes);
}

// Populates each panel in chunks of `kPanelsPerParallelChunk` via
// `populate_token(token_idx, slot)` and, when `start_transposed` is true,
// fuses the in-place transpose while the chunk's panels are still hot in cache.
template <typename PopulateTokenFn>
absl::Status PopulatePanelsAndMaybeTranspose(
    absl::Span<const size_t> doc_offsets,
    absl::Span<const size_t> doc_panel_offsets, const PanelGeometry& geom,
    bool start_transposed, TurboQuantDatasetSoA& storage, uint8_t* raw_data,
    size_t raw_size, hwy::AlignedVector<float>& panel_norms,
    const PopulateTokenFn& populate_token) {
  const size_t total_panels =
      doc_panel_offsets.empty() ? 0 : doc_panel_offsets.back();
  if (total_panels == 0) return absl::OkStatus();

  const size_t num_slots = total_panels * geom.points_per_panel;
  const size_t num_chunks = hwy::DivCeil(total_panels, kPanelsPerParallelChunk);

  auto populate_panel_range =
      [&](size_t begin, size_t end,
          hwy::AlignedVector<uint8_t>& temp) -> absl::Status {
    size_t doc_idx = DocIndexForPanel(doc_panel_offsets, begin);
    for (size_t panel_idx = begin; panel_idx < end; ++panel_idx) {
      while (doc_panel_offsets[doc_idx + 1] <= panel_idx) ++doc_idx;
      const size_t panel_in_doc = panel_idx - doc_panel_offsets[doc_idx];
      const size_t doc_start = doc_offsets[doc_idx];
      const size_t doc_len = doc_offsets[doc_idx + 1] - doc_start;
      const size_t token_base =
          doc_start + panel_in_doc * geom.points_per_panel;
      const size_t valid_len =
          std::min(geom.points_per_panel,
                   doc_len - panel_in_doc * geom.points_per_panel);
      const size_t slot_base = panel_idx * geom.points_per_panel;
      for (size_t t = 0; t < valid_len; ++t) {
        const size_t slot = slot_base + t;
        ABSL_RETURN_IF_ERROR(populate_token(token_base + t, slot));
        panel_norms[slot] = storage.norm_scaling_factor(slot);
      }
      for (size_t t = valid_len; t < geom.points_per_panel; ++t) {
        ZeroSlotRow(raw_data, raw_size, slot_base + t, num_slots, geom.stride);
      }
    }
    if (start_transposed) {
      if (temp.size() < geom.full_panel_bytes) {
        temp.resize(geom.full_panel_bytes);
      }
      HWY_DYNAMIC_DISPATCH(TransposePanelsInPlaceRangeImpl)(
          raw_data, begin, end, geom.panel_bytes, geom.num_dim_chunks,
          geom.points_per_panel, temp.data());
    }
    return absl::OkStatus();
  };

  if (num_chunks == 1) {
    hwy::AlignedVector<uint8_t> temp;
    return populate_panel_range(0, total_panels, temp);
  }
  ginger::internal::ParallelSchedulerReference scheduler;
  internal::PerWorker<hwy::AlignedVector<uint8_t>> scratch;
  return ::ginger::parallel_for_with_status(
      0, num_chunks, [&](size_t chunk_idx) -> absl::Status {
        const size_t begin = chunk_idx * kPanelsPerParallelChunk;
        const size_t end =
            std::min(total_panels, begin + kPanelsPerParallelChunk);
        return populate_panel_range(begin, end, scratch.Get());
      });
}

}  // namespace

absl::StatusOr<TurboQuantChamferDataset> TurboQuantChamferDataset::CreateImpl(
    const TurboQuantCodec& codec, absl::Span<const float> flat_tokens,
    absl::Span<const absl::Span<const float>> span_tokens,
    std::vector<size_t> doc_offsets,
    const TurboQuantChamferDatasetOptions& options) {
  if (codec.metric() != TurboQuantDistanceMetric::kDotProductDistance) {
    return absl::InvalidArgumentError(
        "TurboQuantChamferDataset requires kDotProductDistance.");
  }
  const size_t dim = codec.dimensionality();
  const bool use_flat = !flat_tokens.empty() || span_tokens.empty();
  size_t num_tokens = span_tokens.size();
  if (use_flat) {
    ABSL_ASSIGN_OR_RETURN(num_tokens,
                          internal::ValidateFlatTokens(flat_tokens, dim));
  }

  ABSL_ASSIGN_OR_RETURN(TurboQuantDatasetParams params,
                        TurboQuantDatasetParams::FromQuantizer(
                            codec, /*quantization_bits=*/4,
                            /*always_support_4bit_precision=*/false,
                            /*normalized_datapoints=*/false));
  ABSL_RETURN_IF_ERROR(internal::ValidateDocOffsets(doc_offsets, num_tokens));

  const PanelGeometry geom = HWY_DYNAMIC_DISPATCH(GetPanelGeometryImpl)(
      params.base_bytes_per_datapoint());
  std::vector<size_t> doc_panel_offsets =
      BuildDocPanelOffsets(doc_offsets, geom.points_per_panel);
  ABSL_ASSIGN_OR_RETURN(
      hwy::AlignedVector<float> panel_weights,
      BuildPanelWeights(options.token_weights, doc_offsets, doc_panel_offsets,
                        geom.points_per_panel));
  ABSL_ASSIGN_OR_RETURN(
      hwy::AlignedVector<float> panel_match_weights,
      BuildPanelWeights(options.match_weights, doc_offsets, doc_panel_offsets,
                        geom.points_per_panel));

  const size_t num_slots = doc_panel_offsets.back() * geom.points_per_panel;
  TurboQuantChamferDataset dataset;
  dataset.dimensionality_ = dim;
  dataset.size_ = doc_offsets.empty()
                      ? 0
                      : static_cast<GingerNodeId>(doc_offsets.size() - 1);
  dataset.doc_offsets_ = std::move(doc_offsets);
  dataset.panel_bytes_ = geom.panel_bytes;
  dataset.points_per_panel_ = geom.points_per_panel;
  dataset.doc_panel_offsets_ = std::move(doc_panel_offsets);
  dataset.storage_.emplace(TurboQuantDatasetSoA(
      params, num_slots, geom.stride, ScalingStorageMode::kSeparateArray));
  dataset.panel_norms_.assign(num_slots, 0.0f);
  dataset.panel_weights_ = std::move(panel_weights);
  dataset.panel_match_weights_ = std::move(panel_match_weights);
  dataset.is_transposed_ = options.start_transposed;

  ABSL_RETURN_IF_ERROR(PopulatePanelsAndMaybeTranspose(
      dataset.doc_offsets_, dataset.doc_panel_offsets_, geom,
      options.start_transposed, *dataset.storage_,
      dataset.storage_->mutable_quantized_data(),
      dataset.storage_->quantized_data_size(), dataset.panel_norms_,
      [&](size_t token_idx, size_t slot) -> absl::Status {
        const absl::Span<const float> tok =
            use_flat ? flat_tokens.subspan(token_idx * dim, dim)
                     : span_tokens[token_idx];
        return dataset.storage_->UpdatePoint(codec, tok, slot);
      }));
  return dataset;
}

absl::StatusOr<TurboQuantChamferDataset> TurboQuantChamferDataset::Create(
    const TurboQuantCodec& codec,
    absl::Span<const absl::Span<const float>> dense_tokens,
    std::vector<size_t> doc_offsets) {
  return Create(codec, dense_tokens, std::move(doc_offsets),
                TurboQuantChamferDatasetOptions{});
}

absl::StatusOr<TurboQuantChamferDataset> TurboQuantChamferDataset::Create(
    const TurboQuantCodec& codec,
    absl::Span<const absl::Span<const float>> dense_tokens,
    std::vector<size_t> doc_offsets,
    const TurboQuantChamferDatasetOptions& options) {
  return CreateImpl(codec, /*flat_tokens=*/{}, dense_tokens,
                    std::move(doc_offsets), options);
}

absl::StatusOr<TurboQuantChamferDataset>
TurboQuantChamferDataset::CreateFromFlatTokens(
    const TurboQuantCodec& codec, absl::Span<const float> dense_tokens,
    std::vector<size_t> doc_offsets) {
  return CreateFromFlatTokens(codec, dense_tokens, std::move(doc_offsets),
                              TurboQuantChamferDatasetOptions{});
}

absl::StatusOr<TurboQuantChamferDataset>
TurboQuantChamferDataset::CreateFromFlatTokens(
    const TurboQuantCodec& codec, absl::Span<const float> dense_tokens,
    std::vector<size_t> doc_offsets,
    const TurboQuantChamferDatasetOptions& options) {
  return CreateImpl(codec, dense_tokens, /*span_tokens=*/{},
                    std::move(doc_offsets), options);
}

TurboQuantChamferDataset::TurboQuantChamferDataset(
    const TurboQuantDatasetSoA& tokens, std::vector<size_t> doc_offsets)
    : TurboQuantChamferDataset(tokens, std::move(doc_offsets), {}, {}) {}

TurboQuantChamferDataset::TurboQuantChamferDataset(
    const TurboQuantDatasetSoA& tokens, std::vector<size_t> doc_offsets,
    absl::Span<const float> token_weights)
    : TurboQuantChamferDataset(tokens, std::move(doc_offsets), token_weights,
                               {}) {}

TurboQuantChamferDataset::TurboQuantChamferDataset(
    const TurboQuantDatasetSoA& tokens, std::vector<size_t> doc_offsets,
    absl::Span<const float> token_weights,
    absl::Span<const float> match_weights)
    : dimensionality_(tokens.dimensionality()),
      size_(doc_offsets.empty()
                ? 0
                : static_cast<GingerNodeId>(doc_offsets.size() - 1)),
      doc_offsets_(std::move(doc_offsets)),
      is_transposed_(true) {
  ABSL_CHECK(tokens.metric() ==
             ::ginger::TurboQuantDistanceMetric::kDotProductDistance);
  ABSL_CHECK(!tokens.has_3bit_prefix());
  ABSL_CHECK_OK(
      internal::ValidateDocOffsets(doc_offsets_, tokens.num_datapoints()));

  TurboQuantDatasetParams params;
  params.dimensionality = tokens.dimensionality();
  params.turboslice_dimensionality = tokens.params().turboslice_dimensionality;
  params.extra_bits_per_dim = 0;
  params.metric = TurboQuantDistanceMetric::kDotProductDistance;
  params.normalized_datapoints = false;
  params.always_support_4bit_precision = false;

  const PanelGeometry geom = HWY_DYNAMIC_DISPATCH(GetPanelGeometryImpl)(
      params.base_bytes_per_datapoint());
  panel_bytes_ = geom.panel_bytes;
  points_per_panel_ = geom.points_per_panel;
  doc_panel_offsets_ = BuildDocPanelOffsets(doc_offsets_, points_per_panel_);

  absl::StatusOr<hwy::AlignedVector<float>> weights = BuildPanelWeights(
      token_weights, doc_offsets_, doc_panel_offsets_, points_per_panel_);
  ABSL_CHECK_OK(weights.status());
  panel_weights_ = *std::move(weights);
  absl::StatusOr<hwy::AlignedVector<float>> mws = BuildPanelWeights(
      match_weights, doc_offsets_, doc_panel_offsets_, points_per_panel_);
  ABSL_CHECK_OK(mws.status());
  panel_match_weights_ = *std::move(mws);

  const size_t num_slots = doc_panel_offsets_.back() * points_per_panel_;
  storage_.emplace(TurboQuantDatasetSoA(params, num_slots, geom.stride,
                                        ScalingStorageMode::kSeparateArray));
  panel_norms_.assign(num_slots, 0.0f);

  ABSL_CHECK_OK(PopulatePanelsAndMaybeTranspose(
      doc_offsets_, doc_panel_offsets_, geom, /*start_transposed=*/true,
      *storage_, storage_->mutable_quantized_data(),
      storage_->quantized_data_size(), panel_norms_,
      [&](size_t token_idx, size_t slot) -> absl::Status {
        return storage_->UpdatePoint(tokens.DataPointView(token_idx), slot);
      }));
}

void TurboQuantChamferDataset::ToggleLayout(bool to_transposed) {
  if (is_transposed_ == to_transposed) return;
  const size_t total_panels =
      doc_panel_offsets_.empty() ? 0 : doc_panel_offsets_.back();
  if (total_panels > 0) {
    ABSL_CHECK(storage_.has_value());
    const PanelGeometry geom = HWY_DYNAMIC_DISPATCH(GetPanelGeometryImpl)(
        storage_->num_bytes_per_datapoint());
    ABSL_CHECK_EQ(geom.points_per_panel, points_per_panel_);
    ABSL_CHECK_EQ(geom.panel_bytes, panel_bytes_);
    uint8_t* data = storage_->mutable_quantized_data();
    auto run_range = [&](size_t begin, size_t end, uint8_t* temp) {
      if (to_transposed) {
        HWY_DYNAMIC_DISPATCH(TransposePanelsInPlaceRangeImpl)(
            data, begin, end, panel_bytes_, geom.num_dim_chunks,
            points_per_panel_, temp);
      } else {
        HWY_DYNAMIC_DISPATCH(UntransposePanelsInPlaceRangeImpl)(
            data, begin, end, panel_bytes_, geom.num_dim_chunks,
            points_per_panel_, temp);
      }
    };
    const size_t num_chunks =
        hwy::DivCeil(total_panels, kPanelsPerParallelChunk);
    if (num_chunks == 1) {
      hwy::AlignedVector<uint8_t> temp(geom.full_panel_bytes);
      run_range(0, total_panels, temp.data());
    } else {
      ginger::internal::ParallelSchedulerReference scheduler;
      internal::PerWorker<hwy::AlignedVector<uint8_t>> scratch;
      parlay::parallel_for(0, num_chunks, [&](size_t chunk_idx) {
        const size_t begin = chunk_idx * kPanelsPerParallelChunk;
        const size_t end =
            std::min(total_panels, begin + kPanelsPerParallelChunk);
        hwy::AlignedVector<uint8_t>& temp = scratch.Get();
        if (temp.size() < geom.full_panel_bytes) {
          temp.resize(geom.full_panel_bytes);
        }
        run_range(begin, end, temp.data());
      });
    }
  }
  is_transposed_ = to_transposed;
}

void TurboQuantChamferDataset::ToTransposed() {
  ToggleLayout(/*to_transposed=*/true);
}

void TurboQuantChamferDataset::ToUntransposed() {
  ToggleLayout(/*to_transposed=*/false);
}

std::vector<GingerNodeId> TurboQuantChamferDataset::ValidTokenSlots() const {
  const size_t total_slots =
      (doc_panel_offsets_.empty() ? 0 : doc_panel_offsets_.back()) *
      points_per_panel_;
  ABSL_CHECK_LE(total_slots,
                static_cast<size_t>(std::numeric_limits<GingerNodeId>::max()))
      << "Total token slots exceed GingerNodeId range.";
  const size_t total_tokens = doc_offsets_.empty() ? 0 : doc_offsets_.back();
  std::vector<GingerNodeId> slots;
  slots.reserve(total_tokens);
  for (GingerNodeId doc_id = 0; doc_id < size_; ++doc_id) {
    const size_t slot_base = doc_panel_offsets_[doc_id] * points_per_panel_;
    const size_t doc_len = doc_offsets_[doc_id + 1] - doc_offsets_[doc_id];
    for (size_t t = 0; t < doc_len; ++t) {
      slots.push_back(static_cast<GingerNodeId>(slot_base + t));
    }
  }
  return slots;
}

std::vector<GingerNodeId> TurboQuantChamferDataset::SlotToDocIds() const {
  const size_t total_panels =
      doc_panel_offsets_.empty() ? 0 : doc_panel_offsets_.back();
  std::vector<GingerNodeId> slot_to_doc(total_panels * points_per_panel_,
                                        kPaddingSlotDocId);
  for (GingerNodeId doc_id = 0; doc_id < size_; ++doc_id) {
    const size_t slot_base = doc_panel_offsets_[doc_id] * points_per_panel_;
    const size_t doc_len = doc_offsets_[doc_id + 1] - doc_offsets_[doc_id];
    for (size_t t = 0; t < doc_len; ++t) {
      slot_to_doc[slot_base + t] = doc_id;
    }
  }
  return slot_to_doc;
}

absl::StatusOr<TurboQuantPointCloudQuery>
TurboQuantChamferDataset::CreateQueryFromDoc(GingerNodeId doc_id) const {
  return CreateQueryFromDoc(doc_id, /*subsample_tokens=*/0);
}

absl::StatusOr<TurboQuantPointCloudQuery>
TurboQuantChamferDataset::CreateQueryFromDoc(GingerNodeId doc_id,
                                             int subsample_tokens) const {
  if (doc_id < 0 || doc_id >= size_) {
    return absl::InvalidArgumentError("doc_id is out of range.");
  }
  if (subsample_tokens < 0) {
    return absl::InvalidArgumentError("subsample_tokens must be non-negative.");
  }
  const size_t num_doc_tokens = num_tokens(doc_id);
  if (num_doc_tokens == 0) return TurboQuantPointCloudQuery();
  ABSL_CHECK(storage_.has_value());

  const size_t num_selected =
      (subsample_tokens > 0 &&
       static_cast<size_t>(subsample_tokens) < num_doc_tokens)
          ? static_cast<size_t>(subsample_tokens)
          : num_doc_tokens;
  const size_t panel_start = doc_panel_offsets_[doc_id];
  const size_t slot_base = panel_start * points_per_panel_;

  auto gather = [&](const hwy::AlignedVector<float>& src) {
    std::vector<float> out;
    if (!src.empty()) {
      out.resize(num_selected);
      for (size_t i = 0; i < num_selected; ++i) {
        const size_t tok = num_selected < num_doc_tokens
                               ? (i * num_doc_tokens) / num_selected
                               : i;
        out[i] = src[slot_base + tok];
      }
    }
    return out;
  };
  std::vector<float> selected_weights = gather(panel_weights_);
  if (!selected_weights.empty() && num_selected < num_doc_tokens) {
    double full_sum = 0.0, sub_sum = 0.0;
    for (size_t t = 0; t < num_doc_tokens; ++t) {
      full_sum += static_cast<double>(panel_weights_[slot_base + t]);
    }
    for (float w : selected_weights) sub_sum += static_cast<double>(w);
    const double scale = sub_sum > 0.0 ? full_sum / sub_sum : 0.0;
    for (float& w : selected_weights) {
      w = static_cast<float>(static_cast<double>(w) * scale);
    }
  }
  std::vector<float> selected_match_weights = gather(panel_match_weights_);

  return HWY_DYNAMIC_DISPATCH(DecodeQueryFromDocImpl)(
      storage_->quantized_data(), panel_norms_.data(), dimensionality_,
      storage_->num_bytes_per_datapoint(), panel_bytes_, points_per_panel_,
      panel_start, num_doc_tokens, num_selected, is_transposed_,
      std::move(selected_weights), std::move(selected_match_weights));
}

void TurboQuantChamferDataset::ChamferDistance(
    const TurboQuantPointCloudQuery& query,
    absl::Span<const GingerNodeId> doc_ids, absl::Span<float> q2d_out,
    absl::Span<float> d2q_out) const {
  ABSL_CHECK(is_transposed_)
      << "ChamferDistance requires transposed layout; call ToTransposed() "
         "first.";
  ABSL_CHECK(q2d_out.empty() || q2d_out.size() == doc_ids.size());
  ABSL_CHECK(d2q_out.empty() || d2q_out.size() == doc_ids.size());
  if (doc_ids.empty() || (q2d_out.empty() && d2q_out.empty())) return;
  if (query.num_tokens() == 0) {
    std::fill(q2d_out.begin(), q2d_out.end(), 0.0f);
    std::fill(d2q_out.begin(), d2q_out.end(), 0.0f);
    return;
  }
  size_t total_panels = 0;
  for (const GingerNodeId doc_id : doc_ids) {
    ABSL_DCHECK_GE(doc_id, 0);
    ABSL_DCHECK_LT(doc_id, size_);
    total_panels += doc_panel_offsets_[doc_id + 1] - doc_panel_offsets_[doc_id];
  }
  if (total_panels == 0) {
    std::fill(q2d_out.begin(), q2d_out.end(), 0.0f);
    std::fill(d2q_out.begin(), d2q_out.end(), 0.0f);
    return;
  }
  ABSL_CHECK(storage_.has_value());
  const size_t total_dataset_panels = doc_panel_offsets_.back();
  const chamfer_internal::PackedChamferPanels panels = {
      .panel_bytes = panel_bytes_,
      .points_per_panel = points_per_panel_,
      .doc_offsets = doc_offsets_,
      .doc_panel_offsets = doc_panel_offsets_,
      .transposed_panels = absl::MakeConstSpan(
          storage_->quantized_data(), total_dataset_panels * panel_bytes_),
      .panel_norms =
          absl::MakeConstSpan(panel_norms_.data(), panel_norms_.size()),
      .panel_weights =
          absl::MakeConstSpan(panel_weights_.data(), panel_weights_.size()),
      .panel_match_weights = absl::MakeConstSpan(panel_match_weights_.data(),
                                                 panel_match_weights_.size()),
  };
  constexpr size_t kMinAmxQueryTokens = 16;
  constexpr size_t kMinAmxAvgPanels = 2;
  if (query.num_tokens() >= kMinAmxQueryTokens &&
      total_panels >= kMinAmxAvgPanels * doc_ids.size() &&
      chamfer_internal::ChamferAmxSupports(query, panels) &&
      chamfer_internal::HaveChamferAmx()) {
    chamfer_internal::ChamferDistanceAmx(query, panels, doc_ids, q2d_out,
                                         d2q_out);
    return;
  }
  thread_local ChamferWorkspace workspace;
  HWY_DYNAMIC_DISPATCH(ChamferKernelImpl)(query, *this, doc_ids, q2d_out,
                                          d2q_out, workspace);
}

void TurboQuantChamferDataset::ChamferDistance(
    const TurboQuantPointCloudQuery& query,
    absl::Span<DistanceAndId> neighbors) const {
  ABSL_CHECK(is_transposed_)
      << "ChamferDistance requires transposed layout; call ToTransposed() "
         "first.";
  if (neighbors.empty()) return;
  constexpr size_t kShortBatch = 256;
  GingerNodeId doc_ids[kShortBatch];
  float q2d[kShortBatch];
  for (size_t offset = 0; offset < neighbors.size(); offset += kShortBatch) {
    const size_t n = std::min(kShortBatch, neighbors.size() - offset);
    for (size_t i = 0; i < n; ++i) {
      doc_ids[i] = neighbors[offset + i].id;
    }
    ChamferDistance(query, absl::MakeConstSpan(doc_ids, n),
                    absl::MakeSpan(q2d, n), {});
    for (size_t i = 0; i < n; ++i) {
      neighbors[offset + i].distance = q2d[i];
    }
  }
}

}  // namespace ginger
#endif
