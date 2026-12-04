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

#ifndef GINGER_TURBOQUANT_CHAMFER_CHAMFER_H_
#define GINGER_TURBOQUANT_CHAMFER_CHAMFER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "ginger/turboquant/chamfer/point_cloud_query.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/types.h"
#include "hwy/aligned_allocator.h"

namespace ginger {

// Options for `TurboQuantChamferDataset::Create`.
struct TurboQuantChamferDatasetOptions {
  // Whether the dataset starts in transposed panel layout (ready for
  // `ChamferDistance`) or untransposed row-major SoA layout (ready for
  // `AsUntransposedTokens`).
  bool start_transposed = true;

  // Optional per-token finite non-negative d2q source (`token_weights`) and q2d
  // post-matching (`match_weights`) weights (length == total tokens), stored
  // verbatim.
  absl::Span<const float> token_weights;
  absl::Span<const float> match_weights;
};

// A dataset of multi-vector point clouds encoded as TurboQuant vectors for
// high-throughput Chamfer distance computation.
//
// Each document is a variable-length point cloud of token embeddings sharing
// the same dimensionality. Quantized 4-bit embeddings are stored once in an
// internal `TurboQuantDatasetSoA` padded to SIMD panel boundaries and can be
// toggled in place between transposed panel layout (for Chamfer scoring) and
// untransposed row-major SoA layout (for token-level operations such as
// `ManyToManyTurboQuant` and PiPNN partitioning).
class TurboQuantChamferDataset {
 public:
  // Sentinel document ID returned by `SlotToDocIds()` for panel-padding slots.
  static constexpr GingerNodeId kPaddingSlotDocId = -1;

  // Physical layout of the internal quantized token buffer.
  enum class Layout {
    kTransposed,
    kUntransposed,
  };

  // RAII guard that restores a dataset's transposed/untransposed layout on
  // scope exit.
  class ScopedLayoutGuard {
   public:
    // Records `dataset.is_transposed()` and restores it on destruction.
    explicit ScopedLayoutGuard(TurboQuantChamferDataset& dataset)
        : dataset_(dataset), was_transposed_(dataset.is_transposed()) {}

    // Records `dataset.is_transposed()`, switches `dataset` to `target_layout`,
    // and restores the original layout on destruction.
    ScopedLayoutGuard(TurboQuantChamferDataset& dataset, Layout target_layout)
        : dataset_(dataset), was_transposed_(dataset.is_transposed()) {
      if (target_layout == Layout::kTransposed) {
        dataset_.ToTransposed();
      } else {
        dataset_.ToUntransposed();
      }
    }

    ScopedLayoutGuard(const ScopedLayoutGuard&) = delete;
    ScopedLayoutGuard& operator=(const ScopedLayoutGuard&) = delete;

    // Disarms the guard so the destructor leaves the dataset in its current
    // layout.
    void Release() { active_ = false; }

    ~ScopedLayoutGuard() {
      if (!active_) return;
      if (was_transposed_) {
        dataset_.ToTransposed();
      } else {
        dataset_.ToUntransposed();
      }
    }

   private:
    TurboQuantChamferDataset& dataset_;
    bool was_transposed_;
    bool active_ = true;
  };

  // Quantizes `dense_tokens` directly into internal panel-aligned storage
  // without materializing a separate `TurboQuantDatasetSoA`.
  static absl::StatusOr<TurboQuantChamferDataset> Create(
      const ginger::TurboQuantCodec& codec,
      absl::Span<const absl::Span<const float>> dense_tokens,
      std::vector<size_t> doc_offsets);

  static absl::StatusOr<TurboQuantChamferDataset> Create(
      const ginger::TurboQuantCodec& codec,
      absl::Span<const absl::Span<const float>> dense_tokens,
      std::vector<size_t> doc_offsets,
      const TurboQuantChamferDatasetOptions& options);

  // Flat-buffer factory taking contiguous `dense_tokens` of length
  // `total_tokens * codec.dimensionality()`, avoiding per-token span storage.
  static absl::StatusOr<TurboQuantChamferDataset> CreateFromFlatTokens(
      const ginger::TurboQuantCodec& codec,
      absl::Span<const float> dense_tokens, std::vector<size_t> doc_offsets);

  static absl::StatusOr<TurboQuantChamferDataset> CreateFromFlatTokens(
      const ginger::TurboQuantCodec& codec,
      absl::Span<const float> dense_tokens, std::vector<size_t> doc_offsets,
      const TurboQuantChamferDatasetOptions& options);

  TurboQuantChamferDataset() = default;

  TurboQuantChamferDataset(const ginger::TurboQuantDatasetSoA& tokens,
                           std::vector<size_t> doc_offsets);

  TurboQuantChamferDataset(const ginger::TurboQuantDatasetSoA& tokens,
                           std::vector<size_t> doc_offsets,
                           absl::Span<const float> token_weights);

  TurboQuantChamferDataset(const ginger::TurboQuantDatasetSoA& tokens,
                           std::vector<size_t> doc_offsets,
                           absl::Span<const float> token_weights,
                           absl::Span<const float> match_weights);

  TurboQuantChamferDataset(const TurboQuantChamferDataset&) = delete;
  TurboQuantChamferDataset& operator=(const TurboQuantChamferDataset&) = delete;

  TurboQuantChamferDataset(TurboQuantChamferDataset&&) noexcept = default;
  TurboQuantChamferDataset& operator=(TurboQuantChamferDataset&&) noexcept =
      default;

  GingerNodeId size() const { return size_; }

  size_t dimensionality() const { return dimensionality_; }

  // Number of tokens in document `id`.
  size_t num_tokens(GingerNodeId id) const {
    ABSL_DCHECK_GE(id, 0);
    ABSL_DCHECK_LT(id, size_);
    return doc_offsets_[id + 1] - doc_offsets_[id];
  }

  // Starting slot index of document `id`'s contiguous tokens inside
  // `AsUntransposedTokens()` (occupying
  // `[doc_slot_offset(id), doc_slot_offset(id) + num_tokens(id))`).
  size_t doc_slot_offset(GingerNodeId id) const {
    ABSL_DCHECK_GE(id, 0);
    ABSL_DCHECK_LT(id, size_);
    return doc_panel_offsets_[id] * points_per_panel_;
  }

  absl::Span<const size_t> doc_offsets() const { return doc_offsets_; }

  bool is_transposed() const { return is_transposed_; }
  bool has_weights() const { return !panel_weights_.empty(); }
  bool has_match_weights() const { return !panel_match_weights_.empty(); }

  // Toggles the internal buffer in place into transposed panel layout (no-op if
  // already transposed).
  void ToTransposed();

  // Toggles the internal buffer in place into untransposed row-major SoA layout
  // (no-op if already untransposed).
  void ToUntransposed();

  // Returns the internal `TurboQuantDatasetSoA` view of all panel-aligned token
  // slots (including zeroed padding slots at the end of each document's final
  // panel). Requires `!is_transposed()`.
  const ginger::TurboQuantDatasetSoA& AsUntransposedTokens() const {
    ABSL_CHECK(!is_transposed_)
        << "AsUntransposedTokens requires untransposed layout; call "
           "ToUntransposed() first.";
    ABSL_CHECK(storage_.has_value())
        << "AsUntransposedTokens called on an uninitialized dataset.";
    return *storage_;
  }

  // Returns sorted slot indices in `AsUntransposedTokens()` corresponding to
  // valid (non-padding) document tokens.
  std::vector<GingerNodeId> ValidTokenSlots() const;

  // Returns a vector of length `total_panels * points_per_panel()` mapping each
  // valid slot index in `AsUntransposedTokens()` to its owning document ID, and
  // each padding slot to `kPaddingSlotDocId`.
  std::vector<GingerNodeId> SlotToDocIds() const;

  // Builds a `TurboQuantPointCloudQuery` from document `doc_id` in either
  // transposed or untransposed layout. When `subsample_tokens > 0` and
  // `subsample_tokens < num_tokens(doc_id)`, selects the strided subset
  // `(i * num_tokens(doc_id)) / subsample_tokens`. Propagates `token_weights`
  // (rescaled to preserve doc weight sum when subsampled) and `match_weights`
  // (verbatim).
  absl::StatusOr<TurboQuantPointCloudQuery> CreateQueryFromDoc(
      GingerNodeId doc_id) const;

  absl::StatusOr<TurboQuantPointCloudQuery> CreateQueryFromDoc(
      GingerNodeId doc_id, int subsample_tokens) const;

  // Accessors for pre-transposed 4-bit panel storage, precomputed norms, and
  // optional panel-aligned document `token_weights` and `match_weights`.
  // Each panel contains `points_per_panel` points packed as 4-bit nibbles.
  const uint8_t* transposed_panels() const {
    ABSL_CHECK(is_transposed_)
        << "transposed_panels requires transposed layout; call ToTransposed() "
           "first.";
    return storage_.has_value() ? storage_->quantized_data() : nullptr;
  }
  const float* panel_norms() const { return panel_norms_.data(); }
  absl::Span<const float> panel_weights() const { return panel_weights_; }
  absl::Span<const float> panel_match_weights() const {
    return panel_match_weights_;
  }
  absl::Span<const size_t> doc_panel_offsets() const {
    return doc_panel_offsets_;
  }
  size_t panel_bytes() const { return panel_bytes_; }
  size_t points_per_panel() const { return points_per_panel_; }

  // Computes the query-to-document Chamfer distance from `query` to each
  // neighbor's document, writing results into neighbors[i].distance.
  // Requires `is_transposed()`.
  void ChamferDistance(const TurboQuantPointCloudQuery& query,
                       absl::Span<DistanceAndId> neighbors) const;

  // Computes query-to-document (`q2d_out`) and/or document-to-query (`d2q_out`)
  // Chamfer distances from `query` to each document in `doc_ids`. Each output
  // span must be either empty (skip that direction) or have size
  // `doc_ids.size()`. Requires `is_transposed()`.
  //
  // Weights are used as given, without normalization. q2d sums, over query
  // tokens, the query token weight times the distance to the nearest document
  // token times that document token's match weight. d2q does the same from the
  // document side with document token weights and query match weights. Missing
  // token weights default to `1 / num_tokens` of the source side, and missing
  // match weights default to 1.
  void ChamferDistance(const TurboQuantPointCloudQuery& query,
                       absl::Span<const GingerNodeId> doc_ids,
                       absl::Span<float> q2d_out,
                       absl::Span<float> d2q_out) const;

 private:
  static absl::StatusOr<TurboQuantChamferDataset> CreateImpl(
      const ginger::TurboQuantCodec& codec, absl::Span<const float> flat_tokens,
      absl::Span<const absl::Span<const float>> span_tokens,
      std::vector<size_t> doc_offsets,
      const TurboQuantChamferDatasetOptions& options);

  void ToggleLayout(bool to_transposed);

  size_t dimensionality_ = 0;
  GingerNodeId size_ = 0;
  std::vector<size_t> doc_offsets_;
  size_t panel_bytes_ = 0;
  size_t points_per_panel_ = 0;
  std::vector<size_t> doc_panel_offsets_;
  std::optional<ginger::TurboQuantDatasetSoA> storage_;
  hwy::AlignedVector<float> panel_norms_;
  hwy::AlignedVector<float> panel_weights_;
  hwy::AlignedVector<float> panel_match_weights_;
  bool is_transposed_ = true;
};

}  // namespace ginger

#endif  // GINGER_TURBOQUANT_CHAMFER_CHAMFER_H_
