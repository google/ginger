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

#ifndef GINGER_TURBOQUANT_CHAMFER_CHAMFER_AMX_H_
#define GINGER_TURBOQUANT_CHAMFER_CHAMFER_AMX_H_

#include <cstddef>
#include <cstdint>

#include "absl/types/span.h"
#include "ginger/turboquant/chamfer/point_cloud_query.h"
#include "ginger/types.h"

namespace ginger::chamfer_internal {

// Read-only view of pre-transposed 4-bit document panels and per-point norms.
struct PackedChamferPanels {
  size_t panel_bytes;
  size_t points_per_panel;
  absl::Span<const size_t> doc_offsets;
  absl::Span<const size_t> doc_panel_offsets;
  absl::Span<const uint8_t> transposed_panels;
  absl::Span<const float> panel_norms;
  absl::Span<const float> panel_weights = {};
  absl::Span<const float> panel_match_weights = {};
};

// Returns true if the active SIMD target and CPU support AMX-INT8 scoring.
bool HaveChamferAmx();

// Returns true if `query` and `panels` satisfy the AMX-INT8 layout invariants.
bool ChamferAmxSupports(const TurboQuantPointCloudQuery& query,
                        const PackedChamferPanels& panels);

// Scores `doc_ids` against `query` using AMX-INT8 regardless of workload size.
// Each of `q2d_out` (query-to-document) and `d2q_out` (document-to-query) must
// be either empty (skip that direction) or have size `doc_ids.size()`. Requires
// `HaveChamferAmx()` and, when scoring is non-trivial,
// `ChamferAmxSupports(query, panels)`.
void ChamferDistanceAmx(const TurboQuantPointCloudQuery& query,
                        const PackedChamferPanels& panels,
                        absl::Span<const GingerNodeId> doc_ids,
                        absl::Span<float> q2d_out, absl::Span<float> d2q_out);

}  // namespace ginger::chamfer_internal

#endif  // GINGER_TURBOQUANT_CHAMFER_CHAMFER_AMX_H_
