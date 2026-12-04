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

#ifndef GINGER_INTERNAL_VALIDATION_H_
#define GINGER_INTERNAL_VALIDATION_H_

#include <cmath>
#include <cstddef>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace ginger::internal {

// Validates that `alpha` is finite and at least 1.0 for RobustPrune.
inline absl::Status ValidateRobustPruneAlpha(float alpha) {
  if (!std::isfinite(alpha) || alpha < 1.0f) {
    return absl::InvalidArgumentError("robust_prune alpha must be >= 1.0.");
  }
  return absl::OkStatus();
}

// Checks `dim > 0` and `tokens.size() % dim == 0`, returning the token count.
absl::StatusOr<size_t> ValidateFlatTokens(absl::Span<const float> tokens,
                                          size_t dim);

// Validates CSR `doc_offsets` against `total_tokens` (empty allowed only when
// `total_tokens == 0`, starts at 0, non-decreasing, ends at `total_tokens`,
// and at most `GingerNodeId::max()` documents).
absl::Status ValidateDocOffsets(absl::Span<const size_t> doc_offsets,
                                size_t total_tokens);

// Validates optional non-negative finite `weights` (empty means uniform).
absl::Status ValidateWeights(absl::Span<const float> weights,
                             size_t num_tokens);

}  // namespace ginger::internal

#endif  // GINGER_INTERNAL_VALIDATION_H_
