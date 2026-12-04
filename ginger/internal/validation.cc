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

#include "ginger/internal/validation.h"

#include <cmath>
#include <cstddef>
#include <limits>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "ginger/types.h"

namespace ginger::internal {

absl::StatusOr<size_t> ValidateFlatTokens(absl::Span<const float> tokens,
                                          size_t dim) {
  if (dim == 0) {
    return absl::InvalidArgumentError("dim must be positive.");
  }
  if (tokens.size() % dim != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("tokens size (", tokens.size(),
                     ") must be a multiple of dim (", dim, ")."));
  }
  return tokens.size() / dim;
}

absl::Status ValidateDocOffsets(absl::Span<const size_t> doc_offsets,
                                size_t total_tokens) {
  if (doc_offsets.empty()) {
    if (total_tokens != 0) {
      return absl::InvalidArgumentError(
          "doc_offsets must not be empty when tokens are non-empty.");
    }
    return absl::OkStatus();
  }
  if (doc_offsets.front() != 0) {
    return absl::InvalidArgumentError("doc_offsets must start at 0.");
  }
  for (size_t i = 1; i < doc_offsets.size(); ++i) {
    if (doc_offsets[i] < doc_offsets[i - 1]) {
      return absl::InvalidArgumentError("doc_offsets must be non-decreasing.");
    }
  }
  if (doc_offsets.back() != total_tokens) {
    return absl::InvalidArgumentError(
        absl::StrCat("doc_offsets.back() (", doc_offsets.back(),
                     ") must match total tokens (", total_tokens, ")."));
  }
  if (doc_offsets.size() - 1 >
      static_cast<size_t>(std::numeric_limits<GingerNodeId>::max())) {
    return absl::InvalidArgumentError("Document count exceeds GingerNodeId.");
  }
  return absl::OkStatus();
}

absl::Status ValidateWeights(absl::Span<const float> weights,
                             size_t num_tokens) {
  if (weights.empty()) return absl::OkStatus();
  if (weights.size() != num_tokens) {
    return absl::InvalidArgumentError(
        absl::StrCat("weights size (", weights.size(),
                     ") must match token count (", num_tokens, ")."));
  }
  for (float w : weights) {
    if (!std::isfinite(w) || w < 0.0f) {
      return absl::InvalidArgumentError(
          "weights must be finite and non-negative.");
    }
  }
  return absl::OkStatus();
}

}  // namespace ginger::internal
