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

#include "ginger/projection/pca.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "ginger/dataset.h"
#include "ginger/projection/config.pb.h"
#include "ginger/projection/pca_float.h"
#include "ginger/projection/pca_training.h"
#include "ginger/projection/pca_turboquant.h"

namespace ginger {

absl::StatusOr<std::unique_ptr<PcaProjection>> PcaProjection::Create(
    const PcaProjectionConfig& config, const SpanDataset& dataset) {
  ABSL_ASSIGN_OR_RETURN(Eigen::MatrixXf projection_matrix,
                        TrainPca(config, dataset));

  switch (config.matrix_representation()) {
    case MATRIX_REPRESENTATION_TURBOQUANT: {
      return TurboQuantPcaProjection::Create(std::move(projection_matrix));
    }
    case MATRIX_REPRESENTATION_FLOAT:
      return FloatPcaProjection::Create(std::move(projection_matrix));
    default:
      ABSL_UNREACHABLE();
  }
}

absl::Status PcaProjection::ValidateMatrixDimensions(int32_t input_dim,
                                                     int32_t output_dim) {
  if (output_dim <= 0 || input_dim <= 0) {
    return absl::InvalidArgumentError(
        "Projection matrix dimensions must be strictly positive.");
  }
  if (output_dim > input_dim) {
    return absl::InvalidArgumentError(
        "Output dimension must be smaller than or equal to input dimension.");
  }
  return absl::OkStatus();
}

absl::Status PcaProjection::ValidateProjectArgs(
    absl::Span<const float> query, absl::Span<float> output) const {
  if (query.size() != static_cast<size_t>(input_dim_)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Query dimensionality (%d) does not match PCA input "
                        "dimensionality (%d).",
                        query.size(), input_dim_));
  }
  if (output.size() != static_cast<size_t>(output_dim_)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Output dimensionality (%d) does not match PCA output "
                        "dimensionality (%d).",
                        output.size(), output_dim_));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> PcaProjection::Project(
    absl::Span<const float> query) const {
  std::vector<float> result(output_dim());
  ABSL_RETURN_IF_ERROR(Project(query, absl::MakeSpan(result)));
  return result;
}

}  // namespace ginger
