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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
#include <variant>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/crc/crc32c.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "ginger/dataset.h"
#include "ginger/graph/compressed_graph.h"
#include "ginger/internal/validation.h"
#include "ginger/pipnn/config.pb.h"
#include "ginger/robust_prune_config.pb.h"
#include "ginger/searcher.pb.h"
#include "ginger/searcher_builder.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/layout/norm_storage.h"
#include "ginger/turboquant/types/distance_metric.h"
#include "ginger/turboquant/types/quantization_bits.h"
#include "ginger/types.h"

namespace ginger {
namespace {

// Returns a CRC32C over the size, dimensionality and coordinate type of
// `dataset` and up to `kMaxSampledPoints` evenly spaced points, which is enough
// to catch a different or reordered dataset without reading all of it.
uint32_t DatasetFingerprint(const SpanDataset& dataset) {
  constexpr size_t kMaxSampledPoints = 1024;
  // kMaxSampledPoints is hashed too, so that changing it cannot silently
  // reject existing indexes.
  const uint64_t shape[4] = {
      static_cast<uint64_t>(dataset.size()), dataset.dimensionality(),
      static_cast<uint64_t>(dataset.coordinate_type()), kMaxSampledPoints};
  absl::crc32c_t crc = absl::ComputeCrc32c(
      absl::string_view(reinterpret_cast<const char*>(shape), sizeof(shape)));
  const size_t num_points = dataset.size();
  const size_t num_samples = std::min(num_points, kMaxSampledPoints);
  for (size_t k = 0; k < num_samples; ++k) {
    const absl::Span<const char> point =
        dataset.get_bytes(k * num_points / num_samples);
    crc =
        absl::ExtendCrc32c(crc, absl::string_view(point.data(), point.size()));
  }
  return static_cast<uint32_t>(crc);
}

}  // namespace

absl::StatusOr<std::optional<uint32_t>>
GingerSearcherBuilder::ComputeDatasetFingerprint() const {
  // A float dataset is in its original point order unless it belongs to a
  // loaded, already reordered index.
  const bool in_original_order =
      dataset_ != nullptr &&
      (inverse_reordering_.empty() || datasets_to_reorder_.float_dataset);
  if (!in_original_order) return expected_dataset_fingerprint_;
  const uint32_t fingerprint = DatasetFingerprint(*dataset_);
  if (expected_dataset_fingerprint_.has_value() &&
      *expected_dataset_fingerprint_ != fingerprint) {
    return absl::InvalidArgumentError(
        "The float dataset does not match the dataset the index was built "
        "from. Attach the same points in their original order.");
  }
  return fingerprint;
}

absl::Status GingerSearcherBuilder::ValidateConfig() {
  if (config_.distance_metric() == UNDEFINED_DISTANCE) {
    return absl::InvalidArgumentError("Distance metric is not set.");
  }

  if (config_.has_turbo_quant()) {
    if (config_.turbo_quant().seed() < 0) {
      return absl::InvalidArgumentError(
          "TurboQuant seed must be non-negative.");
    }
  }

  if (quantizer_ == nullptr && config_.has_turbo_quant()) {
    const int32_t extra_bits = config_.turbo_quant().extra_bits();
    ABSL_RETURN_IF_ERROR(ValidateTurboQuantExtraBits(extra_bits));

    const int32_t turboslice_dimensionality =
        config_.turbo_quant().turboslice_dimensionality();
    if (turboslice_dimensionality > 0) {
      if (dataset_ != nullptr) {
        if (turboslice_dimensionality > dataset_->dimensionality()) {
          return absl::InvalidArgumentError(
              "TurboSlice dimensionality cannot be greater than vector "
              "dimensionality.");
        }
      }
    }
    if (turboslice_dimensionality < 0) {
      return absl::InvalidArgumentError(
          "TurboQuant turboslice_dimensionality must be non-negative.");
    }
  }

  if (config_.has_jl()) {
    if (config_.jl().seed() < 0) {
      return absl::InvalidArgumentError("JL seed must be non-negative.");
    }
    if (config_.jl().jl_dimensionality() <= 0 ||
        (config_.jl().jl_dimensionality() % 64 != 0)) {
      return absl::InvalidArgumentError(
          "JL dimensionality must be positive and a multiple of 64.");
    }
  }

  if (std::holds_alternative<std::monostate>(index_)) {
    if (!config_.has_vamana_config() && !config_.has_pipnn_config()) {
      return absl::InvalidArgumentError(
          "Must provide either Vamana or PiPNN config to build an index.");
    }

    if (config_.has_vamana_config()) {
      for (const auto& pass : config_.vamana_config().passes()) {
        ABSL_RETURN_IF_ERROR(
            internal::ValidateRobustPruneAlpha(pass.prune_config().alpha()));
      }
    }
    if (config_.has_pipnn_config()) {
      ABSL_RETURN_IF_ERROR(internal::ValidateRobustPruneAlpha(
          config_.pipnn_config().prune_config().alpha()));
    }
  }

  return absl::OkStatus();
}

absl::Status GingerSearcherBuilder::ValidateDatasets() {
  if (dataset_ == nullptr && quantized_dataset_ == nullptr) {
    return absl::InvalidArgumentError("No dataset provided.");
  }
  if (config_.has_jl() && jl_dataset_ == nullptr && dataset_ == nullptr) {
    return absl::InvalidArgumentError(
        "Building JL dataset requires a float dataset.");
  }
  if (config_.has_pca() && projection_ == nullptr && dataset_ == nullptr) {
    return absl::InvalidArgumentError(
        "Building PCA projection requires a float dataset.");
  }

  if (dataset_ != nullptr && dataset_->size() <= 0) {
    return absl::InvalidArgumentError("Empty dataset.");
  }
  if (quantized_dataset_ != nullptr &&
      quantized_dataset_->num_datapoints() <= 0) {
    return absl::InvalidArgumentError("Empty dataset.");
  }

  if (dataset_ != nullptr &&
      dataset_->coordinate_type() != CoordinateType::kFloat) {
    if (config_.has_pca()) {
      return absl::InvalidArgumentError(
          "PCA projection is not supported for byte coordinates.");
    }
    if (config_.has_jl() && jl_dataset_ == nullptr) {
      return absl::InvalidArgumentError(
          "JL candidate filtering requires float coordinates.");
    }
    if (config_.normalized_datapoints()) {
      return absl::InvalidArgumentError(
          "normalized_datapoints is only supported with float coordinates.");
    }
  }

  if ((config_.has_pca() || projection_ != nullptr) &&
      quantized_dataset_ == nullptr && !config_.has_turbo_quant()) {
    return absl::InvalidArgumentError(
        "PCA projection is only supported with TurboQuant.");
  }

  if (dataset_ != nullptr && quantized_dataset_ != nullptr) {
    if (dataset_->size() != quantized_dataset_->num_datapoints()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Dataset size mismatch: dataset has %d points, "
          "quantized dataset has %d points",
          dataset_->size(), quantized_dataset_->num_datapoints()));
    }

    if (projection_ == nullptr &&
        dataset_->dimensionality() != quantized_dataset_->dimensionality()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Dimensionality mismatch: expected quantized dataset dimensionality "
          "to be %d, but got %d",
          dataset_->dimensionality(), quantized_dataset_->dimensionality()));
    }
  }

  if (projection_ != nullptr && dataset_ != nullptr) {
    if (projection_->input_dim() != dataset_->dimensionality()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Dimensionality mismatch: dataset has %d dimensions, "
          "projection input has %d dimensions",
          dataset_->dimensionality(), projection_->input_dim()));
    }
  }

  if (projection_ != nullptr && quantized_dataset_ != nullptr) {
    if (projection_->output_dim() != quantized_dataset_->dimensionality()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Dimensionality mismatch: expected quantized dataset "
          "dimensionality to be %d, but got %d",
          projection_->output_dim(), quantized_dataset_->dimensionality()));
    }
  }

  // Index construction prunes according to the quantized dataset's
  // normalization, so an explicitly set config flag must agree with it.
  if (std::holds_alternative<std::monostate>(index_) &&
      quantized_dataset_ != nullptr && config_.has_normalized_datapoints() &&
      config_.normalized_datapoints() !=
          quantized_dataset_->normalized_datapoints()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "normalized_datapoints mismatch: config specifies %v, but the "
        "quantized dataset specifies %v.",
        config_.normalized_datapoints(),
        quantized_dataset_->normalized_datapoints()));
  }

  // TODO: Support providing pre-quantized search and rerank
  // datasets when PCA is enabled.
  if (config_.has_pca() && quantized_dataset_ != nullptr) {
    if (projection_ == nullptr) {
      return absl::InvalidArgumentError(
          "Providing a pre-quantized dataset with PCA enabled requires "
          "providing a pre-built PCA projection.");
    }
    if (config_.turbo_quant().extra_bits() > 0 &&
        rerank_quantized_dataset_ == nullptr) {
      return absl::InvalidArgumentError(
          "Extra-bits reranking with PCA is not supported when providing a "
          "pre-quantized dataset.");
    }
  }

  if (jl_dataset_ != nullptr) {
    if (jl_dataset_->size() <= 0) {
      return absl::InvalidArgumentError("Empty JL dataset.");
    }
    const GingerNodeId num_points = NumPoints();
    if (jl_dataset_->size() != num_points) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Dataset size mismatch: JL dataset has %d points, "
                          "expected %d points",
                          jl_dataset_->size(), num_points));
    }
    const int source_dim = SourceDimensionality();
    if (jl_dataset_->source_dim() != source_dim) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Dimensionality mismatch: JL source dimensionality "
                          "has %d dimensions, expected %d dimensions",
                          jl_dataset_->source_dim(), source_dim));
    }
    if (jl_dataset_->metric() != config_.distance_metric()) {
      return absl::InvalidArgumentError(
          "JL dataset metric does not match the metric specified in the "
          "config.");
    }
  }

  if (config_.drop_dataset()) {
    if (quantized_dataset_ == nullptr && !config_.has_turbo_quant()) {
      return absl::InvalidArgumentError(
          "Cannot drop full-precision dataset without a quantized dataset "
          "provided or configured.");
    }
  }

  return absl::OkStatus();
}

absl::Status GingerSearcherBuilder::ValidateQuantizer() {
  if (quantized_dataset_ != nullptr && quantizer_ == nullptr) {
    return absl::InvalidArgumentError(
        "Quantizer must be provided if a quantized dataset is provided.");
  }

  if (quantizer_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        const TurboQuantDistanceMetric metric,
        TryToTurboQuantDistanceMetric(config_.distance_metric()));

    if (quantizer_->metric() != metric) {
      return absl::InvalidArgumentError(
          "Quantizer metric does not match the metric specified in the "
          "config.");
    }

    if (quantized_dataset_ == nullptr) {
      return absl::InvalidArgumentError(
          "Quantized dataset must be provided if a quantizer is provided.");
    }

    if (quantizer_->dimensionality() != quantized_dataset_->dimensionality()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Dimensionality mismatch: quantizer has %d dimensions, quantized "
          "dataset has %d dimensions",
          quantizer_->dimensionality(), quantized_dataset_->dimensionality()));
    }

    if (config_.has_turbo_quant()) {
      if (config_.turbo_quant().has_seed()) {
        const uint32_t expected_seed =
            static_cast<uint32_t>(config_.turbo_quant().seed());
        if (expected_seed != quantizer_->seed()) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Quantizer seed mismatch: quantizer has seed %u, config "
              "specifies %u",
              quantizer_->seed(), expected_seed));
        }
        if (rerank_quantizer_ != nullptr &&
            expected_seed != rerank_quantizer_->seed()) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Rerank quantizer seed mismatch: quantizer has seed %u, config "
              "specifies %u",
              rerank_quantizer_->seed(), expected_seed));
        }
      }

      if (config_.turbo_quant().has_extra_bits()) {
        const TurboQuantDatasetSoA* extra_bits_dataset =
            rerank_quantized_dataset_ != nullptr
                ? rerank_quantized_dataset_.get()
                : quantized_dataset_.get();
        if (config_.turbo_quant().extra_bits() !=
            extra_bits_dataset->extra_bits_per_dim()) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Quantized dataset extra_bits mismatch: dataset has %d extra "
              "bits, config specifies %d",
              extra_bits_dataset->extra_bits_per_dim(),
              config_.turbo_quant().extra_bits()));
        }
      }

      if (config_.turbo_quant().turboslice_dimensionality() !=
          quantizer_->turboslice_dimensionality()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Quantizer TurboSlice dimensionality mismatch: quantizer has %d "
            "dimensions, config specifies %d dimensions",
            quantizer_->turboslice_dimensionality(),
            config_.turbo_quant().turboslice_dimensionality()));
      }
    }

    if (quantizer_->turboslice_dimensionality() !=
        quantized_dataset_->params().turboslice_dimensionality) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Quantizer TurboSlice dimensionality mismatch: quantizer has %d "
          "dimensions, quantized dataset has %d dimensions",
          quantizer_->turboslice_dimensionality(),
          quantized_dataset_->params().turboslice_dimensionality));
    }
  }

  // Reject an explicit 3-bit prefix up front rather than after building the
  // graph, e.g. when only the PCA re-quantization is ineligible.
  if (config_.has_turbo_quant() && quantized_dataset_ == nullptr &&
      config_.turbo_quant().scaling_storage_mode() ==
          TurboQuantConfig::SCALING_IN_THREE_BIT_PREFIX) {
    ABSL_ASSIGN_OR_RETURN(
        const TurboQuantDistanceMetric metric,
        TryToTurboQuantDistanceMetric(config_.distance_metric()));
    const int32_t turboslice_dim =
        config_.turbo_quant().turboslice_dimensionality();
    if (turboslice_dim > 0 && turboslice_dim < kScaleBitDims) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "SCALING_IN_THREE_BIT_PREFIX requires turboslice_dimensionality to "
          "be 0 or at least %d, got %d.",
          kScaleBitDims, turboslice_dim));
    }
    auto check_eligible = [&](int32_t dim, bool normalized) -> absl::Status {
      if (!CanUse3BitPrefix(NormLayoutFor(metric, normalized), dim)) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "SCALING_IN_THREE_BIT_PREFIX requires dot product or normalized "
            "squared L2 without PCA, and at least %d dimensions (got %d).",
            kScaleBitDims, dim));
      }
      return absl::OkStatus();
    };
    // Mirrors Build(): without a pre-built index, we first quantize without
    // PCA; with PCA, we (re-)quantize the projected, unnormalized points.
    const bool pca_enabled = projection_ != nullptr || config_.has_pca();
    if (std::holds_alternative<std::monostate>(index_) || !pca_enabled) {
      ABSL_RETURN_IF_ERROR(check_eligible(dataset_->dimensionality(),
                                          config_.normalized_datapoints()));
    }
    if (pca_enabled) {
      // A truncated PCA dimension is only known after training.
      int32_t pca_dim = kScaleBitDims;
      if (projection_ != nullptr) {
        pca_dim = projection_->output_dim();
      } else if (config_.pca().has_dimension()) {
        pca_dim = config_.pca().dimension();
      }
      ABSL_RETURN_IF_ERROR(check_eligible(pca_dim, /*normalized=*/false));
    }
  }

  return absl::OkStatus();
}

absl::Status GingerSearcherBuilder::ValidateIndex() {
  if (!std::holds_alternative<std::monostate>(index_)) {
    const GingerNodeId index_num_nodes = std::visit(
        [](const auto& index_ptr) -> GingerNodeId {
          using T = std::decay_t<decltype(index_ptr)>;

          if constexpr (!std::is_same_v<T, std::monostate>) {
            return index_ptr->NumNodes();
          }

          ABSL_UNREACHABLE();
        },
        index_);

    const GingerNodeId num_points = NumPoints();
    if (index_num_nodes != num_points) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Index size mismatch: index has %d nodes, dataset has %d points",
          index_num_nodes, num_points));
    }
  }

  return absl::OkStatus();
}

absl::Status GingerSearcherBuilder::ValidateReordering() {
  const GingerNodeId num_points = NumPoints();
  if (entry_point_ < 0 || entry_point_ >= num_points) {
    return absl::InvalidArgumentError("Entry point is out of bounds.");
  }

  const bool has_compressed_index =
      std::holds_alternative<std::unique_ptr<const CompressedCSRGraph<>>>(
          index_);
  if (has_compressed_index && WillReorder()) {
    return absl::InvalidArgumentError(
        "Cannot reorder an already compressed index.");
  }
  if (!inverse_reordering_.empty() && WillReorder()) {
    return absl::InvalidArgumentError(
        "Cannot specify inverse reordering when reordering is enabled.");
  }
  if (WillReorder() && reordering_.empty() &&
      config_.reordering_algorithm() == REORDERING_ALGORITHM_UNSPECIFIED) {
    return absl::InvalidArgumentError(
        "Reordering algorithm must be specified when reordering is enabled.");
  }

  auto validate_permutation = [&](absl::Span<const GingerNodeId> perm,
                                  absl::string_view name) -> absl::Status {
    if (perm.empty()) return absl::OkStatus();
    if (perm.size() != num_points) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s size mismatch: got %d points, dataset has %d points", name,
          perm.size(), num_points));
    }

    std::vector<bool> visited(num_points, false);
    for (GingerNodeId id : perm) {
      if (id < 0 || id >= num_points) {
        return absl::InvalidArgumentError(
            absl::StrFormat("%s contains out-of-bounds indices.", name));
      }
      if (visited[id]) {
        return absl::InvalidArgumentError(
            absl::StrFormat("%s contains duplicate indices.", name));
      }
      visited[id] = true;
    }
    return absl::OkStatus();
  };

  ABSL_RETURN_IF_ERROR(validate_permutation(reordering_, "Reordering"));
  ABSL_RETURN_IF_ERROR(
      validate_permutation(inverse_reordering_, "Inverse reordering"));

  return absl::OkStatus();
}

}  // namespace ginger
