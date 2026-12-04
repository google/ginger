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

// Binding for `BuildPipnnKnnGraph`: the approximate nearest neighbors of every
// point of a dataset among the other points.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "ginger/config_recommender.h"
#include "ginger/dataset.h"
#include "ginger/internal/parallel_for_with_status.h"
#include "ginger/pipnn/config.pb.h"
#include "ginger/pipnn/pipnn_impl.h"
#include "ginger/pipnn/pipnn_knn.h"
#include "python/ginger/common.h"
#include "ginger/searcher.pb.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/types/distance_metric.h"
#include "ginger/types.h"
#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

namespace ginger::python {

namespace py = ::pybind11;

namespace {

// Returns whether `rerank` asks for exact float distances. Throws `ValueError`
// unless `rerank` is "float" or "none".
bool ParseRerank(absl::string_view rerank) {
  if (rerank == "float") return true;
  if (rerank == "none") return false;
  throw py::value_error(absl::StrCat("rerank must be 'float' or 'none', got '",
                                     absl::CHexEscape(rerank), "'."));
}

constexpr int kDefaultKnnGraphNumPasses = 2;

py::tuple BuildKnnGraph(const py::array& data_array, DistanceMetric metric,
                        int k, std::optional<int> num_passes,
                        std::optional<std::string_view> config_text,
                        int overretrieve_factor, std::string_view rerank,
                        std::optional<int> seed) {
  const FloatMatrix data = CheckFloatMatrix(data_array, "data");
  if (data.rows == 0) {
    throw py::value_error("No datapoints.");
  }
  if (data.rows > std::numeric_limits<GingerNodeId>::max()) {
    throw py::value_error("data has too many rows.");
  }
  if (data.cols > std::numeric_limits<int>::max()) {
    throw py::value_error("data has too many columns.");
  }
  CheckMetric(metric);
  // Validate arguments and config before allocating output arrays or quantizing
  // the dataset.
  if (k <= 0) throw py::value_error("k must be positive.");
  if (overretrieve_factor < 1) {
    throw py::value_error("overretrieve_factor must be at least 1.");
  }
  // There are at most `data.rows - 1` other points, so a larger overretrieve
  // factor cannot find additional candidates and would only over-allocate (or
  // overflow) the workspace.
  const int64_t max_useful_factor =
      data.rows <= 1 ? 1 : 1 + (data.rows - 2) / k;
  const int effective_overretrieve_factor = static_cast<int>(
      std::min<int64_t>(overretrieve_factor, max_useful_factor));
  const bool rerank_with_floats = ParseRerank(rerank);
  PipnnConfig config;
  if (config_text.has_value()) {
    config = ParseTextProto<PipnnConfig>(*config_text, "config");
  }
  // The fanout sequence is the one field of the partitioning that the proto
  // gives no default.
  if (config.leader_selection().fanout_sequence().empty()) {
    for (const int fanout : kDefaultPipnnFanoutSequence) {
      config.mutable_leader_selection()->add_fanout_sequence(fanout);
    }
  }
  if (num_passes.has_value()) {
    config.set_num_passes(*num_passes);
  } else if (!config.has_num_passes()) {
    config.set_num_passes(kDefaultKnnGraphNumPasses);
  }
  if (seed.has_value()) config.set_seed(*seed);

  ThrowIfError(pipnn_internal::ValidatePipnnPartitioningConfig(config));
  // The float data is read in place. It only has to live for this call, and
  // the caller's reference to `data_array` keeps it alive that long.
  absl::StatusOr<std::shared_ptr<const SpanDataset>> dataset =
      SpanDataset::Wrap(data.values(), data.cols);
  ThrowIfError(dataset.status());

  py::array_t<GingerNodeId> ids({data.rows, static_cast<py::ssize_t>(k)});
  py::array_t<float> distances({data.rows, static_cast<py::ssize_t>(k)});
  GingerNodeId* const ids_out = ids.mutable_data();
  float* const distances_out = distances.mutable_data();

  // Lets SIGINT stop the build.
  SignalChecker signals;
  const absl::Status status = [&]() -> absl::Status {
    NativeCallScope scope;

    // Quantize every point to 4 bits per dimension, as
    // examples/pipnn_knn_example.cc does. The graph is built over these codes.
    const TurboQuantCodec quantizer(data.cols,
                                    static_cast<uint32_t>(config.seed()),
                                    ToTurboQuantDistanceMetric(metric));
    absl::StatusOr<TurboQuantDatasetSoA> quantized =
        TurboQuantDatasetSoA::Create(quantizer,
                                     static_cast<size_t>(data.rows));
    if (!quantized.ok()) return quantized.status();
    const absl::Status quantize_status = parallel_for_with_status(
        size_t{0}, static_cast<size_t>(data.rows), [&](size_t i) {
          return quantized->UpdatePoint(quantizer, data.row(i), i);
        });
    if (!quantize_status.ok()) return quantize_status;

    // Ginger calls this once per point, from several workers at once. Each
    // call writes only row `u` of the outputs, so the calls do not overlap.
    auto write_row = [&](GingerNodeId u,
                         absl::Span<const DistanceAndId> neighbors) {
      const size_t found = std::min<size_t>(k, neighbors.size());
      GingerNodeId* const ids_row = ids_out + static_cast<size_t>(u) * k;
      float* const distances_row = distances_out + static_cast<size_t>(u) * k;
      for (size_t j = 0; j < found; ++j) {
        ids_row[j] = neighbors[j].id;
        distances_row[j] = neighbors[j].distance;
      }
      std::fill(ids_row + found, ids_row + k, GingerNodeId{-1});
      std::fill(distances_row + found, distances_row + k,
                std::numeric_limits<float>::infinity());
      return absl::OkStatus();
    };
    return BuildPipnnKnnGraph(
        *quantized, quantizer, config, k, effective_overretrieve_factor,
        write_row,
        PipnnKnnOptions{
            .float_dataset = rerank_with_floats ? dataset->get() : nullptr,
            .is_cancelled = signals.cancellation_check()});
  }();
  // Ginger has returned, so no worker writes to the output arrays any more. If
  // the build was interrupted they are partly filled, and are dropped here.
  signals.ThrowIfInterrupted();
  ThrowIfError(status);
  return py::make_tuple(std::move(ids), std::move(distances));
}

}  // namespace

void RegisterKnnGraph(py::module_& m) {
  m.def("build_knn_graph", &BuildKnnGraph, py::arg("data").noconvert(),
        py::arg("metric"), py::arg("k"), py::kw_only(),
        py::arg("num_passes") = py::none(), py::arg("config") = py::none(),
        py::arg("overretrieve_factor") = kDefaultPipnnKnnOverretrieveFactor,
        py::arg("rerank") = "float", py::arg("seed") = py::none(), R"doc(
Finds the approximate `k` nearest neighbors of every row of `data` among the
other rows.

This builds no searcher. Ginger quantizes the points to 4 bits per dimension,
partitions them into overlapping leaves, compares all pairs of points inside
each leaf, and keeps the closest candidates of every point.

Args:
  data: C-contiguous float32 array of shape (n, dimensionality), one point per
    row. It is neither copied nor converted: other dtypes and layouts raise.
    It is only read during the call.
  metric: `SQUARED_L2` or `DOT_PRODUCT`.
  k: Number of neighbors per point.
  num_passes: Number of independent partitioning passes. Defaults to 2 unless
    set in `config`; overrides `config.num_passes` when given. More passes give
    higher recall and take proportionally longer.
  config: A text-format PipnnConfig that sets the partitioning. Only
    `num_passes`, `max_leaf_size`, `min_leaf_size`, `leader_selection`, `seed`
    and `print_stats` are used. A config may set only some of them:
    `leader_selection.fanout_sequence` defaults to [10, 3], `num_passes`
    defaults to 2, and the other fields keep the defaults of the proto.
  overretrieve_factor: With rerank="float", each point keeps
    `overretrieve_factor * k` candidates ranked by their quantized distances,
    and the best `k` by exact distance are returned. Larger values give higher
    recall and use more memory. Ignored with rerank="none".
  rerank: "float" to rank the candidates of each point by exact distances
    computed from `data`, or "none" to return the quantized distances.
  seed: Seed of the partitioning and of the quantizer. Replaces the seed of
    `config`, which is 42 unless set. The same seed, data and arguments give
    the same output.

Returns:
  A tuple (ids, distances) of an int32 array and a float32 array of shape
  (n, k). Row i holds the neighbors of point i, sorted by distance, without
  point i itself and without duplicates. Ids are row numbers of `data`. If
  fewer than `k` neighbors are found for a point, which always happens when
  k >= n, the rest of its row holds id -1 and distance +inf.

  Distances are in the units of `metric`. With rerank="float" they are exact;
  with rerank="none" they are estimates from the 4-bit codes.

Memory: on top of the quantized points and the output arrays, the call holds a
candidate buffer of 8 * (c + min(c, max(4, c // 4))) + 16 bytes per point
(about 10 * c + 16 bytes when c >= 16), where c is `overretrieve_factor * k`
with rerank="float" and `k` with rerank="none".

The call runs in parallel on Ginger's worker threads. Set the environment
variable PARLAY_NUM_THREADS to limit the number of threads.

SIGINT (e.g. Ctrl-C) stops a call made from the main thread: the call raises
KeyboardInterrupt and returns nothing. The build stops at the next cancellation
check. More generally, pending Python signal handlers run during the call, at
most every 100 ms, and an exception raised by one stops the build. A call made
from another thread is not stopped.)doc");
}

}  // namespace ginger::python
