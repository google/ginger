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

// Bindings for building, searching, saving and loading a `GingerSearcher`.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "ginger/ginger.h"
#include "ginger/internal/parallel_for_with_status.h"
#include "python/ginger/common.h"
#include "google/protobuf/text_format.h"
#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

namespace ginger::python {

namespace py = ::pybind11;

namespace {

// Converts a `str`, `bytes` or `os.PathLike` to a file name.
std::string ToFileName(const py::object& path) {
  py::object fs_path =
      py::reinterpret_steal<py::object>(PyOS_FSPath(path.ptr()));
  if (!fs_path) throw py::error_already_set();
  if (py::isinstance<py::str>(fs_path)) {
    fs_path = py::reinterpret_steal<py::object>(
        PyUnicode_EncodeFSDefault(fs_path.ptr()));
    if (!fs_path) throw py::error_already_set();
  }
  std::string file_name = fs_path.cast<std::string>();
  if (file_name.find('\0') != std::string::npos) {
    throw py::value_error("path contains a null byte.");
  }
  return file_name;
}

py::object Build(const py::array& data_array,
                 std::optional<DistanceMetric> metric,
                 std::optional<float> alpha,
                 std::optional<std::string_view> config_text) {
  const FloatMatrix data = CheckFloatMatrix(data_array, "data");
  if (data.cols > std::numeric_limits<int>::max()) {
    throw py::value_error("data has too many columns.");
  }

  GingerSearcherConfig config;
  if (config_text.has_value()) {
    if (metric.has_value() || alpha.has_value()) {
      throw py::value_error(
          "metric and alpha only apply to the recommended configuration; "
          "when config is given, set them in the config.");
    }
    config = ParseTextProto<GingerSearcherConfig>(*config_text, "config");
  } else {
    if (!metric.has_value()) {
      throw py::value_error("metric is required unless config is given.");
    }
    CheckMetric(*metric);
    absl::StatusOr<GingerSearcherConfig> recommended =
        RecommendGingerConfig(static_cast<int>(data.cols), *metric,
                              alpha.value_or(kDefaultRobustPruneAlpha));
    ThrowIfError(recommended.status());
    config = *std::move(recommended);
  }

  // Tells, after the build, whether Ginger still uses the dataset that views
  // the array's memory. The build drops it if the config says so, and replaces
  // it with a copy if it reorders the points.
  std::weak_ptr<const SpanDataset> array_view;
  // Lets SIGINT stop the build.
  SignalChecker signals;
  absl::StatusOr<std::unique_ptr<GingerSearcher>> searcher =
      [&]() -> absl::StatusOr<std::unique_ptr<GingerSearcher>> {
    NativeCallScope scope;
    absl::StatusOr<std::shared_ptr<const SpanDataset>> dataset =
        SpanDataset::Wrap(data.values(), data.cols);
    if (!dataset.ok()) return dataset.status();
    array_view = *dataset;
    return GingerSearcherBuilder(std::move(config))
        .AddDataset(*std::move(dataset))
        .SetCancellationCheck(signals.cancellation_check())
        .Build();
  }();
  signals.ThrowIfInterrupted();
  ThrowIfError(searcher.status());

  py::object result = py::cast(*std::move(searcher));
  if (!array_view.expired()) {
    // The searcher reads the array's memory in place, so the Python object
    // keeps the array alive, and releases it after the searcher is destroyed.
    // The reference is taken here, with the GIL held, rather than by a deleter
    // of the dataset, which Ginger may run on a thread without the GIL.
    py::detail::keep_alive_impl(result, data_array);
  }
  return result;
}

std::unique_ptr<GingerSearcher> Load(const py::object& path) {
  const std::string file_name = ToFileName(path);
  absl::StatusOr<std::unique_ptr<GingerSearcher>> searcher = [&] {
    NativeCallScope scope;
    return io::LoadGingerSearcher(file_name);
  }();
  ThrowIfError(searcher.status());
  return *std::move(searcher);
}

void Save(const GingerSearcher& searcher, const py::object& path) {
  const std::string file_name = ToFileName(path);
  const absl::Status status = [&] {
    NativeCallScope scope;
    return io::SaveGingerSearcher(searcher, file_name);
  }();
  ThrowIfError(status);
}

py::tuple Search(const GingerSearcher& searcher, const py::array& queries_array,
                 int k, int beam_size) {
  CheckFloatArray(queries_array, "queries");
  const bool single_query = queries_array.ndim() == 1;
  if (!single_query && queries_array.ndim() != 2) {
    throw py::value_error(
        absl::StrCat("queries must have 1 or 2 dimensions, got ",
                     queries_array.ndim(), "."));
  }
  const FloatMatrix queries = {
      .data = static_cast<const float*>(queries_array.data()),
      .rows = single_query ? 1 : queries_array.shape(0),
      .cols = queries_array.shape(single_query ? 0 : 1)};
  if (queries.cols != searcher.dimensionality()) {
    throw py::value_error(absl::StrCat("queries have ", queries.cols,
                                       " dimensions, but the searcher has ",
                                       searcher.dimensionality(), "."));
  }
  if (k <= 0) throw py::value_error("k must be positive.");
  if (beam_size < k) {
    throw py::value_error(absl::StrCat("beam_size (", beam_size,
                                       ") must be at least k (", k, ")."));
  }

  const std::vector<py::ssize_t> shape =
      single_query ? std::vector<py::ssize_t>{k}
                   : std::vector<py::ssize_t>{queries.rows, k};
  py::array_t<GingerNodeId> ids(shape);
  py::array_t<float> distances(shape);
  if (queries.rows == 0) {
    return py::make_tuple(std::move(ids), std::move(distances));
  }
  GingerNodeId* const ids_out = ids.mutable_data();
  float* const distances_out = distances.mutable_data();

  const SearchOptions options = searcher.DefaultSearchOptions(k, beam_size);
  auto run_query = [&](size_t i) -> absl::Status {
    absl::StatusOr<std::vector<DistanceAndId>> neighbors =
        searcher.FindNeighbors(queries.row(i), options);
    if (!neighbors.ok()) return neighbors.status();
    const size_t found = std::min<size_t>(k, neighbors->size());
    GingerNodeId* const ids_row = ids_out + i * k;
    float* const distances_row = distances_out + i * k;
    for (size_t j = 0; j < found; ++j) {
      ids_row[j] = (*neighbors)[j].id;
      distances_row[j] = (*neighbors)[j].distance;
    }
    std::fill(ids_row + found, ids_row + k, GingerNodeId{-1});
    std::fill(distances_row + found, distances_row + k,
              std::numeric_limits<float>::infinity());
    return absl::OkStatus();
  };

  const absl::Status status = [&]() -> absl::Status {
    if (queries.rows == 1) {
      // `FindNeighbors` is single-threaded; avoid starting a Parlay worker pool
      // for a single query.
      py::gil_scoped_release release_gil;
      return run_query(0);
    }
    NativeCallScope scope;
    // Each query writes only its own row of the outputs. Pass granularity=1 so
    // Parlay does not run query 0 serially to auto-tune before waking workers.
    return parallel_for_with_status(0, queries.rows, run_query,
                                    /*granularity=*/1);
  }();
  ThrowIfError(status);
  return py::make_tuple(std::move(ids), std::move(distances));
}

std::string ConfigText(const GingerSearcher& searcher) {
  std::string text;
  if (!google::protobuf::TextFormat::PrintToString(searcher.config(), &text)) {
    throw GingerError("Failed to format searcher config.");
  }
  return text;
}

std::string Repr(const GingerSearcher& searcher) {
  return absl::StrCat("<ginger.Searcher size=", searcher.size(),
                      " dimensionality=", searcher.dimensionality(), " metric=",
                      DistanceMetric_Name(searcher.config().distance_metric()),
                      ">");
}

}  // namespace

void RegisterSearcher(py::module_& m) {
  py::class_<GingerSearcher>(m, "Searcher", R"doc(
An index for approximate nearest neighbor search.

Create one with `build` or `load`. A searcher does not change once it exists,
and `search` and `save` may be called from several threads at once.

A searcher refers to the array it was built from only if it reads the array's
memory in place. That is the case when its configuration keeps the float data
and does not reorder the points; the searcher then keeps a reference to the
array, and the array must not be modified while the searcher exists. The
recommended configuration drops the float data, and its searchers do not refer
to the array.)doc")
      .def("search", &Search, py::arg("queries").noconvert(), py::arg("k"),
           py::arg("beam_size"), R"doc(
Finds the approximate nearest neighbors of one query or of a batch of queries.

Args:
  queries: C-contiguous float32 array of shape (dimensionality,) for one query
    or (m, dimensionality) for a batch. It is not converted: other dtypes and
    layouts raise.
  k: Number of neighbors to return per query.
  beam_size: Size of the search beam, at least `k`. Larger values give higher
    recall and slower searches.

Returns:
  A tuple (ids, distances) of an int32 array and a float32 array, of shape
  (k,) for one query or (m, k) for a batch. Each row is sorted by distance.
  Ids are row numbers of the array the searcher was built from. If fewer than
  `k` neighbors are found, the rest of the row holds id -1 and distance +inf.

  Distances are in the searcher's metric. They come from the representation
  that Ginger ranks the results with. For the recommended configuration that
  is 12-bit quantized codes, so the distances are estimates.

Batches are searched in parallel on Ginger's worker threads. Set the
environment variable PARLAY_NUM_THREADS to limit their number.)doc")
      .def("save", &Save, py::arg("path"), R"doc(
Saves the searcher, with the data it searches over, to one local file.

Args:
  path: File name, as a str, bytes or os.PathLike.)doc")
      .def_property_readonly("size", &GingerSearcher::size,
                             "Number of points in the searcher.")
      .def_property_readonly(
          "dimensionality", &GingerSearcher::dimensionality,
          "Number of coordinates of each point and of each query.")
      .def_property_readonly(
          "metric",
          [](const GingerSearcher& searcher) {
            return searcher.config().distance_metric();
          },
          "The `Metric` that distances are measured in.")
      .def_property_readonly("config", &ConfigText,
                             "The searcher's configuration, as a text-format "
                             "GingerSearcherConfig.")
      .def("__repr__", &Repr);

  m.def("build", &Build, py::arg("data").noconvert(),
        py::arg("metric") = py::none(), py::kw_only(),
        py::arg("alpha") = py::none(), py::arg("config") = py::none(), R"doc(
Builds a searcher over the rows of `data`.

By default the searcher uses Ginger's recommended configuration for `metric`,
which searches over quantized codes and drops the float data after the build.
Pass `config` to choose the configuration yourself.

Args:
  data: C-contiguous float32 array of shape (n, dimensionality), one point per
    row. It is neither copied nor converted: other dtypes and layouts raise.
    If the configuration keeps the float data and does not reorder the
    points, the searcher reads the array in place: it keeps a reference to the
    array, and the array must not be modified while the searcher exists.
  metric: `SQUARED_L2` or `DOT_PRODUCT`. Required unless `config` is given.
  alpha: RobustPrune alpha of the recommended configuration, at least 1.0.
    Defaults to 1.08.
  config: A text-format GingerSearcherConfig to use instead of the recommended
    configuration. `metric` and `alpha` must then be left out.

Returns:
  The built `Searcher`.

The build runs in parallel on Ginger's worker threads. Set the environment
variable PARLAY_NUM_THREADS to limit their number.

SIGINT (e.g. Ctrl-C) stops a build started from the main thread: the call raises
KeyboardInterrupt and returns nothing. The build stops at the next cancellation
check. More generally, pending Python signal handlers run during the call, at
most every 100 ms, and an exception raised by one stops the build. A build
started from another thread is not stopped.)doc");

  m.def("load", &Load, py::arg("path"), R"doc(
Loads a searcher from a file written by `Searcher.save`.

Only load files from sources you trust: the contents are not fully validated.

Args:
  path: File name, as a str, bytes or os.PathLike.

Returns:
  The loaded `Searcher`.)doc");
}

}  // namespace ginger::python
