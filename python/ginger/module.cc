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

// The `ginger._core` extension module. Each feature registers its
// bindings from its own source file; this file holds what they share.

#include "python/ginger/common.h"
#include "ginger/searcher.pb.h"
#include "pybind11/pybind11.h"

namespace ginger::python {

PYBIND11_MODULE(_core, m) {
  m.doc() = "Native bindings for Ginger. Use the ginger package instead.";

  // Local to this module: only exceptions thrown by these bindings are
  // translated.
  pybind11::register_local_exception<GingerError>(m, "GingerError",
                                                  PyExc_RuntimeError);

  pybind11::enum_<DistanceMetric>(
      m, "Metric",
      "Distance between two points. Lower distances mean more similar points.")
      .value("SQUARED_L2", SQUARED_L2, "Squared Euclidean distance.")
      .value("DOT_PRODUCT", DOT_PRODUCT, "Negative dot product.");

  RegisterSearcher(m);
  RegisterKnnGraph(m);
}

}  // namespace ginger::python
