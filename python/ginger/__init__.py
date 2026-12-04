# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Python bindings for Ginger, an approximate nearest neighbor search library.

  import numpy as np
  import ginger

  data = np.random.default_rng(0).standard_normal((10_000, 64), np.float32)
  searcher = ginger.build(data, ginger.SQUARED_L2)
  ids, distances = searcher.search(data[:5], k=10, beam_size=64)
  searcher.save("/tmp/index.ginger")
  searcher = ginger.load("/tmp/index.ginger")

  # The 15 nearest neighbors of every point, without building a searcher.
  ids, distances = ginger.build_knn_graph(data, ginger.SQUARED_L2, k=15)

Distances are in Ginger's units: `SQUARED_L2` is the squared Euclidean distance
and `DOT_PRODUCT` is the negative dot product, so lower always means more
similar.
Arrays are passed to Ginger as they are. They must be C-contiguous float32
arrays; nothing is converted or copied.

Errors: invalid arguments raise `ValueError` (or `TypeError` for an argument of
the wrong type or an array of the wrong dtype). Every other failure inside
Ginger raises `GingerError`.

Processes: Ginger's worker threads do not survive `fork()`. Do not use this
package in a process forked from one that has already used it: calls that run
on the worker threads wait there for threads that no longer exist. Start worker
processes with the spawn or forkserver method instead.
"""

from ginger import _core

GingerError = _core.GingerError
Metric = _core.Metric
SQUARED_L2 = Metric.SQUARED_L2
DOT_PRODUCT = Metric.DOT_PRODUCT

Searcher = _core.Searcher
build = _core.build
load = _core.load
build_knn_graph = _core.build_knn_graph

__all__ = (
    "DOT_PRODUCT",
    "GingerError",
    "Metric",
    "SQUARED_L2",
    "Searcher",
    "build",
    "build_knn_graph",
    "load",
)
