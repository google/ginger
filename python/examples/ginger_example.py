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

"""Example of the ginger package: nearest neighbor search and kNN graphs.

Generates random points and then:

1. builds a searcher over them, searches it for the nearest neighbors of some
   queries, saves it to a file and loads it again;
2. finds the nearest neighbors of every point among the other points with
   `build_knn_graph`, which builds no searcher.

Both results are compared with exact neighbors computed with numpy, and the
recall is printed.
"""

# Run:
#   pip install .   (once, at the root of the repository)
#   python python/examples/ginger_example.py
#
# Pass --help to list the options. Ginger uses one worker thread per CPU; set
# the environment variable PARLAY_NUM_THREADS to use fewer.

import argparse
import os
import tempfile
import time

import numpy as np

import ginger

# The beam sizes that the example searches with, in increasing order.
_BEAM_SIZES = (64, 256)


def exact_neighbors(
    queries: np.ndarray,
    data: np.ndarray,
    k: int,
    query_ids: np.ndarray | None = None,
) -> np.ndarray:
  """Returns the ids of the `k` rows of `data` closest to each query.

  Args:
    queries: Array of shape (m, dimensionality).
    data: Array of shape (n, dimensionality), with n > k.
    k: Number of neighbors per query.
    query_ids: If given, `queries[i]` is `data[query_ids[i]]`, and that row is
      not returned as a neighbor of query i.

  Returns:
    An int array of shape (m, k) with the neighbors of each query, in no
    particular order.
  """
  data_norms = np.einsum("ij,ij->i", data, data)
  neighbors = np.empty((len(queries), k), dtype=np.int64)
  chunk = 100  # Bounds the size of the distance matrix.
  for start in range(0, len(queries), chunk):
    stop = min(start + chunk, len(queries))
    # Squared Euclidean distances, up to a term that is constant per query.
    distances = data_norms[None, :] - 2.0 * (queries[start:stop] @ data.T)
    if query_ids is not None:
      distances[np.arange(stop - start), query_ids[start:stop]] = np.inf
    neighbors[start:stop] = np.argpartition(distances, k - 1, axis=1)[:, :k]
  return neighbors


def recall(ids: np.ndarray, exact_ids: np.ndarray) -> float:
  """Returns the fraction of the exact neighbors that are in `ids`."""
  found = sum(
      np.intersect1d(row, exact_row).size
      for row, exact_row in zip(ids, exact_ids, strict=True)
  )
  return found / exact_ids.size


def run(num_points: int, dimensions: int, num_queries: int, k: int) -> None:
  """Runs the example and prints what it does."""
  rng = np.random.default_rng(0)
  # Ginger reads arrays in place and converts nothing, so they have to be
  # C-contiguous float32 arrays. numpy's default dtype is float64: ask for
  # float32, or convert with np.ascontiguousarray(array, dtype=np.float32).
  data = rng.standard_normal((num_points, dimensions), dtype=np.float32)
  queries = rng.standard_normal((num_queries, dimensions), dtype=np.float32)
  print(f"{num_points} points and {num_queries} queries, {dimensions} dims.")

  # 1. Build a searcher with Ginger's recommended configuration and search it.
  # The searcher holds quantized codes and does not refer to `data` once it is
  # built.
  start = time.perf_counter()
  searcher = ginger.build(data, ginger.SQUARED_L2)
  print(f"\nBuilt {searcher!r} in {time.perf_counter() - start:.2f} s.")

  # Each row of the results is sorted by distance. SQUARED_L2 distances are
  # squared Euclidean distances; with the recommended configuration they are
  # estimates from quantized codes. A larger beam gives higher recall and
  # slower searches; the beam has to be at least as large as `k`.
  exact_ids = exact_neighbors(queries, data, k)
  # The first search of a process is slower than the ones after it, so run one
  # that is not timed.
  searcher.search(queries, k=k, beam_size=_BEAM_SIZES[0])
  for beam_size in _BEAM_SIZES:
    start = time.perf_counter()
    ids, distances = searcher.search(queries, k=k, beam_size=beam_size)
    seconds = time.perf_counter() - start
    print(
        f"beam_size={beam_size}: {k}@{k} recall {recall(ids, exact_ids):.3f},"
        f" {num_queries} queries in {seconds:.3f} s."
    )
  # `ids` and `distances` are now the results of the largest beam.
  print(f"Neighbors of query 0 at beam_size={beam_size}:")
  for neighbor, distance in zip(ids[0], distances[0], strict=True):
    print(f"  id={neighbor}  distance={distance:.3f}")

  # The file holds the searcher together with the data it searches over. A
  # loaded searcher returns the same results as the one that was saved.
  with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "searcher.ginger")
    searcher.save(path)
    megabytes = os.path.getsize(path) / 1e6
    loaded = ginger.load(path)
    loaded_ids, loaded_distances = loaded.search(
        queries, k=k, beam_size=beam_size
    )
  same_results = np.array_equal(ids, loaded_ids) and np.array_equal(
      distances, loaded_distances
  )
  print(
      f"Saved the searcher ({megabytes:.1f} MB) and loaded it again; same"
      f" results: {same_results}"
  )
  if not same_results:
    raise RuntimeError("Loaded searcher returned different results.")

  # 2. The k nearest neighbors of every point, without a searcher. Row i of
  # the outputs holds the neighbors of point i, without point i itself, sorted
  # by distance; the distances are exact. `num_passes` defaults to 2; more
  # passes give higher recall and take longer.
  sample = rng.choice(num_points, size=num_queries, replace=False)
  exact_ids = exact_neighbors(data[sample], data, k, query_ids=sample)
  print()
  for num_passes in (None, 4):
    start = time.perf_counter()
    graph_ids, graph_distances = ginger.build_knn_graph(
        data, ginger.SQUARED_L2, k=k, num_passes=num_passes
    )
    seconds = time.perf_counter() - start
    label = "default (2)" if num_passes is None else str(num_passes)
    print(
        f"build_knn_graph with num_passes={label}: {k}@{k} recall"
        f" {recall(graph_ids[sample], exact_ids):.3f} on {num_queries} sampled"
        f" points, {seconds:.2f} s."
    )
  print("Neighbors of point 0:")
  for neighbor, distance in zip(graph_ids[0], graph_distances[0], strict=True):
    print(f"  id={neighbor}  distance={distance:.3f}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--num_points", type=int, default=100_000)
  parser.add_argument("--dimensions", type=int, default=64)
  parser.add_argument(
      "--num_queries",
      type=int,
      default=1000,
      help=(
          "Number of queries, and of points whose graph neighbors are checked."
          " At most --num_points."
      ),
  )
  parser.add_argument(
      "--k",
      type=int,
      default=10,
      help=(
          "Neighbors per query and per point. Less than --num_points, and at"
          f" most {_BEAM_SIZES[0]}, the smaller of the two beam sizes."
      ),
  )
  args = parser.parse_args()
  if not 0 < args.num_queries <= args.num_points:
    parser.error("--num_queries must be between 1 and --num_points.")
  if not 0 < args.k < args.num_points:
    parser.error("--k must be positive and less than --num_points.")
  if args.k > _BEAM_SIZES[0]:
    parser.error(f"--k must be at most {_BEAM_SIZES[0]}.")
  if args.dimensions <= 0:
    parser.error("--dimensions must be positive.")
  run(args.num_points, args.dimensions, args.num_queries, args.k)


if __name__ == "__main__":
  main()
