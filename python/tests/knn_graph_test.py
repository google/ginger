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

"""Tests for ginger's kNN-graph binding: recall, row layout, bad inputs."""

import gc
import signal
import threading
import time
import weakref

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import ginger
import test_util

# A partitioning that puts up to 8,000 points into a single leaf, so that every
# pair of points is compared. What is then left of the approximation is the
# ranking of the candidates by their 4-bit codes.
_ONE_LEAF_CONFIG = """
  max_leaf_size: 8000
  leader_selection { fanout_sequence: [ 1 ] }
"""


def _unit_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
  data = test_util.random_data(n, dim, seed)
  data /= np.linalg.norm(data, axis=1, keepdims=True)
  return data


def _exact_neighbors(data: np.ndarray, metric: ginger.Metric, k: int):
  """Returns ids and float64 distances of each point's `k` nearest others."""
  distances = test_util.exact_distances(data, data, metric)
  np.fill_diagonal(distances, np.inf)
  ids = np.argsort(distances, axis=1, kind="stable")[:, :k]
  return ids, np.take_along_axis(distances, ids, axis=1)


def _recall(ids: np.ndarray, exact_ids: np.ndarray) -> float:
  """Returns the fraction of the exact neighbors that `ids` contains."""
  hits = sum(
      len(set(found.tolist()) & set(exact.tolist()))
      for found, exact in zip(ids, exact_ids, strict=True)
  )
  return hits / exact_ids.size


class BuildKnnGraphTest(parameterized.TestCase):

  def assert_rows_are_valid(self, ids, distances, n, k):
    """Checks everything about the outputs that does not depend on recall."""
    self.assertEqual(ids.shape, (n, k))
    self.assertEqual(distances.shape, (n, k))
    self.assertEqual(ids.dtype, np.int32)
    self.assertEqual(distances.dtype, np.float32)
    self.assertTrue(ids.flags.writeable)
    found = ids >= 0
    self.assertLess(ids.max(initial=-1), n)
    self.assertGreaterEqual(ids.min(initial=0), -1)
    # Padding only follows neighbors, and pads both outputs.
    bad_padding = np.argwhere(~(found[:, :-1] | ~found[:, 1:]))
    self.assertEqual(
        bad_padding.size, 0, msg=f"padding before neighbor at {bad_padding[:5]}"
    )
    np.testing.assert_array_equal(np.isposinf(distances), ~found)
    # No point is its own neighbor, and no neighbor is listed twice.
    self_loops = np.argwhere(ids == np.arange(n)[:, None])
    self.assertEqual(
        self_loops.size, 0, msg=f"self-neighbor at {self_loops[:5]}"
    )
    ordered = np.sort(ids, axis=1)
    duplicates = np.argwhere(
        (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    )
    self.assertEqual(
        duplicates.size, 0, msg=f"duplicate neighbor at {duplicates[:5]}"
    )
    unsorted = np.argwhere(distances[:, :-1] > distances[:, 1:])
    self.assertEqual(
        unsorted.size, 0, msg=f"unsorted distances at {unsorted[:5]}"
    )

  # The output is the same on every run, so the recall is a fixed number per
  # case: 0.950, 0.940, 0.870 and 0.929 when the bounds were set, with the
  # default two passes. The bounds leave room for changes in Ginger.
  @parameterized.named_parameters(
      (
          "squared_l2",
          ginger.SQUARED_L2,
          test_util.random_data,
          50,
          15,
          0.90,
      ),
      (
          "squared_l2_k30",
          ginger.SQUARED_L2,
          test_util.random_data,
          50,
          30,
          0.89,
      ),
      (
          "squared_l2_high_dim",
          ginger.SQUARED_L2,
          test_util.random_data,
          600,
          15,
          0.82,
      ),
      ("dot_product", ginger.DOT_PRODUCT, _unit_vectors, 50, 15, 0.88),
  )
  def test_default_parameters(self, metric, make_data, dim, k, min_recall):
    data = make_data(5000, dim)

    ids, distances = ginger.build_knn_graph(data, metric, k)

    self.assert_rows_are_valid(ids, distances, 5000, k)
    self.assertGreaterEqual(ids.min(), 0)
    exact_ids, _ = _exact_neighbors(data, metric, k)
    self.assertGreaterEqual(_recall(ids, exact_ids), min_recall)
    # The distances are exact.
    exact = np.take_along_axis(
        test_util.exact_distances(data, data, metric), ids, axis=1
    )
    np.testing.assert_allclose(distances, exact, rtol=1e-4, atol=1e-4)

  def test_one_leaf_finds_nearly_all_neighbors(self):
    data = test_util.random_data(3000, 24)
    exact_ids, _ = _exact_neighbors(data, ginger.SQUARED_L2, 10)

    recalls = []
    for factor in (1, 8):
      ids, distances = ginger.build_knn_graph(
          data,
          ginger.SQUARED_L2,
          10,
          config=_ONE_LEAF_CONFIG,
          overretrieve_factor=factor,
      )
      self.assert_rows_are_valid(ids, distances, 3000, 10)
      recalls.append(_recall(ids, exact_ids))

    # With every pair compared, a point only misses a neighbor that its 4-bit
    # ranking puts behind `overretrieve_factor * k` other points.
    self.assertGreaterEqual(recalls[1], 0.999)
    self.assertLess(recalls[0], recalls[1])

  def test_rerank_none_returns_quantized_distances(self):
    data = test_util.random_data(3000, 24)

    ids, distances = ginger.build_knn_graph(
        data,
        ginger.SQUARED_L2,
        10,
        config=_ONE_LEAF_CONFIG,
        rerank="none",
    )
    reranked_ids, _ = ginger.build_knn_graph(
        data,
        ginger.SQUARED_L2,
        10,
        config=_ONE_LEAF_CONFIG,
        overretrieve_factor=1,
    )

    self.assert_rows_are_valid(ids, distances, 3000, 10)
    # The same candidates as with float reranking of `k` candidates, in the
    # order of their estimated distances.
    np.testing.assert_array_equal(np.sort(ids, axis=1), np.sort(reranked_ids))
    true_distances = np.take_along_axis(
        test_util.exact_distances(data, data, ginger.SQUARED_L2),
        ids,
        axis=1,
    )
    self.assertFalse(np.allclose(distances, true_distances, rtol=1e-4))
    self.assertLess(
        np.abs(distances - true_distances).mean(), 0.1 * true_distances.mean()
    )

  def test_same_seed_gives_the_same_output(self):
    data = test_util.random_data(5000, 32)
    metric = ginger.SQUARED_L2

    ids, distances = ginger.build_knn_graph(data, metric, 10, seed=3)
    again_ids, again_distances = ginger.build_knn_graph(
        data, metric, 10, seed=3
    )
    other_ids, _ = ginger.build_knn_graph(data, metric, 10, seed=4)

    np.testing.assert_array_equal(again_ids, ids)
    np.testing.assert_array_equal(again_distances, distances)
    self.assertFalse(np.array_equal(other_ids, ids))

  def test_seed_replaces_the_seed_of_config(self):
    data = test_util.random_data(5000, 32)
    metric = ginger.SQUARED_L2
    fanout = "leader_selection { fanout_sequence: [ 10, 3 ] }"

    by_argument = ginger.build_knn_graph(
        data, metric, 10, config=f"seed: 4 {fanout}", seed=3
    )
    by_config = ginger.build_knn_graph(
        data, metric, 10, config=f"seed: 3 {fanout}"
    )
    by_default_config = ginger.build_knn_graph(data, metric, 10, seed=3)

    for name, (ids, distances) in (
        ("by_config", by_config),
        ("by_default_config", by_default_config),
    ):
      with self.subTest(name):
        np.testing.assert_array_equal(ids, by_argument[0])
        np.testing.assert_array_equal(distances, by_argument[1])

  def test_default_seed_is_42(self):
    data = test_util.random_data(5000, 32)
    metric = ginger.SQUARED_L2
    unseeded = ginger.build_knn_graph(data, metric, 10)
    seed_42 = ginger.build_knn_graph(data, metric, 10, seed=42)
    np.testing.assert_array_equal(unseeded[0], seed_42[0])
    np.testing.assert_array_equal(unseeded[1], seed_42[1])

  def test_large_overretrieve_factor_is_clamped(self):
    data = test_util.random_data(10, 8)
    ids, distances = ginger.build_knn_graph(
        data, ginger.SQUARED_L2, 1, overretrieve_factor=2**30
    )
    self.assert_rows_are_valid(ids, distances, 10, 1)

  @parameterized.named_parameters(
      ("empty", ""),
      ("only_passes", "num_passes: 2"),
      ("only_fanout", "leader_selection { fanout_sequence: [ 10, 3 ] }"),
      ("only_another_field", "print_stats: false"),
  )
  def test_config_keeps_the_defaults_it_does_not_set(self, config):
    data = test_util.random_data(5000, 32)
    metric = ginger.SQUARED_L2

    with_config = ginger.build_knn_graph(data, metric, 10, config=config)
    default = ginger.build_knn_graph(data, metric, 10)

    np.testing.assert_array_equal(with_config[0], default[0])
    np.testing.assert_array_equal(with_config[1], default[1])

  def test_config_can_change_only_the_number_of_passes(self):
    data = test_util.random_data(5000, 32)
    metric = ginger.SQUARED_L2

    one_pass = ginger.build_knn_graph(
        data, metric, 10, config="num_passes: 1"
    )
    by_kwarg = ginger.build_knn_graph(data, metric, 10, num_passes=1)
    by_override = ginger.build_knn_graph(
        data, metric, 10, config="num_passes: 3", num_passes=1
    )
    spelled_out = ginger.build_knn_graph(
        data,
        metric,
        10,
        config="num_passes: 1 leader_selection { fanout_sequence: [ 10, 3 ] }",
    )
    default_ids, _ = ginger.build_knn_graph(data, metric, 10)

    for name, result in (
        ("by_kwarg", by_kwarg),
        ("by_override", by_override),
        ("spelled_out", spelled_out),
    ):
      with self.subTest(name):
        np.testing.assert_array_equal(one_pass[0], result[0])
        np.testing.assert_array_equal(one_pass[1], result[1])
    self.assertFalse(np.array_equal(one_pass[0], default_ids))

  def test_config_changes_the_partitioning(self):
    data = test_util.random_data(5000, 32)
    exact_ids, _ = _exact_neighbors(data, ginger.SQUARED_L2, 10)

    def recall(config):
      ids, _ = ginger.build_knn_graph(
          data, ginger.SQUARED_L2, 10, config=config
      )
      return _recall(ids, exact_ids)

    # Small leaves and a single assignment per point compare few pairs.
    few_pairs = recall(
        "max_leaf_size: 64 min_leaf_size: 16"
        " leader_selection { fanout_sequence: [ 1 ] }"
    )
    all_pairs = recall(_ONE_LEAF_CONFIG)
    self.assertLess(few_pairs, all_pairs - 0.1)

  # Up to 2 * k candidates survive the 4-bit ranking. When that covers every
  # other point, the output is exact.
  @parameterized.product(n=(2, 3, 4, 5), k=(2, 3, 4, 10))
  def test_few_points(self, n, k):
    data = test_util.random_data(n, 2)

    ids, distances = ginger.build_knn_graph(data, ginger.SQUARED_L2, k)

    self.assert_rows_are_valid(ids, distances, n, k)
    num_neighbors = min(k, n - 1)
    exact_ids, exact_distances = _exact_neighbors(
        data, ginger.SQUARED_L2, num_neighbors
    )
    np.testing.assert_array_equal(ids[:, :num_neighbors], exact_ids)
    np.testing.assert_allclose(
        distances[:, :num_neighbors], exact_distances, rtol=1e-4, atol=1e-5
    )
    np.testing.assert_array_equal(ids[:, num_neighbors:], -1)
    np.testing.assert_array_equal(distances[:, num_neighbors:], np.inf)

  def test_one_point_has_no_neighbors(self):
    ids, distances = ginger.build_knn_graph(
        test_util.random_data(1, 8), ginger.SQUARED_L2, 3
    )
    np.testing.assert_array_equal(ids, [[-1, -1, -1]])
    np.testing.assert_array_equal(distances, [[np.inf, np.inf, np.inf]])

  def test_rejects_empty_data(self):
    with self.assertRaisesRegex(ValueError, "No datapoints"):
      ginger.build_knn_graph(
          np.zeros((0, 8), np.float32), ginger.SQUARED_L2, 3
      )

  def test_pads_when_k_exceeds_the_number_of_points(self):
    data = test_util.random_data(20, 16)

    ids, distances = ginger.build_knn_graph(
        data, ginger.SQUARED_L2, 1000
    )

    self.assert_rows_are_valid(ids, distances, 20, 1000)
    for i, row in enumerate(ids):
      self.assertCountEqual(row[:19].tolist(), set(range(20)) - {i})
    np.testing.assert_array_equal(ids[:, 19:], -1)

  def test_identical_points(self):
    data = np.ones((300, 16), np.float32)
    ids, distances = ginger.build_knn_graph(data, ginger.SQUARED_L2, 5)
    self.assert_rows_are_valid(ids, distances, 300, 5)
    self.assertGreaterEqual(ids.min(), 0)
    np.testing.assert_array_equal(distances, 0)

  def test_read_only_and_4_byte_aligned_arrays(self):
    data = test_util.random_data(3000, 50)
    expected_ids, expected_distances = ginger.build_knn_graph(
        data, ginger.SQUARED_L2, 10
    )
    read_only = data.copy()
    read_only.setflags(write=False)
    offset = test_util.at_byte_offset(data, 4)
    self.assertEqual(offset.ctypes.data % 64, 4)

    for name, array in (("read_only", read_only), ("offset_4", offset)):
      with self.subTest(name):
        ids, distances = ginger.build_knn_graph(
            array, ginger.SQUARED_L2, 10
        )
        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_array_equal(distances, expected_distances)

  def test_does_not_keep_the_array(self):
    data = test_util.random_data(500, 8)
    data_ref = weakref.ref(data)
    result = ginger.build_knn_graph(data, ginger.SQUARED_L2, 3)
    del data
    gc.collect()
    self.assertIsNone(data_ref())
    self.assertEqual(result[0].shape, (500, 3))

  def test_rejects_arrays_it_cannot_read_in_place(self):
    base = test_util.random_data(100, 8)
    cases = test_util.bad_arrays(base) + (
        ("one_dimensional", base[0].copy(), ValueError),
        ("no_columns", np.zeros((10, 0), np.float32), ValueError),
    )
    for name, array, error in cases:
      with self.subTest(name):
        with self.assertRaises(error):
          ginger.build_knn_graph(array, ginger.SQUARED_L2, 3)

  # Ginger rejects these points when it quantizes them.
  @parameterized.product(
      value=(np.nan, np.inf, -np.inf, 1e30),
      metric=(ginger.SQUARED_L2, ginger.DOT_PRODUCT),
      rerank=("float", "none"),
  )
  def test_rejects_data_without_a_finite_norm(self, value, metric, rerank):
    data = test_util.random_data(1000, 16)
    data[700, 2] = value
    with self.assertRaises(ValueError):
      ginger.build_knn_graph(data, metric, 5, rerank=rerank)

  @parameterized.parameters(0, -1)
  def test_rejects_non_positive_k(self, k):
    with self.assertRaisesRegex(ValueError, "k must be positive"):
      ginger.build_knn_graph(
          test_util.random_data(100, 8), ginger.SQUARED_L2, k
      )

  @parameterized.parameters(0, -1)
  def test_rejects_overretrieve_factor_below_one(self, factor):
    with self.assertRaisesRegex(ValueError, "overretrieve_factor"):
      ginger.build_knn_graph(
          test_util.random_data(100, 8),
          ginger.SQUARED_L2,
          3,
          overretrieve_factor=factor,
      )

  def test_rejects_unknown_rerank(self):
    data = test_util.random_data(100, 8)
    with self.assertRaisesRegex(ValueError, "rerank must be"):
      ginger.build_knn_graph(data, ginger.SQUARED_L2, 3, rerank="exact")
    with self.assertRaisesRegex(
        ValueError, r"rerank must be 'float' or 'none', got 'float\\x00none'\."
    ):
      ginger.build_knn_graph(
          data, ginger.SQUARED_L2, 3, rerank="float\x00none"
      )
    with self.assertRaisesRegex(
        ValueError, r"rerank must be 'float' or 'none', got '\\xff\\xfe'\."
    ):
      ginger.build_knn_graph(
          data, ginger.SQUARED_L2, 3, rerank=b"\xff\xfe"
      )
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, ginger.SQUARED_L2, 3, rerank=True)

  def test_rejects_metric_that_is_not_a_metric(self):
    data = test_util.random_data(100, 8)
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, "squared_l2", 3)
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, 2, 3)
    # The enum type converts from any integer.
    for bad_metric in (0, 99):
      with self.assertRaisesRegex(ValueError, "metric must be"):
        ginger.build_knn_graph(data, ginger.Metric(bad_metric), 3)

  def test_rejects_config_that_does_not_parse(self):
    data = test_util.random_data(100, 8)
    with self.assertRaisesRegex(
        ValueError, r'PipnnConfig: 2:\d+: .*no field named "bogus"'
    ):
      ginger.build_knn_graph(
          data,
          ginger.SQUARED_L2,
          3,
          config="num_passes: 1\n  bogus: 1",
      )
    with self.assertRaisesRegex(
        ValueError, "config is not a text-format PipnnConfig"
    ):
      ginger.build_knn_graph(
          data, ginger.SQUARED_L2, 3, config=b"\xff\xfe"
      )

  @parameterized.named_parameters(
      ("zero_fanout", "leader_selection { fanout_sequence: [ 0 ] }", "fanout"),
      (
          "no_passes",
          "num_passes: 0 leader_selection { fanout_sequence: [ 10, 3 ] }",
          "num_passes",
      ),
      (
          "leaf_sizes",
          "min_leaf_size: 900 leader_selection { fanout_sequence: [ 10, 3 ] }",
          "min_leaf_size",
      ),
  )
  def test_rejects_config_that_ginger_rejects(self, config, message):
    with self.assertRaisesRegex(ValueError, message):
      ginger.build_knn_graph(
          test_util.random_data(100, 8),
          ginger.SQUARED_L2,
          3,
          config=config,
      )

  def test_rejects_arguments_of_the_wrong_type(self):
    data = test_util.random_data(100, 8)
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, ginger.SQUARED_L2, 2.5)
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, ginger.SQUARED_L2, 2**40)
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, ginger.SQUARED_L2, 3, seed=2**40)
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, ginger.SQUARED_L2)  # pylint: disable=no-value-for-parameter
    with self.assertRaises(TypeError):
      ginger.build_knn_graph(data, ginger.SQUARED_L2, 3, "")  # pylint: disable=too-many-function-args

  def test_other_python_threads_run_during_the_call(self):
    data = test_util.random_data(30000, 32)
    ticks = 0
    started = threading.Event()
    stop = threading.Event()

    def tick():
      nonlocal ticks
      started.set()
      while not stop.is_set():
        ticks += 1
        time.sleep(0.001)

    thread = threading.Thread(target=tick)
    thread.start()
    try:
      self.assertTrue(started.wait(timeout=5.0))
      # Nothing below yields the GIL except the call itself.
      before = ticks
      ginger.build_knn_graph(data, ginger.SQUARED_L2, 10)
      during_call = ticks - before
    finally:
      stop.set()
      thread.join()

    self.assertGreater(during_call, 0)

  def test_concurrent_calls_from_python_threads(self):
    data = test_util.random_data(3000, 32)
    expected_ids, expected_distances = ginger.build_knn_graph(
        data, ginger.SQUARED_L2, 10
    )
    results = [None] * 4

    def build(i):
      results[i] = ginger.build_knn_graph(data, ginger.SQUARED_L2, 10)

    threads = [threading.Thread(target=build, args=(i,)) for i in range(4)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()

    for ids, distances in results:
      np.testing.assert_array_equal(ids, expected_ids)
      np.testing.assert_array_equal(distances, expected_distances)


# A build that would run for hours, so that a test only ends if its build is
# stopped. Ginger checks for cancellation several times per pass.
_ENDLESS_CONFIG = "num_passes: 10000000"


class InterruptTest(absltest.TestCase):

  def test_sigint_stops_the_build_with_keyboard_interrupt(self):
    test_util.set_sigint_handler(self, signal.default_int_handler)
    data = test_util.random_data(20000, 16)
    about_to_call = test_util.raise_sigint_during_next_call(self, delay=0.3)

    with self.assertRaises(KeyboardInterrupt):
      about_to_call.set()
      ginger.build_knn_graph(
          data, ginger.SQUARED_L2, 10, config=_ENDLESS_CONFIG
      )

    # The next call is not affected.
    ids, distances = ginger.build_knn_graph(data, ginger.SQUARED_L2, 10)
    again_ids, again_distances = ginger.build_knn_graph(
        data, ginger.SQUARED_L2, 10
    )
    np.testing.assert_array_equal(ids, again_ids)
    np.testing.assert_array_equal(distances, again_distances)
    self.assertGreaterEqual(ids.min(), 0)

  def test_only_a_handler_that_raises_stops_the_build(self):
    class StopError(Exception):
      pass

    handled = 0

    def handler(signum, frame):
      del signum, frame
      nonlocal handled
      handled += 1
      if handled == 5:
        raise StopError()

    test_util.set_sigint_handler(self, handler)
    data = test_util.random_data(20000, 16)
    about_to_call = threading.Event()
    done = threading.Event()

    def interrupt_repeatedly():
      about_to_call.wait()
      while not done.wait(0.01):
        signal.raise_signal(signal.SIGINT)

    thread = threading.Thread(target=interrupt_repeatedly)
    thread.start()
    try:
      # The handler returned four times before it raised. The build runs the
      # handlers at most every 100 ms, so it went on after some of those.
      with self.assertRaises(StopError):
        about_to_call.set()
        ginger.build_knn_graph(
            data, ginger.SQUARED_L2, 10, config=_ENDLESS_CONFIG
        )
    finally:
      done.set()
      thread.join()
    self.assertGreaterEqual(handled, 5)

  def test_sigint_does_not_stop_a_call_from_another_thread(self):
    # Python delivers the signal to the main thread.
    test_util.set_sigint_handler(self, signal.default_int_handler)
    data = test_util.random_data(5000, 16)
    expected_ids, _ = ginger.build_knn_graph(
        data, ginger.SQUARED_L2, 10
    )
    result = None
    worker_started = threading.Event()

    def build():
      nonlocal result
      worker_started.set()
      result = ginger.build_knn_graph(data, ginger.SQUARED_L2, 10)

    thread = threading.Thread(target=build)
    thread.start()
    try:
      self.assertTrue(worker_started.wait(timeout=5.0))
      with self.assertRaises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)
    finally:
      thread.join(timeout=60.0)
    self.assertFalse(thread.is_alive())
    self.assertIsNotNone(result)
    np.testing.assert_array_equal(result[0], expected_ids)


if __name__ == "__main__":
  absltest.main()
