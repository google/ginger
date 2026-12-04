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

"""Tests for ginger's searcher bindings: build, search, save and load."""

import gc
import os
import pathlib
import signal
import threading
import time
import weakref

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

import ginger
import test_util

# A configuration that keeps the float data and searches over it. Searches
# then read the numpy array in place, and distances are exact.
_FLOAT_CONFIG = """
  distance_metric: SQUARED_L2
  vamana_config {
    max_degree: 32
    passes { max_beam_width: 64 prune_config { alpha: 1.2 } }
  }
"""


def _low_rank_data(
    n: int, dim: int, rank: int = 48, seed: int = 0
) -> np.ndarray:
  """Returns points close to a `rank`-dimensional subspace, which PCA keeps."""
  rng = np.random.default_rng(seed)
  latent = rng.standard_normal((n, rank), dtype=np.float32)
  mixing = rng.standard_normal((rank, dim), dtype=np.float32) / np.sqrt(rank)
  noise = 0.01 * rng.standard_normal((n, dim), dtype=np.float32)
  return np.ascontiguousarray(latent @ mixing + noise, dtype=np.float32)


def _recall(
    ids: np.ndarray,
    queries: np.ndarray,
    data: np.ndarray,
    metric: ginger.Metric,
) -> float:
  """Returns the fraction of the exact nearest neighbors that `ids` contains."""
  k = ids.shape[1]
  exact_ids = np.argsort(
      test_util.exact_distances(queries, data, metric), axis=1
  )[:, :k]
  hits = sum(
      len(set(found.tolist()) & set(exact.tolist()))
      for found, exact in zip(ids, exact_ids, strict=True)
  )
  return hits / exact_ids.size


class BuildTest(parameterized.TestCase):

  # The recommended configuration trains a PCA from 512 dimensions on. Ginger
  # keeps the projection only if the data has few significant directions, so
  # the low-rank cases also project the queries.
  @parameterized.named_parameters(
      (
          "squared_l2",
          ginger.SQUARED_L2,
          test_util.random_data,
          32,
          0.95,
          False,
      ),
      (
          "squared_l2_pca_trained",
          ginger.SQUARED_L2,
          test_util.random_data,
          600,
          0.95,
          False,
      ),
      (
          "squared_l2_pca_kept",
          ginger.SQUARED_L2,
          _low_rank_data,
          600,
          0.95,
          True,
      ),
      (
          "dot_product",
          ginger.DOT_PRODUCT,
          test_util.random_data,
          32,
          0.95,
          False,
      ),
      (
          "dot_product_pca_trained",
          ginger.DOT_PRODUCT,
          test_util.random_data,
          600,
          0.85,
          False,
      ),
      (
          "dot_product_pca_kept",
          ginger.DOT_PRODUCT,
          _low_rank_data,
          600,
          0.95,
          True,
      ),
  )
  def test_recommended_config(
      self, metric, make_data, dim, min_recall, expect_pca
  ):
    points = make_data(5200, dim)
    data = np.ascontiguousarray(points[:5000])
    queries = np.ascontiguousarray(points[5000:])

    searcher = ginger.build(data, metric)
    ids, distances = searcher.search(queries, k=10, beam_size=256)
    one_ids, one_distances = searcher.search(queries[0], k=10, beam_size=256)

    self.assertEqual(searcher.size, 5000)
    self.assertEqual(searcher.dimensionality, dim)
    self.assertEqual(searcher.metric, metric)
    np.testing.assert_array_equal(one_ids, ids[0])
    np.testing.assert_array_equal(one_distances, distances[0])
    self.assertEqual("pca {" in searcher.config, expect_pca)
    self.assertGreaterEqual(_recall(ids, queries, data, metric), min_recall)
    # Distances are estimates from quantized codes, close to the exact ones.
    exact = np.take_along_axis(
        test_util.exact_distances(queries, data, metric), ids, axis=1
    )
    np.testing.assert_allclose(
        distances, exact, rtol=0, atol=0.005 * np.abs(exact).mean()
    )

  def test_alpha(self):
    data = test_util.random_data(2000, 16)
    searcher = ginger.build(data, ginger.SQUARED_L2, alpha=1.2)
    self.assertIn("alpha: 1.2", searcher.config)
    self.assertIn(
        "alpha: 1.08", ginger.build(data, ginger.SQUARED_L2).config
    )

  def test_custom_config_reads_the_array_in_place(self):
    data = test_util.random_data(3000, 16)
    queries = test_util.random_data(100, 16, seed=1)

    searcher = ginger.build(data, config=_FLOAT_CONFIG)
    ids, distances = searcher.search(queries, k=5, beam_size=64)

    self.assertGreaterEqual(
        _recall(ids, queries, data, ginger.SQUARED_L2), 0.95
    )
    exact = np.take_along_axis(
        test_util.exact_distances(queries, data, ginger.SQUARED_L2),
        ids,
        axis=1,
    )
    np.testing.assert_allclose(distances, exact, rtol=1e-4, atol=1e-4)

  def test_config_of_a_searcher_builds_another(self):
    data = test_util.random_data(2000, 16)
    searcher = ginger.build(data, ginger.DOT_PRODUCT)
    rebuilt = ginger.build(data, config=searcher.config)
    self.assertEqual(rebuilt.config, searcher.config)
    self.assertEqual(rebuilt.metric, ginger.DOT_PRODUCT)

  def test_searcher_keeps_the_array_it_reads_in_place(self):
    data = test_util.random_data(3000, 16)
    copy = data.copy()
    data_ref = weakref.ref(data)
    searcher = ginger.build(data, config=_FLOAT_CONFIG)

    del data
    gc.collect()
    self.assertIsNotNone(data_ref())
    # Churn the allocator so that freed memory would be reused.
    churn = [np.full((3000, 16), float(i), np.float32) for i in range(20)]
    ids, distances = searcher.search(copy[:100], k=5, beam_size=64)
    del churn

    exact = np.take_along_axis(
        test_util.exact_distances(copy[:100], copy, ginger.SQUARED_L2),
        ids,
        axis=1,
    )
    np.testing.assert_allclose(distances, exact, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(ids[:, 0], np.arange(100))

    del searcher
    gc.collect()
    self.assertIsNone(data_ref())

  @parameterized.named_parameters(("low_dim", 16), ("with_pca", 600))
  def test_recommended_config_releases_the_array(self, dim):
    data = test_util.random_data(3000, dim)
    copy = data.copy()
    data_ref = weakref.ref(data)
    searcher = ginger.build(data, ginger.SQUARED_L2)
    self.assertIn("drop_dataset: true", searcher.config)

    del data
    gc.collect()
    # The searcher holds quantized codes and no longer reads the array.
    self.assertIsNone(data_ref())
    # Churn the allocator so that the array's memory is reused.
    churn = [np.full((3000, dim), float(i), np.float32) for i in range(20)]
    ids, _ = searcher.search(copy[:100], k=5, beam_size=64)
    del churn

    np.testing.assert_array_equal(ids[:, 0], np.arange(100))

  def test_reordered_float_data_is_a_copy_and_releases_the_array(self):
    # A build that keeps the float data and reorders the points copies the
    # points in their new order, so the searcher does not read the array.
    data = test_util.random_data(3000, 16)
    copy = data.copy()
    data_ref = weakref.ref(data)
    searcher = ginger.build(
        data,
        config=_FLOAT_CONFIG
        + "reordering_algorithm: RECURSIVE_GRAPH_PARTITIONING",
    )

    del data
    gc.collect()
    self.assertIsNone(data_ref())
    # Churn the allocator so that the array's memory is reused.
    churn = [np.full((3000, 16), float(i), np.float32) for i in range(20)]
    ids, distances = searcher.search(copy[:100], k=5, beam_size=64)
    del churn

    exact = np.take_along_axis(
        test_util.exact_distances(copy[:100], copy, ginger.SQUARED_L2),
        ids,
        axis=1,
    )
    np.testing.assert_allclose(distances, exact, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(ids[:, 0], np.arange(100))

  def test_read_only_array(self):
    data = test_util.random_data(2000, 16)
    data.setflags(write=False)
    searcher = ginger.build(data, config=_FLOAT_CONFIG)
    ids, _ = searcher.search(data[:50], k=1, beam_size=32)
    np.testing.assert_array_equal(ids[:, 0], np.arange(50))

  @parameterized.named_parameters(
      ("float_data", {"config": _FLOAT_CONFIG}, 16),
      ("float_data_odd_dim", {"config": _FLOAT_CONFIG}, 67),
      ("recommended", {"metric": ginger.SQUARED_L2}, 50),
      ("recommended_with_pca", {"metric": ginger.SQUARED_L2}, 600),
  )
  def test_array_whose_rows_are_only_4_byte_aligned(self, build_args, dim):
    data = test_util.at_byte_offset(test_util.random_data(3000, dim), 4)
    queries = test_util.at_byte_offset(
        test_util.random_data(100, dim, seed=1), 4
    )
    self.assertTrue(data.flags.aligned)
    self.assertEqual(data.ctypes.data % 64, 4)

    searcher = ginger.build(data, **build_args)
    ids, distances = searcher.search(queries, k=5, beam_size=128)

    self.assertGreaterEqual(
        _recall(ids, queries, data, ginger.SQUARED_L2), 0.9
    )
    exact = np.take_along_axis(
        test_util.exact_distances(queries, data, ginger.SQUARED_L2),
        ids,
        axis=1,
    )
    np.testing.assert_allclose(
        distances, exact, rtol=0, atol=0.02 * np.abs(exact).mean()
    )

  def test_rejects_arrays_it_cannot_read_in_place(self):
    base = test_util.random_data(100, 8)
    cases = test_util.bad_arrays(base) + (
        ("one_dimensional", base[0].copy(), ValueError),
        ("no_columns", np.zeros((10, 0), np.float32), ValueError),
    )
    for name, array, error in cases:
      with self.subTest(name):
        with self.assertRaises(error):
          ginger.build(array, ginger.SQUARED_L2)

  def test_rejects_empty_data(self):
    with self.assertRaisesRegex(ValueError, "Empty dataset"):
      ginger.build(np.zeros((0, 8), np.float32), ginger.SQUARED_L2)

  # The recommended configuration quantizes every point, and Ginger rejects
  # these points when it does.
  @parameterized.product(
      value=(np.nan, np.inf, -np.inf, 1e30),
      metric=(ginger.SQUARED_L2, ginger.DOT_PRODUCT),
      dim=(16, 600),
  )
  def test_recommended_config_rejects_data_without_a_finite_norm(
      self, value, metric, dim
  ):
    data = test_util.random_data(1000, dim)
    data[700, 2] = value
    with self.assertRaises(ValueError):
      ginger.build(data, metric)

  def test_accepts_large_values_with_a_finite_norm(self):
    data = test_util.random_data(1000, 16)
    data[3] = 1e18
    searcher = ginger.build(data, config=_FLOAT_CONFIG)
    self.assertEqual(searcher.size, 1000)
    searcher.search(data[3], k=1, beam_size=32)

  @parameterized.parameters(
      (1, 1),
      (2, 1),
      (3, 1),
      (4, 4),
      (5, 5),
      (8, 8),
      (17, 17),
  )
  def test_few_points(self, n, min_found):
    data = test_util.random_data(n, 16)

    searcher = ginger.build(data, ginger.SQUARED_L2)
    ids, distances = searcher.search(data, k=n + 2, beam_size=64)

    self.assertEqual(searcher.size, n)
    found = ids >= 0
    # Padding only follows results, and pads both outputs.
    self.assertTrue((found[:, :-1] | ~found[:, 1:]).all())
    np.testing.assert_array_equal(np.isposinf(distances), ~found)
    self.assertLess(ids.max(), n)
    for row in ids:
      valid = row[row >= 0]
      self.assertLen(set(valid.tolist()), len(valid))
    # With 2 or 3 points, the recommended configuration currently returns a
    # single neighbor per query; from 4 points up it returns all n points.
    self.assertTrue((found.sum(axis=1) >= min_found).all())
    if min_found == n:
      np.testing.assert_array_equal(ids[:, 0], np.arange(n))

  def test_identical_points(self):
    data = np.ones((300, 16), np.float32)
    searcher = ginger.build(data, ginger.SQUARED_L2)
    ids, distances = searcher.search(data[0], k=5, beam_size=16)
    self.assertLen(set(ids.tolist()), 5)
    np.testing.assert_allclose(distances, 0, atol=1e-3)

  def test_metric_is_required_without_config(self):
    with self.assertRaisesRegex(ValueError, "metric is required"):
      ginger.build(test_util.random_data(100, 8))

  def test_rejects_too_many_columns(self):
    with self.assertRaisesRegex(ValueError, "too many columns"):
      ginger.build(np.empty((0, 2**31), dtype=np.float32), ginger.SQUARED_L2)

  def test_config_excludes_metric_and_alpha(self):
    data = test_util.random_data(100, 8)
    with self.assertRaisesRegex(ValueError, "only apply to the recommended"):
      ginger.build(data, ginger.SQUARED_L2, config=_FLOAT_CONFIG)
    with self.assertRaisesRegex(ValueError, "only apply to the recommended"):
      ginger.build(data, alpha=1.2, config=_FLOAT_CONFIG)

  def test_rejects_config_that_does_not_parse(self):
    data = test_util.random_data(100, 8)
    with self.assertRaisesRegex(ValueError, r'2:\d+: .*no field named "bogus"'):
      ginger.build(
          data,
          config="distance_metric: SQUARED_L2\n  bogus: 1",
      )
    with self.assertRaisesRegex(
        ValueError, "config is not a text-format GingerSearcherConfig"
    ):
      ginger.build(data, config=b"\xff\xfe")

  def test_rejects_config_that_ginger_rejects(self):
    with self.assertRaisesRegex(ValueError, "Distance metric is not set"):
      ginger.build(test_util.random_data(100, 8), config="")

  @parameterized.parameters(0.5, float("nan"))
  def test_rejects_alpha_below_one(self, alpha):
    with self.assertRaisesRegex(ValueError, "alpha"):
      ginger.build(
          test_util.random_data(100, 8), ginger.SQUARED_L2, alpha=alpha
      )

  def test_rejects_metric_that_is_not_a_metric(self):
    data = test_util.random_data(100, 8)
    with self.assertRaises(TypeError):
      ginger.build(data, "squared_l2")
    with self.assertRaises(TypeError):
      ginger.build(data, 2)
    # The enum type converts from any integer.
    for bad_metric in (0, 99):
      with self.assertRaisesRegex(ValueError, "metric must be"):
        ginger.build(data, ginger.Metric(bad_metric))

  def test_alpha_and_config_are_keyword_only(self):
    with self.assertRaises(TypeError):
      ginger.build(test_util.random_data(100, 8), ginger.SQUARED_L2, 1.2)  # pylint: disable=too-many-function-args

  def test_other_python_threads_run_during_a_build(self):
    data = test_util.random_data(20000, 32)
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
      # Nothing below yields the GIL except the build itself.
      before = ticks
      ginger.build(data, ginger.SQUARED_L2)
      during_build = ticks - before
    finally:
      stop.set()
      thread.join()

    self.assertGreater(during_build, 0)

  def test_searcher_cannot_be_constructed_directly(self):
    with self.assertRaises(TypeError):
      ginger.Searcher()


class SearchTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.data = test_util.random_data(3000, 24)
    cls.queries = test_util.random_data(200, 24, seed=1)
    cls.searcher = ginger.build(cls.data, ginger.SQUARED_L2)
    cls.ids, cls.distances = cls.searcher.search(
        cls.queries, k=10, beam_size=64
    )
    for array in (cls.data, cls.queries, cls.ids, cls.distances):
      array.setflags(write=False)

  def test_batch_output(self):
    self.assertEqual(self.ids.shape, (200, 10))
    self.assertEqual(self.distances.shape, (200, 10))
    self.assertEqual(self.ids.dtype, np.int32)
    self.assertEqual(self.distances.dtype, np.float32)
    fresh_ids, fresh_distances = self.searcher.search(
        self.queries[:1], k=10, beam_size=64
    )
    self.assertTrue(fresh_ids.flags.writeable)
    self.assertTrue(fresh_distances.flags.writeable)
    self.assertGreaterEqual(self.ids.min(), 0)
    self.assertLess(self.ids.max(), 3000)
    self.assertTrue((np.diff(self.distances, axis=1) >= 0).all())
    for row in self.ids:
      self.assertLen(set(row.tolist()), 10)
    self.assertGreaterEqual(
        _recall(self.ids, self.queries, self.data, ginger.SQUARED_L2), 0.9
    )

  def test_single_query_matches_its_row_of_the_batch(self):
    for i in range(20):
      with self.subTest(query_index=i):
        ids, distances = self.searcher.search(
            self.queries[i], k=10, beam_size=64
        )
        self.assertEqual(ids.shape, (10,))
        self.assertEqual(distances.shape, (10,))
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(distances.dtype, np.float32)
        np.testing.assert_array_equal(ids, self.ids[i])
        np.testing.assert_array_equal(distances, self.distances[i])

  @parameterized.parameters(1, 2, 17, 64)
  def test_batch_size_does_not_change_results(self, batch_size):
    ids, distances = self.searcher.search(
        self.queries[:batch_size], k=10, beam_size=64
    )
    np.testing.assert_array_equal(ids, self.ids[:batch_size])
    np.testing.assert_array_equal(distances, self.distances[:batch_size])

  def test_empty_batch(self):
    ids, distances = self.searcher.search(
        np.zeros((0, 24), np.float32), k=10, beam_size=64
    )
    self.assertEqual(ids.shape, (0, 10))
    self.assertEqual(distances.shape, (0, 10))
    self.assertEqual(ids.dtype, np.int32)
    self.assertEqual(distances.dtype, np.float32)

  def test_read_only_and_4_byte_aligned_queries(self):
    read_only = self.queries.copy()
    read_only.setflags(write=False)
    for name, queries in (
        ("read_only", read_only),
        ("offset_4", test_util.at_byte_offset(self.queries, 4)),
    ):
      with self.subTest(name):
        ids, distances = self.searcher.search(queries, k=10, beam_size=64)
        np.testing.assert_array_equal(ids, self.ids)
        np.testing.assert_array_equal(distances, self.distances)

  @parameterized.parameters(1, 40)
  def test_pads_when_k_exceeds_the_number_of_points(self, num_queries):
    data = test_util.random_data(20, 16)
    searcher = ginger.build(data, ginger.SQUARED_L2)

    ids, distances = searcher.search(
        test_util.random_data(num_queries, 16, seed=1), k=30, beam_size=64
    )

    self.assertEqual(ids.shape, (num_queries, 30))
    for row in ids:
      self.assertCountEqual(row[:20].tolist(), range(20))
    np.testing.assert_array_equal(ids[:, 20:], -1)
    self.assertTrue(np.isfinite(distances[:, :20]).all())
    self.assertTrue((np.diff(distances[:, :20], axis=1) >= 0).all())
    np.testing.assert_array_equal(distances[:, 20:], np.inf)

  @parameterized.parameters(0, -1)
  def test_rejects_non_positive_k(self, k):
    with self.assertRaisesRegex(ValueError, "k must be positive"):
      self.searcher.search(self.queries, k=k, beam_size=64)

  def test_rejects_beam_smaller_than_k(self):
    with self.assertRaisesRegex(ValueError, "beam_size .* at least k"):
      self.searcher.search(self.queries, k=10, beam_size=9)
    self.searcher.search(self.queries[:1], k=10, beam_size=10)

  def test_rejects_k_and_beam_that_are_not_ints(self):
    with self.assertRaises(TypeError):
      self.searcher.search(self.queries, k=10.5, beam_size=64)
    with self.assertRaises(TypeError):
      self.searcher.search(self.queries, k=10, beam_size=2**40)
    with self.assertRaises(TypeError):
      self.searcher.search(self.queries, k=10)  # pylint: disable=no-value-for-parameter

  def test_rejects_queries_of_the_wrong_dimension(self):
    with self.assertRaisesRegex(ValueError, "25 dimensions.*searcher has 24"):
      self.searcher.search(np.zeros((3, 25), np.float32), k=1, beam_size=8)
    with self.assertRaisesRegex(ValueError, "23 dimensions.*searcher has 24"):
      self.searcher.search(np.zeros(23, np.float32), k=1, beam_size=8)
    with self.assertRaisesRegex(ValueError, "0 dimensions.*searcher has 24"):
      self.searcher.search(np.zeros((3, 0), np.float32), k=1, beam_size=8)

  def test_rejects_query_arrays_it_cannot_read_in_place(self):
    cases = test_util.bad_arrays(self.queries) + (
        ("zero_dimensional", np.array(1.0, dtype=np.float32), ValueError),
        ("strided_single_query", np.zeros(48, np.float32)[::2], ValueError),
    )
    for name, array, error in cases:
      with self.subTest(name):
        with self.assertRaises(error):
          self.searcher.search(array, k=1, beam_size=8)

  # The recommended configuration searches over quantized codes, and Ginger
  # rejects these queries when it quantizes them.
  @parameterized.parameters(np.nan, np.inf, -np.inf, 1e30)
  def test_recommended_config_rejects_query_without_a_finite_norm(self, value):
    queries = self.queries[:20].copy()
    queries[7, 3] = value
    for name, bad_queries in (
        ("batch_20", queries),
        ("batch_10", queries[:10]),
        ("single", queries[7]),
    ):
      with self.subTest(name):
        with self.assertRaises(ValueError):
          self.searcher.search(bad_queries, k=1, beam_size=8)

  def test_concurrent_searches_from_python_threads(self):
    results = [None] * 8

    def search(i):
      # Even threads search batches; odd threads search single queries.
      if i % 2 == 0:
        results[i] = self.searcher.search(self.queries, k=10, beam_size=64)
      else:
        rows = [
            self.searcher.search(query, k=10, beam_size=64)
            for query in self.queries
        ]
        results[i] = (
            np.stack([ids for ids, _ in rows]),
            np.stack([distances for _, distances in rows]),
        )

    threads = [threading.Thread(target=search, args=(i,)) for i in range(8)]
    for thread in threads:
      thread.start()
    for thread in threads:
      thread.join()

    for ids, distances in results:
      np.testing.assert_array_equal(ids, self.ids)
      np.testing.assert_array_equal(distances, self.distances)

  def test_properties(self):
    self.assertEqual(self.searcher.size, 3000)
    self.assertEqual(self.searcher.dimensionality, 24)
    self.assertEqual(self.searcher.metric, ginger.SQUARED_L2)
    self.assertIn("distance_metric: SQUARED_L2", self.searcher.config)
    self.assertEqual(
        repr(self.searcher),
        "<ginger.Searcher size=3000 dimensionality=24 metric=SQUARED_L2>",
    )
    with self.assertRaises(AttributeError):
      self.searcher.size = 3


class SaveLoadTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("recommended", {"metric": ginger.SQUARED_L2}, 32),
      ("recommended_with_pca", {"metric": ginger.SQUARED_L2}, 600),
      ("recommended_dot_product", {"metric": ginger.DOT_PRODUCT}, 32),
      ("float_data", {"config": _FLOAT_CONFIG}, 32),
  )
  def test_round_trip(self, build_args, dim):
    data = test_util.random_data(3000, dim)
    queries = test_util.random_data(100, dim, seed=1)
    searcher = ginger.build(data, **build_args)
    ids, distances = searcher.search(queries, k=10, beam_size=64)
    path = os.path.join(self.create_tempdir().full_path, "searcher")

    searcher.save(path)
    del searcher, data
    gc.collect()
    loaded = ginger.load(path)

    self.assertEqual(loaded.size, 3000)
    self.assertEqual(loaded.dimensionality, dim)
    self.assertEqual(
        loaded.metric, build_args.get("metric", ginger.SQUARED_L2)
    )
    loaded_ids, loaded_distances = loaded.search(queries, k=10, beam_size=64)
    np.testing.assert_array_equal(loaded_ids, ids)
    np.testing.assert_array_equal(loaded_distances, distances)

  def test_path_types(self):
    searcher = ginger.build(
        test_util.random_data(500, 8), ginger.SQUARED_L2
    )
    directory = self.create_tempdir().full_path
    paths = (
        os.path.join(directory, "as_str"),
        pathlib.Path(directory) / "as_path",
        os.fsencode(os.path.join(directory, "as_bytes")),
    )
    for path in paths:
      with self.subTest(type(path).__name__):
        searcher.save(path)
        self.assertTrue(os.path.exists(path))
        self.assertEqual(ginger.load(path).size, 500)

  def test_save_replaces_an_existing_file(self):
    path = os.path.join(self.create_tempdir().full_path, "searcher")
    ginger.build(test_util.random_data(500, 8), ginger.SQUARED_L2).save(
        path
    )
    ginger.build(test_util.random_data(700, 8), ginger.SQUARED_L2).save(
        path
    )
    self.assertEqual(ginger.load(path).size, 700)

  def test_load_fails_without_crashing(self):
    directory = self.create_tempdir().full_path
    garbage = os.path.join(directory, "garbage")
    with open(garbage, "wb") as f:
      f.write(b"not a ginger index" * 100)
    empty = os.path.join(directory, "empty")
    with open(empty, "wb"):
      pass

    with self.assertRaisesRegex(ginger.GingerError, "NOT_FOUND"):
      ginger.load(os.path.join(directory, "missing"))
    with self.assertRaisesRegex(ginger.GingerError, "Not a Ginger index"):
      ginger.load(garbage)
    with self.assertRaisesRegex(ginger.GingerError, "Not a Ginger index"):
      ginger.load(empty)
    with self.assertRaises(ginger.GingerError):
      ginger.load(directory)

  def test_load_rejects_truncated_file(self):
    path = os.path.join(self.create_tempdir().full_path, "searcher")
    ginger.build(test_util.random_data(500, 8), ginger.SQUARED_L2).save(
        path
    )
    size = os.path.getsize(path)
    for keep in (size // 2, size - 1):
      with open(path, "rb") as f:
        prefix = f.read(keep)
      truncated = f"{path}.{keep}"
      with open(truncated, "wb") as f:
        f.write(prefix)
      with self.subTest(keep=keep):
        with self.assertRaises((ginger.GingerError, ValueError)):
          ginger.load(truncated)

  def test_save_fails_without_crashing(self):
    searcher = ginger.build(
        test_util.random_data(500, 8), ginger.SQUARED_L2
    )
    directory = self.create_tempdir().full_path
    with self.assertRaises(ginger.GingerError):
      searcher.save(os.path.join(directory, "missing", "searcher"))
    with self.assertRaises(ginger.GingerError):
      searcher.save(directory)

  def test_rejects_paths_that_are_not_file_names(self):
    searcher = ginger.build(
        test_util.random_data(500, 8), ginger.SQUARED_L2
    )
    with self.assertRaises(TypeError):
      searcher.save(3)
    with self.assertRaises(TypeError):
      ginger.load(None)
    with self.assertRaisesRegex(ValueError, "null byte"):
      searcher.save("a\0b")
    with self.assertRaisesRegex(ValueError, "null byte"):
      ginger.load(b"a\0b")


class InterruptTest(absltest.TestCase):

  _ENDLESS_CONFIG = """
    distance_metric: SQUARED_L2
    pipnn_config {
      num_passes: 10000000
      leader_selection { fanout_sequence: [ 10, 3 ] }
    }
  """

  def test_sigint_stops_the_build_with_keyboard_interrupt(self):
    test_util.set_sigint_handler(self, signal.default_int_handler)
    data = test_util.random_data(20000, 16)
    about_to_call = test_util.raise_sigint_during_next_call(self, delay=0.3)

    with self.assertRaises(KeyboardInterrupt):
      about_to_call.set()
      ginger.build(data, config=self._ENDLESS_CONFIG)

    # The next build is not affected.
    searcher = ginger.build(data, ginger.SQUARED_L2)
    ids, _ = searcher.search(data[:50], k=1, beam_size=32)
    np.testing.assert_array_equal(ids[:, 0], np.arange(50))

  def test_sigint_does_not_stop_a_build_from_another_thread(self):
    # Python delivers the signal to the main thread.
    test_util.set_sigint_handler(self, signal.default_int_handler)
    data = test_util.random_data(5000, 16)
    searcher = None
    worker_started = threading.Event()

    def build():
      nonlocal searcher
      worker_started.set()
      searcher = ginger.build(data, ginger.SQUARED_L2)

    thread = threading.Thread(target=build)
    thread.start()
    try:
      self.assertTrue(worker_started.wait(timeout=5.0))
      with self.assertRaises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)
    finally:
      thread.join(timeout=60.0)
    self.assertFalse(thread.is_alive())
    self.assertIsNotNone(searcher)
    self.assertEqual(searcher.size, 5000)


if __name__ == "__main__":
  absltest.main()
