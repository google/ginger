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

"""Helpers shared by the tests of ginger."""

from collections.abc import Callable
import signal
import threading
import types
import unittest

import numpy as np

import ginger


def random_data(n: int, dim: int, seed: int = 0) -> np.ndarray:
  """Returns `n` standard Gaussian points as a C-contiguous float32 array."""
  return np.random.default_rng(seed).standard_normal((n, dim), dtype=np.float32)


def exact_distances(
    queries: np.ndarray, data: np.ndarray, metric: ginger.Metric
) -> np.ndarray:
  """Returns all query-to-point distances in Ginger's units, as float64."""
  queries_f64 = queries.astype(np.float64)
  data_f64 = data.astype(np.float64)
  if metric == ginger.SQUARED_L2:
    return (
        (queries_f64 * queries_f64).sum(1)[:, None]
        + (data_f64 * data_f64).sum(1)[None, :]
        - 2.0 * (queries_f64 @ data_f64.T)
    )
  return -(queries_f64 @ data_f64.T)


def at_byte_offset(array: np.ndarray, offset: int) -> np.ndarray:
  """Returns a copy of `array` stored `offset` bytes past a 64-byte boundary."""
  raw = np.zeros(array.nbytes + 64 + offset, dtype=np.uint8)
  start = (-raw.ctypes.data) % 64 + offset
  copy = (
      raw[start : start + array.nbytes].view(array.dtype).reshape(array.shape)
  )
  copy[:] = array
  return copy


def bad_arrays(
    base: np.ndarray,
) -> tuple[tuple[str, object, type[Exception]], ...]:
  """Returns (name, array, expected exception) for arrays Ginger cannot read.

  Args:
    base: A C-contiguous float32 array with two dimensions and an even number of
      rows.
  """
  return (
      ("float64", base.astype(np.float64), TypeError),
      ("int32", base.astype(np.int32), TypeError),
      ("big_endian", base.astype(">f4"), TypeError),
      ("python_list", base.tolist(), TypeError),
      ("memoryview", memoryview(base), TypeError),
      ("three_dimensional", base.reshape(-1, 2, base.shape[1]), ValueError),
      ("fortran_order", np.asfortranarray(base), ValueError),
      ("strided_columns", np.repeat(base, 2, axis=1)[:, ::2], ValueError),
      ("strided_rows", base[::2], ValueError),
      ("unaligned", at_byte_offset(base, 1), ValueError),
  )


def set_sigint_handler(
    test: unittest.TestCase,
    handler: (
        Callable[[int, types.FrameType | None], object]
        | int
        | signal.Handlers
        | None
    ),
) -> None:
  """Installs `handler` for SIGINT until the end of `test`."""
  previous = signal.getsignal(signal.SIGINT)
  test.addCleanup(signal.signal, signal.SIGINT, previous)
  signal.signal(signal.SIGINT, handler)


def raise_sigint_during_next_call(
    test: unittest.TestCase, delay: float
) -> threading.Event:
  """Returns an event; SIGINT is raised `delay` seconds after it is set."""
  about_to_call = threading.Event()
  stop = threading.Event()

  def interrupt():
    about_to_call.wait()
    if stop.wait(delay):
      return
    # Runs Python's C-level handler in this thread, before returning. The
    # Python-level handler then runs in the main thread, as on SIGINT.
    signal.raise_signal(signal.SIGINT)

  thread = threading.Thread(target=interrupt)
  thread.start()

  def cleanup():
    stop.set()
    about_to_call.set()
    thread.join()

  test.addCleanup(cleanup)
  return about_to_call
