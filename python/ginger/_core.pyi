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

"""Type stubs for the native module of ginger."""

import os
from typing import ClassVar, Literal

import numpy as np
import numpy.typing as npt

_Path = str | bytes | os.PathLike[str] | os.PathLike[bytes]

class GingerError(RuntimeError): ...

class Metric:
  SQUARED_L2: ClassVar[Metric]
  DOT_PRODUCT: ClassVar[Metric]
  def __init__(self, value: int) -> None: ...
  @property
  def name(self) -> str: ...
  @property
  def value(self) -> int: ...
  def __int__(self) -> int: ...
  def __hash__(self) -> int: ...

class Searcher:
  def search(
      self, queries: npt.NDArray[np.float32], k: int, beam_size: int
  ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
  def save(self, path: _Path) -> None: ...
  @property
  def size(self) -> int: ...
  @property
  def dimensionality(self) -> int: ...
  @property
  def metric(self) -> Metric: ...
  @property
  def config(self) -> str: ...

def build(
    data: npt.NDArray[np.float32],
    metric: Metric | None = None,
    *,
    alpha: float | None = None,
    config: str | None = None,
) -> Searcher: ...
def load(path: _Path) -> Searcher: ...
def build_knn_graph(
    data: npt.NDArray[np.float32],
    metric: Metric,
    k: int,
    *,
    num_passes: int | None = None,
    config: str | None = None,
    overretrieve_factor: int = 2,
    rerank: Literal["float", "none"] = "float",
    seed: int | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]: ...
