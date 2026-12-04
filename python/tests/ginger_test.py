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

"""Tests for the ginger package itself: imports, names, shared types."""

import ast
import os

from absl.testing import absltest

import ginger


class GingerAnnTest(absltest.TestCase):

  def test_public_names_are_importable(self):
    for name in ginger.__all__:
      self.assertTrue(hasattr(ginger, name), name)

  def test_ginger_error_is_a_runtime_error(self):
    self.assertTrue(issubclass(ginger.GingerError, RuntimeError))
    self.assertFalse(issubclass(ginger.GingerError, ValueError))

  def test_metrics(self):
    self.assertIs(ginger.SQUARED_L2, ginger.Metric.SQUARED_L2)
    self.assertIs(ginger.DOT_PRODUCT, ginger.Metric.DOT_PRODUCT)
    self.assertNotEqual(ginger.SQUARED_L2, ginger.DOT_PRODUCT)
    self.assertEqual(ginger.SQUARED_L2.name, "SQUARED_L2")
    self.assertEqual(ginger.DOT_PRODUCT.name, "DOT_PRODUCT")

  def test_array_arguments_do_not_need_the_caller_to_depend_on_numpy(self):
    # pybind11 imports numpy the first time it handles an array argument.
    # This test target does not depend on numpy itself, so the import only
    # works if the package brings numpy in.
    with self.assertRaises(TypeError):
      ginger.build([[1.0, 2.0]], ginger.SQUARED_L2)

  def test_stubs_declare_the_public_names(self):
    # The stubs are written by hand. They are read from the package directory,
    # so this also checks that they are installed with the package.
    package_dir = os.path.dirname(ginger.__file__)
    self.assertTrue(os.path.exists(os.path.join(package_dir, "py.typed")))
    with open(os.path.join(package_dir, "_core.pyi"), encoding="utf-8") as f:
      stubs = ast.parse(f.read())

    declared = {
        node.name: node
        for node in stubs.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
        and not node.name.startswith("_")
    }
    # Everything in __all__ except the two metrics, which are class attributes.
    self.assertCountEqual(
        declared, set(ginger.__all__) - {"SQUARED_L2", "DOT_PRODUCT"}
    )
    searcher_members = {
        node.name
        for node in declared["Searcher"].body
        if isinstance(node, ast.FunctionDef)
    }
    self.assertCountEqual(
        searcher_members,
        [
            name
            for name in vars(ginger.Searcher)
            if not name.startswith("_")
        ],
    )


if __name__ == "__main__":
  absltest.main()
