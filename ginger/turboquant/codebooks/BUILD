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

load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(
    default_visibility = ["//visibility:public"],  # copybara:preserve
)

cc_library(
    name = "codebooks",
    hdrs = [
        "codebooks.h",
        "codebooks_10bit.h",
        "codebooks_12bit.h",
        "codebooks_8bit.h",
        "piecewise_cubic.h",
        "uniform_grid.h",
    ],
)

cc_library(
    name = "centroid_tables",
    hdrs = ["centroid_tables.h"],
    deps = [
        ":codebooks",
        "@abseil-cpp//absl/log:absl_log",
    ],
)

cc_test(
    name = "piecewise_cubic_test",
    srcs = ["piecewise_cubic_test.cc"],
    deps = [
        ":codebooks",
        "//ginger/internal:gunit_support",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest_main",
    ],
)

cc_test(
    name = "uniform_grid_test",
    srcs = ["uniform_grid_test.cc"],
    deps = [
        ":codebooks",
        "//ginger/internal:gunit_support",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest_main",
    ],
)
