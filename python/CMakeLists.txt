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

cmake_minimum_required(VERSION 3.24)

# Builds the native module of the ginger Python package. This is the CMake
# project that pyproject.toml, one directory up, points its build backend at.
# Ginger itself is built from the root CMakeLists.txt, as a static library that
# is linked into the module.
project(
  ginger
  LANGUAGES CXX
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Everything ends up in one shared module, so all of it is compiled as
# position-independent code. Symbols are hidden so that the copies of Abseil,
# Protobuf and oneTBB inside the module cannot clash with the copies that other
# extension modules in the same process bring along.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Link the dependencies statically, oneTBB included, so that the module does
# not need shared libraries that nothing would install next to it.
set(BUILD_SHARED_LIBS OFF)

# A package is built on one machine and used on others, so do not compile for
# the build machine's CPU unless asked to. Ginger's SIMD kernels choose their
# instruction set at run time.
if(NOT DEFINED GINGER_ENABLE_MARCH_NATIVE)
  set(GINGER_ENABLE_MARCH_NATIVE OFF)
endif()
set(GINGER_BUILD_TESTING OFF)
set(GINGER_BUILD_EXAMPLES OFF)
set(GINGER_BUILD_BENCHMARKS OFF)

# EXCLUDE_FROM_ALL: only what the module links against is built, and nothing
# from Ginger or its dependencies is installed into the package.
add_subdirectory(
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
  "${CMAKE_CURRENT_BINARY_DIR}/ginger"
  EXCLUDE_FROM_ALL
)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core MODULE
  ginger/knn_graph.cc
  ginger/module.cc
  ginger/searcher.cc
  ginger/common.h
)
target_compile_features(_core PRIVATE cxx_std_20)
# Ginger is compiled with -funsigned-char, and the module shares its headers.
# The module is not compiled with -fno-exceptions: pybind11 needs exceptions.
target_compile_options(_core PRIVATE -funsigned-char)
if(GINGER_ENABLE_MARCH_NATIVE)
  # Ginger's own sources are then compiled for this CPU. Compile the module
  # the same way, so that code inlined from the shared headers agrees.
  target_compile_options(_core PRIVATE -march=native)
endif()
target_link_libraries(_core PRIVATE ginger::ginger)
if(UNIX AND NOT APPLE)
  # Keep the symbols of the static libraries out of the module's dynamic
  # symbol table, including those that the libraries mark as exported.
  target_link_options(_core PRIVATE "LINKER:--exclude-libs,ALL")
endif()

install(TARGETS _core LIBRARY DESTINATION ginger)
