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

#ifndef GINGER_PYTHON_GINGER_COMMON_H_
#define GINGER_PYTHON_GINGER_COMMON_H_

// Glue shared by the bindings in this directory: numpy array checks, status
// translation, text-format config parsing, the scope that every call into
// Ginger runs in, and the check that lets SIGINT stop a build.
//
// Rules the bindings follow:
// - Ginger is compiled without exceptions and runs its workers on its own
//   scheduler. No Python code and no C++ exception may run inside a call into
//   Ginger, so the bindings take no Python callbacks and only throw before or
//   after such a call, with the GIL held. The one exception is
//   `SignalChecker`, which runs Python's pending signal handlers on the
//   calling thread so that SIGINT can stop a build.
// - Input arrays are checked, never converted. A converted array would be a
//   temporary, and Ginger would be left pointing into it.

#include <atomic>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "ginger/searcher.pb.h"
#include "ginger/internal/scheduler_reference_stub.h"
#include "google/protobuf/io/tokenizer.h"
#include "google/protobuf/text_format.h"
#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"

namespace ginger::python {

// Raised in Python as `ginger.GingerError`, a `RuntimeError`. Registered
// in module.cc.
class GingerError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Throws the Python exception for a non-OK `status`: `ValueError` for
// `InvalidArgument`, `GingerError` for everything else. Must be called with
// the GIL held.
inline void ThrowIfError(const absl::Status& status) {
  if (status.ok()) return;
  if (absl::IsInvalidArgument(status)) {
    throw pybind11::value_error(std::string(status.message()));
  }
  throw GingerError(status.ToString());
}

// A non-owning view of a float32 numpy array that holds `rows` points of
// `cols` coordinates each, back to back. The array must outlive the view.
struct FloatMatrix {
  const float* data = nullptr;
  int64_t rows = 0;
  int64_t cols = 0;

  absl::Span<const float> row(int64_t i) const {
    return absl::MakeConstSpan(data + i * cols, cols);
  }
  absl::Span<const float> values() const {
    return absl::MakeConstSpan(data, rows * cols);
  }
};

// Throws unless Ginger can read `array` in place as float32 values stored
// back to back: `TypeError` unless the dtype is native float32, `ValueError`
// unless the array is C-contiguous and aligned. Read-only arrays are fine.
// Does not check the shape.
//
// Callers take a plain `pybind11::array` argument and call this, instead of
// taking a `pybind11::array_t<float>`, whose default `forcecast` flag silently
// converts other dtypes and layouts into a temporary array.
inline void CheckFloatArray(const pybind11::array& array,
                            absl::string_view name) {
  if (!pybind11::isinstance<pybind11::array_t<float>>(array)) {
    throw pybind11::type_error(absl::StrCat(
        name, " must have dtype float32, got ",
        pybind11::cast<std::string>(pybind11::str(array.dtype())), "."));
  }
  const int flags = array.flags();
  if (!(flags & pybind11::array::c_style)) {
    throw pybind11::value_error(absl::StrCat(
        name, " must be C-contiguous; see numpy.ascontiguousarray."));
  }
  if (!(flags & pybind11::detail::npy_api::NPY_ARRAY_ALIGNED_)) {
    throw pybind11::value_error(absl::StrCat(name, " must be aligned."));
  }
}

// Returns a view of `array` as a matrix with one point per row. Throws as
// `CheckFloatArray` does, and throws `ValueError` unless `array` has two
// dimensions and at least one column. A matrix with no rows is accepted.
inline FloatMatrix CheckFloatMatrix(const pybind11::array& array,
                                    absl::string_view name) {
  CheckFloatArray(array, name);
  if (array.ndim() != 2) {
    throw pybind11::value_error(
        absl::StrCat(name, " must have 2 dimensions, got ", array.ndim(), "."));
  }
  if (array.shape(1) == 0) {
    throw pybind11::value_error(
        absl::StrCat(name, " must have at least one column."));
  }
  return {.data = static_cast<const float*>(array.data()),
          .rows = array.shape(0),
          .cols = array.shape(1)};
}

// Throws `ValueError` unless `metric` is one of the metrics that `Metric`
// names. `Metric(0)` and other integers convert to `DistanceMetric`.
inline void CheckMetric(DistanceMetric metric) {
  if (metric != SQUARED_L2 && metric != DOT_PRODUCT) {
    throw pybind11::value_error("metric must be SQUARED_L2 or DOT_PRODUCT.");
  }
}

// Collects text-format parse errors, which would otherwise only be logged.
class ParseErrorCollector : public google::protobuf::io::ErrorCollector {
 public:
  void RecordError(int line, google::protobuf::io::ColumnNumber column,
                   absl::string_view message) override {
    // Lines and columns are zero-based. Escape non-ASCII and control bytes so
    // `PyErr_SetString` never truncates at NUL or fails UTF-8 decoding.
    absl::StrAppend(&errors_, errors_.empty() ? "" : "; ", line + 1, ":",
                    column + 1, ": ");
    for (const char c : message) {
      const auto uc = static_cast<unsigned char>(c);
      if (uc >= 0x20 && uc <= 0x7e) {
        errors_.push_back(c);
      } else {
        absl::StrAppend(&errors_, absl::CHexEscape(absl::string_view(&c, 1)));
      }
    }
  }

  const std::string& errors() const { return errors_; }

 private:
  std::string errors_;
};

// Parses `text` as a text-format `Proto`. Throws `ValueError` with the parse
// errors if it is not one; `name` is the name of the argument that `text` was
// passed as.
template <typename Proto>
Proto ParseTextProto(absl::string_view text, absl::string_view name) {
  Proto proto;
  ParseErrorCollector collector;
  google::protobuf::TextFormat::Parser parser;
  parser.RecordErrorsTo(&collector);
  if (!parser.ParseFromString(text, &proto)) {
    throw pybind11::value_error(absl::StrCat(name, " is not a text-format ",
                                             Proto::descriptor()->name(), ": ",
                                             collector.errors()));
  }
  return proto;
}

// The scope of one call into Ginger. Releases the GIL and then holds a
// scheduler reference, so that the whole call shares one pool of workers and
// code that needs a scheduler finds one. The reference is dropped before the
// GIL is taken again.
//
// While an instance is alive, the thread must not touch any Python object.
class NativeCallScope {
 public:
  NativeCallScope() = default;

  NativeCallScope(const NativeCallScope&) = delete;
  NativeCallScope& operator=(const NativeCallScope&) = delete;

 private:
  // Declaration order matters: the GIL is released before the scheduler starts
  // and taken again after it stops.
  pybind11::gil_scoped_release release_gil_;
  ginger::internal::ParallelSchedulerReference scheduler_;
};

// Lets SIGINT (and other raising Python signal handlers) stop a call into
// Ginger that polls a cancellation predicate.
//
// Ginger asks the predicate from all of its workers, between steps of a build.
// Python runs signal handlers only on its main thread and with the GIL held,
// so when the calling thread, which is one of the workers, is asked, it takes
// the GIL for a moment and runs the pending handlers. This is the one place
// where Python code runs inside a call into Ginger. If a handler raises, as
// the default SIGINT handler does, every worker is told to stop, and the
// exception stays pending on the calling thread until Ginger has returned. A
// call from another thread than the main thread is never stopped, because no
// handler runs there.
//
// The checks are spaced out because taking the GIL can wait for another Python
// thread to give it up, and some build steps ask once per point.
//
// Usage, on the thread that calls into Ginger:
//
//   SignalChecker signals;
//   absl::Status status = [&] {
//     NativeCallScope scope;
//     return Build(..., signals.cancellation_check());
//   }();
//   signals.ThrowIfInterrupted();
//   ThrowIfError(status);
class SignalChecker {
 public:
  SignalChecker() = default;

  SignalChecker(const SignalChecker&) = delete;
  SignalChecker& operator=(const SignalChecker&) = delete;

  // Returns the predicate to give to Ginger. It may be called from several
  // threads at once, with or without the GIL released on the calling thread,
  // and refers to this object, which must outlive the call into Ginger.
  std::function<bool()> cancellation_check() {
    return [this] { return IsCancelled(); };
  }

  // Throws the exception that a signal handler raised during the call, if one
  // did. Must be called after Ginger has returned, with the GIL held.
  void ThrowIfInterrupted() const {
    if (interrupted_.load(std::memory_order_relaxed)) {
      throw pybind11::error_already_set();
    }
  }

 private:
  // How often, at most, the pending signal handlers are run.
  static constexpr absl::Duration kCheckPeriod = absl::Milliseconds(100);

  static bool IsMainPythonThread() {
    const pybind11::module_ threading = pybind11::module_::import("threading");
    return threading.attr("current_thread")().is(
        threading.attr("main_thread")());
  }

  bool IsCancelled() {
    if (!on_main_thread_) return false;
    if (interrupted_.load(std::memory_order_relaxed)) return true;
    // `PyThread_get_thread_ident` does not need the GIL.
    if (PyThread_get_thread_ident() != calling_thread_) return false;
    // `absl::Now` can go backwards, hence the absolute value.
    const absl::Time now = absl::Now();
    if (absl::AbsDuration(now - last_check_) < kCheckPeriod) return false;
    last_check_ = now;
    pybind11::gil_scoped_acquire gil;
    if (PyErr_CheckSignals() != 0) {
      interrupted_.store(true, std::memory_order_relaxed);
      return true;
    }
    return false;
  }

  std::atomic<bool> interrupted_ = false;
  const bool on_main_thread_ = IsMainPythonThread();
  const unsigned long calling_thread_ = PyThread_get_thread_ident();  // NOLINT
  // Only used by the calling thread.
  absl::Time last_check_ = absl::InfinitePast();
};

// Each registers the bindings of one source file in the module `m`. Called
// from module.cc.
void RegisterKnnGraph(pybind11::module_& m);  // knn_graph.cc
void RegisterSearcher(pybind11::module_& m);  // searcher.cc

}  // namespace ginger::python

#endif  // GINGER_PYTHON_GINGER_COMMON_H_
