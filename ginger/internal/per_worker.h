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

#ifndef GINGER_INTERNAL_PER_WORKER_H_
#define GINGER_INTERNAL_PER_WORKER_H_

#include <cstddef>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/log/absl_check.h"
#include "parlay/parallel.h"

namespace ginger::internal {

// Stores one cache-line-aligned instance of `T` per Parlay worker to avoid
// false sharing during parallel loops. Elements are default-constructed when
// the `PerWorker` instance is created.
template <typename T>
class PerWorker {
 public:
  PerWorker() : elements_(parlay::num_workers()) {}

  // Returns the current worker's element (worker 0 outside a parallel region).
  // Thread-safe as long as no other thread accesses the same worker's element
  // concurrently via `Get(worker_id)`.
  T& Get() { return Get(parlay::worker_id()); }
  const T& Get() const { return Get(parlay::worker_id()); }

  // Returns the element for `worker_id`. Callers are responsible for
  // synchronization if accessed concurrently.
  T& Get(size_t worker_id) {
    ABSL_DCHECK_LT(worker_id, elements_.size());
    return elements_[worker_id].value;
  }
  const T& Get(size_t worker_id) const {
    ABSL_DCHECK_LT(worker_id, elements_.size());
    return elements_[worker_id].value;
  }

  size_t NumWorkers() const { return elements_.size(); }

 private:
  struct Slot {
    ABSL_CACHELINE_ALIGNED T value;
  };

  std::vector<Slot> elements_;
};

}  // namespace ginger::internal

#endif  // GINGER_INTERNAL_PER_WORKER_H_
