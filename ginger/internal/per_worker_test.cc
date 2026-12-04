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

#include "ginger/internal/per_worker.h"

#include <cstddef>
#include <cstdint>

#include "ginger/internal/gunit_support.h"
#include "absl/base/optimization.h"
#include "ginger/internal/scheduler_reference_stub.h"
#include "parlay/parallel.h"

namespace ginger::internal {
namespace {

class PerWorkerTest : public ::testing::Test {
 private:
  ginger::internal::ParallelSchedulerReference scheduler_{4};
};

TEST_F(PerWorkerTest, DefaultInitializedAndIndexedAccess) {
  PerWorker<int> counters;
  const size_t num_workers = parlay::num_workers();
  ASSERT_EQ(counters.NumWorkers(), num_workers);
  for (size_t w = 0; w < num_workers; ++w) {
    EXPECT_EQ(counters.Get(w), 0);
  }

  counters.Get() += 2;
  counters.Get() += 3;
  EXPECT_EQ(counters.Get(parlay::worker_id()), 5);

  for (size_t w = 0; w < num_workers; ++w) {
    counters.Get(w) = static_cast<int>(w + 10);
  }
  const PerWorker<int>& const_counters = counters;
  for (size_t w = 0; w < num_workers; ++w) {
    EXPECT_EQ(const_counters.Get(w), static_cast<int>(w + 10));
  }
}

TEST_F(PerWorkerTest, ParallelAccumulation) {
  PerWorker<int64_t> sums;
  constexpr int64_t kNumItems = 1000;
  parlay::parallel_for(
      0, kNumItems,
      [&](size_t i) { sums.Get() += static_cast<int64_t>(i + 1); },
      /*granularity=*/1);

  int64_t total = 0;
  for (size_t w = 0; w < sums.NumWorkers(); ++w) {
    total += sums.Get(w);
  }
  EXPECT_EQ(total, kNumItems * (kNumItems + 1) / 2);
}

TEST_F(PerWorkerTest, ElementsAreCachelineAligned) {
  PerWorker<int> values;
  for (size_t w = 0; w < values.NumWorkers(); ++w) {
    const auto addr = reinterpret_cast<uintptr_t>(&values.Get(w));
    EXPECT_EQ(addr % ABSL_CACHELINE_SIZE, 0);
    if (w > 0) {
      const auto prev = reinterpret_cast<uintptr_t>(&values.Get(w - 1));
      EXPECT_GE(addr - prev, ABSL_CACHELINE_SIZE);
    }
  }
}

}  // namespace
}  // namespace ginger::internal
