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

#include "ginger/pipnn/pipnn_impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "ginger/internal/gunit_support.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "ginger/pipnn/config.pb.h"
#include "ginger/testing/parse_text_proto.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/layout/norm_storage.h"
#include "ginger/turboquant/types/distance_metric.h"
#include "ginger/types.h"
#include "ginger/internal/scheduler_test_stub.h"
#include "parlay/sequence.h"

namespace ginger::pipnn_internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::ginger::internal::ParallelSchedulerReferenceTest;
using ::testing::HasSubstr;

struct QuantizedData {
  TurboQuantCodec quantizer;
  TurboQuantDatasetSoA points;
};

QuantizedData MakeQuantizedData(size_t dim, size_t num_points) {
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(dim));
  std::vector<float> data(num_points * dim);
  for (float& v : data) {
    v = dist(rng);
  }
  std::vector<absl::Span<const float>> datapoints;
  datapoints.reserve(num_points);
  for (size_t i = 0; i < num_points; ++i) {
    datapoints.push_back(absl::MakeConstSpan(data.data() + i * dim, dim));
  }
  TurboQuantCodec tq(dim, 42, TurboQuantDistanceMetric::kDotProductDistance);
  auto points_or = TurboQuantDatasetSoA::Create(
      tq, datapoints,
      TurboQuantDatasetOptions{
          .pad_to_cache_line_size = false,
          .quantization_bits = 4,
          .normalized_datapoints = false,
          .scaling_storage_mode = ScalingStorageMode::kSeparateArray});
  ABSL_CHECK_OK(points_or);
  return {std::move(tq), *std::move(points_or)};
}

PipnnConfig MakeValidPartitionConfig() {
  return PARSE_TEXT_PROTO(R"pb(
    max_leaf_size: 32
    min_leaf_size: 8
    num_passes: 2
    seed: 123
    leader_selection {
      leader_sample_rate: 0.2
      max_num_leaders: 16
      top_level_leaders: 8
      fanout_sequence: [ 2, 1 ]
    }
  )pb");
}

class PipnnImplTest : public ParallelSchedulerReferenceTest {};

TEST_F(PipnnImplTest, ValidatesConfigParameters) {
  EXPECT_THAT(ValidatePipnnPartitioningConfig(MakeValidPartitionConfig()),
              IsOk());

  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.set_num_passes(0);
    EXPECT_THAT(
        ValidatePipnnPartitioningConfig(cfg),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("num_passes")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.set_max_leaf_size(3);
    EXPECT_THAT(ValidatePipnnPartitioningConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("max_leaf_size")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.set_min_leaf_size(0);
    EXPECT_THAT(ValidatePipnnPartitioningConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("min_leaf_size")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.set_max_leaf_size(20);
    cfg.set_min_leaf_size(11);
    EXPECT_THAT(ValidatePipnnPartitioningConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("min_leaf_size")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.mutable_leader_selection()->set_leader_sample_rate(0.0f);
    EXPECT_THAT(ValidatePipnnPartitioningConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("leader_sample_rate")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.mutable_leader_selection()->set_max_num_leaders(2);
    EXPECT_THAT(ValidatePipnnPartitioningConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("max_num_leaders")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.mutable_leader_selection()->set_top_level_leaders(0);
    EXPECT_THAT(ValidatePipnnPartitioningConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("top_level_leaders")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.mutable_leader_selection()->clear_fanout_sequence();
    EXPECT_THAT(ValidatePipnnPartitioningConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("fanout_sequence")));
  }
  {
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.mutable_leader_selection()->set_fanout_sequence(0, 0);
    EXPECT_THAT(
        ValidatePipnnPartitioningConfig(cfg),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("fanout")));
  }
}

TEST_F(PipnnImplTest, SingleLeafWhenDatasetFitsInMaxLeafSize) {
  const size_t num_points = 20;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.set_max_leaf_size(32);
  cfg.set_print_stats(true);

  std::vector<std::vector<GingerNodeId>> leaves;
  ASSERT_THAT(
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0,
                                [&](absl::Span<const GingerNodeId> leaf) {
                                  leaves.emplace_back(leaf.begin(), leaf.end());
                                },
                                {}),
      IsOk());

  ASSERT_EQ(leaves.size(), 1);
  EXPECT_EQ(leaves[0].size(), num_points);

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> collected_leaves,
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0, {}));
  ASSERT_EQ(collected_leaves.size(), 1);
  EXPECT_EQ(collected_leaves[0].size(), num_points);
}

TEST_F(PipnnImplTest, ClampsTopLevelLeadersToClusterSize) {
  // More top-level leaders than points, but too many points for a single leaf.
  const size_t num_points = 40;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.mutable_leader_selection()->set_top_level_leaders(64);

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> leaves,
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0, {}));
  std::vector<bool> covered(num_points, false);
  for (const auto& leaf : leaves) {
    EXPECT_LE(leaf.size(), static_cast<size_t>(cfg.max_leaf_size()));
    for (const GingerNodeId id : leaf) covered[id] = true;
  }
  EXPECT_THAT(covered, ::testing::Each(true));
}

TEST_F(PipnnImplTest, PartitionsIntoBoundedLeavesAndCoversAllPoints) {
  const size_t num_points = 120;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.set_max_leaf_size(24);
  cfg.set_min_leaf_size(6);
  cfg.set_print_stats(true);

  int max_leaves_per_point = 1;
  for (int f : cfg.leader_selection().fanout_sequence()) {
    max_leaves_per_point *= f;
  }

  absl::Mutex mu;
  std::vector<std::vector<GingerNodeId>> callback_leaves;
  std::vector<int> leaf_counts(num_points, 0);
  ASSERT_THAT(PartitionPointsIntoLeaves(
                  qd.points, qd.quantizer, cfg, /*pass=*/0,
                  [&](absl::Span<const GingerNodeId> leaf) {
                    EXPECT_GT(leaf.size(), 0);
                    EXPECT_LE(leaf.size(),
                              static_cast<size_t>(cfg.max_leaf_size()));
                    absl::MutexLock lock(mu);
                    callback_leaves.emplace_back(leaf.begin(), leaf.end());
                    for (GingerNodeId id : leaf) {
                      ++leaf_counts[id];
                    }
                  },
                  {}),
              IsOk());

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> collected_leaves,
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0, {}));

  EXPECT_GT(callback_leaves.size(), 1);
  EXPECT_EQ(collected_leaves.size(), callback_leaves.size());
  size_t num_points_at_max_leaves = 0;
  for (size_t u = 0; u < num_points; ++u) {
    EXPECT_GE(leaf_counts[u], 1);
    EXPECT_LE(leaf_counts[u], max_leaves_per_point);
    if (leaf_counts[u] == max_leaves_per_point) {
      ++num_points_at_max_leaves;
    }
  }
  EXPECT_GE(num_points_at_max_leaves, num_points / 2);
}

TEST_F(PipnnImplTest, LargeFanoutCoversAllPoints) {
  // Fanouts above 10 take the ManyToManyTurboQuantTopK fallback path.
  constexpr int kFanout = 12;
  const size_t num_points = 120;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.set_max_leaf_size(24);
  cfg.set_min_leaf_size(6);
  cfg.mutable_leader_selection()->set_top_level_leaders(kFanout);
  cfg.mutable_leader_selection()->clear_fanout_sequence();
  cfg.mutable_leader_selection()->add_fanout_sequence(kFanout);

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> leaves,
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0, {}));

  std::vector<int> leaf_counts(num_points, 0);
  for (const auto& leaf : leaves) {
    EXPECT_LE(leaf.size(), static_cast<size_t>(cfg.max_leaf_size()));
    for (GingerNodeId id : leaf) {
      ++leaf_counts[id];
    }
  }
  for (size_t u = 0; u < num_points; ++u) {
    EXPECT_GE(leaf_counts[u], 1);
    EXPECT_LE(leaf_counts[u], kFanout);
  }
}

TEST_F(PipnnImplTest, FewerLeadersThanFanoutCoversAllPoints) {
  const size_t num_points = 120;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.mutable_leader_selection()->set_top_level_leaders(2);
  cfg.mutable_leader_selection()->clear_fanout_sequence();
  cfg.mutable_leader_selection()->add_fanout_sequence(3);

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> leaves,
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0, {}));
  std::vector<bool> covered(num_points, false);
  for (const auto& leaf : leaves) {
    for (const GingerNodeId id : leaf) covered[id] = true;
  }
  EXPECT_THAT(covered, ::testing::Each(true));
}

TEST_F(PipnnImplTest, SplitsStuckClusterRandomly) {
  const size_t dim = 32;
  const size_t num_points = 20;
  std::vector<float> identical_data(num_points * dim, 0.1f);
  std::vector<absl::Span<const float>> datapoints(
      num_points, absl::MakeConstSpan(identical_data.data(), dim));
  TurboQuantCodec tq(dim, 42, TurboQuantDistanceMetric::kDotProductDistance);
  ASSERT_OK_AND_ASSIGN(
      auto points,
      TurboQuantDatasetSoA::Create(
          tq, datapoints,
          TurboQuantDatasetOptions{
              .pad_to_cache_line_size = false,
              .quantization_bits = 4,
              .normalized_datapoints = false,
              .scaling_storage_mode = ScalingStorageMode::kSeparateArray}));

  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.set_max_leaf_size(8);
  cfg.set_min_leaf_size(4);
  cfg.set_print_stats(true);
  cfg.mutable_leader_selection()->set_top_level_leaders(3);
  cfg.mutable_leader_selection()->set_max_num_leaders(3);
  cfg.mutable_leader_selection()->clear_fanout_sequence();
  cfg.mutable_leader_selection()->add_fanout_sequence(1);

  absl::Mutex mu;
  std::vector<int> leaf_counts(num_points, 0);
  ASSERT_THAT(PartitionPointsIntoLeaves(
                  points, tq, cfg, /*pass=*/0,
                  [&](absl::Span<const GingerNodeId> leaf) {
                    EXPECT_LE(leaf.size(),
                              static_cast<size_t>(cfg.max_leaf_size()));
                    EXPECT_TRUE(std::is_sorted(leaf.begin(), leaf.end()));
                    absl::MutexLock lock(mu);
                    for (GingerNodeId id : leaf) {
                      ++leaf_counts[id];
                    }
                  },
                  {}),
              IsOk());
  for (size_t u = 0; u < num_points; ++u) {
    EXPECT_EQ(leaf_counts[u], 1);
  }

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> collected_leaves,
      PartitionPointsIntoLeaves(points, tq, cfg, /*pass=*/0, {}));
  std::vector<int> collected_counts(num_points, 0);
  for (const auto& leaf : collected_leaves) {
    EXPECT_LE(leaf.size(), static_cast<size_t>(cfg.max_leaf_size()));
    for (GingerNodeId id : leaf) {
      ++collected_counts[id];
    }
  }
  for (size_t u = 0; u < num_points; ++u) {
    EXPECT_EQ(collected_counts[u], 1);
  }
}

TEST_F(PipnnImplTest, DeterministicWithinPassAndVariesAcrossPasses) {
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, /*num_points=*/120);
  PipnnConfig cfg = MakeValidPartitionConfig();

  auto collect_leaves = [&](int pass) {
    auto collected =
        PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, pass, {});
    ABSL_CHECK_OK(collected);
    std::vector<std::vector<GingerNodeId>> leaves;
    leaves.reserve(collected->size());
    for (const parlay::sequence<GingerNodeId>& leaf : *collected) {
      leaves.emplace_back(leaf.begin(), leaf.end());
    }
    std::sort(leaves.begin(), leaves.end());
    return leaves;
  };

  auto pass0_a = collect_leaves(0);
  auto pass0_b = collect_leaves(0);
  auto pass1 = collect_leaves(1);

  EXPECT_EQ(pass0_a, pass0_b);
  EXPECT_NE(pass0_a, pass1);
}

TEST_F(PipnnImplTest, RespectsCancellation) {
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, /*num_points=*/120);
  PipnnConfig cfg = MakeValidPartitionConfig();
  auto noop_leaf = [](absl::Span<const GingerNodeId>) {};

  EXPECT_THAT(PartitionPointsIntoLeaves(
                  qd.points, qd.quantizer, cfg, /*pass=*/0, noop_leaf,
                  {.is_cancelled = []() { return true; }}),
              StatusIs(absl::StatusCode::kCancelled));
  EXPECT_THAT(
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0,
                                /*is_cancelled=*/[]() { return true; }),
      StatusIs(absl::StatusCode::kCancelled));
}

TEST(ChunkBudgetTest, FractionOfTotalOrUnlimited) {
  EXPECT_EQ(ChunkBudget(1000, 0.25f), 250);
  EXPECT_EQ(ChunkBudget(1000, 1.0f), std::numeric_limits<size_t>::max());
  EXPECT_EQ(ChunkBudget(1000, 1.5f), std::numeric_limits<size_t>::max());
}

TEST_F(PipnnImplTest, ChunksRespectBudgetAndMatchPhasedLeaves) {
  const size_t num_points = 2000;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.mutable_leader_selection()->set_fanout_sequence(1, 2);
  const size_t max_leaf_points = num_points * 2 * 2;

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> collected,
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0, {}));
  std::vector<std::vector<GingerNodeId>> phased_leaves;
  for (const parlay::sequence<GingerNodeId>& leaf : collected) {
    phased_leaves.emplace_back(leaf.begin(), leaf.end());
  }
  std::sort(phased_leaves.begin(), phased_leaves.end());

  for (float fraction : {0.05f, 0.1f, 0.2f, 0.3f, 0.5f, 1.0f}) {
    SCOPED_TRACE(fraction);
    const size_t budget = ChunkBudget(max_leaf_points, fraction);
    std::atomic<int> in_flight = 0;
    std::atomic<size_t> chunk_points = 0;
    int num_chunks = 0;
    absl::Mutex mu;
    std::vector<std::vector<GingerNodeId>> leaves;
    ASSERT_THAT(
        PartitionPointsIntoLeaves(
            qd.points, qd.quantizer, cfg, /*pass=*/0,
            [&](absl::Span<const GingerNodeId> leaf) {
              in_flight.fetch_add(1, std::memory_order_relaxed);
              chunk_points.fetch_add(leaf.size(), std::memory_order_relaxed);
              {
                absl::MutexLock lock(mu);
                leaves.emplace_back(leaf.begin(), leaf.end());
              }
              in_flight.fetch_sub(1, std::memory_order_relaxed);
            },
            {.chunk_fraction = fraction,
             .on_chunk_done =
                 [&]() {
                   EXPECT_EQ(in_flight.load(std::memory_order_relaxed), 0);
                   EXPECT_LE(chunk_points.load(std::memory_order_relaxed),
                             std::max<size_t>(budget, cfg.max_leaf_size()));
                   chunk_points.store(0, std::memory_order_relaxed);
                   ++num_chunks;
                 }}),
        IsOk());

    if (fraction < 1.0f) {
      EXPECT_GT(num_chunks, 1);
    } else {
      EXPECT_EQ(num_chunks, 1);
    }
    std::sort(leaves.begin(), leaves.end());
    EXPECT_EQ(leaves, phased_leaves);
  }
}

// A NaN scaling factor makes every approximate distance involving a point NaN.
// NaN points have no leader at a distance below FLT_MAX and must be dropped,
// while the other points must keep their finite-distance leaders.
TEST_F(PipnnImplTest, DropsLeaderSlotsWithoutFiniteDistance) {
  const size_t num_points = 120;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  std::vector<bool> expected_covered(num_points);
  for (size_t i = 0; i < num_points; ++i) {
    expected_covered[i] = i % 2 != 0;
    if (!expected_covered[i]) {
      qd.points.TestingOnlySetNorm(i, std::numeric_limits<float>::quiet_NaN());
    }
  }

  // Fanouts 1, 3, 10, and 12 exercise AssignToLeadersTopK1, *TopK3, *TopK10,
  // and the ManyToManyTurboQuantTopK path, respectively. With about half of the
  // 16 top-level leaders at NaN distance, fanouts 10 and 12 also leave trailing
  // slots of the other points unpopulated.
  for (const int fanout : {1, 3, 10, 12}) {
    SCOPED_TRACE(testing::Message() << "fanout=" << fanout);
    PipnnConfig cfg = MakeValidPartitionConfig();
    cfg.set_max_leaf_size(24);
    cfg.set_min_leaf_size(6);
    cfg.mutable_leader_selection()->set_top_level_leaders(16);
    cfg.mutable_leader_selection()->clear_fanout_sequence();
    cfg.mutable_leader_selection()->add_fanout_sequence(fanout);

    for (const bool replace : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "random_leader_replacement=" << replace);
      cfg.mutable_leader_selection()->set_random_leader_replacement(replace);
      ASSERT_OK_AND_ASSIGN(
          parlay::sequence<parlay::sequence<GingerNodeId>> leaves,
          PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0,
                                    {}));

      std::vector<bool> covered(num_points, false);
      for (const parlay::sequence<GingerNodeId>& leaf : leaves) {
        EXPECT_LE(leaf.size(), static_cast<size_t>(cfg.max_leaf_size()));
        std::vector<GingerNodeId> ids(leaf.begin(), leaf.end());
        std::sort(ids.begin(), ids.end());
        EXPECT_EQ(std::adjacent_find(ids.begin(), ids.end()), ids.end())
            << "A leaf contains the same point more than once.";
        for (const GingerNodeId id : ids) covered[id] = true;
      }
      EXPECT_EQ(covered, expected_covered);
    }
  }
}

TEST_F(PipnnImplTest, UniquePointChunksRespectCapAndSlots) {
  const size_t num_points = 600;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_points);
  for (size_t i = 0; i < num_points; i += 97) {
    qd.points.TestingOnlySetNorm(i, std::numeric_limits<float>::quiet_NaN());
  }
  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.set_max_leaf_size(48);
  cfg.set_min_leaf_size(1);
  cfg.mutable_leader_selection()->set_top_level_leaders(16);
  cfg.mutable_leader_selection()->set_fanout_sequence(0, 3);
  cfg.mutable_leader_selection()->set_fanout_sequence(1, 2);

  ASSERT_OK_AND_ASSIGN(
      parlay::sequence<parlay::sequence<GingerNodeId>> expected_seq,
      PartitionPointsIntoLeaves(qd.points, qd.quantizer, cfg, /*pass=*/0, {}));
  std::vector<std::vector<GingerNodeId>> expected;
  for (const auto& leaf : expected_seq) {
    if (!leaf.empty()) expected.emplace_back(leaf.begin(), leaf.end());
  }
  std::sort(expected.begin(), expected.end());

  const auto never_cancel = []() { return false; };
  for (size_t max_chunk : {size_t{24}, size_t{60}, size_t{200}, num_points}) {
    SCOPED_TRACE(max_chunk);
    const size_t cap = std::max<size_t>(max_chunk, cfg.max_leaf_size());
    absl::Span<const GingerNodeId> cur_nodes;
    absl::Span<const uint32_t> cur_slots;
    int num_chunks = 0;
    absl::Mutex mu;
    std::vector<std::vector<GingerNodeId>> actual;
    ASSERT_THAT(PartitionPointsIntoChunks(
                    qd.points, qd.quantizer, cfg, /*pass=*/0, max_chunk,
                    [&](absl::Span<const GingerNodeId> nodes,
                        absl::Span<const uint32_t> slots) {
                      EXPECT_LE(nodes.size(), cap);
                      cur_nodes = nodes;
                      cur_slots = slots;
                    },
                    [&](absl::Span<const GingerNodeId> leaf) {
                      EXPECT_LE(leaf.size(),
                                static_cast<size_t>(cfg.max_leaf_size()));
                      EXPECT_TRUE(std::is_sorted(leaf.begin(), leaf.end()));
                      for (GingerNodeId u : leaf) {
                        ASSERT_LT(cur_slots[u], cur_nodes.size());
                        EXPECT_EQ(cur_nodes[cur_slots[u]], u);
                      }
                      absl::MutexLock lock(mu);
                      if (!leaf.empty()) {
                        actual.emplace_back(leaf.begin(), leaf.end());
                      }
                    },
                    [&]() {
                      ++num_chunks;
                      return absl::OkStatus();
                    },
                    never_cancel),
                IsOk());
    EXPECT_TRUE(max_chunk == num_points ? num_chunks == 1 : num_chunks > 1);
    std::sort(actual.begin(), actual.end());
    EXPECT_EQ(actual, expected);
  }

  // Per-chunk small-cluster merging stays within the cap, and errors propagate.
  cfg.set_min_leaf_size(20);
  EXPECT_THAT(
      PartitionPointsIntoChunks(
          qd.points, qd.quantizer, cfg, /*pass=*/0, /*max_chunk_points=*/100,
          [&](absl::Span<const GingerNodeId> nodes,
              absl::Span<const uint32_t>) { EXPECT_LE(nodes.size(), 100); },
          [&](absl::Span<const GingerNodeId> leaf) {
            EXPECT_LE(leaf.size(), static_cast<size_t>(cfg.max_leaf_size()));
          },
          []() { return absl::InternalError("stop"); }, never_cancel),
      StatusIs(absl::StatusCode::kInternal));
}

TEST_F(PipnnImplTest, PacksOverlappingClustersTogether) {
  // Two separated 80-point hemispheres with fanout 3 pack into 2 chunks of 80
  // at both depth 0 and depth 1 (point 0 is NaN so depth-1 IDs are shifted).
  constexpr size_t kDim = 32, kHalf = 80;
  std::vector<float> flat((2 * kHalf + 1) * kDim, 0.0f);
  std::vector<absl::Span<const float>> spans(2 * kHalf + 1);
  for (size_t i = 0; i < spans.size(); ++i) {
    for (size_t d = 0; i > 0 && d < kDim; ++d) {
      flat[i * kDim + d] = (i <= kHalf ? 1.0f : -1.0f) + 0.001f * ((i + d) % 7);
    }
    spans[i] = absl::MakeConstSpan(flat).subspan(i * kDim, kDim);
  }
  TurboQuantCodec codec(kDim, 42, TurboQuantDistanceMetric::kSquaredL2Distance);
  ASSERT_OK_AND_ASSIGN(
      TurboQuantDatasetSoA two_balls,
      TurboQuantDatasetSoA::Create(
          codec, spans,
          {.quantization_bits = 4, .normalized_datapoints = false}));
  two_balls.TestingOnlySetNorm(0, std::numeric_limits<float>::quiet_NaN());

  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.set_max_leaf_size(40);
  cfg.set_min_leaf_size(10);
  for (bool split_at_depth_1 : {false, true}) {
    SCOPED_TRACE(split_at_depth_1);
    auto* ls = cfg.mutable_leader_selection();
    ls->set_top_level_leaders(split_at_depth_1 ? 1 : 12);
    ls->set_leader_sample_rate(0.075f);
    ls->clear_fanout_sequence();
    if (split_at_depth_1) ls->add_fanout_sequence(1);
    ls->add_fanout_sequence(3);
    int chunks = 0;
    ASSERT_THAT(
        PartitionPointsIntoChunks(
            two_balls, codec, cfg, /*pass=*/0, kHalf,
            [](absl::Span<const GingerNodeId>, absl::Span<const uint32_t>) {},
            [](absl::Span<const GingerNodeId>) {},
            [&]() {
              ++chunks;
              return absl::OkStatus();
            },
            []() { return false; }),
        IsOk());
    EXPECT_EQ(chunks, 2);
  }
}

TEST_F(PipnnImplTest, PartitionsNonContiguousInitialPointsSubsetOnly) {
  const size_t num_total = 160;
  QuantizedData qd = MakeQuantizedData(/*dim=*/32, num_total);

  // Build a non-contiguous subset (simulating panel-padded valid token slots),
  // leaving gaps of excluded indices throughout `[0, num_total)`.
  std::vector<GingerNodeId> valid_points;
  std::vector<bool> is_included(num_total, false);
  for (size_t block = 0; block < num_total; block += 16) {
    const size_t valid_len = 5 + (block / 16) % 9;
    for (size_t t = 0; t < valid_len && block + t < num_total; ++t) {
      const GingerNodeId id = static_cast<GingerNodeId>(block + t);
      valid_points.push_back(id);
      is_included[id] = true;
    }
  }
  ASSERT_GT(valid_points.size(), 60);
  ASSERT_LT(valid_points.size(), num_total);

  PipnnConfig cfg = MakeValidPartitionConfig();
  cfg.set_max_leaf_size(24);
  cfg.set_min_leaf_size(6);

  auto run_subset = [&](absl::Span<const GingerNodeId> subset, float fraction,
                        std::vector<std::vector<GingerNodeId>>& out) {
    absl::Mutex mu;
    return PartitionPointsIntoLeaves(
        qd.points, qd.quantizer, cfg, /*pass=*/0,
        [&](absl::Span<const GingerNodeId> leaf) {
          EXPECT_LE(leaf.size(), static_cast<size_t>(cfg.max_leaf_size()));
          EXPECT_TRUE(std::is_sorted(leaf.begin(), leaf.end()));
          absl::MutexLock lock(mu);
          out.emplace_back(leaf.begin(), leaf.end());
        },
        {.chunk_fraction = fraction, .point_ids = subset});
  };

  std::vector<std::vector<GingerNodeId>> sorted_leaves;
  ASSERT_THAT(run_subset(valid_points, /*fraction=*/1.0f, sorted_leaves),
              IsOk());
  std::vector<int> counts(num_total, 0);
  for (const std::vector<GingerNodeId>& leaf : sorted_leaves) {
    for (const GingerNodeId id : leaf) {
      ASSERT_GE(id, 0);
      ASSERT_LT(static_cast<size_t>(id), num_total);
      EXPECT_TRUE(is_included[id]) << "Excluded index " << id << " in leaf";
      ++counts[id];
    }
  }
  for (size_t u = 0; u < num_total; ++u) {
    if (is_included[u]) {
      EXPECT_GE(counts[u], 1) << "Missing included index " << u;
    } else {
      EXPECT_EQ(counts[u], 0) << "Unexpected excluded index " << u;
    }
  }

  // Unsorted input and chunked execution produce the same leaves.
  std::vector<GingerNodeId> reversed_valid(valid_points.rbegin(),
                                           valid_points.rend());
  std::vector<std::vector<GingerNodeId>> reversed_leaves;
  ASSERT_THAT(run_subset(reversed_valid, /*fraction=*/0.5f, reversed_leaves),
              IsOk());
  std::sort(sorted_leaves.begin(), sorted_leaves.end());
  std::sort(reversed_leaves.begin(), reversed_leaves.end());
  EXPECT_EQ(reversed_leaves, sorted_leaves);

  // Out-of-range and duplicate point_ids are rejected.
  const GingerNodeId kNegId[1] = {-1};
  const GingerNodeId kOobId[1] = {static_cast<GingerNodeId>(num_total)};
  const GingerNodeId kDupIds[3] = {10, 4, 10};
  std::vector<std::vector<GingerNodeId>> unused;
  EXPECT_THAT(run_subset(kNegId, /*fraction=*/1.0f, unused),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(run_subset(kOobId, /*fraction=*/1.0f, unused),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(run_subset(kDupIds, /*fraction=*/1.0f, unused),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace ginger::pipnn_internal
