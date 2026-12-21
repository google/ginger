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
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/functional/function_ref.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "ginger/internal/parallel_for_with_status.h"
#include "ginger/pipnn/config.pb.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/many_to_many/index_subset.h"
#include "ginger/turboquant/many_to_many/many_to_many_topk.h"
#include "ginger/turboquant/many_to_many/pretranspose.h"
#include "ginger/turboquant/pipnn/assign_leaders.h"
#include "ginger/types.h"
#include "parlay/parallel.h"
#include "parlay/primitives.h"
#include "parlay/sequence.h"

namespace ginger::pipnn_internal {
namespace {
absl::Status CheckCancelled(const std::function<bool()>& is_cancelled) {
  if (is_cancelled != nullptr && is_cancelled()) {
    return absl::CancelledError();
  }
  return absl::OkStatus();
}

constexpr int kMaxDepth = 8;
constexpr int kConcerningDepth = 6;
constexpr double kShrinkage = 0.8;

// Thread-safe statistics collector for PiPNN leaf clusters across worker
// threads, tracking leaf counts, size distributions, and depth.
struct LeafStats {
  std::atomic<int64_t> num_leaves{0};
  std::atomic<int64_t> total_leaf_points{0};
  std::atomic<int64_t> min_leaf_size{std::numeric_limits<int64_t>::max()};
  std::atomic<int64_t> max_leaf_size{0};
  std::atomic<int> max_leaf_depth{0};
  std::atomic<int64_t> total_leaf_depth{0};

  void RecordLeaf(size_t leaf_size, int depth) {
    num_leaves.fetch_add(1, std::memory_order_relaxed);
    total_leaf_points.fetch_add(leaf_size, std::memory_order_relaxed);
    const int64_t sz = static_cast<int64_t>(leaf_size);
    int64_t cur_min = min_leaf_size.load(std::memory_order_relaxed);
    while (sz < cur_min && !min_leaf_size.compare_exchange_weak(
                               cur_min, sz, std::memory_order_relaxed)) {
    }
    int64_t cur_max = max_leaf_size.load(std::memory_order_relaxed);
    while (sz > cur_max && !max_leaf_size.compare_exchange_weak(
                               cur_max, sz, std::memory_order_relaxed)) {
    }
    if (depth > 0) {
      RecordLeafDepth(depth);
    }
  }

  void RecordLeafDepth(int depth) {
    total_leaf_depth.fetch_add(depth, std::memory_order_relaxed);
    int cur_max = max_leaf_depth.load(std::memory_order_relaxed);
    while (depth > cur_max && !max_leaf_depth.compare_exchange_weak(
                                  cur_max, depth, std::memory_order_relaxed)) {
    }
  }

  void LogStats(int pass) const {
    const int64_t leaves = num_leaves.load(std::memory_order_relaxed);
    const int64_t total_pts = total_leaf_points.load(std::memory_order_relaxed);
    const int64_t min_sz =
        (leaves == 0) ? 0 : min_leaf_size.load(std::memory_order_relaxed);
    const int64_t max_sz = max_leaf_size.load(std::memory_order_relaxed);
    const double avg_sz =
        leaves == 0 ? 0.0 : static_cast<double>(total_pts) / leaves;
    const int max_depth = max_leaf_depth.load(std::memory_order_relaxed);
    const double avg_depth =
        leaves == 0 ? 0.0
                    : static_cast<double>(
                          total_leaf_depth.load(std::memory_order_relaxed)) /
                          leaves;

    ABSL_LOG(INFO) << "PiPNN pass " << pass + 1 << " leaf statistics: "
                   << "num_leaves = " << leaves
                   << ", min_leaf_size = " << min_sz
                   << ", avg_leaf_size = " << avg_sz
                   << ", max_leaf_size = " << max_sz
                   << ", total_leaf_points = " << total_pts
                   << ", leaf_depth (avg/max) = " << avg_depth << "/"
                   << max_depth;
  }
};

struct LeaderAssignment {
  // `assignment[j * fanout + k]` is the k-th nearest leader of point j. Leaders
  // at +Inf or NaN distance are skipped, and slots left without a leader hold
  // `num_leaders`, which GroupByLeaders drops.
  parlay::sequence<int16_t> assignment;
  int num_leaders = 0;
  // The configured fanout, capped at `num_leaders`.
  int fanout = 0;
};

// Merges undersized clusters (< `min_leaf_size`) into larger clusters without
// exceeding `max_leaf_size`.
//
// Invariant: Assumes that the node IDs within each input cluster are sorted in
// ascending order, and preserves this sorted node ID order in merged clusters.
//
// Behavior:
// 1. Clusters are sorted descending by cluster size.
// 2. In each iteration, the smallest cluster (`clusters.back()`) is popped and
//    tested for merging into the second-smallest cluster (the new
//    `clusters.back()`). Merging the smallest clusters with each other builds
//    them up to `min_leaf_size` without prematurely bloating larger clusters.
// 3. Since clusters are sorted descending by size, if the smallest remaining
//    cluster cannot accommodate `small_cluster` without exceeding
//    `max_leaf_size`, no other remaining cluster can fit it either (assuming
//    disjoint clusters). In this case, merging stops.
// 4. Node IDs are merged via `absl::c_set_union` to deduplicate replicated
//    points (which occur when `fanout > 1`), maintaining the sorted node ID
//    invariant.
// 5. Merged clusters are bubbled up to maintain descending order of cluster
//    sizes.
void MergeSmallClusters(
    parlay::sequence<parlay::sequence<GingerNodeId>>& clusters,
    int min_leaf_size, int max_leaf_size) {
  // Use stable_sort to maintain the deterministic leader_idx order when
  // cluster sizes are equal.
  absl::c_stable_sort(clusters, [](const parlay::sequence<GingerNodeId>& a,
                                   const parlay::sequence<GingerNodeId>& b) {
    return a.size() > b.size();
  });
  while (clusters.size() > 1 && clusters.back().size() < min_leaf_size) {
    parlay::sequence<GingerNodeId> small_cluster = std::move(clusters.back());
    clusters.pop_back();

    // Since clusters is sorted descending by size, clusters.back() is the
    // smallest remaining cluster. If small_cluster doesn't fit here, no other
    // cluster can fit it.
    if (clusters.back().size() + small_cluster.size() <= max_leaf_size) {
      int merge_target_idx = clusters.size() - 1;
      ABSL_DCHECK(absl::c_is_sorted(clusters[merge_target_idx]));
      ABSL_DCHECK(absl::c_is_sorted(small_cluster));
      parlay::sequence<GingerNodeId> merged;
      merged.reserve(clusters[merge_target_idx].size() + small_cluster.size());
      // Use absl::c_set_union because when fanout > 1, points can be assigned
      // to multiple clusters and must be deduplicated when merging.
      absl::c_set_union(clusters[merge_target_idx], small_cluster,
                        std::back_inserter(merged));
      clusters[merge_target_idx] = std::move(merged);
      int current_idx = merge_target_idx;
      while (current_idx > 0 &&
             clusters[current_idx].size() > clusters[current_idx - 1].size()) {
        std::swap(clusters[current_idx], clusters[current_idx - 1]);
        current_idx--;
      }
    } else {
      clusters.push_back(std::move(small_cluster));
      break;
    }
  }
}

LeaderAssignment NearestLeaders(
    const TurboQuantDatasetSoA& points, const TurboQuantCodec& quantizer,
    const parlay::sequence<GingerNodeId>& cluster, int depth, int pass,
    const PipnnConfig::LeaderSelectionConfig& leader_config,
    absl::Span<const int> fanout_sequence, int seed, bool print_stats) {
  const int num_leaders =
      (depth == 0)
          ? std::min<int>(leader_config.top_level_leaders(), cluster.size())
          : std::clamp<int>(cluster.size() * leader_config.leader_sample_rate(),
                            3, leader_config.max_num_leaders());
  ABSL_QCHECK_LE(num_leaders, cluster.size());
  ABSL_DCHECK_LE(num_leaders, std::numeric_limits<int16_t>::max());
  const int fanout =
      std::min(num_leaders, depth >= static_cast<int>(fanout_sequence.size())
                                ? 1
                                : fanout_sequence[depth]);
  std::vector<GingerNodeId> leaders(num_leaders);
  std::mt19937 prng(cluster.size() + depth + pass + seed);
  std::sample(cluster.begin(), cluster.end(), leaders.begin(), num_leaders,
              prng);
  PreTransposedTurboQuantDataset leader_dataset =
      PreTransposedTurboQuantDataset::Build(points, absl::MakeSpan(leaders),
                                            quantizer);

  // Slots without a leader keep the default `num_leaders`.
  parlay::sequence<int16_t> assignment(cluster.size() * fanout,
                                       static_cast<int16_t>(num_leaders));
  const int block_size = (depth == 0) ? 1024 : 2048;
  const absl::Time start_assignment = absl::Now();
  parlay::blocked_for(
      0, cluster.size(), block_size,
      [&](size_t /*block_id*/, size_t start, size_t end) {
        IndexSubset query_subset = IndexSubset::Gathered(
            absl::MakeSpan(cluster).subspan(start, end - start));
        // Leaders at +Inf or NaN distance (e.g., after overflow) are skipped,
        // which leaves trailing top-k slots unpopulated (index -1, or db_idx
        // UINT32_MAX for ManyToManyTurboQuantTopK).
        auto assign_results = [&](const auto& results) {
          for (size_t j = start; j < end; ++j) {
            for (int k = 0; k < fanout; ++k) {
              const int32_t leader = results[j - start].Get(k).index;
              if (leader >= 0) {
                assignment[j * fanout + k] = static_cast<int16_t>(leader);
              }
            }
          }
        };
        if (fanout == 1) {
          assign_results(
              AssignToLeadersTopK1(points, query_subset, leader_dataset));
        } else if (fanout <= 3) {
          assign_results(
              AssignToLeadersTopK3(points, query_subset, leader_dataset));
        } else if (fanout <= 10) {
          assign_results(
              AssignToLeadersTopK10(points, query_subset, leader_dataset));
        } else {
          // Slow fallback case.
          std::vector<TopKResult> results = ManyToManyTurboQuantTopK(
              points, leader_dataset, query_subset, fanout);
          for (size_t j = start; j < end; ++j) {
            for (int k = 0; k < fanout; ++k) {
              const uint32_t leader = results[(j - start) * fanout + k].db_idx;
              if (leader < static_cast<uint32_t>(num_leaders)) {
                assignment[j * fanout + k] = static_cast<int16_t>(leader);
              }
            }
          }
        }
        // For 5% of points, deterministically replace the last assigned leader
        // with a distinct random leader to promote cross-cluster connectivity.
        if (leader_config.random_leader_replacement() && fanout > 1 &&
            num_leaders > 1) {
          constexpr float kRandomLeaderSamplingRate = 0.05f;
          std::mt19937 block_prng(cluster.size() + start + depth + pass + seed);
          std::uniform_real_distribution<float> prob_dist(0.0f, 1.0f);
          std::uniform_int_distribution<int16_t> dist(0, num_leaders - 1);
          const int rand_slot = fanout - 1;
          for (size_t j = start; j < end; ++j) {
            // A missing slot has no finite-distance assignment to replace.
            if (prob_dist(block_prng) >= kRandomLeaderSamplingRate ||
                assignment[j * fanout + rand_slot] == num_leaders) {
              continue;
            }
            const absl::Span<const int16_t> existing(&assignment[j * fanout],
                                                     rand_slot);
            for (int retry = 0; retry < 10; ++retry) {
              const int16_t rand_leader = dist(block_prng);
              if (!absl::c_linear_search(existing, rand_leader)) {
                assignment[j * fanout + rand_slot] = rand_leader;
                break;
              }
            }
          }
        }
      });
  if (depth == 0 && print_stats) {
    ABSL_LOG(INFO) << "PiPNN pass " << pass + 1
                   << " top-level leader assignment (depth 0) took "
                   << absl::Now() - start_assignment << " (fanout = " << fanout
                   << ", num leaders = " << num_leaders
                   << ", num points = " << cluster.size() << ")";
  }
  return LeaderAssignment{
      .assignment = std::move(assignment),
      .num_leaders = num_leaders,
      .fanout = fanout,
  };
}

// Groups points in `cluster` by their assigned leader indices from `assignment`
// and sorts each resulting sub-cluster by node ID. Assignments equal to
// `num_leaders` (unpopulated top-k slots) are dropped.
parlay::sequence<parlay::sequence<GingerNodeId>> GroupByLeaders(
    const parlay::sequence<GingerNodeId>& cluster,
    const parlay::sequence<int16_t>& assignment, int fanout, int num_leaders) {
  const auto pairs = parlay::delayed_tabulate(
      assignment.size(), [&](size_t i) -> std::pair<int16_t, GingerNodeId> {
        return {assignment[i], cluster[i / fanout]};
      });
  // Dropped assignments land in the extra bucket `num_leaders`, which is then
  // popped. Filtering `pairs` first (e.g., with parlay::map_maybe) would add a
  // pass and an allocation even when nothing is dropped.
  parlay::sequence<parlay::sequence<GingerNodeId>> clusters =
      parlay::group_by_index(pairs, num_leaders + 1);
  clusters.pop_back();
  // parlay::group_by_index uses parallel bucket hashing which scrambles
  // element order within clusters. Sort node lists to ensure subsequent
  // sampling and splitting are deterministic and satisfy the sorted
  // node ID invariant required by MergeSmallClusters (for efficient merging).
  parlay::parallel_for(0, clusters.size(),
                       [&](size_t c) { absl::c_sort(clusters[c]); });
  return clusters;
}

// Randomly partitions an oversized cluster into terminal leaf clusters of size
// at most `max_leaf_size`.
//
// Node IDs are shuffled pseudo-randomly to achieve balanced partitioning, then
// each split is sorted in ascending order so all leaves preserve the sorted
// node ID invariant required by symmetric top-k deduplication.
parlay::sequence<parlay::sequence<GingerNodeId>> SplitClusterRandomly(
    parlay::sequence<GingerNodeId>& cluster, int depth, int pass, int seed,
    int max_leaf_size) {
  std::mt19937 prng(cluster.size() + depth + pass + seed);
  std::shuffle(cluster.begin(), cluster.end(), prng);
  const size_t num_splits =
      (cluster.size() + max_leaf_size - 1) / max_leaf_size;
  parlay::sequence<parlay::sequence<GingerNodeId>> splits;
  splits.reserve(num_splits);
  for (size_t i = 0; i < cluster.size(); i += max_leaf_size) {
    size_t count = std::min<size_t>(max_leaf_size, cluster.size() - i);
    splits.emplace_back(cluster.begin() + i, cluster.begin() + i + count);
    absl::c_sort(splits.back());
  }
  cluster.clear();
  return splits;
}

// Bundles the immutable parameters threaded through recursive clustering.
struct ClusteringContext {
  int Fanout(int depth) const {
    return depth >= static_cast<int>(fanout_sequence.size())
               ? 1
               : fanout_sequence[depth];
  }

  // Upper bound on how often each point of a non-leaf cluster at `depth` is
  // replicated across the leaves below it.
  size_t MaxReplication(int depth) const {
    size_t factor = 1;
    for (int d = depth; d < static_cast<int>(fanout_sequence.size()); ++d) {
      factor *= fanout_sequence[d];
    }
    return factor;
  }

  bool IsLeaf(absl::Span<const GingerNodeId> cluster, int depth) const {
    if (cluster.size() <= config.max_leaf_size()) {
      if (leaf_stats != nullptr) {
        leaf_stats->RecordLeaf(cluster.size(), depth);
      }
      return true;
    }
    return false;
  }

  const TurboQuantDatasetSoA& points;
  const TurboQuantCodec& quantizer;
  const PipnnConfig& config;
  absl::Span<const int> fanout_sequence;
  LeafStats* leaf_stats;  // Null when stats are disabled.
  int pass;
  const std::function<bool()>& is_cancelled;
};

// Returns true when a cluster is stuck (too deep or not shrinking fast enough)
// and should be randomly split into leaf-sized pieces instead of recursing.
bool ShouldSplit(size_t cluster_size, size_t parent_size, int depth) {
  return depth > kMaxDepth ||
         (depth > kConcerningDepth && cluster_size > kShrinkage * parent_size);
}

// Returns true when `PartitionCluster` splits a cluster at `depth` randomly
// instead of by nearest leaders.
bool SplitsRandomly(size_t cluster_size, size_t parent_size, int depth) {
  return depth > 0 && ShouldSplit(cluster_size, parent_size, depth - 1);
}

// Groups the points of `cluster` by their nearest leaders. `leaders` returns
// the assignment.
parlay::sequence<parlay::sequence<GingerNodeId>> SplitByLeaders(
    const ClusteringContext& ctx, const parlay::sequence<GingerNodeId>& cluster,
    int depth, LeaderAssignment& leaders) {
  leaders = NearestLeaders(ctx.points, ctx.quantizer, cluster, depth, ctx.pass,
                           ctx.config.leader_selection(), ctx.fanout_sequence,
                           ctx.config.seed(), ctx.config.print_stats());
  return GroupByLeaders(cluster, leaders.assignment, leaders.fanout,
                        leaders.num_leaders);
}

absl::StatusOr<parlay::sequence<parlay::sequence<GingerNodeId>>>
PartitionCluster(const ClusteringContext& ctx,
                 parlay::sequence<GingerNodeId>& cluster, int depth,
                 size_t parent_size) {
  ABSL_RETURN_IF_ERROR(CheckCancelled(ctx.is_cancelled));
  if (SplitsRandomly(cluster.size(), parent_size, depth)) {
    return SplitClusterRandomly(cluster, depth - 1, ctx.pass, ctx.config.seed(),
                                ctx.config.max_leaf_size());
  }
  LeaderAssignment leaders;
  parlay::sequence<parlay::sequence<GingerNodeId>> clusters =
      SplitByLeaders(ctx, cluster, depth, leaders);
  // Eagerly free memory in the parent frame's cluster and assignment buffers
  // so that peak memory usage does not scale with the recursion depth.
  cluster.clear();
  leaders.assignment.clear();
  MergeSmallClusters(clusters, ctx.config.min_leaf_size(),
                     ctx.config.max_leaf_size());
  return clusters;
}

// Runs `fn(c)` for `c` in `[0, num_clusters)`, executing in parallel at shallow
// depths (`depth < 3`) and sequentially at `depth >= 3` to bound stack growth
// from nested parlay work-stealing joins.
template <typename Fn>
absl::Status ParallelForSubclusters(size_t num_clusters, int depth, Fn fn) {
  return parallel_for_with_status(0, num_clusters, std::move(fn),
                                  depth >= 3 ? num_clusters : 1);
}

// Partitions a non-leaf `cluster` and returns all leaves below it.
absl::StatusOr<parlay::sequence<parlay::sequence<GingerNodeId>>> CollectLeaves(
    const ClusteringContext& ctx, parlay::sequence<GingerNodeId>& cluster,
    int depth, size_t parent_size) {
  const size_t num_points = cluster.size();
  ABSL_ASSIGN_OR_RETURN(
      parlay::sequence<parlay::sequence<GingerNodeId>> clusters,
      PartitionCluster(ctx, cluster, depth, parent_size));
  parlay::sequence<parlay::sequence<GingerNodeId>> leaves;
  parlay::sequence<parlay::sequence<GingerNodeId>> inner;
  for (parlay::sequence<GingerNodeId>& sub : clusters) {
    if (ctx.IsLeaf(sub, depth + 1)) {
      leaves.push_back(std::move(sub));
    } else {
      inner.push_back(std::move(sub));
    }
  }
  if (inner.empty()) {
    return leaves;
  }
  parlay::sequence<parlay::sequence<parlay::sequence<GingerNodeId>>>
      per_cluster_leaves(inner.size());
  ABSL_RETURN_IF_ERROR(ParallelForSubclusters(
      inner.size(), depth, [&](size_t c) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(
            per_cluster_leaves[c],
            CollectLeaves(ctx, inner[c], depth + 1, num_points));
        return absl::OkStatus();
      }));
  per_cluster_leaves.push_back(std::move(leaves));
  return parlay::flatten(std::move(per_cluster_leaves));
}

// Recursively partitions `cluster` and invokes `on_leaf` (possibly in
// parallel) on each leaf as soon as it is formed.
absl::Status StreamLeaves(const ClusteringContext& ctx,
                          parlay::sequence<GingerNodeId>& cluster, int depth,
                          size_t parent_size, LeafCallback on_leaf) {
  if (ctx.IsLeaf(cluster, depth)) {
    on_leaf(absl::MakeConstSpan(cluster));
    cluster.clear();
    return absl::OkStatus();
  }
  const size_t num_points = cluster.size();
  ABSL_ASSIGN_OR_RETURN(
      parlay::sequence<parlay::sequence<GingerNodeId>> clusters,
      PartitionCluster(ctx, cluster, depth, parent_size));
  return ParallelForSubclusters(
      clusters.size(), depth, [&](size_t c) -> absl::Status {
        return StreamLeaves(ctx, clusters[c], depth + 1, num_points, on_leaf);
      });
}

struct PendingCluster {
  parlay::sequence<GingerNodeId> ids;
  int depth;
  size_t parent_size;
};

absl::Status StreamPendingClusters(const ClusteringContext& ctx,
                                   absl::Span<PendingCluster> pending,
                                   LeafCallback on_leaf) {
  return parallel_for_with_status(
      0, pending.size(),
      [&](size_t i) -> absl::Status {
        PendingCluster& p = pending[i];
        return StreamLeaves(ctx, p.ids, p.depth, p.parent_size, on_leaf);
      },
      /*granularity=*/1);
}

// Sequentially walks the partitioning tree and groups clusters into chunks of
// at most `chunk_budget` estimated leaf points. Clusters exceeding the budget
// are partitioned here and their subclusters visited recursively. The budget is
// a soft limit: a leaf exceeding it forms a chunk on its own.
// Each chunk is processed in parallel via `StreamLeaves` (partition and leaf
// processing), followed by `on_chunk_done` once no leaf is in flight.
class ChunkedPartitioner {
 public:
  ChunkedPartitioner(const ClusteringContext& ctx, LeafCallback on_leaf,
                     float chunk_fraction,
                     const std::function<void()>& on_chunk_done)
      : ctx_(ctx),
        chunk_fraction_(chunk_fraction),
        on_leaf_(on_leaf),
        on_chunk_done_(on_chunk_done) {}

  absl::Status Run(parlay::sequence<GingerNodeId>& point_ids) {
    const size_t root_replication = ctx_.MaxReplication(/*depth=*/0);
    chunk_budget_ =
        ChunkBudget(point_ids.size() * root_replication, chunk_fraction_);
    const size_t estimate =
        EstimatedLeafPoints(point_ids.size(), root_replication);
    ABSL_RETURN_IF_ERROR(
        Visit(point_ids, /*depth=*/0, /*parent_size=*/0, estimate));
    return RunPending();
  }

 private:
  size_t EstimatedLeafPoints(size_t size, size_t replication) const {
    return size <= ctx_.config.max_leaf_size() ? size : size * replication;
  }

  // `estimate` is the estimated number of leaf points below `cluster`.
  absl::Status Visit(parlay::sequence<GingerNodeId>& cluster, int depth,
                     size_t parent_size, size_t estimate) {
    if (estimate > chunk_budget_ &&
        cluster.size() > ctx_.config.max_leaf_size()) {
      const size_t num_points = cluster.size();
      ABSL_ASSIGN_OR_RETURN(
          parlay::sequence<parlay::sequence<GingerNodeId>> clusters,
          PartitionCluster(ctx_, cluster, depth, parent_size));
      const size_t child_replication = ctx_.MaxReplication(depth + 1);
      for (parlay::sequence<GingerNodeId>& child : clusters) {
        ABSL_RETURN_IF_ERROR(
            Visit(child, depth + 1, num_points,
                  EstimatedLeafPoints(child.size(), child_replication)));
      }
      return absl::OkStatus();
    }
    if (!pending_.empty() && pending_points_ + estimate > chunk_budget_) {
      ABSL_RETURN_IF_ERROR(RunPending());
    }
    pending_.push_back({std::move(cluster), depth, parent_size});
    pending_points_ += estimate;
    return absl::OkStatus();
  }

  absl::Status RunPending() {
    if (pending_.empty()) return absl::OkStatus();
    ABSL_RETURN_IF_ERROR(
        StreamPendingClusters(ctx_, absl::MakeSpan(pending_), on_leaf_));
    if (on_chunk_done_ != nullptr) {
      on_chunk_done_();
    }
    pending_.clear();
    pending_points_ = 0;
    return absl::OkStatus();
  }

  const ClusteringContext& ctx_;
  float chunk_fraction_;
  size_t chunk_budget_ = 0;
  LeafCallback on_leaf_;
  const std::function<void()>& on_chunk_done_;
  std::vector<PendingCluster> pending_;
  size_t pending_points_ = 0;
};

constexpr uint32_t kUnassignedSlot = std::numeric_limits<uint32_t>::max();

// Groups clusters into chunks of at most `max(max_points, max_leaf_size)`
// unique points, greedily packing overlapping subclusters that share points and
// splitting oversized subclusters recursively.
class PointChunkedPartitioner {
 public:
  PointChunkedPartitioner(const ClusteringContext& ctx, size_t max_points,
                          ChunkStartCallback on_chunk_start,
                          LeafCallback on_leaf, ChunkDoneCallback on_chunk_done)
      : ctx_(ctx),
        max_points_(std::max<size_t>(max_points, ctx.config.max_leaf_size())),
        on_chunk_start_(on_chunk_start),
        on_leaf_(on_leaf),
        on_chunk_done_(on_chunk_done),
        node_to_slot_(ctx.points.num_datapoints(), kUnassignedSlot) {}

  absl::Status Run(parlay::sequence<GingerNodeId>& point_ids) {
    ABSL_CHECK_EQ(point_ids.size(), ctx_.points.num_datapoints());
    ABSL_RETURN_IF_ERROR(Visit(point_ids, /*depth=*/0, /*parent_size=*/0));
    return Flush();
  }

 private:
  // Adds the points of `cluster` that are not in the chunk yet and returns
  // them.
  parlay::sequence<GingerNodeId> AddNewPoints(
      const parlay::sequence<GingerNodeId>& cluster) {
    parlay::sequence<GingerNodeId> added = parlay::filter(
        cluster,
        [&](GingerNodeId u) { return node_to_slot_[u] == kUnassignedSlot; });
    const size_t old_size = chunk_nodes_.size();
    chunk_nodes_.resize(old_size + added.size());
    parlay::parallel_for(0, added.size(), [&](size_t i) {
      node_to_slot_[added[i]] = static_cast<uint32_t>(old_size + i);
      chunk_nodes_[old_size + i] = added[i];
    });
    return added;
  }

  absl::Status Visit(parlay::sequence<GingerNodeId>& cluster, int depth,
                     size_t parent_size) {
    if (cluster.empty()) return absl::OkStatus();
    if (cluster.size() <= max_points_) {
      if (!pending_.empty() &&
          cluster.size() > max_points_ - chunk_nodes_.size()) {
        ABSL_RETURN_IF_ERROR(Flush());
      }
      AddNewPoints(cluster);
      pending_.push_back({std::move(cluster), depth, parent_size});
      return absl::OkStatus();
    }
    const size_t num_points = cluster.size();
    // These splits give disjoint subclusters, so there is no overlap to pack.
    if (ctx_.Fanout(depth) == 1 ||
        SplitsRandomly(num_points, parent_size, depth)) {
      ABSL_ASSIGN_OR_RETURN(
          parlay::sequence<parlay::sequence<GingerNodeId>> subs,
          PartitionCluster(ctx_, cluster, depth, parent_size));
      for (parlay::sequence<GingerNodeId>& sub : subs) {
        ABSL_RETURN_IF_ERROR(Visit(sub, depth + 1, num_points));
      }
      return absl::OkStatus();
    }
    return PackOverlapping(cluster, depth);
  }

  // Splits `cluster` by nearest leaders and packs the subclusters that fit into
  // chunks. Larger subclusters are visited recursively.
  absl::Status PackOverlapping(parlay::sequence<GingerNodeId>& cluster,
                               int depth) {
    ABSL_RETURN_IF_ERROR(CheckCancelled(ctx_.is_cancelled));
    ABSL_RETURN_IF_ERROR(Flush());
    const size_t num_points = cluster.size();
    if (depth > 0) {
      pos_in_parent_.resize(node_to_slot_.size());
      parlay::parallel_for(0, num_points, [&](size_t j) {
        pos_in_parent_[cluster[j]] = static_cast<uint32_t>(j);
      });
    }
    LeaderAssignment leaders;
    parlay::sequence<parlay::sequence<GingerNodeId>> subs =
        SplitByLeaders(ctx_, cluster, depth, leaders);
    cluster.clear();

    parlay::sequence<parlay::sequence<GingerNodeId>> oversized;
    std::vector<bool> remaining(subs.size(), false);
    for (size_t c = 0; c < subs.size(); ++c) {
      if (subs[c].size() > max_points_) {
        oversized.push_back(std::move(subs[c]));
      } else if (!subs[c].empty()) {
        remaining[c] = true;
      }
    }

    ABSL_RETURN_IF_ERROR(
        PackGreedily(subs, remaining, leaders, depth, num_points));
    leaders.assignment.clear();
    for (parlay::sequence<GingerNodeId>& sub : oversized) {
      ABSL_RETURN_IF_ERROR(Visit(sub, depth + 1, num_points));
    }
    return absl::OkStatus();
  }

  // Forms chunks from the `remaining` subclusters of a cluster with
  // `num_points` points at `depth`. Each chunk starts with the largest
  // subcluster and then keeps adding the fitting one that shares the largest
  // fraction of its points with the chunk.
  absl::Status PackGreedily(
      parlay::sequence<parlay::sequence<GingerNodeId>>& subs,
      std::vector<bool>& remaining, const LeaderAssignment& leaders, int depth,
      size_t num_points) {
    std::vector<uint32_t> overlap(subs.size(), 0);
    parlay::sequence<parlay::sequence<GingerNodeId>> chunk;
    auto take = [&](size_t c) {
      remaining[c] = false;
      AddOverlap(AddNewPoints(subs[c]), leaders, depth, overlap);
      chunk.push_back(std::move(subs[c]));
    };

    while (true) {
      const size_t seed = PickSeed(subs, remaining);
      if (seed == subs.size()) break;
      take(seed);
      while (true) {
        const size_t next = PickOverlapping(subs, remaining, overlap,
                                            max_points_ - chunk_nodes_.size());
        if (next == subs.size()) break;
        take(next);
      }
      MergeSmallClusters(chunk, ctx_.config.min_leaf_size(),
                         ctx_.config.max_leaf_size());
      for (parlay::sequence<GingerNodeId>& sub : chunk) {
        pending_.push_back({std::move(sub), depth + 1, num_points});
      }
      chunk.clear();
      absl::c_fill(overlap, 0);
      ABSL_RETURN_IF_ERROR(Flush());
    }
    return absl::OkStatus();
  }

  // Adds to `overlap[c]`, for each subcluster `c`, how many of the points in
  // `added` it contains.
  void AddOverlap(const parlay::sequence<GingerNodeId>& added,
                  const LeaderAssignment& leaders, int depth,
                  std::vector<uint32_t>& overlap) const {
    // `parlay::histogram_by_index` divides by zero on an empty input.
    if (added.empty()) return;
    const int fanout = leaders.fanout;
    // Unpopulated top-k slots (`num_leaders`) go to the extra trailing bucket.
    auto leader = [&](size_t j) -> uint32_t {
      const GingerNodeId u = added[j / fanout];
      const size_t pos =
          depth == 0 ? static_cast<size_t>(u) : pos_in_parent_[u];
      return static_cast<uint32_t>(
          leaders.assignment[pos * fanout + j % fanout]);
    };
    // NOMUTANTS -- extra unused buckets do not affect `overlap`.
    const parlay::sequence<uint32_t> counts = parlay::histogram_by_index(
        parlay::tabulate(added.size() * fanout, leader),
        static_cast<uint32_t>(leaders.num_leaders + 1));
    for (size_t c = 0; c < overlap.size(); ++c) overlap[c] += counts[c];
  }

  static size_t PickSeed(absl::Span<const parlay::sequence<GingerNodeId>> subs,
                         const std::vector<bool>& remaining) {
    size_t best = subs.size();
    for (size_t c = 0; c < subs.size(); ++c) {
      if (remaining[c] &&
          (best == subs.size() || subs[c].size() > subs[best].size())) {
        best = c;
      }
    }
    return best;
  }

  static size_t PickOverlapping(
      absl::Span<const parlay::sequence<GingerNodeId>> subs,
      const std::vector<bool>& remaining, absl::Span<const uint32_t> overlap,
      size_t room) {
    size_t best = subs.size();
    double best_score = 0.0;
    for (size_t c = 0; c < subs.size(); ++c) {
      if (!remaining[c] || overlap[c] == 0 ||
          subs[c].size() - overlap[c] > room) {
        continue;
      }
      const double score = static_cast<double>(overlap[c]) / subs[c].size();
      if (score > best_score) {
        best = c;
        best_score = score;
      }
    }
    return best;
  }

  absl::Status Flush() {
    if (pending_.empty()) return absl::OkStatus();
    on_chunk_start_(chunk_nodes_, node_to_slot_);
    ABSL_RETURN_IF_ERROR(
        StreamPendingClusters(ctx_, absl::MakeSpan(pending_), on_leaf_));
    pending_.clear();
    absl::Status status = on_chunk_done_();
    parlay::parallel_for(0, chunk_nodes_.size(), [&](size_t i) {
      node_to_slot_[chunk_nodes_[i]] = kUnassignedSlot;
    });
    chunk_nodes_.clear();
    return status;
  }

  const ClusteringContext& ctx_;
  size_t max_points_;
  ChunkStartCallback on_chunk_start_;
  LeafCallback on_leaf_;
  ChunkDoneCallback on_chunk_done_;
  std::vector<PendingCluster> pending_;
  std::vector<uint32_t> node_to_slot_;
  std::vector<uint32_t> pos_in_parent_;
  std::vector<GingerNodeId> chunk_nodes_;
};

// Validates `point_ids` and returns the active point sequence for a pass.
absl::StatusOr<parlay::sequence<GingerNodeId>> ValidateAndBuildActivePoints(
    absl::Span<const GingerNodeId> point_ids, size_t num_datapoints) {
  if (point_ids.empty()) {
    return parlay::to_sequence(parlay::iota<GingerNodeId>(num_datapoints));
  }
  bool strictly_increasing = true;
  GingerNodeId prev = -1;
  for (const GingerNodeId id : point_ids) {
    if (id < 0 || static_cast<size_t>(id) >= num_datapoints) {
      return absl::InvalidArgumentError(
          "point_ids contains an out-of-range point index.");
    }
    if (id <= prev) strictly_increasing = false;
    prev = id;
  }
  parlay::sequence<GingerNodeId> active_points(point_ids.begin(),
                                               point_ids.end());
  if (!strictly_increasing) {
    absl::c_sort(active_points);
    if (absl::c_adjacent_find(active_points) != active_points.end()) {
      return absl::InvalidArgumentError(
          "point_ids must not contain duplicate point indices.");
    }
  }
  return active_points;
}

template <typename ClusterFn>
absl::Status RunPartitioningPass(const TurboQuantDatasetSoA& points,
                                 const TurboQuantCodec& quantizer,
                                 const PipnnConfig& config, int pass,
                                 const std::function<bool()>& is_cancelled,
                                 absl::Span<const GingerNodeId> point_ids,
                                 ClusterFn cluster_fn) {
  ABSL_RETURN_IF_ERROR(CheckCancelled(is_cancelled));
  std::vector<int> fanout_sequence(
      config.leader_selection().fanout_sequence().begin(),
      config.leader_selection().fanout_sequence().end());
  ABSL_ASSIGN_OR_RETURN(
      parlay::sequence<GingerNodeId> active_points,
      ValidateAndBuildActivePoints(point_ids, points.num_datapoints()));
  std::optional<LeafStats> leaf_stats;
  if (config.print_stats()) {
    leaf_stats.emplace();
  }
  ClusteringContext ctx{
      .points = points,
      .quantizer = quantizer,
      .config = config,
      .fanout_sequence = absl::MakeSpan(fanout_sequence),
      .leaf_stats = leaf_stats.has_value() ? &*leaf_stats : nullptr,
      .pass = pass,
      .is_cancelled = is_cancelled,
  };
  ABSL_RETURN_IF_ERROR(cluster_fn(ctx, active_points));
  if (leaf_stats.has_value()) {
    leaf_stats->LogStats(pass);
  }
  return absl::OkStatus();
}

}  // namespace

size_t ChunkBudget(size_t total_leaf_points, float fraction) {
  return fraction >= 1.0f ? std::numeric_limits<size_t>::max()
                          : static_cast<size_t>(total_leaf_points * fraction);
}

absl::Status ValidatePipnnPartitioningConfig(const PipnnConfig& config) {
  if (config.num_passes() < 1) {
    return absl::InvalidArgumentError("num_passes must be at least 1.");
  }
  if (config.max_leaf_size() < 4) {
    return absl::InvalidArgumentError("max_leaf_size must be at least 4.");
  }
  const PipnnConfig::LeaderSelectionConfig& leader_config =
      config.leader_selection();
  if (leader_config.leader_sample_rate() <= 0.0f ||
      leader_config.leader_sample_rate() > 1.0f) {
    return absl::InvalidArgumentError("leader_sample_rate must be in (0, 1].");
  }
  if (leader_config.max_num_leaders() < 3 ||
      leader_config.max_num_leaders() > std::numeric_limits<int16_t>::max()) {
    return absl::InvalidArgumentError("max_num_leaders must be in [3, 32767].");
  }
  if (leader_config.top_level_leaders() < 1 ||
      leader_config.top_level_leaders() > std::numeric_limits<int16_t>::max()) {
    return absl::InvalidArgumentError(
        "top_level_leaders must be in [1, 32767].");
  }
  if (config.min_leaf_size() <= 0) {
    return absl::InvalidArgumentError("min_leaf_size must be positive.");
  }
  if (config.min_leaf_size() > config.max_leaf_size() / 2) {
    return absl::InvalidArgumentError(
        "min_leaf_size must be less than or equal to max_leaf_size / 2.");
  }
  if (leader_config.fanout_sequence().empty()) {
    return absl::InvalidArgumentError(
        "fanout_sequence must contain at least one element.");
  }
  for (int fanout : leader_config.fanout_sequence()) {
    if (fanout < 1) {
      return absl::InvalidArgumentError("fanout values must be at least 1.");
    }
  }
  return absl::OkStatus();
}

absl::Status PartitionPointsIntoLeaves(const TurboQuantDatasetSoA& points,
                                       const TurboQuantCodec& quantizer,
                                       const PipnnConfig& config, int pass,
                                       LeafCallback on_leaf,
                                       const PartitionLeavesOptions& options) {
  return RunPartitioningPass(points, quantizer, config, pass,
                             options.is_cancelled, options.point_ids,
                             [&](const ClusteringContext& ctx,
                                 parlay::sequence<GingerNodeId>& point_ids) {
                               return ChunkedPartitioner(ctx, on_leaf,
                                                         options.chunk_fraction,
                                                         options.on_chunk_done)
                                   .Run(point_ids);
                             });
}

absl::Status PartitionPointsIntoChunks(
    const TurboQuantDatasetSoA& points, const TurboQuantCodec& quantizer,
    const PipnnConfig& config, int pass, size_t max_chunk_points,
    ChunkStartCallback on_chunk_start, LeafCallback on_leaf,
    ChunkDoneCallback on_chunk_done,
    const std::function<bool()>& is_cancelled) {
  return RunPartitioningPass(
      points, quantizer, config, pass, is_cancelled, /*point_ids=*/{},
      [&](const ClusteringContext& ctx,
          parlay::sequence<GingerNodeId>& point_ids) {
        return PointChunkedPartitioner(ctx, max_chunk_points, on_chunk_start,
                                       on_leaf, on_chunk_done)
            .Run(point_ids);
      });
}

absl::StatusOr<parlay::sequence<parlay::sequence<GingerNodeId>>>
PartitionPointsIntoLeaves(const TurboQuantDatasetSoA& points,
                          const TurboQuantCodec& quantizer,
                          const PipnnConfig& config, int pass,
                          const std::function<bool()>& is_cancelled) {
  parlay::sequence<parlay::sequence<GingerNodeId>> leaves;
  ABSL_RETURN_IF_ERROR(RunPartitioningPass(
      points, quantizer, config, pass, is_cancelled, /*point_ids=*/{},
      [&](const ClusteringContext& ctx,
          parlay::sequence<GingerNodeId>& point_ids) -> absl::Status {
        if (ctx.IsLeaf(point_ids, /*depth=*/0)) {
          // only called at root --> thread-safe.
          leaves.push_back(std::move(point_ids));
          return absl::OkStatus();
        }
        ABSL_ASSIGN_OR_RETURN(leaves, CollectLeaves(ctx, point_ids, /*depth=*/0,
                                                    /*parent_size=*/0));
        return absl::OkStatus();
      }));
  return leaves;
}

}  // namespace ginger::pipnn_internal
