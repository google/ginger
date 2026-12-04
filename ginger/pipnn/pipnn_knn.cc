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

#include "ginger/pipnn/pipnn_knn.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/optimization.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "ginger/dataset.h"
#include "ginger/distance/distance.h"
#include "ginger/internal/parallel_for_with_status.h"
#include "ginger/pipnn/config.pb.h"
#include "ginger/pipnn/pipnn_impl.h"
#include "ginger/turboquant/codebooks/codebooks.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/many_to_many/index_subset.h"
#include "ginger/turboquant/many_to_many/many_to_many_topk.h"
#include "ginger/turboquant/query/query.h"
#include "ginger/turboquant/scoring/scoring_accessors.h"
#include "ginger/turboquant/types/distance_metric.h"
#include "ginger/types.h"
#include "ginger/internal/scheduler_reference_stub.h"
#include "hwy/aligned_allocator.h"
#include "hwy/contrib/sort/vqsort.h"
#include "parlay/parallel.h"

namespace ginger {
namespace {

using ::ginger::pipnn_internal::PartitionPointsIntoChunks;
using ::ginger::pipnn_internal::PartitionPointsIntoLeaves;
using ::ginger::pipnn_internal::ValidatePipnnPartitioningConfig;

absl::Status CheckCancelled(const std::function<bool()>& is_cancelled) {
  if (is_cancelled != nullptr && is_cancelled()) {
    return absl::CancelledError();
  }
  return absl::OkStatus();
}

// The candidate buffer of node `u` is guarded by lock `u % kNumStripedLocks`.
// Sharing locks between nodes keeps their memory independent of the number of
// nodes.
constexpr size_t kNumStripedLocks = 4096;

struct alignas(ABSL_CACHELINE_SIZE) StripedLock {
  absl::Mutex mutex;
};

struct NodeReservoirState {
  std::atomic<uint64_t> threshold_packed{std::numeric_limits<uint64_t>::max()};
  uint32_t size = 0;
};

// Packs `distance` and `id` into a 64-bit candidate key such that comparing
// keys as unsigned integers compares `(distance, id)` lexicographically: the
// upper 32 bits hold an order-preserving encoding of `distance` and the lower
// 32 bits hold `id`.
uint64_t MakeCandidateKey(float distance, GingerNodeId id) {
  uint32_t bits = absl::bit_cast<uint32_t>(distance);
  // Flip all bits of negative floats (whose magnitude order is reversed) and
  // only the sign bit of non-negative floats (to order them above negatives).
  bits = (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
  return (uint64_t{bits} << 32) | static_cast<uint32_t>(id);
}

// Returns the `distance` of a key created by `MakeCandidateKey`.
float CandidateKeyDistance(uint64_t key) {
  uint32_t bits = static_cast<uint32_t>(key >> 32);
  bits = (bits & 0x80000000U) ? (bits & ~0x80000000U) : ~bits;
  return absl::bit_cast<float>(bits);
}

// Returns the `id` of a key created by `MakeCandidateKey`.
GingerNodeId CandidateKeyId(uint64_t key) {
  return static_cast<GingerNodeId>(static_cast<uint32_t>(key));
}

// Sorts packed 64-bit `(ordered_score << 32) | neighbor_id` candidates in
// ascending order and removes duplicate neighbors. Because the 4-bit
// TurboQuant score for a pair `(u, v)` is bit-for-bit deterministic across
// all leaves and passes, duplicate occurrences of neighbor `v` in `u`'s
// buffer have the exact same 64-bit value, so sorting places duplicates
// adjacent to each other while leaving the unique prefix sorted by score.
size_t DeduplicateAndSortCandidates(uint64_t* ptr, size_t count) {
  if (count <= 1) return count;
  hwy::VQSort(ptr, count, hwy::SortAscending());
  return std::unique(ptr, ptr + count) - ptr;
}

void CompactNodeCandidates(uint64_t* ptr, uint32_t& size,
                           std::atomic<uint64_t>& threshold_atomic,
                           size_t max_candidates) {
  const size_t unique_count = DeduplicateAndSortCandidates(ptr, size);
  if (unique_count >= max_candidates) {
    size = static_cast<uint32_t>(max_candidates);
    threshold_atomic.store(ptr[max_candidates - 1], std::memory_order_relaxed);
  } else {
    // Keep the current threshold, which may come from `max_distances`.
    size = static_cast<uint32_t>(unique_count);
  }
}

// Returns the slot of node `u`: `node_to_slot[u]`, or `u` if `node_to_slot` is
// empty.
size_t SlotOf(absl::Span<const uint32_t> node_to_slot, GingerNodeId u) {
  return node_to_slot.empty() ? static_cast<size_t>(u) : node_to_slot[u];
}

// Returns the node in slot `s`: `nodes[s]`, or `s` if `nodes` is empty.
GingerNodeId NodeAt(absl::Span<const GingerNodeId> nodes, size_t s) {
  return nodes.empty() ? static_cast<GingerNodeId>(s) : nodes[s];
}

// Compares all pairs of points in `leaf` using 4-bit TurboQuant distances and
// merges the nearest neighbors of each point within the leaf into its candidate
// buffer. The buffer of node `u` holds `node_states[u].size` keys (see
// `MakeCandidateKey`) starting at `candidates + u * capacity_per_node`, and is
// compacted to its `max_candidates` smallest unique keys whenever it fills up.
// Safe to call concurrently: the buffer of node `u` is only accessed while
// holding its lock in `locks`.
// With a non-empty `node_to_slot`, the slot of `u` (see `SlotOf`) takes the
// place of `u` in `candidates`, `node_states` and `locks`.
void ProcessLeaf(const TurboQuantDatasetSoA& points,
                 absl::Span<const GingerNodeId> leaf,
                 absl::Span<const uint32_t> node_to_slot, size_t max_candidates,
                 size_t capacity_per_node, uint64_t* candidates,
                 absl::Span<NodeReservoirState> node_states,
                 absl::Span<StripedLock> locks) {
  const size_t leaf_size = leaf.size();
  if (leaf_size <= 1) return;
  ABSL_DCHECK(absl::c_is_sorted(leaf));

  const int leaf_k =
      static_cast<int>(std::min<size_t>(leaf_size - 1, max_candidates));
  thread_local ManyToManyTopKState state;
  thread_local std::vector<uint64_t> leaf_thresholds;
  thread_local std::vector<float> initial_thresholds;
  thread_local std::vector<uint64_t> query_candidates;
  if (leaf_thresholds.size() < leaf_size) {
    leaf_thresholds.resize(leaf_size);
    initial_thresholds.resize(leaf_size);
  }
  if (query_candidates.size() < static_cast<size_t>(leaf_k)) {
    query_candidates.resize(leaf_k);
  }
  for (size_t q_idx = 0; q_idx < leaf_size; ++q_idx) {
    const size_t slot = SlotOf(node_to_slot, leaf[q_idx]);
    const uint64_t cur_thresh =
        node_states[slot].threshold_packed.load(std::memory_order_relaxed);
    leaf_thresholds[q_idx] = cur_thresh;
    // `ManyToManyTurboQuantSymmetricTopK` only collects scores strictly below
    // the initial threshold. Using
    // `nextafter(CandidateKeyDistance(cur_thresh), +inf)` keeps all scores
    // `s <= CandidateKeyDistance(cur_thresh)` so equal-distance ties with
    // smaller global `node_id`s are still considered.
    initial_thresholds[q_idx] =
        cur_thresh == std::numeric_limits<uint64_t>::max()
            ? std::numeric_limits<float>::max()
            : std::nextafter(CandidateKeyDistance(cur_thresh),
                             std::numeric_limits<float>::infinity());
  }

  const absl::Span<const TopKResult> results =
      ManyToManyTurboQuantSymmetricTopK(
          points, IndexSubset::Gathered(leaf), leaf_k, state,
          absl::MakeConstSpan(initial_thresholds).first(leaf_size));

  for (size_t q_idx = 0; q_idx < leaf_size; ++q_idx) {
    const GingerNodeId u = leaf[q_idx];
    const uint64_t cur_thresh = leaf_thresholds[q_idx];

    size_t valid_count = 0;
    for (const TopKResult& result : results.subspan(q_idx * leaf_k, leaf_k)) {
      // `result.db_idx` is a leaf-local index. Results are sorted, and padded
      // at the end with an out-of-range `db_idx` if fewer than `leaf_k` scores
      // are below the initial threshold.
      if (result.db_idx >= leaf_size) break;
      const GingerNodeId v = leaf[result.db_idx];
      if (v == u) continue;
      const uint64_t key = MakeCandidateKey(result.distance, v);
      if (key >= cur_thresh) continue;
      query_candidates[valid_count++] = key;
    }
    if (valid_count == 0) continue;

    const size_t slot = SlotOf(node_to_slot, u);
    absl::MutexLock lock(locks[slot % kNumStripedLocks].mutex);
    NodeReservoirState& u_state = node_states[slot];
    uint64_t* node_buf = candidates + slot * capacity_per_node;
    uint64_t thresh = u_state.threshold_packed.load(std::memory_order_relaxed);
    for (size_t r = 0; r < valid_count; ++r) {
      if (query_candidates[r] >= thresh) continue;
      node_buf[u_state.size++] = query_candidates[r];
      if (u_state.size == capacity_per_node) {
        CompactNodeCandidates(node_buf, u_state.size, u_state.threshold_packed,
                              max_candidates);
        thresh = u_state.threshold_packed.load(std::memory_order_relaxed);
      }
    }
  }
}

// Computes TurboQuant 4+k-bit extra-precision distances from dataset point `u`
// to `neighbors` in place, reusing a thread_local query buffer to avoid
// per-call memory allocation.
absl::Status ComputeExtraPrecisionDistances(
    const TurboQuantDatasetSoA& points, const TurboQuantCodec& quantizer,
    GingerNodeId u, absl::Span<DistanceAndId> neighbors) {
  thread_local std::optional<TurboQuantQuery> query;
  // `num_bytes_per_query()` is padded, so it can match across dimensionalities.
  if (!query.has_value() ||
      query->num_bytes_per_query() != quantizer.num_bytes_per_query() ||
      query->dimensionality() != quantizer.dimensionality()) {
    ABSL_ASSIGN_OR_RETURN(
        query, TurboQuantQuery::CreateFromQuantizedDataPointWithExtraPrecision(
                   quantizer, points.DataPointView(u)));
  } else {
    ABSL_RETURN_IF_ERROR(query->ResetFromQuantizedDataPointWithExtraPrecision(
        quantizer, points.DataPointView(u)));
  }
  points.UnsafeComputeDistancesExtraPrecision(*query,
                                              CreateScoringAccessor(neighbors));
  // Clamp small negative values that may arise due to quantization error under
  // Squared L2 distance.
  if (quantizer.metric() == TurboQuantDistanceMetric::kSquaredL2Distance) {
    for (DistanceAndId& neighbor : neighbors) {
      neighbor.distance = std::max(0.0f, neighbor.distance);
    }
  }
  return absl::OkStatus();
}

// Deduplicates `candidate_keys` (the candidate buffer of node `u`) in place and
// fills `neighbors` with up to `max_candidates` unique neighbors sorted
// ascending by 4-bit TurboQuant distance. If reranking is enabled, the
// neighbors are instead reranked and sorted by exact float distance (if
// `float_dataset != nullptr`) or else by TurboQuant extra-precision distance
// (if `points.extra_bits_per_dim() > 0`), and only the best `k` are kept.
// Neighbors with a final distance above `max_distance` are dropped.
void DeduplicateAndRerank(const TurboQuantDatasetSoA& points,
                          const TurboQuantCodec& quantizer,
                          const SpanDataset* float_dataset, int k,
                          size_t max_candidates, GingerNodeId u,
                          float max_distance,
                          absl::Span<uint64_t> candidate_keys,
                          std::vector<DistanceAndId>& neighbors) {
  const bool use_float_rerank = (float_dataset != nullptr);
  const bool use_extra_precision_rerank =
      (!use_float_rerank && points.extra_bits_per_dim() > 0);
  const bool should_rerank = use_float_rerank || use_extra_precision_rerank;
  const size_t unique_count = DeduplicateAndSortCandidates(
      candidate_keys.data(), candidate_keys.size());
  const size_t m = std::min<size_t>(unique_count, max_candidates);

  neighbors.resize(m);
  for (size_t j = 0; j < m; ++j) {
    const uint64_t item = candidate_keys[j];
    const GingerNodeId neighbor_id = CandidateKeyId(item);
    const float dist = should_rerank ? 0.0f : CandidateKeyDistance(item);
    neighbors[j] = DistanceAndId{
        .distance = dist,
        .id = neighbor_id,
    };
  }

  if (use_float_rerank && m > 0) {
    if (quantizer.metric() == TurboQuantDistanceMetric::kSquaredL2Distance) {
      SquaredL2Distance(u, absl::MakeSpan(neighbors), *float_dataset);
    } else {
      DotProductDistance(u, absl::MakeSpan(neighbors), *float_dataset);
    }
  } else if (use_extra_precision_rerank && m > 0) {
    ABSL_CHECK_OK(ComputeExtraPrecisionDistances(points, quantizer, u,
                                                 absl::MakeSpan(neighbors)));
  }

  if (max_distance < std::numeric_limits<float>::infinity()) {
    std::erase_if(neighbors, [max_distance](const DistanceAndId& neighbor) {
      return neighbor.distance > max_distance;
    });
  }

  if (should_rerank && !neighbors.empty()) {
    // Select and sort the best `k` neighbors as packed keys, which is faster
    // than sorting `DistanceAndId`s. The 4-bit keys in `candidate_keys` are no
    // longer needed, so their storage is reused.
    const size_t remaining = neighbors.size();
    for (size_t j = 0; j < remaining; ++j) {
      candidate_keys[j] =
          MakeCandidateKey(neighbors[j].distance, neighbors[j].id);
    }
    const size_t num_kept = std::min<size_t>(remaining, k);
    hwy::VQPartialSort(candidate_keys.data(), remaining, num_kept,
                       hwy::SortAscending());
    neighbors.resize(num_kept);
    for (size_t j = 0; j < num_kept; ++j) {
      neighbors[j] = DistanceAndId{
          .distance = CandidateKeyDistance(candidate_keys[j]),
          .id = CandidateKeyId(candidate_keys[j]),
      };
    }
  }
}

absl::Status ValidatePipnnKnnArgs(const TurboQuantDatasetSoA& points,
                                  const PipnnConfig& pipnn_config, int k,
                                  int overretrieve_factor,
                                  const SpanDataset* float_dataset,
                                  absl::Span<const float> max_distances) {
  if (k <= 0) {
    return absl::InvalidArgumentError("k must be positive.");
  }
  if (overretrieve_factor < 1) {
    return absl::InvalidArgumentError(
        "overretrieve_factor must be at least 1.");
  }
  ABSL_RETURN_IF_ERROR(ValidatePipnnPartitioningConfig(pipnn_config));
  if (float_dataset != nullptr) {
    if (static_cast<size_t>(float_dataset->size()) != points.num_datapoints()) {
      return absl::InvalidArgumentError(
          "float_dataset size must match points.num_datapoints().");
    }
    if (float_dataset->coordinate_type() != CoordinateType::kFloat) {
      return absl::InvalidArgumentError(
          "float_dataset must have coordinate_type == kFloat.");
    }
  }
  if (!max_distances.empty() &&
      max_distances.size() != points.num_datapoints()) {
    return absl::InvalidArgumentError(
        "max_distances size must match points.num_datapoints().");
  }
  return absl::OkStatus();
}

struct CandidateBuffers {
  CandidateBuffers() : locks(kNumStripedLocks) {}

  // Makes room for `num_nodes` nodes with `capacity_per_node` candidates each
  // and clears their state.
  void Reset(size_t num_nodes, size_t capacity_per_node) {
    // NOMUTANTS -- a buffer that is too small is only caught by sanitizers.
    const size_t num_candidates = num_nodes * capacity_per_node;
    // Larger buffers are allocated only after the old ones are freed.
    if (candidates_capacity < num_candidates) {
      candidates.reset();
      candidates = hwy::AllocateAligned<uint64_t>(num_candidates);
      candidates_capacity = num_candidates;
    }
    if (node_states.size() < num_nodes) {
      node_states = std::vector<NodeReservoirState>();
      node_states = std::vector<NodeReservoirState>(num_nodes);
      return;
    }
    parlay::parallel_for(0, num_nodes, [&](size_t u) {
      node_states[u].threshold_packed.store(
          std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
      node_states[u].size = 0;
    });
  }

  std::vector<StripedLock> locks;
  hwy::AlignedFreeUniquePtr<uint64_t[]> candidates;
  size_t candidates_capacity = 0;
  std::vector<NodeReservoirState> node_states;
};

// The 4-bit distances used for leaf scoring can only be compared with
// `max_distances` if they are the final distances, or if they are reranked
// with extra-precision distances on normalized points. In the second case,
// the 4-bit distance of two unit vectors deviates from their extra-precision
// distance with a standard deviation of about sqrt(2 * k4BitDistortion /
// dimensionality) for dot product and twice that for squared L2, and we keep
// candidates up to `kLeafBoundSigmas` standard deviations above the bound.
// Returns the slack to add to `max_distances`, or `std::nullopt` if the
// distances cannot be compared.
std::optional<float> LeafThresholdSlack(const TurboQuantDatasetSoA& points,
                                        const TurboQuantCodec& quantizer,
                                        const SpanDataset* float_dataset) {
  if (float_dataset != nullptr) return std::nullopt;
  // NOMUTANTS -- without the thresholds, the same neighbors are found slower.
  if (points.extra_bits_per_dim() == 0) return 0.0f;
  if (!points.normalized_datapoints()) return std::nullopt;
  constexpr float kLeafBoundSigmas = 3.5f;
  const bool is_l2 =
      quantizer.metric() == TurboQuantDistanceMetric::kSquaredL2Distance;
  return kLeafBoundSigmas * (is_l2 ? 2.0f : 1.0f) *
         std::sqrt(2.0f * turboquant_codebooks::k4BitDistortion /
                   static_cast<float>(points.dimensionality()));
}

// Builds the neighbors of one chunk of nodes at a time: `StartChunk` makes room
// for the candidates of the chunk's nodes in `buffers`, `AddLeaf` collects
// them, and `EmitChunk` reranks and emits them. An unchunked build is a single
// chunk with all nodes.
class KnnChunkBuilder {
 public:
  KnnChunkBuilder(const TurboQuantDatasetSoA& points,
                  const TurboQuantCodec& quantizer,
                  const SpanDataset* float_dataset, int k,
                  int overretrieve_factor,
                  absl::Span<const float> max_distances, bool chunked,
                  bool skip_empty, const std::function<bool()>& is_cancelled,
                  AddNeighborsCallback add_neighbors, CandidateBuffers& buffers)
      : points_(points),
        quantizer_(quantizer),
        float_dataset_(float_dataset),
        k_(k),
        chunked_(chunked),
        skip_empty_(skip_empty),
        is_cancelled_(is_cancelled),
        add_neighbors_(add_neighbors),
        buffers_(buffers),
        leaf_threshold_slack_(
            LeafThresholdSlack(points, quantizer, float_dataset)) {
    const bool should_rerank =
        float_dataset != nullptr || points.extra_bits_per_dim() > 0;
    // NOMUTANTS -- exact-by-1 overretrieval count is a heuristic knob.
    max_candidates_ = should_rerank
                          ? static_cast<size_t>(overretrieve_factor) * k
                          : static_cast<size_t>(k);
    // NOMUTANTS -- compaction slack only affects compaction frequency.
    const size_t slack = std::min<size_t>(
        max_candidates_, std::max<size_t>(4, max_candidates_ / 4));
    capacity_per_node_ = max_candidates_ + slack;
    if (chunked) {
      tightened_bounds_.assign(points.num_datapoints(),
                               std::numeric_limits<float>::infinity());
      if (!max_distances.empty()) {
        absl::c_copy(max_distances, tightened_bounds_.begin());
      }
    }
    bounds_ = chunked ? absl::MakeConstSpan(tightened_bounds_) : max_distances;
  }

  KnnChunkBuilder(const KnnChunkBuilder&) = delete;
  KnnChunkBuilder& operator=(const KnnChunkBuilder&) = delete;

  // Sizes `buffers` for up to `num_nodes` nodes so later chunks do not
  // reallocate them.
  void Reserve(size_t num_nodes) {
    // NOMUTANTS -- otherwise, the chunks grow the buffers as needed.
    buffers_.Reset(num_nodes, capacity_per_node_);
  }

  // Starts a chunk with `nodes`, with node `u` in slot `node_to_slot[u]`. With
  // empty spans, the chunk holds all nodes, with node `u` in slot `u`.
  void StartChunk(absl::Span<const GingerNodeId> nodes,
                  absl::Span<const uint32_t> node_to_slot) {
    chunk_nodes_ = nodes;
    node_to_slot_ = node_to_slot;
    num_slots_ = nodes.empty() ? points_.num_datapoints() : nodes.size();
    buffers_.Reset(num_slots_, capacity_per_node_);
    if (bounds_.empty() || !leaf_threshold_slack_.has_value()) return;
    // NOMUTANTS -- without the thresholds, the same neighbors are found slower.
    parlay::parallel_for(0, num_slots_, [&](size_t s) {
      const GingerNodeId u = NodeAt(chunk_nodes_, s);
      const float bound = bounds_[u] + *leaf_threshold_slack_;
      if (bound < std::numeric_limits<float>::infinity()) {
        // The largest id keeps all candidates at exactly the bound.
        buffers_.node_states[s].threshold_packed.store(
            MakeCandidateKey(bound, GingerNodeId{-1}),
            std::memory_order_relaxed);
      }
    });
  }

  // Adds the candidates found in `leaf`. Safe to call concurrently.
  void AddLeaf(absl::Span<const GingerNodeId> leaf) {
    ProcessLeaf(points_, leaf, node_to_slot_, max_candidates_,
                capacity_per_node_, buffers_.candidates.get(),
                absl::MakeSpan(buffers_.node_states),
                absl::MakeSpan(buffers_.locks));
  }

  // Reranks the candidates of the chunk's nodes and emits their neighbors.
  absl::Status EmitChunk() {
    ABSL_RETURN_IF_ERROR(CheckCancelled(is_cancelled_));
    const absl::Time rerank_start = absl::Now();
    // Set once the build is cancelled or a callback fails, so that the
    // remaining nodes are skipped.
    std::atomic<bool> stopped = false;
    absl::Status chunk_status =
        parallel_for_with_status(0, num_slots_, [&](size_t s) -> absl::Status {
          if (stopped.load(std::memory_order_relaxed)) return absl::OkStatus();
          if (is_cancelled_()) {
            stopped.store(true, std::memory_order_relaxed);
            return absl::CancelledError();
          }
          const GingerNodeId u = NodeAt(chunk_nodes_, s);
          const absl::Span<uint64_t> candidate_keys =
              absl::MakeSpan(buffers_.candidates.get() + s * capacity_per_node_,
                             buffers_.node_states[s].size);
          thread_local std::vector<DistanceAndId> neighbors;
          DeduplicateAndRerank(
              points_, quantizer_, float_dataset_, k_, max_candidates_, u,
              bounds_.empty() ? std::numeric_limits<float>::infinity()
                              : bounds_[u],
              candidate_keys, neighbors);
          if (chunked_ && neighbors.size() == static_cast<size_t>(k_)) {
            tightened_bounds_[u] =
                std::min(tightened_bounds_[u], neighbors.back().distance);
          }
          if (skip_empty_ && neighbors.empty()) return absl::OkStatus();
          absl::Status status = add_neighbors_(u, neighbors);
          if (!status.ok()) stopped.store(true, std::memory_order_relaxed);
          return status;
        });
    rerank_time_ += absl::Now() - rerank_start;
    return chunk_status;
  }

  // The total time spent in `EmitChunk`.
  absl::Duration rerank_time() const { return rerank_time_; }

 private:
  const TurboQuantDatasetSoA& points_;
  const TurboQuantCodec& quantizer_;
  const SpanDataset* float_dataset_;
  int k_;
  bool chunked_;
  bool skip_empty_;
  const std::function<bool()>& is_cancelled_;
  AddNeighborsCallback add_neighbors_;
  CandidateBuffers& buffers_;
  std::optional<float> leaf_threshold_slack_;
  size_t max_candidates_ = 0;
  size_t capacity_per_node_ = 0;
  // Only used by a chunked build.
  std::vector<float> tightened_bounds_;
  absl::Span<const float> bounds_;
  // The current chunk; see `StartChunk`.
  absl::Span<const GingerNodeId> chunk_nodes_;
  absl::Span<const uint32_t> node_to_slot_;
  size_t num_slots_ = 0;
  absl::Duration rerank_time_;
};

}  // namespace

struct PipnnKnnWorkspace::Impl {
  CandidateBuffers buffers;
};

PipnnKnnWorkspace::PipnnKnnWorkspace() : impl_(std::make_unique<Impl>()) {}
PipnnKnnWorkspace::~PipnnKnnWorkspace() = default;

absl::Status BuildPipnnKnnGraph(const TurboQuantDatasetSoA& points,
                                const TurboQuantCodec& quantizer,
                                const PipnnConfig& pipnn_config, int k,
                                int overretrieve_factor,
                                AddNeighborsCallback add_neighbors,
                                const PipnnKnnOptions& options) {
  ginger::internal::ParallelSchedulerReference scheduler;
  const SpanDataset* float_dataset = options.float_dataset;
  const absl::Span<const float> max_distances = options.max_distances;
  ABSL_RETURN_IF_ERROR(ValidatePipnnKnnArgs(points, pipnn_config, k,
                                            overretrieve_factor, float_dataset,
                                            max_distances));
  const std::function<bool()> cancel_fn = options.is_cancelled != nullptr
                                              ? options.is_cancelled
                                              : []() { return false; };
  ABSL_RETURN_IF_ERROR(CheckCancelled(cancel_fn));
  const size_t num_nodes = points.num_datapoints();
  if (num_nodes == 0) {
    return absl::OkStatus();
  }

  const absl::Time total_start = absl::Now();
  if (pipnn_config.print_stats()) {
    ABSL_LOG(INFO) << "Building PiPNN k-NN graph for " << num_nodes
                   << " points with k=" << k
                   << ", overretrieve_factor=" << overretrieve_factor
                   << ", num_passes=" << pipnn_config.num_passes()
                   << ", max_leaf_size=" << pipnn_config.max_leaf_size() << ".";
  }

  std::optional<PipnnKnnWorkspace> local_workspace;
  // NOMUTANTS -- a temporary workspace gives the same graph.
  PipnnKnnWorkspace::Impl& workspace = options.workspace != nullptr
                                           ? *options.workspace->impl_
                                           : *local_workspace.emplace().impl_;
  const size_t max_chunk_points = options.max_chunk_points;
  const bool chunked =
      max_chunk_points > 0 && num_nodes > max_chunk_points &&
      num_nodes > static_cast<size_t>(pipnn_config.max_leaf_size());

  KnnChunkBuilder builder(points, quantizer, float_dataset, k,
                          overretrieve_factor, max_distances, chunked,
                          /*skip_empty=*/max_chunk_points > 0, cancel_fn,
                          add_neighbors, workspace.buffers);
  auto on_leaf = [&](absl::Span<const GingerNodeId> leaf) {
    builder.AddLeaf(leaf);
  };

  if (chunked) {
    builder.Reserve(
        std::max<size_t>(max_chunk_points, pipnn_config.max_leaf_size()));
  } else {
    builder.StartChunk(/*nodes=*/{}, /*node_to_slot=*/{});
  }

  for (int pass = 0; pass < pipnn_config.num_passes(); ++pass) {
    const absl::Time pass_start = absl::Now();
    if (chunked) {
      ABSL_RETURN_IF_ERROR(PartitionPointsIntoChunks(
          points, quantizer, pipnn_config, pass, max_chunk_points,
          [&](absl::Span<const GingerNodeId> nodes,
              absl::Span<const uint32_t> node_to_slot) {
            builder.StartChunk(nodes, node_to_slot);
          },
          on_leaf, [&]() { return builder.EmitChunk(); }, cancel_fn));
    } else {
      ABSL_RETURN_IF_ERROR(
          PartitionPointsIntoLeaves(points, quantizer, pipnn_config, pass,
                                    on_leaf, {.is_cancelled = cancel_fn}));
    }
    if (pipnn_config.print_stats()) {
      ABSL_LOG(INFO) << "PiPNN k-NN pass " << pass << " finished in "
                     << absl::Now() - pass_start;
    }
  }

  if (!chunked) {
    ABSL_RETURN_IF_ERROR(builder.EmitChunk());
  }

  if (pipnn_config.print_stats()) {
    ABSL_LOG(INFO) << "PiPNN k-NN deduplication and reranking finished in "
                   << builder.rerank_time();
    ABSL_LOG(INFO) << "PiPNN k-NN graph build finished in "
                   << absl::Now() - total_start;
  }

  return absl::OkStatus();
}

}  // namespace ginger
