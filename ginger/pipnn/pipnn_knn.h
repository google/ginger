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

#ifndef GINGER_PIPNN_PIPNN_KNN_H_
#define GINGER_PIPNN_PIPNN_KNN_H_

#include <cstddef>
#include <functional>
#include <memory>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "ginger/dataset.h"
#include "ginger/pipnn/config.pb.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/types.h"

namespace ginger {

// Callback invoked once per node `u` in `[0, points.num_datapoints())` with up
// to `k` nearest neighbors sorted ascending by distance (with no self-loops or
// duplicates). Invoked concurrently from worker threads, but never concurrently
// for the same node; must be thread-safe.
// The neighbors are only valid during the call. If the callback returns an
// error, the build stops and returns it.
//
// With `PipnnKnnOptions::max_chunk_points`, a node's neighbors can instead
// arrive in several calls; see there.
using AddNeighborsCallback = absl::FunctionRef<absl::Status(
    GingerNodeId, absl::Span<const DistanceAndId>)>;

struct PipnnKnnOptions;

// A good default for the `overretrieve_factor` of `BuildPipnnKnnGraph` when
// candidates are reranked.
inline constexpr int kDefaultPipnnKnnOverretrieveFactor = 2;

// Candidate buffers that `BuildPipnnKnnGraph` keeps between calls, so that
// building many graphs one after another does not reallocate them each time.
// Must not be used by concurrent calls.
class PipnnKnnWorkspace {
 public:
  PipnnKnnWorkspace();
  ~PipnnKnnWorkspace();
  PipnnKnnWorkspace(const PipnnKnnWorkspace&) = delete;
  PipnnKnnWorkspace& operator=(const PipnnKnnWorkspace&) = delete;

 private:
  friend absl::Status BuildPipnnKnnGraph(const TurboQuantDatasetSoA& points,
                                         const TurboQuantCodec& quantizer,
                                         const PipnnConfig& pipnn_config, int k,
                                         int overretrieve_factor,
                                         AddNeighborsCallback add_neighbors,
                                         const PipnnKnnOptions& options);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct PipnnKnnOptions {
  // If non-null, candidates are reranked using exact float distances.
  const SpanDataset* float_dataset = nullptr;
  // If non-null, the build stops with a cancelled error once this returns true.
  std::function<bool()> is_cancelled = nullptr;
  // If non-empty, must have one entry per point. Node `u` only gets neighbors
  // with a distance of at most `max_distances[u]`. On normalized datasets
  // without float reranking, the bounds are also used to drop candidates early
  // during leaf scoring.
  absl::Span<const float> max_distances;
  // If non-null, the build uses the buffers of this workspace.
  PipnnKnnWorkspace* workspace = nullptr;
  // If positive, `add_neighbors` is only called for nodes with neighbors, and
  // the candidate buffers hold at most
  // `max(max_chunk_points, pipnn_config.max_leaf_size())` points. Larger
  // datasets are built in chunks, and `add_neighbors` is then called once per
  // chunk that found neighbors for a node, so the caller must merge the calls
  // of a node and drop duplicate ids.
  size_t max_chunk_points = 0;
};

// Builds a directed approximate k-NN graph using PiPNN recursive leaf
// partitioning and all-to-all comparisons within each leaf (via
// `ManyToManyTurboQuantTopK`).
//
// Each node retains up to `max_candidates = overretrieve_factor * k` candidate
// neighbors across `pipnn_config.num_passes()` partitioning passes when
// reranking is enabled (`k` when no reranking is used):
// - If `options.float_dataset != nullptr`, the retained candidates are reranked
//   using exact float distances (`SquaredL2Distance` or `DotProductDistance`)
//   before selecting the top `k`.
// - Otherwise, if `points.extra_bits_per_dim() > 0`, the retained 4-bit
//   candidates are reranked using TurboQuant 4+k-bit (e.g., 7-bit)
//   extra-precision distances.
// - Otherwise, the top `k` 4-bit quantized candidates and distances are emitted
//   directly.
//
// Only the partitioning fields of `pipnn_config` (`max_leaf_size`,
// `min_leaf_size`, `num_passes`, `leader_selection`, and `seed`) and
// `print_stats` are used; all other fields (`max_degree`, `prune_config`,
// `hash_prune`, `robust_prune_on_the_fly`, and `phased_build`) are ignored.
// Invalid partitioning fields are rejected, as in `BuildPipnnIndex`.
absl::Status BuildPipnnKnnGraph(const TurboQuantDatasetSoA& points,
                                const TurboQuantCodec& quantizer,
                                const PipnnConfig& pipnn_config, int k,
                                int overretrieve_factor,
                                AddNeighborsCallback add_neighbors,
                                const PipnnKnnOptions& options);

}  // namespace ginger

#endif  // GINGER_PIPNN_PIPNN_KNN_H_
