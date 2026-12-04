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

#include "ginger/turboquant/chamfer/chamfer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "ginger/internal/gunit_support.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "ginger/turboquant/chamfer/point_cloud_query.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/many_to_many/index_subset.h"
#include "ginger/turboquant/query/query.h"
#include "ginger/turboquant/types/distance_metric.h"
#include "ginger/types.h"

namespace ginger {
namespace {

using ::ginger::IndexSubset;
using ::ginger::TurboQuantCodec;
using ::ginger::TurboQuantDatasetSoA;
using ::ginger::TurboQuantQuery;

std::vector<float> GenerateEmbeddings(size_t count, size_t dim,
                                      float scale = 1.0f, int seed = 42) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> data(count * dim);
  for (float& val : data) val = dist(gen);
  return data;
}

TurboQuantDatasetSoA Quantize(const std::vector<float>& data, size_t dim,
                              const TurboQuantCodec& tq) {
  if (data.empty()) {
    auto empty_ds = TurboQuantDatasetSoA::Create(tq, 0);
    ABSL_CHECK_OK(empty_ds.status());
    return *std::move(empty_ds);
  }
  std::vector<absl::Span<const float>> spans;
  for (size_t i = 0; i < data.size() / dim; ++i) {
    spans.push_back(absl::MakeConstSpan(data).subspan(i * dim, dim));
  }
  auto ds = TurboQuantDatasetSoA::Create(tq, spans);
  ABSL_CHECK_OK(ds.status());
  return *std::move(ds);
}

std::vector<float> ComputeReferenceMatrix(
    const TurboQuantDatasetSoA& queries_tq, const TurboQuantDatasetSoA& docs_tq,
    const TurboQuantCodec& tq, absl::Span<const int> qi = {},
    absl::Span<const int> di = {}) {
  size_t nq = qi.empty() ? queries_tq.num_datapoints() : qi.size();
  size_t nd = di.empty() ? docs_tq.num_datapoints() : di.size();
  std::vector<int32_t> eff_di(nd);
  if (di.empty()) {
    std::iota(eff_di.begin(), eff_di.end(), 0);
  } else {
    for (size_t i = 0; i < nd; ++i) eff_di[i] = di[i];
  }

  std::vector<float> ref(nq * nd);
  for (size_t q = 0; q < nq; ++q) {
    auto query = TurboQuantQuery::CreateFromQuantizedDataPoint(
        tq, queries_tq.DataPointView(qi.empty() ? q : qi[q]));
    ABSL_CHECK_OK(query.status());
    ABSL_CHECK_OK(
        docs_tq.ComputeDistances(*query, absl::MakeSpan(eff_di),
                                 absl::MakeSpan(ref).subspan(q * nd, nd)));
  }
  return ref;
}

class ChamferSimilarityTest : public ::testing::Test {
 protected:
  void VerifyChamfer(int nq, int nd, int dim, int seed,
                     absl::Span<const int> qi = {}, float scale = 1.0f,
                     float tol = 1e-3f) {
    TurboQuantCodec tq(dim, seed);
    auto q_tq = Quantize(GenerateEmbeddings(nq, dim, scale, 1), dim, tq);
    auto d_tq = Quantize(GenerateEmbeddings(nd, dim, scale, 2), dim, tq);

    ASSERT_OK_AND_ASSIGN(auto query_pc,
                         TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                             q_tq, qi.empty() ? IndexSubset::Contiguous(0, nq)
                                              : IndexSubset::Gathered(qi)));

    std::vector<DistanceAndId> neighbors = {{-1.0f, 0}};
    TurboQuantChamferDataset dataset(d_tq, {0, static_cast<size_t>(nd)});
    dataset.ChamferDistance(query_pc, absl::MakeSpan(neighbors));

    const GingerNodeId kDoc0[1] = {0};
    float bidi_q2d[1] = {-1.0f};
    float bidi_d2q[1] = {-1.0f};
    float q2d_only[1] = {-1.0f};
    float d2q_only[1] = {-1.0f};
    dataset.ChamferDistance(query_pc, kDoc0, bidi_q2d, bidi_d2q);
    dataset.ChamferDistance(query_pc, kDoc0, q2d_only, {});
    dataset.ChamferDistance(query_pc, kDoc0, {}, d2q_only);

    std::vector<float> ref = ComputeReferenceMatrix(q_tq, d_tq, tq, qi);
    const size_t aq = qi.empty() ? nq : qi.size();
    float expected_q2d_sum = 0.0f;
    for (size_t q = 0; q < aq; ++q) {
      float min_dist = ref[q * nd];
      for (int d = 1; d < nd; ++d) {
        min_dist = std::min(min_dist, ref[q * nd + d]);
      }
      expected_q2d_sum += min_dist;
    }
    float expected_d2q_sum = 0.0f;
    if (aq > 0) {
      for (int d = 0; d < nd; ++d) {
        float min_dist = ref[d];
        for (size_t q = 1; q < aq; ++q) {
          min_dist = std::min(min_dist, ref[q * nd + d]);
        }
        expected_d2q_sum += min_dist;
      }
    }
    const float expected_q2d =
        (aq == 0 || nd == 0) ? 0.0f : expected_q2d_sum / static_cast<float>(aq);
    const float expected_d2q =
        (aq == 0 || nd == 0) ? 0.0f : expected_d2q_sum / static_cast<float>(nd);
    EXPECT_FLOAT_EQ(neighbors[0].distance, q2d_only[0]);
    EXPECT_FLOAT_EQ(q2d_only[0], bidi_q2d[0]);
    EXPECT_FLOAT_EQ(d2q_only[0], bidi_d2q[0]);
    EXPECT_NEAR(bidi_q2d[0], expected_q2d, tol);
    EXPECT_NEAR(bidi_d2q[0], expected_d2q, tol);
  }
};

TEST_F(ChamferSimilarityTest, ConformanceStandardConfigurations) {
  const std::vector<std::pair<int, int>> batch_configs = {
      {1, 1}, {4, 16}, {8, 32}, {16, 64}, {32, 128}};
  for (int dim : {128, 256, 512}) {
    for (const auto& [num_queries, num_docs] : batch_configs) {
      SCOPED_TRACE(
          absl::StrCat("Dim: ", dim, ", Shape: ", num_queries, "x", num_docs));
      VerifyChamfer(num_queries, num_docs, dim, 2001 + dim + num_queries);
    }
  }
}

TEST_F(ChamferSimilarityTest, NonPowerOfTwoEmbeddings) {
  for (int dim : {32, 48, 96, 160}) {
    SCOPED_TRACE(absl::StrCat("Dim: ", dim));
    VerifyChamfer(9, 27, dim, 2002);
  }
}

TEST_F(ChamferSimilarityTest, IndexedSubsetsSparseSelection) {
  VerifyChamfer(32, 128, 256, 2003, {1, 3, 7, 15, 31});
}

TEST_F(ChamferSimilarityTest, IndexedSubsetsInvertedOrdering) {
  std::vector<int> q_reverse(8);
  for (int i = 0; i < 8; ++i) q_reverse[i] = 7 - i;
  VerifyChamfer(8, 32, 128, 2004, q_reverse);
}

TEST_F(ChamferSimilarityTest, ExtremeCoordinateMagnitudes) {
  VerifyChamfer(8, 32, 128, 2005, {}, 100.0f, 1e-1f);
}

TEST_F(ChamferSimilarityTest, AsymmetricAndNonStandardShapes) {
  const std::vector<std::pair<int, int>> shapes = {
      {1, 1000}, {1000, 1}, {17, 65}, {15, 63}, {31, 127}, {7, 23}};
  for (const auto& [num_queries, num_docs] : shapes) {
    SCOPED_TRACE(absl::StrCat("Shape: ", num_queries, "x", num_docs));
    VerifyChamfer(num_queries, num_docs, 128, 2006 + num_queries + num_docs);
  }
}

TEST_F(ChamferSimilarityTest, AsymmetricBatchManyQueries) {
  VerifyChamfer(6, 4, 256, 3001, {}, 1.0f, 1e-3f);
}

TEST_F(ChamferSimilarityTest, AsymmetricBatchManyDocs) {
  VerifyChamfer(4, 10, 256, 3002, {}, 1.0f, 1e-3f);
}

TEST_F(ChamferSimilarityTest, HighDimensionalityVectors) {
  VerifyChamfer(6, 10, 512, 3003, {}, 1.0f, 1e-3f);
}

TEST_F(ChamferSimilarityTest, IndexedLargeDataset) {
  std::vector<int> qi = {0, 1, 2, 3, 4, 5, 6, 7};
  VerifyChamfer(16, 64, 128, 3004, qi, 1.0f, 1e-3f);
}

TEST_F(ChamferSimilarityTest, IndexedSubsetsLargeSelection) {
  std::vector<int> query_subset;
  for (int i = 0; i < 30; ++i) query_subset.push_back(i * 2);
  VerifyChamfer(64, 256, 128, 2007, query_subset, 1.0f, 1e-3f);
}

TEST_F(ChamferSimilarityTest, IntervalSubsets) {
  std::vector<int> query_indices;
  for (int i = 0; i < 5; ++i) query_indices.push_back(i);
  for (int i = 10; i < 20; ++i) query_indices.push_back(i);
  VerifyChamfer(64, 256, 128, 2008, query_indices, 1.0f, 1e-3f);
}

TEST_F(ChamferSimilarityTest, EmptyInputs) {
  const int dim = 128;
  TurboQuantCodec tq(dim, /*seed=*/4001);
  auto q_tq = Quantize(GenerateEmbeddings(4, dim, 1.0f, 1), dim, tq);
  auto d_tq = Quantize(GenerateEmbeddings(16, dim, 1.0f, 2), dim, tq);
  auto empty_data = Quantize({}, dim, tq);

  ASSERT_OK_AND_ASSIGN(
      auto valid_query,
      TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
          q_tq, IndexSubset::Contiguous(0, q_tq.num_datapoints())));
  ASSERT_OK_AND_ASSIGN(auto empty_query,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_tq, IndexSubset::Contiguous(0, 0)));

  std::vector<DistanceAndId> neighbors(1);
  neighbors[0].id = 0;

  TurboQuantChamferDataset valid_dataset(d_tq, {0, 16});
  valid_dataset.ChamferDistance(empty_query, absl::MakeSpan(neighbors));
  EXPECT_EQ(neighbors[0].distance, 0.0f);

  valid_dataset.ChamferDistance(valid_query, {});

  TurboQuantChamferDataset empty_doc_dataset(empty_data, {0, 0});
  empty_doc_dataset.ChamferDistance(valid_query, absl::MakeSpan(neighbors));
  EXPECT_EQ(neighbors[0].distance, 0.0f);
}

TEST_F(ChamferSimilarityTest, OneToManyBatchConformance) {
  const int dim = 128;
  const int nq = 8;
  TurboQuantCodec tq(dim, 2026);
  auto q_tq = Quantize(GenerateEmbeddings(nq, dim, 1.0f, 10), dim, tq);
  ASSERT_OK_AND_ASSIGN(auto query_pc,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_tq, IndexSubset::Contiguous(0, nq)));

  // Generate 5 documents with varying token lengths (4, 15, 32, 7, 23).
  const std::vector<int> doc_lengths = {4, 15, 32, 7, 23};
  const int total_tokens =
      std::accumulate(doc_lengths.begin(), doc_lengths.end(), 0);
  auto d_tq =
      Quantize(GenerateEmbeddings(total_tokens, dim, 1.0f, 20), dim, tq);

  std::vector<size_t> doc_offsets;
  doc_offsets.push_back(0);
  for (int len : doc_lengths) {
    doc_offsets.push_back(doc_offsets.back() + len);
  }

  std::vector<DistanceAndId> neighbors = {{0.0f, 4}, {0.0f, 2}, {0.0f, 0}};

  TurboQuantChamferDataset tq_dataset(d_tq, doc_offsets);
  tq_dataset.ChamferDistance(query_pc, absl::MakeSpan(neighbors));

  const float inv_nq = 1.0f / static_cast<float>(nq);
  for (size_t i = 0; i < neighbors.size(); ++i) {
    const GingerNodeId doc_id = neighbors[i].id;
    const size_t start = doc_offsets[doc_id];
    const size_t len = doc_offsets[doc_id + 1] - start;
    EXPECT_EQ(tq_dataset.num_tokens(doc_id), len);

    std::vector<int> di(len);
    std::iota(di.begin(), di.end(), start);
    std::vector<float> ref = ComputeReferenceMatrix(q_tq, d_tq, tq, {}, di);
    float expected_sum = 0.0f;
    for (size_t q = 0; q < nq; ++q) {
      float min_dist = ref[q * len];
      for (size_t d = 1; d < len; ++d) {
        min_dist = std::min(min_dist, ref[q * len + d]);
      }
      expected_sum += min_dist;
    }
    EXPECT_NEAR(neighbors[i].distance, expected_sum * inv_nq, 1e-4f);
  }
}

TEST_F(ChamferSimilarityTest, ManyNeighborsBatchingAcrossChunks) {
  const int dim = 128;
  const int nq = 4;
  const size_t num_docs = 600;  // Spans multiple 256-sized batches.
  TurboQuantCodec tq(dim, 3030);
  auto q_tq = Quantize(GenerateEmbeddings(nq, dim, 1.0f, 11), dim, tq);
  ASSERT_OK_AND_ASSIGN(auto query_pc,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_tq, IndexSubset::Contiguous(0, nq)));

  // Each doc has 5 tokens.
  const size_t tokens_per_doc = 5;
  auto d_tq = Quantize(
      GenerateEmbeddings(num_docs * tokens_per_doc, dim, 1.0f, 22), dim, tq);

  std::vector<size_t> doc_offsets;
  doc_offsets.reserve(num_docs + 1);
  for (size_t i = 0; i <= num_docs; ++i) {
    doc_offsets.push_back(i * tokens_per_doc);
  }

  TurboQuantChamferDataset tq_dataset(d_tq, doc_offsets);

  // All 600 docs in one large neighbors call.
  std::vector<DistanceAndId> batched_neighbors(num_docs);
  for (size_t i = 0; i < num_docs; ++i) {
    batched_neighbors[i] = {0.0f, static_cast<GingerNodeId>(i)};
  }
  tq_dataset.ChamferDistance(query_pc, absl::MakeSpan(batched_neighbors));

  // Compare against individual single-neighbor calls.
  for (size_t i = 0; i < num_docs; i += 37) {
    std::vector<DistanceAndId> single_neighbor = {
        {0.0f, static_cast<GingerNodeId>(i)}};
    tq_dataset.ChamferDistance(query_pc, absl::MakeSpan(single_neighbor));
    EXPECT_FLOAT_EQ(batched_neighbors[i].distance, single_neighbor[0].distance);
  }
}

TEST_F(ChamferSimilarityTest, MultiDimPanelAndChunkBoundaries) {
  for (int dim : {64, 128, 256, 512, 1024, 1280}) {
    for (int nq : {16, 32, 37}) {
      for (int nd : {19, 32, 47, 65, 97}) {
        SCOPED_TRACE(absl::StrCat("dim=", dim, " nq=", nq, " nd=", nd));
        VerifyChamfer(nq, nd, dim, 5000 + dim + 17 * nq + nd);
      }
    }
  }
  // Long documents spanning multiple 512 KiB chunks, both exact and partial.
  for (int nq : {17, 32, 37}) {
    VerifyChamfer(nq, 2049, 256, 6100 + nq);
    VerifyChamfer(nq, 1050, 512, 6200 + nq);
    VerifyChamfer(nq, 512, 1024, 6300 + nq);
    VerifyChamfer(nq, 600, 1024, 6400 + nq);
  }
}

TEST_F(ChamferSimilarityTest, BidirectionalEdgeCasesAndLargeBatches) {
  constexpr int kDim = 128;
  TurboQuantCodec tq(kDim, 7100);

  // Antipodal query (+1) and document (-1) points produce strictly positive
  // distances, verifying that padded trailing query slots never clamp d2q to 0.
  for (int nq : {1, 2, 3, 5, 15, 17, 33}) {
    for (int nd : {1, 7, 15, 17, 33}) {
      SCOPED_TRACE(absl::StrCat("antipodal nq=", nq, " nd=", nd));
      const std::vector<float> q_pos(nq * kDim, 1.0f);
      const std::vector<float> d_neg(nd * kDim, -1.0f);
      auto q_tq = Quantize(q_pos, kDim, tq);
      auto d_tq = Quantize(d_neg, kDim, tq);
      ASSERT_OK_AND_ASSIGN(
          auto q_pc, TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                         q_tq, IndexSubset::Contiguous(0, nq)));
      TurboQuantChamferDataset ds(d_tq, {0, static_cast<size_t>(nd)});
      const GingerNodeId kDoc0[1] = {0};
      float q2d[1] = {0.0f};
      float d2q[1] = {0.0f};
      ds.ChamferDistance(q_pc, kDoc0, q2d, d2q);
      const std::vector<float> ref = ComputeReferenceMatrix(q_tq, d_tq, tq);
      EXPECT_GT(d2q[0], 50.0f);
      EXPECT_NEAR(q2d[0], ref[0], 1e-3f);
      EXPECT_NEAR(d2q[0], ref[0], 1e-3f);
    }
  }

  // Mixed batch (>256 docs) including empty docs across q2d, d2q, and bidi.
  constexpr size_t kNumDocs = 530;
  std::vector<size_t> doc_offsets = {0};
  for (size_t i = 0; i < kNumDocs; ++i) {
    const size_t len = (i % 29 == 0) ? 0 : (1 + (i * 7) % 35);
    doc_offsets.push_back(doc_offsets.back() + len);
  }
  auto q_tq = Quantize(GenerateEmbeddings(19, kDim, 1.0f, 71), kDim, tq);
  auto d_tq = Quantize(GenerateEmbeddings(doc_offsets.back(), kDim, 1.0f, 72),
                       kDim, tq);
  ASSERT_OK_AND_ASSIGN(auto q_pc,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_tq, IndexSubset::Contiguous(0, 19)));
  ASSERT_OK_AND_ASSIGN(auto empty_q,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_tq, IndexSubset::Contiguous(0, 0)));
  TurboQuantChamferDataset ds(d_tq, doc_offsets);

  std::vector<GingerNodeId> ids(kNumDocs);
  std::iota(ids.begin(), ids.end(), 0);
  std::vector<float> q2d(kNumDocs, 9.0f), d2q(kNumDocs, 9.0f);
  std::vector<float> q2d_only(kNumDocs, 9.0f), d2q_only(kNumDocs, 9.0f);

  // Empty-span no-op and empty-query zero fill.
  ds.ChamferDistance(q_pc, ids, {}, {});
  ds.ChamferDistance(empty_q, ids, absl::MakeSpan(q2d), absl::MakeSpan(d2q));
  EXPECT_FLOAT_EQ(q2d.front(), 0.0f);
  EXPECT_FLOAT_EQ(d2q.back(), 0.0f);

  ds.ChamferDistance(q_pc, ids, absl::MakeSpan(q2d), absl::MakeSpan(d2q));
  ds.ChamferDistance(q_pc, ids, absl::MakeSpan(q2d_only), {});
  ds.ChamferDistance(q_pc, ids, {}, absl::MakeSpan(d2q_only));
  for (size_t i = 0; i < kNumDocs; i += 29) {
    EXPECT_FLOAT_EQ(q2d[i], 0.0f);
    EXPECT_FLOAT_EQ(d2q[i], 0.0f);
  }
  for (size_t i = 0; i < kNumDocs; ++i) {
    EXPECT_FLOAT_EQ(q2d_only[i], q2d[i]);
    EXPECT_FLOAT_EQ(d2q_only[i], d2q[i]);
  }
  // Spot-check single-doc symmetry: d2q(Q, D_i) == q2d(D_i, Q).
  for (size_t i : {size_t{1}, size_t{17}, size_t{257}, size_t{529}}) {
    const size_t start = doc_offsets[i];
    const size_t len = doc_offsets[i + 1] - start;
    ASSERT_OK_AND_ASSIGN(auto d_as_q,
                         TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                             d_tq, IndexSubset::Contiguous(start, len)));
    TurboQuantChamferDataset q_as_ds(q_tq, {0, 19});
    const GingerNodeId kDoc0[1] = {0};
    float rev_q2d[1] = {0.0f};
    float rev_d2q[1] = {0.0f};
    q_as_ds.ChamferDistance(d_as_q, kDoc0, rev_q2d, rev_d2q);
    EXPECT_NEAR(d2q[i], rev_q2d[0], 1e-4f);
    EXPECT_NEAR(q2d[i], rev_d2q[0], 1e-4f);
  }
}

std::vector<absl::Span<const float>> MakeRowSpans(
    const std::vector<float>& flat, size_t dim) {
  const size_t count = flat.size() / dim;
  std::vector<absl::Span<const float>> rows;
  rows.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    rows.push_back(absl::MakeConstSpan(flat).subspan(i * dim, dim));
  }
  return rows;
}

TEST(TurboQuantChamferDatasetTest, InPlaceLayoutToggleRoundTripIsBitExact) {
  for (size_t dim : {size_t{63}, size_t{64}, size_t{128}, size_t{256}}) {
    SCOPED_TRACE(absl::StrCat("dim=", dim));
    TurboQuantCodec codec(dim, static_cast<uint32_t>(8100 + dim));

    // Include empty docs, non-multiples of 16, exact multiples of 16, and
    // enough panels (>64) to exercise the parallel transpose/untranspose path.
    std::vector<size_t> doc_lens = {0, 1, 5, 15, 16, 17, 31, 33, 0, 65};
    for (int i = 0; i < 65; ++i) {
      doc_lens.push_back(1 + (i * 7) % 23);
    }
    std::vector<size_t> doc_offsets = {0};
    for (size_t len : doc_lens) {
      doc_offsets.push_back(doc_offsets.back() + len);
    }

    const std::vector<float> flat =
        GenerateEmbeddings(doc_offsets.back(), dim, 1.0f, 8200 + dim);
    const TurboQuantDatasetSoA ref_soa = Quantize(flat, dim, codec);
    TurboQuantChamferDataset ds(ref_soa, doc_offsets);
    ASSERT_TRUE(ds.is_transposed());

    const size_t total_panels = ds.doc_panel_offsets().back();
    ASSERT_GT(total_panels, 64);
    const size_t total_bytes = total_panels * ds.panel_bytes();
    const std::vector<uint8_t> transposed_initial(
        ds.transposed_panels(), ds.transposed_panels() + total_bytes);

    // No-op when already transposed.
    ds.ToTransposed();
    EXPECT_TRUE(ds.is_transposed());
    EXPECT_EQ(std::memcmp(transposed_initial.data(), ds.transposed_panels(),
                          total_bytes),
              0);

    // Toggle to untransposed and verify every valid slot matches `ref_soa` and
    // every padding slot is zeroed.
    ds.ToUntransposed();
    ASSERT_FALSE(ds.is_transposed());
    const TurboQuantDatasetSoA& tokens = ds.AsUntransposedTokens();
    const size_t coded_bytes = ref_soa.num_bytes_per_datapoint();
    const size_t total_slots = total_panels * ds.points_per_panel();
    EXPECT_EQ(tokens.num_datapoints(), total_slots);

    const std::vector<uint8_t> untransposed_first(
        tokens.quantized_data(), tokens.quantized_data() + total_bytes);

    const std::vector<GingerNodeId> valid_slots = ds.ValidTokenSlots();
    const std::vector<GingerNodeId> slot_to_doc = ds.SlotToDocIds();
    EXPECT_EQ(valid_slots.size(), doc_offsets.back());
    EXPECT_EQ(slot_to_doc.size(), total_slots);

    size_t valid_cursor = 0;
    for (GingerNodeId doc_id = 0; doc_id < ds.size(); ++doc_id) {
      const size_t doc_start = doc_offsets[doc_id];
      const size_t doc_len = ds.num_tokens(doc_id);
      const size_t slot_base = ds.doc_slot_offset(doc_id);
      for (size_t t = 0; t < doc_len; ++t) {
        const size_t slot = slot_base + t;
        EXPECT_EQ(valid_slots[valid_cursor++], static_cast<GingerNodeId>(slot));
        EXPECT_EQ(slot_to_doc[slot], doc_id);
        EXPECT_EQ(std::memcmp(tokens.quantized_data() + slot * tokens.stride(),
                              ref_soa.quantized_data() +
                                  (doc_start + t) * ref_soa.stride(),
                              coded_bytes),
                  0);
        EXPECT_FLOAT_EQ(tokens.norm_scaling_factor(slot),
                        ref_soa.norm_scaling_factor(doc_start + t));
      }
      const size_t doc_slots_end =
          ds.doc_panel_offsets()[doc_id + 1] * ds.points_per_panel();
      for (size_t slot = slot_base + doc_len; slot < doc_slots_end; ++slot) {
        EXPECT_EQ(slot_to_doc[slot],
                  TurboQuantChamferDataset::kPaddingSlotDocId);
        EXPECT_FLOAT_EQ(tokens.norm_scaling_factor(slot), 0.0f);
        const uint8_t* pad_row =
            tokens.quantized_data() + slot * tokens.stride();
        for (size_t b = 0; b < tokens.stride(); ++b) {
          EXPECT_EQ(pad_row[b], 0);
        }
      }
    }
    EXPECT_EQ(valid_cursor, valid_slots.size());

    // Verify `AsUntransposedTokens()` works directly with `ComputeDistances`.
    const std::vector<float> q_raw = GenerateEmbeddings(1, dim, 1.0f, 8300);
    ASSERT_OK_AND_ASSIGN(TurboQuantQuery tq_query,
                         TurboQuantQuery::Create(codec, q_raw, false));
    std::vector<float> ref_scores(doc_offsets.back());
    ASSERT_THAT(ref_soa.ComputeAllDatapointsDistances(
                    tq_query, absl::MakeSpan(ref_scores)),
                ::absl_testing::IsOk());
    std::vector<float> slot_scores(valid_slots.size());
    ASSERT_THAT(tokens.ComputeDistances(tq_query, valid_slots,
                                        absl::MakeSpan(slot_scores)),
                ::absl_testing::IsOk());
    for (size_t i = 0; i < ref_scores.size(); ++i) {
      EXPECT_FLOAT_EQ(slot_scores[i], ref_scores[i]);
    }

    // No-op when already untransposed.
    ds.ToUntransposed();
    EXPECT_FALSE(ds.is_transposed());

    // Round-trip back to transposed, then untransposed again: bit-exact.
    ds.ToTransposed();
    ASSERT_TRUE(ds.is_transposed());
    EXPECT_EQ(std::memcmp(transposed_initial.data(), ds.transposed_panels(),
                          total_bytes),
              0);

    ds.ToUntransposed();
    ASSERT_FALSE(ds.is_transposed());
    EXPECT_EQ(
        std::memcmp(untransposed_first.data(),
                    ds.AsUntransposedTokens().quantized_data(), total_bytes),
        0);
  }
}

TEST(TurboQuantChamferDatasetTest, ScopedLayoutGuardRestoresOriginalLayout) {
  constexpr size_t kDim = 128;
  TurboQuantCodec codec(kDim, 8400);
  const std::vector<float> flat = GenerateEmbeddings(25, kDim, 1.0f, 8401);
  const std::vector<absl::Span<const float>> rows = MakeRowSpans(flat, kDim);

  // Starting transposed: restores transposed on scope exit.
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_t,
      TurboQuantChamferDataset::Create(codec, rows, {0, 10, 25},
                                       {.start_transposed = true}));
  ASSERT_TRUE(ds_t.is_transposed());
  {
    TurboQuantChamferDataset::ScopedLayoutGuard guard(
        ds_t, TurboQuantChamferDataset::Layout::kUntransposed);
    EXPECT_FALSE(ds_t.is_transposed());
    EXPECT_EQ(ds_t.AsUntransposedTokens().dimensionality(), kDim);
  }
  EXPECT_TRUE(ds_t.is_transposed());

  // 1-arg guard with manual toggle.
  {
    TurboQuantChamferDataset::ScopedLayoutGuard guard(ds_t);
    ds_t.ToUntransposed();
    EXPECT_FALSE(ds_t.is_transposed());
  }
  EXPECT_TRUE(ds_t.is_transposed());

  // Starting untransposed: restores untransposed on scope exit.
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_u,
      TurboQuantChamferDataset::Create(codec, rows, {0, 10, 25},
                                       {.start_transposed = false}));
  ASSERT_FALSE(ds_u.is_transposed());
  {
    TurboQuantChamferDataset::ScopedLayoutGuard guard(
        ds_u, TurboQuantChamferDataset::Layout::kTransposed);
    EXPECT_TRUE(ds_u.is_transposed());
  }
  EXPECT_FALSE(ds_u.is_transposed());
  {
    TurboQuantChamferDataset::ScopedLayoutGuard guard(ds_u);
    ds_u.ToTransposed();
    EXPECT_TRUE(ds_u.is_transposed());
  }
  EXPECT_FALSE(ds_u.is_transposed());
}

TEST(TurboQuantChamferDatasetTest, DirectCreateMatchesSoAConstruction) {
  constexpr size_t kDim = 128;
  TurboQuantCodec codec(kDim, 8500);
  std::vector<size_t> doc_offsets = {0, 0, 7, 23, 23, 55};
  // Add enough docs to exceed 64 panels and exercise parallel Create.
  for (int i = 0; i < 70; ++i) {
    doc_offsets.push_back(doc_offsets.back() + 17);
  }
  const std::vector<float> flat =
      GenerateEmbeddings(doc_offsets.back(), kDim, 1.0f, 8501);
  const std::vector<absl::Span<const float>> rows = MakeRowSpans(flat, kDim);
  const TurboQuantDatasetSoA ref_soa = Quantize(flat, kDim, codec);

  TurboQuantChamferDataset from_soa(ref_soa, doc_offsets);
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset created_transposed,
      TurboQuantChamferDataset::Create(codec, rows, doc_offsets,
                                       {.start_transposed = true}));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset created_untransposed,
      TurboQuantChamferDataset::Create(codec, rows, doc_offsets,
                                       {.start_transposed = false}));

  EXPECT_TRUE(created_transposed.is_transposed());
  EXPECT_FALSE(created_untransposed.is_transposed());

  const size_t total_panels = from_soa.doc_panel_offsets().back();
  const size_t total_bytes = total_panels * from_soa.panel_bytes();
  EXPECT_EQ(std::memcmp(from_soa.transposed_panels(),
                        created_transposed.transposed_panels(), total_bytes),
            0);

  created_untransposed.ToTransposed();
  EXPECT_EQ(std::memcmp(from_soa.transposed_panels(),
                        created_untransposed.transposed_panels(), total_bytes),
            0);
  for (size_t i = 0; i < total_panels * from_soa.points_per_panel(); ++i) {
    EXPECT_FLOAT_EQ(from_soa.panel_norms()[i],
                    created_transposed.panel_norms()[i]);
    EXPECT_FLOAT_EQ(from_soa.panel_norms()[i],
                    created_untransposed.panel_norms()[i]);
  }

  // Empty docs / empty dataset cases.
  ASSERT_OK_AND_ASSIGN(TurboQuantChamferDataset empty_ds,
                       TurboQuantChamferDataset::Create(codec, {}, {}));
  EXPECT_EQ(empty_ds.size(), 0);
  ASSERT_OK_AND_ASSIGN(TurboQuantChamferDataset all_empty_docs,
                       TurboQuantChamferDataset::Create(codec, {}, {0, 0, 0}));
  EXPECT_EQ(all_empty_docs.size(), 2);

  // Validation failures.
  TurboQuantCodec l2_codec(kDim, 8500,
                           TurboQuantDistanceMetric::kSquaredL2Distance);
  EXPECT_THAT(TurboQuantChamferDataset::Create(l2_codec, rows, doc_offsets),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TurboQuantChamferDataset::Create(codec, rows, {1, rows.size()}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      TurboQuantChamferDataset::Create(codec, rows, {0, 5, 3, rows.size()}),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      TurboQuantChamferDataset::Create(codec, rows, {0, rows.size() - 1}),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TurboQuantChamferDataset::Create(codec, rows, {}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TurboQuantChamferDatasetTest,
     CreateQueryFromDocTransposedUntransposedAndSubsampled) {
  constexpr size_t kDim = 128;
  TurboQuantCodec codec(kDim, 8600);
  const std::vector<size_t> doc_offsets = {0, 0, 5, 22, 60};
  const std::vector<float> flat =
      GenerateEmbeddings(doc_offsets.back(), kDim, 1.0f, 8601);
  const std::vector<absl::Span<const float>> rows = MakeRowSpans(flat, kDim);
  const TurboQuantDatasetSoA ref_soa = Quantize(flat, kDim, codec);

  std::vector<float> raw_weights(doc_offsets.back());
  for (size_t i = 0; i < raw_weights.size(); ++i) {
    raw_weights[i] = static_cast<float>((i % 7) + 1);
  }
  // Make doc 1 (length 5) all-zero weights to test graceful zero handling.
  std::fill(raw_weights.begin() + doc_offsets[1],
            raw_weights.begin() + doc_offsets[2], 0.0f);

  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_t,
      TurboQuantChamferDataset::Create(codec, rows, doc_offsets,
                                       {.start_transposed = true}));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_u,
      TurboQuantChamferDataset::Create(codec, rows, doc_offsets,
                                       {.start_transposed = false}));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_wt,
      TurboQuantChamferDataset::Create(
          codec, rows, doc_offsets,
          {.start_transposed = true, .token_weights = raw_weights}));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_wu,
      TurboQuantChamferDataset::Create(
          codec, rows, doc_offsets,
          {.start_transposed = false, .token_weights = raw_weights}));

  // Invalid args.
  EXPECT_THAT(ds_t.CreateQueryFromDoc(-1),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ds_t.CreateQueryFromDoc(ds_t.size()),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ds_t.CreateQueryFromDoc(2, -1),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Zero-token doc returns valid empty query.
  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery empty_q_t,
                       ds_t.CreateQueryFromDoc(0));
  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery empty_q_u,
                       ds_u.CreateQueryFromDoc(0));
  EXPECT_EQ(empty_q_t.num_tokens(), 0);
  EXPECT_EQ(empty_q_u.num_tokens(), 0);
  EXPECT_FALSE(empty_q_t.has_weights());

  // Compare full and subsampled queries across transposed, untransposed, and
  // direct SoA reference.
  for (GingerNodeId doc_id : {1, 2, 3}) {
    const size_t start = doc_offsets[doc_id];
    const size_t len = doc_offsets[doc_id + 1] - start;
    for (int sub : {0, 1, 3, 7, 100}) {
      SCOPED_TRACE(absl::StrCat("doc=", doc_id, " sub=", sub));
      ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery qt,
                           ds_t.CreateQueryFromDoc(doc_id, sub));
      ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery qu,
                           ds_u.CreateQueryFromDoc(doc_id, sub));

      const size_t expected_k =
          (sub > 0 && static_cast<size_t>(sub) < len) ? sub : len;
      std::vector<int> ref_indices(expected_k);
      for (size_t i = 0; i < expected_k; ++i) {
        ref_indices[i] = static_cast<int>(
            start + (expected_k < len ? (i * len) / expected_k : i));
      }
      ASSERT_OK_AND_ASSIGN(
          TurboQuantPointCloudQuery ref_q,
          TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
              ref_soa, IndexSubset::Gathered(ref_indices)));

      ASSERT_EQ(qt.num_tokens(), expected_k);
      ASSERT_EQ(qu.num_tokens(), expected_k);
      EXPECT_FALSE(qt.has_weights());
      EXPECT_FALSE(qu.has_weights());
      ASSERT_EQ(qt.decoded_dimension(), ref_q.decoded_dimension());
      ASSERT_EQ(qu.decoded_dimension(), ref_q.decoded_dimension());
      const size_t decoded_bytes = expected_k * ref_q.decoded_dimension();
      EXPECT_EQ(
          std::memcmp(qt.decoded_data(), ref_q.decoded_data(), decoded_bytes),
          0);
      EXPECT_EQ(
          std::memcmp(qu.decoded_data(), ref_q.decoded_data(), decoded_bytes),
          0);
      for (size_t i = 0; i < expected_k; ++i) {
        EXPECT_EQ(qt.byte_sums()[i], ref_q.byte_sums()[i]);
        EXPECT_EQ(qu.byte_sums()[i], ref_q.byte_sums()[i]);
        EXPECT_FLOAT_EQ(qt.norm_scaling_factors()[i],
                        ref_q.norm_scaling_factors()[i]);
        EXPECT_FLOAT_EQ(qu.norm_scaling_factors()[i],
                        ref_q.norm_scaling_factors()[i]);
      }

      // Weighted doc propagation & subsampling re-normalization.
      ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery wqt,
                           ds_wt.CreateQueryFromDoc(doc_id, sub));
      ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery wqu,
                           ds_wu.CreateQueryFromDoc(doc_id, sub));
      ASSERT_TRUE(wqt.has_weights());
      ASSERT_TRUE(wqu.has_weights());
      ASSERT_EQ(wqt.token_weights().size(), expected_k);
      ASSERT_EQ(wqu.token_weights().size(), expected_k);

      double wsum = 0.0;
      for (size_t i = 0; i < expected_k; ++i) {
        EXPECT_FLOAT_EQ(wqt.token_weights()[i], wqu.token_weights()[i]);
        wsum += wqt.token_weights()[i];
      }
      if (doc_id == 1) {
        EXPECT_DOUBLE_EQ(wsum, 0.0);
      } else {
        const double full_sum =
            std::accumulate(raw_weights.begin() + start,
                            raw_weights.begin() + start + len, 0.0);
        EXPECT_NEAR(wsum, full_sum, 1e-4 * full_sum);
        double raw_sub_sum = 0.0;
        for (int idx : ref_indices) raw_sub_sum += raw_weights[idx];
        for (size_t i = 0; i < expected_k; ++i) {
          EXPECT_NEAR(wqt.token_weights()[i],
                      raw_weights[ref_indices[i]] * (full_sum / raw_sub_sum),
                      1e-5f * static_cast<float>(full_sum));
        }
      }
    }
  }
}

TEST(TurboQuantChamferDatasetTest, WeightedChamferMatchesBruteForceReference) {
  constexpr size_t kDim = 128;
  TurboQuantCodec codec(kDim, 8700);
  const size_t nq = 11;
  const std::vector<size_t> doc_offsets = {0, 0, 5, 16, 37, 50};
  const std::vector<float> q_raw = GenerateEmbeddings(nq, kDim, 1.0f, 8701);
  const std::vector<float> d_raw =
      GenerateEmbeddings(doc_offsets.back(), kDim, 1.0f, 8702);
  const TurboQuantDatasetSoA q_soa = Quantize(q_raw, kDim, codec);
  const TurboQuantDatasetSoA d_soa = Quantize(d_raw, kDim, codec);

  std::vector<float> q_weights = {0.0f, 3.0f, 1.0f, 0.5f,  4.0f, 2.5f,
                                  0.0f, 1.5f, 2.0f, 0.25f, 5.0f};
  std::vector<float> d_weights(doc_offsets.back(), 0.0f);
  for (size_t i = 0; i < d_weights.size(); ++i) {
    d_weights[i] =
        static_cast<float>((i % 5) + 1) * ((i % 3 == 0) ? 2.0f : 0.5f);
  }
  // Doc 4 (tokens [37, 50)): all-zero weights.
  std::fill(d_weights.begin() + doc_offsets[4],
            d_weights.begin() + doc_offsets[5], 0.0f);

  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q_weighted,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, nq), q_weights));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantPointCloudQuery q_uniform,
      TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
          q_soa, IndexSubset::Contiguous(0, nq), std::vector<float>(nq, 3.5f)));
  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q_unweighted,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, nq)));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantPointCloudQuery q_zeros,
      TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
          q_soa, IndexSubset::Contiguous(0, nq), std::vector<float>(nq, 0.0f)));

  const std::vector<absl::Span<const float>> d_rows = MakeRowSpans(d_raw, kDim);
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_weighted,
      TurboQuantChamferDataset::Create(codec, d_rows, doc_offsets,
                                       {.token_weights = d_weights}));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ds_uniform,
      TurboQuantChamferDataset::Create(
          codec, d_rows, doc_offsets,
          {.token_weights = std::vector<float>(doc_offsets.back(), 2.0f)}));
  TurboQuantChamferDataset ds_unweighted(d_soa, doc_offsets);

  const std::vector<GingerNodeId> doc_ids = {0, 1, 2, 3, 4};
  std::vector<float> q2d(doc_ids.size()), d2q(doc_ids.size());
  std::vector<float> q2d_only(doc_ids.size()), d2q_only(doc_ids.size());
  ds_weighted.ChamferDistance(q_weighted, doc_ids, absl::MakeSpan(q2d),
                              absl::MakeSpan(d2q));
  ds_weighted.ChamferDistance(q_weighted, doc_ids, absl::MakeSpan(q2d_only),
                              {});
  ds_weighted.ChamferDistance(q_weighted, doc_ids, {},
                              absl::MakeSpan(d2q_only));

  for (size_t i = 0; i < doc_ids.size(); ++i) {
    EXPECT_FLOAT_EQ(q2d_only[i], q2d[i]);
    EXPECT_FLOAT_EQ(d2q_only[i], d2q[i]);
    const size_t start = doc_offsets[i];
    const size_t len = doc_offsets[i + 1] - start;
    if (len == 0) {
      EXPECT_FLOAT_EQ(q2d[i], 0.0f);
      EXPECT_FLOAT_EQ(d2q[i], 0.0f);
      continue;
    }
    std::vector<int> di(len);
    std::iota(di.begin(), di.end(), static_cast<int>(start));
    const std::vector<float> ref =
        ComputeReferenceMatrix(q_soa, d_soa, codec, {}, di);

    double expected_q2d = 0.0;
    for (size_t q = 0; q < nq; ++q) {
      float m = ref[q * len];
      for (size_t d = 1; d < len; ++d) m = std::min(m, ref[q * len + d]);
      expected_q2d += static_cast<double>(m) * q_weights[q];
    }
    double expected_d2q = 0.0;
    for (size_t d = 0; d < len; ++d) {
      float m = ref[d];
      for (size_t q = 1; q < nq; ++q) m = std::min(m, ref[q * len + d]);
      expected_d2q += static_cast<double>(m) * d_weights[start + d];
    }
    EXPECT_NEAR(q2d[i], static_cast<float>(expected_q2d), 1e-3f);
    EXPECT_NEAR(d2q[i], static_cast<float>(expected_d2q), 1e-3f);
  }
  // Doc 4 has all-zero weights -> d2q == 0.0f while q2d is non-zero.
  EXPECT_FLOAT_EQ(d2q[4], 0.0f);

  // All-zero query weights -> q2d == 0.0f while d2q still matches unweighted q.
  std::vector<float> zero_q2d(doc_ids.size(), 9.0f);
  std::vector<float> zero_d2q(doc_ids.size(), 9.0f);
  ds_weighted.ChamferDistance(q_zeros, doc_ids, absl::MakeSpan(zero_q2d),
                              absl::MakeSpan(zero_d2q));
  for (size_t i = 0; i < doc_ids.size(); ++i) {
    EXPECT_FLOAT_EQ(zero_q2d[i], 0.0f);
    EXPECT_NEAR(zero_d2q[i], d2q[i], 1e-5f);
  }

  // Uniform weights match unweighted Chamfer.
  std::vector<float> unif_q2d(doc_ids.size()), unif_d2q(doc_ids.size());
  std::vector<float> unw_q2d(doc_ids.size()), unw_d2q(doc_ids.size());
  ds_uniform.ChamferDistance(q_uniform, doc_ids, absl::MakeSpan(unif_q2d),
                             absl::MakeSpan(unif_d2q));
  ds_unweighted.ChamferDistance(q_unweighted, doc_ids, absl::MakeSpan(unw_q2d),
                                absl::MakeSpan(unw_d2q));
  for (size_t i = 0; i < doc_ids.size(); ++i) {
    const float d_len = static_cast<float>(doc_offsets[i + 1] - doc_offsets[i]);
    EXPECT_NEAR(unif_q2d[i], unw_q2d[i] * (3.5f * nq), 1e-3f);
    EXPECT_NEAR(unif_d2q[i], unw_d2q[i] * (2.0f * d_len), 1e-3f);
  }

  // Weight validation errors on both query and dataset.
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();
  EXPECT_THAT(
      TurboQuantPointCloudQuery::Create(codec, q_raw, std::vector<float>{1.0f}),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      TurboQuantPointCloudQuery::Create(codec, {}, std::vector<float>{1.0f}),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  std::vector<float> bad_q_weights(nq, 1.0f);
  bad_q_weights[3] = -0.1f;
  EXPECT_THAT(TurboQuantPointCloudQuery::Create(codec, q_raw, bad_q_weights),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  bad_q_weights[3] = kNaN;
  EXPECT_THAT(TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                  q_soa, IndexSubset::Contiguous(0, nq), bad_q_weights),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  bad_q_weights[3] = kInf;
  EXPECT_THAT(TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                  q_soa, IndexSubset::Contiguous(0, nq), bad_q_weights),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  std::vector<float> bad_d_weights(doc_offsets.back(), 1.0f);
  bad_d_weights[10] = -1.0f;
  EXPECT_THAT(TurboQuantChamferDataset::Create(
                  codec, d_rows, doc_offsets, {.token_weights = bad_d_weights}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  bad_d_weights[10] = kNaN;
  EXPECT_THAT(TurboQuantChamferDataset::Create(
                  codec, d_rows, doc_offsets, {.token_weights = bad_d_weights}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  bad_d_weights[10] = kInf;
  EXPECT_THAT(TurboQuantChamferDataset::Create(
                  codec, d_rows, doc_offsets, {.token_weights = bad_d_weights}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TurboQuantChamferDataset::Create(
                  codec, d_rows, doc_offsets,
                  {.token_weights = std::vector<float>{1.0f}}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TurboQuantChamferDatasetTest, TwoSidedMatchWeightsAndSubsampling) {
  constexpr size_t kDim = 128;
  constexpr size_t kNumQueryTokens = 19;
  TurboQuantCodec codec(kDim, 9300);
  // Doc 0 is empty and doc 4 (tokens [35, 40)) points away from the queries.
  const std::vector<size_t> doc_offsets = {0, 0, 5, 16, 35, 40};
  const size_t num_doc_tokens = doc_offsets.back();
  std::vector<float> query_raw =
      GenerateEmbeddings(kNumQueryTokens, kDim, 1.0f, 9301);
  std::vector<float> doc_raw =
      GenerateEmbeddings(num_doc_tokens, kDim, 1.0f, 9302);
  // Duplicate tokens create exact distance ties on both sides.
  std::copy_n(&query_raw[1 * kDim], kDim, &query_raw[9 * kDim]);
  std::copy_n(&doc_raw[16 * kDim], kDim, &doc_raw[34 * kDim]);
  std::fill_n(&doc_raw[35 * kDim], 5 * kDim, -1.0f);
  const TurboQuantDatasetSoA query_soa = Quantize(query_raw, kDim, codec);
  const TurboQuantDatasetSoA doc_soa = Quantize(doc_raw, kDim, codec);
  // `distances[q * num_doc_tokens + d]` is the distance from query token `q`
  // to doc token `d`.
  const std::vector<float> distances =
      ComputeReferenceMatrix(query_soa, doc_soa, codec);

  std::vector<float> query_weights(kNumQueryTokens);
  std::vector<float> query_match_weights(kNumQueryTokens);
  for (size_t q = 0; q < kNumQueryTokens; ++q) {
    query_weights[q] = q == 4 ? 0.0f : 0.25f * (q % 5 + 1);
    query_match_weights[q] = q == 6 ? 0.0f : 1.5f * (q % 7 + 1);
  }
  std::vector<float> doc_weights(num_doc_tokens);
  std::vector<float> doc_match_weights(num_doc_tokens);
  for (size_t d = 0; d < num_doc_tokens; ++d) {
    doc_weights[d] = d % 6 == 0 ? 0.0f : 0.5f * (d % 4 + 1);
    // Tiny match weights on doc 4 check that no weight floor is applied.
    doc_match_weights[d] =
        d >= 35 ? 3e-20f : (d % 8 == 1 ? 0.0f : 2.0f * (d % 9 + 1));
  }

  std::vector<float> bad_query_match_weights(kNumQueryTokens, 1.0f);
  bad_query_match_weights[3] = -1.0f;
  EXPECT_THAT(TurboQuantPointCloudQuery::Create(codec, query_raw, {},
                                                bad_query_match_weights),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(TurboQuantChamferDataset::Create(
                  codec, {}, {}, {.match_weights = query_weights}),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  const std::vector<GingerNodeId> doc_ids = {0, 1, 2, 3, 4};
  for (const bool weighted_query : {false, true}) {
    for (const bool weighted_docs : {false, true}) {
      if (!weighted_query && !weighted_docs) continue;
      const absl::Span<const float> doc_w =
          weighted_docs ? absl::MakeConstSpan(doc_weights)
                        : absl::Span<const float>();
      const absl::Span<const float> doc_mw =
          weighted_docs ? absl::MakeConstSpan(doc_match_weights)
                        : absl::Span<const float>();
      TurboQuantChamferDataset dataset(doc_soa, doc_offsets, doc_w, doc_mw);
      for (const size_t num_queries : {size_t{7}, kNumQueryTokens}) {
        SCOPED_TRACE(absl::StrCat("weighted_query=", weighted_query,
                                  " weighted_docs=", weighted_docs,
                                  " num_queries=", num_queries));
        const absl::Span<const float> query_w =
            weighted_query
                ? absl::MakeConstSpan(query_weights).first(num_queries)
                : absl::Span<const float>();
        const absl::Span<const float> query_mw =
            weighted_query
                ? absl::MakeConstSpan(query_match_weights).first(num_queries)
                : absl::Span<const float>();
        ASSERT_OK_AND_ASSIGN(
            TurboQuantPointCloudQuery query,
            TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                query_soa, IndexSubset::Contiguous(0, num_queries), query_w,
                query_mw));
        std::vector<float> q2d(doc_ids.size()), d2q(doc_ids.size());
        std::vector<float> q2d_only(doc_ids.size()), d2q_only(doc_ids.size());
        dataset.ChamferDistance(query, doc_ids, absl::MakeSpan(q2d),
                                absl::MakeSpan(d2q));
        dataset.ChamferDistance(query, doc_ids, absl::MakeSpan(q2d_only), {});
        dataset.ChamferDistance(query, doc_ids, {}, absl::MakeSpan(d2q_only));

        auto distance = [&](size_t q, size_t d) {
          return static_cast<double>(distances[q * num_doc_tokens + d]);
        };
        for (size_t i = 0; i < doc_ids.size(); ++i) {
          SCOPED_TRACE(absl::StrCat("doc=", i));
          const size_t doc_begin = doc_offsets[i];
          const size_t doc_end = doc_offsets[i + 1];
          // Nearest neighbors break ties toward the lowest index.
          double expected_q2d = 0.0;
          if (doc_begin < doc_end) {
            for (size_t q = 0; q < num_queries; ++q) {
              size_t nearest = doc_begin;
              for (size_t d = doc_begin + 1; d < doc_end; ++d) {
                if (distance(q, d) < distance(q, nearest)) nearest = d;
              }
              const double source_weight =
                  weighted_query ? query_weights[q] : 1.0 / num_queries;
              const double match_weight =
                  weighted_docs ? doc_match_weights[nearest] : 1.0;
              expected_q2d +=
                  source_weight * distance(q, nearest) * match_weight;
            }
          }
          double expected_d2q = 0.0;
          for (size_t d = doc_begin; d < doc_end; ++d) {
            size_t nearest = 0;
            for (size_t q = 1; q < num_queries; ++q) {
              if (distance(q, d) < distance(nearest, d)) nearest = q;
            }
            const double source_weight =
                weighted_docs ? doc_weights[d] : 1.0 / (doc_end - doc_begin);
            const double match_weight =
                weighted_query ? query_match_weights[nearest] : 1.0;
            expected_d2q += source_weight * distance(nearest, d) * match_weight;
          }
          EXPECT_FLOAT_EQ(q2d_only[i], q2d[i]);
          EXPECT_FLOAT_EQ(d2q_only[i], d2q[i]);
          EXPECT_NEAR(q2d[i], expected_q2d,
                      1e-4 * std::max(1.0, std::abs(expected_q2d)));
          EXPECT_NEAR(d2q[i], expected_d2q,
                      1e-4 * std::max(1.0, std::abs(expected_d2q)));
        }
      }
      if (!weighted_query || !weighted_docs) continue;

      // Huge query weights times tiny doc match weights must not be floored.
      const std::vector<float> opposite_query_raw(5 * kDim, 1.0f);
      ASSERT_OK_AND_ASSIGN(
          TurboQuantPointCloudQuery opposite_query,
          TurboQuantPointCloudQuery::Create(codec, opposite_query_raw,
                                            std::vector<float>(5, 1e20f),
                                            std::vector<float>(5, 2.0f)));
      float opposite_q2d = 0.0f, opposite_d2q = 0.0f;
      dataset.ChamferDistance(opposite_query, {4}, {&opposite_q2d, 1},
                              {&opposite_d2q, 1});
      EXPECT_GT(opposite_q2d, 500.0f);
      EXPECT_GT(opposite_d2q, 500.0f);

      // Subsampling rescales token weights to keep the doc's weight sum and
      // copies the selected match weights.
      ASSERT_OK_AND_ASSIGN(
          TurboQuantPointCloudQuery subsampled,
          dataset.CreateQueryFromDoc(/*doc_id=*/3, /*subsample_tokens=*/5));
      const absl::Span<const float> sub_weights = subsampled.token_weights();
      const absl::Span<const float> sub_match_weights =
          subsampled.match_weights();
      EXPECT_NEAR(std::reduce(sub_weights.begin(), sub_weights.end()),
                  std::reduce(&doc_weights[16], &doc_weights[35]), 1e-4f);
      for (size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(sub_match_weights[i], doc_match_weights[16 + i * 19 / 5]);
      }
      // A subsample whose selected weights are all zero keeps zero weights.
      ASSERT_OK_AND_ASSIGN(
          TurboQuantPointCloudQuery zero_subsample,
          dataset.CreateQueryFromDoc(/*doc_id=*/1, /*subsample_tokens=*/1));
      EXPECT_EQ(zero_subsample.token_weights()[0], 0.0f);
    }
  }
}

TEST(TurboQuantChamferDatasetTest, FlatCreateAndScopedLayoutGuardRelease) {
  constexpr size_t kDim = 64;
  TurboQuantCodec codec(kDim, 9100);
  const std::vector<size_t> doc_offsets = {0, 0, 7, 25};
  const std::vector<float> d_raw =
      GenerateEmbeddings(doc_offsets.back(), kDim, 1.0f, 9101);
  const std::vector<absl::Span<const float>> d_rows = MakeRowSpans(d_raw, kDim);
  std::vector<float> weights(doc_offsets.back(), 1.0f);
  for (size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<float>((i % 4) + 1);
  }

  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset from_spans,
      TurboQuantChamferDataset::Create(
          codec, d_rows, doc_offsets,
          {.start_transposed = false, .token_weights = weights}));
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset from_flat,
      TurboQuantChamferDataset::CreateFromFlatTokens(
          codec, absl::MakeConstSpan(d_raw), doc_offsets,
          {.start_transposed = false, .token_weights = weights}));

  EXPECT_FALSE(from_flat.is_transposed());
  EXPECT_EQ(from_flat.size(), from_spans.size());
  EXPECT_EQ(from_flat.panel_weights(), from_spans.panel_weights());
  EXPECT_EQ(from_flat.doc_panel_offsets(), from_spans.doc_panel_offsets());

  // ScopedLayoutGuard::Release keeps the switched layout on scope exit.
  {
    TurboQuantChamferDataset::ScopedLayoutGuard guard(
        from_flat, TurboQuantChamferDataset::Layout::kTransposed);
    EXPECT_TRUE(from_flat.is_transposed());
    guard.Release();
  }
  EXPECT_TRUE(from_flat.is_transposed());

  from_spans.ToTransposed();
  const size_t total_bytes =
      from_flat.doc_panel_offsets().back() * from_flat.panel_bytes();
  EXPECT_EQ(std::memcmp(from_flat.transposed_panels(),
                        from_spans.transposed_panels(), total_bytes),
            0);

  // Non-multiple-of-dim flat input is rejected.
  EXPECT_THAT(TurboQuantChamferDataset::CreateFromFlatTokens(
                  codec, absl::MakeConstSpan(d_raw).first(d_raw.size() - 1),
                  doc_offsets),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TurboQuantChamferDatasetTest,
     CoversOddDimEmptyDocsAndMultiChunkParallelPaths) {
  // Odd dimensionality exercises the odd-nibble zeroing path in
  // CreateQueryFromDoc.
  constexpr size_t kOddDim = 63;
  TurboQuantCodec odd_codec(kOddDim, 9200);
  const std::vector<size_t> odd_offsets = {0, 5, 11};
  const std::vector<float> odd_raw =
      GenerateEmbeddings(odd_offsets.back(), kOddDim, 1.0f, 9201);
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset odd_ds,
      TurboQuantChamferDataset::CreateFromFlatTokens(
          odd_codec, absl::MakeConstSpan(odd_raw), odd_offsets));
  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery odd_q_transposed,
                       odd_ds.CreateQueryFromDoc(0));
  odd_ds.ToUntransposed();
  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery odd_q_untransposed,
                       odd_ds.CreateQueryFromDoc(0));
  odd_ds.ToTransposed();
  EXPECT_EQ(odd_q_transposed.num_tokens(), 5);
  EXPECT_EQ(odd_q_untransposed.num_tokens(), 5);
  std::vector<float> q2d_t(2), q2d_u(2);
  const std::vector<GingerNodeId> odd_ids = {0, 1};
  odd_ds.ChamferDistance(odd_q_transposed, odd_ids, absl::MakeSpan(q2d_t), {});
  odd_ds.ChamferDistance(odd_q_untransposed, odd_ids, absl::MakeSpan(q2d_u),
                         {});
  EXPECT_FLOAT_EQ(q2d_t[0], q2d_u[0]);
  EXPECT_FLOAT_EQ(q2d_t[1], q2d_u[1]);

  // Empty documents (total_panels == 0) construct and toggle cleanly.
  constexpr size_t kDim = 64;
  TurboQuantCodec codec(kDim, 9202);
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset empty_docs,
      TurboQuantChamferDataset::CreateFromFlatTokens(codec, {}, {0, 0, 0}));
  EXPECT_EQ(empty_docs.size(), 2);
  empty_docs.ToUntransposed();
  empty_docs.ToTransposed();

  // Multi-chunk parallel path (> 64 panels): 70 docs with 16 tokens each.
  constexpr size_t kNumDocs = 70;
  constexpr size_t kTokensPerDoc = 16;
  std::vector<size_t> large_offsets(kNumDocs + 1, 0);
  for (size_t i = 0; i < kNumDocs; ++i) {
    large_offsets[i + 1] = large_offsets[i] + kTokensPerDoc;
  }
  const std::vector<float> large_raw =
      GenerateEmbeddings(large_offsets.back(), kDim, 1.0f, 9203);
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset large_ds,
      TurboQuantChamferDataset::CreateFromFlatTokens(
          codec, absl::MakeConstSpan(large_raw), large_offsets));
  ASSERT_GT(large_ds.doc_panel_offsets().back(), 64);

  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q0,
                       large_ds.CreateQueryFromDoc(0));
  std::vector<float> before_q2d(2);
  const std::vector<GingerNodeId> probe_ids = {0, 69};
  large_ds.ChamferDistance(q0, probe_ids, absl::MakeSpan(before_q2d), {});

  large_ds.ToUntransposed();
  large_ds.ToTransposed();
  std::vector<float> after_q2d(2);
  large_ds.ChamferDistance(q0, probe_ids, absl::MakeSpan(after_q2d), {});
  EXPECT_FLOAT_EQ(before_q2d[0], after_q2d[0]);
  EXPECT_FLOAT_EQ(before_q2d[1], after_q2d[1]);

  // TurboSlice metadata is preserved consistently by both CreateFromFlatTokens
  // and the TurboQuantDatasetSoA constructor.
  TurboQuantCodec ts_codec(kDim, /*seed=*/9204,
                           TurboQuantDistanceMetric::kDotProductDistance,
                           /*turboslice_dimensionality=*/16);
  const std::vector<size_t> ts_offsets = {0, 3, 6};
  const std::vector<float> ts_raw =
      GenerateEmbeddings(ts_offsets.back(), kDim, 1.0f, 9205);
  const std::vector<absl::Span<const float>> ts_rows =
      MakeRowSpans(ts_raw, kDim);
  ASSERT_OK_AND_ASSIGN(TurboQuantDatasetSoA ts_soa,
                       TurboQuantDatasetSoA::Create(ts_codec, ts_rows));
  TurboQuantChamferDataset ts_from_soa(ts_soa, ts_offsets);
  ASSERT_OK_AND_ASSIGN(
      TurboQuantChamferDataset ts_from_flat,
      TurboQuantChamferDataset::CreateFromFlatTokens(
          ts_codec, absl::MakeConstSpan(ts_raw), ts_offsets));
  ts_from_soa.ToUntransposed();
  ts_from_flat.ToUntransposed();
  EXPECT_EQ(
      ts_from_soa.AsUntransposedTokens().params().turboslice_dimensionality,
      16);
  EXPECT_EQ(
      ts_from_flat.AsUntransposedTokens().params().turboslice_dimensionality,
      16);
  for (size_t d = 0; d < 2; ++d) {
    const size_t slot_base = ts_from_soa.doc_slot_offset(d);
    for (size_t t = 0; t < 3; ++t) {
      EXPECT_FLOAT_EQ(
          ts_from_soa.AsUntransposedTokens().norm_scaling_factor_turboslice(
              slot_base + t),
          ts_from_flat.AsUntransposedTokens().norm_scaling_factor_turboslice(
              slot_base + t));
    }
  }
}

}  // namespace
}  // namespace ginger
