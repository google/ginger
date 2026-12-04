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

#include "ginger/turboquant/chamfer/chamfer_amx.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "ginger/internal/gunit_support.h"
#include "absl/log/absl_check.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "ginger/turboquant/chamfer/chamfer.h"
#include "ginger/turboquant/chamfer/point_cloud_query.h"
#include "ginger/turboquant/codec/codec.h"
#include "ginger/turboquant/layout/dataset_soa.h"
#include "ginger/turboquant/many_to_many/index_subset.h"
#include "ginger/types.h"
#include "hwy/aligned_allocator.h"
#include "hwy/detect_targets.h"
#include "hwy/targets.h"

namespace ginger::chamfer_internal {
namespace {

class ScopedSupportedTargets {
 public:
  explicit ScopedSupportedTargets(int64_t targets)
      : saved_(hwy::SupportedTargets()) {
    hwy::SetSupportedTargetsForTest(targets);
  }
  ~ScopedSupportedTargets() { hwy::SetSupportedTargetsForTest(saved_); }

 private:
  int64_t saved_;
};

std::vector<float> MakeEmbeddings(size_t count, size_t dim, int seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> data(count * dim);
  for (float& v : data) v = dist(gen);
  return data;
}

TurboQuantDatasetSoA QuantizeEmbeddings(absl::Span<const float> data,
                                        size_t dim,
                                        const TurboQuantCodec& codec) {
  const size_t count = data.size() / dim;
  if (count == 0) {
    auto empty = TurboQuantDatasetSoA::Create(codec, 0);
    ABSL_CHECK_OK(empty.status());
    return *std::move(empty);
  }
  std::vector<absl::Span<const float>> rows;
  rows.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    rows.push_back(data.subspan(i * dim).first(dim));
  }
  auto ds = TurboQuantDatasetSoA::Create(codec, rows);
  ABSL_CHECK_OK(ds.status());
  return *std::move(ds);
}

PackedChamferPanels ViewPanels(const TurboQuantChamferDataset& dataset) {
  const absl::Span<const size_t> panel_offsets = dataset.doc_panel_offsets();
  const size_t num_panels = panel_offsets.empty() ? 0 : panel_offsets.back();
  return PackedChamferPanels{
      .panel_bytes = dataset.panel_bytes(),
      .points_per_panel = dataset.points_per_panel(),
      .doc_offsets = dataset.doc_offsets(),
      .doc_panel_offsets = panel_offsets,
      .transposed_panels = absl::MakeConstSpan(
          dataset.transposed_panels(), num_panels * dataset.panel_bytes()),
      .panel_norms = absl::MakeConstSpan(
          dataset.panel_norms(), num_panels * dataset.points_per_panel()),
      .panel_weights = dataset.panel_weights(),
      .panel_match_weights = dataset.panel_match_weights(),
  };
}

// Runs the non-AMX 512-bit vector Chamfer kernel on the same pre-transposed
// 16-point panels so AMX results can be checked directly against it.
int64_t NonAmxAvx512Target() {
  constexpr int64_t kAmxTargets = HWY_AVX3_SPR | HWY_AVX10_2;
  const int64_t candidates = hwy::SupportedTargets() & ~kAmxTargets &
                             (HWY_AVX3_ZEN4 | HWY_AVX3_DL | HWY_AVX3);
  ABSL_CHECK_NE(candidates, 0);
  // Pick the best (lowest bit value) supported non-AMX AVX-512 target.
  return candidates & -candidates;
}

void ExpectAmxMatchesVector(size_t nq, size_t nd, size_t dim, int seed) {
  TurboQuantCodec codec(dim, seed);
  const auto q_data = MakeEmbeddings(nq, dim, seed + 1);
  const auto d_data = MakeEmbeddings(nd, dim, seed + 2);
  const auto q_soa = QuantizeEmbeddings(q_data, dim, codec);
  const auto d_soa = QuantizeEmbeddings(d_data, dim, codec);

  ASSERT_OK_AND_ASSIGN(auto query,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, nq)));
  TurboQuantChamferDataset dataset(d_soa, {0, nd});
  const PackedChamferPanels panels = ViewPanels(dataset);
  ASSERT_TRUE(ChamferAmxSupports(query, panels));

  const GingerNodeId kDocIds[1] = {0};
  float amx_q2d_only[1] = {42.0f};
  float amx_d2q_only[1] = {42.0f};
  float amx_bidi_q2d[1] = {42.0f};
  float amx_bidi_d2q[1] = {42.0f};
  ChamferDistanceAmx(query, panels, kDocIds, amx_q2d_only, {});
  ChamferDistanceAmx(query, panels, kDocIds, {}, amx_d2q_only);
  ChamferDistanceAmx(query, panels, kDocIds, amx_bidi_q2d, amx_bidi_d2q);

  float pub_q2d[1] = {42.0f};
  float pub_d2q[1] = {42.0f};
  dataset.ChamferDistance(query, kDocIds, pub_q2d, pub_d2q);
  DistanceAndId pub_neighbor[1] = {{42.0f, 0}};
  dataset.ChamferDistance(query, absl::MakeSpan(pub_neighbor));

  float vec_q2d[1] = {42.0f};
  float vec_d2q[1] = {42.0f};
  float vec_q2d_only[1] = {42.0f};
  float vec_d2q_only[1] = {42.0f};
  {
    ScopedSupportedTargets force_vec(NonAmxAvx512Target());
    ASSERT_FALSE(HaveChamferAmx());
    dataset.ChamferDistance(query, kDocIds, vec_q2d, vec_d2q);
    dataset.ChamferDistance(query, kDocIds, vec_q2d_only, {});
    dataset.ChamferDistance(query, kDocIds, {}, vec_d2q_only);
  }

  EXPECT_FLOAT_EQ(amx_q2d_only[0], amx_bidi_q2d[0]);
  EXPECT_FLOAT_EQ(amx_d2q_only[0], amx_bidi_d2q[0]);
  EXPECT_FLOAT_EQ(vec_q2d_only[0], vec_q2d[0]);
  EXPECT_FLOAT_EQ(vec_d2q_only[0], vec_d2q[0]);

  const float q2d_tol = 1e-6f * std::max(1.0f, std::abs(vec_q2d[0]));
  const float d2q_tol = 1e-6f * std::max(1.0f, std::abs(vec_d2q[0]));
  EXPECT_NEAR(amx_bidi_q2d[0], vec_q2d[0], q2d_tol);
  EXPECT_NEAR(amx_bidi_d2q[0], vec_d2q[0], d2q_tol);
  EXPECT_NEAR(pub_q2d[0], vec_q2d[0], q2d_tol);
  EXPECT_NEAR(pub_d2q[0], vec_d2q[0], d2q_tol);
  EXPECT_NEAR(pub_neighbor[0].distance, vec_q2d[0], q2d_tol);
}

TEST(ChamferAmxTest, LayoutSupportChecks) {
  const size_t kDocOffsets[2] = {0, 16};
  const size_t kPanelOffsets[2] = {0, 1};
  PackedChamferPanels panels = {
      .panel_bytes = 128 * 8,
      .points_per_panel = 16,
      .doc_offsets = kDocOffsets,
      .doc_panel_offsets = kPanelOffsets,
      .transposed_panels = {},
      .panel_norms = {},
  };

  auto make_query = [](size_t num_tokens, size_t decoded_dim) {
    return TurboQuantPointCloudQuery(
        hwy::AlignedVector<int8_t>(num_tokens * decoded_dim, 0),
        std::vector<int32_t>(num_tokens, 0),
        std::vector<float>(num_tokens, 1.0f), num_tokens, decoded_dim);
  };

  EXPECT_TRUE(ChamferAmxSupports(make_query(16, 128), panels));
  EXPECT_FALSE(ChamferAmxSupports(make_query(0, 0), panels));
  EXPECT_FALSE(ChamferAmxSupports(make_query(16, 32), panels));

  panels.panel_bytes = 96 * 8;
  EXPECT_FALSE(ChamferAmxSupports(make_query(16, 96), panels));

  panels.panel_bytes = 64 * 8;
  EXPECT_TRUE(ChamferAmxSupports(make_query(1, 64), panels));

  panels.points_per_panel = 8;
  EXPECT_FALSE(ChamferAmxSupports(make_query(16, 64), panels));

  panels.points_per_panel = 16;
  panels.panel_bytes = 64 * 4;
  EXPECT_FALSE(ChamferAmxSupports(make_query(16, 64), panels));

  panels.panel_bytes = 64 * 8;
  const float kBadWeights[1] = {1.0f};
  panels.panel_weights = kBadWeights;
  EXPECT_FALSE(ChamferAmxSupports(make_query(16, 64), panels));
  panels.panel_weights = {};
  panels.panel_match_weights = kBadWeights;
  EXPECT_FALSE(ChamferAmxSupports(make_query(16, 64), panels));
}

TEST(ChamferAmxTest, EmptyInputs) {
  if (!HaveChamferAmx()) GTEST_SKIP() << "AMX-INT8 not available";

  TurboQuantCodec codec(128, 101);
  const auto q_soa =
      QuantizeEmbeddings(MakeEmbeddings(16, 128, 102), 128, codec);
  const auto d_soa =
      QuantizeEmbeddings(MakeEmbeddings(33, 128, 103), 128, codec);

  // Doc 0: empty, Doc 1: 16 tokens (1 panel), Doc 2: 17 tokens (2 panels).
  TurboQuantChamferDataset dataset(d_soa, {0, 0, 16, 33});
  const PackedChamferPanels panels = ViewPanels(dataset);

  // Empty doc_ids, empty output spans, and empty query.
  ChamferDistanceAmx(TurboQuantPointCloudQuery(), panels, {}, {}, {});
  const GingerNodeId doc2[1] = {2};
  ChamferDistanceAmx(TurboQuantPointCloudQuery(), panels, doc2, {}, {});

  float q2d[1] = {42.0f};
  float d2q[1] = {43.0f};
  ChamferDistanceAmx(TurboQuantPointCloudQuery(), panels, doc2, q2d, d2q);
  EXPECT_FLOAT_EQ(q2d[0], 0.0f);
  EXPECT_FLOAT_EQ(d2q[0], 0.0f);

  // All-empty documents overwrite sentinels with 0.
  ASSERT_OK_AND_ASSIGN(auto q16,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, 16)));
  const GingerNodeId doc0[1] = {0};
  q2d[0] = 42.0f;
  d2q[0] = 43.0f;
  ChamferDistanceAmx(q16, panels, doc0, q2d, d2q);
  EXPECT_FLOAT_EQ(q2d[0], 0.0f);
  EXPECT_FLOAT_EQ(d2q[0], 0.0f);
}

TEST(ChamferAmxTest, MatchesVectorAtStripAndPanelBoundaries) {
  if (!HaveChamferAmx()) GTEST_SKIP() << "AMX-INT8 not available";

  // Covers 1..2 query tiles, full 32-row strips plus tails, and 1..7 panels
  // with both partial and exact 16-point trailing panels (including single-pair
  // masked at nd = 17, 31 and single-panel multi-strip at nd = 1, 15, 16).
  for (size_t nq : {1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 53, 64, 65}) {
    for (size_t nd :
         {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 65, 80, 81, 97}) {
      SCOPED_TRACE(absl::StrCat("nq=", nq, " nd=", nd));
      ExpectAmxMatchesVector(nq, nd, 128,
                             static_cast<int>(1000 + 31 * nq + nd));
    }
  }
}

TEST(ChamferAmxTest, MatchesVectorAcrossDimensions) {
  if (!HaveChamferAmx()) GTEST_SKIP() << "AMX-INT8 not available";

  // Covers k_slices = 1 (dim=64), odd k_slices (192, 384, 768), and
  // k_slices = 20 (dim=1280).
  for (size_t dim : {64, 128, 192, 256, 384, 512, 768, 1024, 1280}) {
    for (size_t nq : {15, 16, 25, 32, 37, 64}) {
      for (size_t nd : {17, 32, 47, 65, 96, 129}) {
        SCOPED_TRACE(absl::StrCat("dim=", dim, " nq=", nq, " nd=", nd));
        ExpectAmxMatchesVector(nq, nd, dim,
                               static_cast<int>(5000 + dim + 17 * nq + nd));
      }
    }
  }
}

TEST(ChamferAmxTest, MatchesVectorOnMultiChunkAndMixedBatches) {
  if (!HaveChamferAmx()) GTEST_SKIP() << "AMX-INT8 not available";

  // Exceeds the 512 KiB chunk budget (2048 tokens at dim<=256, 1024 at dim=512,
  // 512 at dim=1024), covering exact chunk boundaries and 1-, 2-, and
  // multi-panel trailing chunks across q2d, d2q, and bidirectional modes.
  for (size_t nq : {15, 17, 32, 37, 53}) {
    for (size_t nd : {2048, 2049, 2065, 2100}) {
      SCOPED_TRACE(absl::StrCat("dim=256 nq=", nq, " nd=", nd));
      ExpectAmxMatchesVector(nq, nd, 256, static_cast<int>(7000 + nq + nd));
    }
    for (size_t nd : {1024, 1025, 1060}) {
      SCOPED_TRACE(absl::StrCat("dim=512 nq=", nq, " nd=", nd));
      ExpectAmxMatchesVector(nq, nd, 512, static_cast<int>(8000 + nq + nd));
    }
    for (size_t nd : {512, 513, 600, 1024}) {
      SCOPED_TRACE(absl::StrCat("dim=1024 nq=", nq, " nd=", nd));
      ExpectAmxMatchesVector(nq, nd, 1024, static_cast<int>(9000 + nq + nd));
    }
  }

  // Mixed-length batch repeating multi-chunk, short, and empty documents in
  // non-monotonic order to verify q2d and d2q scratch reuse across documents.
  constexpr size_t kDim = 1024;
  constexpr size_t kNq = 37;
  const std::vector<size_t> doc_lens = {0, 5, 19, 47, 97, 513, 600, 1024, 512};
  std::vector<size_t> doc_offsets = {0};
  for (size_t len : doc_lens) doc_offsets.push_back(doc_offsets.back() + len);

  TurboQuantCodec codec(kDim, 9500);
  const auto q_data = MakeEmbeddings(kNq, kDim, 9501);
  const auto d_data = MakeEmbeddings(doc_offsets.back(), kDim, 9502);
  const auto q_soa = QuantizeEmbeddings(q_data, kDim, codec);
  const auto d_soa = QuantizeEmbeddings(d_data, kDim, codec);

  ASSERT_OK_AND_ASSIGN(auto query,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, kNq)));
  TurboQuantChamferDataset dataset(d_soa, doc_offsets);
  const PackedChamferPanels panels = ViewPanels(dataset);

  const std::vector<GingerNodeId> order = {7, 0, 5, 1, 2, 3, 6, 8, 4, 0, 7};
  std::vector<float> amx_q2d(order.size(), 42.0f);
  std::vector<float> amx_d2q(order.size(), 43.0f);
  std::vector<float> amx_d2q_only(order.size(), 44.0f);
  std::vector<float> vec_q2d(order.size(), 42.0f);
  std::vector<float> vec_d2q(order.size(), 43.0f);

  ChamferDistanceAmx(query, panels, order, absl::MakeSpan(amx_q2d),
                     absl::MakeSpan(amx_d2q));
  ChamferDistanceAmx(query, panels, order, {}, absl::MakeSpan(amx_d2q_only));
  {
    ScopedSupportedTargets force_vec(NonAmxAvx512Target());
    dataset.ChamferDistance(query, order, absl::MakeSpan(vec_q2d),
                            absl::MakeSpan(vec_d2q));
  }
  for (size_t i = 0; i < order.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("i=", i, " doc=", order[i]));
    EXPECT_FLOAT_EQ(amx_d2q_only[i], amx_d2q[i]);
    const float q_tol = 1e-6f * std::max(1.0f, std::abs(vec_q2d[i]));
    const float d_tol = 1e-6f * std::max(1.0f, std::abs(vec_d2q[i]));
    EXPECT_NEAR(amx_q2d[i], vec_q2d[i], q_tol);
    EXPECT_NEAR(amx_d2q[i], vec_d2q[i], d_tol);
  }
}

TEST(ChamferAmxTest, ZeroNormTokensAndPositiveDistances) {
  if (!HaveChamferAmx()) GTEST_SKIP() << "AMX-INT8 not available";

  constexpr size_t kDim = 128;
  TurboQuantCodec codec(kDim, 9900);

  // 1. Zero-norm tokens in both query and document across full/tail strips and
  // partial panels.
  constexpr size_t kNq = 35;
  constexpr size_t kNd = 21;
  auto q_data = MakeEmbeddings(kNq, kDim, 9901);
  auto d_data = MakeEmbeddings(kNd, kDim, 9902);
  for (size_t q : {0, 15, 16, 32, 34}) {
    std::fill_n(q_data.data() + q * kDim, kDim, 0.0f);
  }
  for (size_t d : {0, 7, 16, 20}) {
    std::fill_n(d_data.data() + d * kDim, kDim, 0.0f);
  }
  const auto q_soa = QuantizeEmbeddings(q_data, kDim, codec);
  const auto d_soa = QuantizeEmbeddings(d_data, kDim, codec);
  ASSERT_OK_AND_ASSIGN(auto query,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, kNq)));
  TurboQuantChamferDataset dataset(d_soa, {0, kNd});
  const PackedChamferPanels panels = ViewPanels(dataset);

  const GingerNodeId kDoc0[1] = {0};
  float amx_q2d[1] = {42.0f};
  float amx_d2q[1] = {43.0f};
  float vec_q2d[1] = {42.0f};
  float vec_d2q[1] = {43.0f};
  ChamferDistanceAmx(query, panels, kDoc0, amx_q2d, amx_d2q);
  {
    ScopedSupportedTargets force_vec(NonAmxAvx512Target());
    dataset.ChamferDistance(query, kDoc0, vec_q2d, vec_d2q);
  }
  EXPECT_FALSE(std::isnan(amx_q2d[0]));
  EXPECT_FALSE(std::isnan(amx_d2q[0]));
  EXPECT_NEAR(amx_q2d[0], vec_q2d[0],
              1e-6f * std::max(1.0f, std::abs(vec_q2d[0])));
  EXPECT_NEAR(amx_d2q[0], vec_d2q[0],
              1e-6f * std::max(1.0f, std::abs(vec_d2q[0])));

  // 2. Strictly positive pairwise distances (`d = -v`, `q = +v`) at partial
  // query tails to ensure zero-padded tile rows never clamp d2q down to 0.
  std::vector<float> unit(kDim, 1.0f);
  std::vector<float> neg_unit(kDim, -1.0f);
  for (size_t nq_pos : {1, 3, 15, 17, 31, 33}) {
    for (size_t nd_pos : {1, 15, 19, 33}) {
      std::vector<float> qp;
      std::vector<float> dp;
      for (size_t i = 0; i < nq_pos; ++i) {
        qp.insert(qp.end(), unit.begin(), unit.end());
      }
      for (size_t i = 0; i < nd_pos; ++i) {
        dp.insert(dp.end(), neg_unit.begin(), neg_unit.end());
      }
      const auto qp_soa = QuantizeEmbeddings(qp, kDim, codec);
      const auto dp_soa = QuantizeEmbeddings(dp, kDim, codec);
      ASSERT_OK_AND_ASSIGN(
          auto q_pc, TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                         qp_soa, IndexSubset::Contiguous(0, nq_pos)));
      TurboQuantChamferDataset dp_ds(dp_soa, {0, nd_pos});
      float aq[1] = {0.0f}, ad[1] = {0.0f}, vq[1] = {0.0f}, vd[1] = {0.0f};
      ChamferDistanceAmx(q_pc, ViewPanels(dp_ds), kDoc0, aq, ad);
      {
        ScopedSupportedTargets force_vec(NonAmxAvx512Target());
        dp_ds.ChamferDistance(q_pc, kDoc0, vq, vd);
      }
      EXPECT_GT(ad[0], 50.0f);
      EXPECT_NEAR(aq[0], vq[0], 1e-4f);
      EXPECT_NEAR(ad[0], vd[0], 1e-4f);
    }
  }
}

TEST(ChamferAmxTest, AllSupportedVectorTargetsAgree) {
  constexpr int64_t kAmxTargets = HWY_AVX3_SPR | HWY_AVX10_2;
  const int64_t vec_targets = hwy::SupportedTargets() & ~kAmxTargets;
  if (vec_targets == 0) GTEST_SKIP() << "No non-AMX Highway target available";

  constexpr size_t kDim = 128;
  constexpr size_t kNq = 19;  // Partial 4-query tail.
  const std::vector<size_t> doc_offsets = {0, 0, 5, 16, 37, 130};
  const auto q_raw = MakeEmbeddings(kNq, kDim, 4201);
  const auto d_raw = MakeEmbeddings(doc_offsets.back(), kDim, 4202);
  const std::vector<GingerNodeId> ids = {0, 1, 2, 3, 4};

  std::vector<float> ref_q2d, ref_d2q;
  for (int64_t remaining = vec_targets; remaining != 0;
       remaining &= remaining - 1) {
    const int64_t target = remaining & -remaining;
    SCOPED_TRACE(hwy::TargetName(target));
    ScopedSupportedTargets scope(target);
    ASSERT_FALSE(HaveChamferAmx());
    TurboQuantCodec codec(kDim, 4200);
    const auto q_soa = QuantizeEmbeddings(q_raw, kDim, codec);
    const auto d_soa = QuantizeEmbeddings(d_raw, kDim, codec);
    ASSERT_OK_AND_ASSIGN(auto query,
                         TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                             q_soa, IndexSubset::Contiguous(0, kNq)));
    TurboQuantChamferDataset ds(d_soa, doc_offsets);
    std::vector<float> q2d(ids.size(), 9.0f), d2q(ids.size(), 9.0f);
    std::vector<float> q2d_only(ids.size(), 9.0f), d2q_only(ids.size(), 9.0f);
    ds.ChamferDistance(query, ids, absl::MakeSpan(q2d), absl::MakeSpan(d2q));
    ds.ChamferDistance(query, ids, absl::MakeSpan(q2d_only), {});
    ds.ChamferDistance(query, ids, {}, absl::MakeSpan(d2q_only));
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_FLOAT_EQ(q2d_only[i], q2d[i]);
      EXPECT_FLOAT_EQ(d2q_only[i], d2q[i]);
    }
    if (ref_q2d.empty()) {
      ref_q2d = q2d;
      ref_d2q = d2q;
    } else {
      for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_NEAR(q2d[i], ref_q2d[i],
                    1e-5f * std::max(1.0f, std::abs(ref_q2d[i])));
        EXPECT_NEAR(d2q[i], ref_d2q[i],
                    1e-5f * std::max(1.0f, std::abs(ref_d2q[i])));
      }
    }
  }
}

TEST(ChamferAmxTest, AllSupportedVectorTargetsAgreeOnLayoutToggleAndWeights) {
  constexpr int64_t kAmxTargets = HWY_AVX3_SPR | HWY_AVX10_2;
  const int64_t vec_targets = hwy::SupportedTargets() & ~kAmxTargets;
  if (vec_targets == 0) GTEST_SKIP() << "No non-AMX Highway target available";

  // Exercise non-multiple-of-16 doc lengths and non-multiple-of-128 dim across
  // every supported vector SIMD width (N = 64, 32, 16 -> 16, 8, 4 pts/panel).
  constexpr size_t kDim = 96;
  const std::vector<size_t> doc_offsets = {0, 0, 5, 16, 29, 48};
  const auto d_raw = MakeEmbeddings(doc_offsets.back(), kDim, 4302);
  std::vector<float> d_weights(doc_offsets.back());
  std::vector<float> d_match_weights(doc_offsets.back());
  for (size_t i = 0; i < d_weights.size(); ++i) {
    d_weights[i] = static_cast<float>((i % 7) + 1);
    d_match_weights[i] =
        i % 5 == 0 ? 0.0f : 0.5f * static_cast<float>(i % 3 + 1);
  }
  std::vector<absl::Span<const float>> doc_spans(doc_offsets.back());
  for (size_t t = 0; t < doc_offsets.back(); ++t) {
    doc_spans[t] = absl::MakeConstSpan(d_raw).subspan(t * kDim, kDim);
  }
  const std::vector<GingerNodeId> ids = {0, 1, 2, 3, 4};

  std::vector<float> ref_q2d, ref_d2q, ref_sub_q2d, ref_sub_d2q;
  for (int64_t remaining = vec_targets; remaining != 0;
       remaining &= remaining - 1) {
    const int64_t target = remaining & -remaining;
    SCOPED_TRACE(hwy::TargetName(target));
    ScopedSupportedTargets scope(target);
    ASSERT_FALSE(HaveChamferAmx());

    TurboQuantCodec codec(kDim, 4300);
    ASSERT_OK_AND_ASSIGN(
        TurboQuantChamferDataset ds,
        TurboQuantChamferDataset::Create(codec, doc_spans, doc_offsets,
                                         TurboQuantChamferDatasetOptions{
                                             .start_transposed = true,
                                             .token_weights = d_weights,
                                             .match_weights = d_match_weights,
                                         }));

    // Verify bit-exact round-trip across ToUntransposed() -> ToTransposed().
    const size_t total_panel_bytes =
        ds.doc_panel_offsets().back() * ds.panel_bytes();
    const std::vector<uint8_t> initial_panels(
        ds.transposed_panels(), ds.transposed_panels() + total_panel_bytes);

    ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q_transposed,
                         ds.CreateQueryFromDoc(/*doc_id=*/3));
    ASSERT_OK_AND_ASSIGN(
        TurboQuantPointCloudQuery q_sub_transposed,
        ds.CreateQueryFromDoc(/*doc_id=*/4, /*subsample_tokens=*/11));

    ds.ToUntransposed();
    ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q_untransposed,
                         ds.CreateQueryFromDoc(/*doc_id=*/3));
    ASSERT_OK_AND_ASSIGN(
        TurboQuantPointCloudQuery q_sub_untransposed,
        ds.CreateQueryFromDoc(/*doc_id=*/4, /*subsample_tokens=*/11));
    EXPECT_EQ(q_transposed.num_tokens(), q_untransposed.num_tokens());
    EXPECT_EQ(std::memcmp(q_transposed.decoded_data(),
                          q_untransposed.decoded_data(),
                          q_transposed.num_tokens() *
                              q_transposed.decoded_dimension()),
              0);
    EXPECT_EQ(std::memcmp(q_sub_transposed.decoded_data(),
                          q_sub_untransposed.decoded_data(),
                          q_sub_transposed.num_tokens() *
                              q_sub_transposed.decoded_dimension()),
              0);

    ds.ToTransposed();
    EXPECT_EQ(std::memcmp(ds.transposed_panels(), initial_panels.data(),
                          total_panel_bytes),
              0);

    std::vector<float> q2d(ids.size()), d2q(ids.size());
    std::vector<float> sub_q2d(ids.size()), sub_d2q(ids.size());
    ds.ChamferDistance(q_transposed, ids, absl::MakeSpan(q2d),
                       absl::MakeSpan(d2q));
    ds.ChamferDistance(q_sub_transposed, ids, absl::MakeSpan(sub_q2d),
                       absl::MakeSpan(sub_d2q));

    if (ref_q2d.empty()) {
      ref_q2d = q2d;
      ref_d2q = d2q;
      ref_sub_q2d = sub_q2d;
      ref_sub_d2q = sub_d2q;
    } else {
      for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_NEAR(q2d[i], ref_q2d[i],
                    1e-5f * std::max(1.0f, std::abs(ref_q2d[i])));
        EXPECT_NEAR(d2q[i], ref_d2q[i],
                    1e-5f * std::max(1.0f, std::abs(ref_d2q[i])));
        EXPECT_NEAR(sub_q2d[i], ref_sub_q2d[i],
                    1e-5f * std::max(1.0f, std::abs(ref_sub_q2d[i])));
        EXPECT_NEAR(sub_d2q[i], ref_sub_d2q[i],
                    1e-5f * std::max(1.0f, std::abs(ref_sub_d2q[i])));
      }
    }
  }
}

TEST(ChamferAmxTest, WeightedChamferMatchesVectorAcrossChunksAndModes) {
  if (!HaveChamferAmx()) GTEST_SKIP() << "AMX-INT8 not available";

  // Covers single-chunk, multi-chunk (>512 KiB at dim=512 -> >1024 tokens),
  // empty docs, all-zero-weight docs, and partial query/doc panels.
  constexpr size_t kDim = 512;
  constexpr size_t kNq = 37;
  const std::vector<size_t> doc_lens = {0, 7, 16, 33, 65, 1050, 25};
  std::vector<size_t> doc_offsets = {0};
  for (size_t len : doc_lens) doc_offsets.push_back(doc_offsets.back() + len);

  TurboQuantCodec codec(kDim, 9700);
  const auto q_data = MakeEmbeddings(kNq, kDim, 9701);
  const auto d_data = MakeEmbeddings(doc_offsets.back(), kDim, 9702);
  const auto q_soa = QuantizeEmbeddings(q_data, kDim, codec);
  const auto d_soa = QuantizeEmbeddings(d_data, kDim, codec);

  std::vector<float> q_weights(kNq);
  for (size_t q = 0; q < kNq; ++q) {
    q_weights[q] = (q % 5 == 0) ? 0.0f : static_cast<float>((q % 7) + 1);
  }
  std::vector<float> d_weights(doc_offsets.back());
  for (size_t d = 0; d < d_weights.size(); ++d) {
    d_weights[d] = (d % 11 == 0) ? 0.0f : static_cast<float>((d % 9) + 1);
  }
  // Doc 6 (len 25): all-zero weights.
  std::fill(d_weights.begin() + doc_offsets[6],
            d_weights.begin() + doc_offsets[7], 0.0f);

  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q_weighted,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, kNq), q_weights));
  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q_uniform,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, kNq),
                           std::vector<float>(kNq, 4.0f)));
  ASSERT_OK_AND_ASSIGN(TurboQuantPointCloudQuery q_unweighted,
                       TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                           q_soa, IndexSubset::Contiguous(0, kNq)));

  TurboQuantChamferDataset ds_weighted(d_soa, doc_offsets, d_weights);
  TurboQuantChamferDataset ds_uniform(
      d_soa, doc_offsets, std::vector<float>(doc_offsets.back(), 3.0f));
  TurboQuantChamferDataset ds_unweighted(d_soa, doc_offsets);

  const std::vector<GingerNodeId> order = {5, 0, 1, 6, 3, 2, 4, 5};
  auto check_pair = [&](const TurboQuantPointCloudQuery& query,
                        const TurboQuantChamferDataset& ds, const char* label) {
    SCOPED_TRACE(label);
    const PackedChamferPanels panels = ViewPanels(ds);
    ASSERT_TRUE(ChamferAmxSupports(query, panels));

    std::vector<float> amx_q2d(order.size(), 9.0f);
    std::vector<float> amx_d2q(order.size(), 9.0f);
    std::vector<float> amx_q2d_only(order.size(), 9.0f);
    std::vector<float> amx_d2q_only(order.size(), 9.0f);
    ChamferDistanceAmx(query, panels, order, absl::MakeSpan(amx_q2d),
                       absl::MakeSpan(amx_d2q));
    ChamferDistanceAmx(query, panels, order, absl::MakeSpan(amx_q2d_only), {});
    ChamferDistanceAmx(query, panels, order, {}, absl::MakeSpan(amx_d2q_only));

    std::vector<float> vec_q2d(order.size(), 9.0f);
    std::vector<float> vec_d2q(order.size(), 9.0f);
    {
      ScopedSupportedTargets force_vec(NonAmxAvx512Target());
      ASSERT_FALSE(HaveChamferAmx());
      ds.ChamferDistance(query, order, absl::MakeSpan(vec_q2d),
                         absl::MakeSpan(vec_d2q));
    }

    for (size_t i = 0; i < order.size(); ++i) {
      SCOPED_TRACE(absl::StrCat("i=", i, " doc=", order[i]));
      EXPECT_FLOAT_EQ(amx_q2d_only[i], amx_q2d[i]);
      EXPECT_FLOAT_EQ(amx_d2q_only[i], amx_d2q[i]);
      const float q_tol = 1e-5f * std::max(1.0f, std::abs(vec_q2d[i]));
      const float d_tol = 1e-5f * std::max(1.0f, std::abs(vec_d2q[i]));
      EXPECT_NEAR(amx_q2d[i], vec_q2d[i], q_tol);
      EXPECT_NEAR(amx_d2q[i], vec_d2q[i], d_tol);
    }
  };

  check_pair(q_weighted, ds_weighted, "weighted_q_and_d");
  check_pair(q_weighted, ds_unweighted, "weighted_q_only");
  check_pair(q_unweighted, ds_weighted, "weighted_d_only");
  check_pair(q_uniform, ds_uniform, "uniform_q_and_d");

  // Uniform weights match unweighted AMX.
  std::vector<float> unif_q2d(order.size()), unif_d2q(order.size());
  std::vector<float> unw_q2d(order.size()), unw_d2q(order.size());
  ChamferDistanceAmx(q_uniform, ViewPanels(ds_uniform), order,
                     absl::MakeSpan(unif_q2d), absl::MakeSpan(unif_d2q));
  ChamferDistanceAmx(q_unweighted, ViewPanels(ds_unweighted), order,
                     absl::MakeSpan(unw_q2d), absl::MakeSpan(unw_d2q));
  for (size_t i = 0; i < order.size(); ++i) {
    const float eq = unw_q2d[i] * (4.0f * kNq);
    const float ed = unw_d2q[i] * (3.0f * doc_lens[order[i]]);
    EXPECT_NEAR(unif_q2d[i], eq, 1e-5f * std::max(1.0f, std::abs(eq)));
    EXPECT_NEAR(unif_d2q[i], ed, 1e-5f * std::max(1.0f, std::abs(ed)));
  }
}

TEST(ChamferAmxTest, TwoSidedMatchWeightsMatchVector) {
  if (!HaveChamferAmx()) GTEST_SKIP() << "AMX-INT8 not available";

  constexpr size_t kDim = 512;
  constexpr size_t kNumWeightedQueries = 37;
  constexpr size_t kNumOppositeQueries = 17;
  // Docs: empty, 1 token, 15 tokens, 1 token, 30 tokens, 1050 tokens (several
  // chunks at dim=512), and 19 tokens pointing away from the opposite queries.
  const std::vector<size_t> doc_offsets = {0, 0, 1, 16, 17, 47, 1097, 1116};
  const size_t num_doc_tokens = doc_offsets.back();
  TurboQuantCodec codec(kDim, 9800);
  std::vector<float> query_raw =
      MakeEmbeddings(kNumWeightedQueries + kNumOppositeQueries, kDim, 9801);
  std::vector<float> doc_raw = MakeEmbeddings(num_doc_tokens, kDim, 9802);
  std::fill_n(&query_raw[kNumWeightedQueries * kDim],
              kNumOppositeQueries * kDim, 1.0f);
  // Duplicate doc tokens tie within and across chunks of doc 5.
  std::copy_n(&doc_raw[52 * kDim], kDim, &doc_raw[65 * kDim]);
  std::copy_n(&doc_raw[52 * kDim], kDim, &doc_raw[1077 * kDim]);
  std::fill_n(&doc_raw[1097 * kDim], 19 * kDim, -1.0f);

  std::vector<float> query_weights(kNumWeightedQueries);
  std::vector<float> query_match_weights(kNumWeightedQueries);
  for (size_t q = 0; q < kNumWeightedQueries; ++q) {
    query_weights[q] = q % 6 == 2 ? 0.0f : 1.0f * (q % 7 + 1);
    query_match_weights[q] = q % 8 == 3 ? 0.0f : 1.25f * (q % 9 + 1);
  }
  std::vector<float> doc_weights(num_doc_tokens);
  std::vector<float> doc_match_weights(num_doc_tokens);
  for (size_t d = 0; d < num_doc_tokens; ++d) {
    doc_weights[d] = d % 9 == 0 ? 0.0f : 0.75f * (d % 5 + 1);
    doc_match_weights[d] = d % 10 == 0 ? 0.0f : 1.75f * (d % 11 + 1);
  }
  const TurboQuantDatasetSoA query_soa =
      QuantizeEmbeddings(query_raw, kDim, codec);
  const TurboQuantDatasetSoA doc_soa = QuantizeEmbeddings(doc_raw, kDim, codec);

  struct QueryCase {
    const char* name;
    size_t first_token;
    size_t num_tokens;
    bool opposite;
  };
  const QueryCase kQueryCases[] = {
      {"15 queries", 0, 15, false},
      {"17 queries", 0, 17, false},
      {"32 queries", 0, 32, false},
      {"37 queries", 0, 37, false},
      {"17 opposite queries", kNumWeightedQueries, kNumOppositeQueries, true},
  };
  constexpr size_t kOppositeDoc = 6;
  const std::vector<GingerNodeId> doc_ids = {5, 0, 1, 2, 3, 4, 6, 5};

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
      const PackedChamferPanels panels = ViewPanels(dataset);
      for (const QueryCase& query_case : kQueryCases) {
        SCOPED_TRACE(absl::StrCat("weighted_query=", weighted_query,
                                  " weighted_docs=", weighted_docs, " ",
                                  query_case.name));
        // The opposite queries reuse the leading weights.
        const absl::Span<const float> query_w =
            weighted_query ? absl::MakeConstSpan(query_weights)
                                 .first(query_case.num_tokens)
                           : absl::Span<const float>();
        const absl::Span<const float> query_mw =
            weighted_query ? absl::MakeConstSpan(query_match_weights)
                                 .first(query_case.num_tokens)
                           : absl::Span<const float>();
        ASSERT_OK_AND_ASSIGN(
            TurboQuantPointCloudQuery query,
            TurboQuantPointCloudQuery::CreateFromQuantizedDataset(
                query_soa,
                IndexSubset::Contiguous(query_case.first_token,
                                        query_case.num_tokens),
                query_w, query_mw));
        std::vector<float> amx_q2d(doc_ids.size()), amx_d2q(doc_ids.size());
        std::vector<float> amx_q2d_only(doc_ids.size());
        std::vector<float> amx_d2q_only(doc_ids.size());
        ChamferDistanceAmx(query, panels, doc_ids, absl::MakeSpan(amx_q2d),
                           absl::MakeSpan(amx_d2q));
        ChamferDistanceAmx(query, panels, doc_ids, absl::MakeSpan(amx_q2d_only),
                           {});
        ChamferDistanceAmx(query, panels, doc_ids, {},
                           absl::MakeSpan(amx_d2q_only));
        std::vector<float> vec_q2d(doc_ids.size()), vec_d2q(doc_ids.size());
        {
          ScopedSupportedTargets force_vec(NonAmxAvx512Target());
          dataset.ChamferDistance(query, doc_ids, absl::MakeSpan(vec_q2d),
                                  absl::MakeSpan(vec_d2q));
        }
        for (size_t i = 0; i < doc_ids.size(); ++i) {
          SCOPED_TRACE(absl::StrCat("i=", i, " doc=", doc_ids[i]));
          EXPECT_FLOAT_EQ(amx_q2d_only[i], amx_q2d[i]);
          EXPECT_FLOAT_EQ(amx_d2q_only[i], amx_d2q[i]);
          EXPECT_NEAR(amx_q2d[i], vec_q2d[i],
                      1e-5f * std::max(1.0f, std::abs(vec_q2d[i])));
          EXPECT_NEAR(amx_d2q[i], vec_d2q[i],
                      1e-5f * std::max(1.0f, std::abs(vec_d2q[i])));
          if (query_case.opposite && doc_ids[i] == kOppositeDoc) {
            EXPECT_GT(amx_q2d[i], 500.0f);
            EXPECT_GT(amx_d2q[i], 500.0f);
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace ginger::chamfer_internal
