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

#include "ginger/turboquant/codebooks/uniform_grid.h"

#include <cmath>
#include <limits>
#include <numbers>

#include "ginger/internal/gunit_support.h"
#include "ginger/turboquant/codebooks/codebooks.h"

namespace ginger::turboquant_codebooks {
namespace {

double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
double Pdf(double x) {
  return std::isinf(x)
             ? 0.0
             : std::exp(-0.5 * x * x) / std::sqrt(2 * std::numbers::pi);
}

// E[(x - c)^2; a <= x < b] for x ~ N(0, 1).
double CellMse(double a, double b, double c) {
  auto antiderivative = [c](double x) {
    const double x_pdf = std::isinf(x) ? 0.0 : x * Pdf(x);
    return Phi(x) - x_pdf + 2 * c * Pdf(x) + c * c * Phi(x);
  };
  return antiderivative(b) - antiderivative(a);
}

// Quantization MSE of |x| for x ~ N(0, 1) with the 4-bit outer buckets
// `0..num_buckets-1` and midpoint boundaries between the inner centroids
// `centroid(bucket, sub)`.
template <int k, typename F>
double QuantizationMse(F centroid, int num_buckets) {
  double mse = 0;
  for (int bucket = 0; bucket < num_buckets; ++bucket) {
    double lo = bucket == 0 ? 0.0 : kBoundaries[bucket - 1];
    const double bucket_hi = bucket == 7
                                 ? std::numeric_limits<double>::infinity()
                                 : kBoundaries[bucket];
    for (int sub = 0; sub < (1 << k); ++sub) {
      const double c = centroid(bucket, sub);
      const double hi =
          sub + 1 < (1 << k) ? (c + centroid(bucket, sub + 1)) / 2 : bucket_hi;
      mse += CellMse(lo, hi, c);
      lo = hi;
    }
  }
  return 2 * mse;
}

template <int k>
void VerifyStrictlyIncreasingAndInsideBucket() {
  const UniformGridParams& grid = kUniformGrid<k>;
  EXPECT_EQ(&UniformGridForBits(k), &grid) << "k=" << k;
  EXPECT_EQ(grid.max_sub_index, (1 << k) - 1) << "k=" << k;
  for (int bucket = 0; bucket < 8; ++bucket) {
    const float lo = bucket == 0 ? 0.0f : kBoundaries[bucket - 1];
    const float hi = bucket == 7 ? std::numeric_limits<float>::infinity()
                                 : kBoundaries[bucket];
    float prev = lo;
    for (int sub = 0; sub < (1 << k); ++sub) {
      const float c = grid.Centroid(bucket, sub);
      EXPECT_GT(c, prev) << "k=" << k << " bucket=" << bucket << " sub=" << sub;
      EXPECT_LT(c, hi) << "k=" << k << " bucket=" << bucket << " sub=" << sub;
      EXPECT_FLOAT_EQ(grid.Centroid(bucket | 8, sub), -c);
      EXPECT_EQ(grid.Quantize(c, bucket), sub);
      prev = c;
    }
  }
}

TEST(UniformGridTest, CentroidsStrictlyIncreasingAndSelfConsistent) {
  VerifyStrictlyIncreasingAndInsideBucket<1>();
  VerifyStrictlyIncreasingAndInsideBucket<2>();
  VerifyStrictlyIncreasingAndInsideBucket<3>();
  VerifyStrictlyIncreasingAndInsideBucket<4>();
  VerifyStrictlyIncreasingAndInsideBucket<6>();
  VerifyStrictlyIncreasingAndInsideBucket<8>();
}

template <int k>
void VerifyQuantizeBoundariesAndExtremes() {
  const UniformGridParams& grid = kUniformGrid<k>;
  const int num_sub = 1 << k;
  const int max_sub = num_sub - 1;
  for (int bucket = 0; bucket < 8; ++bucket) {
    const float lo = bucket == 0 ? 0.0f : kBoundaries[bucket - 1];
    EXPECT_EQ(grid.Quantize(lo, bucket), 0)
        << "k=" << k << " bucket=" << bucket;
    if (bucket < 7) {
      EXPECT_EQ(grid.Quantize(kBoundaries[bucket], bucket), max_sub)
          << "k=" << k << " bucket=" << bucket;
    }

    const float eps = 1e-3f * grid.signed_step[bucket];
    for (int sub = 0; sub + 1 < num_sub; ++sub) {
      const float mid =
          0.5f * (grid.Centroid(bucket, sub) + grid.Centroid(bucket, sub + 1));
      EXPECT_EQ(grid.Quantize(mid - eps, bucket), sub)
          << "k=" << k << " bucket=" << bucket << " sub=" << sub;
      EXPECT_EQ(grid.Quantize(mid + eps, bucket), sub + 1)
          << "k=" << k << " bucket=" << bucket << " sub=" << sub;
    }

    EXPECT_EQ(grid.Quantize(std::numeric_limits<float>::max(), bucket), max_sub)
        << "k=" << k << " bucket=" << bucket;
    EXPECT_EQ(grid.Quantize(std::numeric_limits<float>::infinity(), bucket),
              max_sub)
        << "k=" << k << " bucket=" << bucket;
    EXPECT_EQ(grid.Quantize(std::numeric_limits<float>::quiet_NaN(), bucket), 0)
        << "k=" << k << " bucket=" << bucket;
  }
}

TEST(UniformGridTest, QuantizeMidpointsBoundariesAndExtremes) {
  VerifyQuantizeBoundariesAndExtremes<1>();
  VerifyQuantizeBoundariesAndExtremes<2>();
  VerifyQuantizeBoundariesAndExtremes<3>();
  VerifyQuantizeBoundariesAndExtremes<4>();
  VerifyQuantizeBoundariesAndExtremes<6>();
  VerifyQuantizeBoundariesAndExtremes<8>();
}

template <int k>
void VerifyMseCloseToLloydMax(double max_full_ratio) {
  const auto lloyd = [](int b, int s) { return LookupCentroidPos<k>(b, s); };
  const auto uniform = [](int b, int s) {
    return kUniformGrid<k>.Centroid(b, s);
  };
  // Across bounded buckets 0..6, the per-bucket uniform grid is within 1.5% of
  // unrestricted Lloyd-Max for all k.
  EXPECT_LT(QuantizationMse<k>(uniform, /*num_buckets=*/7) /
                QuantizationMse<k>(lloyd, /*num_buckets=*/7),
            1.015)
      << "k=" << k;
  EXPECT_LT(QuantizationMse<k>(uniform, /*num_buckets=*/8) /
                QuantizationMse<k>(lloyd, /*num_buckets=*/8),
            max_full_ratio)
      << "k=" << k;
}

TEST(UniformGridTest, MseCloseToLloydMax) {
  VerifyMseCloseToLloydMax<1>(1.001);
  VerifyMseCloseToLloydMax<2>(1.05);
  VerifyMseCloseToLloydMax<3>(1.12);
  VerifyMseCloseToLloydMax<4>(1.22);
  VerifyMseCloseToLloydMax<6>(1.46);
  VerifyMseCloseToLloydMax<8>(1.76);
}

TEST(UniformGridDeathTest, UniformGridForBitsAbortsOnUnsupportedBitWidth) {
  for (const int invalid_bits : {0, 5, 7, 12}) {
    EXPECT_DEATH(static_cast<void>(UniformGridForBits(invalid_bits)), "");
  }
}

}  // namespace
}  // namespace ginger::turboquant_codebooks
