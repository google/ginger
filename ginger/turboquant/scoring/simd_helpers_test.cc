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

// Multi-target Highway unit tests for uniform-grid centroid lookup in
// simd_helpers-inl.h.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ginger/internal/gunit_support.h"
#include "ginger/turboquant/codebooks/uniform_grid.h"

#undef HWY_TARGET_INCLUDE
// clang-format off
#define HWY_TARGET_INCLUDE "ginger/turboquant/scoring/simd_helpers_test.cc"
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();

#include "ginger/turboquant/scoring/simd_helpers-inl.h"  // NOLINT

namespace hwy {
namespace HWY_NAMESPACE {
namespace {

namespace hn = hwy::HWY_NAMESPACE;

template <int k, class Float>
void VerifyUniformGridLookupForTag(Float df) {
  const hn::RebindToUnsigned<Float> du;
  const hn::RebindToSigned<Float> di;
  const size_t N = hn::Lanes(df);
  const auto& grid = ::ginger::turboquant_codebooks::kUniformGrid<k>;

  const size_t total = size_t{16} << k;
  const size_t padded = hwy::RoundUpTo(total, N);
  std::vector<uint32_t> codes(padded, 0);
  std::vector<uint32_t> extra(padded, 0);
  for (size_t i = 0; i < total; ++i) {
    codes[i] = static_cast<uint32_t>(i & 15);
    extra[i] = static_cast<uint32_t>(i >> 4);
  }

  std::vector<float> direct_out(padded);
  std::vector<float> dispatched_out(padded);
  for (size_t i = 0; i < padded; i += N) {
    const auto c_vec = hn::LoadU(du, codes.data() + i);
    const auto e_vec = hn::LoadU(du, extra.data() + i);
    hn::StoreU(ginger::HWY_NAMESPACE::turboquant_internal::
                   LookupUniformGridCentroid<k>(df, du, di, c_vec, e_vec),
               df, direct_out.data() + i);
    hn::StoreU(ginger::HWY_NAMESPACE::turboquant_internal::
                   UniformGridCodebook<k>::LookupSimd(df, du, di, c_vec, e_vec),
               df, dispatched_out.data() + i);
  }

  for (size_t i = 0; i < total; ++i) {
    const uint8_t code = static_cast<uint8_t>(codes[i]);
    const float sub = static_cast<float>(extra[i]);
    const float fused =
        std::fma(grid.signed_step[code], sub, grid.signed_shift[code]);
    const float unfused = grid.Centroid(code, static_cast<uint8_t>(extra[i]));
    EXPECT_TRUE(direct_out[i] == fused || direct_out[i] == unfused)
        << "k=" << k << " N=" << N << " code=" << static_cast<int>(code)
        << " sub=" << extra[i] << " got=" << direct_out[i]
        << " fused=" << fused << " unfused=" << unfused;
    EXPECT_EQ(dispatched_out[i], direct_out[i])
        << "k=" << k << " N=" << N << " i=" << i;
    EXPECT_EQ(ginger::HWY_NAMESPACE::turboquant_internal::
                  UniformGridCodebook<k>::LookupScalar(
                      code, static_cast<uint8_t>(extra[i])),
              unfused);
  }
}

template <int k>
void VerifyUniformGridLookupAllTags() {
  // Exercises N == 16 (AVX-512), N == 8 (AVX2), and N <= 4 (SSE/NEON/scalar).
  VerifyUniformGridLookupForTag<k>(hn::CappedTag<float, 16>());
  // Explicitly exercises the N == 4 TwoTablesLookupLanes path on wider targets.
  VerifyUniformGridLookupForTag<k>(hn::CappedTag<float, 4>());
  // Explicitly exercises the GatherIndex fallback (N < 4) on all targets.
  VerifyUniformGridLookupForTag<k>(hn::CappedTag<float, 1>());
}

HWY_NOINLINE void TestLookupUniformGridCentroidAllBitWidths() {
  VerifyUniformGridLookupAllTags<1>();
  VerifyUniformGridLookupAllTags<2>();
  VerifyUniformGridLookupAllTags<3>();
  VerifyUniformGridLookupAllTags<4>();
  VerifyUniformGridLookupAllTags<6>();
  VerifyUniformGridLookupAllTags<8>();
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
namespace {
HWY_BEFORE_TEST(SimdHelpersTest);
HWY_EXPORT_AND_TEST_P(SimdHelpersTest,
                      TestLookupUniformGridCentroidAllBitWidths);
HWY_AFTER_TEST();
}  // namespace
}  // namespace hwy
HWY_TEST_MAIN();
#endif
