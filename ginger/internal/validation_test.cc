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

#include "ginger/internal/validation.h"

#include <limits>

#include "gmock/gmock.h"
#include "ginger/internal/gunit_support.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"

namespace ginger::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

TEST(ValidationTest, ValidateRobustPruneAlpha) {
  EXPECT_THAT(ValidateRobustPruneAlpha(1.0f), IsOk());
  EXPECT_THAT(ValidateRobustPruneAlpha(1.2f), IsOk());
  EXPECT_THAT(ValidateRobustPruneAlpha(0.99f),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateRobustPruneAlpha(std::numeric_limits<float>::quiet_NaN()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateRobustPruneAlpha(std::numeric_limits<float>::infinity()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ValidateRobustPruneAlpha(-std::numeric_limits<float>::infinity()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace ginger::internal
