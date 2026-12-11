#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "../../include/sheath_boundary_fci.hxx"

using hermes::limitFree;
using hermes::limit_free_min_ratio;

namespace {

/// Values of the upstream quantity fm around zero, around the limit
/// limit_free_min_ratio * fc and well above fc, sorted ascending
std::vector<BoutReal> upstreamValues(BoutReal fc) {
  std::vector<BoutReal> fm;
  for (int i = -2000; i <= 3000; ++i) {
    fm.push_back(1e-3 * i * fc);
  }
  for (int k = -300; k <= 0; ++k) {
    fm.push_back(std::pow(10.0, k) * fc);
    fm.push_back(-std::pow(10.0, k) * fc);
  }
  fm.push_back(0.0);
  for (int i = -10; i <= 10; ++i) {
    fm.push_back(limit_free_min_ratio * fc * (1.0 + 1e-12 * i));
  }
  std::sort(fm.begin(), fm.end());
  return fm;
}

} // namespace

TEST(SheathBoundaryFciLimitFree, ExponentialUnchangedAboveLimit) {
  for (const BoutReal fc : {1.0, 0.3, 2.5e3, 1e-6}) {
    for (const BoutReal ratio : {limit_free_min_ratio, 0.5, 1.0, 3.0, 1e5}) {
      const BoutReal fm = ratio * fc;
      EXPECT_EQ(limitFree(fm, fc, 1), SQ(fc) / fm);
      if (fm >= fc) {
        EXPECT_EQ(limitFree(fm, fc, 0), SQ(fc) / fm);
      }
    }
  }
}

TEST(SheathBoundaryFciLimitFree, Mode0NeumannIfIncreasing) {
  for (const BoutReal fc : {1.0, 0.3, 2.5e3}) {
    for (const BoutReal fm : {0.999 * fc, 0.5 * fc, 0.05 * fc, 1e-9, 0.0, -1.0}) {
      EXPECT_EQ(limitFree(fm, fc, 0), fc);
    }
  }
}

TEST(SheathBoundaryFciLimitFree, BoundedForSmallUpstream) {
  const BoutReal fc = 1.0;
  const BoutReal bound = fc / limit_free_min_ratio;
  for (const BoutReal fm : {1e-2, 1e-9, 1e-10, 1e-11, 1e-300, 0.0, -1e-300, -1e-12,
                            -1.0, -1e10}) {
    for (const int mode : {0, 1}) {
      const BoutReal fp = limitFree(fm, fc, mode);
      EXPECT_TRUE(std::isfinite(fp)) << "fm = " << fm << ", mode " << mode;
      EXPECT_GT(fp, 0.0) << "fm = " << fm << ", mode " << mode;
      EXPECT_LE(fp, bound) << "fm = " << fm << ", mode " << mode;
    }
  }
  EXPECT_DOUBLE_EQ(limitFree(limit_free_min_ratio * fc, fc, 1), bound);
  EXPECT_DOUBLE_EQ(limitFree(0.5 * limit_free_min_ratio * fc, fc, 1),
                   0.5 * (fc + bound));
}

TEST(SheathBoundaryFciLimitFree, NeumannForNonPositiveUpstream) {
  for (const BoutReal fc : {1.0, 0.3, 2.5e3}) {
    for (const BoutReal fm : {0.0, -1e-300, -1e-12, -1.0, -1e10}) {
      for (const int mode : {0, 1}) {
        EXPECT_EQ(limitFree(fm, fc, mode), fc) << "fm = " << fm << ", fc = " << fc;
      }
    }
  }
}

TEST(SheathBoundaryFciLimitFree, NeumannForNonPositiveCurrent) {
  for (const BoutReal fc : {0.0, -1e-12, -1.0}) {
    for (const BoutReal fm : {-1.0, 0.0, 1e-11, 1e-9, 1.0}) {
      for (const int mode : {0, 1}) {
        EXPECT_EQ(limitFree(fm, fc, mode), fc) << "fm = " << fm << ", fc = " << fc;
      }
    }
  }
}

TEST(SheathBoundaryFciLimitFree, ContinuousInUpstream) {
  // The largest slope |d fp / d fm| is fc^2 / fm^2 = 1 / ratio^2 at
  // fm = ratio * fc; below it the slope is (1 / ratio - 1) / ratio
  for (const BoutReal fc : {1.0, 1e-6, 2.5e3}) {
    const auto fm = upstreamValues(fc);
    const BoutReal max_slope = 1.0 / SQ(limit_free_min_ratio);
    for (const int mode : {0, 1}) {
      for (std::size_t i = 1; i < fm.size(); ++i) {
        const BoutReal jump =
            std::abs(limitFree(fm[i], fc, mode) - limitFree(fm[i - 1], fc, mode));
        EXPECT_LE(jump, max_slope * (fm[i] - fm[i - 1]) + 1e-12 * fc)
            << "fm from " << fm[i - 1] << " to " << fm[i] << ", fc = " << fc
            << ", mode " << mode;
      }
    }
  }
}

TEST(SheathBoundaryFciLimitFree, LinearMode) {
  EXPECT_EQ(limitFree(2.0, 1.0, 2), 0.0);
  EXPECT_EQ(limitFree(0.5, 1.0, 2), 1.5);
  EXPECT_THROW(limitFree(1.0, 1.0, 3), BoutException);
}

TEST(SheathBoundaryFciLimitFree, LinearModeSmallUpstream) {
  // Below 1e-10 the guard value is the current value (Neumann)
  EXPECT_EQ(limitFree(1e-11, 1.0, 2), 1.0);
  EXPECT_EQ(limitFree(0.0, 2.5, 2), 2.5);
  EXPECT_EQ(limitFree(-1.0, 0.3, 2), 0.3);
}

TEST(SheathBoundaryFciLimitFree, ExponentialForTinyUpstreamAboveLimit) {
  // fm < 1e-10 but fm >= limit_free_min_ratio * fc: fc^2 / fm, not fc
  const BoutReal fc = 1e-11;
  const BoutReal fm = 5e-11;
  ASSERT_LT(fm, 1e-10);
  ASSERT_GE(fm, limit_free_min_ratio * fc);
  for (const int mode : {0, 1}) {
    if (mode == 0 && fm < fc) {
      continue;
    }
    EXPECT_EQ(limitFree(fm, fc, mode), SQ(fc) / fm);
  }
  EXPECT_DOUBLE_EQ(limitFree(fm, fc, 1), 2e-12);
}

#if CHECKLEVEL >= 2
TEST(SheathBoundaryFciLimitFree, NonFiniteThrows) {
  const BoutReal nan = std::nan("");
  EXPECT_THROW(limitFree(nan, 1.0, 1), BoutException);
  EXPECT_THROW(limitFree(1.0, nan, 1), BoutException);
}
#endif
