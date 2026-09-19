#include "he/bootstrapping/timing.hpp"

#include <ckks_timing.h>

namespace he::bootstrap_timing {

BootstrapBatchTiming summarize_serial_batch(
    double wall_seconds, const std::vector<BootstrapTiming> &call_timings) {
  BootstrapBatchTiming result;
  result.wall_seconds = wall_seconds;
  result.bootstrap_calls = call_timings.size();
  for (const auto &call : call_timings) {
    result.plaintext_encode_work_seconds += call.plaintext_encode_seconds;
    result.he_work_seconds += call.he_only_seconds();
    result.plaintext_encode_calls += call.plaintext_encode_calls;
  }
  return result;
}

ScopedBootstrapTiming::ScopedBootstrapTiming(BootstrapTiming &timing) noexcept
    : timing_(&timing), start_(Clock::now()), active_(true) {
  *timing_ = {};
  const auto encoding = phantom::instrumentation::ckks_encode_timing();
  encode_calls_start_ = encoding.calls;
  encode_nanoseconds_start_ = encoding.nanoseconds;
}

ScopedBootstrapTiming::~ScopedBootstrapTiming() noexcept { finish(); }

void ScopedBootstrapTiming::finish() noexcept {
  if (!active_) {
    return;
  }
  timing_->wall_seconds =
      std::chrono::duration<double>(Clock::now() - start_).count();
  const auto encoding = phantom::instrumentation::ckks_encode_timing();
  if (encoding.calls >= encode_calls_start_ &&
      encoding.nanoseconds >= encode_nanoseconds_start_) {
    timing_->plaintext_encode_calls = encoding.calls - encode_calls_start_;
    timing_->plaintext_encode_seconds =
        static_cast<double>(encoding.nanoseconds -
                            encode_nanoseconds_start_) /
        1.0e9;
  }
  active_ = false;
}

} // namespace he::bootstrap_timing
