#include "he/timing/plaintext_encode.hpp"

#include <stdexcept>

namespace he::plaintext_encode_timing {
namespace {

std::atomic<ScopedPlaintextEncodeTiming *> active{nullptr};

} // namespace

namespace detail {

ScopedPlaintextEncodeTiming *active_collector() noexcept {
  return active.load(std::memory_order_acquire);
}

void record_plaintext_encode(
    ScopedPlaintextEncodeTiming *collector,
    std::chrono::nanoseconds elapsed) noexcept {
  if (!collector) {
    return;
  }
  collector->work_nanoseconds_.fetch_add(
      static_cast<std::uint64_t>(elapsed.count()),
      std::memory_order_relaxed);
  collector->calls_.fetch_add(1, std::memory_order_relaxed);
}

} // namespace detail

ScopedPlaintextEncodeTiming::ScopedPlaintextEncodeTiming(
    PlaintextEncodeTiming &timing)
    : timing_(&timing), active_(true) {
  *timing_ = {};
  ScopedPlaintextEncodeTiming *expected = nullptr;
  if (!active.compare_exchange_strong(
          expected, this, std::memory_order_release,
          std::memory_order_relaxed)) {
    active_ = false;
    throw std::logic_error(
        "Plaintext encode timing scopes must not overlap or nest.");
  }
}

ScopedPlaintextEncodeTiming::~ScopedPlaintextEncodeTiming() noexcept {
  finish();
}

void ScopedPlaintextEncodeTiming::finish() noexcept {
  if (!active_) {
    return;
  }

  ScopedPlaintextEncodeTiming *expected = this;
  (void)active.compare_exchange_strong(
      expected, nullptr, std::memory_order_acq_rel,
      std::memory_order_relaxed);
  timing_->work_seconds =
      static_cast<double>(work_nanoseconds_.load(std::memory_order_relaxed)) *
      1.0e-9;
  timing_->calls = calls_.load(std::memory_order_relaxed);
  active_ = false;
}

} // namespace he::plaintext_encode_timing
