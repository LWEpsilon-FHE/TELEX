#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace he::bootstrap_timing {

struct BootstrapTiming {
  double wall_seconds{};
  double plaintext_encode_seconds{};
  std::uint64_t plaintext_encode_calls{};

  [[nodiscard]] double he_only_seconds() const noexcept {
    return std::max(0.0, wall_seconds - plaintext_encode_seconds);
  }
};

struct BootstrapBatchTiming {
  double wall_seconds{};
  double plaintext_encode_work_seconds{};
  double he_work_seconds{};
  std::uint64_t plaintext_encode_calls{};
  std::size_t bootstrap_calls{};
};

[[nodiscard]] BootstrapBatchTiming summarize_serial_batch(
    double wall_seconds, const std::vector<BootstrapTiming> &call_timings);

class ScopedBootstrapTiming final {
public:
  explicit ScopedBootstrapTiming(BootstrapTiming &timing) noexcept;
  ~ScopedBootstrapTiming() noexcept;

  ScopedBootstrapTiming(const ScopedBootstrapTiming &) = delete;
  ScopedBootstrapTiming &operator=(const ScopedBootstrapTiming &) = delete;

  void finish() noexcept;

private:
  using Clock = std::chrono::steady_clock;
  BootstrapTiming *timing_{};
  Clock::time_point start_{};
  std::uint64_t encode_calls_start_{};
  std::uint64_t encode_nanoseconds_start_{};
  bool active_{};
};

} // namespace he::bootstrap_timing
