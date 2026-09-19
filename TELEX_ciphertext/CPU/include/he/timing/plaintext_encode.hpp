#pragma once

#include <seal/seal.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <utility>

namespace he::plaintext_encode_timing {

// Sum of time spent inside CKKSEncoder::encode calls. In a parallel stage this
// is worker work, not a wall-time component: encode calls can overlap each
// other and HE work on other workers.
struct PlaintextEncodeTiming {
  double work_seconds{};
  std::uint64_t calls{};

  PlaintextEncodeTiming &operator+=(
      const PlaintextEncodeTiming &other) noexcept {
    work_seconds += other.work_seconds;
    calls += other.calls;
    return *this;
  }
};

class ScopedPlaintextEncodeTiming;

namespace detail {

[[nodiscard]] ScopedPlaintextEncodeTiming *active_collector() noexcept;
void record_plaintext_encode(
    ScopedPlaintextEncodeTiming *collector,
    std::chrono::nanoseconds elapsed) noexcept;

} // namespace detail

// Installs one process-wide collector so OpenMP workers spawned by an online
// stage contribute to the same record. Scopes must not overlap or nest. The
// caller must join every worker before finish/destruction.
class ScopedPlaintextEncodeTiming {
 public:
  explicit ScopedPlaintextEncodeTiming(PlaintextEncodeTiming &timing);
  ~ScopedPlaintextEncodeTiming() noexcept;

  ScopedPlaintextEncodeTiming(const ScopedPlaintextEncodeTiming &) = delete;
  ScopedPlaintextEncodeTiming &operator=(
      const ScopedPlaintextEncodeTiming &) = delete;
  ScopedPlaintextEncodeTiming(ScopedPlaintextEncodeTiming &&) = delete;
  ScopedPlaintextEncodeTiming &operator=(
      ScopedPlaintextEncodeTiming &&) = delete;

  void finish() noexcept;

 private:
  friend void detail::record_plaintext_encode(
      ScopedPlaintextEncodeTiming *, std::chrono::nanoseconds) noexcept;

  PlaintextEncodeTiming *timing_{};
  std::atomic<std::uint64_t> work_nanoseconds_{};
  std::atomic<std::uint64_t> calls_{};
  bool active_{};
};

template <typename Callable>
void measure_plaintext_encode(Callable &&callable) {
  ScopedPlaintextEncodeTiming *collector = detail::active_collector();
  if (!collector) {
    std::forward<Callable>(callable)();
    return;
  }

  const auto start = std::chrono::steady_clock::now();
  try {
    std::forward<Callable>(callable)();
  } catch (...) {
    detail::record_plaintext_encode(
        collector,
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start));
    throw;
  }
  detail::record_plaintext_encode(
      collector,
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - start));
}

// Covers every CKKSEncoder::encode overload without modifying SEAL itself.
template <typename... Args>
void encode_plaintext(
    const seal::CKKSEncoder &encoder, Args &&...args) {
  measure_plaintext_encode([&] {
    encoder.encode(std::forward<Args>(args)...);
  });
}

} // namespace he::plaintext_encode_timing
