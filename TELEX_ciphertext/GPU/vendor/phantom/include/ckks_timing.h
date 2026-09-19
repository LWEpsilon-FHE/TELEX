#pragma once

#include <chrono>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace phantom::instrumentation {

struct CkksEncodeTimingSnapshot {
    std::uint64_t calls{};
    std::uint64_t nanoseconds{};
};

void acquire_ckks_encode_timing() noexcept;
void release_ckks_encode_timing() noexcept;
void reset_ckks_encode_timing() noexcept;
[[nodiscard]] CkksEncodeTimingSnapshot ckks_encode_timing() noexcept;

class ScopedCkksEncodeTiming final {
public:
    explicit ScopedCkksEncodeTiming(cudaStream_t stream);
    ~ScopedCkksEncodeTiming() noexcept;

    ScopedCkksEncodeTiming(const ScopedCkksEncodeTiming &) = delete;
    ScopedCkksEncodeTiming &operator=(const ScopedCkksEncodeTiming &) = delete;

    void finish();

private:
    using Clock = std::chrono::steady_clock;
    cudaStream_t stream_{};
    Clock::time_point start_{};
    bool active_{};
};

} // namespace phantom::instrumentation
