#pragma once

#include "he/timing/plaintext_encode.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <utility>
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

[[nodiscard]] BootstrapBatchTiming summarize_parallel_batch(
    double wall_seconds, const std::vector<BootstrapTiming> &call_timings);

namespace detail {

[[nodiscard]] bool has_active_timing() noexcept;
void record_plaintext_encode(double seconds) noexcept;
BootstrapTiming *exchange_active_timing(BootstrapTiming *timing) noexcept;

} // namespace detail

class ScopedBootstrapTiming {
 public:
  explicit ScopedBootstrapTiming(BootstrapTiming &timing) noexcept;
  ~ScopedBootstrapTiming() noexcept;

  ScopedBootstrapTiming(const ScopedBootstrapTiming &) = delete;
  ScopedBootstrapTiming &operator=(const ScopedBootstrapTiming &) = delete;
  ScopedBootstrapTiming(ScopedBootstrapTiming &&) = delete;
  ScopedBootstrapTiming &operator=(ScopedBootstrapTiming &&) = delete;

  void finish() noexcept;

 private:
  using Clock = std::chrono::steady_clock;

  BootstrapTiming *timing_{};
  BootstrapTiming *previous_{};
  Clock::time_point start_{};
  bool active_{};
};

template <typename Callable>
void measure_plaintext_encode(Callable &&callable) {
  if (!detail::has_active_timing()) {
    std::forward<Callable>(callable)();
    return;
  }

  const auto start = std::chrono::steady_clock::now();
  try {
    std::forward<Callable>(callable)();
  } catch (...) {
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    detail::record_plaintext_encode(seconds);
    throw;
  }

  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();
  detail::record_plaintext_encode(seconds);
}

template <typename... Args>
void encode_plaintext(seal::CKKSEncoder &encoder, Args &&...args) {
  measure_plaintext_encode([&] {
    plaintext_encode_timing::encode_plaintext(
        encoder, std::forward<Args>(args)...);
  });
}

void add_const_inplace(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::Ciphertext &encrypted, double value);

void add_const(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    const seal::Ciphertext &encrypted, double value,
    seal::Ciphertext &destination);

void multiply_const_inplace(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::Ciphertext &encrypted, double value);

void multiply_const(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    const seal::Ciphertext &encrypted, double value,
    seal::Ciphertext &destination);

void add_inplace_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2);

void add_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, const seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, seal::Ciphertext &destination);

void sub_inplace_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2);

void sub_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, const seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, seal::Ciphertext &destination);

void multiply_inplace_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, const seal::RelinKeys &relin_keys);

void multiply_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, const seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, const seal::RelinKeys &relin_keys,
    seal::Ciphertext &destination);

template <typename T>
void multiply_vector_inplace(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::Ciphertext &encrypted, const std::vector<T> &value) {
  seal::Plaintext vector_plain;
  encode_plaintext(encoder, value, encrypted.scale(), vector_plain);
  evaluator.mod_switch_to_inplace(vector_plain, encrypted.parms_id());
  evaluator.multiply_plain_inplace(encrypted, vector_plain);
}

template <typename T>
void multiply_vector(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    const seal::Ciphertext &encrypted, const std::vector<T> &value,
    seal::Ciphertext &destination) {
  destination = encrypted;
  multiply_vector_inplace(evaluator, encoder, destination, value);
}

template <typename T>
void multiply_vector_inplace_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::Ciphertext &encrypted, const std::vector<T> &value) {
  multiply_vector_inplace(evaluator, encoder, encrypted, value);
}

template <typename T>
void multiply_vector_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    const seal::Ciphertext &encrypted, const std::vector<T> &value,
    seal::Ciphertext &destination) {
  destination = encrypted;
  multiply_vector_inplace_reduced_error(
      evaluator, encoder, destination, value);
}

} // namespace he::bootstrap_timing
