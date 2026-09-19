#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>

#include "he/gpu/parallel/stream.hpp"

class PhantomCiphertext;
class PhantomContext;
class PhantomGaloisKey;
class PhantomPlaintext;
class PhantomPublicKey;
class PhantomRelinKey;
class PhantomSecretKey;

namespace he::gpu {

using NativeLevel = std::size_t;

struct LogicalLevel {
  std::size_t remaining;
};

class LevelMap final {
public:
  constexpr explicit LevelMap(std::size_t max_remaining = 20,
                              NativeLevel first_native = 1) noexcept
      : max_remaining_(max_remaining), first_native_(first_native) {}

  [[nodiscard]] NativeLevel to_native(LogicalLevel logical) const;
  [[nodiscard]] LogicalLevel to_logical(NativeLevel native) const;
  [[nodiscard]] bool can_drop(LogicalLevel from,
                              LogicalLevel to) const noexcept;
  [[nodiscard]] constexpr std::size_t max_remaining() const noexcept {
    return max_remaining_;
  }
  [[nodiscard]] constexpr NativeLevel first_native() const noexcept {
    return first_native_;
  }

private:
  std::size_t max_remaining_;
  NativeLevel first_native_;
};

struct RuntimeConfig {
  static constexpr std::size_t max_workers = 4;
  std::size_t workers = 1;
  int device_id = 0;
  bool isolate_encoding_timing = false;

  [[nodiscard]] static RuntimeConfig from_environment(
      std::string_view worker_variable = "TELEX_GPU_THREADS",
      std::string_view device_variable = "TELEX_GPU_DEVICE",
      std::string_view encoding_timing_variable =
          "TELEX_GPU_ISOLATE_ENCODING_TIMING");
  void validate() const;
};

struct EncodingTiming {
  std::uint64_t calls{};
  double wall_seconds{};
};

class Runtime final {
public:
  using Task = std::function<void(std::size_t, parallel::WorkerContext &)>;

  Runtime(PhantomContext &context, PhantomSecretKey &secret_key,
          PhantomPublicKey &public_key, PhantomRelinKey *relin_key = nullptr,
          PhantomGaloisKey *galois_key = nullptr,
          RuntimeConfig config = RuntimeConfig::from_environment(),
          LevelMap level_map = LevelMap{});
  ~Runtime();

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;
  Runtime(Runtime &&) = delete;
  Runtime &operator=(Runtime &&) = delete;

  [[nodiscard]] const RuntimeConfig &config() const noexcept;
  void reset_encoding_timing() noexcept;
  [[nodiscard]] EncodingTiming encoding_timing() const noexcept;
  [[nodiscard]] int device_id() const noexcept;
  [[nodiscard]] const PhantomContext &context() const noexcept;
  [[nodiscard]] bool covers_rotation_steps(
      const std::vector<int> &steps) const noexcept;
  [[nodiscard]] std::size_t slot_count() const noexcept;
  [[nodiscard]] const LevelMap &level_map() const noexcept;
  [[nodiscard]] static NativeLevel native_level(
      const PhantomCiphertext &cipher) noexcept;
  [[nodiscard]] static NativeLevel native_level(
      const PhantomPlaintext &plain) noexcept;
  [[nodiscard]] LogicalLevel logical_level(
      const PhantomCiphertext &cipher) const;
  [[nodiscard]] LogicalLevel logical_level(const PhantomPlaintext &plain) const;

  void for_each(std::size_t task_count, const Task &task) const;

  [[nodiscard]] PhantomPlaintext encode(parallel::WorkerContext &worker,
                                        const std::vector<double> &values,
                                        double scale,
                                        LogicalLevel level = LogicalLevel{20}) const;
  [[nodiscard]] PhantomPlaintext encode_native(
      parallel::WorkerContext &worker, const std::vector<double> &values,
      double scale, NativeLevel level) const;
  [[nodiscard]] PhantomPlaintext encode_constant(
      parallel::WorkerContext &worker, double value, double scale,
      LogicalLevel level = LogicalLevel{20}) const;
  [[nodiscard]] std::vector<double> decode(parallel::WorkerContext &worker,
                                           const PhantomPlaintext &plain) const;
  [[nodiscard]] PhantomCiphertext encrypt(parallel::WorkerContext &worker,
                                          const PhantomPlaintext &plain) const;
  [[nodiscard]] PhantomPlaintext decrypt(parallel::WorkerContext &worker,
                                         const PhantomCiphertext &cipher) const;

  [[nodiscard]] PhantomCiphertext add(parallel::WorkerContext &worker,
                                      const PhantomCiphertext &lhs,
                                      const PhantomCiphertext &rhs) const;
  [[nodiscard]] PhantomCiphertext add_plain(parallel::WorkerContext &worker,
                                            const PhantomCiphertext &lhs,
                                            const PhantomPlaintext &rhs) const;
  void add_inplace(parallel::WorkerContext &worker, PhantomCiphertext &lhs,
                   const PhantomCiphertext &rhs) const;
  [[nodiscard]] PhantomCiphertext negate(parallel::WorkerContext &worker,
                                         const PhantomCiphertext &cipher) const;
  [[nodiscard]] PhantomCiphertext sub(parallel::WorkerContext &worker,
                                      const PhantomCiphertext &lhs,
                                      const PhantomCiphertext &rhs) const;
  [[nodiscard]] PhantomCiphertext sub_plain(parallel::WorkerContext &worker,
                                            const PhantomCiphertext &lhs,
                                            const PhantomPlaintext &rhs) const;
  [[nodiscard]] PhantomCiphertext multiply(parallel::WorkerContext &worker,
                                           const PhantomCiphertext &lhs,
                                           const PhantomCiphertext &rhs) const;
  [[nodiscard]] PhantomCiphertext square(
      parallel::WorkerContext &worker,
      const PhantomCiphertext &cipher) const;
  [[nodiscard]] PhantomCiphertext multiply_plain(
      parallel::WorkerContext &worker, const PhantomCiphertext &lhs,
      const PhantomPlaintext &rhs) const;
  void multiply_inplace(parallel::WorkerContext &worker,
                        PhantomCiphertext &lhs,
                        const PhantomCiphertext &rhs) const;
  void square_inplace(parallel::WorkerContext &worker,
                      PhantomCiphertext &cipher) const;
  void multiply_plain_inplace(parallel::WorkerContext &worker,
                              PhantomCiphertext &lhs,
                              const PhantomPlaintext &rhs) const;
  [[nodiscard]] PhantomCiphertext rotate(parallel::WorkerContext &worker,
                                         const PhantomCiphertext &cipher,
                                         int step) const;
  void rotate_inplace(parallel::WorkerContext &worker,
                      PhantomCiphertext &cipher, int step) const;
  [[nodiscard]] PhantomCiphertext conjugate(
      parallel::WorkerContext &worker,
      const PhantomCiphertext &cipher) const;
  void conjugate_inplace(parallel::WorkerContext &worker,
                         PhantomCiphertext &cipher) const;
  [[nodiscard]] PhantomCiphertext relinearize(
      parallel::WorkerContext &worker, const PhantomCiphertext &cipher) const;
  void relinearize_inplace(parallel::WorkerContext &worker,
                           PhantomCiphertext &cipher) const;
  [[nodiscard]] PhantomCiphertext rescale_to_next(
      parallel::WorkerContext &worker, const PhantomCiphertext &cipher) const;
  void rescale_to_next_inplace(parallel::WorkerContext &worker,
                               PhantomCiphertext &cipher) const;
  [[nodiscard]] PhantomCiphertext mod_switch_to(
      parallel::WorkerContext &worker, const PhantomCiphertext &cipher,
      LogicalLevel target) const;
  [[nodiscard]] PhantomCiphertext mod_switch_to_native(
      parallel::WorkerContext &worker, const PhantomCiphertext &cipher,
      NativeLevel target) const;
  [[nodiscard]] PhantomPlaintext mod_switch_to(
      parallel::WorkerContext &worker, const PhantomPlaintext &plain,
      LogicalLevel target) const;
  [[nodiscard]] PhantomPlaintext mod_switch_to_native(
      parallel::WorkerContext &worker, const PhantomPlaintext &plain,
      NativeLevel target) const;

  [[nodiscard]] PhantomCiphertext deep_copy(
      parallel::WorkerContext &worker, const PhantomCiphertext &source) const;
  [[nodiscard]] PhantomPlaintext deep_copy(
      parallel::WorkerContext &worker, const PhantomPlaintext &source) const;

private:
  class Impl;

  void check_worker(parallel::WorkerContext &worker) const;
  void check_native_level(NativeLevel level) const;
  void validate_scale(double scale, NativeLevel level,
                      const char *operation) const;
  void validate_ciphertext(const PhantomCiphertext &cipher,
                           const char *operation) const;
  void validate_plaintext(const PhantomPlaintext &plain,
                          const char *operation) const;
  void validate_add_operands(const PhantomCiphertext &lhs,
                             const PhantomCiphertext &rhs,
                             const char *operation) const;
  void validate_plain_operand(const PhantomCiphertext &lhs,
                              const PhantomPlaintext &rhs,
                              const char *operation) const;
  void validate_multiply_operands(const PhantomCiphertext &lhs,
                                  const PhantomCiphertext &rhs,
                                  const char *operation) const;
  void localize_inplace(parallel::WorkerContext &worker,
                        PhantomCiphertext &cipher,
                        const char *operation) const;

  PhantomContext *context_;
  PhantomSecretKey *secret_key_;
  PhantomPublicKey *public_key_;
  PhantomRelinKey *relin_key_;
  PhantomGaloisKey *galois_key_;
  RuntimeConfig config_;
  LevelMap level_map_;
  std::unique_ptr<Impl> impl_;
};

} // namespace he::gpu
