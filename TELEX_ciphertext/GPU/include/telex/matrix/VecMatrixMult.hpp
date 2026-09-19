#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace telex::vector {

std::vector<PhantomCiphertext> VecPlainMatrixMult_full(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params);

PhantomCiphertext VecCipherVectorMult_single_head(
    const PhantomCiphertext &enc_vec_0,
    const PhantomCiphertext &enc_vec_1,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params);

std::vector<PhantomCiphertext> VecPlainMatrixMult_row(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params);

PhantomPlaintext encode_bsgs_diagonal(
    const std::vector<double> &diagonal,
    std::size_t bsz,
    const he::gpu::Runtime &runtime,
    he::gpu::parallel::WorkerContext &worker,
    he::gpu::LogicalLevel level,
    double scale);

class BsgsDiagonalCache {
public:
  struct Storage final {
    Storage(std::size_t block_size_arg,
            std::size_t input_ciphertext_count_arg,
            std::size_t output_ciphertext_count_arg,
            std::size_t baby_step_count_arg,
            std::size_t giant_step_count_arg,
            std::vector<double> values_arg)
        : block_size(block_size_arg),
          input_ciphertext_count(input_ciphertext_count_arg),
          output_ciphertext_count(output_ciphertext_count_arg),
          baby_step_count(baby_step_count_arg),
          giant_step_count(giant_step_count_arg),
          values(std::move(values_arg)) {}

    std::size_t block_size{};
    std::size_t input_ciphertext_count{};
    std::size_t output_ciphertext_count{};
    std::size_t baby_step_count{};
    std::size_t giant_step_count{};
    std::vector<double> values;
  };

  BsgsDiagonalCache() = default;
  BsgsDiagonalCache(std::size_t block_size,
                    std::size_t input_ciphertext_count,
                    std::size_t output_ciphertext_count,
                    std::size_t baby_step_count,
                    std::size_t giant_step_count,
                    std::vector<double> values)
      : storage_(std::make_shared<const Storage>(
            block_size, input_ciphertext_count, output_ciphertext_count,
            baby_step_count, giant_step_count, std::move(values))) {}
  BsgsDiagonalCache(const BsgsDiagonalCache &) = default;
  BsgsDiagonalCache &operator=(const BsgsDiagonalCache &) = default;
  BsgsDiagonalCache(BsgsDiagonalCache &&other) noexcept
      : storage_(other.storage_) {}
  BsgsDiagonalCache &operator=(BsgsDiagonalCache &&other) noexcept {
    storage_ = other.storage_;
    return *this;
  }

  [[nodiscard]] bool empty() const noexcept { return storage_ == nullptr; }
  [[nodiscard]] std::size_t block_size() const noexcept {
    return storage_ == nullptr ? 0 : storage_->block_size;
  }
  [[nodiscard]] std::size_t input_ciphertext_count() const noexcept {
    return storage_ == nullptr ? 0 : storage_->input_ciphertext_count;
  }
  [[nodiscard]] std::size_t output_ciphertext_count() const noexcept {
    return storage_ == nullptr ? 0 : storage_->output_ciphertext_count;
  }
  [[nodiscard]] std::size_t baby_step_count() const noexcept {
    return storage_ == nullptr ? 0 : storage_->baby_step_count;
  }
  [[nodiscard]] std::size_t giant_step_count() const noexcept {
    return storage_ == nullptr ? 0 : storage_->giant_step_count;
  }
  [[nodiscard]] const std::vector<double> &values() const noexcept {
    static const std::vector<double> empty_values;
    return storage_ == nullptr ? empty_values : storage_->values;
  }
  [[nodiscard]] const std::shared_ptr<const Storage> &identity() const noexcept {
    return storage_;
  }

private:
  std::shared_ptr<const Storage> storage_;
};

struct BsgsLayout {
  std::size_t baby_step_count{};
  std::size_t giant_step_count{};
};

struct QkvProjectionResult {
  std::vector<PhantomCiphertext> query;
  std::vector<PhantomCiphertext> key;
  std::vector<PhantomCiphertext> value;
};

struct PairProjectionResult {
  std::vector<PhantomCiphertext> first;
  std::vector<PhantomCiphertext> second;
};

struct BsgsProjectionTiming {
  double input_rotation_wall_seconds{};
  double output_wall_seconds{};
  double total_wall_seconds{};
};

class BsgsPlaintextProvider {
public:
  virtual ~BsgsPlaintextProvider() = default;

  virtual void validate_projection(
      const std::vector<const BsgsDiagonalCache *> &ordered_caches,
      std::size_t bsz,
      const he::gpu::Runtime &application_runtime,
      he::gpu::LogicalLevel level,
      double scale) const {
    static_cast<void>(ordered_caches);
    static_cast<void>(bsz);
    static_cast<void>(application_runtime);
    static_cast<void>(level);
    static_cast<void>(scale);
  }

  virtual const PhantomPlaintext &plaintext(
      std::size_t plaintext_ordinal,
      std::size_t bsz,
      const he::gpu::Runtime &application_runtime,
      he::gpu::parallel::WorkerContext &application_worker,
      he::gpu::LogicalLevel level,
      double scale) const = 0;
};

[[nodiscard]] BsgsLayout select_bsgs_layout(
    std::size_t input_ciphertext_count,
    std::size_t combined_output_ciphertext_count,
    std::size_t block_size);

BsgsDiagonalCache make_bsgs_diagonal_cache(
    const Matrix &weight_matrix,
    std::size_t block_size);

BsgsDiagonalCache make_bsgs_diagonal_cache(
    const Matrix &weight_matrix,
    std::size_t block_size,
    BsgsLayout layout);

std::vector<PhantomCiphertext> VecPlainMatrixMult_fused_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const std::vector<const BsgsDiagonalCache *> &ordered_caches,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider = nullptr,
    BsgsProjectionTiming *timing = nullptr);

std::vector<PhantomCiphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params);

QkvProjectionResult VecPlainMatrixMult_qkv_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const BsgsDiagonalCache &query_cache,
    const BsgsDiagonalCache &key_cache,
    const BsgsDiagonalCache &value_cache,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider = nullptr);

PairProjectionResult VecPlainMatrixMult_pair_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const BsgsDiagonalCache &first_cache,
    const BsgsDiagonalCache &second_cache,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider = nullptr);

std::vector<PhantomCiphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const BsgsDiagonalCache &diagonal_cache,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider = nullptr,
    BsgsProjectionTiming *timing = nullptr);

} // namespace telex::vector
