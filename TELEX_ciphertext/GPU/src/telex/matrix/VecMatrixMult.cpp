#include "telex/matrix/VecMatrixMult.hpp"

#include "telex/matrix/RotateMerge.hpp"
#include "telex/matrix/batch_vector_encode_encrypt.hpp"

#include <phantom.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace telex::vector {
namespace {

constexpr std::size_t kBsgsSmallSteps = 8;
constexpr std::size_t kBsgsLargeSteps = 16;
constexpr std::size_t kBsgsBlockSize =
    kBsgsSmallSteps * kBsgsLargeSteps;
constexpr double kScaleRelativeTolerance = 1.0e-6;

struct MatrixShape {
  std::size_t rows;
  std::size_t columns;
};

struct InputMetadata {
  he::gpu::LogicalLevel level;
  double scale;
};

std::size_t checked_product(std::size_t left, std::size_t right,
                            const char *description) {
  if (left != 0 &&
      right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::length_error(std::string(description) + " is too large");
  }
  return left * right;
}

std::size_t checked_sum(std::size_t left, std::size_t right,
                        const char *description) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::length_error(std::string(description) + " is too large");
  }
  return left + right;
}

bool is_power_of_two(std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

bool is_supported_bsgs_layout(BsgsLayout layout,
                              std::size_t block_size) noexcept {
  return block_size == kBsgsBlockSize &&
         ((layout.baby_step_count == kBsgsSmallSteps &&
           layout.giant_step_count == kBsgsLargeSteps) ||
          (layout.baby_step_count == kBsgsLargeSteps &&
           layout.giant_step_count == kBsgsSmallSteps));
}

void validate_bsgs_layout(BsgsLayout layout, std::size_t block_size) {
  if (!is_supported_bsgs_layout(layout, block_size)) {
    throw std::invalid_argument(
        "BSGS layout must be 8x16 or 16x8 for 128 feature blocks");
  }
}

bool scales_close(double left, double right) noexcept {
  return std::isfinite(left) && std::isfinite(right) && left > 0.0 &&
         right > 0.0 &&
         std::abs(left - right) <=
             kScaleRelativeTolerance * std::max(left, right);
}

void validate_scale(double scale) {
  if (!std::isfinite(scale) || scale <= 0.0) {
    throw std::invalid_argument("scale must be finite and positive");
  }
}

MatrixShape validate_weight_matrix(const Matrix &weight_matrix) {
  if (weight_matrix.empty() || weight_matrix.front().empty()) {
    throw std::invalid_argument("weight matrix must not be empty");
  }
  const std::size_t columns = weight_matrix.front().size();
  for (const auto &row : weight_matrix) {
    if (row.size() != columns) {
      throw std::invalid_argument("weight matrix must be rectangular");
    }
    for (double value : row) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            "weight matrix contains a non-finite value");
      }
    }
  }
  return {weight_matrix.size(), columns};
}

std::size_t validate_batch_layout(const he::gpu::Runtime &runtime,
                                  const ModelParams &model_params) {
  if (model_params.bsz == 0) {
    throw std::invalid_argument("batch size must be positive");
  }
  const std::size_t slot_count = runtime.slot_count();
  if (model_params.bsz > slot_count ||
      slot_count % model_params.bsz != 0) {
    throw std::invalid_argument(
        "CKKS slot count must be divisible by batch size");
  }
  return slot_count / model_params.bsz;
}

void validate_ciphertext(const PhantomCiphertext &ciphertext) {
  if (he::gpu::Runtime::native_level(ciphertext) == 0) {
    throw std::invalid_argument(
        "ciphertext does not use a CKKS data-chain level");
  }
  validate_scale(ciphertext.scale());
}

InputMetadata validate_inputs(
    const std::vector<PhantomCiphertext> &ciphertexts,
    const he::gpu::Runtime &runtime,
    std::size_t minimum_remaining_levels) {
  if (ciphertexts.empty()) {
    throw std::invalid_argument("ciphertext input vector must not be empty");
  }

  validate_ciphertext(ciphertexts.front());
  const auto native_level =
      he::gpu::Runtime::native_level(ciphertexts.front());
  const auto logical_level = runtime.logical_level(ciphertexts.front());
  const double scale = ciphertexts.front().scale();
  if (logical_level.remaining < minimum_remaining_levels) {
    throw std::invalid_argument(
        "ciphertext inputs do not have enough remaining levels");
  }

  for (const auto &ciphertext : ciphertexts) {
    validate_ciphertext(ciphertext);
    if (he::gpu::Runtime::native_level(ciphertext) != native_level ||
        !scales_close(ciphertext.scale(), scale)) {
      throw std::invalid_argument(
          "all ciphertext inputs must have matching levels and compatible "
          "scales");
    }
  }
  return {logical_level, scale};
}

InputMetadata validate_pair(const PhantomCiphertext &left,
                            const PhantomCiphertext &right,
                            const he::gpu::Runtime &runtime,
                            std::size_t minimum_remaining_levels) {
  validate_ciphertext(left);
  validate_ciphertext(right);
  if (he::gpu::Runtime::native_level(left) !=
          he::gpu::Runtime::native_level(right) ||
      !scales_close(left.scale(), right.scale())) {
    throw std::invalid_argument(
        "ciphertexts must have matching levels and compatible scales");
  }
  const auto level = runtime.logical_level(left);
  if (level.remaining < minimum_remaining_levels) {
    throw std::invalid_argument(
        "ciphertexts do not have enough remaining levels");
  }
  return {level, left.scale()};
}

int checked_rotation(std::size_t step) {
  if (step > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("rotation step does not fit Phantom's API");
  }
  return static_cast<int>(step);
}

void add_term(PhantomCiphertext &sum, bool &initialized,
              PhantomCiphertext term, const he::gpu::Runtime &runtime,
              he::gpu::parallel::WorkerContext &worker) {
  if (!initialized) {
    sum = std::move(term);
    initialized = true;
    return;
  }
  runtime.add_inplace(worker, sum, term);
}

struct BsgsOutputView {
  const BsgsDiagonalCache *cache;
  std::size_t local_output_ciphertext;
};

std::vector<PhantomCiphertext> apply_bsgs_diagonal_caches(
    const std::vector<PhantomCiphertext> &enc_vec,
    const std::vector<const BsgsDiagonalCache *> &diagonal_caches,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider,
    BsgsProjectionTiming *timing) {
  using Clock = std::chrono::steady_clock;
  const auto total_start = Clock::now();
  const std::size_t block_size =
      validate_batch_layout(runtime, model_params);
  const InputMetadata input_metadata = validate_inputs(enc_vec, runtime, 1);
  if (diagonal_caches.empty()) {
    throw std::invalid_argument(
        "at least one BSGS diagonal cache is required");
  }
  if (block_size != kBsgsBlockSize) {
    throw std::invalid_argument(
        "the current BSGS configuration requires 128 feature blocks per "
        "ciphertext");
  }

  const std::size_t input_ciphertext_count = enc_vec.size();
  std::vector<BsgsOutputView> output_views;
  std::size_t total_outputs = 0;
  BsgsLayout layout{};
  bool layout_initialized = false;
  for (const BsgsDiagonalCache *cache : diagonal_caches) {
    if (cache == nullptr) {
      throw std::invalid_argument(
          "a BSGS diagonal cache pointer must not be null");
    }
    const BsgsLayout cache_layout{cache->baby_step_count(),
                                  cache->giant_step_count()};
    if (cache->block_size() != block_size ||
        !is_supported_bsgs_layout(cache_layout, block_size)) {
      throw std::invalid_argument(
          "the BSGS diagonal cache has an incompatible block layout");
    }
    if (!layout_initialized) {
      layout = cache_layout;
      layout_initialized = true;
    } else if (cache_layout.baby_step_count != layout.baby_step_count ||
               cache_layout.giant_step_count != layout.giant_step_count) {
      throw std::invalid_argument(
          "fused BSGS diagonal caches must use one shared layout");
    }
    if (cache->input_ciphertext_count() != input_ciphertext_count ||
        cache->output_ciphertext_count() == 0) {
      throw std::invalid_argument(
          "ciphertext input size does not match a BSGS diagonal cache");
    }

    std::size_t expected_values = checked_product(
        cache->output_ciphertext_count(), cache_layout.giant_step_count,
        "BSGS cache output/giant dimensions");
    expected_values = checked_product(
        expected_values, input_ciphertext_count,
        "BSGS cache input dimension");
    expected_values = checked_product(
        expected_values, cache_layout.baby_step_count,
        "BSGS cache baby-step dimension");
    expected_values = checked_product(
        expected_values, block_size, "BSGS cache value storage");
    if (cache->values().size() != expected_values) {
      throw std::invalid_argument(
          "BSGS diagonal cache storage has an invalid size");
    }

    total_outputs = checked_sum(total_outputs,
                                cache->output_ciphertext_count(),
                                "combined BSGS output count");
  }

  const std::size_t baby_step_count = layout.baby_step_count;
  const std::size_t giant_step_count = layout.giant_step_count;
  std::size_t plaintexts_per_output = checked_product(
      giant_step_count, input_ciphertext_count,
      "BSGS plaintexts per output/giant dimensions");
  plaintexts_per_output = checked_product(
      plaintexts_per_output, baby_step_count,
      "BSGS plaintexts per output/baby dimensions");
  static_cast<void>(checked_product(
      total_outputs, plaintexts_per_output,
      "combined BSGS plaintext ordinal range"));

  if (plaintext_provider != nullptr) {
    plaintext_provider->validate_projection(
        diagonal_caches, model_params.bsz, runtime,
        input_metadata.level, input_metadata.scale);
  }

  output_views.reserve(total_outputs);
  for (const BsgsDiagonalCache *cache : diagonal_caches) {
    for (std::size_t local_output = 0;
         local_output < cache->output_ciphertext_count(); ++local_output) {
      output_views.push_back({cache, local_output});
    }
  }

  for (std::size_t baby = 1; baby < baby_step_count; ++baby) {
    static_cast<void>(checked_rotation(
        checked_product(baby, model_params.bsz, "baby rotation step")));
  }
  for (std::size_t giant = 1; giant < giant_step_count; ++giant) {
    const std::size_t giant_step = checked_product(
        giant, baby_step_count, "giant rotation block step");
    static_cast<void>(checked_rotation(checked_product(
        giant_step, model_params.bsz, "giant rotation step")));
  }

  const auto input_rotation_start = Clock::now();
  std::vector<std::vector<PhantomCiphertext>> baby_table(
      input_ciphertext_count);
  for (auto &row : baby_table) {
    row.resize(baby_step_count);
  }
  runtime.for_each(
      input_ciphertext_count,
      [&](std::size_t input_ciphertext,
          he::gpu::parallel::WorkerContext &worker) {
        baby_table[input_ciphertext][0] =
            runtime.deep_copy(worker, enc_vec[input_ciphertext]);
        for (std::size_t baby = 1; baby < baby_step_count; ++baby) {
          const int rotation = checked_rotation(
              baby * model_params.bsz);
          baby_table[input_ciphertext][baby] = runtime.rotate(
              worker, enc_vec[input_ciphertext], rotation);
        }
      });

  const auto output_start = Clock::now();
  if (timing != nullptr) {
    timing->input_rotation_wall_seconds =
        std::chrono::duration<double>(output_start - input_rotation_start)
            .count();
  }

  std::vector<PhantomCiphertext> output(output_views.size());
  runtime.for_each(
      output.size(),
      [&](std::size_t output_ciphertext,
          he::gpu::parallel::WorkerContext &worker) {
        const BsgsOutputView &view = output_views[output_ciphertext];
        const BsgsDiagonalCache &cache = *view.cache;
        std::vector<double> diagonal;
        if (plaintext_provider == nullptr) {
          diagonal.resize(block_size);
        }
        PhantomCiphertext output_sum;
        bool output_initialized = false;

        for (std::size_t giant = 0; giant < giant_step_count; ++giant) {
          PhantomCiphertext giant_sum;
          bool giant_initialized = false;
          const std::size_t giant_step = giant * baby_step_count;

          for (std::size_t input_ciphertext = 0;
               input_ciphertext < input_ciphertext_count;
               ++input_ciphertext) {
            for (std::size_t baby = 0; baby < baby_step_count; ++baby) {
              const std::size_t diagonal_index =
                  (((view.local_output_ciphertext * giant_step_count +
                     giant) *
                        input_ciphertext_count +
                    input_ciphertext) *
                       baby_step_count +
                   baby);
              const std::size_t plaintext_ordinal =
                  output_ciphertext * plaintexts_per_output +
                  (giant * input_ciphertext_count + input_ciphertext) *
                      baby_step_count +
                  baby;
              PhantomCiphertext term;
              if (plaintext_provider == nullptr) {
                std::copy_n(
                    cache.values().data() + diagonal_index * block_size,
                    block_size, diagonal.begin());
                auto plaintext = encode_bsgs_diagonal(
                    diagonal, model_params.bsz, runtime, worker,
                    input_metadata.level, input_metadata.scale);
                term = runtime.multiply_plain(
                    worker, baby_table[input_ciphertext][baby], plaintext);
              } else {
                const PhantomPlaintext &plaintext =
                    plaintext_provider->plaintext(
                        plaintext_ordinal, model_params.bsz,
                        runtime, worker, input_metadata.level,
                        input_metadata.scale);
                term = runtime.multiply_plain(
                    worker, baby_table[input_ciphertext][baby], plaintext);
              }
              add_term(giant_sum, giant_initialized, std::move(term),
                       runtime, worker);
            }
          }

          if (!giant_initialized) {
            throw std::logic_error(
                "BSGS giant step produced no ciphertext terms");
          }
          if (giant != 0) {
            runtime.rotate_inplace(
                worker, giant_sum,
                checked_rotation(giant_step * model_params.bsz));
          }
          add_term(output_sum, output_initialized, std::move(giant_sum),
                   runtime, worker);
        }

        if (!output_initialized) {
          throw std::logic_error("BSGS matrix multiplication produced no output");
        }
        runtime.rescale_to_next_inplace(worker, output_sum);
        output[output_ciphertext] = std::move(output_sum);
      });
  if (timing != nullptr) {
    const auto finish = Clock::now();
    timing->output_wall_seconds =
        std::chrono::duration<double>(finish - output_start).count();
    timing->total_wall_seconds =
        std::chrono::duration<double>(finish - total_start).count();
  }
  return output;
}

} // namespace

std::vector<PhantomCiphertext> VecPlainMatrixMult_full(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  const std::size_t block_size =
      validate_batch_layout(runtime, model_params);
  const MatrixShape shape = validate_weight_matrix(weight_matrix);
  if (enc_vec.size() != shape.columns) {
    throw std::invalid_argument(
        "ciphertext input size does not match weight input dimension");
  }
  if (shape.rows % block_size != 0) {
    throw std::invalid_argument(
        "weight output dimension must be a multiple of the block size");
  }
  const InputMetadata input_metadata = validate_inputs(enc_vec, runtime, 1);

  const std::size_t output_count = shape.rows / block_size;
  const std::size_t slot_count = runtime.slot_count();
  std::vector<PhantomCiphertext> output(output_count);
  runtime.for_each(
      output_count,
      [&](std::size_t output_ciphertext,
          he::gpu::parallel::WorkerContext &worker) {
        std::vector<double> packed_weight(slot_count, 0.0);
        PhantomCiphertext sum;
        bool initialized = false;

        for (std::size_t input_feature = 0;
             input_feature < enc_vec.size(); ++input_feature) {
          for (std::size_t output_feature = 0;
               output_feature < block_size; ++output_feature) {
            const double weight =
                weight_matrix[output_ciphertext * block_size +
                              output_feature][input_feature];
            const std::size_t first_slot =
                output_feature * model_params.bsz;
            std::fill_n(packed_weight.begin() +
                            static_cast<std::ptrdiff_t>(first_slot),
                        model_params.bsz, weight);
          }

          auto plaintext = runtime.encode(
              worker, packed_weight, input_metadata.scale,
              input_metadata.level);
          auto term = runtime.multiply_plain(
              worker, enc_vec[input_feature], plaintext);
          add_term(sum, initialized, std::move(term), runtime, worker);
        }
        if (!initialized) {
          throw std::logic_error(
              "matrix multiplication produced no ciphertext terms");
        }
        runtime.rescale_to_next_inplace(worker, sum);
        output[output_ciphertext] = std::move(sum);
      });
  return output;
}

PhantomCiphertext VecCipherVectorMult_single_head(
    const PhantomCiphertext &enc_vec_0,
    const PhantomCiphertext &enc_vec_1,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  static_cast<void>(validate_pair(
      enc_vec_0, enc_vec_1, runtime, 1));
  PhantomCiphertext output;
  runtime.for_each(
      1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
        auto product = runtime.multiply(worker, enc_vec_0, enc_vec_1);
        runtime.relinearize_inplace(worker, product);
        runtime.rescale_to_next_inplace(worker, product);
        output = RotateMerge(
            product, runtime, worker, model_params);
      });
  return output;
}

std::vector<PhantomCiphertext> VecPlainMatrixMult_row(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  const std::size_t block_size =
      validate_batch_layout(runtime, model_params);
  if (!is_power_of_two(block_size)) {
    throw std::invalid_argument(
        "the number of packed features per ciphertext must be a power of "
        "two");
  }
  const MatrixShape shape = validate_weight_matrix(weight_matrix);
  if (checked_product(enc_vec.size(), block_size,
                      "packed input feature count") != shape.columns) {
    throw std::invalid_argument(
        "ciphertext input size does not match weight input dimension");
  }
  if (shape.rows % block_size != 0) {
    throw std::invalid_argument(
        "weight output dimension must be a multiple of the block size");
  }
  const InputMetadata input_metadata = validate_inputs(enc_vec, runtime, 2);

  const std::size_t output_count = shape.rows / block_size;
  const std::size_t slot_count = runtime.slot_count();
  std::vector<PhantomCiphertext> output(output_count);
  runtime.for_each(
      output_count,
      [&](std::size_t output_ciphertext,
          he::gpu::parallel::WorkerContext &worker) {
        std::vector<double> weight_block(block_size, 0.0);
        std::vector<double> mask(slot_count, 0.0);
        PhantomCiphertext packed_output;
        bool packed_initialized = false;

        for (std::size_t mask_position = 0;
             mask_position < block_size; ++mask_position) {
          const std::size_t output_feature =
              output_ciphertext * block_size + mask_position;
          PhantomCiphertext row_sum;
          bool row_initialized = false;

          for (std::size_t input_ciphertext = 0;
               input_ciphertext < enc_vec.size(); ++input_ciphertext) {
            std::copy_n(
                weight_matrix[output_feature].begin() +
                    static_cast<std::ptrdiff_t>(input_ciphertext * block_size),
                block_size, weight_block.begin());
            const auto batched_weight =
                batch_matrix_encode(weight_block, model_params.bsz);
            auto plaintext = runtime.encode(
                worker, batched_weight, input_metadata.scale,
                input_metadata.level);
            auto term = runtime.multiply_plain(
                worker, enc_vec[input_ciphertext], plaintext);
            add_term(row_sum, row_initialized, std::move(term), runtime,
                     worker);
          }
          if (!row_initialized) {
            throw std::logic_error(
                "row matrix multiplication produced no ciphertext terms");
          }

          runtime.rescale_to_next_inplace(worker, row_sum);
          auto merged = RotateMerge(
              row_sum, runtime, worker, model_params);
          std::fill(mask.begin(), mask.end(), 0.0);
          for (std::size_t batch = 0; batch < model_params.bsz; ++batch) {
            mask[mask_position * model_params.bsz + batch] = 1.0;
          }
          auto encoded_mask = runtime.encode(
              worker, mask, merged.scale(), runtime.logical_level(merged));
          runtime.multiply_plain_inplace(worker, merged, encoded_mask);
          add_term(packed_output, packed_initialized, std::move(merged),
                   runtime, worker);
        }

        if (!packed_initialized) {
          throw std::logic_error("row matrix packing produced no output");
        }
        runtime.rescale_to_next_inplace(worker, packed_output);
        output[output_ciphertext] = std::move(packed_output);
      });
  return output;
}

PhantomPlaintext encode_bsgs_diagonal(
    const std::vector<double> &diagonal,
    std::size_t bsz,
    const he::gpu::Runtime &runtime,
    he::gpu::parallel::WorkerContext &worker,
    he::gpu::LogicalLevel level,
    double scale) {
  validate_scale(scale);
  const std::size_t slot_count = runtime.slot_count();
  if (bsz == 0 || bsz > slot_count || slot_count % bsz != 0 ||
      diagonal.size() != slot_count / bsz) {
    throw std::invalid_argument(
        "a BSGS diagonal must contain one value per packed feature block");
  }
  return runtime.encode(
      worker, batch_matrix_encode(diagonal, bsz), scale, level);
}

BsgsLayout select_bsgs_layout(
    std::size_t input_ciphertext_count,
    std::size_t combined_output_ciphertext_count,
    std::size_t block_size) {
  if (input_ciphertext_count == 0 ||
      combined_output_ciphertext_count == 0) {
    throw std::invalid_argument(
        "BSGS input and combined output counts must be positive");
  }
  if (block_size != kBsgsBlockSize) {
    throw std::invalid_argument(
        "the current BSGS configuration requires 128 feature blocks per "
        "ciphertext");
  }
  return input_ciphertext_count < combined_output_ciphertext_count
      ? BsgsLayout{kBsgsLargeSteps, kBsgsSmallSteps}
      : BsgsLayout{kBsgsSmallSteps, kBsgsLargeSteps};
}

namespace {

BsgsDiagonalCache make_bsgs_diagonal_cache_impl(
    const Matrix &weight_matrix,
    MatrixShape shape,
    std::size_t block_size,
    BsgsLayout layout) {
  validate_bsgs_layout(layout, block_size);
  const std::size_t input_ciphertext_count = shape.columns / block_size;
  const std::size_t output_ciphertext_count = shape.rows / block_size;

  std::size_t value_count = checked_product(
      output_ciphertext_count, layout.giant_step_count,
      "BSGS cache output/giant dimensions");
  value_count = checked_product(value_count, input_ciphertext_count,
                                "BSGS cache input dimension");
  value_count = checked_product(value_count, layout.baby_step_count,
                                "BSGS cache baby-step dimension");
  value_count = checked_product(value_count, block_size,
                                "BSGS cache value storage");
  std::vector<double> values(value_count);

  for (std::size_t output_ciphertext = 0;
       output_ciphertext < output_ciphertext_count;
       ++output_ciphertext) {
    for (std::size_t giant = 0; giant < layout.giant_step_count; ++giant) {
      const std::size_t giant_step = giant * layout.baby_step_count;
      for (std::size_t input_ciphertext = 0;
           input_ciphertext < input_ciphertext_count;
           ++input_ciphertext) {
        for (std::size_t baby = 0; baby < layout.baby_step_count; ++baby) {
          const std::size_t diagonal_index =
              (((output_ciphertext * layout.giant_step_count + giant) *
                    input_ciphertext_count +
                input_ciphertext) *
                   layout.baby_step_count +
               baby);
          double *diagonal =
              values.data() + diagonal_index * block_size;
          for (std::size_t slot_block = 0; slot_block < block_size;
               ++slot_block) {
            const std::size_t output_feature =
                (slot_block + block_size - giant_step) % block_size;
            const std::size_t input_feature =
                (slot_block + baby) % block_size;
            diagonal[slot_block] =
                weight_matrix[output_ciphertext * block_size +
                              output_feature]
                             [input_ciphertext * block_size + input_feature];
          }
        }
      }
    }
  }
  return BsgsDiagonalCache(
      block_size, input_ciphertext_count, output_ciphertext_count,
      layout.baby_step_count, layout.giant_step_count, std::move(values));
}

MatrixShape validate_bsgs_weight_matrix(const Matrix &weight_matrix,
                                        std::size_t block_size) {
  if (block_size != kBsgsBlockSize) {
    throw std::invalid_argument(
        "the current BSGS configuration requires 128 feature blocks per "
        "ciphertext");
  }
  const MatrixShape shape = validate_weight_matrix(weight_matrix);
  if (shape.columns % block_size != 0 || shape.rows % block_size != 0) {
    throw std::invalid_argument(
        "weight dimensions must be multiples of the BSGS block size");
  }
  return shape;
}

} // namespace

BsgsDiagonalCache make_bsgs_diagonal_cache(
    const Matrix &weight_matrix,
    std::size_t block_size) {
  const MatrixShape shape =
      validate_bsgs_weight_matrix(weight_matrix, block_size);
  const BsgsLayout layout = select_bsgs_layout(
      shape.columns / block_size, shape.rows / block_size, block_size);
  return make_bsgs_diagonal_cache_impl(
      weight_matrix, shape, block_size, layout);
}

BsgsDiagonalCache make_bsgs_diagonal_cache(
    const Matrix &weight_matrix,
    std::size_t block_size,
    BsgsLayout layout) {
  const MatrixShape shape =
      validate_bsgs_weight_matrix(weight_matrix, block_size);
  return make_bsgs_diagonal_cache_impl(
      weight_matrix, shape, block_size, layout);
}

std::vector<PhantomCiphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  const std::size_t block_size =
      validate_batch_layout(runtime, model_params);
  const BsgsDiagonalCache cache =
      make_bsgs_diagonal_cache(weight_matrix, block_size);
  return VecPlainMatrixMult_diag_bsgs(
      enc_vec, cache, runtime, model_params);
}

std::vector<PhantomCiphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const BsgsDiagonalCache &diagonal_cache,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider,
    BsgsProjectionTiming *timing) {
  return VecPlainMatrixMult_fused_diag_bsgs(
      enc_vec, {&diagonal_cache}, runtime, model_params,
      plaintext_provider, timing);
}

std::vector<PhantomCiphertext> VecPlainMatrixMult_fused_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const std::vector<const BsgsDiagonalCache *> &ordered_caches,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider,
    BsgsProjectionTiming *timing) {
  return apply_bsgs_diagonal_caches(
      enc_vec, ordered_caches, runtime, model_params,
      plaintext_provider, timing);
}

QkvProjectionResult VecPlainMatrixMult_qkv_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const BsgsDiagonalCache &query_cache,
    const BsgsDiagonalCache &key_cache,
    const BsgsDiagonalCache &value_cache,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider) {
  if (model_params.num_heads == 0 || model_params.num_kv_heads == 0 ||
      model_params.num_heads % model_params.num_kv_heads != 0 ||
      model_params.head_size != query_cache.block_size() ||
      query_cache.output_ciphertext_count() != model_params.num_heads ||
      key_cache.output_ciphertext_count() != model_params.num_kv_heads ||
      value_cache.output_ciphertext_count() != model_params.num_kv_heads) {
    throw std::invalid_argument(
        "Q/K/V diagonal caches do not match the one-ciphertext-per-head "
        "GQA layout");
  }

  auto flat = VecPlainMatrixMult_fused_diag_bsgs(
      enc_vec, {&query_cache, &key_cache, &value_cache}, runtime,
      model_params, plaintext_provider);
  QkvProjectionResult result;
  result.query.reserve(query_cache.output_ciphertext_count());
  result.key.reserve(key_cache.output_ciphertext_count());
  result.value.reserve(value_cache.output_ciphertext_count());
  auto current = flat.begin();
  for (std::size_t index = 0;
       index < query_cache.output_ciphertext_count(); ++index) {
    result.query.push_back(std::move(*current++));
  }
  for (std::size_t index = 0;
       index < key_cache.output_ciphertext_count(); ++index) {
    result.key.push_back(std::move(*current++));
  }
  for (std::size_t index = 0;
       index < value_cache.output_ciphertext_count(); ++index) {
    result.value.push_back(std::move(*current++));
  }
  return result;
}

PairProjectionResult VecPlainMatrixMult_pair_diag_bsgs(
    const std::vector<PhantomCiphertext> &enc_vec,
    const BsgsDiagonalCache &first_cache,
    const BsgsDiagonalCache &second_cache,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const BsgsPlaintextProvider *plaintext_provider) {
  if (first_cache.output_ciphertext_count() == 0 ||
      second_cache.output_ciphertext_count() == 0 ||
      first_cache.block_size() != second_cache.block_size() ||
      first_cache.input_ciphertext_count() !=
          second_cache.input_ciphertext_count() ||
      first_cache.baby_step_count() != second_cache.baby_step_count() ||
      first_cache.giant_step_count() != second_cache.giant_step_count()) {
    throw std::invalid_argument(
        "paired BSGS diagonal caches must have compatible non-empty shapes");
  }

  auto flat = VecPlainMatrixMult_fused_diag_bsgs(
      enc_vec, {&first_cache, &second_cache}, runtime, model_params,
      plaintext_provider);
  PairProjectionResult result;
  result.first.reserve(first_cache.output_ciphertext_count());
  result.second.reserve(second_cache.output_ciphertext_count());
  auto current = flat.begin();
  for (std::size_t index = 0;
       index < first_cache.output_ciphertext_count(); ++index) {
    result.first.push_back(std::move(*current++));
  }
  for (std::size_t index = 0;
       index < second_cache.output_ciphertext_count(); ++index) {
    result.second.push_back(std::move(*current++));
  }
  return result;
}

} // namespace telex::vector
