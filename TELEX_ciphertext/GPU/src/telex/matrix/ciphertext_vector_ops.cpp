#include "telex/matrix/ciphertext_vector_ops.hpp"

#include <phantom.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace telex::ciphertext_vector {
namespace {

constexpr double kScaleRelativeTolerance = 1.0e-3;

bool scales_close(double lhs, double rhs) noexcept {
  if (!std::isfinite(lhs) || !std::isfinite(rhs) || lhs <= 0.0 ||
      rhs <= 0.0) {
    return false;
  }
  return std::abs(lhs - rhs) <=
         kScaleRelativeTolerance * std::max(lhs, rhs);
}

void validate_ciphertext(const PhantomCiphertext &ciphertext) {
  if (he::gpu::Runtime::native_level(ciphertext) == 0) {
    throw std::invalid_argument(
        "ciphertext does not use a CKKS data-chain params_id");
  }
  if (!std::isfinite(ciphertext.scale()) || ciphertext.scale() <= 0.0) {
    throw std::invalid_argument(
        "ciphertext scale must be finite and positive");
  }
}

void validate_pair(const PhantomCiphertext &lhs,
                   const PhantomCiphertext &rhs) {
  validate_ciphertext(lhs);
  validate_ciphertext(rhs);
  if (he::gpu::Runtime::native_level(lhs) !=
          he::gpu::Runtime::native_level(rhs) ||
      !scales_close(lhs.scale(), rhs.scale())) {
    throw std::invalid_argument(
        "ciphertext vectors must have matching params_id levels and "
        "compatible scales");
  }
}

} // namespace

void mod_switch_to_chain(
    std::vector<PhantomCiphertext> &ciphertexts,
    he::gpu::LogicalLevel target_chain,
    const he::gpu::Runtime &runtime) {
  if (ciphertexts.empty()) {
    return;
  }
  for (const auto &ciphertext : ciphertexts) {
    validate_ciphertext(ciphertext);
    if (!runtime.level_map().can_drop(
            runtime.logical_level(ciphertext), target_chain)) {
      throw std::invalid_argument(
          "cannot move a ciphertext up the logical modulus chain");
    }
  }

  runtime.for_each(
      ciphertexts.size(),
      [&](std::size_t index, he::gpu::parallel::WorkerContext &worker) {
        if (runtime.logical_level(ciphertexts[index]).remaining !=
            target_chain.remaining) {
          ciphertexts[index] = runtime.mod_switch_to(
              worker, ciphertexts[index], target_chain);
        }
      });
}

void add_inplace(
    std::vector<PhantomCiphertext> &lhs,
    const std::vector<PhantomCiphertext> &rhs,
    const he::gpu::Runtime &runtime) {
  if (lhs.size() != rhs.size()) {
    throw std::invalid_argument(
        "ciphertext vectors must have the same size for addition");
  }
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    validate_pair(lhs[index], rhs[index]);
  }

  runtime.for_each(
      lhs.size(),
      [&](std::size_t index, he::gpu::parallel::WorkerContext &worker) {
        auto result = runtime.add(worker, lhs[index], rhs[index]);
        result.scale() = rhs[index].scale();
        lhs[index] = std::move(result);
      });
}

std::vector<PhantomCiphertext> multiply_relinearize_rescale(
    const std::vector<PhantomCiphertext> &lhs,
    std::vector<PhantomCiphertext> &rhs,
    const he::gpu::Runtime &runtime,
    double output_scale) {
  if (lhs.size() != rhs.size()) {
    throw std::invalid_argument(
        "ciphertext vectors must have the same size for multiplication");
  }
  if (!std::isfinite(output_scale) || output_scale <= 0.0) {
    throw std::invalid_argument(
        "output scale must be finite and positive");
  }
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    validate_pair(lhs[index], rhs[index]);
  }

  std::vector<PhantomCiphertext> output(lhs.size());
  runtime.for_each(
      lhs.size(),
      [&](std::size_t index, he::gpu::parallel::WorkerContext &worker) {
        rhs[index].scale() = lhs[index].scale();
        auto multiplied = runtime.multiply(worker, lhs[index], rhs[index]);
        auto relinearized = runtime.relinearize(worker, multiplied);
        auto result = runtime.rescale_to_next(worker, relinearized);
        if (!scales_close(result.scale(), output_scale)) {
          throw std::invalid_argument(
              "requested output scale is incompatible with the rescale "
              "modulus");
        }
        result.scale() = output_scale;
        output[index] = std::move(result);
      });
  return output;
}

} // namespace telex::ciphertext_vector
