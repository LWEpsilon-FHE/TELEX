#include "telex/matrix/ciphertext_vector_ops.hpp"

#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace telex::ciphertext_vector {
namespace {

constexpr double kScaleRelativeTolerance = 1.0e-3;

int thread_count_for(std::size_t work_items) {
  if (omp_in_parallel()) {
    return 1;
  }
  const int useful_threads = static_cast<int>(
      std::min<std::size_t>(work_items, static_cast<std::size_t>(INT_MAX)));
  return std::max(1, std::min(omp_get_max_threads(), useful_threads));
}

std::size_t chain_index(const seal::Ciphertext &ciphertext,
                        const seal::SEALContext &context) {
  const auto context_data = context.get_context_data(ciphertext.parms_id());
  if (!context_data) {
    throw std::invalid_argument(
        "Ciphertext parms_id does not belong to the supplied context.");
  }
  return context_data->chain_index();
}

bool scales_close(double lhs, double rhs) {
  if (!std::isfinite(lhs) || !std::isfinite(rhs) || lhs <= 0.0 ||
      rhs <= 0.0) {
    return false;
  }
  return std::abs(lhs - rhs) <=
         kScaleRelativeTolerance * std::max(lhs, rhs);
}

void rethrow_worker_errors(const std::vector<std::exception_ptr> &errors) {
  for (const auto &error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

} // namespace

void mod_switch_to_chain(
    std::vector<seal::Ciphertext> &ciphertexts,
    std::size_t target_chain,
    const seal::SEALContext &context) {
  if (ciphertexts.empty()) {
    return;
  }

  auto target_data = context.get_context_data(ciphertexts.front().parms_id());
  while (target_data && target_data->chain_index() > target_chain) {
    target_data = target_data->next_context_data();
  }
  if (!target_data || target_data->chain_index() != target_chain) {
    throw std::invalid_argument("Requested chain index is unavailable.");
  }
  const auto target_parms_id = target_data->parms_id();

  for (const auto &ciphertext : ciphertexts) {
    if (chain_index(ciphertext, context) < target_chain) {
      throw std::invalid_argument("Cannot move a ciphertext up the chain.");
    }
  }

  const int thread_count = thread_count_for(ciphertexts.size());
  std::vector<std::exception_ptr> errors(
      static_cast<std::size_t>(thread_count));
#pragma omp parallel num_threads(thread_count)
  {
    const std::size_t thread_index =
        static_cast<std::size_t>(omp_get_thread_num());
    std::optional<seal::CKKSEncoder> encoder;
    std::optional<seal::Evaluator> evaluator;
    try {
      encoder.emplace(context);
      evaluator.emplace(context, *encoder);
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_index = 0;
         raw_index < static_cast<std::ptrdiff_t>(ciphertexts.size());
         ++raw_index) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        auto &ciphertext =
            ciphertexts[static_cast<std::size_t>(raw_index)];
        if (ciphertext.parms_id() != target_parms_id) {
          evaluator->mod_switch_to_inplace(ciphertext, target_parms_id);
        }
      } catch (...) {
        errors[thread_index] = std::current_exception();
      }
    }
  }
  rethrow_worker_errors(errors);
}

void add_inplace(
    std::vector<seal::Ciphertext> &lhs,
    const std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context) {
  if (lhs.size() != rhs.size()) {
    throw std::invalid_argument(
        "Ciphertext vectors must have the same size for addition.");
  }
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    if (!context.get_context_data(lhs[index].parms_id()) ||
        !context.get_context_data(rhs[index].parms_id()) ||
        lhs[index].parms_id() != rhs[index].parms_id() ||
        !scales_close(lhs[index].scale(), rhs[index].scale())) {
      throw std::invalid_argument(
          "Ciphertext vectors must have matching levels and compatible scales.");
    }
  }

  const int thread_count = thread_count_for(lhs.size());
  std::vector<std::exception_ptr> errors(
      static_cast<std::size_t>(thread_count));
#pragma omp parallel num_threads(thread_count)
  {
    const std::size_t thread_index =
        static_cast<std::size_t>(omp_get_thread_num());
    std::optional<seal::CKKSEncoder> encoder;
    std::optional<seal::Evaluator> evaluator;
    try {
      encoder.emplace(context);
      evaluator.emplace(context, *encoder);
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_index = 0;
         raw_index < static_cast<std::ptrdiff_t>(lhs.size()); ++raw_index) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        const std::size_t index = static_cast<std::size_t>(raw_index);
        lhs[index].scale() = rhs[index].scale();
        evaluator->add_inplace(lhs[index], rhs[index]);
      } catch (...) {
        errors[thread_index] = std::current_exception();
      }
    }
  }
  rethrow_worker_errors(errors);
}

std::vector<seal::Ciphertext> multiply_relinearize_rescale(
    const std::vector<seal::Ciphertext> &lhs,
    std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context,
    const seal::RelinKeys &relin_keys,
    double output_scale) {
  if (lhs.size() != rhs.size()) {
    throw std::invalid_argument(
        "Ciphertext vectors must have the same size for multiplication.");
  }
  if (!std::isfinite(output_scale) || output_scale <= 0.0) {
    throw std::invalid_argument("Output scale must be finite and positive.");
  }
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    if (!context.get_context_data(lhs[index].parms_id()) ||
        !context.get_context_data(rhs[index].parms_id()) ||
        lhs[index].parms_id() != rhs[index].parms_id() ||
        !scales_close(lhs[index].scale(), rhs[index].scale())) {
      throw std::invalid_argument(
          "Ciphertext vectors must have matching levels and compatible scales.");
    }
  }

  std::vector<seal::Ciphertext> output(lhs.size());
  const int thread_count = thread_count_for(lhs.size());
  std::vector<std::exception_ptr> errors(
      static_cast<std::size_t>(thread_count));
#pragma omp parallel num_threads(thread_count)
  {
    const std::size_t thread_index =
        static_cast<std::size_t>(omp_get_thread_num());
    std::optional<seal::CKKSEncoder> encoder;
    std::optional<seal::Evaluator> evaluator;
    try {
      encoder.emplace(context);
      evaluator.emplace(context, *encoder);
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_index = 0;
         raw_index < static_cast<std::ptrdiff_t>(lhs.size()); ++raw_index) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        const std::size_t index = static_cast<std::size_t>(raw_index);
        rhs[index].scale() = lhs[index].scale();
        evaluator->multiply(lhs[index], rhs[index], output[index]);
        evaluator->relinearize_inplace(output[index], relin_keys);
        evaluator->rescale_to_next_inplace(output[index]);
        if (!scales_close(output[index].scale(), output_scale)) {
          throw std::invalid_argument(
              "Requested output scale is incompatible with the rescale modulus.");
        }
        output[index].scale() = output_scale;
      } catch (...) {
        errors[thread_index] = std::current_exception();
      }
    }
  }
  rethrow_worker_errors(errors);
  return output;
}

} // namespace telex::ciphertext_vector
