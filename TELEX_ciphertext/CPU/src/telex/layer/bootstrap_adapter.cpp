#include "telex/layer/bootstrap_adapter.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace telex::layer {
namespace {

void validate_ciphertext(const seal::Ciphertext &ciphertext,
                         const seal::SEALContext &context,
                         std::size_t expected_chain_index,
                         double expected_scale, bool enforce_expected_scale,
                         double scale_relative_tolerance, std::size_t index,
                         const char *kind, bool output) {
  const auto fail = [&](const std::string &message) {
    if (output) {
      throw std::runtime_error(message);
    }
    throw std::invalid_argument(message);
  };
  if (!seal::is_valid_for(ciphertext, context)) {
    fail(std::string("Bootstrap barrier ") + kind + " " +
         std::to_string(index) + " is not valid for the context.");
  }
  const auto context_data = context.get_context_data(ciphertext.parms_id());
  if (!context_data) {
    fail(std::string("Bootstrap barrier ") + kind + " " +
         std::to_string(index) + " does not have context data.");
  }
  if (ciphertext.size() != 2) {
    fail(std::string("Bootstrap barrier ") + kind + " " +
         std::to_string(index) + " must have ciphertext size 2.");
  }
  if (!ciphertext.is_ntt_form()) {
    fail(std::string("Bootstrap barrier ") + kind + " " +
         std::to_string(index) + " must be in NTT form.");
  }
  if (context_data->chain_index() != expected_chain_index) {
    fail(std::string("Bootstrap barrier ") + kind + " " +
         std::to_string(index) + " has an unexpected chain index.");
  }
  if (!std::isfinite(ciphertext.scale()) || ciphertext.scale() < 1.0 ||
      std::log2(ciphertext.scale()) >=
          static_cast<double>(
              context_data->total_coeff_modulus_bit_count())) {
    fail(std::string("Bootstrap barrier ") + kind + " " +
         std::to_string(index) +
         " scale must be in [1, 2^total_coeff_modulus_bits).");
  }
  if (enforce_expected_scale &&
      (!std::isfinite(expected_scale) || expected_scale <= 0.0 ||
       std::abs(ciphertext.scale() - expected_scale) >
           expected_scale * scale_relative_tolerance)) {
    fail(std::string("Bootstrap barrier ") + kind + " " +
         std::to_string(index) + " has an unexpected output scale.");
  }
}

bool has_chain_index(const seal::SEALContext &context,
                     std::size_t expected_chain_index) {
  for (auto data = context.first_context_data(); data;
       data = data->next_context_data()) {
    if (data->chain_index() == expected_chain_index) {
      return true;
    }
  }
  return false;
}

} // namespace

BootstrapBarrierResult bootstrap_3_refresh(
    he::Bootstrapper &bootstrapper,
    const std::vector<seal::Ciphertext> &inputs,
    const seal::SEALContext &context,
    const BootstrapBarrierConfig &config) {
  if (omp_in_parallel()) {
    throw std::logic_error(
        "Bootstrap barrier must run from a serial scheduling region.");
  }
  if (&bootstrapper.context != &context) {
    throw std::invalid_argument(
        "Bootstrapper and bootstrap barrier must share one SEALContext.");
  }
  if (inputs.empty()) {
    throw std::invalid_argument(
        "Bootstrap barrier requires at least one ciphertext.");
  }
  if (config.input_chain_index != 0) {
    throw std::invalid_argument(
        "bootstrap_3 requires bootstrap barrier inputs at chain index 0.");
  }
  if (!has_chain_index(context, config.input_chain_index) ||
      !has_chain_index(context, config.output_chain_index)) {
    throw std::invalid_argument(
        "Bootstrap barrier contract references a missing chain index.");
  }
  if (!std::isfinite(config.expected_output_scale) ||
      config.expected_output_scale <= 0.0) {
    throw std::invalid_argument(
        "Bootstrap barrier expected output scale must be finite and positive.");
  }
  BootstrapBarrierResult result;
  result.minimum_input_scale = (std::numeric_limits<double>::infinity)();
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    validate_ciphertext(
        inputs[index], context, config.input_chain_index,
        0.0, false, 0.0, index, "input", false);
    result.minimum_input_scale = std::min(
        result.minimum_input_scale, inputs[index].scale());
    result.maximum_input_scale = std::max(
        result.maximum_input_scale, inputs[index].scale());
  }

  result.parallel = he::bootstrap_3_batch(
      bootstrapper, inputs, result.ciphertexts, config.max_threads,
      &result.calls);

  if (result.ciphertexts.size() != inputs.size() ||
      result.calls.size() != inputs.size() ||
      result.parallel.timing.bootstrap_calls != inputs.size()) {
    throw std::runtime_error(
        "Bootstrap barrier returned an incomplete batch or timing record.");
  }
  for (std::size_t index = 0; index < result.ciphertexts.size(); ++index) {
    validate_ciphertext(
        result.ciphertexts[index], context, config.output_chain_index,
        config.expected_output_scale, true, 1.0e-9, index, "output", true);
  }
  return result;
}

} // namespace telex::layer
