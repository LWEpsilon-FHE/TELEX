#include "telex/layer/bootstrap_adapter.hpp"

#include <phantom.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace telex::layer {
namespace {

void validate_ciphertext(const PhantomCiphertext &cipher,
                         const PhantomContext &context,
                         he::gpu::NativeLevel expected_level,
                         double expected_scale, bool output,
                         std::size_t index) {
  const auto fail = [&](const std::string &message) {
    if (output) {
      throw std::runtime_error(message);
    }
    throw std::invalid_argument(message);
  };
  const std::string prefix = std::string("bootstrap barrier ") +
                             (output ? "output " : "input ") +
                             std::to_string(index);
  if (expected_level == 0 || expected_level >= context.context_data_.size() ||
      cipher.params_id() != expected_level) {
    fail(prefix + " has an unexpected native level");
  }
  const auto &data = context.get_context_data(expected_level);
  const auto &parms = data.parms();
  if (cipher.parms_id() != parms.parms_id() || cipher.data() == nullptr ||
      cipher.size() != 2 ||
      cipher.poly_modulus_degree() != parms.poly_modulus_degree() ||
      cipher.coeff_modulus_size() != parms.coeff_modulus().size()) {
    fail(prefix + " metadata does not match the context");
  }
  if (!cipher.is_ntt_form()) {
    fail(prefix + " must be in NTT form");
  }
  if (!std::isfinite(cipher.scale()) || cipher.scale() <= 0.0 ||
      std::log2(cipher.scale()) >= data.total_coeff_modulus_bit_count()) {
    fail(prefix + " has an invalid CKKS scale");
  }
  if (output &&
      (!std::isfinite(expected_scale) || expected_scale <= 0.0 ||
       std::abs(cipher.scale() - expected_scale) > expected_scale * 1.0e-9)) {
    fail(prefix + " has an unexpected CKKS scale");
  }
}

} // namespace

BootstrapBarrierConfig BootstrapBarrierConfig::b1() noexcept {
  BootstrapBarrierConfig config;
  config.expected_batch_size = 1;
  config.requested_workers = 1;
  return config;
}

BootstrapBarrierConfig BootstrapBarrierConfig::b24() noexcept {
  BootstrapBarrierConfig config;
  config.expected_batch_size = 24;
  config.requested_workers = 4;
  return config;
}

BootstrapBarrierResult bootstrap_3_refresh(
    he::Bootstrapper &bootstrapper,
    const std::vector<PhantomCiphertext> &inputs,
    const BootstrapBarrierConfig &config) {
  const auto &profile = bootstrapper.profile();
  const auto &context = bootstrapper.context();
  if (!bootstrapper.prepared()) {
    throw std::logic_error("bootstrap barrier requires a prepared Bootstrapper");
  }
  if (inputs.empty()) {
    throw std::invalid_argument(
        "bootstrap barrier requires at least one ciphertext");
  }
  if (config.expected_batch_size != 0 &&
      inputs.size() != config.expected_batch_size) {
    throw std::invalid_argument(
        "bootstrap barrier input count does not match B1/B24 contract");
  }
  if (config.input_level.remaining != 0 ||
      config.output_level.remaining != profile.computation_levels ||
      config.input_level.remaining > profile.computation_levels) {
    throw std::invalid_argument(
        "bootstrap barrier must refresh target c0 to target c20");
  }
  if (!std::isfinite(config.expected_output_scale) ||
      config.expected_output_scale <= 0.0 ||
      std::abs(config.expected_output_scale - profile.final_scale) >
          profile.final_scale * 1.0e-9) {
    throw std::invalid_argument(
        "bootstrap barrier output scale must match the classic profile");
  }

  BootstrapBarrierResult result;
  result.minimum_input_scale = (std::numeric_limits<double>::infinity)();
  const auto input_native = profile.level_map().to_native(config.input_level);
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    validate_ciphertext(inputs[index], context, input_native, 0.0, false,
                        index);
    result.minimum_input_scale =
        std::min(result.minimum_input_scale, inputs[index].scale());
    result.maximum_input_scale =
        std::max(result.maximum_input_scale, inputs[index].scale());
  }

  result.parallel = he::bootstrap_3_batch(
      bootstrapper, inputs, result.ciphertexts, config.requested_workers,
      &result.calls);
  if (result.ciphertexts.size() != inputs.size() ||
      result.calls.size() != inputs.size() ||
      result.parallel.timing.bootstrap_calls != inputs.size()) {
    throw std::runtime_error(
        "bootstrap barrier returned an incomplete batch or timing record");
  }
  const auto output_native =
      profile.level_map().to_native(config.output_level);
  for (std::size_t index = 0; index < result.ciphertexts.size(); ++index) {
    validate_ciphertext(result.ciphertexts[index], context, output_native,
                        config.expected_output_scale, true, index);
  }
  return result;
}

LocalBootstrapExecutor::LocalBootstrapExecutor(
    he::Bootstrapper &bootstrapper) noexcept
    : bootstrapper_(&bootstrapper) {}

const he::ClassicBootstrapProfile &
LocalBootstrapExecutor::profile() const noexcept {
  return bootstrapper_->profile();
}

bool LocalBootstrapExecutor::prepared() const noexcept {
  return bootstrapper_->prepared();
}

bool LocalBootstrapExecutor::covers_application_rotation_steps(
    const std::vector<int> &steps) const {
  return bootstrapper_->covers_rotation_steps(steps);
}

BootstrapBarrierResult LocalBootstrapExecutor::refresh(
    const std::vector<PhantomCiphertext> &inputs,
    const BootstrapBarrierConfig &config) {
  return bootstrap_3_refresh(*bootstrapper_, inputs, config);
}

BootstrapBarrierResult bootstrap_3_refresh(
    BootstrapExecutor &executor,
    const std::vector<PhantomCiphertext> &inputs,
    const BootstrapBarrierConfig &config) {
  return executor.refresh(inputs, config);
}

} // namespace telex::layer
