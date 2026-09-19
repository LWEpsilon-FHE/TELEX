#include "he/bootstrapping/timing.hpp"

namespace he::bootstrap_timing {
namespace {

thread_local BootstrapTiming *active_timing = nullptr;

} // namespace

BootstrapBatchTiming summarize_parallel_batch(
    double wall_seconds, const std::vector<BootstrapTiming> &call_timings) {
  BootstrapBatchTiming batch;
  batch.wall_seconds = wall_seconds;
  batch.bootstrap_calls = call_timings.size();
  for (const auto &call : call_timings) {
    batch.plaintext_encode_work_seconds += call.plaintext_encode_seconds;
    batch.he_work_seconds += call.he_only_seconds();
    batch.plaintext_encode_calls += call.plaintext_encode_calls;
  }
  return batch;
}

namespace detail {

bool has_active_timing() noexcept {
  return active_timing != nullptr;
}

void record_plaintext_encode(double seconds) noexcept {
  if (!active_timing) {
    return;
  }
  active_timing->plaintext_encode_seconds += seconds;
  ++active_timing->plaintext_encode_calls;
}

BootstrapTiming *exchange_active_timing(BootstrapTiming *timing) noexcept {
  BootstrapTiming *previous = active_timing;
  active_timing = timing;
  return previous;
}

} // namespace detail

ScopedBootstrapTiming::ScopedBootstrapTiming(BootstrapTiming &timing) noexcept
    : timing_(&timing), start_(Clock::now()), active_(true) {
  *timing_ = {};
  previous_ = detail::exchange_active_timing(timing_);
}

ScopedBootstrapTiming::~ScopedBootstrapTiming() noexcept {
  finish();
}

void ScopedBootstrapTiming::finish() noexcept {
  if (!active_) {
    return;
  }

  timing_->wall_seconds =
      std::chrono::duration<double>(Clock::now() - start_).count();
  (void)detail::exchange_active_timing(previous_);
  if (previous_) {
    previous_->plaintext_encode_seconds +=
        timing_->plaintext_encode_seconds;
    previous_->plaintext_encode_calls += timing_->plaintext_encode_calls;
  }
  active_ = false;
}

void add_const_inplace(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::Ciphertext &encrypted, double value) {
  seal::Plaintext const_plain;
  encode_plaintext(encoder, value, encrypted.scale(), const_plain);
  evaluator.mod_switch_to_inplace(const_plain, encrypted.parms_id());
  evaluator.add_plain_inplace(encrypted, const_plain);
}

void add_const(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    const seal::Ciphertext &encrypted, double value,
    seal::Ciphertext &destination) {
  destination = encrypted;
  add_const_inplace(evaluator, encoder, destination, value);
}

void multiply_const_inplace(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::Ciphertext &encrypted, double value) {
  seal::Plaintext const_plain;
  encode_plaintext(encoder, value, encrypted.scale(), const_plain);
  evaluator.mod_switch_to_inplace(const_plain, encrypted.parms_id());
  evaluator.multiply_plain_inplace(encrypted, const_plain);
}

void multiply_const(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    const seal::Ciphertext &encrypted, double value,
    seal::Ciphertext &destination) {
  destination = encrypted;
  multiply_const_inplace(evaluator, encoder, destination, value);
}

namespace {

void scale_down_to_match(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, const seal::Ciphertext &higher_level,
    const seal::Ciphertext &lower_level, bool force_lower_scale,
    seal::Ciphertext &adjusted) {
  const auto &context_data =
      *context.get_context_data(higher_level.parms_id());
  const auto &modulus = context_data.parms().coeff_modulus();
  const std::size_t higher_level_size =
      higher_level.coeff_modulus_size();
  const double rescale_modulus =
      static_cast<double>(modulus[higher_level_size - 1].value());
  const double scale_adjust =
      lower_level.scale() * rescale_modulus /
      (higher_level.scale() * higher_level.scale());

  multiply_const(
      evaluator, encoder, higher_level, scale_adjust, adjusted);
  adjusted.scale() = lower_level.scale() * rescale_modulus;
  evaluator.rescale_to_next_inplace(adjusted);
  evaluator.mod_switch_to_inplace(adjusted, lower_level.parms_id());
  if (force_lower_scale) {
    adjusted.scale() = lower_level.scale();
  }
}

} // namespace

void add_inplace_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2) {
  const std::size_t encrypted1_level = encrypted1.coeff_modulus_size();
  const std::size_t encrypted2_level = encrypted2.coeff_modulus_size();

  if (encrypted1_level == encrypted2_level) {
    encrypted1.scale() = encrypted2.scale();
    evaluator.add_inplace(encrypted1, encrypted2);
  } else if (encrypted1_level < encrypted2_level) {
    seal::Ciphertext encrypted2_adjusted;
    scale_down_to_match(
        evaluator, encoder, context, encrypted2, encrypted1, false,
        encrypted2_adjusted);
    encrypted1.scale() = encrypted2_adjusted.scale();
    evaluator.add_inplace(encrypted1, encrypted2_adjusted);
  } else {
    seal::Ciphertext encrypted1_adjusted;
    scale_down_to_match(
        evaluator, encoder, context, encrypted1, encrypted2, true,
        encrypted1_adjusted);
    evaluator.add(encrypted1_adjusted, encrypted2, encrypted1);
  }
}

void add_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, const seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, seal::Ciphertext &destination) {
  if (&encrypted2 == &destination) {
    add_inplace_reduced_error(
        evaluator, encoder, context, destination, encrypted1);
  } else {
    destination = encrypted1;
    add_inplace_reduced_error(
        evaluator, encoder, context, destination, encrypted2);
  }
}

void sub_inplace_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2) {
  const std::size_t encrypted1_level = encrypted1.coeff_modulus_size();
  const std::size_t encrypted2_level = encrypted2.coeff_modulus_size();

  if (encrypted1_level == encrypted2_level) {
    encrypted1.scale() = encrypted2.scale();
    evaluator.sub_inplace(encrypted1, encrypted2);
  } else if (encrypted1_level < encrypted2_level) {
    seal::Ciphertext encrypted2_adjusted;
    scale_down_to_match(
        evaluator, encoder, context, encrypted2, encrypted1, false,
        encrypted2_adjusted);
    encrypted1.scale() = encrypted2_adjusted.scale();
    evaluator.sub_inplace(encrypted1, encrypted2_adjusted);
  } else {
    seal::Ciphertext encrypted1_adjusted;
    scale_down_to_match(
        evaluator, encoder, context, encrypted1, encrypted2, true,
        encrypted1_adjusted);
    evaluator.sub(encrypted1_adjusted, encrypted2, encrypted1);
  }
}

void sub_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, const seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, seal::Ciphertext &destination) {
  destination = encrypted1;
  sub_inplace_reduced_error(
      evaluator, encoder, context, destination, encrypted2);
}

void multiply_inplace_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, const seal::RelinKeys &relin_keys) {
  const std::size_t encrypted1_level = encrypted1.coeff_modulus_size();
  const std::size_t encrypted2_level = encrypted2.coeff_modulus_size();

  if (encrypted1_level == encrypted2_level) {
    encrypted1.scale() = encrypted2.scale();
    evaluator.multiply_inplace(encrypted1, encrypted2);
  } else if (encrypted1_level < encrypted2_level) {
    seal::Ciphertext encrypted2_adjusted;
    scale_down_to_match(
        evaluator, encoder, context, encrypted2, encrypted1, false,
        encrypted2_adjusted);
    encrypted1.scale() = encrypted2_adjusted.scale();
    evaluator.multiply_inplace(encrypted1, encrypted2_adjusted);
  } else {
    seal::Ciphertext encrypted1_adjusted;
    scale_down_to_match(
        evaluator, encoder, context, encrypted1, encrypted2, true,
        encrypted1_adjusted);
    evaluator.multiply(encrypted1_adjusted, encrypted2, encrypted1);
  }
  evaluator.relinearize_inplace(encrypted1, relin_keys);
}

void multiply_reduced_error(
    seal::Evaluator &evaluator, seal::CKKSEncoder &encoder,
    seal::SEALContext &context, const seal::Ciphertext &encrypted1,
    const seal::Ciphertext &encrypted2, const seal::RelinKeys &relin_keys,
    seal::Ciphertext &destination) {
  if (&encrypted2 == &destination) {
    multiply_inplace_reduced_error(
        evaluator, encoder, context, destination, encrypted1, relin_keys);
  } else {
    destination = encrypted1;
    multiply_inplace_reduced_error(
        evaluator, encoder, context, destination, encrypted2, relin_keys);
  }
}

} // namespace he::bootstrap_timing
