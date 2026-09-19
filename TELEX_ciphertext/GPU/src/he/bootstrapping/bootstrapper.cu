#include "he/bootstrapping/bootstrapper.hpp"

#include <Bootstrapper.cuh>
#include <ckks_evaluator_parallel.cuh>
#include <phantom.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace he {
namespace {

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

int pointer_device(const void *pointer, const char *kind) {
  if (pointer == nullptr) {
    throw std::invalid_argument(std::string("bootstrap ") + kind +
                                " allocation is null");
  }
  cudaPointerAttributes attributes{};
  check_cuda(cudaPointerGetAttributes(&attributes, pointer),
             "cudaPointerGetAttributes(bootstrap)");
  if (attributes.type != cudaMemoryTypeDevice) {
    throw std::invalid_argument(std::string("bootstrap ") + kind +
                                " is not backed by device memory");
  }
  return attributes.device;
}

void order_stream_access(cudaStream_t source_stream,
                         cudaStream_t consumer_stream,
                         bool before_copy) {
  if (source_stream == consumer_stream) {
    return;
  }
  cudaEvent_t event{};
  check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
             "cudaEventCreateWithFlags(bootstrap copy)");
  try {
    const auto producer = before_copy ? source_stream : consumer_stream;
    const auto consumer = before_copy ? consumer_stream : source_stream;
    check_cuda(cudaEventRecord(event, producer),
               "cudaEventRecord(bootstrap copy)");
    check_cuda(cudaStreamWaitEvent(consumer, event, 0),
               "cudaStreamWaitEvent(bootstrap copy)");
  } catch (...) {
    (void)cudaEventDestroy(event);
    throw;
  }
  check_cuda(cudaEventDestroy(event),
             "cudaEventDestroy(bootstrap copy)");
}

void validate_ciphertext(const PhantomContext &context,
                         const PhantomCiphertext &cipher,
                         gpu::NativeLevel expected_level,
                         double expected_scale, bool check_scale,
                         const char *kind) {
  if (cipher.params_id() != expected_level) {
    throw std::invalid_argument(std::string("bootstrap ") + kind +
                                " has an unexpected native level");
  }
  if (expected_level == 0 || expected_level >= context.context_data_.size()) {
    throw std::invalid_argument(std::string("bootstrap ") + kind +
                                " level is outside the context");
  }
  const auto &data = context.get_context_data(expected_level);
  const auto &parms = data.parms();
  if (cipher.parms_id() != parms.parms_id() || cipher.data() == nullptr ||
      cipher.size() != 2 ||
      cipher.poly_modulus_degree() != parms.poly_modulus_degree() ||
      cipher.coeff_modulus_size() != parms.coeff_modulus().size()) {
    throw std::invalid_argument(std::string("bootstrap ") + kind +
                                " metadata does not match the context");
  }
  if (!cipher.is_ntt_form()) {
    throw std::invalid_argument(std::string("bootstrap ") + kind +
                                " must be in NTT form");
  }
  if (!std::isfinite(cipher.scale()) || cipher.scale() <= 0.0 ||
      std::log2(cipher.scale()) >= data.total_coeff_modulus_bit_count()) {
    throw std::invalid_argument(std::string("bootstrap ") + kind +
                                " scale is outside the coefficient modulus");
  }
  if (check_scale &&
      (!std::isfinite(expected_scale) || expected_scale <= 0.0 ||
       std::abs(cipher.scale() - expected_scale) > expected_scale * 1.0e-9)) {
    throw std::runtime_error(std::string("bootstrap ") + kind +
                             " has an unexpected output scale");
  }
}

PhantomCiphertext copy_to_default_stream(const PhantomCiphertext &source) {
  const auto &stream_wrapper =
      *phantom::util::global_variables::default_stream;
  const auto stream = stream_wrapper.get_stream();
  const auto source_stream =
      const_cast<PhantomCiphertext &>(source).data_ptr().get_stream();
  order_stream_access(source_stream, stream, true);
  PhantomCiphertext result;
  result.reinit_like(source.size(), source.coeff_modulus_size(),
                     source.poly_modulus_degree(), stream);
  result.set_chain_index(source.params_id());
  result.set_parms_id(source.parms_id());
  result.set_poly_modulus_degree(source.poly_modulus_degree());
  result.set_coeff_modulus_size(source.coeff_modulus_size());
  result.set_scale(source.scale());
  result.set_correction_factor(source.correction_factor());
  result.SetNoiseScaleDeg(source.GetNoiseScaleDeg());
  result.set_ntt_form(source.is_ntt_form());
  result.set_asymmetric(source.is_asymmetric());
  const auto words = source.size() * source.coeff_modulus_size() *
                     source.poly_modulus_degree();
  check_cuda(cudaMemcpyAsync(result.data(), source.data(),
                             words * sizeof(std::uint64_t),
                             cudaMemcpyDeviceToDevice, stream),
             "cudaMemcpyAsync(bootstrap input)");
  order_stream_access(source_stream, stream, false);
  return result;
}

class BusyGuard final {
public:
  explicit BusyGuard(std::atomic_flag &flag) : flag_(flag) {
    if (flag_.test_and_set(std::memory_order_acquire)) {
      throw std::logic_error(
          "one mutable GPU Bootstrapper cannot run concurrent calls");
    }
  }
  ~BusyGuard() { flag_.clear(std::memory_order_release); }

private:
  std::atomic_flag &flag_;
};

} // namespace

ClassicBootstrapProfile ClassicBootstrapProfile::target_1x6() noexcept {
  return {};
}

std::vector<int> ClassicBootstrapProfile::target_decode_rotation_steps(
    std::size_t batch_size) {
  if (batch_size == 0 || batch_size >
                             static_cast<std::size_t>(
                                 (std::numeric_limits<int>::max)() / 120)) {
    throw std::invalid_argument("decode rotation batch size is out of range");
  }
  std::vector<int> steps;
  steps.reserve(30);
  for (int baby = 1; baby <= 15; ++baby) {
    steps.push_back(static_cast<int>(baby * batch_size));
  }
  for (int giant = 1; giant <= 15; ++giant) {
    steps.push_back(static_cast<int>(giant * 8 * batch_size));
  }
  std::sort(steps.begin(), steps.end());
  steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
  return steps;
}

gpu::LevelMap ClassicBootstrapProfile::level_map() const noexcept {
  return gpu::LevelMap{computation_levels, bootstrap_levels + 1};
}

gpu::NativeLevel ClassicBootstrapProfile::input_native_level() const {
  return level_map().to_native(gpu::LogicalLevel{0});
}

gpu::NativeLevel ClassicBootstrapProfile::output_native_level() const {
  return level_map().to_native(gpu::LogicalLevel{computation_levels});
}

std::size_t ClassicBootstrapProfile::total_levels() const noexcept {
  return computation_levels + bootstrap_levels;
}

void ClassicBootstrapProfile::validate(const PhantomContext &context) const {
  if (log_error <= 0 || log_slots < 0 || log_ring_half <= 0 ||
      log_slots > log_ring_half || log_ring_half >= 31 || boundary <= 0 ||
      sin_cos_degree <= 0 || scale_factor <= 0 || inverse_degree <= 0 ||
      !std::isfinite(final_scale) || final_scale <= 0.0) {
    throw std::invalid_argument("invalid classic bootstrap profile");
  }
  const auto expected_degree =
      std::size_t{1} << static_cast<unsigned>(log_ring_half + 1);
  if (context.poly_degree_ != expected_degree) {
    throw std::invalid_argument(
        "classic bootstrap log_ring_half does not match the context degree");
  }
  const auto expected_slots =
      std::size_t{1} << static_cast<unsigned>(log_slots);
  const auto sparse_slots = context.first_context_data().parms().sparse_slots();
  if (sparse_slots != 0 && sparse_slots != expected_slots) {
    throw std::invalid_argument(
        "classic bootstrap log_slots does not match context sparse_slots");
  }
  const auto input_level = input_native_level();
  if (input_level >= context.context_data_.size() ||
      input_level + 1 != context.context_data_.size()) {
    throw std::invalid_argument(
        "classic bootstrap c0 must be the context's lowest data level");
  }
  if (output_native_level() == 0 ||
      output_native_level() >= context.context_data_.size()) {
    throw std::invalid_argument(
        "classic bootstrap output level is outside the context");
  }
}

class Bootstrapper::Impl final {
public:
  Impl(PhantomContext &context, PhantomSecretKey &secret_key,
       PhantomPublicKey &public_key, PhantomRelinKey &relin_key,
       PhantomGaloisKey &galois_key, ClassicBootstrapProfile profile)
      : context_(context), secret_key_(secret_key), public_key_(public_key),
        relin_key_(relin_key), galois_key_(galois_key),
        profile_(std::move(profile)), owner_(std::this_thread::get_id()) {
    profile_.validate(context_);
    device_id_ = pointer_device(context_.gpu_rns_tables().modulus(),
                                "context");
    if (pointer_device(secret_key_.secret_key_array(), "secret key") !=
            device_id_ ||
        public_key_.allocation_device() != device_id_ ||
        relin_key_.allocation_device() != device_id_ ||
        (galois_key_.generated() &&
         galois_key_.allocation_device() != device_id_)) {
      throw std::invalid_argument(
          "bootstrap keys do not match the context CUDA device");
    }
    const auto &expected_key_parms_id =
        context_.get_context_data(0).parms().parms_id();
    if (secret_key_.parms_id() != expected_key_parms_id ||
        public_key_.parms_id() != expected_key_parms_id ||
        relin_key_.parms_id() != expected_key_parms_id ||
        (galois_key_.generated() &&
         galois_key_.parms_id() != expected_key_parms_id)) {
      throw std::invalid_argument(
          "bootstrap keys do not match the context parameters");
    }
    phantom::util::cuda_device_guard device_guard(device_id_);
    encoder_ = std::make_unique<PhantomCKKSEncoder>(context_);
    evaluator_ = std::make_unique<fhe::CKKSEvaluator>(
        &context_, &public_key_, &secret_key_, encoder_.get(), &relin_key_,
        &galois_key_, profile_.final_scale);
    classic_ = std::make_unique<::Bootstrapper>(
        profile_.log_error, profile_.log_slots, profile_.log_ring_half,
        static_cast<long>(profile_.total_levels()), profile_.final_scale,
        profile_.boundary, profile_.sin_cos_degree, profile_.scale_factor,
        profile_.inverse_degree, evaluator_.get());
  }

  ~Impl() {
    if (classic_ && classic_->mod_reducer) {
      delete classic_->mod_reducer->poly_generator;
      classic_->mod_reducer->poly_generator = nullptr;
      delete classic_->mod_reducer->inverse_poly_generator;
      classic_->mod_reducer->inverse_poly_generator = nullptr;
      delete classic_->mod_reducer;
      classic_->mod_reducer = nullptr;
    }
  }

  void assert_owner() const {
    if (std::this_thread::get_id() != owner_) {
      throw std::logic_error(
          "GPU Bootstrapper must be used by its constructing host thread");
    }
  }

  std::vector<int> build_rotation_steps(
      const std::vector<int> &application_steps) {
    std::vector<int> steps{0};
    for (long i = 0; i < profile_.log_ring_half; ++i) {
      steps.push_back(1 << i);
    }
    classic_->addLeftRotKeys_Linear_to_vector_3(steps);
    steps.insert(steps.end(), application_steps.begin(),
                 application_steps.end());
    std::sort(steps.begin(), steps.end());
    steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
    return steps;
  }

  std::vector<int> required_rotation_steps(
      const std::vector<int> &application_steps) {
    assert_owner();
    BusyGuard guard(busy_);
    return build_rotation_steps(application_steps);
  }

  bool covers_rotation_steps(
      const std::vector<int> &application_steps) const {
    if (!prepared_) {
      return false;
    }
    auto requested = application_steps;
    std::sort(requested.begin(), requested.end());
    requested.erase(std::unique(requested.begin(), requested.end()),
                    requested.end());
    return std::includes(prepared_steps_.begin(), prepared_steps_.end(),
                         requested.begin(), requested.end());
  }

  void prepare(const std::vector<int> &application_steps) {
    assert_owner();
    BusyGuard guard(busy_);
    phantom::util::cuda_device_guard device_guard(device_id_);
    if (prepared_) {
      const auto requested = build_rotation_steps(application_steps);
      if (!std::includes(prepared_steps_.begin(), prepared_steps_.end(),
                         requested.begin(), requested.end())) {
        throw std::logic_error(
            "application rotation steps must be supplied before bootstrap "
            "key preparation");
      }
      return;
    }
    if (profile_.bootstrap_levels != ClassicBootstrapProfile::classic_depth ||
        profile_.sin_cos_degree != 59 || profile_.scale_factor != 2 ||
        profile_.inverse_degree != 1) {
      throw std::invalid_argument(
          "classic bootstrap_3 parity is established only for the TELEX "
          "degree-59 profile consuming exactly 14 levels");
    }

    classic_->prepare_mod_polynomial();
    auto steps = build_rotation_steps(application_steps);
    galois_key_ = secret_key_.create_galois_keys_from_steps(context_, steps);
    if (galois_key_.allocation_device() != device_id_ ||
        galois_key_.parms_id() !=
            context_.get_context_data(0).parms().parms_id()) {
      throw std::runtime_error(
          "bootstrap preparation generated a foreign Galois key");
    }
    classic_->slot_vec.clear();
    classic_->slot_vec.push_back(profile_.log_slots);
    classic_->generate_LT_coefficient_3();
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(bootstrap prepare)");
    prepared_steps_ = std::move(steps);
    prepared_ = true;
  }

  PhantomCiphertext run_unlocked(
      const PhantomCiphertext &input,
      bootstrap_timing::BootstrapTiming *timing) {
    if (!prepared_) {
      throw std::logic_error("GPU Bootstrapper must be prepared before use");
    }
    validate_ciphertext(context_, input, profile_.input_native_level(), 0.0,
                        false, "input");
    if (input.coeff_modulus_size() != 1) {
      throw std::invalid_argument(
          "classic bootstrap_3 requires a lowest-level ciphertext");
    }

    auto working = copy_to_default_stream(input);
    PhantomCiphertext output;
    bootstrap_timing::BootstrapTiming local;
    bootstrap_timing::ScopedBootstrapTiming scope(timing ? *timing : local);
    classic_->bootstrap_3(output, working);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(bootstrap_3)");
    scope.finish();
    output.set_asymmetric(input.is_asymmetric());
    validate_ciphertext(context_, output, profile_.output_native_level(),
                        profile_.final_scale, true, "output");
    return output;
  }

  PhantomCiphertext run(const PhantomCiphertext &input,
                        bootstrap_timing::BootstrapTiming *timing) {
    assert_owner();
    BusyGuard guard(busy_);
    phantom::util::cuda_device_guard device_guard(device_id_);
    return run_unlocked(input, timing);
  }



  PhantomContext &context_;
  PhantomSecretKey &secret_key_;
  PhantomPublicKey &public_key_;
  PhantomRelinKey &relin_key_;
  PhantomGaloisKey &galois_key_;
  ClassicBootstrapProfile profile_;
  std::thread::id owner_;
  int device_id_ = -1;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  bool prepared_ = false;
  std::vector<int> prepared_steps_;
  std::unique_ptr<PhantomCKKSEncoder> encoder_;
  std::unique_ptr<fhe::CKKSEvaluator> evaluator_;
  std::unique_ptr<::Bootstrapper> classic_;
};

Bootstrapper::Bootstrapper(PhantomContext &context,
                           PhantomSecretKey &secret_key,
                           PhantomPublicKey &public_key,
                           PhantomRelinKey &relin_key,
                           PhantomGaloisKey &galois_key,
                           ClassicBootstrapProfile profile)
    : impl_(std::make_unique<Impl>(context, secret_key, public_key, relin_key,
                                   galois_key, std::move(profile))) {}

Bootstrapper::~Bootstrapper() = default;

PhantomContext &Bootstrapper::context() const noexcept { return impl_->context_; }

const ClassicBootstrapProfile &Bootstrapper::profile() const noexcept {
  return impl_->profile_;
}

bool Bootstrapper::prepared() const noexcept { return impl_->prepared_; }

bool Bootstrapper::covers_rotation_steps(
    const std::vector<int> &application_steps) const {
  return impl_->covers_rotation_steps(application_steps);
}

std::vector<int> Bootstrapper::required_rotation_steps(
    const std::vector<int> &application_steps) {
  return impl_->required_rotation_steps(application_steps);
}

void Bootstrapper::prepare(const std::vector<int> &application_steps) {
  impl_->prepare(application_steps);
}

PhantomCiphertext Bootstrapper::bootstrap_3(
    const PhantomCiphertext &input,
    bootstrap_timing::BootstrapTiming *timing) {
  return impl_->run(input, timing);
}



} // namespace he
