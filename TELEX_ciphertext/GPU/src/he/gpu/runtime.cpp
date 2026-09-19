#include "he/gpu/runtime.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#include <cuda_runtime_api.h>
#include <cuda_wrapper.cuh>
#include <phantom.h>

namespace he::gpu {
namespace {

std::mutex active_context_mutex;
struct ActiveContext {
  PhantomContext *context = nullptr;
  std::size_t users = 0;
};
std::unordered_map<int, ActiveContext> active_contexts;

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void order_cross_stream_copy(cudaStream_t source_stream,
                             cudaStream_t copy_stream,
                             bool before_copy) {
  if (source_stream == copy_stream) {
    return;
  }
  cudaEvent_t event{};
  check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
             "cudaEventCreateWithFlags(deep copy)");
  try {
    const auto producer = before_copy ? source_stream : copy_stream;
    const auto consumer = before_copy ? copy_stream : source_stream;
    check_cuda(cudaEventRecord(event, producer),
               "cudaEventRecord(deep copy)");
    check_cuda(cudaStreamWaitEvent(consumer, event, 0),
               "cudaStreamWaitEvent(deep copy)");
  } catch (...) {
    (void)cudaEventDestroy(event);
    throw;
  }
  check_cuda(cudaEventDestroy(event), "cudaEventDestroy(deep copy)");
}

template <typename DeviceObject>
cudaStream_t allocation_stream(const DeviceObject &object) noexcept {
  return const_cast<DeviceObject &>(object).data_ptr().get_stream();
}

template <typename DeviceObject>
int allocation_device(const DeviceObject &object) noexcept {
  return const_cast<DeviceObject &>(object).data_ptr().get_device();
}

int pointer_device(const void *pointer, const char *operation) {
  if (pointer == nullptr) {
    throw std::invalid_argument(std::string(operation) +
                                ": CUDA allocation is null");
  }
  cudaPointerAttributes attributes{};
  check_cuda(cudaPointerGetAttributes(&attributes, pointer),
             "cudaPointerGetAttributes");
  if (attributes.type != cudaMemoryTypeDevice) {
    throw std::invalid_argument(std::string(operation) +
                                ": object is not backed by device memory");
  }
  return attributes.device;
}

template <typename DeviceObject, typename Function>
void with_cross_stream_read(const DeviceObject &source,
                            cudaStream_t consumer_stream,
                            Function &&function) {
  const auto source_stream = allocation_stream(source);
  order_cross_stream_copy(source_stream, consumer_stream, true);
  try {
    std::forward<Function>(function)();
  } catch (...) {
    try {
      order_cross_stream_copy(source_stream, consumer_stream, false);
    } catch (...) {
    }
    throw;
  }
  order_cross_stream_copy(source_stream, consumer_stream, false);
}

void acquire_context(PhantomContext *context, int device_id) {
  std::lock_guard<std::mutex> lock(active_context_mutex);
  auto &active = active_contexts[device_id];
  if (active.context != nullptr && active.context != context) {
    throw std::logic_error(
        "Phantom supports only one active PhantomContext per CUDA device");
  }
  active.context = context;
  ++active.users;
}

void release_context(PhantomContext *context, int device_id) noexcept {
  std::lock_guard<std::mutex> lock(active_context_mutex);
  const auto found = active_contexts.find(device_id);
  if (found == active_contexts.end() || found->second.context != context ||
      found->second.users == 0) {
    return;
  }
  if (--found->second.users == 0) {
    active_contexts.erase(found);
  }
}

} // namespace

NativeLevel LevelMap::to_native(LogicalLevel logical) const {
  if (logical.remaining > max_remaining_) {
    throw std::out_of_range("logical level exceeds maximum remaining depth");
  }
  return first_native_ + (max_remaining_ - logical.remaining);
}

LogicalLevel LevelMap::to_logical(NativeLevel native) const {
  if (native < first_native_ || native > first_native_ + max_remaining_) {
    throw std::out_of_range("native chain index is outside the TELEX level map");
  }
  return LogicalLevel{max_remaining_ - (native - first_native_)};
}

bool LevelMap::can_drop(LogicalLevel from, LogicalLevel to) const noexcept {
  return from.remaining <= max_remaining_ && to.remaining <= max_remaining_ &&
         to.remaining <= from.remaining;
}

void RuntimeConfig::validate() const {
  if (workers != 1 && workers != 2 && workers != 4) {
    throw std::invalid_argument("GPU worker count must be one of 1, 2, or 4");
  }
  if (device_id < 0) {
    throw std::invalid_argument("GPU device id must be non-negative");
  }
  if (isolate_encoding_timing && workers != 1) {
    throw std::invalid_argument(
        "isolated CKKS encoding timing requires exactly one GPU worker");
  }
  int device_count = 0;
  check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
  if (device_id >= device_count) {
    throw std::out_of_range("GPU device id " + std::to_string(device_id) +
                            " is outside the visible CUDA device range [0, " +
                            std::to_string(device_count) + ")");
  }
}

RuntimeConfig RuntimeConfig::from_environment(std::string_view worker_variable,
                                              std::string_view device_variable,
                                              std::string_view encoding_timing_variable) {
  RuntimeConfig result;
  const auto parse_workers = [&](std::string_view variable) {
    const std::string name(variable);
    const char *value = std::getenv(name.c_str());
    if (value == nullptr || *value == '\0') {
      return;
    }
    const std::string text(value);
    std::size_t parsed = 0;
    const auto conversion =
        std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (conversion.ec != std::errc{} ||
        conversion.ptr != text.data() + text.size()) {
      throw std::invalid_argument(name +
                                  " must be 1, 2, or 4 (got '" + text +
                                  "')");
    }
    result.workers = parsed;
  };
  const auto parse_device = [&](std::string_view variable) {
    const std::string name(variable);
    const char *value = std::getenv(name.c_str());
    if (value == nullptr || *value == '\0') {
      return;
    }
    const std::string text(value);
    int parsed = -1;
    const auto conversion =
        std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (conversion.ec != std::errc{} ||
        conversion.ptr != text.data() + text.size() || parsed < 0) {
      throw std::invalid_argument(name +
                                  " must be a non-negative CUDA device id "
                                  "(got '" +
                                  text + "')");
    }
    result.device_id = parsed;
  };
  const auto parse_encoding_timing = [&](std::string_view variable) {
    const std::string name(variable);
    const char *value = std::getenv(name.c_str());
    if (value == nullptr || *value == '\0') {
      return;
    }
    const std::string text(value);
    if (text == "1" || text == "true" || text == "TRUE" ||
        text == "on" || text == "ON") {
      result.isolate_encoding_timing = true;
      return;
    }
    if (text == "0" || text == "false" || text == "FALSE" ||
        text == "off" || text == "OFF") {
      result.isolate_encoding_timing = false;
      return;
    }
    throw std::invalid_argument(
        name + " must be a boolean 0/1, false/true, or off/on (got '" +
        text + "')");
  };

  parse_workers(worker_variable);
  parse_device(device_variable);
  parse_encoding_timing(encoding_timing_variable);
  result.validate();
  return result;
}

class Runtime::Impl final {
public:
  Impl(const PhantomContext &context, std::size_t worker_count, int device_id)
      : context_(context), device_id_(device_id),
        startup_remaining_(worker_count) {
    threads_.reserve(worker_count);
    for (std::size_t i = 0; i < worker_count; ++i) {
      threads_.emplace_back([this] { worker_main(); });
    }

    std::unique_lock<std::mutex> lock(startup_mutex_);
    startup_cv_.wait(lock, [this] { return startup_remaining_ == 0; });
    if (startup_error_) {
      lock.unlock();
      stop_and_join();
      std::rethrow_exception(startup_error_);
    }
  }

  ~Impl() { stop_and_join(); }

  Impl(const Impl &) = delete;
  Impl &operator=(const Impl &) = delete;

  void for_each(std::size_t count, const Task &task) const {
    if (count == 0) {
      return;
    }
    if (!task) {
      throw std::invalid_argument("GPU task callback is empty");
    }

    auto batch = std::make_shared<Batch>(count);
    auto shared_task = std::make_shared<Task>(task);
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      if (stopping_) {
        throw std::logic_error("GPU runtime is stopping");
      }
      for (std::size_t i = 0; i < count; ++i) {
        queue_.push_back(Job{i, shared_task, batch});
      }
    }
    queue_cv_.notify_all();
    batch->wait();
  }

private:
  class Batch final {
  public:
    explicit Batch(std::size_t count) : remaining_(count) {}

    void finish(std::exception_ptr error) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (error && !error_) {
        error_ = std::move(error);
      }
      if (--remaining_ == 0) {
        cv_.notify_all();
      }
    }

    void wait() {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return remaining_ == 0; });
      if (error_) {
        std::rethrow_exception(error_);
      }
    }

  private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::size_t remaining_;
    std::exception_ptr error_;
  };

  struct Job {
    std::size_t index;
    std::shared_ptr<Task> task;
    std::shared_ptr<Batch> batch;
  };

  void report_startup(std::exception_ptr error = {}) {
    std::lock_guard<std::mutex> lock(startup_mutex_);
    if (error && !startup_error_) {
      startup_error_ = std::move(error);
    }
    --startup_remaining_;
    startup_cv_.notify_all();
  }

  void worker_main() noexcept {
    bool startup_reported = false;
    try {
      check_cuda(cudaSetDevice(device_id_), "cudaSetDevice(worker thread)");
      parallel::WorkerContext worker(context_, device_id_);
      report_startup();
      startup_reported = true;

      for (;;) {
        Job job;
        {
          std::unique_lock<std::mutex> lock(queue_mutex_);
          queue_cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
          if (stopping_ && queue_.empty()) {
            return;
          }
          job = std::move(queue_.front());
          queue_.pop_front();
        }

        std::exception_ptr error;
        try {
          (*job.task)(job.index, worker);
        } catch (...) {
          error = std::current_exception();
        }
        try {
          worker.synchronize();
        } catch (...) {
          if (!error) {
            error = std::current_exception();
          }
        }
        job.batch->finish(std::move(error));
      }
    } catch (...) {
      if (!startup_reported) {
        report_startup(std::current_exception());
      }
    }
  }

  void stop_and_join() noexcept {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      stopping_ = true;
    }
    queue_cv_.notify_all();
    for (auto &thread : threads_) {
      if (thread.joinable()) {
        thread.join();
      }
    }
    threads_.clear();
  }

  const PhantomContext &context_;
  int device_id_;
  mutable std::mutex queue_mutex_;
  mutable std::condition_variable queue_cv_;
  mutable std::deque<Job> queue_;
  mutable bool stopping_ = false;
  std::vector<std::thread> threads_;

  std::mutex startup_mutex_;
  std::condition_variable startup_cv_;
  std::size_t startup_remaining_;
  std::exception_ptr startup_error_;
};

Runtime::Runtime(PhantomContext &context, PhantomSecretKey &secret_key,
                 PhantomPublicKey &public_key, PhantomRelinKey *relin_key,
                 PhantomGaloisKey *galois_key, RuntimeConfig config,
                 LevelMap level_map)
    : context_(&context), secret_key_(&secret_key), public_key_(&public_key),
      relin_key_(relin_key), galois_key_(galois_key), config_(config),
      level_map_(level_map) {
  config_.validate();
  phantom::util::cuda_device_guard device_guard(config_.device_id);
  if (context.first_context_data().parms().scheme() !=
      phantom::scheme_type::ckks) {
    throw std::invalid_argument("GPU Runtime supports only CKKS contexts");
  }
  const auto last_mapped_native =
      level_map_.first_native() + level_map_.max_remaining();
  if (last_mapped_native < level_map_.first_native() ||
      last_mapped_native >= context_->context_data_.size()) {
    throw std::invalid_argument(
        "logical level map does not fit the Phantom context chain");
  }
  if (pointer_device(context.gpu_rns_tables().modulus(), "Runtime context") !=
      config_.device_id) {
    throw std::invalid_argument(
        "Runtime context belongs to a different CUDA device");
  }
  const auto &expected_key_parms_id =
      context.get_context_data(0).parms().parms_id();
  if (secret_key.parms_id() != expected_key_parms_id) {
    throw std::invalid_argument(
        "Runtime secret key does not match the context parameters");
  }
  if (pointer_device(secret_key.secret_key_array(), "Runtime secret key") !=
      config_.device_id) {
    throw std::invalid_argument(
        "Runtime secret key belongs to a different CUDA device");
  }
  if (!public_key.generated() ||
      public_key.allocation_device() != config_.device_id ||
      public_key.parms_id() != expected_key_parms_id) {
    throw std::invalid_argument(
        "Runtime public key is uninitialized or does not match the context "
        "parameters/device");
  }
  if (relin_key_ != nullptr &&
      (relin_key_->allocation_device() != config_.device_id ||
       relin_key_->parms_id() != expected_key_parms_id)) {
    throw std::invalid_argument(
        "Runtime relinearization key is uninitialized or does not match the "
        "context parameters/device");
  }
  if (galois_key_ != nullptr) {
    if (context_->key_galois_tool_ == nullptr) {
      throw std::invalid_argument(
          "Runtime context has no Galois rotation table");
    }
    const auto &elements = context_->key_galois_tool_->galois_elts();
    if (!galois_key_->generated() ||
        galois_key_->allocation_device() != config_.device_id ||
        galois_key_->parms_id() != expected_key_parms_id) {
      throw std::invalid_argument(
          "Runtime Galois key is uninitialized or does not match the context "
          "parameters/device");
    }
    bool every_key_present =
        galois_key_->galois_elements() == elements &&
        galois_key_->key_count() == elements.size();
    for (std::size_t index = 0;
         every_key_present && index < elements.size(); ++index) {
      every_key_present = galois_key_->has_key(index);
    }
    if (!every_key_present) {
      throw std::invalid_argument(
          "Runtime Galois key does not match the context rotation table");
    }
  }
  acquire_context(context_, config_.device_id);
  try {
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(runtime init)");
    impl_ =
        std::make_unique<Impl>(context, config_.workers, config_.device_id);
  } catch (...) {
    release_context(context_, config_.device_id);
    throw;
  }
  if (config_.isolate_encoding_timing) {
    phantom::instrumentation::acquire_ckks_encode_timing();
  }
}

Runtime::~Runtime() {
  impl_.reset();
  if (config_.isolate_encoding_timing) {
    phantom::instrumentation::release_ckks_encode_timing();
  }
  release_context(context_, config_.device_id);
}

const RuntimeConfig &Runtime::config() const noexcept { return config_; }

void Runtime::reset_encoding_timing() noexcept {
  phantom::instrumentation::reset_ckks_encode_timing();
}

EncodingTiming Runtime::encoding_timing() const noexcept {
  const auto timing = phantom::instrumentation::ckks_encode_timing();
  return EncodingTiming{timing.calls,
                        static_cast<double>(timing.nanoseconds) / 1.0e9};
}

int Runtime::device_id() const noexcept { return config_.device_id; }

const PhantomContext &Runtime::context() const noexcept { return *context_; }

bool Runtime::covers_rotation_steps(
    const std::vector<int> &steps) const noexcept {
  if (steps.empty()) {
    return true;
  }
  if (galois_key_ == nullptr || !galois_key_->generated() ||
      galois_key_->allocation_device() != config_.device_id ||
      context_->key_galois_tool_ == nullptr) {
    return false;
  }
  const auto &elements = context_->key_galois_tool_->galois_elts();
  if (galois_key_->galois_elements() != elements ||
      galois_key_->key_count() != elements.size()) {
    return false;
  }
  try {
    for (const int step : steps) {
      const auto element = context_->key_galois_tool_->get_elt_from_step(step);
      const auto found = std::find(elements.begin(), elements.end(), element);
      if (found == elements.end()) {
        return false;
      }
      const auto index = static_cast<std::size_t>(found - elements.begin());
      if (!galois_key_->has_key(index)) {
        return false;
      }
    }
  } catch (...) {
    return false;
  }
  return true;
}

std::size_t Runtime::slot_count() const noexcept {
  const auto configured =
      context_->first_context_data().parms().sparse_slots();
  return configured == 0 ? context_->poly_degree_ / 2 : configured;
}

const LevelMap &Runtime::level_map() const noexcept { return level_map_; }

NativeLevel Runtime::native_level(const PhantomCiphertext &cipher) noexcept {
  return cipher.params_id();
}

NativeLevel Runtime::native_level(const PhantomPlaintext &plain) noexcept {
  return plain.chain_index();
}

LogicalLevel Runtime::logical_level(const PhantomCiphertext &cipher) const {
  return level_map_.to_logical(native_level(cipher));
}

LogicalLevel Runtime::logical_level(const PhantomPlaintext &plain) const {
  return level_map_.to_logical(native_level(plain));
}

void Runtime::for_each(std::size_t task_count, const Task &task) const {
  impl_->for_each(task_count, task);
}

void Runtime::check_worker(parallel::WorkerContext &worker) const {
  worker.assert_owner();
  if (&worker.context() != context_) {
    throw std::invalid_argument("GPU worker belongs to a different context");
  }
  if (worker.device_id() != config_.device_id) {
    throw std::invalid_argument("GPU worker belongs to a different CUDA device");
  }
}

void Runtime::check_native_level(NativeLevel requested) const {
  if (requested == 0 || requested >= context_->context_data_.size()) {
    throw std::out_of_range("CKKS data level is outside the context chain");
  }
}

void Runtime::validate_scale(double scale, NativeLevel level,
                             const char *operation) const {
  if (!std::isfinite(scale) || scale <= 0.0) {
    throw std::invalid_argument(std::string(operation) +
                                ": CKKS scale must be finite and positive");
  }
  const auto modulus_bits =
      context_->get_context_data(level).total_coeff_modulus_bit_count();
  if (std::log2(scale) >= static_cast<double>(modulus_bits)) {
    throw std::invalid_argument(std::string(operation) +
                                ": CKKS scale exceeds the coefficient modulus");
  }
}

void Runtime::validate_ciphertext(const PhantomCiphertext &cipher,
                                  const char *operation) const {
  const auto level = native_level(cipher);
  check_native_level(level);
  if (allocation_device(cipher) != config_.device_id ||
      pointer_device(cipher.data(), operation) != config_.device_id) {
    throw std::invalid_argument(std::string(operation) +
                                ": ciphertext belongs to a different CUDA device");
  }
  const auto &parms = context_->get_context_data(level).parms();
  if (cipher.size() == 0 || cipher.data() == nullptr ||
      cipher.parms_id() != parms.parms_id() ||
      cipher.poly_modulus_degree() != parms.poly_modulus_degree() ||
      cipher.coeff_modulus_size() != parms.coeff_modulus().size()) {
    throw std::invalid_argument(std::string(operation) +
                                ": ciphertext metadata does not match context");
  }
  validate_scale(cipher.scale(), level, operation);
}

void Runtime::validate_plaintext(const PhantomPlaintext &plain,
                                 const char *operation) const {
  const auto level = native_level(plain);
  check_native_level(level);
  if (allocation_device(plain) != config_.device_id ||
      pointer_device(plain.data(), operation) != config_.device_id) {
    throw std::invalid_argument(std::string(operation) +
                                ": plaintext belongs to a different CUDA device");
  }
  const auto &parms = context_->get_context_data(level).parms();
  if (plain.data() == nullptr ||
      plain.parms_id() != parms.parms_id() ||
      plain.poly_modulus_degree() != parms.poly_modulus_degree() ||
      plain.coeff_modulus_size() != parms.coeff_modulus().size()) {
    throw std::invalid_argument(std::string(operation) +
                                ": plaintext metadata does not match context");
  }
  validate_scale(plain.scale(), level, operation);
}

namespace {

bool scales_match(double lhs, double rhs) noexcept {
  constexpr double relative_tolerance = 1.0e-6;
  const double magnitude = std::max({1.0, std::abs(lhs), std::abs(rhs)});
  return std::abs(lhs - rhs) <= relative_tolerance * magnitude;
}

} // namespace

void Runtime::validate_add_operands(const PhantomCiphertext &lhs,
                                    const PhantomCiphertext &rhs,
                                    const char *operation) const {
  validate_ciphertext(lhs, operation);
  validate_ciphertext(rhs, operation);
  if (native_level(lhs) != native_level(rhs) || lhs.size() != rhs.size() ||
      lhs.is_ntt_form() != rhs.is_ntt_form() ||
      !scales_match(lhs.scale(), rhs.scale())) {
    throw std::invalid_argument(std::string(operation) +
                                ": ciphertext level, size, NTT form, and scale must match");
  }
}

void Runtime::validate_plain_operand(const PhantomCiphertext &lhs,
                                     const PhantomPlaintext &rhs,
                                     const char *operation) const {
  validate_ciphertext(lhs, operation);
  validate_plaintext(rhs, operation);
  if (!lhs.is_ntt_form() || native_level(lhs) != native_level(rhs) ||
      !scales_match(lhs.scale(), rhs.scale())) {
    throw std::invalid_argument(std::string(operation) +
                                ": ciphertext/plaintext level, NTT form, and scale must match");
  }
}

void Runtime::validate_multiply_operands(const PhantomCiphertext &lhs,
                                         const PhantomCiphertext &rhs,
                                         const char *operation) const {
  validate_ciphertext(lhs, operation);
  validate_ciphertext(rhs, operation);
  if (native_level(lhs) != native_level(rhs) ||
      lhs.is_ntt_form() != rhs.is_ntt_form()) {
    throw std::invalid_argument(std::string(operation) +
                                ": ciphertext level and NTT form must match");
  }
}

void Runtime::localize_inplace(parallel::WorkerContext &worker,
                               PhantomCiphertext &cipher,
                               const char *operation) const {
  check_worker(worker);
  validate_ciphertext(cipher, operation);
  if (allocation_stream(cipher) == worker.stream().cuda_stream()) {
    return;
  }
  auto localized = deep_copy(worker, cipher);
  cipher = std::move(localized);
}

PhantomPlaintext Runtime::encode(parallel::WorkerContext &worker,
                                 const std::vector<double> &values,
                                 double scale, LogicalLevel requested_level) const {
  return encode_native(worker, values, scale,
                       level_map_.to_native(requested_level));
}

PhantomPlaintext Runtime::encode_native(parallel::WorkerContext &worker,
                                        const std::vector<double> &values,
                                        double scale,
                                        NativeLevel requested_level) const {
  check_worker(worker);
  check_native_level(requested_level);
  validate_scale(scale, requested_level, "encode");
  if (values.size() != slot_count()) {
    throw std::invalid_argument(
        "CKKS input must match Runtime::slot_count() to keep the persistent "
        "encoder's sparse packing stable");
  }
  if (!std::all_of(values.begin(), values.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument("encode: CKKS values must all be finite");
  }
  PhantomPlaintext result;
  worker.encoder().encode(*context_, values, scale, result,
                          requested_level, worker.stream().native());
  const auto &parms = context_->get_context_data(requested_level).parms();
  result.set_parms_id(parms.parms_id());
  result.set_poly_modulus_degree(parms.poly_modulus_degree());
  result.set_coeff_modulus_size(parms.coeff_modulus().size());
  return result;
}

PhantomPlaintext Runtime::encode_constant(parallel::WorkerContext &worker,
                                          double value, double scale,
                                          LogicalLevel requested_level) const {
  return encode(worker, std::vector<double>(slot_count(), value), scale,
                requested_level);
}

std::vector<double> Runtime::decode(parallel::WorkerContext &worker,
                                    const PhantomPlaintext &plain) const {
  check_worker(worker);
  validate_plaintext(plain, "decode");
  std::vector<double> result;
  with_cross_stream_read(plain, worker.stream().cuda_stream(), [&] {
    worker.encoder().decode(*context_, plain, result, worker.stream().native());
  });
  worker.synchronize();
  return result;
}

PhantomCiphertext Runtime::encrypt(parallel::WorkerContext &worker,
                                   const PhantomPlaintext &plain) const {
  check_worker(worker);
  validate_plaintext(plain, "encrypt");
  const auto target_level = native_level(plain);
  PhantomCiphertext result;
  const auto first_level = context_->get_first_index();
  if (target_level < first_level) {
    throw std::invalid_argument(
        "encrypt: plaintext precedes Phantom's first data level");
  }
  public_key_->encrypt_zero_asymmetric_internal(
      *context_, result, first_level, worker.stream().cuda_stream());
  if (target_level != first_level) {
    ::mod_switch_to_inplace(*context_, result, target_level,
                            worker.stream().native());
  }
  result.set_parms_id(
      context_->get_context_data(target_level).parms().parms_id());
  result.set_scale(plain.scale());
  result.set_asymmetric(true);
  with_cross_stream_read(plain, worker.stream().cuda_stream(), [&] {
    ::add_plain_inplace(*context_, result, plain, worker.stream().native());
  });
  return result;
}

PhantomPlaintext Runtime::decrypt(parallel::WorkerContext &worker,
                                  const PhantomCiphertext &cipher) const {
  check_worker(worker);
  validate_ciphertext(cipher, "decrypt");
  PhantomPlaintext result;
  with_cross_stream_read(cipher, worker.stream().cuda_stream(), [&] {
    secret_key_->decrypt(*context_, cipher, result, worker.stream().native());
  });
  const auto &parms = context_->get_context_data(native_level(cipher)).parms();
  result.set_parms_id(parms.parms_id());
  result.set_poly_modulus_degree(parms.poly_modulus_degree());
  result.set_coeff_modulus_size(parms.coeff_modulus().size());
  return result;
}

PhantomCiphertext Runtime::deep_copy(parallel::WorkerContext &worker,
                                     const PhantomCiphertext &source) const {
  check_worker(worker);
  validate_ciphertext(source, "deep_copy");
  const auto source_stream = allocation_stream(source);
  const auto copy_stream = worker.stream().cuda_stream();
  order_cross_stream_copy(source_stream, copy_stream, true);
  PhantomCiphertext result;
  result.reinit_like(source.size(), source.coeff_modulus_size(),
                     source.poly_modulus_degree(),
                     copy_stream);
  result.set_chain_index(native_level(source));
  result.set_parms_id(source.parms_id());
  result.set_poly_modulus_degree(source.poly_modulus_degree());
  result.set_coeff_modulus_size(source.coeff_modulus_size());
  result.set_scale(source.scale());
  result.set_correction_factor(source.correction_factor());
  result.set_ntt_form(source.is_ntt_form());
  result.set_asymmetric(source.is_asymmetric());
  result.SetNoiseScaleDeg(source.GetNoiseScaleDeg());

  const std::size_t words =
      source.size() * source.coeff_modulus_size() * source.poly_modulus_degree();
  if (words != 0) {
    check_cuda(cudaMemcpyAsync(result.data(), source.data(),
                               words * sizeof(std::uint64_t),
                               cudaMemcpyDeviceToDevice,
                               copy_stream),
               "cudaMemcpyAsync(cipher deep copy)");
  }
  order_cross_stream_copy(source_stream, copy_stream, false);
  return result;
}

PhantomPlaintext Runtime::deep_copy(parallel::WorkerContext &worker,
                                    const PhantomPlaintext &source) const {
  check_worker(worker);
  validate_plaintext(source, "deep_copy");
  const auto source_stream = allocation_stream(source);
  const auto copy_stream = worker.stream().cuda_stream();
  order_cross_stream_copy(source_stream, copy_stream, true);
  PhantomPlaintext result;
  result.reinit_like(source.coeff_modulus_size(), source.poly_modulus_degree(),
                     copy_stream);
  result.set_chain_index(native_level(source));
  result.set_parms_id(source.parms_id());
  result.set_poly_modulus_degree(source.poly_modulus_degree());
  result.set_coeff_modulus_size(source.coeff_modulus_size());
  result.set_scale(source.scale());

  const std::size_t words = source.coeff_count();
  if (words != 0) {
    check_cuda(cudaMemcpyAsync(result.data(), source.data(),
                               words * sizeof(std::uint64_t),
                               cudaMemcpyDeviceToDevice,
                               copy_stream),
               "cudaMemcpyAsync(plain deep copy)");
  }
  order_cross_stream_copy(source_stream, copy_stream, false);
  return result;
}

PhantomCiphertext Runtime::add(parallel::WorkerContext &worker,
                               const PhantomCiphertext &lhs,
                               const PhantomCiphertext &rhs) const {
  validate_add_operands(lhs, rhs, "add");
  auto result = deep_copy(worker, lhs);
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    ::add_inplace(*context_, result, rhs, worker.stream().native());
  });
  return result;
}

PhantomCiphertext Runtime::add_plain(parallel::WorkerContext &worker,
                                     const PhantomCiphertext &lhs,
                                     const PhantomPlaintext &rhs) const {
  validate_plain_operand(lhs, rhs, "add_plain");
  auto result = deep_copy(worker, lhs);
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    add_plain_inplace(*context_, result, rhs, worker.stream().native());
  });
  return result;
}

void Runtime::add_inplace(parallel::WorkerContext &worker,
                          PhantomCiphertext &lhs,
                          const PhantomCiphertext &rhs) const {
  validate_add_operands(lhs, rhs, "add_inplace");
  localize_inplace(worker, lhs, "add_inplace");
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    ::add_inplace(*context_, lhs, rhs, worker.stream().native());
  });
}

PhantomCiphertext Runtime::negate(parallel::WorkerContext &worker,
                                  const PhantomCiphertext &cipher) const {
  validate_ciphertext(cipher, "negate");
  auto result = deep_copy(worker, cipher);
  negate_inplace(*context_, result, worker.stream().native());
  return result;
}

PhantomCiphertext Runtime::sub(parallel::WorkerContext &worker,
                               const PhantomCiphertext &lhs,
                               const PhantomCiphertext &rhs) const {
  validate_add_operands(lhs, rhs, "sub");
  auto result = deep_copy(worker, lhs);
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    sub_inplace(*context_, result, rhs, false, worker.stream().native());
  });
  return result;
}

PhantomCiphertext Runtime::sub_plain(parallel::WorkerContext &worker,
                                     const PhantomCiphertext &lhs,
                                     const PhantomPlaintext &rhs) const {
  validate_plain_operand(lhs, rhs, "sub_plain");
  auto result = deep_copy(worker, lhs);
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    sub_plain_inplace(*context_, result, rhs, worker.stream().native());
  });
  return result;
}

PhantomCiphertext Runtime::multiply(parallel::WorkerContext &worker,
                                    const PhantomCiphertext &lhs,
                                    const PhantomCiphertext &rhs) const {
  validate_multiply_operands(lhs, rhs, "multiply");
  auto result = deep_copy(worker, lhs);
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    ::multiply_inplace(*context_, result, rhs, worker.stream().native());
  });
  return result;
}

PhantomCiphertext Runtime::square(parallel::WorkerContext &worker,
                                  const PhantomCiphertext &cipher) const {
  validate_ciphertext(cipher, "square");
  auto result = deep_copy(worker, cipher);
  ::multiply_inplace(*context_, result, result, worker.stream().native());
  return result;
}

PhantomCiphertext Runtime::multiply_plain(parallel::WorkerContext &worker,
                                          const PhantomCiphertext &lhs,
                                          const PhantomPlaintext &rhs) const {
  validate_plain_operand(lhs, rhs, "multiply_plain");
  auto result = deep_copy(worker, lhs);
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    ::multiply_plain_inplace(*context_, result, rhs, worker.stream().native());
  });
  return result;
}

void Runtime::multiply_inplace(parallel::WorkerContext &worker,
                               PhantomCiphertext &lhs,
                               const PhantomCiphertext &rhs) const {
  validate_multiply_operands(lhs, rhs, "multiply_inplace");
  localize_inplace(worker, lhs, "multiply_inplace");
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    ::multiply_inplace(*context_, lhs, rhs, worker.stream().native());
  });
}

void Runtime::square_inplace(parallel::WorkerContext &worker,
                             PhantomCiphertext &cipher) const {
  localize_inplace(worker, cipher, "square_inplace");
  ::multiply_inplace(*context_, cipher, cipher, worker.stream().native());
}

void Runtime::multiply_plain_inplace(parallel::WorkerContext &worker,
                                     PhantomCiphertext &lhs,
                                     const PhantomPlaintext &rhs) const {
  validate_plain_operand(lhs, rhs, "multiply_plain_inplace");
  localize_inplace(worker, lhs, "multiply_plain_inplace");
  with_cross_stream_read(rhs, worker.stream().cuda_stream(), [&] {
    ::multiply_plain_inplace(*context_, lhs, rhs, worker.stream().native());
  });
}

PhantomCiphertext Runtime::rotate(parallel::WorkerContext &worker,
                                  const PhantomCiphertext &cipher,
                                  int step) const {
  if (galois_key_ == nullptr) {
    throw std::logic_error("rotate requires a PhantomGaloisKey");
  }
  validate_ciphertext(cipher, "rotate");
  auto result = deep_copy(worker, cipher);
  rotate_vector_inplace(*context_, result, step, *galois_key_,
                        worker.stream().native());
  return result;
}

void Runtime::rotate_inplace(parallel::WorkerContext &worker,
                             PhantomCiphertext &cipher, int step) const {
  if (galois_key_ == nullptr) {
    throw std::logic_error("rotate requires a PhantomGaloisKey");
  }
  localize_inplace(worker, cipher, "rotate_inplace");
  ::rotate_vector_inplace(*context_, cipher, step, *galois_key_,
                          worker.stream().native());
}

PhantomCiphertext Runtime::conjugate(
    parallel::WorkerContext &worker,
    const PhantomCiphertext &cipher) const {
  if (galois_key_ == nullptr) {
    throw std::logic_error("conjugate requires a PhantomGaloisKey");
  }
  validate_ciphertext(cipher, "conjugate");
  auto result = deep_copy(worker, cipher);
  ::complex_conjugate_inplace(*context_, result, *galois_key_,
                              worker.stream().native());
  return result;
}

void Runtime::conjugate_inplace(parallel::WorkerContext &worker,
                                PhantomCiphertext &cipher) const {
  if (galois_key_ == nullptr) {
    throw std::logic_error("conjugate requires a PhantomGaloisKey");
  }
  localize_inplace(worker, cipher, "conjugate_inplace");
  ::complex_conjugate_inplace(*context_, cipher, *galois_key_,
                              worker.stream().native());
}

PhantomCiphertext Runtime::relinearize(parallel::WorkerContext &worker,
                                       const PhantomCiphertext &cipher) const {
  if (relin_key_ == nullptr) {
    throw std::logic_error("relinearize requires a PhantomRelinKey");
  }
  validate_ciphertext(cipher, "relinearize");
  auto result = deep_copy(worker, cipher);
  ::relinearize_inplace(*context_, result, *relin_key_,
                        worker.stream().native());
  return result;
}

void Runtime::relinearize_inplace(parallel::WorkerContext &worker,
                                  PhantomCiphertext &cipher) const {
  if (relin_key_ == nullptr) {
    throw std::logic_error("relinearize requires a PhantomRelinKey");
  }
  localize_inplace(worker, cipher, "relinearize_inplace");
  ::relinearize_inplace(*context_, cipher, *relin_key_,
                        worker.stream().native());
}

PhantomCiphertext Runtime::rescale_to_next(
    parallel::WorkerContext &worker, const PhantomCiphertext &cipher) const {
  validate_ciphertext(cipher, "rescale_to_next");
  auto result = deep_copy(worker, cipher);
  ::rescale_to_next_inplace(*context_, result, worker.stream().native());
  result.set_parms_id(
      context_->get_context_data(native_level(result)).parms().parms_id());
  result.set_asymmetric(cipher.is_asymmetric());
  return result;
}

void Runtime::rescale_to_next_inplace(parallel::WorkerContext &worker,
                                      PhantomCiphertext &cipher) const {
  localize_inplace(worker, cipher, "rescale_to_next_inplace");
  const bool was_asymmetric = cipher.is_asymmetric();
  ::rescale_to_next_inplace(*context_, cipher, worker.stream().native());
  cipher.set_parms_id(
      context_->get_context_data(native_level(cipher)).parms().parms_id());
  cipher.set_asymmetric(was_asymmetric);
}

PhantomCiphertext Runtime::mod_switch_to(parallel::WorkerContext &worker,
                                         const PhantomCiphertext &cipher,
                                         LogicalLevel target) const {
  const auto current = logical_level(cipher);
  if (!level_map_.can_drop(current, target)) {
    throw std::invalid_argument("cannot modulus-switch upward in logical depth");
  }
  return mod_switch_to_native(worker, cipher, level_map_.to_native(target));
}

PhantomCiphertext Runtime::mod_switch_to_native(
    parallel::WorkerContext &worker, const PhantomCiphertext &cipher,
    NativeLevel target) const {
  check_native_level(target);
  validate_ciphertext(cipher, "mod_switch_to");
  if (native_level(cipher) > target) {
    throw std::invalid_argument("cannot modulus-switch to a higher level");
  }
  auto result = deep_copy(worker, cipher);
  mod_switch_to_inplace(*context_, result, target, worker.stream().native());
  result.set_parms_id(context_->get_context_data(target).parms().parms_id());
  result.set_asymmetric(cipher.is_asymmetric());
  return result;
}

PhantomPlaintext Runtime::mod_switch_to(parallel::WorkerContext &worker,
                                        const PhantomPlaintext &plain,
                                        LogicalLevel target) const {
  const auto current = logical_level(plain);
  if (!level_map_.can_drop(current, target)) {
    throw std::invalid_argument("cannot modulus-switch upward in logical depth");
  }
  return mod_switch_to_native(worker, plain, level_map_.to_native(target));
}

PhantomPlaintext Runtime::mod_switch_to_native(
    parallel::WorkerContext &worker, const PhantomPlaintext &plain,
    NativeLevel target) const {
  check_native_level(target);
  validate_plaintext(plain, "mod_switch_to");
  if (native_level(plain) > target) {
    throw std::invalid_argument("cannot modulus-switch to a higher level");
  }
  auto result = deep_copy(worker, plain);
  mod_switch_to_inplace(*context_, result, target, worker.stream().native());
  const auto &parms = context_->get_context_data(target).parms();
  result.set_parms_id(parms.parms_id());
  result.set_poly_modulus_degree(parms.poly_modulus_degree());
  result.set_coeff_modulus_size(parms.coeff_modulus().size());
  return result;
}

} // namespace he::gpu
