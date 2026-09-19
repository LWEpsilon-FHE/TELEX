#include "telex/layer/multi_gpu_bootstrap.hpp"

#include "he/gpu/runtime.hpp"
#include "he/gpu/parameter_contract.hpp"
#include "he/gpu/transfer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <cuda_runtime_api.h>
#include <phantom.h>

namespace telex::layer {
namespace {

using Clock = std::chrono::steady_clock;

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void reset_pool_high_water(int device_id) noexcept {
  int previous = device_id;
  const bool restore = cudaGetDevice(&previous) == cudaSuccess &&
                       previous != device_id;
  cudaMemPool_t pool{};
  std::uint64_t zero = 0;
  if (cudaSetDevice(device_id) == cudaSuccess &&
      cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess) {
    (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero);
    (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
  }
  if (restore) {
    (void)cudaSetDevice(previous);
  }
}

std::uint64_t device_pool_peak(int device_id) noexcept {
  int previous = device_id;
  const bool restore = cudaGetDevice(&previous) == cudaSuccess &&
                       previous != device_id;
  cudaMemPool_t pool{};
  std::uint64_t reserved_current = 0;
  std::uint64_t reserved_high = 0;
  if (cudaSetDevice(device_id) == cudaSuccess &&
      cudaDeviceGetDefaultMemPool(&pool, device_id) == cudaSuccess &&
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent,
                              &reserved_current) == cudaSuccess &&
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh,
                              &reserved_high) == cudaSuccess) {
    const auto result = std::max(reserved_current, reserved_high);
    if (restore) {
      (void)cudaSetDevice(previous);
    }
    return result;
  }
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
      total_bytes >= free_bytes) {
    const auto result = static_cast<std::uint64_t>(total_bytes - free_bytes);
    if (restore) {
      (void)cudaSetDevice(previous);
    }
    return result;
  }
  if (restore) {
    (void)cudaSetDevice(previous);
  }
  return 0;
}

std::vector<int> normalized_steps(std::vector<int> steps) {
  std::sort(steps.begin(), steps.end());
  steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
  return steps;
}

std::vector<int> required_projection_steps(
    const BsgsCacheList &ordered_caches,
    const ModelParams &model_params) {
  if (model_params.bsz == 0 || ordered_caches.empty() ||
      ordered_caches.front() == nullptr ||
      ordered_caches.front()->baby_step_count() == 0 ||
      ordered_caches.front()->giant_step_count() == 0) {
    throw std::invalid_argument(
        "prepared projection received an invalid shared BSGS layout");
  }
  const auto &first = *ordered_caches.front();
  for (const auto *cache : ordered_caches) {
    if (cache == nullptr ||
        cache->baby_step_count() != first.baby_step_count() ||
        cache->giant_step_count() != first.giant_step_count()) {
      throw std::invalid_argument(
          "prepared projection caches must share one BSGS layout");
    }
  }
  auto checked_step = [&](std::size_t factor) {
    if (factor > static_cast<std::size_t>(
                     (std::numeric_limits<int>::max)()) /
                     model_params.bsz) {
      throw std::overflow_error(
          "helper pair projection rotation step exceeds Phantom's API");
    }
    return static_cast<int>(factor * model_params.bsz);
  };

  std::vector<int> steps;
  steps.reserve(first.baby_step_count() + first.giant_step_count() - 2);
  for (std::size_t baby = 1; baby < first.baby_step_count(); ++baby) {
    steps.push_back(checked_step(baby));
  }
  for (std::size_t giant = 1; giant < first.giant_step_count(); ++giant) {
    if (giant > (std::numeric_limits<std::size_t>::max)() /
                    first.baby_step_count()) {
      throw std::overflow_error(
          "helper pair projection giant step overflows");
    }
    steps.push_back(checked_step(giant * first.baby_step_count()));
  }
  return normalized_steps(std::move(steps));
}

void validate_config(const MultiGpuBootstrapConfig &config) {
  if (config.device_ids.empty()) {
    throw std::invalid_argument(
        "multi-GPU bootstrap requires at least one device");
  }
  auto devices = config.device_ids;
  std::sort(devices.begin(), devices.end());
  if (devices.front() < 0 ||
      std::adjacent_find(devices.begin(), devices.end()) != devices.end()) {
    throw std::invalid_argument(
        "multi-GPU bootstrap device ids must be unique and nonnegative");
  }
  if (config.enable_plaintext_preparation &&
      config.application_rotation_steps.empty()) {
    throw std::invalid_argument(
        "helper encoding requires application projection rotation steps");
  }
}

void validate_barrier_contract(const he::ClassicBootstrapProfile &profile,
                               const phantom::EncryptionParameters &parameters,
                               const PhantomContext &application_context,
                               const std::vector<PhantomCiphertext> &inputs,
                               const BootstrapBarrierConfig &config) {
  if (inputs.empty()) {
    throw std::invalid_argument(
        "bootstrap barrier requires at least one ciphertext");
  }
  if (config.expected_batch_size != 0 &&
      inputs.size() != config.expected_batch_size) {
    throw std::invalid_argument(
        "bootstrap barrier input count does not match B1/B24 contract");
  }
  if (config.requested_workers != 1 && config.requested_workers != 2 &&
      config.requested_workers != 4) {
    throw std::invalid_argument(
        "bootstrap requested worker count must be one of 1, 2, or 4");
  }
  if (config.input_level.remaining != 0 ||
      config.output_level.remaining != profile.computation_levels) {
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
  const auto input_level = profile.input_native_level();
  if (input_level >= parameters.coeff_modulus().size()) {
    throw std::invalid_argument(
        "bootstrap input level does not fit the encryption parameters");
  }
  const auto expected_moduli =
      parameters.coeff_modulus().size() - input_level;
  const auto &expected_parms_id =
      application_context.get_context_data(input_level).parms().parms_id();
  for (const auto &input : inputs) {
    if (input.data() == nullptr || input.size() != 2 ||
        input.params_id() != input_level ||
        input.parms_id() != expected_parms_id ||
        input.poly_modulus_degree() != parameters.poly_modulus_degree() ||
        input.coeff_modulus_size() != expected_moduli ||
        !input.is_ntt_form() ||
        !std::isfinite(input.scale()) || input.scale() <= 0.0) {
      throw std::invalid_argument(
          "multi-GPU bootstrap received an invalid c0 ciphertext");
    }
  }
}

class BatchSync final {
public:
  explicit BatchSync(std::size_t participants)
      : participants_(participants) {}

  void input_ready() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++ready_;
    cv_.notify_all();
  }

  void wait_all_inputs() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return ready_ == participants_; });
  }

  void release_compute() {
    std::lock_guard<std::mutex> lock(mutex_);
    released_ = true;
    cv_.notify_all();
  }

  [[nodiscard]] bool wait_for_release() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return released_; });
    return !cancelled_;
  }

  void compute_done() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++done_;
    cv_.notify_all();
  }

  void wait_all_compute() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return done_ == participants_; });
  }

  void release_output() {
    std::lock_guard<std::mutex> lock(mutex_);
    output_released_ = true;
    cv_.notify_all();
  }

  void wait_for_output_release() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return output_released_; });
  }

  void cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_ = true;
    released_ = true;
    output_released_ = true;
    cv_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::size_t participants_{};
  std::size_t ready_{};
  std::size_t done_{};
  bool released_{};
  bool output_released_{};
  bool cancelled_{};
};

struct ShardResult {
  int device_id{-1};
  std::size_t begin{};
  std::vector<PhantomCiphertext> outputs;
  std::vector<he::bootstrap_timing::BootstrapTiming> calls;
  he::gpu::DeviceTransferTiming input_transfer;
  he::gpu::DeviceTransferTiming output_transfer;
  std::uint64_t device_peak_bytes{};
};

struct Job {
  const std::vector<PhantomCiphertext> *inputs{};
  std::size_t begin{};
  std::size_t end{};
  std::shared_ptr<BatchSync> sync;
  std::promise<ShardResult> promise;
};

struct PageParkJob {
  std::size_t page_id{};
  std::vector<PhantomCiphertext> inputs;
  std::promise<CiphertextPageTransfer> promise;
};

struct PageRestoreJob {
  std::size_t page_id{};
  std::promise<CiphertextPageRestore> promise;
};

std::size_t checked_projection_product(std::size_t left,
                                       std::size_t right,
                                       const char *description) {
  if (left != 0 &&
      right > (std::numeric_limits<std::size_t>::max)() / left) {
    throw std::length_error(std::string(description) + " is too large");
  }
  return left * right;
}

struct CacheSignature {
  std::shared_ptr<const vector::BsgsDiagonalCache::Storage> identity;
  std::size_t value_count{};
  std::size_t block_size{};
  std::size_t input_ciphertext_count{};
  std::size_t output_ciphertext_count{};
  std::size_t baby_step_count{};
  std::size_t giant_step_count{};
};

CacheSignature cache_signature(const vector::BsgsDiagonalCache &cache) {
  return CacheSignature{
      cache.identity(), cache.values().size(), cache.block_size(),
      cache.input_ciphertext_count(), cache.output_ciphertext_count(),
      cache.baby_step_count(), cache.giant_step_count()};
}

bool same_cache_signature(const CacheSignature &left,
                          const CacheSignature &right) noexcept {
  return left.identity == right.identity &&
         left.value_count == right.value_count &&
         left.block_size == right.block_size &&
         left.input_ciphertext_count == right.input_ciphertext_count &&
         left.output_ciphertext_count == right.output_ciphertext_count &&
         left.baby_step_count == right.baby_step_count &&
         left.giant_step_count == right.giant_step_count;
}

struct ProjectionEncodingPlan {
  BsgsCacheList ordered_caches;
  std::vector<CacheSignature> signatures;
  std::size_t block_size{};
  std::size_t input_ciphertext_count{};
  std::size_t baby_step_count{};
  std::size_t giant_step_count{};
  std::size_t total_output_ciphertexts{};
  std::size_t plaintext_count{};
  std::size_t bsz{};
  he::gpu::LogicalLevel level{};
  double scale{};
};

bool compatible_projection_scale(double left, double right) noexcept {
  constexpr double tolerance = 1.0e-6;
  return std::isfinite(left) && std::isfinite(right) && left > 0.0 &&
         right > 0.0 &&
         std::abs(left - right) <=
             tolerance * std::max(left, right);
}

ProjectionEncodingPlan make_projection_encoding_plan(
    const BsgsCacheList &ordered_caches,
    const ModelParams &model_params,
    const he::gpu::Runtime &application_runtime,
    he::gpu::LogicalLevel level,
    double scale) {
  if (model_params.bsz == 0 ||
      model_params.bsz > application_runtime.slot_count() ||
      application_runtime.slot_count() % model_params.bsz != 0) {
    throw std::invalid_argument(
        "helper encoding requires a valid packed batch size");
  }
  if (ordered_caches.empty() || level.remaining == 0 ||
      !std::isfinite(scale) || scale <= 0.0) {
    throw std::invalid_argument(
        "prepared plaintext cache received invalid caches, level, or scale");
  }
  static_cast<void>(application_runtime.level_map().to_native(level));

  ProjectionEncodingPlan result;
  result.ordered_caches = ordered_caches;
  result.block_size = application_runtime.slot_count() / model_params.bsz;
  result.bsz = model_params.bsz;
  result.level = level;
  result.scale = scale;
  result.signatures.reserve(ordered_caches.size());
  for (std::size_t index = 0; index < ordered_caches.size(); ++index) {
    const auto *cache = ordered_caches[index];
    if (cache == nullptr || cache->empty() ||
        cache->block_size() != result.block_size ||
        cache->input_ciphertext_count() == 0 ||
        cache->output_ciphertext_count() == 0 ||
        cache->baby_step_count() == 0 || cache->giant_step_count() == 0) {
      throw std::invalid_argument(
          "prepared BSGS cache has invalid dimensions");
    }
    std::size_t expected = checked_projection_product(
        cache->output_ciphertext_count(), cache->giant_step_count(),
        "helper encoding cache output/giant dimensions");
    expected = checked_projection_product(
        expected, cache->input_ciphertext_count(),
        "helper encoding cache input dimension");
    expected = checked_projection_product(
        expected, cache->baby_step_count(),
        "helper encoding cache baby dimension");
    expected = checked_projection_product(
        expected, cache->block_size(),
        "helper encoding cache value storage");
    if (cache->values().size() != expected) {
      throw std::invalid_argument(
          "prepared BSGS cache storage is invalid");
    }
    if (index == 0) {
      result.input_ciphertext_count = cache->input_ciphertext_count();
      result.baby_step_count = cache->baby_step_count();
      result.giant_step_count = cache->giant_step_count();
      if (result.block_size != 128 ||
          !((result.baby_step_count == 8 &&
             result.giant_step_count == 16) ||
            (result.baby_step_count == 16 &&
             result.giant_step_count == 8))) {
        throw std::invalid_argument(
            "prepared projection supports only 8x16 or 16x8 BSGS for "
            "128 feature blocks");
      }
    } else if (cache->input_ciphertext_count() !=
                   result.input_ciphertext_count ||
               cache->baby_step_count() != result.baby_step_count ||
               cache->giant_step_count() != result.giant_step_count) {
      throw std::invalid_argument(
          "prepared projection requires one shared ordered BSGS layout");
    }
    if (result.total_output_ciphertexts >
        (std::numeric_limits<std::size_t>::max)() -
            cache->output_ciphertext_count()) {
      throw std::length_error(
          "prepared projection output count is too large");
    }
    result.total_output_ciphertexts += cache->output_ciphertext_count();
    result.signatures.push_back(cache_signature(*cache));
  }
  result.plaintext_count = checked_projection_product(
      result.total_output_ciphertexts, result.giant_step_count,
      "helper encoding output/giant dimensions");
  result.plaintext_count = checked_projection_product(
      result.plaintext_count, result.input_ciphertext_count,
      "helper encoding input dimension");
  result.plaintext_count = checked_projection_product(
      result.plaintext_count, result.baby_step_count,
      "helper encoding plaintext count");
  return result;
}

std::uint64_t diagonal_fingerprint(const double *diagonal,
                                   std::size_t count) noexcept {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t index = 0; index < count; ++index) {
    const double value = diagonal[index];
    std::uint64_t bits{};
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    for (std::size_t byte = 0; byte < sizeof(bits); ++byte) {
      hash ^= (bits >> (byte * 8)) & UINT64_C(0xff);
      hash *= UINT64_C(1099511628211);
    }
  }
  return hash;
}

std::uint64_t double_bits(double value) noexcept {
  std::uint64_t bits{};
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

struct PlaintextDedupKey {
  std::uint64_t diagonal_hash{};
  std::uint64_t scale_bits{};
  std::size_t block_size{};
  std::size_t bsz{};
  std::size_t level{};

  bool operator==(const PlaintextDedupKey &other) const noexcept {
    return diagonal_hash == other.diagonal_hash &&
           scale_bits == other.scale_bits && block_size == other.block_size &&
           bsz == other.bsz && level == other.level;
  }
};

struct PlaintextDedupKeyHash {
  std::size_t operator()(const PlaintextDedupKey &key) const noexcept {
    std::size_t result = static_cast<std::size_t>(key.diagonal_hash);
    auto mix = [&](std::size_t value) {
      result ^= value + std::size_t{0x9e3779b9U} + (result << 6U) +
                (result >> 2U);
    };
    mix(static_cast<std::size_t>(key.scale_bits));
    mix(key.block_size);
    mix(key.bsz);
    mix(key.level);
    return result;
  }
};

struct UniqueDiagonalRecord {
  PlaintextDedupKey key;
  std::vector<double> canonical;
};

struct PreparedHostCache {
  CacheSignature signature;
  std::size_t bsz{};
  he::gpu::LogicalLevel level{};
  double scale{};
  std::vector<std::size_t> diagonal_to_pool;

  bool matches(const CacheSignature &candidate, std::size_t candidate_bsz,
               he::gpu::LogicalLevel candidate_level,
               double candidate_scale) const noexcept {
    return same_cache_signature(signature, candidate) &&
           bsz == candidate_bsz && level.remaining == candidate_level.remaining &&
           double_bits(scale) == double_bits(candidate_scale);
  }
};

struct ApplicationWorkerStream {
  cudaStream_t handle{};
  he::gpu::parallel::Stream *stream{};
};

class WorkerDiscoveryBarrier final {
public:
  explicit WorkerDiscoveryBarrier(std::size_t participants)
      : participants_(participants) {}

  void arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (++arrived_ == participants_) {
      cv_.notify_all();
    } else {
      cv_.wait(lock, [&] { return arrived_ == participants_; });
    }
  }

private:
  const std::size_t participants_;
  std::size_t arrived_{};
  std::mutex mutex_;
  std::condition_variable cv_;
};

std::vector<ApplicationWorkerStream> discover_application_worker_streams(
    const he::gpu::Runtime &runtime) {
  const std::size_t worker_count = runtime.config().workers;
  std::vector<ApplicationWorkerStream> result(worker_count);
  WorkerDiscoveryBarrier barrier(worker_count);
  runtime.for_each(
      worker_count,
      [&](std::size_t slot,
          he::gpu::parallel::WorkerContext &worker) {
        auto &stream = worker.stream();
        result[slot] = ApplicationWorkerStream{
            stream.cuda_stream(), &stream};
        barrier.arrive_and_wait();
      });
  for (std::size_t left = 0; left < result.size(); ++left) {
    for (std::size_t right = left + 1; right < result.size(); ++right) {
      if (result[left].handle == result[right].handle) {
        throw std::logic_error(
            "application Runtime worker stream discovery was not unique");
      }
    }
  }
  return result;
}

struct PlaintextSetupResult {
  int helper_device_id{-1};
  std::uint64_t helper_peak_bytes{};
  he::gpu::EncodingTiming encoding;
  he::gpu::DeviceTransferTiming preload_transfer;
  std::vector<std::vector<PhantomPlaintext>> worker_replicas;
};

struct PlaintextSetupJob {
  std::vector<const double *> unique_diagonals;
  std::size_t block_size{};
  std::size_t bsz{};
  he::gpu::LogicalLevel level{};
  double scale{};
  const std::vector<ApplicationWorkerStream> *application_streams{};
  std::promise<PlaintextSetupResult> promise;
};

class PreparedProjectionPlaintextCache final
    : public vector::BsgsPlaintextProvider {
public:
  PreparedProjectionPlaintextCache(
      const he::gpu::Runtime &application_runtime,
      ProjectionEncodingPlan plan,
      std::vector<std::size_t> ordinal_to_pool,
      const std::vector<ApplicationWorkerStream> &application_streams,
      const std::vector<std::vector<PhantomPlaintext>> &worker_replicas)
      : application_runtime_(&application_runtime), plan_(plan),
        ordinal_to_pool_(std::move(ordinal_to_pool)),
        worker_replicas_(&worker_replicas) {
    plan_.ordered_caches.clear();
    if (application_streams.empty() ||
        application_streams.size() != worker_replicas.size() ||
        ordinal_to_pool_.size() != plan_.plaintext_count ||
        worker_replicas.front().empty()) {
      throw std::invalid_argument(
          "prepared projection cache has invalid replica dimensions");
    }
    const std::size_t unique_count = worker_replicas.front().size();
    if (std::any_of(
            ordinal_to_pool_.begin(), ordinal_to_pool_.end(),
            [unique_count](std::size_t unique) {
              return unique >= unique_count;
            })) {
      throw std::invalid_argument(
          "prepared plaintext ordinal points outside its resident cache");
    }
    std::unordered_set<std::size_t> referenced(
        ordinal_to_pool_.begin(), ordinal_to_pool_.end());
    referenced_unique_count_ = referenced.size();
    worker_hits_.resize(application_streams.size());
    for (std::size_t slot = 0; slot < application_streams.size(); ++slot) {
      if (!stream_slots_.emplace(application_streams[slot].handle, slot)
               .second) {
        throw std::invalid_argument(
            "prepared projection cache received duplicate worker streams");
      }
    }
  }

  [[nodiscard]] bool matches(const ProjectionEncodingPlan &plan) const {
    if (plan.signatures.size() != plan_.signatures.size()) {
      return false;
    }
    for (std::size_t index = 0; index < plan.signatures.size(); ++index) {
      if (!same_cache_signature(plan.signatures[index],
                                plan_.signatures[index])) {
        return false;
      }
    }
    return plan.block_size == plan_.block_size &&
           plan.input_ciphertext_count == plan_.input_ciphertext_count &&
           plan.baby_step_count == plan_.baby_step_count &&
           plan.giant_step_count == plan_.giant_step_count &&
           plan.total_output_ciphertexts == plan_.total_output_ciphertexts &&
           plan.plaintext_count == plan_.plaintext_count &&
           plan.bsz == plan_.bsz &&
           plan.level.remaining == plan_.level.remaining &&
           compatible_projection_scale(plan.scale, plan_.scale);
  }

  void validate_projection(
      const std::vector<const vector::BsgsDiagonalCache *> &ordered_caches,
      std::size_t bsz,
      const he::gpu::Runtime &application_runtime,
      he::gpu::LogicalLevel level,
      double scale) const override {
    if (&application_runtime != application_runtime_ || bsz != plan_.bsz ||
        level.remaining != plan_.level.remaining ||
        !compatible_projection_scale(scale, plan_.scale) ||
        ordered_caches.size() != plan_.signatures.size()) {
      misses_.fetch_add(1, std::memory_order_relaxed);
      throw std::invalid_argument(
          "prepared projection does not match its setup metadata");
    }
    for (std::size_t index = 0; index < ordered_caches.size(); ++index) {
      if (ordered_caches[index] == nullptr ||
          !same_cache_signature(cache_signature(*ordered_caches[index]),
                                plan_.signatures[index])) {
        misses_.fetch_add(1, std::memory_order_relaxed);
        throw std::invalid_argument(
            "prepared projection cache identity/order does not match setup");
      }
    }
  }

  const PhantomPlaintext &plaintext(
      std::size_t ordinal,
      std::size_t bsz,
      const he::gpu::Runtime &application_runtime,
      he::gpu::parallel::WorkerContext &application_worker,
      he::gpu::LogicalLevel level,
      double scale) const override {
    if (&application_runtime != application_runtime_ ||
        bsz != plan_.bsz ||
        level.remaining != plan_.level.remaining ||
        !compatible_projection_scale(scale, plan_.scale) ||
        ordinal >= ordinal_to_pool_.size()) {
      misses_.fetch_add(1, std::memory_order_relaxed);
      throw std::invalid_argument(
          "prepared plaintext lookup does not match its setup contract");
    }
    const cudaStream_t worker_stream =
        application_worker.stream().cuda_stream();
    const auto stream = stream_slots_.find(worker_stream);
    if (stream == stream_slots_.end()) {
      misses_.fetch_add(1, std::memory_order_relaxed);
      throw std::logic_error(
          "prepared plaintext lookup came from an unknown Runtime worker");
    }
    const std::size_t stream_slot = stream->second;
    const std::size_t unique = ordinal_to_pool_[ordinal];
    if (unique >= (*worker_replicas_)[stream_slot].size()) {
      misses_.fetch_add(1, std::memory_order_relaxed);
      throw std::logic_error(
          "prepared plaintext lookup points outside its resident cache");
    }
    ++worker_hits_[stream_slot].value;
    return (*worker_replicas_)[stream_slot][unique];
  }

  void reset_counters() const noexcept {
    for (auto &counter : worker_hits_) {
      counter.value = 0;
    }
    misses_.store(0, std::memory_order_relaxed);
  }

  [[nodiscard]] std::uint64_t hits() const noexcept {
    return std::accumulate(
        worker_hits_.begin(), worker_hits_.end(), std::uint64_t{0},
        [](std::uint64_t total, const WorkerHitCounter &counter) {
          return total + counter.value;
        });
  }
  [[nodiscard]] std::uint64_t misses() const noexcept {
    return misses_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t referenced_unique_count() const noexcept {
    return referenced_unique_count_;
  }

private:
  struct alignas(64) WorkerHitCounter {
    std::uint64_t value{};
  };

  const he::gpu::Runtime *application_runtime_{};
  ProjectionEncodingPlan plan_;
  std::vector<std::size_t> ordinal_to_pool_;
  std::unordered_map<cudaStream_t, std::size_t> stream_slots_;
  const std::vector<std::vector<PhantomPlaintext>> *worker_replicas_{};
  std::size_t referenced_unique_count_{};
  mutable std::vector<WorkerHitCounter> worker_hits_;
  mutable std::atomic<std::uint64_t> misses_{0};
};

struct DeviceBundle {
  DeviceBundle(int device_id,
               const phantom::EncryptionParameters &parameters,
               const he::gpu::SecretKeyMaterial &secret_material,
               he::ClassicBootstrapProfile profile,
               bool isolate_encoding_timing)
      : device_id(device_id) {
    check_cuda(cudaSetDevice(device_id),
               "cudaSetDevice(bootstrap device bundle)");
    context = std::make_unique<PhantomContext>(parameters);
    secret_key = std::make_unique<PhantomSecretKey>(*context);
    he::gpu::import_secret_key_material(*context, *secret_key,
                                        secret_material);
    public_key = std::make_unique<PhantomPublicKey>(
        secret_key->gen_publickey(*context));
    relin_key = std::make_unique<PhantomRelinKey>(
        secret_key->gen_relinkey(*context));
    galois_key = std::make_unique<PhantomGaloisKey>();
    bootstrapper = std::make_unique<he::Bootstrapper>(
        *context, *secret_key, *public_key, *relin_key, *galois_key,
        std::move(profile));
    bootstrapper->prepare();

    he::gpu::RuntimeConfig runtime_config;
    runtime_config.workers = 1;
    runtime_config.device_id = device_id;
    runtime_config.isolate_encoding_timing = isolate_encoding_timing;
    runtime = std::make_unique<he::gpu::Runtime>(
        *context, *secret_key, *public_key, relin_key.get(),
        galois_key.get(), runtime_config, bootstrapper->profile().level_map());
  }

  int device_id{};
  std::unique_ptr<PhantomContext> context;
  std::unique_ptr<PhantomSecretKey> secret_key;
  std::unique_ptr<PhantomPublicKey> public_key;
  std::unique_ptr<PhantomRelinKey> relin_key;
  std::unique_ptr<PhantomGaloisKey> galois_key;
  std::unique_ptr<he::Bootstrapper> bootstrapper;
  std::unique_ptr<he::gpu::Runtime> runtime;
};

class DeviceWorker final {
public:
  DeviceWorker(int device_id,
               phantom::EncryptionParameters parameters,
               std::shared_ptr<const he::gpu::SecretKeyMaterial> secret,
               he::ClassicBootstrapProfile profile,
               he::gpu::Runtime &application_runtime)
      : device_id_(device_id), parameters_(std::move(parameters)),
        secret_(std::move(secret)), profile_(std::move(profile)),
        application_runtime_(&application_runtime),
        thread_([this] { run(); }) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return started_; });
    if (startup_error_) {
      lock.unlock();
      stop();
      std::rethrow_exception(startup_error_);
    }
  }

  ~DeviceWorker() { stop(); }

  DeviceWorker(const DeviceWorker &) = delete;
  DeviceWorker &operator=(const DeviceWorker &) = delete;

  std::future<ShardResult> submit(std::shared_ptr<Job> job) {
    auto future = job->promise.get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ || pending_ || plaintext_setup_pending_ ||
          page_park_pending_ || page_restore_pending_) {
        throw std::logic_error("bootstrap device worker is unavailable");
      }
      pending_ = std::move(job);
    }
    cv_.notify_all();
    return future;
  }

  std::future<PlaintextSetupResult> submit_plaintext_setup(
      std::shared_ptr<PlaintextSetupJob> job) {
    auto future = job->promise.get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ || pending_ || plaintext_setup_pending_ ||
          page_park_pending_ || page_restore_pending_) {
        throw std::logic_error("plaintext setup helper is unavailable");
      }
      plaintext_setup_pending_ = std::move(job);
    }
    cv_.notify_all();
    return future;
  }

  std::future<CiphertextPageTransfer> submit_page_park(
      std::shared_ptr<PageParkJob> job) {
    auto future = job->promise.get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ || pending_ || plaintext_setup_pending_ ||
          page_park_pending_ || page_restore_pending_) {
        throw std::logic_error("bootstrap device worker is unavailable");
      }
      page_park_pending_ = std::move(job);
    }
    cv_.notify_all();
    return future;
  }

  std::future<CiphertextPageRestore> submit_page_restore(
      std::shared_ptr<PageRestoreJob> job) {
    auto future = job->promise.get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ || pending_ || plaintext_setup_pending_ ||
          page_park_pending_ || page_restore_pending_) {
        throw std::logic_error("bootstrap device worker is unavailable");
      }
      page_restore_pending_ = std::move(job);
    }
    cv_.notify_all();
    return future;
  }

private:
  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  void report_started(std::exception_ptr error = {}) {
    std::lock_guard<std::mutex> lock(mutex_);
    startup_error_ = std::move(error);
    started_ = true;
    cv_.notify_all();
  }

  static void signal_failed_job(const std::shared_ptr<Job> &job,
                                std::exception_ptr error,
                                bool input_signaled,
                                bool compute_signaled) noexcept {
    try {
      if (!input_signaled) {
        job->sync->input_ready();
      }
      (void)job->sync->wait_for_release();
      if (!compute_signaled) {
        job->sync->compute_done();
      }
      job->sync->wait_for_output_release();
      job->promise.set_exception(std::move(error));
    } catch (...) {
    }
  }

  void execute(DeviceBundle &bundle, const std::shared_ptr<Job> &job) {
    bool input_signaled = false;
    bool compute_signaled = false;
    try {
      reset_pool_high_water(device_id_);
      std::vector<PhantomCiphertext> local_inputs;
      local_inputs.reserve(job->end - job->begin);
      he::gpu::DeviceTransferTiming input_transfer;
      for (std::size_t index = job->begin; index < job->end; ++index) {
        he::gpu::DeviceTransferTiming item;
        local_inputs.push_back(he::gpu::transfer_ciphertext(
            (*job->inputs)[index], *application_runtime_, *bundle.runtime,
            &item));
        input_transfer += item;
      }
      job->sync->input_ready();
      input_signaled = true;
      if (!job->sync->wait_for_release()) {
        throw std::runtime_error("multi-GPU bootstrap batch was cancelled");
      }

      ShardResult result;
      result.device_id = device_id_;
      result.begin = job->begin;
      result.input_transfer = input_transfer;
      [[maybe_unused]] const auto local_batch = he::bootstrap_3_batch(
          *bundle.bootstrapper, local_inputs, result.outputs, 1,
          &result.calls);
      job->sync->compute_done();
      compute_signaled = true;
      job->sync->wait_for_output_release();

      auto local_outputs = std::move(result.outputs);
      result.outputs.clear();
      result.outputs.reserve(local_outputs.size());
      for (const auto &output : local_outputs) {
        he::gpu::DeviceTransferTiming item;
        result.outputs.push_back(he::gpu::transfer_ciphertext(
            output, *bundle.runtime, *application_runtime_, &item));
        result.output_transfer += item;
      }
      result.device_peak_bytes = device_pool_peak(device_id_);
      job->promise.set_value(std::move(result));
    } catch (...) {
      signal_failed_job(job, std::current_exception(), input_signaled,
                        compute_signaled);
    }
  }

  void execute_plaintext_setup(
      DeviceBundle &bundle,
      const std::shared_ptr<PlaintextSetupJob> &job) {
    try {
      reset_pool_high_water(device_id_);
      PlaintextSetupResult result;
      result.helper_device_id = device_id_;
      if (job->application_streams == nullptr ||
          job->application_streams->empty() ||
          job->unique_diagonals.empty()) {
        throw std::invalid_argument(
            "plaintext setup job has no diagonals or application streams");
      }
      result.worker_replicas.resize(job->application_streams->size());
      for (auto &replica : result.worker_replicas) {
        replica.reserve(job->unique_diagonals.size());
      }

      bundle.runtime->for_each(
          1, [&](std::size_t,
                 he::gpu::parallel::WorkerContext &worker) {
            std::vector<double> diagonal(job->block_size);
            for (const double *source : job->unique_diagonals) {
              std::copy_n(source, job->block_size, diagonal.begin());
              const auto encode_start = Clock::now();
              auto helper_plaintext = vector::encode_bsgs_diagonal(
                  diagonal, job->bsz, *bundle.runtime, worker,
                  job->level, job->scale);
              worker.synchronize();
              result.encoding.wall_seconds +=
                  std::chrono::duration<double>(Clock::now() - encode_start)
                      .count();
              ++result.encoding.calls;

              for (std::size_t slot = 0;
                   slot < job->application_streams->size(); ++slot) {
                he::gpu::DeviceTransferTiming item_transfer;
                result.worker_replicas[slot].push_back(
                    he::gpu::transfer_ready_plaintext_to_stream(
                        helper_plaintext, *bundle.runtime,
                        *application_runtime_,
                        *(*job->application_streams)[slot].stream,
                        &item_transfer));
                result.preload_transfer += item_transfer;
              }
            }
          });
      result.helper_peak_bytes = device_pool_peak(device_id_);
      job->promise.set_value(std::move(result));
    } catch (...) {
      try {
        job->promise.set_exception(std::current_exception());
      } catch (...) {
      }
    }
  }

  void execute_page_park(
      DeviceBundle &bundle, const std::shared_ptr<PageParkJob> &job,
      std::unordered_map<std::size_t, std::vector<PhantomCiphertext>> &pages) {
    try {
      if (pages.find(job->page_id) != pages.end()) {
        throw std::invalid_argument("ciphertext page id is already parked");
      }
      CiphertextPageTransfer result;
      result.page_id = job->page_id;
      result.helper_device_id = device_id_;
      result.ciphertext_count = job->inputs.size();
      auto local = he::gpu::transfer_ciphertexts(
          job->inputs, *application_runtime_, *bundle.runtime,
          &result.transfer);
      pages.emplace(job->page_id, std::move(local));
      job->inputs.clear();
      job->promise.set_value(std::move(result));
    } catch (...) {
      try {
        job->promise.set_exception(std::current_exception());
      } catch (...) {
      }
    }
  }

  void execute_page_restore(
      DeviceBundle &bundle, const std::shared_ptr<PageRestoreJob> &job,
      std::unordered_map<std::size_t, std::vector<PhantomCiphertext>> &pages) {
    try {
      const auto found = pages.find(job->page_id);
      if (found == pages.end()) {
        throw std::out_of_range("ciphertext page id is not parked");
      }
      CiphertextPageRestore result;
      result.page.page_id = job->page_id;
      result.page.helper_device_id = device_id_;
      result.page.ciphertext_count = found->second.size();
      result.ciphertexts = he::gpu::transfer_ciphertexts(
          found->second, *bundle.runtime, *application_runtime_,
          &result.page.transfer);
      pages.erase(found);
      job->promise.set_value(std::move(result));
    } catch (...) {
      try {
        job->promise.set_exception(std::current_exception());
      } catch (...) {
      }
    }
  }

  void run() noexcept {
    try {
      DeviceBundle bundle(
          device_id_, parameters_, *secret_, profile_,
          application_runtime_->config().isolate_encoding_timing);
      report_started();
      std::unordered_map<std::size_t, std::vector<PhantomCiphertext>> pages;
      for (;;) {
        std::shared_ptr<Job> job;
        std::shared_ptr<PlaintextSetupJob> plaintext_setup_job;
        std::shared_ptr<PageParkJob> page_park_job;
        std::shared_ptr<PageRestoreJob> page_restore_job;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          cv_.wait(lock, [&] {
            return stopping_ || pending_ != nullptr ||
                   plaintext_setup_pending_ != nullptr ||
                   page_park_pending_ != nullptr ||
                   page_restore_pending_ != nullptr;
          });
          if (stopping_ && pending_ == nullptr &&
              plaintext_setup_pending_ == nullptr &&
              page_park_pending_ == nullptr &&
              page_restore_pending_ == nullptr) {
            break;
          }
          if (pending_ != nullptr) {
            job = std::move(pending_);
          } else if (plaintext_setup_pending_ != nullptr) {
            plaintext_setup_job = std::move(plaintext_setup_pending_);
          } else if (page_park_pending_ != nullptr) {
            page_park_job = std::move(page_park_pending_);
          } else {
            page_restore_job = std::move(page_restore_pending_);
          }
        }
        if (job != nullptr) {
          execute(bundle, job);
        } else if (plaintext_setup_job != nullptr) {
          execute_plaintext_setup(bundle, plaintext_setup_job);
        } else if (page_park_job != nullptr) {
          execute_page_park(bundle, page_park_job, pages);
        } else {
          execute_page_restore(bundle, page_restore_job, pages);
        }
      }
    } catch (...) {
      report_started(std::current_exception());
    }
  }

  int device_id_{};
  phantom::EncryptionParameters parameters_;
  std::shared_ptr<const he::gpu::SecretKeyMaterial> secret_;
  he::ClassicBootstrapProfile profile_;
  he::gpu::Runtime *application_runtime_{};
  std::mutex mutex_;
  std::condition_variable cv_;
  bool started_{};
  bool stopping_{};
  std::exception_ptr startup_error_;
  std::shared_ptr<Job> pending_;
  std::shared_ptr<PlaintextSetupJob> plaintext_setup_pending_;
  std::shared_ptr<PageParkJob> page_park_pending_;
  std::shared_ptr<PageRestoreJob> page_restore_pending_;
  std::thread thread_;
};

} // namespace

class MultiGpuBootstrapExecutor::Impl final {
public:
  Impl(he::gpu::Runtime &application_runtime,
       const phantom::EncryptionParameters &parameters,
       he::gpu::SecretKeyMaterial secret_key,
       MultiGpuBootstrapConfig config,
       he::ClassicBootstrapProfile profile)
      : application_runtime_(&application_runtime),
        parameters_(parameters), secret_(std::make_shared<
                                   const he::gpu::SecretKeyMaterial>(
                                   std::move(secret_key))),
        config_(std::move(config)), profile_(std::move(profile)) {
    validate_config(config_);
    if (!he::gpu::same_parameter_contract(
            application_runtime_->context().get_context_data(0).parms(),
            parameters_)) {
      throw std::invalid_argument(
          "multi-GPU parameters do not match the application Runtime context");
    }
    if (application_runtime_->level_map().max_remaining() !=
            profile_.computation_levels ||
        application_runtime_->level_map().first_native() !=
            profile_.level_map().first_native()) {
      throw std::invalid_argument(
          "multi-GPU profile does not match the application Runtime level map");
    }
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count),
               "cudaGetDeviceCount(multi-GPU bootstrap)");
    for (const int device : config_.device_ids) {
      if (device >= device_count) {
        throw std::out_of_range(
            "multi-GPU bootstrap device is outside the visible CUDA range");
      }
      if (device == application_runtime_->device_id()) {
        throw std::invalid_argument(
            "bootstrap devices must be distinct from the application GPU");
      }
    }
    application_steps_ =
        normalized_steps(config_.application_rotation_steps);
    if (!application_runtime_->covers_rotation_steps(application_steps_)) {
      throw std::invalid_argument(
          "application Runtime does not own every requested rotation key");
    }
    workers_.reserve(config_.device_ids.size());
    for (std::size_t index = 0; index < config_.device_ids.size(); ++index) {
      const int device = config_.device_ids[index];
      workers_.push_back(std::make_unique<DeviceWorker>(
          device, parameters_, secret_, profile_, *application_runtime_));
    }
    prepared_ = true;
  }

  BootstrapBarrierResult refresh(
      const std::vector<PhantomCiphertext> &inputs,
      const BootstrapBarrierConfig &barrier) {
    if (busy_.test_and_set(std::memory_order_acquire)) {
      throw std::logic_error(
          "one multi-GPU bootstrap executor cannot run concurrent batches");
    }
    struct BusyRelease {
      std::atomic_flag &flag;
      ~BusyRelease() { flag.clear(std::memory_order_release); }
    } release{busy_};

    validate_barrier_contract(profile_, parameters_,
                              application_runtime_->context(), inputs,
                              barrier);
    const auto request_start = Clock::now();
    const std::size_t shard_count = std::min(
        {inputs.size(), workers_.size(), barrier.requested_workers});
    if (application_runtime_->config().isolate_encoding_timing &&
        shard_count != 1) {
      throw std::invalid_argument(
          "isolated CKKS encoding timing requires one active bootstrap "
          "helper shard");
    }
    auto sync = std::make_shared<BatchSync>(shard_count);
    std::vector<std::future<ShardResult>> futures;
    futures.reserve(shard_count);
    try {
      for (std::size_t shard = 0; shard < shard_count; ++shard) {
        auto job = std::make_shared<Job>();
        job->inputs = &inputs;
        job->begin = inputs.size() * shard / shard_count;
        job->end = inputs.size() * (shard + 1) / shard_count;
        job->sync = sync;
        futures.push_back(workers_[shard]->submit(std::move(job)));
      }
    } catch (...) {
      sync->cancel();
      for (auto &future : futures) {
        if (future.valid()) {
          future.wait();
        }
      }
      throw;
    }

    sync->wait_all_inputs();
    const auto compute_start = Clock::now();
    sync->release_compute();
    sync->wait_all_compute();
    const auto compute_end = Clock::now();
    sync->release_output();
    const double compute_seconds =
        std::chrono::duration<double>(compute_end - compute_start).count();

    BootstrapBarrierResult result;
    result.ciphertexts.resize(inputs.size());
    result.calls.resize(inputs.size());
    result.minimum_input_scale =
        (std::numeric_limits<double>::infinity)();
    for (const auto &input : inputs) {
      result.minimum_input_scale =
          std::min(result.minimum_input_scale, input.scale());
      result.maximum_input_scale =
          std::max(result.maximum_input_scale, input.scale());
    }

    std::exception_ptr first_shard_error;
    for (auto &future : futures) {
      try {
        auto shard = future.get();
        result.parallel.input_transfer += shard.input_transfer;
        result.parallel.output_transfer += shard.output_transfer;
        result.parallel.helper_device_peaks.push_back(
            he::DeviceMemoryPeak{shard.device_id, shard.device_peak_bytes});
        result.parallel.active_helper_device_ids.push_back(shard.device_id);
        for (std::size_t offset = 0; offset < shard.outputs.size(); ++offset) {
          const auto index = shard.begin + offset;
          result.ciphertexts[index] = std::move(shard.outputs[offset]);
          result.calls[index] = shard.calls[offset];
        }
      } catch (...) {
        if (first_shard_error == nullptr) {
          first_shard_error = std::current_exception();
        }
      }
    }
    if (first_shard_error != nullptr) {
      std::rethrow_exception(first_shard_error);
    }
    for (const int device : config_.device_ids) {
      const auto found = std::find_if(
          result.parallel.helper_device_peaks.begin(),
          result.parallel.helper_device_peaks.end(),
          [device](const auto &peak) { return peak.device_id == device; });
      if (found == result.parallel.helper_device_peaks.end()) {
        result.parallel.helper_device_peaks.push_back(
            he::DeviceMemoryPeak{device, device_pool_peak(device)});
      }
    }
    std::sort(result.parallel.active_helper_device_ids.begin(),
              result.parallel.active_helper_device_ids.end());
    std::sort(result.parallel.helper_device_peaks.begin(),
              result.parallel.helper_device_peaks.end(),
              [](const auto &lhs, const auto &rhs) {
                return lhs.device_id < rhs.device_id;
              });
    result.parallel.requested_worker_threads = barrier.requested_workers;
    result.parallel.worker_threads = shard_count;
    result.parallel.timing = he::bootstrap_timing::summarize_serial_batch(
        compute_seconds, result.calls);
    result.parallel.request_wall_seconds = std::chrono::duration<double>(
        Clock::now() - request_start).count();

    const auto output_level = profile_.output_native_level();
    const auto output_moduli =
        parameters_.coeff_modulus().size() - output_level;
    const auto &output_parms_id = application_runtime_->context()
                                      .get_context_data(output_level)
                                      .parms()
                                      .parms_id();
    for (const auto &output : result.ciphertexts) {
      if (output.data() == nullptr || output.size() != 2 ||
          output.params_id() != output_level ||
          output.parms_id() != output_parms_id ||
          output.poly_modulus_degree() != parameters_.poly_modulus_degree() ||
          output.coeff_modulus_size() != output_moduli ||
          !output.is_ntt_form() ||
          !std::isfinite(output.scale()) ||
          std::abs(output.scale() - profile_.final_scale) >
              profile_.final_scale * 1.0e-9) {
        throw std::runtime_error(
            "multi-GPU bootstrap returned an invalid c20 ciphertext");
      }
    }
    return result;
  }

  BsgsPlaintextSetupTiming prepare_bsgs(
      const BsgsCacheList &ordered_caches,
      const ModelParams &model_params,
      he::gpu::LogicalLevel input_level,
      double input_scale) {
    if (!config_.enable_plaintext_preparation) {
      throw std::logic_error(
          "plaintext preparation was not enabled for this helper executor");
    }
    if (busy_.test_and_set(std::memory_order_acquire)) {
      throw std::logic_error(
          "one multi-GPU executor cannot run concurrent requests");
    }
    struct BusyRelease {
      std::atomic_flag &flag;
      ~BusyRelease() { flag.clear(std::memory_order_release); }
    } release{busy_};
    if (plaintext_setup_sealed_) {
      throw std::logic_error(
          "all plaintext weights must be prepared before formal inference");
    }
    const auto setup_start = Clock::now();
    const auto required_steps =
        required_projection_steps(ordered_caches, model_params);
    if (!std::includes(application_steps_.begin(), application_steps_.end(),
                       required_steps.begin(), required_steps.end())) {
      throw std::invalid_argument(
          "application rotation keys do not cover this BSGS layout");
    }
    const auto plan = make_projection_encoding_plan(
        ordered_caches, model_params, *application_runtime_, input_level,
        input_scale);

    const auto native_level =
        application_runtime_->level_map().to_native(input_level);
    const auto &native_parameters = application_runtime_->context()
                                        .get_context_data(native_level)
                                        .parms();
    std::uint64_t bytes_per_plaintext = checked_projection_product(
        native_parameters.poly_modulus_degree(),
        native_parameters.coeff_modulus().size(),
        "prepared plaintext active words");
    bytes_per_plaintext = checked_projection_product(
        bytes_per_plaintext, sizeof(std::uint64_t),
        "prepared plaintext active bytes");
    if (plan.plaintext_count >
        (std::numeric_limits<std::uint64_t>::max)() /
            bytes_per_plaintext) {
      throw std::overflow_error(
          "logical prepared plaintext cache byte count overflows");
    }

    for (const auto &prepared : prepared_projections_) {
      if (prepared->matches(plan)) {
        BsgsPlaintextSetupTiming reused;
        reused.helper_device_id = config_.device_ids.front();
        reused.worker_replicas = application_streams_.size();
        reused.logical_plaintext_count = plan.plaintext_count;
        reused.unique_plaintext_count =
            prepared->referenced_unique_count();
        reused.pool_unique_plaintext_count = unique_diagonals_.size();
        reused.logical_plaintext_bytes =
            bytes_per_plaintext * plan.plaintext_count;
        reused.pool_resident_plaintext_bytes = pool_resident_bytes_;
        reused.helper_peak_bytes =
            device_pool_peak(config_.device_ids.front());
        reused.cache_reused = true;
        reused.setup_wall_seconds = std::chrono::duration<double>(
            Clock::now() - setup_start).count();
        return reused;
      }
    }

    if (application_streams_.empty()) {
      application_streams_ =
          discover_application_worker_streams(*application_runtime_);
      plaintext_pool_.resize(application_streams_.size());
    }

    struct PendingCache {
      PreparedHostCache prepared;
    };
    std::vector<PendingCache> pending_caches;
    std::vector<UniqueDiagonalRecord> pending_unique;
    std::unordered_map<PlaintextDedupKey, std::vector<std::size_t>,
                       PlaintextDedupKeyHash>
        pending_buckets;
    std::vector<std::size_t> ordinal_to_pool;
    ordinal_to_pool.reserve(plan.plaintext_count);

    auto find_existing_cache = [&](const CacheSignature &signature)
        -> const PreparedHostCache * {
      const auto existing = std::find_if(
          prepared_host_caches_.begin(), prepared_host_caches_.end(),
          [&](const PreparedHostCache &candidate) {
            return candidate.matches(signature, plan.bsz, plan.level,
                                     plan.scale);
          });
      if (existing != prepared_host_caches_.end()) {
        return &*existing;
      }
      const auto pending = std::find_if(
          pending_caches.begin(), pending_caches.end(),
          [&](const PendingCache &candidate) {
            return candidate.prepared.matches(
                signature, plan.bsz, plan.level, plan.scale);
          });
      return pending == pending_caches.end() ? nullptr : &pending->prepared;
    };

    for (std::size_t cache_index = 0;
         cache_index < plan.ordered_caches.size(); ++cache_index) {
      const auto &cache = *plan.ordered_caches[cache_index];
      const auto &signature = plan.signatures[cache_index];
      const PreparedHostCache *prepared = find_existing_cache(signature);
      if (prepared == nullptr) {
        PendingCache pending;
        pending.prepared.signature = signature;
        pending.prepared.bsz = plan.bsz;
        pending.prepared.level = plan.level;
        pending.prepared.scale = plan.scale;
        const std::size_t diagonal_count =
            cache.values().size() / plan.block_size;
        pending.prepared.diagonal_to_pool.reserve(diagonal_count);
        for (std::size_t diagonal_index = 0;
             diagonal_index < diagonal_count; ++diagonal_index) {
          const double *diagonal = cache.values().data() +
                                   diagonal_index * plan.block_size;
          const PlaintextDedupKey key{
              diagonal_fingerprint(diagonal, plan.block_size),
              double_bits(plan.scale), plan.block_size, plan.bsz,
              plan.level.remaining};
          std::size_t pool_index =
              (std::numeric_limits<std::size_t>::max)();
          const auto global_bucket = dedup_buckets_.find(key);
          if (global_bucket != dedup_buckets_.end()) {
            for (const std::size_t candidate : global_bucket->second) {
              if (std::equal(
                      diagonal, diagonal + plan.block_size,
                      unique_diagonals_[candidate].canonical.begin())) {
                pool_index = candidate;
                break;
              }
            }
          }
          if (pool_index ==
              (std::numeric_limits<std::size_t>::max)()) {
            auto &bucket = pending_buckets[key];
            for (const std::size_t candidate : bucket) {
              if (std::equal(
                      diagonal, diagonal + plan.block_size,
                      pending_unique[candidate].canonical.begin())) {
                pool_index = unique_diagonals_.size() + candidate;
                break;
              }
            }
            if (pool_index ==
                (std::numeric_limits<std::size_t>::max)()) {
              const std::size_t pending_index = pending_unique.size();
              pending_unique.push_back(UniqueDiagonalRecord{
                  key, std::vector<double>(
                           diagonal, diagonal + plan.block_size)});
              bucket.push_back(pending_index);
              pool_index = unique_diagonals_.size() + pending_index;
            }
          }
          pending.prepared.diagonal_to_pool.push_back(pool_index);
        }
        pending_caches.push_back(std::move(pending));
        prepared = &pending_caches.back().prepared;
      }
      ordinal_to_pool.insert(ordinal_to_pool.end(),
                             prepared->diagonal_to_pool.begin(),
                             prepared->diagonal_to_pool.end());
    }
    if (ordinal_to_pool.size() != plan.plaintext_count) {
      throw std::logic_error(
          "prepared projection ordinal map has the wrong size");
    }

    PlaintextSetupResult helper;
    helper.helper_device_id = config_.device_ids.front();
    if (!pending_unique.empty()) {
      auto job = std::make_shared<PlaintextSetupJob>();
      job->unique_diagonals.reserve(pending_unique.size());
      for (const auto &record : pending_unique) {
        job->unique_diagonals.push_back(record.canonical.data());
      }
      job->block_size = plan.block_size;
      job->bsz = plan.bsz;
      job->level = plan.level;
      job->scale = plan.scale;
      job->application_streams = &application_streams_;
      auto future = workers_.front()->submit_plaintext_setup(std::move(job));
      helper = future.get();
      if (helper.encoding.calls != pending_unique.size() ||
          helper.worker_replicas.size() != application_streams_.size()) {
        throw std::logic_error(
            "helper plaintext setup did not materialize the planned cache");
      }
      const std::size_t original_pool_size = unique_diagonals_.size();
      for (std::size_t slot = 0; slot < plaintext_pool_.size(); ++slot) {
        auto &source = helper.worker_replicas[slot];
        if (source.size() != pending_unique.size() ||
            plaintext_pool_[slot].size() != original_pool_size) {
          throw std::logic_error(
              "an application worker plaintext replica is incomplete");
        }
        plaintext_pool_[slot].reserve(original_pool_size + source.size());
        for (auto &plaintext : source) {
          if (plaintext.data() == nullptr ||
              plaintext.data_ptr().get_stream() !=
                  application_streams_[slot].handle) {
            throw std::logic_error(
                "prepared plaintext replica uses the wrong worker stream");
          }
          plaintext_pool_[slot].push_back(std::move(plaintext));
        }
      }
      for (std::size_t index = 0; index < pending_unique.size(); ++index) {
        dedup_buckets_[pending_unique[index].key].push_back(
            unique_diagonals_.size());
        unique_diagonals_.push_back(std::move(pending_unique[index]));
      }
      pool_resident_bytes_ +=
          static_cast<std::uint64_t>(helper.preload_transfer.bytes);
    } else {
      helper.helper_peak_bytes =
          device_pool_peak(config_.device_ids.front());
    }
    for (auto &pending : pending_caches) {
      prepared_host_caches_.push_back(std::move(pending.prepared));
    }

    auto prepared = std::make_unique<PreparedProjectionPlaintextCache>(
        *application_runtime_, plan, std::move(ordinal_to_pool),
        application_streams_, plaintext_pool_);
    BsgsPlaintextSetupTiming timing;
    timing.helper_device_id = helper.helper_device_id;
    timing.worker_replicas = application_streams_.size();
    timing.logical_plaintext_count = plan.plaintext_count;
    timing.unique_plaintext_count = prepared->referenced_unique_count();
    timing.new_plaintext_count = pending_unique.size();
    timing.pool_unique_plaintext_count = unique_diagonals_.size();
    timing.logical_plaintext_bytes =
        bytes_per_plaintext * plan.plaintext_count;
    timing.resident_plaintext_bytes =
        static_cast<std::uint64_t>(helper.preload_transfer.bytes);
    timing.pool_resident_plaintext_bytes = pool_resident_bytes_;
    timing.helper_encoding = helper.encoding;
    timing.preload_transfer = helper.preload_transfer;
    timing.helper_peak_bytes = helper.helper_peak_bytes;
    timing.setup_wall_seconds = std::chrono::duration<double>(
        Clock::now() - setup_start).count();
    prepared_projections_.push_back(std::move(prepared));
    return timing;
  }

  void seal_plaintext_setup() {
    if (!config_.enable_plaintext_preparation) {
      throw std::logic_error(
          "plaintext preparation was not enabled for this helper executor");
    }
    if (busy_.test_and_set(std::memory_order_acquire)) {
      throw std::logic_error(
          "one multi-GPU executor cannot run concurrent requests");
    }
    struct BusyRelease {
      std::atomic_flag &flag;
      ~BusyRelease() { flag.clear(std::memory_order_release); }
    } release{busy_};
    if (prepared_projections_.empty()) {
      throw std::logic_error(
          "at least one plaintext projection plan must be prepared before "
          "sealing setup");
    }
    plaintext_setup_sealed_ = true;
  }

  BsgsProjectionExecutionResult project_bsgs(
      const std::vector<PhantomCiphertext> &inputs,
      const BsgsCacheList &ordered_caches,
      const ModelParams &model_params) {
    if (!config_.enable_plaintext_preparation) {
      throw std::logic_error(
          "plaintext preparation was not enabled for this helper executor");
    }
    if (busy_.test_and_set(std::memory_order_acquire)) {
      throw std::logic_error(
          "one multi-GPU executor cannot run concurrent requests");
    }
    struct BusyRelease {
      std::atomic_flag &flag;
      ~BusyRelease() { flag.clear(std::memory_order_release); }
    } release{busy_};
    if (!plaintext_setup_sealed_) {
      throw std::logic_error(
          "plaintext setup must be explicitly sealed before projection");
    }
    const auto request_start = Clock::now();
    if (inputs.empty()) {
      throw std::invalid_argument(
          "prepared projection requires ciphertext inputs");
    }
    const auto input_level = application_runtime_->logical_level(
        inputs.front());
    const double input_scale = inputs.front().scale();
    const auto native_level =
        he::gpu::Runtime::native_level(inputs.front());
    for (const auto &input : inputs) {
      if (input.data() == nullptr ||
          he::gpu::Runtime::native_level(input) != native_level ||
          !compatible_projection_scale(input.scale(), input_scale)) {
        throw std::invalid_argument(
            "prepared projection requires matching ciphertext inputs");
      }
    }
    const auto plan = make_projection_encoding_plan(
        ordered_caches, model_params, *application_runtime_, input_level,
        input_scale);
    if (inputs.size() != plan.input_ciphertext_count) {
      throw std::invalid_argument(
          "prepared projection input count does not match its cache");
    }
    const auto found = std::find_if(
        prepared_projections_.begin(), prepared_projections_.end(),
        [&](const auto &prepared) { return prepared->matches(plan); });
    if (found == prepared_projections_.end()) {
      throw std::logic_error(
          "plaintext weights must be prepared during setup before "
          "projection timing");
    }
    auto &prepared = **found;

    BsgsProjectionExecutionResult result;
    prepared.reset_counters();
    const auto compute_start = Clock::now();
    result.ciphertexts = vector::VecPlainMatrixMult_fused_diag_bsgs(
        inputs, ordered_caches, *application_runtime_, model_params,
        &prepared);
    const auto compute_end = Clock::now();
    result.timing.worker_threads = application_runtime_->config().workers;
    result.timing.compute_only_wall_seconds =
        std::chrono::duration<double>(compute_end - compute_start).count();
    result.timing.plaintext_cache_hits = prepared.hits();
    result.timing.plaintext_cache_misses = prepared.misses();
    if (result.timing.plaintext_cache_hits != plan.plaintext_count ||
        result.timing.plaintext_cache_misses != 0) {
      throw std::logic_error(
          "timed projection did not use the prepared plaintext cache "
          "exactly once per logical diagonal");
    }
    result.timing.request_wall_seconds = std::chrono::duration<double>(
        Clock::now() - request_start).count();
    return result;
  }

  CiphertextPageTransfer park_ciphertext_page(
      std::size_t page_id, std::vector<PhantomCiphertext> ciphertexts) {
    if (busy_.test_and_set(std::memory_order_acquire)) {
      throw std::logic_error(
          "one multi-GPU executor cannot run concurrent requests");
    }
    struct BusyRelease {
      std::atomic_flag &flag;
      ~BusyRelease() { flag.clear(std::memory_order_release); }
    } release{busy_};
    if (ciphertexts.empty()) {
      throw std::invalid_argument("cannot park an empty ciphertext page");
    }
    auto job = std::make_shared<PageParkJob>();
    job->page_id = page_id;
    job->inputs = std::move(ciphertexts);
    return workers_[page_id % workers_.size()]
        ->submit_page_park(std::move(job))
        .get();
  }

  CiphertextPageRestore restore_ciphertext_page(std::size_t page_id) {
    if (busy_.test_and_set(std::memory_order_acquire)) {
      throw std::logic_error(
          "one multi-GPU executor cannot run concurrent requests");
    }
    struct BusyRelease {
      std::atomic_flag &flag;
      ~BusyRelease() { flag.clear(std::memory_order_release); }
    } release{busy_};
    auto job = std::make_shared<PageRestoreJob>();
    job->page_id = page_id;
    return workers_[page_id % workers_.size()]
        ->submit_page_restore(std::move(job))
        .get();
  }

  he::gpu::Runtime *application_runtime_{};
  phantom::EncryptionParameters parameters_;
  std::shared_ptr<const he::gpu::SecretKeyMaterial> secret_;
  MultiGpuBootstrapConfig config_;
  he::ClassicBootstrapProfile profile_;
  std::vector<int> application_steps_;
  std::vector<std::unique_ptr<DeviceWorker>> workers_;
  std::vector<ApplicationWorkerStream> application_streams_;
  std::vector<std::vector<PhantomPlaintext>> plaintext_pool_;
  std::vector<UniqueDiagonalRecord> unique_diagonals_;
  std::unordered_map<PlaintextDedupKey, std::vector<std::size_t>,
                     PlaintextDedupKeyHash>
      dedup_buckets_;
  std::vector<PreparedHostCache> prepared_host_caches_;
  std::vector<std::unique_ptr<PreparedProjectionPlaintextCache>>
      prepared_projections_;
  std::uint64_t pool_resident_bytes_{};
  bool plaintext_setup_sealed_{};
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  bool prepared_{};
};

MultiGpuBootstrapExecutor::MultiGpuBootstrapExecutor(
    he::gpu::Runtime &application_runtime,
    const phantom::EncryptionParameters &parameters,
    he::gpu::SecretKeyMaterial secret_key,
    MultiGpuBootstrapConfig config,
    he::ClassicBootstrapProfile profile)
    : impl_(std::make_unique<Impl>(
          application_runtime, parameters, std::move(secret_key),
          std::move(config), std::move(profile))) {}

MultiGpuBootstrapExecutor::~MultiGpuBootstrapExecutor() = default;

const he::ClassicBootstrapProfile &
MultiGpuBootstrapExecutor::profile() const noexcept {
  return impl_->profile_;
}

bool MultiGpuBootstrapExecutor::prepared() const noexcept {
  return impl_->prepared_;
}

bool MultiGpuBootstrapExecutor::covers_application_rotation_steps(
    const std::vector<int> &steps) const {
  const auto requested = normalized_steps(steps);
  return std::includes(impl_->application_steps_.begin(),
                       impl_->application_steps_.end(), requested.begin(),
                       requested.end()) &&
         impl_->application_runtime_->covers_rotation_steps(requested);
}

BootstrapBarrierResult MultiGpuBootstrapExecutor::refresh(
    const std::vector<PhantomCiphertext> &inputs,
    const BootstrapBarrierConfig &config) {
  return impl_->refresh(inputs, config);
}

BsgsPlaintextSetupTiming MultiGpuBootstrapExecutor::prepare_bsgs(
    const BsgsCacheList &ordered_caches,
    const ModelParams &model_params,
    he::gpu::LogicalLevel input_level,
    double input_scale) {
  return impl_->prepare_bsgs(
      ordered_caches, model_params, input_level, input_scale);
}

void MultiGpuBootstrapExecutor::seal_plaintext_setup() {
  impl_->seal_plaintext_setup();
}

BsgsProjectionExecutionResult MultiGpuBootstrapExecutor::project_bsgs(
    const std::vector<PhantomCiphertext> &inputs,
    const BsgsCacheList &ordered_caches,
    const ModelParams &model_params) {
  return impl_->project_bsgs(inputs, ordered_caches, model_params);
}

const std::vector<int> &
MultiGpuBootstrapExecutor::device_ids() const noexcept {
  return impl_->config_.device_ids;
}

CiphertextPageTransfer MultiGpuBootstrapExecutor::park_ciphertext_page(
    std::size_t page_id, std::vector<PhantomCiphertext> ciphertexts) {
  return impl_->park_ciphertext_page(page_id, std::move(ciphertexts));
}

CiphertextPageRestore MultiGpuBootstrapExecutor::restore_ciphertext_page(
    std::size_t page_id) {
  return impl_->restore_ciphertext_page(page_id);
}

} // namespace telex::layer
