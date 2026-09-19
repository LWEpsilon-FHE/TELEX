#pragma once

#include "telex/layer/projection_executor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

class LocalBsgsProjectionExecutor final
    : public telex::layer::BsgsProjectionExecutor {
  using Clock = std::chrono::steady_clock;
  using Cache = telex::vector::BsgsDiagonalCache;
  using Key = std::tuple<std::size_t, double, std::size_t, std::vector<double>>;

  struct Plan final : telex::vector::BsgsPlaintextProvider {
    const LocalBsgsProjectionExecutor *owner{};
    std::vector<std::shared_ptr<const Cache::Storage>> caches;
    std::vector<std::size_t> ordinals;
    he::gpu::LogicalLevel level{};
    double scale{};
    std::size_t batch{};
    mutable std::vector<std::uint64_t> hits;

    bool matches(const telex::layer::BsgsCacheList &requested,
                 std::size_t requested_batch, he::gpu::LogicalLevel requested_level,
                 double requested_scale) const {
      if (requested.size() != caches.size() || batch != requested_batch ||
          level.remaining != requested_level.remaining ||
          std::abs(requested_scale / scale - 1.0) > 1e-6)
        return false;
      for (std::size_t i = 0; i < caches.size(); ++i)
        if (requested[i]->identity() != caches[i]) return false;
      return true;
    }

    void validate_projection(const telex::layer::BsgsCacheList &requested,
        std::size_t requested_batch, const he::gpu::Runtime &runtime,
        he::gpu::LogicalLevel requested_level, double requested_scale) const override {
      if (&runtime != &owner->runtime_ ||
          !matches(requested, requested_batch, requested_level, requested_scale))
        throw std::invalid_argument("Projection does not match prepared plaintexts");
    }

    const PhantomPlaintext &plaintext(std::size_t ordinal, std::size_t,
        const he::gpu::Runtime &, he::gpu::parallel::WorkerContext &worker,
        he::gpu::LogicalLevel, double) const override {
      const auto slot = owner->stream_slots_.at(worker.stream().cuda_stream());
      ++hits[slot];
      return owner->replicas_[slot].at(ordinals.at(ordinal));
    }
  };

public:
  explicit LocalBsgsProjectionExecutor(he::gpu::Runtime &runtime)
      : runtime_(runtime), replicas_(runtime.config().workers) {}

  telex::layer::BsgsPlaintextSetupTiming prepare_bsgs(
      const telex::layer::BsgsCacheList &caches, const telex::ModelParams &params,
      he::gpu::LogicalLevel level, double scale) override {
    if (sealed_) throw std::logic_error("Plaintext setup is already sealed");
    const auto start = Clock::now();
    telex::layer::BsgsPlaintextSetupTiming timing;
    timing.helper_device_id = runtime_.device_id();
    timing.worker_replicas = replicas_.size();
    for (const auto &plan : plans_) {
      if (plan->matches(caches, params.bsz, level, scale)) {
        timing.cache_reused = true;
        timing.logical_plaintext_count = plan->ordinals.size();
        timing.pool_unique_plaintext_count = keys_.size();
        return timing;
      }
    }
    auto plan = std::make_unique<Plan>();
    plan->owner = this;
    plan->level = level;
    plan->scale = scale;
    plan->batch = params.bsz;
    plan->hits.resize(replicas_.size());
    const auto previous_size = keys_.size();
    std::vector<const std::vector<double> *> added;
    for (const auto *cache : caches) {
      plan->caches.push_back(cache->identity());
      const auto block = cache->block_size();
      for (std::size_t offset = 0; offset < cache->values().size(); offset += block) {
        std::vector<double> diagonal(cache->values().begin() + offset,
                                     cache->values().begin() + offset + block);
        auto entry = keys_.emplace(Key{level.remaining, scale, params.bsz,
                                      std::move(diagonal)}, keys_.size());
        if (entry.second) added.push_back(&std::get<3>(entry.first->first));
        plan->ordinals.push_back(entry.first->second);
      }
    }
    std::vector<cudaStream_t> streams(replicas_.size());
    std::mutex mutex;
    std::condition_variable ready;
    std::size_t arrived = 0;
    const auto encoding_start = Clock::now();
    runtime_.for_each(replicas_.size(), [&](std::size_t task, auto &worker) {
      const auto stream = worker.stream().cuda_stream();
      streams[task] = stream;
      {
        std::unique_lock<std::mutex> lock(mutex);
        if (++arrived == replicas_.size()) ready.notify_all();
        else ready.wait(lock, [&] { return arrived == replicas_.size(); });
      }
      const auto slot = stream_slots_.empty() ? task : stream_slots_.at(stream);
      auto &replica = replicas_[slot];
      replica.reserve(previous_size + added.size());
      for (const auto *diagonal : added)
        replica.push_back(telex::vector::encode_bsgs_diagonal(
            *diagonal, params.bsz, runtime_, worker, level, scale));
      worker.synchronize();
    });
    if (stream_slots_.empty())
      for (std::size_t slot = 0; slot < streams.size(); ++slot)
        stream_slots_.emplace(streams[slot], slot);

    const auto &native = runtime_.context().get_context_data(
        runtime_.level_map().to_native(level)).parms();
    const std::uint64_t bytes = native.poly_modulus_degree() *
        native.coeff_modulus().size() * sizeof(std::uint64_t);
    const std::set<std::size_t> referenced(plan->ordinals.begin(), plan->ordinals.end());
    timing.logical_plaintext_count = plan->ordinals.size();
    timing.unique_plaintext_count = referenced.size();
    timing.new_plaintext_count = added.size();
    timing.pool_unique_plaintext_count = keys_.size();
    timing.logical_plaintext_bytes = bytes * plan->ordinals.size();
    timing.resident_plaintext_bytes = bytes * referenced.size() * replicas_.size();
    resident_bytes_ += bytes * added.size() * replicas_.size();
    timing.pool_resident_plaintext_bytes = resident_bytes_;
    timing.helper_encoding.calls = added.size() * replicas_.size();
    timing.helper_encoding.wall_seconds = seconds(encoding_start);
    timing.setup_wall_seconds = seconds(start);
    plans_.push_back(std::move(plan));
    return timing;
  }

  void seal_plaintext_setup() override { sealed_ = true; }

  telex::layer::BsgsProjectionExecutionResult project_bsgs(
      const std::vector<PhantomCiphertext> &inputs,
      const telex::layer::BsgsCacheList &caches,
      const telex::ModelParams &params) override {
    if (!sealed_) throw std::logic_error("Prepare plaintexts before inference");
    const auto start = Clock::now();
    const auto found = std::find_if(plans_.begin(), plans_.end(), [&](const auto &plan) {
      return plan->matches(caches, params.bsz, runtime_.logical_level(inputs.at(0)),
                           inputs.front().scale());
    });
    if (found == plans_.end()) throw std::logic_error("Missing prepared BSGS plan");
    auto &plan = **found;
    std::fill(plan.hits.begin(), plan.hits.end(), 0);
    telex::layer::BsgsProjectionExecutionResult result;
    const auto compute = Clock::now();
    result.ciphertexts = telex::vector::VecPlainMatrixMult_fused_diag_bsgs(
        inputs, caches, runtime_, params, &plan);
    result.timing.compute_only_wall_seconds = seconds(compute);
    result.timing.request_wall_seconds = seconds(start);
    result.timing.worker_threads = replicas_.size();
    result.timing.plaintext_cache_hits = std::accumulate(
        plan.hits.begin(), plan.hits.end(), std::uint64_t{0});
    if (result.timing.plaintext_cache_hits != plan.ordinals.size())
      throw std::logic_error("Prepared BSGS did not consume every diagonal");
    return result;
  }

private:
  static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }
  he::gpu::Runtime &runtime_;
  std::map<Key, std::size_t> keys_;
  std::map<cudaStream_t, std::size_t> stream_slots_;
  std::vector<std::vector<PhantomPlaintext>> replicas_;
  std::vector<std::unique_ptr<Plan>> plans_;
  std::uint64_t resident_bytes_{};
  bool sealed_{};
};
