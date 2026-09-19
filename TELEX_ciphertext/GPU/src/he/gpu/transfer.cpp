#include "he/gpu/transfer.hpp"

#include "he/gpu/parameter_contract.hpp"
#include "he/gpu/parallel/stream.hpp"
#include "he/gpu/runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime_api.h>
#include <phantom.h>

namespace he::gpu {
namespace {

using Clock = std::chrono::steady_clock;

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

class DeviceGuard final {
public:
  explicit DeviceGuard(int target) {
    check_cuda(cudaGetDevice(&previous_), "cudaGetDevice(transfer)");
    if (previous_ != target) {
      check_cuda(cudaSetDevice(target), "cudaSetDevice(transfer)");
      changed_ = true;
    }
  }

  ~DeviceGuard() {
    if (changed_) {
      (void)cudaSetDevice(previous_);
    }
  }

private:
  int previous_{};
  bool changed_{};
};

int pointer_device(const void *pointer) {
  if (pointer == nullptr) {
    throw std::invalid_argument("cannot transfer an empty ciphertext");
  }
  cudaPointerAttributes attributes{};
  check_cuda(cudaPointerGetAttributes(&attributes, pointer),
             "cudaPointerGetAttributes(ciphertext transfer)");
  if (attributes.type != cudaMemoryTypeDevice) {
    throw std::invalid_argument(
        "ciphertext transfer source is not CUDA device memory");
  }
  return attributes.device;
}

std::size_t ciphertext_bytes(const PhantomCiphertext &source) {
  const auto size = source.size();
  const auto moduli = source.coeff_modulus_size();
  const auto degree = source.poly_modulus_degree();
  if (size == 0 || moduli == 0 || degree == 0 ||
      size > (std::numeric_limits<std::size_t>::max)() / moduli ||
      size * moduli >
          (std::numeric_limits<std::size_t>::max)() / degree ||
      size * moduli * degree >
          (std::numeric_limits<std::size_t>::max)() /
              sizeof(std::uint64_t)) {
    throw std::invalid_argument("ciphertext transfer size is invalid");
  }
  return size * moduli * degree * sizeof(std::uint64_t);
}

std::size_t plaintext_bytes(const PhantomPlaintext &source) {
  const auto words = source.coeff_count();
  if (words == 0 ||
      words > (std::numeric_limits<std::size_t>::max)() /
                  sizeof(std::uint64_t)) {
    throw std::invalid_argument("plaintext transfer size is invalid");
  }
  return words * sizeof(std::uint64_t);
}

void validate_runtime_shape(const PhantomCiphertext &source,
                            const Runtime &runtime,
                            const char *runtime_role) {
  const auto level = source.params_id();
  const auto &context = runtime.context();
  if (level == 0 || level >= context.context_data_.size()) {
    throw std::invalid_argument(std::string("ciphertext transfer level does not exist in the ") +
                                runtime_role + " context");
  }
  const auto &parameters = context.get_context_data(level).parms();
  if (source.parms_id() != parameters.parms_id() ||
      source.poly_modulus_degree() != parameters.poly_modulus_degree() ||
      source.coeff_modulus_size() != parameters.coeff_modulus().size()) {
    throw std::invalid_argument(std::string("ciphertext transfer shape does not match the ") +
                                runtime_role + " context");
  }
}

void validate_runtime_contract(const PhantomCiphertext &source,
                               const Runtime &source_runtime,
                               const Runtime &destination,
                               int source_device) {
  if (source_device != source_runtime.device_id()) {
    throw std::invalid_argument(
        "ciphertext allocation does not belong to the declared source Runtime");
  }
  validate_runtime_shape(source, source_runtime, "source");
  validate_runtime_shape(source, destination, "destination");
  if (!same_parameter_contract(
          source_runtime.context().get_context_data(0).parms(),
          destination.context().get_context_data(0).parms())) {
    throw std::invalid_argument(
        "ciphertext transfer requires identical source and destination HE parameters");
  }
}

void validate_plaintext_runtime_shape(const PhantomPlaintext &source,
                                      const Runtime &runtime,
                                      const char *runtime_role) {
  const auto level = Runtime::native_level(source);
  const auto &context = runtime.context();
  if (level == 0 || level >= context.context_data_.size()) {
    throw std::invalid_argument(
        std::string("plaintext transfer level does not exist in the ") +
        runtime_role + " context");
  }
  const auto &parameters = context.get_context_data(level).parms();
  if (source.chain_index() != level ||
      source.parms_id() != parameters.parms_id() ||
      source.poly_modulus_degree() != parameters.poly_modulus_degree() ||
      source.coeff_modulus_size() != parameters.coeff_modulus().size()) {
    throw std::invalid_argument(
        std::string("plaintext transfer shape does not match the ") +
        runtime_role + " context");
  }
  if (!std::isfinite(source.scale()) || source.scale() <= 0.0 ||
      std::log2(source.scale()) >=
          static_cast<double>(
              context.get_context_data(level).total_coeff_modulus_bit_count())) {
    throw std::invalid_argument(
        std::string("plaintext transfer scale is invalid for the ") +
        runtime_role + " context");
  }
}

int plaintext_allocation_device(const PhantomPlaintext &source) {
  if (source.data() == nullptr) {
    throw std::invalid_argument("cannot transfer an empty plaintext");
  }
  auto &allocation = const_cast<PhantomPlaintext &>(source).data_ptr();
  const int recorded_device = allocation.get_device();
  cudaPointerAttributes attributes{};
  check_cuda(cudaPointerGetAttributes(&attributes, source.data()),
             "cudaPointerGetAttributes(plaintext transfer)");
  if (attributes.type != cudaMemoryTypeDevice) {
    throw std::invalid_argument(
        "plaintext transfer source is not CUDA device memory");
  }
  if (recorded_device < 0 || recorded_device != attributes.device) {
    throw std::invalid_argument(
        "plaintext transfer allocation metadata does not match its CUDA pointer");
  }
  if (allocation.get_n() < source.coeff_count()) {
    throw std::invalid_argument(
        "plaintext transfer allocation is smaller than its active metadata");
  }
  return recorded_device;
}

void validate_plaintext_runtime_contract(const PhantomPlaintext &source,
                                         const Runtime &source_runtime,
                                         const Runtime &destination,
                                         int source_device) {
  if (source_device != source_runtime.device_id()) {
    throw std::invalid_argument(
        "plaintext allocation does not belong to the declared source Runtime");
  }
  validate_plaintext_runtime_shape(source, source_runtime, "source");
  validate_plaintext_runtime_shape(source, destination, "destination");
  if (!same_parameter_contract(
          source_runtime.context().get_context_data(0).parms(),
          destination.context().get_context_data(0).parms())) {
    throw std::invalid_argument(
        "plaintext transfer requires identical source and destination HE parameters");
  }
}

void copy_metadata(const PhantomCiphertext &source,
                   PhantomCiphertext &destination) {
  destination.set_chain_index(source.params_id());
  destination.set_parms_id(source.parms_id());
  destination.set_poly_modulus_degree(source.poly_modulus_degree());
  destination.set_coeff_modulus_size(source.coeff_modulus_size());
  destination.set_scale(source.scale());
  destination.set_correction_factor(source.correction_factor());
  destination.SetNoiseScaleDeg(source.GetNoiseScaleDeg());
  destination.set_ntt_form(source.is_ntt_form());
  destination.set_asymmetric(source.is_asymmetric());
}

void copy_metadata(const PhantomPlaintext &source,
                   PhantomPlaintext &destination) {
  destination.set_chain_index(Runtime::native_level(source));
  destination.set_parms_id(source.parms_id());
  destination.set_poly_modulus_degree(source.poly_modulus_degree());
  destination.set_coeff_modulus_size(source.coeff_modulus_size());
  destination.set_scale(source.scale());
}

bool enable_peer_access(int destination_device, int source_device) {
  const auto key = (static_cast<std::uint64_t>(
                        static_cast<std::uint32_t>(destination_device))
                    << 32U) |
                   static_cast<std::uint32_t>(source_device);
  static std::mutex cache_mutex;
  static std::unordered_map<std::uint64_t, bool> cache;
  std::lock_guard<std::mutex> cache_lock(cache_mutex);
  const auto cached = cache.find(key);
  if (cached != cache.end()) {
    return cached->second;
  }

  int available = 0;
  check_cuda(cudaDeviceCanAccessPeer(&available, destination_device,
                                    source_device),
             "cudaDeviceCanAccessPeer");
  if (available == 0) {
    cache.emplace(key, false);
    return false;
  }
  DeviceGuard guard(destination_device);
  const auto status = cudaDeviceEnablePeerAccess(source_device, 0);
  if (status == cudaErrorPeerAccessAlreadyEnabled) {
    (void)cudaGetLastError();
    cache.emplace(key, true);
    return true;
  }
  check_cuda(status, "cudaDeviceEnablePeerAccess");
  cache.emplace(key, true);
  return true;
}

struct HostBuffer {
  explicit HostBuffer(std::size_t bytes) {
    void *candidate = nullptr;
    if (cudaHostAlloc(&candidate, bytes, cudaHostAllocPortable) == cudaSuccess) {
      pinned = candidate;
    } else {
      (void)cudaGetLastError();
      pageable.resize(bytes);
    }
  }

  ~HostBuffer() {
    if (pinned != nullptr) {
      (void)cudaFreeHost(pinned);
    }
  }

  HostBuffer(const HostBuffer &) = delete;
  HostBuffer &operator=(const HostBuffer &) = delete;

  [[nodiscard]] void *data() noexcept {
    return pinned != nullptr ? pinned : pageable.data();
  }
  [[nodiscard]] bool is_pinned() const noexcept { return pinned != nullptr; }

  void *pinned{};
  std::vector<std::uint8_t> pageable;
};

} // namespace

DeviceTransferTiming &
DeviceTransferTiming::operator+=(const DeviceTransferTiming &other) noexcept {
  const bool empty = bytes == 0;
  if (source_device == -1) {
    source_device = other.source_device;
  } else if (source_device != other.source_device) {
    source_device = -2;
  }
  if (destination_device == -1) {
    destination_device = other.destination_device;
  } else if (destination_device != other.destination_device) {
    destination_device = -2;
  }
  bytes += other.bytes;
  producer_wait_seconds += other.producer_wait_seconds;
  destination_wait_seconds += other.destination_wait_seconds;
  copy_wall_seconds += other.copy_wall_seconds;
  if (empty) {
    path = other.path;
  } else if (path != other.path) {
    path = TransferPath::mixed;
  }
  return *this;
}

const char *to_string(TransferPath path) noexcept {
  switch (path) {
  case TransferPath::same_device:
    return "same_device";
  case TransferPath::peer_to_peer:
    return "peer_to_peer";
  case TransferPath::pinned_host:
    return "pinned_host";
  case TransferPath::pageable_host:
    return "pageable_host";
  case TransferPath::mixed:
    return "mixed";
  }
  return "unknown";
}

PhantomCiphertext transfer_ciphertext(const PhantomCiphertext &source,
                                      const Runtime &source_runtime,
                                      const Runtime &destination,
                                      DeviceTransferTiming *timing) {
  DeviceTransferTiming local;
  local.source_device = pointer_device(source.data());
  local.destination_device = destination.device_id();
  validate_runtime_contract(source, source_runtime, destination,
                            local.source_device);
  local.bytes = ciphertext_bytes(source);

  const auto source_stream =
      const_cast<PhantomCiphertext &>(source).data_ptr().get_stream();
  const auto wait_start = Clock::now();
  {
    DeviceGuard guard(local.source_device);
    check_cuda(cudaStreamSynchronize(source_stream),
               "cudaStreamSynchronize(ciphertext producer)");
  }
  local.producer_wait_seconds =
      std::chrono::duration<double>(Clock::now() - wait_start).count();

  const auto copy_start = Clock::now();
  const bool same_device = local.source_device == local.destination_device;
  const bool peer = !same_device &&
                    enable_peer_access(local.destination_device,
                                       local.source_device);
  std::unique_ptr<HostBuffer> host;
  if (!same_device && !peer) {
    host = std::make_unique<HostBuffer>(local.bytes);
    DeviceGuard guard(local.source_device);
    check_cuda(cudaMemcpy(host->data(), source.data(), local.bytes,
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy(ciphertext D2H fallback)");
  }

  PhantomCiphertext result;
  destination.for_each(
      1, [&](std::size_t, parallel::WorkerContext &worker) {
        auto &stream = worker.stream();
        result.reinit_like(source.size(), source.coeff_modulus_size(),
                           source.poly_modulus_degree(),
                           stream.cuda_stream());
        copy_metadata(source, result);
        if (same_device) {
          check_cuda(cudaMemcpyAsync(result.data(), source.data(), local.bytes,
                                     cudaMemcpyDeviceToDevice,
                                     stream.cuda_stream()),
                     "cudaMemcpyAsync(ciphertext same-device)");
          local.path = TransferPath::same_device;
        } else if (peer) {
          check_cuda(cudaMemcpyPeerAsync(
                         result.data(), local.destination_device,
                         source.data(), local.source_device, local.bytes,
                         stream.cuda_stream()),
                     "cudaMemcpyPeerAsync(ciphertext)");
          local.path = TransferPath::peer_to_peer;
        } else {
          check_cuda(cudaMemcpyAsync(result.data(), host->data(), local.bytes,
                                     cudaMemcpyHostToDevice,
                                     stream.cuda_stream()),
                     "cudaMemcpyAsync(ciphertext H2D fallback)");
          local.path = host->is_pinned() ? TransferPath::pinned_host
                                         : TransferPath::pageable_host;
        }
      });
  local.copy_wall_seconds =
      std::chrono::duration<double>(Clock::now() - copy_start).count();

  if (timing != nullptr) {
    *timing = local;
  }
  return result;
}

std::vector<PhantomCiphertext> transfer_ciphertexts(
    const std::vector<PhantomCiphertext> &sources,
    const Runtime &source_runtime, const Runtime &destination,
    DeviceTransferTiming *timing) {
  std::vector<PhantomCiphertext> result;
  result.reserve(sources.size());
  DeviceTransferTiming aggregate;
  for (const auto &source : sources) {
    DeviceTransferTiming item;
    result.push_back(transfer_ciphertext(source, source_runtime, destination,
                                         &item));
    aggregate += item;
  }
  if (timing != nullptr) {
    *timing = aggregate;
  }
  return result;
}

namespace {

PhantomPlaintext transfer_plaintext_to_stream_impl(
    const PhantomPlaintext &source, const Runtime &source_runtime,
    const Runtime &destination, parallel::Stream &destination_stream,
    bool source_is_ready, DeviceTransferTiming *timing) {
  DeviceTransferTiming local;
  local.source_device = plaintext_allocation_device(source);
  local.destination_device = destination.device_id();
  if (destination_stream.device_id() != local.destination_device) {
    throw std::invalid_argument(
        "plaintext destination stream belongs to a different CUDA device");
  }
  validate_plaintext_runtime_contract(source, source_runtime, destination,
                                      local.source_device);
  local.bytes = plaintext_bytes(source);

  if (!source_is_ready) {
    const auto source_stream =
        const_cast<PhantomPlaintext &>(source).data_ptr().get_stream();
    const auto wait_start = Clock::now();
    {
      DeviceGuard guard(local.source_device);
      check_cuda(cudaStreamSynchronize(source_stream),
                 "cudaStreamSynchronize(plaintext producer)");
    }
    local.producer_wait_seconds =
        std::chrono::duration<double>(Clock::now() - wait_start).count();
  }

  const auto destination_wait_start = Clock::now();
  destination_stream.synchronize();
  local.destination_wait_seconds = std::chrono::duration<double>(
      Clock::now() - destination_wait_start).count();

  const auto copy_start = Clock::now();
  const bool same_device = local.source_device == local.destination_device;
  const bool peer = !same_device &&
                    enable_peer_access(local.destination_device,
                                       local.source_device);
  std::unique_ptr<HostBuffer> host;
  if (!same_device && !peer) {
    host = std::make_unique<HostBuffer>(local.bytes);
    DeviceGuard guard(local.source_device);
    check_cuda(cudaMemcpy(host->data(), source.data(), local.bytes,
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy(plaintext D2H fallback)");
  }

  PhantomPlaintext result;
  {
    DeviceGuard guard(local.destination_device);
    const auto stream = destination_stream.cuda_stream();
    result.reinit_like(source.coeff_modulus_size(),
                       source.poly_modulus_degree(), stream);
    copy_metadata(source, result);
    if (same_device) {
      check_cuda(cudaMemcpyAsync(result.data(), source.data(), local.bytes,
                                 cudaMemcpyDeviceToDevice, stream),
                 "cudaMemcpyAsync(plaintext same-device)");
      local.path = TransferPath::same_device;
    } else if (peer) {
      check_cuda(cudaMemcpyPeerAsync(
                     result.data(), local.destination_device, source.data(),
                     local.source_device, local.bytes, stream),
                 "cudaMemcpyPeerAsync(plaintext)");
      local.path = TransferPath::peer_to_peer;
    } else {
      check_cuda(cudaMemcpyAsync(result.data(), host->data(), local.bytes,
                                 cudaMemcpyHostToDevice, stream),
                 "cudaMemcpyAsync(plaintext H2D fallback)");
      local.path = host->is_pinned() ? TransferPath::pinned_host
                                     : TransferPath::pageable_host;
    }
    check_cuda(cudaStreamSynchronize(stream),
               "cudaStreamSynchronize(plaintext copy)");
  }
  local.copy_wall_seconds =
      std::chrono::duration<double>(Clock::now() - copy_start).count();

  if (timing != nullptr) {
    *timing = local;
  }
  return result;
}

} // namespace

PhantomPlaintext transfer_plaintext_to_stream(
    const PhantomPlaintext &source, const Runtime &source_runtime,
    const Runtime &destination, parallel::Stream &destination_stream,
    DeviceTransferTiming *timing) {
  return transfer_plaintext_to_stream_impl(
      source, source_runtime, destination, destination_stream, false,
      timing);
}

PhantomPlaintext transfer_ready_plaintext_to_stream(
    const PhantomPlaintext &source, const Runtime &source_runtime,
    const Runtime &destination, parallel::Stream &destination_stream,
    DeviceTransferTiming *timing) {
  return transfer_plaintext_to_stream_impl(
      source, source_runtime, destination, destination_stream, true,
      timing);
}

PhantomPlaintext transfer_plaintext(const PhantomPlaintext &source,
                                    const Runtime &source_runtime,
                                    const Runtime &destination,
                                    DeviceTransferTiming *timing) {
  PhantomPlaintext result;
  DeviceTransferTiming local;
  destination.for_each(
      1, [&](std::size_t, parallel::WorkerContext &worker) {
        result = transfer_plaintext_to_stream(source, source_runtime,
                                              destination, worker.stream(),
                                              &local);
      });
  if (timing != nullptr) {
    *timing = local;
  }
  return result;
}

} // namespace he::gpu
