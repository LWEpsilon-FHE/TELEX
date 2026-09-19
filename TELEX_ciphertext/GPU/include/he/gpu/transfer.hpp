#pragma once

#include <cstddef>
#include <vector>

class PhantomCiphertext;
class PhantomPlaintext;

namespace he::gpu {

class Runtime;
namespace parallel {
class Stream;
}

enum class TransferPath {
  same_device,
  peer_to_peer,
  pinned_host,
  pageable_host,
  mixed,
};

struct DeviceTransferTiming {
  int source_device{-1};
  int destination_device{-1};
  std::size_t bytes{};
  double producer_wait_seconds{};
  double destination_wait_seconds{};
  double copy_wall_seconds{};
  TransferPath path{TransferPath::same_device};

  DeviceTransferTiming &operator+=(const DeviceTransferTiming &other) noexcept;
};

[[nodiscard]] const char *to_string(TransferPath path) noexcept;

[[nodiscard]] PhantomCiphertext transfer_ciphertext(
    const PhantomCiphertext &source, const Runtime &source_runtime,
    const Runtime &destination, DeviceTransferTiming *timing = nullptr);

[[nodiscard]] std::vector<PhantomCiphertext> transfer_ciphertexts(
    const std::vector<PhantomCiphertext> &sources,
    const Runtime &source_runtime, const Runtime &destination,
    DeviceTransferTiming *timing = nullptr);

[[nodiscard]] PhantomPlaintext transfer_plaintext(
    const PhantomPlaintext &source, const Runtime &source_runtime,
    const Runtime &destination, DeviceTransferTiming *timing = nullptr);

[[nodiscard]] PhantomPlaintext transfer_plaintext_to_stream(
    const PhantomPlaintext &source, const Runtime &source_runtime,
    const Runtime &destination, parallel::Stream &destination_stream,
    DeviceTransferTiming *timing = nullptr);

[[nodiscard]] PhantomPlaintext transfer_ready_plaintext_to_stream(
    const PhantomPlaintext &source, const Runtime &source_runtime,
    const Runtime &destination, parallel::Stream &destination_stream,
    DeviceTransferTiming *timing = nullptr);

} // namespace he::gpu
