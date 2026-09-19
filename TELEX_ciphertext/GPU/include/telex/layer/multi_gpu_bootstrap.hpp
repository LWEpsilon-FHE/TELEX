#pragma once

#include "he/gpu/secret_key_io.hpp"
#include "he/gpu/transfer.hpp"
#include "telex/layer/bootstrap_adapter.hpp"
#include "telex/layer/projection_executor.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace phantom {
class EncryptionParameters;
}

namespace he::gpu {
class Runtime;
}

namespace telex::layer {

struct CiphertextPageTransfer {
  std::size_t page_id{};
  int helper_device_id{-1};
  std::size_t ciphertext_count{};
  he::gpu::DeviceTransferTiming transfer;
};

struct CiphertextPageRestore {
  CiphertextPageTransfer page;
  std::vector<PhantomCiphertext> ciphertexts;
};

struct MultiGpuBootstrapConfig {
  std::vector<int> device_ids;
  std::vector<int> application_rotation_steps;
  bool enable_plaintext_preparation{false};
};

class MultiGpuBootstrapExecutor final : public BootstrapExecutor,
                                        public BsgsProjectionExecutor {
public:
  MultiGpuBootstrapExecutor(
      he::gpu::Runtime &application_runtime,
      const phantom::EncryptionParameters &parameters,
      he::gpu::SecretKeyMaterial secret_key,
      MultiGpuBootstrapConfig config,
      he::ClassicBootstrapProfile profile =
          he::ClassicBootstrapProfile::target_1x6());
  ~MultiGpuBootstrapExecutor() override;

  MultiGpuBootstrapExecutor(const MultiGpuBootstrapExecutor &) = delete;
  MultiGpuBootstrapExecutor &operator=(const MultiGpuBootstrapExecutor &) =
      delete;
  MultiGpuBootstrapExecutor(MultiGpuBootstrapExecutor &&) = delete;
  MultiGpuBootstrapExecutor &operator=(MultiGpuBootstrapExecutor &&) = delete;

  [[nodiscard]] const he::ClassicBootstrapProfile &profile()
      const noexcept override;
  [[nodiscard]] bool prepared() const noexcept override;
  [[nodiscard]] bool covers_application_rotation_steps(
      const std::vector<int> &steps) const override;
  [[nodiscard]] BootstrapBarrierResult refresh(
      const std::vector<PhantomCiphertext> &inputs,
      const BootstrapBarrierConfig &config) override;
  [[nodiscard]] BsgsPlaintextSetupTiming prepare_bsgs(
      const BsgsCacheList &ordered_caches,
      const ModelParams &model_params,
      he::gpu::LogicalLevel input_level,
      double input_scale) override;
  void seal_plaintext_setup() override;
  [[nodiscard]] BsgsProjectionExecutionResult project_bsgs(
      const std::vector<PhantomCiphertext> &inputs,
      const BsgsCacheList &ordered_caches,
      const ModelParams &model_params) override;

  [[nodiscard]] const std::vector<int> &device_ids() const noexcept;

  [[nodiscard]] CiphertextPageTransfer park_ciphertext_page(
      std::size_t page_id, std::vector<PhantomCiphertext> ciphertexts);
  [[nodiscard]] CiphertextPageRestore restore_ciphertext_page(
      std::size_t page_id);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace telex::layer
