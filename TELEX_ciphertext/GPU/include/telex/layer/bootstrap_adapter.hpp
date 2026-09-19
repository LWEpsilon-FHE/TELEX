#pragma once

#include "he/bootstrapping/parallel_bootstrap.hpp"

#include <cstddef>
#include <memory>
#include <vector>

class PhantomCiphertext;

namespace telex::layer {

struct BootstrapBarrierConfig {
  he::gpu::LogicalLevel input_level{0};
  he::gpu::LogicalLevel output_level{20};
  double expected_output_scale = 70368744177664.0; // 2^46
  std::size_t expected_batch_size{};
  std::size_t requested_workers{1};

  [[nodiscard]] static BootstrapBarrierConfig b1() noexcept;
  [[nodiscard]] static BootstrapBarrierConfig b24() noexcept;
};

struct BootstrapBarrierResult {
  std::vector<PhantomCiphertext> ciphertexts;
  he::ParallelBootstrapResult parallel;
  std::vector<he::bootstrap_timing::BootstrapTiming> calls;
  double minimum_input_scale{};
  double maximum_input_scale{};
};

class BootstrapExecutor {
public:
  virtual ~BootstrapExecutor() = default;

  [[nodiscard]] virtual const he::ClassicBootstrapProfile &profile()
      const noexcept = 0;
  [[nodiscard]] virtual bool prepared() const noexcept = 0;
  [[nodiscard]] virtual bool covers_application_rotation_steps(
      const std::vector<int> &steps) const = 0;
  [[nodiscard]] virtual BootstrapBarrierResult refresh(
      const std::vector<PhantomCiphertext> &inputs,
      const BootstrapBarrierConfig &config) = 0;
};

class LocalBootstrapExecutor final : public BootstrapExecutor {
public:
  explicit LocalBootstrapExecutor(he::Bootstrapper &bootstrapper) noexcept;

  [[nodiscard]] const he::ClassicBootstrapProfile &profile()
      const noexcept override;
  [[nodiscard]] bool prepared() const noexcept override;
  [[nodiscard]] bool covers_application_rotation_steps(
      const std::vector<int> &steps) const override;
  [[nodiscard]] BootstrapBarrierResult refresh(
      const std::vector<PhantomCiphertext> &inputs,
      const BootstrapBarrierConfig &config) override;

private:
  he::Bootstrapper *bootstrapper_;
};

[[nodiscard]] BootstrapBarrierResult bootstrap_3_refresh(
    he::Bootstrapper &bootstrapper,
    const std::vector<PhantomCiphertext> &inputs,
    const BootstrapBarrierConfig &config);

[[nodiscard]] BootstrapBarrierResult bootstrap_3_refresh(
    BootstrapExecutor &executor,
    const std::vector<PhantomCiphertext> &inputs,
    const BootstrapBarrierConfig &config);

} // namespace telex::layer
