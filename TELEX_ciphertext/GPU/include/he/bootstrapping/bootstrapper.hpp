#pragma once

#include "he/bootstrapping/timing.hpp"
#include "he/gpu/runtime.hpp"

#include <cstddef>
#include <memory>
#include <thread>
#include <vector>

class PhantomCiphertext;
class PhantomContext;
class PhantomGaloisKey;
class PhantomPublicKey;
class PhantomRelinKey;
class PhantomSecretKey;

namespace he {

struct ClassicBootstrapProfile {
  long log_error = 10;
  long log_slots = 15;
  long log_ring_half = 15;
  std::size_t computation_levels = 20;
  std::size_t bootstrap_levels = 14;
  double final_scale = 70368744177664.0; // 2^46
  long boundary = 25;
  long sin_cos_degree = 59;
  long scale_factor = 2;
  long inverse_degree = 1;

  static constexpr std::size_t classic_depth = 14;

  [[nodiscard]] static ClassicBootstrapProfile target_1x6() noexcept;
  [[nodiscard]] static std::vector<int> target_decode_rotation_steps(
      std::size_t batch_size = 256);
  [[nodiscard]] gpu::LevelMap level_map() const noexcept;
  [[nodiscard]] gpu::NativeLevel input_native_level() const;
  [[nodiscard]] gpu::NativeLevel output_native_level() const;
  [[nodiscard]] std::size_t total_levels() const noexcept;
  void validate(const PhantomContext &context) const;
};



class Bootstrapper final {
public:
  Bootstrapper(PhantomContext &context, PhantomSecretKey &secret_key,
               PhantomPublicKey &public_key, PhantomRelinKey &relin_key,
               PhantomGaloisKey &galois_key,
               ClassicBootstrapProfile profile =
                   ClassicBootstrapProfile::target_1x6());
  ~Bootstrapper();

  Bootstrapper(const Bootstrapper &) = delete;
  Bootstrapper &operator=(const Bootstrapper &) = delete;
  Bootstrapper(Bootstrapper &&) = delete;
  Bootstrapper &operator=(Bootstrapper &&) = delete;

  [[nodiscard]] PhantomContext &context() const noexcept;
  [[nodiscard]] const ClassicBootstrapProfile &profile() const noexcept;
  [[nodiscard]] bool prepared() const noexcept;
  [[nodiscard]] bool covers_rotation_steps(
      const std::vector<int> &application_steps) const;
  [[nodiscard]] std::vector<int> required_rotation_steps(
      const std::vector<int> &application_steps = {});

  void prepare(const std::vector<int> &application_steps = {});
  [[nodiscard]] PhantomCiphertext bootstrap_3(
      const PhantomCiphertext &input,
      bootstrap_timing::BootstrapTiming *timing = nullptr);



private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace he
