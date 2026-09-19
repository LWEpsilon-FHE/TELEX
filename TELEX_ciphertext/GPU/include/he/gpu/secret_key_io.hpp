#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

class PhantomContext;
class PhantomSecretKey;

namespace he::gpu {

struct SecretKeyMaterial {
  std::size_t poly_modulus_degree{};
  std::size_t coefficient_modulus_count{};
  std::array<std::uint64_t, 4> parameter_id{};
  std::vector<std::uint64_t> rns_ntt;
};

[[nodiscard]] SecretKeyMaterial
export_secret_key_material(const PhantomContext &context,
                           const PhantomSecretKey &secret_key);

void import_secret_key_material(const PhantomContext &context,
                                PhantomSecretKey &secret_key,
                                const SecretKeyMaterial &material);

} // namespace he::gpu
