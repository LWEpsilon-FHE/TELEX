#pragma once

namespace phantom {
class EncryptionParameters;
}

namespace he::gpu {

[[nodiscard]] bool same_parameter_contract(
    const phantom::EncryptionParameters &lhs,
    const phantom::EncryptionParameters &rhs) noexcept;

} // namespace he::gpu
