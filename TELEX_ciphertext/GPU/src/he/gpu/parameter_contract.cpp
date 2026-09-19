#include "he/gpu/parameter_contract.hpp"

#include <algorithm>

#include <phantom.h>

namespace he::gpu {
namespace {

bool same_moduli(const std::vector<phantom::arith::Modulus> &lhs,
                 const std::vector<phantom::arith::Modulus> &rhs) noexcept {
  return lhs.size() == rhs.size() &&
         std::equal(lhs.begin(), lhs.end(), rhs.begin(),
                    [](const auto &left, const auto &right) {
                      return left.value() == right.value();
                    });
}

} // namespace

bool same_parameter_contract(
    const phantom::EncryptionParameters &lhs,
    const phantom::EncryptionParameters &rhs) noexcept {
  return lhs.scheme() == rhs.scheme() && lhs.mul_tech() == rhs.mul_tech() &&
         lhs.poly_modulus_degree() == rhs.poly_modulus_degree() &&
         lhs.special_modulus_size() == rhs.special_modulus_size() &&
         lhs.secret_key_hamming_weight() ==
             rhs.secret_key_hamming_weight() &&
         lhs.sparse_slots() == rhs.sparse_slots() &&
         same_moduli(lhs.key_modulus(), rhs.key_modulus()) &&
         same_moduli(lhs.coeff_modulus(), rhs.coeff_modulus()) &&
         lhs.plain_modulus().value() == rhs.plain_modulus().value() &&
         lhs.galois_elts() == rhs.galois_elts();
}

} // namespace he::gpu
