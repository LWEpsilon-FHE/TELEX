#include "he/gpu/secret_key_io.hpp"

#include <limits>
#include <stdexcept>
#include <string>

#include <cuda_runtime_api.h>
#include <phantom.h>

namespace he::gpu {
namespace {

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

class DeviceGuard final {
public:
  explicit DeviceGuard(int target) {
    check_cuda(cudaGetDevice(&previous_), "cudaGetDevice(secret key)");
    if (previous_ != target) {
      check_cuda(cudaSetDevice(target), "cudaSetDevice(secret key)");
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
    throw std::invalid_argument("secret-key CUDA allocation is null");
  }
  cudaPointerAttributes attributes{};
  check_cuda(cudaPointerGetAttributes(&attributes, pointer),
             "cudaPointerGetAttributes(secret key)");
  if (attributes.type != cudaMemoryTypeDevice) {
    throw std::invalid_argument(
        "secret-key object is not backed by device memory");
  }
  return attributes.device;
}

std::size_t checked_words(const PhantomContext &context) {
  if (context.poly_degree_ == 0 || context.coeff_mod_size_ == 0 ||
      context.poly_degree_ >
          (std::numeric_limits<std::size_t>::max)() /
              context.coeff_mod_size_) {
    throw std::invalid_argument("invalid Phantom context secret-key shape");
  }
  return context.poly_degree_ * context.coeff_mod_size_;
}

} // namespace

SecretKeyMaterial
export_secret_key_material(const PhantomContext &context,
                           const PhantomSecretKey &secret_key) {
  const auto words = checked_words(context);
  const auto *source = secret_key.secret_key_array();
  if (source == nullptr) {
    throw std::invalid_argument("cannot export an empty Phantom secret key");
  }

  const int context_device =
      pointer_device(context.gpu_rns_tables().modulus());
  const int key_device = pointer_device(source);
  if (context_device != key_device) {
    throw std::invalid_argument(
        "secret key does not belong to the supplied export context device");
  }
  const auto &context_parms_id =
      context.get_context_data(0).parms().parms_id();
  if (secret_key.parms_id() != context_parms_id) {
    throw std::invalid_argument(
        "secret key does not match the supplied export context parameters");
  }
  DeviceGuard guard(key_device);
  check_cuda(cudaDeviceSynchronize(),
             "cudaDeviceSynchronize(secret key export producer)");

  SecretKeyMaterial result;
  result.poly_modulus_degree = context.poly_degree_;
  result.coefficient_modulus_count = context.coeff_mod_size_;
  result.parameter_id = context_parms_id;
  result.rns_ntt.resize(words);
  check_cuda(cudaMemcpy(result.rns_ntt.data(), source,
                        words * sizeof(std::uint64_t),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy(secret key export)");
  return result;
}

void import_secret_key_material(const PhantomContext &context,
                                PhantomSecretKey &secret_key,
                                const SecretKeyMaterial &material) {
  const auto words = checked_words(context);
  if (material.poly_modulus_degree != context.poly_degree_ ||
      material.coefficient_modulus_count != context.coeff_mod_size_ ||
      material.parameter_id !=
          context.get_context_data(0).parms().parms_id() ||
      material.rns_ntt.size() != words) {
    throw std::invalid_argument(
        "secret-key material does not match the destination context");
  }
  auto *destination = secret_key.secret_key_array();
  if (destination == nullptr) {
    throw std::invalid_argument("cannot import into an empty Phantom secret key");
  }

  const int context_device =
      pointer_device(context.gpu_rns_tables().modulus());
  const int key_device = pointer_device(destination);
  if (context_device != key_device) {
    throw std::invalid_argument(
        "secret key does not belong to the supplied import context device");
  }
  if (secret_key.parms_id() !=
      context.get_context_data(0).parms().parms_id()) {
    throw std::invalid_argument(
        "secret key does not match the supplied import context parameters");
  }
  DeviceGuard guard(key_device);
  check_cuda(cudaDeviceSynchronize(),
             "cudaDeviceSynchronize(secret key import destination)");
  check_cuda(cudaMemcpy(destination, material.rns_ntt.data(),
                        words * sizeof(std::uint64_t),
                        cudaMemcpyHostToDevice),
             "cudaMemcpy(secret key import)");
  check_cuda(cudaDeviceSynchronize(),
             "cudaDeviceSynchronize(secret key import completion)");
}

} // namespace he::gpu
