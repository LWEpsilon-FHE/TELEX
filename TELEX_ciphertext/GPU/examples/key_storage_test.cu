#include "he/gpu/runtime.hpp"
#include "he/bootstrapping/bootstrapper.hpp"

#include <phantom.h>
#include <util/modulus.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>

namespace {

using Values = std::vector<std::vector<double>>;

Values evaluate(const he::gpu::Runtime &runtime,
                const std::vector<PhantomCiphertext> &inputs) {
    Values values(inputs.size());
    runtime.for_each(inputs.size(), [&](std::size_t i, auto &worker) {
        auto rotated = runtime.rotate(worker, inputs[i], i % 2 == 0 ? 1 : -1);
        auto product = runtime.multiply(worker, rotated, rotated);
        runtime.relinearize_inplace(worker, product);
        runtime.rescale_to_next_inplace(worker, product);
        values[i] = runtime.decode(worker, runtime.decrypt(worker, product));
    });
    return values;
}

double compare(const Values &left, const Values &right) {
    double maximum = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        for (std::size_t j = 0; j < left[i].size(); ++j) {
            if (!std::isfinite(left[i][j]) || !std::isfinite(right[i][j])) {
                throw std::runtime_error("non-finite decoded output");
            }
            maximum = std::max(maximum, std::abs(left[i][j] - right[i][j]));
        }
    }
    return maximum;
}

int bootstrap_test() {
    using Clock = std::chrono::steady_clock;
    constexpr std::size_t degree = 65536;
    constexpr std::size_t slots = degree / 2;
    const auto config = he::gpu::RuntimeConfig::from_environment();
    PHANTOM_CHECK_CUDA(cudaSetDevice(config.device_id));
    setenv("TELEX_BOOTSTRAP_KEY_STORAGE", "host", 1);
    std::cout << "host bootstrap setup: N=65536 device=" << config.device_id
              << " auxiliary_devices=0" << std::endl;
    const auto setup_start = Clock::now();
    std::vector<int> bits{51};
    bits.insert(bits.end(), 20, 46);
    bits.insert(bits.end(), 14, 51);
    bits.push_back(58);
    phantom::EncryptionParameters parameters(phantom::scheme_type::ckks);
    parameters.set_poly_modulus_degree(degree);
    parameters.set_coeff_modulus(phantom::arith::CoeffModulus::Create(degree, bits));
    parameters.set_special_modulus_size(1);
    parameters.set_secret_key_hamming_weight(192);
    parameters.set_sparse_slots(slots);
    PhantomContext context(parameters);
    PhantomSecretKey secret(context);
    auto public_key = secret.gen_publickey(context);
    auto relin = secret.gen_relinkey(context);
    PhantomGaloisKey galois;
    he::Bootstrapper bootstrapper(context, secret, public_key, relin, galois);
    bootstrapper.prepare();
    const double setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
    const std::size_t host_bytes = relin.host_storage_bytes() + galois.host_storage_bytes();
    if (host_bytes == 0) {
        throw std::runtime_error("bootstrap evaluation keys are not host-backed");
    }
    std::cout << "host bootstrap ready: key_count=" << galois.key_count()
              << " host_key_bytes=" << host_bytes
              << " setup_seconds=" << setup_seconds << std::endl;
    he::gpu::Runtime runtime(context, secret, public_key, &relin, &galois,
        he::gpu::RuntimeConfig{1, config.device_id}, he::gpu::LevelMap{20, 15});
    std::vector<double> expected(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        expected[i] = 0.25 + 0.125 * std::sin(0.013 * static_cast<double>(i));
    }
    PhantomCiphertext input;
    runtime.for_each(1, [&](std::size_t, auto &worker) {
        auto encoded = runtime.encode(worker, expected, bootstrapper.profile().final_scale,
                                       he::gpu::LogicalLevel{0});
        input = runtime.encrypt(worker, encoded);
    });
    const auto operation_start = Clock::now();
    auto output = bootstrapper.bootstrap_3(input);
    const double operation_seconds =
        std::chrono::duration<double>(Clock::now() - operation_start).count();
    std::vector<double> decoded;
    runtime.for_each(1, [&](std::size_t, auto &worker) {
        decoded = runtime.decode(worker, runtime.decrypt(worker, output));
    });
    const double max_error = compare(Values{expected}, Values{decoded});
    double squared_error = 0.0;
    for (std::size_t i = 0; i < slots; ++i) {
        squared_error += std::pow(decoded[i] - expected[i], 2);
    }
    if (max_error > 0.03 || runtime.logical_level(output).remaining != 20) {
        throw std::runtime_error("host bootstrap output failed plaintext/level validation");
    }
    cudaMemPool_t pool;
    PHANTOM_CHECK_CUDA(cudaDeviceGetDefaultMemPool(&pool, config.device_id));
    std::uint64_t used_peak = 0, reserved_peak = 0;
    PHANTOM_CHECK_CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used_peak));
    PHANTOM_CHECK_CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &reserved_peak));
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::cout << std::setprecision(12)
              << "host_bootstrap passed: N=" << degree << " auxiliary_devices=0"
              << " host_key_bytes=" << host_bytes
              << " host_process_peak_bytes=" << usage.ru_maxrss * 1024ULL
              << " gpu_pool_used_peak_bytes=" << used_peak
              << " gpu_pool_reserved_peak_bytes=" << reserved_peak
              << " setup_seconds=" << setup_seconds
              << " transfer_inclusive_operation_seconds=" << operation_seconds
              << " max_error=" << max_error
              << " rmse=" << std::sqrt(squared_error / slots) << '\n';
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--bootstrap") {
            return bootstrap_test();
        }
        if (argc != 1) {
            throw std::invalid_argument("usage: key_storage_test [--bootstrap]");
        }
        constexpr std::size_t degree = 4096;
        constexpr std::size_t slots = degree / 2;
        constexpr double scale = 70368744177664.0;
        const auto config = he::gpu::RuntimeConfig::from_environment();
        PHANTOM_CHECK_CUDA(cudaSetDevice(config.device_id));
        setenv("TELEX_BOOTSTRAP_KEY_STORAGE", "device", 1);
        phantom::EncryptionParameters parameters(phantom::scheme_type::ckks);
        parameters.set_poly_modulus_degree(degree);
        parameters.set_coeff_modulus(
            phantom::arith::CoeffModulus::Create(degree, {46, 46, 46, 60}));
        parameters.set_secret_key_hamming_weight(192);
        parameters.set_sparse_slots(slots);
        PhantomContext context(parameters);
        PhantomSecretKey secret(context);
        auto public_key = secret.gen_publickey(context);
        auto relin = secret.gen_relinkey(context);
        auto galois = secret.create_galois_keys_from_steps(context, {-1, 1});
        he::gpu::Runtime runtime(context, secret, public_key, &relin, &galois,
            he::gpu::RuntimeConfig{2, config.device_id}, he::gpu::LevelMap(2, 1));
        Values plain(4, std::vector<double>(slots));
        Values expected = plain;
        for (std::size_t i = 0; i < plain.size(); ++i) {
            for (std::size_t j = 0; j < slots; ++j) {
                plain[i][j] = 0.02 * (static_cast<int>((j + i) % 31) - 15);
            }
            for (std::size_t j = 0; j < slots; ++j) {
                const auto source = (j + (i % 2 == 0 ? 1 : slots - 1)) % slots;
                expected[i][j] = plain[i][source] * plain[i][source];
            }
        }
        std::vector<PhantomCiphertext> inputs(plain.size());
        runtime.for_each(inputs.size(), [&](std::size_t i, auto &worker) {
            auto encoded = runtime.encode(worker, plain[i], scale,
                                           he::gpu::LogicalLevel{2});
            inputs[i] = runtime.encrypt(worker, encoded);
        });
        const auto device = evaluate(runtime, inputs);
        relin.offload_to_host();
        galois.offload_to_host();
        const std::size_t host_bytes =
            relin.host_storage_bytes() + galois.host_storage_bytes();
        if (host_bytes == 0 || !relin.host_backed() ||
            relin.public_keys_ptr() != nullptr ||
            galois.allocation_device() != config.device_id) {
            throw std::runtime_error("host key ownership/storage missing");
        }
        const auto host = evaluate(runtime, inputs);
        const double parity_error = compare(device, host);
        const double exact_error = compare(expected, host);
        if (parity_error > 1.0e-12 || exact_error > 2.0e-5) {
            throw std::runtime_error("host evaluation key numerical mismatch");
        }
        setenv("TELEX_BOOTSTRAP_KEY_STORAGE", "host", 1);
        auto generated_relin = secret.gen_relinkey(context);
        auto generated_galois = secret.create_galois_keys_from_steps(context, {-1, 1});
        if (!generated_relin.host_backed() ||
            generated_galois.host_storage_bytes() == 0) {
            throw std::runtime_error("setup did not offload generated keys");
        }
        relin = std::move(generated_relin);
        galois = std::move(generated_galois);
        const auto generated = evaluate(runtime, inputs);
        const double generated_error = compare(expected, generated);
        if (generated_error > 2.0e-5) {
            throw std::runtime_error("setup-time host key numerical mismatch");
        }
        std::cout << "host_evaluation_keys passed: N=" << degree
                  << " workers=2 host_bytes=" << host_bytes
                  << " device_host_max_diff=" << parity_error
                  << " max_exact_error=" << exact_error
                  << " generated_host_max_error=" << generated_error << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
