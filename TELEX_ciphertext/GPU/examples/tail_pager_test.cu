#include "host_tail_pager.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <utility>

namespace {

std::vector<std::uint64_t> coefficients(const PhantomCiphertext &cipher) {
    std::vector<std::uint64_t> result(
        cipher.size() * cipher.coeff_modulus_size() * cipher.poly_modulus_degree());
    PHANTOM_CHECK_CUDA(cudaStreamSynchronize(cipher.data_ptr().get_stream()));
    PHANTOM_CHECK_CUDA(cudaMemcpy(result.data(), cipher.data(),
        result.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost));
    return result;
}

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

} // namespace

int main() {
    try {
        constexpr std::size_t degree = 4096, heads = 2, layers = 2, steps = 2;
        constexpr double scale = 70368744177664.0;
        const auto config = he::gpu::RuntimeConfig::from_environment();
        PHANTOM_CHECK_CUDA(cudaSetDevice(config.device_id));
        phantom::EncryptionParameters parameters(phantom::scheme_type::ckks);
        parameters.set_poly_modulus_degree(degree);
        parameters.set_coeff_modulus(
            phantom::arith::CoeffModulus::Create(degree, {46, 46, 46, 60}));
        parameters.set_secret_key_hamming_weight(192);
        parameters.set_sparse_slots(degree / 2);
        PhantomContext context(parameters);
        PhantomSecretKey secret(context);
        auto public_key = secret.gen_publickey(context);
        he::gpu::Runtime runtime(context, secret, public_key, nullptr, nullptr,
            he::gpu::RuntimeConfig{2, config.device_id}, he::gpu::LevelMap{2, 1});
        HostTailPager storage(runtime, layers);
        const auto &pager = storage.pager();
        using Raw = std::vector<std::uint64_t>;
        std::array<std::array<std::array<Raw, 2 * heads>, steps>, layers> expected;
        for (std::size_t step = 0; step < steps; ++step) {
            for (std::size_t layer = 0; layer < layers; ++layer) {
                telex::layer::TargetModelLayerInvocation invocation;
                invocation.layer = layer;
                invocation.step = step;
                invocation.position = 128 + step;
                auto tail = pager.load(invocation, step);
                telex::layer::PackedKvTailToken token;
                token.position = invocation.position;
                token.key.resize(heads);
                token.value.resize(heads);
                runtime.for_each(2 * heads, [&](std::size_t i, auto &worker) {
                    const double value = (1 + 8 * layer + 4 * step + i) * 0.01;
                    auto plain = runtime.encode_constant(worker, value, scale,
                        he::gpu::LogicalLevel{2 - step});
                    auto &cipher = i < heads ? token.key[i] : token.value[i - heads];
                    cipher = runtime.encrypt(worker, plain);
                    worker.synchronize();
                    expected[layer][step][i] = coefficients(cipher);
                });
                tail.push_back(std::move(token));
                pager.store(invocation, std::move(tail));
                auto restored = pager.load(invocation, step + 1);
                runtime.for_each(restored.size() * 2 * heads, [&](std::size_t i, auto &worker) {
                    const auto t = i / (2 * heads), index = i % (2 * heads);
                    const auto &entry = restored[t];
                    const auto &cipher = index < heads ? entry.key[index] : entry.value[index - heads];
                    check(entry.position == 128 + t, "tail position changed");
                    check(coefficients(cipher) == expected[layer][t][index], "ciphertext coefficients changed");
                    const auto native = runtime.level_map().to_native(he::gpu::LogicalLevel{2 - t});
                    check(cipher.chain_index() == native &&
                          cipher.parms_id() == context.get_context_data(native).parms().parms_id() &&
                          cipher.scale() == scale && cipher.is_ntt_form() &&
                          cipher.poly_modulus_degree() == degree && cipher.size() == 2,
                          "ciphertext metadata changed");
                    const auto decoded = runtime.decode(worker, runtime.decrypt(worker, cipher));
                    const double value = (1 + 8 * layer + 4 * t + index) * 0.01;
                    for (const auto actual : decoded)
                        check(std::isfinite(actual) && std::abs(actual - value) < 1e-6,
                              "host tail changed decoded value");
                });
            }
        }
        storage.validate_counts(steps);
        std::cout << "host_kv_tails passed: layers=2 steps=2 heads=2 workers=2 bit_exact=1\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
