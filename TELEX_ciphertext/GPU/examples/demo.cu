#include <phantom.h>
#include <util/modulus.h>
#include "he/gpu/runtime.hpp"
#include "telex/matrix/VecMatrixMult.hpp"
#include "telex/matrix/batch_vector_encode_encrypt.hpp"
#include "telex/types.hpp"
#include "local_projection.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
constexpr std::size_t degree = 4096, block = 128, batch = 16;
constexpr double scale = 1073741824.0;

telex::Matrix inputs(std::size_t features) {
  telex::Matrix result(batch, std::vector<double>(features));
  for (std::size_t b = 0; b < batch; ++b)
    for (std::size_t i = 0; i < features; ++i)
      result[b][i] = 0.004 * (static_cast<int>((i * 5 + b * 3) % 23) - 11);
  return result;
}

telex::Matrix weights(std::size_t outputs, std::size_t features, int seed) {
  telex::Matrix result(outputs, std::vector<double>(features));
  for (std::size_t o = 0; o < outputs; ++o)
    for (std::size_t i = 0; i < features; ++i)
      result[o][i] = 0.003 * (static_cast<int>((o * 7 + i * 11 + seed) % 13) - 6);
  return result;
}

double check(const std::vector<PhantomCiphertext> &encrypted,
             const telex::Matrix &input, const telex::Matrix &weight,
             const he::gpu::Runtime &runtime) {
  std::vector<double> errors(encrypted.size());
  runtime.for_each(encrypted.size(), [&](std::size_t c, auto &worker) {
    auto plain = runtime.decrypt(worker, encrypted[c]);
    auto decoded = runtime.decode(worker, plain);
    for (std::size_t i = 0; i < block; ++i)
      for (std::size_t b = 0; b < batch; ++b) {
        double expected = std::inner_product(input[b].begin(), input[b].end(),
                                             weight[c * block + i].begin(), 0.0);
        double actual = decoded[i * batch + b];
        if (!std::isfinite(actual)) throw std::runtime_error("nonfinite projection");
        errors[c] = std::max(errors[c], std::abs(actual - expected));
      }
  });
  double error = *std::max_element(errors.begin(), errors.end());
  if (error > 0.002) throw std::runtime_error("projection error exceeds tolerance");
  return error;
}
}

int main() {
  try {
    auto config = he::gpu::RuntimeConfig::from_environment();
    if (cudaSetDevice(config.device_id) != cudaSuccess)
      throw std::runtime_error("cannot select CUDA device");
    phantom::EncryptionParameters parameters(phantom::scheme_type::ckks);
    parameters.set_poly_modulus_degree(degree);
    parameters.set_coeff_modulus(phantom::arith::CoeffModulus::Create(degree, {40, 30, 30, 40}));
    parameters.set_special_modulus_size(1);
    parameters.set_sparse_slots(degree / 2);
    PhantomContext context(parameters);
    PhantomSecretKey secret(context);
    auto public_key = secret.gen_publickey(context);
    std::vector<int> rotations;
    for (int i = 1; i < 16; ++i) rotations.push_back(i * batch);
    for (int i = 1; i < 16; ++i) rotations.push_back(i * 8 * batch);
    std::sort(rotations.begin(), rotations.end());
    rotations.erase(std::unique(rotations.begin(), rotations.end()), rotations.end());
    auto galois = secret.create_galois_keys_from_steps(context, rotations);
    he::gpu::Runtime runtime(context, secret, public_key, nullptr, &galois,
                             config, he::gpu::LevelMap(2, 1));
    telex::ModelParams params("LLaMA-3.2-3B");
    params.bsz = batch;
    params.hidden_size = block;
    params.num_heads = params.num_kv_heads = 1;
    params.head_size = block;

    auto input = inputs(block);
    auto gate = weights(block, block, 1), up = weights(block, block, 2);
    auto layout = telex::vector::select_bsgs_layout(1, 2, block);
    auto gate_cache = telex::vector::make_bsgs_diagonal_cache(gate, block, layout);
    auto up_cache = telex::vector::make_bsgs_diagonal_cache(up, block, layout);
    auto encrypted = telex::batch_vector_encode_encrypt_sequence(input, runtime, scale, {2});
    auto pair = telex::vector::VecPlainMatrixMult_pair_diag_bsgs(
        encrypted, gate_cache, up_cache, runtime, params);
    double gate_error = check(pair.first, input, gate, runtime);
    double up_error = check(pair.second, input, up, runtime);

    auto wide_input = inputs(2 * block);
    auto down = weights(block, 2 * block, 3);
    auto down_cache = telex::vector::make_bsgs_diagonal_cache(down, block);
    auto wide_encrypted = telex::batch_vector_encode_encrypt_sequence(wide_input, runtime, scale, {2});
    auto result = telex::vector::VecPlainMatrixMult_diag_bsgs(wide_encrypted, down_cache, runtime, params);
    double down_error = check(result, wide_input, down, runtime);

    LocalBsgsProjectionExecutor prepared(runtime);
    prepared.prepare_bsgs({&gate_cache, &up_cache}, params, {2}, scale);
    prepared.prepare_bsgs({&down_cache}, params, {2}, scale);
    prepared.seal_plaintext_setup();
    runtime.reset_encoding_timing();
    auto prepared_pair = prepared.project_bsgs(encrypted, {&gate_cache, &up_cache}, params);
    auto prepared_down = prepared.project_bsgs(wide_encrypted, {&down_cache}, params);
    if (runtime.encoding_timing().calls != 0)
      throw std::runtime_error("prepared projection performed online encoding");
    std::vector<PhantomCiphertext> prepared_gate, prepared_up;
    prepared_gate.push_back(std::move(prepared_pair.ciphertexts[0]));
    prepared_up.push_back(std::move(prepared_pair.ciphertexts[1]));
    gate_error = std::max(gate_error, check(prepared_gate, input, gate, runtime));
    up_error = std::max(up_error, check(prepared_up, input, up, runtime));
    down_error = std::max(down_error, check(prepared_down.ciphertexts, wide_input, down, runtime));
    std::cout << "PASS threads=" << config.workers
              << " fused_bsgs=" << layout.baby_step_count << 'x' << layout.giant_step_count
              << " down_bsgs=" << down_cache.baby_step_count() << 'x' << down_cache.giant_step_count()
              << " max_abs_error=" << std::max({gate_error, up_error, down_error}) << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
