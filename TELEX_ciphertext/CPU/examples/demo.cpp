#include "telex/telex.hpp"
#include "he/nonlinear/layer_norm.hpp"
#include "plaintext_reference.hpp"
#include "seal/util/ntt.h"
#include "seal/valcheck.h"
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr double scale = 70368744177664.0;
using Cipher = seal::Ciphertext;

seal::EncryptionParameters parameters(std::size_t n, bool boot) {
  seal::EncryptionParameters result(seal::scheme_type::ckks);
  result.set_poly_modulus_degree(n);
  std::vector<int> bits{51};
  bits.insert(bits.end(), 20, 46);
  if (boot) bits.insert(bits.end(), 14, 51);
  bits.push_back(58);
  result.set_coeff_modulus(seal::CoeffModulus::Create(n, bits));
  result.set_secret_key_hamming_weight(192);
  return result;
}

struct Fixture {
  seal::SEALContext context;
  seal::KeyGenerator keys;
  seal::PublicKey public_key;
  seal::RelinKeys relin;
  seal::GaloisKeys rotations;
  seal::CKKSEncoder encoder;
  std::unique_ptr<seal::Encryptor> encryptor;
  seal::Decryptor decryptor;
  seal::Evaluator evaluator;

  Fixture(std::size_t n, bool boot) : context(parameters(n, boot), true,
      seal::sec_level_type::none), keys(context), encoder(context),
      decryptor(context, keys.secret_key()), evaluator(context, encoder) {
    keys.create_public_key(public_key);
    keys.create_relin_keys(relin);
    encryptor = std::make_unique<seal::Encryptor>(context, public_key);
  }

  Cipher encrypt(const std::vector<double> &values) {
    seal::Plaintext plain;
    encoder.encode(values, scale, plain);
    Cipher result;
    encryptor->encrypt(plain, result);
    return result;
  }

  std::vector<double> decode(const Cipher &cipher) {
    seal::Plaintext plain;
    decryptor.decrypt(cipher, plain);
    std::vector<double> result;
    encoder.decode(plain, result);
    return result;
  }
};

telex::Matrix matrix(std::size_t rows, std::size_t columns, double offset) {
  telex::Matrix result(rows, std::vector<double>(columns));
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < columns; ++j)
      result[i][j] = 0.03 * std::sin(0.13 * i + 0.17 * j + offset);
  return result;
}

void require_error(const char *name, double error, double tolerance) {
  std::cout << name << " max_abs_error=" << error << '\n';
  if (!std::isfinite(error) || error > tolerance)
    throw std::runtime_error(std::string(name) + " failed");
}

double projection_error(Fixture &f, const std::vector<Cipher> &output,
    const telex::Matrix &weight, const telex::Matrix &input) {
  double maximum = 0.0;
  const auto lanes = input.size();
  for (std::size_t block = 0; block < output.size(); ++block) {
    const auto decoded = f.decode(output[block]);
    for (std::size_t feature = 0; feature < 128; ++feature) {
      const auto row = block * 128 + feature;
      for (std::size_t lane = 0; lane < lanes; ++lane) {
        double expected = 0.0;
        for (std::size_t column = 0; column < weight[row].size(); ++column)
          expected += weight[row][column] * input[lane][column];
        maximum = std::max(maximum, std::abs(decoded[feature * lanes + lane] - expected));
      }
    }
  }
  return maximum;
}

int smoke() {
  // Fixed seeds exercise sparse-key generation independently of CKKS arithmetic.
  for (std::uint64_t trial = 0; trial < 64; ++trial) {
    seal::EncryptionParameters key_params(seal::scheme_type::ckks);
    key_params.set_poly_modulus_degree(1024);
    key_params.set_coeff_modulus(seal::CoeffModulus::Create(1024, {40, 40}));
    key_params.set_secret_key_hamming_weight(192);
    seal::prng_seed_type seed{};
    seed[0] = trial;
    key_params.set_random_generator(std::make_shared<seal::Blake2xbPRNGFactory>(seed));
    seal::SEALContext key_context(key_params, true, seal::sec_level_type::none);
    seal::KeyGenerator keygen(key_context);
    const auto &secret = keygen.secret_key();
    if (!seal::is_valid_for(secret, key_context)) throw std::runtime_error("invalid sparse secret key");
    std::vector<std::uint64_t> coefficients(secret.data().data(), secret.data().data() + 1024);
    seal::util::inverse_ntt_negacyclic_harvey(coefficients.data(),
        key_context.key_context_data()->small_ntt_tables()[0]);
    const auto modulus = key_params.coeff_modulus()[0].value();
    std::size_t weight = 0;
    for (auto coefficient : coefficients) {
      if (coefficient != 0 && coefficient != 1 && coefficient != modulus - 1)
        throw std::runtime_error("non-ternary sparse secret key");
      weight += coefficient != 0;
    }
    if (weight != 192) throw std::runtime_error("incorrect sparse secret-key Hamming weight");
  }
  std::cout << "sparse-key-generation trials=64 hamming_weight=192 PASS\n";
  Fixture f(4096, false);
  telex::ModelParams params("LLaMA-3.2-3B");
  params.bsz = f.encoder.slot_count() / 128;
  params.hidden_size = 256;
  params.intermediate_size = 256;
  params.num_heads = 2;
  params.num_kv_heads = 1;
  params.head_size = 128;
  params.pre_fill_sequence_length = 3;
  f.keys.create_galois_keys(telex::layer::decode_rotation_steps(params.bsz), f.rotations);
  auto input = matrix(params.bsz, 256, 0.3);
  auto encrypted = telex::batch_vector_encode_encrypt_sequence(input, f.context, f.public_key, scale);

  const auto expansion = matrix(384, 256, 0.7);
  const auto cache = telex::vector::make_bsgs_diagonal_cache(expansion, 128);
  if (cache.baby_step_count != 16 || cache.giant_step_count != 8)
    throw std::runtime_error("expansion BSGS layout");
  const auto projected = telex::vector::VecPlainMatrixMult_diag_bsgs(
      encrypted, cache, f.context, params, f.rotations);
  require_error("BSGS16x8", projection_error(f, projected, expansion, input), 1e-5);
  const auto contraction = matrix(128, 256, 1.1);
  const auto contracted = telex::vector::VecPlainMatrixMult_diag_bsgs(
      encrypted, contraction, f.context, params, f.rotations);
  require_error("BSGS8x16", projection_error(f, contracted, contraction, input), 1e-5);

  const auto wq = matrix(256, 256, 1.2), wk = matrix(128, 256, 1.4), wv = matrix(128, 256, 1.8);
  const auto layout = telex::vector::select_bsgs_layout(2, 4, 128);
  const auto cq = telex::vector::make_bsgs_diagonal_cache(wq, 128, layout);
  const auto ck = telex::vector::make_bsgs_diagonal_cache(wk, 128, layout);
  const auto cv = telex::vector::make_bsgs_diagonal_cache(wv, 128, layout);
  const auto qkv = telex::vector::VecPlainMatrixMult_qkv_diag_bsgs(
      encrypted, cq, ck, cv, f.context, params, f.rotations);
  require_error("fused-QKV", std::max({projection_error(f, qkv.query, wq, input),
      projection_error(f, qkv.key, wk, input), projection_error(f, qkv.value, wv, input)}), 1e-5);
  const auto pair = telex::vector::VecPlainMatrixMult_pair_diag_bsgs(
      encrypted, cq, cq, f.context, params, f.rotations);
  require_error("fused-gate-up", std::max(projection_error(f, pair.first, wq, input),
      projection_error(f, pair.second, wq, input)), 1e-5);

  std::vector<double> nonlinear_input(f.encoder.slot_count());
  for (std::size_t i = 0; i < nonlinear_input.size(); ++i)
    nonlinear_input[i] = -0.95 + 1.9 * i / nonlinear_input.size();
  const auto silu = telex::nonlinear::silu_normalized_20({f.encrypt(nonlinear_input)}, f.context, f.relin);
  const auto silu_values = f.decode(silu.front());
  double polynomial_error = 0.0, exact_error = 0.0;
  for (std::size_t i = 0; i < silu_values.size(); ++i) {
    polynomial_error = std::max(polynomial_error, std::abs(silu_values[i] -
        telex::nonlinear::evaluate_preprocessed_silu_normalized_20_plaintext(nonlinear_input[i])));
    exact_error = std::max(exact_error, std::abs(silu_values[i] -
        telex::nonlinear::silu_plaintext(20.0 * nonlinear_input[i]) / 20.0));
  }
  require_error("SiLU20-CKKS", polynomial_error, 1e-5);
  require_error("SiLU20-exact", exact_error, 0.002);

  const auto rms_input = f.encrypt(std::vector<double>(f.encoder.slot_count(), 4.0));
  const auto inverse_rms = telex::nonlinear::compute_packed_inverse_rms(
      {rms_input, rms_input}, f.context, params, f.relin, f.rotations, 17, 4.0);
  double rms_error = 0.0;
  for (double value : f.decode(inverse_rms))
    rms_error = std::max(rms_error, std::abs(value - 1.0 / std::sqrt(4.0 * (16.0 + params.rms_norm_eps))));
  require_error("public-RMS-scaling", rms_error, 1e-4);

  std::vector<Cipher> keys(128), values(128);
  const std::vector<double> zero(f.encoder.slot_count(), 0.0);
  for (std::size_t j = 0; j < 128; ++j) {
    keys[j] = f.encrypt(zero);
    std::vector<double> value(f.encoder.slot_count());
    for (std::size_t token = 0; token < 3; ++token)
      std::fill_n(value.begin() + token * params.bsz, params.bsz, 0.02 + 0.001 * j + 0.002 * token);
    values[j] = f.encrypt(value);
  }
  const auto query = f.encrypt(std::vector<double>(f.encoder.slot_count(), 0.1));
  const auto current_key = f.encrypt(zero);
  const auto current_value = f.encrypt(std::vector<double>(f.encoder.slot_count(), 0.03));
  auto expanded = telex::attention::expand_query_head(query, f.context, params, f.rotations);
  const auto cache_bias = telex::layer::cache_score_bias(f.encoder.slot_count(), params.bsz, 3, -std::log(4.0));
  if (cache_bias[3 * params.bsz] != -128.0) throw std::runtime_error("prefix mask");
  auto cache_branch = telex::attention::cache_branch(expanded, keys, values, f.context,
      params, f.relin, f.rotations, cache_bias, 1.002);
  auto vector_branch = telex::attention::vector_branch(query, current_key, current_value,
      f.context, params, f.relin, f.rotations,
      std::vector<double>(f.encoder.slot_count(), -std::log(4.0)), 1.002);
  const auto attention = telex::attention::merge_normalize(std::move(cache_branch),
      std::move(vector_branch), f.context, params, f.relin);
  const auto attention_values = f.decode(attention);
  double attention_error = 0.0;
  for (std::size_t j = 0; j < 128; ++j)
    for (std::size_t lane = 0; lane < params.bsz; ++lane)
      attention_error = std::max(attention_error, std::abs(attention_values[j * params.bsz + lane] -
          (3.0 * (0.022 + 0.001 * j) + 0.03) / 4.0));
  require_error("cache-plus-vector-attention", attention_error, 1e-4);
  std::cout << "PASS (small correctness parameters; not a security/timing benchmark)\n";
  return 0;
}

int decode(std::size_t layers, std::size_t steps, bool small) {
  std::cout << "E2E profile=" << (small ? "small" : "target")
            << " layers=" << layers << " steps=" << steps
            << " threads=" << omp_get_max_threads() << std::endl;
  const std::size_t n = small ? 4096 : 65536;
  const long log_slots = small ? 11 : 15;
  Fixture f(n, true);
  telex::ModelParams params("LLaMA-3.2-3B");
  params.bsz = n / 256;
  params.pre_fill_sequence_length = 128;
  params.num_layers = layers;
  if (small) {
    params.hidden_size = params.num_col = 256;
    params.intermediate_size = 256;
    params.num_heads = 2;
    params.num_kv_heads = 1;
  }
  auto rotations = telex::layer::decode_rotation_steps(params.bsz);
  he::Bootstrapper bootstrap(10, log_slots, log_slots, 34, scale, 25, 59, 2, 1,
      f.context, f.keys, f.encoder, *f.encryptor, f.decryptor, f.evaluator, f.relin, f.rotations);
  std::cout << "Preparing real bootstrap and keys..." << std::endl;
  bootstrap.prepare_mod_polynomial();
  bootstrap.addBootKeys_3_other_keys(f.rotations, rotations);
  bootstrap.generate_LT_coefficient_3();

  telex::TransformerLayerWeights weights(params, "Mock");
  // Fixed synthetic fixture: total residual strength does not grow with depth.
  for (auto *weight : {&weights.W_o, &weights.W_down})
    for (auto &row : *weight)
      for (double &value : row) value /= static_cast<double>(layers);
  telex::Matrix input(params.bsz, std::vector<double>(params.hidden_size, 8.0));
  auto hidden = telex::batch_vector_encode_encrypt_sequence(input, f.context, f.public_key, scale);
  auto exact = input;
  std::vector<std::vector<std::pair<telex::Matrix, telex::Matrix>>> exact_tails(layers);
  telex::ciphertext_vector::mod_switch_to_chain(hidden, 20, f.context);
  auto prefix_builder = std::make_shared<telex::layer::PrefixKvCache>();
  prefix_builder->key_cache.resize(params.num_kv_heads);
  prefix_builder->value_cache.resize(params.num_kv_heads);
  for (std::size_t head = 0; head < params.num_kv_heads; ++head) {
    for (std::size_t feature = 0; feature < params.head_size; ++feature) {
      prefix_builder->key_cache[head].push_back(f.encrypt(std::vector<double>(f.encoder.slot_count(), 0.0)));
      prefix_builder->value_cache[head].push_back(f.encrypt(std::vector<double>(f.encoder.slot_count(), 0.02 + 0.0001 * feature)));
    }
    telex::ciphertext_vector::mod_switch_to_chain(prefix_builder->key_cache[head], 20, f.context);
    telex::ciphertext_vector::mod_switch_to_chain(prefix_builder->value_cache[head], 20, f.context);
  }
  const std::shared_ptr<const telex::layer::PrefixKvCache> prefix = std::move(prefix_builder);
  std::vector<telex::layer::DecodeState> states(layers);
  for (auto &state : states) {
    state.prefix = prefix;
    state.valid_prefix_tokens = params.pre_fill_sequence_length;
    state.tail.reserve(steps);
  }
  double total_seconds = 0.0;
  std::size_t layer_invocations = 0;
  for (std::size_t step = 0; step < steps; ++step) {
    const auto artifacts = telex::layer::prepare_decode_artifacts(weights, params,
        params.pre_fill_sequence_length + step);
    for (std::size_t layer = 0; layer < layers; ++layer) {
      auto &state = states[layer];
      const auto start = std::chrono::steady_clock::now();
      hidden = telex::layer::decode_layer_forward(std::move(hidden), state, artifacts, params,
          f.context, f.relin, f.rotations, bootstrap, std::min(24, omp_get_max_threads()));
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      total_seconds += seconds;
      ++layer_invocations;
      if (state.tail.size() != step + 1)
        throw std::runtime_error("Per-layer KV tail did not advance exactly once");
      if (small) exact = reference::layer(std::move(exact), exact_tails[layer], weights, params, state.valid_prefix_tokens);
      double maximum = 0.0, error_squared = 0.0, exact_squared = 0.0;
      double observed_squared = 0.0, dot = 0.0;
      for (std::size_t block = 0; block < hidden.size(); ++block) {
        const auto decoded = f.decode(hidden[block]);
        for (std::size_t slot = 0; slot < decoded.size(); ++slot) {
          const double value = decoded[slot];
          if (!std::isfinite(value)) throw std::runtime_error("nonfinite decode output");
          maximum = std::max(maximum, std::abs(value));
          if (small) {
            const double expected = exact[slot % params.bsz][block * params.head_size + slot / params.bsz];
            error_squared += (value - expected) * (value - expected);
            exact_squared += expected * expected;
            observed_squared += value * value;
            dot += value * expected;
          }
        }
      }
      std::cout << "step=" << step + 1 << " layer=" << layer + 1 << " tails=" << state.tail.size()
                << " online_seconds_encoding_included=" << seconds
                << " max_abs_output=" << maximum;
      if (small) {
        const double relative_l2 = std::sqrt(error_squared / exact_squared);
        const double cosine = dot / std::sqrt(exact_squared * observed_squared);
        std::cout << " exact_relative_l2=" << relative_l2 << " exact_cosine=" << cosine;
        if (relative_l2 > 0.05 || cosine < 0.99)
          throw std::runtime_error("small decode differs from exact plaintext reference");
      }
      std::cout << std::endl;
    }
  }
  std::size_t total_tail_tokens = 0;
  for (const auto &state : states) total_tail_tokens += state.tail.size();
  std::cout << "E2E_COMPLETE layers=" << layers << " steps=" << steps
            << " layer_invocations=" << layer_invocations
            << " total_tail_tokens=" << total_tail_tokens
            << " online_seconds_encoding_included=" << total_seconds << std::endl;
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    omp_set_dynamic(0);
    const char *usage = "usage: telex_cpu --profile target|small --layers 28 --steps 5 --threads N\n";
    if (argc == 1) { std::cout << usage; return 0; }
    if (argc == 2 && std::string(argv[1]) == "--smoke") return smoke();
    std::string profile = "target";
    std::size_t layers = 28, steps = 5;
    int threads = std::min(24, omp_get_max_threads());
    for (int i = 1; i < argc; ++i) {
      const std::string option = argv[i];
      if (option == "--help") { std::cout << usage; return 0; }
      if (++i == argc) throw std::invalid_argument("Missing value for " + option);
      if (option == "--profile") profile = argv[i];
      else if (option == "--layers") layers = std::stoul(argv[i]);
      else if (option == "--steps") steps = std::stoul(argv[i]);
      else if (option == "--threads") threads = std::stoi(argv[i]);
      else throw std::invalid_argument("Unknown option: " + option);
    }
    if (profile != "target" && profile != "small")
      throw std::invalid_argument("profile must be target or small");
    if (layers < 1 || layers > 28 || steps == 0 || threads < 1)
      throw std::invalid_argument("E2E requires 1..28 layers and positive steps and threads");
    omp_set_num_threads(threads);
    return decode(layers, steps, profile == "small");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
