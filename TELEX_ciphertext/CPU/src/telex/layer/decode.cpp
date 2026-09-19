#include "telex/layer/decode.hpp"

#include "telex/attention/decode_attention.hpp"
#include "telex/layer/decode_preprocessing.hpp"
#include "telex/matrix/ciphertext_vector_ops.hpp"
#include "telex/nonlinear/RMSNorm.hpp"

#include <omp.h>
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace telex::layer {

DecodeArtifacts prepare_decode_artifacts(const TransformerLayerWeights &weights,
    const ModelParams &params, std::size_t position, const DecodeScaling &scaling) {
  namespace pre = decode_preprocessing;
  const auto width = params.head_size;
  const auto hidden = params.hidden_size / width;
  const auto intermediate = params.intermediate_size / width;
  const auto qkv_layout = vector::select_bsgs_layout(
      hidden, params.num_heads + 2 * params.num_kv_heads, width);
  const auto gate_layout = vector::select_bsgs_layout(hidden, 2 * intermediate, width);
  const double rms_recovery = std::sqrt(scaling.input_rms_alpha);
  const double post_recovery = std::sqrt(scaling.post_rms_alpha);
  const double radius = scaling.normalized_silu ? 20.0 : 1.0;
  const auto qk = pre::fuse_rmsnorm_and_rope_qk(weights.W_q, weights.W_k,
      weights.input_norm, params, position, rms_recovery / std::sqrt(width),
      rms_recovery);
  DecodeArtifacts result;
  result.query = vector::make_bsgs_diagonal_cache(qk.query, width, qkv_layout);
  result.key = vector::make_bsgs_diagonal_cache(qk.key, width, qkv_layout);
  result.value = vector::make_bsgs_diagonal_cache(pre::fuse_rmsnorm_columns(
      weights.W_v, weights.input_norm, rms_recovery), width, qkv_layout);
  result.output = vector::make_bsgs_diagonal_cache(weights.W_o, width);
  result.gate = vector::make_bsgs_diagonal_cache(pre::fuse_rmsnorm_columns(
      weights.W_gate, weights.post_attn_norm, post_recovery / radius), width, gate_layout);
  result.up = vector::make_bsgs_diagonal_cache(pre::fuse_rmsnorm_columns(
      weights.W_up, weights.post_attn_norm, post_recovery), width, gate_layout);
  result.down = vector::make_bsgs_diagonal_cache(pre::fuse_rmsnorm_columns(
      weights.W_down, std::vector<double>(params.intermediate_size, 1.0), radius), width);
  result.scaling = scaling;
  return result;
}

std::vector<int> decode_rotation_steps(std::size_t batch_lanes) {
  std::vector<int> steps;
  for (const auto layout : {vector::BsgsLayout{8, 16}, vector::BsgsLayout{16, 8}}) {
    for (std::size_t i = 1; i < layout.baby_step_count; ++i)
      steps.push_back(static_cast<int>(i * batch_lanes));
    for (std::size_t i = 1; i < layout.giant_step_count; ++i)
      steps.push_back(static_cast<int>(i * layout.baby_step_count * batch_lanes));
  }
  std::sort(steps.begin(), steps.end());
  steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
  return steps;
}

std::vector<double> cache_score_bias(std::size_t slots, std::size_t lanes,
    std::size_t valid_tokens, double shift) {
  if (lanes == 0 || valid_tokens > slots / lanes)
    throw std::invalid_argument("Prefix does not fit cache packing");
  std::vector<double> bias(slots, -128.0);
  std::fill_n(bias.begin(), valid_tokens * lanes, shift);
  return bias;
}

std::vector<seal::Ciphertext> decode_layer_forward(
    std::vector<seal::Ciphertext> hidden, DecodeState &state,
    const DecodeArtifacts &artifacts, const ModelParams &params,
    seal::SEALContext &context, const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys, he::Bootstrapper &bootstrapper,
    std::size_t bootstrap_workers) {
  if (!state.prefix || state.prefix->key_cache.size() != params.num_kv_heads ||
      state.prefix->value_cache.size() != params.num_kv_heads)
    throw std::invalid_argument("One prefix cache per KV head is required");
  const auto &scaling = artifacts.scaling;
  const double scale = hidden.front().scale();
  const BootstrapBarrierConfig refresh_config{0, 20, scale, bootstrap_workers};
  auto refresh = [&](std::vector<seal::Ciphertext> input) {
    ciphertext_vector::mod_switch_to_chain(input, 0, context);
    return bootstrap_3_refresh(bootstrapper, input, context, refresh_config).ciphertexts;
  };
  auto normalize = [&](const std::vector<seal::Ciphertext> &input, double alpha) {
    auto inverse = nonlinear::compute_packed_inverse_rms(input, context, params,
        relin_keys, galois_keys, 17, alpha);
    auto restored = refresh({std::move(inverse)});
    return nonlinear::apply_packed_inverse_rms(input, restored.front(), context,
        params, relin_keys);
  };

  auto normalized = normalize(hidden, scaling.input_rms_alpha);
  auto qkv = vector::VecPlainMatrixMult_qkv_diag_bsgs(normalized, artifacts.query,
      artifacts.key, artifacts.value, context, params, galois_keys);
  normalized.clear();
  const auto slots = context.first_context_data()->parms().poly_modulus_degree() / 2;
  const double default_shift = -std::log(static_cast<double>(
      state.valid_prefix_tokens + state.tail.size() + 1));
  std::vector<seal::Ciphertext> attention_heads(params.num_heads);
  std::vector<std::exception_ptr> errors(params.num_heads);
  const auto workers = std::min<std::size_t>(params.num_heads, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(workers)
  for (std::ptrdiff_t h = 0; h < static_cast<std::ptrdiff_t>(params.num_heads); ++h) {
    try {
      const auto kv = h / (params.num_heads / params.num_kv_heads);
      const double shift = scaling.attention_score_shift.empty()
          ? default_shift : scaling.attention_score_shift.at(h);
      const double root = scaling.exponential_root_scale.empty()
          ? 1.0 : scaling.exponential_root_scale.at(h);
      const auto cbias = cache_score_bias(slots, params.bsz, state.valid_prefix_tokens, shift);
      const std::vector<double> vbias(slots, shift);
      std::vector<attention::DecodeAttentionBranch> branches;
      for (const auto &token : state.tail) {
        branches.push_back(attention::vector_branch(qkv.query[h], token.key[kv],
            token.value[kv], context, params, relin_keys, galois_keys, vbias, root));
      }
      branches.push_back(attention::vector_branch(qkv.query[h], qkv.key[kv],
          qkv.value[kv], context, params, relin_keys, galois_keys, vbias, root));
      const auto expanded = attention::expand_query_head(qkv.query[h], context, params, galois_keys);
      branches.push_back(attention::cache_branch(expanded, state.prefix->key_cache[kv],
          state.prefix->value_cache[kv], context, params, relin_keys, galois_keys, cbias, root));
      attention_heads[h] = attention::merge_normalize(std::move(branches), context, params, relin_keys);
    } catch (...) { errors[h] = std::current_exception(); }
  }
  for (auto &error : errors) if (error) std::rethrow_exception(error);
  state.tail.push_back({std::move(qkv.key), std::move(qkv.value)});
  qkv.query.clear();
  auto update = vector::VecPlainMatrixMult_diag_bsgs(attention_heads,
      artifacts.output, context, params, galois_keys);
  attention_heads.clear();
  auto residual = refresh(std::move(update));
  ciphertext_vector::add_inplace(residual, hidden, context);
  hidden.clear();
  auto ffn_input = normalize(residual, scaling.post_rms_alpha);
  ciphertext_vector::mod_switch_to_chain(ffn_input, 9, context);
  auto gate_up = vector::VecPlainMatrixMult_pair_diag_bsgs(ffn_input,
      artifacts.gate, artifacts.up, context, params, galois_keys);
  ffn_input.clear();
  auto activated = scaling.normalized_silu
      ? nonlinear::silu_normalized_20(gate_up.first, context, relin_keys, scaling.silu_coefficients)
      : nonlinear::silu(gate_up.first, context, params, relin_keys);
  gate_up.first.clear();
  ciphertext_vector::mod_switch_to_chain(gate_up.second, 2, context);
  auto product = ciphertext_vector::multiply_relinearize_rescale(activated,
      gate_up.second, context, relin_keys, scale);
  activated.clear();
  gate_up.second.clear();
  update = vector::VecPlainMatrixMult_diag_bsgs(product, artifacts.down, context, params, galois_keys);
  product.clear();
  auto result = refresh(std::move(update));
  ciphertext_vector::add_inplace(result, residual, context);
  return result;
}

} // namespace telex::layer
