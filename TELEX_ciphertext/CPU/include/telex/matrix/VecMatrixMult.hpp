#pragma once
#include "telex/types.hpp"
#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex::vector {

// qk^T, head wise
seal::Ciphertext VecCipherVectorMult_single_head(
    const seal::Ciphertext &enc_vec_0,
    const seal::Ciphertext &enc_vec_1,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys
);

// Repeat one BSGS diagonal over all batches and encode it at the input level.
seal::Plaintext encode_bsgs_diagonal(
    const std::vector<double> &diagonal,
    std::size_t bsz,
    const seal::CKKSEncoder &encoder,
    const seal::parms_id_type &parms_id,
    double scale
);

// Compact cache of pre-rotated plaintext diagonal values. Values remain as
// doubles and are CKKS-encoded on demand so a target-size cache stays small.
struct BsgsDiagonalCache {
    std::size_t block_size{};
    std::size_t input_ciphertext_count{};
    std::size_t output_ciphertext_count{};
    std::size_t baby_step_count{};
    std::size_t giant_step_count{};
    std::vector<double> values;
};

struct BsgsLayout {
    std::size_t baby_step_count{};
    std::size_t giant_step_count{};
};

// Minimize Cin*(baby-1) + Cout*(giant-1), sharing all fused inputs.
BsgsLayout select_bsgs_layout(std::size_t input_ciphertext_count,
    std::size_t combined_output_ciphertext_count, std::size_t block_size);

// Packed Q/K/V projection result for grouped-query attention. Query contains
// num_heads ciphertexts; key and value each contain num_kv_heads ciphertexts.
struct QkvProjectionResult {
    std::vector<seal::Ciphertext> query;
    std::vector<seal::Ciphertext> key;
    std::vector<seal::Ciphertext> value;
};

// Two projections that share the same encrypted input. This is used by the
// SwiGLU gate/up pair so their input-side BSGS baby rotations are computed only
// once and all output ciphertexts participate in one parallel work queue.
struct PairProjectionResult {
    std::vector<seal::Ciphertext> first;
    std::vector<seal::Ciphertext> second;
};

BsgsDiagonalCache make_bsgs_diagonal_cache(
    const Matrix &weight_matrix,
    std::size_t block_size
);

BsgsDiagonalCache make_bsgs_diagonal_cache(const Matrix &weight_matrix,
    std::size_t block_size, BsgsLayout layout);

// bsgs diagonal algo
std::vector<seal::Ciphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const Matrix &weight_matrix,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
);

// Applies Q, K, and V diagonal caches in one output-task pass. The three
// projections share the same input-side BSGS baby rotations while retaining
// independent caches (Q/K may be position dependent while V stays static).
QkvProjectionResult VecPlainMatrixMult_qkv_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const BsgsDiagonalCache &query_cache,
    const BsgsDiagonalCache &key_cache,
    const BsgsDiagonalCache &value_cache,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
);

PairProjectionResult VecPlainMatrixMult_pair_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const BsgsDiagonalCache &first_cache,
    const BsgsDiagonalCache &second_cache,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
);

// Reuses an already preprocessed plaintext-diagonal cache across calls.
std::vector<seal::Ciphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const BsgsDiagonalCache &diagonal_cache,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
);

}
