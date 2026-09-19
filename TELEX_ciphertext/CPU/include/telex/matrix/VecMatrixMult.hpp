#pragma once
#include "telex/types.hpp"
#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex::vector {

seal::Ciphertext VecCipherVectorMult_single_head(
    const seal::Ciphertext &enc_vec_0,
    const seal::Ciphertext &enc_vec_1,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys
);

seal::Plaintext encode_bsgs_diagonal(
    const std::vector<double> &diagonal,
    std::size_t bsz,
    const seal::CKKSEncoder &encoder,
    const seal::parms_id_type &parms_id,
    double scale
);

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

BsgsLayout select_bsgs_layout(std::size_t input_ciphertext_count,
    std::size_t combined_output_ciphertext_count, std::size_t block_size);

struct QkvProjectionResult {
    std::vector<seal::Ciphertext> query;
    std::vector<seal::Ciphertext> key;
    std::vector<seal::Ciphertext> value;
};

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

std::vector<seal::Ciphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const Matrix &weight_matrix,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
);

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

std::vector<seal::Ciphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const BsgsDiagonalCache &diagonal_cache,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
);

}
