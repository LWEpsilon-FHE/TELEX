#include "telex/types.hpp"
#include "telex/matrix/batch_vector_encode_encrypt.hpp"
#include "telex/matrix/VecMatrixMult.hpp"
#include "telex/matrix/RotateMerge.hpp"

#include "he/timing/plaintext_encode.hpp"

#include <omp.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace telex::vector {

using namespace seal;


seal::Ciphertext VecCipherVectorMult_single_head(
    const seal::Ciphertext &enc_vec_0,
    const seal::Ciphertext &enc_vec_1,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys
) {
    CKKSEncoder encoder(context);
    Evaluator evaluator(context, encoder);

    // Multiply the two encrypted vectors.
    seal::Ciphertext temp;
    evaluator.multiply(enc_vec_0, enc_vec_1, temp);
    evaluator.relinearize_inplace(temp, relin_keys);
    evaluator.rescale_to_next_inplace(temp);

    seal::Ciphertext output;
    // Rotate and merge the result to get the final output.
    output = RotateMerge(temp, context, model_params, galois_keys);

    return output;

}


seal::Plaintext encode_bsgs_diagonal(
    const std::vector<double> &diagonal,
    std::size_t bsz,
    const seal::CKKSEncoder &encoder,
    const seal::parms_id_type &parms_id,
    double scale
) {
    if (bsz == 0 || diagonal.size() != encoder.slot_count() / bsz ||
        encoder.slot_count() % bsz != 0) {
        throw std::invalid_argument(
            "A BSGS diagonal must contain one value per packed feature block.");
    }

    const auto batched_diagonal = batch_matrix_encode(diagonal, bsz);
    seal::Plaintext output;
    he::plaintext_encode_timing::encode_plaintext(
        encoder, batched_diagonal, parms_id, scale, output);
    return output;
}

BsgsLayout select_bsgs_layout(std::size_t input_ciphertext_count,
    std::size_t combined_output_ciphertext_count, std::size_t block_size) {
    if (block_size != 128 || input_ciphertext_count == 0 ||
        combined_output_ciphertext_count == 0) {
        throw std::invalid_argument("BSGS requires nonempty 128-feature blocks");
    }
    return input_ciphertext_count < combined_output_ciphertext_count
        ? BsgsLayout{16, 8} : BsgsLayout{8, 16};
}

BsgsDiagonalCache make_bsgs_diagonal_cache(const Matrix &weight_matrix,
    std::size_t block_size) {
    if (weight_matrix.empty() || weight_matrix.front().empty() || block_size == 0) {
        throw std::invalid_argument("BSGS requires nonempty matrix and blocks");
    }
    return make_bsgs_diagonal_cache(weight_matrix, block_size,
        select_bsgs_layout(weight_matrix.front().size() / block_size,
            weight_matrix.size() / block_size, block_size));
}

BsgsDiagonalCache make_bsgs_diagonal_cache(const Matrix &weight_matrix,
    std::size_t block_size, BsgsLayout layout) {
    const auto baby_step_count = layout.baby_step_count;
    const auto giant_step_count = layout.giant_step_count;

    if (block_size != 128 || !((baby_step_count == 8 && giant_step_count == 16) ||
        (baby_step_count == 16 && giant_step_count == 8))) {
        throw std::invalid_argument(
            "The current BSGS configuration requires 128 feature blocks per ciphertext.");
    }
    if (weight_matrix.empty() || weight_matrix.front().empty()) {
        throw std::invalid_argument("Weight matrix must not be empty.");
    }

    const std::size_t input_size = weight_matrix.front().size();
    const std::size_t output_size = weight_matrix.size();
    if (input_size % block_size != 0 || output_size % block_size != 0) {
        throw std::invalid_argument(
            "Weight dimensions must be multiples of the BSGS block size.");
    }
    for (const auto &row : weight_matrix) {
        if (row.size() != input_size) {
            throw std::invalid_argument("Weight matrix must be rectangular.");
        }
    }

    BsgsDiagonalCache cache;
    cache.block_size = block_size;
    cache.input_ciphertext_count = input_size / block_size;
    cache.output_ciphertext_count = output_size / block_size;
    cache.baby_step_count = baby_step_count;
    cache.giant_step_count = giant_step_count;
    const std::size_t diagonal_count =
        cache.output_ciphertext_count * giant_step_count *
        cache.input_ciphertext_count * baby_step_count;
    cache.values.resize(diagonal_count * block_size);

    const int useful_threads = static_cast<int>(
        std::min(cache.output_ciphertext_count,
                 static_cast<std::size_t>(INT_MAX)));
    const int thread_count = omp_in_parallel()
        ? 1
        : std::max(1, std::min(omp_get_max_threads(), useful_threads));

#pragma omp parallel for schedule(static) num_threads(thread_count)
    for (std::ptrdiff_t raw_output_ct = 0;
         raw_output_ct <
             static_cast<std::ptrdiff_t>(cache.output_ciphertext_count);
         ++raw_output_ct) {
        const std::size_t output_ct =
            static_cast<std::size_t>(raw_output_ct);
        for (std::size_t giant = 0; giant < giant_step_count; ++giant) {
            const std::size_t giant_step = giant * baby_step_count;
            for (std::size_t input_ct = 0;
                 input_ct < cache.input_ciphertext_count; ++input_ct) {
                for (std::size_t baby = 0; baby < baby_step_count; ++baby) {
                    const std::size_t diagonal_index =
                        (((output_ct * giant_step_count + giant) *
                           cache.input_ciphertext_count + input_ct) *
                          baby_step_count + baby);
                    double *diagonal =
                        cache.values.data() + diagonal_index * block_size;

                    for (std::size_t slot_block = 0;
                         slot_block < block_size; ++slot_block) {
                        const std::size_t output_feature =
                            (slot_block + block_size - giant_step) %
                            block_size;
                        const std::size_t input_feature =
                            (slot_block + baby) % block_size;
                        diagonal[slot_block] =
                            weight_matrix[output_ct * block_size +
                                          output_feature]
                                         [input_ct * block_size +
                                          input_feature];
                    }
                }
            }
        }
    }

    return cache;
}

namespace {

int bsgs_thread_count_for(std::size_t work_items) {
    if (omp_in_parallel()) {
        return 1;
    }
    const int useful_threads = static_cast<int>(
        std::min(work_items, static_cast<std::size_t>(INT_MAX)));
    return std::max(1, std::min(omp_get_max_threads(), useful_threads));
}

void rethrow_bsgs_errors(
    const std::vector<std::exception_ptr> &errors) {
    for (const auto &error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

struct BsgsOutputView {
    const BsgsDiagonalCache *cache{};
    std::size_t local_output_ciphertext{};
};

std::vector<seal::Ciphertext> apply_bsgs_diagonal_caches(
    const std::vector<seal::Ciphertext> &enc_vec,
    const std::vector<const BsgsDiagonalCache *> &diagonal_caches,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
) {
    CKKSEncoder encoder(context);
    const std::size_t slot_count = encoder.slot_count();

    if (model_params.bsz == 0 || slot_count % model_params.bsz != 0) {
        throw std::invalid_argument(
            "CKKS slot count must be divisible by the batch size.");
    }
    if (enc_vec.empty()) {
        throw std::invalid_argument(
            "Ciphertext input vector must not be empty.");
    }
    if (diagonal_caches.empty()) {
        throw std::invalid_argument(
            "At least one BSGS diagonal cache is required.");
    }

    const std::size_t block_size = slot_count / model_params.bsz;
    const std::size_t input_ct_count = enc_vec.size();
    const auto expected_baby_steps = diagonal_caches.front()->baby_step_count;
    const auto expected_giant_steps = diagonal_caches.front()->giant_step_count;
    if (!((expected_baby_steps == 8 && expected_giant_steps == 16) ||
          (expected_baby_steps == 16 && expected_giant_steps == 8))) {
        throw std::invalid_argument("Unsupported BSGS factorization");
    }

    std::vector<BsgsOutputView> output_views;
    for (const BsgsDiagonalCache *cache : diagonal_caches) {
        if (cache == nullptr) {
            throw std::invalid_argument(
                "A BSGS diagonal cache pointer must not be null.");
        }
        if (block_size != 128 ||
            cache->baby_step_count != expected_baby_steps ||
            cache->giant_step_count != expected_giant_steps ||
            cache->block_size != block_size) {
            throw std::invalid_argument(
                "The current BSGS configuration requires 128 feature blocks per ciphertext.");
        }
        if (cache->input_ciphertext_count != input_ct_count ||
            cache->output_ciphertext_count == 0) {
            throw std::invalid_argument(
                "Ciphertext input size does not match a BSGS diagonal cache.");
        }
        const std::size_t expected_cache_values =
            cache->output_ciphertext_count * expected_giant_steps *
            input_ct_count * expected_baby_steps * block_size;
        if (cache->values.size() != expected_cache_values) {
            throw std::invalid_argument(
                "BSGS diagonal cache storage has an invalid size.");
        }
        for (std::size_t local_output = 0;
             local_output < cache->output_ciphertext_count;
             ++local_output) {
            output_views.push_back({cache, local_output});
        }
    }

    const auto input_parms_id = enc_vec.front().parms_id();
    const double input_scale = enc_vec.front().scale();
    const auto input_context_data = context.get_context_data(input_parms_id);
    if (!input_context_data || input_context_data->chain_index() < 1) {
        throw std::invalid_argument(
            "Ciphertext inputs must have at least one level remaining.");
    }
    for (const auto &ciphertext : enc_vec) {
        if (ciphertext.parms_id() != input_parms_id ||
            ciphertext.scale() != input_scale) {
            throw std::invalid_argument(
                "All ciphertext inputs must have the same parms_id and scale.");
        }
    }

    const int baby_thread_count = bsgs_thread_count_for(input_ct_count);
    std::vector<std::vector<seal::Ciphertext>> baby_table(
        input_ct_count,
        std::vector<seal::Ciphertext>(expected_baby_steps));
    std::vector<std::exception_ptr> baby_errors(
        static_cast<std::size_t>(baby_thread_count));

#pragma omp parallel num_threads(baby_thread_count)
    {
        const std::size_t thread_index =
            static_cast<std::size_t>(omp_get_thread_num());
        CKKSEncoder thread_encoder(context);
        Evaluator thread_evaluator(context, thread_encoder);

#pragma omp for schedule(static)
        for (std::ptrdiff_t raw_input_ct = 0;
             raw_input_ct < static_cast<std::ptrdiff_t>(input_ct_count);
             ++raw_input_ct) {
            if (baby_errors[thread_index]) {
                continue;
            }
            try {
                const std::size_t input_ct =
                    static_cast<std::size_t>(raw_input_ct);
                baby_table[input_ct][0] = enc_vec[input_ct];
                for (std::size_t baby = 1;
                     baby < expected_baby_steps; ++baby) {
                    thread_evaluator.rotate_vector(
                        enc_vec[input_ct], baby * model_params.bsz,
                        galois_keys, baby_table[input_ct][baby]);
                }
            } catch (...) {
                baby_errors[thread_index] = std::current_exception();
            }
        }
    }
    rethrow_bsgs_errors(baby_errors);

    std::vector<seal::Ciphertext> output(output_views.size());
    const int output_thread_count = bsgs_thread_count_for(output.size());
    std::vector<std::exception_ptr> output_errors(
        static_cast<std::size_t>(output_thread_count));

#pragma omp parallel num_threads(output_thread_count)
    {
        const std::size_t thread_index =
            static_cast<std::size_t>(omp_get_thread_num());
        CKKSEncoder thread_encoder(context);
        Evaluator thread_evaluator(context, thread_encoder);
        std::vector<double> diagonal(block_size, 0.0);

#pragma omp for schedule(static)
        for (std::ptrdiff_t raw_output_ct = 0;
             raw_output_ct < static_cast<std::ptrdiff_t>(output.size());
             ++raw_output_ct) {
            if (output_errors[thread_index]) {
                continue;
            }
            try {
                const std::size_t output_ct =
                    static_cast<std::size_t>(raw_output_ct);
                const BsgsOutputView &view = output_views[output_ct];
                const BsgsDiagonalCache &cache = *view.cache;

                for (std::size_t giant = 0;
                     giant < expected_giant_steps; ++giant) {
                    seal::Ciphertext giant_sum;
                    bool giant_initialized = false;
                    const std::size_t giant_step =
                        giant * expected_baby_steps;

                    for (std::size_t input_ct = 0;
                         input_ct < input_ct_count; ++input_ct) {
                        for (std::size_t baby = 0;
                             baby < expected_baby_steps; ++baby) {
                            const std::size_t diagonal_index =
                                (((view.local_output_ciphertext *
                                       expected_giant_steps +
                                   giant) *
                                      input_ct_count +
                                  input_ct) *
                                     expected_baby_steps +
                                 baby);
                            std::copy_n(
                                cache.values.data() +
                                    diagonal_index * block_size,
                                block_size, diagonal.begin());

                            seal::Plaintext plaintext =
                                encode_bsgs_diagonal(
                                    diagonal, model_params.bsz,
                                    thread_encoder,
                                    baby_table[input_ct][baby].parms_id(),
                                    baby_table[input_ct][baby].scale());
                            seal::Ciphertext term;
                            thread_evaluator.multiply_plain(
                                baby_table[input_ct][baby], plaintext,
                                term);

                            if (!giant_initialized) {
                                giant_sum = std::move(term);
                                giant_initialized = true;
                            } else {
                                thread_evaluator.add_inplace(
                                    giant_sum, term);
                            }
                        }
                    }

                    if (giant != 0) {
                        thread_evaluator.rotate_vector_inplace(
                            giant_sum, giant_step * model_params.bsz,
                            galois_keys);
                    }
                    if (giant == 0) {
                        output[output_ct] = std::move(giant_sum);
                    } else {
                        thread_evaluator.add_inplace(
                            output[output_ct], giant_sum);
                    }
                }
                thread_evaluator.rescale_to_next_inplace(
                    output[output_ct]);
            } catch (...) {
                output_errors[thread_index] = std::current_exception();
            }
        }
    }
    rethrow_bsgs_errors(output_errors);

    return output;
}

} // namespace

std::vector<seal::Ciphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const Matrix &weight_matrix,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
) {
    CKKSEncoder encoder(context);
    const std::size_t slot_count = encoder.slot_count();

    if (model_params.bsz == 0 || slot_count % model_params.bsz != 0) {
        throw std::invalid_argument(
            "CKKS slot count must be divisible by the batch size.");
    }
    const std::size_t block_size = slot_count / model_params.bsz; // 128
    const BsgsDiagonalCache diagonal_cache =
        make_bsgs_diagonal_cache(weight_matrix, block_size);
    return VecPlainMatrixMult_diag_bsgs(
        enc_vec, diagonal_cache, context, model_params, galois_keys);
}

std::vector<seal::Ciphertext> VecPlainMatrixMult_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const BsgsDiagonalCache &diagonal_cache,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
) {
    return apply_bsgs_diagonal_caches(
        enc_vec, {&diagonal_cache}, context, model_params, galois_keys);
}

QkvProjectionResult VecPlainMatrixMult_qkv_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const BsgsDiagonalCache &query_cache,
    const BsgsDiagonalCache &key_cache,
    const BsgsDiagonalCache &value_cache,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
) {
    if (model_params.num_heads == 0 || model_params.num_kv_heads == 0 ||
        model_params.num_heads % model_params.num_kv_heads != 0 ||
        model_params.head_size != query_cache.block_size ||
        query_cache.output_ciphertext_count != model_params.num_heads ||
        key_cache.output_ciphertext_count != model_params.num_kv_heads ||
        value_cache.output_ciphertext_count != model_params.num_kv_heads) {
        throw std::invalid_argument(
            "Q/K/V diagonal caches do not match the one-ciphertext-per-head GQA layout.");
    }

    std::vector<seal::Ciphertext> flat = apply_bsgs_diagonal_caches(
        enc_vec, {&query_cache, &key_cache, &value_cache}, context,
        model_params, galois_keys);

    QkvProjectionResult result;
    result.query.reserve(query_cache.output_ciphertext_count);
    result.key.reserve(key_cache.output_ciphertext_count);
    result.value.reserve(value_cache.output_ciphertext_count);
    auto current = flat.begin();
    for (std::size_t index = 0;
         index < query_cache.output_ciphertext_count; ++index) {
        result.query.push_back(std::move(*current++));
    }
    for (std::size_t index = 0;
         index < key_cache.output_ciphertext_count; ++index) {
        result.key.push_back(std::move(*current++));
    }
    for (std::size_t index = 0;
         index < value_cache.output_ciphertext_count; ++index) {
        result.value.push_back(std::move(*current++));
    }
    return result;
}

PairProjectionResult VecPlainMatrixMult_pair_diag_bsgs(
    const std::vector<seal::Ciphertext> &enc_vec,
    const BsgsDiagonalCache &first_cache,
    const BsgsDiagonalCache &second_cache,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys
) {
    if (first_cache.output_ciphertext_count == 0 ||
        second_cache.output_ciphertext_count == 0 ||
        first_cache.block_size != second_cache.block_size ||
        first_cache.input_ciphertext_count !=
            second_cache.input_ciphertext_count ||
        first_cache.baby_step_count != second_cache.baby_step_count ||
        first_cache.giant_step_count != second_cache.giant_step_count) {
        throw std::invalid_argument(
            "Paired BSGS diagonal caches must have compatible non-empty shapes.");
    }

    std::vector<seal::Ciphertext> flat = apply_bsgs_diagonal_caches(
        enc_vec, {&first_cache, &second_cache}, context, model_params,
        galois_keys);

    PairProjectionResult result;
    result.first.reserve(first_cache.output_ciphertext_count);
    result.second.reserve(second_cache.output_ciphertext_count);
    auto current = flat.begin();
    for (std::size_t index = 0;
         index < first_cache.output_ciphertext_count; ++index) {
        result.first.push_back(std::move(*current++));
    }
    for (std::size_t index = 0;
         index < second_cache.output_ciphertext_count; ++index) {
        result.second.push_back(std::move(*current++));
    }
    return result;
}

} // namespace telex::vector
