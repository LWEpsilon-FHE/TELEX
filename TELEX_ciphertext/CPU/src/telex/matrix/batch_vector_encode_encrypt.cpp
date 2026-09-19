#include "telex/types.hpp"
#include "telex/matrix/batch_vector_encode_encrypt.hpp"

#include <stdexcept>

namespace telex {

std::vector<seal::Ciphertext> batch_vector_encode_encrypt_feature(
    const Matrix &input,
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    double scale,
    std::size_t bsz,
    std::size_t pre_fill_sequence_length,
    std::size_t num_col) {

    seal::CKKSEncoder encoder(context);
    seal::Encryptor encryptor(context, public_key);
    size_t slot_count = encoder.slot_count();

    if (bsz * pre_fill_sequence_length > slot_count) {
        throw std::invalid_argument("bsz * pre_fill_sequence_length exceeds slot count");
    }
    if (input.size() != bsz) {
        throw std::invalid_argument("Input size does not match batch size.");
    }

    if (input[0].size() != num_col) {
        throw std::invalid_argument("Input size does not match num_col.");
    }

    std::vector<seal::Ciphertext> output(num_col);
    for (int i = 0; i < num_col; i++) {
        std::vector<double> temp(bsz * pre_fill_sequence_length);
        for (int j = 0; j < bsz; j++) {
            for (int k = 0; k < pre_fill_sequence_length; k++) {
                temp[k * bsz + j] = input[j][i];
            }
        }
        seal::Plaintext ecd_vec;
        encoder.encode(temp, scale, ecd_vec);
        encryptor.encrypt(ecd_vec, output[i]);
    }
    return output;
}

std::vector<seal::Ciphertext> batch_vector_encode_encrypt_sequence(
    const Matrix &input,
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    double scale) {

    seal::CKKSEncoder encoder(context);
    seal::Encryptor encryptor(context, public_key);
    size_t slot_count = encoder.slot_count();

    std::size_t bsz = input.size();
    std::size_t capacity_per_ct = slot_count / input.size();
    std::size_t num_cts = input[0].size() / capacity_per_ct;
    std::vector<seal::Ciphertext> output(num_cts);

    for (std::size_t i = 0; i < num_cts; i++) {
      std::vector<double> temp(bsz * capacity_per_ct, 0.0);
      for (std::size_t j = 0; j < capacity_per_ct; j++) {
        for (std::size_t k = 0; k < bsz; k++) {
          temp[j * bsz + k] = input[k][i * capacity_per_ct + j];
        }
      }
      seal::Plaintext ecd_vec;
      encoder.encode(temp, scale, ecd_vec);
      encryptor.encrypt(ecd_vec, output[i]);
    }
    return output;
}

std::vector<double> batch_matrix_encode(
    const std::vector<double>& input,
    std::size_t bsz
) {
    std::vector<double> output(input.size() * bsz);
    for (std::size_t i = 0; i < input.size(); i++) {
        for (std::size_t j = 0; j < bsz; j++) {
            output[i * bsz + j] = input[i];
        }
    }
    return output;
}

} // namespace telex
