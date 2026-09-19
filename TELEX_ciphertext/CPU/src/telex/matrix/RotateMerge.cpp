#include "telex/types.hpp"
#include "telex/matrix/RotateMerge.hpp"

#include <cmath>
#include <stdexcept>

namespace telex {
    using namespace seal;
    // rotate and merge in log2(input_size) steps in default.
    // This function assume the input is full and rotate will wrap around.
    // If step is not euqal to 0, then rotate & merge in step <= log2(input_size) steps.
    seal::Ciphertext RotateMerge(
        const seal::Ciphertext &input,
        const seal::SEALContext &context,
        const ModelParams &model_params,
        const seal::GaloisKeys &galois_keys,
        const size_t step
    ) {
        CKKSEncoder encoder(context);
        Evaluator evaluator(context, encoder);
        size_t slot_count = encoder.slot_count();

        size_t full_step = std::ceil(std::log2(slot_count / model_params.bsz));
        size_t step_; // log2(128) = 7
        if (step == 0) {
            step_ = full_step;
        } else {
            if (step > full_step) {
                throw std::invalid_argument("step should be less than or equal to log2(input_size)");
            } else {
                step_ = step;
            }
        }

        seal::Ciphertext output = input;
        for (size_t i = full_step; i > full_step - step_; i--) {
            size_t rotate_step = std::pow(2, i - 1) * model_params.bsz;
            seal::Ciphertext temp_ct;
            evaluator.rotate_vector(output, rotate_step, galois_keys, temp_ct);
            evaluator.add_inplace(output, temp_ct);
        }

        return output;
    }
} // namespace telex
