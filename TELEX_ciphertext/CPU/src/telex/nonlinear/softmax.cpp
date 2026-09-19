#include "telex/types.hpp"
#include "telex/nonlinear/softmax.hpp"

#include "he/nonlinear/softmax.hpp"

namespace telex::nonlinear {
    using namespace seal;

    seal::Ciphertext softmax(
        seal::Ciphertext &u,
        seal::Ciphertext &l,
        const seal::SEALContext &context,
        const ModelParams &model_params,
        const seal::RelinKeys &relin_keys
    ) {

        CKKSEncoder encoder(context);
        Evaluator evaluator(context, encoder);


        // compute inv(u)
        seal::Ciphertext inv_u = he::inverse(u, context, relin_keys, 4);

        // compute l * inv(u)
        evaluator.mod_switch_to_inplace(l, inv_u.parms_id());
        seal::Ciphertext output;
        evaluator.multiply(l, inv_u, output);
        evaluator.relinearize_inplace(output, relin_keys);
        evaluator.rescale_to_next_inplace(output);

        return output;
    }
}
