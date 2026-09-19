#include "he/nonlinear/softmax.hpp"
#include "he/timing/plaintext_encode.hpp"

#include "he/internal.hpp"

namespace he {

using namespace std::chrono;
using namespace std;
using namespace seal;

Ciphertext exp(const Ciphertext & x, const SEALContext& seal_context,
    const RelinKeys &relin_keys, double root_scale){
  CKKSEncoder encoder(seal_context);
  Evaluator evaluator(seal_context, encoder);

  Plaintext inverse_128;
  plaintext_encode_timing::encode_plaintext(
      encoder, root_scale / 128.0, x.parms_id(), x.scale(), inverse_128);

  Ciphertext output;
  evaluator.multiply_plain(x, inverse_128, output);
  evaluator.rescale_to_next_inplace(output);

  Plaintext one;
  plaintext_encode_timing::encode_plaintext(
      encoder, root_scale, output.parms_id(), output.scale(), one);
  evaluator.add_plain_inplace(output, one);

  for (int i = 0; i < log2(128); ++i){
    evaluator.square_inplace(output);
    evaluator.relinearize_inplace(output, relin_keys);
    evaluator.rescale_to_next_inplace(output);
  }

  return output;

}

Ciphertext inverse(const Ciphertext & x, const SEALContext& seal_context,
  const RelinKeys &relin_keys, int iter) {
  CKKSEncoder encoder(seal_context);
  Evaluator evaluator(seal_context, encoder);

  Plaintext one;
  plaintext_encode_timing::encode_plaintext(
      encoder, 1.0, x.parms_id(), x.scale(), one);

  Ciphertext y;
  evaluator.sub_plain(x, one, y);
  evaluator.negate_inplace(y);

  Ciphertext tmp;
  evaluator.add_plain(y, one, tmp);

  Ciphertext res = tmp;
  for (int i = 0; i < iter; ++i){
    evaluator.square_inplace(y);
    evaluator.relinearize_inplace(y,relin_keys);
    evaluator.rescale_to_next_inplace(y);

    plaintext_encode_timing::encode_plaintext(
        encoder, 1.0, y.parms_id(), y.scale(), one);
    evaluator.add_plain(y, one, tmp);

    evaluator.mod_switch_to_inplace(res, tmp.parms_id());
    evaluator.multiply_inplace(res,tmp);
    evaluator.relinearize_inplace(res, relin_keys);
    evaluator.rescale_to_next_inplace(res);
  }

  return res;
}

} // namespace he
