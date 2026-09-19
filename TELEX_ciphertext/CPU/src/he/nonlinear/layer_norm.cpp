#include "he/nonlinear/layer_norm.hpp"

#include "he/timing/plaintext_encode.hpp"

#include "he/internal.hpp"

namespace he {

using namespace std;
using namespace seal;

Ciphertext evalLine(Ciphertext x, Plaintext m, Plaintext c, const SEALContext& seal_context){
  CKKSEncoder encoder(seal_context);
  Evaluator evaluator(seal_context, encoder);
  double scale = x.scale();

  evaluator.mod_switch_to_inplace(m,x.parms_id());
  evaluator.multiply_plain_inplace(x,m);
  evaluator.rescale_to_next_inplace(x);
  evaluator.mod_switch_to_inplace(c,x.parms_id());
  x.scale() = scale;
  evaluator.add_plain_inplace(x,c);
  return x;
}

Ciphertext initGuess(Ciphertext x, const SEALContext& seal_context){
  CKKSEncoder encoder(seal_context);
  Plaintext a,b;
  plaintext_encode_timing::encode_plaintext(
      encoder, -1.29054537e-04, x.scale(), a);
  plaintext_encode_timing::encode_plaintext(
      encoder, 1.29054537e-01, x.scale(), b);
  return evalLine(x,a,b,seal_context);
}

Ciphertext newtonIter(Ciphertext x, Ciphertext res, int iter,
  const SEALContext& seal_context, const RelinKeys &relin_keys){
  CKKSEncoder encoder(seal_context);
  Evaluator evaluator(seal_context, encoder);
  double scale = x.scale();

  for (int i = 0; i < iter; ++i){
    Plaintext three_half, neg_half;
    plaintext_encode_timing::encode_plaintext(
        encoder, 1.5, scale, three_half);
    plaintext_encode_timing::encode_plaintext(
        encoder, -0.5, scale, neg_half);

    Ciphertext res_sq;
    evaluator.square(res, res_sq);
    evaluator.relinearize_inplace(res_sq,relin_keys);
    evaluator.rescale_to_next_inplace(res_sq);

    Ciphertext res_x;
    evaluator.mod_switch_to_inplace(neg_half,x.parms_id());
    evaluator.multiply_plain(x,neg_half,res_x);
    evaluator.rescale_to_next_inplace(res_x);
    if(seal_context.get_context_data(res.parms_id())->chain_index()<
      seal_context.get_context_data(res_x.parms_id())->chain_index()){
      evaluator.mod_switch_to_inplace(res_x,res.parms_id());
    }
    else{
      evaluator.mod_switch_to_inplace(res,res_x.parms_id());
    }

    evaluator.multiply_inplace(res_x,res);
    evaluator.relinearize_inplace(res_x,relin_keys);
    evaluator.rescale_to_next_inplace(res_x);

    evaluator.mod_switch_to_inplace(res_sq,res_x.parms_id());
    evaluator.multiply_inplace(res_x,res_sq);
    evaluator.relinearize_inplace(res_x,relin_keys);
    evaluator.rescale_to_next_inplace(res_x);

    evaluator.mod_switch_to_inplace(three_half, res.parms_id());
    evaluator.multiply_plain_inplace(res, three_half);
    evaluator.rescale_to_next_inplace(res);

    evaluator.mod_switch_to_inplace(res, res_x.parms_id());
    res_x.scale()=scale;
    res.scale()=scale;
    evaluator.add_inplace(res, res_x);
  }
  return res;
}

Ciphertext goldSchmidtIter(Ciphertext v, Ciphertext y, int d,
  const SEALContext& seal_context, const RelinKeys &relin_keys){
  CKKSEncoder encoder(seal_context);
  Evaluator evaluator(seal_context, encoder);

  double scale = y.scale();

  Plaintext constant;
  plaintext_encode_timing::encode_plaintext(
      encoder, 0.5, scale, constant);

  evaluator.mod_switch_to_inplace(v,y.parms_id());
  Ciphertext x;
  evaluator.multiply(v,y,x);
  evaluator.relinearize_inplace(x,relin_keys);
  evaluator.rescale_to_next_inplace(x);

  evaluator.mod_switch_to_inplace(constant,y.parms_id());
  Ciphertext h;
  evaluator.multiply_plain(y,constant,h);
  evaluator.rescale_to_next_inplace(h);

  for (int i = 0; i < d; ++i){
    plaintext_encode_timing::encode_plaintext(
        encoder, 0.5, scale, constant);
    Ciphertext r;
    evaluator.multiply(x,h,r);
    evaluator.relinearize_inplace(r,relin_keys);
    evaluator.rescale_to_next_inplace(r);
    r.scale() = scale;

    Ciphertext temp;
    evaluator.negate(r,temp);
    evaluator.mod_switch_to_inplace(constant,temp.parms_id());
    evaluator.add_plain(temp, constant, r);

    evaluator.mod_switch_to_inplace(x,r.parms_id());
    evaluator.multiply(x,r,temp);
    evaluator.relinearize_inplace(temp,relin_keys);
    evaluator.rescale_to_next_inplace(temp);
    x.scale()=scale;
    temp.scale()=scale;
    evaluator.mod_switch_to_inplace(x,temp.parms_id());
    evaluator.add_inplace(x,temp);

    evaluator.mod_switch_to_inplace(h,r.parms_id());
    evaluator.multiply(h,r,temp);
    evaluator.relinearize_inplace(temp,relin_keys);
    evaluator.rescale_to_next_inplace(temp);
    h.scale()=scale;
    temp.scale()=scale;
    evaluator.mod_switch_to_inplace(h,temp.parms_id());
    evaluator.add_inplace(h,temp);
  }
  plaintext_encode_timing::encode_plaintext(
      encoder, 2.0, scale, constant);
  evaluator.mod_switch_to_inplace(constant, h.parms_id());
  evaluator.multiply_plain_inplace(h,constant);
  evaluator.rescale_to_next_inplace(h);

  return h;

}

Ciphertext invert_sqrt(Ciphertext x, int d_newt, int d_gold,
  const SEALContext& seal_context, const RelinKeys &relin_keys){
  CKKSEncoder encoder(seal_context);
  Evaluator evaluator(seal_context, encoder);


  Ciphertext res = initGuess(x, seal_context);
  Ciphertext y = newtonIter(x,res,d_newt,seal_context,relin_keys);
  Ciphertext sqrt_inv = goldSchmidtIter(x,y,d_gold,seal_context,relin_keys);
  return sqrt_inv;
}

} // namespace he
