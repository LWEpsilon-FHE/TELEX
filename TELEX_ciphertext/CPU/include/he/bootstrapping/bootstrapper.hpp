#pragma once

#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>

#include "he/bootstrapping/modular_reducer.hpp"
#include "he/bootstrapping/timing.hpp"

namespace he {

class Bootstrapper {
 public:
  long loge;
  long logn;
  long n;
  long logNh;
  long Nh;
  long L;

  double initial_scale;
  double final_scale;

  long boundary_K;
  long sin_cos_deg;
  long scale_factor;
  long inverse_deg;

  seal::SEALContext &context;
  seal::KeyGenerator &keygen;
  seal::CKKSEncoder &encoder;
  seal::Encryptor &encryptor;
  seal::Decryptor &decryptor;
  seal::Evaluator &evaluator;
  seal::RelinKeys &relin_keys;
  seal::GaloisKeys &gal_keys;

  std::vector<long> slot_vec;
  long slot_index = 0;
  std::vector<std::vector<std::vector<std::vector<std::complex<double>>>>> orig_coeffvec, orig_invcoeffvec;
  std::vector<std::vector<std::vector<std::complex<double>>>> fftcoeff1, fftcoeff2, fftcoeff3;
  std::vector<std::vector<std::vector<std::complex<double>>>> invfftcoeff1, invfftcoeff2, invfftcoeff3;

  std::vector<seal::Plaintext> fftcoeff_plain1, fftcoeff_plain2, invfftcoeff_plain1, invfftcoeff_plain2;
  std::vector<seal::util::RNSIter> fftcoeff_iter1, fftcoeff_iter2, invfftcoeff_iter1, invfftcoeff_iter2;

  ModularReducer *mod_reducer;

  Bootstrapper(
      long _loge,
      long _logn,
      long _logNh,
      long _L,
      double _final_scale,
      long _boundary_K,
      long _sin_cos_deg,
      long _scale_factor,
      long _inverse_deg,
      seal::SEALContext &_context,
      seal::KeyGenerator &_keygen,
      seal::CKKSEncoder &_encoder,
      seal::Encryptor &_encryptor,
      seal::Decryptor &_decryptor,
      seal::Evaluator &_evaluator,
      seal::RelinKeys &_relin_keys,
      seal::GaloisKeys &_gal_keys);

  inline void set_final_scale(double _final_scale) {
    final_scale = _final_scale;
  }

  void print_decrypted_ct(seal::Ciphertext &ct, int num);

  void addLeftRotKeys_Linear_to_vector(std::vector<int> &gal_steps_vector);
  void addLeftRotKeys_Linear_to_vector_3(std::vector<int> &gal_steps_vector);

  void addLeftRotKeys_Linear_to_vector_other_slots(std::vector<int> &gal_steps_vector, long other_logn);
  void addLeftRotKeys_Linear_to_vector_3_other_slots(std::vector<int> &gal_steps_vector, long other_logn);

  void addLeftRotKeys_Linear_to_vector_one_depth(std::vector<int> &gal_steps_vector);
  void addLeftRotKeys_Linear_to_vector_one_depth_more_depth(std::vector<int> &gal_steps_vector);

  void addBootKeys(seal::GaloisKeys &gal_keys);
  void addBootKeys_3(seal::GaloisKeys &gal_keys);
  void addBootKeys_other_keys(seal::GaloisKeys &gal_keys, std::vector<int> &other_keys);
  void addBootKeys_3_other_keys(seal::GaloisKeys &gal_keys, std::vector<int> &other_keys);

  void addBootKeys_other_slots(seal::GaloisKeys &gal_keys, std::vector<long> &other_logn_vec);
  void addBootKeys_3_other_slots(seal::GaloisKeys &gal_keys, std::vector<long> &other_logn_vec);
  void addBootKeys_3_other_slots_keys(seal::GaloisKeys &gal_keys, std::vector<long> &other_logn_vec, std::vector<int> &other_keys);

  void addBootKeys_hoisting(seal::GaloisKeys &gal_keys);
  void addBootKeys_one_depth(seal::GaloisKeys &gal_keys);
  void addBootKeys_one_depth_more_depth(seal::GaloisKeys &gal_keys);

  void change_logn(long new_logn);

  void genorigcoeff();
  void merge_coeff(std::vector<std::vector<std::complex<double>>> merged_coeff, std::vector<std::vector<std::vector<std::complex<double>>>> orig_coeff);
  void rotated_merge_coeff(std::complex<double> **merged_coeff, std::complex<double> ***orig_coeff);
  void genfftcoeff_one_depth();
  void genfftcoeff_full_one_depth();
  void geninvfftcoeff_one_depth();
  void generate_LT_coefficient_one_depth();

  void genfftcoeff();
  void genfftcoeff_full();
  void geninvfftcoeff();
  void geninvfftcoeff_full();

  void genfftcoeff_3();
  void genfftcoeff_full_3();
  void geninvfftcoeff_3();
  void geninvfftcoeff_full_3();
  void generate_LT_coefficient();
  void generate_LT_coefficient_3();

  void prepare_mod_polynomial();

  void subsum(double scale, seal::Ciphertext &cipher);

  void bsgs_linear_transform(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, int totlen, int basicstep, int coeff_logn, const std::vector<std::vector<std::complex<double>>> &fftcoeff);
  void rotated_bsgs_linear_transform(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, int totlen, int basicstep, int coeff_logn, const std::vector<std::vector<std::complex<double>>> &fftcoeff);
  void rotated_nobsgs_linear_transform(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, int totlen, int coeff_logn, std::vector<std::vector<std::complex<double>>> fftcoeff);

  void bsgs_linear_transform_hoisting(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, int totlen, int basicstep, int coeff_logn, std::vector<std::vector<std::complex<double>>> fftcoeff);
  void rotated_bsgs_linear_transform_hoisting(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, int totlen, int basicstep, int coeff_logn, std::vector<std::vector<std::complex<double>>> fftcoeff);

  void sfl_one_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sfl_full_one_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv_one_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv_one_depth_more_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void sfl(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sfl_full(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv_full(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void sfl_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sfl_full_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sfl_half_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sfl_full_half_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv_full_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void sfl_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sfl_full_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void sflinv_full_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void coefftoslot(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void slottocoeff(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void coefftoslot_full(seal::Ciphertext &rtncipher1, seal::Ciphertext &rtncipher2, seal::Ciphertext &cipher);
  void slottocoeff_full(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2);

  void coefftoslot_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void slottocoeff_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void slottocoeff_half_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void coefftoslot_full_3(seal::Ciphertext &rtncipher1, seal::Ciphertext &rtncipher2, seal::Ciphertext &cipher);
  void slottocoeff_full_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2);
  void slottocoeff_full_half_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2);
  void coefftoslot_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void slottocoeff_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void coefftoslot_full_hoisting(seal::Ciphertext &rtncipher1, seal::Ciphertext &rtncipher2, seal::Ciphertext &cipher);
  void slottocoeff_full_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2);

  void coefftoslot_one_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void slottocoeff_one_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void coefftoslot_full_one_depth(seal::Ciphertext &rtncipher1, seal::Ciphertext &rtncipher2, seal::Ciphertext &cipher);
  void slottocoeff_full_one_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2);

  void coefftoslot_full_mul_first(seal::Ciphertext &rtncipher1, seal::Ciphertext &rtncipher2, seal::Ciphertext &cipher);
  void slottocoeff_full_mul_first(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2);
  void modraise_inplace(seal::Ciphertext &cipher);

  void bootstrap_sparse(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_full(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void bootstrap_sparse_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_full_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void bootstrap_sparse_real_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_full_real_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);

  void bootstrap_sparse_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_full_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_one_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_more_depth(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_inplace(seal::Ciphertext &cipher);

  void bootstrap_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_3(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher,
      bootstrap_timing::BootstrapTiming &timing);
  void bootstrap_inplace_3(seal::Ciphertext &cipher);

  void bootstrap_real_3(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_real_3(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher,
      bootstrap_timing::BootstrapTiming &timing);
  void bootstrap_inplace_real_3(seal::Ciphertext &cipher);

  void bootstrap_hoisting(seal::Ciphertext &rtncipher, seal::Ciphertext &cipher);
  void bootstrap_inplace_hoisting(seal::Ciphertext &cipher);

 private:
  void sfl_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void sfl_full_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void sfl_half_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void sfl_full_half_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);

  void slottocoeff_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void slottocoeff_half_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void slottocoeff_full_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2, double bootstrap_initial_scale);
  void slottocoeff_full_half_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher1, seal::Ciphertext &cipher2, double bootstrap_initial_scale);

  void bootstrap_sparse_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void bootstrap_full_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void bootstrap_sparse_real_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
  void bootstrap_full_real_3_with_initial_scale(
      seal::Ciphertext &rtncipher, seal::Ciphertext &cipher, double bootstrap_initial_scale);
};

} // namespace he
