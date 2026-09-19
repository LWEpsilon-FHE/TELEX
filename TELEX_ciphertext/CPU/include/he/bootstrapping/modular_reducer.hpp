#pragma once

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>

#include "he/bootstrapping/common/polynomial.hpp"
#include "he/bootstrapping/remez_arcsin.hpp"
#include "he/bootstrapping/remez_cos.hpp"

namespace he {

class ModularReducer {
 public:
  long boundary_K;
  double log_width;
  long deg;
  long num_double_formula;

  double inverse_log_width;
  long inverse_deg;

  double scale_inverse_coeff;

  seal::SEALContext &context;
  seal::CKKSEncoder &encoder;
  seal::Encryptor &encryptor;
  seal::Evaluator &evaluator;
  seal::RelinKeys &relin_keys;
  seal::Decryptor &decryptor;

  RemezParam rmparm;

  RemezCos *poly_generator;
  RemezArcsin *inverse_poly_generator;

  boot::Polynomial sin_cos_polynomial;
  boot::Polynomial inverse_sin_polynomial;

  ModularReducer(long _boundary_K, double _log_width, long _deg, long _num_double_formula, long _inverse_deg,
                 seal::SEALContext &_context,
                 seal::CKKSEncoder &_encoder,
                 seal::Encryptor &_encryptor,
                 seal::Evaluator &_evaluator,
                 seal::RelinKeys &_relin_keys,
                 seal::Decryptor &_decryptor);

  void double_angle_formula(seal::Ciphertext &cipher);
  void double_angle_formula_scaled(seal::Ciphertext &cipher, double scale_coeff);
  void generate_sin_cos_polynomial();
  void generate_inverse_sine_polynomial();
  void write_polynomials();
  void modular_reduction(seal::Ciphertext &rtn, seal::Ciphertext &cipher);
};

} // namespace he
