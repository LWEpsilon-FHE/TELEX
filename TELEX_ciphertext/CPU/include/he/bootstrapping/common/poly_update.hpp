#pragma once

#include <NTL/RR.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "he/bootstrapping/common/minicomp_func.hpp"

namespace he {

enum class evaltype : int {
  none = 0,

  oddbaby = 1,

  baby = 2,
};

namespace minicomp {
class Tree {
 public:
  int depth;
  evaltype type;
  std::vector<int> tree;
  int m;
  int l;
  int b;

 public:
  Tree();
  Tree(evaltype ty);
  Tree(Tree a, Tree b, int g);
  void clear();
  void print();
  void merge(Tree a, Tree b, int g);
};

class Polynomial {
 public:
  std::vector<NTL::RR> coeff;
  long deg;
  std::vector<NTL::RR> chebcoeff;

  Polynomial();
  Polynomial(long _deg);
  Polynomial(long _deg, std::vector<NTL::RR> _coeff, std::string tag);
  Polynomial(long _deg, NTL::RR *_coeff, std::string tag);

  void get_coeff(std::vector<NTL::RR> &_coeff);
  void showcoeff();
  void showchebcoeff();
  void chebround(Polynomial &poly, long n);
  void copy(Polynomial poly);
  void power_to_cheb();
  void cheb_to_power();
  void power_to_cheb_scale(NTL::RR scale);
  void cheb_to_power_scale(NTL::RR scale);
  NTL::RR evaluate(NTL::RR input);
  NTL::RR evaluate_cheb(NTL::RR input);
};
void mul(Polynomial &rtn, Polynomial &a, Polynomial &b);
void mul(Polynomial &rtn, Polynomial &a, NTL::RR b);
void add(Polynomial &rtn, Polynomial &a, Polynomial &b);
void subt(Polynomial &rtn, Polynomial &a, Polynomial &b);

void mulinplace(Polynomial &a, Polynomial &b);
void addinplace(Polynomial &a, Polynomial &b);
void subtinplace(Polynomial &a, Polynomial &b);

void divide_poly(Polynomial &quotient, Polynomial &remainder, Polynomial &target, Polynomial &divider);
void chebyshev(Polynomial &rtn, long deg);
void chebyshev_scale(Polynomial &rtn, long deg, NTL::RR scale);

void power_to_cheb_int(Polynomial &q, int type, NTL::RR scale);
void cheb_to_power_int(Polynomial &qround, int type, NTL::RR scale);
void eval_divide(Polynomial &pround, Polynomial &qround, Polynomial &rround, Polynomial &Ti, int type, NTL::RR scale);
void geneTi(Polynomial &Ti, int deg, int type, NTL::RR scale);

void poly_decompose_integrate(int deg, int input_type, NTL::RR input_scale, std::vector<NTL::RR> &coeff, Tree &tree, evaltype eval_type, int output_type, NTL::RR output_scale, std::ofstream &out_decomp_coeff);
void print_text_chebcoeff(std::ofstream &out, Polynomial &q);

}  // namespace minicomp

} // namespace he
