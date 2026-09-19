#pragma once

#include <NTL/RR.h>
#include "he/bootstrapping/common/minicomp_remez.hpp"
#include "he/bootstrapping/common/minicomp_func.hpp"
#include "he/bootstrapping/common/poly_update.hpp"

namespace he {

void testRemez();
void testReLU(std::size_t deg);
NTL::RR GetError(int d, NTL::RR t, bool is_first_function, int type, NTL::RR scale);
NTL::RR GetErrorCoeff(int d, NTL::RR t, std::vector<NTL::RR> &coeff, bool is_first_function, int type, NTL::RR scale);

} // namespace he
