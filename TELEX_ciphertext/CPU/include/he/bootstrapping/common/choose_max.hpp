#pragma once

#include <NTL/RR.h>

#include <iostream>
namespace he {

int MinIndex(NTL::RR* c, int num);
void MaxSubsetSum(NTL::RR* a, int m, int n, int* cur_index);

} // namespace he
