#pragma once
#include <NTL/RR.h>

#include <iostream>

namespace he {

class Point {
 public:
  NTL::RR x;
  NTL::RR y;

  long locmm;

  Point();
  Point(NTL::RR _x, NTL::RR _y);
};

} // namespace he
