#include "he/bootstrapping/common/point.hpp"

namespace he {

using namespace NTL;

Point::Point() {}

Point::Point(RR _x, RR _y) {
  x = _x;
  y = _y;
}

} // namespace he
