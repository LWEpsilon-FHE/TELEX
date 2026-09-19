#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace telex::nonlinear {

// Represents p(x) = sum_k c_k T_k(t), where
// t = (x - interval midpoint) / interval half-width.
class ChebyshevInterpolant {
public:
  ChebyshevInterpolant(double lower_bound, double upper_bound,
                       std::vector<double> coefficients);

  [[nodiscard]] double lower_bound() const noexcept;
  [[nodiscard]] double upper_bound() const noexcept;
  [[nodiscard]] std::size_t degree() const noexcept;
  [[nodiscard]] const std::vector<double> &coefficients() const noexcept;

  // Evaluates the interpolating polynomial with Clenshaw's recurrence.
  // Inputs outside the interpolation interval are extrapolated, not clamped.
  [[nodiscard]] double evaluate(double input) const noexcept;

private:
  double lower_bound_;
  double upper_bound_;
  std::vector<double> coefficients_;
};

// Builds the degree-n interpolant from the n+1 roots of T_(n+1).
// coefficients()[k] multiplies T_k on the normalized interval [-1, 1].
[[nodiscard]] ChebyshevInterpolant chebyshev_interpolate(
    const std::function<double(double)> &function, std::size_t degree,
    double lower_bound, double upper_bound);

} // namespace telex::nonlinear
