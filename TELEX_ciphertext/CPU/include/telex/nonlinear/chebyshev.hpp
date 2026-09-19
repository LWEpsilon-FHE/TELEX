#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace telex::nonlinear {

class ChebyshevInterpolant {
public:
  ChebyshevInterpolant(double lower_bound, double upper_bound,
                       std::vector<double> coefficients);

  [[nodiscard]] double lower_bound() const noexcept;
  [[nodiscard]] double upper_bound() const noexcept;
  [[nodiscard]] std::size_t degree() const noexcept;
  [[nodiscard]] const std::vector<double> &coefficients() const noexcept;

  [[nodiscard]] double evaluate(double input) const noexcept;

private:
  double lower_bound_;
  double upper_bound_;
  std::vector<double> coefficients_;
};

[[nodiscard]] ChebyshevInterpolant chebyshev_interpolate(
    const std::function<double(double)> &function, std::size_t degree,
    double lower_bound, double upper_bound);

} // namespace telex::nonlinear
