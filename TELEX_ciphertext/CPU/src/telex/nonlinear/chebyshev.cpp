#include "telex/nonlinear/chebyshev.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace telex::nonlinear {
namespace {

void validate_interval(double lower_bound, double upper_bound) {
  if (!std::isfinite(lower_bound) || !std::isfinite(upper_bound) ||
      lower_bound >= upper_bound) {
    throw std::invalid_argument(
        "Chebyshev interpolation requires finite bounds with lower < upper.");
  }
}

} // namespace

ChebyshevInterpolant::ChebyshevInterpolant(
    double lower_bound, double upper_bound,
    std::vector<double> coefficients)
    : lower_bound_(lower_bound), upper_bound_(upper_bound),
      coefficients_(std::move(coefficients)) {
  validate_interval(lower_bound_, upper_bound_);
  if (coefficients_.empty()) {
    throw std::invalid_argument(
        "A Chebyshev interpolant requires at least one coefficient.");
  }
  for (const double coefficient : coefficients_) {
    if (!std::isfinite(coefficient)) {
      throw std::invalid_argument(
          "Chebyshev coefficients must all be finite.");
    }
  }
}

double ChebyshevInterpolant::lower_bound() const noexcept {
  return lower_bound_;
}

double ChebyshevInterpolant::upper_bound() const noexcept {
  return upper_bound_;
}

std::size_t ChebyshevInterpolant::degree() const noexcept {
  return coefficients_.size() - 1;
}

const std::vector<double> &
ChebyshevInterpolant::coefficients() const noexcept {
  return coefficients_;
}

double ChebyshevInterpolant::evaluate(double input) const noexcept {
  const long double midpoint =
      (static_cast<long double>(lower_bound_) + upper_bound_) / 2.0L;
  const long double half_width =
      (static_cast<long double>(upper_bound_) - lower_bound_) / 2.0L;
  const long double normalized_input =
      (static_cast<long double>(input) - midpoint) / half_width;

  long double next = 0.0L;
  long double next_next = 0.0L;
  for (std::size_t index = coefficients_.size() - 1; index > 0; --index) {
    const long double current =
        2.0L * normalized_input * next - next_next +
        static_cast<long double>(coefficients_[index]);
    next_next = next;
    next = current;
  }

  return static_cast<double>(
      normalized_input * next - next_next + coefficients_.front());
}

ChebyshevInterpolant chebyshev_interpolate(
    const std::function<double(double)> &function, std::size_t degree,
    double lower_bound, double upper_bound) {
  validate_interval(lower_bound, upper_bound);
  if (!function) {
    throw std::invalid_argument(
        "Chebyshev interpolation requires a callable function.");
  }
  if (degree == std::numeric_limits<std::size_t>::max()) {
    throw std::length_error("Chebyshev interpolation degree is too large.");
  }

  const std::size_t node_count = degree + 1;
  const long double pi = std::acos(-1.0L);
  const long double midpoint =
      (static_cast<long double>(lower_bound) + upper_bound) / 2.0L;
  const long double half_width =
      (static_cast<long double>(upper_bound) - lower_bound) / 2.0L;

  std::vector<long double> angles(node_count, 0.0L);
  std::vector<long double> samples(node_count, 0.0L);
  for (std::size_t node = 0; node < node_count; ++node) {
    const long double angle =
        pi * (static_cast<long double>(node) + 0.5L) /
        static_cast<long double>(node_count);
    const long double normalized_node = std::cos(angle);
    const double mapped_node =
        static_cast<double>(midpoint + half_width * normalized_node);
    const double sample = function(mapped_node);
    if (!std::isfinite(sample)) {
      throw std::domain_error(
          "The interpolated function returned a non-finite value.");
    }
    angles[node] = angle;
    samples[node] = sample;
  }

  std::vector<double> coefficients(node_count, 0.0);
  for (std::size_t order = 0; order < node_count; ++order) {
    long double sum = 0.0L;
    for (std::size_t node = 0; node < node_count; ++node) {
      sum += samples[node] *
             std::cos(static_cast<long double>(order) * angles[node]);
    }
    const long double factor =
        order == 0 ? 1.0L / static_cast<long double>(node_count)
                   : 2.0L / static_cast<long double>(node_count);
    coefficients[order] = static_cast<double>(factor * sum);
  }

  return ChebyshevInterpolant(
      lower_bound, upper_bound, std::move(coefficients));
}

} // namespace telex::nonlinear
