#include "telex/experiment/error_metrics.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace telex::experiment {

TensorErrorMetrics compare_tensors(
    const std::vector<double> &reference,
    const std::vector<double> &candidate) {
  if (reference.empty() || reference.size() != candidate.size()) {
    throw std::invalid_argument(
        "tensor comparison requires equal, non-empty vectors");
  }

  TensorErrorMetrics metrics;
  metrics.element_count = reference.size();
  metrics.finite = true;
  double squared_error = 0.0;
  double squared_reference = 0.0;
  double squared_candidate = 0.0;
  double dot_product = 0.0;
  for (std::size_t index = 0; index < reference.size(); ++index) {
    const double expected = reference[index];
    const double actual = candidate[index];
    if (!std::isfinite(expected) || !std::isfinite(actual)) {
      metrics.finite = false;
      metrics.relative_l2 = std::numeric_limits<double>::infinity();
      metrics.cosine = std::numeric_limits<double>::quiet_NaN();
      return metrics;
    }
    const double difference = actual - expected;
    squared_error += difference * difference;
    squared_reference += expected * expected;
    squared_candidate += actual * actual;
    dot_product += expected * actual;
  }

  if (squared_reference == 0.0) {
    metrics.relative_l2 = squared_error == 0.0
                              ? 0.0
                              : std::numeric_limits<double>::infinity();
  } else {
    metrics.relative_l2 = std::sqrt(squared_error / squared_reference);
  }
  if (squared_reference == 0.0 || squared_candidate == 0.0) {
    metrics.cosine =
        squared_reference == 0.0 && squared_candidate == 0.0 ? 1.0 : 0.0;
  } else {
    metrics.cosine =
        dot_product / std::sqrt(squared_reference * squared_candidate);
  }
  return metrics;
}

ThreeWayErrorMetrics compare_exact_mirror_fhe(
    const std::vector<double> &exact,
    const std::vector<double> &mirror,
    const std::vector<double> &fhe) {
  return ThreeWayErrorMetrics{
      compare_tensors(exact, mirror),
      compare_tensors(mirror, fhe),
      compare_tensors(exact, fhe),
  };
}

bool passes_error_gate(const TensorErrorMetrics &metrics,
                       const LooseErrorGate &gate) noexcept {
  return metrics.finite && std::isfinite(metrics.relative_l2) &&
         std::isfinite(metrics.cosine) &&
         metrics.relative_l2 <= gate.maximum_relative_l2 &&
         metrics.cosine >= gate.minimum_cosine;
}

bool passes_error_gate(const ThreeWayErrorMetrics &metrics,
                       const LooseErrorGate &gate) noexcept {
  return passes_error_gate(metrics.fhe_vs_exact, gate);
}

} // namespace telex::experiment
