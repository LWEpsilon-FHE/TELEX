#pragma once

#include <cstddef>
#include <vector>

namespace telex::experiment {

struct TensorErrorMetrics {
  std::size_t element_count{};
  bool finite{};
  double relative_l2{};
  double cosine{};
};

[[nodiscard]] TensorErrorMetrics compare_tensors(
    const std::vector<double> &reference,
    const std::vector<double> &candidate);

struct ThreeWayErrorMetrics {
  TensorErrorMetrics mirror_vs_exact;
  TensorErrorMetrics fhe_vs_mirror;
  TensorErrorMetrics fhe_vs_exact;
};

[[nodiscard]] ThreeWayErrorMetrics compare_exact_mirror_fhe(
    const std::vector<double> &exact,
    const std::vector<double> &mirror,
    const std::vector<double> &fhe);

struct LooseErrorGate {
  double maximum_relative_l2{0.5};
  double minimum_cosine{0.9};
};

[[nodiscard]] bool passes_error_gate(
    const TensorErrorMetrics &metrics,
    const LooseErrorGate &gate = {}) noexcept;

[[nodiscard]] bool passes_error_gate(
    const ThreeWayErrorMetrics &metrics,
    const LooseErrorGate &gate = {}) noexcept;

} // namespace telex::experiment
