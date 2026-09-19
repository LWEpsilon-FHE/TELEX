#include "he/bootstrapping/parallel_bootstrap.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <utility>
#include <vector>

namespace he {

ParallelBootstrapResult bootstrap_3_batch(
    Bootstrapper &bootstrapper,
    const std::vector<seal::Ciphertext> &inputs,
    std::vector<seal::Ciphertext> &outputs,
    std::size_t max_threads,
    std::vector<bootstrap_timing::BootstrapTiming> *call_timings,
    seal::MemoryPoolHandle output_pool) {
  ParallelBootstrapResult result;
  result.timing.bootstrap_calls = inputs.size();
  if (inputs.empty()) {
    outputs.clear();
    if (call_timings) {
      call_timings->clear();
    }
    return result;
  }
  if (!output_pool) {
    throw std::invalid_argument(
        "Parallel bootstrap output pool must be initialized.");
  }
#ifndef _M_CEE
  const auto current_thread_pool = seal::MemoryPoolHandle::ThreadLocal();
  if (output_pool == current_thread_pool) {
    throw std::invalid_argument(
        "Parallel bootstrap output pool must be thread-safe; a thread-local "
        "pool cannot be shared by the OpenMP team.");
  }
#endif

  std::vector<seal::Ciphertext> working_inputs;
  std::vector<seal::Ciphertext> staged_outputs;
  working_inputs.reserve(inputs.size());
  staged_outputs.reserve(inputs.size());
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    working_inputs.emplace_back(output_pool);
    staged_outputs.emplace_back(output_pool);
  }
  std::vector<bootstrap_timing::BootstrapTiming> timings(inputs.size());
  std::vector<std::exception_ptr> errors(inputs.size());

  const std::size_t configured_threads =
      max_threads == 0 ? static_cast<std::size_t>(omp_get_max_threads())
                       : max_threads;
  const std::size_t bounded_threads = std::max<std::size_t>(
      1, std::min(configured_threads, inputs.size()));
  const int requested_threads = static_cast<int>(std::min<std::size_t>(
      bounded_threads,
      static_cast<std::size_t>((std::numeric_limits<int>::max)())));
  const bool create_parallel_team = requested_threads > 1 && !omp_in_parallel();
  int actual_threads = 1;
  bool execute_bootstrap = true;
  std::chrono::steady_clock::time_point core_start;
  std::chrono::steady_clock::time_point core_stop;

#pragma omp parallel if(create_parallel_team) num_threads(requested_threads) \
    shared(actual_threads, core_start, core_stop, errors, execute_bootstrap, \
           staged_outputs, timings, working_inputs, output_pool)
  {
#pragma omp single
    actual_threads = omp_get_num_threads();

#pragma omp for schedule(static, 1)
    for (std::ptrdiff_t raw_index = 0;
         raw_index < static_cast<std::ptrdiff_t>(inputs.size());
         ++raw_index) {
      const std::size_t index = static_cast<std::size_t>(raw_index);
      try {
        seal::Ciphertext working_input(inputs[index], output_pool);
        seal::Ciphertext staged_output(output_pool);
        working_inputs[index] = std::move(working_input);
        staged_outputs[index] = std::move(staged_output);
      } catch (...) {
        errors[index] = std::current_exception();
      }
    }

#pragma omp single
    {
      execute_bootstrap = std::none_of(
          errors.begin(), errors.end(),
          [](const std::exception_ptr &error) {
            return static_cast<bool>(error);
          });
      if (execute_bootstrap) {
        core_start = std::chrono::steady_clock::now();
      }
    }

#pragma omp for schedule(static, 1)
    for (std::ptrdiff_t raw_index = 0;
         raw_index < static_cast<std::ptrdiff_t>(working_inputs.size());
         ++raw_index) {
      const std::size_t index = static_cast<std::size_t>(raw_index);
      if (!execute_bootstrap) {
        continue;
      }
      try {
        bootstrapper.bootstrap_3(
            staged_outputs[index], working_inputs[index], timings[index]);
      } catch (...) {
        errors[index] = std::current_exception();
      }
    }

#pragma omp single
    {
      if (execute_bootstrap) {
        core_stop = std::chrono::steady_clock::now();
      }
    }
  }

  for (const auto &error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }

  const double wall_seconds =
      std::chrono::duration<double>(core_stop - core_start).count();
  outputs.swap(staged_outputs);
  if (call_timings) {
    *call_timings = timings;
  }
  result.timing =
      bootstrap_timing::summarize_parallel_batch(wall_seconds, timings);
  result.worker_threads = static_cast<std::size_t>(actual_threads);
  return result;
}

} // namespace he
