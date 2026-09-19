#include "he/gpu/parallel/stream.hpp"

#include <stdexcept>

#include <ckks.h>
#include <context.cuh>
#include <cuda_wrapper.cuh>
#include <util/globals.h>

namespace he::gpu::parallel {
namespace {
void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}
} // namespace

Stream::Stream(int device_id)
    : stream_(
          std::make_unique<phantom::util::cuda_stream_wrapper>(device_id)) {}

Stream::~Stream() = default;

phantom::util::cuda_stream_wrapper &Stream::native() noexcept {
  return *stream_;
}

const phantom::util::cuda_stream_wrapper &Stream::native() const noexcept {
  return *stream_;
}

cudaStream_t Stream::cuda_stream() const noexcept {
  return stream_->get_stream();
}

int Stream::device_id() const noexcept { return stream_->device_id(); }

void Stream::synchronize() const {
  phantom::util::cuda_device_guard guard(device_id());
  check_cuda(cudaStreamSynchronize(cuda_stream()), "cudaStreamSynchronize");
}

WorkerContext::WorkerContext(const PhantomContext &context, int device_id)
    : context_(&context), stream_(device_id), encoder_(nullptr),
      device_id_(device_id), owner_(std::this_thread::get_id()) {
  check_cuda(cudaSetDevice(device_id_), "cudaSetDevice(worker)");
  auto &default_stream = phantom::util::global_variables::default_stream;
  if (!default_stream || default_stream->device_id() != device_id_) {
    default_stream =
        std::make_unique<phantom::util::cuda_stream_wrapper>(device_id_);
  }
  encoder_ = std::make_unique<PhantomCKKSEncoder>(context);
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(encoder init)");
}

WorkerContext::~WorkerContext() {
  if (std::this_thread::get_id() == owner_) {
    phantom::util::cuda_device_guard guard(device_id_);
    (void)cudaStreamSynchronize(stream_.cuda_stream());
  }
}

void WorkerContext::assert_owner() const {
  if (std::this_thread::get_id() != owner_) {
    throw std::logic_error("GPU worker used from a different host thread");
  }
  int current_device = -1;
  check_cuda(cudaGetDevice(&current_device), "cudaGetDevice(worker)");
  if (current_device != device_id_) {
    throw std::logic_error("GPU worker host thread changed CUDA device");
  }
}

Stream &WorkerContext::stream() {
  assert_owner();
  return stream_;
}

PhantomCKKSEncoder &WorkerContext::encoder() {
  assert_owner();
  return *encoder_;
}

const PhantomContext &WorkerContext::context() const noexcept { return *context_; }

int WorkerContext::device_id() const noexcept { return device_id_; }

void WorkerContext::synchronize() {
  assert_owner();
  stream_.synchronize();
}

} // namespace he::gpu::parallel
