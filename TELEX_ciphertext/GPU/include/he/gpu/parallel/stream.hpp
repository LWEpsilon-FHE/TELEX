#pragma once

#include <memory>
#include <thread>

#include <cuda_runtime_api.h>

class PhantomCKKSEncoder;
class PhantomContext;

namespace phantom::util {
class cuda_stream_wrapper;
}

namespace he::gpu::parallel {

class Stream final {
public:
  explicit Stream(int device_id = 0);
  ~Stream();

  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  Stream(Stream &&) = delete;
  Stream &operator=(Stream &&) = delete;

  [[nodiscard]] phantom::util::cuda_stream_wrapper &native() noexcept;
  [[nodiscard]] const phantom::util::cuda_stream_wrapper &native() const noexcept;
  [[nodiscard]] cudaStream_t cuda_stream() const noexcept;
  [[nodiscard]] int device_id() const noexcept;
  void synchronize() const;

private:
  std::unique_ptr<phantom::util::cuda_stream_wrapper> stream_;
};

class WorkerContext final {
public:
  explicit WorkerContext(const PhantomContext &context, int device_id = 0);
  ~WorkerContext();

  WorkerContext(const WorkerContext &) = delete;
  WorkerContext &operator=(const WorkerContext &) = delete;
  WorkerContext(WorkerContext &&) = delete;
  WorkerContext &operator=(WorkerContext &&) = delete;

  [[nodiscard]] Stream &stream();
  [[nodiscard]] PhantomCKKSEncoder &encoder();
  [[nodiscard]] const PhantomContext &context() const noexcept;
  [[nodiscard]] int device_id() const noexcept;
  void synchronize();
  void assert_owner() const;

private:
  const PhantomContext *context_;
  Stream stream_;
  std::unique_ptr<PhantomCKKSEncoder> encoder_;
  int device_id_;
  std::thread::id owner_;
};

} // namespace he::gpu::parallel
