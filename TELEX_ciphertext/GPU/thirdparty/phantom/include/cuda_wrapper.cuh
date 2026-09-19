#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

#define PHANTOM_CHECK_CUDA(val) check((val), #val, __FILE__, __LINE__)
#define PHANTOM_CHECK_CUDA_LAST() checkLast(__FILE__, __LINE__)

template <typename T>
inline void check(T err, const char *const func, const char *const file,
                  const int line)
{
    if (err != cudaSuccess)
    {
        std::cerr << std::endl
                  << "CUDA Runtime Error at: " << file << ":" << line
                  << std::endl;
        std::cerr << cudaGetErrorString(err) << " " << func
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

inline void checkLast(const char *const file, const int line)
{
    cudaError_t err{cudaGetLastError()};
    if (err != cudaSuccess)
    {
        std::cerr << "CUDA Runtime Error at: " << file << ":" << line
                  << std::endl;
        std::cerr << cudaGetErrorString(err) << std::endl;
        std::exit(EXIT_FAILURE);
    }
}

namespace phantom::util
{

    inline int current_cuda_device()
    {
        int device = -1;
        PHANTOM_CHECK_CUDA(cudaGetDevice(&device));
        return device;
    }

    // CUDA streams, async allocations, and async frees are all scoped to the
    // device that was current when they were created. Preserve the caller's
    // device while making that ownership explicit for every RAII operation.
    class cuda_device_guard final
    {
    public:
        explicit cuda_device_guard(int device_id) : previous_device_(current_cuda_device())
        {
            if (previous_device_ != device_id)
            {
                PHANTOM_CHECK_CUDA(cudaSetDevice(device_id));
                switched_ = true;
            }
        }

        ~cuda_device_guard() noexcept
        {
            if (!switched_)
            {
                return;
            }
            const auto status = cudaSetDevice(previous_device_);
            if (status != cudaSuccess)
            {
                std::cerr << "Error restoring CUDA device " << previous_device_
                          << ": " << cudaGetErrorString(status) << std::endl;
            }
        }

        cuda_device_guard(const cuda_device_guard &) = delete;
        cuda_device_guard &operator=(const cuda_device_guard &) = delete;

    private:
        int previous_device_ = -1;
        bool switched_ = false;
    };

    class cuda_stream_wrapper
    {
    public:
        cuda_stream_wrapper() : cuda_stream_wrapper(current_cuda_device())
        {
        }

        explicit cuda_stream_wrapper(int device_id) : device_id_(device_id)
        {
            cuda_device_guard guard(device_id_);
            PHANTOM_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }

        ~cuda_stream_wrapper() noexcept
        {
            if (stream == nullptr)
            {
                return;
            }
            cuda_device_guard guard(device_id_);
            const auto status = cudaStreamDestroy(stream);
            if (status != cudaSuccess)
            {
                std::cerr << "Error destroying CUDA stream " << stream
                          << " on device " << device_id_ << ": "
                          << cudaGetErrorString(status) << std::endl;
            }
        }

        cuda_stream_wrapper(const cuda_stream_wrapper &) = delete;
        cuda_stream_wrapper &operator=(const cuda_stream_wrapper &) = delete;
        cuda_stream_wrapper(cuda_stream_wrapper &&) = delete;
        cuda_stream_wrapper &operator=(cuda_stream_wrapper &&) = delete;

        [[nodiscard]] auto &get_stream() const
        {
            return stream;
        }

        [[nodiscard]] int device_id() const noexcept
        {
            return device_id_;
        }

    private:
        cudaStream_t stream{};
        int device_id_ = -1;
    };

    template <class T>
    class cuda_auto_ptr
    {

    private:
        T *ptr_ = nullptr;
        size_t n_ = 0;
        cudaStream_t cudaStream_ = nullptr;
        int device_id_ = -1;

    public:
        cuda_auto_ptr() = default;

        explicit cuda_auto_ptr(T *ptr, size_t n, const cudaStream_t &stream)
            : cuda_auto_ptr(ptr, n, stream, current_cuda_device())
        {
        }

        explicit cuda_auto_ptr(T *ptr, size_t n, const cudaStream_t &stream, int device_id)
        {
            ptr_ = ptr;
            n_ = n;
            cudaStream_ = stream;
            device_id_ = device_id;
        }

        // copy constructor
        cuda_auto_ptr(const cuda_auto_ptr &obj)
        {
            this->n_ = obj.n_;
            this->cudaStream_ = obj.cudaStream_;
            this->device_id_ = obj.device_id_;
            if (obj.ptr_ == nullptr)
            {
                return;
            }
            cuda_device_guard guard(obj.device_id_);
            PHANTOM_CHECK_CUDA(cudaMallocAsync(&this->ptr_, obj.n_ * sizeof(T), obj.cudaStream_));
            PHANTOM_CHECK_CUDA(cudaMemcpyAsync(this->ptr_, obj.ptr_, obj.n_ * sizeof(T), cudaMemcpyDeviceToDevice,
                                               obj.cudaStream_));
        }

        // copy assignment
        cuda_auto_ptr &operator=(const cuda_auto_ptr &obj)
        {
            if (this == &obj)
            {
                return *this;
            }

            reset();

            this->n_ = obj.n_;
            this->cudaStream_ = obj.cudaStream_;
            this->device_id_ = obj.device_id_;
            if (obj.ptr_ == nullptr)
            {
                return *this;
            }
            cuda_device_guard guard(obj.device_id_);
            PHANTOM_CHECK_CUDA(cudaMallocAsync(&this->ptr_, obj.n_ * sizeof(T), obj.cudaStream_));
            PHANTOM_CHECK_CUDA(cudaMemcpyAsync(this->ptr_, obj.ptr_, obj.n_ * sizeof(T), cudaMemcpyDeviceToDevice,
                                               obj.cudaStream_));
            return *this;
        }

        // move constructor
        cuda_auto_ptr(cuda_auto_ptr &&dyingObj) noexcept
        {
            // share the underlying pointer
            this->ptr_ = dyingObj.ptr_;
            this->n_ = dyingObj.n_;
            this->cudaStream_ = dyingObj.cudaStream_;
            this->device_id_ = dyingObj.device_id_;

            // reset the dying object
            dyingObj.ptr_ = nullptr;
            dyingObj.n_ = 0;
            dyingObj.cudaStream_ = nullptr;
            dyingObj.device_id_ = -1;
        }

        // move assignment
        cuda_auto_ptr &operator=(cuda_auto_ptr &&dyingObj) noexcept
        {
            if (this == &dyingObj)
            {
                return *this;
            }

            reset();

            this->ptr_ = dyingObj.ptr_;
            this->n_ = dyingObj.n_;
            this->cudaStream_ = dyingObj.cudaStream_;
            this->device_id_ = dyingObj.device_id_;

            // reset the dying object
            dyingObj.ptr_ = nullptr;
            dyingObj.n_ = 0;
            dyingObj.cudaStream_ = nullptr;
            dyingObj.device_id_ = -1;

            return *this;
        }

        ~cuda_auto_ptr() // destructor
        {
            reset();
        }

        T *get() const
        {
            return this->ptr_;
        }

        T *operator->() const
        {
            return this->ptr_;
        }

        T &operator*() const
        {
            return this->ptr_;
        }

        [[nodiscard]] auto &get_n() const
        {
            return this->n_;
        }

        [[nodiscard]] auto &get_stream() const
        {
            return this->cudaStream_;
        }

        [[nodiscard]] int get_device() const noexcept
        {
            return this->device_id_;
        }

        void reset()
        {
            if (ptr_ == nullptr)
            {
                return;
            }
            cuda_device_guard guard(device_id_);
            auto err = cudaFreeAsync(ptr_, cudaStream_);
            if (err != cudaSuccess)
            {
                std::cerr << "Error freeing " << n_ << " * " << sizeof(T) << " bytes at " << ptr_
                          << " on stream " << cudaStream_ << std::endl;
                std::cerr << "Error code: " << cudaGetErrorString(err) << std::endl;
            }
            n_ = 0;
            cudaStream_ = nullptr;
            ptr_ = nullptr;
            device_id_ = -1;
        }
    };

    template <class T>
    cuda_auto_ptr<T> make_cuda_auto_ptr(size_t n, const cudaStream_t &stream)
    {
        const int device_id = current_cuda_device();
        cuda_device_guard guard(device_id);
        T *ptr;
        PHANTOM_CHECK_CUDA(cudaMallocAsync(&ptr, n * sizeof(T), stream));
        return cuda_auto_ptr<T>(ptr, n, stream, device_id);
    }

    class CUDATimer
    {
    public:
        explicit CUDATimer(std::string func_name, const phantom::util::cuda_stream_wrapper &stream_wrapper) : func_name_(std::move(func_name)), device_id_(stream_wrapper.device_id())
        {
            cuda_device_guard guard(device_id_);
            stream_ = stream_wrapper.get_stream();
            cudaEventCreate(&start_event_);
            cudaEventCreate(&stop_event_);
        }

        ~CUDATimer()
        {
            cuda_device_guard guard(device_id_);
            cudaEventDestroy(start_event_);
            cudaEventDestroy(stop_event_);
            auto n_trials = time_.size();
            auto mean_time = mean(time_);
            auto min_time = min(time_);
            auto median_time = median(time_);
            auto stddev = std_dev(time_);
            std::cout << func_name_ << ","
                      << n_trials << ","
                      << median_time << ","
                      << mean_time << std::endl;
        }

        inline void start() const
        {
            cuda_device_guard guard(device_id_);
            cudaEventRecord(start_event_, stream_);
        }

        inline void stop()
        {
            cuda_device_guard guard(device_id_);
            cudaEventRecord(stop_event_, stream_);
            cudaEventSynchronize(stop_event_);
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start_event_, stop_event_);
            time_.push_back(milliseconds);
        }

    private:
        std::string func_name_;
        cudaStream_t stream_;
        int device_id_ = -1;
        cudaEvent_t start_event_{}, stop_event_{};
        std::vector<float> time_;

        static float mean(std::vector<float> const &v)
        {
            if (v.empty())
                return 0;

            auto const count = static_cast<float>(v.size());
            return std::reduce(v.begin(), v.end()) / count * 1000;
        }

        static float median(std::vector<float> v)
        {
            size_t size = v.size();

            if (size == 0)
                return 0;

            sort(v.begin(), v.end());
            return v[size / 2] * 1000;
        }

        static float min(std::vector<float> v)
        {
            size_t size = v.size();

            if (size == 0)
                return 0;

            sort(v.begin(), v.end());
            return v.front() * 1000;
        }

        static float max(std::vector<float> v)
        {
            size_t size = v.size();

            if (size == 0)
                return 0;

            sort(v.begin(), v.end());
            return v.back() * 1000;
        }

        static double std_dev(std::vector<float> const &v)
        {
            if (v.empty())
                return 0;

            auto const count = static_cast<float>(v.size());
            float mean = std::reduce(v.begin(), v.end()) / count;

            std::vector<double> diff(v.size());

            std::transform(v.begin(), v.end(), diff.begin(), [mean](double x)
                           { return x - mean; });
            double sq_sum = std::inner_product(diff.begin(), diff.end(), diff.begin(), 0.0);
            return std::sqrt(sq_sum / count);
        }
    };

}
