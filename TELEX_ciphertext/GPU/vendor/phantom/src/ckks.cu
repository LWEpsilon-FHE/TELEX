#include "ckks.h"
#include "fft.h"

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>

using namespace std;
using namespace phantom;
using namespace phantom::util;
using namespace phantom::arith;

namespace {

std::atomic<std::uint64_t> ckks_encode_timing_clients{0};
std::atomic<std::uint64_t> ckks_encode_timing_calls{0};
std::atomic<std::uint64_t> ckks_encode_timing_nanoseconds{0};

void check_timing_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

} // namespace

namespace phantom::instrumentation {

void acquire_ckks_encode_timing() noexcept {
    ckks_encode_timing_clients.fetch_add(1, std::memory_order_relaxed);
}

void release_ckks_encode_timing() noexcept {
    const auto previous =
        ckks_encode_timing_clients.fetch_sub(1, std::memory_order_relaxed);
    if (previous == 0) {
        ckks_encode_timing_clients.store(0, std::memory_order_relaxed);
    }
}

void reset_ckks_encode_timing() noexcept {
    ckks_encode_timing_calls.store(0, std::memory_order_relaxed);
    ckks_encode_timing_nanoseconds.store(0, std::memory_order_relaxed);
}

CkksEncodeTimingSnapshot ckks_encode_timing() noexcept {
    return CkksEncodeTimingSnapshot{
        ckks_encode_timing_calls.load(std::memory_order_relaxed),
        ckks_encode_timing_nanoseconds.load(std::memory_order_relaxed)};
}

ScopedCkksEncodeTiming::ScopedCkksEncodeTiming(cudaStream_t stream)
    : stream_(stream) {
    if (ckks_encode_timing_clients.load(std::memory_order_relaxed) == 0) {
        return;
    }
    check_timing_cuda(cudaStreamSynchronize(stream_),
                      "cudaStreamSynchronize(before CKKS encode)");
    start_ = Clock::now();
    active_ = true;
}

ScopedCkksEncodeTiming::~ScopedCkksEncodeTiming() noexcept {
    if (!active_) {
        return;
    }
    try {
        finish();
    } catch (...) {
    }
}

void ScopedCkksEncodeTiming::finish() {
    if (!active_) {
        return;
    }
    const auto status = cudaStreamSynchronize(stream_);
    const auto end = Clock::now();
    active_ = false;
    check_timing_cuda(status, "cudaStreamSynchronize(after CKKS encode)");
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        end - start_);
    ckks_encode_timing_nanoseconds.fetch_add(
        static_cast<std::uint64_t>(elapsed.count()),
        std::memory_order_relaxed);
    ckks_encode_timing_calls.fetch_add(1, std::memory_order_relaxed);
}

} // namespace phantom::instrumentation

__global__ void bit_reverse_and_zero_padding(cuDoubleComplex *dst, cuDoubleComplex *src,
                                             uint64_t in_size, uint32_t slots,
                                             uint32_t logn) {
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
         tid < slots;
         tid += blockDim.x * gridDim.x) {
        if (tid < uint32_t(in_size)) {
            dst[reverse_bits_uint32(tid, logn)] = src[tid];
        } else {
            dst[reverse_bits_uint32(tid, logn)] = (cuDoubleComplex) {0.0, 0.0};
        }
    }
}

__global__ void bit_reverse(cuDoubleComplex *dst, cuDoubleComplex *src,
                            uint32_t slots, uint32_t logn) {
    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
         tid < slots;
         tid += blockDim.x * gridDim.x) {
        dst[reverse_bits_uint32(tid, logn)] = src[tid];
    }
}

PhantomCKKSEncoder::PhantomCKKSEncoder(const PhantomContext &context) {
    const auto &s = global_variables::default_stream->get_stream();

    auto &context_data = context.get_context_data(first_chain_index_);
    auto &parms = context_data.parms();
    std::size_t coeff_count = parms.poly_modulus_degree();

    if (parms.scheme() != scheme_type::ckks) {
        throw std::invalid_argument("unsupported scheme");
    }
    slots_ = coeff_count >> 1;

    auto specified_sparse_slots = context_data.parms().sparse_slots();
    if (specified_sparse_slots) {
        decoding_sparse_slots_ = specified_sparse_slots;
    }

    uint32_t m = coeff_count << 1;
    uint32_t slots_half = slots_ >> 1;
    gpu_ckks_msg_vec_ = std::make_unique<DCKKSEncoderInfo>(coeff_count, s);

    // Upstream used reserve followed by operator[], which writes outside the
    // vector's size. Keep this overlay until Phantom ships the resize fix.
    root_powers_.resize(m);
    rotation_group_.resize(slots_half);

    uint32_t gen = 5;
    uint32_t pos = 1;
    for (size_t i = 0; i < slots_half; i++) {
        rotation_group_[i] = pos;
        pos *= gen;
        pos &= (m - 1);
    }

    if (m >= 8) {
        complex_roots_ = std::make_unique<util::ComplexRoots>(
            util::ComplexRoots(static_cast<size_t>(m)));
        for (size_t i = 0; i < m; i++) {
            root_powers_[i] = complex_roots_->get_root(i);
        }
    } else if (m == 4) {
        root_powers_[0] = {1, 0};
        root_powers_[1] = {0, 1};
        root_powers_[2] = {-1, 0};
        root_powers_[3] = {0, -1};
    }

    cudaMemcpyAsync(gpu_ckks_msg_vec_->twiddle(), root_powers_.data(),
                    m * sizeof(cuDoubleComplex), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(gpu_ckks_msg_vec_->mul_group(), rotation_group_.data(),
                    slots_half * sizeof(uint32_t), cudaMemcpyHostToDevice, s);
}

void PhantomCKKSEncoder::encode_internal(const PhantomContext &context,
                                         const cuDoubleComplex *values,
                                         size_t values_size, size_t chain_index,
                                         double scale,
                                         PhantomPlaintext &destination,
                                         const cudaStream_t &stream) {
    auto &context_data = context.get_context_data(chain_index);
    auto &parms = context_data.parms();
    auto &coeff_modulus = parms.coeff_modulus();
    auto &rns_tool = context_data.gpu_rns_tool();
    std::size_t coeff_modulus_size = coeff_modulus.size();

    if (!values && values_size > 0) {
        throw std::invalid_argument("values cannot be null");
    }
    if (values_size > slots_) {
        throw std::invalid_argument("values_size is too large");
    }
    if (scale <= 0 ||
        (static_cast<int>(log2(scale)) + 1 >=
         context_data.total_coeff_modulus_bit_count())) {
        throw std::invalid_argument("scale out of bounds");
    }

    if (sparse_slots_ == 0) {
        uint32_t log_sparse_slots = ceil(log2(values_size));
        sparse_slots_ = 1 << log_sparse_slots;
    }
    if (sparse_slots_ < 2) {
        throw std::invalid_argument("single value encoding is not available");
    }

    gpu_ckks_msg_vec_->set_sparse_slots(sparse_slots_);
    PHANTOM_CHECK_CUDA(cudaMemsetAsync(gpu_ckks_msg_vec_->in(), 0,
                                      slots_ * sizeof(cuDoubleComplex), stream));
    auto temp = make_cuda_auto_ptr<cuDoubleComplex>(values_size, stream);
    PHANTOM_CHECK_CUDA(cudaMemsetAsync(temp.get(), 0,
                                      values_size * sizeof(cuDoubleComplex), stream));
    PHANTOM_CHECK_CUDA(cudaMemcpyAsync(temp.get(), values,
                                      sizeof(cuDoubleComplex) * values_size,
                                      cudaMemcpyHostToDevice, stream));

    uint32_t log_sparse_n = log2(sparse_slots_);
    // Upstream performed integer division before ceil, yielding a zero-grid
    // launch for sparse slot counts below blockDimGlb.x.
    uint64_t gridDimGlb =
        (static_cast<uint64_t>(sparse_slots_) + blockDimGlb.x - 1) /
        blockDimGlb.x;
    bit_reverse_and_zero_padding<<<gridDimGlb, blockDimGlb, 0, stream>>>(
        gpu_ckks_msg_vec_->in(), temp.get(), values_size, sparse_slots_,
        log_sparse_n);

    double fix = scale / static_cast<double>(sparse_slots_);
    special_fft_backward(*gpu_ckks_msg_vec_, fix, stream);

    vector<cuDoubleComplex> temp2(sparse_slots_);
    PHANTOM_CHECK_CUDA(cudaMemcpyAsync(temp2.data(), gpu_ckks_msg_vec_->in(),
                                      sparse_slots_ * sizeof(cuDoubleComplex),
                                      cudaMemcpyDeviceToHost, stream));
    cudaStreamSynchronize(stream);

    double max_coeff = 0;
    for (std::size_t i = 0; i < sparse_slots_; i++) {
        max_coeff = std::max(max_coeff, std::fabs(temp2[i].x));
    }
    for (std::size_t i = 0; i < sparse_slots_; i++) {
        max_coeff = std::max(max_coeff, std::fabs(temp2[i].y));
    }
    int max_coeff_bit_count = static_cast<int>(
        std::ceil(std::log2(std::max(max_coeff, 1.0)))) + 1;
    if (max_coeff_bit_count >= context_data.total_coeff_modulus_bit_count()) {
        throw std::invalid_argument("encoded values are too large");
    }

    rns_tool.base_Ql().decompose_array(
        destination.data(), gpu_ckks_msg_vec_->in(), sparse_slots_ << 1,
        static_cast<uint32_t>(slots_) / sparse_slots_, max_coeff_bit_count,
        stream);
    nwt_2d_radix8_forward_inplace(destination.data(), context.gpu_rns_tables(),
                                  coeff_modulus_size, 0, stream);

    destination.chain_index_ = chain_index;
    destination.parms_id_ = parms.parms_id();
    // Phantom's public encode wrapper allocates for the key-level modulus
    // count.  At a lower chain index only the active Q_l limbs are populated;
    // keep the plaintext metadata consistent with that active level so
    // evaluator validation and stream-aware copies use the right extent.
    destination.poly_modulus_degree_ = parms.poly_modulus_degree();
    destination.coeff_modulus_size_ = coeff_modulus_size;
    destination.scale_ = scale;
}

void PhantomCKKSEncoder::decode_internal(const PhantomContext &context,
                                         const PhantomPlaintext &plain,
                                         cuDoubleComplex *destination,
                                         const cudaStream_t &stream) {
    if (!destination) {
        throw std::invalid_argument("destination cannot be null");
    }

    auto &context_data = context.get_context_data(plain.chain_index_);
    auto &parms = context_data.parms();
    auto &coeff_modulus = parms.coeff_modulus();
    auto &rns_tool = context_data.gpu_rns_tool();
    const size_t coeff_modulus_size = coeff_modulus.size();
    const size_t coeff_count = parms.poly_modulus_degree();
    const size_t rns_poly_uint64_count = coeff_count * coeff_modulus_size;

    if (plain.scale() <= 0 ||
        (static_cast<int>(log2(plain.scale())) >=
         context_data.total_coeff_modulus_bit_count())) {
        throw std::invalid_argument("scale out of bounds");
    }

    auto upper_half_threshold = context_data.upper_half_threshold();
    int logn = arith::get_power_of_two(coeff_count);
    auto gpu_upper_half_threshold =
        make_cuda_auto_ptr<uint64_t>(upper_half_threshold.size(), stream);
    cudaMemcpyAsync(gpu_upper_half_threshold.get(), upper_half_threshold.data(),
                    upper_half_threshold.size() * sizeof(uint64_t),
                    cudaMemcpyHostToDevice, stream);

    gpu_ckks_msg_vec_->set_sparse_slots(sparse_slots_);
    cudaMemsetAsync(gpu_ckks_msg_vec_->in(), 0,
                    slots_ * sizeof(cuDoubleComplex), stream);

    if ((logn < 0) || (coeff_count < POLY_MOD_DEGREE_MIN) ||
        (coeff_count > POLY_MOD_DEGREE_MAX)) {
        throw std::logic_error("invalid parameters");
    }

    double inv_scale = double(1.0) / plain.scale();
    auto plain_copy =
        make_cuda_auto_ptr<uint64_t>(rns_poly_uint64_count, stream);
    cudaMemcpyAsync(plain_copy.get(), plain.data(),
                    rns_poly_uint64_count * sizeof(uint64_t),
                    cudaMemcpyDeviceToDevice, stream);

    nwt_2d_radix8_backward_inplace(plain_copy.get(), context.gpu_rns_tables(),
                                   coeff_modulus_size, 0, stream);
    // TELEX keeps encode/decode packing fixed per worker. Phantom's split
    // compose path is required for stable reconstruction after a modulus drop
    // at full packing. Its extra zero-fill kernel, however, indexes a
    // full-degree range in a sparse-sized temporary whenever
    // decoding_sparse_ratio is greater than one. Equal encode/decode slot
    // counts do not imply that ratio is one (for example, N=32768 with 128
    // configured slots has ratio 128), so use the split path only for genuine
    // full packing and retain the safe combined kernel for sparse packing.
    if (decoding_sparse_slots_ != 0 &&
        decoding_sparse_slots_ != sparse_slots_) {
        throw std::invalid_argument(
            "different encode/decode sparse slot counts are unsupported");
    }
    if (decoding_sparse_slots_ == slots_) {
        rns_tool.base_Ql().compose_array(
            gpu_ckks_msg_vec().in(), plain_copy.get(),
            gpu_upper_half_threshold.get(), inv_scale, coeff_count,
            sparse_slots_ << 1, slots_ / sparse_slots_,
            slots_ / decoding_sparse_slots_, stream);
    } else {
        rns_tool.base_Ql().compose_array(
            gpu_ckks_msg_vec().in(), plain_copy.get(),
            gpu_upper_half_threshold.get(), inv_scale, coeff_count,
            sparse_slots_ << 1, slots_ / sparse_slots_, stream);
    }

    special_fft_forward(*gpu_ckks_msg_vec_, stream);

    auto out = make_cuda_auto_ptr<cuDoubleComplex>(sparse_slots_, stream);
    uint32_t log_sparse_n = log2(sparse_slots_);
    size_t gridDimGlb =
        (static_cast<size_t>(sparse_slots_) + blockDimGlb.x - 1) /
        blockDimGlb.x;
    bit_reverse<<<gridDimGlb, blockDimGlb, 0, stream>>>(
        out.get(), gpu_ckks_msg_vec_->in(), sparse_slots_, log_sparse_n);

    if (decoding_sparse_slots_) {
        cudaMemcpyAsync(destination, out.get(),
                        decoding_sparse_slots_ * sizeof(cuDoubleComplex),
                        cudaMemcpyDeviceToHost, stream);
    } else {
        cudaMemcpyAsync(destination, out.get(),
                        sparse_slots_ * sizeof(cuDoubleComplex),
                        cudaMemcpyDeviceToHost, stream);
    }
    cudaStreamSynchronize(stream);
}
