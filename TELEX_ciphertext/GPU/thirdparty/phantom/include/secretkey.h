#pragma once
#include <cstdint>
#include <fstream>

#include "context.cuh"

#include "plaintext.h"
#include "ciphertext.h"
#include "prng.cuh"

class PhantomSecretKey;

class PhantomPublicKey;

class PhantomKSwitchKey;

class PhantomRelinKey;

class PhantomGaloisKey;

bool phantom_host_key_storage_enabled();

class PhantomPublicKey {

    friend class PhantomSecretKey;

private:

    bool gen_flag_ = false;
    PhantomCiphertext pk_;
    phantom::util::cuda_auto_ptr<uint8_t> prng_seed_a_; // for compress pk

    /** Encrypt zero using the public key, internal function, no modulus switch here.
     * @param[in] context PhantomContext
     * @param[inout] cipher The generated ciphertext
     * @param[in] chain_index The id of the corresponding context data
     * @param[in] is_ntt_form Whether the ciphertext should be in NTT form
     */
    void encrypt_zero_asymmetric_internal_internal(const PhantomContext &context, PhantomCiphertext &cipher,
                                                   size_t chain_index,
                                                   bool is_ntt_form, const cudaStream_t &stream) const;

public:

    /** Encrypt zero using the public key, and perform the model switch is necessary
     * @brief pk [pk0, pk1], ternary variable u, cbd (gauss) noise e0, e1, return [pk0*u+e0, pk1*u+e1]
     * @param[in] context PhantomContext
     * @param[inout] cipher The generated ciphertext
     * @param[in] chain_index The id of the corresponding context data
     */
    void encrypt_zero_asymmetric_internal(const PhantomContext &context, PhantomCiphertext &cipher,
                                          size_t chain_index, const cudaStream_t &stream) const;

public:

    PhantomPublicKey() = default;

    PhantomPublicKey(const PhantomPublicKey &) = delete;

    PhantomPublicKey &operator=(const PhantomPublicKey &) = delete;

    PhantomPublicKey(PhantomPublicKey &&) = default;

    PhantomPublicKey &operator=(PhantomPublicKey &&) = default;

    ~PhantomPublicKey() = default;

    // Local ownership observability used by the multi-device Runtime.
    // A generated public key owns both the encrypted-zero body and its
    // compression seed on one CUDA device.
    [[nodiscard]] bool generated() const noexcept {
        return gen_flag_;
    }

    [[nodiscard]] const phantom::parms_id_type &parms_id() const noexcept {
        return pk_.parms_id();
    }

    [[nodiscard]] int allocation_device() const noexcept {
        const auto &body = pk_.data_ptr();
        if (!gen_flag_ || body.get() == nullptr || prng_seed_a_.get() == nullptr) {
            return -1;
        }
        const int device = body.get_device();
        return device >= 0 && prng_seed_a_.get_device() == device ? device : -1;
    }

    /** asymmetric encryption.
     * @brief: asymmetric encryption requires modulus switching.
     * @param[in] context PhantomContext
     * @param[in] plain The data to be encrypted
     * @param[out] cipher The generated ciphertext
     */
    void encrypt_asymmetric(const PhantomContext &context, const PhantomPlaintext &plain, PhantomCiphertext &cipher,
                            const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

    // for python wrapper

    inline PhantomCiphertext encrypt_asymmetric(const PhantomContext &context, const PhantomPlaintext &plain,
                                                const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
        PhantomCiphertext cipher;
        encrypt_asymmetric(context, plain, cipher, stream_wrapper);
        return cipher;
    }
};

/** PhantomRelinKey contains the relinear key in RNS and NTT form
 * gen_flag denotes whether the secret key has been generated.
 */
class PhantomRelinKey {

    friend class PhantomSecretKey;

private:

    bool gen_flag_ = false;

    std::vector<phantom::util::cuda_auto_ptr<uint64_t>> public_keys_;
    phantom::util::cuda_auto_ptr<uint64_t *> public_keys_ptr_;
    std::vector<std::vector<uint64_t>> host_keys_;
    int host_device_ = -1;

public:

    PhantomRelinKey() = default;

    PhantomRelinKey(const PhantomRelinKey &) = delete;

    PhantomRelinKey &operator=(const PhantomRelinKey &) = delete;

    PhantomRelinKey(PhantomRelinKey &&) = default;

    PhantomRelinKey &operator=(PhantomRelinKey &&) = default;

    ~PhantomRelinKey() = default;

    [[nodiscard]] inline auto public_keys_ptr() const {
        return public_keys_ptr_.get();
    }

    void offload_to_host();
    [[nodiscard]] bool host_backed() const noexcept { return !host_keys_.empty(); }
    [[nodiscard]] std::size_t host_storage_bytes() const noexcept;
    [[nodiscard]] PhantomRelinKey stage_to_device(const cudaStream_t &stream) const;

    // Galois keys contain PhantomRelinKey entries whose historical
    // gen_flag_ is not set by create_galois_keys(). Treat the actual backing
    // allocations as the source of truth instead of relying on that flag.
    [[nodiscard]] bool has_backing_key() const noexcept {
        return allocation_device() >= 0;
    }

    [[nodiscard]] int allocation_device() const noexcept {
        if (host_backed()) {
            return host_device_;
        }
        if (public_keys_.empty() || public_keys_ptr_.get() == nullptr) {
            return -1;
        }
        const int device = public_keys_ptr_.get_device();
        if (device < 0) {
            return -1;
        }
        for (const auto &key : public_keys_) {
            if (key.get() == nullptr || key.get_device() != device) {
                return -1;
            }
        }
        return device;
    }

    // 2025.10.14 modified
    phantom::parms_id_type parms_id_ = phantom::parms_id_zero;

    [[nodiscard]] inline auto &parms_id() const {
        return parms_id_;
    }
};

// Each host-backed key has an independent consumer-stream replica. Finishing
// its use before freeing bounds device residency to one key per caller.
class PhantomRelinKeyDeviceView {
public:
    PhantomRelinKeyDeviceView(const PhantomRelinKey &key, const cudaStream_t &stream)
        : key_(&key), stream_(stream), staged_(key.host_backed()) {
        if (staged_) {
            resident_ = key.stage_to_device(stream);
            key_ = &resident_;
        }
    }
    ~PhantomRelinKeyDeviceView() {
        if (staged_) {
            PHANTOM_CHECK_CUDA(cudaStreamSynchronize(stream_));
        }
    }
    PhantomRelinKeyDeviceView(const PhantomRelinKeyDeviceView &) = delete;
    PhantomRelinKeyDeviceView &operator=(const PhantomRelinKeyDeviceView &) = delete;
    [[nodiscard]] auto public_keys_ptr() const { return key_->public_keys_ptr(); }
private:
    PhantomRelinKey resident_;
    const PhantomRelinKey *key_;
    cudaStream_t stream_;
    bool staged_;
};

// 2025.10.15 modified
/** PhantomKSwitchKey contains the key switch key in RNS and NTT form
 * gen_flag denotes whether the secret key has been generated.
 */
class PhantomKSwitchKey {

    friend class PhantomSecretKey;

private:

    bool gen_flag_ = false;

    std::vector<phantom::util::cuda_auto_ptr<uint64_t>> public_keys_;
    phantom::util::cuda_auto_ptr<uint64_t *> public_keys_ptr_;

public:

    PhantomKSwitchKey() = default;

    PhantomKSwitchKey(const PhantomKSwitchKey &) = delete;

    PhantomKSwitchKey &operator=(const PhantomKSwitchKey &) = delete;

    PhantomKSwitchKey(PhantomKSwitchKey &&) = default;

    PhantomKSwitchKey &operator=(PhantomKSwitchKey &&) = default;

    ~PhantomKSwitchKey() = default;

    [[nodiscard]] inline auto public_keys_ptr() const {
        return public_keys_ptr_.get();
    }

    // 2025.10.14 modified
    phantom::parms_id_type parms_id_ = phantom::parms_id_zero;

    [[nodiscard]] inline auto &parms_id() const {
        return parms_id_;
    }
};

/** PhantomGaloisKey stores Galois keys.
 * gen_flag denotes whether the Galois key has been generated.
 */
class PhantomGaloisKey {

    friend class PhantomSecretKey;

private:

    bool gen_flag_ = false;
    phantom::parms_id_type parms_id_ = phantom::parms_id_zero;
    std::vector<PhantomRelinKey> relin_keys_;
    // Exact element order used to generate relin_keys_. Phantom's evaluator
    // indexes the keys through the context table, so retaining this metadata
    // is required to reject a same-sized key from a different table.
    std::vector<std::uint32_t> galois_elts_;

public:

    PhantomGaloisKey() = default;

    PhantomGaloisKey(const PhantomGaloisKey &) = delete;

    PhantomGaloisKey &operator=(const PhantomGaloisKey &) = delete;

    PhantomGaloisKey(PhantomGaloisKey &&) = default;

    PhantomGaloisKey &operator=(PhantomGaloisKey &&) = default;

    ~PhantomGaloisKey() = default;

    [[nodiscard]] auto &get_relin_keys(size_t index) const {
        return relin_keys_.at(index);
    }

    [[nodiscard]] bool generated() const noexcept {
        return gen_flag_;
    }

    [[nodiscard]] const phantom::parms_id_type &parms_id() const noexcept {
        return parms_id_;
    }

    [[nodiscard]] std::size_t key_count() const noexcept {
        return relin_keys_.size();
    }

    void offload_to_host() {
        for (auto &key : relin_keys_) {
            key.offload_to_host();
        }
    }

    [[nodiscard]] std::size_t host_storage_bytes() const noexcept {
        std::size_t bytes = 0;
        for (const auto &key : relin_keys_) {
            bytes += key.host_storage_bytes();
        }
        return bytes;
    }

    [[nodiscard]] const std::vector<std::uint32_t> &galois_elements()
        const noexcept {
        return galois_elts_;
    }

    [[nodiscard]] bool has_key(std::size_t index) const noexcept {
        return index < relin_keys_.size() &&
               relin_keys_[index].has_backing_key();
    }

    [[nodiscard]] int allocation_device() const noexcept {
        if (!gen_flag_ || relin_keys_.empty()) {
            return -1;
        }
        const int device = relin_keys_.front().allocation_device();
        if (device < 0) {
            return -1;
        }
        for (const auto &key : relin_keys_) {
            if (key.allocation_device() != device) {
                return -1;
            }
        }
        return device;
    }
};

/** PhantomSecretKey contains the secret key in RNS and NTT form
 * gen_flag denotes whether the secret key has been generated.
 */
class PhantomSecretKey {

private:

    bool gen_flag_ = false;
    uint64_t chain_index_ = 0;
    uint64_t sk_max_power_ = 0; // the max power of secret key
    uint64_t poly_modulus_degree_ = 0;
    uint64_t coeff_modulus_size_ = 0;
    phantom::parms_id_type parms_id_ = phantom::parms_id_zero;

    phantom::util::cuda_auto_ptr<uint64_t> data_rns_;
    phantom::util::cuda_auto_ptr<uint64_t> secret_key_array_; // the powers of secret key

    [[nodiscard]] static int context_allocation_device(
        const PhantomContext &context) noexcept {
        const auto *pointer = context.gpu_rns_tables().modulus();
        if (pointer == nullptr) {
            return -1;
        }
        cudaPointerAttributes attributes{};
        if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess ||
            attributes.type != cudaMemoryTypeDevice) {
            return -1;
        }
        return attributes.device;
    }

    /** Generate the powers of secret key
     * @param[in] context PhantomContext
     * @param[in] max_power the mox power of secret key
     * @param[out] secret_key_array
     */
    void compute_secret_key_array(const PhantomContext &context, size_t max_power, const cudaStream_t &stream);

    void gen_secretkey(const PhantomContext &context, const cudaStream_t &stream);

    // 2025.10.14 modified
    /** Generate one public key for this secret key
     * Return PhantomPublicKey
     * @param[in] context PhantomContext
     * @param[inout] relin_key The generated relinear key
     * @throws std::invalid_argument if secret key or relinear key has not been inited
     */
    void gen_secretkey_with_zero(const PhantomContext &context, const int zero_threshold, const cudaStream_t &stream);

    // 2025.10.14 modified
    void load_secret_key_to_small(const PhantomContext &context, const std::vector<std::uint64_t> &src_array_data, const size_t small_degree, const cudaStream_t &stream);


    void
    bfv_decrypt(const PhantomContext &context, const PhantomCiphertext &encrypted, PhantomPlaintext &destination,
                const cudaStream_t &stream);

    void
    ckks_decrypt(const PhantomContext &context, const PhantomCiphertext &encrypted, PhantomPlaintext &destination,
                 const cudaStream_t &stream);
    // 2025.10.14 modified
    void
    ckks_decrypt(const PhantomContext &context, const PhantomCiphertext &encrypted, PhantomPlaintext &destination, const size_t small_degree,
                 const cudaStream_t &stream);

    void
    bgv_decrypt(const PhantomContext &context, const PhantomCiphertext &encrypted, PhantomPlaintext &destination,
                const cudaStream_t &stream);

public:

    explicit inline PhantomSecretKey(const PhantomContext &context) {
        gen_secretkey(context, phantom::util::global_variables::default_stream->get_stream());
        parms_id_ = context.get_context_data(0).parms().parms_id();
    }

    // 2025.10.14 modified
    explicit inline PhantomSecretKey(const PhantomContext &context, const int threshold) {
        gen_secretkey_with_zero(context, threshold, phantom::util::global_variables::default_stream->get_stream());
        parms_id_ = context.get_context_data(0).parms().parms_id();
    }

    void compute_ntt(const PhantomContext &context, const cudaStream_t &stream);

    // 2025.10.14 modified
    explicit inline PhantomSecretKey(const PhantomContext &context, const std::vector<std::uint64_t> &src_array_data, const size_t small_degree) {
        //[IMPT]this place cannot change to make sure key is right
        load_secret_key_to_small(context, src_array_data, small_degree, phantom::util::global_variables::default_stream->get_stream());
        cudaDeviceSynchronize();
        compute_ntt(context, phantom::util::global_variables::default_stream->get_stream());
        cudaDeviceSynchronize();
        parms_id_ = context.get_context_data(0).parms().parms_id();
    }

    void generate_one_kswitch_key(const PhantomContext &context, uint64_t *new_key, PhantomRelinKey &relin_key,
                                  const cudaStream_t &stream) const;

    void generate_one_kswitch_key(const PhantomContext &context, uint64_t *new_key,
                                                PhantomKSwitchKey &kswitch_key, const PhantomSecretKey &target_sk, const cudaStream_t &stream) const;

    PhantomSecretKey(const PhantomSecretKey &) = delete;

    PhantomSecretKey &operator=(const PhantomSecretKey &) = delete;

    PhantomSecretKey(PhantomSecretKey &&) = default;

    PhantomSecretKey &operator=(PhantomSecretKey &&) = default;

    ~PhantomSecretKey() = default;

    [[nodiscard]] PhantomPublicKey gen_publickey(const PhantomContext &context) const;

    [[nodiscard]] PhantomRelinKey gen_relinkey(const PhantomContext &context);

    [[nodiscard]] PhantomKSwitchKey gen_kswitchkey(const PhantomContext &context, const PhantomSecretKey &target_sk);

    [[nodiscard]] PhantomGaloisKey create_galois_keys(const PhantomContext &context) const;

    [[nodiscard]] PhantomGaloisKey create_galois_keys_from_elts(PhantomContext &context,const std::vector<uint32_t> &elts) const;

    [[nodiscard]] PhantomGaloisKey create_galois_keys_from_steps(PhantomContext &context, const std::vector<int> &steps) const;

    /** Encrypt zero using the secret key, the ciphertext is in NTT form
     * @param[in] context PhantomContext
     * @param[inout] cipher The generated ciphertext
     * @param[in] chain_index The index of the context data
     * @param[in] is_ntt_form Whether the ciphertext needs to be in NTT form
     */
    void encrypt_zero_symmetric(const PhantomContext &context, PhantomCiphertext &cipher, const uint8_t *prng_seed_a,
                                size_t chain_index, bool is_ntt_form, const cudaStream_t &stream) const;

    /** Symmetric encryption, the plaintext and ciphertext are in NTT form
     * @param[in] context PhantomContext
     * @param[in] plain The data to be encrypted
     * @param[out] cipher The generated ciphertext
     */
    void
    encrypt_symmetric(const PhantomContext &context, const PhantomPlaintext &plain, PhantomCiphertext &cipher,
                      const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) const;

    /** decryption
     * @param[in] context PhantomContext
     * @param[in] cipher The ciphertext to be decrypted
     * @param[out] plain The plaintext
     */
    void decrypt(const PhantomContext &context, const PhantomCiphertext &cipher, PhantomPlaintext &plain,
                 const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

    // 2025.10.14 modified
    void decrypt(const PhantomContext &context, const PhantomCiphertext &cipher, PhantomPlaintext &plain, const size_t small_degree,
                 const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

    // for python wrapper

    [[nodiscard]] inline PhantomCiphertext
    encrypt_symmetric(const PhantomContext &context, const PhantomPlaintext &plain,
                      const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) const {
        PhantomCiphertext cipher;
        encrypt_symmetric(context, plain, cipher, stream_wrapper);
        return cipher;
    }

    [[nodiscard]] inline PhantomPlaintext
    decrypt(const PhantomContext &context, const PhantomCiphertext &cipher,
            const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream) {
        PhantomPlaintext plain;
        decrypt(context, cipher, plain, stream_wrapper);
        return plain;
    }

    /**
    Computes the invariant noise budget (in bits) of a ciphertext. The
    invariant noise budget measures the amount of room there is for the noise
    to grow while ensuring correct decryptions. This function works only with
    the BFV scheme.
    * @param[in] context PhantomContext
    * @param[in] cipher The ciphertext to be decrypted
    */
    [[nodiscard]] int invariant_noise_budget(const PhantomContext &context, const PhantomCiphertext &cipher,
                                             const phantom::util::cuda_stream_wrapper &stream_wrapper = *phantom::util::global_variables::default_stream);

    // Newly added for debugging purposes
    inline void load_secret_key(const PhantomContext &context, std::ifstream &sk_in) {
      std::string line;
      size_t total_line_count = 0;

      auto new_sk_array_data = new uint64_t[context.coeff_mod_size_ * context.poly_degree_];

      while (std::getline(sk_in, line)) {
        uint64_t value = std::stoull(line);
        new_sk_array_data[total_line_count] = value;
        total_line_count++;
      }

      if (total_line_count != context.coeff_mod_size_ * context.poly_degree_) {
        throw std::invalid_argument("Invalid secret key input.");
      }

      cudaMemcpy(secret_key_array_.get(), new_sk_array_data, context.coeff_mod_size_ * context.poly_degree_ * sizeof(uint64_t), cudaMemcpyHostToDevice);
      delete[] new_sk_array_data;
      parms_id_ = context.get_context_data(0).parms().parms_id();
    }

    [[nodiscard]] inline auto secret_key_array() const {
        return secret_key_array_.get();
    }

    [[nodiscard]] int allocation_device() const noexcept {
        if (!gen_flag_ || secret_key_array_.get() == nullptr ||
            data_rns_.get() == nullptr) {
            return -1;
        }
        const int device = secret_key_array_.get_device();
        return device >= 0 && data_rns_.get_device() == device ? device : -1;
    }

    [[nodiscard]] const phantom::parms_id_type &parms_id() const noexcept {
        return parms_id_;
    }
};
