#pragma once

#include "telex/layer/target_model.hpp"

#include <phantom.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

class HostTailPager {
    struct CiphertextPage {
        phantom::parms_id_type parms_id{};
        std::size_t chain_index{}, size{}, degree{}, moduli{}, noise_scale_degree{};
        double scale{};
        std::uint64_t correction_factor{};
        bool ntt{}, asymmetric{};
        std::vector<std::uint64_t> data;

        void save(const PhantomCiphertext &source, he::gpu::parallel::WorkerContext &worker) {
            parms_id = source.parms_id();
            chain_index = source.chain_index();
            size = source.size();
            degree = source.poly_modulus_degree();
            moduli = source.coeff_modulus_size();
            noise_scale_degree = source.GetNoiseScaleDeg();
            scale = source.scale();
            correction_factor = source.correction_factor();
            ntt = source.is_ntt_form();
            asymmetric = source.is_asymmetric();
            data.resize(size * degree * moduli);
            PHANTOM_CHECK_CUDA(cudaStreamSynchronize(source.data_ptr().get_stream()));
            PHANTOM_CHECK_CUDA(cudaMemcpyAsync(data.data(), source.data(),
                data.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                worker.stream().cuda_stream()));
            worker.synchronize();
        }

        PhantomCiphertext restore(he::gpu::parallel::WorkerContext &worker) const {
            PhantomCiphertext result;
            result.reinit_like(size, moduli, degree, worker.stream().cuda_stream());
            result.set_parms_id(parms_id);
            result.set_chain_index(chain_index);
            result.SetNoiseScaleDeg(noise_scale_degree);
            result.set_scale(scale);
            result.set_correction_factor(correction_factor);
            result.set_ntt_form(ntt);
            result.set_asymmetric(asymmetric);
            PHANTOM_CHECK_CUDA(cudaMemcpyAsync(result.data(), data.data(),
                data.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice,
                worker.stream().cuda_stream()));
            worker.synchronize();
            return result;
        }
    };

    struct TokenPage {
        std::size_t position{};
        std::vector<CiphertextPage> key, value;
    };

public:
    HostTailPager(he::gpu::Runtime &runtime, std::size_t layers)
        : runtime_(runtime), pages_(layers) {
        pager_.load = [this](const auto &invocation, std::size_t expected_tokens) {
            const auto &page = pages_.at(invocation.layer);
            if (page.size() != expected_tokens)
                throw std::runtime_error("host KV tail length mismatch");
            std::vector<telex::layer::PackedKvTailToken> tail(page.size());
            if (page.empty()) return tail;
            const auto heads = page.front().key.size();
            for (std::size_t token = 0; token < page.size(); ++token) {
                tail[token].position = page[token].position;
                tail[token].key.resize(heads);
                tail[token].value.resize(heads);
            }
            runtime_.for_each(page.size() * 2 * heads, [&](std::size_t i, auto &worker) {
                const auto token = i / (2 * heads), head = i % heads;
                const bool is_key = (i / heads) % 2 == 0;
                const auto &source = is_key ? page[token].key : page[token].value;
                auto &destination = is_key ? tail[token].key : tail[token].value;
                destination[head] = source[head].restore(worker);
            });
            return tail;
        };
        pager_.store = [this](const auto &invocation, auto tail) {
            auto &page = pages_.at(invocation.layer);
            page.resize(tail.size());
            if (tail.empty()) return;
            const auto heads = tail.front().key.size();
            for (std::size_t token = 0; token < tail.size(); ++token) {
                page[token].position = tail[token].position;
                page[token].key.resize(heads);
                page[token].value.resize(heads);
            }
            runtime_.for_each(tail.size() * 2 * heads, [&](std::size_t i, auto &worker) {
                const auto token = i / (2 * heads), head = i % heads;
                const bool is_key = (i / heads) % 2 == 0;
                const auto &source = is_key ? tail[token].key : tail[token].value;
                auto &destination = is_key ? page[token].key : page[token].value;
                destination[head].save(source[head], worker);
            });
        };
    }

    HostTailPager(const HostTailPager &) = delete;
    HostTailPager &operator=(const HostTailPager &) = delete;

    const telex::layer::TargetModelTailPager &pager() const { return pager_; }

    void validate_counts(std::size_t expected_tokens) const {
        for (const auto &page : pages_)
            if (page.size() != expected_tokens)
                throw std::runtime_error("host KV layer did not retain every token");
    }

private:
    he::gpu::Runtime &runtime_;
    std::vector<std::vector<TokenPage>> pages_;
    telex::layer::TargetModelTailPager pager_;
};
