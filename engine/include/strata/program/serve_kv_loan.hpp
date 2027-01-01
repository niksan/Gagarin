#pragma once

#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/vmm.hpp"
#include "strata/prefill/buffer_plan.hpp"
#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::program {

// STRATA_PREFILL_KV_LEND in serve. A prompt can temporarily use a second
// mapping of unused KV cells. Return and zero them before any next read,
// verify window or decode step. The original KV mapping remains valid.
class ServeKvLoan {
    using Clock = std::chrono::steady_clock;
    using Chunk = core::VmmChunk;
    enum class State { empty, active, kept };

public:
    ~ServeKvLoan() { drop(); }  // unmap aliases before VmmRange releases its owned chunks

    struct Request {
        int64_t prompt, step, max_context;
        int64_t chunk, tail;
        bool has_source;
    };

    // A failed relayout may have rebound buffers. The caller must force a
    // new slot layout then, even if the previous one had the same shape.
    enum class Result { active, use_slots, relayout_slots, error };

    Result lend(const Request& req, prefill::Prefill& pf, const core::ModelGeometry& g, const core::SessionState& session,
                cudaStream_t stream, bool trace, std::string& err) {
        if (!give_back(stream, trace, err)) return Result::error;
        const auto start = Clock::now();
        // Only prompt cells are written before give_back. max_new can span
        // the entire remaining context in serve and need not be reserved.
        const int64_t keep = core::kv_grow_target(req.prompt + 64, req.step, req.max_context);
        const auto tail = chunks_after(keep);
        const uint64_t granularity = core::vmm_granularity();
        const uint64_t need = prefill::Prefill::bytes_needed(g, session, req.chunk, req.has_source, req.tail);
        const size_t wanted = (size_t) ((need + granularity - 1) / granularity);
        const bool reuse = state_ == State::kept && prefill::buffer_plan::reusable_tail(range_, kv_count_, wanted, tail);
        size_t fresh = 0, free_bytes = 0;
        if (!reuse) drop();
        const bool mapped = reuse || map_tail(tail, keep, req.max_context, wanted, granularity, fresh, free_bytes);
        std::string reason;
        if (mapped) state_ = State::active;
        if (mapped && pf.relayout(req.chunk, range_.base(), (uint64_t) range_.chunks() * granularity, reason, req.tail)) {
            if (trace)
                std::fprintf(stderr, "strata trace: STRATA_PREFILL_KV_LEND: %lld tokens (tail %lld) in %zu chunks (%zu new%s) past K/V cell "
                                     "%lld, no slots lent, %.1f ms\n", (long long) req.chunk, (long long) req.tail, wanted, fresh,
                             reuse ? ", mapping kept from the last read" : "",
                             (long long) keep, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            return Result::active;
        }

        if (!mapped) drop();
        else if (!give_back(stream, trace, err)) return Result::error;
        if (!said_short_ || trace) {
            said_short_ = true;
            std::fprintf(stderr, "strata serve: STRATA_PREFILL_KV_LEND: %s (buffers %.2f GiB, K/V past cell %lld %.2f GiB, "
                                 "%.2f GiB free): this read lends cache slots\n",
                         mapped ? reason.c_str() : "the K/V past this request is too short for the prompt buffers (or could not be mapped)",
                         (double) need / 1073741824.0, (long long) keep,
                         (double) tail.size() * (double) granularity / 1073741824.0, (double) free_bytes / 1073741824.0);
        }
        return mapped ? Result::relayout_slots : Result::use_slots;
    }

    bool give_back(cudaStream_t stream, bool trace, std::string& err) {
        if (state_ != State::active) return true;
        state_ = State::kept;
        const auto start = Clock::now();
        // Wait for every stream using the buffers, including GDN overlap.
        if (const cudaError_t se = cudaDeviceSynchronize(); se != cudaSuccess) {
            err = std::string("STRATA_PREFILL_KV_LEND: the prompt's device work failed: ") + cudaGetErrorString(se);
            return false;
        }
        const uint64_t kv_bytes = (uint64_t) kv_count_ * core::vmm_granularity();
        if (kv_bytes > 0 &&
            (cudaMemsetAsync(range_.base(), 0, (size_t) kv_bytes, stream) != cudaSuccess ||
             cudaStreamSynchronize(stream) != cudaSuccess)) {
            err = "STRATA_PREFILL_KV_LEND: zeroing the K/V tail failed";
            return false;
        }
        if (trace)
            std::fprintf(stderr, "strata trace: STRATA_PREFILL_KV_LEND: the K/V tail zeroed (mapping kept) in %.1f ms\n",
                         std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        return true;
    }

private:
    static std::vector<Chunk> chunks_after(int64_t cells) {
        std::vector<Chunk> chunks;
        core::qsa_kv_elastic_tail(cells, [&](Chunk h) { chunks.push_back(h); });
        return chunks;
    }

    bool map_tail(const std::vector<Chunk>& tail, int64_t keep, int64_t limit, size_t wanted, uint64_t granularity,
                  size_t& fresh, size_t& free_bytes) {
        if (wanted == 0 || tail.empty()) return false;
        if (tail.size() >= wanted) {
            const int64_t first = prefill::buffer_plan::tail_start(keep, limit, wanted, [](int64_t cells) {
                size_t count = 0;
                core::qsa_kv_elastic_tail(cells, [&](Chunk) { ++count; });
                return count;
            });
            const auto far = chunks_after(first);
            return far.size() >= wanted && map(far, wanted, granularity);
        }
        // Supplement a short tail only when the free VRAM covers every
        // missing chunk while leaving the configured reserve untouched.
        size_t total = 0;
        if (cudaMemGetInfo(&free_bytes, &total) == cudaSuccess) {
            const uint64_t spare = prefill::buffer_plan::kv_spare_bytes(std::getenv("STRATA_PREFILL_LEND_FREE"));
            fresh = prefill::buffer_plan::fresh_chunks(wanted, tail.size(), granularity, free_bytes, spare);
        }
        (void) cudaGetLastError();
        return tail.size() + fresh >= wanted && map(tail, wanted, granularity);
    }

    bool map(const std::vector<Chunk>& chunks, size_t wanted, uint64_t granularity) {
        kv_count_ = (int64_t) std::min(wanted, chunks.size());
        size_t next = 0;
        return range_.reserve((uint64_t) wanted * granularity) &&
               range_.map_range(0, range_.chunks(), [&] {
                   return next < (size_t) kv_count_ ? chunks[next++] : Chunk{0};
               });
    }

    void drop() {
        for (int64_t i = 0; i < range_.chunks(); ++i) {
            const Chunk h = range_.unmap(i);
            if (i >= kv_count_ && h != 0) core::vmm_chunk_free(h);
        }
        range_.release();
        kv_count_ = 0;
        state_ = State::empty;
    }

    core::VmmRange range_;
    int64_t kv_count_ = 0;  // borrowed chunks first, then newly allocated chunks owned by this mapping
    State state_ = State::empty;
    bool said_short_ = false;
};

}  // namespace strata::program
