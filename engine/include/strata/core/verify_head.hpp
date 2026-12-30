#pragma once

#include "strata/kernels/sampler.hpp"

namespace strata::core {

inline bool verify_sample_needed(const kernels::SamplerParams& sp, bool history) {
    return (!sp.greedy && sp.temperature > 0.0f) || history || sp.logit_bias != nullptr;
}

inline bool verify_slot_penalties(const kernels::SamplerParams& sp) {
    return sp.penalty_last_n > 0 &&
           (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
}

// stage_batch validates the row indices before choosing a graph. A single sampled slot
// needs the same logits as a solo request, even if every other slot is greedy.
inline bool verify_batch_needs_logits(const kernels::SamplerParams* slots, const int* rows, int count) {
    for (int t = 0; t < count; ++t) {
        const auto& sp = slots[rows[t]];
        if (verify_sample_needed(sp, verify_slot_penalties(sp))) return true;
    }
    return false;
}

// Keep both flags with the graph in each residency, context and loop bank.
// Upgrading a greedy graph once avoids keeping a second copy of the window in VRAM.
struct VerifyWindowState {
    bool launched;
    bool bitplane;
    bool replace_for_logits(bool required) const { return bitplane && required; }
};

// A diagnostic read may fill the lazy logits of one replay. The next launch of the
// same graph still produces only argmax and must start with pending logits again.
class VerifyHeadReplay {
public:
    void begin(bool bitplane) { pending_ = bitplane; }
    bool pending() const { return pending_; }
    void materialized() { pending_ = false; }

private:
    bool pending_ = false;
};

// --prefill-head-alias unloads the head on every prompt. The previous bit-plane
// handle owned several device allocations whose addresses can change independently
// of the two visible pointers, even when a new handle gets the same host address.
class VerifyHeadBuffers {
public:
    bool invalidate_on_restore(const void* weights, const void* scratch, bool bitplane) {
        const bool stale = weights_ && (weights_ != weights || scratch_ != scratch || bitplane_);
        weights_ = weights;
        scratch_ = scratch;
        bitplane_ = bitplane;
        return stale;
    }

private:
    const void* weights_ = nullptr;
    const void* scratch_ = nullptr;
    bool bitplane_ = false;
};

}  // namespace strata::core
