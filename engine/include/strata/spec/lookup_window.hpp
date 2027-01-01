#pragma once

#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_source.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace strata::spec {

// With --lookup-max-t the extra verify graphs come from --lookup-sizes.
// Always keep every size the neural drafter itself can propose.
inline SizeMask lookup_sizes(int spec, int mtp_max_t, const std::string& sizes) {
    const int s_mtp = mtp_max_t > 0 ? std::min(mtp_max_t, spec) : spec;
    SizeMask m = SizeMask::none();
    for (int t = 1; t <= s_mtp; ++t) m.set(t);
    if (sizes.empty()) {
        for (int t : {s_mtp + 1, s_mtp + 2, spec})
            if (t <= spec) m.set(t);
    } else {
        size_t at = 0;
        while (at < sizes.size()) {
            const int t = std::atoi(sizes.c_str() + at);
            if (t >= 2 && t <= spec) m.set(t);
            const size_t c = sizes.find(',', at);
            if (c == std::string::npos) break;
            at = c + 1;
        }
    }
    return m;
}

// A probabilistic round must choose the source independently of a draw.
// Compare against the configured draft width using the policy captured at
// the beginning of the request. Deterministic rounds can instead require
// agreement on the first token and use the live policy.
struct LookupWindow {
    int draft_width;
    int current_width;
    bool draft_on;
    bool probabilistic;
    int learning_width = 0;  // serve can measure additional window sizes
    bool trace_only = false;

    template <class Policy>
    DraftPolicy::Pick choose(const Policy& live, const Policy& source, int count, int& match,
                             const std::vector<int32_t>& drafts, std::vector<int32_t>& lookup) const {
        if (count > 0) {
            if (!probabilistic && draft_on && lookup[0] != drafts[0]) return {};
            const auto pick = probabilistic ? source.choose(draft_width, count, match)
                                           : live.choose(current_width, count, match, learning_width > 0 ? learning_width - 1 : 0);
            if (trace_only || !pick.lookup) return {};
            // During learning a deterministic proposal can be extended with
            // copies of its final token to time a longer verify window.
            if (pick.pad > 0 && pick.t - 1 <= (int) lookup.size())
                for (int i = count; i < count + pick.pad; ++i) lookup[(size_t) i] = lookup[(size_t) count - 1];
            return pick;
        }
        if (count == 0 && learning_width > 0 && draft_on && !probabilistic && !trace_only) {
            // With no proposal, time an unexplored size using the first
            // neural candidate as filler for every row after the anchor.
            const int t = live.explore_lookup(std::min<int>(learning_width, (int) lookup.size() + 1));
            if (t > 0) {
                match = 0;
                for (int i = 0; i < t - 1; ++i) lookup[(size_t) i] = drafts[0];
                return {true, t, t - 1};
            }
        }
        return {};
    }
};

// Reuse the tail buffer for the whole generation. A source sees up to 64
// tokens, including the pending drafts. Only committed tokens go into its
// history. The caller limits the result to the available verify graphs.
class LookupChain {
public:
    explicit LookupChain(SuffixDrafter& suffix) : suffix_(suffix), own_(suffix) {}

    static void reset_extra() {
        for (auto& src : extra_draft_sources()) src->reset();
    }
    static void append_extra(const int32_t* t, size_t n) {
        for (auto& src : extra_draft_sources()) src->append(t, n);
    }

    template <class Fixed>
    int propose(int width, const int32_t* pending, const float* probabilities, int max_k, int min_match,
                int32_t* out, int& match, const DraftPolicy& policy, Fixed fixed) {
        const int n_pending = width - 1;
        const auto& history = suffix_.history();
        const int keep = std::max(0, std::min((int) history.size(), 64 - n_pending));
        tail_.assign(history.end() - keep, history.end());
        tail_.insert(tail_.end(), pending, pending + n_pending);
        int source = -1;
        const int n = propose_from_sources(own_, tail_.data(), (int) tail_.size(), n_pending,
                                           max_k, min_match, out, &match, &source);
        if (n <= 0 || fixed()) return n;
        double p = 1.0;
        for (int i = 0; i < n_pending; ++i) p *= probabilities[i];
        return policy.chain(width, p, n, match);
    }

private:
    SuffixDrafter& suffix_;
    PromptLookupSource own_;
    std::vector<int32_t> tail_;
};

}  // namespace strata::spec
