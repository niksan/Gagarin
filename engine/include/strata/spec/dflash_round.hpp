#pragma once

#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/window_rule.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::spec {

// A verified window commits the anchor row and all accepted draft rows.
// Keep their coordinates across a deferred round. The verifier still owns
// the taps, including when serve has to gather them from several stages.
struct DflashRows {
    int count = 0;
    int64_t position = 0;
    int32_t anchor = 0;

    // DFlash2 always writes a full block. Short verify windows only keep
    // the leading candidates. A failed draft leaves both outputs intact.
    template <class Drafter>
    bool draft(Drafter& drafter, const float* taps, std::vector<int32_t>& ids,
               std::vector<float>& probabilities, std::string& err) const {
        int32_t dd[Drafter::kDrafts];
        float pp[Drafter::kDrafts];
        if (!drafter.draft(taps, count, position, anchor, dd, pp, err)) return false;
        for (size_t i = 0; i < ids.size() && i < Drafter::kDrafts; ++i) {
            ids[i] = dd[i];
            probabilities[i] = pp[i];
        }
        return true;
    }
};

// A long match lets us postpone drafting until the next round starts.
// Ask the policy then, after the previous round's cost has been recorded.
// A winning lookup still has to put the committed rows into the draft KV.
// Keep the decision across retries of the same verify window.
struct DflashRound {
    DflashRows rows;
    int lookup_width = 0;
    int match = 0;

    template <class Drafter>
    bool run(Drafter& drafter, const float* taps, std::vector<int32_t>& ids,
             std::vector<float>& probabilities, std::string& err) const {
        if (lookup_width > 0) return drafter.context(taps, rows.count, rows.position, err);
        return rows.draft(drafter, taps, ids, probabilities, err);
    }
};

class DeferredDflash {
public:
    bool pending() const { return rows_.count > 0; }

    bool defer(DflashRows rows, int min_match, SuffixDrafter& suffix, int max_drafts, int32_t* buf) {
        const int n = suffix.propose(max_drafts, buf);
        if (!skip_draft_for_lookup(true, min_match, n, suffix.last_match())) return false;
        rows_ = rows;
        return true;
    }

    template <class Policy>
    DflashRound take(SuffixDrafter& suffix, int max_drafts, int32_t* buf, const Policy& policy, int draft_width) {
        DflashRound round{rows_};
        rows_ = {};
        const int n = suffix.propose(max_drafts, buf);
        const int match = suffix.last_match();
        if (n > 0) {
            const auto pick = policy.choose(draft_width, n, match);
            if (pick.lookup) {
                round.lookup_width = pick.t;
                round.match = match;
            }
        }
        return round;
    }

private:
    DflashRows rows_;
};

}  // namespace strata::spec
