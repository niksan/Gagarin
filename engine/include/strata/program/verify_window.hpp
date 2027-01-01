#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::program {

// The verifier consumes an anchor, a primary proposal and optionally the
// continuation from --lookup-chain. All three are in caller-owned storage.
// A merged first window contains prompt tokens instead of proposed tokens.
struct VerifyWindow {
    int32_t* ids;
    int rows;
    bool merged = false;

    template <class Token>
    void prepare(int32_t anchor, const Token* primary, int chain_rows, const int32_t* chain) const {
        ids[0] = anchor;
        const int base = rows - chain_rows;
        for (int i = 1; i < base; ++i) ids[i] = (int32_t) primary[i - 1];
        for (int i = 0; i < chain_rows; ++i) ids[base + i] = chain[i];
    }

    // CLI diagnostics without a drafter. An exhausted oracle supplies zeros.
    void prepare_oracle(int32_t anchor, const std::vector<int64_t>& oracle, size_t produced) const {
        ids[0] = anchor;
        for (int i = 1; i < rows; ++i) {
            const size_t at = produced + (size_t) (i - 1);
            ids[i] = at < oracle.size() ? (int32_t) oracle[at] : 0;
        }
    }

    // --spec-corrupt counts every draft including the chain, across windows.
    void corrupt(int every, int64_t& counter, int32_t vocab) const {
        if (every <= 0) return;
        for (int i = 1; i < rows; ++i)
            if ((++counter % every) == 0) ids[i] = (ids[i] + 1) % vocab;
    }

    // Return accepted drafts. The verifier commits one additional row for
    // the anchor. All rows of a merged prompt must be committed.
    int accepted(const int32_t* predictions) const {
        if (merged) return rows - 1;
        int n = 0;
        while (n < rows - 1 && ids[n + 1] == predictions[n]) ++n;
        return n;
    }

    // STRATA_FOLLOW replaces predictions for replay. Only the anchor and
    // rows behind matching inputs can score the model's original picks.
    void follow(int32_t* predictions, const std::vector<int32_t>& forced, int64_t produced,
                int64_t& scored, int64_t& same) const {
        bool valid = true;
        for (int i = 0; i < rows; ++i) {
            const int64_t at = produced + i - (merged ? rows - 1 : 0);
            if (at < 0 || at >= (int64_t) forced.size()) continue;
            const int32_t token = forced[(size_t) at];
            if (valid) {
                ++scored;
                same += predictions[i] == token;
            }
            predictions[i] = token;
            if (!merged) valid = valid && i + 1 < rows && ids[i + 1] == token;
        }
    }

    // Log probabilities through the first mismatch. For prompt rows the
    // known next input is the target, even before the continuation starts.
    std::vector<int32_t> logprob_targets(const std::vector<int32_t>& forced, int64_t produced, int accepted) const {
        std::vector<int32_t> targets((size_t) accepted + 1, -1);
        for (int i = 0; i <= accepted; ++i) {
            const int64_t at = produced + i - (merged ? rows - 1 : 0);
            if (merged && i < rows - 1) targets[(size_t) i] = ids[i + 1];
            else if (at >= 0 && at < (int64_t) forced.size()) targets[(size_t) i] = forced[(size_t) at];
        }
        return targets;
    }
};

// Both STRATA_FOLLOW sources accept digit runs separated by any non-digit.
inline std::vector<int32_t> follow_ids(const std::string& line) {
    std::vector<int32_t> ids;
    for (const char* q = line.c_str(); *q != '\0';) {
        if (*q >= '0' && *q <= '9') {
            ids.push_back((int32_t) std::atoi(q));
            while (*q >= '0' && *q <= '9') ++q;
        } else ++q;
    }
    return ids;
}

}  // namespace strata::program
