#include "strata/spec/dflash_round.hpp"
#include "strata/spec/lookup_window.hpp"

#include <stdexcept>

using namespace strata::spec;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Use the real prompt lookup and a deterministic decision at the policy boundary.
struct Policy {
    bool lookup;
    DraftPolicy::Pick choose(int width, int n, int match) const {
        check(width == 4 && n == 4 && match == 12, "wrong window or suffix");
        return {lookup, 5};
    }
};

struct Drafter {
    static constexpr int kDrafts = 3;
    int updates = 0, drafts = 0;
    bool fail = false;

    bool context(const float* taps, int count, int64_t pos, std::string&) {
        check(*taps == 1 && count == 3 && pos == 12345678901LL, "lost committed rows");
        ++updates;
        return !fail;
    }

    bool draft(const float* taps, int count, int64_t pos, int32_t anchor, int32_t* ids, float* prob, std::string&) {
        check(*taps == 1 && count == 3 && pos == 12345678901LL && anchor == 18, "lost draft anchor");
        ++drafts;
        for (int i = 0; i < kDrafts; ++i) {
            ids[i] = 9 + i;
            prob[i] = 0.5f;
        }
        return !fail;
    }
};

void deferred_round() {
    SuffixDrafter suffix(3, 64, 256);
    for (int i = 1; i <= 20; ++i) suffix.append(i);
    for (int i = 1; i <= 12; ++i) suffix.append(i);
    DeferredDflash deferred;
    const DflashRows rows{3, 12345678901LL, 18};
    int32_t buf[4]{};
    check(!deferred.defer(rows, 0, suffix, 4, buf), "disabled deferral");
    check(!deferred.defer(rows, 13, suffix, 4, buf) && !deferred.pending(), "short suffix");
    Drafter d;
    std::string err;
    const float taps = 1;
    std::vector<int32_t> ids{42, 42};
    std::vector<float> probs{1, 1};
    check(deferred.defer(rows, 12, suffix, 4, buf) && deferred.pending(), "threshold is inclusive");
    const auto lookup = deferred.take(suffix, 4, buf, Policy{true}, 4);
    check(!deferred.pending() && lookup.lookup_width == 5 && lookup.match == 12 && buf[3] == 16, "lookup pick");
    check(lookup.run(d, &taps, ids, probs, err) && d.updates == 1 && d.drafts == 0, "lookup must update KV only");
    check(ids[0] == 42 && probs[1] == 1, "lookup changed drafts");
    check(deferred.defer(rows, 12, suffix, 4, buf), "second deferral");
    const auto fallback = deferred.take(suffix, 4, buf, Policy{false}, 4);
    check(!deferred.pending() && fallback.lookup_width == 0 && fallback.match == 0, "stale lookup");
    check(fallback.run(d, &taps, ids, probs, err) && d.updates == 1 && d.drafts == 1, "fallback draft");
    check(ids[0] == 9 && ids[1] == 10 && probs[1] == 0.5f, "short window");
    d.fail = true;
    ids[0] = 88;
    check(!fallback.run(d, &taps, ids, probs, err) && ids[0] == 88, "failed draft published candidates");
    check(!lookup.run(d, &taps, ids, probs, err), "failed context update");
}

void lookup_window() {
    struct Choices {
        int base;
        DraftPolicy::Pick choose(int width, int n, int match, int pad_cap = 0) const {
            check(width == base && n == 2 && match == 8, "wrong base window");
            return pad_cap == 0 ? DraftPolicy::Pick{true, 3} : DraftPolicy::Pick{true, 5, 2};
        }
        int explore_lookup(int cap) const { return cap; }
    };
    const Choices live{2}, source{4};
    const std::vector<int32_t> drafts{7, 8};
    std::vector<int32_t> buf{1, 2, 0, 0};
    int match = 8;
    LookupWindow window{4, 2, true, false, 8};
    check(!window.choose(live, source, 2, match, drafts, buf).lookup, "deterministic disagreement");
    window.probabilistic = true;
    const auto sampled = window.choose(live, source, 2, match, drafts, buf);
    check(sampled.lookup && sampled.t == 3 && sampled.pad == 0, "source conditioned on draw");
    check(!window.choose(live, source, 0, match, drafts, buf).lookup, "sampled filler");
    window.probabilistic = false;
    buf[0] = 7;
    const auto padded = window.choose(live, source, 2, match, drafts, buf);
    check(padded.lookup && padded.t == 5 && padded.pad == 2 && buf[2] == 2 && buf[3] == 2, "padded proposal");
    const auto probe = window.choose(live, source, 0, match, drafts, buf);
    check(probe.t == 5 && probe.pad == 4 && match == 0 && buf[3] == 7, "empty lookup timing probe");
    window.trace_only = true;
    match = 8;
    check(!window.choose(live, source, 2, match, drafts, buf).lookup && buf[3] == 7, "trace-only lookup");
}

void lookup_chain() {
    const auto defaults = lookup_sizes(16, 4, "");
    const auto selected = lookup_sizes(16, 4, "0,7,9,65");
    for (int t = 1; t <= 17; ++t) {
        check(defaults.test(t) == (t <= 6 || t == 16), "default graph sizes");
        check(selected.test(t) == (t <= 4 || t == 7 || t == 9), "explicit graph sizes");
    }
    SuffixDrafter suffix(3, 64, 256);
    for (int i = 0; i < 80; ++i) suffix.append(i);
    for (int i = 0; i < 12; ++i) suffix.append(i);
    LookupChain chain(suffix);
    DraftPolicy policy(8);
    int match = 0;
    int32_t out[4]{};
    const int32_t pending[] = {12, 13};
    const float probabilities[] = {0.5f, 0.0f};
    check(chain.propose(3, pending, probabilities, 4, 3, out, match, policy, [] { return true; }) == 4,
          "fixed chain");
    check(out[0] == 14 && out[3] == 17 && match == 14 && suffix.size() == 92, "pending tokens entered history");
    check(chain.propose(3, pending, probabilities, 4, 3, out, match, policy, [] { return false; }) == 0,
          "policy must see product of pending probabilities");
    check(chain.propose(3, pending, probabilities, 4, 15, out, match, policy, [] { return true; }) == 0 && match == 0,
          "minimum match");
}
}  // namespace

int main() {
    deferred_round();
    lookup_window();
    lookup_chain();
}
