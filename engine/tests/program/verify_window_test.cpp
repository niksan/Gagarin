#include "strata/program/verify_window.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

using strata::program::VerifyWindow;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Every boundary between primary proposals and a chained suffix. Row zero
// remains the anchor, and the verifier never reads padding beyond its width.
void proposals() {
    std::vector<int32_t> ids(65), primary(64), chain(64), outputs(64);
    for (int i = 0; i < 64; ++i) {
        primary[i] = 100 + i;
        chain[i] = 300 + i;
    }
    for (int width = 1; width <= 64; ++width) {
        for (int base = 1; base <= width; ++base) {
            VerifyWindow win{ids.data(), width};
            ids[width] = -1;
            win.prepare(42, primary.data(), width - base, chain.data());
            check(ids[0] == 42 && ids[width] == -1, "anchor or padding overwritten");
            for (int i = 1; i < width; ++i) {
                check(ids[i] == (i < base ? 99 + i : 300 + i - base), "incorrect candidate order");
                outputs[i - 1] = ids[i];
            }
            check(win.accepted(outputs.data()) == width - 1, "fully matching window");
            for (int i = 0; i < width - 1; ++i) {
                ++outputs[i];
                check(win.accepted(outputs.data()) == i, "accepted past a mismatch");
                --outputs[i];
            }
        }
    }
}

void diagnostics() {
    std::vector<int32_t> ids(5);
    VerifyWindow win{ids.data(), 5};
    const std::vector<int64_t> oracle{3, 5, 7};
    win.prepare_oracle(9, oracle, 1);
    check(ids == std::vector<int32_t>({9, 5, 7, 0, 0}), "oracle padding");
    int64_t counter = 1;
    win.corrupt(0, counter, 8);
    check(counter == 1 && ids[2] == 7, "disabled corruption");
    win.corrupt(3, counter, 8);
    check(ids == std::vector<int32_t>({9, 5, 0, 0, 0}) && counter == 5, "oracle corruption");
    const int32_t primary[] = {2, 4};
    const int32_t chain[] = {6, 7};
    win.prepare(3, primary, 2, chain);
    win.corrupt(3, counter, 8);
    check(ids == std::vector<int32_t>({3, 3, 4, 6, 0}) && counter == 9, "chain corruption");

    const auto forced = strata::program::follow_ids("1,2 4, 6|7");
    check(forced == std::vector<int32_t>({1, 2, 4, 6, 7}) && strata::program::follow_ids("").empty(), "replay IDs");
    win.prepare(3, primary, 2, chain);
    std::vector<int32_t> outputs{2, 1, 6, 7, 9};
    int64_t scored = 0, same = 0;
    win.follow(outputs.data(), forced, 1, scored, same);
    check(scored == 4 && same == 3 && outputs[4] == 9, "short replay");
    check(win.accepted(outputs.data()) == 4, "forced acceptance");
    check(win.logprob_targets(forced, 1, 4) == std::vector<int32_t>({2, 4, 6, 7, -1}), "replay targets");
    win.follow(outputs.data(), forced, 0, scored, same);
    check(scored == 5 && same == 3 && outputs == forced, "only score through first mismatch");
    check(win.accepted(outputs.data()) == 0, "forced rejection");

    const int64_t prompt[] = {4, 8, 15, 16};
    VerifyWindow merged{ids.data(), 5, true};
    merged.prepare(3, prompt, 0, nullptr);
    outputs.assign(5, 0);
    merged.follow(outputs.data(), forced, 0, scored, same);
    check(outputs == std::vector<int32_t>({0, 0, 0, 0, 1}) && scored == 6, "merged continuation offset");
    check(merged.accepted(outputs.data()) == 4, "commit all prompt rows");
    check(merged.logprob_targets(forced, 0, 4) == std::vector<int32_t>({4, 8, 15, 16, 1}), "prompt targets");
}
}  // namespace

int main() {
    proposals();
    diagnostics();
}
