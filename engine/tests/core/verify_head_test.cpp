#include "strata/core/verify_head.hpp"

#include <cstdio>
#include <cstdlib>

int main() {
    using namespace strata::core;
    int checks = 0;
    auto check = [&](bool ok, const char* label) {
        ++checks;
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", label);
            std::exit(1);
        }
    };
    strata::kernels::SamplerParams sp;
    sp.greedy = true;
    check(!verify_sample_needed(sp, false), "greedy");
    check(verify_sample_needed(sp, true), "solo history");
    sp.greedy = false;
    check(verify_sample_needed(sp, false), "sampled");
    sp.temperature = 0.0f;
    check(!verify_sample_needed(sp, false), "zero temperature");
    float bias = 1.0f;
    sp.logit_bias = &bias;
    check(verify_sample_needed(sp, false), "logit bias");
    sp.logit_bias = nullptr;

    strata::kernels::SamplerParams slots[] = {sp, sp, sp};
    int rows[] = {2, 2, 0};
    slots[1].temperature = 1.0f;
    slots[0].penalty_repeat = 1.2f;
    check(!verify_batch_needs_logits(slots, rows, 3), "unselected slot, disabled history");
    slots[0].penalty_last_n = 5;
    check(verify_batch_needs_logits(slots, rows, 3), "last slot has penalties");
    slots[0] = sp;
    slots[2].logit_bias = &bias;
    check(verify_batch_needs_logits(slots, rows, 3), "one biased slot");
    slots[2] = sp;
    rows[2] = 1;
    check(verify_batch_needs_logits(slots, rows, 3), "one sampled slot");

    // Same width, two captures (e.g. all-resident and doorbell variants). Reading logits
    // twice in the first replay materializes them once. A later replay starts fresh.
    VerifyWindowState graphs[2] = {};
    graphs[0].bitplane = true;
    VerifyHeadReplay replay;
    int materializations = 0;
    for (int graph : {0, 0, 1, 0}) {
        replay.begin(graphs[graph].bitplane);
        for (int i = 0; i < 2; ++i) {
            if (replay.pending()) ++materializations;
            replay.materialized();
        }
    }
    check(materializations == 3, "one full head per bit-plane replay");
    check(!graphs[0].replace_for_logits(false), "greedy replay retains its graph");
    check(graphs[0].replace_for_logits(true), "sampled replay upgrades the greedy graph");
    graphs[0] = {};
    check(!graphs[0].replace_for_logits(true), "full graph is reusable for sampling");
    check(!graphs[0].replace_for_logits(false), "returning to greedy does not capture again");

    // --prefill-head-alias unloads the head between requests. The allocator can
    // reuse both visible addresses while moving the bit-plane scratch allocations.
    int weights, scratch, other;
    VerifyHeadBuffers buffers;
    check(!buffers.invalidate_on_restore(&weights, &scratch, false), "first load");
    check(!buffers.invalidate_on_restore(&weights, &scratch, false), "ordinary head restored in place");
    check(buffers.invalidate_on_restore(&other, &scratch, false), "weights moved");
    check(buffers.invalidate_on_restore(&other, &weights, true), "activation scratch moved");
    check(buffers.invalidate_on_restore(&other, &weights, true), "bit-plane graph retains freed allocations");
    check(buffers.invalidate_on_restore(&other, &weights, false), "bit-plane no longer available");
    check(!buffers.invalidate_on_restore(&other, &weights, false), "ordinary head stable again");
    std::printf("verify_head_test: %d checks passed\n", checks);
}
