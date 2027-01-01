#include "strata/prefill/buffer_plan.hpp"

#include <stdexcept>

using namespace strata::prefill::buffer_plan;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Mapping {
    int64_t mapped;
    int64_t chunks() const { return 3; }
    int64_t mapped_count() const { return mapped; }
    int handle(int64_t i) const { return 5 + (int) i; }
};
}  // namespace

int main() {
    constexpr uint64_t mib = 1ull << 20;
    check(lend_free_mib(nullptr) == -1 && lend_free_mib("") == -1, "missing loan setting");
    check(kv_spare_bytes(nullptr) == 512 * mib && kv_spare_bytes("-2") == 512 * mib, "KV default");
    check(kv_spare_bytes("0") == 0 && kv_spare_bytes("42") == 42 * mib, "explicit KV spare");

    auto bytes = [](int64_t rows) { return (uint64_t) rows; };
    const uint64_t free = 768 * mib + 8192;
    check(resident_chunk(8192, false, 8192, free, bytes) == 0, "headroom is strict");
    check(resident_chunk(8192, false, 8192, free + 1, bytes) == 8192, "requested chunk");
    check(resident_chunk(8192, true, 8193, free, bytes) == 4224, "balanced grid");
    check(resident_chunk(8192, true, 4000, free, bytes) == 0, "short prompt minimum");
    check(resident_chunk(65536, true, 200000, free, bytes) == 0, "limit of sixteen passes");

    for (int64_t full = 1; full <= 128; ++full) {
        const uint64_t owned = (uint64_t) full * 2;
        for (uint64_t available = 0; available <= owned + 1; ++available) {
            auto spill = [=](int64_t slots) { return owned - (uint64_t) slots * 2 + 1; };
            int64_t expected = 0;
            if (available < owned) {
                expected = 1;
                while (expected < full && spill(expected) > available) ++expected;
            }
            check(slots_to_borrow(full, available, owned, spill) == expected, "first-fit loan");
        }
    }

    check(fresh_chunks(8, 5, 2 * mib, 518 * mib, 512 * mib) == 3, "the entire deficit fits");
    check(fresh_chunks(8, 5, 2 * mib, 518 * mib - 1, 512 * mib) == 0, "partial supplement");
    check(fresh_chunks(8, 5, 2 * mib, 511 * mib, 512 * mib) == 0, "reserve exceeds free VRAM");
    check(fresh_chunks(8, 0, 2 * mib, 1024 * mib, 512 * mib) == 0, "no KV tail");
    const std::vector<int> tail{6, 5, 4};
    check(reusable_tail(Mapping{3}, 2, 3, tail), "fresh chunks are owned by the mapping");
    check(!reusable_tail(Mapping{3}, 3, 1, tail), "even the unused aliases must be safe to zero");
    check(!reusable_tail(Mapping{2}, 2, 1, tail), "partially mapped range");
    check(!reusable_tail(Mapping{3}, 2, 4, tail) && !reusable_tail(Mapping{3}, 2, 0, tail), "invalid size");
    auto count = [](int64_t cells) { return (size_t) (1024 - cells) / 16; };
    for (int64_t first = 0; first <= 1024; ++first)
        for (size_t wanted = 1; wanted <= count(first); ++wanted)
            check(tail_start(first, 1024, wanted, count) == 1024 - (int64_t) wanted * 16, "furthest KV tail");
}
