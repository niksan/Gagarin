#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <unordered_set>
#include <vector>

namespace strata::prefill::buffer_plan {

// STRATA_PREFILL_LEND_FREE. An absent or negative value disables partial
// slot loans. KV loans use the same setting with a 512 MiB default.
inline int64_t lend_free_mib(const char* value) {
    return value != nullptr && value[0] != '\0' ? std::atoll(value) : -1;
}

inline uint64_t kv_spare_bytes(const char* value) {
    const auto mib = lend_free_mib(value);
    return (uint64_t) (mib >= 0 ? mib : 512) << 20;
}

// All experts are resident. The caller has selected the 16-slot staging
// ring. Try the requested chunk first, then up to 16 balanced passes.
template <class BytesNeeded>
int64_t resident_chunk(int64_t requested, bool automatic, int64_t tokens, uint64_t free_bytes, BytesNeeded bytes_needed) {
    auto fits = [&](int64_t chunk) {
        return chunk > 0 && free_bytes > bytes_needed(chunk) + (768ull << 20);
    };
    if (fits(requested)) return requested;
    if (automatic) {
        const int64_t min_chunk = std::min<int64_t>(tokens, 4096);
        for (int64_t n = 2; n <= 16; ++n) {
            const int64_t rows = (tokens + n - 1) / n;
            const int64_t chunk = std::min(tokens, (rows + 127) / 128 * 128);
            if (chunk < min_chunk) break;
            if (fits(chunk)) return chunk;
        }
    }
    return 0;
}

// Zero slots means owned buffers. A partial loan uses first-fit placement
// and allocates its misses. Keep the full loan if none of those fits.
template <class BytesSpilled>
int64_t slots_to_borrow(int64_t full, uint64_t available, uint64_t owned, BytesSpilled spilled) {
    if (available >= owned) return 0;
    int64_t lo = 1, hi = full;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (spilled(mid) <= available) hi = mid;
        else lo = mid + 1;
    }
    return lo < full && spilled(lo) <= available ? lo : full;
}

// A server can supplement a short KV tail with fresh chunks, but only
// when the entire deficit fits. With no KV chunks, use the cache instead.
inline size_t fresh_chunks(size_t wanted, size_t have, uint64_t granularity, uint64_t free_bytes, uint64_t spare) {
    if (have == 0 || have >= wanted || free_bytes <= spare) return 0;
    const uint64_t missing = (uint64_t) (wanted - have) * granularity;
    return missing <= free_bytes - spare ? wanted - have : 0;
}

// Only the first kv_count chunks of a mapping alias the KV. Even if the
// next request needs fewer chunks, every alias must remain past its end
// because the entire mapped KV portion is zeroed on return.
template <class Range, class Chunk>
bool reusable_tail(const Range& range, int64_t kv_count, size_t wanted, const std::vector<Chunk>& tail) {
    if (wanted == 0 || (size_t) range.chunks() < wanted || range.mapped_count() != range.chunks()) return false;
    std::unordered_set<Chunk> current(tail.begin(), tail.end());
    for (int64_t i = 0; i < kv_count; ++i)
        if (!current.count(range.handle(i))) return false;
    return true;
}

// The tail at 'keep' already fits. Select the furthest start that still
// fits so a growing conversation can reuse the same mapping.
template <class Count>
int64_t tail_start(int64_t keep, int64_t limit, size_t wanted, Count count) {
    while (keep < limit) {
        const int64_t mid = keep + (limit - keep + 1) / 2;
        if (count(mid) >= wanted) keep = mid;
        else limit = mid - 1;
    }
    return keep;
}

}  // namespace strata::prefill::buffer_plan
