// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::ink {

// Keep the last write to each slot's recurrent state, as in sequential ingest.
// rows has room for max_slots * ring_cap entries. If all rows are unique the
// kernel uses the original batch directly and needs no index upload.
inline int dspark_ring_rows(const int32_t* slots, const int32_t* pos, int count,
                            int max_slots, int ring_cap, int32_t* rows) {
    const int cells = max_slots * ring_cap;
    std::fill_n(rows, cells, -1);
    int unique = 0;
    for (int i = 0; i < count; ++i) {
        if (slots[i] < 0 || slots[i] >= max_slots || pos[i] < 0) continue;
        int32_t& last = rows[slots[i] * ring_cap + pos[i] % ring_cap];
        if (last < 0) ++unique;
        last = i;
    }
    if (unique == count) return count;
    int n = 0;
    for (int j = 0; j < cells; ++j) {
        if (rows[j] >= 0) rows[n++] = rows[j];
    }
    return n;
}

}  // namespace strata::ink
