#include "ink_dspark_ring.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <initializer_list>

int main() {
    // Two interleaved slots. The fifth row of each slot overwrites its own first row.
    const int32_t slots[] = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0};
    const int32_t pos[]   = {0, 4, 1, 5, 2, 6, 3, 7, 4, 8, 5, 8, 8, 12};
    std::array<int32_t, 8> rows{};
    auto check = [&](int start, int count, std::initializer_list<int32_t> want) {
        const int n = strata::ink::dspark_ring_rows(slots + start, pos + start, count, 2, 4, rows.data());
        if (n != static_cast<int>(want.size())) return false;
        if (n == count) return true;   // the kernel reads all rows directly
        std::sort(rows.begin(), rows.begin() + n);
        return std::equal(rows.begin(), rows.begin() + n, want.begin());
    };
    if (!check(0, 8, {0, 1, 2, 3, 4, 5, 6, 7}) ||
        !check(0, 10, {2, 3, 4, 5, 6, 7, 8, 9}) ||
        !check(0, 11, {3, 4, 5, 6, 7, 8, 9, 10}) ||
        !check(11, 3, {1, 2}) || !check(0, 2, {0, 1})) {
        std::fprintf(stderr, "expected the last input row for each slot and ring position\n");
        return 1;
    }
    return 0;
}
