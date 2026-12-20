#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

// The copy graphs double the ordinary width. Use each full tile before splitting the rest.
constexpr int copy_rows(int64_t remaining, int normal, int wide) {
    if (remaining <= 0 || normal < 1) return 0;
    for (int w = wide; w > normal; w /= 2)
        if (remaining >= w) return w;
    return (int) std::min<int64_t>(normal, remaining);
}

// Keep the last tile for the first draw, including an exact smaller tile after a larger one.
constexpr int copy_tail(int64_t rows, int normal, int wide) {
    if (rows <= 1 || normal < 1 || wide <= normal) return 1;
    for (int w = wide; w > normal; w /= 2) {
        rows %= w;
        if (rows == 0) return w;
    }
    return (int) ((rows - 1) % normal) + 1;
}

}  // namespace basalt::models::qwen4exp::serve
