#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

// Full wide windows, then ordinary windows and a last window that includes the first draw.
constexpr int copy_tail(int64_t rows, int normal, int wide) {
    if (rows <= 1 || normal < 1 || wide <= normal) return 1;
    const int tail = (int) (rows % wide);
    return tail == 0 ? wide : (tail - 1) % normal + 1;
}

}  // namespace basalt::models::qwen4exp::serve
