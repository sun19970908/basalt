// A proposal only. The target verifier must check every row, including literal separators.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace basalt::spec {

class SeriesDraft {
    static constexpr int kPeriod = 256;
    static constexpr int kMaxDigits = 9;
    static constexpr int kEvidence = 36;
    static constexpr int kLimit = 999999999;
    struct Field {
        int32_t value;
        unsigned char digits;  // zero for a literal token
        bool number() const { return digits != 0; }
    };

    static int length(int64_t value) {
        int n = 1;
        while (value >= 10) { value /= 10; ++n; }
        return n;
    }
    static bool same_form(Field a, Field b, Field c) {
        if (a.number() != b.number() || b.number() != c.number()) return false;
        if (!a.number()) return a.value == b.value && b.value == c.value;
        if (a.digits == b.digits && b.digits == c.digits) return true;
        return length(a.value) == a.digits && length(b.value) == b.digits && length(c.value) == c.digits;
    }

    static int64_t curvature(Field a, Field b, Field c) {
        return (int64_t) c.value - 2LL * b.value + a.value;
    }

    // A changing increment needs five complete observations of each field, including
    // the same delimiters and padding. Compare adjacent second differences in reverse.
    static bool quadratic(std::span<const Field> fields, int period) {
        const int span = std::max(kEvidence, 5 * period);
        if ((size_t) span > fields.size()) return false;
        bool curved = false;
        for (int i = 0; i < span - 3 * period; ++i) {
            const Field a = fields[i + 3 * period], b = fields[i + 2 * period];
            const Field c = fields[i + period], d = fields[i];
            if (!same_form(a, b, c) || !same_form(b, c, d)) return false;
            if (!d.number()) continue;
            const int64_t change = curvature(b, c, d);
            if (curvature(a, b, c) != change) return false;
            curved |= change != 0;
        }
        return curved;
    }

    // Each literal column can have its own cycle (day of week, shift, status). Looking for
    // one shared period would need the least common multiple of the column periods. Require
    // two repeats and a wrap for each varying label, and a separate changing numeric column.
    static bool columns(std::span<const Field> f, int p, std::array<unsigned char, kPeriod>& cycles) {
        if (p > 48 || (int) f.size() < 5 * p) return false;
        bool step = false, rotation = false;
        for (int j = 0; j < p; ++j) {
            const auto at = [&](int i) { return f[j + i * p]; };
            if (at(0).number()) {
                for (int i = 0; i < 3; ++i)
                    if (!same_form(at(i), at(i + 1), at(i + 2)) || curvature(at(i), at(i + 1), at(i + 2)) != 0)
                        return false;
                step |= at(0).value != at(1).value;
                continue;
            }
            int period = 0;
            for (int k = 1; k <= 8 && (2 * k + 1) * p <= (int) f.size(); ++k) {
                bool same = true;
                for (int i = 0; i < std::max(k + 1, 5 - k); ++i) {
                    if (at(i).number() || at(i + k).number() || at(i).value != at(i + k).value) { same = false; break; }
                }
                if (same) { period = k; break; }
            }
            if (period == 0) return false;
            cycles[j] = (unsigned char) period;
            rotation |= period > 1;
        }
        return step && rotation;
    }

public:
    // Enable only for a vocabulary that actually spells 0..9 as a consecutive run of ids.
    template<class Bytes>
    static int32_t decimal_zero(size_t count, Bytes bytes) {
        const size_t limit = std::min(count, (size_t) std::numeric_limits<int32_t>::max());
        for (size_t i = 0; i + 10 <= limit; ++i) {
            int d = 0;
            for (; d < 10; ++d) {
                const auto& text = bytes((int32_t) i + d);
                if (text.size() != 1 || text[0] != '0' + d) break;
            }
            if (d == 10) return (int32_t) i;
        }
        return -1;
    }

    // Supported sizes are the complete tiles, never a partial tile between two graph widths.
    static int tile(int64_t room, int maximum) {
        for (int width : {64, 32, 16})
            if (maximum >= width && room >= width) return width;
        return 0;
    }

    // A caller may consult this object once per window. feedback() is for verified proposals only.
    void feedback(int kept_drafts, int offered) {
        if (offered > 0 && kept_drafts < offered) backoff_ = 4;
    }

    // prefix holds already committed reply tokens, anchor is the last emitted token.
    // The tokenizer supplies the first id of a contiguous run for digits 0..9.
    // Failed proposals may leave scratch dirty. No input after the anchor is consulted.
    bool propose(std::span<const int32_t> prefix, int32_t anchor, int32_t zero, std::span<int32_t> scratch) {
        if (backoff_ > 0) { --backoff_; return false; }
        if (prefix.size() < kEvidence - 1 || scratch.empty() || scratch.size() > 63 ||
            zero < 0 || zero > std::numeric_limits<int32_t>::max() - 9) return false;
        auto at = [&](size_t i) { return i < prefix.size() ? prefix[i] : anchor; };
        auto decimal = [&](int32_t x) { return x >= zero && x <= zero + 9; };
        size_t n = prefix.size() + 1;
        const size_t end = n;
        while (n && decimal(at(n - 1))) {
            if (end - n == kMaxDigits) return false;
            --n;
        }
        const size_t partial = end - n;
        // Recent fields in reverse order. No generation-length-dependent allocations.
        std::array<Field, 3 * kPeriod> history;
        int used = 0, numbers = 0;
        while (n && used < (int) history.size()) {
            const int32_t x = at(n - 1);
            if (!decimal(x)) {
                history[used++] = {x, 0};
                --n;
                continue;
            }
            int v = 0, mul = 1, count = 0;
            while (n && decimal(at(n - 1)) && count < kMaxDigits) {
                v += (at(--n) - zero) * mul;
                mul *= 10;
                ++count;
            }
            if (n && decimal(at(n - 1))) break;
            history[used++] = {v, (unsigned char) count};
            ++numbers;
        }
        if (used < kEvidence || numbers < 3) return false;
        std::array<unsigned char, kPeriod> cycles;
        for (int p = 2; p <= used / 3; ++p) {
            const int span = std::max(kEvidence, 3 * p);
            bool varying = false, valid = true, curve = false;
            for (int i = 0; i < span - 2 * p; ++i) {
                const Field c = history[i], b = history[p + i], a = history[2 * p + i];
                if (!same_form(a, b, c)) { valid = false; break; }
                if (c.number() && curvature(a, b, c) != 0) {
                    curve = quadratic(std::span(history).first((size_t) used), p);
                    valid = varying = curve;
                    break;
                }
                varying |= c.number() && c.value != b.value;
            }
            const bool rotating = !valid && columns(std::span(history).first((size_t) used), p, cycles);
            if (rotating) { valid = varying = true; curve = false; }
            if (!valid || !varying) continue;
            size_t w = 0, skipped = 0;
            auto put = [&](int32_t id) {
                if (skipped < partial) {
                    if (id != at(end - partial + skipped)) valid = false;
                    ++skipped;
                } else if (w < scratch.size()) scratch[w++] = id;
            };
            for (int step = 0; valid && w < scratch.size(); ++step) {
                const int idx = p - 1 - step % p;
                const Field c = history[idx], b = history[idx + p];
                if (!c.number()) {
                    const int back = rotating ? cycles[idx] - 1 - (step / p) % cycles[idx] : 0;
                    put(history[idx + back * p].value);
                    continue;
                }
                const int64_t ahead = 1 + step / p;
                int64_t next = c.value + ((int64_t) c.value - b.value) * ahead;
                if (curve)
                    next += curvature(history[idx + 2 * p], b, c) * (ahead * (ahead + 1) / 2);
                if (next < 0 || next > kLimit) { valid = false; break; }
                const bool padded = c.digits > length(c.value) || b.digits > length(b.value);
                int width = length(next);
                // The first decrease in width is ambiguous: 1000 may be followed by 999 or 0999.
                if (!padded && width < c.digits) { valid = false; break; }
                if (padded) width = std::max(width, (int) c.digits);
                int divisor = 1;
                for (int d = 1; d < width; ++d) divisor *= 10;
                while (divisor > 0) {
                    put(zero + (int32_t) (next / divisor % 10));
                    divisor /= 10;
                }
            }
            if (valid && w == scratch.size()) return true;
        }
        return false;
    }

private:
    int backoff_ = 0;
};

}  // namespace basalt::spec
