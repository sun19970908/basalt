#include "basalt/spec/series_draft.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
using basalt::spec::SeriesDraft;
constexpr int32_t zero = 41;
using Tokens = std::vector<int32_t>;
using Draft = std::array<int32_t, 15>;

void append_number(Tokens& a, int value, int pad) {
    const auto digits = std::to_string(value);
    for (int i = (int) digits.size(); i < pad; ++i) a.push_back(zero);
    for (char c : digits) a.push_back(zero + c - '0');
}

bool predict(SeriesDraft& engine, const Tokens& seq, size_t n, Draft& out) {
    return engine.propose(std::span(seq).first(n - 1), seq[n - 1], zero, out);
}
}  // namespace

int run_series_draft_test() {
    int errors = 0;
    const auto check = [&](bool ok, const char* label) {
        if (!ok) { std::printf("FAIL: %s\n", label); ++errors; }
    };
    std::vector<std::string> vocab(51, "x");
    for (int i = 0; i < 10; ++i) vocab[zero + i] = std::to_string(i);
    const auto bytes = [&](int32_t id) -> const std::string& { return vocab[(size_t) id]; };
    check(SeriesDraft::decimal_zero(vocab.size(), bytes) == zero, "derive digits at the vocabulary boundary");
    vocab[zero + 5] = "05";
    check(SeriesDraft::decimal_zero(vocab.size(), bytes) == -1, "reject multi-byte and missing digits");

    SeriesDraft engine;
    Draft out{};
    Tokens seq;
    for (int row = 0; row < 300; ++row) {
        seq.push_back(1000);
        append_number(seq, row, 0);
        seq.push_back(1100 + row % 3);
        append_number(seq, 1020 - row, 4);
        seq.push_back(1400);
        append_number(seq, 7 * row, 0);
        seq.push_back(1500);
    }
    size_t count = 0;
    for (size_t n = 1; n + out.size() <= seq.size(); ++n) {
        if (!predict(engine, seq, n, out)) continue;
        ++count;
        check(std::equal(out.begin(), out.end(), seq.begin() + n), "step, cycle, padding or partial field");
    }
    check(count > seq.size() / 2, "recognize the repeated structure");
    check(predict(engine, seq, seq.size(), out), "predict from the final row");
    engine.feedback(2, 15);
    for (int i = 0; i < 4; ++i) check(!predict(engine, seq, seq.size(), out), "back off after a mismatch");
    check(predict(engine, seq, seq.size(), out), "resume after backoff");

    // Only a verified prefix plus one target token can escape a speculative window.
    Tokens altered = seq;
    const size_t split = altered.size() / 2;
    altered[split] = 20001;
    Tokens committed;
    for (size_t i = 0; i < altered.size();) {
        const bool proposed = i > 0 && predict(engine, committed, i, out);
        int accepted = 0;
        while (proposed && accepted < (int) out.size() && i < altered.size() && out[accepted] == altered[i]) {
            committed.push_back(out[accepted++]);
            ++i;
        }
        if (proposed) engine.feedback(accepted, (int) out.size());
        if (i < altered.size()) committed.push_back(altered[i++]);
    }
    check(committed == altered, "a changed field always follows the verifier");

    Tokens plain(400, 90), constant, wrap;
    for (int i = 0; i < 50; ++i) {
        constant.push_back(1000);
        append_number(constant, 23, 2);
        wrap.push_back(1000);
        append_number(wrap, 999999950 + i, 0);
    }
    wrap.push_back(1000);
    check(!predict(engine, plain, plain.size(), out), "no digits");
    check(!predict(engine, constant, constant.size(), out), "no changing field");
    check(!predict(engine, wrap, wrap.size(), out), "refuse a ten-digit projection");
    check(!engine.propose(seq, zero, -1, out), "unsupported vocabulary");
    check(!engine.propose(seq, zero, zero, {}), "empty window");
    std::array<int32_t, 64> too_many{};
    check(!engine.propose(seq, zero, zero, too_many), "too many drafts");

    // Changing differences, including a turn, a partially emitted number, and multiple
    // independent columns. Fixed-seed generated series are disjoint from the timing fixtures.
    size_t checked = 0;
    std::mt19937 gen(709);
    for (int run = 0; run < 96; ++run) {
        const int inc = 1 + (int) (gen() % 19);
        const int shift = (int) (gen() % 35);
        const int start = (int) (gen() % 131);
        Tokens a;
        for (int i = 0; i < 81; ++i) {
            a.push_back(6200);
            append_number(a, start + i, 0);
            a.push_back(6900);
            append_number(a, inc * (i - shift) * (i - shift), 6);
            a.push_back(6010);
            append_number(a, i * (i + 1) / 2, 0);
            a.push_back(6070 + (i % 2));
        }
        SeriesDraft policy;
        std::array<int32_t, 63> buf{};
        for (size_t i = 1; i + buf.size() < a.size(); i += 1 + gen() % 11) {
            const size_t len = 1 + gen() % buf.size();
            const auto s = std::span(buf).first(len);
            if (!policy.propose(std::span(a).first(i - 1), a[i - 1], zero, s)) continue;
            check(std::equal(s.begin(), s.end(), a.begin() + i), "constant second differences");
            ++checked;
        }
    }
    check(checked > 10000, "changing increments across digit boundaries");
    Tokens cubes, excessive, negative;
    for (int i = 0; i < 48; ++i) {
        for (auto* t : {&cubes, &excessive, &negative}) t->push_back(5100);
        append_number(cubes, i * i * i, 0);
        append_number(excessive, 1000000000 - 48 * 48 + i * i, 0);
        append_number(negative, 48 * 48 - 1 - i * i, 4);
    }
    for (auto* t : {&cubes, &excessive, &negative}) {
        t->push_back(5100);
        check(!predict(engine, *t, t->size(), out), "reject a changing second difference or invalid next number");
    }
    std::printf("series: %zu quadratic continuations checked\n", checked);

    for (int max : {8, 16, 32, 64}) {
        for (int remain = 0; remain < 131; ++remain) {
            int n = SeriesDraft::tile(remain, max);
            check((n == 0 || n == 16 || n == 32 || n == 64) && n <= remain && n <= max &&
                  (max < 16 || n == max || remain < std::max(16, n * 2)), "only complete supported tiles fit");
        }
    }
    {
        Tokens dates;
        for (int n = 0; n < 90; ++n) {
            dates.push_back(710);
            append_number(dates, n + 1, 0);
            dates.push_back(712);
            dates.push_back(720 + n % 3);
            dates.push_back(712);
            dates.push_back(730 + n % 7);
            dates.push_back(712);
            append_number(dates, n * 5, 4);
            dates.push_back(740);
        }
        // The first 17 rows do not contain even one complete 21-row combined period.
        std::array<int32_t, 63> b{};
        for (size_t cut = 17 * 13; cut + b.size() < dates.size(); ++cut) {
            SeriesDraft column;
            check(column.propose(std::span(dates).first(cut - 1), dates[cut - 1], zero, b) &&
                  std::equal(b.begin(), b.end(), dates.begin() + cut), "two independent labels in a numbered table");
        }
    }

    std::mt19937 rnd(907);
    for (int j = 0; j < 5000; ++j) {
        Tokens data(1 + rnd() % 900);
        for (int32_t& id : data) id = (rnd() % 3 == 0) ? zero + (int32_t) (rnd() % 10) : (int32_t) (rnd() % 200000);
        check(!predict(engine, data, data.size(), out), "random input should not match");
    }
    std::printf("series: %zu exact continuations, 5000 random cases, %d errors\n", count, errors);
    return errors ? 1 : 0;
}
