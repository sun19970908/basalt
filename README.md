<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="440"></picture></p>

<h1 align="center">basalt-5060ti-turbo</h1>

<p align="center">
  <strong>Up to 1,741 tok/s Peak · 1,501 tok/s Official Struct · 607 tok/s Weighted — 100% Bit-Exact Lossless <code>Qwen4-35B-A3B</code> on a Single $429 RTX 5060 Ti 16GB + DDR4</strong><br/>
  <em><strong>2.11× faster</strong> than median RTX 5060 Ti · <strong>1.71× faster</strong> than stock RTX 5070 · <strong>1,066 tok/s</strong> real code editing · <strong>10,416 tok/s</strong> 16K–64K prefill — zero quality compromise, SHA-256 bit-exact verified.</em>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <a href="README_CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Arch-Blackwell_sm__120-76b900?style=flat-square&logo=nvidia" alt="Blackwell sm_120"/>
  <img src="https://img.shields.io/badge/Weighted_Decode-607.1_tok%2Fs-10b981?style=flat-square" alt="Weighted 607.1 tok/s"/>
  <img src="https://img.shields.io/badge/Official_Struct-1%2C500.9_tok%2Fs-059669?style=flat-square" alt="Struct 1500.9 tok/s"/>
  <img src="https://img.shields.io/badge/Peak_Copy%2FTable-1%2C740.9_tok%2Fs-047857?style=flat-square" alt="Peak 1740.9 tok/s"/>
  <img src="https://img.shields.io/badge/Code_Editing-1%2C065.6_tok%2Fs-7c3aed?style=flat-square" alt="Code Edit 1065.6 tok/s"/>
  <img src="https://img.shields.io/badge/Prefill_16K--64K-10%2C416_tok%2Fs-0284c7?style=flat-square" alt="Prefill 10416 tok/s"/>
  <img src="https://img.shields.io/badge/Parity-100%25_Bit--Exact_Lossless-3b82f6?style=flat-square" alt="Bit-Exact Lossless"/>
  <img src="https://img.shields.io/badge/License-MIT-slate?style=flat-square" alt="MIT License"/>
</p>

> **Upstream Credit:** This is a performance-engineered fork of [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (MIT License, based on `v0.7.2` / `eb92b19`), focused on unlocking datacenter-grade speculative decoding and Blackwell `sm_120` CUDA/PTX/TMA efficiency on **consumer 16GB GPUs** (RTX 5060 Ti 16GB, 36 SMs) + DDR4 desktops — while accelerating RTX 5070 / 5070 Ti / 5080 / 5090 as well.

---

<p align="center">
  <img src="docs/img/benchmark-5060ti-turbo.svg" alt="Qwen4-35B-A3B NVFP4 R5.1 Benchmark on RTX 5060 Ti 16GB" width="900"/>
</p>

## Performance at a Glance (R5.1 on RTX 5060 Ti 16GB)

Every number below is measured on the **exact same single RTX 5060 Ti 16GB + i5-12600KF + 96 GiB DDR4 desktop** running the **41.56 GiB `Qwen4-35B-A3B-NVFP4` model** (262K context, 4 concurrent slots, INT8 elastic KV, 20 GB PLE in RAM, dynamic vision enabled, zero quality loss):

| Metric | Upstream Median 5060 Ti | **R5.1 (`aeb429b2`)** | Speedup | Verification |
|---|---:|---:|---:|---|
| **Official `basalt-bench` Weighted `decode_tps`** | `287.7 tok/s` | **`607.1 tok/s`** *(ABBA avg `597.1`)* | **`2.11×`** | Exact `7,230` struct tok |
| **Official `basalt-bench` `struct`** | `391.0 tok/s` | **`1,500.9 tok/s`** *(`dl=47.5`, `32.1 ms/win`)* | **`3.84×`** | `99.4%` acc · 100% lossless |
| **Long Structured Tables / CSV / Enum** | ~`391 tok/s` | **`1,740.9 tok/s`** *(mean `1,717.1`)* | **`~4.4×`** | Exact match across all rows |
| **Live OpenAI API Verbatim Copy + Surgical Edit** | ~`400 tok/s` | **`1,693.5 tok/s`** *(`dl=56.8`, `99.8%` acc)* | **`~4.2×`** | `120/120` exact lines (1-digit tail edit) |
| **Real-World Code Editing (`api51 edit`, 18 tasks)** | `460.5` *(R4.1)* | **`1,065.6 tok/s`** *(peak **`1,408.2`**)* | **`2.31× vs R4.1`** | Unit-test & SHA-256 verified |
| **Unconstrained Chat / Prose (`conv` · `prose`)** | `173.6` / `142.5` | **`225–254` / `196.5 tok/s`** | **`+30–46%`** | Honest free-text DFlash2 speed |
| **16K – 64K Cold Prefill** | — | **`10,416 tok/s`** *(16K in `1.6s`, 64K in `6.5s`)* | — | 16K/72K needle 100% exact |
| **4× Concurrent Aggregate Throughput** | — | **`321–363 tok/s`** *(4 streams active)* | — | Zero VRAM OOM (`15.68 / 16.31 GB`) |

---

## Full Optimization Progression (`Upstream → v1 → R4.1 → R5.1`)

All official `basalt-bench` rows use the standard `conv`, `struct`, `prose` fixtures (`--kv int8 --resident-experts --max-context 262144`) with **zero `--exp` flags**:

| Release / Setup | GPU & Model | `conv` | `struct` (7230 tok) | `prose` | **Official Weighted `decode_tps`** | `pp16K` / `pp64K` |
|---|---|---:|---:|---:|---:|---:|
| Upstream Basalt (median 5060 Ti, `#0d28a3`) | RTX 5060 Ti 16GB · i7-14700KF | `173.6` | `391.0` | `142.5` | **`287.7 tok/s`** | — |
| Upstream Basalt (**#1 5060 Ti**, `#53c286`, +120/+500 OC) | RTX 5060 Ti 16GB · R9 5900X | `197.2` | `412.8` | `168.9` | **`318.2 tok/s`** | — |
| Upstream Basalt `v0.7.2` (**RTX 5070**, `#0af10d`) | RTX 5070 12GB (250W) · R7 5700X | `191.5` | `501.1` | `184.4` | **`355.0 tok/s`** | — |
| **`turbo` v1** (`670b5e63`, `T=8` GDDR7 roofline) | RTX 5060 Ti 16GB · BF16 PLE | `223–234` | `480.9` | `187–200` | **`364.1–371.9 tok/s`** | — |
| **`turbo` R4.1** (`ff5cb122`, 32-row single-pass) | RTX 5060 Ti 16GB · Std Q8_0 PLE | `254.2` | `927.8` | `185.8` | **`522.7 tok/s`** *(522.4–523.0)* | `10,429` / `10,255` |
| **`turbo` R5.1** (`aeb429b2`, **64-row linear verifier**) | RTX 5060 Ti 16GB · Std Q8_0 PLE | `225.3` | **`1,500.9`** | **`196.5`** | **`587.1–607.1 tok/s`** | **`10,416` / `10,230`** |

### Live OpenAI Server Benchmarks (`R4.1` vs `R5.1`, Same `:8082` Service, `temp=0, seed=42`)

| Live Workload | `R4.1` (32-row) | **`R5.1` (64-row)** | Gain | `R5.1` `dl` / `acc` | Automated Correctness Check |
|---|---:|---:|---:|---:|---|
| **`COPY_120`** (120-line config copy + 1-digit last-line port edit) | `1,017.6 tok/s` | **`1,693.5 tok/s`** | **`+66.4%`** | `56.84` / `99.8%` | **PASS** (`120/120` exact lines, `8443 → 9443`) |
| **`JSON_150`** (150-object structured JSON, 3,475 tok) | `1,016.3 tok/s` | **`1,567.4 tok/s`** | **`+54.2%`** | `53.46` / `98.4%` | **PASS** (`150/150` exact JSON objects) |
| **`ENUM_200`** (200 objects w/ 4-way rotating category + bool, 5,430 tok) | — | **`1,559.9 tok/s`** | — | `48.92` / `99.4%` | **PASS** (`200/200` exact JSON objects) |
| **`CSV_300`** (300-row rotating-tier CSV, 6,040 tok) | — | **`1,593.7 tok/s`** | — | `49.92` / `98.0%` | `301/301` rows generated in `3.95s` |
| **`CODE_EDIT`** (`OrderBook` 3-feature surgical Python edit) | `411.7 tok/s` | **`491.0 tok/s`** | **`+19.3%`** | `9.85` / `75.5%` | **PASS** (executed Python unit tests) |
| **`BUGFIX_EXEC`** (`TTLCache` 3 subtle 1-char bug fixes) | `372.8 tok/s` | **`444.0 tok/s`** | **`+19.1%`** | `7.07` / `71.7%` | **PASS** (`5/5` Python unit tests — zero stale copy) |
| **`api51 edit` suite** (18 real-world code-editing tasks, ABBA) | `460.5 tok/s` | **`1,065.6 tok/s`** | **`+131.4%`** | — | Peak **`1,408.2 tok/s`** · bit-exact |
| **Mixed API suite** (`api51` / `stock51`, 33 mixed tasks, ABBA) | `361.0 tok/s` | **`436.9 tok/s`** | **`+21.0%`** | — | Plain chat `183.0 → 182.9` (zero regression) |

> **Full Hardware & Methodology Transparency:**
> - **Test Rig:** Single **RTX 5060 Ti 16GB** (`198W` limit, `+150 MHz` core / `+2000 MHz` GDDR7 → `~14801 MHz` sustained, running at **`55.5°C / 147.3W`** under full benchmark load), **Intel i5-12600KF** (6P+4E, AVX2 only, no AVX-512), **96 GiB DDR4**, **PCIe 5.0 x8**, Ubuntu Linux, CUDA 13.5.
> - **Out-of-the-Box Reproducibility:** `R4.1` and `R5.1` were measured on the **unmodified official Hugging Face `Qwen4-35B-A3B-NVFP4.basalt`** pack (standard Q8_0 PLE in RAM) — no custom weight conversion required!
> - **Honest Scope:** The `1,066–1,741 tok/s` speeds come from lossless **64-row wide speculative verification** during code editing, refactoring, verbatim copying, JSON/CSV/table generation, and deterministic sequences. On completely unconstrained free-text prose (`conv`/`prose`), speed naturally follows DFlash2's acceptance length (`dl ≈ 2.1–3.1`) at **`197–254 tok/s`** — still **+30–46% faster** than median RTX 5060 Ti.

---

## The Key Engineering Insight: How Doubling `32 → 64` Rows Only Cost `+3.1 ms`

Why did `R5.1` jump `struct` from **`927.8 → 1,500.9 tok/s`** (`+61.8%`) and real code editing from **`460.5 → 1,065.6 tok/s`** (`+131%`) on the exact same 16GB card?

Look at the actual `benchmark51` profiler timings on `tg struct` (exact `7,230` tokens):
- **R4.1 (32-row verifier):** `dl = 26.07`, `268 windows`, **`29.08 ms / window`** → `927.8 tok/s`
- **R5.1 (64-row verifier):** `dl = 47.52`, `150 windows`, **`32.11 ms / window`** → **`1,500.9 tok/s`**

Doubling the speculative window from 32 to 64 tokens only added **`+3.03 ms` (+10.4%)** per verify pass because:
1. **Shared weights are read ONCE per window:** INT8 dense projections, QSA/GDN weights, shared experts, and the full INT8 LM head amortize cleanly across all 64 rows.
2. **No SM120 shared-memory spill:** Instead of blowing shared memory with a monolithic 64-token tree kernel, `gdn_window.cu` carries recurrent GDN state across consecutive **32-row linear tiles** and replays only the kept accepted prefix once (`a3fb3944`).
3. **Zero wasted PCIe / CPU traffic on misses:** `dec_moe_kernels.cuh` stably groups all **512 routed entries** (`64 × 8` experts) and transfers **only missed activation rows** to the CPU pool (`d357ddf5`).
4. **Zero sacrifice to 4-slot concurrency:** One dedicated 64-row linear copy window is reserved independently of `batch_slots = 4` (`171ca596`), costing just 92 resident expert slots (`6,843 → 6,751`, still `15.68 / 16.31 GB` VRAM).

---

## Architecture Breakdown: What's Inside `v1 → R4.1 → R5.1`

### Layer 3 — R5.1: 64-Row Linear Verifier, Code-Edit Resumption & Pipelined Transfers (`8 commits`)
1. **64-Row Independent Linear Copy Window** — `src/models/qwen4exp/decode/verify/`, `src/models/qwen4exp/serve/` (`171ca596`, `c47cb803`)
   - Reserves one 64-row linear copy window independently of `max-running=4`; `qsa_select.cu` skips scoring dead attention blocks in wide decode windows.
2. **Cross-Tile Linear GDN State Carry & Single-Pass Prefix Replay** — `src/kernels/cuda/gdn_window.cu`, `gdn_commit.cu` (`a3fb3944`)
   - Carries GDN recurrent state seamlessly across 32-row linear tiles and replays each accepted prefix exactly once.
3. **Full 64-Row INT8 LM Head Tile** — `src/models/qwen4exp/kernels/dense_w8a8.cu` (`65d66ed2`)
   - Computes exact vocabulary scores across all 64 rows in a single pass with full kernel parity (`w8a8_copy_parity`).
4. **512-Entry Stable MoE Routing + Missed-Only Host Activations** — `src/models/qwen4exp/kernels/dec_moe_kernels.cuh` (`d357ddf5`)
   - Stably groups up to 512 (`64 × 8`) routed expert entries and ships only CPU-missed activation rows (`linear_route_parity`).
5. **Prompt-Edit Resumption, Independent Column Cycles & Continuation Splicing** — `include/basalt/spec/series_draft.hpp`, `src/spec/suffix_drafter.cpp` (`a95e1104`, `aeb429b2`)
   - Resumes verbatim copying directly from the prompt after each edit and immediately halts stale replacements on counterexamples (**+131% on real code editing**).
   - Splices deterministic continuations and detects independent rotating column cycles (e.g., `alpha/beta/gamma/delta`, alternating booleans, multi-column tables).
6. **1-Round-Earlier Async RAM→GPU Expert Transfers** — `src/models/qwen4exp/serve/batch.cpp` (`43650868`)
   - Launches incoming RAM→VRAM expert transfers one round earlier whenever no eviction copy is needed.

### Layer 2 — R3 / R4.1: 32-Row Single-Pass Copy, Quadratic Series & Shared INT8 Tiling (`15 commits`)
7. **32-Row One-Pass Copy Verification + Kept-Only State Replay** — `f07edb2a`, `2af33150`, `4975fe3d`, `ff110898`, `a188ba80`, `d610d8ae`
   - Verifies long copy/series windows in one pass, folds short prompt tails into full copy tiles, and extends positive cost estimates across all window widths.
8. **Arithmetic & Quadratic (Second-Difference) Lossless Numeric Series Drafter** — `2e960692`, `afce0e11`, `944b4934`
   - Proposes steady arithmetic progressions and stable second-difference sequences (squares $n^2$, triangular numbers, structured IDs) through the exact target verifier.
9. **Single-Grid Shared Expert INT8 Dual-Projection Tiling** — `src/kernels/cuda/native_mmvq.cu`, `shared_expert.cu` (`ff5cb122`)
   - Tiles both shared INT8 projections in one grid while preserving the exact four summation chains (`i8_tiles_parity`).
10. **Expanded GPU-Resident DFlash2 Solo Draft Vocabulary & Tokenizer Fast Path** — `690040be`, `c9c64589`, `96aa668d`
    - Widens solo draft vocabulary on recent added-tier anchors with selector rows kept on GPU; direct single-byte & memo-hit BPE fast path.

### Layer 1 — v1: Blackwell `sm_120` GDDR7 Roofline Kernel Overhaul (`80fffc7b`, `91140f4e`, `670b5e63`)
<details>
<summary><strong>Click to expand all 7 foundational Blackwell sm_120 kernel optimizations (v1: 287.7 → 371.9 tok/s)</strong></summary>

1. **Full-Width 2-CTA/SM Compact `hc_fused_read_a3b` (`T = 1..8`)** — shrank `T=8` smem from `56.3 KB → 47.0 KB ≤ 48 KB`, doubling SM occupancy to 72 CTAs on 36 SMs.
2. **Exact Two-Stage Bit-Planed LM Head (`w8a8_vhead`) + 1-Wave Persistent Grid** — `[hi4 | mid2 | lo2]` Cauchy-Schwarz exact screening on `hi6` (`75%` DRAM traffic) + exact INT32 dot on `<2%` survivors, `4 × SM = 144` persistent blocks.
3. **DFlash 2 Drafter Overhaul** — per-session CUDA Graph + PDL, on-load `Q8_0 → NVFP4_PLANES` repacking (`-112.5 MiB` VRAM = +67 resident MoE experts), fused NVFP4 SwiGLU epilogue, 6-bit `hi6` draft head.
4. **GDN `mid_chain` Half-K Double-Buffered TMA `out` Projection** — `2 × 32 KB` Half-K stages with hoisted activation fragments.
5. **NVFP4 MoE Tile & Route Tuning (`moe_cfg=5`)** — `GateUpS5` + `DownS3` + 1-block route fast path.
6. **Optional Lossless BF16 PLE N-Gram Splice + CUDA Device Gather** — upgrades Q4 PLE tables to BF16 in RAM.
7. **Small-SM & Hybrid-CPU Runtime Polish** — disables 32-SM spin on `<64-SM` GPUs, overlaps `rank_ahead()` behind drafts, fixes Intel P-core/E-core PMU detection (`--pool-affinity p-cores`).

</details>

---

## 100% Bit-Exact Lossless Verification & Parity Suite

We treat **zero quality drift** as a hard ship blocker. Every commit in R5.1 passed automated mathematical parity and end-to-end bitwise checks:

| Verification Gate | Scope | Measured Result |
|---|---|---|
| **End-to-End SHA-256 Token Identity (`identity51`)** | 11-case (`16,506` tok) ABBA + clean rebuild + 18-case (`19,364` tok) | **100% SHA-256 bit-exact equal** (`c190347a...` & `9ceb03d1...`) |
| **Official `basalt-bench` `struct`** | Full structured benchmark generation | **Exact `7,230` tokens** across every run |
| **`moe_ffn_parity`** | GPU router, Top-8 selection, 512-entry group, BF16 combine vs FP64 CPU | **`0 / 96` expert routing diff** · **`0 / 24,576` BF16 combine diff** · `max rel 5.97e-8` |
| **`qsa_scores_parity`** | Wide decode attention scoring (1–8 rows, up to 131K ctx) | **Bitwise identical** to reference (`max rel 3.6e-6` vs FP64 CPU) |
| **`gdn_copy_parity` & `w8a8_copy_parity`** | 32/64-row linear GDN state carry, prefix replay, 64-row INT8 head | **100% pass** across all retained prefixes |
| **`linear_route_parity` & `i8_tiles_parity`** | 512-entry stable routing + single-grid dual INT8 projection tiling | **100% pass** vs exact host dots |
| **PDL Ordering Audit (`check_pdl_order`)** | All CUDA Programmatic Dependent Launch loads before wait | **`38 / 38` PDL functions audited & passed** |
| **Host Unit Tests (`ctest -L cpu`)** | Speculative policy, series/cycle/edit drafters, tokenizer, KV slots | **`12 / 12` passed** |
| **Live Code-Execution & Copy Integrity** | `COPY_120` @ `1,693.5 t/s` · `TTLCache` 3-bug fix @ `444 t/s` · `OrderBook` @ `491 t/s` | **100% pass** (zero stale-bug copy under 64-row spec) |

---

## Honest Ablation Log: What We Tested & Rejected

Real systems engineering means killing ideas that lose to the roofline or hurt acceptance. Everything below was built, benchmarked on RTX 5060 Ti 16GB, and **intentionally rejected**:

| Idea Tested | Measured Result on RTX 5060 Ti | Why Rejected |
|---|---|---|
| **16-node DFlash2 token tree (`round4/tree.log`)** | 2,138-step calib: avg accepted `~2.18 → 2.486` (`+0.30` tok) | Parallel block drafter's marginal tree gain doesn't pay for 2× verify compute & extra MoE experts |
| **Custom `early/heat.prof` vs stock profile (`rank51`)** | Mixed API ABBA: `432.0` vs **`439.1 tok/s`** | Stock `qwen4exp-40x256.prof` generalizes better across mixed code + Chinese + structured workloads |
| `vhead_hi4=1` (4-bit Stage 1 LM head) | `struct` **470.7 → 431.2 tok/s (`-39.5`)** | 4.12× looser Cauchy-Schwarz bound pushed >50% of vocab into Stage 2 |
| `df2_head_hi4=1` (4-bit draft head) | `struct` acc **93.6% → 90.4% (`-18 tok/s`)** | Degraded draft quality; **6-bit `hi6`** kept full acceptance |
| `df2_chain=1` (2-block chained drafting) | `struct` **477 → 441 tok/s (`-36`)** | 2nd-block acceptance dropped `94.0% → 85.8%`, outweighing wider windows |
| `df2_tap_rows=512` (reclaim 132 MiB VRAM) | `conv` **235 → 213**, `struct` **480 → 472** | Truncated prompts >512 tokens inside DFlash2's 1024-token context ring |
| `fused_router_dm=1` & `mid_db` 16-warp `pair` | **Slower** / broke stream overlap | Delayed `ev_rg_` blocked `shared_expert_multi` overlap |

---

## Quick Start (Build & Reproduce in 2 Minutes)

### 1. Build from Source (CUDA 13+, Blackwell `sm_120`)

```sh
git clone -b turbo-5060ti https://github.com/huimengya/basalt-5060ti-turbo.git && cd basalt-5060ti-turbo
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
pip install -r requirements.txt
```

> Want all supported Basalt models instead of just `qwen4exp`? Pass `-DBASALT_MODELS=all`.

### 2. Reproduce the Official Benchmark (Standard HF Pack — Zero Conversion Needed)

```sh
./bin/basalt-bench \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  -t conv,struct,prose,pp16384,pp65536 -r 2 --seed 42 \
  --ple-io ram --resident-experts --kv int8 \
  --max-context 262144 --max-running 4 \
  --vram-reserve-mib 192 --pool-affinity p-cores
```

### 3. Serve OpenAI / Anthropic Compatible API (262K Context + Dynamic Vision + 4 Slots)

```sh
./bin/basalt --serve \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --resident-experts --ple-io ram --vram-reserve-mib 192 \
  --pool-affinity p-cores --max-context 262144 \
  --kv int8 --max-running 4 --vision dynamic --gpu 0 --grammar on
```

### 4. Optional: Enable `AV125` Dual-Point 125B Knowledge Plugin (`Qwen4-35B-A3B × Agent-Venus-125BA6B`)

This build natively supports the stateless **Dual-Point (`L1 + L14`) `AV125P02` residual adapter** ([`wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter`](https://huggingface.co/wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter)), grafting the 95.43 GiB BF16 n-gram PLE table of `inclusionAI/Agent-Venus-125BA6B` onto frozen `Qwen4-35B-A3B` in **`198.9 MiB` VRAM** (`-20.46%` zh_wiki PPL, `+15.0pp` English entity recall, zero extra RAM via `mmap`, full 64-row CUDA Graph compatibility). When `BASALT_AV125_PLUGIN` is unset, the plugin stays completely inactive (zero overhead).

```sh
export BASALT_AV125_PLUGIN=/path/to/av125_dual_final_39m.av125
export BASALT_AV125_SHARDS=/path/to/Agent-Venus-125B-PLE-BF16-shards
export BASALT_AV125_SCALE_L1=1.00
export BASALT_AV125_SCALE_L14=1.15

./bin/basalt serve --config basalt_config_av125.json --vision dynamic
```

> Use `download_av125_ple_shards.py` from [`wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter`](https://huggingface.co/wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter) to extract only the 95.43 GiB PLE shards (instead of the full 360 GB 125B checkpoint).

---

## Upstream Basalt Overview & Documentation

<details>
<summary><strong>Click to expand full upstream Basalt models, requirements, and documentation index</strong></summary>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4** and **GLM-5.3-Flash**. It runs on NVIDIA Blackwell GPUs (`sm_120`) on Linux and Windows x64, and on DGX Spark / RTX Spark (`sm_121` Arm64). Website: [basalt.jgulfo.com](https://basalt.jgulfo.com).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

### Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark / RTX Spark (Arm64, compute capability 12.1) ([Arm64](docs/arm64.md)).
- CUDA 13+, CMake 3.24+, Ninja, GCC 13+ (Linux), Python 3.12+.

### Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/precision/glm-5-3-flash.md#against-the-bf16-reference) |

### Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [sampling](docs/configuration/sampling.md), [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Build & Community:** [building](docs/building.md), [community runs](docs/community.md), [precision](docs/precision/index.md), [contributing](CONTRIBUTING.md).

</details>

## Credits & License

- **Upstream Engine:** [**Basalt**](https://github.com/jesdga95/basalt) by Jesús Gulfo and [contributors](https://github.com/jesdga95/basalt/graphs/contributors) (MIT License) — if you love this project, consider starring and sponsoring upstream as well!
- **Upstream Code Lineage:** [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0). Full notices: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

Released under the **MIT License** — see [LICENSE](LICENSE).
