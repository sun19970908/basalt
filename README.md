<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="440"></picture></p>

<h1 align="center">basalt-5060ti-turbo</h1>

<p align="center">
  <strong>364–372 tok/s (481 tok/s code/JSON) Bit-Exact Lossless <code>Qwen4-35B-A3B</code> on a Single $429 RTX 5060 Ti 16GB + DDR4</strong><br/>
  <em>Pushing Blackwell <code>sm_120</code> 16GB GPUs to 98.5% of sustained GDDR7 bandwidth — outperforming stock RTX 5070 with zero quality loss.</em>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <a href="README_CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Arch-Blackwell_sm__120-76b900?style=flat-square&logo=nvidia" alt="Blackwell sm_120"/>
  <img src="https://img.shields.io/badge/Decode_Peak-371.9_tok%2Fs-10b981?style=flat-square" alt="Peak 371.9 tok/s"/>
  <img src="https://img.shields.io/badge/Code%2FJSON-480.9_tok%2Fs-059669?style=flat-square" alt="Struct 480.9 tok/s"/>
  <img src="https://img.shields.io/badge/Quality-100%25_Bit--Exact_Lossless-3b82f6?style=flat-square" alt="Bit-Exact Lossless"/>
  <img src="https://img.shields.io/badge/License-MIT-slate?style=flat-square" alt="MIT License"/>
</p>

> **Upstream Credit:** This is a performance-engineered fork of [**jesdga95/basalt**](https://github.com/jesdga95/basalt) (MIT License, based on `v0.7.2` / `eb92b19`), focused on squeezing every last lossless millisecond out of **consumer 16GB Blackwell GPUs** (RTX 5060 Ti 16GB, 36 SMs) and DDR4/hybrid-CPU desktops — while benefiting RTX 5070 / 5070 Ti / 5080 / 5090 as well.

---

<p align="center">
  <img src="docs/img/benchmark-5060ti-turbo.svg" alt="Qwen4-35B-A3B NVFP4 Benchmark Comparison" width="880"/>
</p>

## Benchmark Results (`Qwen4-35B-A3B` NVFP4 + Lossless BF16 PLE)

All numbers measured with the official `basalt-bench` suite (`conv`, `struct`, `prose`, `--kv int8`, `--resident-experts`, `--max-context 262144`) with **zero `--exp` flags** (100% default out-of-the-box config).

| Setup | GPU & Platform | `conv` | `struct` (greedy) | `prose` | Official Weighted `decode_tps` | Quality Parity |
|---|---|---:|---:|---:|---:|---|
| Upstream Basalt (median 5060 Ti, `#0d28a3`) | RTX 5060 Ti 16GB · i7-14700KF · PCIe 5.0 x8 | `173.6` | `391.0` | `142.5` | **`287.7 tok/s`** | Reference |
| Upstream Basalt (**#1 5060 Ti**, `#53c286`, +120/+500 OC) | RTX 5060 Ti 16GB · R9 5900X · 126GB RAM | `197.2` | `412.8` | `168.9` | **`318.2 tok/s`** | Reference |
| Upstream Basalt `v0.7.2` (**RTX 5070**, `#0af10d`) | RTX 5070 12GB (250W) · R7 5700X · 64GB | `191.5` | `501.1` | `184.4` | **`355.0 tok/s`** | Reference |
| **`basalt-5060ti-turbo`** (`--seed 42`, `-r 3` avg) | RTX 5060 Ti 16GB · i5-12600KF · 96GB DDR4 | **`223 ± 10`** *(peak `234.0`)* | **`478 ± 2`** *(peak **`480.9`**)* | **`187 ± 12`** *(peak `200.0`)* | **`364.1 tok/s`** *(peak **`371.9`**)* | **6/6 runs exact `7230` tokens (94.0% acc)** |
| **`basalt-5060ti-turbo`** (Live no-seed, `-r 3` avg) | RTX 5060 Ti 16GB · i5-12600KF · 96GB DDR4 | **`224 ± 19`** *(peak `238.3`)* | **`476 ± 2`** *(peak `478.2`)* | **`178 ± 3`** | **`360.1 tok/s`** *(peak **`367.9`**)* | **Exact target distribution (Leviathan)** |

> **Full Hardware Transparency:** Our test rig uses an **RTX 5060 Ti 16GB** (`198W` power limit, `+150 MHz` core / `+2000 MHz` GDDR7 -> `~14801 MHz` sustained @ P1 `64°C`), **Intel i5-12600KF** (6P+4E, AVX2, no AVX-512), **96 GiB DDR4**, **PCIe 5.0 x8**, Ubuntu Linux, CUDA 13.5. Notice the upstream #1 5060 Ti (`318.2 tok/s`) was also overclocked (`+120/+500`); our pure kernel & runtime optimizations deliver **+46 to +54 tok/s** over the #1 upstream 5060 Ti and **+76 tok/s (+26.5%)** over the median 5060 Ti, with **zero target logit or sampling approximation**.

### Hardware Bandwidth Roofline Check (`T = 8`, `struct`)

At `T = 8` (`dl = 6.79`, `94.0%` acceptance -> `~7.40` accepted tokens/window), every verify + draft step reads **~4.59 GB** of VRAM traffic (`1.42 GB` dense INT8 + `2.12 GB` resident NVFP4 MoE hits + `0.41 GB` exact two-stage LM head + `0.45 GB` QSA/HC + `0.19 GB` DFlash2). Against sustained practical GDDR7 bandwidth (`~430–450 GB/s`), the physical hardware ceiling is **~487 tok/s** — **`basalt-5060ti-turbo` reaches `480.9 tok/s` (~98.5% of physical roofline)**.

---

## What Changed Under the Hood (All 100% Lossless)

Every single optimization below preserves **exact target model logits and sampling distribution** (`struct = 7230` tokens bit-exact across every verification run):

1. **Full-Width 2-CTA/SM Compact `hc_fused_read_a3b` (`T = 1..8`)** — `src/models/qwen4exp/kernels/hc_fused.cu`
   - Eliminated `u.px` (`-4 KB`) and safely aliased `u.g` onto dead `u.lo` post-MMA (`-4 KB`), shrinking `T = 8` shared memory from `56.3 KB` down to **`47.0 KB ≤ 48 KB`**.
   - Doubles SM occupancy from 36 CTAs to **72 CTAs (2 CTAs/SM)** on RTX 5060 Ti across all window widths `T = 1..8` — clearing all 50 hyper-connection reads in a single wave (`+3.6 tok/s` on `struct`, `+2.7 tok/s` on `prose` on top of `T=1..4`).
2. **Exact Two-Stage Bit-Planed LM Head (`w8a8_vhead`) + 1-Wave Persistent Grid** — `src/models/qwen4exp/kernels/dense_w8a8.cu`
   - Packs INT8 LM head rows in-place into `[hi4 | mid2 | lo2]` with exact per-row Cauchy-Schwarz residual norms. Stage 1 screens on `hi6` (`75%` DRAM traffic); Stage 2 computes the **exact INT32 dot product (`4*hi6 + lo2`)** only on `<2%` guaranteed survivors.
   - Removed 24-register arrays (`r_xs`, `r_hwmul`, `r_xsum`) from non-`lane 0` threads and tuned persistent grid to **`4 × SM = 144` blocks** (eliminating Wave-2 tail overhead on 36 SMs, `+5.1 tok/s` on `struct`).
3. **DFlash 2 Drafter Full Pipeline Overhaul (Draft-Only, Zero Target Loss)** — `src/models/qwen4exp/decode/dflash2.cpp`, `src/kernels/cuda/head_topk.cu`
   - **Per-session CUDA Graph + PDL** capture for `draft()` (eliminating host launch overhead across 81 tiny kernels).
   - **On-load `Q8_0 → NVFP4_PLANES` repacking** for drafter projections — saves **`112.5 MiB` VRAM** (~67 extra resident MoE expert slots!) and halves drafter weight traffic.
   - **Fused NVFP4 SwiGLU epilogue** (`wg::Epilogue::SwiGLU`) with exact `RS=32` workspace sizing — eliminates 5 standalone `swiglu_bf16` passes per draft.
   - **6-bit `hi4+mid2` draft head (`df2_head_hi6=1`)** — cuts draft head DRAM traffic by 25% while leaving target verification 100% exact (`+5.3 tok/s` on `struct`, `+16.7 tok/s` on `conv`).
4. **GDN `mid_chain` Half-K Double-Buffered TMA `out` Projection** — `src/models/qwen4exp/kernels/mid_chain.cu`
   - Splits `4096 B` output rows into two `32 KB` Half-K stages (`ofull` + `ofull2`) with hoisted activation fragments `xf0`/`xf1` across all 128 tiles.
5. **NVFP4 MoE Tile & Route Tuning (`moe_cfg=5`)** — `src/kernels/cuda/moe_tile.cu`, `src/models/qwen4exp/kernels/dec_moe_*.cuh`
   - `GateUpS5` (`KS=512`, 288B contiguous bursts, `35.1 KB`, 2 blk/SM) + `DownS3`.
   - `dec_moe_route` launches **1 block instead of `1 + 8T` blocks** when `mode == 1 && xq == nullptr && sh_gw == nullptr`.
6. **Lossless BF16 PLE N-Gram Splice + CUDA Device Gather** — `src/models/qwen4exp/`, `tools/`
   - Upgrades Q4 PLE lookup tables to **lossless BF16** resident in system RAM with direct CUDA gather.
7. **Small-SM & Hybrid-CPU Runtime Polish** — `src/models/qwen4exp/serve/`, `src/models/qwen4exp/decode/verify/`
   - Disables 32-SM lazy-commit `cseen`/L2-prefetch spin on `<64-SM` GPUs (RTX 5060 Ti / 5070).
   - Overlaps adaptive swap ranking (`rank_ahead()`) behind DFlash2/DMTP drafts.
   - Async pinned `d_hist` staging & skips redundant `Q8_1` head quantization for INT8 heads.
   - Fixes Intel hybrid P-core/E-core (`--pool-affinity p-cores`) detection via x86 PMU `cpu_core`/`cpu_atom` fallback when Linux `cpu_capacity` sysfs is uniform.

---

## Honest Ablation Log: What We Tested & Rejected

Real optimization requires killing ideas that don't beat the roofline or hurt acceptance. Everything below was implemented, benchmarked on RTX 5060 Ti, and **intentionally reverted or disabled**:

| Idea Tested | Result on RTX 5060 Ti | Why Rejected |
|---|---|---|
| `vhead_hi4=1` (exact 4-bit Stage 1 LM head) | `struct` **470.7 → 431.2 tok/s (-39.5)** | 4.12× looser Cauchy-Schwarz bound pushed >50% of vocab into Stage 2 |
| `df2_head_hi4=1` (4-bit draft head) | `struct` acc **93.6% → 90.4%** (-18 tok/s) | 4-bit draft head degraded draft quality; **6-bit `hi6`** kept full 94.0% acc |
| `df2_tree=1` (speculative token tree) | `conv` **223 → 208 tok/s** | Branching activated extra MoE experts (+0.65 ms/node) & disabled Leviathan sampling |
| `df2_chain=1` (2-block chained drafting) | `struct` **477 → 441 tok/s (-36)** | 2nd-block acceptance dropped `94.0% → 85.8%`, outweighing longer windows |
| `df2_tap_rows=512` (reclaim 132 MiB Lane-1 VRAM) | `conv` **235 → 213**, `struct` **480 → 472** | Truncated prompts >512 tokens inside DFlash2's 1024-token context ring |
| `fused_router_dm=1` (fuse router + doorbell) | **Slower** + broke parity | Delayed `ev_rg_` blocked `shared_expert_multi` stream overlap |
| `mid_db` unified 16-warp `pair` | **Slower** than original `mid_chain` | Original 2×8-warp split already overlapped with half-CTA `barn(256)` barriers |

---

## Quick Start (Build & Reproduce in 2 Minutes)

### 1. Build from Source (CUDA 13+, Blackwell `sm_120`)

```sh
git clone https://github.com/huimengya/basalt-5060ti-turbo.git && cd basalt-5060ti-turbo
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
pip install -r requirements.txt
```

> Want all supported Basalt models instead of just `qwen4exp`? Pass `-DBASALT_MODELS=all`.

### 2. Reproduce the Exact Benchmark

```sh
./bin/basalt-bench   --model /path/to/Qwen4-35B-A3B-NVFP4-PLE-BF16.basalt   -t conv,struct,prose -r 3 --seed 42   --ple-io ram --resident-experts --kv int8   --max-context 262144 --max-running 4   --vram-reserve-mib 192 --pool-affinity p-cores
```

*(Omit `--seed 42` for live production Leviathan speculative sampling.)*

### 3. Serve OpenAI / Anthropic Compatible API (Text + Vision)

```sh
./bin/basalt --serve   --model /path/to/Qwen4-35B-A3B-NVFP4-PLE-BF16.basalt   --resident-experts --ple-io ram --vram-reserve-mib 192   --pool-affinity p-cores --max-context 262144   --kv int8 --max-running 4 --vision --gpu 0 --grammar on
```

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
