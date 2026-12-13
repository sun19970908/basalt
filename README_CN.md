<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="440"></picture></p>

<h1 align="center">basalt-5060ti-turbo</h1>

<p align="center">
  <strong>单张 RTX 5060 Ti 16GB + DDR4 老平台，100% 位级无损跑出 <code>Qwen4-35B-A3B</code> 364–372 tok/s（代码/JSON 峰值 481 tok/s）</strong><br/>
  <em>将 Blackwell <code>sm_120</code> 16GB 甜品卡榨干至持续显存带宽理论极限的 98.5% —— 零精度妥协反超原版 RTX 5070。</em>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <a href="README_CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/架构-Blackwell_sm__120-76b900?style=flat-square&logo=nvidia" alt="Blackwell sm_120"/>
  <img src="https://img.shields.io/badge/加权峰值-371.9_tok%2Fs-10b981?style=flat-square" alt="峰值 371.9 tok/s"/>
  <img src="https://img.shields.io/badge/代码%2FJSON-480.9_tok%2Fs-059669?style=flat-square" alt="代码 480.9 tok/s"/>
  <img src="https://img.shields.io/badge/质量校验-100%25_位级无损-3b82f6?style=flat-square" alt="100% 位级无损"/>
  <img src="https://img.shields.io/badge/协议-MIT-slate?style=flat-square" alt="MIT 协议"/>
</p>

> **上游致谢**：本项目是基于 [**jesdga95/basalt**](https://github.com/jesdga95/basalt)（MIT 开源协议，基于 `v0.7.2` / `eb92b19`）深度打造的 Blackwell 极限性能优化分支，重点针对 **16GB 消费级 50 系显卡（RTX 5060 Ti 16GB，36 SM）+ DDR4 / 混合架构 CPU** 进行全链路 CUDA/PTX/TMA 无损重写与调优，同时对 RTX 5070 / 5070 Ti / 5080 / 5090 同样生效。

---

<p align="center">
  <img src="docs/img/benchmark-5060ti-turbo.svg" alt="Qwen4-35B-A3B NVFP4 性能对比图" width="880"/>
</p>

## 实测性能对比（`Qwen4-35B-A3B` NVFP4 + 无损 BF16 PLE）

所有数据均由官方 `basalt-bench` 套件（`conv`、`struct`、`prose`，`--kv int8 --resident-experts --max-context 262144`）在**不传任何 `--exp` 参数的纯默认配置**下实测得出：

| 方案与来源 | 显卡与主机平台 | `conv`（对话） | `struct`（代码/JSON） | `prose`（长文） | 官方加权 `decode_tps` | 质量一致性校验 |
|---|---|---:|---:|---:|---:|---|
| 上游 Basalt（5060 Ti 中位数，`#0d28a3`） | RTX 5060 Ti 16GB · i7-14700KF · PCIe 5.0 x8 | `173.6` | `391.0` | `142.5` | **`287.7 tok/s`** | 参考基准 |
| 上游 Basalt（**5060 Ti 榜单第 1**，`#53c286`，+120/+500 超频） | RTX 5060 Ti 16GB · R9 5900X · 126GB RAM | `197.2` | `412.8` | `168.9` | **`318.2 tok/s`** | 参考基准 |
| 上游 Basalt `v0.7.2`（**RTX 5070**，`#0af10d`） | RTX 5070 12GB (250W) · R7 5700X · 64GB | `191.5` | `501.1` | `184.4` | **`355.0 tok/s`** | 参考基准 |
| **`basalt-5060ti-turbo`**（`--seed 42`，`-r 3` 均值） | RTX 5060 Ti 16GB · i5-12600KF · 96GB DDR4 | **`223 ± 10`** *（峰值 `234.0`）* | **`478 ± 2`** *（峰值 **`480.9`**）* | **`187 ± 12`** *（峰值 `200.0`）* | **`364.1 tok/s`** *（峰值 **`371.9`**）* | **6/6 轮严格 `7230` tokens（94.0% 接受率）** |
| **`basalt-5060ti-turbo`**（Live 无种子，`-r 3` 均值） | RTX 5060 Ti 16GB · i5-12600KF · 96GB DDR4 | **`224 ± 19`** *（峰值 `238.3`）* | **`476 ± 2`** *（峰值 `478.2`）* | **`178 ± 3`** | **`360.1 tok/s`** *（峰值 **`367.9`**）* | **Leviathan 精确目标分布无损** |

> **硬件与超频完全透明披露**：测试机配置为 **RTX 5060 Ti 16GB**（功耗墙 `198W`，核心 `+150 MHz` / GDDR7 显存 `+2000 MHz`，P1 稳态 64°C 实跑 `~14801 MHz`）、**i5-12600KF**（6P+4E，仅 AVX2 无 AVX-512）、**96 GiB DDR4**、**PCIe 5.0 x8**、Ubuntu Linux、CUDA 13.5。上游榜单第一名的 5060 Ti（`318.2 tok/s`）同样带有 `+120/+500` 超频；本分支的纯核函数与运行时优化在零精度损失的前提下，相比上游第一名 5060 Ti 再涨 **+46～54 tok/s**，相比中位数 5060 Ti 暴涨 **+76 tok/s（+26.5%）**。

### GDDR7 物理带宽 Roofline 拆解（`T = 8`，`struct`）

在 `T = 8` 窗口（平均 `dl = 6.79`、接受率 `94.0%`，每窗稳定产出 `~7.40` 个 token）下，每轮验证 + 草稿共需读取 **~4.59 GB** 显存数据（`1.42 GB` INT8 稠密层 + `2.12 GB` 常驻 NVFP4 MoE 命中专家 + `0.41 GB` 精确两阶段 LM Head + `0.45 GB` QSA/HC + `0.19 GB` DFlash2）。按 5060 Ti P1 稳态实际持续显存带宽（`~430–450 GB/s`）核算，物理硬件天花板约为 **`487 tok/s`** —— 本项目实测达到 **`480.9 tok/s`（已逼近物理带宽上限的 98.5%）**。

---

## 7 大核心无损优化拆解

以下全部优化均**严格保持目标模型 logits 与精确采样分布不变**（贪婪基准 `struct` 100% 稳定输出 `7230` tokens）：

1. **全宽度 2-CTA/SM 紧凑版 `hc_fused_read_a3b`（`T = 1..8`）** — `src/models/qwen4exp/kernels/hc_fused.cu`
   - 消除 `u.px`（省 4 KB），并在 MMA 完成后将 `u.g` 安全复用到已失效的 `u.lo` 区域（再省 4 KB），将 `T = 8` 共享内存从 `56.3 KB` 压至 **`47.0 KB ≤ 48 KB`**。
   - 在 36 SM 的 5060 Ti 上实现全窗口 `T = 1..8` 双驻留 **72 CTAs（2 CTAs/SM）**，50 次 Hyper-Connection 读取全部单波次完成（在 `T=1..4` 提速基础上，`struct` 再涨 `+3.6 tok/s`，`prose` 再涨 `+2.7 tok/s`）。
2. **精确两阶段位平面 LM Head（`w8a8_vhead`）+ 单波次持久化网格** — `src/models/qwen4exp/kernels/dense_w8a8.cu`
   - 将 INT8 词表权重原地重排为 `[hi4 | mid2 | lo2]` 并预计算精确 Cauchy-Schwarz 残差范数：Stage 1 仅读 `hi6`（75% 显存流量）计算严格上下界；Stage 2 仅对 `<2%` 的必然幸存候选计算**精确 INT32 内积（`4*hi6 + lo2`）**。
   - 移除非 `lane 0` 线程的 24 个冗余寄存器数组，并将持久化网格锁定为 **`4 × SM = 144` blocks**（彻底消除 36 SM 上的 Wave-2 尾波拖尾，`struct +5.1 tok/s`）。
3. **DFlash 2 草稿器全链路加速（仅加速草稿，目标验证 100% 精确不变）** — `src/models/qwen4exp/decode/dflash2.cpp`、`src/kernels/cuda/head_topk.cu`
   - **Per-session CUDA Graph + PDL** 捕获整个 `draft()` 流程（消除 81 个微小核函数的宿主机发射开销）。
   - **加载期 `Q8_0 → NVFP4_PLANES` 原地重排**：节省 **`112.5 MiB` 显存**（多常驻 ~67 个 MoE 专家），同时草稿器权重读取量直接减半。
   - **融合 NVFP4 SwiGLU Epilogue**（`wg::Epilogue::SwiGLU`）并配齐 `RS=32` workspace，每轮草稿省去 5 次独立 `swiglu_bf16` 核函数与全局显存读写。
   - **6-bit `hi4+mid2` 草稿头（`df2_head_hi6=1`）**：草稿头显存访存减少 25%，目标模型验证完全不变（`struct +5.3 tok/s`，`conv +16.7 tok/s`）。
4. **GDN `mid_chain` 半 K 双缓冲异步 TMA `out` 投影** — `src/models/qwen4exp/kernels/mid_chain.cu`
   - 将 `4096 B` 输出行拆分为两段 `32 KB` 半 K 异步 TMA 流水线（`ofull` / `ofull2`），并将激活片段 `xf0`/`xf1` 外提至外层循环复用。
5. **NVFP4 MoE Tile 与 Route 调度优化（`moe_cfg=5`）** — `src/kernels/cuda/moe_tile.cu`、`src/models/qwen4exp/kernels/dec_moe_*.cuh`
   - 启用 `GateUpS5`（`KS=512`、288B 连续突发、35.1 KB 共享内存、2 blk/SM）配合 `DownS3`。
   - `dec_moe_route` 在 `mode == 1 && xq == nullptr && sh_gw == nullptr` 时跳过所有空闲量化块（网格从 `1 + 8T` 降为 `1` 块）。
6. **无损 BF16 PLE N-Gram 查表替换 + CUDA 设备端 Gather** — `src/models/qwen4exp/`、`tools/`
   - 支持将模型内 Q4 PLE 查表升级为常驻内存的 **无损 BF16**，配合 CUDA 端直接 gather，兼顾零质量损失与低延迟。
7. **小 SM 显卡与混合架构 CPU 运行时深度打磨** — `src/models/qwen4exp/serve/`
   - 在 `<64 SM` 显卡上关闭 32-SM lazy-commit 自旋等待；将自适应专家换入排序（`rank_ahead()`）重叠隐藏在草稿 GPU 执行背后；修复 Intel 大小核（`--pool-affinity p-cores`）在 Linux `cpu_capacity` 均等时的 PMU 识别回退。

---

## 避坑与消融实验实录（我们试过但主动否决的方案）

好工程不仅要看涨了什么，更要敢于砍掉负优化。以下方案均在 5060 Ti 真机实测验证后被主动回滚或禁用：

| 尝试方案 | RTX 5060 Ti 实测表现 | 否决原因 |
|---|---|---|
| `vhead_hi4=1`（精确 4-bit 一阶段词表筛选） | `struct` **470.7 → 431.2 tok/s（-39.5）** | Cauchy-Schwarz 误差界放大 4.12 倍，超 50% 词表漏入 Stage 2 |
| `df2_head_hi4=1`（4-bit 草稿头） | `struct` 接受率 **93.6% → 90.4%（-18 tok/s）** | 4-bit 草稿头损伤接受率；改用 **6-bit `hi6`** 后完美保住 94.0% |
| `df2_tree=1`（树状投机解码） | `conv` **223 → 208 tok/s** | MoE 架构下分支激活额外专家（+0.65 ms/节点）且无法叠加 Leviathan 采样 |
| `df2_chain=1`（两段链式草稿） | `struct` **477 → 441 tok/s（-36）** | 第二段接受率跌至 85.8%，额外验证与草稿开销反噬收益 |
| `df2_tap_rows=512`（回收 132 MiB Lane-1 显存） | `conv` **235 → 213**，`struct` **480 → 472** | 截断了超 512 token 提示词在 DFlash2 1024 上下文环中的有效上下文 |
| `fused_router_dm=1`（融合 router 与 doorbell） | **变慢**且破坏一致性 | 延迟 `ev_rg_` 触发阻断了 `shared_expert_multi` 并发流重叠 |
| `mid_db` 单组 16-warp `pair` | **慢于**原版 `mid_chain` | 原版双 8-warp 独立分组已用半 CTA `barn(256)` 实现了更轻量的双缓冲 |

---

## 2 分钟快速编译与复现

### 1. 从源码编译（CUDA 13+，Blackwell `sm_120`）

```sh
git clone https://github.com/huimengya/basalt-5060ti-turbo.git && cd basalt-5060ti-turbo
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
pip install -r requirements.txt
```

> 如需编译 Basalt 全部模型，将 `-DBASALT_MODELS=qwen4exp` 替换为 `-DBASALT_MODELS=all`。

### 2. 一键复现同款基准测试

```sh
./bin/basalt-bench   --model /path/to/Qwen4-35B-A3B-NVFP4-PLE-BF16.basalt   -t conv,struct,prose -r 3 --seed 42   --ple-io ram --resident-experts --kv int8   --max-context 262144 --max-running 4   --vram-reserve-mib 192 --pool-affinity p-cores
```

*（去掉 `--seed 42` 即可测试真实线上 Leviathan 无损投机采样速度。）*

### 3. 启动 OpenAI / Anthropic 兼容服务（文本 + 视觉多模态）

```sh
./bin/basalt --serve   --model /path/to/Qwen4-35B-A3B-NVFP4-PLE-BF16.basalt   --resident-experts --ple-io ram --vram-reserve-mib 192   --pool-affinity p-cores --max-context 262144   --kv int8 --max-running 4 --vision --gpu 0 --grammar on
```

---

## 致谢与开源协议

- **上游引擎**：本项目 Fork 自 Jesús Gulfo 及社区贡献者开发的 [**Basalt**](https://github.com/jesdga95/basalt)（MIT 协议）—— 如果本项目帮到了你，也欢迎一并给上游项目点 Star！
- **第三方致谢**：[Strata](https://github.com/Niko1221/Strata) (MIT)、[Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0)、[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)、[NInfer](https://github.com/Neroued/ninfer) (Apache-2.0)，详见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)。

遵循 **MIT License** 开源，详见 [LICENSE](LICENSE)。
