<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="440"></picture></p>

<h1 align="center">basalt-5060ti-turbo</h1>

<p align="center">
  <strong>单张 RTX 5060 Ti 16GB + DDR4 老平台，100% 位级无损跑出 <code>Qwen4-35B-A3B</code>：峰值 1,741 tok/s · 官方 Struct 1,501 tok/s · 官方加权 607 tok/s</strong><br/>
  <em><strong>2.11 倍</strong>反超上游 5060 Ti 中位数 · <strong>1.71 倍</strong>反超原版 RTX 5070 · 真实代码编辑均速 <strong>1,066 tok/s</strong>（峰 1,408）· 16K–64K 预填充 <strong>10,416 tok/s</strong> —— 35,870 token SHA-256 逐位无损验证。</em>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <a href="README_CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/架构-Blackwell_sm__120-76b900?style=flat-square&logo=nvidia" alt="Blackwell sm_120"/>
  <img src="https://img.shields.io/badge/官方加权解码-607.1_tok%2Fs-10b981?style=flat-square" alt="加权 607.1 tok/s"/>
  <img src="https://img.shields.io/badge/官方_Struct-1%2C500.9_tok%2Fs-059669?style=flat-square" alt="Struct 1500.9 tok/s"/>
  <img src="https://img.shields.io/badge/拷贝%2F表格峰值-1%2C740.9_tok%2Fs-047857?style=flat-square" alt="峰值 1740.9 tok/s"/>
  <img src="https://img.shields.io/badge/代码编辑均速-1%2C065.6_tok%2Fs-7c3aed?style=flat-square" alt="代码编辑 1065.6 tok/s"/>
  <img src="https://img.shields.io/badge/16K--64K_预填充-10%2C416_tok%2Fs-0284c7?style=flat-square" alt="预填充 10416 tok/s"/>
  <img src="https://img.shields.io/badge/质量校验-100%25_位级无损-3b82f6?style=flat-square" alt="100% 位级无损"/>
  <img src="https://img.shields.io/badge/协议-MIT-slate?style=flat-square" alt="MIT 协议"/>
</p>

> **上游致谢**：本项目是基于 [**jesdga95/basalt**](https://github.com/jesdga95/basalt)（MIT 开源协议，基于 `v0.7.2` / `eb92b19`）深度打造的 Blackwell 极限性能优化分支，重点针对 **16GB 消费级 50 系甜品卡（RTX 5060 Ti 16GB，36 SM）+ DDR4 / 混合架构 CPU** 进行全链路 CUDA / PTX / TMA 与 64-row 线性投机验证无损重写，同时对 RTX 5070 / 5070 Ti / 5080 / 5090 同样生效。

---

<p align="center">
  <img src="docs/img/benchmark-5060ti-turbo.svg" alt="Qwen4-35B-A3B NVFP4 R5.1 性能对比图" width="900"/>
</p>

## 一眼看懂 R5.1 实测战绩（单卡 RTX 5060 Ti 16GB）

以下全部数据均在同一台 **RTX 5060 Ti 16GB + i5-12600KF + 96 GiB DDR4** 台式机上实测（运行 **41.56 GiB `Qwen4-35B-A3B-NVFP4`**，262K 上下文、4 路并发槽位、INT8 弹性 KV、20 GB 内存 PLE 表、开启动态视觉，零质量折损）：

| 核心指标 | 上游 5060 Ti 中位数 | **`R5.1` (`aeb429b2`) 实测** | 提升倍率 | 严格无损验收 |
|---|---:|---:|---:|---|
| **官方 `basalt-bench` 加权 `decode_tps`** | `287.7 tok/s` | **`607.1 tok/s`** *（ABBA 均值 `597.1`）* | **`2.11×`** | `struct` 精确 `7,230` tokens |
| **官方 `basalt-bench` `struct`（结构化）** | `391.0 tok/s` | **`1,500.9 tok/s`** *（`dl=47.5`，单轮仅 `32.1 ms`）* | **`3.84×`** | 接受率 `99.4%` · 100% 无损 |
| **长表格 / CSV / 枚举序列峰值** | ~`391 tok/s` | **`1,740.9 tok/s`** *（5 项均值 `1,717.1`）* | **`~4.4×`** | 逐行精确对齐 |
| **线上 API 120 行配置拷贝 + 末行单端口修改** | ~`400 tok/s` | **`1,693.5 tok/s`** *（`dl=56.8`，接受率 `99.8%`）* | **`~4.2×`** | `120/120` 逐字符精确（`8443 → 9443`） |
| **真实代码编辑套件（`api51 edit`, 18 题）** | `460.5` *（R4.1）* | **`1,065.6 tok/s`** *（峰值 **`1,408.2`**）* | **`2.31× vs R4.1`** | Python 单测 & SHA-256 双验 |
| **自由对话 / 长文（`conv` · `prose`）** | `173.6` / `142.5` | **`225–254` / `196.5 tok/s`** | **`+30–46%`** | 诚实披露自由文本真实速度 |
| **16K – 64K 冷预填充** | — | **`10,416 tok/s`** *（16K 仅 `1.6s`，64K 仅 `6.5s`）* | — | 16K/72K 大海捞针 100% 命中 |
| **4 路并发同时生成总吞吐** | — | **`321–363 tok/s`** *（4 槽同时满跑）* | — | 显存稳在 `15.68 / 16.31 GB` |

---

## 完整演进对比（`上游基线 → v1 → R4.1 → R5.1`）

所有官方 `basalt-bench` 跑分均使用标准 `conv`、`struct`、`prose` 套件（`--kv int8 --resident-experts --max-context 262144`），**不传任何 `--exp` 实验开关**：

| 版本与对比基线 | 硬件与模型配置 | `conv`（对话） | `struct`（7230 tok） | `prose`（长文） | **官方加权 `decode_tps`** | `pp16K` / `pp64K` |
|---|---|---:|---:|---:|---:|---:|
| 上游 Basalt（5060 Ti 中位数，`#0d28a3`） | RTX 5060 Ti 16GB · i7-14700KF | `173.6` | `391.0` | `142.5` | **`287.7 tok/s`** | — |
| 上游 Basalt（**5060 Ti 榜首**，`#53c286`，+120/+500 超频） | RTX 5060 Ti 16GB · R9 5900X | `197.2` | `412.8` | `168.9` | **`318.2 tok/s`** | — |
| 上游 Basalt `v0.7.2`（**RTX 5070**，`#0af10d`） | RTX 5070 12GB (250W) · R7 5700X | `191.5` | `501.1` | `184.4` | **`355.0 tok/s`** | — |
| **`turbo` v1**（`670b5e63`，`T=8` 带宽极限调优） | RTX 5060 Ti 16GB · BF16 PLE | `223–234` | `480.9` | `187–200` | **`364.1–371.9 tok/s`** | — |
| **`turbo` R4.1**（`ff5cb122`，32-row 单次验证） | RTX 5060 Ti 16GB · 官方原版 Q8_0 PLE | `254.2` | `927.8` | `185.8` | **`522.7 tok/s`** *（522.4–523.0）* | `10,429` / `10,255` |
| **`turbo` R5.1**（`aeb429b2`，**64-row 线性验证**） | RTX 5060 Ti 16GB · 官方原版 Q8_0 PLE | `225.3` | **`1,500.9`** | **`196.5`** | **`587.1–607.1 tok/s`** | **`10,416` / `10,230`** |

### 线上 OpenAI 服务同口径对比（`R4.1` vs `R5.1`，同一 `:8082` 生产实例，`temp=0, seed=42`）

| 线上实测任务 | `R4.1`（32-row） | **`R5.1`（64-row）** | 提升幅度 | `R5.1` `dl` / `acc` | 自动化无损校验 |
|---|---:|---:|---:|---:|---|
| **`COPY_120`**（120 行配置原样拷贝 + 末行单端口改写） | `1,017.6 tok/s` | **`1,693.5 tok/s`** | **`+66.4%`** | `56.84` / `99.8%` | **PASS**（`120/120` 逐字符精确，`8443 → 9443`） |
| **`JSON_150`**（150 条结构化 JSON，3,475 tok） | `1,016.3 tok/s` | **`1,567.4 tok/s`** | **`+54.2%`** | `53.46` / `98.4%` | **PASS**（`150/150` 逐字段精确） |
| **`ENUM_200`**（200 条 4 枚举循环列 + 布尔交替，5,430 tok） | — | **`1,559.9 tok/s`** | — | `48.92` / `99.4%` | **PASS**（`200/200` 逐字段精确） |
| **`CSV_300`**（300 行循环等级 CSV，6,040 tok） | — | **`1,593.7 tok/s`** | — | `49.92` / `98.0%` | `301/301` 行仅耗时 `3.95s` |
| **`CODE_EDIT`**（`OrderBook` 3 项 Python 代码定点改造） | `411.7 tok/s` | **`491.0 tok/s`** | **`+19.3%`** | `9.85` / `75.5%` | **PASS**（提取代码实跑单测全过） |
| **`BUGFIX_EXEC`**（`TTLCache` 3 处单字符级细微 Bug 修复） | `372.8 tok/s` | **`444.0 tok/s`** | **`+19.1%`** | `7.07` / `71.7%` | **PASS**（`5/5` 单测全过，零误抄旧 Bug） |
| **`api51 edit` 代码编辑集**（18 题 ABBA） | `460.5 tok/s` | **`1,065.6 tok/s`** | **`+131.4%`** | — | 峰值 **`1,408.2 tok/s`** · 逐位无损 |
| **综合混合 API 套件**（`api51` / `stock51`, 33 题 ABBA） | `361.0 tok/s` | **`436.9 tok/s`** | **`+21.0%`** | — | 纯聊天 `183.0 → 182.9`（零回归） |

> **硬件与测试条件完全透明披露**：
> - **测试主机**：单张 **RTX 5060 Ti 16GB**（功耗墙 `198W`，核心 `+150 MHz` / GDDR7 `+2000 MHz` → 稳态 `~14801 MHz`，满载实测 **`55.5°C / 147.3W`**）、**i5-12600KF**（6P+4E，仅 AVX2 无 AVX-512）、**96 GiB DDR4**、**PCIe 5.0 x8**、Ubuntu Linux、CUDA 13.5。
> - **开箱即复现**：`R4.1` 与 `R5.1` 均直接基于 Hugging Face **官方原版 `Qwen4-35B-A3B-NVFP4.basalt`**（默认 Q8_0 内存 PLE 表）测得，无需任何额外权重转换即可直接复现。
> - **场景说明**：`1,066–1,741 tok/s` 来自 **64-row 线性宽窗口无损投机验证**，在真实代码编辑、重构、大段复用、JSON/CSV/表格和规律序列中直接爆发；在完全自由发挥的聊天/长文（`conv`/`prose`）中受语言本身熵值约束，实测仍达 **`197–254 tok/s`**（相比上游 5060 Ti 中位数仍快 **+30–46%**）。

---

## 核心工程秘密：窗口从 `32 → 64` 行翻倍，为什么单轮只多了 `+3.1 ms`？

直接看 `benchmark51` 在 `tg struct`（精确 `7,230` tokens）上的真机剖面数据：
- **`R4.1`（32-row 验证器）**：`dl = 26.07`，共 `268` 轮，**每轮 `29.08 ms`** → `927.8 tok/s`
- **`R5.1`（64-row 验证器）**：`dl = 47.52`，共 `150` 轮，**每轮 `32.11 ms`** → **`1,500.9 tok/s`**

单轮验证的 token 数直接翻倍，但耗时只涨了 **`+3.03 ms`（+10.4%）**，核心原因有四点：
1. **共享权重每轮只读一次**：INT8 稠密层、QSA/GDN 投影、共享专家与几百 MB 的完整 INT8 LM Head 在 64 行间直接摊薄。
2. **不爆 SM120 共享内存**：`gdn_window.cu` 通过跨 **32-row 线性 tile 状态接力**完成 64 行前向，并且仅对最终保留的接受前缀重放一次状态（`a3fb3944`）。
3. **砍掉所有冗余 PCIe / CPU 搬运**：`dec_moe_kernels.cuh` 对全部 **512 路路由项**（`64 × 8` 专家）做稳定分组，**只把显存 miss 的激活行送往 CPU 线程池**（`d357ddf5`）。
4. **不牺牲 4 路并发**：独立于 `batch_slots = 4` 预留 1 个 64-row 线性拷贝窗口（`171ca596`），仅少占 92 个常驻专家槽（`6,843 → 6,751`，显存 `15.68 / 16.31 GB`）。

---

## 全链路三代无损优化拆解（`v1 → R4.1 → R5.1`）

### 第三代 `R5.1`：64-row 线性验证、代码断点续抄与提前异步预取（8 个提交）
1. **独立 64-row 线性拷贝宽窗口 + 跳过无效 Attention Block 打分**（`171ca596`, `c47cb803`）
2. **GDN 跨线性 Tile 状态接力 & 接受前缀单次重放**（`a3fb3944`）
3. **64-row 全词表 INT8 LM Head 分块计算**（`65d66ed2`）
4. **MoE 512 路稳定分组 + 仅回传 Miss 激活行**（`d357ddf5`）
5. **Prompt 代码编辑断点续抄（遇反例即停）+ 独立循环列与确定性拼接推测**（`a95e1104`, `aeb429b2`）：真实代码编辑直接翻 **2.31 倍**，并自动识别独立轮转枚举列（如 `alpha/beta/gamma/delta`、布尔交替列）。
6. **无驱逐拷贝时提前一轮启动 RAM→GPU 专家传输**（`43650868`）

### 第二代 `R3 / R4.1`：32-row 单次拷贝、二次差分序列与共享专家单 Grid Tiling（15 个提交）
7. **32-row 一次验证长拷贝 + 仅重放保留状态 + 短文本整块 Copy Tile 预读**（`f07edb2a`, `2af33150`, `4975fe3d`, `ff110898`, `a188ba80`, `d610d8ae`）
8. **等差 + 二阶差分（平方数/三角数等非线性规律）无损数值序列推测器**（`2e960692`, `afce0e11`, `944b4934`）
9. **共享专家双 INT8 投影单 Grid 融合 Tiling（保留精确 4 累加链）**（`ff5cb122`）
10. **DFlash2 独享词表扩展常驻 GPU + BPE 单字节/单 ID 缓存快路径**（`690040be`, `c9c64589`, `96aa668d`）

### 第一代 `v1`：Blackwell `sm_120` GDDR7 带宽极限核函数重写（`80fffc7b`, `91140f4e`, `670b5e63`）
<details>
<summary><strong>点击展开第一代 7 项底层 CUDA/PTX/TMA 优化（287.7 → 371.9 tok/s）</strong></summary>

1. **全宽度 2-CTA/SM 紧凑版 `hc_fused_read_a3b`（`T = 1..8`）**：共享内存从 `56.3 KB → 47.0 KB ≤ 48 KB`，36 SM 双驻留 72 CTAs。
2. **精确两阶段位平面 LM Head（`w8a8_vhead`）+ 144-block 单波次持久化网格**：`hi6` 精确 Cauchy-Schwarz 初筛（75% 流量）+ `<2%` 幸存项精确 INT32 点积。
3. **DFlash 2 草稿器全链路重写**：Per-session CUDA Graph + PDL、加载期 `Q8_0 → NVFP4_PLANES` 原地重排（省 `112.5 MiB` 显存）、融合 NVFP4 SwiGLU、6-bit `hi6` 草稿头。
4. **GDN `mid_chain` 半 K 双缓冲异步 TMA `out` 投影**。
5. **NVFP4 MoE Tile (`moe_cfg=5`) 与 1-block Route 快路径**。
6. **可选无损 BF16 PLE N-Gram 内存表替换 + CUDA Gather**。
7. **小 SM（`<64 SM`）去自旋、`rank_ahead()` 异步隐藏与 Intel 大小核 PMU 识别修复**。

</details>

---

## 100% 位级无损与精度对齐验收报告

本项目把**零质量损失**视为不可妥协的红线，`R5.1` 上线前全部通过以下自动化严格校验：

| 校验项 | 校验范围 | 实测结果 |
|---|---|---|
| **端到端 SHA-256 逐位一致性（`identity51`）** | 11 题（`16,506` tok）ABBA + 洁净二次编译 + 18 题（`19,364` tok） | **100% SHA-256 逐位完全一致**（`c190347a...` & `9ceb03d1...`） |
| **官方 `basalt-bench` `struct`** | 全量结构化基准 | **每轮严格精确 `7,230` tokens** |
| **`moe_ffn_parity`（MoE 算子对齐 FP64 CPU）** | 路由打分、Top-8 选专家、512 路分组、BF16 残差合并 | **`0 / 96` 路由差异** · **`0 / 24,576` BF16 合并超差** · 最大相对误差 `5.97e-8` |
| **`qsa_scores_parity`** | 宽窗口注意力打分（1–8 行，最深 131K） | **与参考实现 bitwise 一致**（相对 FP64 CPU 最大 `3.6e-6`） |
| **`gdn_copy_parity` & `w8a8_copy_parity`** | 32/64-row 跨 tile GDN 状态接力、前缀重放、64 行 INT8 Head | **全前缀 100% 通过** |
| **`linear_route_parity` & `i8_tiles_parity`** | 512 路稳定分组 + 单 Grid 双 INT8 投影分块 | **100% 对齐 CPU 精确点积** |
| **PDL 访存顺序审计（`check_pdl_order`）** | 全部 CUDA PDL 核函数 | **`38 / 38` 全部审计通过** |
| **主机与投机策略单测（`ctest -L cpu`）** | 序列/周期/编辑推测器、分词器、KV 槽位 | **`12 / 12` 全部通过** |
| **线上真实代码单测实跑** | `COPY_120` @ `1,693.5 t/s` · `TTLCache` 3-Bug 修复 @ `444 t/s` · `OrderBook` @ `491 t/s` | **100% 通过**（64-row 宽拷贝零误抄旧 Bug） |

---

## 避坑与消融实验实录（测过但主动否决的方案）

好工程不仅看涨了什么，更敢于砍掉负优化。以下方案均在 5060 Ti 真机实测后被主动放弃：

| 尝试方案 | RTX 5060 Ti 实测表现 | 否决原因 |
|---|---|---|
| **DFlash2 16 节点树状验证（`round4/tree.log`）** | 2,138 步校准集：平均接受长度仅 `~2.18 → 2.486`（`+0.30` tok） | 并行块草稿器的树分支边际收益远不够覆盖 2 倍验证算力与额外激活 MoE 专家 |
| **自采 `early/heat.prof` 替换默认专家表（`rank51`）** | 混合 API ABBA：`432.0` vs **`439.1 tok/s`** | 默认 `qwen4exp-40x256.prof` 在混合中文+代码+结构化负载下泛化更稳 |
| `vhead_hi4=1`（4-bit 一阶段词表筛选） | `struct` **470.7 → 431.2 tok/s（-39.5）** | Cauchy-Schwarz 界放大 4.12 倍，超 50% 词表漏入 Stage 2 |
| `df2_head_hi4=1`（4-bit 草稿头） | `struct` 接受率 **93.6% → 90.4%（-18 tok/s）** | 损伤草稿质量；**6-bit `hi6`** 完美保住原接受率 |
| `df2_chain=1`（两段链式草稿） | `struct` **477 → 441 tok/s（-36）** | 第二段接受率掉到 `85.8%`，额外开销反噬收益 |
| `df2_tap_rows=512`（回收 132 MiB 显存） | `conv` **235 → 213**，`struct` **480 → 472** | 截断了超 512 token 提示词在 DFlash2 上下文环中的信息 |
| `fused_router_dm=1` 与 `mid_db` 16-warp `pair` | **变慢** / 阻断并发流重叠 | 延迟 `ev_rg_` 触发阻断 `shared_expert_multi` 并发 |

---

## 2 分钟快速编译与复现

### 1. 从源码编译（CUDA 13+，Blackwell `sm_120`）

```sh
git clone -b turbo-5060ti https://github.com/huimengya/basalt-5060ti-turbo.git && cd basalt-5060ti-turbo
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
pip install -r requirements.txt
```

> 如需编译 Basalt 全部模型，将 `-DBASALT_MODELS=qwen4exp` 替换为 `-DBASALT_MODELS=all`。

### 2. 一键复现官方基准测试（直接用 HF 原版权重，零转换）

```sh
./bin/basalt-bench \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  -t conv,struct,prose,pp16384,pp65536 -r 2 --seed 42 \
  --ple-io ram --resident-experts --kv int8 \
  --max-context 262144 --max-running 4 \
  --vram-reserve-mib 192 --pool-affinity p-cores
```

### 3. 启动 OpenAI / Anthropic 兼容服务（262K 上下文 + 动态视觉 + 4 并发）

```sh
./bin/basalt --serve \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --resident-experts --ple-io ram --vram-reserve-mib 192 \
  --pool-affinity p-cores --max-context 262144 \
  --kv int8 --max-running 4 --vision dynamic --gpu 0 --grammar on
```

### 4. 可选：挂载 `AV125` 双点 125B 知识表插件（`Qwen4-35B-A3B × Agent-Venus-125BA6B`）

本仓库已原生内置 **双点（`L1 + L14`）`AV125P02` 残差插件**（权重与下载脚本见 [`wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter`](https://huggingface.co/wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter)），仅占 **`198.9 MiB` 显存**即可将 `Agent-Venus-125BA6B` 的 95.43 GiB BF16 n-gram 知识表无损嫁接到冻结的 `Qwen4-35B-A3B` 上（中文百科 PPL `-20.46%`、英文实体召回 `+15.0pp`，128 分片 `mmap` 零额外内存占用，完整兼容 64-row CUDA Graph）。不设置 `BASALT_AV125_PLUGIN` 时默认关闭、零开销。

```sh
export BASALT_AV125_PLUGIN=/path/to/av125_dual_final_39m.av125
export BASALT_AV125_SHARDS=/path/to/Agent-Venus-125B-PLE-BF16-shards
export BASALT_AV125_SCALE_L1=1.00
export BASALT_AV125_SCALE_L14=1.15

./bin/basalt serve --config basalt_config_av125.json --vision dynamic
```

> 请使用 [`wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter`](https://huggingface.co/wzy2786/Qwen4-35B-A3B-AV125B-DualAdapter) 中的 `download_av125_ple_shards.py` 按字节范围直接提取 95.43 GiB PLE 分片（无需下载整套 360 GB 原始权重）。

---

## 致谢与开源协议

- **上游引擎**：本项目 Fork 自 Jesús Gulfo 及社区贡献者开发的 [**Basalt**](https://github.com/jesdga95/basalt)（MIT 协议）—— 如果本项目帮到了你，也欢迎一并给上游项目点 Star！
- **第三方致谢**：[Strata](https://github.com/Niko1221/Strata) (MIT)、[Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0)、[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)、[NInfer](https://github.com/Neroued/ninfer) (Apache-2.0)，详见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)。

遵循 **MIT License** 开源，详见 [LICENSE](LICENSE)。
