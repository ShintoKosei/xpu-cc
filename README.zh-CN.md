# `xpu-cc` (`v1.2.1`) — 面向异构 Stage-0 词法掩码的 Lean 4 形式化验证单子与半环矩阵同态引擎

[English](./README.md) · **简体中文** · [多平台 XPU 实测汇总 (`benchmarks/SUMMARY.md`)](./benchmarks/SUMMARY.md) · [核验边界、吞吐量基线与局限性说明 (`docs/VERIFICATION-AND-LIMITATIONS.md`)](./docs/VERIFICATION-AND-LIMITATIONS.md)

| 徽标分类 | 构建状态与形式化规范 |
| :--- | :--- |
| **持续集成与协议** | [![CI](https://img.shields.io/github/actions/workflow/status/ShintoKosei/xpu-cc/ci.yml?branch=main&logo=githubactions&logoColor=white&label=CI%20%2B%20Lean%204.15)](https://github.com/ShintoKosei/xpu-cc/actions/workflows/ci.yml) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](./LICENSE) |
| **形式化与构件规范** | [![Lean 4.15 Verified](https://img.shields.io/badge/Lean_4.15_lake_build-0_sorry_%7C_Fin_256_(589%2C824_Triples)-10b981.svg)](./formal/VerifiedBackend.lean) [![ONNX Opset 18](https://img.shields.io/badge/ONNX_IR_v8-Opset_18_10--Repo_CI_Verified-0f766e.svg)](./models/npu_dfa_16.onnx) [![Technical Note](https://img.shields.io/badge/文档定位-开源项目工程技术说明_(3页)-4f46e5.svg)](./paper/xpu_cc_paper_zh.pdf) |

> **项目定位声明**：`xpu-cc` 是一项聚焦编译器前端代数化与形式化验证的开源工程探索（随附 3 页排版的**开源项目工程技术说明 / Technical Note**，并非学术会议投稿论文，亦非替代完整 Clang/LLVM 或 `rustc` 的通用生产编译器）。项目核心目标是研究如何将编译前端 Stage-0 中的串行有限状态转移，等价变换为适合 SIMT GPU 的 **64 位结合单子（$\Psi$）** 与适合无分支脉动 NPU/TPU 矩阵核的 **独热半环矩阵乘法（$\Phi$）**，并用 **Lean 4.15.0** 机器证明其代数等价性。

## 一、双同态代数核心、`Fin 256` 完整字节域 Lean 4 证明与精确词法边界

记 $Q = \{0, 1, \dots, 8\}$ 为 **非嵌套 C 族词法掩码自动机** 的 9 个控制状态（`0`：常规代码、`1`：`/` 前瞻、`2`：`//` 单行注释、`3`：`/* ... */` 块注释主体、`4`：`*` 闭合前瞻、`5–6`：含 `\` 转义的 `"..."` 字符串、`7–8`：含 `\` 转义的 `'...'` 字符字面量）。任意原始输入字节 $b \in \Sigma = \{0, \dots, 255\}$（`Fin 256`）诱导状态转移映射 $f_b: Q \to Q$，并按 $\Phi(f)_{i, j} = \mathbf{1}[f(i) = j]$ 嵌入 $\{0, 1\}^{9 \times 9}$ 独热转移矩阵。

在 `formal/Formal/Basic.lean`、`formal/Formal/SemiringHom.lean` 与 `formal/VerifiedBackend.lean`（`11` 个 `.lean` 模块、**`137` 项定理**，纯 `Init` 内核逐位与代数证明，零 `bv_decide`、零 `native_decide`、零 Mathlib、零 `sorry`、零公理，每次 CI 均经 `leanprover/lean-action@v1` 实跑 `lake build` + `leanchecker` 重放复验）中：
1. **原始 256 字节商分解引理（`stepRawFin256_eq_stepClass`）**：直接在 `Fin 256` 原始字节码上定义不经等价类中转的转移函数 `stepRawFin256 : Fin 256 → Fin 9 → Fin 9`，由 `by decide` 穷举全部 $256 \times 9 = 2,304$ 个字节-状态对，证明其与 `stepClass ∘ classifyFin256` 恒等。
2. **完整字节域 `Fin 256` 矩阵与单子同态定理（`npu_tpu_full_byte_homomorphism` 与 `gpu_packed_full_byte_homomorphism`）**：将 7 等价类矩阵同态（`npu_tpu_tensor_matmul_homomorphism`）提升至**全部原始字节对** `∀ (b1 b2 : Fin 256) (i k : Fin 9)`，在 Lean 4 内核中完整覆盖全部 **$256 \times 256 \times 9 = 589,824$ 组状态转移三元组**：

$$\Phi(f_{b_2} \circ f_{b_1}) = \Phi(f_{b_1}) \cdot \Phi(f_{b_2})$$

### 能力边界、吞吐量基线口径与非目标透明声明（防误读必读）

- **词法自动机的正则语法边界（标准 C99/ObjC vs 非正则语言扩展）**：
  - **完整覆盖范围（CI 每次在 10 个真实上游 C99 仓库上实证 `100.0000%` 逐位一致）**：经预处理行拼接后的标准 C99 / Objective-C 源码（`//...\n`、非嵌套 `/*...*/`、带 `\` 转义的 `"..."` 与 `'...'`，对宏/指针/浮点/结构体等 C99 表达式无语法裁剪限制）。
  - **明确超出 9 态正则 DFA 的语法特性**：上下文无关的**嵌套块注释**（Rust / Swift 的 `/* 外层 /* 内层 */ */`，按乔姆斯基谱系不可能由有限状态自动机识别）、参数化定界符**原始字符串**（Rust `r#"..."#`、C++11 `R"d(...)d"`、Swift `"""..."""`）、**Rust 生命周期单引号**（`'a`，不结合词法上下文会与字符字面量起始引号冲突），以及**未经 Phase-2 预处理的反斜杠折行拼接**（如行尾带 `\` 的 `//` 注释延续到下一行）。处理这些扩展需前置 Phase-2 行拼接或栈/计数器预过滤。
- **`models/npu_dfa_16.onnx` 的两阶段花括号深度汇总机制**：
  - ONNX 模型对每个 16 字节块输出两个张量：`block_transitions`（`[B, 9, 9]` 精确状态转移矩阵）与 `block_raw_brace_deltas`（`[B]` 未掩码原始 `{` 减 `}` 计数）。由于各块的入口状态 $q_{\text{in}}$ 只有在块间矩阵前缀积归约后才确定：对入口为常规代码态（`q = 0`）且未进入注释/字符串的绝大多数块，直接以 $O(1)$ 累加 `block_raw_brace_deltas`；仅当块跨越非代码态且含 `{`/`}` 时，基于已解出的 $q_{\text{in}}$ 在宿主轻量拼接步按字节精确掩码。
- **吞吐量天花板与 `14.60x` 加速比的精确对比口径（ONNX EP vs 原生位级代码）**：
  - 正文与表 3 中的 **`88.96 MiB/s`（`DmlEP`，`14.60x`）** 与 **`74.48–79.75 MiB/s`（`CUDAEP`，`12.18x–12.62x`）**，对比基线严格是**运行同一张 Opset 18 稠密 `float32` `9×9` 矩阵图的 ONNX `CPUExecutionProvider`（`6.09 / 5.90 MiB/s`）**（该张量图把每个输入字节放大 $81$ 倍为 $9\times 9$ 浮点矩阵）。
  - **在桌面 CPU / 独显上，原生位级代码绝对吞吐量远高于通用 ONNX 矩阵图**：在同一台 i9-13900KF + RTX 4090 机器上，原生 CPU 位级/标量 DFA 达 **`1.02 GiB/s`**，零 `nvcc` CUDA $\Psi$-半字节扫描达 **`2.35 GiB/s`**。引入 $\Phi$ 矩阵表示的价值**不是在 CPU 或桌面 GPU 上击败原生 SIMD/CUDA 位运算**，而是验证**在缺乏线程束洗牌指令与通用分支 ALU、仅暴露定长矩阵乘加阵列的端侧 NPU / 云端 TPU 上卸载空闲异构算力**（或与端侧代码模型同驻 NPU 内存流水线）的代数可行性与零精度漂移下界。
- **本仓（`xpu-cc`）独立构件 vs 伴随主仓（`apple-cross-action`）职责边界**：
  - **本仓自包含且可直接复现的内容**：11 模块 / 137 定理 Lean 4.15 证明库（`formal/`）、Rust 双同态与三大移动异构调度核心（`src/`）、`models/npu_dfa_16.onnx`、5 套设备核函数（`kernels/`）、软硬件版本上游溯源清单（`benchmarks/hardware_env_provenance.json`）、Fail-Closed 验证脚本（`paper/verify_*.py`）与 3 页双语工程技术说明（`paper/*.{tex,pdf}`）。
  - **位于伴随主仓 [`ShintoKosei/apple-cross-action`](https://github.com/ShintoKosei/apple-cross-action) 的内容**：Technical Note 第 4.3 节联测的完整 68 操作码双架构（`arm64`+`x86_64`）Mach-O / UDZO `.dmg` 封包管线（超界语法自动 Fail-Open 回退 `clang` + `ld64.lld`）以及 `rust-gpu-cc` MIR 原型。

## 二、四级硬件实证与核验边界矩阵（`v1.2.1`）

本仓对每一类硬件后端严格按公开可核验的证据等级与计时边界分类（完整 JSON 跑分、日志与溯源清单见 [`benchmarks/SUMMARY.md`](./benchmarks/SUMMARY.md) 与 [`benchmarks/hardware_env_provenance.json`](./benchmarks/hardware_env_provenance.json)）：

| 硬件后端 / 目标平台 | 仓库构件 | 证据核验等级 | 已核验精确边界与计时口径（`[HBM-only]` / `[PCIe E2E]` / `[UMA]`） |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA（零 `nvcc` PTX64 & ORT CUDA 13）** | `src/xpu_cc.rs`、`models/npu_dfa_16.onnx` | **A 级：物理真机实测** | 物理 **RTX 4090**（驱动 `621.47`）：零 `nvcc` $\Psi$ **`2.35 GiB/s`**，`ort-gpu 1.32.0` **`74.48–79.75 MiB/s` `[PCIe E2E]`**（`49` 个 C99 文件与 `16 MiB` 语料 `0` 误差） |
| **DirectML（`DmlExecutionProvider`）** | `models/npu_dfa_16.onnx` (`86,708 B`) | **A 级：物理真机实测** | 物理 **RTX 4090**（Win11，`ort-dml 1.24.4`）：**`13.92–15.67 ms`（`88.96–89.34 MiB/s` `[PCIe E2E]`，较同图 `CPUEP` 快 `14.60x`）**，`0` 位误差 |
| **海光 DCU `K100_AI` & 天数智芯 `BI-V100`** | `benchmarks/portable_xpu_probe.py` | **A 级：物理真机实测** | 物理 **`K100_AI`**（`DTK 25.10 hipcc`）：$\Psi$ **`27.29/41.06 GiB/s` `[HBM-only]`** vs **`2.99/4.45 GiB/s` `[PCIe E2E]`**，$\Phi$ **`216.19 MiB/s`**；**`BI-V100`** $\Phi$ **`26.33 MiB/s` `[HBM-only]`**（`0` 误差） |
| **华为昇腾 `910B` & `910C`（达芬奇 `16³` Cube）** | `kernels/ascend_aicore_dfa.cpp`、`results/*.json` | **A 级：物理真机实测** | 物理 **`Ascend 910B2`**（**`58.27 MiB/s` `[HBM-only]`**，较 `9×9` 快 `1.57x`，**`bisheng dav-c220` `33,648 B` `.o` + `atc` `191,383 B` `.om`**）与 **`910C`**（**`50.54 MiB/s`**，快 `1.59x`、较 CPU 快 `21.15x`，`atc` `224,999 B` `.om`） |
| **高通 Adreno 840 移动端 UMA** | `src/xpu_cc.rs`（Vulkan 1.3 SPIR-V） | **A 级：物理真机实测** | 物理 **一加 15（`SM8850`）** Android 16 Termux：**`0.3578 GiB/s` `[UMA 零拷贝]`**（较手机 CPU `0.1406 GiB/s` 快 `2.54x`，较桌面 PCIe Vulkan 快 `26.50x`） |
| **CPU-SIMD / 多架构 ELF64 / CI ORT** | `src/verified_isa.rs`、`paper/*.py` | **A 级：物理机 + CI 每次实跑** | GitHub Actions 每次自动执行 `x86_64`、`LoongArch64`/`RISC-V 64` 编码及 10 个上游 C99 仓库 Fail-Closed `CPUExecutionProvider` 逐块对拍 |
| **高通 Hexagon V73/V79（`HVX`）** | `kernels/hexagon_hvx_vlut32.c` | **B 级：真机驱动探测 + 真实指令出码** | 物理 **一加 15（`SM8850`）** 实测检出 `libQnnHtp.so` 与 `libcdsprpc.so`，机载 `clang 21.1.8` 编出 `3,872 B` `v20.b = vlut32(...)` VLIW 指令（*未单独宣称 DSP Skel 实机耗时*） |
| **海思麒麟 `9020 v2.0`（`HarmonyOS 7.0`）** | `benchmarks/harmonyos_hmos7/`、`results/huawei_*.json` | **A 级：物理真机实测** | 物理 **`HUAWEI Mate 90 Air`（`HarmonyOS 7.0.0.115` API 26）**：NEON $\Psi$ **`1.705/1.873 GiB/s` `[UMA]`**（`0` 误差）、`12/12` 32B 对齐、NNRt **`NPU_...kirin9020_v2_0`（`OH_NN_ACCELERATOR`）在线构图编译 `172.46 ms`**（*如实记录单张量 81K 块共享内存上限*） |
| **联发科天玑 `9300+`（`MT6989`）** | `src/mobile_hetero.rs`、`results/samsung_*.json` | **A 级：物理真机实测** | 物理 **`Galaxy Tab S10 Ultra`（Android 14）**：`NATIVE_ARM64_PSI64` **`53.43/64.86 MiB/s` `[UMA]`**、**`Immortalis-G720 MC12` `10,964 MiB` 一致性 UMA**、`ORT 1.20` `NNAPI` `5.85`/`CPU` `6.20 MiB/s`（`0` 误差；`CPU_DISABLED` 诚实捕获 NeuroPilot `INT64 Gather` 回退） |
| **Google Cloud TPU（`v5e-1 / v5e-8`）** | `kernels/tpu_pallas_dfa.py`、`results/google_tpu_*.json` | **D 级：静态 AST + 云配额实测归档** | 已核验 JAX `Pallas` `(8, 128)` `VMEM` 与 `256×256` `MXU` `associative_scan`（*Colab `v5e-1` HTTP `503` 与 Kaggle `v5e-8` 身份核验限制如实归档 `SKIPPED_OR_UNAVAILABLE`；壁仞/寒武纪/燧原已完成 SMI 核验*） |

## 三、三级自动化复现命令

```bash
# 1. 使用 Lean 4.15.0 内核编译验证全部 11 个形式化模块（137 项定理，含 Fin 256 完整字节域同态）
lake -d formal build

# 2. 运行 Rust 单元测试 + Fail-Closed ONNX Opset 18、SHA-256 与三大 NPU 宿主孪生核函数校验
cargo test --release --locked
python3 paper/verify_paper_claims.py

# 3. 自动浅克隆并在 10 个真实未裁剪上游 C99 仓库（zlib/xxHash/bdwgc/cJSON/lz4/gumbo/mruby/stb/lua/wabt）上执行逐块零误差对拍
python3 paper/verify_upstream_c99_corpora.py --fetch-upstream-10
```

## 四、中英双语 3 页开源项目工程技术说明（`paper/`）

- **《xpu-cc 开源项目工程技术说明：跨 GPU、NPU 与 TPU 的形式化验证词法双同态与受限子集内存直链》**（`paper/xpu_cc_paper_zh.{tex,pdf}` 与 `paper/xpu_cc_paper_en.{tex,pdf}`）完整收录了 `Fin 256` Lean 4 证明体系、片上分块几何、68 操作码受限子集 Fail-Open 边界、吞吐量基线口径与上游工具链溯源清单（`benchmarks/hardware_env_provenance.json`）。
- 本地重排请安装 `fonts-noto-cjk` 并使用 **`lualatex`**：`cd paper && lualatex xpu_cc_paper_zh.tex && lualatex xpu_cc_paper_en.tex`。
