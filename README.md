# `xpu-cc` (`v1.2.1`) — Lean-4-Verified Monoid & Semiring Matrix Homomorphisms for Heterogeneous Stage-0 Lexical Masking

**English** · [简体中文](./README.zh-CN.md) · [Multi-XPU Benchmark Summary (`benchmarks/SUMMARY.md`)](./benchmarks/SUMMARY.md) · [Verification, Roofline & Limitations (`docs/VERIFICATION-AND-LIMITATIONS.md`)](./docs/VERIFICATION-AND-LIMITATIONS.md)

| Category | Status & Verified Specifications |
| :--- | :--- |
| **CI & License** | [![CI](https://img.shields.io/github/actions/workflow/status/ShintoKosei/xpu-cc/ci.yml?branch=main&logo=githubactions&logoColor=white&label=CI%20%2B%20Lean%204.15)](https://github.com/ShintoKosei/xpu-cc/actions/workflows/ci.yml) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](./LICENSE) |
| **Formal & Artifact Spec** | [![Lean 4.15 Verified](https://img.shields.io/badge/Lean_4.15_lake_build-0_sorry_%7C_Fin_256_(589%2C824_Triples)-10b981.svg)](./formal/VerifiedBackend.lean) [![ONNX Opset 18](https://img.shields.io/badge/ONNX_IR_v8-Opset_18_10--Repo_CI_Verified-0f766e.svg)](./models/npu_dfa_16.onnx) [![Technical Note](https://img.shields.io/badge/Genre-Open--Source_Technical_Note_(3_Pages)-4f46e5.svg)](./paper/xpu_cc_paper_en.pdf) |

> **Positioning Note**: `xpu-cc` is an open-source systems & formal-methods engineering exploration (accompanied by a 3-page **Open-Source Project Technical Note**, not a peer-reviewed conference paper and not a replacement for full Clang/LLVM or `rustc`). It investigates how sequential finite-state dependencies in compiler Stage-0 lexical masking can be reformulated as **associative monoid words ($\Psi$)** on SIMT GPUs and **one-hot semiring matrix products ($\Phi$)** on branchless systolic NPU/TPU cores, with machine-checked equivalence in **Lean 4.15.0**.

## 1. Algebraic Core, `Fin 256` Lean 4 Proof Closure & Exact Lexical Scope

Let $Q = \{0, 1, \dots, 8\}$ denote the 9-state **non-nested C-family lexical masking DFA** (`0`: normal code, `1`: `/` lookahead, `2`: `//` line comment, `3`: `/* ... */` block comment body, `4`: `*` close lookahead, `5–6`: `"..."` string & `\` escape, `7–8`: `'...'` character literal & `\` escape). Every raw byte $b \in \Sigma = \{0, \dots, 255\}$ (`Fin 256`) induces a state transition map $f_b: Q \to Q$, embedded into $\{0, 1\}^{9 \times 9}$ via $\Phi(f)_{i, j} = \mathbf{1}[f(i) = j]$.

In `formal/Formal/Basic.lean`, `formal/Formal/SemiringHom.lean`, and `formal/VerifiedBackend.lean` (`11` `.lean` files, **`137` theorems**, pure `Init` kernel bitwise & algebraic proofs with `0 bv_decide`, `0 native_decide`, `0 sorry`, `0 axiom`, compiled and replayed on every CI run via `leanprover/lean-action@v1` `lake build` + `leanchecker`):
1. **`stepRawFin256_eq_stepClass`** (`by decide` across all $256 \times 9 = 2,304$ raw byte-state pairs) proves that the raw 256-byte transition table `stepRawFin256 : Fin 256 → Fin 9 → Fin 9` factors identically through `classifyFin256 : Fin 256 → Fin 7` and `stepClass`.
2. **`npu_tpu_full_byte_homomorphism`** and **`gpu_packed_full_byte_homomorphism`** lift the 7-class semiring matrix theorem (`npu_tpu_tensor_matmul_homomorphism`) to the **complete 256-byte alphabet** (`∀ (b1 b2 : Fin 256) (i k : Fin 9)`), formally proving all **$256 \times 256 \times 9 = 589,824$ state-transition triples** inside Lean 4:

$$\Phi(f_{b_2} \circ f_{b_1}) = \Phi(f_{b_1}) \cdot \Phi(f_{b_2})$$

### Explicit Scope, Non-Goals & Architectural Boundaries (Read Before Benchmarking)

- **Lexical Automaton Scope (Regular C99/ObjC vs Non-Regular Extensions)**:
  - **Supported (`100.0000%` bit-exact across 10 real upstream C99 repos in CI)**: Post-line-splice standard C99 / Objective-C source files (`//...\n`, non-nested `/*...*/`, `"..."` and `'...'` with `\` escapes, arbitrary C99 expressions/macros/types/structs without grammar restrictions).
  - **Explicitly Outside a 9-State Regular DFA**: Context-free **nested block comments** (`/* outer /* inner */ */` in Rust/Swift), delimiter-parameterized **raw strings** (Rust `r#"..."#`, C++11 `R"d(...)d"`, Swift `"""..."""`), **Rust lifetime ticks** (`'a`, which collide with `'c'` character-literal opening quotes without token-context lookahead), and **un-spliced C Phase-2 backslash-newlines** (`// comment \` continuing onto the next line). Handling those requires either a Phase-2 line-splice pre-pass or a stack/counter pre-filter.
- **Two-Stage Brace-Delta Resolution in `models/npu_dfa_16.onnx`**:
  - `npu_dfa_16.onnx` emits two tensors per 16-byte tile: `block_transitions` (`[B, 9, 9]` exact tile endomorphism) and `block_raw_brace_deltas` (`[B]` unmasked `{` minus `}` count). Because a tile's incoming DFA state $q_{\text{in}}$ is only known after the inter-tile prefix product finishes, `block_raw_brace_deltas` acts as an $O(1)$ fast-path summary for tiles whose incoming state is `Code` (`q = 0`) with no comment/string triggers; tiles intersecting non-code states refine masked braces using $q_{\text{in}}$ in the lightweight host/SIMD stitch pass.
- **Throughput Roofline & Speedup Baseline Disclosure (`ONNX EP` vs `Native CPU/GPU`)**:
  - In Section 3 below, the **`14.60x` (`88.96 MiB/s` on `DmlEP`)** and **`12.62x` (`74.48–79.75 MiB/s` on `CUDAEP`)** speedups measure **ONNX Hardware ExecutionProviders against ONNX `CPUExecutionProvider` (`6.09 / 5.90 MiB/s`) executing the exact same dense Opset 18 `float32` `9×9` matrix graph** (which expands each byte $81\times$ into a $9\times 9$ matrix).
  - **Native bit-packed CPU/GPU code is faster in absolute MiB/s on desktop hardware**: on the same RTX 4090 / i9-13900KF workstation, native CPU DFA scanning runs at **`1.02 GiB/s`** and Zero-`nvcc` CUDA $\Psi$-nibble scanning runs at **`2.35 GiB/s`**. The $\Phi$ matrix representation is designed for **branchless systolic NPU/TPU cores that lack SIMT warp shuffles or general scalar ALUs** (e.g., offloading idle SoC NPU silicon or keeping Stage-0 code chunking resident on NPU alongside on-device code models), **not** to beat native SIMD/CUDA bit-packing on CPUs or discrete GPUs.
- **Standalone `xpu-cc` Crate vs Companion `apple-cross-action` Repo**:
  - **Included directly in this repository (`ShintoKosei/xpu-cc`)**: Complete 11-module / 137-theorem Lean 4.15 proof library (`formal/`), Rust algebraic & mobile-hetero core (`src/`), `models/npu_dfa_16.onnx`, 5 target kernels (`kernels/`), environment provenance (`benchmarks/hardware_env_provenance.json`), fail-closed verifiers (`paper/verify_*.py`), and 3-page bilingual Technical Notes (`paper/*.{tex,pdf}`).
  - **Located in companion repository [`ShintoKosei/apple-cross-action`](https://github.com/ShintoKosei/apple-cross-action)**: Full 68-opcode freestanding Dual-ISA (`arm64`+`x86_64`) Mach-O/UDZO `.dmg` packager (with automatic Fail-Open to `clang` + `ld64.lld`) and the `rust-gpu-cc` post-MIR prototype evaluated in Section 4.3 of the Technical Note.

## 2. Four-Tier Hardware Verification Evidence Matrix (`v1.2.1`)

Every backend is classified strictly by the verification evidence present in [`benchmarks/SUMMARY.md`](./benchmarks/SUMMARY.md) and [`benchmarks/hardware_env_provenance.json`](./benchmarks/hardware_env_provenance.json):

| Backend / Target | Artifact | Evidence Tier | Exact Verified Scope & Timing Boundary (`[HBM-only]` / `[PCIe E2E]` / `[UMA]`) |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA (PTX64 & ORT CUDA 13)** | `src/xpu_cc.rs`, `models/npu_dfa_16.onnx` | **Tier A: Physical Silicon Executed** | Physical **RTX 4090** (`Driver 621.47`): Zero-`nvcc` $\Psi$ **`2.35 GiB/s`** & `ort-gpu 1.32.0` **`74.48–79.75 MiB/s` `[PCIe E2E]`** (`0` bit errors across `49` C99 files & `16 MiB`) |
| **DirectML (`DmlExecutionProvider`)** | `models/npu_dfa_16.onnx` (`86,708 B`) | **Tier A: Physical Silicon Executed** | Physical **RTX 4090** (Win11, `ort-dml 1.24.4`): **`13.92–15.67 ms` (`88.96–89.34 MiB/s` `[PCIe E2E]`, `14.60x` vs ONNX `CPUEP`)**, `0` bit errors |
| **Hygon DCU `K100_AI` & Iluvatar `BI-V100`** | `benchmarks/portable_xpu_probe.py` | **Tier A: Physical Silicon Executed** | Physical **`K100_AI`** (`DTK 25.10 hipcc`): $\Psi$ **`27.29/41.06 GiB/s` `[HBM-only]`** vs **`2.99/4.45 GiB/s` `[PCIe E2E]`**, $\Phi$ **`216.19 MiB/s`**; **`BI-V100`** $\Phi$ **`26.33 MiB/s` `[HBM-only]`** (`0` err) |
| **Huawei Ascend `910B` & `910C` (`16³` Cube)** | `kernels/ascend_aicore_dfa.cpp`, `results/*.json` | **Tier A: Physical Silicon Executed** | Physical **`Ascend 910B2`** (**`58.27 MiB/s` `[HBM-only]`**, `1.57x` vs `9×9`, **`bisheng dav-c220` `33,648 B` `.o` + `atc` `191,383 B` `.om`**) & **`910C`** (**`50.54 MiB/s`**, `1.59x`, `21.15x` vs CPU, `atc` `224,999 B` `.om`) |
| **Qualcomm Adreno 840 Mobile UMA** | `src/xpu_cc.rs` (Vulkan 1.3 SPIR-V) | **Tier A: Physical Silicon Executed** | Physical **OnePlus 15 (`SM8850`)** Android 16 Termux: **`0.3578 GiB/s` `[UMA Zero-Copy]`** (`2.54x` vs mobile CPU `0.1406 GiB/s`, `26.50x` vs desktop PCIe Vulkan) |
| **CPU-SIMD / Multi-ISA ELF64 / CI ORT** | `src/verified_isa.rs`, `paper/*.py` | **Tier A: Physical + CI Executed** | Executed on every GitHub Actions CI run (`x86_64`, `LoongArch64`/`RISC-V 64` encoding, fail-closed `CPUExecutionProvider` across 10 upstream C99 repos) |
| **Qualcomm Hexagon V73/V79 (`HVX`)** | `kernels/hexagon_hvx_vlut32.c` | **Tier B: On-Device Probe + Real ISA Codegen** | Physical **OnePlus 15 (`SM8850`)** live `libQnnHtp.so` + `libcdsprpc.so` probe & on-device `clang 21.1.8` `3,872 B` `v20.b = vlut32(...)` VLIW emission *(standalone DSP Skel latency separate)* |
| **HiSilicon Kirin `9020 v2.0` (`HMOS 7.0`)** | `benchmarks/harmonyos_hmos7/`, `results/huawei_*.json` | **Tier A: Physical Silicon Executed** | Physical **`HUAWEI Mate 90 Air` (`HarmonyOS 7.0.0.115` API 26)**: NEON $\Psi$ **`1.705/1.873 GiB/s` `[UMA]`** (`0` err), `12/12` 32B align, NNRt **`NPU_...kirin9020_v2_0` (`OH_NN_ACCELERATOR`) `172.46 ms` graph compile** *(monolithic 81K-tile `OH_NNTensor_Create` cap logged)* |
| **MediaTek Dimensity `9300+` (`MT6989`)** | `src/mobile_hetero.rs`, `results/samsung_*.json` | **Tier A: Physical Silicon Executed** | Physical **`Galaxy Tab S10 Ultra` (Android 14)**: `NATIVE_ARM64_PSI64` **`53.43/64.86 MiB/s` `[UMA]`**, **`Immortalis-G720 MC12` `10,964 MiB` coherent UMA**, `ORT 1.20` `NNAPI` `5.85`/`CPU` `6.20 MiB/s` (`0` err; `NNAPIFlags.CPU_DISABLED` caught NeuroPilot `INT64 Gather` fallback) |
| **Google Cloud TPU (`v5e-1 / v5e-8`)** | `kernels/tpu_pallas_dfa.py`, `results/google_tpu_*.json` | **Tier D: Static AST + Quota Audit Archived** | JAX `Pallas` `(8, 128)` `VMEM` & `256×256` `MXU` `associative_scan` verified *(live Colab `v5e-1` HTTP `503` & Kaggle `v5e-8` identity gate archived as `SKIPPED_OR_UNAVAILABLE`; Biren/MLU/Enflame SMI audited)* |

## 3. Three-Level Reproducible Verification Suite

```bash
# 1. Kernel-check all 11 Lean 4.15.0 modules (137 theorems, including Fin 256 full-byte homomorphisms)
lake -d formal build

# 2. Run Rust unit tests + fail-closed ONNX Opset 18, SHA-256 & tri-NPU host reference kernel verification
cargo test --release --locked
python3 paper/verify_paper_claims.py

# 3. Clone & verify 10 real unmodified upstream C99 repositories (zlib, xxHash, bdwgc, cJSON, lz4, gumbo, mruby, stb, lua, wabt)
python3 paper/verify_upstream_c99_corpora.py --fetch-upstream-10
```

## 4. Bilingual 3-Page Open-Source Project Technical Notes (`paper/`)

- **《xpu-cc 开源项目工程技术说明：跨 GPU、NPU 与 TPU 的形式化验证词法双同态与受限子集内存直链》** (`paper/xpu_cc_paper_zh.{tex,pdf}` and `paper/xpu_cc_paper_en.{tex,pdf}`) documents the `Fin 256` Lean 4 proofs, hardware tiling geometry, 68-opcode Fail-Open subset boundary, roofline trade-offs, and upstream version provenance (`benchmarks/hardware_env_provenance.json`).
- Typeset strictly with **`lualatex`** and `fonts-noto-cjk`: `cd paper && lualatex xpu_cc_paper_en.tex && lualatex xpu_cc_paper_zh.tex`.
