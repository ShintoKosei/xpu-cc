# Verification Audit Map, Roofline Trade-Offs & Known Limitations (`xpu-cc v1.2.1`)

This document provides a concise, reviewer-oriented audit guide separating **machine-checked Lean 4 theorems**, **automated CI checks**, **physical hardware measurements**, and **intentional architectural/grammatical boundaries** in `ShintoKosei/xpu-cc` (`v1.2.1`).

## 1. Claim-to-Evidence Traceability Map

| Technical Claim | Primary Source of Truth in Repo | How CI Verifies It (`.github/workflows/ci.yml`) |
| :--- | :--- | :--- |
| **Full `256`-byte (`589,824`-triple) NPU/TPU semiring matrix homomorphism** $\Phi(f_{b_2}\circ f_{b_1}) = \Phi(f_{b_1})\cdot\Phi(f_{b_2})$ | `formal/Formal/Basic.lean` (`stepRawFin256_eq_stepClass`) + `formal/Formal/SemiringHom.lean` (`npu_tpu_full_byte_homomorphism`) + `formal/VerifiedBackend.lean` | `leanprover/lean-action@v1` (`lake build` + `leanchecker` on `leanprover/lean4:v4.15.0`) + numerical cross-check in `paper/verify_paper_claims.py` |
| **Full `256`-byte (`589,824`-triple) SIMT GPU 64-bit packed nibble homomorphism** $\Psi(f_{b_2}\circ f_{b_1}) = \mathtt{compose}(\Psi(f_{b_1}), \Psi(f_{b_2}))$ | `formal/Formal/Basic.lean` (`gpu_packed_full_byte_homomorphism`, `composePackedMonoid_assoc`, `plain_monoid_idempotent`) | `leanprover/lean-action@v1` (pure `Init` `getLsbD` kernel proofs + `decide`, `0 bv_decide`, replayed by `leanchecker`) + `cargo test --release --locked` |
| **IEEE 754 `FP16` exact integer window `[-2048, 2048]` (`4,097` integers) & Tropical block-offset renormalization** | `formal/Formal/MobileNpuPrecision.lean` (`fp16_exact_window_2048_roundtrip`, `fp16_exp26_only_represents_even_integers`, `tropical_renorm_homomorphism`) + `src/mobile_hetero.rs` | `leanprover/lean-action@v1` + `mobile_hetero::tests::*` (`10,000`-step zero-drift stream test) + NumPy `float16` exhaustive check in `verify_paper_claims.py` |
| **SIMT uniform-barrier deadlock freedom & Two-Tier CFG `_call_stack[64]` bisimulation** | `formal/Formal/UniformityLattice.lean`, `BarrierSoundness.lean`, `Dominators.lean`, `PostDominators.lean`, `CfgEquivalence.lean` | `leanprover/lean-action@v1` (`11` `.lean` files, `137` theorems, `0 sorry`, `0 axiom`) |
| **ONNX Opset 18 (`models/npu_dfa_16.onnx`) zero bit errors on unmodified real C99 repositories** | `models/npu_dfa_16.onnx` (`SHA-256: f753abd6...`), `paper/verify_paper_claims.py`, `paper/verify_upstream_c99_corpora.py` | Fail-closed `onnxruntime` run on repo sources + `verify_upstream_c99_corpora.py --fetch-upstream-10` across 10 live cloned C99 repositories |
| **Workstation & mobile toolchain version authenticity (`rustc 1.101.0 (4fe83d837)`, `ort-gpu 1.32.0`, NVIDIA `621.47`, WSL2 `6.18.58.1`)** | `benchmarks/hardware_env_provenance.json` (`upstream_version_authenticity_references`) | JSON schema & artifact SHA-256 check in `paper/verify_paper_claims.py` |

## 2. Chomsky-Hierarchy & Lexical Scope Boundaries (Why 9 States Cannot Lex Nested Comments or Raw Strings)

A finite-state transducer / deterministic finite automaton with $|Q| = 9$ states recognizes strictly **regular** token-masking languages:

1. **In-Scope (Post-Splice Standard C99 / Objective-C)**:
   - Single-line comments `// ... \n`, non-nested block comments `/* ... */`, double-quoted strings `"..."` with `\x` single-byte escape transitions (`q_5 <-> q_6`), and character literals `'...'` with `\x` escapes (`q_7 <-> q_8`).
   - Within this lexical model, **no C99 grammar features are restricted** at Stage-0 (arbitrary structs, unions, floats, function pointers, preprocessor directives, and macros are masked identically to a sequential byte scanner).
2. **Out-of-Scope Without Pre-Pass or Stack/Counter Extension**:
   - **C99 Phase-2 Line Splicing (`\\\n`) & Trigraphs**: In ISO C99 translation phase 2, a trailing backslash-newline `\\\n` splices physical lines *before* comment recognition (e.g., `// comment \` continues onto the next physical line). Run a lightweight SIMD `\\\n` line-splice pass first if inputs rely on multi-line `//` splices.
   - **Nested Block Comments (`/* outer /* inner */ */` in Rust / Swift)**: Arbitrary nesting depth is context-free ($a^n b^n$), which no fixed-state DFA can track without an unbounded counter or stack.
   - **Parameterized Raw Strings (`r#"..."#` in Rust, `R"delim(...)delim"` in C++11, `"""..."""` in Swift)** and **Rust Lifetime Ticks (`'a`)**: In Rust, `'a` is a lifetime identifier rather than an opening character literal `'a'`, so feeding raw Rust syntax containing `'static` or `r#"..."#` directly into the 9-state C99 char-quote rule without a Rust-specific pre-filter would misclassify `'a` as entering `SingleQuoteChar` (`q_7`). In `rust-gpu-cc`, Rust inputs are lowered from **`rustc --emit=mir`** (after `rustc`'s own lexer/parser), while raw-text GPU shader kernels use explicit C-style / TypeScript subset lexing.

## 3. Two-Pass Brace-Delta Resolution (`block_transitions` + `block_raw_brace_deltas`)

Inspecting `models/npu_dfa_16.onnx` in Netron shows two outputs per 16-byte tile:
- `block_transitions` (`float32[B, 9, 9]`): exact 16-byte composed state-transition matrix $M_{\text{tile}} = M_{b_0} M_{b_1} \cdots M_{b_{15}}$.
- `block_raw_brace_deltas` (`int64[B]`): raw unmasked count of `'{'` (`+1`) minus `'}'` (`-1`) inside the 16-byte tile.

Because tile $t$ does not know its entry state $q_{\text{in}}(t)$ until the inter-tile prefix scan $v_{t} = v_0 \cdot \prod_{u < t} M_u$ resolves, masked structural brace depth is recovered in two fast stages:
1. **Fast Path**: Whenever a tile contains zero braces (`block_raw_brace_deltas == 0` and no `{`/`}` bytes) or enters in `Code` (`q_in == 0`) without encountering `/`, `"`, or `'`, `block_raw_brace_deltas[t]` equals the exact structural brace delta in $O(1)$.
2. **Boundary Refinement**: Only the small fraction of tiles that contain `{` or `}` *and* traverse a comment/string state (`q != 0`) evaluate the 16 bytes from the now-known $q_{\text{in}}(t)$ to ignore braces inside comments or literals.

## 4. Roofline & Throughput Baseline Honesty (Why ONNX Matrix Mode Is `89 MiB/s` While Native CUDA Is `2.35 GiB/s`)

| Execution Path & Timing Boundary | Measured Throughput (`RTX 4090` / `K100_AI` / `Ascend 910B/910C` / `OnePlus 15`) | Bytes Expanded per Input Byte | When to Use |
| :--- | :---: | :---: | :--- |
| **Hygon DCU `K100_AI` `hipcc` $\Psi$ 64-bit Scan (`[HBM-only]` vs `[PCIe E2E]`)** | **`41.06 GiB/s` (`0.381 ms`) `[HBM-only]`** / **`4.45 GiB/s` (`3.507 ms`) `[PCIe E2E]`** | `8 B` (`u64` nibble word) | Quantifies the `9.22x` PCIe transfer ceiling vs pure HBM2e SIMT warp scanning (`16 MiB`, `0` errors) |
| **Zero-`nvcc` CUDA $\Psi$ 64-bit Nibble Scan (`RTX 4090` `[PCIe E2E]`)** | **`2,347 MiB/s` (`2.35 GiB/s`)** | `8 B` (`u64` nibble word) | Best choice when a desktop/workstation NVIDIA GPU is available |
| **HiSilicon `Kirin 9020 v2.0` NEON $\Psi$ (`HUAWEI Mate 90 Air` `HMOS 7.0` `[UMA]`)** | **`1,745.6 / 1,918.0 MiB/s` (`1.71 / 1.87 GiB/s`)** | `8 B` (`vqtbl1q_u8` 32B-aligned) | Physical `HarmonyOS 7.0.0.115` flagship (`0` errors); NNRt `OH_NN_ACCELERATOR` compiles 256×16×16 graph in `172.46 ms` |
| **Desktop CPU Native DFA (`i9-13900KF`)** | **`1,023 MiB/s` (`1.02 GiB/s`)** | `1 B` | Best choice on x86_64/ARM64 CPUs when no UMA GPU offload is needed |
| **Mobile `Adreno 840` Vulkan 1.3 $\Psi$ Scan (`OnePlus 15` `[UMA Zero-Copy]`)** | **`357.8 MiB/s` (`0.3578 GiB/s`)** | `8 B` (zero-copy UMA) | `2.54x` faster than OnePlus 15 mobile CPU baseline (`140.6 MiB/s`) |
| **MediaTek `Dimensity 9300+` (`Tab S10 Ultra` `MT6989` `[UMA]` + `ORT 1.20` NNAPI)** | **`53.43 / 64.86 MiB/s`** ($\Psi$); **`5.85 / 6.20 MiB/s`** (ORT) | `8 B` / `324 B` | Physical `Immortalis-G720 MC12` (`10,964 MiB` coherent UMA); `NNAPIFlags.CPU_DISABLED` catches NeuroPilot `INT64 Gather` CPU fallback |
| **ONNX / Semiring $\Phi$ (`DmlEP`/`CUDAEP` `[PCIe E2E]`; `Ascend 910B/910C` & `BI-V100` `[HBM-only]`)** | **`88.96` / `79.75 MiB/s`** (`4090`); **`58.27` / `50.54 MiB/s`** (`910B`/`910C`); **`26.33 MiB/s`** (`BI-V100`) | `324–512 B` (`9×9`/`16×16`) | `14.60x` (`DmlEP`) & `21.15x` (`Ascend 910C` vs ORT CPU); `16×16` Da Vinci Cube fractal padding accelerates `910B`/`910C` by `1.57x–1.59x` over `9×9` |

## 5. 中文摘要：核心防误读与核验边界速查

1. **学术与工程定位**：本项目是开源编译前端代数化与 Lean 4 形式化验证工程探索，随附 3 页文档明确定位为**开源项目工程技术说明（Open-Source Project Technical Note）**，绝非冒充顶会论文，亦非替代完整 Clang/LLVM 或 `rustc`。
2. **完整字节域证明 vs 数值对拍**：`formal/` 已补齐 `Fin 256` 原始字节商分解引理 `stepRawFin256_eq_stepClass` 与 `npu_tpu_full_byte_homomorphism`（`11` 模块 / `137` 定理），CI 每次通过 `leanprover/lean-action@v1` 实跑 `lake build` + `leanchecker`。
3. **语法边界**：9 态正则 DFA 精确覆盖经行拼接后的标准 C99/ObjC 非嵌套注释与字符串；Rust/Swift 嵌套块注释 `/* /* */ */`、原始字符串 `r#"..."#` 与 Rust 生命周期 `'a` 属于非正则或上下文相关特性，不在裸 9 态 DFA 直接处理范围内（`rust-gpu-cc` 走 `rustc --emit=mir` 前端之后，不依赖裸文本 9 态词法处理 Rust 生命周期）。
4. **加速比口径**：`88.96 MiB/s (14.60x)` 与 `79.75 MiB/s (12.18x)` 严格相对于**同一张 Opset 18 `float32` 矩阵图在 ONNX `CPUExecutionProvider` 上的基线（`6.09–6.55 MiB/s`）**；在有通用 CPU SIMD（`1.02 GiB/s`）或 CUDA 位洗牌（`2.35 GiB/s`）的桌面机器上，原生位级代码更快，矩阵同态旨在解决**无分支脉动阵列 NPU/TPU** 上的代数可卸载性与 `FP16`/`INT8` 零漂移问题。
5. **四级硬件证据与计时边界透明化**：严格标注 **`[HBM-only 纯设备核]`**、**`[PCIe E2E 含搬运]`** 与 **`[UMA 零拷贝]`** 三类计时口径，覆盖 **A 级物理真机实测**（RTX 4090 CUDA/DML `[PCIe E2E]`、海光 `DCU K100_AI` `41.06 GiB/s` `[HBM-only]` vs `4.45 GiB/s` `[PCIe E2E]`、华为昇腾 `Ascend 910B/910C` `58.27/50.54 MiB/s` `[HBM-only]` + `bisheng` `.o` + `atc` `.om`、天数 `BI-V100` `26.33 MiB/s` `[HBM-only]`、**华为 `Mate 90 Air` `HarmonyOS 7.0.0.115` 麒麟 `9020 v2.0` `1.705/1.873 GiB/s` `[UMA]` + NNRt `OH_NN_ACCELERATOR` `172.46 ms` 在线构图编译**、**三星 `Galaxy Tab S10 Ultra` 联发科天玑 `9300+` `MT6989` `53.43/64.86 MiB/s` `[UMA]` + `Immortalis-G720 MC12` `10,964 MiB` UMA + `NNAPIFlags.CPU_DISABLED` NeuroPilot `INT64 Gather` 回退防伪审计**、一加 15 Adreno 840 `0.3578 GiB/s` `[UMA]`），以及完整归档于 `benchmarks/results/*.json` 的 `SKIPPED_OR_UNAVAILABLE` 硬件/平台边界（壁仞 `SUDNN` `B1<=1024`、寒武纪/燧原镜像限制、WeTest `0` 分钟、Colab HTTP `503` 与 Kaggle 身份核验限制）。
