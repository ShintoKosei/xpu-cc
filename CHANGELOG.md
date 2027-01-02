# Changelog

All notable changes to `xpu-cc` are documented in this file.

## [v1.2.1] - 2027-01-02

### English

Highlights:
* Verified HarmonyOS 7 Kirin 9020 v2.0 physical flagship NPU and NEON throughput
* Verified MediaTek Dimensity 9300+ physical tablet UMA and NNAPI HAL boundaries
* Completed physical silicon coverage across seven heterogeneous mobile and server ecosystems
* Updated bilingual three-page LuaLaTeX technical notes with unified timing-boundary tags

Changes:
* Promoted HiSilicon Kirin 9020 v2.0 and MediaTek Dimensity 9300+ to Tier A physical silicon in the hardware verification matrix
* Standardized explicit `[HBM-only]`, `[PCIe E2E]`, and `[UMA]` timing-boundary labels across `benchmarks/SUMMARY.md`, `README*.md`, and `paper/xpu_cc_paper_{zh,en}.tex`
* Updated artifact verifier and crate metadata version to `1.2.1` while preserving `v1.2.0` release history

Features:
* Physical HarmonyOS 7 `Kirin 9020 v2.0` Stage `.hap` benchmark on `HUAWEI Mate 90 Air` (`SUP-AL91` / `HL1SDMM`, `HarmonyOS 7.0.0.115` / `OpenHarmony-7.0.0.115`, `API Level 26`):
  * Enumerated dedicated Kirin Da Vinci NPU `NPU_ohos.boot.hardware.kirin9020_v2_0` (`OH_NN_ACCELERATOR`, `nnrt_non_cpu: true`) and verified `12/12` on-device 32-byte `posix_memalign` allocations
  * Compiled the online `256x16x16` `OH_NN_OPS_GATHER` + `OH_NN_OPS_MATMUL` graph on the Kirin NPU driver in `172.462 ms` and documented API 12 `OH_NNTensor_Create` single-tensor shared-memory limits on monolithic `81,511`-tile buffers
  * Achieved `0.713 ms` (`1,745.63 MiB/s` / `1.705 GiB/s` `[UMA]`) on 49 unmodified C99 files and `8.342 ms` (`1,918.00 MiB/s` / `1.873 GiB/s` `[UMA]`) on `16 MiB` via Taishan ARM64 NEON `vqtbl1q_u8` 64-bit `Psi`-monoid scanning with `0` state and `0` brace bit errors
* Physical `MediaTek Dimensity 9300+` (`MT6989`) benchmark and NeuroPilot HAL audit on `Samsung Galaxy Tab S10 Ultra` (`SM-X920`, `Android 14`, `Mali-G720-Immortalis MC12` with `10,964 MiB` coherent Vulkan UMA):
  * Achieved `23.278 ms` (`53.43 MiB/s` `[UMA]`) on 49 unmodified C99 files and `246.675 ms` (`64.86 MiB/s` `[UMA]`) on `16 MiB` via 32-byte-aligned `NATIVE_ARM64_PSI64` with `0` bit errors
  * Measured `ORT 1.20.0` `NNAPI_DEFAULT` (`5.85 MiB/s`) against `ORT_CPU` (`6.20 MiB/s`) on 49 real C99 files with `0` bit errors
  * Enforced `NNAPIFlags.CPU_DISABLED` with `session.disable_cpu_ep_fallback=1` to detect and record NeuroPilot HAL partial CPU fallback on `INT64 Gather`/reshape nodes (`REJECTED_BY_HAL_OR_PARTIAL_CPU_FALLBACK`, `full_hw_npu: false`)

Bugfixes:
* Fixed Android native benchmark library startup failure caused by unbundled dynamic C++ runtime linkage by statically linking `libc++` with 16 KiB ELF page alignment (Android / Dimensity, ARM64)
* Fixed remote test-farm WebSocket upload stalls on uncompressed ONNX Runtime shared libraries by enabling deflate packaging with explicit native library extraction (Android / Benchmark Runner)

SHA256 checksums for release assets are verified in CI and recorded in benchmarks/hardware_env_provenance.json.

### 简体中文

核心亮点：
* 完成鸿蒙 7 麒麟 9020 v2.0 物理真机实测
* 完成联发科天玑 9300+ 平板真机与 NNAPI 审计
* 实现七大移动与云端异构硬件生态的完整物理真机覆盖
* 更新双语 3 页技术说明并统一三类计时边界标注

变更：
* 在四级硬件证据矩阵中将海思麒麟 `9020 v2.0` 与联发科天玑 `9300+` 升级为 A 级物理真机实测
* 在 `benchmarks/SUMMARY.md`、`README*.md` 与 `paper/xpu_cc_paper_{zh,en}.tex` 中统一区分 `[HBM-only]`、`[PCIe E2E]` 与 `[UMA]` 三类计时边界
* 将构件校验器与 Rust 包元数据升级至 `1.2.1`，并完整保留 `v1.2.0` 发布历史

新增特性：
* `HUAWEI Mate 90 Air`（`SUP-AL91` / `HL1SDMM`，`HarmonyOS 7.0.0.115` / `OpenHarmony-7.0.0.115`，`API Level 26`）麒麟 `Kirin 9020 v2.0` Stage `.hap` 物理真机实测：
  * 真机 NNRt 枚举命中专用达芬奇加速器 `NPU_ohos.boot.hardware.kirin9020_v2_0`（`OH_NN_ACCELERATOR`，`nnrt_non_cpu: true`），并通过 `12/12` 次 32 字节 `posix_memalign` 对齐校验
  * 在麒麟 NPU 驱动上完成在线 `256x16x16` `OH_NN_OPS_GATHER` + `OH_NN_OPS_MATMUL` 计算图编译（耗时 `172.462 ms`），并如实披露 API 12 `OH_NNTensor_Create` 在全量 `81,511` 块单张量上的设备共享内存上限
  * 泰山架构原生 ARM64 NEON `vqtbl1q_u8` 64 位 `Psi`-单子在 49 个未裁剪 C99 文件上达 `0.713 ms`（`1,745.63 MiB/s` / `1.705 GiB/s` `[UMA]`），在 `16 MiB` 压力集上达 `8.342 ms`（`1,918.00 MiB/s` / `1.873 GiB/s` `[UMA]`），全程 `0` 状态与花括号位误差
* `Samsung Galaxy Tab S10 Ultra`（`SM-X920`，`Android 14`，`Mali-G720-Immortalis MC12` `10,964 MiB` 一致性 Vulkan UMA）天玑 `Dimensity 9300+`（`MT6989`）物理真机实测与 NeuroPilot HAL 防伪审计：
  * 32 字节对齐 `NATIVE_ARM64_PSI64` 在 49 个真实 C99 文件上达 `23.278 ms`（`53.43 MiB/s` `[UMA]`），在 `16 MiB` 压力集上达 `246.675 ms`（`64.86 MiB/s` `[UMA]`），`0` 位误差
  * 实测 `ORT 1.20.0` `NNAPI_DEFAULT`（`5.85 MiB/s`）与 `ORT_CPU`（`6.20 MiB/s`）同机基线，`0` 位误差
  * 通过 `NNAPIFlags.CPU_DISABLED` 与 `session.disable_cpu_ep_fallback=1` 捕获并记录 NeuroPilot HAL 将 `INT64 Gather`/变形节点分配回默认 CPU EP 的子图切分边界（`REJECTED_BY_HAL_OR_PARTIAL_CPU_FALLBACK`，`full_hw_npu: false`）

问题修复：
* 修复 Android 原生基准动态库因未捆绑 C++ 运行时导致的启动加载失败，改为静态链接 `libc++` 并对齐 16 KiB ELF 页边界 (Android / Dimensity, ARM64)
* 修复云真机平台 WebSocket 上传未压缩 ONNX Runtime 动态库时的传输卡顿，启用压缩封装并配置原生库显式解压 (Android / Benchmark Runner)

发布资产的 SHA256 校验和已在 CI 中完成验证，并记录于 benchmarks/hardware_env_provenance.json。

## [v1.2.0] - 2027-01-02

### English

Highlights:
* Proved full 256-byte 589,824-triple monoid and semiring homomorphisms in Lean 4.15.0
* Verified zero bit errors across ten unmodified upstream C99 repositories in CI
* Benchmarked physical Ascend 910B/910C, Hygon K100_AI, Iluvatar BI-V100, RTX 4090, and SM8850
* Shipped 51-file HarmonyOS 7 Native C++17 Stage benchmark project and bilingual notes

Changes:
* Migrated all 11 Lean 4.15.0 modules (`137` theorems) to pure `Init` kernel proofs (`0 bv_decide`, `0 native_decide`, `0 sorry`, `0 axiom`) verified by `lake build --wfail` and `leanchecker: true`
* Enforced fail-closed ONNX Opset 18 SHA-256 verification and explicit `[HBM-only]`, `[PCIe E2E]`, and `[UMA Zero-Copy]` timing boundaries
* Archived `SKIPPED_OR_UNAVAILABLE` hardware and container boundaries (`Biren BIREN106M` `SUDNN` `B1 <= 1024`, `Cambricon MLU290`, `Enflame T20/S60`, `Colab v5e-1` HTTP `503`, `Kaggle v5e-8`) without CPU substitution

Features:
* Universal `Fin 256` (`589,824`-triple) pure-kernel Lean 4.15.0 proof suite:
  * Formalized direct raw-byte transitions `stepRawFin256 : Fin 256 -> Fin 9 -> Fin 9` and the `2,304`-case quotient factorization lemma `stepRawFin256_eq_stepClass`
  * Proved universal `Fin 256 x Fin 256` theorems `npu_tpu_full_byte_homomorphism` and `gpu_packed_full_byte_homomorphism` alongside full `2^32`/`2^64` multi-ISA bitfield roundtrips
  * Proved the `4,097`-integer `FP16` `[-2048, 2048]` exactness window (`fp16_exact_window_2048_roundtrip`) and Tropical block-offset renormalization (`tropical_renorm_homomorphism`)
* Fail-closed ONNX Opset 18 verifier and 10-repository upstream C99 regression suite (`zlib`, `xxHash`, `bdwgc`, `cJSON`, `lz4`, `gumbo-parser`, `mruby`, `stb`, `lua`, `wabt`) with `0` bit errors
* Multi-XPU physical silicon benchmarks and device kernels:
  * Benchmarked physical Huawei `Ascend 910B` (`58.27 MiB/s` `[HBM-only]`, `1.57x` `16x16` vs `9x9` Cube fractal speedup, `bisheng dav-c220` `33,648 B` `.o` + `atc` `191,383 B` `.om`) and `Ascend 910C` (`50.54 MiB/s` `[HBM-only]`, `1.59x` Cube speedup, `21.15x` vs ORT CPU, `atc` `224,999 B` `.om`)
  * Benchmarked physical Hygon `DCU K100_AI` (`41.06 GiB/s` `[HBM-only]` vs `4.45 GiB/s` `[PCIe E2E]` `hipcc` `Psi`-scan, `216.19 MiB/s` ROCm `Phi` GEMM) and Iluvatar CoreX `BI-V100` (`26.33 MiB/s` `[HBM-only]`)
  * Benchmarked physical `NVIDIA GeForce RTX 4090` (`2.35 GiB/s` Zero-`nvcc` PTX64, `88.96-89.34 MiB/s` `DmlEP` & `74.48-79.75 MiB/s` `CUDAEP` `[PCIe E2E]`) and `OnePlus 15` `SM8850` `Adreno 840` (`0.3578 GiB/s` `[UMA Zero-Copy]`, `3,872 B` Hexagon V73 `vlut32` VLIW assembly)
  * Added 51-file HarmonyOS 7 (`SDK 26.0.1`) Native C++17 Stage `.hap` project (`MindSpore Lite` + `NNRt` online graph, 32-byte `smmu_davinci` alignment check) and Google Cloud TPU JAX `Pallas` associative-scan kernel

Bugfixes:
* Fixed standalone `lean4checker` kernel replay failures caused by asynchronous `bv_decide` `_reflection_def` declarations in Lean 4.15.0 by proving all bitvector theorems directly in pure `Init` (Lean 4 / Formal Verification, CI)
* Fixed Ascend host functional twin brace-delta layout mismatches on unsigned-char ARM64 Linux hosts by adding `-fsigned-char` and aligned delta strides (Ascend / Benchmark Probe, Linux ARM64)
* Fixed strict Clippy warnings in FP16 block-renormalization lane scanning by refactoring nested conditionals and indexed loops into iterator combinators (Mobile Hetero / Rust Core)

SHA256 checksums for release assets are verified in CI and recorded in benchmarks/hardware_env_provenance.json.

### 简体中文

核心亮点：
* 完成 Lean 4.15 完整 256 字节双同态内核证明
* 通过 10 个真实上游 C99 仓库逐块零误差对拍
* 完成昇腾、海光、天数、RTX 4090 等多平台真机实测
* 新增鸿蒙 7 原生 C++17 基准工程与双语技术说明

变更：
* 将全部 `11` 个 Lean 4.15.0 模块（`137` 项定理）升级为纯 `Init` 内核证明（`0 bv_decide`、`0 native_decide`、`0 sorry`、`0 axiom`），通过 `lake build --wfail` 与 `leanchecker: true` 独立重放校验
* 强制执行 ONNX Opset 18 SHA-256 完整性校验，并显式区分 `[HBM-only]`、`[PCIe E2E]` 与 `[UMA Zero-Copy]` 计时边界
* 如实归档受算子或容器环境限制的 `SKIPPED_OR_UNAVAILABLE` 平台边界（壁仞 `BIREN106M` `SUDNN` `B1 <= 1024`、寒武纪 `MLU290`、燧原 `T20/S60`、Colab `v5e-1` HTTP `503`、Kaggle `v5e-8`），绝不以 CPU 回退替代

新增特性：
* `Fin 256` 完整字节域（`589,824` 三元组）纯 `Init` 内核 Lean 4.15.0 证明库：
  * 定义原始字节转移函数 `stepRawFin256 : Fin 256 -> Fin 9 -> Fin 9` 并证明 `2,304` 用例商分解引理 `stepRawFin256_eq_stepClass`
  * 证明完整字节域定理 `npu_tpu_full_byte_homomorphism`、`gpu_packed_full_byte_homomorphism` 及全位宽多架构指令位域往返定理
  * 证明 `4,097` 连续整数 `FP16` `[-2048, 2048]` 精确窗口定理（`fp16_exact_window_2048_roundtrip`）与 Tropical 分块偏移重归一化同态（`tropical_renorm_homomorphism`）
* Fail-Closed ONNX Opset 18 校验器与 10 仓真实上游 C99 自动化回归套件（`zlib`、`xxHash`、`bdwgc`、`cJSON`、`lz4`、`gumbo-parser`、`mruby`、`stb`、`lua`、`wabt`），全程 `0` 位误差
* 多平台异构 XPU 物理真机实测与设备核函数：
  * 物理实测华为昇腾 `Ascend 910B`（`58.27 MiB/s` `[HBM-only]`，`16x16` 较 `9x9` 分形加速 `1.57x`，`bisheng dav-c220` `33,648 B` `.o` + `atc` `191,383 B` `.om`）与 `Ascend 910C`（`50.54 MiB/s` `[HBM-only]`，分形加速 `1.59x`，较同机 ORT CPU 快 `21.15x`，`atc` `224,999 B` `.om`）
  * 物理实测海光 `DCU K100_AI`（`hipcc` `Psi`-扫描 `41.06 GiB/s` `[HBM-only]` vs `4.45 GiB/s` `[PCIe E2E]` 双口径，ROCm `Phi` GEMM `216.19 MiB/s`）与天数智芯 `BI-V100`（`26.33 MiB/s` `[HBM-only]`）
  * 物理实测 `NVIDIA GeForce RTX 4090`（零 `nvcc` PTX64 `2.35 GiB/s`，`DmlEP` `88.96-89.34 MiB/s` 与 `CUDAEP` `74.48-79.75 MiB/s` `[PCIe E2E]`）及一加 15 `SM8850` `Adreno 840`（`0.3578 GiB/s` `[UMA Zero-Copy]`，机载编出 `3,872 B` Hexagon V73 `vlut32` VLIW 汇编）
  * 提供 51 文件 HarmonyOS 7（`SDK 26.0.1`）Native C++17 Stage `.hap` 工程（`MindSpore Lite` + `NNRt` 在线构图、32 字节 `smmu_davinci` 对齐校验）与 Google Cloud TPU JAX `Pallas` 关联扫描核函数

问题修复：
* 修复 Lean 4.15.0 中 `bv_decide` 生成异步 `_reflection_def` 常量导致外部 `lean4checker` 独立重放失败的问题，改为使用纯 `Init` 内核逐位与代数证明 (Lean 4 / Formal Verification, CI)
* 修复昇腾宿主功能孪生核在无符号 `char` ARM64 Linux 主机上的花括号净差写入偏移问题，补充 `-fsigned-char` 编译标志与对齐步长 (Ascend / Benchmark Probe, Linux ARM64)
* 修复 `FP16` 分块重归一化通道扫描中的严格 Clippy 告警，将嵌套条件与下标循环重构为迭代器组合子 (Mobile Hetero / Rust Core)

发布资产的 SHA256 校验和已在 CI 中完成验证，并记录于 benchmarks/hardware_env_provenance.json。
