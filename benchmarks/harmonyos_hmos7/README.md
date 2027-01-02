# XPU-CC HarmonyOS API 12+ (HarmonyOS NEXT / 6 / 7) Native C++ Stage-0 Benchmark

标准 **HarmonyOS Stage 模型 + Native C++17（N-API）** 麒麟（Kirin）NPU 与 ARM64 双同态（$\Phi$ 半环矩阵乘 + $\Psi$ 64-bit Nibble Monoid）端侧基准工程（`bundleName: "io.xpucc.hmos7bench"`，`compatibleSdkVersion: "5.0.0(12)"`，纯官方 NDK、零闭源三方库、纯 LF `CR == 0`）。

## 1. 架构与双路径防伪设计

1. **自启动异步执行（零人工点击）**：
   - `EntryAbility.ets` 自动设置屏幕常亮（`setWindowKeepScreenOn(true)`）并加载 `pages/Index.ets`。
   - `Index.ets` 在 `aboutToAppear()` 中读取 `rawfile/real_c99_49.bin`（49 个未裁剪真实上游 C99 文件，精确 `41,976` 行 / `1,304,170 B` / `81,511` 个 16B tiles）与可选构建期 `rawfile/npu_dfa_16.ms`，通过 `@ohos.taskpool`（`@Concurrent`）异步调用 `libentry.runKirinBenchmark(...)`。
2. **路径 1 — MindSpore Lite NDK + Kirin NPU Delegate（`entry/src/main/cpp/mslite_kirin_engine.cpp`）**：
   - 链接官方 `libmindspore_lite_ndk.so`（`<mindspore/model.h>` / `<mindspore/context.h>`）。
   - 加载 `rawfile/npu_dfa_16.ms`，配置 `OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_KIRIN_NPU)` 并启用 FP16 脉动加速（`OH_AI_DeviceInfoSetEnableFP16(..., true)`；在纯血鸿蒙 NNRt 路由下自动兼容专用 `OH_AI_NNRTDEVICE_ACCELERATOR`，且 NPU 上下文绝不附加 CPU 回退设备，严防静默回退），同时实测同机 `OH_AI_DEVICETYPE_CPU` 基线。
3. **路径 2 — HarmonyOS NNRt 原生在线构图回退机制（`entry/src/main/cpp/nnrt_online_engine.cpp`）**：
   - 链接官方 `libneural_network_core.so`（`<neural_network_runtime/neural_network_core.h>` / `<neural_network_runtime/neural_network_runtime.h>`）。
   - 无需离线 `.ms` 文件，直接在 C++17 中通过 `OH_NNModel` 构建与 Stage-0 完全等价的 $256 \times 16 \times 16$（Da Vinci Cube 分形对齐）单热转移表 `OH_NN_OPS_GATHER` + 4 层二叉树批量 `OH_NN_OPS_MATMUL` 归约图（及花括号净差 `Gather` + 4 层 `OH_NN_OPS_ADD` 归约树）。
   - 调用 `OH_NNDevice_GetAllDevicesID` / `OH_NNDevice_GetName` / `OH_NNDevice_GetType` 枚举硬件加速器并强制校验 **`devType != OH_NN_CPU`**（若系统仅暴露 `OH_NN_CPU` 则诚实返回 `NO_DEDICATED_NPU_DEVICE`，绝不以 CPU 冒充 NPU）。
4. **强制 32 B 对齐与防截断 `HiLog` 输出（`stage0_dfa_reference.h` / `bench_runner.cpp`）**：
   - 所有输入输出与权重张量缓冲区统一经 `posix_memalign(&ptr, 32, aligned_bytes)` 按 32 B 向上取整并断言 `(uintptr_t)ptr % 32 == 0`（对应论文第 2 节 `smmu_davinci` 32B 数据块零越界/零未对齐故障不变量）。
   - 读取 `<deviceinfo.h>`（`OH_GetMarketName`、`OH_GetProductModel`、`OH_GetOSFullName`、`OH_GetHardwareModel`），对 49 个真实 C99 文件（`81,511` tiles）与确定性 `16 MiB` 压力语料（`1,048,576` tiles）严格执行 **1 轮热身 + 5 轮正式采样**，与标量 9 状态 C99 DFA 逐位比对断言 `state_errors == 0 && brace_errors == 0`。
   - 经 `<hilog/log.h>`（Tag = `"XPU_CC_HMOS7"`）连续打印 3 遍单行紧凑 JSON（`<= 3,200 B`）：`RESULT_JSON:{...}`，并同步写入沙盒 `filesDir/huawei_hmos7_kirin.json`。

## 2. 主机模拟编译自检（WSL2 / Linux，无需鸿蒙真机）

`tests_host_selftest/` 提供独立洁净室 mock-NDK 头文件与可执行 NNRt 图解释器自检（不污染 `entry/src/main/cpp/CMakeLists.txt`）：

```bash
bash tests_host_selftest/selftest_wsl2.sh
```

使用 `clang++ -O3 -std=c++17 -Wall -Wextra -Werror` 编译全部 5 个 C++17 单元，实跑 49 个真实 C99 文件与 16 MiB 压力集并校验反伪造拦截、`32 B` 对齐与 `0 state error, 0 brace error`。

## 3. 本地一键构建与真机抓数

### Windows PowerShell

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\convert_and_run_hmos7.ps1
```

### Linux / macOS Bash

```bash
bash ./scripts/convert_and_run_hmos7.sh
```

## 4. 华为开发者联盟云调试（Cloud Debugging）真机跑分步骤

1. 构建产出 `entry/build/default/outputs/default/entry-default-unsigned.hap`。
2. 在 DevEco Studio（`File -> Project Structure -> Signing Configs -> Automatically generate signature`）或通过 `hap-sign-tool.jar` 搭配包含目标云真机 `UDID` 的调试 `.cer` / `.p7b` 签名生成 `entry-default-signed.hap`（**注意**：请将 `.p12`/`.cer`/`.p7b` 存放在仓库外的独立目录，切勿提交入仓）。
3. 打开华为开发者联盟 **云调试（Cloud Debugging）**，选择空闲的 **HarmonyOS NEXT / 6 / 7** 麒麟旗舰机型（如 `Mate 60 Pro`、`Pura 70 Pro`、`Mate 70 Pro`、`Mate X5`），上传并安装 `entry-default-signed.hap`。
4. 应用启动后自动运行基准测试；在 **HiLog / 日志** 面板过滤 Tag `XPU_CC_HMOS7`，复制 `RESULT_JSON:` 后的单行 JSON 保存为 `../results/huawei_hmos7_kirin.json`，拿到结果后立即释放云真机。
