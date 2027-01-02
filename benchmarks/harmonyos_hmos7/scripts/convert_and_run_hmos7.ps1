# SPDX-License-Identifier: Apache-2.0
<#
.SYNOPSIS
  One-click HarmonyOS API 12+ / HMOS 7 Stage-0 Kirin NPU benchmark build, install, and HiLog capture script.
.DESCRIPTION
  1. Auto-detects `converter_lite` (if available) to convert `npu_dfa_16.onnx` -> `npu_dfa_16.ms`.
  2. Runs `ohpm install --all` and `hvigorw assembleHap` (`arm64-v8a`, `-O3 -std=c++17`).
  3. Connects to a local/remote HarmonyOS device via `hdc list targets`, installs `entry-default-signed.hap`,
     clears HiLog (`hdc shell hilog -r`), starts `io.xpucc.hmos7bench` (`EntryAbility`), and captures
     `XPU_CC_HMOS7` `RESULT_JSON:{...}` into `../results/huawei_hmos7_kirin.json` (pure LF).
#>
param(
    [string]$CltRoot = $(if ($env:HARMONYOS_CLT_ROOT) { $env:HARMONYOS_CLT_ROOT } else { "command-line-tools" }),
    [string]$JavaHome = $(if ($env:JAVA_HOME) { $env:JAVA_HOME } else { "" }),
    [string]$SignedHapPath = "",
    [int]$TimeoutSec = 90
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjRoot = Resolve-Path (Join-Path $ScriptDir "..")
$RawfileDir = Join-Path $ProjRoot "entry\src\main\resources\rawfile"
$ResultsDir = Join-Path (Resolve-Path (Join-Path $ProjRoot "..")) "results"
New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null

if (Test-Path $JavaHome) {
    $env:JAVA_HOME = $JavaHome
    $env:PATH = "$JavaHome\bin;$env:PATH"
}
if (Test-Path $CltRoot) {
    $env:DEVECO_SDK_HOME = Join-Path $CltRoot "sdk"
    $env:OHOS_BASE_SDK_HOME = Join-Path $CltRoot "sdk\default\openharmony"
    $env:PATH = "$CltRoot\bin;$CltRoot\ohpm\bin;$CltRoot\hvigor\bin;$CltRoot\tool\node;$CltRoot\sdk\default\openharmony\toolchains;$env:PATH"
}

# 1. Optional build-time MindSpore Lite model conversion (`npu_dfa_16.onnx` -> `npu_dfa_16.ms`)
$OnnxPath = Join-Path $RawfileDir "npu_dfa_16.onnx"
$MsOutBase = Join-Path $RawfileDir "npu_dfa_16"
$Converter = Get-Command converter_lite -ErrorAction SilentlyContinue
if ($Converter) {
    Write-Host "[hmos7] Converting npu_dfa_16.onnx -> npu_dfa_16.ms via $($Converter.Source) ..."
    & $Converter.Source --fmk=ONNX --modelFile="$OnnxPath" --outputFile="$MsOutBase" --fp16=on
} else {
    Write-Host "[hmos7] converter_lite not found in PATH; relying on Path 2 (NNRt OH_NNModel online 256x16x16 graph) + packaged .ms if present."
}

# 2. Install dependencies & assemble release HAP
Push-Location $ProjRoot
try {
    Write-Host "[hmos7] Running ohpm install --all ..."
    & ohpm install --all
    if ($LASTEXITCODE -ne 0) { throw "ohpm install failed ($LASTEXITCODE)" }

    Write-Host "[hmos7] Running hvigorw assembleHap (release, arm64-v8a) ..."
    & hvigorw assembleHap --mode module -p product=default -p buildMode=release --no-daemon
    if ($LASTEXITCODE -ne 0) { throw "hvigorw assembleHap failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}

# 3. Locate signed HAP and run on target HarmonyOS device via hdc
if ([string]::IsNullOrWhiteSpace($SignedHapPath)) {
    $CandidateSigned = Join-Path $ProjRoot "entry\build\default\outputs\default\entry-default-signed.hap"
    if (Test-Path $CandidateSigned) {
        $SignedHapPath = $CandidateSigned
    }
}

$HdcCmd = Get-Command hdc -ErrorAction SilentlyContinue
if (-not $HdcCmd) {
    Write-Warning "[hmos7] hdc not found in PATH; build succeeded, skipping live device run."
    exit 0
}

$Targets = (& hdc list targets) | Where-Object { $_ -and ($_ -notmatch "\[Empty\]") }
if (-not $Targets) {
    Write-Warning "[hmos7] No connected HarmonyOS target reported by 'hdc list targets'. Upload HAP to Cloud Debugging or connect device."
    exit 0
}

if (-not (Test-Path $SignedHapPath)) {
    Write-Warning "[hmos7] Signed HAP not found at '$SignedHapPath'. Sign 'entry-default-unsigned.hap' with hap-sign-tool.jar before installing."
    exit 1
}

Write-Host "[hmos7] Target(s): $($Targets -join ', '). Installing $SignedHapPath ..."
& hdc install -r "$SignedHapPath"
if ($LASTEXITCODE -ne 0) { throw "hdc install failed ($LASTEXITCODE)" }

& hdc shell hilog -r | Out-Null
& hdc shell aa start -a EntryAbility -b io.xpucc.hmos7bench
if ($LASTEXITCODE -ne 0) { throw "hdc aa start failed ($LASTEXITCODE)" }

Write-Host "[hmos7] Polling HiLog tag XPU_CC_HMOS7 for RESULT_JSON: (timeout ${TimeoutSec}s) ..."
$Deadline = (Get-Date).AddSeconds($TimeoutSec)
$CapturedJson = $null
while ((Get-Date) -lt $Deadline) {
    Start-Sleep -Seconds 2
    $Lines = & hdc shell "hilog -x -T XPU_CC_HMOS7" 2>$null
    foreach ($Line in $Lines) {
        $Idx = $Line.IndexOf("RESULT_JSON:{")
        if ($Idx -ge 0) {
            $CapturedJson = $Line.Substring($Idx + "RESULT_JSON:".Length).Trim()
            break
        }
    }
    if ($CapturedJson) { break }
}

if (-not $CapturedJson) {
    throw "[hmos7] Timed out waiting for RESULT_JSON in HiLog tag XPU_CC_HMOS7"
}

$Parsed = $CapturedJson | ConvertFrom-Json
$PrettyLf = ($Parsed | ConvertTo-Json -Depth 12).Replace("`r`n", "`n") + "`n"
$OutJsonPath = Join-Path $ResultsDir "huawei_hmos7_kirin.json"
[System.IO.File]::WriteAllBytes($OutJsonPath, [System.Text.Encoding]::UTF8.GetBytes($PrettyLf))
Write-Host "[hmos7] Saved verified result JSON to $OutJsonPath"
