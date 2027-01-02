# Repository Governance & Contributor Guidelines (`AGENTS.md`)

This document defines the mandatory branch workflow, local preflight verification sequence, cross-repository action protocol, and bilingual release-notes format for contributors and automated agents working on `ShintoKosei/xpu-cc`.

## 1. PR-First Branch Governance (No Direct Push to `main`)

- **Never push commits directly to `main`**. All work must be committed on short-lived topic branches named by scope:
  - `feat/<topic>` — new proofs, device kernels, or benchmark harnesses
  - `fix/<topic>` — proof, kernel, harness, or packaging bugfixes
  - `ci/<topic>` — GitHub Actions workflow updates
  - `docs/<topic>` — README, technical notes, or limitation disclosures
  - `chore/<topic>` — release notes, metadata, or repository maintenance
- Open a Pull Request targeting `main`, wait for `xpu-cc CI & Formal Verification` to complete with zero failures, and merge via **Squash and merge** so every change on `main` corresponds to a single atomic GPG-signed commit.
- Never rewrite published release tags (`v1.2.0`, `v1.2.1`, or subsequent `v*.*.*` tags) or force-push `main`.
- Keep the working tree clean of build caches and signing credentials at all times (`/target/`, `/formal/.lake/`, `/formal/build/`, `/paper/*.aux`, `/paper/*.log`, `/paper/*.out`, `*.p12`, `*.csr`, `*.cer`, `*.p7b`, `*.hap`). All text files must use pure LF (`\n`, `CR == 0`) line endings, and `README.md` must maintain exact 1:1 line-count symmetry with `README.zh-CN.md`.

## 2. Single-Batch Local Preflight Check

Before pushing any branch or opening a Pull Request, execute the complete local preflight suite in a single batch using out-of-tree build directories so the repository working copy remains clean:

```bash
# 1. Lean 4.15.0 formal kernel build (11 modules, 137 theorems, zero warnings; clean .lake before git status)
lake -d formal build --wfail && rm -rf formal/.lake

# 2. Rust crate strict Clippy and release unit tests (out-of-tree CARGO_TARGET_DIR)
CARGO_TARGET_DIR=/tmp/xpu-preflight-target cargo clippy --all-targets --locked -- -D warnings
CARGO_TARGET_DIR=/tmp/xpu-preflight-target cargo test --release --locked
rm -rf /tmp/xpu-preflight-target

# 3. Fail-closed ONNX Opset 18, SHA-256, theorem-count, and host reference kernel verification
python3 paper/verify_paper_claims.py

# 4. When paper/*.tex is modified: 2-pass LuaLaTeX build + 3-page & ASCII CLI flag check + auxiliary cleanup
(cd paper && lualatex -interaction=nonstopmode -halt-on-error xpu_cc_paper_en.tex && lualatex -interaction=nonstopmode -halt-on-error xpu_cc_paper_en.tex)
(cd paper && lualatex -interaction=nonstopmode -halt-on-error xpu_cc_paper_zh.tex && lualatex -interaction=nonstopmode -halt-on-error xpu_cc_paper_zh.tex)
rm -f paper/*.aux paper/*.log paper/*.out paper/*.toc paper/*.fls paper/*.fdb_latexmk
```

Fix all reported diagnostics in one pass before re-running the batch.

## 3. Cross-Repo GitHub Action Zero Ping-Pong Protocol

When coordinating shared changes across `ShintoKosei/xpu-cc`, `ShintoKosei/apple-cross-action`, and downstream consumer repositories (such as `ShintoKosei/autonitor`):

1. Push the upstream action or core fix to a PR branch `fix/<topic>` in the upstream repository (`ShintoKosei/apple-cross-action`).
2. In the downstream repository's PR branch, temporarily reference `ShintoKosei/apple-cross-action/actions/<name>@fix/<topic>` (or the exact upstream PR commit SHA) until both upstream and downstream PR workflows pass CI verification.
3. **Squash and merge** the upstream PR into one atomic commit on `main`. Cut a new versioned tag and advance the `@v3` floating tag only when publishing a formal release.
4. Restore the downstream PR workflow reference back to `@v3` and **Squash and merge** the downstream PR.

## 4. `fastfetch` Four-Section Bilingual Release Notes Standard

Every `## [vX.Y.Z] - YYYY-MM-DD` entry in `CHANGELOG.md` (extracted automatically by `.github/workflows/release.yml`) must contain `### English` followed by `### 简体中文`, using the four-section `fastfetch` structure:

1. **`Highlights:` / `核心亮点：`** — 3 to 5 single-line `* ...` bullets (`<= 15` English words / `<= 30` Chinese characters per bullet, no file paths).
2. **`Changes:` / `变更：`** — behavioral, architectural, or baseline updates (`* ...`).
3. **`Features:` / `新增特性：`** — standalone 1-line `* ...` bullets, or a plain topic bullet followed by 2 to 4 indented `  * ...` sub-bullets for multi-part capabilities and verified hardware measurements (always carrying explicit `[HBM-only]`, `[PCIe E2E]`, or `[UMA]` timing-boundary labels).
4. **`Bugfixes:` / `问题修复：`** — every bullet must begin directly with `* Fixed ...` / `* 修复 ...` (no bold title prefix), state the trigger/symptom and resolution in one sentence, and end with a parenthesized scope tag such as `(Lean 4 / Formal Verification, CI)` or `(Android / Dimensity, ARM64)`.
5. **Checksum Footer** — end `### English` with `SHA256 checksums for release assets are verified in CI and recorded in benchmarks/hardware_env_provenance.json.` and `### 简体中文` with `发布资产的 SHA256 校验和已在 CI 中完成验证，并记录于 benchmarks/hardware_env_provenance.json。`.
6. **Formal Technical Register** — write in objective engineering prose; avoid informal slang, internal codenames, or hyperbolic expressions, and report unavailable hardware or quota boundaries verbatim as `SKIPPED_OR_UNAVAILABLE` without substituting CPU fallback scores.
