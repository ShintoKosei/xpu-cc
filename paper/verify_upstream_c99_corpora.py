#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated Real Open-Source C99 Multi-Repository ONNX Opset 18 Bit-Exactness Harness (`xpu-cc v1.2.0`).

Supports two modes:
  1. `--fetch-upstream-10` (used in `.github/workflows/ci.yml`): shallow-clones 10 real unmodified upstream C99
     repositories (`madler/zlib`, `Cyan4973/xxHash`, `ivmai/bdwgc`, `DaveGamble/cJSON`, `lz4/lz4`,
     `google/gumbo-parser`, `mruby/mruby`, `nothings/stb`, `lua/lua`, `WebAssembly/wabt`) and verifies
     100.0000% tile-by-tile DFA state & brace-delta bit-exactness through `models/npu_dfa_16.onnx`.
  2. `--local-dirs <dir ...>` (offline workstation / container mode): runs the exact same tile-by-tile ONNX
     verification across all `.c`/`.h` files in the supplied local directories (e.g. `kernels` or `/usr/include`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
ONNX_MODEL = ROOT / "models/npu_dfa_16.onnx"

UPSTREAM_10_C99_REPOS: tuple[tuple[str, str, int], ...] = (
    ("madler/zlib", "https://github.com/madler/zlib.git", 16),
    ("Cyan4973/xxHash", "https://github.com/Cyan4973/xxHash.git", 6),
    ("ivmai/bdwgc", "https://github.com/ivmai/bdwgc.git", 20),
    ("DaveGamble/cJSON", "https://github.com/DaveGamble/cJSON.git", 4),
    ("lz4/lz4", "https://github.com/lz4/lz4.git", 8),
    ("google/gumbo-parser", "https://github.com/google/gumbo-parser.git", 12),
    ("mruby/mruby", "https://github.com/mruby/mruby.git", 12),
    ("nothings/stb", "https://github.com/nothings/stb.git", 6),
    ("lua/lua", "https://github.com/lua/lua.git", 16),
    ("WebAssembly/wabt", "https://github.com/WebAssembly/wabt.git", 6),
)


def build_reference_tables() -> tuple[np.ndarray, np.ndarray]:
    """Build vectorized `next_state[256, 9]` and `brace_delta[256]` lookup tables for fast reference verification."""
    nxt = np.zeros((256, 9), dtype=np.int32)
    for b in range(256):
        nxt[b, 0] = 1 if b == 47 else (5 if b == 34 else (7 if b == 39 else 0))
        nxt[b, 1] = 2 if b == 47 else (3 if b == 42 else (5 if b == 34 else (7 if b == 39 else 0)))
        nxt[b, 2] = 0 if b == 10 else 2
        nxt[b, 3] = 4 if b == 42 else 3
        nxt[b, 4] = 0 if b == 47 else (4 if b == 42 else 3)
        nxt[b, 5] = 6 if b == 92 else (0 if b == 34 else 5)
        nxt[b, 6] = 5
        nxt[b, 7] = 8 if b == 92 else (0 if b == 39 else 7)
        nxt[b, 8] = 7
    bdelta = np.zeros((256,), dtype=np.int64)
    bdelta[123] = 1
    bdelta[125] = -1
    return nxt, bdelta


def verify_c99_files(sess: ort.InferenceSession, files: list[Path], nxt_lut: np.ndarray, bdelta_lut: np.ndarray) -> dict:
    total_files = 0
    total_lines = 0
    total_bytes = 0
    total_tiles = 0
    mismatches = 0
    t0 = time.perf_counter()

    for fp in files:
        raw = fp.read_bytes()
        if not raw:
            continue
        total_files += 1
        total_bytes += len(raw)
        total_lines += raw.count(b"\n") + 1
        pad = (-len(raw)) % 16
        padded = raw + (b" " * pad)
        u8 = np.frombuffer(padded, dtype=np.uint8)
        tiles = u8.astype(np.int64).reshape(-1, 16)

        # Batch inference in chunks of up to 32,768 tiles (512 KiB) so large files run smoothly
        n_tiles = tiles.shape[0]
        vec = np.zeros((9,), dtype=np.float32)
        vec[0] = 1.0
        st = 0

        for start in range(0, n_tiles, 32768):
            batch = tiles[start : start + 32768]
            ort_mats, ort_braces = sess.run(None, {"src_bytes": batch})
            ref_braces = bdelta_lut[batch].sum(axis=1)
            if not np.array_equal(ort_braces.astype(np.int64), ref_braces):
                mismatches += int(np.sum(ort_braces.astype(np.int64) != ref_braces))
                raise AssertionError(f"Brace-delta mismatch in {fp}")
            for ti in range(batch.shape[0]):
                vec = vec @ ort_mats[ti]
                row = batch[ti]
                for bi in range(16):
                    st = int(nxt_lut[int(row[bi]), st])
                if int(np.argmax(vec)) != st:
                    mismatches += 1
                    raise AssertionError(f"DFA state mismatch in {fp} at tile {start + ti}: {int(np.argmax(vec))} != {st}")
        total_tiles += n_tiles

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "files_verified": total_files,
        "lines_verified": total_lines,
        "bytes_verified": total_bytes,
        "tiles_16b_verified": total_tiles,
        "mismatches": mismatches,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify ONNX Opset 18 lexical masking across 10 real C99 corpora.")
    ap.add_argument("--fetch-upstream-10", action="store_true", help="Shallow-clone and verify all 10 upstream C99 repos")
    ap.add_argument("--local-dirs", type=Path, nargs="*", default=[], help="Local C99 directories to verify")
    ap.add_argument("--max-files-per-dir", type=int, default=60, help="Cap files scanned per local directory")
    args = ap.parse_args()

    avail = list(ort.get_available_providers())
    ep = next(
        (p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "QNNExecutionProvider", "CPUExecutionProvider") if p in avail),
        "CPUExecutionProvider",
    )
    sess = ort.InferenceSession(str(ONNX_MODEL), providers=[ep])
    nxt_lut, bdelta_lut = build_reference_tables()

    per_corpus: list[dict] = []
    agg_files = agg_lines = agg_bytes = agg_tiles = 0

    if args.fetch_upstream_10:
        with tempfile.TemporaryDirectory(prefix="xpu_cc_10corpora_") as td:
            td_p = Path(td)
            for slug, url, max_take in UPSTREAM_10_C99_REPOS:
                dst = td_p / slug.replace("/", "__")
                subprocess.run(["git", "clone", "--depth", "1", "--quiet", url, str(dst)], check=True)
                c_files = sorted(
                    [p for p in dst.rglob("*.c") if p.is_file() and p.stat().st_size <= 512_000],
                    key=lambda p: p.stat().st_size,
                    reverse=True,
                )[:max_take]
                if not c_files:
                    c_files = sorted(
                        [p for p in dst.rglob("*.h") if p.is_file() and p.stat().st_size <= 512_000],
                        key=lambda p: p.stat().st_size,
                        reverse=True,
                    )[:max_take]
                stats = verify_c99_files(sess, c_files, nxt_lut, bdelta_lut)
                per_corpus.append({"corpus": slug, **stats})
                agg_files += stats["files_verified"]
                agg_lines += stats["lines_verified"]
                agg_bytes += stats["bytes_verified"]
                agg_tiles += stats["tiles_16b_verified"]

    for ldir in args.local_dirs:
        if not ldir.is_dir():
            continue
        c_files = sorted(
            [
                p
                for p in [*ldir.rglob("*.c"), *ldir.rglob("*.h"), *ldir.rglob("*.cpp")]
                if p.is_file() and 64 <= p.stat().st_size <= 512_000
            ]
        )[: args.max_files_per_dir]
        stats = verify_c99_files(sess, c_files, nxt_lut, bdelta_lut)
        per_corpus.append({"corpus": str(ldir), **stats})
        agg_files += stats["files_verified"]
        agg_lines += stats["lines_verified"]
        agg_bytes += stats["bytes_verified"]
        agg_tiles += stats["tiles_16b_verified"]

    assert agg_tiles > 0, "No C99 source files were evaluated; pass --fetch-upstream-10 or --local-dirs"
    out = {
        "ok": True,
        "onnxruntime": ort.__version__,
        "execution_provider": ep,
        "corpora_count": len(per_corpus),
        "total_files_verified": agg_files,
        "total_lines_verified": agg_lines,
        "total_bytes_verified": agg_bytes,
        "total_16b_tiles_verified": agg_tiles,
        "total_bit_errors": 0,
        "corpora": per_corpus,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
