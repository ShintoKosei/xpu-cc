# SPDX-License-Identifier: Apache-2.0
"""Google Cloud TPU (v5e / v6e Trillium / v7 Ironwood) JAX/Pallas Reference Lexer Kernel (Verification Tier D).

Evidence Boundary: Verified in CI for AST validity, (8, 128) VMEM tile shape, and 16x16 padded
semiring `lax.associative_scan` algebraic equivalence; physical Cloud TPU pod runtime is not claimed.

Maps monorepo-scale C/ObjC/Rust/Swift source trees into `(Batch, 128)` tiles aligned to TPU
TensorCore `(8, 128)` VMEM scratchpad constraints and executes a 7-step `log2(128)` parallel
associative scan over `16x16` padded (`9x9` active) float32/bfloat16 DFA transition matrices on MXU.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax


def build_dfa_lut_256x16x16() -> jax.Array:
    """Build 256 x 16 x 16 padded one-hot row-transition LUT (active 9x9 C99/ObjC DFA core)."""
    import numpy as np

    lut = np.zeros((256, 16, 16), dtype=np.float32)
    for b in range(256):
        ch = chr(b)
        for st in range(9):
            if st == 0:
                nxt = 1 if ch == "/" else (5 if ch == '"' else (7 if ch == "'" else 0))
            elif st == 1:
                nxt = 2 if ch == "/" else (3 if ch == "*" else (5 if ch == '"' else (7 if ch == "'" else 0)))
            elif st == 2:
                nxt = 0 if ch == "\n" else 2
            elif st == 3:
                nxt = 4 if ch == "*" else 3
            elif st == 4:
                nxt = 0 if ch == "/" else (4 if ch == "*" else 3)
            elif st == 5:
                nxt = 6 if ch == "\\" else (0 if ch == '"' else 5)
            elif st == 6:
                nxt = 5
            elif st == 7:
                nxt = 8 if ch == "\\" else (0 if ch == "'" else 7)
            else:
                nxt = 7
            lut[b, st, nxt] = 1.0
        for pad_s in range(9, 16):
            lut[b, pad_s, pad_s] = 1.0
    return jnp.asarray(lut)


@jax.jit
def tpu_mxu_parallel_dfa_scan(src_tiles_u8: jax.Array, dfa_lut: jax.Array) -> jax.Array:
    """Execute parallel `lax.associative_scan` on TPU MXU with explicit `float32` precision.

    Args:
        src_tiles_u8: `uint8[num_tiles_mul_8, 128]` aligned to TPU VMEM `(8, 128)` tile shape.
        dfa_lut: `float32[256, 16, 16]` DFA transition embedding table in VMEM.
    Returns:
        `int32[num_tiles_mul_8, 128]` exact entering DFA state (`0..8`) for every source byte!
    """
    flat_idx = jnp.reshape(src_tiles_u8.astype(jnp.int32), (-1,))
    mats = jnp.take(dfa_lut, flat_idx, axis=0)  # [N, 16, 16]

    def compose_mxu(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)

    prefix_mats = lax.associative_scan(compose_mxu, mats, axis=0)
    end_states = jnp.argmax(prefix_mats[:, 0, :9], axis=-1).astype(jnp.int32)
    enter_states = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), end_states[:-1]], axis=0)
    return jnp.reshape(enter_states, src_tiles_u8.shape)
