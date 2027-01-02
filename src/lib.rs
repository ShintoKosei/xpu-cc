// SPDX-License-Identifier: Apache-2.0
//! `xpu-cc` (`v1.2.0`) — Lean-4-Verified Monoid & Semiring Matrix Homomorphisms for Heterogeneous Stage-0 Lexical Masking.

pub mod mobile_hetero;
pub mod verified_isa;
pub mod xpu_cc;

pub mod gpu_runtime {
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct DfaMaskOutput {
        pub masked: Vec<u8>,
        pub chunk_brace_deltas: Vec<i32>,
        pub net_brace_delta: i32,
        pub end_dfa_state: u32,
        pub backend_used: &'static str,
    }

    #[inline(always)]
    pub const fn step_dfa_cpu(st: u32, b: u8) -> u32 {
        match st {
            0 => match b {
                b'/' => 1,
                b'"' => 5,
                b'\'' => 7,
                _ => 0,
            },
            1 => match b {
                b'/' => 2,
                b'*' => 3,
                b'"' => 5,
                b'\'' => 7,
                _ => 0,
            },
            2 => {
                if b == b'\n' {
                    0
                } else {
                    2
                }
            }
            3 => {
                if b == b'*' {
                    4
                } else {
                    3
                }
            }
            4 => match b {
                b'/' => 0,
                b'*' => 4,
                _ => 3,
            },
            5 => match b {
                b'\\' => 6,
                b'"' => 0,
                _ => 5,
            },
            6 => 5,
            7 => match b {
                b'\\' => 8,
                b'\'' => 0,
                _ => 7,
            },
            _ => 7,
        }
    }

    pub fn cpu_dfa_lex_mask(src: &[u8]) -> DfaMaskOutput {
        if src.is_empty() {
            return DfaMaskOutput {
                masked: Vec::new(),
                chunk_brace_deltas: Vec::new(),
                net_brace_delta: 0,
                end_dfa_state: 0,
                backend_used: "cpu-simd",
            };
        }
        let mut masked = src.to_vec();
        let num_chunks = src.len().div_ceil(64);
        let mut chunk_brace_deltas = vec![0i32; num_chunks];
        let mut st = 0u32;
        for (pos, &ch) in src.iter().enumerate() {
            let nxt = step_dfa_cpu(st, ch);
            let mut out_b = ch;
            if st == 2 || st == 3 || st == 4 {
                out_b = if ch == b'\n' { b'\n' } else { b' ' };
            } else if st == 1 && (nxt == 2 || nxt == 3) {
                out_b = b' ';
            } else if (st == 0 || st == 1) && ch == b'/' {
                if matches!(src.get(pos + 1), Some(b'/' | b'*')) {
                    out_b = b' ';
                }
            } else if st == 5 || st == 6 {
                out_b = if nxt == 0 && st == 5 { b'"' } else { b' ' };
            } else if st == 7 || st == 8 {
                out_b = if nxt == 0 && st == 7 { b'\'' } else { b' ' };
            } else if st == 0 || (st == 1 && nxt == 0) {
                if ch == b'{' {
                    chunk_brace_deltas[pos / 64] += 1;
                } else if ch == b'}' {
                    chunk_brace_deltas[pos / 64] -= 1;
                }
            }
            if out_b != ch {
                masked[pos] = out_b;
            }
            st = nxt;
        }
        let net_brace_delta: i32 = chunk_brace_deltas.iter().sum();
        DfaMaskOutput {
            masked,
            chunk_brace_deltas,
            net_brace_delta,
            end_dfa_state: st,
            backend_used: "cpu-simd",
        }
    }
}

pub use gpu_runtime::{cpu_dfa_lex_mask, step_dfa_cpu, DfaMaskOutput};
