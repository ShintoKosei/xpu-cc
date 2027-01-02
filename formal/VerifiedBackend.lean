/-
  SPDX-License-Identifier: Apache-2.0
  VerifiedBackend.lean — Backward-Compatible Entrypoint & Core Theorem Aliases
  Re-exports the multi-module `Formal/*` Lean 4.15.0 proof library (`Formal.Basic`, `Formal.SemiringHom`,
  `Formal.IsaRoundtrip`, `Formal.UniformityLattice`, `Formal.BarrierSoundness`, `Formal.Dominators`,
  `Formal.CfgEquivalence`, `Formal.MobileNpuPrecision`) while preserving stable theorem names for external citations.
-/
import Formal

namespace VerifiedBackend

theorem plain_monoid_idempotent :
    Formal.Basic.composePackedMonoid Formal.Basic.M_plain Formal.Basic.M_plain = Formal.Basic.M_plain :=
  Formal.Basic.plain_monoid_idempotent

theorem npu_tpu_tensor_matmul_homomorphism :
    ∀ (c1 c2 : Formal.Basic.ByteClass) (i k : Formal.Basic.DfaState),
      Formal.SemiringHom.matMul9Nat
        (Formal.SemiringHom.dfaToMat9Nat (Formal.Basic.stepClass c1))
        (Formal.SemiringHom.dfaToMat9Nat (Formal.Basic.stepClass c2)) i k =
      Formal.SemiringHom.dfaToMat9Nat
        (Formal.Basic.compDfa (Formal.Basic.stepClass c1) (Formal.Basic.stepClass c2)) i k :=
  Formal.SemiringHom.npu_tpu_tensor_matmul_homomorphism

theorem rv64_pcrel_hi20_lo12_exact (off : BitVec 32) :
    Formal.IsaRoundtrip.rv64Hi20Upper off + (Formal.IsaRoundtrip.rv64Lo12Imm off).signExtend 32 = off :=
  Formal.IsaRoundtrip.rv64_pcrel_hi20_lo12_exact off

theorem la64_b26_roundtrip (opcode6 : BitVec 6) (offs26 : BitVec 26) :
    Formal.IsaRoundtrip.decodeLa64B26Offs (Formal.IsaRoundtrip.encodeLa64B26 opcode6 offs26) = offs26 :=
  (Formal.IsaRoundtrip.la64_b26_roundtrip opcode6 offs26).1

theorem x86_rex_modrm_roundtrip (w : Bool) (reg4 rm4 : BitVec 4) :
    Formal.IsaRoundtrip.decodeX86Reg4 (Formal.IsaRoundtrip.encodeX86RexModRmRR w reg4 rm4) = reg4 ∧
    Formal.IsaRoundtrip.decodeX86Rm4 (Formal.IsaRoundtrip.encodeX86RexModRmRR w reg4 rm4) = rm4 :=
  Formal.IsaRoundtrip.x86_rex_modrm_roundtrip w reg4 rm4

theorem dyld_chained_bind64_disjoint (ordinal : BitVec 24) (addend : BitVec 8) (next : BitVec 12) :
    let word := Formal.IsaRoundtrip.encodeDyldChainedBind64 ordinal addend next
    (word >>> 63) = 1#64 ∧
    ((word >>> 51) &&& 0xFFF#64).truncate 12 = next ∧
    ((word >>> 24) &&& 0xFF#64).truncate 8 = addend ∧
    (word &&& 0xFFFFFF#64).truncate 24 = ordinal :=
  Formal.IsaRoundtrip.dyld_chained_bind64_disjoint ordinal addend next

/-- Full 256-byte (`Fin 256 × Fin 256 × Fin 9 = 589,824` triples) NPU/TPU matrix homomorphism. -/
theorem npu_tpu_full_byte_homomorphism :
    ∀ (b1 b2 : Fin 256) (i k : Formal.Basic.DfaState),
      Formal.SemiringHom.matMul9Nat
        (Formal.SemiringHom.dfaToMat9Nat (Formal.Basic.stepRawFin256 b1))
        (Formal.SemiringHom.dfaToMat9Nat (Formal.Basic.stepRawFin256 b2)) i k =
      Formal.SemiringHom.dfaToMat9Nat
        (Formal.Basic.compDfa (Formal.Basic.stepRawFin256 b1) (Formal.Basic.stepRawFin256 b2)) i k :=
  Formal.SemiringHom.npu_tpu_full_byte_homomorphism

/-- Full 256-byte (`Fin 256 × Fin 256 × Fin 9 = 589,824` triples) SIMT GPU 64-bit packed nibble homomorphism. -/
theorem gpu_packed_full_byte_homomorphism :
    ∀ (b1 b2 : Fin 256) (s : Formal.Basic.DfaState),
      (Formal.Basic.getNibble
        (Formal.Basic.composePackedMonoid (Formal.Basic.byteToPacked b1) (Formal.Basic.byteToPacked b2))
        (BitVec.ofNat 64 s.val)).toNat =
      (Formal.Basic.compDfa (Formal.Basic.stepRawFin256 b1) (Formal.Basic.stepRawFin256 b2) s).val :=
  Formal.Basic.gpu_packed_full_byte_homomorphism

end VerifiedBackend
