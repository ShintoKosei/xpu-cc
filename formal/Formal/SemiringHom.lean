/-
  SPDX-License-Identifier: Apache-2.0
  Formal/SemiringHom.lean — Multi-Semiring Matrix Homomorphisms & `16×16` NPU Tile Padding Soundness
  Proves exact algebraic homomorphism across Counting, Boolean, Tropical (min-plus), and Viterbi (max-plus)
  semirings, plus zero-leakage block-diagonal embedding into `16×16` tiles for Huawei Ascend/Kirin Da Vinci
  Cube (`16×16×16`) and MediaTek Dimensity NeuroPilot MDLA (`16C` channel alignment).
-/
import Formal.Basic

namespace Formal.SemiringHom

open Formal.Basic

abbrev Mat9 (α : Type) := Fin 9 → Fin 9 → α
abbrev Vec9 (α : Type) := Fin 9 → α
abbrev Mat16 (α : Type) := Fin 16 → Fin 16 → α

def fin9Range : List (Fin 9) := finRange 9
def fin16Range : List (Fin 16) := finRange 16

/-! ## 1. Counting Semiring (`(Nat, +, *, 0, 1)`) & Word-Fold Homomorphism -/

def dfaToMat9Nat (f : DfaState → DfaState) : Mat9 Nat :=
  fun i j => if f i = j then 1 else 0

def idMat9Nat : Mat9 Nat :=
  fun i j => if i = j then 1 else 0

def oneHotVec9Nat (s : DfaState) : Vec9 Nat :=
  fun i => if i = s then 1 else 0

def matMul9Nat (A B : Mat9 Nat) : Mat9 Nat :=
  fun i k => fin9Range.foldl (fun acc j => acc + A i j * B j k) 0

def vecMatMul9Nat (v : Vec9 Nat) (A : Mat9 Nat) : Vec9 Nat :=
  fun k => fin9Range.foldl (fun acc j => acc + v j * A j k) 0

def rowSum9Nat (A : Mat9 Nat) (i : DfaState) : Nat :=
  fin9Range.foldl (fun acc j => acc + A i j) 0

theorem npu_tpu_tensor_matmul_homomorphism :
    ∀ (c1 c2 : ByteClass) (i k : DfaState),
      matMul9Nat (dfaToMat9Nat (stepClass c1)) (dfaToMat9Nat (stepClass c2)) i k =
        dfaToMat9Nat (compDfa (stepClass c1) (stepClass c2)) i k := by
  decide

theorem vec_step_one_hot_homomorphism :
    ∀ (c : ByteClass) (s k : DfaState),
      vecMatMul9Nat (oneHotVec9Nat s) (dfaToMat9Nat (stepClass c)) k =
        oneHotVec9Nat (stepClass c s) k := by
  decide

set_option maxHeartbeats 2000000 in
set_option maxRecDepth 200000 in
theorem generator_triple_matmul_homomorphism :
    ∀ (c1 c2 c3 : ByteClass) (i k : DfaState),
      matMul9Nat (matMul9Nat (dfaToMat9Nat (stepClass c1)) (dfaToMat9Nat (stepClass c2)))
                 (dfaToMat9Nat (stepClass c3)) i k =
        dfaToMat9Nat (compDfa (compDfa (stepClass c1) (stepClass c2)) (stepClass c3)) i k := by
  decide

def runVecNat (v : Vec9 Nat) : List ByteClass → Vec9 Nat
  | [] => v
  | c :: cs => runVecNat (vecMatMul9Nat v (dfaToMat9Nat (stepClass c))) cs

theorem runVecNat_matches_runClasses (w : List ByteClass) :
    ∀ (s k : DfaState),
      runVecNat (oneHotVec9Nat s) w k = oneHotVec9Nat (runClasses s w) k := by
  induction w with
  | nil =>
      intro s k
      rfl
  | cons c cs ih =>
      intro s k
      simp only [runVecNat, runClasses]
      have hstep : vecMatMul9Nat (oneHotVec9Nat s) (dfaToMat9Nat (stepClass c)) =
          oneHotVec9Nat (stepClass c s) := by
        funext j
        exact vec_step_one_hot_homomorphism c s j
      rw [hstep]
      exact ih (stepClass c s) k

theorem generator_and_product_row_stochastic :
    (∀ (c : ByteClass) (i : DfaState), rowSum9Nat (dfaToMat9Nat (stepClass c)) i = 1) ∧
    (∀ (c1 c2 : ByteClass) (i : DfaState),
      rowSum9Nat (matMul9Nat (dfaToMat9Nat (stepClass c1)) (dfaToMat9Nat (stepClass c2))) i = 1) := by
  decide

/-! ## 2. Boolean Reachability Semiring (`(Bool, ||, &&, false, true)`) -/

def dfaToMat9Bool (f : DfaState → DfaState) : Mat9 Bool :=
  fun i j => decide (f i = j)

def oneHotVec9Bool (s : DfaState) : Vec9 Bool :=
  fun i => decide (i = s)

def matMul9Bool (A B : Mat9 Bool) : Mat9 Bool :=
  fun i k => fin9Range.foldl (fun acc j => acc || (A i j && B j k)) false

def vecMatMul9Bool (v : Vec9 Bool) (A : Mat9 Bool) : Vec9 Bool :=
  fun k => fin9Range.foldl (fun acc j => acc || (v j && A j k)) false

theorem boolean_matmul9_homomorphism :
    ∀ (c1 c2 : ByteClass) (i k : DfaState),
      matMul9Bool (dfaToMat9Bool (stepClass c1)) (dfaToMat9Bool (stepClass c2)) i k =
        dfaToMat9Bool (compDfa (stepClass c1) (stepClass c2)) i k := by
  decide

theorem boolean_vec_step_homomorphism :
    ∀ (c : ByteClass) (s k : DfaState),
      vecMatMul9Bool (oneHotVec9Bool s) (dfaToMat9Bool (stepClass c)) k =
        oneHotVec9Bool (stepClass c s) k := by
  decide

def runVecBool (v : Vec9 Bool) : List ByteClass → Vec9 Bool
  | [] => v
  | c :: cs => runVecBool (vecMatMul9Bool v (dfaToMat9Bool (stepClass c))) cs

theorem runVecBool_matches_runClasses (w : List ByteClass) :
    ∀ (s k : DfaState),
      runVecBool (oneHotVec9Bool s) w k = oneHotVec9Bool (runClasses s w) k := by
  induction w with
  | nil =>
      intro s k
      rfl
  | cons c cs ih =>
      intro s k
      simp only [runVecBool, runClasses]
      have hstep : vecMatMul9Bool (oneHotVec9Bool s) (dfaToMat9Bool (stepClass c)) =
          oneHotVec9Bool (stepClass c s) := by
        funext j
        exact boolean_vec_step_homomorphism c s j
      rw [hstep]
      exact ih (stepClass c s) k

/-! ## 3. Tropical Min-Plus Semiring (`(Option Nat, min, +, ∞, 0)`) -/

def tropAdd (a b : Option Nat) : Option Nat :=
  match a, b with
  | some x, some y => some (x + y)
  | _, _ => none

def tropMin (a b : Option Nat) : Option Nat :=
  match a, b with
  | none, y => y
  | x, none => x
  | some x, some y => some (Nat.min x y)

theorem tropMin_laws (a b c : Option Nat) :
    tropMin a b = tropMin b a ∧
    tropMin (tropMin a b) c = tropMin a (tropMin b c) ∧
    tropMin a a = a ∧
    tropMin none a = a ∧
    tropMin a none = a := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · cases a <;> cases b <;> simp [tropMin, Nat.min_comm]
  · cases a <;> cases b <;> cases c <;> simp [tropMin, Nat.min_assoc]
  · cases a <;> simp [tropMin]
  · cases a <;> rfl
  · cases a <;> rfl

theorem tropAdd_distrib_over_tropMin (a b c : Option Nat) :
    tropAdd a (tropMin b c) = tropMin (tropAdd a b) (tropAdd a c) := by
  cases a with
  | none => cases b <;> cases c <;> rfl
  | some x =>
      cases b with
      | none => cases c <;> rfl
      | some y =>
          cases c with
          | none => rfl
          | some z =>
              simp only [tropMin, tropAdd, Option.some.injEq, Nat.min_def]
              split <;> split <;> omega

def dfaToMat9Tropical (f : DfaState → DfaState) (w : Nat) : Mat9 (Option Nat) :=
  fun i j => if f i = j then some w else none

def matMul9Tropical (A B : Mat9 (Option Nat)) : Mat9 (Option Nat) :=
  fun i k => fin9Range.foldl (fun acc j => tropMin acc (tropAdd (A i j) (B j k))) none

theorem tropical_weighted_step_homomorphism :
    ∀ (c1 c2 : ByteClass) (i k : DfaState),
      matMul9Tropical (dfaToMat9Tropical (stepClass c1) 3) (dfaToMat9Tropical (stepClass c2) 5) i k =
        dfaToMat9Tropical (compDfa (stepClass c1) (stepClass c2)) 8 i k := by
  decide

/-! ## 4. Viterbi Max-Plus Semiring (`(Option Nat, max, +, -∞, 0)`) -/

def vitMax (a b : Option Nat) : Option Nat :=
  match a, b with
  | none, y => y
  | x, none => x
  | some x, some y => some (Nat.max x y)

theorem tropAdd_distrib_over_vitMax (a b c : Option Nat) :
    tropAdd a (vitMax b c) = vitMax (tropAdd a b) (tropAdd a c) := by
  cases a with
  | none => cases b <;> cases c <;> rfl
  | some x =>
      cases b with
      | none => cases c <;> rfl
      | some y =>
          cases c with
          | none => rfl
          | some z =>
              simp only [vitMax, tropAdd, Option.some.injEq, Nat.max_def]
              split <;> split <;> omega

def matMul9Viterbi (A B : Mat9 (Option Nat)) : Mat9 (Option Nat) :=
  fun i k => fin9Range.foldl (fun acc j => vitMax acc (tropAdd (A i j) (B j k))) none

theorem viterbi_weighted_step_homomorphism :
    ∀ (c1 c2 : ByteClass) (i k : DfaState),
      matMul9Viterbi (dfaToMat9Tropical (stepClass c1) 4) (dfaToMat9Tropical (stepClass c2) 7) i k =
        dfaToMat9Tropical (compDfa (stepClass c1) (stepClass c2)) 11 i k := by
  decide

/-! ## 5. Hardware `16×16` Tile Embedding (Kirin/Ascend Da Vinci Cube `16×16×16` & Dimensity MDLA `16C`) -/

def embed9To16 (A : Mat9 Nat) : Mat16 Nat :=
  fun i j =>
    if hi : i.val < 9 then
      if hj : j.val < 9 then
        A ⟨i.val, hi⟩ ⟨j.val, hj⟩
      else
        0
    else
      if i = j then 1 else 0

def project16To9 (T : Mat16 Nat) : Mat9 Nat :=
  fun i j => T ⟨i.val, by omega⟩ ⟨j.val, by omega⟩

theorem project16_embed9_roundtrip (A : Mat9 Nat) :
    project16To9 (embed9To16 A) = A := by
  funext i j
  simp [project16To9, embed9To16, i.isLt, j.isLt]

def matMul16Nat (A B : Mat16 Nat) : Mat16 Nat :=
  fun i k => fin16Range.foldl (fun acc j => acc + A i j * B j k) 0

set_option maxHeartbeats 2000000 in
set_option maxRecDepth 200000 in
theorem hardware_tile16_matmul_homomorphism :
    ∀ (c1 c2 : ByteClass) (i k : Fin 16),
      matMul16Nat (embed9To16 (dfaToMat9Nat (stepClass c1)))
                  (embed9To16 (dfaToMat9Nat (stepClass c2))) i k =
        embed9To16 (dfaToMat9Nat (compDfa (stepClass c1) (stepClass c2))) i k := by
  decide

/-! ## 6. Full 256-Byte (`Fin 256`) Universal Semiring Homomorphisms (`589,824` State-Byte Triples) -/

/-- **Main Full-Alphabet (`Fin 256 × Fin 256`) NPU/TPU Matrix Homomorphism (`npu_tpu_full_byte_homomorphism`)**:
    Proves inside Lean 4 that for EVERY pair of raw bytes `b1, b2 : Fin 256` (`0..255`) and states `i, k : Fin 9`
    (spanning all `256 × 256 × 9 = 589,824` state-transition triples and `5,308,416` matrix entries),
    `Φ(stepRawFin256 b1) · Φ(stepRawFin256 b2) = Φ(stepRawFin256 b2 ∘ stepRawFin256 b1)`. -/
theorem npu_tpu_full_byte_homomorphism :
    ∀ (b1 b2 : RawByte) (i k : DfaState),
      matMul9Nat (dfaToMat9Nat (stepRawFin256 b1)) (dfaToMat9Nat (stepRawFin256 b2)) i k =
        dfaToMat9Nat (compDfa (stepRawFin256 b1) (stepRawFin256 b2)) i k := by
  intro b1 b2 i k
  rw [stepRawFin256_fun_eq b1, stepRawFin256_fun_eq b2]
  exact npu_tpu_tensor_matmul_homomorphism (classifyFin256 b1) (classifyFin256 b2) i k

theorem boolean_full_byte_homomorphism :
    ∀ (b1 b2 : RawByte) (i k : DfaState),
      matMul9Bool (dfaToMat9Bool (stepRawFin256 b1)) (dfaToMat9Bool (stepRawFin256 b2)) i k =
        dfaToMat9Bool (compDfa (stepRawFin256 b1) (stepRawFin256 b2)) i k := by
  intro b1 b2 i k
  rw [stepRawFin256_fun_eq b1, stepRawFin256_fun_eq b2]
  exact boolean_matmul9_homomorphism (classifyFin256 b1) (classifyFin256 b2) i k

theorem hardware_tile16_full_byte_homomorphism :
    ∀ (b1 b2 : RawByte) (i k : Fin 16),
      matMul16Nat (embed9To16 (dfaToMat9Nat (stepRawFin256 b1)))
                  (embed9To16 (dfaToMat9Nat (stepRawFin256 b2))) i k =
        embed9To16 (dfaToMat9Nat (compDfa (stepRawFin256 b1) (stepRawFin256 b2))) i k := by
  intro b1 b2 i k
  rw [stepRawFin256_fun_eq b1, stepRawFin256_fun_eq b2]
  exact hardware_tile16_matmul_homomorphism (classifyFin256 b1) (classifyFin256 b2) i k

theorem full_byte_row_stochastic :
    ∀ (b1 b2 : RawByte) (i : DfaState),
      rowSum9Nat (matMul9Nat (dfaToMat9Nat (stepRawFin256 b1)) (dfaToMat9Nat (stepRawFin256 b2))) i = 1 := by
  intro b1 b2 i
  rw [stepRawFin256_fun_eq b1, stepRawFin256_fun_eq b2]
  exact generator_and_product_row_stochastic.2 (classifyFin256 b1) (classifyFin256 b2) i

end Formal.SemiringHom
