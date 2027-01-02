/-
  SPDX-License-Identifier: Apache-2.0
  Formal/BarrierSoundness.lean — Lockstep SIMT Active-Mask Operational Semantics & Barrier Deadlock-Freedom
  Proves that every kernel trace accepted by `Formal.UniformityLattice` satisfies the WGSL §15.2 / SPIR-V / Metal
  barrier convergence invariant: at every reachable barrier instruction, all `W` lanes in the workgroup/subgroup
  share an identical active execution mask (`∀ l1 l2, mask l1 = mask l2`), making partial-mask SIMT deadlock impossible.
-/
import Formal.UniformityLattice

namespace Formal.BarrierSoundness

open Formal.UniformityLattice

structure SimtState (W n : Nat) where
  pc           : Nat
  mask         : Fin W → Bool
  maskStack    : List (Fin W → Bool)
  regs         : Fin W → Fin n → Int
  workgroupIdC : Int
  pushConsts   : Nat → Int
  mem          : Nat → Int

def UniformMask {W : Nat} (m : Fin W → Bool) : Prop :=
  ∀ l1 l2 : Fin W, m l1 = m l2

def AllLanesEqual {W n : Nat} (regs : Fin W → Fin n → Int) (x : Fin n) : Prop :=
  ∀ l1 l2 : Fin W, regs l1 x = regs l2 x

def EnvUniform {W n : Nat} (regs : Fin W → Fin n → Int) (env : AEnv n) : Prop :=
  ∀ x : Fin n, env x ≠ .divergent → AllLanesEqual regs x

def evalExprC {W n : Nat} (s : SimtState W n) (lane : Fin W) : Expr n → Int
  | .lit v         => v
  | .pushConst k   => s.pushConsts k
  | .workgroupId   => s.workgroupIdC
  | .var x         => s.regs lane x
  | .laneId        => Int.ofNat lane.val
  | .atomicLoad a  => s.mem (Int.toNat (evalExprC s lane a)) + Int.ofNat lane.val
  | .binop l r     => evalExprC s lane l + evalExprC s lane r

theorem evalExprC_all_lanes_equal {W n : Nat} {s : SimtState W n} {env : AEnv n}
    (hunif : EnvUniform s.regs env) :
    ∀ (e : Expr n), evalExprU env e ≠ .divergent →
      ∀ l1 l2 : Fin W, evalExprC s l1 e = evalExprC s l2 e
  | .lit _,        _,   _,  _  => rfl
  | .pushConst _,  _,   _,  _  => rfl
  | .workgroupId,  _,   _,  _  => rfl
  | .var x,        hne, l1, l2 => hunif x hne l1 l2
  | .laneId,       hne, _,  _  => absurd rfl hne
  | .atomicLoad _, hne, _,  _  => absurd rfl hne
  | .binop l r,    hne, l1, l2 => by
      simp only [evalExprU] at hne
      have ⟨hl, hr⟩ := (UVal.join_ne_divergent_iff _ _).mp hne
      simp only [evalExprC]
      rw [evalExprC_all_lanes_equal hunif l hl l1 l2,
          evalExprC_all_lanes_equal hunif r hr l1 l2]

inductive Instr (n : Nat) where
  | assign      (dst : Fin n) (src : Expr n)
  | pushBranch  (cond : Expr n) (target : Nat)
  | flipElse    (elsePc : Nat)
  | popReconv   (reconvPc : Nat)
  | barrier

def step {W n : Nat} (instr : Instr n) (s : SimtState W n) : SimtState W n :=
  match instr with
  | .assign dst src =>
      { s with
        pc := s.pc + 1
        regs := fun l x =>
          if s.mask l && decide (x = dst) then evalExprC s l src else s.regs l x }
  | .pushBranch cond target =>
      { s with
        pc := target
        maskStack := s.mask :: s.maskStack
        mask := fun l => s.mask l && decide (evalExprC s l cond ≠ 0) }
  | .flipElse elsePc =>
      match s.maskStack with
      | []      => { s with pc := elsePc }
      | m :: _  => { s with pc := elsePc, mask := fun l => m l && !s.mask l }
  | .popReconv reconvPc =>
      match s.maskStack with
      | []      => { s with pc := reconvPc }
      | m :: ms => { s with pc := reconvPc, mask := m, maskStack := ms }
  | .barrier =>
      { s with pc := s.pc + 1 }

def absStep {n : Nat}
    (instr : Instr n)
    (pc_u : UVal)
    (pcStack : List UVal)
    (env : AEnv n) : Option (UVal × List UVal × AEnv n) :=
  match instr with
  | .assign dst src =>
      some (pc_u, pcStack, envAccum env dst (UVal.join pc_u (evalExprU env src)))
  | .pushBranch cond _ =>
      let pc' := UVal.join pc_u (evalExprU env cond)
      some (pc', pc_u :: pcStack, env)
  | .flipElse _ =>
      match pcStack with
      | []      => some (pc_u, [], env)
      | p :: ps => some (UVal.join p pc_u, p :: ps, env)
  | .popReconv _ =>
      match pcStack with
      | []      => some (pc_u, [], env)
      | p :: ps => some (p, ps, env)
  | .barrier =>
      if pc_u = .divergent then none
      else some (pc_u, pcStack, env)

def StackConforms {W : Nat} : List UVal → List (Fin W → Bool) → Prop
  | [],      []      => True
  | p :: ps, m :: ms => (p ≠ .divergent → UniformMask m) ∧ StackConforms ps ms
  | _,       _       => False

def SimtInv {W n : Nat} (pc_u : UVal) (pcStack : List UVal) (env : AEnv n) (s : SimtState W n) : Prop :=
  EnvUniform s.regs env ∧
  (pc_u ≠ .divergent → UniformMask s.mask) ∧
  StackConforms pcStack s.maskStack

theorem entry_state_satisfies_inv {W n : Nat} (s0 : SimtState W n)
    (hmask0 : ∀ l : Fin W, s0.mask l = true)
    (hstack0 : s0.maskStack = [])
    (hregs0 : ∀ (x : Fin n) (l1 l2 : Fin W), s0.regs l1 x = s0.regs l2 x) :
    SimtInv .const_ [] (envBot n) s0 := by
  refine ⟨?_, ?_, ?_⟩
  · intro x _ l1 l2
    exact hregs0 x l1 l2
  · intro _ l1 l2
    rw [hmask0 l1, hmask0 l2]
  · simp [hstack0, StackConforms]

theorem step_preserves_simt_inv {W n : Nat}
    (instr : Instr n)
    (pc_u pc_u' : UVal)
    (ps ps' : List UVal)
    (env env' : AEnv n)
    (s : SimtState W n)
    (hinv : SimtInv pc_u ps env s)
    (habs : absStep instr pc_u ps env = some (pc_u', ps', env')) :
    SimtInv pc_u' ps' env' (step instr s) := by
  obtain ⟨hunif, hmask, hstack⟩ := hinv
  cases instr with
  | assign dst src =>
      simp only [absStep, Option.some.injEq, Prod.mk.injEq] at habs
      obtain ⟨rfl, rfl, rfl⟩ := habs
      refine ⟨?_, hmask, hstack⟩
      intro x hne l1 l2
      by_cases hx : x = dst
      · subst hx
        simp only [envAccum, ↓reduceIte] at hne
        have ⟨hold_u, hrest_u⟩ := (UVal.join_ne_divergent_iff _ _).mp hne
        have ⟨hpc, hsrc⟩ := (UVal.join_ne_divergent_iff _ _).mp hrest_u
        have hm := hmask hpc l1 l2
        have hv := evalExprC_all_lanes_equal hunif src hsrc l1 l2
        have hold := hunif x hold_u l1 l2
        simp only [step]
        by_cases hm1 : s.mask l1 = true
        · have hm2 : s.mask l2 = true := hm ▸ hm1
          simp [hm1, hm2, hv]
        · have hm1f : s.mask l1 = false := by cases h : s.mask l1 <;> simp_all
          have hm2f : s.mask l2 = false := hm ▸ hm1f
          simp [hm1f, hm2f, hold]
      · simp only [envAccum, hx, ↓reduceIte] at hne
        have hold := hunif x hne l1 l2
        simp [step, hx, hold]
  | pushBranch cond target =>
      simp only [absStep, Option.some.injEq, Prod.mk.injEq] at habs
      obtain ⟨rfl, rfl, rfl⟩ := habs
      refine ⟨hunif, ?_, ⟨hmask, hstack⟩⟩
      intro hne l1 l2
      have ⟨hpc, hc⟩ := (UVal.join_ne_divergent_iff _ _).mp hne
      have hm := hmask hpc l1 l2
      have hv := evalExprC_all_lanes_equal hunif cond hc l1 l2
      simp only [step]
      rw [← hm, hv]
  | flipElse elsePc =>
      cases ps with
      | nil =>
          cases hms : s.maskStack with
          | nil =>
              simp only [absStep, Option.some.injEq, Prod.mk.injEq] at habs
              obtain ⟨rfl, rfl, rfl⟩ := habs
              simp only [step, hms]
              exact ⟨hunif, hmask, by simp [hms, StackConforms]⟩
          | cons _ _ =>
              rw [hms] at hstack
              exact False.elim hstack
      | cons p ps_tail =>
          cases hms : s.maskStack with
          | nil =>
              rw [hms] at hstack
              exact False.elim hstack
          | cons m ms_tail =>
              rw [hms] at hstack
              simp only [absStep, Option.some.injEq, Prod.mk.injEq] at habs
              obtain ⟨rfl, rfl, rfl⟩ := habs
              simp only [step, hms]
              refine ⟨hunif, ?_, hstack⟩
              intro hne l1 l2
              have ⟨hp, hpc⟩ := (UVal.join_ne_divergent_iff _ _).mp hne
              dsimp
              rw [← hstack.1 hp l1 l2, ← hmask hpc l1 l2]
  | popReconv reconvPc =>
      cases ps with
      | nil =>
          cases hms : s.maskStack with
          | nil =>
              simp only [absStep, Option.some.injEq, Prod.mk.injEq] at habs
              obtain ⟨rfl, rfl, rfl⟩ := habs
              simp only [step, hms]
              exact ⟨hunif, hmask, by simp [hms, StackConforms]⟩
          | cons _ _ =>
              rw [hms] at hstack
              exact False.elim hstack
      | cons p ps_tail =>
          cases hms : s.maskStack with
          | nil =>
              rw [hms] at hstack
              exact False.elim hstack
          | cons m ms_tail =>
              rw [hms] at hstack
              simp only [absStep, Option.some.injEq, Prod.mk.injEq] at habs
              obtain ⟨rfl, rfl, rfl⟩ := habs
              simp only [step, hms]
              exact ⟨hunif, hstack.1, hstack.2⟩
  | barrier =>
      simp only [absStep] at habs
      by_cases hd : pc_u = .divergent
      · simp [hd] at habs
      · simp [hd, Option.some.injEq, Prod.mk.injEq] at habs
        obtain ⟨rfl, rfl, rfl⟩ := habs
        exact ⟨hunif, hmask, hstack⟩

/-- Multi-step lockstep execution trace relation. -/
inductive ExecTrace {W n : Nat} :
    UVal → List UVal → AEnv n → SimtState W n →
    UVal → List UVal → AEnv n → SimtState W n → Prop where
  | refl (pc_u : UVal) (ps : List UVal) (env : AEnv n) (s : SimtState W n) :
      ExecTrace pc_u ps env s pc_u ps env s
  | step {pc0 pc1 pc2 : UVal} {ps0 ps1 ps2 : List UVal}
      {e0 e1 e2 : AEnv n} {s0 s1 : SimtState W n}
      (instr : Instr n)
      (hprev : ExecTrace pc0 ps0 e0 s0 pc1 ps1 e1 s1)
      (habs  : absStep instr pc1 ps1 e1 = some (pc2, ps2, e2)) :
      ExecTrace pc0 ps0 e0 s0 pc2 ps2 e2 (step instr s1)

theorem trace_preserves_simt_inv {W n : Nat}
    {pc0 pc1 : UVal} {ps0 ps1 : List UVal} {e0 e1 : AEnv n} {s0 s1 : SimtState W n}
    (htr : ExecTrace pc0 ps0 e0 s0 pc1 ps1 e1 s1)
    (h0  : SimtInv pc0 ps0 e0 s0) :
    SimtInv pc1 ps1 e1 s1 := by
  induction htr with
  | refl => exact h0
  | step instr _ habs ih =>
      exact step_preserves_simt_inv instr _ _ _ _ _ _ _ (ih h0) habs

/-- **Main Barrier Convergence Soundness Theorem (`barrier_convergence_sound`)**:
    At every reachable `barrier` instruction accepted by the static uniformity verifier,
    `UniformMask s1.mask` holds—either all `W` lanes in the workgroup arrive active, or all `W` lanes are skipped! -/
theorem barrier_convergence_sound {W n : Nat}
    {pc0 pc1 pc2 : UVal} {ps0 ps1 ps2 : List UVal}
    {e0 e1 e2 : AEnv n} {s0 s1 : SimtState W n}
    (htr  : ExecTrace pc0 ps0 e0 s0 pc1 ps1 e1 s1)
    (h0   : SimtInv pc0 ps0 e0 s0)
    (hacc : absStep (.barrier : Instr n) pc1 ps1 e1 = some (pc2, ps2, e2)) :
    UniformMask s1.mask := by
  have hinv := trace_preserves_simt_inv htr h0
  simp only [absStep] at hacc
  by_cases hd : pc1 = .divergent
  · simp [hd] at hacc
  · exact hinv.2.1 hd

/-- **SIMT Barrier Deadlock-Freedom Corollary (`deadlock_free_barrier`)**:
    No reachable statically accepted barrier can ever observe one lane active (`mask l1 = true`)
    while another lane in the same workgroup/subgroup is masked off (`mask l2 = false`). -/
theorem deadlock_free_barrier {W n : Nat}
    {pc0 pc1 pc2 : UVal} {ps0 ps1 ps2 : List UVal}
    {e0 e1 e2 : AEnv n} {s0 s1 : SimtState W n}
    (htr  : ExecTrace pc0 ps0 e0 s0 pc1 ps1 e1 s1)
    (h0   : SimtInv pc0 ps0 e0 s0)
    (hacc : absStep (.barrier : Instr n) pc1 ps1 e1 = some (pc2, ps2, e2))
    (l1 l2 : Fin W) :
    ¬ (s1.mask l1 = true ∧ s1.mask l2 = false) := by
  have hunif := barrier_convergence_sound htr h0 hacc l1 l2
  intro ⟨h1, h2⟩
  rw [h1, h2] at hunif
  exact Bool.noConfusion hunif

end Formal.BarrierSoundness
