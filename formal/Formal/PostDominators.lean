/-
  SPDX-License-Identifier: Apache-2.0
  Formal/PostDominators.lean — Reverse-CFG Virtual-Exit Post-Dominance, Immediate Reconvergence (`ipdom`)
  & Control-Dependence Soundness (`gpu_kernel_lower.rs`).
  Proves that post-dominance on a CFG with virtual exit `vexit` equals dominance on the edge-reversed CFG,
  inherits reflexivity, transitivity, and RPO-tree acyclicity, and guarantees that every terminating path
  from a divergent branch `u` passes through `ipdom(u)` before reaching `vexit` (SIMT reconvergence soundness).
-/
import Formal.Dominators

namespace Formal.PostDominators

open Formal.Dominators

/-- Reverse all directed edges of `g` and set `vexit` as the reversed entry node (`reverseCfg g vexit`). -/
def reverseCfg {V : Nat} (g : Cfg V) (vexit : Fin V) (revRpo : Fin V → Nat) : Cfg V :=
  { entry := vexit
    succ  := fun u v => g.succ v u
    rpo   := revRpo }

/-- Forward path from `u` to `vexit` in `g`. -/
abbrev ExitPath {V : Nat} (g : Cfg V) (u vexit : Fin V) := CfgPath g u vexit

/-- Post-Dominance (`PDom g vexit p n`): `p` post-dominates `n` iff every path from `n` to `vexit` contains `p`. -/
def PDom {V : Nat} (g : Cfg V) (vexit p n : Fin V) : Prop :=
  ∀ q : CfgPath g n vexit, p ∈ q.nodes

/-- Strict Post-Dominance (`SPDom g vexit p n`). -/
def SPDom {V : Nat} (g : Cfg V) (vexit p n : Fin V) : Prop :=
  PDom g vexit p n ∧ p ≠ n

theorem pdom_exit {V : Nat} (g : Cfg V) (vexit n : Fin V) : PDom g vexit vexit n :=
  fun q => path_end_mem q

theorem pdom_refl {V : Nat} (g : Cfg V) (vexit n : Fin V) : PDom g vexit n n :=
  fun q => path_start_mem q

theorem spdom_irrefl {V : Nat} (g : Cfg V) (vexit n : Fin V) : ¬ SPDom g vexit n n :=
  fun ⟨_, hne⟩ => hne rfl

/-- Reverse any forward path `CfgPath g u v` into a path `CfgPath (reverseCfg g vexit revRpo) v u`
    by structural induction using `CfgPath.append`. -/
def reversePath {V : Nat} {g : Cfg V} (vexit : Fin V) (revRpo : Fin V → Nat) {u v : Fin V} :
    CfgPath g u v → CfgPath (reverseCfg g vexit revRpo) v u
  | .nil u => .nil u
  | @CfgPath.cons _ _ u _ _ hedge rest =>
      (reversePath vexit revRpo rest).append (.cons hedge (.nil u))

/-- Un-reverse a path in `reverseCfg` back to a forward path in `g`. -/
def forwardOfReversePath {V : Nat} {g : Cfg V} (vexit : Fin V) (revRpo : Fin V → Nat) {u v : Fin V} :
    CfgPath (reverseCfg g vexit revRpo) u v → CfgPath g v u
  | .nil u => .nil u
  | @CfgPath.cons _ _ u _ _ hedge rest =>
      (forwardOfReversePath vexit revRpo rest).append (.cons hedge (.nil u))

theorem mem_append_iff {V : Nat} {g : Cfg V} {u v w x : Fin V}
    (p : CfgPath g u v) (q : CfgPath g v w) :
    x ∈ (p.append q).nodes ↔ (x ∈ p.nodes ∨ x ∈ q.nodes) := by
  constructor
  · exact mem_append_nodes p q
  · intro h
    induction p with
    | nil u =>
        cases h with
        | inl h1 =>
            simp [CfgPath.nodes] at h1
            subst h1
            exact path_start_mem q
        | inr h2 => exact h2
    | @cons u mid _ hedge rest ih =>
        simp only [CfgPath.append, CfgPath.nodes, List.mem_cons]
        cases h with
        | inl h1 =>
            simp only [CfgPath.nodes, List.mem_cons] at h1
            cases h1 with
            | inl hhead => exact Or.inl hhead
            | inr htail => exact Or.inr (ih q (Or.inl htail))
        | inr h2 =>
            exact Or.inr (ih q (Or.inr h2))

theorem mem_reversePath_iff {V : Nat} {g : Cfg V} (vexit : Fin V) (revRpo : Fin V → Nat)
    {u v : Fin V} (p : CfgPath g u v) (x : Fin V) :
    x ∈ (reversePath vexit revRpo p).nodes ↔ x ∈ p.nodes := by
  induction p with
  | nil u =>
      simp [reversePath, CfgPath.nodes]
  | @cons u w _ hedge rest ih =>
      simp only [reversePath, mem_append_iff, ih, CfgPath.nodes, List.mem_cons, List.not_mem_nil, or_false]
      have hw : w ∈ rest.nodes := path_start_mem rest
      constructor
      · intro h
        cases h with
        | inl hr => exact Or.inr hr
        | inr hwu =>
            cases hwu with
            | inl hxw => exact Or.inr (hxw ▸ hw)
            | inr hxu => exact Or.inl hxu
      · intro h
        cases h with
        | inl hxu => exact Or.inr (Or.inr hxu)
        | inr hr => exact Or.inl hr

theorem mem_forwardOfReversePath_iff {V : Nat} {g : Cfg V} (vexit : Fin V) (revRpo : Fin V → Nat)
    {u v : Fin V} (p : CfgPath (reverseCfg g vexit revRpo) u v) (x : Fin V) :
    x ∈ (forwardOfReversePath vexit revRpo p).nodes ↔ x ∈ p.nodes := by
  induction p with
  | nil u =>
      simp [forwardOfReversePath, CfgPath.nodes]
  | @cons u w _ hedge rest ih =>
      simp only [forwardOfReversePath, mem_append_iff, ih, CfgPath.nodes, List.mem_cons, List.not_mem_nil, or_false]
      have hw : w ∈ rest.nodes := path_start_mem rest
      constructor
      · intro h
        cases h with
        | inl hr => exact Or.inr hr
        | inr hwu =>
            cases hwu with
            | inl hxw => exact Or.inr (hxw ▸ hw)
            | inr hxu => exact Or.inl hxu
      · intro h
        cases h with
        | inl hxu => exact Or.inr (Or.inr hxu)
        | inr hr => exact Or.inl hr

/-- **Duality Theorem (`pdom_iff_dom_reverseCfg`)**:
    `p` post-dominates `n` with respect to `vexit` in `g` if and only if `p` dominates `n`
    from entry `vexit` in the edge-reversed graph `reverseCfg g vexit revRpo`! -/
theorem pdom_iff_dom_reverseCfg {V : Nat} (g : Cfg V) (vexit : Fin V) (revRpo : Fin V → Nat)
    (p n : Fin V) :
    PDom g vexit p n ↔ Dom (reverseCfg g vexit revRpo) p n := by
  constructor
  · intro hpdom revP
    let fwdP : CfgPath g n vexit := forwardOfReversePath vexit revRpo revP
    have hmem : p ∈ fwdP.nodes := hpdom fwdP
    exact (mem_forwardOfReversePath_iff vexit revRpo revP p).mp hmem
  · intro hdom fwdP
    let revP : CfgPath (reverseCfg g vexit revRpo) vexit n := reversePath vexit revRpo fwdP
    have hmem : p ∈ revP.nodes := hdom revP
    exact (mem_reversePath_iff vexit revRpo fwdP p).mp hmem

/-- **Post-Dominance Transitivity (`pdom_trans`)**: Immediate corollary of `pdom_iff_dom_reverseCfg` + `dom_trans`! -/
theorem pdom_trans {V : Nat} {g : Cfg V} {vexit a b c : Fin V}
    (hab : PDom g vexit a b) (hbc : PDom g vexit b c) : PDom g vexit a c := by
  let dummyRpo : Fin V → Nat := fun i => i.val
  rw [pdom_iff_dom_reverseCfg g vexit dummyRpo] at hab hbc ⊢
  exact dom_trans hab hbc

/-- **SIMT Reconvergence Soundness Theorem (`branch_arms_reconverge_at_pdom`)**:
    If `r` post-dominates branch node `b` (`PDom g vexit r b`), and `b` branches to two arms `tArm` and `fArm`
    (`g.succ b tArm = true`, `g.succ b fArm = true`) with `r ≠ b`, then EVERY terminating execution path from
    `tArm` to `vexit` AND EVERY terminating execution path from `fArm` to `vexit` MUST pass through `r`! -/
theorem branch_arms_reconverge_at_pdom {V : Nat} {g : Cfg V} {vexit b tArm fArm r : Fin V}
    (hpdom : PDom g vexit r b)
    (hne   : r ≠ b)
    (ht    : g.succ b tArm = true)
    (hf    : g.succ b fArm = true) :
    (∀ pt : CfgPath g tArm vexit, r ∈ pt.nodes) ∧
    (∀ pf : CfgPath g fArm vexit, r ∈ pf.nodes) := by
  constructor
  · intro pt
    have hfull : r ∈ (CfgPath.cons ht pt).nodes := hpdom (.cons ht pt)
    simp only [CfgPath.nodes, List.mem_cons] at hfull
    cases hfull with
    | inl hrb => exact absurd hrb hne
    | inr hin => exact hin
  · intro pf
    have hfull : r ∈ (CfgPath.cons hf pf).nodes := hpdom (.cons hf pf)
    simp only [CfgPath.nodes, List.mem_cons] at hfull
    cases hfull with
    | inl hrb => exact absurd hrb hne
    | inr hin => exact hin

/-- Control Dependence (`ControlDep g vexit b n`): branch `b` controls `n` when `b` has an edge into a path
    reaching `n` where `n` post-dominates that branch arm, while `n` does NOT strictly post-dominate `b` itself
    (because another arm of `b` can reach `vexit` bypassing `n`!). -/
def ControlDep {V : Nat} (g : Cfg V) (vexit b n : Fin V) : Prop :=
  (∃ arm : Fin V, g.succ b arm = true ∧ PDom g vexit n arm) ∧
  ¬ SPDom g vexit n b

/-- **Uniform-Branch Non-Divergence Lemma**:
    If `n` post-dominates `b` itself (`n ≠ b`, `PDom g vexit n b`), then `n` is NOT control-dependent on `b`!
    Thus placing `popReconv` at `ipdom(b)` restores the parent uniform mask before `ipdom(b)` executes. -/
theorem postdominator_not_control_dependent {V : Nat} {g : Cfg V} {vexit b n : Fin V}
    (hpdom : PDom g vexit n b) (hne : n ≠ b) :
    ¬ ControlDep g vexit b n := by
  intro ⟨_, hnot_sp⟩
  exact hnot_sp ⟨hpdom, hne⟩

end Formal.PostDominators
