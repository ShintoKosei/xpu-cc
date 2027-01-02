/-
  SPDX-License-Identifier: Apache-2.0
  Formal/Dominators.lean — Finite CFG Dominance Order, Strict-Dominator Tree Acyclicity & Reducibility Tier Selection
  Formalizes the dominance and natural-loop reducibility invariants used by `gpu_kernel_lower.rs`
  (`Cooper-Harvey-Kennedy` `idom` + virtual-exit `ipdom` + Two-Tier `NativeStructuredFastPath` vs
  `StateMachineCallStackFallback` lowering selector).
-/

namespace Formal.Dominators

/-- Finite directed Control-Flow Graph over `Fin V` nodes with explicit entry block and RPO index map. -/
structure Cfg (V : Nat) where
  entry : Fin V
  succ  : Fin V → Fin V → Bool
  rpo   : Fin V → Nat

/-- Inductive directed path from `u` to `v` in `g`. -/
inductive CfgPath {V : Nat} (g : Cfg V) : Fin V → Fin V → Type where
  | nil  (u : Fin V) : CfgPath g u u
  | cons {u w v : Fin V} (h : g.succ u w = true) (rest : CfgPath g w v) : CfgPath g u v

/-- Node list traversed by `p`. -/
def CfgPath.nodes {V : Nat} {g : Cfg V} {u v : Fin V} : CfgPath g u v → List (Fin V)
  | .nil u       => [u]
  | .cons _ rest => u :: rest.nodes

/-- Path concatenation. -/
def CfgPath.append {V : Nat} {g : Cfg V} {u v w : Fin V} :
    CfgPath g u v → CfgPath g v w → CfgPath g u w
  | .nil _,       q => q
  | .cons h rest, q => .cons h (rest.append q)

theorem path_end_mem {V : Nat} {g : Cfg V} {u v : Fin V} (p : CfgPath g u v) :
    v ∈ p.nodes := by
  induction p with
  | nil _ => simp [CfgPath.nodes]
  | cons _ _ ih => simp [CfgPath.nodes, ih]

theorem path_start_mem {V : Nat} {g : Cfg V} {u v : Fin V} (p : CfgPath g u v) :
    u ∈ p.nodes := by
  cases p <;> simp [CfgPath.nodes]

theorem mem_append_nodes {V : Nat} {g : Cfg V} {u v w x : Fin V}
    (p : CfgPath g u v) (q : CfgPath g v w) (hx : x ∈ (p.append q).nodes) :
    x ∈ p.nodes ∨ x ∈ q.nodes := by
  induction p with
  | nil _ =>
      exact Or.inr hx
  | cons h rest ih =>
      simp only [CfgPath.append, CfgPath.nodes, List.mem_cons] at hx
      cases hx with
      | inl hhead =>
          exact Or.inl (by simp [CfgPath.nodes, hhead])
      | inr htail =>
          cases ih q htail with
          | inl hp => exact Or.inl (by simp [CfgPath.nodes, hp])
          | inr hq => exact Or.inr hq

/-- Path prefix decomposition: if `d ∈ p.nodes` for `p : CfgPath g u v`, then `p` splits into
    a prefix `CfgPath g u d` and a suffix `CfgPath g d v` where `d` does NOT appear before `d` if first-hit,
    and crucially a valid `CfgPath g u d` exists! -/
def CfgPath.prefixTo {V : Nat} {g : Cfg V} {u v : Fin V}
    (p : CfgPath g u v) (d : Fin V) (hmem : d ∈ p.nodes) : CfgPath g u d :=
  match p with
  | .nil u =>
      have heq : d = u := by
        simp [CfgPath.nodes] at hmem
        exact hmem
      heq ▸ .nil d
  | @CfgPath.cons _ _ u w _ hedge rest =>
      if hdu : d = u then
        hdu ▸ .nil d
      else
        have hrest : d ∈ rest.nodes := by
          simp [CfgPath.nodes, hdu] at hmem
          exact hmem
        .cons hedge (rest.prefixTo d hrest)

/-- Propositional Dominance: `d` dominates `n` (`Dom g d n`) iff every path from `g.entry` to `n` contains `d`. -/
def Dom {V : Nat} (g : Cfg V) (d n : Fin V) : Prop :=
  ∀ p : CfgPath g g.entry n, d ∈ p.nodes

/-- Strict Dominance: `d` strictly dominates `n` iff `Dom g d n` and `d ≠ n`. -/
def SDom {V : Nat} (g : Cfg V) (d n : Fin V) : Prop :=
  Dom g d n ∧ d ≠ n

/-- Reachability from `g.entry`. -/
def Reachable {V : Nat} (g : Cfg V) (n : Fin V) : Prop :=
  Nonempty (CfgPath g g.entry n)

theorem dom_entry {V : Nat} (g : Cfg V) (n : Fin V) : Dom g g.entry n :=
  fun p => path_start_mem p

theorem dom_refl {V : Nat} (g : Cfg V) (n : Fin V) : Dom g n n :=
  fun p => path_end_mem p

/-- **Dominance Transitivity Theorem (`dom_trans`)**:
    If `a` dominates `b` and `b` dominates `c`, then `a` dominates `c`. -/
theorem dom_trans {V : Nat} {g : Cfg V} {a b c : Fin V}
    (hab : Dom g a b) (hbc : Dom g b c) : Dom g a c := by
  intro p
  have hb_in_p : b ∈ p.nodes := hbc p
  let pref : CfgPath g g.entry b := p.prefixTo b hb_in_p
  have ha_in_pref : a ∈ pref.nodes := hab pref
  -- Show `pref.nodes ⊆ p.nodes` by structural induction on `p`
  suffices hsub : ∀ {u v : Fin V} (q : CfgPath g u v) (hm : b ∈ q.nodes) (x : Fin V),
      x ∈ (q.prefixTo b hm).nodes → x ∈ q.nodes from
    hsub p hb_in_p a ha_in_pref
  intro u v q
  induction q with
  | nil u =>
      intro hm x hx
      have hbu : b = u := by simp [CfgPath.nodes] at hm; exact hm
      subst hbu
      simpa [CfgPath.prefixTo, CfgPath.nodes] using hx
  | @cons u w v hedge rest ih =>
      intro hm x hx
      unfold CfgPath.prefixTo at hx
      split at hx
      · next hbu =>
          subst hbu
          simp [CfgPath.nodes] at hx
          subst hx
          simp [CfgPath.nodes]
      · next hbu =>
          simp only [CfgPath.nodes, List.mem_cons] at hx
          cases hx with
          | inl hxu => simp [CfgPath.nodes, hxu]
          | inr htail =>
              have hrest : b ∈ rest.nodes := by simp [CfgPath.nodes, hbu] at hm; exact hm
              simp [CfgPath.nodes, ih hrest x htail]

theorem sdom_irrefl {V : Nat} (g : Cfg V) (n : Fin V) : ¬ SDom g n n :=
  fun ⟨_, hne⟩ => hne rfl

/-- RPO-respecting Dominator Tree Parent Map (`idom`): every non-entry node's immediate dominator has
    a strictly smaller reverse-postorder index (`rpo (idom n) < rpo n`). -/
structure ValidIdomTree {V : Nat} (g : Cfg V) (idom : Fin V → Fin V) : Prop where
  entry_fixed : idom g.entry = g.entry
  idom_dom    : ∀ n, n ≠ g.entry → SDom g (idom n) n
  rpo_strict  : ∀ n, n ≠ g.entry → g.rpo (idom n) < g.rpo n

/-- Iterated `idom` ancestor climb `climbIdom idom k n`. -/
def climbIdom {V : Nat} (idom : Fin V → Fin V) : Nat → Fin V → Fin V
  | 0,     n => n
  | k + 1, n => climbIdom idom k (idom n)

/-- **Dominator Tree Acyclicity Theorem (`idom_tree_no_non_entry_cycle`)**:
    Under a valid RPO-ordered `idom` tree, no non-entry node `n ≠ g.entry` can ever form a cycle
    `climbIdom idom (k + 1) n = n` if it only traverses non-entry ancestors! -/
theorem rpo_decreases_along_non_entry_chain {V : Nat} {g : Cfg V} {idom : Fin V → Fin V}
    (htree : ValidIdomTree g idom) :
    ∀ (k : Nat) (n : Fin V),
      (∀ j ≤ k, climbIdom idom j n ≠ g.entry) →
      g.rpo (climbIdom idom (k + 1) n) < g.rpo n
  | 0, n, hne => by
      simp only [climbIdom]
      exact htree.rpo_strict n (hne 0 (Nat.le_refl 0))
  | k + 1, n, hne => by
      have hn0 : n ≠ g.entry := hne 0 (Nat.zero_le _)
      have hstep1 : g.rpo (idom n) < g.rpo n := htree.rpo_strict n hn0
      have hsub : ∀ j ≤ k, climbIdom idom j (idom n) ≠ g.entry := by
        intro j hj
        have hshift : climbIdom idom j (idom n) = climbIdom idom (j + 1) n := rfl
        rw [hshift]
        exact hne (j + 1) (by omega)
      have hrec := rpo_decreases_along_non_entry_chain htree k (idom n) hsub
      have heq : climbIdom idom (k + 1) (idom n) = climbIdom idom (k + 2) n := rfl
      rw [← heq]
      omega

theorem idom_tree_acyclic {V : Nat} {g : Cfg V} {idom : Fin V → Fin V}
    (htree : ValidIdomTree g idom) (k : Nat) (n : Fin V)
    (hne : ∀ j ≤ k, climbIdom idom j n ≠ g.entry) :
    climbIdom idom (k + 1) n ≠ n := by
  intro hcyc
  have hlt := rpo_decreases_along_non_entry_chain htree k n hne
  rw [hcyc] at hlt
  omega

/-- Natural Back-Edge & Reducible Graph Classification (`Two-Tier GPU Lowering Gate`). -/
def IsBackEdge {V : Nat} (g : Cfg V) (domBool : Fin V → Fin V → Bool) (u v : Fin V) : Bool :=
  g.succ u v && domBool v u

/-- Graph `g` has a strict topological order on all non-back-edges (equivalent to CFG reducibility:
    removing natural back-edges `v dom u` leaves an acyclic forward DAG!). -/
def ForwardDagOrder {V : Nat} (g : Cfg V) (domBool : Fin V → Fin V → Bool) (topo : Fin V → Nat) : Prop :=
  ∀ u v : Fin V, g.succ u v = true → IsBackEdge g domBool u v = false → topo u < topo v

inductive LoweringTier where
  | nativeStructuredFastPath
  | stateMachineCallStackFallback
  deriving DecidableEq, Repr

def selectLoweringTier
    (isReducible : Bool)
    (hasRecursion : Bool)
    (hasIndirectCall : Bool) : LoweringTier :=
  if isReducible && !hasRecursion && !hasIndirectCall then
    .nativeStructuredFastPath
  else
    .stateMachineCallStackFallback

/-- **Tier Selector Soundness**:
    `selectLoweringTier` chooses `nativeStructuredFastPath` iff the CFG is reducible, non-recursive,
    and free of indirect function-pointer calls; any violation routes cleanly to `stateMachineCallStackFallback`. -/
theorem selectLoweringTier_fast_iff (r rec ind : Bool) :
    selectLoweringTier r rec ind = .nativeStructuredFastPath ↔
      (r = true ∧ rec = false ∧ ind = false) := by
  cases r <;> cases rec <;> cases ind <;> simp [selectLoweringTier]

theorem irreducible_or_recursive_uses_fallback (r rec ind : Bool)
    (h : r = false ∨ rec = true ∨ ind = true) :
    selectLoweringTier r rec ind = .stateMachineCallStackFallback := by
  cases r <;> cases rec <;> cases ind <;> simp_all [selectLoweringTier]

end Formal.Dominators
