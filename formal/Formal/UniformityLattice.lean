/-
  SPDX-License-Identifier: Apache-2.0
  Formal/UniformityLattice.lean — 3-Element SIMT Thread Uniformity Lattice & Monotone Kleene Fixpoint
  Formalizes the static uniform-barrier dataflow verifier in `gpu_kernel_lower.rs`:
    `const_ ⊑ uniform ⊑ divergent`, implicit control-flow tainting (`env[x] ⊔ pc_u ⊔ expr_u`),
    transfer monotonicity, and finite-height (`<= 2 * n`) Kleene stabilization.
-/

namespace Formal.UniformityLattice

inductive UVal where
  | const_
  | uniform
  | divergent
  deriving DecidableEq, Repr

namespace UVal

def le : UVal → UVal → Prop
  | .const_,    _          => True
  | .uniform,   .const_    => False
  | .uniform,   _          => True
  | .divergent, .divergent => True
  | .divergent, _          => False

instance : LE UVal := ⟨le⟩

def leBool : UVal → UVal → Bool
  | .const_,    _          => true
  | .uniform,   .const_    => false
  | .uniform,   _          => true
  | .divergent, .divergent => true
  | .divergent, _          => false

theorem leBool_iff (a b : UVal) : leBool a b = true ↔ a ≤ b := by
  cases a <;> cases b <;> simp [leBool, LE.le, le]

instance (a b : UVal) : Decidable (a ≤ b) :=
  decidable_of_iff (leBool a b = true) (leBool_iff a b)

def join : UVal → UVal → UVal
  | .divergent, _          => .divergent
  | _,          .divergent => .divergent
  | .uniform,   _          => .uniform
  | _,          .uniform   => .uniform
  | .const_,    .const_    => .const_

def meet : UVal → UVal → UVal
  | .const_,    _          => .const_
  | _,          .const_    => .const_
  | .uniform,   _          => .uniform
  | _,          .uniform   => .uniform
  | .divergent, .divergent => .divergent

def rank : UVal → Nat
  | .const_    => 0
  | .uniform   => 1
  | .divergent => 2

theorem le_refl (a : UVal) : a ≤ a := by
  cases a <;> trivial

theorem le_trans {a b c : UVal} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  cases a <;> cases b <;> cases c <;> first | trivial | contradiction

theorem le_antisymm {a b : UVal} (hab : a ≤ b) (hba : b ≤ a) : a = b := by
  cases a <;> cases b <;> first | rfl | contradiction

theorem join_comm (a b : UVal) : join a b = join b a := by
  cases a <;> cases b <;> rfl

theorem join_assoc (a b c : UVal) : join (join a b) c = join a (join b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem join_idem (a : UVal) : join a a = a := by
  cases a <;> rfl

theorem meet_comm (a b : UVal) : meet a b = meet b a := by
  cases a <;> cases b <;> rfl

theorem meet_assoc (a b c : UVal) : meet (meet a b) c = meet a (meet b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem absorption_laws (a b : UVal) :
    join a (meet a b) = a ∧ meet a (join a b) = a := by
  constructor <;> (cases a <;> cases b <;> rfl)

theorem le_join_left (a b : UVal) : a ≤ join a b := by
  cases a <;> cases b <;> trivial

theorem le_join_right (a b : UVal) : b ≤ join a b := by
  cases a <;> cases b <;> trivial

theorem join_lub {a b c : UVal} (ha : a ≤ c) (hb : b ≤ c) : join a b ≤ c := by
  cases a <;> cases b <;> cases c <;> first | trivial | contradiction

theorem join_mono {a1 a2 b1 b2 : UVal} (ha : a1 ≤ a2) (hb : b1 ≤ b2) :
    join a1 b1 ≤ join a2 b2 := by
  cases a1 <;> cases a2 <;> cases b1 <;> cases b2 <;> first | trivial | contradiction

theorem join_ne_divergent_iff (a b : UVal) :
    join a b ≠ .divergent ↔ (a ≠ .divergent ∧ b ≠ .divergent) := by
  cases a <;> cases b <;> simp [join]

theorem rank_le_two (a : UVal) : rank a ≤ 2 := by
  cases a <;> decide

theorem le_rank_of_le {a b : UVal} (h : a ≤ b) : rank a ≤ rank b := by
  cases a <;> cases b <;> first | decide | contradiction

theorem lt_rank_of_le_ne {a b : UVal} (h : a ≤ b) (hne : a ≠ b) : rank a < rank b := by
  cases a <;> cases b <;> first | decide | contradiction | (exact absurd rfl hne)

end UVal

abbrev AEnv (n : Nat) := Fin n → UVal

def envBot (n : Nat) : AEnv n := fun _ => .const_
def envTop (n : Nat) : AEnv n := fun _ => .divergent

def envLe {n : Nat} (e1 e2 : AEnv n) : Prop :=
  ∀ i : Fin n, e1 i ≤ e2 i

def envJoin {n : Nat} (e1 e2 : AEnv n) : AEnv n :=
  fun i => UVal.join (e1 i) (e2 i)

def envAccum {n : Nat} (e : AEnv n) (x : Fin n) (v : UVal) : AEnv n :=
  fun i => if i = x then UVal.join (e x) v else e i

theorem envLe_refl {n : Nat} (e : AEnv n) : envLe e e :=
  fun i => UVal.le_refl (e i)

theorem envLe_trans {n : Nat} {e1 e2 e3 : AEnv n}
    (h12 : envLe e1 e2) (h23 : envLe e2 e3) : envLe e1 e3 :=
  fun i => UVal.le_trans (h12 i) (h23 i)

theorem envLe_antisymm {n : Nat} {e1 e2 : AEnv n}
    (h12 : envLe e1 e2) (h21 : envLe e2 e1) : e1 = e2 :=
  funext fun i => UVal.le_antisymm (h12 i) (h21 i)

theorem envLe_accum_self {n : Nat} (e : AEnv n) (x : Fin n) (v : UVal) :
    envLe e (envAccum e x v) := by
  intro i
  unfold envAccum
  split
  · next h => subst h; exact UVal.le_join_left (e i) v
  · exact UVal.le_refl (e i)

theorem envLe_join_left {n : Nat} (e1 e2 : AEnv n) : envLe e1 (envJoin e1 e2) :=
  fun i => UVal.le_join_left (e1 i) (e2 i)

theorem envLe_join_right {n : Nat} (e1 e2 : AEnv n) : envLe e2 (envJoin e1 e2) :=
  fun i => UVal.le_join_right (e1 i) (e2 i)

theorem envJoin_lub {n : Nat} {e1 e2 e3 : AEnv n}
    (h1 : envLe e1 e3) (h2 : envLe e2 e3) : envLe (envJoin e1 e2) e3 :=
  fun i => UVal.join_lub (h1 i) (h2 i)

inductive Expr (n : Nat) where
  | lit         (v : Int)
  | pushConst   (slot : Nat)
  | workgroupId
  | var         (x : Fin n)
  | laneId
  | atomicLoad  (addr : Expr n)
  | binop       (l r : Expr n)

inductive Stmt (n : Nat) where
  | skip
  | assign       (x : Fin n) (e : Expr n)
  | seq          (s1 s2 : Stmt n)
  | ite          (cond : Expr n) (t f : Stmt n)
  | workgroupBar
  | subgroupBar

def evalExprU {n : Nat} (env : AEnv n) : Expr n → UVal
  | .lit _        => .const_
  | .pushConst _  => .uniform
  | .workgroupId  => .uniform
  | .var x        => env x
  | .laneId       => .divergent
  | .atomicLoad _ => .divergent
  | .binop l r    => UVal.join (evalExprU env l) (evalExprU env r)

theorem evalExprU_mono {n : Nat} {e1 e2 : AEnv n} (h : envLe e1 e2) :
    ∀ expr : Expr n, evalExprU e1 expr ≤ evalExprU e2 expr
  | .lit _        => UVal.le_refl .const_
  | .pushConst _  => UVal.le_refl .uniform
  | .workgroupId  => UVal.le_refl .uniform
  | .var x        => h x
  | .laneId       => UVal.le_refl .divergent
  | .atomicLoad _ => UVal.le_refl .divergent
  | .binop l r    => UVal.join_mono (evalExprU_mono h l) (evalExprU_mono h r)

def transferStmt {n : Nat} (pc_u : UVal) (env : AEnv n) : Stmt n → Option (AEnv n)
  | .skip         => some env
  | .assign x e   => some (envAccum env x (UVal.join pc_u (evalExprU env e)))
  | .seq s1 s2    =>
      match transferStmt pc_u env s1 with
      | none      => none
      | some env' => transferStmt pc_u env' s2
  | .ite c t f    =>
      let pc' := UVal.join pc_u (evalExprU env c)
      match transferStmt pc' env t, transferStmt pc' env f with
      | some et, some ef => some (envJoin et ef)
      | _,       _       => none
  | .workgroupBar => if pc_u = .divergent then none else some env
  | .subgroupBar  => if pc_u = .divergent then none else some env

theorem implicit_flow_taints_assignment {n : Nat} (env : AEnv n) (x : Fin n) (k : Int) :
    ∃ env', transferStmt .divergent env (.assign x (.lit k)) = some env' ∧ env' x = .divergent := by
  refine ⟨envAccum env x .divergent, rfl, ?_⟩
  unfold envAccum
  simp only [↓reduceIte]
  cases env x <;> rfl

theorem divergent_barriers_rejected {n : Nat} (env : AEnv n) :
    transferStmt .divergent env .workgroupBar = none ∧
    transferStmt .divergent env .subgroupBar = none := ⟨rfl, rfl⟩

theorem transferStmt_mono {n : Nat} :
    ∀ (s : Stmt n) {pc1 pc2 : UVal} {e1 e2 e2' : AEnv n},
      pc1 ≤ pc2 → envLe e1 e2 →
      transferStmt pc2 e2 s = some e2' →
      ∃ e1', transferStmt pc1 e1 s = some e1' ∧ envLe e1' e2'
  | .skip, _, _, _, _, _, _, he, h => by
      simp [transferStmt] at h
      subst h
      exact ⟨_, rfl, he⟩
  | .assign x expr, pc1, pc2, e1, e2, e2', hpc, he, h => by
      simp [transferStmt] at h
      subst h
      refine ⟨envAccum e1 x (UVal.join pc1 (evalExprU e1 expr)), rfl, ?_⟩
      intro i
      unfold envAccum
      split
      · exact UVal.join_mono (he x) (UVal.join_mono hpc (evalExprU_mono he expr))
      · exact he i
  | .seq s1 s2, pc1, pc2, e1, e2, e2', hpc, he, h => by
      simp only [transferStmt] at h
      cases hs1 : transferStmt pc2 e2 s1 with
      | none => simp [hs1] at h
      | some mid2 =>
        simp [hs1] at h
        obtain ⟨mid1, h1, hmid⟩ := transferStmt_mono s1 hpc he hs1
        obtain ⟨e1', h2, he'⟩ := transferStmt_mono s2 hpc hmid h
        exact ⟨e1', by simp [transferStmt, h1, h2], he'⟩
  | .ite c t f, pc1, pc2, e1, e2, e2', hpc, he, h => by
      simp only [transferStmt] at h
      have hpc' : UVal.join pc1 (evalExprU e1 c) ≤ UVal.join pc2 (evalExprU e2 c) :=
        UVal.join_mono hpc (evalExprU_mono he c)
      cases ht2 : transferStmt (UVal.join pc2 (evalExprU e2 c)) e2 t with
      | none => simp [ht2] at h
      | some et2 =>
        cases hf2 : transferStmt (UVal.join pc2 (evalExprU e2 c)) e2 f with
        | none => simp [ht2, hf2] at h
        | some ef2 =>
          simp [ht2, hf2] at h
          subst h
          obtain ⟨et1, ht1, het⟩ := transferStmt_mono t hpc' he ht2
          obtain ⟨ef1, hf1, hef⟩ := transferStmt_mono f hpc' he hf2
          refine ⟨envJoin et1 ef1, by simp [transferStmt, ht1, hf1], ?_⟩
          intro i
          exact UVal.join_mono (het i) (hef i)
  | .workgroupBar, pc1, pc2, e1, e2, e2', hpc, he, h => by
      simp only [transferStmt] at h
      by_cases h2 : pc2 = .divergent
      · simp [h2] at h
      · simp [h2] at h
        subst h
        have h1 : pc1 ≠ .divergent := by
          intro hd; subst hd; cases pc2 <;> first | contradiction | exact h2 rfl
        exact ⟨e1, by simp [transferStmt, h1], he⟩
  | .subgroupBar, pc1, pc2, e1, e2, e2', hpc, he, h => by
      simp only [transferStmt] at h
      by_cases h2 : pc2 = .divergent
      · simp [h2] at h
      · simp [h2] at h
        subst h
        have h1 : pc1 ≠ .divergent := by
          intro hd; subst hd; cases pc2 <;> first | contradiction | exact h2 rfl
        exact ⟨e1, by simp [transferStmt, h1], he⟩

def sumRank : (m : Nat) → (Fin m → UVal) → Nat
  | 0,     _ => 0
  | m + 1, e =>
      UVal.rank (e ⟨m, Nat.lt_succ_self m⟩) +
      sumRank m (fun i => e ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

theorem sumRank_le_two_mul : ∀ (m : Nat) (e : Fin m → UVal), sumRank m e ≤ 2 * m
  | 0,     _ => by simp [sumRank]
  | m + 1, e => by
      simp only [sumRank]
      have h1 := UVal.rank_le_two (e ⟨m, Nat.lt_succ_self m⟩)
      have h2 := sumRank_le_two_mul m (fun i => e ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      omega

theorem sumRank_le_of_envLe :
    ∀ {m : Nat} {e1 e2 : Fin m → UVal}, envLe e1 e2 → sumRank m e1 ≤ sumRank m e2
  | 0,     _,  _,  _ => by simp [sumRank]
  | m + 1, e1, e2, h => by
      simp only [sumRank]
      have h1 := UVal.le_rank_of_le (h ⟨m, Nat.lt_succ_self m⟩)
      have h2 := sumRank_le_of_envLe
        (m := m)
        (e1 := fun i => e1 ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (e2 := fun i => e2 ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      omega

theorem sumRank_lt_of_envLe_ne :
    ∀ {m : Nat} {e1 e2 : Fin m → UVal}, envLe e1 e2 → e1 ≠ e2 → sumRank m e1 < sumRank m e2
  | 0,     e1, e2, _, hne => absurd (funext fun i => nomatch i) hne
  | m + 1, e1, e2, h, hne => by
      simp only [sumRank]
      let top : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
      let e1' : Fin m → UVal := fun i => e1 ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      let e2' : Fin m → UVal := fun i => e2 ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      have hsub : envLe e1' e2' := fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      by_cases htop : e1 top = e2 top
      · have hne' : e1' ≠ e2' := by
          intro heq
          apply hne
          funext i
          by_cases hi : i.val < m
          · exact congrFun heq ⟨i.val, hi⟩
          · have hlast : i = top := Fin.ext (by dsimp [top]; omega)
            subst hlast
            exact htop
        have hlt := sumRank_lt_of_envLe_ne hsub hne'
        have htop_r : UVal.rank (e1 top) = UVal.rank (e2 top) := congrArg UVal.rank htop
        dsimp only [top, e1', e2'] at htop_r hlt ⊢
        omega
      · have hlt := UVal.lt_rank_of_le_ne (h top) htop
        have hle := sumRank_le_of_envLe hsub
        dsimp only [top, e1', e2'] at hlt hle ⊢
        omega

def kleeneIter {n : Nat} (f : AEnv n → AEnv n) (e0 : AEnv n) : Nat → AEnv n
  | 0     => e0
  | k + 1 => f (kleeneIter f e0 k)

private theorem fixpoint_aux {n : Nat} (f : AEnv n → AEnv n)
    (hinfl : ∀ e, envLe e (f e)) :
    ∀ (gap fuel : Nat) (e : AEnv n),
      2 * n - sumRank n e ≤ gap →
      gap ≤ fuel →
      ∃ k ≤ fuel, kleeneIter f e (k + 1) = kleeneIter f e k
  | 0, fuel, e, hgap, _ => by
      have hle := hinfl e
      by_cases heq : f e = e
      · exact ⟨0, Nat.zero_le fuel, heq⟩
      · have hlt := sumRank_lt_of_envLe_ne hle (Ne.symm heq)
        have hbound := sumRank_le_two_mul n (f e)
        omega
  | gap + 1, fuel, e, hgap, hfuel => by
      have hle := hinfl e
      by_cases heq : f e = e
      · exact ⟨0, Nat.zero_le fuel, heq⟩
      · have hlt := sumRank_lt_of_envLe_ne hle (Ne.symm heq)
        have hbound := sumRank_le_two_mul n (f e)
        have hgap' : 2 * n - sumRank n (f e) ≤ gap := by omega
        have hfuel' : gap ≤ fuel - 1 := by omega
        obtain ⟨k, hk, hstab⟩ := fixpoint_aux f hinfl gap (fuel - 1) (f e) hgap' hfuel'
        have hshift : ∀ j, kleeneIter f (f e) j = kleeneIter f e (j + 1) := by
          intro j
          induction j with
          | zero => rfl
          | succ j ih => simp [kleeneIter, ih]
        refine ⟨k + 1, by omega, ?_⟩
        rw [← hshift (k + 1), ← hshift k]
        exact hstab

theorem fixpoint_stabilizes {n : Nat} (f : AEnv n → AEnv n)
    (hinfl : ∀ e, envLe e (f e)) (e0 : AEnv n) (fuel : Nat)
    (hfuel : 2 * n ≤ fuel) :
    ∃ k ≤ fuel, kleeneIter f e0 (k + 1) = kleeneIter f e0 k :=
  fixpoint_aux f hinfl (2 * n) fuel e0 (by omega) hfuel

end Formal.UniformityLattice
