/-
  SPDX-License-Identifier: Apache-2.0
  Formal/CfgEquivalence.lean — Bisimulation & Stack-Overflow Safety of `StateMachineCallStackFallback`
  Proves that lowering an arbitrary unstructured / irreducible / recursive CFG into the flattened GPU
  switch-loop + private `_call_stack[64]` state machine (`gpu_kernel_lower.rs`) preserves exact step-by-step
  bisimulation and final memory stores for all executions within `MAX_STACK = 64`, while explicitly trapping
  on stack overflow (`sp = 64`) without corrupting caller frames.
-/

namespace Formal.CfgEquivalence

/-- Maximum private GPU call-stack depth (`uint _call_stack[64]` in SPIR-V / MSL / WGSL). -/
def MAX_STACK : Nat := 64

abbrev Store := Nat → Int

/-- Unstructured source CFG instruction with arbitrary jumps, conditional branches, calls, and returns. -/
inductive CfgInstr where
  | writeMem  (addr : Nat) (val : Int) (nextPc : Nat)
  | condJump  (addr : Nat) (tPc fPc : Nat)
  | call      (calleePc retPc : Nat)
  | ret
  | halt
  deriving DecidableEq, Repr

abbrev CfgProg := Nat → CfgInstr

/-- High-level unstructured CFG state using an unbounded mathematical list for the return stack. -/
structure CfgState where
  pc     : Nat
  stack  : List Nat
  store  : Store
  halted : Bool

/-- Flattened GPU state-machine state (`uint _pc`, `uint _sp`, `uint _call_stack[64]`, buffer `store`). -/
structure FallbackState where
  pc       : Nat
  sp       : Nat
  stackArr : Nat → Nat
  store    : Store
  halted   : Bool
  trapped  : Bool

/-- Update finite array slot `idx` in `arr`. -/
def writeSlot (arr : Nat → Nat) (idx val : Nat) : Nat → Nat :=
  fun i => if i = idx then val else arr i

/-- Small-step semantics of the source unstructured CFG. -/
def cfgStep (P : CfgProg) (c : CfgState) : CfgState :=
  if c.halted then c
  else
    match P c.pc with
    | .writeMem addr val nxt =>
        { c with
          pc := nxt
          store := fun a => if a = addr then val else c.store a }
    | .condJump addr tPc fPc =>
        { c with pc := if c.store addr != 0 then tPc else fPc }
    | .call calleePc retPc =>
        { c with pc := calleePc, stack := retPc :: c.stack }
    | .ret =>
        match c.stack with
        | []        => { c with halted := true }
        | r :: rest => { c with pc := r, stack := rest }
    | .halt =>
        { c with halted := true }

/-- Small-step semantics of the GPU `StateMachineCallStackFallback` (`while (_active) { switch (_pc) { ... } }`). -/
def fallbackStep (P : CfgProg) (f : FallbackState) : FallbackState :=
  if f.halted || f.trapped then f
  else
    match P f.pc with
    | .writeMem addr val nxt =>
        { f with
          pc := nxt
          store := fun a => if a = addr then val else f.store a }
    | .condJump addr tPc fPc =>
        { f with pc := if f.store addr != 0 then tPc else fPc }
    | .call calleePc retPc =>
        if f.sp < MAX_STACK then
          { f with
            pc := calleePc
            sp := f.sp + 1
            stackArr := writeSlot f.stackArr f.sp retPc }
        else
          { f with trapped := true }
    | .ret =>
        if f.sp == 0 then
          { f with halted := true }
        else
          let topIdx := f.sp - 1
          { f with pc := f.stackArr topIdx, sp := topIdx }
    | .halt =>
        { f with halted := true }

/-- Exact Coupling / Bisimulation Relation `SimRel c f`:
    - `c.pc = f.pc`, `c.store = f.store`, `c.halted = f.halted`, `f.trapped = false`
    - `c.stack.length = f.sp ≤ MAX_STACK`
    - `c.stack` (head = top of stack) matches `f.stackArr[f.sp - 1 - k]` for all `k < f.sp`. -/
def SimRel (c : CfgState) (f : FallbackState) : Prop :=
  c.pc = f.pc ∧
  c.store = f.store ∧
  c.halted = f.halted ∧
  f.trapped = false ∧
  c.stack.length = f.sp ∧
  f.sp ≤ MAX_STACK ∧
  (∀ k : Nat, (hk : k < c.stack.length) → c.stack[k]'hk = f.stackArr (f.sp - 1 - k))

theorem initial_states_bisimilar (entryPc : Nat) (mem0 : Store) :
    SimRel
      { pc := entryPc, stack := [], store := mem0, halted := false }
      { pc := entryPc, sp := 0, stackArr := fun _ => 0, store := mem0, halted := false, trapped := false } := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, Nat.zero_le MAX_STACK, ?_⟩
  intro k hk
  simp at hk

/-- **Stack-Overflow Trap Safety Theorem (`fallback_stack_overflow_traps_cleanly`)**:
    When `f.sp = MAX_STACK` (`64`), executing a `.call` instruction sets `trapped = true` and leaves
    `f.stackArr` and `f.store` 100% unmodified (zero silent wrap-around or frame-0 corruption!). -/
theorem fallback_stack_overflow_traps_cleanly
    (P : CfgProg) (f : FallbackState) (calleePc retPc : Nat)
    (hact : f.halted = false ∧ f.trapped = false)
    (hinstr : P f.pc = .call calleePc retPc)
    (hfull : f.sp = MAX_STACK) :
    let f' := fallbackStep P f
    f'.trapped = true ∧ f'.stackArr = f.stackArr ∧ f'.store = f.store := by
  simp [fallbackStep, hact.1, hact.2, hinstr, hfull]

/-- **Single-Step Lockstep Bisimulation Theorem (`fallback_step_bisimulation`)**:
    For every step of the unstructured CFG whose post-step call depth stays within `MAX_STACK` (`64`),
    `fallbackStep` advances in 1-to-1 lockstep and preserves `SimRel`! -/
theorem fallback_step_bisimulation
    (P : CfgProg) (c : CfgState) (f : FallbackState)
    (hsim : SimRel c f)
    (hdepth : (cfgStep P c).stack.length ≤ MAX_STACK) :
    SimRel (cfgStep P c) (fallbackStep P f) := by
  obtain ⟨hpc, hstore, hhalt, htrap, hlen, hsp_le, hframes⟩ := hsim
  by_cases hh : c.halted = true
  · have hfh : f.halted = true := hhalt ▸ hh
    simp [cfgStep, fallbackStep, hh, hfh]
    exact ⟨hpc, hstore, hhalt, htrap, hlen, hsp_le, hframes⟩
  · have hcf : c.halted = false := by cases h : c.halted <;> simp_all
    have hff : f.halted = false := hhalt ▸ hcf
    have hd : (cfgStep P c).stack.length ≤ MAX_STACK := hdepth
    simp only [cfgStep, fallbackStep, hcf, hff, htrap, Bool.false_or, Bool.false_eq_true, ↓reduceIte] at hd ⊢
    rw [← hpc]
    cases hinstr : P c.pc with
    | writeMem addr val nxt =>
        simp only [hinstr, ← hstore]
        exact ⟨rfl, rfl, rfl, rfl, hlen, hsp_le, hframes⟩
    | condJump addr tPc fPc =>
        simp only [hinstr, ← hstore]
        exact ⟨rfl, rfl, rfl, rfl, hlen, hsp_le, hframes⟩
    | call calleePc retPc =>
        simp only [hinstr, List.length_cons] at hd ⊢
        have hsp_lt : f.sp < MAX_STACK := by omega
        simp only [hsp_lt, ↓reduceIte]
        refine ⟨rfl, hstore, rfl, rfl, by dsimp; simp [hlen], by dsimp; omega, ?_⟩
        intro k hk
        dsimp at hk ⊢
        cases k with
        | zero =>
            have hidx : f.sp + 1 - 1 - 0 = f.sp := by omega
            simp [writeSlot, hidx]
        | succ k' =>
            have hk' : k' < c.stack.length := by simpa [List.length_cons] using hk
            have hidx : f.sp - (k' + 1) = f.sp - 1 - k' := by omega
            have hneq : f.sp - 1 - k' ≠ f.sp := by omega
            simp only [List.getElem_cons_succ, hidx, writeSlot, hneq, ↓reduceIte]
            exact hframes k' hk'
    | ret =>
        simp only [hinstr] at hd ⊢
        cases hst : c.stack with
        | nil =>
            have hsp0 : f.sp = 0 := by rw [← hlen, hst]; rfl
            simp only [hsp0, beq_self_eq_true, ↓reduceIte]
            refine ⟨by simp [hpc], hstore, rfl, rfl, by simp [hst], Nat.zero_le MAX_STACK, ?_⟩
            intro k hk
            simp [hst] at hk
        | cons r rest =>
            have hsp_pos : f.sp > 0 := by
              rw [← hlen, hst]
              simp
            have hsp_ne0 : (f.sp == 0) = false := by
              cases h : f.sp with
              | zero => omega
              | succ _ => rfl
            simp only [hsp_ne0, Bool.false_eq_true, ↓reduceIte]
            have htop : r = f.stackArr (f.sp - 1) := by
              have h0 := hframes 0 (by simp [hst])
              simpa [hst] using h0
            have hrest_len : rest.length + 1 = f.sp := by simpa [hst] using hlen
            refine ⟨htop, hstore, rfl, rfl, by dsimp; omega, by dsimp; omega, ?_⟩
            intro k hk
            dsimp at hk ⊢
            have hk1 : k + 1 < c.stack.length := by
              rw [hst]; simp; omega
            have hfk := hframes (k + 1) hk1
            have hcons : c.stack[k + 1]'hk1 = rest[k]'hk := by
              cases c with
              | mk pc stk st hlt =>
                dsimp at hst hk1
                subst hst
                rfl
            rw [hcons] at hfk
            have hidx : f.sp - 1 - (k + 1) = f.sp - 1 - 1 - k := by omega
            simpa [hidx] using hfk
    | halt =>
        simp only [hinstr]
        exact ⟨by simp [hpc], hstore, rfl, rfl, hlen, hsp_le, hframes⟩

/-- `m`-step execution iterator for both machines. -/
def runCfgSteps (P : CfgProg) : Nat → CfgState → CfgState
  | 0,     c => c
  | m + 1, c => runCfgSteps P m (cfgStep P c)

def runFallbackSteps (P : CfgProg) : Nat → FallbackState → FallbackState
  | 0,     f => f
  | m + 1, f => runFallbackSteps P m (fallbackStep P f)

/-- Predicate stating that peak call depth remains bounded by `MAX_STACK` along an `m`-step trajectory. -/
def BoundedCallDepth (P : CfgProg) : Nat → CfgState → Prop
  | 0,     c => c.stack.length ≤ MAX_STACK
  | m + 1, c => c.stack.length ≤ MAX_STACK ∧ BoundedCallDepth P m (cfgStep P c)

/-- **Multi-Step Store Equivalence Theorem (`fallback_preserves_final_store`)**:
    Across any `m`-step execution with peak recursion/call depth `≤ 64`, the GPU `_call_stack` state machine
    terminates at the exact same PC, halted flag, and global memory store as the unstructured CFG! -/
theorem fallback_multi_step_bisimulation (P : CfgProg) :
    ∀ (m : Nat) (c : CfgState) (f : FallbackState),
      SimRel c f →
      BoundedCallDepth P m c →
      SimRel (runCfgSteps P m c) (runFallbackSteps P m f)
  | 0, _, _, hsim, _ => hsim
  | m + 1, c, f, hsim, ⟨_, hnext⟩ => by
      have h1 : (cfgStep P c).stack.length ≤ MAX_STACK := by
        cases m with
        | zero => exact hnext
        | succ _ => exact hnext.1
      have hstep := fallback_step_bisimulation P c f hsim h1
      exact fallback_multi_step_bisimulation P m (cfgStep P c) (fallbackStep P f) hstep hnext

theorem fallback_preserves_final_store (P : CfgProg) (m : Nat) (c0 : CfgState) (f0 : FallbackState)
    (hsim0 : SimRel c0 f0)
    (hbound : BoundedCallDepth P m c0) :
    (runFallbackSteps P m f0).store = (runCfgSteps P m c0).store ∧
    (runFallbackSteps P m f0).halted = (runCfgSteps P m c0).halted ∧
    (runFallbackSteps P m f0).trapped = false := by
  have hfin := fallback_multi_step_bisimulation P m c0 f0 hsim0 hbound
  exact ⟨hfin.2.1.symm, hfin.2.2.1.symm, hfin.2.2.2.1⟩

end Formal.CfgEquivalence
