/-
  SPDX-License-Identifier: Apache-2.0
  Formal/Basic.lean — 9-State Lexical Masking DFA, Syntactic Transition Monoid & 64-Bit SWAR Encoding
  Pure Lean 4.15.0 (`Init`), zero Mathlib dependency, zero `sorry`, zero `axiom`.
-/
import Init.Data.BitVec.Lemmas

namespace Formal.Basic

/-- Self-contained ascending enumeration `[0, 1, ..., n - 1]` of `Fin n` (zero stdlib import drift). -/
def finRange : (n : Nat) → List (Fin n)
  | 0     => []
  | n + 1 => ⟨0, Nat.zero_lt_succ n⟩ :: (finRange n).map Fin.succ

/-- The 9 control states of the C99 / Objective-C / Rust / TypeScript lexical masking automaton:
    - `0`: Code (normal token stream, `{` and `}` increment/decrement structural brace depth)
    - `1`: SlashSeen (`/` encountered in Code; awaits `/`, `*`, `"`, `'`, or normal fallback)
    - `2`: LineComment (`// ...` until `\n` `0x0A`)
    - `3`: BlockComment (`/* ...` awaiting `*`)
    - `4`: BlockStar (`*` inside block comment; `/` returns to `0`, `*` stays `4`, other returns to `3`)
    - `5`: DoubleQuoteString (`"..."` string literal body)
    - `6`: DoubleQuoteEscape (`\` inside double-quoted string; next byte unconditionally returns to `5`)
    - `7`: SingleQuoteChar (`'...'` character literal body)
    - `8`: SingleQuoteEscape (`\` inside single-quoted literal; next byte unconditionally returns to `7`) -/
abbrev DfaState := Fin 9

/-- Partition of all 256 bytes into 7 exact lexer trigger equivalence classes:
    - `0`: Plain byte (any byte outside `{ '/', '*', '"', '\'', '\\', '\n' }`)
    - `1`: Forward slash `'/'` (`0x2F`)
    - `2`: Asterisk `'*'` (`0x2A`)
    - `3`: Double quote `'"'` (`0x22`)
    - `4`: Single quote `'\''` (`0x27`)
    - `5`: Backslash `'\\'` (`0x5C`)
    - `6`: Line feed `'\n'` (`0x0A`) -/
abbrev ByteClass := Fin 7

/-- Classify any 8-bit input byte into its unique equivalence class `Fin 7`. -/
def classifyByte (b : BitVec 8) : ByteClass :=
  if b == 0x2F#8 then ⟨1, by decide⟩
  else if b == 0x2A#8 then ⟨2, by decide⟩
  else if b == 0x22#8 then ⟨3, by decide⟩
  else if b == 0x27#8 then ⟨4, by decide⟩
  else if b == 0x5C#8 then ⟨5, by decide⟩
  else if b == 0x0A#8 then ⟨6, by decide⟩
  else ⟨0, by decide⟩

theorem classifyByte_triggers :
    classifyByte 0x20#8 = ⟨0, by decide⟩ ∧
    classifyByte 0x2F#8 = ⟨1, by decide⟩ ∧
    classifyByte 0x2A#8 = ⟨2, by decide⟩ ∧
    classifyByte 0x22#8 = ⟨3, by decide⟩ ∧
    classifyByte 0x27#8 = ⟨4, by decide⟩ ∧
    classifyByte 0x5C#8 = ⟨5, by decide⟩ ∧
    classifyByte 0x0A#8 = ⟨6, by decide⟩ := by
  decide

/-- Reference 9-state transition function over the 7 byte equivalence classes. -/
def stepClass (cls : ByteClass) (st : DfaState) : DfaState :=
  match st.val with
  | 0 =>
      match cls.val with
      | 1 => ⟨1, by decide⟩
      | 3 => ⟨5, by decide⟩
      | 4 => ⟨7, by decide⟩
      | _ => ⟨0, by decide⟩
  | 1 =>
      match cls.val with
      | 1 => ⟨2, by decide⟩
      | 2 => ⟨3, by decide⟩
      | 3 => ⟨5, by decide⟩
      | 4 => ⟨7, by decide⟩
      | _ => ⟨0, by decide⟩
  | 2 => if cls.val = 6 then ⟨0, by decide⟩ else ⟨2, by decide⟩
  | 3 => if cls.val = 2 then ⟨4, by decide⟩ else ⟨3, by decide⟩
  | 4 =>
      match cls.val with
      | 1 => ⟨0, by decide⟩
      | 2 => ⟨4, by decide⟩
      | _ => ⟨3, by decide⟩
  | 5 =>
      match cls.val with
      | 5 => ⟨6, by decide⟩
      | 3 => ⟨0, by decide⟩
      | _ => ⟨5, by decide⟩
  | 6 => ⟨5, by decide⟩
  | 7 =>
      match cls.val with
      | 5 => ⟨8, by decide⟩
      | 4 => ⟨0, by decide⟩
      | _ => ⟨7, by decide⟩
  | _ => ⟨7, by decide⟩

/-- Raw byte transition induced by `classifyByte` composed with `stepClass`. -/
def stepByte (b : BitVec 8) (st : DfaState) : DfaState :=
  stepClass (classifyByte b) st

/-- Sequential left-to-right DFA execution across a list of byte equivalence classes. -/
def runClasses (st : DfaState) : List ByteClass → DfaState
  | [] => st
  | c :: cs => runClasses (stepClass c st) cs

/-- Sequential left-to-right DFA execution across a raw byte slice. -/
def runBytes (st : DfaState) : List (BitVec 8) → DfaState
  | [] => st
  | b :: bs => runBytes (stepByte b st) bs

theorem runBytes_eq_runClasses_map (bs : List (BitVec 8)) :
    ∀ st : DfaState, runBytes st bs = runClasses st (bs.map classifyByte) := by
  induction bs with
  | nil =>
      intro st
      rfl
  | cons b tail ih =>
      intro st
      simp [runBytes, runClasses, stepByte, ih (stepClass (classifyByte b) st)]

theorem runClasses_append (xs ys : List ByteClass) :
    ∀ st : DfaState, runClasses st (xs ++ ys) = runClasses (runClasses st xs) ys := by
  induction xs with
  | nil =>
      intro st
      rfl
  | cons c cs ih =>
      intro st
      simp [runClasses, ih (stepClass c st)]

/-- Left-to-right endomorphism composition `(compDfa f g)(s) = g(f(s))`. -/
def compDfa (f g : DfaState → DfaState) : DfaState → DfaState :=
  fun s => g (f s)

def idDfa : DfaState → DfaState :=
  fun s => s

theorem compDfa_assoc (f g h : DfaState → DfaState) :
    compDfa (compDfa f g) h = compDfa f (compDfa g h) := rfl

theorem compDfa_id_left (f : DfaState → DfaState) :
    compDfa idDfa f = f := rfl

theorem compDfa_id_right (f : DfaState → DfaState) :
    compDfa f idDfa = f := rfl

/-- Syntactic monoid evaluation folding an entire chunk of byte classes into one state-to-state map. -/
def wordTransition : List ByteClass → (DfaState → DfaState)
  | [] => idDfa
  | c :: cs => compDfa (stepClass c) (wordTransition cs)

theorem wordTransition_sound (w : List ByteClass) :
    ∀ st : DfaState, wordTransition w st = runClasses st w := by
  induction w with
  | nil =>
      intro st
      rfl
  | cons c cs ih =>
      intro st
      simp [wordTransition, compDfa, runClasses, ih (stepClass c st)]

theorem wordTransition_append_hom (u v : List ByteClass) :
    wordTransition (u ++ v) = compDfa (wordTransition u) (wordTransition v) := by
  induction u with
  | nil => rfl
  | cons c cs ih =>
      funext st
      simp [wordTransition, compDfa, ih]

/-- Predicate characterizing when an input byte at state `st` is active unmasked program code
    eligible for structural brace (`{` / `}`) counting. -/
def isUnmaskedCodeState (st nxt : DfaState) : Bool :=
  (st.val == 0 && nxt.val == 0) || (st.val == 1 && nxt.val == 0)

theorem comment_and_string_states_never_count_braces :
    ∀ nxt : DfaState,
      isUnmaskedCodeState ⟨2, by decide⟩ nxt = false ∧
      isUnmaskedCodeState ⟨3, by decide⟩ nxt = false ∧
      isUnmaskedCodeState ⟨4, by decide⟩ nxt = false ∧
      isUnmaskedCodeState ⟨5, by decide⟩ nxt = false ∧
      isUnmaskedCodeState ⟨6, by decide⟩ nxt = false ∧
      isUnmaskedCodeState ⟨7, by decide⟩ nxt = false ∧
      isUnmaskedCodeState ⟨8, by decide⟩ nxt = false := by
  decide

/-! ## Packed 64-Bit 9-Nibble SWAR Monoid Representation -/

def M_plain  : BitVec 64 := 0x0000000775533200#64
def M_slash  : BitVec 64 := 0x0000000775503221#64
def M_star   : BitVec 64 := 0x0000000775544230#64
def M_dquot  : BitVec 64 := 0x0000000775033255#64
def M_squot  : BitVec 64 := 0x0000000705533277#64
def M_bslash : BitVec 64 := 0x0000000785633200#64
def M_lf     : BitVec 64 := 0x0000000775533000#64
def M_ident  : BitVec 64 := 0x0000000876543210#64

def getNibble (m : BitVec 64) (s : BitVec 64) : BitVec 64 :=
  (m >>> (s * 4#64)) &&& 0xF#64

def composePackedMonoid (m1 m2 : BitVec 64) : BitVec 64 :=
  let n0 := getNibble m2 (getNibble m1 0#64)
  let n1 := getNibble m2 (getNibble m1 1#64) <<< 4#64
  let n2 := getNibble m2 (getNibble m1 2#64) <<< 8#64
  let n3 := getNibble m2 (getNibble m1 3#64) <<< 12#64
  let n4 := getNibble m2 (getNibble m1 4#64) <<< 16#64
  let n5 := getNibble m2 (getNibble m1 5#64) <<< 20#64
  let n6 := getNibble m2 (getNibble m1 6#64) <<< 24#64
  let n7 := getNibble m2 (getNibble m1 7#64) <<< 28#64
  let n8 := getNibble m2 (getNibble m1 8#64) <<< 32#64
  n0 ||| n1 ||| n2 ||| n3 ||| n4 ||| n5 ||| n6 ||| n7 ||| n8

def ValidPacked9 (m : BitVec 64) : Bool :=
  (m >>> 36#64 == 0#64) &&
  BitVec.ule (getNibble m 0#64) 8#64 &&
  BitVec.ule (getNibble m 1#64) 8#64 &&
  BitVec.ule (getNibble m 2#64) 8#64 &&
  BitVec.ule (getNibble m 3#64) 8#64 &&
  BitVec.ule (getNibble m 4#64) 8#64 &&
  BitVec.ule (getNibble m 5#64) 8#64 &&
  BitVec.ule (getNibble m 6#64) 8#64 &&
  BitVec.ule (getNibble m 7#64) 8#64 &&
  BitVec.ule (getNibble m 8#64) 8#64

def classToPacked (c : ByteClass) : BitVec 64 :=
  match c.val with
  | 0 => M_plain
  | 1 => M_slash
  | 2 => M_star
  | 3 => M_dquot
  | 4 => M_squot
  | 5 => M_bslash
  | _ => M_lf

theorem classToPacked_matches_stepClass :
    ∀ (c : ByteClass) (s : DfaState),
      ValidPacked9 (classToPacked c) = true ∧
      (getNibble (classToPacked c) (BitVec.ofNat 64 s.val)).toNat = (stepClass c s).val := by
  decide

theorem plain_monoid_idempotent :
    composePackedMonoid M_plain M_plain = M_plain := by
  decide

theorem lf_monoid_idempotent :
    composePackedMonoid M_lf M_lf = M_lf := by
  decide

private def allBelow64 : (n : Nat) → (Nat → Prop) → Prop
  | 0, _ => True
  | n + 1, P => P n ∧ allBelow64 n P

private def ofAllBelow64 : ∀ {n : Nat} {P : Nat → Prop}, allBelow64 n P → ∀ (i : Fin n), P i.val
  | 0, _, _, i => nomatch i
  | n + 1, P, ⟨hn, hrest⟩, ⟨i, hi⟩ => by
      rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hlt | rfl
      · exact ofAllBelow64 hrest ⟨i, hlt⟩
      · exact hn

private def bvEqOfAllBelow64 {w : Nat} {x y : BitVec w}
    (h : allBelow64 w (fun k => x.getLsbD k = y.getLsbD k)) : x = y :=
  BitVec.eq_of_getLsbD_eq (ofAllBelow64 h)

local macro "bv_bits64" : tactic =>
  `(tactic| (
    apply bvEqOfAllBelow64
    dsimp only [allBelow64, BitVec.zeroExtend, BitVec.truncate]
    simp
  ))

private def ule8Cases {x : BitVec 64} (h : BitVec.ule x 8#64 = true) :
    x = 0#64 ∨ x = 1#64 ∨ x = 2#64 ∨ x = 3#64 ∨ x = 4#64 ∨
    x = 5#64 ∨ x = 6#64 ∨ x = 7#64 ∨ x = 8#64 := by
  have hle : x.toNat ≤ 8 := by
    simpa [BitVec.ule] using h
  have hcases :
      x.toNat = 0 ∨ x.toNat = 1 ∨ x.toNat = 2 ∨ x.toNat = 3 ∨ x.toNat = 4 ∨
      x.toNat = 5 ∨ x.toNat = 6 ∨ x.toNat = 7 ∨ x.toNat = 8 := by
    omega
  rcases hcases with h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8
  · exact Or.inl (BitVec.eq_of_toNat_eq h0)
  · exact Or.inr (Or.inl (BitVec.eq_of_toNat_eq h1))
  · exact Or.inr (Or.inr (Or.inl (BitVec.eq_of_toNat_eq h2)))
  · exact Or.inr (Or.inr (Or.inr (Or.inl (BitVec.eq_of_toNat_eq h3))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (BitVec.eq_of_toNat_eq h4)))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (BitVec.eq_of_toNat_eq h5))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (BitVec.eq_of_toNat_eq h6)))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (BitVec.eq_of_toNat_eq h7))))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (BitVec.eq_of_toNat_eq h8))))))))

private def mask4Idem (y : BitVec 64) : (y &&& 0xF#64) &&& 0xF#64 = y &&& 0xF#64 := by
  bv_bits64

private def packMasked (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) : BitVec 64 :=
  (x0 &&& 0xF#64) |||
  ((x1 &&& 0xF#64) <<< 4#64) |||
  ((x2 &&& 0xF#64) <<< 8#64) |||
  ((x3 &&& 0xF#64) <<< 12#64) |||
  ((x4 &&& 0xF#64) <<< 16#64) |||
  ((x5 &&& 0xF#64) <<< 20#64) |||
  ((x6 &&& 0xF#64) <<< 24#64) |||
  ((x7 &&& 0xF#64) <<< 28#64) |||
  ((x8 &&& 0xF#64) <<< 32#64)

private def composeEqPackMasked (m1 m2 : BitVec 64) :
    composePackedMonoid m1 m2 =
      packMasked
        (getNibble m2 (getNibble m1 0#64))
        (getNibble m2 (getNibble m1 1#64))
        (getNibble m2 (getNibble m1 2#64))
        (getNibble m2 (getNibble m1 3#64))
        (getNibble m2 (getNibble m1 4#64))
        (getNibble m2 (getNibble m1 5#64))
        (getNibble m2 (getNibble m1 6#64))
        (getNibble m2 (getNibble m1 7#64))
        (getNibble m2 (getNibble m1 8#64)) := by
  dsimp only [composePackedMonoid, packMasked, getNibble]
  simp only [mask4Idem]

set_option maxHeartbeats 800000 in
private def packMaskedLookup0 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 0#64 = x0 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup1 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 1#64 = x1 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup2 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 2#64 = x2 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup3 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 3#64 = x3 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup4 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 4#64 = x4 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup5 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 5#64 = x5 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup6 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 6#64 = x6 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup7 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 7#64 = x7 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedLookup8 (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    getNibble (packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8) 8#64 = x8 &&& 0xF#64 := by
  dsimp only [packMasked, getNibble]; bv_bits64

set_option maxHeartbeats 800000 in
private def packMaskedHiZero (x0 x1 x2 x3 x4 x5 x6 x7 x8 : BitVec 64) :
    packMasked x0 x1 x2 x3 x4 x5 x6 x7 x8 >>> 36#64 = 0#64 := by
  dsimp only [packMasked]; bv_bits64

private def getNibbleMask4 (m s : BitVec 64) : getNibble m s &&& 0xF#64 = getNibble m s := by
  dsimp only [getNibble]; exact mask4Idem (m >>> (s * 4#64))

private def composeLookupUncond (m1 m2 : BitVec 64) {s : BitVec 64} (hs : BitVec.ule s 8#64 = true) :
    getNibble (composePackedMonoid m1 m2) s = getNibble m2 (getNibble m1 s) := by
  rw [composeEqPackMasked m1 m2]
  rcases ule8Cases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · rw [packMaskedLookup0]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup1]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup2]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup3]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup4]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup5]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup6]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup7]; exact getNibbleMask4 _ _
  · rw [packMaskedLookup8]; exact getNibbleMask4 _ _

private def composeHiZero (m1 m2 : BitVec 64) :
    (composePackedMonoid m1 m2 >>> 36#64 == 0#64) = true := by
  rw [composeEqPackMasked m1 m2, packMaskedHiZero]
  rfl

private def validNibbleAt {m s : BitVec 64} (hm : ValidPacked9 m = true) (hs : BitVec.ule s 8#64 = true) :
    BitVec.ule (getNibble m s) 8#64 = true := by
  simp only [ValidPacked9, Bool.and_eq_true] at hm
  rcases hm with ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, h0⟩, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩
  rcases ule8Cases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact h0
  · exact h1
  · exact h2
  · exact h3
  · exact h4
  · exact h5
  · exact h6
  · exact h7
  · exact h8

private def packNibbles (m : BitVec 64) : BitVec 64 :=
  getNibble m 0#64 |||
  (getNibble m 1#64 <<< 4#64) |||
  (getNibble m 2#64 <<< 8#64) |||
  (getNibble m 3#64 <<< 12#64) |||
  (getNibble m 4#64 <<< 16#64) |||
  (getNibble m 5#64 <<< 20#64) |||
  (getNibble m 6#64 <<< 24#64) |||
  (getNibble m 7#64 <<< 28#64) |||
  (getNibble m 8#64 <<< 32#64)

set_option maxHeartbeats 800000 in
private def packNibblesEqLow36 (m : BitVec 64) :
    packNibbles m = (m.truncate 36).zeroExtend 64 := by
  dsimp only [packNibbles, getNibble]
  bv_bits64

private def packNibblesEqSelf {m : BitVec 64} (hhi : (m >>> 36#64 == 0#64) = true) :
    packNibbles m = m := by
  rw [packNibblesEqLow36 m]
  have hshift : m >>> 36#64 = 0#64 := by
    simpa using hhi
  have hdiv : m.toNat / 68719476736 = 0 := by
    have h1 := congrArg BitVec.toNat hshift
    have h36 : (36#64).toNat = 36 := rfl
    have hsh : (m >>> 36#64).toNat = m.toNat >>> 36 := by
      change (m >>> (36#64).toNat).toNat = m.toNat >>> 36
      rw [h36, BitVec.toNat_ushiftRight]
    rw [hsh, Nat.shiftRight_eq_div_pow] at h1
    exact h1
  apply BitVec.eq_of_toNat_eq
  dsimp only [BitVec.zeroExtend, BitVec.truncate]
  simp only [BitVec.toNat_setWidth]
  have hm := m.isLt
  omega

private def eqOfHiZeroAndNibbles {a b : BitVec 64}
    (ha : (a >>> 36#64 == 0#64) = true)
    (hb : (b >>> 36#64 == 0#64) = true)
    (h : ∀ s : BitVec 64, BitVec.ule s 8#64 = true → getNibble a s = getNibble b s) :
    a = b := by
  rw [← packNibblesEqSelf ha, ← packNibblesEqSelf hb]
  dsimp only [packNibbles]
  rw [h 0#64 (by decide), h 1#64 (by decide), h 2#64 (by decide),
      h 3#64 (by decide), h 4#64 (by decide), h 5#64 (by decide),
      h 6#64 (by decide), h 7#64 (by decide), h 8#64 (by decide)]

private def validHiZero {m : BitVec 64} (hm : ValidPacked9 m = true) :
    (m >>> 36#64 == 0#64) = true := by
  simp only [ValidPacked9, Bool.and_eq_true] at hm
  exact hm.1.1.1.1.1.1.1.1.1

private def identLookup {s : BitVec 64} (hs : BitVec.ule s 8#64 = true) :
    getNibble M_ident s = s := by
  rcases ule8Cases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

theorem packed_identity_laws (m : BitVec 64) (hv : ValidPacked9 m = true) :
    composePackedMonoid M_ident m = m ∧
    composePackedMonoid m M_ident = m := by
  refine ⟨?_, ?_⟩
  · apply eqOfHiZeroAndNibbles (composeHiZero M_ident m) (validHiZero hv)
    intro s hs
    rw [composeLookupUncond M_ident m hs, identLookup hs]
  · apply eqOfHiZeroAndNibbles (composeHiZero m M_ident) (validHiZero hv)
    intro s hs
    rw [composeLookupUncond m M_ident hs, identLookup (validNibbleAt hv hs)]

theorem composePackedMonoid_closed (m1 m2 : BitVec 64)
    (h1 : ValidPacked9 m1 = true)
    (h2 : ValidPacked9 m2 = true) :
    ValidPacked9 (composePackedMonoid m1 m2) = true := by
  simp only [ValidPacked9, Bool.and_eq_true]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨⟨composeHiZero m1 m2, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩, ?_⟩
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))
  · rw [composeLookupUncond m1 m2 (by decide)]; exact validNibbleAt h2 (validNibbleAt h1 (by decide))

theorem composePackedMonoid_assoc (m1 m2 m3 : BitVec 64)
    (h1 : ValidPacked9 m1 = true)
    (_h2 : ValidPacked9 m2 = true)
    (_h3 : ValidPacked9 m3 = true) :
    composePackedMonoid (composePackedMonoid m1 m2) m3 =
      composePackedMonoid m1 (composePackedMonoid m2 m3) := by
  apply eqOfHiZeroAndNibbles
    (composeHiZero (composePackedMonoid m1 m2) m3)
    (composeHiZero m1 (composePackedMonoid m2 m3))
  intro s hs
  rw [composeLookupUncond (composePackedMonoid m1 m2) m3 hs,
      composeLookupUncond m1 m2 hs,
      composeLookupUncond m1 (composePackedMonoid m2 m3) hs,
      composeLookupUncond m2 m3 (validNibbleAt h1 hs)]

theorem composePackedMonoid_lookup_sound (m1 m2 : BitVec 64) (s : BitVec 64)
    (_h1 : ValidPacked9 m1 = true)
    (_h2 : ValidPacked9 m2 = true)
    (hs : BitVec.ule s 8#64 = true) :
    getNibble (composePackedMonoid m1 m2) s = getNibble m2 (getNibble m1 s) :=
  composeLookupUncond m1 m2 hs

theorem lexical_comment_and_escape_regression_invariants :
    getNibble (composePackedMonoid M_slash M_slash) 0#64 = 2#64 ∧
    getNibble (composePackedMonoid (composePackedMonoid M_slash M_slash) M_lf) 0#64 = 0#64 ∧
    getNibble (composePackedMonoid M_slash M_star) 0#64 = 3#64 ∧
    getNibble (composePackedMonoid (composePackedMonoid (composePackedMonoid M_slash M_star) M_star) M_slash) 0#64 = 0#64 ∧
    getNibble (composePackedMonoid M_bslash M_dquot) 5#64 = 5#64 ∧
    getNibble (composePackedMonoid M_bslash M_squot) 7#64 = 7#64 := by
  decide

/-! ## Full 256-Byte Raw Alphabet (`Fin 256`) Factorization & GPU Packed Homomorphism -/

/-- Full 8-bit input byte domain `Σ = Fin 256` (`0..255`). -/
abbrev RawByte := Fin 256

/-- Partition any raw byte `b : Fin 256` into its 7-way lexical trigger class. -/
def classifyFin256 (b : RawByte) : ByteClass :=
  if b.val == 47 then ⟨1, by decide⟩       -- '/' (0x2F)
  else if b.val == 42 then ⟨2, by decide⟩  -- '*' (0x2A)
  else if b.val == 34 then ⟨3, by decide⟩  -- '"' (0x22)
  else if b.val == 39 then ⟨4, by decide⟩  -- '\'' (0x27)
  else if b.val == 92 then ⟨5, by decide⟩  -- '\\' (0x5C)
  else if b.val == 10 then ⟨6, by decide⟩  -- '\n' (0x0A)
  else ⟨0, by decide⟩

/-- Direct raw-byte 9-state DFA transition function defined directly on raw byte codes `0..255`
    without factoring through `ByteClass` in its definition. -/
def stepRawFin256 (b : RawByte) (st : DfaState) : DfaState :=
  match st.val with
  | 0 =>
      if b.val == 47 then ⟨1, by decide⟩
      else if b.val == 34 then ⟨5, by decide⟩
      else if b.val == 39 then ⟨7, by decide⟩
      else ⟨0, by decide⟩
  | 1 =>
      if b.val == 47 then ⟨2, by decide⟩
      else if b.val == 42 then ⟨3, by decide⟩
      else if b.val == 34 then ⟨5, by decide⟩
      else if b.val == 39 then ⟨7, by decide⟩
      else ⟨0, by decide⟩
  | 2 => if b.val == 10 then ⟨0, by decide⟩ else ⟨2, by decide⟩
  | 3 => if b.val == 42 then ⟨4, by decide⟩ else ⟨3, by decide⟩
  | 4 =>
      if b.val == 47 then ⟨0, by decide⟩
      else if b.val == 42 then ⟨4, by decide⟩
      else ⟨3, by decide⟩
  | 5 =>
      if b.val == 92 then ⟨6, by decide⟩
      else if b.val == 34 then ⟨0, by decide⟩
      else ⟨5, by decide⟩
  | 6 => ⟨5, by decide⟩
  | 7 =>
      if b.val == 92 then ⟨8, by decide⟩
      else if b.val == 39 then ⟨0, by decide⟩
      else ⟨7, by decide⟩
  | _ => ⟨7, by decide⟩

set_option maxRecDepth 200000 in
/-- Exhaustive `256 × 9 = 2,304`-case kernel proof that the raw 256-byte transition table
    `stepRawFin256` coincides identically with `stepClass ∘ classifyFin256`. -/
theorem stepRawFin256_eq_stepClass :
    ∀ (b : RawByte) (st : DfaState),
      stepRawFin256 b st = stepClass (classifyFin256 b) st := by
  decide

theorem stepRawFin256_fun_eq (b : RawByte) :
    stepRawFin256 b = stepClass (classifyFin256 b) := by
  funext st
  exact stepRawFin256_eq_stepClass b st

def byteToPacked (b : RawByte) : BitVec 64 :=
  classToPacked (classifyFin256 b)

theorem class_packed_compose_homomorphism :
    ∀ (c1 c2 : ByteClass) (s : DfaState),
      (getNibble (composePackedMonoid (classToPacked c1) (classToPacked c2))
        (BitVec.ofNat 64 s.val)).toNat =
        (compDfa (stepClass c1) (stepClass c2) s).val := by
  decide

/-- **Full 256-Byte GPU Packed-Monoid Homomorphism (`gpu_packed_full_byte_homomorphism`)**:
    Covers all `256 × 256 × 9 = 589,824` raw `(b1, b2, state)` triples in Lean 4. -/
theorem gpu_packed_full_byte_homomorphism :
    ∀ (b1 b2 : RawByte) (s : DfaState),
      (getNibble (composePackedMonoid (byteToPacked b1) (byteToPacked b2))
        (BitVec.ofNat 64 s.val)).toNat =
        (compDfa (stepRawFin256 b1) (stepRawFin256 b2) s).val := by
  intro b1 b2 s
  unfold byteToPacked
  rw [stepRawFin256_fun_eq b1, stepRawFin256_fun_eq b2]
  exact class_packed_compose_homomorphism (classifyFin256 b1) (classifyFin256 b2) s

end Formal.Basic
