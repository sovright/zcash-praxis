import Zcash.Circuits.Specs.Pallas
import Zcash.Circuits.Specs.Sinsemilla
import Zcash.Circuits.Specs.SinsemillaGenerators
import Zcash.Circuits.Specs.SinsemillaBreak
import Zcash.Circuits.Poseidon.HashTheorems
import Zcash.Circuits.Action.RealBases
import Zcash.Circuits.Action.DeriveNullifier
import Zcash.Circuits.Sinsemilla.Merkle
import Zcash.Circuits.NoteCommit.MainTheorems

open Zcash.Circuits
open Zcash.Circuits.Specs.Sinsemilla
open Zcash.Circuits.Action

namespace IronwoodKatGen

-- Deterministic ordered JSON AST matching `serde_json::to_string_pretty` byte-for-byte.
inductive JVal where
  | null : JVal
  | bool : Bool → JVal
  | nat : Nat → JVal
  | str : String → JVal
  | arr : List JVal → JVal
  | obj : List (String × JVal) → JVal

private def hexDigitStr (n : Nat) : String :=
  match n % 16 with
  | 0 => "0" | 1 => "1" | 2 => "2" | 3 => "3"
  | 4 => "4" | 5 => "5" | 6 => "6" | 7 => "7"
  | 8 => "8" | 9 => "9" | 10 => "a" | 11 => "b"
  | 12 => "c" | 13 => "d" | 14 => "e" | 15 => "f"
  | _ => "0"

private def byteToHex (b : Nat) : String :=
  hexDigitStr (b / 16) ++ hexDigitStr (b % 16)

private def natToLeHex32 (n : Nat) : String :=
  let rec go (rem cur : Nat) (acc : String) : String :=
    match rem with
    | 0 => acc
    | rem' + 1 => go rem' (cur / 256) (acc ++ byteToHex (cur % 256))
  go 32 n ""

private def fpHex (x : Fp) : String :=
  natToLeHex32 x.val

private def fqHex (x : Fq) : String :=
  natToLeHex32 x.val

private def repeatSpaces (n : Nat) : String :=
  let rec go (k : Nat) (acc : String) : String :=
    match k with
    | 0 => acc
    | k' + 1 => go k' (acc ++ " ")
  go n ""

private def joinSep (sep : String) : List String → String
  | [] => ""
  | [x] => x
  | x :: xs => x ++ sep ++ joinSep sep xs

private def escapeJsonChar (c : Char) : String :=
  match c with
  | '"' => "\\\""
  | '\\' => "\\\\"
  | '\n' => "\\n"
  | '\r' => "\\r"
  | '\t' => "\\t"
  | _ => String.singleton c

private def escapeJsonStr (s : String) : String :=
  s.toList.foldl (fun acc c => acc ++ escapeJsonChar c) ""

partial def renderJsonPretty (indent : Nat) : JVal → String
  | .null => "null"
  | .bool true => "true"
  | .bool false => "false"
  | .nat n => toString n
  | .str s => "\"" ++ escapeJsonStr s ++ "\""
  | .arr [] => "[]"
  | .arr xs =>
    let pad := repeatSpaces (indent + 2)
    let closePad := repeatSpaces indent
    let lines := xs.map (fun x => pad ++ renderJsonPretty (indent + 2) x)
    "[\n" ++ joinSep ",\n" lines ++ "\n" ++ closePad ++ "]"
  | .obj [] => "{}"
  | .obj fs =>
    let pad := repeatSpaces (indent + 2)
    let closePad := repeatSpaces indent
    let lines := fs.map (fun (k, v) =>
      pad ++ "\"" ++ escapeJsonStr k ++ "\": " ++ renderJsonPretty (indent + 2) v)
    "{\n" ++ joinSep ",\n" lines ++ "\n" ++ closePad ++ "}"

private def natFromLimbs (l0 l1 l2 l3 : Nat) : Nat :=
  l0 + (l1 <<< 64) + (l2 <<< 128) + (l3 <<< 192)

-- Double-and-add scalar multiplication. Upstream's SMul on Point (Point.nsmul)
-- is the unary ShortWeierstrass.smul, which recurses n times and cannot run on
-- full-size scalars; this computes the same group element in O(log n) additions.
private def smulAux : Nat → Nat → Point Fp → Point Fp
  | 0, _, _ => { x := 0, y := 0 }
  | fuel + 1, n, p =>
    if n = 0 then { x := 0, y := 0 } else
      let h := smulAux fuel (n / 2) p
      let d := h + h
      if n % 2 = 1 then d + p else d

private def smulFast (n : Nat) (p : Point Fp) : Point Fp :=
  smulAux (Nat.log2 n + 1) n p

private def negPt (p : Point Fp) : Point Fp :=
  { x := p.x, y := -p.y }

private def ptJVal (p : Point Fp) : JVal :=
  .obj [("x", .str (fpHex p.x)), ("y", .str (fpHex p.y))]

private def ptOptJVal : Option (Point Fp) → JVal
  | none => .null
  | some p => ptJVal p

private def fpOptJVal : Option Fp → JVal
  | none => .null
  | some x => .str (fpHex x)

private def chunksJVal (cs : List Nat) : JVal :=
  .arr (cs.map .nat)

private def chunksOptJVal : Option (List Nat) → JVal
  | none => .null
  | some cs => chunksJVal cs

private def poseidonPermuteState (s : Zcash.Circuits.Poseidon.Permute.State Fp) :
    Zcash.Circuits.Poseidon.Permute.State Fp :=
  Zcash.Circuits.Poseidon.Permute.concreteValue s

private def poseidonHash2 (a b : Fp) : Fp :=
  Zcash.Circuits.Poseidon.Hash.ConstantLength.value #v[a, b]

private def runIncompleteAdd (a b : Option (Point Fp)) : Option (Point Fp) :=
  match a, b with
  | some pa, some pb => Point.incompleteAdd pa pb
  | _, _ => none

private def runSinsemillaStep (acc : Option (Point Fp)) (m : Nat) : Option (Point Fp) :=
  acc.bind (fun pt => Zcash.Circuits.Specs.Sinsemilla.step orchardGenerators.S m pt)

private def runSinsemillaHashToPoint (q : Option (Point Fp)) (chunks : List Nat) : Option (Point Fp) :=
  q.bind (fun pt => Zcash.Circuits.Specs.Sinsemilla.hashToPoint orchardGenerators.S pt chunks)

private def evalMerkleCrh (level : Nat) (left right : Fp) : Option Fp :=
  Zcash.Circuits.Specs.Sinsemilla.hash orchardGenerators.S merkleQ (merkleChunks level left.val right.val)

def buildBundle : JVal :=
  let s0 := orchardGenerators.S 0
  let s1 := orchardGenerators.S 1
  let s7 := orchardGenerators.S 7
  let s11 := orchardGenerators.S 11
  let inv2Fq : Fq := (2 : Fq)⁻¹

  let largeA : Fp := (natFromLimbs 0x0123456789abcdef 0xfedcba9876543210 0x5555aaaa3333cccc 0x2222111100007777 : Fp)
  let largeB : Fp := (natFromLimbs 0x9988776655443322 0x1100ffeeddccbbaa 0xdeadbeefcafebabe 0x1f2e3d4c5b6a7988 : Fp)

  -- 1. fixed_bases
  let sSamples : List JVal := [0, 1, 511, 1023].map fun idx =>
    .obj [("index", .nat idx), ("point", ptJVal (orchardGenerators.S idx))]
  let fixedBases : JVal := .obj [
    ("nullifier_k", ptJVal orchardBases.nullifierK.point),
    ("value_commit_v", ptJVal orchardBases.valueCommitV.point),
    ("value_commit_r", ptJVal orchardBases.valueCommitR.point),
    ("spend_auth_g", ptJVal orchardBases.spendAuthG.point),
    ("merkle_q", ptJVal merkleQ),
    ("ivk_q", ptJVal ivkQ),
    ("note_q", ptJVal noteQ),
    ("commit_ivk_r", ptJVal orchardBases.commitIvkR.point),
    ("note_commit_r", ptJVal orchardBases.noteCommitR.point),
    ("sinsemilla_s_samples", .arr sSamples)
  ]

  -- 2. poseidon_permute
  let pIn0 : Zcash.Circuits.Poseidon.Permute.State Fp := { x0 := 0, x1 := 0, x2 := 0 }
  let pIn1 : Zcash.Circuits.Poseidon.Permute.State Fp := { x0 := 1, x1 := 2, x2 := 3 }
  let pIn2 : Zcash.Circuits.Poseidon.Permute.State Fp := {
    x0 := (natFromLimbs 0x1111222233334444 0x5555666677778888 0x9999aaaabbbbcccc 0x123456789abcdef0 : Fp),
    x1 := (natFromLimbs 0xfedcba9876543210 0x0123456789abcdef 0x13579bdf02468ace 0x2020303040405050 : Fp),
    x2 := (natFromLimbs 0xaaaabbbbccccdddd 0x1111111122222222 0x3333333344444444 0x0505050506060606 : Fp)
  }
  let mkPerm (name : String) (st : Zcash.Circuits.Poseidon.Permute.State Fp) : JVal :=
    let out := poseidonPermuteState st
    .obj [
      ("name", .str name),
      ("input", .arr [.str (fpHex st.x0), .str (fpHex st.x1), .str (fpHex st.x2)]),
      ("output", .arr [.str (fpHex out.x0), .str (fpHex out.x1), .str (fpHex out.x2)])
    ]
  let poseidonPermuteVecs : List JVal := [
    mkPerm "zero_state" pIn0,
    mkPerm "small_123" pIn1,
    mkPerm "large_254bit" pIn2
  ]

  -- 3. poseidon_hash_2
  let mkHash2 (name : String) (a b : Fp) : JVal :=
    .obj [
      ("name", .str name),
      ("a", .str (fpHex a)),
      ("b", .str (fpHex b)),
      ("output", .str (fpHex (poseidonHash2 a b)))
    ]
  let poseidonHash2Vecs : List JVal := [
    mkHash2 "zeros" 0 0,
    mkHash2 "small_1_2" 1 2,
    mkHash2 "large_254bit" largeA largeB
  ]

  -- 4. incomplete_add
  let mkIncAdd (name : String) (a b : Option (Point Fp)) : JVal :=
    .obj [
      ("name", .str name),
      ("a", ptOptJVal a),
      ("b", ptOptJVal b),
      ("output", ptOptJVal (runIncompleteAdd a b))
    ]
  let incompleteAddVecs : List JVal := [
    mkIncAdd "valid_sum_s0_s1" (some s0) (some s1),
    mkIncAdd "identity_lhs" none (some s0),
    mkIncAdd "identity_rhs" (some s0) none,
    mkIncAdd "doubling_same_x" (some s0) (some s0),
    mkIncAdd "negation_same_x" (some s0) (some (negPt s0))
  ]

  -- 5. sinsemilla_step
  let accSecondAddCollision := negPt (smulFast inv2Fq.val s7)
  let mkStep (name : String) (acc : Option (Point Fp)) (m : Nat) : JVal :=
    .obj [
      ("name", .str name),
      ("acc", ptOptJVal acc),
      ("m", .nat m),
      ("output", ptOptJVal (runSinsemillaStep acc m))
    ]
  let sinsemillaStepVecs : List JVal := [
    mkStep "valid_step_merkle_q_42" (some merkleQ) 42,
    mkStep "acc_identity" none 7,
    mkStep "acc_equals_s_m" (some s7) 7,
    mkStep "acc_equals_neg_s_m" (some (negPt s7)) 7,
    mkStep "second_add_collision" (some accSecondAddCollision) 7
  ]

  -- 6. sinsemilla_hash
  let qTwoChunk1stAdd := smulFast inv2Fq.val (s11 + negPt s7)
  let qTwoChunk2ndAdd := smulFast inv2Fq.val (negPt (smulFast inv2Fq.val s11) + negPt s7)
  let mkSHash (name : String) (q : Option (Point Fp)) (chunks : List Nat) : JVal :=
    let outPt := runSinsemillaHashToPoint q chunks
    let outFp := outPt.map (·.x)
    .obj [
      ("name", .str name),
      ("q", ptOptJVal q),
      ("chunks", chunksJVal chunks),
      ("output_point", ptOptJVal outPt),
      ("output_fp", fpOptJVal outFp)
    ]
  let sinsemillaHashVecs : List JVal := [
    mkSHash "valid_multi_chunk" (some merkleQ) [0, 1, 42, 511, 1023],
    mkSHash "q_identity" none [7],
    mkSHash "q_equals_s_m" (some s7) [7],
    mkSHash "q_equals_neg_s_m" (some (negPt s7)) [7],
    mkSHash "two_chunk_collision_at_chunk_1" (some qTwoChunk1stAdd) [7, 11],
    mkSHash "two_chunk_second_add_collision_at_chunk_1" (some qTwoChunk2ndAdd) [7, 11]
  ]

  -- 7. commit_ivk
  let rivkLarge : Fq := (natFromLimbs 0x123456789abcdef0 0x0fedcba987654321 0x1111222233334444 0x1010202030304040 : Fq)
  let mkCommitIvk (name : String) (akX nk : Fp) (rivk : Fq) : JVal :=
    let chunks := commitIvkChunks akX.val nk.val
    let bpOpt := Zcash.Circuits.Specs.Sinsemilla.hashToPoint orchardGenerators.S ivkQ chunks
    let outPt := bpOpt.map (fun bp => bp + smulFast rivk.val orchardBases.commitIvkR.point)
    let outIvk := outPt.map (·.x)
    .obj [
      ("name", .str name),
      ("ak_x", .str (fpHex akX)),
      ("nk", .str (fpHex nk)),
      ("rivk", .str (fqHex rivk)),
      ("chunks", chunksJVal chunks),
      ("output_point", ptOptJVal outPt),
      ("output_ivk", fpOptJVal outIvk)
    ]
  let commitIvkVecs : List JVal := [
    mkCommitIvk "small_values" (12345 : Fp) (67890 : Fp) (999 : Fq),
    mkCommitIvk "large_254bit" largeA largeB rivkLarge,
    mkCommitIvk "boundary_max_fp_zero_rivk" (-1 : Fp) (-1 : Fp) (0 : Fq)
  ]

  -- 8. note_commit
  let ptEvenY := if s0.y.val % 2 == 1 then negPt s0 else s0
  let ptOddY := if s0.y.val % 2 == 1 then s0 else negPt s0
  let pt2EvenY := if s1.y.val % 2 == 1 then negPt s1 else s1
  let pt2OddY := if s1.y.val % 2 == 1 then s1 else negPt s1
  let mkNoteCommit (name : String) (gd pkd : Option (Point Fp)) (val : Nat) (rho psi : Fp) (rcm : Fq) : JVal :=
    let (chunksOpt, outPt, outCmx) := match gd, pkd with
      | some g, some p =>
        let cs := noteCommitChunks g.x.val (g.y.val % 2) p.x.val (p.y.val % 2) val rho.val psi.val
        let bpOpt := Zcash.Circuits.Specs.Sinsemilla.hashToPoint orchardGenerators.S noteQ cs
        let pt := bpOpt.map (fun bp => bp + smulFast rcm.val orchardBases.noteCommitR.point)
        (some cs, pt, pt.map (·.x))
      | _, _ => (none, none, none)
    .obj [
      ("name", .str name),
      ("gd", ptOptJVal gd),
      ("pkd", ptOptJVal pkd),
      ("value", .nat val),
      ("rho", .str (fpHex rho)),
      ("psi", .str (fpHex psi)),
      ("rcm", .str (fqHex rcm)),
      ("chunks", chunksOptJVal chunksOpt),
      ("output_point", ptOptJVal outPt),
      ("output_cmx", fpOptJVal outCmx)
    ]
  let noteCommitVecs : List JVal := [
    mkNoteCommit "gd_even_y_pkd_odd_y" (some ptEvenY) (some pt2OddY) 50000000 (111 : Fp) (222 : Fp) (333 : Fq),
    mkNoteCommit "gd_odd_y_pkd_even_y_large" (some ptOddY) (some pt2EvenY) 2100000000000000 largeA largeB (777888999 : Fq),
    mkNoteCommit "gd_identity_bot" none (some pt2EvenY) 100 (1 : Fp) (2 : Fp) (3 : Fq),
    mkNoteCommit "pkd_identity_bot" (some ptEvenY) none 100 (1 : Fp) (2 : Fp) (3 : Fq)
  ]

  -- 9. derive_nullifier
  let idScalar : Fq := ((poseidonHash2 (77 : Fp) (88 : Fp) + (99 : Fp)).val : Fq)
  let idCm := negPt (smulFast idScalar.val orchardBases.nullifierK.point)
  let mkDeriveNf (name : String) (nk rho psi : Fp) (cmOpt : Option (Point Fp)) : JVal :=
    let cmPt : Point Fp := cmOpt.getD 0
    let scalar : Fq := ((poseidonHash2 nk rho + psi).val : Fq)
    let outPt := cmPt + smulFast scalar.val orchardBases.nullifierK.point
    .obj [
      ("name", .str name),
      ("nk", .str (fpHex nk)),
      ("rho", .str (fpHex rho)),
      ("psi", .str (fpHex psi)),
      ("cm", ptOptJVal cmOpt),
      ("output", .str (fpHex outPt.x))
    ]
  let deriveNullifierVecs : List JVal := [
    mkDeriveNf "normal_derivation" (11 : Fp) (22 : Fp) (33 : Fp) (some s0),
    mkDeriveNf "fp_sum_wrap_mod_p" largeA largeB (-5 : Fp) (some s1),
    mkDeriveNf "identity_hit_returns_zero" (77 : Fp) (88 : Fp) (99 : Fp) (some idCm)
  ]

  -- 10a. merkle_crh
  let mkMerkleCrh (name : String) (level : Nat) (left right : Fp) : JVal :=
    let chunks := merkleChunks level left.val right.val
    let out := Zcash.Circuits.Specs.Sinsemilla.hash orchardGenerators.S merkleQ chunks
    .obj [
      ("name", .str name),
      ("level", .nat level),
      ("left", .str (fpHex left)),
      ("right", .str (fpHex right)),
      ("chunks", chunksJVal chunks),
      ("output", fpOptJVal out)
    ]
  let merkleCrhVecs : List JVal := [
    mkMerkleCrh "level_0" 0 (100 : Fp) (200 : Fp),
    mkMerkleCrh "level_15" 15 largeA largeB,
    mkMerkleCrh "level_31" 31 (42 : Fp) (-1 : Fp)
  ]

  -- 10b. merkle_root (depth 32)
  let siblings : List Fp := (List.range 32).map fun lvl =>
    poseidonHash2 ((1000 + lvl : Nat) : Fp) ((2000 + lvl : Nat) : Fp)
  let leafCmx : Fp := (987654321 : Fp)
  let mkMerkleRoot (name : String) (posU32 : Nat) : JVal :=
    let posBits : List Bool := (List.range 32).map fun lvl => ((posU32 >>> lvl) % 2) == 1
    let stepFold := (List.range 32).foldl
      (fun (acc : Option Fp × List String) lvl =>
        let (curOpt, hashes) := acc
        let sib := siblings[lvl]?.getD 0
        let bit := posBits[lvl]?.getD false
        let nextOpt := curOpt.bind fun cur =>
          let (left, right) := if bit then (sib, cur) else (cur, sib)
          evalMerkleCrh lvl left right
        let hashes' := match nextOpt with
          | some h => hashes ++ [fpHex h]
          | none => hashes
        (nextOpt, hashes'))
      (some leafCmx, [])
    let (rootOpt, lvlHashes) := stepFold
    .obj [
      ("name", .str name),
      ("leaf_cmx", .str (fpHex leafCmx)),
      ("pos_u32", .nat posU32),
      ("siblings", .arr (siblings.map (fun s => .str (fpHex s)))),
      ("position_bits", .arr (posBits.map .bool)),
      ("level_hashes", .arr (lvlHashes.map .str)),
      ("output", fpOptJVal rootOpt)
    ]
  let merkleRootVecs : List JVal := [
    mkMerkleRoot "pos_zero" 0,
    mkMerkleRoot "pos_alternating_a5a55a5a" 0xa5a55a5a
  ]

  .obj [
    ("kat_version", .nat 1),
    ("upstream_repo", .str "https://github.com/zcash/ironwood"),
    ("upstream_commit", .str "ab5d90f510a4d1bc9833c139600caeac4dbd19dd"),
    ("lean_toolchain", .str "leanprover/lean4:v4.30.0"),
    ("fixed_bases", fixedBases),
    ("poseidon_permute", .arr poseidonPermuteVecs),
    ("poseidon_hash_2", .arr poseidonHash2Vecs),
    ("incomplete_add", .arr incompleteAddVecs),
    ("sinsemilla_step", .arr sinsemillaStepVecs),
    ("sinsemilla_hash", .arr sinsemillaHashVecs),
    ("commit_ivk", .arr commitIvkVecs),
    ("note_commit", .arr noteCommitVecs),
    ("derive_nullifier", .arr deriveNullifierVecs),
    ("merkle_crh", .arr merkleCrhVecs),
    ("merkle_root", .arr merkleRootVecs)
  ]

end IronwoodKatGen

def main : IO Unit := do
  IO.println (IronwoodKatGen.renderJsonPretty 0 IronwoodKatGen.buildBundle)
