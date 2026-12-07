//! Native `BLS12-377` Groth16 optimal Ate pairing verifier compiled into `Relation<ark_bw6_761::Fr>`.
//!
//! Exploits the 2-chain identity `Fq_BLS12_377 == Fr_BW6_761` for **zero CRT overhead**
//! (one `FqVar` occupies 377 contiguous Boolean wires). Forward Miller gates use
//! at most 12 products. Reciprocal Miller gates use at most 24 and omit one `Fq12`
//! witness per doubling or addition. The compact reciprocal layout also omits
//! the terminal inverse. All layouts use zero carries.
//! - **Full cryptographic soundness**:
//!   - `x[0] == 1` & Booleanity (enforced natively by `Relation<Bw6Fr>::is_witness`).
//!   - On-curve & non-identity checks for proof points `A, C ∈ E(Fq)` (`y^2 = x^3 + 1`) and
//!     `B ∈ E'(Fq2)` (`y^2 = x^3 + b'`, `b' != 0`), plus `y_A * inv_yA == 1`, `y_C * inv_yC == 1`
//!     (forbidding 2-torsion `(-1, 0)` and enabling unit-`c0` `034` sparse lines).
//!   - `G1` prime-order subgroup checks `[x^2]P + φ(P) == O` (`P ∈ {A, C}`) with `dx_inv`
//!     guards on every affine point addition.
//!   - `G2` prime-order subgroup check `[x]B == ψ(B)` reusing `T_end = [x]B` from the Miller
//!     loop (`0` extra doublings/variables) with `dx_inv` guards on every `Fq2` addition.
//!   - Unit-`c0` `034 × 034` sparse line pairing (`l_B'(A)` and linear `l_delta'(C)`).
//!   - `w0`-free witness-assisted final exponentiation (`c * c_inv == 1`, `c_inv` fused into
//!     the Miller loop with `M_const` at the LSB `1`-bit, `u = f_end * c^q`,
//!     `(u^(q^2) * u).c1 == 0` with `u` a unit).
//!   - `1`-gate `< r_BLS12_377` canonical range check on every public input `x_i`.
//! - Supports both `PublicInputMode::Pinned` (pinned-statement WE, `~3,688` gates / `~1.39M` vars
//!   for `L = 1`) and `PublicInputMode::Dynamic` (`w = 4` offset-point windowed MSM in `G1` +
//!   3rd Miller-loop pair `(Acc_final, -gamma)`).

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::OnceLock;

use ark_bls12_377::{
    Bls12_377, Fq, Fq2, Fq6, Fq6Config, Fq12, Fq12Config, Fr as BlsFr, G1Affine, G2Affine, g1, g2,
};
use ark_ec::{
    AffineRepr, CurveGroup,
    pairing::Pairing,
    scalar_mul::glv::GLVConfig,
    short_weierstrass::{Affine as SWAffine, SWCurveConfig},
};
use ark_ff::{
    AdditiveGroup, BigInteger, BitIteratorBE, Field, Fp6Config, Fp12Config, MontFp, One,
    PrimeField, Zero,
};
use ark_groth16::{Groth16, Proof, VerifyingKey, prepare_verifying_key};
use praxis_core::{
    Blake3FormOracle, Blake3Kdf, Gate, Header, Msg, Params, PraxisError, Relation, Result,
    SparsePublicParams, decrypt_streaming_bw6_761, encrypt_streaming_bw6_761,
};
use rand::Rng;

use crate::compiler::{BitVar, BooleanRelationBuilder, MillerLoopLayout};

/// Scalar field of `BW6-761` (`== Fq_BLS12_377`, `377`-bit prime).
pub type Bw6Fr = ark_bw6_761::Fr;

/// Bit-width of `Fq_BLS12_377 == Fr_BW6_761`.
pub const FQ_BITS: usize = 377;

/// Bit-width of `Fr_BLS12_377` (`253`-bit prime scalar field).
pub const PUBLIC_INPUT_BITS: usize = 253;

/// Number of Boolean wires allocated per public input (`b_0..b_252` + `s_0..s_252`).
pub const PUBLIC_INPUT_STRIDE: usize = 2 * PUBLIC_INPUT_BITS; // 506

/// `BLS12-377` optimal Ate loop parameter `X = 0x8508c00000000001` (`64` bits).
pub const BLS12_377_ATE_X: u64 = 0x8508_c000_0000_0001;

/// Number of doubling steps in the `BLS12-377` optimal Ate Miller loop (`bit_len(X) - 1 = 63`).
pub const BLS12_377_MILLER_STEPS: usize = 63;

/// `u^((q - 1) / 3)` in `Fq` (`PSI_X` for `G2` Frobenius endomorphism `ψ`).
const PSI_X: Fq = MontFp!(
    "80949648264912719408558363140637477264845294720710499478137287262712535938301461879813459410946"
);

/// `u^((q - 1) / 2)` in `Fq` (`PSI_Y` for `G2` Frobenius endomorphism `ψ`).
const PSI_Y: Fq = MontFp!(
    "216465761340224619389371505802605247630151569547285782856803747159100223055385581585702401816380679166954762214499"
);

/// `k = (x - q)^{-1} mod M`, where `M = (q^4 - q^2 + 1) / r` (`1251` bits).
const FINAL_EXP_K_LIMBS: [u64; 20] = [
    0x2f8038bedf1d0485,
    0x237634d0310c407c,
    0xcca1056c787ac66d,
    0x32184cc42b66aa52,
    0x7055148b0c27f8c8,
    0x9812e83220613b76,
    0xb0330400bfe4e15e,
    0xb225cfda73b193c4,
    0xf29d520e8dbfd4d8,
    0x3f45047c6e0b8502,
    0x28b3ca3ccd7b505d,
    0x532f34efc95e3eaa,
    0x1d3134113a8eae41,
    0x8413ee64e595c562,
    0x9b0972047a4b35ea,
    0xba7ed19257d8c19d,
    0xfce8efee7659a89e,
    0x1963ae7079f00cd7,
    0xaff0ab8a923b5449,
    0x7fd71cec2,
];

/// Controls how Groth16 public inputs are constrained by the compiled `Relation<Bw6Fr>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicInputMode {
    /// Public inputs are pinned as constants inside the `Relation`, allowing
    /// `prepared_inputs` and its Miller loop factor to be pre-folded into `M_const`
    /// (`~3,688` gates / `~1.39M` vars for `L = 1`).
    Pinned,
    /// Public inputs are free canonical `< r` witnesses evaluated dynamically via
    /// a `w = 4` offset-point windowed `G1` MSM and a 3rd Miller-loop pair.
    Dynamic,
}

/// Metrics reported by the `BLS12-377` Groth16 verifier compiler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bls12_377Groth16Metrics {
    pub num_vars: usize,
    pub num_gates: usize,
    pub max_products_per_gate: usize,
    pub miller_loop_steps: usize,
    pub num_public_inputs: usize,
    pub mode: PublicInputMode,
    pub dynamic_public_inputs: bool,
}

fn pow2_377() -> &'static [Bw6Fr; FQ_BITS] {
    static POW2: OnceLock<[Bw6Fr; FQ_BITS]> = OnceLock::new();
    POW2.get_or_init(|| {
        let mut out = [Bw6Fr::zero(); FQ_BITS];
        let mut cur = Bw6Fr::one();
        for slot in &mut out {
            *slot = cur;
            cur.double_in_place();
        }
        out
    })
}

fn two_253_minus_r_bw6() -> Bw6Fr {
    // 2^253 mod q minus r (where r is BLS12-377's 253-bit scalar modulus, < 2^253)
    let mut pow253 = Bw6Fr::one();
    for _ in 0..PUBLIC_INPUT_BITS {
        pow253.double_in_place();
    }
    let r_in_fq = Bw6Fr::from_le_bytes_mod_order(&BlsFr::MODULUS.to_bytes_le());
    pow253 - r_in_fq
}

/// Overwrite the `253` public-input bit wires (`b_0..b_252`) of `input_idx` in an
/// already-built witness vector with arbitrary `253`-bit limbs (for adversarial
/// non-canonical `< r` testing).
pub fn overwrite_public_input_bits_in_witness(
    witness: &mut [Bw6Fr],
    input_idx: usize,
    val_limbs: [u64; 4],
) {
    let base = 1 + input_idx * PUBLIC_INPUT_STRIDE;
    for j in 0..PUBLIC_INPUT_BITS {
        let word = val_limbs[j / 64];
        let bit = ((word >> (j % 64)) & 1) == 1;
        witness[base + j] = if bit { Bw6Fr::one() } else { Bw6Fr::zero() };
    }
}

/// Calibrated `BW6-761` parameters (`Params::for_bw6_761_circuit`, `u = 64`, `n = 6_144`,
/// `ring_d = 64`, `k1 = 128`, `k2 = 24`, `mq = 11`, `wr = 11`, `g = 1_736_375_024_658_487`)
/// sized for `BLS12-377` Groth16 verification with `num_public_inputs` and `mode`.
pub fn bls12_377_groth16_params(num_public_inputs: usize, mode: PublicInputMode) -> Result<Params> {
    MillerLoopLayout::Forward.bls12_377_params(num_public_inputs, mode)
}

impl MillerLoopLayout {
    /// Size the BW6-761 profile for this circuit layout, preserving its spare capacity.
    pub fn bls12_377_params(
        self,
        num_public_inputs: usize,
        mode: PublicInputMode,
    ) -> Result<Params> {
        let (n_vars, gates_max) = match mode {
            PublicInputMode::Pinned => {
                let input_vars = num_public_inputs
                    .checked_mul(PUBLIC_INPUT_STRIDE)
                    .ok_or_else(|| PraxisError::InvalidParams("n_vars overflow".into()))?;
                let vars = 1_390_376usize
                    .checked_add(input_vars)
                    .ok_or_else(|| PraxisError::InvalidParams("n_vars overflow".into()))?;
                let input_gates = num_public_inputs
                    .checked_mul(2)
                    .ok_or_else(|| PraxisError::InvalidParams("gates_max overflow".into()))?;
                let gates = 3_686usize
                    .checked_add(input_gates)
                    .ok_or_else(|| PraxisError::InvalidParams("gates_max overflow".into()))?;
                let gates_rounded = gates
                    .checked_next_multiple_of(11)
                    .ok_or_else(|| PraxisError::InvalidParams("gates_max overflow".into()))?;
                (vars.max(1_400_000), gates_rounded.max(3_740))
            }
            PublicInputMode::Dynamic => {
                if num_public_inputs == 0 {
                    (1_400_000, 3_740)
                } else {
                    let per_input_vars = PUBLIC_INPUT_STRIDE + 63 * 2 + 382 * FQ_BITS; // 144_646
                    let per_input_gates = 1 + 63 * 8 + 4; // 509
                    let input_vars = num_public_inputs
                        .checked_mul(per_input_vars)
                        .ok_or_else(|| PraxisError::InvalidParams("n_vars overflow".into()))?;
                    let vars = 1_390_376usize
                        .checked_add(input_vars)
                        .and_then(|v| v.checked_add(2 * FQ_BITS + 828 * FQ_BITS + 8_192))
                        .ok_or_else(|| PraxisError::InvalidParams("n_vars overflow".into()))?;
                    let input_gates = num_public_inputs
                        .checked_mul(per_input_gates)
                        .ok_or_else(|| PraxisError::InvalidParams("gates_max overflow".into()))?;
                    let gates = 3_686usize
                        .checked_add(input_gates)
                        .and_then(|g| g.checked_add(2 + 828 + 22))
                        .ok_or_else(|| PraxisError::InvalidParams("gates_max overflow".into()))?;
                    let gates_rounded = gates
                        .checked_next_multiple_of(11)
                        .ok_or_else(|| PraxisError::InvalidParams("gates_max overflow".into()))?;
                    (vars, gates_rounded)
                }
            }
        };
        // Preserve the forward profile's spare capacity and keep wr | gates_max.
        let miller_updates = BLS12_377_MILLER_STEPS + BLS12_377_ATE_X.count_ones() as usize - 1;
        let removed_fq12 = match self {
            Self::Forward => 0,
            Self::Reciprocal => miller_updates,
            Self::CompactReciprocal => miller_updates + 1,
        };
        let removed = 12 * removed_fq12;
        Params::for_bw6_761_circuit(
            n_vars - FQ_BITS * removed,
            (gates_max - removed).next_multiple_of(11),
            64,
            6_144,
            64,
            128,
            24,
            11,
            11,
            1_736_375_024_658_487,
        )
    }
}

/// Compact `ForBw6761Circuit` parameters (`u = 64, n = 8, ring_d = 2, k1 = 2, k2 = 2, mq = 2, wr = 2, g = 5`)
/// for fast in-memory `ZCPX` v2 streaming witness-encryption tests.
pub fn bls12_377_groth16_params_compact_for_we_test(
    n_vars: usize,
    gates_max: usize,
) -> Result<Params> {
    let gates_even = gates_max.max(2).next_multiple_of(2);
    Params::for_bw6_761_circuit(n_vars.max(1), gates_even, 64, 8, 2, 2, 2, 2, 2, 5)
}

// ---------------------------------------------------------------------------
// Native FqVar / SymFq / SymFq2 / SymFq6 / SymFq12 over Relation<Bw6Fr>
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct FqVar {
    base_bit: usize,
    value: Bw6Fr,
}

impl FqVar {
    fn alloc(b: &mut BooleanRelationBuilder<Bw6Fr>, val: Bw6Fr) -> Self {
        let bits = val.into_bigint();
        let base_bit = b.num_vars() + 1;
        for j in 0..FQ_BITS {
            let word = bits.as_ref()[j / 64];
            let bit = ((word >> (j % 64)) & 1) == 1;
            let bv = b.alloc_bit(bit);
            debug_assert_eq!(bv.0, base_bit + j);
        }
        Self {
            base_bit,
            value: val,
        }
    }
}

#[derive(Clone, Debug)]
struct SymFq {
    terms: BTreeMap<usize, Bw6Fr>,
    const_val: Bw6Fr,
    value: Bw6Fr,
}

impl SymFq {
    fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
            const_val: Bw6Fr::zero(),
            value: Bw6Fr::zero(),
        }
    }

    fn one() -> Self {
        Self::constant(Bw6Fr::one())
    }

    fn constant(c: Bw6Fr) -> Self {
        Self {
            terms: BTreeMap::new(),
            const_val: c,
            value: c,
        }
    }

    fn from_var(v: FqVar) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(v.base_bit, Bw6Fr::one());
        Self {
            terms,
            const_val: Bw6Fr::zero(),
            value: v.value,
        }
    }

    fn alloc(b: &mut BooleanRelationBuilder<Bw6Fr>, val: Bw6Fr) -> Self {
        Self::from_var(FqVar::alloc(b, val))
    }

    fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (&k, &c) in &other.terms {
            let entry = terms.entry(k).or_insert_with(Bw6Fr::zero);
            *entry += c;
            if entry.is_zero() {
                terms.remove(&k);
            }
        }
        Self {
            terms,
            const_val: self.const_val + other.const_val,
            value: self.value + other.value,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (&k, &c) in &other.terms {
            let entry = terms.entry(k).or_insert_with(Bw6Fr::zero);
            *entry -= c;
            if entry.is_zero() {
                terms.remove(&k);
            }
        }
        Self {
            terms,
            const_val: self.const_val - other.const_val,
            value: self.value - other.value,
        }
    }

    fn neg(&self) -> Self {
        let terms = self.terms.iter().map(|(&k, &c)| (k, -c)).collect();
        Self {
            terms,
            const_val: -self.const_val,
            value: -self.value,
        }
    }

    fn double(&self) -> Self {
        self.scale(Bw6Fr::from(2u64))
    }

    fn scale(&self, k: Bw6Fr) -> Self {
        if k.is_zero() {
            return Self::zero();
        }
        let terms = self
            .terms
            .iter()
            .filter_map(|(&idx, &c)| {
                let p = c * k;
                if p.is_zero() { None } else { Some((idx, p)) }
            })
            .collect();
        Self {
            terms,
            const_val: self.const_val * k,
            value: self.value * k,
        }
    }

    fn to_sparse_form(&self) -> Vec<(usize, Bw6Fr)> {
        let pow2 = pow2_377();
        let mut form =
            Vec::with_capacity(usize::from(!self.const_val.is_zero()) + self.terms.len() * FQ_BITS);
        if !self.const_val.is_zero() {
            form.push((0, self.const_val));
        }
        for (&base_bit, &coeff) in &self.terms {
            if coeff.is_zero() {
                continue;
            }
            for (j, &p2) in pow2.iter().enumerate() {
                form.push((base_bit + j, coeff * p2));
            }
        }
        form
    }
}

/// Enforce `∑_i (left_i * right_i) + linear == 0` in 1 gate (`0` variables).
fn enforce_fq_bilinear_zero(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    prods: &[(&SymFq, &SymFq)],
    linear: &SymFq,
) {
    let mut g = Gate::empty();
    for (l, r) in prods {
        let lf = l.to_sparse_form();
        let rf = r.to_sparse_form();
        if !lf.is_empty() && !rf.is_empty() {
            g.add_product(lf, rf);
        }
    }
    // eval_residual = sum(L * R) - x[0] * linear_gate
    // To enforce sum(L * R) + linear == 0, set linear_gate = -linear.
    g.linear = linear.neg().to_sparse_form();
    b.push_gate(g);
}

/// Allocate `out` and enforce `out == ∑_i (left_i * right_i) + linear` in 1 gate (`377` vars).
fn alloc_fq_bilinear_eq(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    prods: &[(&SymFq, &SymFq)],
    linear: &SymFq,
    expected_val: Bw6Fr,
) -> SymFq {
    let out = SymFq::alloc(b, expected_val);
    let mut g = Gate::empty();
    for (l, r) in prods {
        let lf = l.to_sparse_form();
        let rf = r.to_sparse_form();
        if !lf.is_empty() && !rf.is_empty() {
            g.add_product(lf, rf);
        }
    }
    // eval_residual = sum(L * R) - x[0] * (out - linear) == 0 <=> out == sum(L * R) + linear.
    g.linear = out.sub(linear).to_sparse_form();
    b.push_gate(g);
    out
}

fn fq_mul(b: &mut BooleanRelationBuilder<Bw6Fr>, x: &SymFq, y: &SymFq) -> SymFq {
    alloc_fq_bilinear_eq(b, &[(x, y)], &SymFq::zero(), x.value * y.value)
}

fn fq_inv_witness(x: Bw6Fr, strict: bool) -> Result<Bw6Fr> {
    match x.inverse() {
        Some(inv) => Ok(inv),
        None => {
            if strict {
                Err(PraxisError::InvalidWitness(
                    "division by zero in BLS12-377 witness".into(),
                ))
            } else {
                Ok(Bw6Fr::one())
            }
        }
    }
}

fn enforce_fq_linear_zero(b: &mut BooleanRelationBuilder<Bw6Fr>, expr: &SymFq) {
    let mut g = Gate::empty();
    g.linear = expr.to_sparse_form();
    b.push_gate(g);
}

// ---------------------------------------------------------------------------
// SymFq2 = Fq[u] / (u^2 + 5)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SymFq2 {
    c0: SymFq,
    c1: SymFq,
}

impl SymFq2 {
    fn zero() -> Self {
        Self {
            c0: SymFq::zero(),
            c1: SymFq::zero(),
        }
    }

    fn one() -> Self {
        Self::constant(Fq2::one())
    }

    fn constant(v: Fq2) -> Self {
        Self {
            c0: SymFq::constant(v.c0),
            c1: SymFq::constant(v.c1),
        }
    }

    fn alloc(b: &mut BooleanRelationBuilder<Bw6Fr>, v: Fq2) -> Self {
        Self {
            c0: SymFq::alloc(b, v.c0),
            c1: SymFq::alloc(b, v.c1),
        }
    }

    fn value(&self) -> Fq2 {
        Fq2::new(self.c0.value, self.c1.value)
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            c0: self.c0.add(&other.c0),
            c1: self.c1.add(&other.c1),
        }
    }

    fn sub(&self, other: &Self) -> Self {
        Self {
            c0: self.c0.sub(&other.c0),
            c1: self.c1.sub(&other.c1),
        }
    }

    fn neg(&self) -> Self {
        Self {
            c0: self.c0.neg(),
            c1: self.c1.neg(),
        }
    }

    fn double(&self) -> Self {
        Self {
            c0: self.c0.double(),
            c1: self.c1.double(),
        }
    }

    fn scale_fq(&self, k: Bw6Fr) -> Self {
        Self {
            c0: self.c0.scale(k),
            c1: self.c1.scale(k),
        }
    }

    fn scale_const(&self, k: Fq2) -> Self {
        // (c0 + c1*u)(k0 + k1*u) = (c0*k0 - 5*c1*k1) + (c0*k1 + c1*k0)*u
        let m5_k1 = -Bw6Fr::from(5u64) * k.c1;
        Self {
            c0: self.c0.scale(k.c0).add(&self.c1.scale(m5_k1)),
            c1: self.c0.scale(k.c1).add(&self.c1.scale(k.c0)),
        }
    }

    fn mul_by_u(&self) -> Self {
        // (c0 + c1*u)*u = -5*c1 + c0*u
        Self {
            c0: self.c1.scale(-Bw6Fr::from(5u64)),
            c1: self.c0.clone(),
        }
    }

    fn frobenius_1(&self) -> Self {
        Self {
            c0: self.c0.clone(),
            c1: self.c1.neg(),
        }
    }

    fn frobenius(&self, power: usize) -> Self {
        if power.is_multiple_of(2) {
            self.clone()
        } else {
            self.frobenius_1()
        }
    }

    fn mul_sum(
        b: &mut BooleanRelationBuilder<Bw6Fr>,
        pairs: &[(&SymFq2, &SymFq2)],
        linear: &SymFq2,
    ) -> Self {
        let mut expected = linear.value();
        for (x, y) in pairs {
            expected += x.value() * y.value();
        }
        let m5 = -Bw6Fr::from(5u64);
        let mut scaled_c1_rhs = Vec::with_capacity(pairs.len());
        for (_, y) in pairs {
            scaled_c1_rhs.push(y.c1.scale(m5));
        }

        let mut prods0: Vec<(&SymFq, &SymFq)> = Vec::with_capacity(2 * pairs.len());
        let mut prods1: Vec<(&SymFq, &SymFq)> = Vec::with_capacity(2 * pairs.len());
        for (idx, (x, y)) in pairs.iter().enumerate() {
            prods0.push((&x.c0, &y.c0));
            prods0.push((&x.c1, &scaled_c1_rhs[idx]));
            prods1.push((&x.c0, &y.c1));
            prods1.push((&x.c1, &y.c0));
        }

        Self {
            c0: alloc_fq_bilinear_eq(b, &prods0, &linear.c0, expected.c0),
            c1: alloc_fq_bilinear_eq(b, &prods1, &linear.c1, expected.c1),
        }
    }

    fn enforce_mul_sum_zero(
        b: &mut BooleanRelationBuilder<Bw6Fr>,
        pairs: &[(&SymFq2, &SymFq2)],
        linear: &SymFq2,
    ) {
        let m5 = -Bw6Fr::from(5u64);
        let mut scaled_c1_rhs = Vec::with_capacity(pairs.len());
        for (_, y) in pairs {
            scaled_c1_rhs.push(y.c1.scale(m5));
        }
        let mut prods0: Vec<(&SymFq, &SymFq)> = Vec::with_capacity(2 * pairs.len());
        let mut prods1: Vec<(&SymFq, &SymFq)> = Vec::with_capacity(2 * pairs.len());
        for (idx, (x, y)) in pairs.iter().enumerate() {
            prods0.push((&x.c0, &y.c0));
            prods0.push((&x.c1, &scaled_c1_rhs[idx]));
            prods1.push((&x.c0, &y.c1));
            prods1.push((&x.c1, &y.c0));
        }
        enforce_fq_bilinear_zero(b, &prods0, &linear.c0);
        enforce_fq_bilinear_zero(b, &prods1, &linear.c1);
    }

    fn mul(&self, b: &mut BooleanRelationBuilder<Bw6Fr>, other: &Self) -> Self {
        Self::mul_sum(b, &[(self, other)], &Self::zero())
    }

    fn square(&self, b: &mut BooleanRelationBuilder<Bw6Fr>) -> Self {
        self.mul(b, self)
    }

    fn enforce_eq_zero(b: &mut BooleanRelationBuilder<Bw6Fr>, expr: &Self) {
        enforce_fq_linear_zero(b, &expr.c0);
        enforce_fq_linear_zero(b, &expr.c1);
    }
}

// ---------------------------------------------------------------------------
// SymFq6 = Fq2[v] / (v^3 - u) & SymFq12 = Fq6[w] / (w^2 - v)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SymFq6 {
    c0: SymFq2,
    c1: SymFq2,
    c2: SymFq2,
}

impl SymFq6 {
    fn alloc(b: &mut BooleanRelationBuilder<Bw6Fr>, v: Fq6) -> Self {
        Self {
            c0: SymFq2::alloc(b, v.c0),
            c1: SymFq2::alloc(b, v.c1),
            c2: SymFq2::alloc(b, v.c2),
        }
    }

    fn value(&self) -> Fq6 {
        Fq6::new(self.c0.value(), self.c1.value(), self.c2.value())
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            c0: self.c0.add(&other.c0),
            c1: self.c1.add(&other.c1),
            c2: self.c2.add(&other.c2),
        }
    }

    fn scale_const(&self, k: Fq6) -> Self {
        // (a0 + a1*v + a2*v^2)(k0 + k1*v + k2*v^2)
        // c0 = a0*k0 + u*(a1*k2 + a2*k1)
        // c1 = a0*k1 + a1*k0 + u*(a2*k2)
        // c2 = a0*k2 + a1*k1 + a2*k0
        Self {
            c0: self
                .c0
                .scale_const(k.c0)
                .add(&self.c1.scale_const(k.c2).mul_by_u())
                .add(&self.c2.scale_const(k.c1).mul_by_u()),
            c1: self
                .c0
                .scale_const(k.c1)
                .add(&self.c1.scale_const(k.c0))
                .add(&self.c2.scale_const(k.c2).mul_by_u()),
            c2: self
                .c0
                .scale_const(k.c2)
                .add(&self.c1.scale_const(k.c1))
                .add(&self.c2.scale_const(k.c0)),
        }
    }

    fn frobenius(&self, power: usize) -> Self {
        let p = power % 6;
        let f1 = Fq6Config::FROBENIUS_COEFF_FP6_C1[p];
        let f2 = Fq6Config::FROBENIUS_COEFF_FP6_C2[p];
        debug_assert!(f1.c1.is_zero() && f2.c1.is_zero());
        Self {
            c0: self.c0.frobenius(power),
            c1: self.c1.frobenius(power).scale_fq(f1.c0),
            c2: self.c2.frobenius(power).scale_fq(f2.c0),
        }
    }
}

#[derive(Clone, Debug)]
struct SymFq12 {
    c0: SymFq6,
    c1: SymFq6,
}

#[derive(Clone, Copy)]
enum MillerProduct<'a> {
    Square(&'a SymFq12),
    Mul(&'a SymFq12, &'a SymFq12),
}

impl<'a> MillerProduct<'a> {
    fn factors(self) -> (&'a SymFq12, &'a SymFq12) {
        match self {
            Self::Square(x) => (x, x),
            Self::Mul(x, y) => (x, y),
        }
    }

    fn add_to(self, gates: &mut [Gate<Bw6Fr>; 12], sign: Bw6Fr) {
        let (x, y) = self.factors();
        let a = x.power_basis();
        let b = y.power_basis().map(SymFq::to_sparse_form);
        let neg_five = -Bw6Fr::from(5u64);
        let square = matches!(self, Self::Square(_));
        for (i, left) in a.into_iter().enumerate() {
            for (j, right) in b.iter().enumerate().skip(if square { i } else { 0 }) {
                let degree = i + j;
                let mut coeff = if degree >= 12 { sign * neg_five } else { sign };
                if square && i != j {
                    coeff.double_in_place();
                }
                if !right.is_empty() {
                    let left_form = left.scale(coeff).to_sparse_form();
                    if !left_form.is_empty() {
                        gates[degree % 12].add_product(left_form, right.clone());
                    }
                }
            }
        }
    }

    // c * c_inv = 1 makes the numerator a unit at every step, so out * line = product fixes out.
    fn div_by_line(
        self,
        b: &mut BooleanRelationBuilder<Bw6Fr>,
        line: &SymFq12,
        strict: bool,
    ) -> Result<SymFq12> {
        let (x, y) = self.factors();
        let value = match line.value().inverse() {
            Some(inv) => x.value() * y.value() * inv,
            None if strict => {
                return Err(PraxisError::InvalidWitness(
                    "zero Miller line product".into(),
                ));
            }
            None => Fq12::zero(),
        };
        let out = SymFq12::alloc(b, value);
        let mut gates = std::array::from_fn(|_| Gate::empty());
        MillerProduct::Mul(&out, line).add_to(&mut gates, Bw6Fr::one());
        self.add_to(&mut gates, -Bw6Fr::one());
        for gate in gates {
            b.push_gate(gate);
        }
        Ok(out)
    }
}

impl SymFq12 {
    fn alloc(b: &mut BooleanRelationBuilder<Bw6Fr>, v: Fq12) -> Self {
        Self {
            c0: SymFq6::alloc(b, v.c0),
            c1: SymFq6::alloc(b, v.c1),
        }
    }

    fn value(&self) -> Fq12 {
        Fq12::new(self.c0.value(), self.c1.value())
    }

    fn scale_const(&self, k: Fq12) -> Self {
        // (a0 + a1*w)(k0 + k1*w) = (a0*k0 + v*(a1*k1)) + (a0*k1 + a1*k0)*w
        let a1k1 = self.c1.scale_const(k.c1);
        let v_a1k1 = SymFq6 {
            c0: a1k1.c2.mul_by_u(),
            c1: a1k1.c0,
            c2: a1k1.c1,
        };
        Self {
            c0: self.c0.scale_const(k.c0).add(&v_a1k1),
            c1: self.c0.scale_const(k.c1).add(&self.c1.scale_const(k.c0)),
        }
    }

    fn frobenius(&self, power: usize) -> Self {
        let p = power % 12;
        let f1 = Fq12Config::FROBENIUS_COEFF_FP12_C1[p];
        debug_assert!(f1.c1.is_zero());
        let c1f = self.c1.frobenius(power);
        Self {
            c0: self.c0.frobenius(power),
            c1: SymFq6 {
                c0: c1f.c0.scale_fq(f1.c0),
                c1: c1f.c1.scale_fq(f1.c0),
                c2: c1f.c2.scale_fq(f1.c0),
            },
        }
    }

    // In the BLS12-377 tower w² = v, v³ = u and u² = -5.
    // These are the coefficients of the degree-11 polynomial in w.
    fn power_basis(&self) -> [&SymFq; 12] {
        let [a, b, c, d, e, f] = [
            &self.c0.c0,
            &self.c1.c0,
            &self.c0.c1,
            &self.c1.c1,
            &self.c0.c2,
            &self.c1.c2,
        ];
        [
            &a.c0, &b.c0, &c.c0, &d.c0, &e.c0, &f.c0, &a.c1, &b.c1, &c.c1, &d.c1, &e.c1, &f.c1,
        ]
    }

    /// Full `Fq12` multiplication (`<= 12` `Fq` products per output coordinate -> `12` gates, `12` `FqVar`s).
    fn mul(&self, b: &mut BooleanRelationBuilder<Bw6Fr>, other: &Self) -> Self {
        let a = &self.c0;
        let x = &self.c1;
        let c = &other.c0;
        let y = &other.c1;

        let x1_u = x.c1.mul_by_u();
        let x2_u = x.c2.mul_by_u();
        let a1_u = a.c1.mul_by_u();
        let a2_u = a.c2.mul_by_u();

        // c0 = A*C + v*(X*Y)
        // (X*Y).c0 = x0*y0 + u*(x1*y2 + x2*y1)
        // (X*Y).c1 = x0*y1 + x1*y0 + u*x2*y2
        // (X*Y).c2 = x0*y2 + x1*y1 + x2*y0
        // v*(X*Y) = (u*(X*Y).c2, (X*Y).c0, (X*Y).c1)
        let z00 = SymFq2::mul_sum(
            b,
            &[
                (&a.c0, &c.c0),
                (&a1_u, &c.c2),
                (&a2_u, &c.c1),
                (&x.c0.mul_by_u(), &y.c2),
                (&x1_u, &y.c1),
                (&x2_u, &y.c0),
            ],
            &SymFq2::zero(),
        );
        let z01 = SymFq2::mul_sum(
            b,
            &[
                (&a.c0, &c.c1),
                (&a.c1, &c.c0),
                (&a2_u, &c.c2),
                (&x.c0, &y.c0),
                (&x1_u, &y.c2),
                (&x2_u, &y.c1),
            ],
            &SymFq2::zero(),
        );
        let z02 = SymFq2::mul_sum(
            b,
            &[
                (&a.c0, &c.c2),
                (&a.c1, &c.c1),
                (&a.c2, &c.c0),
                (&x.c0, &y.c1),
                (&x.c1, &y.c0),
                (&x2_u, &y.c2),
            ],
            &SymFq2::zero(),
        );

        // c1 = A*Y + X*C
        let z10 = SymFq2::mul_sum(
            b,
            &[
                (&a.c0, &y.c0),
                (&a1_u, &y.c2),
                (&a2_u, &y.c1),
                (&x.c0, &c.c0),
                (&x1_u, &c.c2),
                (&x2_u, &c.c1),
            ],
            &SymFq2::zero(),
        );
        let z11 = SymFq2::mul_sum(
            b,
            &[
                (&a.c0, &y.c1),
                (&a.c1, &y.c0),
                (&a2_u, &y.c2),
                (&x.c0, &c.c1),
                (&x.c1, &c.c0),
                (&x2_u, &c.c2),
            ],
            &SymFq2::zero(),
        );
        let z12 = SymFq2::mul_sum(
            b,
            &[
                (&a.c0, &y.c2),
                (&a.c1, &y.c1),
                (&a.c2, &y.c0),
                (&x.c0, &c.c2),
                (&x.c1, &c.c1),
                (&x.c2, &c.c0),
            ],
            &SymFq2::zero(),
        );

        Self {
            c0: SymFq6 {
                c0: z00,
                c1: z01,
                c2: z02,
            },
            c1: SymFq6 {
                c0: z10,
                c1: z11,
                c2: z12,
            },
        }
    }

    fn square(&self, b: &mut BooleanRelationBuilder<Bw6Fr>) -> Self {
        self.mul(b, self)
    }

    /// Multiply by a sparse unit-`c0` `034` element `1 + c3*w + c4*v*w` (`12` gates, `12` `FqVar`s).
    fn mul_by_unit_034(
        &self,
        b: &mut BooleanRelationBuilder<Bw6Fr>,
        c3: &SymFq2,
        c4: &SymFq2,
    ) -> Self {
        // l = 1 + (c3 + c4*v)*w
        // z0 = a + v * (x * (c3 + c4*v))
        //    = a + (u*(x1*c4 + x2*c3), x0*c3 + u*x2*c4, x0*c4 + x1*c3)
        // z1 = x + a * (c3 + c4*v)
        //    = x + (a0*c3 + u*a2*c4, a0*c4 + a1*c3, a1*c4 + a2*c3)
        let a = &self.c0;
        let x = &self.c1;
        let x1_u = x.c1.mul_by_u();
        let x2_u = x.c2.mul_by_u();
        let a2_u = a.c2.mul_by_u();

        let z00 = SymFq2::mul_sum(b, &[(&x1_u, c4), (&x2_u, c3)], &a.c0);
        let z01 = SymFq2::mul_sum(b, &[(&x.c0, c3), (&x2_u, c4)], &a.c1);
        let z02 = SymFq2::mul_sum(b, &[(&x.c0, c4), (&x.c1, c3)], &a.c2);

        let z10 = SymFq2::mul_sum(b, &[(&a.c0, c3), (&a2_u, c4)], &x.c0);
        let z11 = SymFq2::mul_sum(b, &[(&a.c0, c4), (&a.c1, c3)], &x.c1);
        let z12 = SymFq2::mul_sum(b, &[(&a.c1, c4), (&a.c2, c3)], &x.c2);

        Self {
            c0: SymFq6 {
                c0: z00,
                c1: z01,
                c2: z02,
            },
            c1: SymFq6 {
                c0: z10,
                c1: z11,
                c2: z12,
            },
        }
    }

    /// Enforce `self * other == 1` in `Fq12` (`12` gates, `0` variables).
    fn enforce_mul_eq_one(&self, b: &mut BooleanRelationBuilder<Bw6Fr>, other: &Self) {
        let a = &self.c0;
        let x = &self.c1;
        let c = &other.c0;
        let y = &other.c1;

        let x1_u = x.c1.mul_by_u();
        let x2_u = x.c2.mul_by_u();
        let a1_u = a.c1.mul_by_u();
        let a2_u = a.c2.mul_by_u();
        let neg_one = SymFq2::constant(-Fq2::one());

        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &c.c0),
                (&a1_u, &c.c2),
                (&a2_u, &c.c1),
                (&x.c0.mul_by_u(), &y.c2),
                (&x1_u, &y.c1),
                (&x2_u, &y.c0),
            ],
            &neg_one,
        );
        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &c.c1),
                (&a.c1, &c.c0),
                (&a2_u, &c.c2),
                (&x.c0, &y.c0),
                (&x1_u, &y.c2),
                (&x2_u, &y.c1),
            ],
            &SymFq2::zero(),
        );
        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &c.c2),
                (&a.c1, &c.c1),
                (&a.c2, &c.c0),
                (&x.c0, &y.c1),
                (&x.c1, &y.c0),
                (&x2_u, &y.c2),
            ],
            &SymFq2::zero(),
        );
        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &y.c0),
                (&a1_u, &y.c2),
                (&a2_u, &y.c1),
                (&x.c0, &c.c0),
                (&x1_u, &c.c2),
                (&x2_u, &c.c1),
            ],
            &SymFq2::zero(),
        );
        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &y.c1),
                (&a.c1, &y.c0),
                (&a2_u, &y.c2),
                (&x.c0, &c.c1),
                (&x.c1, &c.c0),
                (&x2_u, &c.c2),
            ],
            &SymFq2::zero(),
        );
        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &y.c2),
                (&a.c1, &y.c1),
                (&a.c2, &y.c0),
                (&x.c0, &c.c2),
                (&x.c1, &c.c1),
                (&x.c2, &c.c0),
            ],
            &SymFq2::zero(),
        );
    }

    /// Enforce `(self * other).c1 == 0` (`6` gates, `0` variables).
    fn enforce_mul_c1_zero(&self, b: &mut BooleanRelationBuilder<Bw6Fr>, other: &Self) {
        let a = &self.c0;
        let x = &self.c1;
        let c = &other.c0;
        let y = &other.c1;

        let x1_u = x.c1.mul_by_u();
        let x2_u = x.c2.mul_by_u();
        let a1_u = a.c1.mul_by_u();
        let a2_u = a.c2.mul_by_u();

        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &y.c0),
                (&a1_u, &y.c2),
                (&a2_u, &y.c1),
                (&x.c0, &c.c0),
                (&x1_u, &c.c2),
                (&x2_u, &c.c1),
            ],
            &SymFq2::zero(),
        );
        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &y.c1),
                (&a.c1, &y.c0),
                (&a2_u, &y.c2),
                (&x.c0, &c.c1),
                (&x.c1, &c.c0),
                (&x2_u, &c.c2),
            ],
            &SymFq2::zero(),
        );
        SymFq2::enforce_mul_sum_zero(
            b,
            &[
                (&a.c0, &y.c2),
                (&a.c1, &y.c1),
                (&a.c2, &y.c0),
                (&x.c0, &c.c2),
                (&x.c1, &c.c1),
                (&x.c2, &c.c0),
            ],
            &SymFq2::zero(),
        );
    }
}

// ---------------------------------------------------------------------------
// Curve & Pairing Primitives (G1, G2, Precomputed Constant Lines, Scaled ML)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SymG1 {
    x: SymFq,
    y: SymFq,
}

#[derive(Clone, Debug)]
struct SymG2 {
    x: SymFq2,
    y: SymFq2,
}

#[derive(Clone, Copy, Debug)]
struct Unit034LineConst {
    lambda: Fq2,
    mu: Fq2,
}

#[derive(Clone, Debug)]
struct PrecomputedG2Lines {
    dbl_lines: Vec<Unit034LineConst>,
    add_lines: Vec<Unit034LineConst>,
}

fn affine_double_g2_line(t: G2Affine) -> (G2Affine, Unit034LineConst) {
    let (xt, yt) = t.xy().expect("G2 point cannot be infinity");
    let three_xt2 = Fq2::new(
        xt.square().c0 * Fq::from(3u64),
        xt.square().c1 * Fq::from(3u64),
    );
    let lambda = three_xt2 / yt.double();
    let x3 = lambda.square() - xt.double();
    let y3 = lambda * (xt - x3) - yt;
    let mu = lambda * xt - yt;
    (
        G2Affine::new_unchecked(x3, y3),
        Unit034LineConst { lambda, mu },
    )
}

fn affine_add_g2_line(t: G2Affine, q: G2Affine) -> Result<(G2Affine, Unit034LineConst)> {
    let (xt, yt) = t
        .xy()
        .ok_or_else(|| PraxisError::InvalidWitness("G2 T is infinity".into()))?;
    let (xq, yq) = q
        .xy()
        .ok_or_else(|| PraxisError::InvalidWitness("G2 Q is infinity".into()))?;
    let dx = xt - xq;
    let dx_inv = dx
        .inverse()
        .ok_or_else(|| PraxisError::InvalidWitness("G2 add dx == 0".into()))?;
    let lambda = (yt - yq) * dx_inv;
    let x3 = lambda.square() - xt - xq;
    let y3 = lambda * (xt - x3) - yt;
    let mu = lambda * xq - yq;
    Ok((
        G2Affine::new_unchecked(x3, y3),
        Unit034LineConst { lambda, mu },
    ))
}

fn precompute_g2_lines(q: G2Affine) -> Result<PrecomputedG2Lines> {
    let mut t = q;
    let mut dbl_lines = Vec::with_capacity(BLS12_377_MILLER_STEPS);
    let mut add_lines = Vec::with_capacity(6);
    for bit in BitIteratorBE::without_leading_zeros(&[BLS12_377_ATE_X]).skip(1) {
        let (t2, ld) = affine_double_g2_line(t);
        t = t2;
        dbl_lines.push(ld);
        if bit {
            let (t3, la) = affine_add_g2_line(t, q)?;
            t = t3;
            add_lines.push(la);
        }
    }
    Ok(PrecomputedG2Lines {
        dbl_lines,
        add_lines,
    })
}

fn eval_unit_034_const(line: Unit034LineConst, x_div_y: Bw6Fr, inv_y: Bw6Fr) -> (Fq2, Fq2) {
    let c3 = Fq2::new(-line.lambda.c0 * x_div_y, -line.lambda.c1 * x_div_y);
    let c4 = Fq2::new(line.mu.c0 * inv_y, line.mu.c1 * inv_y);
    (c3, c4)
}

fn mul_fq12_by_unit_034(f: Fq12, c3: Fq2, c4: Fq2) -> Fq12 {
    let mut out = f;
    out.mul_by_034(&Fq2::one(), &c3, &c4);
    out
}

fn mul_unit_034_pair(a3: Fq2, a4: Fq2, b3: Fq2, b4: Fq2) -> Fq12 {
    let mut c00 = a4 * b4;
    Fq6Config::mul_fp2_by_nonresidue_in_place(&mut c00);
    c00 += Fq2::one();
    let c01 = a3 * b3;
    let c02 = a3 * b4 + a4 * b3;
    Fq12::new(
        Fq6::new(c00, c01, c02),
        Fq6::new(a3 + b3, a4 + b4, Fq2::zero()),
    )
}

/// Allocate `x, y` for `G1Affine`, enforce `y^2 == x^3 + 1` and `y * inv_y == 1`, and compute
/// `x_div_y = x * inv_y`.
fn alloc_and_check_g1(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    pt: G1Affine,
    strict: bool,
) -> Result<(SymG1, SymFq, SymFq)> {
    let (px, py) = pt.xy().unwrap_or((Bw6Fr::zero(), Bw6Fr::zero()));
    let x = SymFq::alloc(b, px);
    let y = SymFq::alloc(b, py);
    // x_sq = x^2
    let x_sq = fq_mul(b, &x, &x);
    // x_sq * x - y * y + 1 == 0
    let neg_y = y.neg();
    enforce_fq_bilinear_zero(b, &[(&x_sq, &x), (&y, &neg_y)], &SymFq::one());

    let inv_y_val = fq_inv_witness(py, strict)?;
    let inv_y = SymFq::alloc(b, inv_y_val);
    enforce_fq_bilinear_zero(b, &[(&y, &inv_y)], &SymFq::constant(-Bw6Fr::one()));

    let x_div_y = fq_mul(b, &x, &inv_y);
    Ok((SymG1 { x, y }, inv_y, x_div_y))
}

/// Allocate `x, y` for `G2Affine` and enforce `y^2 == x^3 + COEFF_B`.
fn alloc_and_check_g2(b: &mut BooleanRelationBuilder<Bw6Fr>, pt: G2Affine) -> SymG2 {
    let (qx, qy) = pt.xy().unwrap_or((Fq2::zero(), Fq2::zero()));
    let x = SymFq2::alloc(b, qx);
    let y = SymFq2::alloc(b, qy);
    let x_sq = x.square(b);
    let neg_y = y.neg();
    SymFq2::enforce_mul_sum_zero(
        b,
        &[(&x_sq, &x), (&y, &neg_y)],
        &SymFq2::constant(g2::Config::COEFF_B),
    );
    SymG2 { x, y }
}

fn g1_double(b: &mut BooleanRelationBuilder<Bw6Fr>, t: &SymG1, strict: bool) -> Result<SymG1> {
    let two_yt_inv = fq_inv_witness(t.y.value.double(), strict)?;
    let lam_val = t.x.value.square() * Bw6Fr::from(3u64) * two_yt_inv;
    let lam = SymFq::alloc(b, lam_val);
    // 2 * y_T * lam - 3 * x_T^2 == 0
    let two_y = t.y.double();
    let neg_three_x = t.x.scale(-Bw6Fr::from(3u64));
    enforce_fq_bilinear_zero(b, &[(&two_y, &lam), (&neg_three_x, &t.x)], &SymFq::zero());

    let x3_val = lam_val.square() - t.x.value.double();
    let x3 = SymFq::alloc(b, x3_val);
    // lam^2 - 2 * x_T - x3 == 0
    enforce_fq_bilinear_zero(b, &[(&lam, &lam)], &t.x.double().add(&x3).neg());

    let y3_val = lam_val * (t.x.value - x3_val) - t.y.value;
    let y3 = SymFq::alloc(b, y3_val);
    // lam * (x_T - x3) - y_T - y3 == 0
    let dx = t.x.sub(&x3);
    enforce_fq_bilinear_zero(b, &[(&lam, &dx)], &t.y.add(&y3).neg());

    Ok(SymG1 { x: x3, y: y3 })
}

fn g1_add(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    t: &SymG1,
    q: &SymG1,
    strict: bool,
) -> Result<SymG1> {
    let dx_val = t.x.value - q.x.value;
    let dx_inv_val = fq_inv_witness(dx_val, strict)?;
    let dx_inv = SymFq::alloc(b, dx_inv_val);
    let dx = t.x.sub(&q.x);
    // dx * dx_inv == 1
    enforce_fq_bilinear_zero(b, &[(&dx, &dx_inv)], &SymFq::constant(-Bw6Fr::one()));

    let dy = t.y.sub(&q.y);
    let lam_val = dy.value * dx_inv_val;
    let lam = SymFq::alloc(b, lam_val);
    // lam * (x_T - x_Q) - (y_T - y_Q) == 0
    enforce_fq_bilinear_zero(b, &[(&lam, &dx)], &dy.neg());

    let x3_val = lam_val.square() - t.x.value - q.x.value;
    let x3 = SymFq::alloc(b, x3_val);
    // lam^2 - x_T - x_Q - x3 == 0
    enforce_fq_bilinear_zero(b, &[(&lam, &lam)], &t.x.add(&q.x).add(&x3).neg());

    let y3_val = lam_val * (t.x.value - x3_val) - t.y.value;
    let y3 = SymFq::alloc(b, y3_val);
    // lam * (x_T - x3) - y_T - y3 == 0
    let dx3 = t.x.sub(&x3);
    enforce_fq_bilinear_zero(b, &[(&lam, &dx3)], &t.y.add(&y3).neg());

    Ok(SymG1 { x: x3, y: y3 })
}

fn g1_mul_by_x(b: &mut BooleanRelationBuilder<Bw6Fr>, p: &SymG1, strict: bool) -> Result<SymG1> {
    let mut t = p.clone();
    for bit in BitIteratorBE::without_leading_zeros(&[BLS12_377_ATE_X]).skip(1) {
        t = g1_double(b, &t, strict)?;
        if bit {
            t = g1_add(b, &t, p, strict)?;
        }
    }
    Ok(t)
}

/// Enforce `[x^2] P + phi(P) == O`, i.e., `[x]([x] P) == -phi(P)`.
fn enforce_g1_subgroup(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    p: &SymG1,
    strict: bool,
) -> Result<()> {
    let q = g1_mul_by_x(b, p, strict)?;
    let r = g1_mul_by_x(b, &q, strict)?;
    let beta_g1 = g1::Config::ENDO_COEFFS[0];
    // r.x == beta * p.x, r.y == -p.y
    enforce_fq_linear_zero(b, &r.x.sub(&p.x.scale(beta_g1)));
    enforce_fq_linear_zero(b, &r.y.add(&p.y));
    Ok(())
}

fn g2_double(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    t: &SymG2,
    strict: bool,
) -> Result<(SymG2, SymFq2)> {
    let two_y_val = t.y.value().double();
    let two_y_inv = match two_y_val.inverse() {
        Some(v) => v,
        None => {
            if strict {
                return Err(PraxisError::InvalidWitness("G2 double 2*y == 0".into()));
            }
            Fq2::one()
        }
    };
    let xsq = t.x.value().square();
    let lam_val = Fq2::new(xsq.c0 * Fq::from(3u64), xsq.c1 * Fq::from(3u64)) * two_y_inv;
    let lam = SymFq2::alloc(b, lam_val);
    let two_y = t.y.double();
    let neg_three_x = t.x.scale_fq(-Bw6Fr::from(3u64));
    SymFq2::enforce_mul_sum_zero(b, &[(&two_y, &lam), (&neg_three_x, &t.x)], &SymFq2::zero());

    let x3_val = lam_val.square() - t.x.value().double();
    let x3 = SymFq2::alloc(b, x3_val);
    SymFq2::enforce_mul_sum_zero(b, &[(&lam, &lam)], &t.x.double().add(&x3).neg());

    let y3_val = lam_val * (t.x.value() - x3_val) - t.y.value();
    let y3 = SymFq2::alloc(b, y3_val);
    let dx = t.x.sub(&x3);
    SymFq2::enforce_mul_sum_zero(b, &[(&lam, &dx)], &t.y.add(&y3).neg());

    Ok((SymG2 { x: x3, y: y3 }, lam))
}

fn g2_add(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    t: &SymG2,
    q: &SymG2,
    strict: bool,
) -> Result<(SymG2, SymFq2)> {
    let dx = t.x.sub(&q.x);
    let dx_val = dx.value();
    let dx_inv_val = match dx_val.inverse() {
        Some(v) => v,
        None => {
            if strict {
                return Err(PraxisError::InvalidWitness("G2 add dx == 0".into()));
            }
            Fq2::one()
        }
    };
    let dx_inv = SymFq2::alloc(b, dx_inv_val);
    SymFq2::enforce_mul_sum_zero(b, &[(&dx, &dx_inv)], &SymFq2::constant(-Fq2::one()));

    let dy = t.y.sub(&q.y);
    let lam_val = dy.value() * dx_inv_val;
    let lam = SymFq2::alloc(b, lam_val);
    SymFq2::enforce_mul_sum_zero(b, &[(&lam, &dx)], &dy.neg());

    let x3_val = lam_val.square() - t.x.value() - q.x.value();
    let x3 = SymFq2::alloc(b, x3_val);
    SymFq2::enforce_mul_sum_zero(b, &[(&lam, &lam)], &t.x.add(&q.x).add(&x3).neg());

    let y3_val = lam_val * (t.x.value() - x3_val) - t.y.value();
    let y3 = SymFq2::alloc(b, y3_val);
    let dx3 = t.x.sub(&x3);
    SymFq2::enforce_mul_sum_zero(b, &[(&lam, &dx3)], &t.y.add(&y3).neg());

    Ok((SymG2 { x: x3, y: y3 }, lam))
}

/// Evaluate unit-`c0` `034` line for witness `G2` point `T_old` (`c3 = -lam * xA_div_yA`, `c4 * yA == lam * xT_old - yT_old`).
fn eval_witness_line_unit034(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    lam: &SymFq2,
    t_old: &SymG2,
    x_a_div_y_a: &SymFq,
    y_a: &SymFq,
    inv_y_a: Bw6Fr,
) -> (SymFq2, SymFq2) {
    let neg_lam = lam.neg();
    let c3 = SymFq2 {
        c0: fq_mul(b, &neg_lam.c0, x_a_div_y_a),
        c1: fq_mul(b, &neg_lam.c1, x_a_div_y_a),
    };
    let lam_xt_minus_yt_val = lam.value() * t_old.x.value() - t_old.y.value();
    let c4_val = Fq2::new(
        lam_xt_minus_yt_val.c0 * inv_y_a,
        lam_xt_minus_yt_val.c1 * inv_y_a,
    );
    let c4 = SymFq2::alloc(b, c4_val);
    // c4.c0 * y_A == lam.c0 * x_T.c0 - 5 * lam.c1 * x_T.c1 - y_T.c0
    // c4.c1 * y_A == lam.c0 * x_T.c1 + lam.c1 * x_T.c0 - y_T.c1
    let m5_lam_c1 = lam.c1.scale(-Bw6Fr::from(5u64));
    let neg_c4_c0 = c4.c0.neg();
    let neg_c4_c1 = c4.c1.neg();
    enforce_fq_bilinear_zero(
        b,
        &[
            (&lam.c0, &t_old.x.c0),
            (&m5_lam_c1, &t_old.x.c1),
            (&neg_c4_c0, y_a),
        ],
        &t_old.y.c0.neg(),
    );
    enforce_fq_bilinear_zero(
        b,
        &[
            (&lam.c0, &t_old.x.c1),
            (&lam.c1, &t_old.x.c0),
            (&neg_c4_c1, y_a),
        ],
        &t_old.y.c1.neg(),
    );
    (c3, c4)
}

/// Evaluate unit-`c0` `034` line for a constant precomputed `G2` line (`0` gates, `0` vars).
fn eval_const_line_unit034_linear(
    line: Unit034LineConst,
    x_div_y: &SymFq,
    inv_y: &SymFq,
) -> (SymFq2, SymFq2) {
    // c3 = -line.lambda * x_div_y, c4 = line.mu * inv_y
    let c3 = SymFq2 {
        c0: x_div_y.scale(-line.lambda.c0),
        c1: x_div_y.scale(-line.lambda.c1),
    };
    let c4 = SymFq2 {
        c0: inv_y.scale(line.mu.c0),
        c1: inv_y.scale(line.mu.c1),
    };
    (c3, c4)
}

/// Multiply two unit-`c0` `034` sparse lines `l_B' * l_D'` (`6` `FqVar`s, `6` gates).
fn mul_unit_034_pair_sym(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    a3: &SymFq2,
    a4: &SymFq2,
    b3: &SymFq2,
    b4: &SymFq2,
) -> SymFq12 {
    // c0.c0 = 1 + u * (a4 * b4)
    // c0.c1 = a3 * b3
    // c0.c2 = a3 * b4 + a4 * b3
    // c1.c0 = a3 + b3 (linear)
    // c1.c1 = a4 + b4 (linear)
    // c1.c2 = 0
    let a4_u = a4.mul_by_u();
    let c00 = SymFq2::mul_sum(b, &[(&a4_u, b4)], &SymFq2::one());
    let c01 = a3.mul(b, b3);
    let c02 = SymFq2::mul_sum(b, &[(a3, b4), (a4, b3)], &SymFq2::zero());
    SymFq12 {
        c0: SymFq6 {
            c0: c00,
            c1: c01,
            c2: c02,
        },
        c1: SymFq6 {
            c0: a3.add(b3),
            c1: a4.add(b4),
            c2: SymFq2::zero(),
        },
    }
}

/// Deterministic nothing-up-my-sleeve hash-to-`G1[r]` point for `Dynamic` MSM offsets.
fn hash_to_bls12_377_g1(domain: &[u8], idx: u64) -> G1Affine {
    let mut ctr: u64 = 0;
    loop {
        let mut h = blake3::Hasher::new();
        h.update(domain);
        h.update(&idx.to_le_bytes());
        h.update(&ctr.to_le_bytes());
        let mut out = [0u8; 48];
        h.finalize_xof().fill(&mut out);
        let x = Fq::from_le_bytes_mod_order(&out);
        if let Some(p) = SWAffine::<g1::Config>::get_point_from_x_unchecked(x, false) {
            let cleared = <g1::Config as SWCurveConfig>::clear_cofactor(&p);
            if !cleared.is_zero() && cleared.is_in_correct_subgroup_assuming_on_curve() {
                return G1Affine::from(cleared);
            }
        }
        ctr += 1;
    }
}

fn msm_start_offset() -> G1Affine {
    static START: OnceLock<G1Affine> = OnceLock::new();
    *START.get_or_init(|| hash_to_bls12_377_g1(b"PRAXIS_BLS12_377_MSM_START_V1", 0))
}

fn msm_window_offset(input_idx: usize, win_idx: usize) -> G1Affine {
    hash_to_bls12_377_g1(
        b"PRAXIS_BLS12_377_MSM_WIN_V1",
        (input_idx as u64) * 64 + (win_idx as u64),
    )
}

/// Compute `k = (x - q)^{-1} mod M` power of `f` (`f^k`).
fn pow_fq12_by_limbs(f: Fq12, limbs: &[u64]) -> Fq12 {
    let mut res = Fq12::one();
    for bit in BitIteratorBE::without_leading_zeros(limbs) {
        res.square_in_place();
        if bit {
            res *= f;
        }
    }
    res
}

// ---------------------------------------------------------------------------
// VK & Proof Validation + Native Scaled Pairing Computation
// ---------------------------------------------------------------------------

fn validate_vk(vk: &VerifyingKey<Bls12_377>, expected_num_inputs: usize) -> Result<()> {
    if vk.alpha_g1.is_zero()
        || !vk.alpha_g1.is_on_curve()
        || !vk.alpha_g1.is_in_correct_subgroup_assuming_on_curve()
    {
        return Err(PraxisError::InvalidWitness(
            "vk.alpha_g1 must be non-zero, on curve, and in G1[r]".into(),
        ));
    }
    for (name, pt) in [
        ("vk.beta_g2", vk.beta_g2),
        ("vk.gamma_g2", vk.gamma_g2),
        ("vk.delta_g2", vk.delta_g2),
    ] {
        if pt.is_zero() || !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::InvalidWitness(format!(
                "{name} must be non-zero, on curve, and in G2[r]"
            )));
        }
    }
    if vk.gamma_abc_g1.len() != expected_num_inputs + 1 {
        return Err(PraxisError::InvalidWitness(format!(
            "vk.gamma_abc_g1 len {} != public_inputs len {} + 1",
            vk.gamma_abc_g1.len(),
            expected_num_inputs
        )));
    }
    for (idx, pt) in vk.gamma_abc_g1.iter().enumerate() {
        if !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::InvalidWitness(format!(
                "vk.gamma_abc_g1[{idx}] is not in G1[r]"
            )));
        }
    }
    Ok(())
}

fn validate_proof_points(proof: &Proof<Bls12_377>) -> Result<()> {
    for (name, pt) in [("proof.a", proof.a), ("proof.c", proof.c)] {
        if pt.is_zero() || !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::InvalidWitness(format!(
                "{name} must be non-zero, on curve, and in G1[r]"
            )));
        }
    }
    if proof.b.is_zero()
        || !proof.b.is_on_curve()
        || !proof.b.is_in_correct_subgroup_assuming_on_curve()
    {
        return Err(PraxisError::InvalidWitness(
            "proof.b must be non-zero, on curve, and in G2[r]".into(),
        ));
    }
    Ok(())
}

/// Evaluate `M_const` and solve `c = F_scaled^k` so `F_scaled * c^{q - x}` has `E`-norm `1`.
struct NativeWitnessSolution {
    m_const: Fq12,
    c: Fq12,
    c_inv: Fq12,
    neg_gamma_lines: Option<PrecomputedG2Lines>,
    neg_delta_lines: PrecomputedG2Lines,
}

fn solve_native_witness_solution(
    vk: &VerifyingKey<Bls12_377>,
    pinned_inputs: &[BlsFr],
    proof: &Proof<Bls12_377>,
    claimed_inputs: &[BlsFr],
    mode: PublicInputMode,
    strict: bool,
) -> Result<NativeWitnessSolution> {
    let neg_delta: G2Affine = (-vk.delta_g2.into_group()).into_affine();
    let neg_gamma: G2Affine = (-vk.gamma_g2.into_group()).into_affine();
    let neg_delta_lines = precompute_g2_lines(neg_delta)?;

    let (m_const, acc_final, neg_gamma_lines) = match (mode, claimed_inputs.is_empty()) {
        (PublicInputMode::Pinned, _) | (PublicInputMode::Dynamic, true) => {
            let mut prep = vk.gamma_abc_g1[0].into_group();
            for (&xi, &gi) in pinned_inputs.iter().zip(vk.gamma_abc_g1.iter().skip(1)) {
                prep += gi.mul_bigint(xi.into_bigint());
            }
            let m = Bls12_377::multi_miller_loop(
                [
                    prep.into_affine(),
                    (-vk.alpha_g1.into_group()).into_affine(),
                ],
                [neg_gamma, vk.beta_g2],
            )
            .0;
            (m, None, None)
        }
        (PublicInputMode::Dynamic, false) => {
            let mut acc_proj = msm_start_offset().into_group();
            let mut o_total_proj = acc_proj;
            for (i, &xi) in claimed_inputs.iter().enumerate() {
                let g_i = vk.gamma_abc_g1[i + 1];
                let xi_bits = xi.into_bigint();
                // 63 4-bit windows (bits 0..252)
                for w in 0..63 {
                    let o_w = msm_window_offset(i, w);
                    o_total_proj += o_w.into_group();
                    let mut d = 0u64;
                    for b in 0..4 {
                        let bit_idx = 4 * w + b;
                        if ((xi_bits.as_ref()[bit_idx / 64] >> (bit_idx % 64)) & 1) == 1 {
                            d |= 1u64 << b;
                        }
                    }
                    let mut two_pow = BlsFr::one();
                    for _ in 0..(4 * w) {
                        two_pow.double_in_place();
                    }
                    let term = g_i.into_group() * (BlsFr::from(d) * two_pow);
                    acc_proj += o_w.into_group() + term;
                }
                // 1-bit window (bit 252)
                let o_63 = msm_window_offset(i, 63);
                o_total_proj += o_63.into_group();
                let top_bit = ((xi_bits.as_ref()[252 / 64] >> (252 % 64)) & 1) == 1;
                if top_bit {
                    let mut two_252 = BlsFr::one();
                    for _ in 0..252 {
                        two_252.double_in_place();
                    }
                    acc_proj += o_63.into_group() + g_i.into_group() * two_252;
                } else {
                    acc_proj += o_63.into_group();
                }
            }
            let acc_aff = acc_proj.into_affine();
            let neg_o_total = (-o_total_proj).into_affine();
            let m = Bls12_377::multi_miller_loop(
                [
                    vk.gamma_abc_g1[0],
                    neg_o_total,
                    (-vk.alpha_g1.into_group()).into_affine(),
                ],
                [neg_gamma, neg_gamma, vk.beta_g2],
            )
            .0;
            let ng_lines = precompute_g2_lines(neg_gamma)?;
            (m, Some(acc_aff), Some(ng_lines))
        }
    };

    // Run the exact scaled Miller loop in Rust to obtain F_scaled
    let f_scaled = if let Some((ax, ay)) = proof.a.xy()
        && let Some((cx, cy)) = proof.c.xy()
        && !proof.b.is_zero()
        && !ay.is_zero()
        && !cy.is_zero()
    {
        let inv_ya = ay.inverse().unwrap_or(Fq::one());
        let xa_div_ya = ax * inv_ya;
        let inv_yc = cy.inverse().unwrap_or(Fq::one());
        let xc_div_yc = cx * inv_yc;

        let acc_coords = acc_final.and_then(|pt| {
            let (px, py) = pt.xy()?;
            let inv_yp = py.inverse()?;
            Some((px * inv_yp, inv_yp))
        });

        let mut t_b = proof.b;
        let mut f_val = Fq12::one();
        let mut add_idx = 0usize;
        let mut ok = true;

        for (step_idx, bit) in BitIteratorBE::without_leading_zeros(&[BLS12_377_ATE_X])
            .skip(1)
            .enumerate()
        {
            f_val.square_in_place();
            let Some((_, yt)) = t_b.xy() else {
                ok = false;
                break;
            };
            if yt.is_zero() {
                ok = false;
                break;
            }
            let (t_b2, lb_dbl) = affine_double_g2_line(t_b);
            t_b = t_b2;
            let (a3, a4) = eval_unit_034_const(lb_dbl, xa_div_ya, inv_ya);
            let (b3, b4) =
                eval_unit_034_const(neg_delta_lines.dbl_lines[step_idx], xc_div_yc, inv_yc);
            f_val *= mul_unit_034_pair(a3, a4, b3, b4);
            if let (Some(ng), Some((xp_div_yp, inv_yp))) = (&neg_gamma_lines, acc_coords) {
                let (g3, g4) = eval_unit_034_const(ng.dbl_lines[step_idx], xp_div_yp, inv_yp);
                f_val = mul_fq12_by_unit_034(f_val, g3, g4);
            }

            if bit {
                match affine_add_g2_line(t_b, proof.b) {
                    Ok((t_b3, lb_add)) => {
                        t_b = t_b3;
                        let (a3, a4) = eval_unit_034_const(lb_add, xa_div_ya, inv_ya);
                        let (b3, b4) = eval_unit_034_const(
                            neg_delta_lines.add_lines[add_idx],
                            xc_div_yc,
                            inv_yc,
                        );
                        f_val *= mul_unit_034_pair(a3, a4, b3, b4);
                        if let (Some(ng), Some((xp_div_yp, inv_yp))) =
                            (&neg_gamma_lines, acc_coords)
                        {
                            let (g3, g4) =
                                eval_unit_034_const(ng.add_lines[add_idx], xp_div_yp, inv_yp);
                            f_val = mul_fq12_by_unit_034(f_val, g3, g4);
                        }
                        add_idx += 1;
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
        }

        if ok { f_val * m_const } else { Fq12::one() }
    } else {
        Fq12::one()
    };

    let c = pow_fq12_by_limbs(f_scaled, &FINAL_EXP_K_LIMBS);
    let c_inv = match c.inverse() {
        Some(inv) => inv,
        None => {
            if strict {
                return Err(PraxisError::InvalidWitness(
                    "final-exp witness c is zero".into(),
                ));
            }
            Fq12::one()
        }
    };

    if strict {
        // Verify u = F_scaled * c^{q - x} has E-norm 1 ((u^{q^2} * u).c1 == 0)
        let mut c_neg_x = Fq12::one();
        for bit in BitIteratorBE::without_leading_zeros(&[BLS12_377_ATE_X]) {
            c_neg_x.square_in_place();
            if bit {
                c_neg_x *= c_inv;
            }
        }
        let u_exact = f_scaled * c_neg_x * c.frobenius_map(1);
        if u_exact.is_zero() {
            return Err(PraxisError::InvalidWitness(
                "final-exp witness u is zero".into(),
            ));
        }
        let z = u_exact.frobenius_map(2) * u_exact;
        if !z.c1.is_zero() {
            return Err(PraxisError::InvalidWitness(
                "BLS12-377 Groth16 pairing equation does not hold".into(),
            ));
        }
    }

    Ok(NativeWitnessSolution {
        m_const,
        c,
        c_inv,
        neg_gamma_lines,
        neg_delta_lines,
    })
}

// ---------------------------------------------------------------------------
// Core Circuit Synthesis (Shared by Compile & Witness Assignment)
// ---------------------------------------------------------------------------

fn synthesize_bls12_377_groth16(
    vk: &VerifyingKey<Bls12_377>,
    pinned_inputs: &[BlsFr],
    proof: &Proof<Bls12_377>,
    claimed_inputs: &[BlsFr],
    mode: PublicInputMode,
    layout: MillerLoopLayout,
    strict: bool,
) -> Result<(BooleanRelationBuilder<Bw6Fr>, Bls12_377Groth16Metrics)> {
    validate_vk(vk, claimed_inputs.len())?;
    if mode == PublicInputMode::Pinned && pinned_inputs.len() != claimed_inputs.len() {
        return Err(PraxisError::InvalidWitness(format!(
            "pinned_inputs len {} != claimed_inputs len {}",
            pinned_inputs.len(),
            claimed_inputs.len()
        )));
    }
    if strict {
        validate_proof_points(proof)?;
        if mode == PublicInputMode::Pinned && pinned_inputs != claimed_inputs {
            return Err(PraxisError::InvalidWitness(
                "claimed_inputs do not match pinned_inputs in Pinned mode".into(),
            ));
        }
        let pvk = prepare_verifying_key(vk);
        let ok = Groth16::<Bls12_377>::verify_proof(&pvk, proof, claimed_inputs)
            .map_err(|e| PraxisError::InvalidWitness(format!("Groth16 verify failed: {e}")))?;
        if !ok {
            return Err(PraxisError::InvalidWitness(
                "BLS12-377 Groth16 proof rejected by ark_groth16".into(),
            ));
        }
    }

    let sol =
        solve_native_witness_solution(vk, pinned_inputs, proof, claimed_inputs, mode, strict)?;

    let mut b = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
    let pow2 = pow2_377();
    let two_253_minus_r = two_253_minus_r_bw6();

    // 1. Allocate public inputs FIRST (`b_0..b_252`, `s_0..s_252`) + 1-gate `< r` check.
    let mut input_bit_vecs: Vec<Vec<BitVar>> = Vec::with_capacity(claimed_inputs.len());
    let mut input_bools: Vec<Vec<bool>> = Vec::with_capacity(claimed_inputs.len());
    for (idx, &xi) in claimed_inputs.iter().enumerate() {
        let xi_big = xi.into_bigint();
        let mut b_vars = Vec::with_capacity(PUBLIC_INPUT_BITS);
        let mut b_vals = Vec::with_capacity(PUBLIC_INPUT_BITS);
        for j in 0..PUBLIC_INPUT_BITS {
            let bit = ((xi_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1;
            b_vars.push(b.alloc_bit(bit));
            b_vals.push(bit);
        }

        let xi_fq = Bw6Fr::from_le_bytes_mod_order(&xi_big.to_bytes_le());
        let s_fq = xi_fq + two_253_minus_r;
        let s_big = s_fq.into_bigint();
        let mut s_vars = Vec::with_capacity(PUBLIC_INPUT_BITS);
        for j in 0..PUBLIC_INPUT_BITS {
            let bit = ((s_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1;
            s_vars.push(b.alloc_bit(bit));
        }

        // Gate: sum 2^j b_j + (2^253 - r) - sum 2^j s_j == 0
        let mut g = Gate::empty();
        g.linear.push((0, two_253_minus_r));
        for j in 0..PUBLIC_INPUT_BITS {
            g.linear.push((b_vars[j].0, pow2[j]));
            g.linear.push((s_vars[j].0, -pow2[j]));
        }
        b.push_gate(g);

        if mode == PublicInputMode::Pinned {
            let pin_fq =
                Bw6Fr::from_le_bytes_mod_order(&pinned_inputs[idx].into_bigint().to_bytes_le());
            let terms: Vec<(BitVar, Bw6Fr)> = b_vars
                .iter()
                .enumerate()
                .map(|(j, &bv)| (bv, pow2[j]))
                .collect();
            b.enforce_linear_eq(&terms, pin_fq);
        }

        input_bit_vecs.push(b_vars);
        input_bools.push(b_vals);
    }

    // 2. If Dynamic mode with L >= 1, compute Acc_final = O_total + sum x_i * G_{i+1}.
    let acc_sym_opt = if mode == PublicInputMode::Dynamic && !claimed_inputs.is_empty() {
        let o_start = msm_start_offset();
        let (ox, oy) = o_start.xy().expect("O_start != O");
        let mut acc = SymG1 {
            x: SymFq::constant(ox),
            y: SymFq::constant(oy),
        };
        for (i, b_vars) in input_bit_vecs.iter().enumerate() {
            let g_i = vk.gamma_abc_g1[i + 1];
            let mut base_g = g_i.into_group();
            // 63 4-bit windows
            for w in 0..63 {
                let o_w = msm_window_offset(i, w);
                let mut table = Vec::with_capacity(16);
                let mut cur = o_w.into_group();
                for _d in 0..16 {
                    table.push(cur.into_affine());
                    cur += base_g;
                }
                for _ in 0..4 {
                    base_g.double_in_place();
                }

                let b0 = b_vars[4 * w];
                let b1 = b_vars[4 * w + 1];
                let b2 = b_vars[4 * w + 2];
                let b3 = b_vars[4 * w + 3];
                let v0 = input_bools[i][4 * w];
                let v1 = input_bools[i][4 * w + 1];
                let v2 = input_bools[i][4 * w + 2];
                let v3 = input_bools[i][4 * w + 3];

                let p_lo = b.alloc_bit(v0 && v1);
                b.enforce_and(b0, b1, p_lo);
                let p_hi = b.alloc_bit(v2 && v3);
                b.enforce_and(b2, b3, p_hi);

                let d_val = usize::from(v0)
                    | (usize::from(v1) << 1)
                    | (usize::from(v2) << 2)
                    | (usize::from(v3) << 3);
                let mut table_xy = [(Bw6Fr::zero(), Bw6Fr::zero()); 16];
                for (slot, pt) in table_xy.iter_mut().zip(table.iter()) {
                    *slot = pt.xy().ok_or_else(|| {
                        PraxisError::InvalidWitness(
                            "Dynamic MSM window table collided with point at infinity".into(),
                        )
                    })?;
                }
                let (sel_x_val, sel_y_val) = table_xy[d_val];

                let s_forms: [Vec<(usize, Bw6Fr)>; 4] = [
                    vec![
                        (0, Bw6Fr::one()),
                        (b0.0, -Bw6Fr::one()),
                        (b1.0, -Bw6Fr::one()),
                        (p_lo.0, Bw6Fr::one()),
                    ],
                    vec![(b0.0, Bw6Fr::one()), (p_lo.0, -Bw6Fr::one())],
                    vec![(b1.0, Bw6Fr::one()), (p_lo.0, -Bw6Fr::one())],
                    vec![(p_lo.0, Bw6Fr::one())],
                ];

                let build_t_form = |coord_fn: &dyn Fn((Bw6Fr, Bw6Fr)) -> Bw6Fr, u_idx: usize| {
                    let c0 = coord_fn(table_xy[u_idx]);
                    let c1 = coord_fn(table_xy[u_idx + 4]);
                    let c2 = coord_fn(table_xy[u_idx + 8]);
                    let c3 = coord_fn(table_xy[u_idx + 12]);
                    // t0*c0 + t1*c1 + t2*c2 + t3*c3 where
                    // t0 = 1 - b2 - b3 + p_hi, t1 = b2 - p_hi, t2 = b3 - p_hi, t3 = p_hi
                    vec![
                        (0, c0),
                        (b2.0, c1 - c0),
                        (b3.0, c2 - c0),
                        (p_hi.0, c0 - c1 - c2 + c3),
                    ]
                };

                let sel_x = SymFq::alloc(&mut b, sel_x_val);
                let mut gx = Gate::empty();
                for (u_idx, sf) in s_forms.iter().enumerate() {
                    let tf = build_t_form(&|xy| xy.0, u_idx);
                    gx.add_product(sf.clone(), tf);
                }
                gx.linear = sel_x.to_sparse_form();
                b.push_gate(gx);

                let sel_y = SymFq::alloc(&mut b, sel_y_val);
                let mut gy = Gate::empty();
                for (u_idx, sf) in s_forms.iter().enumerate() {
                    let tf = build_t_form(&|xy| xy.1, u_idx);
                    gy.add_product(sf.clone(), tf);
                }
                gy.linear = sel_y.to_sparse_form();
                b.push_gate(gy);

                acc = g1_add(&mut b, &acc, &SymG1 { x: sel_x, y: sel_y }, strict)?;
            }

            // 1-bit window (bit 252)
            let o_63 = msm_window_offset(i, 63);
            let p0 = o_63;
            let p1 = (o_63.into_group() + base_g).into_affine();
            let (p0x, p0y) = p0.xy().ok_or_else(|| {
                PraxisError::InvalidWitness("Dynamic MSM bit-252 offset p0 is infinity".into())
            })?;
            let (p1x, p1y) = p1.xy().ok_or_else(|| {
                PraxisError::InvalidWitness(
                    "Dynamic MSM bit-252 point p1 collided with point at infinity".into(),
                )
            })?;
            let b252 = b_vars[252];
            let v252 = input_bools[i][252];

            acc = g1_add_bit_selected(&mut b, &acc, b252, v252, (p0x, p0y), (p1x, p1y), strict)?;
        }

        let inv_y_acc_val = fq_inv_witness(acc.y.value, strict)?;
        let inv_y_acc = SymFq::alloc(&mut b, inv_y_acc_val);
        enforce_fq_bilinear_zero(
            &mut b,
            &[(&acc.y, &inv_y_acc)],
            &SymFq::constant(-Bw6Fr::one()),
        );
        let x_acc_div_y_acc = fq_mul(&mut b, &acc.x, &inv_y_acc);
        Some((acc, inv_y_acc, x_acc_div_y_acc))
    } else {
        None
    };

    // 3. Allocate proof points A, B, C + on-curve + inv_y checks.
    let (a_sym, inv_ya_sym, xa_div_ya_sym) = alloc_and_check_g1(&mut b, proof.a, strict)?;
    let b_sym = alloc_and_check_g2(&mut b, proof.b);
    let (c_sym, inv_yc_sym, xc_div_yc_sym) = alloc_and_check_g1(&mut b, proof.c, strict)?;

    // 4. G1 prime-order subgroup checks: [x^2] A + phi(A) == O and [x^2] C + phi(C) == O.
    enforce_g1_subgroup(&mut b, &a_sym, strict)?;
    enforce_g1_subgroup(&mut b, &c_sym, strict)?;

    // 5. Witness-assisted final exp setup: c, c_inv, c * c_inv == 1.
    let c_sym_fq12 = SymFq12::alloc(&mut b, sol.c);
    let c_inv_sym_fq12 = SymFq12::alloc(&mut b, sol.c_inv);
    c_sym_fq12.enforce_mul_eq_one(&mut b, &c_inv_sym_fq12);
    // The forward circuit allocates its initial square before the first line;
    // retaining this order preserves the witness for existing ciphertexts.
    let mut accumulator = match layout {
        MillerLoopLayout::Forward => c_inv_sym_fq12.square(&mut b),
        MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => c_sym_fq12.clone(),
    };

    // 6. Optimal Ate Miller loop (63 doublings, 6 additions) with c_inv fused & G2 [X]B == psi(B).
    let inv_ya_val = inv_ya_sym.value;

    let mut t_b = b_sym.clone();
    let mut add_idx = 0usize;

    for (step_idx, bit) in BitIteratorBE::without_leading_zeros(&[BLS12_377_ATE_X])
        .skip(1)
        .enumerate()
    {
        let (t_b2, lam_b_dbl) = g2_double(&mut b, &t_b, strict)?;
        let (a3, a4) = eval_witness_line_unit034(
            &mut b,
            &lam_b_dbl,
            &t_b,
            &xa_div_ya_sym,
            &a_sym.y,
            inv_ya_val,
        );
        t_b = t_b2;

        let (b3, b4) = eval_const_line_unit034_linear(
            sol.neg_delta_lines.dbl_lines[step_idx],
            &xc_div_yc_sym,
            &inv_yc_sym,
        );
        let mut l_pair = mul_unit_034_pair_sym(&mut b, &a3, &a4, &b3, &b4);

        if let (Some(ng), Some((_, inv_y_acc, x_acc_div_y_acc))) =
            (&sol.neg_gamma_lines, &acc_sym_opt)
        {
            let (g3, g4) =
                eval_const_line_unit034_linear(ng.dbl_lines[step_idx], x_acc_div_y_acc, inv_y_acc);
            l_pair = l_pair.mul_by_unit_034(&mut b, &g3, &g4);
        }

        accumulator = match layout {
            MillerLoopLayout::Forward if step_idx == 0 => accumulator.mul(&mut b, &l_pair),
            MillerLoopLayout::Forward => accumulator.square(&mut b).mul(&mut b, &l_pair),
            MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => {
                MillerProduct::Square(&accumulator).div_by_line(&mut b, &l_pair, strict)?
            }
        };

        if bit {
            let (t_b3, lam_b_add) = g2_add(&mut b, &t_b, &b_sym, strict)?;
            let (a3_a, a4_a) = eval_witness_line_unit034(
                &mut b,
                &lam_b_add,
                &t_b,
                &xa_div_ya_sym,
                &a_sym.y,
                inv_ya_val,
            );
            t_b = t_b3;

            let (b3_a, b4_a) = eval_const_line_unit034_linear(
                sol.neg_delta_lines.add_lines[add_idx],
                &xc_div_yc_sym,
                &inv_yc_sym,
            );
            let mut l_pair_add = mul_unit_034_pair_sym(&mut b, &a3_a, &a4_a, &b3_a, &b4_a);
            if let (Some(ng), Some((_, inv_y_acc, x_acc_div_y_acc))) =
                (&sol.neg_gamma_lines, &acc_sym_opt)
            {
                let (g3_a, g4_a) = eval_const_line_unit034_linear(
                    ng.add_lines[add_idx],
                    x_acc_div_y_acc,
                    inv_y_acc,
                );
                l_pair_add = l_pair_add.mul_by_unit_034(&mut b, &g3_a, &g4_a);
            }
            add_idx += 1;

            let is_last_step = step_idx + 1 == BLS12_377_MILLER_STEPS;
            accumulator = match layout {
                MillerLoopLayout::Forward => {
                    let factor = if is_last_step {
                        c_inv_sym_fq12.scale_const(sol.m_const)
                    } else {
                        c_inv_sym_fq12.clone()
                    };
                    let prod = l_pair_add.mul(&mut b, &factor);
                    accumulator.mul(&mut b, &prod)
                }
                MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => {
                    // f' = f * line * c_inv (* M_const at the last bit).
                    // Therefore h' * line (* M_const) = h * c.
                    if is_last_step {
                        l_pair_add = l_pair_add.scale_const(sol.m_const);
                    }
                    MillerProduct::Mul(&accumulator, &c_sym_fq12).div_by_line(
                        &mut b,
                        &l_pair_add,
                        strict,
                    )?
                }
            };
        }
    }

    // 7. G2 prime-order subgroup check: T_end == psi(B) (4 linear gates, 0 vars).
    let psi_b_x = b_sym.x.frobenius_1().scale_fq(PSI_X);
    let psi_b_y = b_sym.y.frobenius_1().scale_fq(PSI_Y);
    SymFq2::enforce_eq_zero(&mut b, &t_b.x.sub(&psi_b_x));
    SymFq2::enforce_eq_zero(&mut b, &t_b.y.sub(&psi_b_y));

    // 8. Final exponentiation: u = f_end * c^q, (u^(q^2) * u).c1 == 0.
    let final_factor = match layout {
        MillerLoopLayout::Forward => &c_sym_fq12,
        MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => &c_inv_sym_fq12,
    };
    let final_product = accumulator.mul(&mut b, &final_factor.frobenius(1));
    let checked = match layout {
        MillerLoopLayout::CompactReciprocal => {
            // c*c_inv = 1 and out*line = a*b keep every reciprocal accumulator a unit.
            // For v = u^-1, Frob²(v)*v is in Fq6× exactly when its inverse is.
            final_product
        }
        MillerLoopLayout::Forward | MillerLoopLayout::Reciprocal => {
            let inverse_val = match final_product.value().inverse() {
                Some(inv) => inv,
                None if strict => {
                    return Err(PraxisError::InvalidWitness(
                        "final-exp witness u is not invertible".into(),
                    ));
                }
                None => Fq12::one(),
            };
            let inverse_product = SymFq12::alloc(&mut b, inverse_val);
            final_product.enforce_mul_eq_one(&mut b, &inverse_product);
            if layout == MillerLoopLayout::Forward {
                final_product
            } else {
                inverse_product
            }
        }
    };
    checked.frobenius(2).enforce_mul_c1_zero(&mut b, &checked);

    let max_products_per_gate = b.gates().iter().map(Gate::products).max().unwrap_or(0);
    let metrics = Bls12_377Groth16Metrics {
        num_vars: b.num_vars(),
        num_gates: b.num_gates(),
        max_products_per_gate,
        miller_loop_steps: BLS12_377_MILLER_STEPS,
        num_public_inputs: claimed_inputs.len(),
        mode,
        dynamic_public_inputs: mode == PublicInputMode::Dynamic,
    };
    Ok((b, metrics))
}

#[allow(clippy::too_many_arguments)]
fn g1_add_bit_selected(
    b: &mut BooleanRelationBuilder<Bw6Fr>,
    t: &SymG1,
    bit: BitVar,
    bit_val: bool,
    p0: (Bw6Fr, Bw6Fr),
    p1: (Bw6Fr, Bw6Fr),
    strict: bool,
) -> Result<SymG1> {
    let q_val = if bit_val { p1 } else { p0 };
    let dx_val = t.x.value - q_val.0;
    let dx_inv_val = fq_inv_witness(dx_val, strict)?;
    let dx_inv = SymFq::alloc(b, dx_inv_val);

    let mut dx_form = t.x.to_sparse_form();
    add_linear_term(&mut dx_form, 0, -p0.0);
    add_linear_term(&mut dx_form, bit.0, -(p1.0 - p0.0));

    let mut dy_form = t.y.to_sparse_form();
    add_linear_term(&mut dy_form, 0, -p0.1);
    add_linear_term(&mut dy_form, bit.0, -(p1.1 - p0.1));

    // Gate 1: dx * dx_inv == 1
    let mut g1 = Gate::empty();
    g1.add_product(dx_form.clone(), dx_inv.to_sparse_form());
    g1.linear = vec![(0, Bw6Fr::one())];
    b.push_gate(g1);

    // Gate 2: lam * dx - dy == 0
    let lam_val = (t.y.value - q_val.1) * dx_inv_val;
    let lam = SymFq::alloc(b, lam_val);
    let mut g2 = Gate::empty();
    g2.add_product(lam.to_sparse_form(), dx_form);
    g2.linear = dy_form;
    b.push_gate(g2);

    // Gate 3: lam^2 - x_T - q_x - x3 == 0
    let x3_val = lam_val.square() - t.x.value - q_val.0;
    let x3 = SymFq::alloc(b, x3_val);
    let mut lin3 = t.x.add(&x3).to_sparse_form();
    add_linear_term(&mut lin3, 0, p0.0);
    add_linear_term(&mut lin3, bit.0, p1.0 - p0.0);
    let mut g3 = Gate::empty();
    g3.add_product(lam.to_sparse_form(), lam.to_sparse_form());
    g3.linear = lin3;
    b.push_gate(g3);

    // Gate 4: lam * (x_T - x3) - y_T - y3 == 0
    let y3_val = lam_val * (t.x.value - x3_val) - t.y.value;
    let y3 = SymFq::alloc(b, y3_val);
    let dx3 = t.x.sub(&x3);
    enforce_fq_bilinear_zero(b, &[(&lam, &dx3)], &t.y.add(&y3).neg());

    Ok(SymG1 { x: x3, y: y3 })
}

fn add_linear_term(form: &mut Vec<(usize, Bw6Fr)>, wire: usize, coeff: Bw6Fr) {
    if !coeff.is_zero() {
        form.push((wire, coeff));
    }
}

// ---------------------------------------------------------------------------
// Public Compilation, Witness Assignment, & Streaming ZCPX v2 WE APIs
// ---------------------------------------------------------------------------

/// Compile the native `BLS12-377` Groth16 optimal Ate pairing verifier in `Pinned` mode
/// into an unpadded `Relation<Bw6Fr>` and witness.
pub fn compile_bls12_377_groth16_verifier(
    proof: &Proof<Bls12_377>,
    vk: &VerifyingKey<Bls12_377>,
    public_inputs: &[BlsFr],
) -> Result<(Relation<Bw6Fr>, Vec<Bw6Fr>, Bls12_377Groth16Metrics)> {
    compile_bls12_377_groth16_verifier_with_mode(
        proof,
        vk,
        public_inputs,
        PublicInputMode::Pinned,
        None,
    )
}

/// Compile the native `BLS12-377` Groth16 optimal Ate pairing verifier in `Pinned` mode,
/// padded to `params`, returning `(rel, witness, metrics)` verified with `rel.check_in_shape(params)`.
pub fn compile_bls12_377_groth16_verifier_in_params(
    proof: &Proof<Bls12_377>,
    vk: &VerifyingKey<Bls12_377>,
    public_inputs: &[BlsFr],
    params: &Params,
) -> Result<(Relation<Bw6Fr>, Vec<Bw6Fr>, Bls12_377Groth16Metrics)> {
    compile_bls12_377_groth16_verifier_with_mode(
        proof,
        vk,
        public_inputs,
        PublicInputMode::Pinned,
        Some(params),
    )
}

/// Compile the native `BLS12-377` Groth16 verifier with explicit `PublicInputMode` and optional `Params`.
pub fn compile_bls12_377_groth16_verifier_with_mode(
    proof: &Proof<Bls12_377>,
    vk: &VerifyingKey<Bls12_377>,
    public_inputs: &[BlsFr],
    mode: PublicInputMode,
    params: Option<&Params>,
) -> Result<(Relation<Bw6Fr>, Vec<Bw6Fr>, Bls12_377Groth16Metrics)> {
    MillerLoopLayout::Forward.compile_bls12_377(proof, vk, public_inputs, mode, params)
}

/// Strictly assign a `Relation<Bw6Fr>` witness for `(vk, pinned_inputs, mode)` from a prover's
/// `(proof, claimed_inputs)`. Rejects invalid `vk`, invalid `proof`, mismatched `pinned_inputs`
/// (in `Pinned` mode), or invalid pairing.
pub fn assign_bls12_377_groth16_witness_for_vk(
    vk: &VerifyingKey<Bls12_377>,
    pinned_inputs: &[BlsFr],
    proof: &Proof<Bls12_377>,
    claimed_inputs: &[BlsFr],
    mode: PublicInputMode,
    params: Option<&Params>,
) -> Result<Vec<Bw6Fr>> {
    MillerLoopLayout::Forward.assign_bls12_377_witness(
        vk,
        pinned_inputs,
        proof,
        claimed_inputs,
        mode,
        params,
    )
}

impl MillerLoopLayout {
    /// Compile the BLS12-377 relation and assign its witness in the selected layout.
    pub fn compile_bls12_377(
        self,
        proof: &Proof<Bls12_377>,
        vk: &VerifyingKey<Bls12_377>,
        public_inputs: &[BlsFr],
        mode: PublicInputMode,
        params: Option<&Params>,
    ) -> Result<(Relation<Bw6Fr>, Vec<Bw6Fr>, Bls12_377Groth16Metrics)> {
        let (builder, metrics) = synthesize_bls12_377_groth16(
            vk,
            public_inputs,
            proof,
            public_inputs,
            mode,
            self,
            true,
        )?;
        let (rel, wit) = match params {
            Some(p) => builder.build(p)?,
            None => builder.build_unpadded(),
        };
        debug_assert!(rel.is_witness(&wit));
        Ok((rel, wit, metrics))
    }

    /// Assign a fresh proof to an existing relation compiled with this layout.
    pub fn assign_bls12_377_witness(
        self,
        vk: &VerifyingKey<Bls12_377>,
        pinned_inputs: &[BlsFr],
        proof: &Proof<Bls12_377>,
        claimed_inputs: &[BlsFr],
        mode: PublicInputMode,
        params: Option<&Params>,
    ) -> Result<Vec<Bw6Fr>> {
        let (builder, _) = synthesize_bls12_377_groth16(
            vk,
            pinned_inputs,
            proof,
            claimed_inputs,
            mode,
            self,
            true,
        )?;
        let (_, witness) = match params {
            Some(p) => builder.build(p)?,
            None => builder.build_unpadded(),
        };
        Ok(witness)
    }
}

/// Unchecked witness builder for **adversarial soundness testing** only: computes the exact
/// witness layout for `(vk, pinned_inputs, proof, claimed_inputs, mode)` without rejecting
/// tampered/off-curve/cofactor/invalid inputs, allowing callers to test `rel.is_witness(&adv_wit) == false`.
pub fn assign_bls12_377_groth16_witness_for_vk_unchecked(
    vk: &VerifyingKey<Bls12_377>,
    pinned_inputs: &[BlsFr],
    proof: &Proof<Bls12_377>,
    claimed_inputs: &[BlsFr],
    mode: PublicInputMode,
    params: Option<&Params>,
) -> Result<Vec<Bw6Fr>> {
    let (builder, _) = synthesize_bls12_377_groth16(
        vk,
        pinned_inputs,
        proof,
        claimed_inputs,
        mode,
        MillerLoopLayout::Forward,
        false,
    )?;
    let (_rel, wit) = match params {
        Some(p) => builder.build(p)?,
        None => builder.build_unpadded(),
    };
    Ok(wit)
}

/// Encrypt `msg` under a `BLS12-377` Groth16 `Relation<Bw6Fr>` in `ZCPX` v2 streaming format.
pub fn encrypt_bls12_377_groth16_we<W: Write, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams<Bw6Fr>,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    encrypt_streaming_bw6_761(w, pp, &Blake3FormOracle, &Blake3Kdf, msg, rng)
}

/// Decrypt a `ZCPX` v2 streaming ciphertext using a `BLS12-377` Groth16 witness `witness`.
pub fn decrypt_bls12_377_groth16_we<R: Read>(
    r: &mut R,
    pp: &SparsePublicParams<Bw6Fr>,
    witness: &[Bw6Fr],
) -> Result<Option<Msg>> {
    decrypt_streaming_bw6_761(r, pp, &Blake3FormOracle, &Blake3Kdf, witness)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::PrimeGroup;
    use ark_std::UniformRand;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn bls12_377_endomorphism_and_frobenius_identities_hold() {
        let g1_gen = G1Affine::generator();
        let g2_gen = G2Affine::generator();

        // G1: [x^2] P + phi(P) == O
        let x2_p = g1_gen
            .into_group()
            .mul_bigint(&[BLS12_377_ATE_X])
            .mul_bigint(&[BLS12_377_ATE_X]);
        let phi_p = G1Affine::new_unchecked(g1_gen.x * g1::Config::ENDO_COEFFS[0], g1_gen.y);
        assert!((x2_p + phi_p.into_group()).is_zero());

        // G2: [x] Q == psi(Q)
        let x_q = g2_gen
            .into_group()
            .mul_bigint(&[BLS12_377_ATE_X])
            .into_affine();
        let mut psi_x = g2_gen.x;
        psi_x.frobenius_map_in_place(1);
        psi_x *= Fq2::new(PSI_X, Fq::zero());
        let mut psi_y = g2_gen.y;
        psi_y.frobenius_map_in_place(1);
        psi_y *= Fq2::new(PSI_Y, Fq::zero());
        let psi_q = G2Affine::new_unchecked(psi_x, psi_y);
        assert_eq!(x_q, psi_q);

        // SymFq12 Frobenius matches arkworks Fq12::frobenius_map for powers 1, 2, 3
        let mut rng = StdRng::seed_from_u64(0x377_0001);
        let z = Fq12::rand(&mut rng);
        let mut b = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
        let z_sym = SymFq12::alloc(&mut b, z);
        for p in 1..=3 {
            assert_eq!(z_sym.frobenius(p).value(), z.frobenius_map(p));
        }
    }

    #[test]
    fn reciprocal_miller_step_constrains_each_coordinate_and_zero_divisors() {
        let mut rng = StdRng::seed_from_u64(0xb153_7701);
        let mut builder = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
        let a = SymFq12::alloc(&mut builder, Fq12::rand(&mut rng));
        let c = SymFq12::alloc(&mut builder, Fq12::rand(&mut rng));
        let line = SymFq12::alloc(&mut builder, Fq12::rand(&mut rng));
        let first_output = builder.num_vars() + 1;
        let square = MillerProduct::Square(&a)
            .div_by_line(&mut builder, &line, true)
            .unwrap();
        let product = MillerProduct::Mul(&square, &c)
            .div_by_line(&mut builder, &line, true)
            .unwrap();
        assert_eq!(square.value() * line.value(), a.value().square());
        assert_eq!(product.value() * line.value(), square.value() * c.value());
        let (relation, mut witness) = builder.build_unpadded();
        assert!(relation.is_witness(&witness));
        for coordinate in 0..24 {
            let i = first_output + coordinate * FQ_BITS;
            witness[i] = Bw6Fr::one() - witness[i];
            assert!(!relation.is_witness(&witness));
            witness[i] = Bw6Fr::one() - witness[i];
        }

        let mut builder = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
        let a = SymFq12::alloc(&mut builder, Fq12::one());
        let zero = SymFq12::alloc(&mut builder, Fq12::zero());
        assert!(
            MillerProduct::Square(&a)
                .div_by_line(&mut builder, &zero, true)
                .is_err()
        );
        MillerProduct::Square(&a)
            .div_by_line(&mut builder, &zero, false)
            .unwrap();
        let (relation, witness) = builder.build_unpadded();
        assert!(!relation.is_witness(&witness));
    }

    #[test]
    fn reciprocal_miller_circuit_rejects_an_invalid_pairing_without_host_verification() {
        use ark_relations::{
            lc,
            r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError},
        };

        #[derive(Clone, Copy)]
        struct Square(BlsFr);
        impl ConstraintSynthesizer<BlsFr> for Square {
            fn generate_constraints(
                self,
                cs: ConstraintSystemRef<BlsFr>,
            ) -> std::result::Result<(), SynthesisError> {
                let a = cs.new_witness_variable(|| Ok(self.0))?;
                let out = cs.new_input_variable(|| Ok(self.0.square()))?;
                cs.enforce_constraint(lc!() + a, lc!() + a, lc!() + out)
            }
        }

        let mut rng = StdRng::seed_from_u64(0xb153_7704);
        let circuit = Square(BlsFr::from(3u64));
        let pk = Groth16::<Bls12_377>::generate_random_parameters_with_reduction(circuit, &mut rng)
            .unwrap();
        let proof =
            Groth16::<Bls12_377>::create_random_proof_with_reduction(circuit, &pk, &mut rng)
                .unwrap();
        let pvk = prepare_verifying_key(&pk.vk);
        let input = circuit.0.square();
        let wrong = [input + BlsFr::one()];
        assert!(Groth16::<Bls12_377>::verify_proof(&pvk, &proof, &[input]).unwrap());
        assert!(!Groth16::<Bls12_377>::verify_proof(&pvk, &proof, &wrong).unwrap());
        for (layout, mode) in [
            (MillerLoopLayout::Reciprocal, PublicInputMode::Pinned),
            (MillerLoopLayout::CompactReciprocal, PublicInputMode::Pinned),
            (
                MillerLoopLayout::CompactReciprocal,
                PublicInputMode::Dynamic,
            ),
        ] {
            let (builder, _) =
                synthesize_bls12_377_groth16(&pk.vk, &wrong, &proof, &wrong, mode, layout, false)
                    .unwrap();
            let (relation, witness) = builder.build_unpadded();
            let (earlier, final_checks) = relation.gates.split_at(relation.gates.len() - 6);
            assert!(
                earlier
                    .iter()
                    .all(|gate| gate.eval_residual(&witness).is_zero())
            );
            assert!(
                final_checks
                    .iter()
                    .any(|gate| !gate.eval_residual(&witness).is_zero())
            );
        }
    }

    #[test]
    fn bls12_377_groth16_params_validate() {
        for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
            for l in [0usize, 1, 4] {
                let params = bls12_377_groth16_params(l, mode).expect("params must be valid");
                params.validate_bw6_761().expect("validate_bw6_761");
                assert!(params.products_max >= 12);
            }
        }
        let compact = bls12_377_groth16_params_compact_for_we_test(64, 10).unwrap();
        compact.validate_bw6_761().unwrap();
    }
}
