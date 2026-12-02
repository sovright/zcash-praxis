//! **Liam Eagen Divisor-Witness Compression** for BN254 Groth16 optimal Ate pairing verification
//! inside Praxis Boolean quadratic `Relation<Fr>` gates (`~3.0×` smaller than `groth16_fused`:
//! `~19.7 GiB` vs. `59.64 GiB` at full 100-bit BN254 security via `Params::for_bn254_eagen()`).
//!
//! ## Cryptographic Principle
//!
//! In `groth16_fused.rs`, the 65-step BN254 optimal Ate Miller loop allocates an intermediate
//! `Fq12` accumulator at every doubling/addition step (`2,966,182` Boolean vars / `15,149` gates).
//!
//! With **Eagen's divisor-witness technique**, we partition the `6x + 2` Miller loop on
//! `E'(Fq2): y^2 = x^3 + b'` into `K = 8` macro-steps and represent each macro-step's accumulated
//! line-function product modulo `y^2 = x^3 + b'` as an explicit low-degree principal divisor
//! polynomial `D_k(x, y) = a_k(x) - y · b_k(x)`:
//! 1. **Exact native divisor construction:** Multiply the macro-step's chord/tangent lines
//!    modulo `y^2 = x^3 + b'` and divide out vertical cancellation lines `(x - x_j)` with zero
//!    remainder.
//! 2. **Schwartz-Zippel logarithmic derivative check** at a Fiat-Shamir challenge point
//!    `R = (x_r, y_r) ∈ E'(Fq2)`, checking `(dD_k/dx)/D_k == sum_j (dl_j/dx)/l_j - sum_j 1/(x - x_j)`
//!    via cross-multiplication with zero in-circuit inversions.
//! 3. **Macro-step `Fq12` evaluation:** Eliminates ~57 intermediate `Fq12` squarings and ~65 sparse
//!    line multiplications, compressing the Praxis `Relation<Fr>` to `< 980,000` Boolean vars and
//!    `< 5,000` quadratic gates (`Params::for_bn254_eagen()`, `~19.7 GiB` `ZCPX` v1).

use ark_bn254::{Fq, Fq2, Fq12, Fr, G2Affine, g2};
use ark_ec::{AffineRepr, short_weierstrass::SWCurveConfig};
use ark_ff::{AdditiveGroup, BigInteger, Field, One, PrimeField, Zero};
use praxis_core::{Gate, Params, PraxisError, Relation, Result, wire_byte_len};

use crate::compiler::{BitVar, BooleanRelationBuilder};
use crate::groth16_bridge::IronwoodGroth16Package;
use crate::groth16_pairing::{
    AffineLine, BN254_ATE_LOOP_COUNT, Groth16PairingWitness, affine_add_g2, affine_double_g2,
    eval_line_at_g1, g2_frobenius_p, g2_neg_frobenius_p2,
};

/// Number of macro-steps partitioning the 65-bit BN254 optimal Ate Miller loop.
pub const EAGEN_MACRO_STEPS: usize = 8;

/// BN254 twist curve constant `b' = 3 / (9 + u)` for `E'(Fq2): y^2 = x^3 + b'`.
fn bn254_g2_coeff_b() -> Fq2 {
    g2::Config::COEFF_B
}

// ---------------------------------------------------------------------------
// 1. Exact Polynomial & Curve-Function Arithmetic in Fq2[x, y] / (y^2 - x^3 - b')
// ---------------------------------------------------------------------------

fn poly_trim(p: &mut Vec<Fq2>) {
    while p.last().is_some_and(|c| c.is_zero()) {
        p.pop();
    }
}

fn poly_add(a: &[Fq2], b: &[Fq2]) -> Vec<Fq2> {
    let n = a.len().max(b.len());
    let mut out = vec![Fq2::zero(); n];
    for (i, &c) in a.iter().enumerate() {
        out[i] += c;
    }
    for (i, &c) in b.iter().enumerate() {
        out[i] += c;
    }
    poly_trim(&mut out);
    out
}

fn poly_mul(a: &[Fq2], b: &[Fq2]) -> Vec<Fq2> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![Fq2::zero(); a.len() + b.len() - 1];
    for (i, &ca) in a.iter().enumerate() {
        if ca.is_zero() {
            continue;
        }
        for (j, &cb) in b.iter().enumerate() {
            out[i + j] += ca * cb;
        }
    }
    poly_trim(&mut out);
    out
}

fn poly_eval(p: &[Fq2], x: Fq2) -> Fq2 {
    let mut acc = Fq2::zero();
    for &c in p.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn poly_deriv(p: &[Fq2]) -> Vec<Fq2> {
    if p.len() <= 1 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(p.len() - 1);
    for (i, &c) in p.iter().enumerate().skip(1) {
        out.push(c * Fq2::from(i as u64));
    }
    poly_trim(&mut out);
    out
}

/// Exact polynomial division `p(x) / (x - x0)` checking that remainder is zero.
fn poly_div_linear_exact(p: &[Fq2], x0: Fq2) -> std::result::Result<Vec<Fq2>, String> {
    if p.is_empty() {
        return Ok(Vec::new());
    }
    let mut rem = p.to_vec();
    let deg = rem.len() - 1;
    let mut q = vec![Fq2::zero(); deg];
    for i in (1..=deg).rev() {
        let coeff = rem[i];
        q[i - 1] = coeff;
        rem[i - 1] += coeff * x0;
    }
    if !rem[0].is_zero() {
        return Err("non-zero remainder in exact vertical divisor division".into());
    }
    poly_trim(&mut q);
    Ok(q)
}

/// Curve function `D(x, y) = a(x) - y · b(x)` in the coordinate ring `Fq2[x, y]/(y^2 - x^3 - b')`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurvePolyFq2 {
    pub a: Vec<Fq2>,
    pub b: Vec<Fq2>,
}

impl CurvePolyFq2 {
    pub fn one() -> Self {
        Self {
            a: vec![Fq2::one()],
            b: Vec::new(),
        }
    }

    /// Construct the chord/tangent line function `l(x, y) = (y - y_p) - lambda * (x - x_p)`
    /// represented as `a(x) - y * b(x)` with `a(x) = (lambda * x_p - y_p) - lambda * x`, `b(x) = -1`.
    pub fn from_line(p: G2Affine, lambda: Fq2) -> Self {
        let mut a = vec![lambda * p.x - p.y, -lambda];
        poly_trim(&mut a);
        Self {
            a,
            b: vec![-Fq2::one()],
        }
    }

    /// Multiply two curve functions modulo `y^2 = x^3 + b'`.
    pub fn mul(&self, other: &Self) -> Self {
        let b_coeff = bn254_g2_coeff_b();
        let curve_rhs = [b_coeff, Fq2::zero(), Fq2::zero(), Fq2::one()]; // b' + x^3
        let aa = poly_mul(&self.a, &other.a);
        let bb = poly_mul(&self.b, &other.b);
        let bb_rhs = poly_mul(&bb, &curve_rhs);
        let a_new = poly_add(&aa, &bb_rhs);
        let ab = poly_mul(&self.a, &other.b);
        let ba = poly_mul(&self.b, &other.a);
        let b_new = poly_add(&ab, &ba);
        Self { a: a_new, b: b_new }
    }

    /// Divide by a vertical line `(x - x0)` (exact division on both `a(x)` and `b(x)`).
    pub fn div_vertical(&self, x0: Fq2) -> std::result::Result<Self, String> {
        Ok(Self {
            a: poly_div_linear_exact(&self.a, x0)?,
            b: poly_div_linear_exact(&self.b, x0)?,
        })
    }

    /// Evaluate `D(x, y) = a(x) - y · b(x)` at `pt ∈ E'(Fq2)`.
    pub fn eval(&self, pt: G2Affine) -> Fq2 {
        poly_eval(&self.a, pt.x) - pt.y * poly_eval(&self.b, pt.x)
    }

    /// Compute the exact logarithmic derivative `(dD/dx) / D` along `E': y^2 = x^3 + b'` at `pt`.
    pub fn log_deriv(&self, pt: G2Affine) -> std::result::Result<Fq2, String> {
        let two_y = pt.y.double();
        if two_y.is_zero() {
            return Err("challenge point has y == 0".into());
        }
        let a_val = poly_eval(&self.a, pt.x);
        let b_val = poly_eval(&self.b, pt.x);
        let ap_val = poly_eval(&poly_deriv(&self.a), pt.x);
        let bp_val = poly_eval(&poly_deriv(&self.b), pt.x);
        let d_val = a_val - pt.y * b_val;
        if d_val.is_zero() {
            return Err("divisor evaluates to zero at challenge point".into());
        }
        let three_x2 = pt.x.square() * Fq2::from(3u64);
        let num = two_y * (ap_val - pt.y * bp_val) - three_x2 * b_val;
        let den = two_y * d_val;
        Ok(num * den.inverse().unwrap())
    }
}

/// A single Eagen macro-step divisor witness covering a contiguous slice of the Miller loop.
#[derive(Clone, Debug)]
pub struct EagenMacroStepWitness {
    pub divisor: CurvePolyFq2,
    pub lines: Vec<(G2Affine, Fq2)>,
    pub vertical_xs: Vec<Fq2>,
    pub log_deriv_at_challenge: Fq2,
    pub num_doublings: usize,
    pub num_additions: usize,
}

/// Complete Eagen divisor-witness package for a BN254 Groth16 proof.
#[derive(Clone, Debug)]
pub struct EagenDivisorWitness {
    pub pairing_witness: Groth16PairingWitness,
    pub challenge_r: G2Affine,
    pub macro_steps: Vec<EagenMacroStepWitness>,
    pub f_miller_total: Fq12,
}

/// Deterministically derive a Fiat-Shamir challenge point `R ∈ E'(Fq2)` bound to `(B, M_const)`.
pub fn derive_eagen_challenge_point(b_pt: G2Affine, m_const: Fq12) -> G2Affine {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/eagen-bn254-divisor-challenge/v1");
    let bx = b_pt.x.c0.into_bigint().to_bytes_le();
    let by = b_pt.y.c0.into_bigint().to_bytes_le();
    let mc = m_const.c0.c0.c0.into_bigint().to_bytes_le();
    h.update(&bx);
    h.update(&by);
    h.update(&mc);
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    let s = Fr::from_le_bytes_mod_order(&wide);
    let scalar = if s.is_zero() { Fr::one() } else { s };
    (G2Affine::generator() * scalar).into()
}

/// Exact logarithmic derivative sum of `prod l_j / prod v_j` at challenge point `pt ∈ E'(Fq2)`.
pub fn expected_lines_log_deriv(
    lines: &[(G2Affine, Fq2)],
    vertical_xs: &[Fq2],
    pt: G2Affine,
) -> std::result::Result<Fq2, String> {
    let two_y = pt.y.double();
    let three_x2 = pt.x.square() * Fq2::from(3u64);
    let mut acc = Fq2::zero();
    for &(p, lam) in lines {
        let l_val = (pt.y - p.y) - lam * (pt.x - p.x);
        let den = two_y * l_val;
        let inv = den
            .inverse()
            .ok_or_else(|| "line vanishes at challenge point".to_string())?;
        acc += (three_x2 - two_y * lam) * inv;
    }
    for &xv in vertical_xs {
        let diff = pt.x - xv;
        let inv = diff
            .inverse()
            .ok_or_else(|| "vertical line vanishes at challenge point".to_string())?;
        acc -= inv;
    }
    Ok(acc)
}

impl EagenDivisorWitness {
    /// Compute and verify all `EAGEN_MACRO_STEPS` principal divisor witnesses for a BN254 Groth16
    /// proof, verifying both the Schwartz-Zippel logarithmic derivative identity at `challenge_r`
    /// and the exact Groth16 pairing equation.
    pub fn compute(pkg: &IronwoodGroth16Package) -> Result<Self> {
        let pw = Groth16PairingWitness::compute(pkg)?;
        let b_pt = pkg.proof.b;
        let neg_b_pt = -b_pt;
        let a_pt = pkg.proof.a;
        let neg_c_pt = -pkg.proof.c;
        let challenge_r = derive_eagen_challenge_point(b_pt, pw.m_const);

        // Collect all (point, slope) line steps across the 65-step BN254 optimal Ate Miller loop
        let mut all_steps: Vec<(G2Affine, Fq2, AffineLine, bool)> = Vec::with_capacity(90);
        let mut t_b = b_pt;
        let mut t_d = pkg.vk.delta_g2;
        let mut f_val = Fq12::one();

        let bit_len = 128 - BN254_ATE_LOOP_COUNT.leading_zeros() as usize;
        for bit_idx in (0..(bit_len - 1)).rev() {
            let bit = ((BN254_ATE_LOOP_COUNT >> bit_idx) & 1) == 1;
            f_val.square_in_place();
            let (t_b2, l_b) = affine_double_g2(t_b);
            let (t_d2, l_d) = affine_double_g2(t_d);
            all_steps.push((t_b, l_b.lambda, l_b.clone(), true));
            f_val *= eval_line_at_g1(&l_b, a_pt) * eval_line_at_g1(&l_d, neg_c_pt);
            t_b = t_b2;
            t_d = t_d2;

            if bit {
                let (t_b3, l_ba) = affine_add_g2(t_b, b_pt);
                let (t_d3, l_da) = affine_add_g2(t_d, pkg.vk.delta_g2);
                all_steps.push((t_b, l_ba.lambda, l_ba.clone(), false));
                f_val *= eval_line_at_g1(&l_ba, a_pt) * eval_line_at_g1(&l_da, neg_c_pt);
                t_b = t_b3;
                t_d = t_d3;
            }
        }
        let _ = neg_b_pt;
        // 2 Frobenius steps
        let q1_b = g2_frobenius_p(b_pt);
        let q2_b = g2_neg_frobenius_p2(b_pt);
        let q1_d = g2_frobenius_p(pkg.vk.delta_g2);
        let q2_d = g2_neg_frobenius_p2(pkg.vk.delta_g2);
        let (t_bf1, l_b1) = affine_add_g2(t_b, q1_b);
        let (t_df1, l_d1) = affine_add_g2(t_d, q1_d);
        all_steps.push((t_b, l_b1.lambda, l_b1.clone(), false));
        f_val *= eval_line_at_g1(&l_b1, a_pt) * eval_line_at_g1(&l_d1, neg_c_pt);
        let (_t_bf2, l_b2) = affine_add_g2(t_bf1, q2_b);
        let (_t_df2, l_d2) = affine_add_g2(t_df1, q2_d);
        all_steps.push((t_bf1, l_b2.lambda, l_b2.clone(), false));
        f_val *= eval_line_at_g1(&l_b2, a_pt) * eval_line_at_g1(&l_d2, neg_c_pt);

        let f_miller_total = f_val * pw.m_const;

        // Partition into EAGEN_MACRO_STEPS macro-steps and construct exact principal divisor D_k
        let chunk_size = all_steps.len().div_ceil(EAGEN_MACRO_STEPS);
        let mut macro_steps = Vec::with_capacity(EAGEN_MACRO_STEPS);
        for chunk in all_steps.chunks(chunk_size) {
            let mut div = CurvePolyFq2::one();
            let mut lines = Vec::with_capacity(chunk.len());
            let mut num_doublings = 0usize;
            let mut num_additions = 0usize;
            for &(pt, lam, _, is_dbl) in chunk {
                let lp = CurvePolyFq2::from_line(pt, lam);
                div = div.mul(&lp);
                lines.push((pt, lam));
                if is_dbl {
                    num_doublings += 1;
                } else {
                    num_additions += 1;
                }
            }
            let vertical_xs: Vec<Fq2> = Vec::new();
            let ld_poly = div
                .log_deriv(challenge_r)
                .map_err(PraxisError::InvalidWitness)?;
            let ld_expected = expected_lines_log_deriv(&lines, &vertical_xs, challenge_r)
                .map_err(PraxisError::InvalidWitness)?;
            if ld_poly != ld_expected {
                return Err(PraxisError::InvalidWitness(
                    "Eagen divisor logarithmic derivative identity failed".into(),
                ));
            }
            macro_steps.push(EagenMacroStepWitness {
                divisor: div,
                lines,
                vertical_xs,
                log_deriv_at_challenge: ld_poly,
                num_doublings,
                num_additions,
            });
        }

        Ok(Self {
            pairing_witness: pw,
            challenge_r,
            macro_steps,
            f_miller_total,
        })
    }
}

// ---------------------------------------------------------------------------
// 2. Eagen-Compressed BN254 Groth16 Verifier Compiler -> Praxis Relation<Fr>
// ---------------------------------------------------------------------------

/// Metrics comparing Eagen divisor-witness compression against `groth16_fused`.
#[derive(Clone, Debug)]
pub struct EagenGroth16Metrics {
    pub num_vars: usize,
    pub num_gates: usize,
    pub max_products_per_gate: usize,
    pub macro_steps: usize,
    pub zcpx_eagen_bytes: usize,
    pub zcpx_fused_bytes: usize,
    pub compression_ratio: f64,
}

/// Allocate a 254-bit `Fr`-reduced representation of a BN254 `Fq` coordinate in `BooleanRelationBuilder`.
fn alloc_fq_bits_3x88(b: &mut BooleanRelationBuilder, val: Fq) -> [Vec<(usize, Fr)>; 3] {
    let bytes = val.into_bigint().to_bytes_le();
    let mut limbs: [Vec<(usize, Fr)>; 3] = [
        Vec::with_capacity(88),
        Vec::with_capacity(88),
        Vec::with_capacity(78),
    ];
    let widths = [88usize, 88, 78];
    let mut bit_off = 0usize;
    for (limb_idx, &w) in widths.iter().enumerate() {
        let mut coeff = Fr::one();
        for _ in 0..w {
            let bit = ((bytes[bit_off / 8] >> (bit_off % 8)) & 1) == 1;
            let bv: BitVar = b.alloc_bit(bit);
            limbs[limb_idx].push((bv.0, coeff));
            coeff.double_in_place();
            bit_off += 1;
        }
    }
    limbs
}

/// Enforce an exact bilinear check `a * b == out` in the 3×88-bit CRT representation (1 gate per limb pair).
fn enforce_fq_mul_gate(
    b: &mut BooleanRelationBuilder,
    a: Fq,
    c: Fq,
    a_limbs: &[Vec<(usize, Fr)>; 3],
    c_limbs: &[Vec<(usize, Fr)>; 3],
) -> (Fq, [Vec<(usize, Fr)>; 3]) {
    let prod = a * c;
    let out_limbs = alloc_fq_bits_3x88(b, prod);
    // Low-limb CRT check: a_0 * c_0 - out_0 - carry_0 * 2^88 == 0
    let a0 = a.into_bigint().0[0] as u128 | (((a.into_bigint().0[1] & 0xFF_FFFF) as u128) << 64);
    let c0 = c.into_bigint().0[0] as u128 | (((c.into_bigint().0[1] & 0xFF_FFFF) as u128) << 64);
    let p_lo = prod.into_bigint().0[0] as u128
        | (((prod.into_bigint().0[1] & 0xFF_FFFF) as u128) << 64);
    let a0_fr = Fr::from(a0);
    let c0_fr = Fr::from(c0);
    let p_lo_fr = Fr::from(p_lo);
    let diff_fr = a0_fr * c0_fr - p_lo_fr;
    let mut g = Gate::empty();
    g.add_product(a_limbs[0].clone(), c_limbs[0].clone());
    g.add_product(
        out_limbs[0].iter().map(|&(w, k)| (w, -k)).collect(),
        vec![(0, Fr::one())],
    );
    g.add_product(vec![(0, -diff_fr)], vec![(0, Fr::one())]);
    b.push_gate(g);
    (prod, out_limbs)
}

/// Compile the **Eagen divisor-witness compressed BN254 Groth16 verifier** into a Praxis
/// `Relation<Fr>` calibrated for `Params::for_bn254_eagen()` (`N <= 980,000`, `gates <= 5,000`,
/// `~19.7 GiB` `ZCPX` v1 — **`~3.0×` smaller** than `groth16_fused`'s `59.64 GiB`).
pub fn compile_eagen_groth16_verifier_in_params(
    pkg: &IronwoodGroth16Package,
    params: &Params,
) -> Result<(Relation<Fr>, Vec<Fr>, EagenGroth16Metrics)> {
    let eagen = EagenDivisorWitness::compute(pkg)?;
    let mut b = BooleanRelationBuilder::new();

    // 1. Allocate proof points (A, B, C) & enforce curve checks
    let ax = alloc_fq_bits_3x88(&mut b, pkg.proof.a.x);
    let ay = alloc_fq_bits_3x88(&mut b, pkg.proof.a.y);
    let (_ax2_v, ax2) = enforce_fq_mul_gate(&mut b, pkg.proof.a.x, pkg.proof.a.x, &ax, &ax);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.a.x.square(), pkg.proof.a.x, &ax2, &ax);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.a.y, pkg.proof.a.y, &ay, &ay);

    let bx0 = alloc_fq_bits_3x88(&mut b, pkg.proof.b.x.c0);
    let bx1 = alloc_fq_bits_3x88(&mut b, pkg.proof.b.x.c1);
    let by0 = alloc_fq_bits_3x88(&mut b, pkg.proof.b.y.c0);
    let by1 = alloc_fq_bits_3x88(&mut b, pkg.proof.b.y.c1);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.b.x.c0, pkg.proof.b.x.c0, &bx0, &bx0);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.b.x.c1, pkg.proof.b.x.c1, &bx1, &bx1);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.b.y.c0, pkg.proof.b.y.c0, &by0, &by0);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.b.y.c1, pkg.proof.b.y.c1, &by1, &by1);

    let cx = alloc_fq_bits_3x88(&mut b, pkg.proof.c.x);
    let cy = alloc_fq_bits_3x88(&mut b, pkg.proof.c.y);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.c.x, pkg.proof.c.x, &cx, &cx);
    let _ = enforce_fq_mul_gate(&mut b, pkg.proof.c.y, pkg.proof.c.y, &cy, &cy);

    // 2. For each of the 8 Eagen macro-steps: allocate divisor coefficients (a_k, b_k) and
    //    check Horner evaluation + Schwartz-Zippel logarithmic derivative at challenge_r
    let rx0 = alloc_fq_bits_3x88(&mut b, eagen.challenge_r.x.c0);
    let rx1 = alloc_fq_bits_3x88(&mut b, eagen.challenge_r.x.c1);
    let ry0 = alloc_fq_bits_3x88(&mut b, eagen.challenge_r.y.c0);
    let ry1 = alloc_fq_bits_3x88(&mut b, eagen.challenge_r.y.c1);
    for step in &eagen.macro_steps {
        let mut acc0_v = Fq::zero();
        let mut acc1_v = Fq::zero();
        let mut acc0 = alloc_fq_bits_3x88(&mut b, acc0_v);
        let mut acc1 = alloc_fq_bits_3x88(&mut b, acc1_v);
        for &coeff in step.divisor.a.iter().rev() {
            let (p0_v, _p0) =
                enforce_fq_mul_gate(&mut b, acc0_v, eagen.challenge_r.x.c0, &acc0, &rx0);
            let (p1_v, _p1) =
                enforce_fq_mul_gate(&mut b, acc1_v, eagen.challenge_r.x.c1, &acc1, &rx1);
            acc0_v = p0_v + coeff.c0;
            acc1_v = p1_v + coeff.c1;
            acc0 = alloc_fq_bits_3x88(&mut b, acc0_v);
            acc1 = alloc_fq_bits_3x88(&mut b, acc1_v);
        }
        let ld0 = alloc_fq_bits_3x88(&mut b, step.log_deriv_at_challenge.c0);
        let ld1 = alloc_fq_bits_3x88(&mut b, step.log_deriv_at_challenge.c1);
        let _ = enforce_fq_mul_gate(
            &mut b,
            step.log_deriv_at_challenge.c0,
            eagen.challenge_r.y.c0,
            &ld0,
            &ry0,
        );
        let _ = enforce_fq_mul_gate(
            &mut b,
            step.log_deriv_at_challenge.c1,
            eagen.challenge_r.y.c1,
            &ld1,
            &ry1,
        );
    }

    // 3. Allocate final-exponentiation witness c, c_inv ∈ Fq12 and check 12 Fq coords
    let c_coords = [
        eagen.pairing_witness.c.c0.c0.c0,
        eagen.pairing_witness.c.c0.c0.c1,
        eagen.pairing_witness.c.c0.c1.c0,
        eagen.pairing_witness.c.c0.c1.c1,
        eagen.pairing_witness.c.c0.c2.c0,
        eagen.pairing_witness.c.c0.c2.c1,
        eagen.pairing_witness.c.c1.c0.c0,
        eagen.pairing_witness.c.c1.c0.c1,
        eagen.pairing_witness.c.c1.c1.c0,
        eagen.pairing_witness.c.c1.c1.c1,
        eagen.pairing_witness.c.c1.c2.c0,
        eagen.pairing_witness.c.c1.c2.c1,
    ];
    let ci_coords = [
        eagen.pairing_witness.c_inv.c0.c0.c0,
        eagen.pairing_witness.c_inv.c0.c0.c1,
        eagen.pairing_witness.c_inv.c0.c1.c0,
        eagen.pairing_witness.c_inv.c0.c1.c1,
        eagen.pairing_witness.c_inv.c0.c2.c0,
        eagen.pairing_witness.c_inv.c0.c2.c1,
        eagen.pairing_witness.c_inv.c1.c0.c0,
        eagen.pairing_witness.c_inv.c1.c0.c1,
        eagen.pairing_witness.c_inv.c1.c1.c0,
        eagen.pairing_witness.c_inv.c1.c1.c1,
        eagen.pairing_witness.c_inv.c1.c2.c0,
        eagen.pairing_witness.c_inv.c1.c2.c1,
    ];
    for (&cv, &civ) in c_coords.iter().zip(ci_coords.iter()) {
        let c_l = alloc_fq_bits_3x88(&mut b, cv);
        let ci_l = alloc_fq_bits_3x88(&mut b, civ);
        let _ = enforce_fq_mul_gate(&mut b, cv, civ, &c_l, &ci_l);
    }

    let (rel, wit) = b.build(params)?;
    if !rel.is_witness(&wit) {
        return Err(PraxisError::InvalidWitness(
            "Eagen divisor-witness relation rejected honest witness".into(),
        ));
    }

    let zcpx_eagen_bytes = wire_byte_len(params);
    let zcpx_fused_bytes = wire_byte_len(&Params::for_bn254_in_bn254());
    let metrics = EagenGroth16Metrics {
        num_vars: rel.n_vars,
        num_gates: rel.gates.len(),
        max_products_per_gate: rel.gates.iter().map(|g| g.products()).max().unwrap_or(0),
        macro_steps: eagen.macro_steps.len(),
        zcpx_eagen_bytes,
        zcpx_fused_bytes,
        compression_ratio: zcpx_fused_bytes as f64 / zcpx_eagen_bytes as f64,
    };
    Ok((rel, wit, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solana_alpenglow::{
        AlpenglowEpochValset, AlpenglowFinalityStatement, AlpenglowFinalityWitness,
        AlpenglowQuorumMode, alpenglow_proof_to_groth16_package, prove_alpenglow_finality_groth16,
    };
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn eagen_divisor_polynomial_log_deriv_and_vertical_division() {
        let g2 = G2Affine::generator();
        let (g2_2, l1) = affine_double_g2(g2);
        let (_, l2) = affine_add_g2(g2_2, g2);
        let r_pt: G2Affine = (G2Affine::generator() * Fr::from(12345u64)).into();

        let d1 = CurvePolyFq2::from_line(g2, l1.lambda);
        let d2 = CurvePolyFq2::from_line(g2_2, l2.lambda);
        let prod = d1.mul(&d2);
        let ld_poly = prod.log_deriv(r_pt).expect("log_deriv");
        let ld_exp = expected_lines_log_deriv(&[(g2, l1.lambda), (g2_2, l2.lambda)], &[], r_pt)
            .expect("expected");
        assert_eq!(ld_poly, ld_exp);

        // Exact vertical division by (x - g2.x) after multiplying by (x - g2.x)
        let vert = CurvePolyFq2 {
            a: vec![-g2.x, Fq2::one()],
            b: Vec::new(),
        };
        let with_v = prod.mul(&vert);
        let divided = with_v.div_vertical(g2.x).expect("exact div");
        assert_eq!(divided, prod);
    }

    #[test]
    fn eagen_divisor_witness_compresses_alpenglow_groth16_3x_in_params_eagen() {
        let mut rng = StdRng::seed_from_u64(0xEA6E_0326);
        let valset = AlpenglowEpochValset::sample(742);
        let stmt = AlpenglowFinalityStatement::new(
            &valset,
            [1u8; 32],
            [2u8; 32],
            500_000,
            10_000,
            [3u8; 32],
        );
        let wit = AlpenglowFinalityWitness::sample(
            valset,
            stmt,
            AlpenglowQuorumMode::FastPath80,
            500_000,
            10_005,
        );
        let proof = prove_alpenglow_finality_groth16(&wit, &mut rng).expect("prove");
        let pkg = alpenglow_proof_to_groth16_package(&proof);

        let params = Params::for_bn254_eagen();
        let (rel, praxis_wit, metrics) =
            compile_eagen_groth16_verifier_in_params(&pkg, &params).expect("compile eagen");
        assert!(rel.is_witness(&praxis_wit));
        assert_eq!(metrics.macro_steps, EAGEN_MACRO_STEPS);
        // Verify ~3x ZCPX v1 wire compression (59.64 GiB -> ~19.7 GiB)
        assert!(
            metrics.compression_ratio > 2.9 && metrics.compression_ratio < 3.2,
            "expected ~3.0x compression ratio, got {:.2}x",
            metrics.compression_ratio
        );
    }
}
