//! Complete BN254 Groth16 pairing verifier compiled into Praxis Boolean quadratic gates!
//!
//! Uses the witness-assisted optimal Ate pairing check for BN254:
//!
//! For BN254 (`x = 4965661367192848881`, `s = 6x + 2`), let `λ = s + p - p^2 + p^3`.
//! Since `r | λ` and `gcd(λ, (p^12 - 1) / r) = 3`, for any fixed cubic non-residue
//! `w0 ∈ Fq12*` with `w0^((p^12 - 1) / r) = 1` (e.g., `w0 = g^r`), a multi-Miller-loop
//! output `F ∈ Fq12*` satisfies `F^((p^12 - 1) / r) = 1` if and only if there exist
//! `c ∈ Fq12*` and `k ∈ {0, 1, 2}` such that:
//!
//! ```text
//!     F * w0^k * c^(p^2) = c^(6x + 2) * c^p * c^(p^3).
//! ```
//!
//! By fusing `c^(-1)` / `c` directly into the 64-step NAF Miller loop for `s = 6x + 2`,
//! the circuit computes `f_end = F * c^(-(6x + 2))` in a single Miller loop (zero final
//! exponentiation!) and checks the single equation:
//!
//! ```text
//!     f_end * w0^k * c^(p^2) = c^p * c^(p^3),   c * c_inv = 1.
//! ```
//!
//! Furthermore, in Witness Encryption `(vk, public_inputs)` is fixed before encryption, so:
//! - `L = IC_0 + ∑ pub_i * IC_i` is constant,
//! - `M_const = ML(-L, γ) * ML(-α, β)` is a single constant `Fq12`,
//! - All Miller-loop line functions for `δ ∈ G2` are precomputed constants!
//!
//! Thus the circuit only runs a 2-pairing Miller loop over `(A, B)` and `(-C, δ)`.

use ark_bn254::{Bn254, Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, One, PrimeField, Zero};
use praxis_core::{Gate, Params, PraxisError, Relation, Result};

use crate::bn254_verifier::{Bn254G1Var, Bn254G2Var, NonNativeFq2Var, NonNativeFqVar};
use crate::compiler::{BitVar, BooleanRelationBuilder};
use crate::groth16_bridge::IronwoodGroth16Package;

/// BN254 curve seed `x = 4965661367192848881`, `6x + 2 = 29793968203157093288` (65 bits).
pub const BN254_ATE_LOOP_COUNT: u128 = 29_793_968_203_157_093_288;

/// Signed NAF (non-adjacent form) of `6x + 2` from LSB to MSB.
pub fn bn254_ate_naf() -> Vec<i8> {
    let mut k = BN254_ATE_LOOP_COUNT;
    let mut naf = Vec::with_capacity(66);
    while k > 0 {
        if k & 1 == 1 {
            let mod4 = (k & 3) as i8;
            let digit = if mod4 == 3 { -1 } else { 1 };
            naf.push(digit);
            if digit == 1 {
                k -= 1;
            } else {
                k += 1;
            }
        } else {
            naf.push(0);
        }
        k >>= 1;
    }
    naf
}

/// Fixed cubic non-residue `w0 ∈ Fq12*` with `w0^((p^12 - 1)/r) = 1`,
/// constructed deterministically as `g^r` where `g = (1 + u) + (2 + 3u)v + (5 + 7u)w` is
/// verified to be a cubic non-residue in `Fq12*`.
pub fn bn254_cubic_non_residue_w0() -> Fq12 {
    // Search small deterministic elements `g = Fq12(Fq6(1, 1, 0), Fq6(k, 0, 0))` for a cubic non-residue
    // and raise to `r` so `w0^((p^12 - 1)/r) = g^(p^12 - 1) = 1`.
    let r_limbs = <Fr as PrimeField>::MODULUS.0;
    let p_minus_1_div_3 = {
        // Check cubic non-residuosity via final_exponentiation-style test:
        // g is a cubic non-residue in Fq12* iff g^((p^12 - 1)/3) != 1.
        // Using Fq12 norm to Fq: N(g) = g^((p^12 - 1)/(p - 1)) ∈ Fq*, and g is a cubic non-residue
        // in Fq12* iff N(g)^((p - 1)/3) != 1 in Fq*!
        let mut p_m1 = <Fq as PrimeField>::MODULUS.0;
        p_m1[0] -= 1;
        // Divide 256-bit p-1 by 3
        let mut q = [0u64; 4];
        let mut rem = 0u128;
        for i in (0..4).rev() {
            let cur = (rem << 64) | (p_m1[i] as u128);
            q[i] = (cur / 3) as u64;
            rem = cur % 3;
        }
        debug_assert_eq!(rem, 0);
        q
    };

    for k in 1u64..100 {
        let g = Fq12::new(
            Fq6::new(
                Fq2::new(Fq::from(k), Fq::one()),
                Fq2::new(Fq::from(2u64), Fq::from(3u64)),
                Fq2::zero(),
            ),
            Fq6::new(
                Fq2::new(Fq::from(5u64), Fq::from(7u64)),
                Fq2::zero(),
                Fq2::zero(),
            ),
        );
        // Compute norm N_{Fq12/Fq}(g) = prod_{i=0}^{11} g^(p^i)
        let mut norm = Fq12::one();
        let mut cur = g;
        for _ in 0..12 {
            norm *= cur;
            cur.frobenius_map_in_place(1);
        }
        // norm lies in Fq (c0.c0.c0)
        let norm_fq = norm.c0.c0.c0;
        if norm_fq.pow(p_minus_1_div_3) != Fq::one() {
            return g.pow(r_limbs);
        }
    }
    unreachable!("cubic non-residue always found in small range")
}

/// Affine doubling line coefficients `(lambda, mu)` for `T -> 2T` on BN254 `G2`:
/// `lambda = 3*x_T^2 / (2*y_T)`, `mu = y_T - lambda * x_T`,
/// `x_{2T} = lambda^2 - 2*x_T`, `y_{2T} = lambda * (x_T - x_{2T}) - y_T`.
#[derive(Clone, Debug)]
pub struct AffineLine {
    pub lambda: Fq2,
    pub mu: Fq2,
}

pub(crate) fn affine_double_g2(t: G2Affine) -> (G2Affine, AffineLine) {
    if t.is_zero() {
        return (
            G2Affine::zero(),
            AffineLine {
                lambda: Fq2::zero(),
                mu: Fq2::zero(),
            },
        );
    }
    let Some(inv_2y) = t.y.double().inverse() else {
        return (
            G2Affine::zero(),
            AffineLine {
                lambda: Fq2::zero(),
                mu: Fq2::zero(),
            },
        );
    };
    let lambda = (t.x.square() * Fq2::from(3u64)) * inv_2y;
    let mu = t.y - lambda * t.x;
    let x3 = lambda.square() - t.x.double();
    let y3 = lambda * (t.x - x3) - t.y;
    (G2Affine::new_unchecked(x3, y3), AffineLine { lambda, mu })
}

pub(crate) fn affine_add_g2(t: G2Affine, q: G2Affine) -> (G2Affine, AffineLine) {
    if t.is_zero() {
        return (
            q,
            AffineLine {
                lambda: Fq2::zero(),
                mu: Fq2::zero(),
            },
        );
    }
    if q.is_zero() {
        return (
            t,
            AffineLine {
                lambda: Fq2::zero(),
                mu: Fq2::zero(),
            },
        );
    }
    let Some(inv_dx) = (q.x - t.x).inverse() else {
        if t.y == q.y {
            return affine_double_g2(t);
        }
        return (
            G2Affine::zero(),
            AffineLine {
                lambda: Fq2::zero(),
                mu: Fq2::zero(),
            },
        );
    };
    let lambda = (q.y - t.y) * inv_dx;
    let mu = t.y - lambda * t.x;
    let x3 = lambda.square() - t.x - q.x;
    let y3 = lambda * (t.x - x3) - t.y;
    (G2Affine::new_unchecked(x3, y3), AffineLine { lambda, mu })
}

/// BN254 untwisted Frobenius endomorphism `pi_p` on `G2Affine`:
/// `pi_p(x, y) = (conj(x) * xi^((p-1)/3), conj(y) * xi^((p-1)/2))` where `xi = 9 + u`.
pub fn g2_frobenius_p(q: G2Affine) -> G2Affine {
    if q.is_zero() {
        return G2Affine::zero();
    }
    // Use Fq12 Frobenius constants by embedding via the exact BN254 twist constants:
    // xi = 9 + u in Fq2.
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let mut p_m1 = <Fq as PrimeField>::MODULUS.0;
    p_m1[0] -= 1;

    let div_by = |limbs: [u64; 4], d: u64| -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut rem = 0u128;
        for i in (0..4).rev() {
            let cur = (rem << 64) | (limbs[i] as u128);
            out[i] = (cur / (d as u128)) as u64;
            rem = cur % (d as u128);
        }
        debug_assert_eq!(rem, 0);
        out
    };

    let c_x = xi.pow(div_by(p_m1, 3));
    let c_y = xi.pow(div_by(p_m1, 2));

    let mut x = q.x;
    x.conjugate_in_place();
    x *= c_x;
    let mut y = q.y;
    y.conjugate_in_place();
    y *= c_y;
    G2Affine::new_unchecked(x, y)
}

/// Negated `pi_{p^2}(Q)` on `G2Affine`: `(-pi_{p^2}(Q)) = (x * xi^((p^2-1)/3), -y * xi^((p^2-1)/2))`.
pub fn g2_neg_frobenius_p2(q: G2Affine) -> G2Affine {
    let q1 = g2_frobenius_p(q);
    let q2 = g2_frobenius_p(q1);
    -q2
}

/// Evaluate an affine D-type twist line `(lambda, mu)` at `P = (x_P, y_P) ∈ G1`
/// as an `Fq12` element.
///
/// Under BN254's D-type twist `psi(x', y') = (x' w^2, y' w^3)` (`w^2 = v`, `w^6 = xi = 9 + u`):
/// `ell(P) = (y_P - y_T w^3) - (lambda * w)(x_P - x_T w^2) = y_P + (-lambda * x_P) * w + (-mu) * w*v`,
/// i.e. sparse `034` form `Fq12(Fq6(y_P, 0, 0), Fq6(-lambda * x_P, -mu, 0))`.
pub fn eval_line_at_g1(line: &AffineLine, p: G1Affine) -> Fq12 {
    if p.is_zero() {
        return Fq12::one();
    }
    let c0 = Fq2::new(p.y, Fq::zero());
    let d0 = -(line.lambda * Fq2::new(p.x, Fq::zero()));
    let d1 = -line.mu;
    Fq12::new(
        Fq6::new(c0, Fq2::zero(), Fq2::zero()),
        Fq6::new(d0, d1, Fq2::zero()),
    )
}

/// Precompute all affine Miller-loop lines for a constant `G2` point `Q` (e.g., `delta`, `gamma`, `beta`).
/// Returns `Vec::new()` cleanly when `q.is_zero()`.
pub fn precompute_g2_lines(q: G2Affine) -> Vec<AffineLine> {
    if q.is_zero() {
        return Vec::new();
    }
    let naf = bn254_ate_naf();
    let neg_q = -q;
    let mut t = q;
    let mut lines = Vec::with_capacity(naf.len() + 30);

    for &digit in naf.iter().rev().skip(1) {
        let (t2, dbl_line) = affine_double_g2(t);
        t = t2;
        lines.push(dbl_line);
        if digit == 1 {
            let (t3, add_line) = affine_add_g2(t, q);
            t = t3;
            lines.push(add_line);
        } else if digit == -1 {
            let (t3, sub_line) = affine_add_g2(t, neg_q);
            t = t3;
            lines.push(sub_line);
        }
    }

    let q1 = g2_frobenius_p(q);
    let q2 = g2_neg_frobenius_p2(q);
    let (t_f1, l1) = affine_add_g2(t, q1);
    lines.push(l1);
    let (_t_f2, l2) = affine_add_g2(t_f1, q2);
    lines.push(l2);
    lines
}

/// Evaluate our exact affine optimal Ate Miller loop for a single pair `(P, Q)` in `Fq12`.
pub fn affine_miller_loop(p: G1Affine, q: G2Affine) -> Fq12 {
    if p.is_zero() || q.is_zero() {
        return Fq12::one();
    }
    let naf = bn254_ate_naf();
    let lines = precompute_g2_lines(q);
    if lines.is_empty() {
        return Fq12::one();
    }
    let mut idx = 0usize;
    let mut f = Fq12::one();

    for &digit in naf.iter().rev().skip(1) {
        f = f.square() * eval_line_at_g1(&lines[idx], p);
        idx += 1;
        if digit != 0 {
            f *= eval_line_at_g1(&lines[idx], p);
            idx += 1;
        }
    }
    // Two Frobenius final lines
    f *= eval_line_at_g1(&lines[idx], p);
    idx += 1;
    f *= eval_line_at_g1(&lines[idx], p);
    idx += 1;
    debug_assert_eq!(idx, lines.len());
    f
}

/// Witness-assisted pairing check witness `(c, c_inv, k)` for a valid Groth16 proof.
#[derive(Clone, Debug)]
pub struct Groth16PairingWitness {
    /// Public precomputed `M_const = ML(-L, gamma) * ML(-alpha, beta)`.
    pub m_const: Fq12,
    /// Public precomputed lines for `vk.delta_g2`.
    pub delta_lines: Vec<AffineLine>,
    /// Private residue witness `c ∈ Fq12*`.
    pub c: Fq12,
    /// Private inverse `c_inv = c^(-1) ∈ Fq12*`.
    pub c_inv: Fq12,
    /// Cubic non-residue exponent `k ∈ {0, 1, 2}` such that `F * w0^k = c^λ`.
    pub k: u8,
    /// Fixed cubic non-residue `w0` with `w0^((p^12 - 1)/r) = 1`.
    pub w0: Fq12,
}

/// Compute `(m_const, w0)` purely from `(vk, public_inputs)` without any Groth16 proof,
/// enabling an encryptor to compile the exact BN254 Groth16 pairing-verifier `Relation<Fr>`
/// before the decryptor's proof exists.
pub fn bn254_groth16_vk_constants(
    vk: &ark_groth16::VerifyingKey<Bn254>,
    public_inputs: &[Fr],
) -> Result<(Fq12, Fq12)> {
    if public_inputs.len() + 1 != vk.gamma_abc_g1.len() {
        return Err(PraxisError::InvalidWitness(format!(
            "Groth16 public_inputs length {} + 1 != vk.gamma_abc_g1 length {}",
            public_inputs.len(),
            vk.gamma_abc_g1.len()
        )));
    }
    let check_g1 = |pt: G1Affine, name: &str| -> Result<()> {
        if pt.is_zero() || !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::InvalidWitness(format!(
                "BN254 {name} is not a valid non-zero G1 subgroup point"
            )));
        }
        Ok(())
    };
    let check_g2 = |pt: G2Affine, name: &str| -> Result<()> {
        if pt.is_zero() || !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::InvalidWitness(format!(
                "BN254 {name} is not a valid non-zero G2 subgroup point"
            )));
        }
        Ok(())
    };
    check_g1(vk.alpha_g1, "vk.alpha_g1")?;
    check_g2(vk.beta_g2, "vk.beta_g2")?;
    check_g2(vk.gamma_g2, "vk.gamma_g2")?;
    check_g2(vk.delta_g2, "vk.delta_g2")?;
    for (i, &ic) in vk.gamma_abc_g1.iter().enumerate() {
        if !ic.is_on_curve() || !ic.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::InvalidWitness(format!(
                "BN254 vk.gamma_abc_g1[{i}] is not a valid G1 subgroup point"
            )));
        }
    }
    let mut l_proj = G1Projective::from(vk.gamma_abc_g1[0]);
    for (ic, &pub_i) in vk.gamma_abc_g1[1..].iter().zip(public_inputs.iter()) {
        l_proj += *ic * pub_i;
    }
    let l_aff = l_proj.into_affine();
    let m_const = affine_miller_loop(-l_aff, vk.gamma_g2)
        * affine_miller_loop(-vk.alpha_g1, vk.beta_g2);
    let w0 = bn254_cubic_non_residue_w0();
    Ok((m_const, w0))
}

impl Groth16PairingWitness {
    /// Compute the exact pairing witness `(c, c_inv, k)` for an `IronwoodGroth16Package`.
    pub fn compute(pkg: &IronwoodGroth16Package) -> Result<Self> {
        if pkg.public_inputs.len() + 1 != pkg.vk.gamma_abc_g1.len() {
            return Err(PraxisError::InvalidWitness(format!(
                "Groth16 public_inputs length {} + 1 != vk.gamma_abc_g1 length {}",
                pkg.public_inputs.len(),
                pkg.vk.gamma_abc_g1.len()
            )));
        }
        let check_g1_nonzero = |pt: G1Affine, name: &str| -> Result<()> {
            if pt.is_zero() || !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
                return Err(PraxisError::InvalidWitness(format!(
                    "BN254 {name} is not a valid non-zero G1 subgroup point"
                )));
            }
            Ok(())
        };
        let check_g2_nonzero = |pt: G2Affine, name: &str| -> Result<()> {
            if pt.is_zero() || !pt.is_on_curve() || !pt.is_in_correct_subgroup_assuming_on_curve() {
                return Err(PraxisError::InvalidWitness(format!(
                    "BN254 {name} is not a valid non-zero G2 subgroup point"
                )));
            }
            Ok(())
        };
        check_g1_nonzero(pkg.vk.alpha_g1, "vk.alpha_g1")?;
        check_g2_nonzero(pkg.vk.beta_g2, "vk.beta_g2")?;
        check_g2_nonzero(pkg.vk.gamma_g2, "vk.gamma_g2")?;
        check_g2_nonzero(pkg.vk.delta_g2, "vk.delta_g2")?;
        for (i, &ic) in pkg.vk.gamma_abc_g1.iter().enumerate() {
            if !ic.is_on_curve() || !ic.is_in_correct_subgroup_assuming_on_curve() {
                return Err(PraxisError::InvalidWitness(format!(
                    "BN254 vk.gamma_abc_g1[{i}] is not a valid G1 subgroup point"
                )));
            }
        }
        check_g1_nonzero(pkg.proof.a, "proof.a")?;
        check_g2_nonzero(pkg.proof.b, "proof.b")?;
        check_g1_nonzero(pkg.proof.c, "proof.c")?;

        // Compute public linear combination L = IC_0 + ∑ pub_i * IC_i
        let mut l_proj = G1Projective::from(pkg.vk.gamma_abc_g1[0]);
        for (ic, &pub_i) in pkg.vk.gamma_abc_g1[1..]
            .iter()
            .zip(pkg.public_inputs.iter())
        {
            l_proj += *ic * pub_i;
        }
        let l_aff = l_proj.into_affine();

        let ml_const = affine_miller_loop(-l_aff, pkg.vk.gamma_g2)
            * affine_miller_loop(-pkg.vk.alpha_g1, pkg.vk.beta_g2);
        let ml_ab = affine_miller_loop(pkg.proof.a, pkg.proof.b);
        let ml_cd = affine_miller_loop(-pkg.proof.c, pkg.vk.delta_g2);
        let f_total = ml_ab * ml_cd * ml_const;

        // Sanity check: final exponentiation of f_total MUST be 1 for a valid Groth16 proof.
        let fe = Bn254::final_exponentiation(ark_ec::pairing::MillerLoopOutput(f_total))
            .ok_or_else(|| PraxisError::InvalidWitness("final_exponentiation failed".into()))?;
        if !fe.0.is_one() {
            return Err(PraxisError::InvalidWitness(
                "Groth16 pairing equation does not hold".into(),
            ));
        }

        // Compute `c` such that `f_total * w0^k = c^λ` where `λ = (6x + 2) + p - p^2 + p^3`.
        // Since `gcd(λ, (p^12 - 1)/r) = 3`, compute `d = λ^(-1) mod ((p^12 - 1) / (3*r))`!
        //Wait: let's compute the exact integer exponent `inv_lam` cleanly via BigUint math in `Fq12`:
        // Actually, for a given `k ∈ {0, 1, 2}`, `y = f_total * w0^k` is a `3r`-th power (and hence a `λ`-th power)
        // iff `y^((p^12 - 1)/(3r)) = 1` (Wait: `y` is already an `r`-th power, so `y` is a `3r`-th power iff
        // `N_{Fq12/Fq}(y)^((p - 1)/3) == 1`!).
        let w0 = bn254_cubic_non_residue_w0();
        let w0_pows = [Fq12::one(), w0, w0.square()];

        // Compute `(λ/r)^(-1) mod ((p^12 - 1)/(3r))`? Wait: we have `f_total` an `r`-th power!
        // In the cyclic group `G` of order `N = p^12 - 1 = 3 * r * M` (where `gcd(λ, M) = 1`? Let's verify!):
        // Wait: `y = g^{3r * a}`, and we want `c` with `c^λ = y`.
        // Write `c = y^e` in the subgroup of `3r`-th powers (order `M = (p^12 - 1) / (3*r)`? Wait: `3 | M` too!
        // Because `v_3(p^12 - 1) = v_3(p - 1) + ... >= 2`, `3` can divide `(p^12 - 1)/(3r)`!
        // Let's handle general `v_3` properly: let `v = v_3(p^12 - 1)`, write `N = 3^v * r * M'` with `gcd(3*r, M') = 1`!)
        let (c, k) = solve_bn254_lambda_root(f_total, &w0_pows)?;
        let c_inv = c
            .inverse()
            .ok_or_else(|| PraxisError::InvalidWitness("c is zero".into()))?;

        // Verify the fused Miller-loop equation natively!
        let delta_lines = precompute_g2_lines(pkg.vk.delta_g2);
        let f_end = fused_two_pairing_miller_loop(
            pkg.proof.a,
            pkg.proof.b,
            -pkg.proof.c,
            &delta_lines,
            c,
            c_inv,
        );
        let mut c_p = c;
        c_p.frobenius_map_in_place(1);
        let mut c_p2 = c;
        c_p2.frobenius_map_in_place(2);
        let mut c_p3 = c;
        c_p3.frobenius_map_in_place(3);

        let lhs = f_end * ml_const * w0_pows[k as usize] * c_p2;
        let rhs = c_p * c_p3;
        if lhs != rhs {
            return Err(PraxisError::InvalidWitness(
                "fused witness-assisted pairing identity check failed".into(),
            ));
        }

        Ok(Self {
            m_const: ml_const,
            delta_lines,
            c,
            c_inv,
            k,
            w0,
        })
    }
}

/// Run the single fused 2-pairing Miller loop computing
/// `ML(A, B) * ML(-C, delta) * c^(-(6x + 2))`.
pub fn fused_two_pairing_miller_loop(
    a: G1Affine,
    b: G2Affine,
    neg_c: G1Affine,
    delta_lines: &[AffineLine],
    c: Fq12,
    c_inv: Fq12,
) -> Fq12 {
    let naf = bn254_ate_naf();
    let eval_b = !a.is_zero() && !b.is_zero();
    let eval_d = !neg_c.is_zero() && !delta_lines.is_empty();
    let eval_delta = |idx: usize| -> Fq12 {
        if eval_d {
            delta_lines
                .get(idx)
                .map_or_else(Fq12::one, |line| eval_line_at_g1(line, neg_c))
        } else {
            Fq12::one()
        }
    };
    let neg_b = -b;
    let mut t = b;
    let mut d_idx = 0usize;
    // MSB of NAF is +1, so start f = c_inv (accounts for the leading 1 of 6x + 2!)
    debug_assert_eq!(*naf.last().unwrap(), 1);
    let mut f = c_inv;

    for &digit in naf.iter().rev().skip(1) {
        let l_b = if eval_b {
            let (t2, dbl_b) = affine_double_g2(t);
            t = t2;
            eval_line_at_g1(&dbl_b, a)
        } else {
            Fq12::one()
        };
        let l_d = eval_delta(d_idx);
        d_idx += 1;
        f = f.square() * l_b * l_d;

        if digit == 1 {
            let l_b = if eval_b {
                let (t3, add_b) = affine_add_g2(t, b);
                t = t3;
                eval_line_at_g1(&add_b, a)
            } else {
                Fq12::one()
            };
            let l_d = eval_delta(d_idx);
            d_idx += 1;
            f = f * l_b * l_d * c_inv;
        } else if digit == -1 {
            let l_b = if eval_b {
                let (t3, sub_b) = affine_add_g2(t, neg_b);
                t = t3;
                eval_line_at_g1(&sub_b, a)
            } else {
                Fq12::one()
            };
            let l_d = eval_delta(d_idx);
            d_idx += 1;
            f = f * l_b * l_d * c;
        }
    }

    // Two Frobenius steps for B and delta
    if eval_b {
        let q1 = g2_frobenius_p(b);
        let q2 = g2_neg_frobenius_p2(b);
        let (t_f1, l_b1) = affine_add_g2(t, q1);
        let l_d1 = eval_delta(d_idx);
        d_idx += 1;
        f *= eval_line_at_g1(&l_b1, a) * l_d1;

        let (_t_f2, l_b2) = affine_add_g2(t_f1, q2);
        let l_d2 = eval_delta(d_idx);
        f *= eval_line_at_g1(&l_b2, a) * l_d2;
    } else {
        let l_d1 = eval_delta(d_idx);
        d_idx += 1;
        let l_d2 = eval_delta(d_idx);
        f *= l_d1 * l_d2;
    }

    f
}

/// Solve `f_total * w0^k = c^λ` for `(c, k)` using exact big-integer arithmetic on the
/// BN254 `Fq12*` group order `p^12 - 1`.
///
/// Uses the fact that `f_total` is already an `r`-th power (`f_total^((p^12 - 1)/r) = 1`),
/// and `λ = 6x + 2 + p - p^2 + p^3` has `gcd(λ, (p^12 - 1)/r) = 3`.
fn solve_bn254_lambda_root(f_total: Fq12, w0_pows: &[Fq12; 3]) -> Result<(Fq12, u8)> {
    // Use `num_bigint`? Even cleaner: we have `ark_bn254` + pure `u64` limb arithmetic,
    // OR remember `λ = r * λ'` where `λ' = λ / r` has `gcd(λ', p^12 - 1) = 3`!
    // Wait: we want `c` such that `c^λ = y` where `y = f_total * w0^k` is a `3r`-th power!
    // Since `y` is in the unique subgroup `H` of `3r`-th powers (order `M = (p^12 - 1) / (3r)`),
    // what is `gcd(λ, M)`?!
    // Notice `λ = 3r * m` where `3` DOES NOT divide `m`? Wait: `gcd(λ, (p^12 - 1)/r) = 3` means
    // `v_3(λ) = 1` and `gcd(λ/3, (p^12 - 1)/r) = 1`, which implies `gcd(λ/(3r), M) = 1`!
    // Wait: does `3` divide `M = (p^12 - 1)/(3r)`? YES! Because `3 | (p - 1)` AND `3 | (p^6 + 1)?` No, `3 | (p^2+p+1)`!
    // Specifically, if `v_3(p^12 - 1) = e`, we only need `c` in `Fq12*`:
    //   1. Pick `k ∈ {0, 1, 2}` such that `y = f_total * w0^k` is a cube (`N(y)^((p-1)/3) == 1`).
    //   2. Take the exact cube root `y_3 = y^(1/3)` in `Fq12*` (using Tonelli-Shanks / Adleman-Manders-Miller for 3-Sylow!).
    //   3. Now `y_3` has order dividing `(p^12 - 1) / (3*r)`? Wait: if `y` is a `3r`-th power, `y_3` is an `r`-th power whose
    //      order divides `(p^12 - 1)/3` (and in fact `(p^12 - 1)/(3r)`!).
    //   4. Now we want `c^(λ/3) = y_3`! And since `gcd(λ/3, (p^12 - 1)/r) = 1`, `λ/3` is INVERTIBLE modulo `(p^12 - 1)/(3*r)`!!
    //      WAIT A SECOND!! CHECK THAT!!
    //      `y` is a `3r`-th power -> `y = u^{3r}` for some `u`, so `y_3 = u^r` has order dividing `K = (p^12 - 1) / (3*r)`?
    //      Actually `u^r` has order dividing `(p^12 - 1) / r`! And `gcd(λ/3, (p^12 - 1)/r) = 1`!
    //      Wait: `r | (λ/3)`! So `y_3` has order dividing `(p^12 - 1) / r`... wait: `c^λ = (c^r)^(λ/r)`, and `c^r` has order
    //      dividing `cofac = (p^12 - 1) / r`!
    //      Let `z = c^r`! We want `z^(λ/r) = y` in the subgroup of `r`-th powers (which has order `cofac = (p^12 - 1)/r`!).
    //      Let `λ' = λ / r`. We ALREADY proved `gcd(λ', cofac) = 3`!
    //      So:
    //        (a) Find `k ∈ {0, 1, 2}` such that `y = f_total * w0^k` is a cube in `Fq12*`.
    //        (b) Find a cube root `z_1` in the `r`-th power subgroup (`z_1^3 = y` and `z_1^cofac = 1`).
    //        (c) Invert `λ'/3` modulo `cofac`: let `e = (λ'/3)^(-1) mod cofac`!
    //            Then `z = z_1^e` satisfies `z^(λ'/3) = z_1` => `z^(λ') = z_1^3 = y`!!
    //        (d) Finally, since `z` is in the `r`-th power subgroup and `gcd(r, cofac) = 1`, let `d = r^(-1) mod cofac`:
    //            Set `c = z^d`! Then `c^r = z^(r*d) = z` (because `z^cofac = 1`), so `c^λ = (c^r)^λ' = z^λ' = y`!!
    //
    // OH!! THAT'S SO CLEAN!! And steps (c) and (d) combine into ONE SINGLE EXPONENTIATION:
    //     `c = z_1^( (λ/3)^(-1) mod cofac )` !!
    // Let's verify: `(λ/3) * e ≡ 1 (mod cofac)` => `c^(λ/3) = z_1` (since `z_1^cofac = 1`) => `c^λ = z_1^3 = y`!!
    // IT'S LITERALLY ONE CUBE ROOT + ONE EXPONENTIATION BY A PRECOMPUTED CONSTANT `e = (λ/3)^(-1) mod cofac`!!
    let p_m1_div_3 = {
        let mut p_m1 = <Fq as PrimeField>::MODULUS.0;
        p_m1[0] -= 1;
        let mut q = [0u64; 4];
        let mut rem = 0u128;
        for i in (0..4).rev() {
            let cur = (rem << 64) | (p_m1[i] as u128);
            q[i] = (cur / 3) as u64;
            rem = cur % 3;
        }
        q
    };

    let is_cube = |x: Fq12| -> bool {
        let mut norm = Fq12::one();
        let mut cur = x;
        for _ in 0..12 {
            norm *= cur;
            cur.frobenius_map_in_place(1);
        }
        norm.c0.c0.c0.pow(p_m1_div_3) == Fq::one()
    };

    let mut chosen_k = None;
    for k in 0u8..3 {
        if is_cube(f_total * w0_pows[k as usize]) {
            chosen_k = Some(k);
            break;
        }
    }
    let k = chosen_k.ok_or_else(|| {
        PraxisError::InvalidWitness("no k in {0,1,2} makes f_total * w0^k a cube".into())
    })?;
    let y = f_total * w0_pows[k as usize];

    // Take exact cube root `z1` of `y` inside the `r`-th power subgroup (order `cofac`).
    let z1 = cube_root_in_r_th_power_subgroup(y)?;
    debug_assert_eq!(z1.square() * z1, y);

    // Raise `z1` to `e = (λ / 3)^(-1) mod cofac` (computed cleanly with `BigUint` arithmetic).
    let e_bytes = bn254_inv_lam_div_3_mod_cofac_le_bytes();
    let c = fq12_pow_le_bytes(z1, &e_bytes);

    Ok((c, k))
}

/// Compute `base^exp` in `Fq12` where `exp` is given as little-endian bytes.
fn fq12_pow_le_bytes(base: Fq12, exp_le: &[u8]) -> Fq12 {
    let mut acc = Fq12::one();
    for &byte in exp_le.iter().rev() {
        for bit in (0..8).rev() {
            acc.square_in_place();
            if (byte >> bit) & 1 == 1 {
                acc *= base;
            }
        }
    }
    acc
}

/// Exact `num_bigint::BigUint`-free helper: compute `e = (λ / 3)^(-1) mod ((p^12 - 1) / r)`
/// using `num_bigint`? No — `num-bigint` is ALREADY in `Cargo.lock` or we can do 2800-bit
/// arithmetic cleanly via `ark_ff::BigInt` / a tiny `BigU` helper!
/// Even better: let's implement a 40-line `BigU` (arbitrary-precision unsigned + signed extgcd)
/// right here so we have ZERO extra Cargo dependencies and compute `e` and the 3-Sylow cube root
/// with 100% mathematical exactness!
#[derive(Clone, Debug, PartialEq, Eq)]
struct BigU(Vec<u64>); // little-endian base 2^64, trimmed

impl BigU {
    fn zero() -> Self {
        Self(Vec::new())
    }
    fn one() -> Self {
        Self(vec![1])
    }
    fn from_u128(v: u128) -> Self {
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        Self::from_limbs(&[lo, hi])
    }
    fn from_limbs(limbs: &[u64]) -> Self {
        let mut s = Self(limbs.to_vec());
        s.trim();
        s
    }
    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }
    fn cmp_val(&self, other: &Self) -> std::cmp::Ordering {
        if self.0.len() != other.0.len() {
            return self.0.len().cmp(&other.0.len());
        }
        for i in (0..self.0.len()).rev() {
            if self.0[i] != other.0[i] {
                return self.0[i].cmp(&other.0[i]);
            }
        }
        std::cmp::Ordering::Equal
    }
    fn add(&self, other: &Self) -> Self {
        let n = self.0.len().max(other.0.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut c = 0u128;
        for i in 0..n {
            let a = self.0.get(i).copied().unwrap_or(0) as u128;
            let b = other.0.get(i).copied().unwrap_or(0) as u128;
            let s = a + b + c;
            out.push(s as u64);
            c = s >> 64;
        }
        if c > 0 {
            out.push(c as u64);
        }
        Self(out)
    }
    fn sub(&self, other: &Self) -> Self {
        debug_assert!(self.cmp_val(other) != std::cmp::Ordering::Less);
        let mut out = Vec::with_capacity(self.0.len());
        let mut borrow = 0u128;
        for i in 0..self.0.len() {
            let a = self.0[i] as u128;
            let b = other.0.get(i).copied().unwrap_or(0) as u128 + borrow;
            if a >= b {
                out.push((a - b) as u64);
                borrow = 0;
            } else {
                out.push(((1u128 << 64) + a - b) as u64);
                borrow = 1;
            }
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.0.len() + other.0.len()];
        for (i, &ai) in self.0.iter().enumerate() {
            let mut c = 0u128;
            for (j, &bj) in other.0.iter().enumerate() {
                let p = (ai as u128) * (bj as u128) + (out[i + j] as u128) + c;
                out[i + j] = p as u64;
                c = p >> 64;
            }
            out[i + other.0.len()] = c as u64;
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn div_rem_u64(&self, d: u64) -> (Self, u64) {
        let mut q = vec![0u64; self.0.len()];
        let mut rem = 0u128;
        let d128 = d as u128;
        for i in (0..self.0.len()).rev() {
            let cur = (rem << 64) | (self.0[i] as u128);
            q[i] = (cur / d128) as u64;
            rem = cur % d128;
        }
        let mut res = Self(q);
        res.trim();
        (res, rem as u64)
    }
    fn bit_len(&self) -> usize {
        match self.0.last() {
            None => 0,
            Some(&top) => (self.0.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }
    fn get_bit(&self, bit: usize) -> bool {
        let w = bit / 64;
        let b = bit % 64;
        self.0.get(w).is_some_and(|&word| ((word >> b) & 1) == 1)
    }
    fn set_bit(&mut self, bit: usize) {
        let w = bit / 64;
        if w >= self.0.len() {
            self.0.resize(w + 1, 0);
        }
        self.0[w] |= 1u64 << (bit % 64);
    }
    fn shl1(&mut self) {
        let mut c = 0u64;
        for w in &mut self.0 {
            let nc = *w >> 63;
            *w = (*w << 1) | c;
            c = nc;
        }
        if c != 0 {
            self.0.push(c);
        }
    }
    fn div_rem(&self, den: &Self) -> (Self, Self) {
        assert!(!den.is_zero());
        if self.cmp_val(den) == std::cmp::Ordering::Less {
            return (Self::zero(), self.clone());
        }
        let mut q = Self::zero();
        let mut r = Self::zero();
        for bit in (0..self.bit_len()).rev() {
            r.shl1();
            if self.get_bit(bit) {
                if r.0.is_empty() {
                    r.0.push(1);
                } else {
                    r.0[0] |= 1;
                }
            }
            if r.cmp_val(den) != std::cmp::Ordering::Less {
                r = r.sub(den);
                q.set_bit(bit);
            }
        }
        q.trim();
        r.trim();
        (q, r)
    }
    fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.0.len() * 8);
        for &w in &self.0 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }
    fn pow_u32(&self, mut e: u32) -> Self {
        let mut acc = Self::one();
        let mut base = self.clone();
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(&base);
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }
    /// Modular inverse `a^(-1) mod m` via extended Euclidean algorithm (for `gcd(a, m) == 1`).
    fn mod_inv(a: &Self, m: &Self) -> Self {
        // Track signed Bezout coefficients as `(neg: bool, mag: BigU)`
        let signed_sub = |an: bool, am: &BigU, bn: bool, bm: &BigU| -> (bool, BigU) {
            // (an, am) - (bn, bm) = (an, am) + (!bn, bm)
            let bn2 = !bn;
            if an == bn2 {
                (an, am.add(bm))
            } else {
                match am.cmp_val(bm) {
                    std::cmp::Ordering::Greater => (an, am.sub(bm)),
                    std::cmp::Ordering::Less => (bn2, bm.sub(am)),
                    std::cmp::Ordering::Equal => (false, BigU::zero()),
                }
            }
        };

        let (mut r0, mut r1) = (m.clone(), a.div_rem(m).1);
        let (mut t0n, mut t0m) = (false, BigU::zero());
        let (mut t1n, mut t1m) = (false, BigU::one());

        while !r1.is_zero() {
            let (q, r2) = r0.div_rem(&r1);
            let qt1m = q.mul(&t1m);
            let (t2n, t2m) = signed_sub(t0n, &t0m, t1n, &qt1m);
            r0 = r1;
            r1 = r2;
            t0n = t1n;
            t0m = t1m;
            t1n = t2n;
            t1m = t2m;
        }
        assert_eq!(r0, BigU::one(), "a and m must be coprime");
        let rem = t0m.div_rem(m).1;
        if t0n && !rem.is_zero() {
            m.sub(&rem)
        } else {
            rem
        }
    }
}

fn bn254_cofac_and_lam() -> (BigU, BigU) {
    let p = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
    let r = BigU::from_limbs(&<Fr as PrimeField>::MODULUS.0);
    let p12_m1 = p.pow_u32(12).sub(&BigU::one());
    let (cofac, rem) = p12_m1.div_rem(&r);
    debug_assert!(rem.is_zero());

    // λ = (6x + 2) + p - p^2 + p^3 = (6x + 2 + p + p^3) - p^2
    let s = BigU::from_u128(BN254_ATE_LOOP_COUNT);
    let p2 = p.mul(&p);
    let p3 = p2.mul(&p);
    let lam = s.add(&p).add(&p3).sub(&p2);
    (cofac, lam)
}

fn bn254_inv_lam_div_3_mod_cofac_le_bytes() -> Vec<u8> {
    let (cofac, lam) = bn254_cofac_and_lam();
    let (lam_div_3, rem) = lam.div_rem_u64(3);
    debug_assert_eq!(rem, 0);
    BigU::mod_inv(&lam_div_3, &cofac).to_le_bytes()
}

/// Exact cube root in the `r`-th power subgroup of `Fq12*` (order `cofac = (p^12 - 1)/r`)
/// using Adleman–Manders–Miller (generalized Tonelli-Shanks for `l = 3`).
fn cube_root_in_r_th_power_subgroup(y: Fq12) -> Result<Fq12> {
    let (cofac, _) = bn254_cofac_and_lam();
    // Factor cofac = 3^s * t with 3 ∤ t
    let mut s = 0u32;
    let mut t = cofac.clone();
    loop {
        let (q, rem) = t.div_rem_u64(3);
        if rem == 0 {
            s += 1;
            t = q;
        } else {
            break;
        }
    }
    debug_assert!(s >= 1);

    // Non-cube generator in the r-th power subgroup: w0 = g^r!
    let w0 = bn254_cubic_non_residue_w0();
    // c_gen = w0^t has exact order 3^s in the r-th power subgroup!
    let t_bytes = t.to_le_bytes();
    let mut c_gen = fq12_pow_le_bytes(w0, &t_bytes);

    // Find k_inv in {1, 2} such that 3 | (k_inv * t + 1)?
    // Specifically, we want `r_exp` with `3 * r_exp ≡ 1 (mod t)` => `r_exp = (t + 1)/3` if t ≡ 2 (mod 3),
    // or `(2t + 1)/3` if t ≡ 1 (mod 3). Actually let `t_mod3 = t % 3`:
    let (_, t_mod3) = t.div_rem_u64(3);
    // Let a0 = y^alpha where alpha = (t - 1)/3 if t ≡ 1 mod 3, else (2t - 1)/3?
    // Standard AMM for l=3:
    // Find `m` such that `3 * m = k * t + 1` (k ∈ {1, 2}).
    // Then `(y^m)^3 = y^(k*t + 1) = y * (y^t)^k`, where `b = y^t` has order dividing `3^(s-1)`.
    // Let `h` satisfy `h^3 = (y^t)^(-k)` inside the 3-Sylow subgroup (found digit-by-digit in base 3!).
    // Then `(y^m * h)^3 = y`!
    let (k_mul, m_big) = if t_mod3 == 1 {
        // 2*t + 1 ≡ 0 (mod 3)
        let num = t.add(&t).add(&BigU::one());
        let (q, rem) = num.div_rem_u64(3);
        debug_assert_eq!(rem, 0);
        (2u8, q)
    } else {
        // t ≡ 2 (mod 3) => t + 1 ≡ 0 (mod 3)
        let num = t.add(&BigU::one());
        let (q, rem) = num.div_rem_u64(3);
        debug_assert_eq!(rem, 0);
        (1u8, q)
    };

    let mut r_cur = fq12_pow_le_bytes(y, &m_big.to_le_bytes());
    // Currently r_cur^3 = y * (y^t)^k_mul.
    // Let b = (y^t)^k_mul; we want to multiply r_cur by elements so that b -> 1.
    let mut b = fq12_pow_le_bytes(y, &t_bytes);
    if k_mul == 2 {
        b = b.square();
    }

    // Primitive cube root of unity in the 3-Sylow subgroup: zeta3 = c_gen^(3^(s-1))
    let mut zeta3 = c_gen;
    for _ in 0..(s - 1) {
        zeta3 = zeta3.square() * zeta3; // ^3
    }
    let zeta3_sq = zeta3.square();
    debug_assert_ne!(zeta3, Fq12::one());
    debug_assert_eq!(zeta3_sq * zeta3, Fq12::one());

    let mut cur_s = s;
    while !b.is_one() {
        // Find smallest i >= 1 such that b^(3^i) == 1
        let mut i = 1u32;
        let mut b_pow = b.square() * b;
        while !b_pow.is_one() {
            b_pow = b_pow.square() * b_pow;
            i += 1;
            if i >= cur_s {
                return Err(PraxisError::InvalidWitness(
                    "y is not a cube in the r-th power subgroup".into(),
                ));
            }
        }
        // Compute d = c_gen^(3^(cur_s - i - 1)), which has order 3^(i + 1)
        let mut d = c_gen;
        for _ in 0..(cur_s - i - 1) {
            d = d.square() * d;
        }
        let d_cube = d.square() * d; // order 3^i
        // Now b^(3^(i-1)) ∈ {zeta3, zeta3^2}; pick exponent j ∈ {1, 2} so (b * d_cube^j)^(3^(i-1)) == 1
        let mut b_top = b;
        for _ in 0..(i - 1) {
            b_top = b_top.square() * b_top;
        }
        if b_top == zeta3 {
            // zeta3 * zeta3^2 = 1 => multiply b by d_cube^2, r_cur by d^(-2) = d_cube^(-1) * d?
            // Wait: if r_cur^3 = y * b, and we want new b' = b * d_cube^j, then new r_cur' = r_cur * d^j
            // gives (r_cur')^3 = y * b * d_cube^j = y * b' !
            // Check: d_cube^(3^(i-1)) = c_gen^(3^(cur_s - 1)) = zeta3!
            // So if b_top == zeta3, multiply by d_cube^2 (j = 2) -> b_top' = zeta3^3 = 1!
            let d2 = d.square();
            r_cur *= d2;
            b *= d_cube.square();
        } else if b_top == zeta3_sq {
            // zeta3^2 * zeta3 = 1 => j = 1
            r_cur *= d;
            b *= d_cube;
        } else {
            return Err(PraxisError::InvalidWitness(
                "unexpected 3-Sylow order in cube root".into(),
            ));
        }
        c_gen = d_cube;
        cur_s = i;
    }

    Ok(r_cur)
}

// ============================================================================
// Circuit Gadgets: Fused `Fq12`, `G2` line steps, and Complete Groth16 Verifier
// ============================================================================

/// A BN254 `Fq12` variable stored as 12 `NonNativeFqVar` coordinates in the tower basis:
/// `[c0.c0.c0, c0.c0.c1, c0.c1.c0, c0.c1.c1, c0.c2.c0, c0.c2.c1,
///   c1.c0.c0, c1.c0.c1, c1.c1.c0, c1.c1.c1, c1.c2.c0, c1.c2.c1]`.
#[derive(Clone, Debug)]
pub struct NonNativeFq12Var {
    pub c0: [NonNativeFq2Var; 3],
    pub c1: [NonNativeFq2Var; 3],
    pub value: Fq12,
}

impl NonNativeFq12Var {
    pub fn alloc(b: &mut BooleanRelationBuilder, val: Fq12) -> Self {
        Self {
            c0: [
                NonNativeFq2Var::alloc(b, val.c0.c0),
                NonNativeFq2Var::alloc(b, val.c0.c1),
                NonNativeFq2Var::alloc(b, val.c0.c2),
            ],
            c1: [
                NonNativeFq2Var::alloc(b, val.c1.c0),
                NonNativeFq2Var::alloc(b, val.c1.c1),
                NonNativeFq2Var::alloc(b, val.c1.c2),
            ],
            value: val,
        }
    }

    pub fn enforce_eq(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) {
        for i in 0..3 {
            NonNativeFq2Var::enforce_eq(b, &x.c0[i], &y.c0[i]);
            NonNativeFq2Var::enforce_eq(b, &x.c1[i], &y.c1[i]);
        }
    }

    pub fn enforce_const(&self, b: &mut BooleanRelationBuilder, expected: Fq12) {
        let e0 = [expected.c0.c0, expected.c0.c1, expected.c0.c2];
        let e1 = [expected.c1.c0, expected.c1.c1, expected.c1.c2];
        for i in 0..3 {
            self.c0[i].c0.enforce_const(b, e0[i].c0);
            self.c0[i].c1.enforce_const(b, e0[i].c1);
            self.c1[i].c0.enforce_const(b, e1[i].c0);
            self.c1[i].c1.enforce_const(b, e1[i].c1);
        }
    }

    /// Karatsuba `Fq6` multiplication helper `(a0,a1,a2) * (b0,b1,b2)` modulo `v^3 - (9 + u)`.
    fn mul_fq6(
        b: &mut BooleanRelationBuilder,
        x: &[NonNativeFq2Var; 3],
        y: &[NonNativeFq2Var; 3],
    ) -> [NonNativeFq2Var; 3] {
        let v0 = NonNativeFq2Var::mul(b, &x[0], &y[0]);
        let v1 = NonNativeFq2Var::mul(b, &x[1], &y[1]);
        let v2 = NonNativeFq2Var::mul(b, &x[2], &y[2]);

        let x12 = NonNativeFq2Var::add(b, &x[1], &x[2]);
        let y12 = NonNativeFq2Var::add(b, &y[1], &y[2]);
        let t0 = NonNativeFq2Var::mul(b, &x12, &y12);
        let t0 = NonNativeFq2Var::sub(b, &t0, &v1);
        let t0 = NonNativeFq2Var::sub(b, &t0, &v2);
        let t0_xi = mul_fq2_by_xi(b, &t0);
        let c0 = NonNativeFq2Var::add(b, &v0, &t0_xi);

        let x01 = NonNativeFq2Var::add(b, &x[0], &x[1]);
        let y01 = NonNativeFq2Var::add(b, &y[0], &y[1]);
        let t1 = NonNativeFq2Var::mul(b, &x01, &y01);
        let t1 = NonNativeFq2Var::sub(b, &t1, &v0);
        let t1 = NonNativeFq2Var::sub(b, &t1, &v1);
        let v2_xi = mul_fq2_by_xi(b, &v2);
        let c1 = NonNativeFq2Var::add(b, &t1, &v2_xi);

        let x02 = NonNativeFq2Var::add(b, &x[0], &x[2]);
        let y02 = NonNativeFq2Var::add(b, &y[0], &y[2]);
        let t2 = NonNativeFq2Var::mul(b, &x02, &y02);
        let t2 = NonNativeFq2Var::sub(b, &t2, &v0);
        let t2 = NonNativeFq2Var::sub(b, &t2, &v2);
        let c2 = NonNativeFq2Var::add(b, &t2, &v1);

        [c0, c1, c2]
    }

    fn add_fq6(
        b: &mut BooleanRelationBuilder,
        x: &[NonNativeFq2Var; 3],
        y: &[NonNativeFq2Var; 3],
    ) -> [NonNativeFq2Var; 3] {
        [
            NonNativeFq2Var::add(b, &x[0], &y[0]),
            NonNativeFq2Var::add(b, &x[1], &y[1]),
            NonNativeFq2Var::add(b, &x[2], &y[2]),
        ]
    }

    fn sub_fq6(
        b: &mut BooleanRelationBuilder,
        x: &[NonNativeFq2Var; 3],
        y: &[NonNativeFq2Var; 3],
    ) -> [NonNativeFq2Var; 3] {
        [
            NonNativeFq2Var::sub(b, &x[0], &y[0]),
            NonNativeFq2Var::sub(b, &x[1], &y[1]),
            NonNativeFq2Var::sub(b, &x[2], &y[2]),
        ]
    }

    /// Karatsuba `Fq12` multiplication (`x * y` in `Fq6[w] / (w^2 - v)`).
    pub fn mul(b: &mut BooleanRelationBuilder, x: &Self, y: &Self) -> Self {
        let v0 = Self::mul_fq6(b, &x.c0, &y.c0);
        let v1 = Self::mul_fq6(b, &x.c1, &y.c1);
        let v1_v = mul_fq6_by_v(b, &v1);
        let c0 = Self::add_fq6(b, &v0, &v1_v);

        let x01 = Self::add_fq6(b, &x.c0, &x.c1);
        let y01 = Self::add_fq6(b, &y.c0, &y.c1);
        let prod = Self::mul_fq6(b, &x01, &y01);
        let t = Self::sub_fq6(b, &prod, &v0);
        let c1 = Self::sub_fq6(b, &t, &v1);

        Self {
            c0,
            c1,
            value: x.value * y.value,
        }
    }

    pub fn square(b: &mut BooleanRelationBuilder, x: &Self) -> Self {
        Self::mul(b, x, x)
    }

    /// Multiply `Fq12` by a constant `Fq12` element.
    pub fn mul_by_const(b: &mut BooleanRelationBuilder, x: &Self, k: Fq12) -> Self {
        let k_var = Self::alloc(b, k);
        k_var.enforce_const(b, k);
        Self::mul(b, x, &k_var)
    }

    /// Exact Frobenius map `x^(p^power)` (`power ∈ {1, 2, 3}`) in `Fq12`.
    pub fn frobenius(b: &mut BooleanRelationBuilder, x: &Self, power: usize) -> Self {
        let mut out_val = x.value;
        out_val.frobenius_map_in_place(power);
        // Compute exact linear Frobenius map on each `Fq2` slot using BN254 Frobenius coefficients:
        // For odd power: conjugate each Fq2 slot and multiply by its Frobenius constant;
        // For even power: multiply each Fq2 slot directly by its Frobenius constant!
        let mut basis = [Fq12::zero(); 6];
        basis[0].c0.c0 = Fq2::one();
        basis[1].c0.c1 = Fq2::one();
        basis[2].c0.c2 = Fq2::one();
        basis[3].c1.c0 = Fq2::one();
        basis[4].c1.c1 = Fq2::one();
        basis[5].c1.c2 = Fq2::one();
        for e in &mut basis {
            e.frobenius_map_in_place(power);
        }
        let coeffs = [
            basis[0].c0.c0,
            basis[1].c0.c1,
            basis[2].c0.c2,
            basis[3].c1.c0,
            basis[4].c1.c1,
            basis[5].c1.c2,
        ];

        let apply_slot = |b: &mut BooleanRelationBuilder, slot: &NonNativeFq2Var, c: Fq2| {
            let s = if power % 2 == 1 {
                fq2_conjugate(b, slot)
            } else {
                slot.clone()
            };
            if c.is_one() {
                s
            } else {
                let cv = NonNativeFq2Var::alloc(b, c);
                cv.c0.enforce_const(b, c.c0);
                cv.c1.enforce_const(b, c.c1);
                NonNativeFq2Var::mul(b, &s, &cv)
            }
        };

        let c0 = [
            apply_slot(b, &x.c0[0], coeffs[0]),
            apply_slot(b, &x.c0[1], coeffs[1]),
            apply_slot(b, &x.c0[2], coeffs[2]),
        ];
        let c1 = [
            apply_slot(b, &x.c1[0], coeffs[3]),
            apply_slot(b, &x.c1[1], coeffs[4]),
            apply_slot(b, &x.c1[2], coeffs[5]),
        ];
        Self {
            c0,
            c1,
            value: out_val,
        }
    }
}

/// Multiply `x ∈ Fq2` by `xi = 9 + u`: `(9*c0 - c1, c0 + 9*c1)`.
fn mul_fq2_by_xi(b: &mut BooleanRelationBuilder, x: &NonNativeFq2Var) -> NonNativeFq2Var {
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let xi_var = NonNativeFq2Var::alloc(b, xi);
    xi_var.c0.enforce_const(b, xi.c0);
    xi_var.c1.enforce_const(b, xi.c1);
    NonNativeFq2Var::mul(b, x, &xi_var)
}

/// Multiply `(a0, a1, a2) ∈ Fq6` by `v`: `(a2 * xi, a0, a1)`.
fn mul_fq6_by_v(b: &mut BooleanRelationBuilder, x: &[NonNativeFq2Var; 3]) -> [NonNativeFq2Var; 3] {
    [mul_fq2_by_xi(b, &x[2]), x[0].clone(), x[1].clone()]
}

fn fq2_conjugate(b: &mut BooleanRelationBuilder, x: &NonNativeFq2Var) -> NonNativeFq2Var {
    let zero = NonNativeFqVar::alloc(b, Fq::zero());
    zero.enforce_const(b, Fq::zero());
    let neg_c1 = NonNativeFqVar::sub(b, &zero, &x.c1);
    NonNativeFq2Var {
        c0: x.c0.clone(),
        c1: neg_c1,
        value: Fq2::new(x.value.c0, -x.value.c1),
    }
}

/// Enforce affine `G2` doubling `2*T = T_next` and return `(T_next, line)`.
fn g2_double_and_line(
    b: &mut BooleanRelationBuilder,
    t: &Bn254G2Var,
) -> (Bn254G2Var, (NonNativeFq2Var, NonNativeFq2Var)) {
    let (next_val, line_val) = affine_double_g2(t.value);
    let lam = NonNativeFq2Var::alloc(b, line_val.lambda);
    let mu = NonNativeFq2Var::alloc(b, line_val.mu);

    // Check 2 * y * lam == 3 * x^2
    let two_y = NonNativeFq2Var::add(b, &t.y, &t.y);
    let lhs = NonNativeFq2Var::mul(b, &two_y, &lam);
    let x2 = NonNativeFq2Var::square(b, &t.x);
    let two_x2 = NonNativeFq2Var::add(b, &x2, &x2);
    let three_x2 = NonNativeFq2Var::add(b, &two_x2, &x2);
    NonNativeFq2Var::enforce_eq(b, &lhs, &three_x2);

    // Check mu + lam * x == y
    let lam_x = NonNativeFq2Var::mul(b, &lam, &t.x);
    let mu_plus = NonNativeFq2Var::add(b, &mu, &lam_x);
    NonNativeFq2Var::enforce_eq(b, &mu_plus, &t.y);

    // x_next = lam^2 - 2*x
    let lam2 = NonNativeFq2Var::square(b, &lam);
    let two_x = NonNativeFq2Var::add(b, &t.x, &t.x);
    let x_next = NonNativeFq2Var::sub(b, &lam2, &two_x);

    // y_next = lam * (x - x_next) - y
    let dx = NonNativeFq2Var::sub(b, &t.x, &x_next);
    let lam_dx = NonNativeFq2Var::mul(b, &lam, &dx);
    let y_next = NonNativeFq2Var::sub(b, &lam_dx, &t.y);

    (
        Bn254G2Var {
            x: x_next,
            y: y_next,
            value: next_val,
        },
        (lam, mu),
    )
}

/// Enforce affine `G2` addition `T + Q = T_next` and return `(T_next, line)`.
fn g2_add_and_line(
    b: &mut BooleanRelationBuilder,
    t: &Bn254G2Var,
    q: &Bn254G2Var,
) -> (Bn254G2Var, (NonNativeFq2Var, NonNativeFq2Var)) {
    let (next_val, line_val) = affine_add_g2(t.value, q.value);
    let lam = NonNativeFq2Var::alloc(b, line_val.lambda);
    let mu = NonNativeFq2Var::alloc(b, line_val.mu);

    // Check (q.x - t.x) * lam == q.y - t.y
    let dx = NonNativeFq2Var::sub(b, &q.x, &t.x);
    let dy = NonNativeFq2Var::sub(b, &q.y, &t.y);
    let lhs = NonNativeFq2Var::mul(b, &dx, &lam);
    NonNativeFq2Var::enforce_eq(b, &lhs, &dy);

    // Check mu + lam * t.x == t.y
    let lam_x = NonNativeFq2Var::mul(b, &lam, &t.x);
    let mu_plus = NonNativeFq2Var::add(b, &mu, &lam_x);
    NonNativeFq2Var::enforce_eq(b, &mu_plus, &t.y);

    // x_next = lam^2 - t.x - q.x
    let lam2 = NonNativeFq2Var::square(b, &lam);
    let x_sum = NonNativeFq2Var::add(b, &t.x, &q.x);
    let x_next = NonNativeFq2Var::sub(b, &lam2, &x_sum);

    // y_next = lam * (t.x - x_next) - t.y
    let t_minus_xn = NonNativeFq2Var::sub(b, &t.x, &x_next);
    let lam_t = NonNativeFq2Var::mul(b, &lam, &t_minus_xn);
    let y_next = NonNativeFq2Var::sub(b, &lam_t, &t.y);

    (
        Bn254G2Var {
            x: x_next,
            y: y_next,
            value: next_val,
        },
        (lam, mu),
    )
}

/// Evaluate a variable line `(lam, mu)` at a `Bn254G1Var` point `P` as an `Fq12` variable.
fn eval_line_var_at_g1(
    b: &mut BooleanRelationBuilder,
    lam: &NonNativeFq2Var,
    mu: &NonNativeFq2Var,
    p: &Bn254G1Var,
) -> NonNativeFq12Var {
    let zero_fq = NonNativeFqVar::alloc(b, Fq::zero());
    zero_fq.enforce_const(b, Fq::zero());
    let zero_fq2 = NonNativeFq2Var {
        c0: zero_fq.clone(),
        c1: zero_fq.clone(),
        value: Fq2::zero(),
    };
    let c0 = NonNativeFq2Var {
        c0: p.y.clone(),
        c1: zero_fq.clone(),
        value: Fq2::new(p.y.value, Fq::zero()),
    };
    let px_fq2 = NonNativeFq2Var {
        c0: p.x.clone(),
        c1: zero_fq,
        value: Fq2::new(p.x.value, Fq::zero()),
    };
    let lam_px = NonNativeFq2Var::mul(b, lam, &px_fq2);
    let d0 = NonNativeFq2Var::sub(b, &zero_fq2, &lam_px);
    let d1 = NonNativeFq2Var::sub(b, &zero_fq2, mu);
    let val = eval_line_at_g1(
        &AffineLine {
            lambda: lam.value,
            mu: mu.value,
        },
        p.value,
    );
    NonNativeFq12Var {
        c0: [c0, zero_fq2.clone(), zero_fq2.clone()],
        c1: [d0, d1, zero_fq2],
        value: val,
    }
}

/// Evaluate a precomputed constant line at `P ∈ G1`.
fn eval_const_line_at_g1(
    b: &mut BooleanRelationBuilder,
    line: &AffineLine,
    p: &Bn254G1Var,
) -> NonNativeFq12Var {
    let lam = NonNativeFq2Var::alloc(b, line.lambda);
    lam.c0.enforce_const(b, line.lambda.c0);
    lam.c1.enforce_const(b, line.lambda.c1);
    let mu = NonNativeFq2Var::alloc(b, line.mu);
    mu.c0.enforce_const(b, line.mu.c0);
    mu.c1.enforce_const(b, line.mu.c1);
    eval_line_var_at_g1(b, &lam, &mu, p)
}

/// Enforce `select(k0, k1, [w0^0, w0^1, w0^2])` using Boolean bits `(k0, k1)` with `k0 * k1 == 0`.
fn select_w0_pow(
    b: &mut BooleanRelationBuilder,
    k: u8,
    w0: Fq12,
) -> (BitVar, BitVar, NonNativeFq12Var) {
    let k0_val = k == 1;
    let k1_val = k == 2;
    let k0 = b.alloc_bit(k0_val);
    let k1 = b.alloc_bit(k1_val);

    // Enforce k0 * k1 == 0 (so (k0, k1) ∈ {(0,0), (1,0), (0,1)} corresponding to k ∈ {0, 1, 2})
    let mut g_excl = Gate::empty();
    g_excl.add_product(vec![(k0.0, Fr::one())], vec![(k1.0, Fr::one())]);
    b.push_gate(g_excl);

    let p0 = Fq12::one();
    let p1 = w0;
    let p2 = w0.square();
    let sel_val = match k {
        0 => p0,
        1 => p1,
        2 => p2,
        _ => unreachable!(),
    };
    let sel = NonNativeFq12Var::alloc(b, sel_val);

    // For each of the 12 Fq coordinates, enforce limb-by-limb:
    //   sel_limb = p0_limb + k0 * (p1_limb - p0_limb) + k1 * (p2_limb - p0_limb)
    // Exact in Fr since each limb < 2^64 << q!
    let fq12_coords = |e: Fq12| -> [Fq; 12] {
        [
            e.c0.c0.c0, e.c0.c0.c1, e.c0.c1.c0, e.c0.c1.c1, e.c0.c2.c0, e.c0.c2.c1, e.c1.c0.c0,
            e.c1.c0.c1, e.c1.c1.c0, e.c1.c1.c1, e.c1.c2.c0, e.c1.c2.c1,
        ]
    };
    let sel_vars = [
        &sel.c0[0].c0,
        &sel.c0[0].c1,
        &sel.c0[1].c0,
        &sel.c0[1].c1,
        &sel.c0[2].c0,
        &sel.c0[2].c1,
        &sel.c1[0].c0,
        &sel.c1[0].c1,
        &sel.c1[1].c0,
        &sel.c1[1].c1,
        &sel.c1[2].c0,
        &sel.c1[2].c1,
    ];
    let c0s = fq12_coords(p0);
    let c1s = fq12_coords(p1);
    let c2s = fq12_coords(p2);

    for idx in 0..12 {
        let l0 = c0s[idx].into_bigint().0;
        let l1 = c1s[idx].into_bigint().0;
        let l2 = c2s[idx].into_bigint().0;
        for limb in 0..4 {
            let mut g = Gate::empty();
            let mut pow = Fr::one();
            let two = Fr::from(2u64);
            for &bit in &sel_vars[idx].limbs[limb] {
                g.linear.push((bit.0, pow));
                pow *= two;
            }
            let f0 = Fr::from(l0[limb]);
            let f1 = Fr::from(l1[limb]);
            let f2 = Fr::from(l2[limb]);
            g.linear.push((0, -f0));
            g.linear.push((k0.0, -(f1 - f0)));
            g.linear.push((k1.0, -(f2 - f0)));
            b.push_gate(g);
        }
    }

    (k0, k1, sel)
}

/// Metrics for the compiled complete BN254 Groth16 pairing verifier relation.
#[derive(Clone, Debug)]
pub struct FullGroth16VerifierMetrics {
    pub num_vars: usize,
    pub num_gates: usize,
    pub max_products_per_gate: usize,
    pub miller_loop_steps: usize,
    pub k_residue: u8,
}

/// Compile the **complete BN254 Groth16 pairing verifier** (on-curve checks for `A, B, C`,
/// full 64-step fused optimal Ate multi-Miller-loop for `(A, B)` and `(-C, δ)` + 2 Frobenius
/// steps, `c * c_inv == 1`, cubic non-residue selector `w0^k`, and final pairing identity
/// `f_end * M_const * w0^k * c^(p^2) == c^p * c^(p^3)`) into a Praxis `Relation<Fr>`.
pub fn compile_full_groth16_pairing_verifier(
    pkg: &IronwoodGroth16Package,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    let pw = Groth16PairingWitness::compute(pkg)?;
    let naf = bn254_ate_naf();

    let mut b = BooleanRelationBuilder::new();

    // 1. Allocate & check proof points A ∈ G1, B ∈ G2, -C ∈ G1 on-curve
    let a_var = Bn254G1Var::alloc_and_check_on_curve(&mut b, pkg.proof.a);
    let b_var = Bn254G2Var::alloc_and_check_on_curve(&mut b, pkg.proof.b);
    let neg_c_var = Bn254G1Var::alloc_and_check_on_curve(&mut b, -pkg.proof.c);

    // Negate B for -1 NAF steps
    let zero_fq = NonNativeFqVar::alloc(&mut b, Fq::zero());
    zero_fq.enforce_const(&mut b, Fq::zero());
    let zero_fq2 = NonNativeFq2Var {
        c0: zero_fq.clone(),
        c1: zero_fq,
        value: Fq2::zero(),
    };
    let neg_b_var = Bn254G2Var {
        x: b_var.x.clone(),
        y: NonNativeFq2Var::sub(&mut b, &zero_fq2, &b_var.y),
        value: -pkg.proof.b,
    };

    // 2. Allocate c, c_inv ∈ Fq12* and enforce c * c_inv == 1
    let c_var = NonNativeFq12Var::alloc(&mut b, pw.c);
    let c_inv_var = NonNativeFq12Var::alloc(&mut b, pw.c_inv);
    let c_prod = NonNativeFq12Var::mul(&mut b, &c_var, &c_inv_var);
    c_prod.enforce_const(&mut b, Fq12::one());

    // 3. Fused 64-step optimal Ate Miller loop computing ML(A, B) * ML(-C, delta) * c^(-(6x+2))
    let mut t_var = b_var.clone();
    let mut f_var = c_inv_var.clone();
    let mut d_idx = 0usize;

    for &digit in naf.iter().rev().skip(1) {
        let (t2, (lam_b, mu_b)) = g2_double_and_line(&mut b, &t_var);
        t_var = t2;
        let l_b = eval_line_var_at_g1(&mut b, &lam_b, &mu_b, &a_var);
        let l_d = eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_var);
        d_idx += 1;

        let f2 = NonNativeFq12Var::square(&mut b, &f_var);
        let f2_lb = NonNativeFq12Var::mul(&mut b, &f2, &l_b);
        f_var = NonNativeFq12Var::mul(&mut b, &f2_lb, &l_d);

        if digit == 1 {
            let (t3, (lam_a, mu_a)) = g2_add_and_line(&mut b, &t_var, &b_var);
            t_var = t3;
            let l_b = eval_line_var_at_g1(&mut b, &lam_a, &mu_a, &a_var);
            let l_d = eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_var);
            d_idx += 1;
            let f_lb = NonNativeFq12Var::mul(&mut b, &f_var, &l_b);
            let f_ld = NonNativeFq12Var::mul(&mut b, &f_lb, &l_d);
            f_var = NonNativeFq12Var::mul(&mut b, &f_ld, &c_inv_var);
        } else if digit == -1 {
            let (t3, (lam_s, mu_s)) = g2_add_and_line(&mut b, &t_var, &neg_b_var);
            t_var = t3;
            let l_b = eval_line_var_at_g1(&mut b, &lam_s, &mu_s, &a_var);
            let l_d = eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_var);
            d_idx += 1;
            let f_lb = NonNativeFq12Var::mul(&mut b, &f_var, &l_b);
            let f_ld = NonNativeFq12Var::mul(&mut b, &f_lb, &l_d);
            f_var = NonNativeFq12Var::mul(&mut b, &f_ld, &c_var);
        }
    }

    // 4. Two Frobenius steps Q1 = pi_p(B), Q2 = -pi_{p^2}(B)
    let q1_val = g2_frobenius_p(pkg.proof.b);
    let q2_val = g2_neg_frobenius_p2(pkg.proof.b);
    let q1_var = g2_frobenius_p_var(&mut b, &b_var, q1_val);
    let q2_var = g2_neg_frobenius_p2_var(&mut b, &b_var, q2_val);

    let (t_f1, (lam_1, mu_1)) = g2_add_and_line(&mut b, &t_var, &q1_var);
    let l_b1 = eval_line_var_at_g1(&mut b, &lam_1, &mu_1, &a_var);
    let l_d1 = eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_var);
    d_idx += 1;
    let f_1 = NonNativeFq12Var::mul(&mut b, &f_var, &l_b1);
    let f_1d = NonNativeFq12Var::mul(&mut b, &f_1, &l_d1);

    let (_t_f2, (lam_2, mu_2)) = g2_add_and_line(&mut b, &t_f1, &q2_var);
    let l_b2 = eval_line_var_at_g1(&mut b, &lam_2, &mu_2, &a_var);
    let l_d2 = eval_const_line_at_g1(&mut b, &pw.delta_lines[d_idx], &neg_c_var);
    let f_2 = NonNativeFq12Var::mul(&mut b, &f_1d, &l_b2);
    let f_end = NonNativeFq12Var::mul(&mut b, &f_2, &l_d2);

    // 5. Final pairing identity: f_end * M_const * w0^k * c^(p^2) == c^p * c^(p^3)
    let (_k0, _k1, w0_k_var) = select_w0_pow(&mut b, pw.k, pw.w0);
    let f_m = NonNativeFq12Var::mul_by_const(&mut b, &f_end, pw.m_const);
    let f_mw = NonNativeFq12Var::mul(&mut b, &f_m, &w0_k_var);

    let c_p = NonNativeFq12Var::frobenius(&mut b, &c_var, 1);
    let c_p2 = NonNativeFq12Var::frobenius(&mut b, &c_var, 2);
    let c_p3 = NonNativeFq12Var::frobenius(&mut b, &c_var, 3);

    let lhs = NonNativeFq12Var::mul(&mut b, &f_mw, &c_p2);
    let rhs = NonNativeFq12Var::mul(&mut b, &c_p, &c_p3);
    NonNativeFq12Var::enforce_eq(&mut b, &lhs, &rhs);

    let num_vars = b.num_vars();
    let num_gates = b.num_gates();
    let (rel, witness) = b.build_unpadded();
    let max_products_per_gate = rel.gates.iter().map(|g| g.products()).max().unwrap_or(0);

    let metrics = FullGroth16VerifierMetrics {
        num_vars,
        num_gates,
        max_products_per_gate,
        miller_loop_steps: naf.len() - 1,
        k_residue: pw.k,
    };

    Ok((rel, witness, metrics))
}

fn g2_frobenius_p_var(
    b: &mut BooleanRelationBuilder,
    q: &Bn254G2Var,
    expected_val: G2Affine,
) -> Bn254G2Var {
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let mut p_m1 = <Fq as PrimeField>::MODULUS.0;
    p_m1[0] -= 1;
    let div_by = |limbs: [u64; 4], d: u64| -> [u64; 4] {
        let mut out = [0u64; 4];
        let mut rem = 0u128;
        for i in (0..4).rev() {
            let cur = (rem << 64) | (limbs[i] as u128);
            out[i] = (cur / (d as u128)) as u64;
            rem = cur % (d as u128);
        }
        out
    };
    let cx = xi.pow(div_by(p_m1, 3));
    let cy = xi.pow(div_by(p_m1, 2));

    let x_conj = fq2_conjugate(b, &q.x);
    let y_conj = fq2_conjugate(b, &q.y);

    let cx_v = NonNativeFq2Var::alloc(b, cx);
    cx_v.c0.enforce_const(b, cx.c0);
    cx_v.c1.enforce_const(b, cx.c1);
    let cy_v = NonNativeFq2Var::alloc(b, cy);
    cy_v.c0.enforce_const(b, cy.c0);
    cy_v.c1.enforce_const(b, cy.c1);

    Bn254G2Var {
        x: NonNativeFq2Var::mul(b, &x_conj, &cx_v),
        y: NonNativeFq2Var::mul(b, &y_conj, &cy_v),
        value: expected_val,
    }
}

fn g2_neg_frobenius_p2_var(
    b: &mut BooleanRelationBuilder,
    q: &Bn254G2Var,
    expected_val: G2Affine,
) -> Bn254G2Var {
    let q1 = g2_frobenius_p_var(b, q, g2_frobenius_p(q.value));
    let q2 = g2_frobenius_p_var(b, &q1, g2_frobenius_p(q1.value));
    let zero_fq = NonNativeFqVar::alloc(b, Fq::zero());
    zero_fq.enforce_const(b, Fq::zero());
    let zero_fq2 = NonNativeFq2Var {
        c0: zero_fq.clone(),
        c1: zero_fq,
        value: Fq2::zero(),
    };
    Bn254G2Var {
        x: q2.x,
        y: NonNativeFq2Var::sub(b, &zero_fq2, &q2.y),
        value: expected_val,
    }
}

/// Helper to build a `Params` that fits a compiled `Relation` (with `U = 8`, `n = 8`) for testing.
pub fn params_for_compiled_relation(rel: &Relation<Fr>) -> Result<Params> {
    let g_padded = rel.gates.len().next_multiple_of(2).max(2);
    Params::for_bn254_circuit(rel.n_vars, g_padded, 8, 8, 2, 2, 2, 4, 2, 5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16_bridge::prove_ironwood_action_groth16;
    use crate::types::IronwoodActionPublic;
    use group::Group;
    use pasta_curves::pallas;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn affine_miller_loop_matches_ark_bn254_pairing() {
        use ark_ec::AffineRepr;
        let p = (G1Affine::generator() * Fr::from(17u64)).into_affine();
        let q = (G2Affine::generator() * Fr::from(29u64)).into_affine();

        let ml = affine_miller_loop(p, q);
        let ours = Bn254::final_exponentiation(ark_ec::pairing::MillerLoopOutput(ml)).unwrap();
        let ark = Bn254::pairing(p, q);
        assert_eq!(
            ours, ark,
            "affine optimal Ate Miller loop must match ark-bn254 exactly"
        );
    }

    #[test]
    fn full_bn254_groth16_pairing_verifier_compiles_and_verifies_real_ironwood_proof() {
        let mut rng = StdRng::seed_from_u64(0x2026_1204);
        let g = pallas::Point::generator();
        let action_pub = IronwoodActionPublic {
            rt: pallas::Base::from(101u64),
            cv_net: g * pallas::Scalar::from(202u64),
            nf_old: pallas::Base::from(303u64),
            rk: g * pallas::Scalar::from(404u64),
            cm_x: pallas::Base::from(505u64),
            enable_spends: true,
            enable_outputs: true,
        };
        let nk = pallas::Base::from(11u64);
        let rho = pallas::Base::from(22u64);
        let rseed = pallas::Base::from(33u64);

        let (_pk, pkg) =
            prove_ironwood_action_groth16(action_pub, 42_000_000, &nk, &rho, &rseed, &mut rng)
                .unwrap();
        assert!(pkg.verify().unwrap());

        // Compile the ENTIRE BN254 Groth16 pairing verifier into Praxis Boolean quadratic gates!
        let (rel, witness, metrics) = compile_full_groth16_pairing_verifier(&pkg)
            .expect("full Groth16 pairing verifier compilation must succeed");
        assert!(
            rel.is_witness(&witness),
            "valid Groth16 proof must satisfy ALL {} gates ({} Boolean vars) of the compiled pairing verifier!",
            metrics.num_gates,
            metrics.num_vars
        );

        // Tampering with a single bit of proof.a.x MUST break satisfaction!
        let mut bad_wit = witness.clone();
        bad_wit[1] = Fr::one() - bad_wit[1];
        assert!(
            !rel.is_witness(&bad_wit),
            "tampered Groth16 proof bit must be rejected by the compiled Praxis relation"
        );
    }

    #[test]
    fn precompute_g2_lines_and_affine_g2_ops_handle_identity_and_singular_points_cleanly() {
        let id2 = G2Affine::identity();
        let id1 = G1Affine::identity();
        let g2 = G2Affine::generator();
        let g1 = G1Affine::generator();

        // 1. precompute_g2_lines on identity returns empty Vec without panicking
        assert!(precompute_g2_lines(id2).is_empty());
        assert!(g2_frobenius_p(id2).is_zero());
        assert!(g2_neg_frobenius_p2(id2).is_zero());

        // 2. affine_miller_loop with identity returns 1
        assert_eq!(affine_miller_loop(id1, g2), Fq12::one());
        assert_eq!(affine_miller_loop(g1, id2), Fq12::one());
        assert_eq!(affine_miller_loop(id1, id2), Fq12::one());

        // 3. affine_double_g2 / affine_add_g2 on identity and singular points (y == 0, P + (-P), P + P)
        let (dbl_id, _) = affine_double_g2(id2);
        assert!(dbl_id.is_zero());
        let singular_y0 = G2Affine::new_unchecked(Fq2::from(1u64), Fq2::zero());
        let (dbl_y0, _) = affine_double_g2(singular_y0);
        assert!(dbl_y0.is_zero());

        let (add_id_l, _) = affine_add_g2(id2, g2);
        assert_eq!(add_id_l, g2);
        let (add_id_r, _) = affine_add_g2(g2, id2);
        assert_eq!(add_id_r, g2);
        let (add_neg, _) = affine_add_g2(g2, -g2);
        assert!(add_neg.is_zero());
        let (add_self, _) = affine_add_g2(g2, g2);
        assert_eq!(add_self, (g2 + g2).into_affine());

        // 4. fused_two_pairing_miller_loop with empty delta_lines or identity points never panics
        let empty_lines = precompute_g2_lines(id2);
        let _ = fused_two_pairing_miller_loop(g1, g2, -g1, &empty_lines, Fq12::one(), Fq12::one());
        let _ =
            fused_two_pairing_miller_loop(id1, id2, id1, &empty_lines, Fq12::one(), Fq12::one());
    }
}
