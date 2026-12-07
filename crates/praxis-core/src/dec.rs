use ark_ff::{FftField, Field, One, PrimeField, Zero};
use std::hash::Hash;

use crate::enc::{Ciphertext, PublicParams};
use crate::error::{PraxisError, Result};
use crate::forms::FormOracle;
use crate::grid::{Cell, cell_list, leg_list};
use crate::groups::BilinearGroups;
use crate::keys::{Kdf, Msg};
use crate::kummer::{HonestWeights, raw_mul_fast, sigma};
use crate::params::{Params, i128_to_field};
use crate::published::{CrossIdx, Sector};
use crate::qap::{HonestQuotient, poly_coeff};
use crate::search::{c_x, find_t_auto_windowed};
use crate::stack::honest_tie_scalars;

/// Compute the 5 scalar cross polynomials `cross_scalars[cross_idx][e]` (`e in 0..(2*n - 1)`)
/// for `honestStack v x`.
///
/// Mirrors `Praxis.crossPoly` (`Praxis/Dec.lean`): every entry of `crossPoly v (honestStack v x)`
/// is `cross_scalars[g][e] * x`.
pub fn honest_cross_scalars<F: PrimeField + FftField>(
    params: &Params,
    beta: F,
    weights: &HonestWeights<F>,
) -> [Vec<F>; 5] {
    let n = params.n;
    // Collect the coefficient of X^k from each cell first. Summing all shifted
    // copies of z(aX) is then an ordinary polynomial product.
    let mut u_theta = vec![F::zero(); n];
    let mut v_theta = vec![F::zero(); n];
    let mut u_div = vec![F::zero(); n];
    let leg_powers: Vec<_> = leg_list(params)
        .into_iter()
        .map(|leg| (leg, (-beta).pow([leg.exp(params) as u64])))
        .collect();
    let theta_step = beta.square();
    let mut theta = F::one();
    for k1 in 0..params.k1 {
        for &(leg, beta_leg) in &leg_powers {
            let cell = Cell { k1, leg };
            let k = cell.exp(params);
            let weight = cell.weight(params, weights);
            if cell.is_u_cell() {
                u_theta[k] = theta * weight;
                u_div[k] = -beta_leg * weight;
            } else {
                v_theta[k] = theta * weight;
            }
        }
        theta *= theta_step;
    }

    let z = &weights.z[..n];
    let z_neg = sigma(-F::one(), 1, z);
    let z_neg_beta = sigma(-beta, 1, z);
    let z_mm1 = sigma(beta, params.m - 1, z);
    CrossIdx::ALL.map(|index| {
        let mut poly = match index {
            CrossIdx::C1Eps => {
                let mut poly = raw_mul_fast(&u_theta, &z_neg);
                for (value, v) in poly.iter_mut().zip(raw_mul_fast(&v_theta, &z_mm1)) {
                    *value -= v;
                }
                poly
            }
            CrossIdx::C2Eps => raw_mul_fast(&u_theta, &z_neg_beta),
            CrossIdx::C3Eps => raw_mul_fast(&v_theta, &z_neg_beta),
            CrossIdx::C2Div => raw_mul_fast(&u_div, &z_mm1),
            CrossIdx::C3Div => raw_mul_fast(&u_div, &z_neg),
        };
        poly.truncate(2 * n - 1);
        poly
    })
}

/// Helper: compute subset/linear sum `∑_i x[i] * pts[i]` in `G1`.
/// For Boolean `x[i] in {0, 1}`, avoids scalar multiplications completely.
fn combine_g1_by_x<B: BilinearGroups>(pts: &[B::G1], x: &[B::Scalar]) -> B::G1 {
    let mut acc = B::g1_zero();
    for (pt, &xi) in pts.iter().zip(x.iter()) {
        if xi.is_zero() {
            continue;
        } else if xi.is_one() {
            acc = B::g1_add(&acc, pt);
        } else {
            acc = B::g1_add(&acc, &B::g1_scalar_mul(pt, xi));
        }
    }
    acc
}

/// Helper: compute subset/linear sum `∑_j x[j] * pts[j]` in `G2`.
fn combine_g2_by_x<B: BilinearGroups>(pts: &[B::G2], x: &[B::Scalar]) -> B::G2 {
    let mut acc = B::g2_zero();
    for (pt, &xj) in pts.iter().zip(x.iter()) {
        if xj.is_zero() {
            continue;
        } else if xj.is_one() {
            acc = B::g2_add(&acc, pt);
        } else {
            acc = B::g2_add(&acc, &B::g2_scalar_mul(pt, xj));
        }
    }
    acc
}

/// Precomputed G1 witness projections `L1_x[k1]`, `L2_x[k1]`, `GY_x` reused across sectors.
struct WitnessG1Proj<G1> {
    l1_x: Vec<G1>,
    l2_x: Vec<G1>,
    gy_x: G1,
}

impl<G1> WitnessG1Proj<G1> {
    fn compute<B: BilinearGroups<G1 = G1>>(ct: &Ciphertext<B>, x: &[B::Scalar]) -> Self {
        let l1_x = ct
            .l1
            .iter()
            .map(|row| combine_g1_by_x::<B>(row, x))
            .collect();
        let l2_x = ct
            .l2
            .iter()
            .map(|row| combine_g1_by_x::<B>(row, x))
            .collect();
        let gy_x = combine_g1_by_x::<B>(&ct.gy, x);
        Self { l1_x, l2_x, gy_x }
    }
}

/// Evaluate `evalComb B ct sector (lambdaCoeffs pp v x)` using rank-1 bilinearity factoring
/// and batched `multi_pairing`.
///
/// Mathematically identical to `Praxis.evalComb` (`Praxis/Dec.lean`) with `sc = 0` and `key = 0`.
#[allow(clippy::too_many_arguments)]
pub fn eval_lambda_comb<B: BilinearGroups>(
    pp: &PublicParams<B::Scalar>,
    ct: &Ciphertext<B>,
    sector: Sector,
    x: &[B::Scalar],
    weights: &HonestWeights<B::Scalar>,
    quot: &HonestQuotient<B::Scalar>,
    tie_quot_scalars: &[Vec<B::Scalar>; 3],
    cross_scalars: &[Vec<B::Scalar>; 5],
) -> B::GT {
    let proj = WitnessG1Proj::compute::<B>(ct, x);
    eval_lambda_comb_with_proj::<B>(
        pp,
        ct,
        sector,
        x,
        weights,
        quot,
        tie_quot_scalars,
        cross_scalars,
        &proj,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_lambda_comb_with_proj<B: BilinearGroups>(
    pp: &PublicParams<B::Scalar>,
    ct: &Ciphertext<B>,
    sector: Sector,
    x: &[B::Scalar],
    weights: &HonestWeights<B::Scalar>,
    quot: &HonestQuotient<B::Scalar>,
    tie_quot_scalars: &[Vec<B::Scalar>; 3],
    cross_scalars: &[Vec<B::Scalar>; 5],
    proj: &WitnessG1Proj<B::G1>,
) -> B::GT {
    let p = &pp.params;
    let sec = ct.sector(sector);
    let legs = leg_list(p);
    let cells = cell_list(p);

    // Precompute G2 witness projections R1_x[leg_idx], R2_x[leg_idx]
    let r1_x: Vec<B::G2> = sec
        .r1
        .iter()
        .map(|row| combine_g2_by_x::<B>(row, x))
        .collect();
    let r2_x: Vec<B::G2> = sec
        .r2
        .iter()
        .map(|row| combine_g2_by_x::<B>(row, x))
        .collect();

    let mut g1_pairs: Vec<B::G1> = Vec::new();
    let mut g2_pairs: Vec<B::G2> = Vec::new();

    // 1. Positive term: ∑_{k1} (pair(L1_x[k1], ∑_{l} w(k1,l) R1_x[l]) + pair(L2_x[k1], ∑_{l} w(k1,l) R2_x[l]))
    for k1 in 0..p.k1 {
        let mut acc_r1 = B::g2_zero();
        let mut acc_r2 = B::g2_zero();
        for (l_idx, &leg) in legs.iter().enumerate() {
            let cell = Cell { k1, leg };
            let w = cell.weight(p, weights);
            if w.is_zero() {
                continue;
            }
            acc_r1 = B::g2_add(&acc_r1, &B::g2_scalar_mul(&r1_x[l_idx], w));
            acc_r2 = B::g2_add(&acc_r2, &B::g2_scalar_mul(&r2_x[l_idx], w));
        }
        g1_pairs.push(proj.l1_x[k1].clone());
        g2_pairs.push(acc_r1);
        g1_pairs.push(proj.l2_x[k1].clone());
        g2_pairs.push(acc_r2);
    }

    // 2. Subtract QP/QB term factored into ONLY `2 * Mq` pairings!
    //    For key cell: h(cl) = w_key * hk; for all other cells: h(cl) = w(cl) * ho.
    //    So ∑_{cl,a,j} h(cl)[a+E1*j] e(QP[a], QB[cl,j])
    //      = ∑_j e(∑_a hk[a+E1*j] QP[a], w_key * QB[key,j])
    //      + ∑_j e(∑_a ho[a+E1*j] QP[a], ∑_{cl!=key} w(cl) * QB[cl,j]).
    let w_key = weights.w_key();
    for j in 0..p.mq {
        let mut hk_qp = B::g1_zero();
        let mut ho_qp = B::g1_zero();
        for a in 0..p.e1 {
            let ck = poly_coeff(&quot.hk, a + p.e1 * j);
            if !ck.is_zero() {
                hk_qp = B::g1_add(&hk_qp, &B::g1_scalar_mul(&ct.qp[a], -ck));
            }
            let co = poly_coeff(&quot.ho, a + p.e1 * j);
            if !co.is_zero() {
                ho_qp = B::g1_add(&ho_qp, &B::g1_scalar_mul(&ct.qp[a], -co));
            }
        }
        let mut qb_key = B::g2_zero();
        let mut qb_other = B::g2_zero();
        for (cl_idx, &cell) in cells.iter().enumerate() {
            if cell.is_key_cell() {
                if !w_key.is_zero() {
                    qb_key = B::g2_add(&qb_key, &B::g2_scalar_mul(&sec.qb[cl_idx][j], w_key));
                }
            } else {
                let w = cell.weight(p, weights);
                if !w.is_zero() {
                    qb_other = B::g2_add(&qb_other, &B::g2_scalar_mul(&sec.qb[cl_idx][j], w));
                }
            }
        }
        g1_pairs.push(hk_qp);
        g2_pairs.push(qb_key);
        g1_pairs.push(ho_qp);
        g2_pairs.push(qb_other);
    }

    // 3. Subtract RP/RB term factored into ONLY `Wr` pairings!
    //    For every cell, R(cl) = w(cl) * R.
    for j in 0..p.wr {
        let mut r_rp = B::g1_zero();
        for a in 0..(p.u * p.e1p) {
            if a % p.u == 0 {
                continue;
            }
            let c = poly_coeff(&quot.r, a + p.u * p.e1p * j);
            if !c.is_zero() {
                let rp_a = ct.rp[a].as_ref().expect("RP present when !(U | a)");
                r_rp = B::g1_add(&r_rp, &B::g1_scalar_mul(rp_a, -c));
            }
        }
        let mut rb_sum = B::g2_zero();
        for (cl_idx, &cell) in cells.iter().enumerate() {
            let w = cell.weight(p, weights);
            if !w.is_zero() {
                rb_sum = B::g2_add(&rb_sum, &B::g2_scalar_mul(&sec.rb[cl_idx][j], w));
            }
        }
        g1_pairs.push(r_rp);
        g2_pairs.push(rb_sum);
    }

    // 4. Subtract GM (ties) + GB (cross) combined into a SINGLE pairing with GY_x!
    let mut acc_gy_g2 = B::g2_zero();
    for (s, row) in tie_quot_scalars.iter().enumerate() {
        for (e, &c) in row.iter().enumerate().take(p.n - 1) {
            if !c.is_zero() {
                acc_gy_g2 = B::g2_add(&acc_gy_g2, &B::g2_scalar_mul(&sec.gm[s][e], -c));
            }
        }
    }
    for (g, row) in cross_scalars.iter().enumerate() {
        for (e, &c) in row.iter().enumerate().take(2 * p.n - 1) {
            if !c.is_zero() {
                acc_gy_g2 = B::g2_add(&acc_gy_g2, &B::g2_scalar_mul(&sec.gb[g][e], -c));
            }
        }
    }
    g1_pairs.push(proj.gy_x.clone());
    g2_pairs.push(acc_gy_g2);

    B::multi_pairing(&g1_pairs, &g2_pairs)
}

/// Evaluate `psi B ct v x sector`, mirroring `Praxis.psi` (`Praxis/Dec.lean`).
fn eval_psi_with_proj<B: BilinearGroups>(
    pp: &PublicParams<B::Scalar>,
    ct: &Ciphertext<B>,
    sector: Sector,
    weights: &HonestWeights<B::Scalar>,
    proj: &WitnessG1Proj<B::G1>,
) -> B::GT {
    let p = &pp.params;
    let sec = ct.sector(sector);
    let legs = leg_list(p);

    let mut g1_pairs = Vec::with_capacity(p.k1);
    let mut g2_pairs = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let mut acc_sc = B::g2_zero();
        for (l_idx, &leg) in legs.iter().enumerate() {
            let cell = Cell { k1, leg };
            let w = cell.weight(p, weights);
            if !w.is_zero() {
                acc_sc = B::g2_add(&acc_sc, &B::g2_scalar_mul(&sec.sc[l_idx], w));
            }
        }
        g1_pairs.push(proj.l1_x[k1].clone());
        g2_pairs.push(acc_sc);
    }
    B::multi_pairing(&g1_pairs, &g2_pairs)
}

/// Witness decryption `decRef`, mirroring `Praxis.decRef` (`Praxis/Dec.lean`) with BSGS search
/// over `[-t_bound, t_bound]`.
///
/// Returns `Ok(Some(msg))` on success, `Ok(None)` if `wKey == 0` or search fails, or `Err`
/// if `x` is not a valid witness for `pp.relation`.
pub fn decrypt<B: BilinearGroups, H: FormOracle<B::Scalar>, K: Kdf>(
    pp: &PublicParams<B::Scalar>,
    form_oracle: &H,
    kdf: &K,
    ct: &Ciphertext<B>,
    x: &[B::Scalar],
) -> Result<Option<Msg>>
where
    B::GT: Eq + Hash,
{
    let p = &pp.params;
    if !pp.relation.is_witness(x) {
        return Err(PraxisError::InvalidWitness(
            "x is not a valid witness for relation".into(),
        ));
    }

    let weights = HonestWeights::compute_streaming(p, pp.beta, form_oracle, &ct.header.seed, x);
    let wk = weights.w_key();
    if wk.is_zero() {
        return Ok(None);
    }

    let quot = pp.qap.honest_quot(p, &pp.relation, x)?;
    let (_tie_poly, tie_quot) = honest_tie_scalars(p, pp.beta, &weights);
    let cross_scalars = honest_cross_scalars(p, pp.beta, &weights);

    let proj = WitnessG1Proj::compute::<B>(ct, x);

    let lam0 = eval_lambda_comb_with_proj::<B>(
        pp,
        ct,
        Sector::Plain,
        x,
        &weights,
        &quot,
        &tie_quot,
        &cross_scalars,
        &proj,
    );
    let lam1 = eval_lambda_comb_with_proj::<B>(
        pp,
        ct,
        Sector::Alpha,
        x,
        &weights,
        &quot,
        &tie_quot,
        &cross_scalars,
        &proj,
    );
    let psi0 = eval_psi_with_proj::<B>(pp, ct, Sector::Plain, &weights, &proj);
    let psi1 = eval_psi_with_proj::<B>(pp, ct, Sector::Alpha, &weights, &proj);

    if B::gt_is_invalid(&ct.gt)
        || B::gt_is_invalid(&lam0)
        || B::gt_is_invalid(&lam1)
        || B::gt_is_invalid(&psi0)
        || B::gt_is_invalid(&psi1)
    {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }

    let cx = c_x(p, x);
    let cx_f = i128_to_field::<B::Scalar>(cx);

    // H' = lam1 - wk * ct.gT - cx * psi1
    let wk_gt = B::gt_scalar_mul(&ct.gt, wk);
    let cx_psi1 = B::gt_scalar_mul(&psi1, cx_f);
    let h_prime = B::gt_sub(&B::gt_sub(&lam1, &wk_gt), &cx_psi1);

    let t_opt = find_t_auto_windowed::<B>(&h_prime, &psi1, p.n_vars, p.g, p.t_bound);
    let Some(t) = t_opt else {
        return Ok(None);
    };

    // K = wk^-1 * (lam0 - (cx + t) * psi0)
    let shift_psi0 = B::gt_scalar_mul(&psi0, i128_to_field::<B::Scalar>(cx + t));
    let key_gt = B::gt_scalar_mul(
        &B::gt_sub(&lam0, &shift_psi0),
        wk.inverse().expect("wk != 0"),
    );

    Ok(Some(kdf.mask_msg::<B>(&key_gt, &ct.header.cm)))
}

/// Unfactored literal evaluation of `Praxis.evalComb` (`Praxis/Dec.lean`) directly mirroring
/// the Lean 4 double/triple sums, used to cross-verify our fast rank-1 factored evaluator.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn eval_lambda_comb_literal<B: BilinearGroups>(
    pp: &PublicParams<B::Scalar>,
    ct: &Ciphertext<B>,
    sector: Sector,
    x: &[B::Scalar],
    weights: &HonestWeights<B::Scalar>,
    quot: &HonestQuotient<B::Scalar>,
    tie_quot_scalars: &[Vec<B::Scalar>; 3],
    cross_scalars: &[Vec<B::Scalar>; 5],
) -> B::GT {
    let p = &pp.params;
    let sec = ct.sector(sector);
    let legs = leg_list(p);
    let cells = cell_list(p);
    let n_cols = p.n_vars + 1;

    let mut acc = B::gt_zero();

    // + ∑_{cl, i, j} (w_cl * x_i * x_j) * (pair(L1[k1, i], R1[l, j]) + pair(L2[k1, i], R2[l, j]))
    for k1 in 0..p.k1 {
        for (l_idx, &leg) in legs.iter().enumerate() {
            let cell = Cell { k1, leg };
            let w = cell.weight(p, weights);
            for i in 0..n_cols {
                for j in 0..n_cols {
                    let coeff = w * x[i] * x[j];
                    if coeff.is_zero() {
                        continue;
                    }
                    let p1 = B::pair(&ct.l1[k1][i], &sec.r1[l_idx][j]);
                    let p2 = B::pair(&ct.l2[k1][i], &sec.r2[l_idx][j]);
                    acc = B::gt_add(&acc, &B::gt_scalar_mul(&B::gt_add(&p1, &p2), coeff));
                }
            }
        }
    }

    // - ∑_{cl, a, j} h(cl)[a + E1*j] * pair(QP[a], QB[cl, j])
    let wk = weights.w_key();
    for (cl_idx, &cell) in cells.iter().enumerate() {
        let (poly, scale) = if cell.is_key_cell() {
            (&quot.hk, wk)
        } else {
            (&quot.ho, cell.weight(p, weights))
        };
        for a in 0..p.e1 {
            for j in 0..p.mq {
                let c = scale * poly_coeff(poly, a + p.e1 * j);
                if !c.is_zero() {
                    let term = B::gt_scalar_mul(&B::pair(&ct.qp[a], &sec.qb[cl_idx][j]), c);
                    acc = B::gt_sub(&acc, &term);
                }
            }
        }
    }

    // - ∑_{cl, a, j} (if U | a then 0 else w_cl * R[a + U*E1p*j] * pair(RP[a], RB[cl, j]))
    for (cl_idx, &cell) in cells.iter().enumerate() {
        let w = cell.weight(p, weights);
        for a in 0..(p.u * p.e1p) {
            if a % p.u == 0 {
                continue;
            }
            let rp_a = ct.rp[a].as_ref().unwrap();
            for j in 0..p.wr {
                let c = w * poly_coeff(&quot.r, a + p.u * p.e1p * j);
                if !c.is_zero() {
                    let term = B::gt_scalar_mul(&B::pair(rp_a, &sec.rb[cl_idx][j]), c);
                    acc = B::gt_sub(&acc, &term);
                }
            }
        }
    }

    // - ∑_{s, e, i} Q[s, e, i] * pair(GY[i], GM[s, e])
    for (s, row) in tie_quot_scalars.iter().enumerate() {
        for (e, &tq) in row.iter().enumerate().take(p.n - 1) {
            for (i, &xi) in x.iter().enumerate().take(n_cols) {
                let c = tq * xi;
                if !c.is_zero() {
                    let term = B::gt_scalar_mul(&B::pair(&ct.gy[i], &sec.gm[s][e]), c);
                    acc = B::gt_sub(&acc, &term);
                }
            }
        }
    }

    // - ∑_{g, e, i} X[g, e, i] * pair(GY[i], GB[g, e])
    for (g, row) in cross_scalars.iter().enumerate() {
        for (e, &cs) in row.iter().enumerate().take(2 * p.n - 1) {
            for (i, &xi) in x.iter().enumerate().take(n_cols) {
                let c = cs * xi;
                if !c.is_zero() {
                    let term = B::gt_scalar_mul(&B::pair(&ct.gy[i], &sec.gb[g][e]), c);
                    acc = B::gt_sub(&acc, &term);
                }
            }
        }
    }

    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forms::expand_form_vecs;
    use crate::{Blake3FormOracle, Blake3Kdf, ExpGroups, QapData, Relation, RowPoints, encrypt};
    use ark_bn254::Fr;
    use ark_ff::One;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn cross_convolutions_match_cell_shifts_at_each_coefficient() {
        use crate::published::CrossIdx::*;
        use ark_ff::UniformRand;

        let p = Params::for_bn254_circuit(4, 4, 4, 192, 2, 12, 8, 2, 2, 5).unwrap();
        let beta = p.beta_fr().unwrap();
        let mut rng = StdRng::seed_from_u64(0xC2055);
        let z = (0..p.n).map(|_| Fr::rand(&mut rng)).collect();
        let weights = HonestWeights::compute_from_z(&p, beta, z);
        let mut expected: [Vec<Fr>; 5] = std::array::from_fn(|_| vec![Fr::zero(); 2 * p.n - 1]);
        for cell in cell_list(&p) {
            let w = cell.weight(&p, &weights);
            let theta = beta.pow([(2 * cell.k1) as u64]);
            let leg_scale = (-beta).pow([cell.leg.exp(&p) as u64]);
            for (d, &z) in weights.z.iter().enumerate() {
                let e = cell.exp(&p) + d;
                let at_neg_one = (-Fr::one()).pow([d as u64]) * z * w;
                let at_neg_beta = (-beta).pow([d as u64]) * z * w;
                let at_mm1 = beta.pow([((p.m - 1) * d) as u64]) * z * w;
                if cell.is_u_cell() {
                    expected[C1Eps.index()][e] += theta * at_neg_one;
                    expected[C2Eps.index()][e] += theta * at_neg_beta;
                    expected[C2Div.index()][e] -= leg_scale * at_mm1;
                    expected[C3Div.index()][e] -= leg_scale * at_neg_one;
                } else {
                    expected[C1Eps.index()][e] -= theta * at_mm1;
                    expected[C3Eps.index()][e] += theta * at_neg_beta;
                }
            }
        }
        assert_eq!(honest_cross_scalars(&p, beta, &weights), expected);
    }

    #[test]
    fn factored_eval_comb_matches_literal_lean_definition() {
        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let x = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = QapData::from_relation(&params, pts, &rel).unwrap();
        let pp = PublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0xCAFE);
        let msg = [0xABu8; 32];
        let ct = encrypt::<ExpGroups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
            .unwrap();

        let fm = Blake3FormOracle.sample_forms(&params, &ct.header.seed);
        let v = expand_form_vecs(&params, &fm);
        let weights = HonestWeights::compute(&params, pp.beta, &v, &x);
        let streaming_weights = HonestWeights::compute_streaming(
            &params,
            pp.beta,
            &Blake3FormOracle,
            &ct.header.seed,
            &x,
        );
        assert_eq!(streaming_weights.z, weights.z);
        assert_eq!(streaming_weights.u_poly, weights.u_poly);
        assert_eq!(streaming_weights.v_poly, weights.v_poly);
        let quot = pp.qap.honest_quot(&params, &pp.relation, &x).unwrap();
        let (_, tq) = honest_tie_scalars(&params, pp.beta, &weights);
        let cs = honest_cross_scalars(&params, pp.beta, &weights);

        for sector in Sector::ALL {
            let fast =
                eval_lambda_comb::<ExpGroups>(&pp, &ct, sector, &x, &weights, &quot, &tq, &cs);
            let lit = eval_lambda_comb_literal::<ExpGroups>(
                &pp, &ct, sector, &x, &weights, &quot, &tq, &cs,
            );
            assert_eq!(fast, lit, "factored vs literal mismatch in {sector:?}");
        }
    }
}
