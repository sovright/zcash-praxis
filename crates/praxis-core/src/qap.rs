use ark_bn254::Fr;
use ark_ff::{FftField, Field, PrimeField, Zero, batch_inversion, batch_inversion_and_mul};
use ark_poly::{
    DenseUVPolynomial, EvaluationDomain, GeneralEvaluationDomain, Polynomial,
    Radix2EvaluationDomain, univariate::DensePolynomial,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashSet;

use crate::error::{PraxisError, Result};
use crate::params::{Params, compute_field_primitive_root, prime_factors};
use crate::relation::{Relation, dot_sparse, form_coeff};

/// Evaluation points for the QAP domain, mirroring `Praxis.RowPoints` (`Praxis/Domain.lean`).
///
/// We use the canonical `place` bijection:
/// - `j = 0 => None` (linear term slot)
/// - `j > 0 => Some(j - 1)` (product term slot `f = j - 1`).
#[derive(Clone, Debug)]
pub struct RowPoints<F: PrimeField + FftField = Fr> {
    pub col_pt: Vec<F>,
    pub rho: F,
    pub delta: Vec<F>,
    pub mu: F,
    pub u: usize,
}

impl RowPoints<Fr> {
    /// Deterministic construction of an admissible `RowPoints` over BN254 `Fr`
    /// satisfying `RowPoints.Admissible` (`Praxis/Domain.lean`).
    pub fn construct_bn254(params: &Params) -> Result<Self> {
        Self::construct(params)
    }
}

impl<F: PrimeField + FftField> RowPoints<F> {
    /// Deterministic construction of an admissible `RowPoints` over prime field `F`
    /// satisfying `RowPoints.Admissible` (`Praxis/Domain.lean`).
    pub fn construct(params: &Params) -> Result<Self> {
        params.validate_for_field::<F>()?;
        let mu = compute_field_primitive_root::<F>(params.c0, params.u)?;
        let n_cols = params.n_vars + 1;

        // Pick col_pt = 1, 2, ..., N + 1, rho = N + 2.
        let col_pt: Vec<_> = (1..=n_cols).map(|i| F::from(i as u64)).collect();
        let rho = F::from((n_cols + 1) as u64);
        let mut cursor = (n_cols + 2) as u64;

        // Two nonzero points belong to the same mu-coset exactly when their U-th powers agree.
        let u = [params.u as u64];
        let mut used_cosets: HashSet<F> = col_pt.par_iter().map(|pt| pt.pow(u)).collect();
        used_cosets.insert(rho.pow(u));
        let mut delta = Vec::with_capacity(params.gates_max);
        while delta.len() < params.gates_max {
            let cand = F::from(cursor);
            cursor += 1;
            if !cand.is_zero() && used_cosets.insert(cand.pow(u)) {
                delta.push(cand);
            }
        }
        drop(used_cosets);

        let pts = Self {
            col_pt,
            rho,
            delta,
            mu,
            u: params.u,
        };
        pts.check_admissible(params)?;
        Ok(pts)
    }

    /// Gate evaluation point `delta[t] * mu^j`.
    pub fn gate_point(&self, t: usize, j: usize) -> F {
        self.delta[t] * self.mu.pow([j as u64])
    }

    /// All `D = N + 2 + U * gates_max` points in deterministic order:
    /// `[col_pt[0..=N], rho, gate_point(0, 0..U), ...]`.
    pub fn all_points(&self) -> Vec<F> {
        let mut pts = Vec::with_capacity(self.col_pt.len() + 1 + self.delta.len() * self.u);
        pts.extend_from_slice(&self.col_pt);
        pts.push(self.rho);
        for t in 0..self.delta.len() {
            let mut cur = self.delta[t];
            for _ in 0..self.u {
                pts.push(cur);
                cur *= self.mu;
            }
        }
        pts
    }

    /// Verify `RowPoints.Admissible` (`Praxis/Domain.lean`):
    /// - `orderOf mu == U`
    /// - `delta[t]^U` pairwise distinct
    /// - all `D` domain points pairwise distinct.
    pub fn check_admissible(&self, params: &Params) -> Result<()> {
        if self.u != params.u || self.u == 0 {
            return Err(PraxisError::InvalidDomain(
                "RowPoints u does not match Params".into(),
            ));
        }
        if self.col_pt.len() != params.n_vars + 1 || self.delta.len() != params.gates_max {
            return Err(PraxisError::InvalidDomain(
                "RowPoints dimensions do not match Params".into(),
            ));
        }
        if self.mu.pow([params.u as u64]) != F::one() {
            return Err(PraxisError::InvalidDomain("mu^U != 1".into()));
        }
        for l in prime_factors(params.u as u64) {
            if self.mu.pow([params.u as u64 / l]) == F::one() {
                return Err(PraxisError::InvalidDomain(format!(
                    "mu does not have exact order U (failed at prime factor {l})"
                )));
            }
        }
        let u = [params.u as u64];
        let cosets: HashSet<F> = self.delta.iter().map(|d| d.pow(u)).collect();
        if cosets.len() != self.delta.len() {
            return Err(PraxisError::InvalidDomain(
                "cosets_distinct failed: duplicate delta_t^U".into(),
            ));
        }

        // Each nonzero gate coset contains U distinct roots of X^U - delta_t^U.
        let mut columns = HashSet::with_capacity(self.col_pt.len() + 1);
        columns.insert(self.rho);
        let duplicate = self.col_pt.iter().any(|&p| !columns.insert(p));
        if duplicate
            || (self.u > 1 && cosets.contains(&F::zero()))
            || cosets.contains(&self.rho.pow(u))
            || self.col_pt.par_iter().any(|p| cosets.contains(&p.pow(u)))
        {
            return Err(PraxisError::InvalidDomain(
                "distinct failed: duplicate domain point".into(),
            ));
        }
        Ok(())
    }
}

/// Complete QAP polynomials for a relation `S` on an admissible domain,
/// mirroring `Praxis.QAPData` (`Praxis/QAP.lean`).
#[derive(Clone, Debug)]
pub struct QapData<F: PrimeField + FftField = Fr> {
    pub points: RowPoints<F>,
    pub a_polys: Vec<DensePolynomial<F>>,
    pub b_polys: Vec<DensePolynomial<F>>,
    pub z0: DensePolynomial<F>,
    pub z: DensePolynomial<F>,
    pub l_rho: DensePolynomial<F>,
}

/// Honest decryption quotient triple `(hk, ho, R)` satisfying `Praxis.HonestQuotient`.
#[derive(Clone, Debug)]
pub struct HonestQuotient<F: PrimeField + FftField = Fr> {
    pub hk: DensePolynomial<F>,
    pub ho: DensePolynomial<F>,
    pub r: DensePolynomial<F>,
}

impl<F: PrimeField + FftField> QapData<F> {
    /// Build `QapData` via exact Lagrange interpolation (matching `RowPoints.toQAP`).
    ///
    /// Suitable for small/medium circuits and KATs; for full `Params.main` (`D = 3.86M`),
    /// an evaluation-domain / streaming FFT builder should be used instead of dense `O(D^2)`
    /// Lagrange interpolation.
    pub fn from_relation(params: &Params, points: RowPoints<F>, rel: &Relation<F>) -> Result<Self> {
        params.validate_for_field::<F>()?;
        rel.check_in_shape(params)?;
        points.check_admissible(params)?;

        let all_pts = points.all_points();
        let d_deg = all_pts.len();
        debug_assert_eq!(d_deg, params.d_deg);

        // Z0(X) = (X - rho) * prod_j (X - col_pt[j])
        let mut z0_roots = Vec::with_capacity(points.col_pt.len() + 1);
        z0_roots.push(points.rho);
        z0_roots.extend_from_slice(&points.col_pt);
        let z0 = poly_from_roots(&z0_roots);

        // Z(X) = prod_{p in all_pts \ {rho}} (X - p)
        let mut z_roots = Vec::with_capacity(d_deg - 1);
        z_roots.extend_from_slice(&points.col_pt);
        for t in 0..params.gates_max {
            for j in 0..params.u {
                z_roots.push(points.gate_point(t, j));
            }
        }
        let z = poly_from_roots(&z_roots);

        // Precompute Lagrange basis polynomials on `all_pts` in O(D^2) using
        // `L_k(X) = (W(X) / (X - x_k)) / W'(x_k)` where `W(X) = prod (X - x_m)`.
        let w_all = poly_from_roots(&all_pts);
        let w_deriv = poly_derivative(&w_all);
        let mut basis = Vec::with_capacity(d_deg);
        for &xk in &all_pts {
            let (q_k, rem) = poly_div_linear(&w_all, xk);
            debug_assert!(rem.is_zero());
            let inv_denom = w_deriv.evaluate(&xk).inverse().expect("distinct points");
            basis.push(poly_scale(&q_k, inv_denom));
        }

        let rho_idx = params.n_vars + 1;
        let l_rho = basis[rho_idx].clone();

        // Precompute Z0(gate_point(t, j))
        let mut z0_gate = vec![vec![F::zero(); params.u]; params.gates_max];
        for (t, row) in z0_gate.iter_mut().enumerate().take(params.gates_max) {
            for (j, slot) in row.iter_mut().enumerate().take(params.u) {
                *slot = z0.evaluate(&points.gate_point(t, j));
            }
        }

        // Build A_i and B_i via linear combinations of Lagrange basis polynomials.
        let n_cols = params.n_vars + 1;
        let mut a_polys = Vec::with_capacity(n_cols);
        let mut b_polys = Vec::with_capacity(n_cols);

        for i in 0..n_cols {
            let mut a_vals = vec![F::zero(); d_deg];
            let mut b_vals = vec![F::zero(); d_deg];

            // Column points (indices 0..=N)
            for j in 0..n_cols {
                a_vals[j] = if j == 0 {
                    F::zero()
                } else if i == j {
                    F::one()
                } else if i == 0 {
                    -F::one()
                } else {
                    F::zero()
                };
                b_vals[j] = if i == j { F::one() } else { F::zero() };
            }

            // rho (index N + 1)
            let e0_i = if i == 0 { F::one() } else { F::zero() };
            a_vals[rho_idx] = e0_i;
            b_vals[rho_idx] = e0_i;

            // Gate points (index N + 2 + t * U + j)
            for (t, z0_row) in z0_gate.iter().enumerate().take(params.gates_max) {
                let gate = &rel.gates[t];
                for (j, &z0d) in z0_row.iter().enumerate().take(params.u) {
                    let idx = rho_idx + 1 + t * params.u + j;
                    if j == 0 {
                        // place(0) = None => (z0d * e0(i), -linear[i])
                        a_vals[idx] = z0d * e0_i;
                        b_vals[idx] = -form_coeff(&gate.linear, i);
                    } else {
                        let f = j - 1;
                        if f < gate.products() {
                            a_vals[idx] = z0d * form_coeff(&gate.left[f], i);
                            b_vals[idx] = form_coeff(&gate.right[f], i);
                        }
                    }
                }
            }

            a_polys.push(linear_comb_polys(&basis, &a_vals));
            b_polys.push(linear_comb_polys(&basis, &b_vals));
        }

        Ok(Self {
            points,
            a_polys,
            b_polys,
            z0,
            z,
            l_rho,
        })
    }

    /// Evaluate `zCell(is_key_cell)` at `tau`: `Z(tau) * (tau - rho)` if key cell, else `Z(tau)`.
    pub fn eval_z_cell(&self, is_key_cell: bool, tau: F) -> F {
        let z_tau = self.z.evaluate(&tau);
        if is_key_cell {
            z_tau * (tau - self.points.rho)
        } else {
            z_tau
        }
    }

    /// Compute `Ax(X) = ∑ x_i A_i(X)`.
    pub fn ax(&self, x: &[F]) -> DensePolynomial<F> {
        linear_comb_polys(&self.a_polys, x)
    }

    /// Compute `Bx(X) = ∑ x_i B_i(X)`.
    pub fn bx(&self, x: &[F]) -> DensePolynomial<F> {
        linear_comb_polys(&self.b_polys, x)
    }

    /// Constructively compute `(hk, ho, R)` satisfying `Praxis.HonestQuotient` (`Praxis/QAP.lean`):
    /// - `Ax * Bx - L_rho = hk * (Z * (X - rho)) + Z0 * R`
    /// - `Ax * Bx = ho * Z + Z0 * R`
    /// - `AllowedRem R`: `deg(R) < U * gates_max` and `R.coeff(k) == 0` whenever `U | k`.
    pub fn honest_quot(
        &self,
        params: &Params,
        rel: &Relation<F>,
        x: &[F],
    ) -> Result<HonestQuotient<F>> {
        if !rel.is_witness(x) {
            return Err(PraxisError::InvalidWitness(
                "x does not satisfy relation Sat".into(),
            ));
        }

        // 1. Interpolate R on the gate points {delta_t * mu^j} with target values
        //    val(t, j) = (Ax(p) * Bx(p)) / Z0(p).
        let n_gate_pts = params.gates_max * params.u;
        let mut gate_pts = Vec::with_capacity(n_gate_pts);
        let mut r_vals = Vec::with_capacity(n_gate_pts);
        for t in 0..params.gates_max {
            let gate = &rel.gates[t];
            for j in 0..params.u {
                gate_pts.push(self.points.gate_point(t, j));
                let val = if j == 0 {
                    -(x[0] * dot_sparse(&gate.linear, x))
                } else {
                    let f = j - 1;
                    if f < gate.products() {
                        dot_sparse(&gate.left[f], x) * dot_sparse(&gate.right[f], x)
                    } else {
                        F::zero()
                    }
                };
                r_vals.push(val);
            }
        }
        let r = lagrange_interpolate(&gate_pts, &r_vals);

        // Verify AllowedRem R
        if r.coeffs.len() > n_gate_pts {
            return Err(PraxisError::DecryptionError(
                "AllowedRem violated: deg(R) >= U * gates_max".into(),
            ));
        }
        for (k, &c) in r.coeffs.iter().enumerate() {
            if k % params.u == 0 && !c.is_zero() {
                return Err(PraxisError::DecryptionError(format!(
                    "AllowedRem violated: non-zero R coeff at multiple {k} of U"
                )));
            }
        }

        // 2. Exact polynomial division for ho and hk.
        let ax = self.ax(x);
        let bx = self.bx(x);
        let ax_bx = &ax * &bx;
        let z0_r = &self.z0 * &r;

        let num_o = &ax_bx - &z0_r;
        let (ho, rem_o) = poly_div_rem(&num_o, &self.z);
        if !rem_o.is_zero() {
            return Err(PraxisError::DecryptionError(
                "HonestQuotient failed: Z does not divide Ax*Bx - Z0*R".into(),
            ));
        }

        let x_minus_rho = DensePolynomial::from_coefficients_vec(vec![-self.points.rho, F::one()]);
        let z_key = &self.z * &x_minus_rho;
        let num_k = &num_o - &self.l_rho;
        let (hk, rem_k) = poly_div_rem(&num_k, &z_key);
        if !rem_k.is_zero() {
            return Err(PraxisError::DecryptionError(
                "HonestQuotient failed: Z*(X-rho) does not divide Ax*Bx - L_rho - Z0*R".into(),
            ));
        }

        Ok(HonestQuotient { hk, ho, r })
    }
}

/// Evaluations of all QAP polynomials at a single point `tau`, computed in `O(D + nnz(S))`
/// without ever materializing dense `A_i(X)` / `B_i(X)` polynomials.
#[derive(Clone, Debug)]
pub struct QapTauEval<F: PrimeField + FftField = Fr> {
    pub a_tau: Vec<F>,
    pub b_tau: Vec<F>,
    pub z0_tau: F,
    pub z_tau: F,
    pub l_rho_tau: F,
    pub tau_minus_rho: F,
}

impl<F: PrimeField + FftField> QapTauEval<F> {
    pub fn z_cell(&self, is_key_cell: bool) -> F {
        if is_key_cell {
            self.z_tau * self.tau_minus_rho
        } else {
            self.z_tau
        }
    }
}

/// Scalable barycentric / sparse QAP representation (`O(D)` memory instead of `O(N * D)`),
/// supporting `O(D + nnz(S))` encryption evaluation at any `tau` and direct witness-only
/// `honest_quot` computation for decryption.
#[derive(Clone, Debug)]
pub struct SparseQap<F: PrimeField + FftField = Fr> {
    pub points: RowPoints<F>,
    pub all_pts: Vec<F>,
    /// Barycentric weights `w_k = 1 / W'(x_k)` where `W(X) = prod_{m=0}^{D-1} (X - x_m)`.
    pub bary_weights: Vec<F>,
    /// Precomputed `Z0(gate_point(t, j))` (`gates_max x U`).
    pub z0_gate: Vec<Vec<F>>,
    pub z0: DensePolynomial<F>,
    pub z: DensePolynomial<F>,
    pub w_all: DensePolynomial<F>,
}

impl<F: PrimeField + FftField> SparseQap<F> {
    /// Build a `SparseQap` for an admissible `RowPoints` domain (independent of the specific relation `S`).
    pub fn new(params: &Params, points: RowPoints<F>) -> Result<Self> {
        params.validate_for_field::<F>()?;
        points.check_admissible(params)?;
        let all_pts = points.all_points();
        let n_cols = params.n_vars + 1;
        let u = params.u;
        let gates_max = params.gates_max;
        let d_deg = all_pts.len();

        // Z0(X) = (X - rho) * prod_j (X - col_pt[j])
        let z_col = poly_from_roots(&points.col_pt);
        let z0 = mul_by_linear(&z_col, -points.rho);

        // Z_gates(X) = P_delta(X^U), where P_delta(Y) = prod_t (Y - delta_t^U).
        let delta_u: Vec<F> = points.delta.par_iter().map(|d| d.pow([u as u64])).collect();
        let p_delta = poly_from_roots(&delta_u);

        // Z(X) = Z_col(X) * Z_gates(X), W_all(X) = Z(X) * (X - rho).
        let z = multiply_by_gate_poly(z_col, &p_delta, u);
        let w_all = mul_by_linear(&z, -points.rho);

        // Precompute z0_gate[t][j] = Z0(delta_t * mu^j) by reducing Z0(X) mod (X^U - delta_t^U)
        // and applying a serial size-U coset FFT parameterized directly by `points.mu`.
        let gate_plan = GateTransformPlan::new(u, points.mu)?;
        let z0_gate: Vec<Vec<F>> = crate::prof::time("setup.qap.z0_gate", || {
            let residues = setup_eval_device(&z0.coeffs, &delta_u, u);
            (0..gates_max)
                .into_par_iter()
                .map(|t| {
                    let mut acc = match &residues {
                        Some(rows) => rows[t * u..(t + 1) * u].to_vec(),
                        None => reduce_gate_row(&z0.coeffs, delta_u[t], u),
                    };
                    let mut dp = F::one();
                    for a in &mut acc {
                        *a *= dp;
                        dp *= points.delta[t];
                    }
                    gate_plan.forward_in_place(&mut acc);
                    acc
                })
                .collect()
        });

        // Compute barycentric weights: bary_weights[k] = 1 / W_all'(all_pts[k]).
        // On S_0 (0..=n_cols): W_all'(c) = Z0'(c) * P_delta(c^U).
        let is_canonical_s0 = points.rho == F::from((n_cols + 1) as u64)
            && points
                .col_pt
                .iter()
                .enumerate()
                .all(|(i, &p)| p == F::from((i + 1) as u64));

        let z0_deriv_vals: Vec<F> = if is_canonical_s0 {
            let mut fact = Vec::with_capacity(n_cols + 1);
            fact.push(F::one());
            for i in 1..=n_cols {
                fact.push(fact[i - 1] * F::from(i as u64));
            }
            (0..=n_cols)
                .into_par_iter()
                .map(|k| {
                    let mag = fact[k] * fact[n_cols - k];
                    if (n_cols - k) % 2 == 1 { -mag } else { mag }
                })
                .collect()
        } else {
            let z0_deriv = poly_derivative(&z0);
            multipoint_eval(&z0_deriv, &all_pts[..=n_cols])
        };

        let col_and_rho_u: Vec<F> = all_pts[..=n_cols]
            .par_iter()
            .map(|p| p.pow([u as u64]))
            .collect();
        let z_gates_vals = crate::prof::time("setup.qap.columns", || {
            if let Some(vals) = setup_eval_device(&p_delta.coeffs, &col_and_rho_u, 1) {
                vals
            } else if gates_max <= 64 {
                col_and_rho_u
                    .par_iter()
                    .map(|&y| horner_eval_serial(&p_delta.coeffs, y))
                    .collect()
            } else {
                multipoint_eval(&p_delta, &col_and_rho_u)
            }
        });

        let mut bary_weights = vec![F::zero(); d_deg];
        bary_weights[..=n_cols]
            .par_iter_mut()
            .zip(z0_deriv_vals.par_iter().zip(&z_gates_vals))
            .for_each(|(dst, (&d0, &zg))| *dst = d0 * zg);
        drop(z0_deriv_vals);
        drop(col_and_rho_u);
        drop(z_gates_vals);

        // On S_1 (gate points): W_all'(x_{t,j}) = z0_gate[t][j] * U * (delta_t^{U-1} * mu^{-j}) * P_delta'(delta_t^U).
        let p_delta_deriv = poly_derivative(&p_delta);
        let p_delta_deriv_vals: Vec<F> = if gates_max <= 512 {
            delta_u
                .par_iter()
                .map(|&y| horner_eval_serial(&p_delta_deriv.coeffs, y))
                .collect()
        } else {
            multipoint_eval(&p_delta_deriv, &delta_u)
        };
        let mu_inv = points
            .mu
            .inverse()
            .ok_or_else(|| PraxisError::InvalidDomain("mu is not invertible".into()))?;
        let u_fr = F::from(u as u64);

        bary_weights[n_cols + 1..]
            .par_chunks_mut(u)
            .enumerate()
            .for_each(|(t, out_row)| {
                let scale_t = u_fr * p_delta_deriv_vals[t] * points.delta[t].pow([(u - 1) as u64]);
                let z0_row = &z0_gate[t];
                let mut mu_inv_pow = F::one();
                for j in 0..u {
                    out_row[j] = z0_row[j] * scale_t * mu_inv_pow;
                    mu_inv_pow *= mu_inv;
                }
            });

        batch_inversion(&mut bary_weights);

        Ok(Self {
            points,
            all_pts,
            bary_weights,
            z0_gate,
            z0,
            z,
            w_all,
        })
    }

    /// Evaluate `A_0(tau)..A_N(tau)`, `B_0(tau)..B_N(tau)`, `Z0(tau)`, `Z(tau)`, and `L_rho(tau)`
    /// in `O(D + nnz(S))` field operations using barycentric Lagrange weights.
    pub fn eval_at_tau(&self, params: &Params, rel: &Relation<F>, tau: F) -> Result<QapTauEval<F>> {
        rel.check_in_shape(params)?;
        let n_cols = params.n_vars + 1;
        if params.products_max >= params.u
            || params.u != self.points.u
            || n_cols != self.points.col_pt.len()
            || params.gates_max != self.points.delta.len()
        {
            return Err(PraxisError::InvalidParams(
                "relation dimensions do not fit this QAP domain".into(),
            ));
        }
        let (columns, gate_points) = self.all_pts.split_at(n_cols + 1);
        let active = rel.gates.iter().map(|g| 1 + g.products()).sum::<usize>();
        let mut diffs = Vec::with_capacity(columns.len() + active);
        diffs.extend(columns.iter().map(|&pt| tau - pt));
        let tau_minus_rho = diffs[n_cols];
        let z0_tau: F = diffs.par_iter().copied().product();
        let w_tau = z0_tau * gate_points.par_iter().map(|&pt| tau - pt).product::<F>();
        if w_tau.is_zero() {
            return Err(PraxisError::EncryptionError(
                "tau coincides with a QAP domain point".into(),
            ));
        }

        // Padded product slots contribute to W(tau), but have zero A_i and B_i evaluations.
        // Keep j=0 even for empty gates: its A_0 value is Z0(delta_t).
        for (gate, row) in rel.gates.iter().zip(gate_points.chunks_exact(params.u)) {
            diffs.extend(row[..1 + gate.products()].iter().map(|&pt| tau - pt));
        }
        batch_inversion_and_mul(&mut diffs, &w_tau);
        let (col_diffs, mut gate_diffs) = diffs.split_at(n_cols + 1);
        let z_tau = col_diffs[n_cols];
        let l_rho_tau = z_tau * self.bary_weights[n_cols];
        let mut b_tau: Vec<F> = col_diffs[..n_cols]
            .par_iter()
            .zip(&self.bary_weights[..n_cols])
            .map(|(&d, &w)| d * w)
            .collect();
        let mut a_tau = b_tau.clone();
        a_tau[0] = l_rho_tau - a_tau[1..].iter().copied().sum::<F>();
        b_tau[0] += l_rho_tau;

        for (t, gate) in rel.gates.iter().enumerate() {
            let (row, rest) = gate_diffs.split_at(1 + gate.products());
            gate_diffs = rest;
            let offset = n_cols + 1 + t * params.u;
            let lagrange = |j: usize| row[j] * self.bary_weights[offset + j];
            let l0 = lagrange(0);
            a_tau[0] += self.z0_gate[t][0] * l0;
            for &(i, c) in &gate.linear {
                b_tau[i] -= c * l0;
            }
            for (f, (left, right)) in gate.left.iter().zip(&gate.right).enumerate() {
                let j = f + 1;
                let lj = lagrange(j);
                let scale_a = self.z0_gate[t][j] * lj;
                for &(i, c) in left {
                    a_tau[i] += c * scale_a;
                }
                for &(i, c) in right {
                    b_tau[i] += c * lj;
                }
            }
        }

        Ok(QapTauEval {
            a_tau,
            b_tau,
            z0_tau,
            z_tau,
            l_rho_tau,
            tau_minus_rho,
        })
    }

    /// Compute `(hk, ho, R)` for an honest witness `x` directly from `SparseQap`
    /// using the exact two-piece CRT `P(X) = P_delta(X^U) * P_0(X) + Z_0(X) * P_1(X)`
    /// and `O(D log D)` coset FFT division.
    pub fn honest_quot(
        &self,
        params: &Params,
        rel: &Relation<F>,
        x: &[F],
    ) -> Result<HonestQuotient<F>> {
        if !rel.is_witness(x) {
            return Err(PraxisError::InvalidWitness(
                "x does not satisfy relation Sat".into(),
            ));
        }
        let d_deg = self.all_pts.len();
        let n_cols = params.n_vars + 1;
        let rho_idx = n_cols;
        let u = params.u;
        let gates_max = params.gates_max;
        let n_gate_pts = gates_max * u;

        let _s_ph = crate::prof::span("dec.quot.s1_evals");
        // Step 1: Populate S_0 evaluations (Ax, Bx) and S_1 evaluations (R, P_{1,A}, P_{1,B}).
        let mut ax_s0 = Vec::with_capacity(n_cols + 1);
        let mut bx_s0 = Vec::with_capacity(n_cols + 1);
        for j in 0..n_cols {
            ax_s0.push(if j == 0 { F::zero() } else { x[j] - x[0] });
            bx_s0.push(x[j]);
        }
        ax_s0.push(x[0]);
        bx_s0.push(x[0]);

        let mut r_vals = vec![F::zero(); n_gate_pts];
        let mut p1a_vals = vec![F::zero(); n_gate_pts];
        let mut p1b_vals = vec![F::zero(); n_gate_pts];

        r_vals
            .par_chunks_mut(u)
            .zip(p1a_vals.par_chunks_mut(u).zip(p1b_vals.par_chunks_mut(u)))
            .enumerate()
            .for_each_init(
                || Vec::with_capacity(u),
                |inv_buf, (t, (r_row, (p1a_row, p1b_row)))| {
                    let gate = &rel.gates[t];
                    let z0_row = &self.z0_gate[t];
                    let active_len = (1 + gate.products()).min(u);

                    let lin = dot_sparse(&gate.linear, x);
                    r_row[0] = -(x[0] * lin);
                    p1a_row[0] = x[0];
                    p1b_row[0] = -lin;

                    for j in 1..active_len {
                        let f = j - 1;
                        let lv = dot_sparse(&gate.left[f], x);
                        let rv = dot_sparse(&gate.right[f], x);
                        r_row[j] = lv * rv;
                        p1a_row[j] = lv;
                        p1b_row[j] = rv;
                    }

                    inv_buf.clear();
                    inv_buf.extend_from_slice(&z0_row[..active_len]);
                    batch_inversion(inv_buf);
                    for j in 0..active_len {
                        p1b_row[j] *= inv_buf[j];
                    }
                },
            );

        drop(_s_ph);
        let _s_ph = crate::prof::span("dec.quot.s2_gate_interp");
        // Step 2: Build G-leaf CosetSubproductTree on {delta_t^U} and interpolate R, P_{1,A}, P_{1,B}.
        let delta_u: Vec<F> = self
            .points
            .delta
            .par_iter()
            .map(|d| d.pow([u as u64]))
            .collect();
        let mut delta_inv = self.points.delta.clone();
        batch_inversion(&mut delta_inv);

        let coset_tree = SubproductTree::new(&delta_u, gates_max <= 32_768);
        let p_delta = coset_tree.root_poly();
        let p_delta_deriv = poly_derivative(&p_delta);
        let mut coset_weights: Vec<F> = if gates_max <= 512 {
            delta_u
                .par_iter()
                .map(|&y| horner_eval_serial(&p_delta_deriv.coeffs, y))
                .collect()
        } else {
            coset_tree.multipoint_eval(&p_delta_deriv)
        };
        batch_inversion(&mut coset_weights);

        let coset_plan = GateTransformPlan::new(u, self.points.mu)?;
        let gate_dev = gate_interp_dev(&delta_u, &coset_weights, u);
        let coset_dev = gate_coset_dev(u, self.points.mu, &delta_inv);

        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        let mut dev_polys: Option<[crate::gpu::DeviceFrBuf; 3]> = None;
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        let mut deferred_p1: Option<(Vec<F>, Vec<F>)> = None;

        let (r, mut p1a, mut p1b) = {
            #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
            let dev_res = if let (Some(gdev), Some(cdev)) = (gate_dev.as_ref(), coset_dev.as_ref())
            {
                interp_gate_cosets_resident(gdev, cdev, &r_vals, &p1a_vals, &p1b_vals)
            } else {
                None
            };
            #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
            let dev_res: Option<(DensePolynomial<F>, ())> = None;

            #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
            if let Some((r_poly, d_r, d_p1a, d_p1b)) = dev_res {
                if r_poly.coeffs.len() > n_gate_pts {
                    return Err(PraxisError::DecryptionError(
                        "AllowedRem violated: deg(R) >= U * gates_max".into(),
                    ));
                }
                for (k, &c) in r_poly.coeffs.iter().enumerate() {
                    if k % u == 0 && !c.is_zero() {
                        return Err(PraxisError::DecryptionError(format!(
                            "AllowedRem violated at k={k}"
                        )));
                    }
                }
                dev_polys = Some([d_p1a, d_p1b, d_r]);
                // Keep the raw gate-coset evaluations so that if `quotient_dev_resident`
                // falls back to the CPU, `p1a` and `p1b` are still interpolated faithfully.
                deferred_p1 = Some((p1a_vals, p1b_vals));
                (r_poly, DensePolynomial::zero(), DensePolynomial::zero())
            } else {
                let r = interpolate_on_gate_cosets(
                    r_vals,
                    gates_max,
                    u,
                    &coset_plan,
                    &delta_inv,
                    &coset_tree,
                    &coset_weights,
                    gate_dev.as_ref(),
                );
                if r.coeffs.len() > n_gate_pts {
                    return Err(PraxisError::DecryptionError(
                        "AllowedRem violated: deg(R) >= U * gates_max".into(),
                    ));
                }
                for (k, &c) in r.coeffs.iter().enumerate() {
                    if k % u == 0 && !c.is_zero() {
                        return Err(PraxisError::DecryptionError(format!(
                            "AllowedRem violated at k={k}"
                        )));
                    }
                }
                let p1a = interpolate_on_gate_cosets(
                    p1a_vals,
                    gates_max,
                    u,
                    &coset_plan,
                    &delta_inv,
                    &coset_tree,
                    &coset_weights,
                    gate_dev.as_ref(),
                );
                let p1b = interpolate_on_gate_cosets(
                    p1b_vals,
                    gates_max,
                    u,
                    &coset_plan,
                    &delta_inv,
                    &coset_tree,
                    &coset_weights,
                    gate_dev.as_ref(),
                );
                (r, p1a, p1b)
            }
            #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
            {
                let _ = (dev_res, coset_dev);
                let r = interpolate_on_gate_cosets(
                    r_vals,
                    gates_max,
                    u,
                    &coset_plan,
                    &delta_inv,
                    &coset_tree,
                    &coset_weights,
                    gate_dev.as_ref(),
                );
                if r.coeffs.len() > n_gate_pts {
                    return Err(PraxisError::DecryptionError(
                        "AllowedRem violated: deg(R) >= U * gates_max".into(),
                    ));
                }
                for (k, &c) in r.coeffs.iter().enumerate() {
                    if k % u == 0 && !c.is_zero() {
                        return Err(PraxisError::DecryptionError(format!(
                            "AllowedRem violated at k={k}"
                        )));
                    }
                }
                let p1a = interpolate_on_gate_cosets(
                    p1a_vals,
                    gates_max,
                    u,
                    &coset_plan,
                    &delta_inv,
                    &coset_tree,
                    &coset_weights,
                    gate_dev.as_ref(),
                );
                let p1b = interpolate_on_gate_cosets(
                    p1b_vals,
                    gates_max,
                    u,
                    &coset_plan,
                    &delta_inv,
                    &coset_tree,
                    &coset_weights,
                    gate_dev.as_ref(),
                );
                (r, p1a, p1b)
            }
        };
        drop(delta_u);
        #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
        {
            drop(coset_plan);
            drop(delta_inv);
            drop(coset_weights);
            drop(coset_tree);
        }

        drop(_s_ph);
        let _s_ph = crate::prof::span("dec.quot.s3_s0_interp");
        // Step 3: Interpolate P_{0,A}, P_{0,B} over the (N+2) S0 points.
        let weighted = |vals: Vec<F>| -> Vec<F> {
            vals.par_iter()
                .zip(&self.bary_weights[..=rho_idx])
                .map(|(&v, &w)| v * w)
                .collect()
        };
        let (u_a, u_b) = (weighted(ax_s0), weighted(bx_s0));
        let (p0a, p0b) = interpolate_pair(&self.all_pts[..=rho_idx], &u_a, &u_b);
        drop(u_a);
        drop(u_b);

        drop(_s_ph);
        let _s_ph = crate::prof::span("dec.quot.s4_reconstruct");
        // Step 4: Reconstruct Ax = Z0 * P_{1,A} + P_delta(X^U) * P_{0,A} and Bx = Z0 * P_{1,B} + P_delta(X^U) * P_{0,B}.
        // Step 5 computes ho = (Ax * Bx - Z0 * R) / Z via two disjoint cosets of size M >= D
        // (degree 2M >= 2D > 2D - 2), cutting peak FFT RAM in half vs a single 2M-size domain.
        let domain_m = GeneralEvaluationDomain::<F>::new(d_deg);
        let cosets = domain_m.as_ref().map(|domain_m| {
            let m_size = domain_m.size();
            let mut offset1 = F::from(0x9e37_79b9_7f4a_7c15_u64);
            let (coset1, offset1_pow) = loop {
                if !offset1.is_zero() {
                    let op = offset1.pow([m_size as u64]);
                    // Gate point `delta_t * mu^j` has `M`-th power `(delta_t^U)^(M / U)`
                    // whenever `U` divides `M`, since `mu` has order `U`.
                    let collides = if m_size.is_multiple_of(u) {
                        self.all_pts[..rho_idx]
                            .par_iter()
                            .any(|pt| pt.pow([m_size as u64]) == op)
                            || self
                                .points
                                .delta
                                .par_iter()
                                .any(|d| d.pow([m_size as u64]) == op)
                    } else {
                        (0..d_deg)
                            .into_par_iter()
                            .any(|k| k != rho_idx && self.all_pts[k].pow([m_size as u64]) == op)
                    };
                    if !collides && let Some(cd) = domain_m.get_coset(offset1) {
                        break (cd, op);
                    }
                }
                offset1 += F::one();
            };

            // Second disjoint coset (X^M - offset2^M) proves exact divisibility across degree 2M >= 2D.
            let mut offset2 = offset1 + F::one();
            let coset2 = loop {
                if !offset2.is_zero()
                    && offset2.pow([m_size as u64]) != offset1_pow
                    && let Some(cd) = domain_m.get_coset(offset2)
                {
                    break cd;
                }
                offset2 += F::one();
            };
            (offset1, coset1, offset2, coset2)
        });
        let not_divisible = || {
            PraxisError::DecryptionError(
                "SparseQap::honest_quot: Z does not divide Ax*Bx - Z0*R".into(),
            )
        };
        drop(_s_ph);

        // With a device, steps 4 and 5 run there without the polynomials coming back.
        let s_dev = crate::prof::span("dec.quot.s5_quotient");
        let dev = match (&domain_m, &cosets) {
            (Some(domain_m), Some((offset1, _, offset2, _))) => {
                #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
                let res = if let Some([d_p1a, d_p1b, d_r]) = dev_polys.as_ref() {
                    quotient_dev_resident(
                        domain_m,
                        [d_p1a, d_p1b, d_r],
                        [&p0a.coeffs, &p0b.coeffs, &self.z0.coeffs, &self.z.coeffs],
                        (&p_delta, u),
                        (*offset1, *offset2),
                    )
                } else {
                    quotient_dev(
                        domain_m,
                        [
                            &p1a.coeffs,
                            &p1b.coeffs,
                            &p0a.coeffs,
                            &p0b.coeffs,
                            &self.z0.coeffs,
                            &r.coeffs,
                            &self.z.coeffs,
                        ],
                        (&p_delta, u),
                        (*offset1, *offset2),
                    )
                };
                #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
                let res = quotient_dev(
                    domain_m,
                    [
                        &p1a.coeffs,
                        &p1b.coeffs,
                        &p0a.coeffs,
                        &p0b.coeffs,
                        &self.z0.coeffs,
                        &r.coeffs,
                        &self.z.coeffs,
                    ],
                    (&p_delta, u),
                    (*offset1, *offset2),
                );
                res
            }
            _ => None,
        };
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        drop(dev_polys);
        drop(s_dev);
        let ho = if let Some((mut ho, z_zero, nonzero)) = dev {
            #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
            {
                drop(deferred_p1);
                drop(coset_plan);
                drop(delta_inv);
                drop(coset_weights);
                drop(coset_tree);
            }
            if z_zero {
                return Err(PraxisError::DecryptionError(
                    "SparseQap::honest_quot: coset collided with root of Z".into(),
                ));
            }
            if !ho[d_deg..].par_iter().all(|c| c.is_zero()) || nonzero {
                return Err(not_divisible());
            }
            ho.truncate(d_deg);
            DensePolynomial::from_coefficients_vec(ho)
        } else {
            #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
            {
                if let Some((p1a_vals, p1b_vals)) = deferred_p1.take() {
                    p1a = interpolate_on_gate_cosets(
                        p1a_vals,
                        gates_max,
                        u,
                        &coset_plan,
                        &delta_inv,
                        &coset_tree,
                        &coset_weights,
                        gate_dev.as_ref(),
                    );
                    p1b = interpolate_on_gate_cosets(
                        p1b_vals,
                        gates_max,
                        u,
                        &coset_plan,
                        &delta_inv,
                        &coset_tree,
                        &coset_weights,
                        gate_dev.as_ref(),
                    );
                }
                drop(coset_plan);
                drop(delta_inv);
                drop(coset_weights);
                drop(coset_tree);
            }
            let _ = (&mut p1a, &mut p1b);
            let _s_ph = crate::prof::span("dec.quot.s4_reconstruct");
            let (mut ax_coeffs, mut bx_coeffs) =
                if let Some(domain_d) = GeneralEvaluationDomain::<F>::new(d_deg) {
                    let mut z0_fft = self.z0.coeffs.clone();
                    coset_fft(&domain_d, &mut z0_fft);
                    let mut a_c = if p1a.is_zero() {
                        vec![F::zero(); d_deg]
                    } else {
                        let mut v = p1a.coeffs;
                        coset_fft(&domain_d, &mut v);
                        v.par_iter_mut().zip(&z0_fft).for_each(|(a, &z)| *a *= z);
                        coset_ifft(&domain_d, &mut v);
                        v.truncate(d_deg);
                        v
                    };
                    if a_c.len() < d_deg {
                        a_c.resize(d_deg, F::zero());
                    }
                    let mut b_c = if p1b.is_zero() {
                        vec![F::zero(); d_deg]
                    } else {
                        let mut v = p1b.coeffs;
                        coset_fft(&domain_d, &mut v);
                        v.par_iter_mut().zip(&z0_fft).for_each(|(b, &z)| *b *= z);
                        coset_ifft(&domain_d, &mut v);
                        v.truncate(d_deg);
                        v
                    };
                    if b_c.len() < d_deg {
                        b_c.resize(d_deg, F::zero());
                    }
                    (a_c, b_c)
                } else {
                    let mut a_c = poly_mul_fast(&self.z0, &p1a).coeffs;
                    a_c.resize(d_deg, F::zero());
                    let mut b_c = poly_mul_fast(&self.z0, &p1b).coeffs;
                    b_c.resize(d_deg, F::zero());
                    (a_c, b_c)
                };

            add_pdelta_xpowu_mul_p0(&mut ax_coeffs, &p_delta, &p0a, u);
            drop(p0a);
            add_pdelta_xpowu_mul_p0(&mut bx_coeffs, &p_delta, &p0b, u);
            drop(p0b);
            drop(p_delta);
            let ax = DensePolynomial::from_coefficients_vec(ax_coeffs);
            let bx = DensePolynomial::from_coefficients_vec(bx_coeffs);

            drop(_s_ph);
            let _s_ph = crate::prof::span("dec.quot.s5_quotient");
            if let (Some(domain_m), Some((_, coset1, _, coset2))) = (domain_m, cosets) {
                let m_size = domain_m.size();
                let mut num_eval = if !r.is_zero() && !self.z0.is_zero() {
                    let mut z0_eval = self.z0.coeffs.clone();
                    coset_fft(&coset1, &mut z0_eval);
                    let mut r_eval = r.coeffs.clone();
                    coset_fft(&coset1, &mut r_eval);
                    z0_eval
                        .par_iter_mut()
                        .zip(&r_eval)
                        .for_each(|(z0v, &rv)| *z0v = -(*z0v * rv));
                    z0_eval
                } else {
                    vec![F::zero(); m_size]
                };

                if !ax.is_zero() && !bx.is_zero() {
                    let mut ax_eval = ax.coeffs.clone();
                    coset_fft(&coset1, &mut ax_eval);
                    let mut bx_eval = bx.coeffs.clone();
                    coset_fft(&coset1, &mut bx_eval);
                    num_eval
                        .par_iter_mut()
                        .zip(ax_eval.par_iter().zip(&bx_eval))
                        .for_each(|(num, (&av, &bv))| *num += av * bv);
                }

                let mut z_eval = self.z.coeffs.clone();
                coset_fft(&coset1, &mut z_eval);
                if z_eval.par_iter().any(|v| v.is_zero()) {
                    return Err(PraxisError::DecryptionError(
                        "SparseQap::honest_quot: coset collided with root of Z".into(),
                    ));
                }
                batch_inversion(&mut z_eval);
                num_eval
                    .par_iter_mut()
                    .zip(&z_eval)
                    .for_each(|(num, &zinv)| *num *= zinv);
                drop(z_eval);

                coset_ifft(&coset1, &mut num_eval);
                if !num_eval[d_deg..].par_iter().all(|c| c.is_zero()) {
                    return Err(PraxisError::DecryptionError(
                        "SparseQap::honest_quot: Z does not divide Ax*Bx - Z0*R".into(),
                    ));
                }
                num_eval.truncate(d_deg);
                let ho = DensePolynomial::from_coefficients_vec(num_eval);

                let mut diff_eval = if ax.is_zero() || bx.is_zero() {
                    drop(ax);
                    drop(bx);
                    vec![F::zero(); m_size]
                } else {
                    let mut ax_eval = ax.coeffs;
                    coset_fft(&coset2, &mut ax_eval);
                    let mut bx_eval = bx.coeffs;
                    coset_fft(&coset2, &mut bx_eval);
                    ax_eval
                        .par_iter_mut()
                        .zip(&bx_eval)
                        .for_each(|(a, &b)| *a *= b);
                    ax_eval
                };

                if !r.is_zero() && !self.z0.is_zero() {
                    let mut z0_eval = self.z0.coeffs.clone();
                    coset_fft(&coset2, &mut z0_eval);
                    let mut r_eval = r.coeffs.clone();
                    coset_fft(&coset2, &mut r_eval);
                    diff_eval
                        .par_iter_mut()
                        .zip(z0_eval.par_iter().zip(&r_eval))
                        .for_each(|(d, (&z0v, &rv))| *d -= z0v * rv);
                }

                if !ho.is_zero() {
                    let mut ho_eval = ho.coeffs.clone();
                    coset_fft(&coset2, &mut ho_eval);
                    let mut z_eval = self.z.coeffs.clone();
                    coset_fft(&coset2, &mut z_eval);
                    diff_eval
                        .par_iter_mut()
                        .zip(ho_eval.par_iter().zip(&z_eval))
                        .for_each(|(d, (&hv, &zv))| *d -= hv * zv);
                }

                if diff_eval.par_iter().any(|v| !v.is_zero()) {
                    return Err(not_divisible());
                }
                ho
            } else {
                let ax_bx = poly_mul_fast(&ax, &bx);
                drop(ax);
                drop(bx);
                let z0_r = poly_mul_fast(&self.z0, &r);
                let num_o = &ax_bx - &z0_r;
                let (ho, rem_o) = poly_div_rem(&num_o, &self.z);
                if !rem_o.is_zero() {
                    return Err(PraxisError::DecryptionError(
                        "SparseQap::honest_quot: Z does not divide Ax*Bx - Z0*R".into(),
                    ));
                }
                ho
            }
        };

        let _s_ph = crate::prof::span("dec.quot.s6_hk");
        // Step 6: Compute hk(X) = (ho(X) - Z(rho)^{-1}) / (X - rho) in a single O(D) pass.
        let (hk, ho_at_rho) = poly_div_linear(&ho, self.points.rho);
        if ho_at_rho != self.bary_weights[rho_idx] {
            return Err(PraxisError::DecryptionError(
                "SparseQap::honest_quot: Z*(X-rho) does not divide Ax*Bx - L_rho - Z0*R".into(),
            ));
        }

        Ok(HonestQuotient { hk, ho, r })
    }
}

const TREE_BASE: usize = 64;
const TREE_BASE_CACHED: usize = 16;

/// The polynomials `sum_i w[i] * prod_{j != i} (X - xs[j])` for the weights `wa` and for the
/// weights `wb`. One pass over a subproduct tree that is never stored: each node multiplies
/// out its vanishing polynomial from the same transforms of its children's that both
/// interpolants need.
fn interpolate_pair<F: FftField>(
    xs: &[F],
    wa: &[F],
    wb: &[F],
) -> (DensePolynomial<F>, DensePolynomial<F>) {
    debug_assert!(wa.len() == xs.len() && wb.len() == xs.len());
    if xs.is_empty() {
        return (DensePolynomial::zero(), DensePolynomial::zero());
    }
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if std::any::TypeId::of::<F>() == std::any::TypeId::of::<Fr>()
        && xs.len() >= 1024
        && let Some(ctx) = crate::gpu::GpuContext::global()
    {
        // SAFETY: `F` is `Fr` (checked via `TypeId` above).
        let xs_fr = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<Fr>(), xs.len()) };
        let wa_fr = unsafe { std::slice::from_raw_parts(wa.as_ptr().cast::<Fr>(), wa.len()) };
        let wb_fr = unsafe { std::slice::from_raw_parts(wb.as_ptr().cast::<Fr>(), wb.len()) };
        if let Some((a, b)) = crate::gpu::cuda_interp_pair(ctx, xs_fr, wa_fr, wb_fr) {
            let cast = |v: Vec<Fr>| -> Vec<F> {
                let mut v = std::mem::ManuallyDrop::new(v);
                // SAFETY: `F` is `Fr` (checked via `TypeId` above).
                unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast::<F>(), v.len(), v.capacity()) }
            };
            return (
                DensePolynomial::from_coefficients_vec(cast(a)),
                DensePolynomial::from_coefficients_vec(cast(b)),
            );
        }
    }
    let [_, a, b] = interpolate_pair_node(xs, wa, wb, false);
    (
        DensePolynomial::from_coefficients_vec(a),
        DensePolynomial::from_coefficients_vec(b),
    )
}

/// For the points `xs`: their vanishing polynomial (left empty unless `with_vanishing`) and
/// the interpolants of [`interpolate_pair`], as coefficients; empty for zero.
fn interpolate_pair_node<F: FftField>(
    xs: &[F],
    wa: &[F],
    wb: &[F],
    with_vanishing: bool,
) -> [Vec<F>; 3] {
    let len = xs.len();
    if len <= TREE_BASE {
        let t = poly_from_roots(xs).coeffs;
        let a = leaf_interpolant(&t, xs, wa);
        let b = leaf_interpolant(&t, xs, wb);
        return [t, a, b];
    }
    let mid = len / 2;
    let left = || interpolate_pair_node(&xs[..mid], &wa[..mid], &wb[..mid], true);
    let right = || interpolate_pair_node(&xs[mid..], &wa[mid..], &wb[mid..], true);
    let ([tl, al, bl], [tr, ar, br]) = if len >= 512 {
        rayon::join(left, right)
    } else {
        (left(), right())
    };
    // Both cross terms have degree below `len`. The vanishing product has one
    // extra coefficient, always 1, which we can restore after the inverse FFT.
    let domain = (mid.min(len - mid) > TREE_BASE)
        .then(|| GeneralEvaluationDomain::<F>::new(len))
        .flatten();
    let Some(domain) = domain else {
        let cross = |l: &[F], r: &[F]| {
            let mut out = poly_mul_schoolbook(l, &tr).coeffs;
            add_into(&mut out, &poly_mul_schoolbook(r, &tl).coeffs);
            out
        };
        let t = if with_vanishing {
            poly_mul_schoolbook(&tl, &tr).coeffs
        } else {
            Vec::new()
        };
        return [t, cross(&al, &ar), cross(&bl, &br)];
    };
    let mut evals: Vec<Vec<F>> = [tl, tr, al, ar, bl, br]
        .into_par_iter()
        .map(|mut v| {
            if !v.is_empty() {
                coset_fft(&domain, &mut v);
            }
            v
        })
        .collect();
    let (te, rest) = evals.split_at_mut(2);
    let (tle, tre) = (&te[0], &te[1]);
    // `l * tr + r * tl` from the transforms, overwriting those of `l` and `r`.
    let cross = |l: &mut Vec<F>, r: &mut Vec<F>| -> Vec<F> {
        let mut out = match (l.is_empty(), r.is_empty()) {
            (true, true) => return Vec::new(),
            (false, true) => {
                l.par_iter_mut().zip(tre).for_each(|(x, &y)| *x *= y);
                std::mem::take(l)
            }
            (true, false) => {
                r.par_iter_mut().zip(tle).for_each(|(x, &y)| *x *= y);
                std::mem::take(r)
            }
            (false, false) => {
                l.par_iter_mut()
                    .zip(r.par_iter().zip(tre.par_iter().zip(tle)))
                    .for_each(|(x, (&rv, (&trv, &tlv)))| *x = *x * trv + rv * tlv);
                std::mem::take(l)
            }
        };
        coset_ifft(&domain, &mut out);
        trim_zeros(&mut out);
        out
    };
    let (ab, bb) = rest.split_at_mut(2);
    let (a, b) = rayon::join(
        || {
            let (l, r) = ab.split_at_mut(1);
            cross(&mut l[0], &mut r[0])
        },
        || {
            let (l, r) = bb.split_at_mut(1);
            cross(&mut l[0], &mut r[0])
        },
    );
    let t = if with_vanishing {
        let mut t: Vec<F> = tle.par_iter().zip(tre).map(|(&x, &y)| x * y).collect();
        coset_ifft(&domain, &mut t);
        if domain.size() == len {
            // Modulo X^len - 1 the leading monomial wrapped into the constant.
            t[0] -= F::one();
            t.push(F::one());
        } else {
            trim_zeros(&mut t);
        }
        t
    } else {
        Vec::new()
    };
    [t, a, b]
}

/// `sum_i w[i] * t / (X - xs[i])` for `t` the vanishing polynomial of the leaf points `xs`;
/// empty when every weight is zero.
fn leaf_interpolant<F: Field>(t: &[F], xs: &[F], w: &[F]) -> Vec<F> {
    if w.iter().all(|w| w.is_zero()) {
        return Vec::new();
    }
    let n = t.len();
    let mut acc = vec![F::zero(); xs.len()];
    for (&a, &w) in xs.iter().zip(w) {
        if w.is_zero() {
            continue;
        }
        let mut carry = t[n - 1];
        acc[n - 2] += w * carry;
        for k in (1..n - 1).rev() {
            carry = t[k] + carry * a;
            acc[k - 1] += w * carry;
        }
    }
    trim_zeros(&mut acc);
    acc
}

fn add_into<F: Field>(acc: &mut Vec<F>, other: &[F]) {
    if acc.len() < other.len() {
        acc.resize(other.len(), F::zero());
    }
    for (a, &b) in acc.iter_mut().zip(other) {
        *a += b;
    }
    trim_zeros(acc);
}

fn trim_zeros<F: Field>(v: &mut Vec<F>) {
    while v.last().is_some_and(|c| c.is_zero()) {
        v.pop();
    }
}

fn horner_eval_serial<F: Field>(coeffs: &[F], x: F) -> F {
    let mut acc = F::zero();
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn poly_mul_schoolbook<F: Field>(a: &[F], b: &[F]) -> DensePolynomial<F> {
    if a.is_empty() || b.is_empty() {
        return DensePolynomial::zero();
    }
    let mut out = vec![F::zero(); a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        if ai.is_zero() {
            continue;
        }
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    DensePolynomial::from_coefficients_vec(out)
}

fn poly_mul_fast<F: FftField>(
    a: &DensePolynomial<F>,
    b: &DensePolynomial<F>,
) -> DensePolynomial<F> {
    if a.is_zero() || b.is_zero() {
        return DensePolynomial::zero();
    }
    if a.coeffs.len().min(b.coeffs.len()) <= TREE_BASE {
        poly_mul_schoolbook(&a.coeffs, &b.coeffs)
    } else if let Some(domain) = gpu_mul_domain::<F>(a.coeffs.len() + b.coeffs.len() - 1) {
        let (mut ea, mut eb) = (a.coeffs.clone(), b.coeffs.clone());
        coset_fft(&domain, &mut ea);
        coset_fft(&domain, &mut eb);
        ea.par_iter_mut().zip(&eb).for_each(|(x, &y)| *x *= y);
        drop(eb);
        coset_ifft(&domain, &mut ea);
        DensePolynomial::from_coefficients_vec(ea)
    } else {
        a * b
    }
}

/// Multiply Z_col(X) by P_delta(X^u). On an n-point domain, (omega^i)^u
/// repeats after n/u points if u divides n. Transform P_delta on that smaller
/// domain instead of materializing and transforming a mostly zero polynomial.
fn multiply_by_gate_poly<F: FftField>(
    z_col: DensePolynomial<F>,
    p_delta: &DensePolynomial<F>,
    u: usize,
) -> DensePolynomial<F> {
    let len = z_col.coeffs.len() + p_delta.degree() * u;
    if u > 1
        && len >= 1 << 13
        && let Some(domain) = GeneralEvaluationDomain::<F>::new(len)
        && domain.size().is_multiple_of(u)
        && let Some(short) = GeneralEvaluationDomain::<F>::new(domain.size() / u)
        && short.size() == domain.size() / u
        && short.group_gen() == domain.group_gen().pow([u as u64])
    {
        let mut gates = p_delta.coeffs.clone();
        coset_fft(&short, &mut gates);
        let mut z = z_col.coeffs;
        coset_fft(&domain, &mut z);
        z.par_chunks_mut(gates.len()).for_each(|chunk| {
            for (a, b) in chunk.iter_mut().zip(&gates) {
                *a *= b;
            }
        });
        coset_ifft(&domain, &mut z);
        return DensePolynomial::from_coefficients_vec(z);
    }
    poly_mul_fast(&z_col, &expand_in_x_pow_u(p_delta, u))
}

fn mul_by_linear<F: Field>(p: &DensePolynomial<F>, c: F) -> DensePolynomial<F> {
    if p.is_zero() {
        return DensePolynomial::zero();
    }
    let n = p.coeffs.len();
    let mut out = Vec::with_capacity(n + 1);
    out.push(p.coeffs[0] * c);
    let pair = |w: &[F]| w[0] + w[1] * c;
    if n >= 1 << 14 {
        out.par_extend(p.coeffs.par_windows(2).map(pair));
    } else {
        out.extend(p.coeffs.windows(2).map(pair));
    }
    out.push(p.coeffs[n - 1]);
    DensePolynomial::from_coefficients_vec(out)
}

fn expand_in_x_pow_u<F: Field>(p: &DensePolynomial<F>, u: usize) -> DensePolynomial<F> {
    if p.is_zero() {
        return DensePolynomial::zero();
    }
    let mut coeffs = vec![F::zero(); (p.coeffs.len() - 1) * u + 1];
    for (i, &c) in p.coeffs.iter().enumerate() {
        coeffs[i * u] = c;
    }
    DensePolynomial::from_coefficients_vec(coeffs)
}

/// Serial in-place radix-2 Cooley-Tukey FFT/IFFT parameterized by an arbitrary primitive `n`-th root `omega`.
#[derive(Clone)]
struct Radix2Plan<F: Field> {
    n: usize,
    log_n: usize,
    n_inv: F,
    fwd_roots: Vec<F>,
    inv_roots: Vec<F>,
}

impl<F: Field> Radix2Plan<F> {
    fn new(n: usize, omega: F) -> Result<Self> {
        if !n.is_power_of_two() || n == 0 {
            return Err(PraxisError::InvalidDomain(
                "Radix2Plan requires power-of-two size".into(),
            ));
        }
        let log_n = n.trailing_zeros() as usize;
        let omega_inv = omega
            .inverse()
            .ok_or_else(|| PraxisError::InvalidDomain("omega is zero".into()))?;
        let n_inv = F::from(n as u64)
            .inverse()
            .ok_or_else(|| PraxisError::InvalidDomain("n not invertible".into()))?;
        let half = n / 2;
        let mut fwd_roots = Vec::with_capacity(half);
        let mut inv_roots = Vec::with_capacity(half);
        let mut cur_f = F::one();
        let mut cur_i = F::one();
        for _ in 0..half {
            fwd_roots.push(cur_f);
            inv_roots.push(cur_i);
            cur_f *= omega;
            cur_i *= omega_inv;
        }
        Ok(Self {
            n,
            log_n,
            n_inv,
            fwd_roots,
            inv_roots,
        })
    }

    fn transform_in_place(&self, a: &mut [F], roots: &[F]) {
        debug_assert_eq!(a.len(), self.n);
        if self.n <= 1 {
            return;
        }
        let shift = usize::BITS - self.log_n as u32;
        for i in 0..self.n {
            let j = i.reverse_bits() >> shift;
            if i < j {
                a.swap(i, j);
            }
        }
        for s in 1..=self.log_n {
            let m = 1usize << s;
            let half = m >> 1;
            let step = self.n >> s;
            for start in (0..self.n).step_by(m) {
                for k in 0..half {
                    let w = roots[k * step];
                    let u = a[start + k];
                    let v = a[start + k + half] * w;
                    a[start + k] = u + v;
                    a[start + k + half] = u - v;
                }
            }
        }
    }

    fn forward_in_place(&self, a: &mut [F]) {
        self.transform_in_place(a, &self.fwd_roots);
    }

    fn inverse_in_place(&self, a: &mut [F]) {
        self.transform_in_place(a, &self.inv_roots);
        if self.n > 1 {
            for v in a.iter_mut() {
                *v *= self.n_inv;
            }
        }
    }
}

/// Bluestein odd-size DFT plan (for odd `n >= 3`) using a serial `Radix2Plan` convolution.
struct BluesteinOddPlan<F: FftField> {
    n: usize,
    conv_size: usize,
    chirp_pos: Vec<F>,
    b_fft: Vec<F>,
    conv_plan: Radix2Plan<F>,
}

impl<F: FftField> BluesteinOddPlan<F> {
    fn new(n: usize, w: F) -> Result<Self> {
        debug_assert!(n >= 3 && n % 2 == 1);
        let exp = (n as u64).div_ceil(2);
        let eta = w.pow([exp]);
        let eta_inv = eta
            .inverse()
            .ok_or_else(|| PraxisError::InvalidDomain("eta not invertible".into()))?;

        let mut chirp_pos = Vec::with_capacity(n);
        for j in 0..n {
            let jj = ((j as u128 * j as u128) % (n as u128)) as u64;
            chirp_pos.push(eta.pow([jj]));
        }

        let conv_size = (3 * n - 2).next_power_of_two();
        let dom = Radix2EvaluationDomain::<F>::new(conv_size).ok_or_else(|| {
            PraxisError::InvalidDomain("Bluestein convolution domain exceeds 2-adicity".into())
        })?;
        let conv_plan = Radix2Plan::new(conv_size, dom.group_gen)?;

        let mut b_fft = vec![F::zero(); conv_size];
        for (idx, slot) in b_fft.iter_mut().enumerate().take(2 * n - 1) {
            let d_abs = (idx as isize - (n as isize - 1)).unsigned_abs();
            let dd = ((d_abs as u128 * d_abs as u128) % (n as u128)) as u64;
            *slot = eta_inv.pow([dd]);
        }
        conv_plan.forward_in_place(&mut b_fft);

        Ok(Self {
            n,
            conv_size,
            chirp_pos,
            b_fft,
            conv_plan,
        })
    }

    fn apply(&self, input: &[F], out: &mut [F]) {
        let mut a = vec![F::zero(); self.conv_size];
        for s in 0..self.n {
            a[s] = input[s] * self.chirp_pos[s];
        }
        self.conv_plan.forward_in_place(&mut a);
        for (ai, &bi) in a.iter_mut().zip(&self.b_fft) {
            *ai *= bi;
        }
        self.conv_plan.inverse_in_place(&mut a);
        for j in 0..self.n {
            out[j] = self.chirp_pos[j] * a[self.n - 1 + j];
        }
    }
}

/// Serial size-`U` DFT / IDFT plan parameterized directly by `points.mu`.
struct MixedBluesteinPlan<F: FftField> {
    u: usize,
    r1: usize,
    r2: usize,
    mu: F,
    mu_inv: F,
    u_inv: F,
    r1_fwd: Radix2Plan<F>,
    r1_inv: Radix2Plan<F>,
    r2_fwd: BluesteinOddPlan<F>,
    r2_inv: BluesteinOddPlan<F>,
}

enum GateTransformPlan<F: FftField> {
    Identity,
    Radix2(Radix2Plan<F>),
    Direct {
        u: usize,
        fwd_mat: Vec<F>,
        inv_mat: Vec<F>,
    },
    MixedBluestein(Box<MixedBluesteinPlan<F>>),
}

impl<F: FftField> GateTransformPlan<F> {
    fn new(u: usize, mu: F) -> Result<Self> {
        if u <= 1 {
            return Ok(Self::Identity);
        }
        if u.is_power_of_two() && u.trailing_zeros() <= F::TWO_ADICITY {
            return Ok(Self::Radix2(Radix2Plan::new(u, mu)?));
        }
        let mu_inv = mu
            .inverse()
            .ok_or_else(|| PraxisError::InvalidDomain("mu not invertible".into()))?;
        let u_inv = F::from(u as u64)
            .inverse()
            .ok_or_else(|| PraxisError::InvalidDomain("U not invertible".into()))?;

        if u <= 256 {
            let mut mu_pows = Vec::with_capacity(u);
            let mut mu_inv_pows = Vec::with_capacity(u);
            let mut cf = F::one();
            let mut ci = F::one();
            for _ in 0..u {
                mu_pows.push(cf);
                mu_inv_pows.push(ci);
                cf *= mu;
                ci *= mu_inv;
            }
            let mut fwd_mat = Vec::with_capacity(u * u);
            let mut inv_mat = Vec::with_capacity(u * u);
            for j in 0..u {
                for s in 0..u {
                    let idx = (j * s) % u;
                    fwd_mat.push(mu_pows[idx]);
                    inv_mat.push(u_inv * mu_inv_pows[idx]);
                }
            }
            return Ok(Self::Direct {
                u,
                fwd_mat,
                inv_mat,
            });
        }

        let k = u.trailing_zeros();
        if k > F::TWO_ADICITY {
            return Err(PraxisError::InvalidDomain(
                "U 2-adic factor exceeds field TWO_ADICITY".into(),
            ));
        }
        let r1 = 1usize << k;
        let r2 = u >> k;
        let r1_fwd = Radix2Plan::new(r1, mu.pow([r2 as u64]))?;
        let r1_inv = Radix2Plan::new(r1, mu_inv.pow([r2 as u64]))?;
        let r2_fwd = BluesteinOddPlan::new(r2, mu.pow([r1 as u64]))?;
        let r2_inv = BluesteinOddPlan::new(r2, mu_inv.pow([r1 as u64]))?;

        Ok(Self::MixedBluestein(Box::new(MixedBluesteinPlan {
            u,
            r1,
            r2,
            mu,
            mu_inv,
            u_inv,
            r1_fwd,
            r1_inv,
            r2_fwd,
            r2_inv,
        })))
    }

    fn forward_in_place(&self, a: &mut [F]) {
        match self {
            Self::Identity => {}
            Self::Radix2(plan) => plan.forward_in_place(a),
            Self::Direct { u, fwd_mat, .. } => {
                let mut tmp = [F::zero(); 256];
                for j in 0..*u {
                    let row = &fwd_mat[j * *u..(j + 1) * *u];
                    let mut acc = F::zero();
                    for s in 0..*u {
                        acc += row[s] * a[s];
                    }
                    tmp[j] = acc;
                }
                a.copy_from_slice(&tmp[..*u]);
            }
            Self::MixedBluestein(m) => {
                Self::mixed_transform(m.u, m.r1, m.r2, m.mu, &m.r1_fwd, &m.r2_fwd, a);
            }
        }
    }

    fn inverse_in_place(&self, a: &mut [F]) {
        match self {
            Self::Identity => {}
            Self::Radix2(plan) => plan.inverse_in_place(a),
            Self::Direct { u, inv_mat, .. } => {
                let mut tmp = [F::zero(); 256];
                for s in 0..*u {
                    let row = &inv_mat[s * *u..(s + 1) * *u];
                    let mut acc = F::zero();
                    for j in 0..*u {
                        acc += row[j] * a[j];
                    }
                    tmp[s] = acc;
                }
                a.copy_from_slice(&tmp[..*u]);
            }
            Self::MixedBluestein(m) => {
                Self::mixed_transform(m.u, m.r1, m.r2, m.mu_inv, &m.r1_inv, &m.r2_inv, a);
                for v in a.iter_mut() {
                    *v *= m.u_inv;
                }
            }
        }
    }

    fn mixed_transform(
        u: usize,
        r1: usize,
        r2: usize,
        w: F,
        r1_plan: &Radix2Plan<F>,
        r2_plan: &BluesteinOddPlan<F>,
        a: &mut [F],
    ) {
        if r1 == 1 {
            let mut out = vec![F::zero(); u];
            r2_plan.apply(a, &mut out);
            a.copy_from_slice(&out);
            return;
        }
        let mut grid = vec![F::zero(); u];
        let mut col_in = vec![F::zero(); r2];
        let mut col_out = vec![F::zero(); r2];
        let mut w_s1 = F::one();
        for s1 in 0..r1 {
            for s2 in 0..r2 {
                col_in[s2] = a[s2 * r1 + s1];
            }
            r2_plan.apply(&col_in, &mut col_out);
            let mut tw = F::one();
            for j2 in 0..r2 {
                grid[j2 * r1 + s1] = col_out[j2] * tw;
                tw *= w_s1;
            }
            w_s1 *= w;
        }
        for j2 in 0..r2 {
            let row = &mut grid[j2 * r1..(j2 + 1) * r1];
            r1_plan.forward_in_place(row);
            for j1 in 0..r1 {
                a[j1 * r2 + j2] = row[j1];
            }
        }
    }
}

struct CachedNodeFft<F: Field> {
    fft_size: usize,
    plan: Radix2Plan<F>,
    left_fft: Vec<F>,
    right_fft: Vec<F>,
}

enum SubproductNode<F: Field> {
    Leaf {
        start: usize,
        end: usize,
        poly: Option<DensePolynomial<F>>,
    },
    Internal {
        start: usize,
        end: usize,
        poly: DensePolynomial<F>,
        left: Box<SubproductNode<F>>,
        right: Box<SubproductNode<F>>,
        cached_fft: Option<CachedNodeFft<F>>,
    },
}

impl<F: FftField> SubproductNode<F> {
    fn len(&self) -> usize {
        match self {
            Self::Leaf { start, end, .. } | Self::Internal { start, end, .. } => end - start,
        }
    }

    fn poly_opt(&self) -> Option<&DensePolynomial<F>> {
        match self {
            Self::Leaf { poly, .. } => poly.as_ref(),
            Self::Internal { poly, .. } => Some(poly),
        }
    }

    fn poly_or_compute<'a>(&'a self, xs: &[F]) -> Cow<'a, DensePolynomial<F>> {
        match self {
            Self::Leaf { start, end, poly } => match poly {
                Some(p) => Cow::Borrowed(p),
                None => Cow::Owned(poly_from_roots(&xs[*start..*end])),
            },
            Self::Internal { poly, .. } => Cow::Borrowed(poly),
        }
    }
}

struct SubproductTree<F: Field> {
    xs: Vec<F>,
    root: SubproductNode<F>,
}

struct InterpLayerScratch<F> {
    left: Vec<F>,
    right: Vec<F>,
    fft_a: Vec<F>,
    fft_b: Vec<F>,
}

impl<F> Default for InterpLayerScratch<F> {
    fn default() -> Self {
        Self {
            left: Vec::new(),
            right: Vec::new(),
            fft_a: Vec::new(),
            fft_b: Vec::new(),
        }
    }
}

struct InterpScratch<F> {
    layers: Vec<InterpLayerScratch<F>>,
}

impl<F> Default for InterpScratch<F> {
    fn default() -> Self {
        Self { layers: Vec::new() }
    }
}

impl<F: FftField> SubproductTree<F> {
    fn new(xs: &[F], cache_ffts: bool) -> Self {
        let xs_vec = xs.to_vec();
        let leaf_base = if cache_ffts {
            TREE_BASE_CACHED
        } else {
            TREE_BASE
        };
        let root = if xs_vec.is_empty() {
            SubproductNode::Leaf {
                start: 0,
                end: 0,
                poly: Some(DensePolynomial::from_coefficients_vec(vec![F::one()])),
            }
        } else {
            Self::build_node(&xs_vec, 0, xs_vec.len(), cache_ffts, leaf_base)
        };
        Self { xs: xs_vec, root }
    }

    fn build_node(
        xs: &[F],
        start: usize,
        end: usize,
        cache_ffts: bool,
        leaf_base: usize,
    ) -> SubproductNode<F> {
        let len = end - start;
        if len <= leaf_base {
            let poly = if cache_ffts {
                Some(poly_from_roots(&xs[start..end]))
            } else {
                None
            };
            return SubproductNode::Leaf { start, end, poly };
        }
        let mid = start + len / 2;
        let (left, right) = if len >= 512 {
            rayon::join(
                || Box::new(Self::build_node(xs, start, mid, cache_ffts, leaf_base)),
                || Box::new(Self::build_node(xs, mid, end, cache_ffts, leaf_base)),
            )
        } else {
            (
                Box::new(Self::build_node(xs, start, mid, cache_ffts, leaf_base)),
                Box::new(Self::build_node(xs, mid, end, cache_ffts, leaf_base)),
            )
        };

        let left_poly = left.poly_or_compute(xs);
        let right_poly = right.poly_or_compute(xs);
        let poly = poly_mul_fast(&left_poly, &right_poly);

        let cached_fft = if cache_ffts && (mid - start) > leaf_base && (end - mid) > leaf_base {
            let fft_size = len.next_power_of_two();
            Radix2EvaluationDomain::<F>::new(fft_size).and_then(|dom| {
                Radix2Plan::new(fft_size, dom.group_gen).ok().map(|plan| {
                    let mut left_fft = left_poly.coeffs.clone();
                    left_fft.resize(fft_size, F::zero());
                    plan.forward_in_place(&mut left_fft);

                    let mut right_fft = right_poly.coeffs.clone();
                    right_fft.resize(fft_size, F::zero());
                    plan.forward_in_place(&mut right_fft);

                    CachedNodeFft {
                        fft_size,
                        plan,
                        left_fft,
                        right_fft,
                    }
                })
            })
        } else {
            None
        };

        SubproductNode::Internal {
            start,
            end,
            poly,
            left,
            right,
            cached_fft,
        }
    }

    fn root_poly(&self) -> DensePolynomial<F> {
        self.root.poly_or_compute(&self.xs).into_owned()
    }

    fn multipoint_eval(&self, poly: &DensePolynomial<F>) -> Vec<F> {
        let n = self.xs.len();
        let mut out = vec![F::zero(); n];
        if n == 0 || poly.is_zero() {
            return out;
        }
        let reduced = match self.root.poly_opt() {
            Some(rp) if poly.degree() >= rp.degree() => Cow::Owned(poly_div_rem(poly, rp).1),
            _ => Cow::Borrowed(poly),
        };
        Self::eval_node(&self.root, &self.xs, &reduced, &mut out);
        out
    }

    fn eval_node(node: &SubproductNode<F>, xs: &[F], poly: &DensePolynomial<F>, out: &mut [F]) {
        if poly.is_zero() {
            return;
        }
        match node {
            SubproductNode::Leaf { start, end, .. } => {
                for (dst, &x) in out.iter_mut().zip(&xs[*start..*end]) {
                    *dst = horner_eval_serial(&poly.coeffs, x);
                }
            }
            SubproductNode::Internal {
                start,
                end,
                left,
                right,
                ..
            } => {
                let len = end - start;
                let mid_rel = left.len();
                let (out_l, out_r) = out.split_at_mut(mid_rel);
                let mut eval_left = || {
                    let rem_l = match left.poly_opt() {
                        Some(lp) if poly.degree() >= lp.degree() => {
                            Cow::Owned(poly_div_rem(poly, lp).1)
                        }
                        _ => Cow::Borrowed(poly),
                    };
                    Self::eval_node(left, xs, &rem_l, out_l);
                };
                let mut eval_right = || {
                    let rem_r = match right.poly_opt() {
                        Some(rp) if poly.degree() >= rp.degree() => {
                            Cow::Owned(poly_div_rem(poly, rp).1)
                        }
                        _ => Cow::Borrowed(poly),
                    };
                    Self::eval_node(right, xs, &rem_r, out_r);
                };
                if len >= 512 {
                    rayon::join(eval_left, eval_right);
                } else {
                    eval_left();
                    eval_right();
                }
            }
        }
    }

    fn interpolate_with_weights_scratch(
        &self,
        u_weights: &[F],
        scratch: &mut InterpScratch<F>,
        out: &mut Vec<F>,
    ) {
        debug_assert_eq!(u_weights.len(), self.xs.len());
        out.clear();
        if self.xs.is_empty() {
            return;
        }
        Self::interp_node_into(&self.root, &self.xs, u_weights, 0, out, scratch);
    }

    fn interp_node_into(
        node: &SubproductNode<F>,
        xs: &[F],
        u_weights: &[F],
        depth: usize,
        out: &mut Vec<F>,
        scratch: &mut InterpScratch<F>,
    ) {
        match node {
            SubproductNode::Leaf { start, end, poly } => {
                out.clear();
                let m = end - start;
                if m == 0 || u_weights[*start..*end].iter().all(|w| w.is_zero()) {
                    return;
                }
                let t_poly = match poly {
                    Some(p) => Cow::Borrowed(p),
                    None => Cow::Owned(poly_from_roots(&xs[*start..*end])),
                };
                let t_coeffs = &t_poly.coeffs;
                let n = t_coeffs.len();
                out.resize(m, F::zero());
                for i in 0..m {
                    let w = u_weights[*start + i];
                    if w.is_zero() {
                        continue;
                    }
                    let a = xs[*start + i];
                    let mut carry = t_coeffs[n - 1];
                    out[n - 2] += w * carry;
                    for k in (1..n - 1).rev() {
                        carry = t_coeffs[k] + carry * a;
                        out[k - 1] += w * carry;
                    }
                }
                while out.last().is_some_and(|c| c.is_zero()) {
                    out.pop();
                }
            }
            SubproductNode::Internal {
                start,
                end,
                left,
                right,
                cached_fft,
                ..
            } => {
                if scratch.layers.len() <= depth {
                    scratch
                        .layers
                        .resize_with(depth + 1, InterpLayerScratch::default);
                }
                let mut layer = std::mem::take(&mut scratch.layers[depth]);
                Self::interp_node_into(left, xs, u_weights, depth + 1, &mut layer.left, scratch);
                Self::interp_node_into(right, xs, u_weights, depth + 1, &mut layer.right, scratch);

                out.clear();
                if layer.left.is_empty() && layer.right.is_empty() {
                    scratch.layers[depth] = layer;
                    return;
                }

                if let Some(cf) = cached_fft {
                    out.resize(cf.fft_size, F::zero());
                    if !layer.left.is_empty() {
                        layer.fft_a.clear();
                        layer.fft_a.extend_from_slice(&layer.left);
                        layer.fft_a.resize(cf.fft_size, F::zero());
                        cf.plan.forward_in_place(&mut layer.fft_a);
                        for (o, (&nl, &tr)) in
                            out.iter_mut().zip(layer.fft_a.iter().zip(&cf.right_fft))
                        {
                            *o += nl * tr;
                        }
                    }
                    if !layer.right.is_empty() {
                        layer.fft_b.clear();
                        layer.fft_b.extend_from_slice(&layer.right);
                        layer.fft_b.resize(cf.fft_size, F::zero());
                        cf.plan.forward_in_place(&mut layer.fft_b);
                        for (o, (&nr, &tl)) in
                            out.iter_mut().zip(layer.fft_b.iter().zip(&cf.left_fft))
                        {
                            *o += nr * tl;
                        }
                    }
                    cf.plan.inverse_in_place(out);
                } else {
                    let len = end - start;
                    out.resize(len, F::zero());
                    if !layer.left.is_empty() {
                        let t_r = right.poly_or_compute(xs);
                        for (i, &ai) in layer.left.iter().enumerate() {
                            if ai.is_zero() {
                                continue;
                            }
                            for (j, &bj) in t_r.coeffs.iter().enumerate() {
                                out[i + j] += ai * bj;
                            }
                        }
                    }
                    if !layer.right.is_empty() {
                        let t_l = left.poly_or_compute(xs);
                        for (i, &ai) in layer.right.iter().enumerate() {
                            if ai.is_zero() {
                                continue;
                            }
                            for (j, &bj) in t_l.coeffs.iter().enumerate() {
                                out[i + j] += ai * bj;
                            }
                        }
                    }
                }
                while out.last().is_some_and(|c| c.is_zero()) {
                    out.pop();
                }
                scratch.layers[depth] = layer;
            }
        }
    }
}

/// Remainder modulo X^u - x, padded to u coefficients for the coset FFT.
fn reduce_gate_row<F: Field>(coeffs: &[F], x: F, u: usize) -> Vec<F> {
    let mut acc = vec![F::zero(); u];
    for (i, chunk) in coeffs.chunks(u).rev().enumerate() {
        if i > 0 {
            for a in &mut acc {
                *a *= x;
            }
        }
        for (a, &c) in acc.iter_mut().zip(chunk) {
            *a += c;
        }
    }
    acc
}

/// Each point produces a row of coefficients modulo X^stride - x. The gate
/// reduction uses stride U, while evaluation at the columns uses stride one.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn setup_eval_device<F: FftField>(coeffs: &[F], xs: &[F], stride: usize) -> Option<Vec<F>> {
    // Amortize the transfer over enough independent lanes and Horner steps.
    // Keep very high degrees on the asymptotically faster subproduct tree.
    if std::any::TypeId::of::<F>() != std::any::TypeId::of::<Fr>()
        || xs.len().checked_mul(stride)? < 1 << 14
        || coeffs.len().checked_div(stride)? < 32
        || (stride == 1 && coeffs.len() > 1 << 13)
    {
        return None;
    }
    let ctx = crate::gpu::GpuContext::global()?;
    let start = crate::prof::enabled().then(std::time::Instant::now);
    // SAFETY: the TypeId check above makes both slice casts and the returned
    // vector's element type, size and alignment identical.
    let values = unsafe {
        let coeffs = std::slice::from_raw_parts(coeffs.as_ptr().cast::<Fr>(), coeffs.len());
        let xs = std::slice::from_raw_parts(xs.as_ptr().cast::<Fr>(), xs.len());
        let mut out =
            std::mem::ManuallyDrop::new(crate::gpu::cuda_fr_eval_strided(ctx, coeffs, xs, stride)?);
        Vec::from_raw_parts(out.as_mut_ptr().cast::<F>(), out.len(), out.capacity())
    };
    if let Some(start) = start {
        crate::prof::record("setup.qap.device_eval", start.elapsed());
    }
    Some(values)
}

#[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
fn setup_eval_device<F: FftField>(_coeffs: &[F], _xs: &[F], _stride: usize) -> Option<Vec<F>> {
    None
}

fn multipoint_eval<F: FftField>(poly: &DensePolynomial<F>, xs: &[F]) -> Vec<F> {
    if xs.is_empty() || poly.is_zero() {
        return vec![F::zero(); xs.len()];
    }
    if poly.coeffs.len() <= TREE_BASE || xs.len() <= TREE_BASE {
        return if xs.len() >= 128 {
            xs.par_iter()
                .map(|&x| horner_eval_serial(&poly.coeffs, x))
                .collect()
        } else {
            xs.iter()
                .map(|&x| horner_eval_serial(&poly.coeffs, x))
                .collect()
        };
    }
    if xs.len() > poly.coeffs.len().saturating_mul(2) {
        let chunk_size = poly.coeffs.len().max(TREE_BASE);
        let mut out = vec![F::zero(); xs.len()];
        out.par_chunks_mut(chunk_size)
            .zip(xs.par_chunks(chunk_size))
            .for_each(|(out_chunk, xs_chunk)| {
                let tree = SubproductTree::new(xs_chunk, false);
                let vals = tree.multipoint_eval(poly);
                out_chunk.copy_from_slice(&vals);
            });
        return out;
    }
    let tree = SubproductTree::new(xs, false);
    tree.multipoint_eval(poly)
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
type GateInterpDev = crate::gpu::InterpPlan;
#[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
type GateInterpDev = ();

/// Device tables for interpolating many weight vectors on `xs` at once: a balanced subproduct
/// tree with 16-slot leaves, the barycentric `weights` folded into the leaf matrices.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn gate_interp_dev<F: FftField>(xs: &[F], weights: &[F], u: usize) -> Option<GateInterpDev> {
    use std::any::TypeId;
    let g = xs.len();
    if TypeId::of::<F>() != TypeId::of::<Fr>() || g < 256 || u < 64 || weights.len() != g {
        return None;
    }
    let ctx = crate::gpu::GpuContext::global()?;
    // SAFETY: `F` is `Fr` (checked by `TypeId` above), so the slice casts are identities.
    let (xs, weights) = unsafe {
        (
            std::slice::from_raw_parts(xs.as_ptr().cast::<Fr>(), g),
            std::slice::from_raw_parts(weights.as_ptr().cast::<Fr>(), g),
        )
    };
    let k = g.next_power_of_two();
    let leaves = k / 16;
    let levels = leaves.trailing_zeros() as usize;
    // Leaf ranges: halve `levels` times, as `len / 2` on the left.
    let mut bounds = vec![0usize, g];
    for _ in 0..levels {
        let mut next = Vec::with_capacity(bounds.len() * 2 - 1);
        for w in bounds.windows(2) {
            next.push(w[0]);
            next.push(w[0] + (w[1] - w[0]) / 2);
        }
        next.push(g);
        bounds = next;
    }
    let lstart: Vec<u32> = bounds.iter().map(|&b| b as u32).collect();
    let leaf_polys: Vec<DensePolynomial<Fr>> = bounds
        .par_windows(2)
        .map(|w| poly_from_roots(&xs[w[0]..w[1]]))
        .collect();
    let mut mat = vec![Fr::zero(); k * 16];
    mat.par_chunks_mut(256).enumerate().for_each(|(l, m)| {
        let t = &leaf_polys[l].coeffs;
        let cnt = t.len() - 1;
        for i in 0..cnt {
            let p = bounds[l] + i;
            // Synthetic division: T(Y) / (Y - x_p), scaled by the point's weight.
            let mut carry = t[cnt];
            for c in (0..cnt).rev() {
                m[i * 16 + c] = carry * weights[p];
                carry = t[c] + carry * xs[p];
            }
        }
    });
    let mut hl = vec![Fr::zero(); levels * k];
    let mut hr = vec![Fr::zero(); levels * k];
    let mut polys = leaf_polys;
    for lvl in 0..levels {
        let n = 32usize << lvl;
        let dom = Radix2EvaluationDomain::<Fr>::new(n)?;
        let n_inv = dom.size_inv;
        let shift = usize::BITS - n.trailing_zeros();
        let hat = |poly: &DensePolynomial<Fr>, out: &mut [Fr]| {
            let ev = dom.fft(&poly.coeffs);
            for (i, o) in out.iter_mut().enumerate() {
                *o = ev[i.reverse_bits() >> shift] * n_inv;
            }
        };
        hl[lvl * k..(lvl + 1) * k]
            .par_chunks_mut(n)
            .zip(hr[lvl * k..(lvl + 1) * k].par_chunks_mut(n))
            .enumerate()
            .for_each(|(p, (l, r))| {
                hat(&polys[2 * p], l);
                hat(&polys[2 * p + 1], r);
            });
        polys = polys
            .par_chunks(2)
            .map(|c| poly_mul_fast(&c[0], &c[1]))
            .collect();
    }
    let dom = Radix2EvaluationDomain::<Fr>::new(k)?;
    let powers = |w: Fr| -> Vec<Fr> {
        let mut v = Vec::with_capacity(k / 2);
        let mut cur = <Fr as Field>::ONE;
        for _ in 0..k / 2 {
            v.push(cur);
            cur *= w;
        }
        v
    };
    crate::gpu::cuda_interp_plan(
        ctx,
        k,
        &lstart,
        [
            &mat,
            &hl,
            &hr,
            &powers(dom.group_gen),
            &powers(dom.group_gen_inv),
        ],
    )
}

#[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
fn gate_interp_dev<F: FftField>(_xs: &[F], _weights: &[F], _u: usize) -> Option<GateInterpDev> {
    None
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
type GateCosetDev = crate::gpu::CosetScalePlan;
#[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
type GateCosetDev = ();

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn gate_coset_dev<F: FftField>(u: usize, mu: F, delta_inv: &[F]) -> Option<GateCosetDev> {
    use std::any::TypeId;
    if TypeId::of::<F>() != TypeId::of::<Fr>()
        || !u.is_power_of_two()
        || u < 64
        || delta_inv.len() < 256
    {
        return None;
    }
    let ctx = crate::gpu::GpuContext::global()?;
    // SAFETY: `F` is `Fr` (checked by `TypeId` above).
    unsafe {
        let mu = *(&mu as *const F).cast::<Fr>();
        let delta_inv =
            std::slice::from_raw_parts(delta_inv.as_ptr().cast::<Fr>(), delta_inv.len());
        crate::gpu::cuda_coset_scale_plan(ctx, u, mu, delta_inv)
    }
}

#[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
fn gate_coset_dev<F: FftField>(_u: usize, _mu: F, _delta_inv: &[F]) -> Option<GateCosetDev> {
    None
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
#[allow(clippy::type_complexity)]
fn interp_gate_cosets_resident<F: FftField>(
    plan: &GateInterpDev,
    coset: &GateCosetDev,
    r_vals: &[F],
    p1a_vals: &[F],
    p1b_vals: &[F],
) -> Option<(
    DensePolynomial<F>,
    crate::gpu::DeviceFrBuf,
    crate::gpu::DeviceFrBuf,
    crate::gpu::DeviceFrBuf,
)> {
    use std::any::TypeId;
    if TypeId::of::<F>() != TypeId::of::<Fr>() {
        return None;
    }
    let ctx = crate::gpu::GpuContext::global()?;
    // SAFETY: `F` is `Fr` (checked by `TypeId` above).
    unsafe {
        let cast = |v: &[F]| std::slice::from_raw_parts(v.as_ptr().cast::<Fr>(), v.len());
        let (d_r, r_host) =
            crate::gpu::cuda_interp_coset_dev(ctx, plan, coset, cast(r_vals), true)?;
        let (d_p1a, _) =
            crate::gpu::cuda_interp_coset_dev(ctx, plan, coset, cast(p1a_vals), false)?;
        let (d_p1b, _) =
            crate::gpu::cuda_interp_coset_dev(ctx, plan, coset, cast(p1b_vals), false)?;
        let mut r_vec = std::mem::ManuallyDrop::new(r_host?);
        let r_vec = Vec::from_raw_parts(
            r_vec.as_mut_ptr().cast::<F>(),
            r_vec.len(),
            r_vec.capacity(),
        );
        Some((
            DensePolynomial::from_coefficients_vec(r_vec),
            d_r,
            d_p1a,
            d_p1b,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn interpolate_on_gate_cosets<F: FftField>(
    mut vals: Vec<F>,
    gates_max: usize,
    u: usize,
    coset_plan: &GateTransformPlan<F>,
    delta_inv: &[F],
    coset_tree: &SubproductTree<F>,
    coset_weights: &[F],
    dev: Option<&GateInterpDev>,
) -> DensePolynomial<F> {
    let u_inv = F::from(u as u64).inverse();
    vals.par_chunks_mut(u).enumerate().for_each(|(t, chunk)| {
        if chunk.iter().all(|c| c.is_zero()) {
            return;
        }
        if let Some(u_inv) = u_inv
            && chunk[1..].iter().all(|c| c.is_zero())
        {
            let mut v = chunk[0] * u_inv;
            let d_inv = delta_inv[t];
            for c in chunk.iter_mut() {
                *c = v;
                v *= d_inv;
            }
            return;
        }
        coset_plan.inverse_in_place(chunk);
        let d_inv = delta_inv[t];
        let mut dp = F::one();
        for c in chunk.iter_mut() {
            *c *= dp;
            dp *= d_inv;
        }
    });

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if let (Some(dev), Some(ctx)) = (dev, crate::gpu::GpuContext::global()) {
        // SAFETY: a plan only exists when `F` is `Fr` (see `gate_interp_dev`).
        let raw =
            unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr().cast::<Fr>(), vals.len()) };
        if crate::gpu::cuda_interp(ctx, dev, raw, u).is_some() {
            return DensePolynomial::from_coefficients_vec(vals);
        }
    }
    #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
    let _ = dev;

    let slice_polys: Vec<Vec<F>> = (0..u)
        .into_par_iter()
        .map_init(
            || (vec![F::zero(); gates_max], InterpScratch::default()),
            |(u_slice, scratch), s| {
                let mut all_zero = true;
                for t in 0..gates_max {
                    let v = vals[t * u + s];
                    if !v.is_zero() {
                        all_zero = false;
                        u_slice[t] = v * coset_weights[t];
                    } else {
                        u_slice[t] = F::zero();
                    }
                }
                if all_zero {
                    Vec::new()
                } else {
                    let mut poly_out = Vec::new();
                    coset_tree.interpolate_with_weights_scratch(u_slice, scratch, &mut poly_out);
                    poly_out
                }
            },
        )
        .collect();
    drop(vals);

    let mut out = vec![F::zero(); gates_max * u];
    for (s, sp) in slice_polys.into_iter().enumerate() {
        for (q, &c) in sp.iter().enumerate() {
            out[q * u + s] = c;
        }
    }
    DensePolynomial::from_coefficients_vec(out)
}

fn add_pdelta_xpowu_mul_p0<F: FftField>(
    out: &mut [F],
    p_delta: &DensePolynomial<F>,
    p0: &DensePolynomial<F>,
    u: usize,
) {
    if p_delta.is_zero() || p0.is_zero() {
        return;
    }
    let d_deg = out.len();
    let max_slice_len = p0.coeffs.len().div_ceil(u);
    let prod_len = p_delta.coeffs.len() + max_slice_len - 1;
    let fft_size = prod_len.next_power_of_two();

    let use_slice_fft = prod_len > TREE_BASE
        && max_slice_len > TREE_BASE
        && p_delta.coeffs.len() > TREE_BASE
        && fft_size < d_deg / 4;

    if use_slice_fft
        && let Some(dom) = Radix2EvaluationDomain::<F>::new(fft_size)
        && let Ok(plan) = Radix2Plan::new(fft_size, dom.group_gen)
    {
        let mut p_delta_fft = p_delta.coeffs.clone();
        p_delta_fft.resize(fft_size, F::zero());
        plan.forward_in_place(&mut p_delta_fft);

        let batch_size = 128usize;
        for batch_start in (0..u).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(u);
            let prods: Vec<Vec<F>> = (batch_start..batch_end)
                .into_par_iter()
                .map(|s| {
                    let mut buf = vec![F::zero(); fft_size];
                    let mut any_nz = false;
                    let mut q = 0usize;
                    let mut idx = s;
                    while idx < p0.coeffs.len() {
                        let c = p0.coeffs[idx];
                        if !c.is_zero() {
                            buf[q] = c;
                            any_nz = true;
                        }
                        q += 1;
                        idx += u;
                    }
                    if !any_nz {
                        return Vec::new();
                    }
                    plan.forward_in_place(&mut buf);
                    for (b, &pd) in buf.iter_mut().zip(&p_delta_fft) {
                        *b *= pd;
                    }
                    plan.inverse_in_place(&mut buf);
                    buf.truncate(prod_len);
                    buf
                })
                .collect();
            for (offset, prod) in prods.into_iter().enumerate() {
                let s = batch_start + offset;
                for (q, &c) in prod.iter().enumerate() {
                    let idx = q * u + s;
                    if idx < d_deg {
                        out[idx] += c;
                    }
                }
            }
        }
        return;
    }

    if p_delta.coeffs.len() <= TREE_BASE || max_slice_len <= TREE_BASE {
        let batch_size = 128usize;
        for batch_start in (0..u).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(u);
            let prods: Vec<Vec<F>> = (batch_start..batch_end)
                .into_par_iter()
                .map(|s| {
                    let mut slice = Vec::with_capacity(max_slice_len);
                    let mut idx = s;
                    while idx < p0.coeffs.len() {
                        slice.push(p0.coeffs[idx]);
                        idx += u;
                    }
                    if slice.iter().all(|c| c.is_zero()) {
                        return Vec::new();
                    }
                    poly_mul_schoolbook(&p_delta.coeffs, &slice).coeffs
                })
                .collect();
            for (offset, prod) in prods.into_iter().enumerate() {
                let s = batch_start + offset;
                for (q, &c) in prod.iter().enumerate() {
                    let idx = q * u + s;
                    if idx < d_deg {
                        out[idx] += c;
                    }
                }
            }
        }
        return;
    }

    let z_gates = expand_in_x_pow_u(p_delta, u);
    let prod = poly_mul_fast(&z_gates, p0);
    for (dst, &src) in out.iter_mut().zip(&prod.coeffs) {
        *dst += src;
    }
}

/// Return coefficient `k` of a polynomial (0 if `k >= coeffs.len()`).
pub fn poly_coeff<F: Field>(p: &DensePolynomial<F>, k: usize) -> F {
    p.coeffs.get(k).copied().unwrap_or_else(F::zero)
}

/// Build monic polynomial `prod_i (X - roots[i])`.
pub fn poly_from_roots<F: FftField>(roots: &[F]) -> DensePolynomial<F> {
    if roots.is_empty() {
        return DensePolynomial::from_coefficients_vec(vec![F::one()]);
    }
    if roots.len() <= TREE_BASE {
        let mut coeffs = Vec::with_capacity(roots.len() + 1);
        coeffs.push(-roots[0]);
        coeffs.push(F::one());
        for &r in &roots[1..] {
            let len = coeffs.len();
            coeffs.push(coeffs[len - 1]);
            for i in (1..len).rev() {
                coeffs[i] = coeffs[i - 1] - r * coeffs[i];
            }
            coeffs[0] *= -r;
        }
        return DensePolynomial::from_coefficients_vec(coeffs);
    }
    let mid = roots.len() / 2;
    let (left, right) = if roots.len() >= 512 {
        rayon::join(
            || poly_from_roots(&roots[..mid]),
            || poly_from_roots(&roots[mid..]),
        )
    } else {
        (
            poly_from_roots(&roots[..mid]),
            poly_from_roots(&roots[mid..]),
        )
    };
    poly_mul_fast(&left, &right)
}

/// Formal derivative `p'(X)`.
pub fn poly_derivative<F: Field>(p: &DensePolynomial<F>) -> DensePolynomial<F> {
    if p.coeffs.len() <= 1 {
        return DensePolynomial::zero();
    }
    let mut coeffs = Vec::with_capacity(p.coeffs.len() - 1);
    for (i, &c) in p.coeffs.iter().enumerate().skip(1) {
        coeffs.push(c * F::from(i as u64));
    }
    DensePolynomial::from_coefficients_vec(coeffs)
}

/// Synthetic division of `p(X)` by `(X - a)`, returning `(quotient, remainder)`.
pub fn poly_div_linear<F: Field>(p: &DensePolynomial<F>, a: F) -> (DensePolynomial<F>, F) {
    if p.coeffs.is_empty() {
        return (DensePolynomial::zero(), F::zero());
    }
    let n = p.coeffs.len();
    if n == 1 {
        return (DensePolynomial::zero(), p.coeffs[0]);
    }
    let mut q = vec![F::zero(); n - 1];
    let mut carry = p.coeffs[n - 1];
    q[n - 2] = carry;
    for i in (1..n - 1).rev() {
        carry = p.coeffs[i] + carry * a;
        q[i - 1] = carry;
    }
    let rem = p.coeffs[0] + carry * a;
    (DensePolynomial::from_coefficients_vec(q), rem)
}

/// Scale polynomial by scalar `s`.
pub fn poly_scale<F: Field>(p: &DensePolynomial<F>, s: F) -> DensePolynomial<F> {
    if s.is_zero() || p.is_zero() {
        return DensePolynomial::zero();
    }
    DensePolynomial::from_coefficients_vec(p.coeffs.iter().map(|&c| c * s).collect())
}

/// Compute `∑ weights[k] * polys[k]`.
pub fn linear_comb_polys<F: Field>(
    polys: &[DensePolynomial<F>],
    weights: &[F],
) -> DensePolynomial<F> {
    let max_len = polys.iter().map(|p| p.coeffs.len()).max().unwrap_or(0);
    let mut acc = vec![F::zero(); max_len];
    for (p, &w) in polys.iter().zip(weights.iter()) {
        if w.is_zero() {
            continue;
        }
        for (i, &c) in p.coeffs.iter().enumerate() {
            acc[i] += w * c;
        }
    }
    DensePolynomial::from_coefficients_vec(acc)
}

/// Lagrange interpolation through `(xs[k], ys[k])` in `O(m^2)`.
pub fn lagrange_interpolate<F: FftField>(xs: &[F], ys: &[F]) -> DensePolynomial<F> {
    debug_assert_eq!(xs.len(), ys.len());
    let m = xs.len();
    if m == 0 {
        return DensePolynomial::zero();
    }
    let w = poly_from_roots(xs);
    let w_deriv = poly_derivative(&w);
    let mut acc = vec![F::zero(); m];
    for k in 0..m {
        if ys[k].is_zero() {
            continue;
        }
        let (q_k, _) = poly_div_linear(&w, xs[k]);
        let scale = ys[k] * w_deriv.evaluate(&xs[k]).inverse().expect("distinct xs");
        for (i, &c) in q_k.coeffs.iter().enumerate() {
            acc[i] += scale * c;
        }
    }
    DensePolynomial::from_coefficients_vec(acc)
}

/// Exact polynomial long division `a = q * b + r` with `deg(r) < deg(b)`.
pub fn poly_div_rem<F: FftField>(
    a: &DensePolynomial<F>,
    b: &DensePolynomial<F>,
) -> (DensePolynomial<F>, DensePolynomial<F>) {
    assert!(!b.is_zero(), "division by zero polynomial");
    if a.is_zero() || a.degree() < b.degree() {
        return (DensePolynomial::zero(), a.clone());
    }
    let a_deg = a.degree();
    let b_deg = b.degree();
    let k = a_deg - b_deg + 1;

    if b_deg < 256 || k < 256 {
        let b_lead_inv = b.coeffs[b_deg].inverse().expect("non-zero leading coeff");
        let mut rem = a.coeffs.clone();
        let mut q = vec![F::zero(); k];

        for i in (b_deg..rem.len()).rev() {
            let c = rem[i];
            if c.is_zero() {
                continue;
            }
            let factor = c * b_lead_inv;
            let shift = i - b_deg;
            q[shift] = factor;
            for (j, &bj) in b.coeffs.iter().enumerate().take(b_deg + 1) {
                rem[shift + j] -= factor * bj;
            }
        }

        return (
            DensePolynomial::from_coefficients_vec(q),
            DensePolynomial::from_coefficients_vec(rem),
        );
    }

    // Newton-Raphson power-series inversion: rev_k(b)^{-1} mod X^k.
    let mut b_rev = vec![F::zero(); k];
    for (i, slot) in b_rev.iter_mut().enumerate().take(k.min(b_deg + 1)) {
        *slot = b.coeffs[b_deg - i];
    }

    let two = F::from(2u64);
    let mut g = vec![b_rev[0].inverse().expect("non-zero leading coeff")];
    let mut m = 1usize;
    while m < k {
        let next_m = (2 * m).min(k);
        let b_trunc = DensePolynomial::from_coefficients_vec(b_rev[..next_m].to_vec());
        let g_poly = DensePolynomial::from_coefficients_vec(g);
        let bg = poly_mul_fast(&b_trunc, &g_poly);

        let mut two_minus_bg = vec![F::zero(); next_m];
        for (dst, &src) in two_minus_bg.iter_mut().zip(&bg.coeffs) {
            *dst = -src;
        }
        two_minus_bg[0] += two;

        let t_poly = DensePolynomial::from_coefficients_vec(two_minus_bg);
        let mut g_next = poly_mul_fast(&g_poly, &t_poly).coeffs;
        g_next.truncate(next_m);
        g = g_next;
        m = next_m;
    }

    let mut a_rev = Vec::with_capacity(k);
    for i in 0..k {
        a_rev.push(a.coeffs[a_deg - i]);
    }
    let a_rev_poly = DensePolynomial::from_coefficients_vec(a_rev);
    let inv_poly = DensePolynomial::from_coefficients_vec(g);
    let mut q_rev = poly_mul_fast(&a_rev_poly, &inv_poly).coeffs;
    q_rev.resize(k, F::zero());
    q_rev.reverse();

    let q = DensePolynomial::from_coefficients_vec(q_rev);
    let qb = poly_mul_fast(&q, b);
    let r = a - &qb;
    (q, r)
}

/// Multiplies `v[i]` by `c * g^i`.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn scale_by_powers<F: Field>(v: &mut [F], c: F, g: F) {
    const CHUNK: usize = 1 << 12;
    v.par_chunks_mut(CHUNK).enumerate().for_each(|(k, chunk)| {
        let mut w = c * g.pow([(k * CHUNK) as u64]);
        for x in chunk {
            *x *= w;
            w *= g;
        }
    });
}

/// Runs a large BN254 radix-2 NTT on the CUDA device. Returns `false`, leaving `v` untouched,
/// when the field, domain or device does not qualify.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn cuda_ntt<F: FftField>(
    domain: &GeneralEvaluationDomain<F>,
    v: &mut Vec<F>,
    inverse: bool,
) -> bool {
    use std::any::TypeId;
    let n = domain.size();
    if TypeId::of::<F>() != TypeId::of::<Fr>()
        || !matches!(domain, GeneralEvaluationDomain::Radix2(_))
        || n < CUDA_NTT_MIN
        || v.len() > n
    {
        return false;
    }
    let Some(ctx) = crate::gpu::GpuContext::global() else {
        return false;
    };
    let old_len = v.len();
    v.resize(n, F::zero());
    let offset = domain.coset_offset();
    if !inverse && !offset.is_one() {
        scale_by_powers(v, F::one(), offset);
    }
    let omega = if inverse {
        domain.group_gen_inv()
    } else {
        domain.group_gen()
    };
    // SAFETY: `F` is `Fr` (checked by `TypeId` above), so the slice and scalar casts are identities.
    let ok = unsafe {
        let raw = std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<Fr>(), n);
        let omega = *(&omega as *const F).cast::<Fr>();
        crate::gpu::cuda_fr_ntt(ctx, raw, omega).is_some()
    };
    if !ok {
        if !inverse && !offset.is_one() {
            scale_by_powers(v, F::one(), domain.coset_offset_inv());
        }
        v.truncate(old_len);
        return false;
    }
    if inverse {
        scale_by_powers(v, domain.size_inv(), domain.coset_offset_inv());
    }
    true
}

/// Domain for a product with `len` coefficients when it is large enough for the device NTT.
#[cfg_attr(
    not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))),
    allow(unused_variables)
)]
fn gpu_mul_domain<F: FftField>(len: usize) -> Option<GeneralEvaluationDomain<F>> {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if len >= CUDA_NTT_MIN && std::any::TypeId::of::<F>() == std::any::TypeId::of::<Fr>() {
        return GeneralEvaluationDomain::<F>::new(len);
    }
    None
}

/// Steps 4 and 5 on the CUDA device for `polys = [p1a, p1b, p0a, p0b, z0, r, z]`: the
/// quotient `(ax * bx - z0 * r) / z` with `ax = z0 * p1a + P_delta(X^U) * p0a` and
/// `bx = z0 * p1b + P_delta(X^U) * p0b`, from the cosets `offsets.0` and `offsets.1` of
/// `domain` (see `cuda_fr_quotient`). `None` when the field, domain or device does not
/// qualify.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn quotient_dev_resident<F: FftField>(
    domain: &GeneralEvaluationDomain<F>,
    dev_polys: [&crate::gpu::DeviceFrBuf; 3],
    host_polys: [&[F]; 4],
    (p_delta, u): (&DensePolynomial<F>, usize),
    offsets: (F, F),
) -> Option<(Vec<F>, bool, bool)> {
    use std::any::TypeId;
    if TypeId::of::<F>() != TypeId::of::<Fr>()
        || !matches!(domain, GeneralEvaluationDomain::Radix2(_))
        || domain.size() < CUDA_NTT_MIN
        || !domain.size().is_multiple_of(u)
    {
        return None;
    }
    let wu = domain.group_gen().pow([u as u64]);
    let pd: Vec<F> = (0..domain.size() / u)
        .into_par_iter()
        .map(|k| horner_eval_serial(&p_delta.coeffs, wu.pow([k as u64])))
        .collect();
    let ctx = crate::gpu::GpuContext::global()?;
    // SAFETY: `F` is `Fr` (checked by `TypeId` above).
    unsafe {
        let cast = |p: &[F]| std::slice::from_raw_parts(p.as_ptr().cast::<Fr>(), p.len());
        let fr = |x: &F| *(x as *const F).cast::<Fr>();
        let (ho, z_zero, nonzero) = crate::gpu::cuda_fr_quotient_dev(
            ctx,
            domain.size(),
            dev_polys,
            host_polys.map(cast),
            cast(&pd),
            fr(&domain.group_gen()),
            (fr(&offsets.0), fr(&offsets.1)),
        )?;
        let mut ho = std::mem::ManuallyDrop::new(ho);
        let ho = Vec::from_raw_parts(ho.as_mut_ptr().cast::<F>(), ho.len(), ho.capacity());
        Some((ho, z_zero, nonzero))
    }
}

#[cfg_attr(
    not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))),
    allow(unused_variables)
)]
fn quotient_dev<F: FftField>(
    domain: &GeneralEvaluationDomain<F>,
    polys: [&[F]; 7],
    (p_delta, u): (&DensePolynomial<F>, usize),
    offsets: (F, F),
) -> Option<(Vec<F>, bool, bool)> {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    {
        use std::any::TypeId;
        if TypeId::of::<F>() != TypeId::of::<Fr>()
            || !matches!(domain, GeneralEvaluationDomain::Radix2(_))
            || domain.size() < CUDA_NTT_MIN
            || !domain.size().is_multiple_of(u)
        {
            return None;
        }
        // P_delta(X^U) on the domain: `omega^(U i)` only takes `M / U` values.
        let wu = domain.group_gen().pow([u as u64]);
        let pd: Vec<F> = (0..domain.size() / u)
            .into_par_iter()
            .map(|k| horner_eval_serial(&p_delta.coeffs, wu.pow([k as u64])))
            .collect();
        let ctx = crate::gpu::GpuContext::global()?;
        // SAFETY: `F` is `Fr` (checked by `TypeId` above), so every cast is an identity.
        unsafe {
            let cast = |p: &[F]| std::slice::from_raw_parts(p.as_ptr().cast::<Fr>(), p.len());
            let fr = |x: &F| *(x as *const F).cast::<Fr>();
            let (ho, z_zero, nonzero) = crate::gpu::cuda_fr_quotient(
                ctx,
                domain.size(),
                polys.map(cast),
                cast(&pd),
                fr(&domain.group_gen()),
                (fr(&offsets.0), fr(&offsets.1)),
            )?;
            let mut ho = std::mem::ManuallyDrop::new(ho);
            let ho = Vec::from_raw_parts(ho.as_mut_ptr().cast::<F>(), ho.len(), ho.capacity());
            Some((ho, z_zero, nonzero))
        }
    }
    #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
    None
}

/// Smallest transform worth a device round-trip.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const CUDA_NTT_MIN: usize = 1 << 13;

/// `domain.fft_in_place(v)`, on the CUDA device when available.
fn coset_fft<F: FftField>(domain: &GeneralEvaluationDomain<F>, v: &mut Vec<F>) {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if cuda_ntt(domain, v, false) {
        return;
    }
    domain.fft_in_place(v);
}

/// `domain.ifft_in_place(v)`, on the CUDA device when available.
fn coset_ifft<F: FftField>(domain: &GeneralEvaluationDomain<F>, v: &mut Vec<F>) {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if cuda_ntt(domain, v, true) {
        return;
    }
    domain.ifft_in_place(v);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::compute_bn254_primitive_root;
    use ark_ff::One;
    use std::time::Instant;

    #[test]
    fn gate_product_matches_expanded_polynomial() {
        use ark_ff::UniformRand;
        let mut rng = ark_std::test_rng();
        let mut poly = |len| {
            DensePolynomial::from_coefficients_vec((0..len).map(|_| Fr::rand(&mut rng)).collect())
        };
        // Exact fit, padding to the next domain, and a non-dividing u.
        for (cols, gates, u) in [(128, 127, 64), (129, 127, 64), (17, 1365, 6)] {
            let z_col = poly(cols);
            let p_delta = poly(gates + 1);
            let expected = &z_col * &expand_in_x_pow_u(&p_delta, u);
            assert_eq!(multiply_by_gate_poly(z_col, &p_delta, u), expected);
        }
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_setup_matches_gate_reduction_and_column_evaluation() {
        use ark_ff::UniformRand;
        if crate::gpu::GpuContext::global().is_none() {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no device came up"
            );
            return;
        }
        let mut rng = ark_std::test_rng();
        // Cross the device threshold with incomplete coefficient and launch blocks.
        for (u, rows) in [(1, 16_385), (6, 2_731), (2_048, 9)] {
            let coeffs: Vec<_> = (0..33 * u + 1).map(|_| Fr::rand(&mut rng)).collect();
            let xs: Vec<_> = (0..rows).map(|_| Fr::rand(&mut rng)).collect();
            let got = setup_eval_device(&coeffs, &xs, u).expect("device setup");
            assert_eq!(got.len(), rows * u);
            if u == 1 {
                let poly = DensePolynomial::from_coefficients_vec(coeffs);
                assert_eq!(got, multipoint_eval(&poly, &xs));
            } else {
                for (row, x) in got.chunks_exact(u).zip(xs) {
                    assert_eq!(row, reduce_gate_row(&coeffs, x, u));
                }
            }
        }
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn cuda_ntt_matches_cpu() {
        use ark_ff::UniformRand;
        if crate::gpu::GpuContext::global().is_none() {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no device came up"
            );
            return;
        }
        let mut rng = ark_std::test_rng();
        for (log_n, len) in [(16usize, 1usize << 16), (17, (1 << 17) - 5), (18, 3)] {
            let base = GeneralEvaluationDomain::<Fr>::new(1 << log_n).unwrap();
            for offset in [Fr::one(), Fr::from(7u64)] {
                let d = base.get_coset(offset).unwrap();
                let v: Vec<Fr> = (0..len).map(|_| Fr::rand(&mut rng)).collect();
                let (mut a, mut b) = (v.clone(), v.clone());
                assert!(cuda_ntt(&d, &mut a, false), "device NTT unavailable");
                d.fft_in_place(&mut b);
                assert_eq!(a, b);
                let (mut a, mut b) = (v.clone(), v.clone());
                assert!(cuda_ntt(&d, &mut a, true));
                d.ifft_in_place(&mut b);
                assert_eq!(a, b);
            }
        }
    }

    fn current_rss_kib() -> Option<u64> {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()
    }

    fn assert_sparse_matches_dense(params: &Params, pts: RowPoints, rel: &Relation<Fr>, x: &[Fr]) {
        let dense = QapData::from_relation(params, pts.clone(), rel).unwrap();
        let sparse = SparseQap::new(params, pts).unwrap();

        assert_eq!(sparse.z0, dense.z0);
        assert_eq!(sparse.z, dense.z);

        let tau = Fr::from(999_999u64);
        let ev = sparse.eval_at_tau(params, rel, tau).unwrap();
        for i in 0..=params.n_vars {
            assert_eq!(ev.a_tau[i], dense.a_polys[i].evaluate(&tau), "A_{i}(tau)");
            assert_eq!(ev.b_tau[i], dense.b_polys[i].evaluate(&tau), "B_{i}(tau)");
        }
        assert_eq!(ev.z0_tau, dense.z0.evaluate(&tau));
        assert_eq!(ev.z_tau, dense.z.evaluate(&tau));
        assert_eq!(ev.l_rho_tau, dense.l_rho.evaluate(&tau));

        let q_dense = dense.honest_quot(params, rel, x).unwrap();
        let q_sparse = sparse.honest_quot(params, rel, x).unwrap();
        assert_eq!(q_dense.hk, q_sparse.hk);
        assert_eq!(q_dense.ho, q_sparse.ho);
        assert_eq!(q_dense.r, q_sparse.r);
    }

    fn build_satisfied_relation(params: &Params, bits: &[bool]) -> (Relation<Fr>, Vec<Fr>) {
        let x = Relation::<Fr>::witness_from_bits(bits);
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        let n = params.n_vars;
        for t in 0..params.gates_max {
            let max_prods = if t % 7 == 0 {
                params.products_max.min(8)
            } else if t % 3 == 0 {
                params.products_max.min(3)
            } else {
                params.products_max.min(1)
            };
            let mut sum_prods = Fr::zero();
            for f in 0..max_prods {
                let i1 = ((t * 17 + f * 5) % n) + 1;
                let i2 = ((t * 31 + f * 7 + 1) % n) + 1;
                let i3 = ((t * 13 + f * 3 + 2) % n) + 1;
                let c1 = Fr::from(((f % 5) + 1) as u64);
                let c2 = -Fr::from(((t % 3) + 1) as u64);
                let left = vec![(i1, c1), (0, Fr::from(2u64))];
                let right = vec![(i2, Fr::one()), (i3, c2)];
                let lv = dot_sparse(&left, &x);
                let rv = dot_sparse(&right, &x);
                sum_prods += lv * rv;
                rel.gates[t].add_product(left, right);
            }
            let lin_var = (t % n) + 1;
            let rem_const = sum_prods - x[lin_var];
            rel.gates[t].linear = vec![(lin_var, Fr::one()), (0, rem_const)];
        }
        assert!(rel.is_witness(&x), "constructed relation must be satisfied");
        (rel, x)
    }

    #[test]
    fn sparse_qap_matches_dense_qap_exactly() {
        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        rel.gates[1].linear = vec![
            (0, -Fr::one()),
            (1, Fr::one()),
            (2, Fr::one()),
            (4, -Fr::one()),
        ];
        let x = Relation::<Fr>::witness_from_bits(&[true, false, false, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let dense = QapData::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse = SparseQap::new(&params, pts).unwrap();

        let tau = Fr::from(999_999u64);
        let ev = sparse.eval_at_tau(&params, &rel, tau).unwrap();
        for i in 0..=params.n_vars {
            assert_eq!(ev.a_tau[i], dense.a_polys[i].evaluate(&tau), "A_{i}(tau)");
            assert_eq!(ev.b_tau[i], dense.b_polys[i].evaluate(&tau), "B_{i}(tau)");
        }
        assert_eq!(ev.z0_tau, dense.z0.evaluate(&tau));
        assert_eq!(ev.z_tau, dense.z.evaluate(&tau));
        assert_eq!(ev.l_rho_tau, dense.l_rho.evaluate(&tau));

        let q_dense = dense.honest_quot(&params, &rel, &x).unwrap();
        let q_sparse = sparse.honest_quot(&params, &rel, &x).unwrap();
        assert_eq!(q_dense.hk, q_sparse.hk);
        assert_eq!(q_dense.ho, q_sparse.ho);
        assert_eq!(q_dense.r, q_sparse.r);
    }

    #[test]
    fn sparse_qap_non_pow2_u6_matches_dense_qap() {
        let params = Params::for_bn254_circuit(8, 4, 6, 8, 2, 2, 2, 2, 2, 5).unwrap();
        let bits = [true, false, true, true, false, false, true, false];
        let (rel, x) = build_satisfied_relation(&params, &bits);
        let pts = RowPoints::construct_bn254(&params).unwrap();
        assert_sparse_matches_dense(&params, pts, &rel, &x);
    }

    #[test]
    fn sparse_qap_non_canonical_row_points_matches_dense_qap() {
        // Test both U = 4 (pow2) and U = 6 (non-pow2) with shuffled/offset col_pt, non-canonical rho, and inverted mu.
        for u in [4usize, 6usize] {
            let params = Params::for_bn254_circuit(8, 4, u, 8, 2, 2, 2, 2, 2, 5).unwrap();
            let bits = [false, true, true, false, true, false, false, true];
            let (rel, x) = build_satisfied_relation(&params, &bits);
            let mut pts = RowPoints::construct_bn254(&params).unwrap();
            pts.col_pt.reverse();
            for c in &mut pts.col_pt {
                *c += Fr::from(1_000u64);
            }
            pts.rho = Fr::from(5_000u64);
            pts.mu = pts.mu.inverse().unwrap();
            pts.check_admissible(&params).unwrap();
            assert_sparse_matches_dense(&params, pts, &rel, &x);
        }
    }

    #[test]
    fn sparse_qap_medium_tree_matches_dense_qap() {
        // N = 200, G = 150, U = 4 => D = 802, exercising S_0 and G subproduct trees above TREE_BASE = 64.
        let params = Params::for_bn254_circuit(200, 150, 4, 8, 2, 2, 2, 2, 2, 5).unwrap();
        let bits: Vec<bool> = (0..params.n_vars).map(|i| i % 3 == 0).collect();
        let (rel, x) = build_satisfied_relation(&params, &bits);
        let pts = RowPoints::construct_bn254(&params).unwrap();
        assert_sparse_matches_dense(&params, pts, &rel, &x);
    }

    #[test]
    fn gate_transform_u288_mixed_bluestein_matches_direct_dft() {
        // U = 288 = 2^5 * 3^2 divides BN254 (q - 1), exercising MixedBluestein (u > 256).
        let u = 288usize;
        let mu = compute_bn254_primitive_root(5, u).unwrap();
        let plan = GateTransformPlan::new(u, mu).unwrap();
        let input: Vec<Fr> = (0..u).map(|i| Fr::from((i * 17 + 3) as u64)).collect();

        let mut fwd = input.clone();
        plan.forward_in_place(&mut fwd);
        for (j, &got) in fwd.iter().enumerate().take(u) {
            let x = mu.pow([j as u64]);
            assert_eq!(
                got,
                horner_eval_serial(&input, x),
                "Bluestein forward mismatch at j={j}"
            );
        }

        let mut inv = fwd;
        plan.inverse_in_place(&mut inv);
        assert_eq!(inv, input, "Bluestein inverse round-trip failed");
    }

    #[test]
    fn interpolate_pair_takes_the_weighted_values() {
        use ark_ff::UniformRand;
        let mut rng = ark_std::test_rng();
        // Leaf only, schoolbook nodes, transform nodes, and sizes with uneven halves; weights
        // with zeros and with whole zero subtrees.
        for n in [1usize, 2, 64, 65, 130, 131, 256, 512, 513, 600, 3000] {
            let xs: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
            let wa: Vec<Fr> = (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        Fr::zero()
                    } else {
                        Fr::rand(&mut rng)
                    }
                })
                .collect();
            let wb: Vec<Fr> = (0..n)
                .map(|i| {
                    if i < n / 2 {
                        Fr::zero()
                    } else {
                        Fr::rand(&mut rng)
                    }
                })
                .collect();
            let (a, b) = interpolate_pair(&xs, &wa, &wb);
            assert!(a.coeffs.len() <= n && b.coeffs.len() <= n);
            for (k, &x) in xs.iter().enumerate() {
                // At its own point only term `k` survives: `w[k] * prod_{j != k} (x - xs[j])`.
                let others: Fr = xs
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != k)
                    .map(|(_, &xj)| x - xj)
                    .product();
                assert_eq!(a.evaluate(&x), wa[k] * others, "a, n = {n}, k = {k}");
                assert_eq!(b.evaluate(&x), wb[k] * others, "b, n = {n}, k = {k}");
            }
        }
        assert_eq!(
            interpolate_pair::<Fr>(&[], &[], &[]),
            (DensePolynomial::zero(), DensePolynomial::zero())
        );
    }

    #[test]
    fn poly_div_rem_newton_matches_schoolbook() {
        let a = DensePolynomial::from_coefficients_vec(
            (0..900).map(|i| Fr::from((i * 13 + 7) as u64)).collect(),
        );
        let b = DensePolynomial::from_coefficients_vec(
            (0..320).map(|i| Fr::from((i * 5 + 1) as u64)).collect(),
        );
        let (q, r) = poly_div_rem(&a, &b);
        assert!(r.is_zero() || r.degree() < b.degree());
        assert_eq!(&(&q * &b) + &r, a);
    }

    #[test]
    fn coset_validation_matches_enumerated_points() {
        let mut params = Params::toy_bn254();
        params.n_vars = 1;
        params.gates_max = 2;
        let values = [
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            Fr::from(2),
            -Fr::from(2),
            Fr::from(3),
        ];
        for u in [1, 2, 4] {
            params.u = u;
            let mu = compute_bn254_primitive_root(5, u).unwrap();
            let mut points = RowPoints {
                col_pt: vec![Fr::one(), Fr::from(4)],
                rho: Fr::zero(),
                delta: vec![Fr::zero(); 2],
                mu,
                u,
            };
            for &col in &values {
                points.col_pt[0] = col;
                for &rho in &values {
                    points.rho = rho;
                    for &first in &values {
                        points.delta[0] = first;
                        for &last in &values {
                            points.delta[1] = last;
                            let all = points.all_points();
                            let distinct = all.iter().collect::<HashSet<_>>().len() == all.len();
                            assert_eq!(points.check_admissible(&params).is_ok(), distinct);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn empty_gates_still_contribute_to_sparse_tau() {
        let params = Params::toy_bn254();
        let rel = Relation::new(params.n_vars, params.gates_max);
        let x = Relation::witness_from_bits(&[false, true, true, false]);
        let pts = RowPoints::construct_bn254(&params).unwrap();
        assert_sparse_matches_dense(&params, pts.clone(), &rel, &x);

        let qap = SparseQap::new(&params, pts).unwrap();
        for &tau in &qap.all_pts {
            assert!(matches!(
                qap.eval_at_tau(&params, &rel, tau),
                Err(PraxisError::EncryptionError(_))
            ));
        }
    }

    #[test]
    fn sparse_tau_rejects_gate_products_that_do_not_fit_the_domain() {
        let mut params = Params::toy_bn254();
        let points = RowPoints::construct_bn254(&params).unwrap();
        let qap = SparseQap::new(&params, points).unwrap();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        params.products_max = params.u;
        for _ in 0..params.u {
            rel.gates[0].add_product(Vec::new(), Vec::new());
        }
        assert!(matches!(
            qap.eval_at_tau(&params, &rel, Fr::zero()),
            Err(PraxisError::InvalidParams(_))
        ));
    }

    #[test]
    fn row_points_and_honest_quot_negative_checks() {
        let params = Params::toy_bn254();
        let mut pts = RowPoints::construct_bn254(&params).unwrap();

        // Wrong u must be rejected by check_admissible.
        let mut bad_u_pts = pts.clone();
        bad_u_pts.u = 6;
        assert!(matches!(
            bad_u_pts.check_admissible(&params),
            Err(PraxisError::InvalidDomain(_))
        ));

        // Duplicate domain point must be rejected by check_admissible.
        pts.col_pt[1] = pts.col_pt[0];
        assert!(matches!(
            pts.check_admissible(&params),
            Err(PraxisError::InvalidDomain(_))
        ));

        let valid_pts = RowPoints::construct_bn254(&params).unwrap();
        let (rel, mut bad_x) = build_satisfied_relation(&params, &[true, false, true, false]);
        let mut sparse = SparseQap::new(&params, valid_pts).unwrap();

        // eval_at_tau on a domain point must fail cleanly.
        let hit = sparse.all_pts[0];
        assert!(matches!(
            sparse.eval_at_tau(&params, &rel, hit),
            Err(PraxisError::EncryptionError(_))
        ));

        // Wrong witness must fail with InvalidWitness.
        bad_x[1] += Fr::one();
        assert!(matches!(
            sparse.honest_quot(&params, &rel, &bad_x),
            Err(PraxisError::InvalidWitness(_))
        ));

        // Corrupted bary_weights[rho_idx] must fail hk divisibility check.
        let (_, good_x) = build_satisfied_relation(&params, &[true, false, true, false]);
        let rho_idx = params.n_vars + 1;
        sparse.bary_weights[rho_idx] += Fr::one();
        assert!(matches!(
            sparse.honest_quot(&params, &rel, &good_x),
            Err(PraxisError::DecryptionError(_))
        ));
    }

    fn verify_large_qap_identities(params: &Params, label: &str) {
        let bits: Vec<bool> = (0..params.n_vars).map(|i| i % 3 == 0).collect();
        let (rel, x) = build_satisfied_relation(params, &bits);

        let t_pts = Instant::now();
        let pts = RowPoints::construct_bn254(params).unwrap();
        let d_pts = t_pts.elapsed();

        let t_new = Instant::now();
        let sparse = SparseQap::new(params, pts).unwrap();
        let d_new = t_new.elapsed();

        let t_quot = Instant::now();
        let q = sparse.honest_quot(params, &rel, &x).unwrap();
        let d_quot = t_quot.elapsed();

        // AllowedRem check
        let n_gate_pts = params.gates_max * params.u;
        assert!(q.r.coeffs.len() <= n_gate_pts);
        for (k, &c) in q.r.coeffs.iter().enumerate() {
            if k % params.u == 0 {
                assert!(c.is_zero(), "AllowedRem violated at k={k}");
            }
        }

        // Check algebraic identities at 3 out-of-domain tau points.
        let taus = [
            Fr::from(0x1234_5678_9abc_def0_u64),
            Fr::from(0x0fed_cba9_8765_4321_u64),
            -Fr::from(777_777_777u64),
        ];
        for tau in taus {
            let ev = sparse.eval_at_tau(params, &rel, tau).unwrap();
            let ax_tau: Fr = x.iter().zip(&ev.a_tau).map(|(&xi, &ai)| xi * ai).sum();
            let bx_tau: Fr = x.iter().zip(&ev.b_tau).map(|(&xi, &bi)| xi * bi).sum();
            let r_tau = horner_eval_serial(&q.r.coeffs, tau);
            let ho_tau = horner_eval_serial(&q.ho.coeffs, tau);
            let hk_tau = horner_eval_serial(&q.hk.coeffs, tau);

            assert_eq!(
                ax_tau * bx_tau,
                ho_tau * ev.z_tau + ev.z0_tau * r_tau,
                "{label}: Ax*Bx != ho*Z + Z0*R at tau"
            );
            assert_eq!(
                ax_tau * bx_tau - ev.l_rho_tau,
                hk_tau * ev.z_tau * ev.tau_minus_rho + ev.z0_tau * r_tau,
                "{label}: Ax*Bx - L_rho != hk*Z*(X-rho) + Z0*R at tau"
            );
        }

        if let Some(rss_kib) = current_rss_kib() {
            let rss_mib = rss_kib as f64 / 1024.0;
            println!(
                "{label} (D={}): pts={d_pts:?}, new={d_new:?}, honest_quot={d_quot:?}, RSS={rss_mib:.1} MiB",
                params.d_deg
            );
            assert!(
                rss_kib < 3 * 1024 * 1024,
                "{label}: RSS too high ({rss_mib:.1} MiB >= 3072 MiB)"
            );
        }
    }

    #[test]
    fn large_d_sparse_qap_and_honest_quot() {
        // D = 100_000 + 2 + 128 * 512 = 165_538 (>= 163_842)
        let params = Params::for_bn254_circuit(100_000, 128, 512, 8, 2, 2, 2, 2, 2, 5).unwrap();
        assert!(params.d_deg >= 163_842);
        verify_large_qap_identities(&params, "large_d");
    }

    #[test]
    fn main_bn254_sparse_qap_honest_quot_low_memory() {
        if std::env::var_os("PRAXIS_QAP_MAIN_IN_PROCESS").is_none() {
            let exe = std::env::current_exe().expect("current test binary");
            let status = std::process::Command::new(exe)
                .env("PRAXIS_QAP_MAIN_IN_PROCESS", "1")
                .args([
                    "--exact",
                    "qap::tests::main_bn254_sparse_qap_honest_quot_low_memory",
                    "--nocapture",
                ])
                .status()
                .expect("spawn isolated main_bn254 test process");
            assert!(status.success(), "isolated main_bn254 test failed");
            return;
        }
        let params = Params::main_bn254();
        assert_eq!(params.d_deg, 3_861_007);
        verify_large_qap_identities(&params, "main_bn254");
    }

    #[test]
    fn construct_bn254_rejects_unbounded_d_deg_vars_and_gates_before_allocation() {
        let base = Params::toy_bn254();

        let mut bad_d = base.clone();
        bad_d.d_deg = usize::MAX;
        assert!(matches!(
            RowPoints::construct_bn254(&bad_d),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut bad_vars = base.clone();
        bad_vars.n_vars = usize::MAX;
        assert!(matches!(
            RowPoints::construct_bn254(&bad_vars),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut bad_gates = base;
        bad_gates.gates_max = usize::MAX;
        assert!(matches!(
            RowPoints::construct_bn254(&bad_gates),
            Err(PraxisError::InvalidParams(_))
        ));
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_quotient_matches_cpu() {
        use ark_ff::UniformRand;
        use rand::{SeedableRng, rngs::StdRng};
        if crate::gpu::GpuContext::global().is_none() {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no device came up"
            );
            return;
        }
        let mut rng = StdRng::seed_from_u64(11);
        let (n, u) = (CUDA_NTT_MIN, 64usize);
        let domain = GeneralEvaluationDomain::<Fr>::new(n).unwrap();
        let mut poly = |len: usize| {
            DensePolynomial::from_coefficients_vec((0..len).map(|_| Fr::rand(&mut rng)).collect())
        };
        let p_delta = poly(5);
        // P_delta(X^U)
        let g = {
            let mut c = vec![Fr::zero(); 4 * u + 1];
            for (k, &v) in p_delta.coeffs.iter().enumerate() {
                c[k * u] = v;
            }
            DensePolynomial::from_coefficients_vec(c)
        };
        let (p1a, p1b) = (poly(n / 2 - 7), poly(n / 2));
        let (p0a, p0b) = (poly(n - 4 * u), poly(100));
        let (z0, r, z) = (poly(n / 2), poly(n - 3), poly(n));
        let (o1, o2) = (Fr::from(5u64), Fr::from(6u64));
        let run = |z0: &DensePolynomial<Fr>, r: &DensePolynomial<Fr>, z: &DensePolynomial<Fr>| {
            quotient_dev(
                &domain,
                [
                    &p1a.coeffs,
                    &p1b.coeffs,
                    &p0a.coeffs,
                    &p0b.coeffs,
                    &z0.coeffs,
                    &r.coeffs,
                    &z.coeffs,
                ],
                (&p_delta, u),
                (o1, o2),
            )
            .expect("device quotient")
        };
        let products = |z0: &DensePolynomial<Fr>| {
            let ax = &(z0 * &p1a) + &(&g * &p0a);
            let bx = &(z0 * &p1b) + &(&g * &p0b);
            &ax * &bx
        };

        // Not divisible: `ho` is still the interpolant of the pointwise quotient on the
        // first coset, and the second coset reports the difference.
        let (ho, z_zero, nonzero) = run(&z0, &r, &z);
        let coset = domain.get_coset(o1).unwrap();
        let num = &products(&z0) - &(&z0 * &r);
        // Reduced mod `X^n - o1^n`, which leaves the values on the coset unchanged.
        let fold = |p: &DensePolynomial<Fr>| {
            let wrap = o1.pow([n as u64]);
            let mut c = vec![Fr::zero(); n];
            for (i, &v) in p.coeffs.iter().enumerate() {
                c[i % n] += if i < n { v } else { v * wrap };
            }
            c
        };
        let mut expect = coset.fft(&fold(&num));
        let z_eval = coset.fft(&z.coeffs);
        expect
            .iter_mut()
            .zip(&z_eval)
            .for_each(|(e, zv)| *e *= zv.inverse().unwrap());
        coset.ifft_in_place(&mut expect);
        assert_eq!(ho, expect);
        assert!(!z_zero && nonzero);

        // Divisible, with a constant `z0`: the quotient itself, and nothing left over.
        let c = DensePolynomial::from_coefficients_vec(vec![Fr::from(3u64)]);
        let (quot, rem) = poly_div_rem(&products(&c), &z);
        let r = DensePolynomial::from_coefficients_vec(
            rem.coeffs
                .iter()
                .map(|&v| v * c.coeffs[0].inverse().unwrap())
                .collect(),
        );
        let (ho, z_zero, nonzero) = run(&c, &r, &z);
        let mut expect = quot.coeffs;
        expect.resize(n, Fr::zero());
        assert_eq!(ho, expect);
        assert!(!z_zero && !nonzero);

        // A root of `z` on the first coset is reported.
        let z = DensePolynomial::from_coefficients_vec(vec![-o1, Fr::one()]);
        assert!(run(&z0, &r, &z).1);
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_gate_interpolation_matches_cpu() {
        use ark_ff::UniformRand;
        use rand::{SeedableRng, rngs::StdRng};
        if crate::gpu::GpuContext::global().is_none() {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no device came up"
            );
            return;
        }
        let mut rng = StdRng::seed_from_u64(7);
        for (g, u) in [(256usize, 64usize), (301, 64), (1021, 128)] {
            let xs: Vec<Fr> = (0..g).map(|_| Fr::rand(&mut rng)).collect();
            let weights: Vec<Fr> = (0..g).map(|_| Fr::rand(&mut rng)).collect();
            let delta_inv: Vec<Fr> = (0..g).map(|_| Fr::rand(&mut rng)).collect();
            let mut vals: Vec<Fr> = (0..g * u).map(|_| Fr::rand(&mut rng)).collect();
            // A zero slice and a zero point row must survive the device path too.
            for t in 0..g {
                vals[t * u + 3] = Fr::zero();
            }
            vals[5 * u..6 * u].fill(Fr::zero());
            let mu = Radix2EvaluationDomain::<Fr>::new(u).unwrap().group_gen;
            let plan = GateTransformPlan::new(u, mu).unwrap();
            let tree = SubproductTree::new(&xs, true);
            let dev = gate_interp_dev(&xs, &weights, u).expect("device plan");
            let run = |dev| {
                interpolate_on_gate_cosets(
                    vals.clone(),
                    g,
                    u,
                    &plan,
                    &delta_inv,
                    &tree,
                    &weights,
                    dev,
                )
            };
            assert_eq!(run(Some(&dev)), run(None), "g={g} u={u}");
        }
    }
}
