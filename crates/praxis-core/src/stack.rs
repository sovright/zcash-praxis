use ark_ff::{FftField, PrimeField};

use crate::grid::TieIdx;
use crate::kummer::{HonestWeights, quot_p, raw_mul_fast, reduce_p, sigma};
use crate::params::Params;

/// Scalar tie polynomials for an honest rank-1 stack `honestStack v x`.
///
/// Since `honestStack(v, x)[c] = weight(c) * (x x^T)`, every vector in
/// `tiePoly v (honestStack v x) s` and `tieQuot v (honestStack v x) s` is a
/// scalar multiple of `x`. This returns `(tie_poly_scalars, tie_quot_scalars)`
/// matching `Praxis/Stack.lean` (`tiePoly`, `Ties`, `tieQuot`).
pub fn honest_tie_scalars<F: PrimeField + FftField>(
    params: &Params,
    beta: F,
    weights: &HonestWeights<F>,
) -> ([Vec<F>; 3], [Vec<F>; 3]) {
    let n = params.n;
    let m = params.m;

    // polyU scalar coefficients: Uw[k] for k in 0..n
    let poly_u: Vec<F> = (0..n).map(|k| weights.uw(k)).collect();
    // polyV scalar coefficients: Vw[k/2] for even k, 0 for odd k
    let poly_v: Vec<F> = (0..n)
        .map(|k| {
            if k % 2 == 0 {
                weights.vw(k / 2)
            } else {
                F::zero()
            }
        })
        .collect();

    let sig_u_mp1 = sigma(beta, m + 1, &poly_u);
    let sig_z_mm1 = sigma(beta, m - 1, &weights.z);
    let sig_z_m = sigma(beta, m, &weights.z);
    let sig_z_mp1 = sigma(beta, m + 1, &weights.z);

    let sub_vecs =
        |a: Vec<F>, b: Vec<F>| -> Vec<F> { a.into_iter().zip(b).map(|(x, y)| x - y).collect() };

    // t1: polyU * sigma_m(z) - polyV * sigma_{m-1}(z)
    let t1 = sub_vecs(
        raw_mul_fast(&poly_u, &sig_z_m),
        raw_mul_fast(&poly_v, &sig_z_mm1),
    );
    // t2: polyU * sigma_{m+1}(z) - sigma_{m+1}(polyU) * sigma_{m-1}(z)
    let t2 = sub_vecs(
        raw_mul_fast(&poly_u, &sig_z_mp1),
        raw_mul_fast(&sig_u_mp1, &sig_z_mm1),
    );
    // t3: polyV * sigma_{m+1}(z) - sigma_{m+1}(polyU) * sigma_m(z)
    let t3 = sub_vecs(
        raw_mul_fast(&poly_v, &sig_z_mp1),
        raw_mul_fast(&sig_u_mp1, &sig_z_m),
    );

    // Sanity check: Ties condition (`reduceP n c0 (tiePoly s) == 0`) must hold identically.
    let c0 = params.c0_field::<F>();
    debug_assert!(reduce_p(n, c0, &t1).iter().all(|c| c.is_zero()));
    debug_assert!(reduce_p(n, c0, &t2).iter().all(|c| c.is_zero()));
    debug_assert!(reduce_p(n, c0, &t3).iter().all(|c| c.is_zero()));

    let q1 = quot_p(n, &t1);
    let q2 = quot_p(n, &t2);
    let q3 = quot_p(n, &t3);

    ([t1, t2, t3], [q1, q2, q3])
}

/// Index helper for `[T; 3]` keyed by `TieIdx`.
pub const fn tie_index(s: TieIdx) -> usize {
    match s {
        TieIdx::T1 => 0,
        TieIdx::T2 => 1,
        TieIdx::T3 => 2,
    }
}
