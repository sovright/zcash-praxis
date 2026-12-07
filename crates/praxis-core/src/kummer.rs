use ark_bn254::Fr;
use ark_ff::{FftField, Field, PrimeField};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};

use crate::forms::{FormOracle, Seed};
use crate::params::Params;

/// Element of the Kummer extension `F_q[X] / (X^n - c0)`, mirroring `Praxis.KPoly`.
pub type KPoly<F = Fr> = Vec<F>;

/// Raw polynomial product of two length-`n` `KPoly`s, padded to `2*n` coefficients.
/// Mirrors `Praxis.rawMul` (`Praxis/Kummer.lean`).
pub fn raw_mul<F: Field>(a: &[F], b: &[F]) -> Vec<F> {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    let mut out = vec![F::zero(); 2 * n];
    for i in 0..n {
        let ai = a[i];
        if ai.is_zero() {
            continue;
        }
        for j in 0..n {
            out[i + j] += ai * b[j];
        }
    }
    out
}

/// Ordinary convolution padded to the same length as `raw_mul`. The transform
/// covers the full product before Kummer reduction or quotient extraction.
pub(crate) fn raw_mul_fast<F: FftField>(a: &[F], b: &[F]) -> Vec<F> {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    if n < 128 {
        return raw_mul(a, b);
    }
    // The schoolbook loop skips zero coefficients in its left operand.
    // Sparse witnesses (in particular constant forms) can beat a transform.
    const MIN_FFT_TERMS: usize = 8;
    let sparse = |poly: &[F]| {
        poly.iter()
            .filter(|c| !c.is_zero())
            .take(MIN_FFT_TERMS)
            .count()
            < MIN_FFT_TERMS
    };
    if sparse(a) {
        return raw_mul(a, b);
    }
    if sparse(b) {
        return raw_mul(b, a);
    }
    let Some(domain) = Radix2EvaluationDomain::<F>::new(2 * n - 1) else {
        return raw_mul(a, b);
    };
    let mut product = domain.fft(a);
    let rhs = domain.fft(b);
    for (value, factor) in product.iter_mut().zip(rhs) {
        *value *= factor;
    }
    domain.ifft_in_place(&mut product);
    product.resize(2 * n, F::zero());
    product
}

/// Reduce modulo `X^n - c0`, mirroring `Praxis.reduceP` (`Praxis/Kummer.lean`).
pub fn reduce_p<F: Field>(n: usize, c0: F, p: &[F]) -> KPoly<F> {
    let mut out = vec![F::zero(); n];
    for (e, slot) in out.iter_mut().enumerate().take(n) {
        let lo = p.get(e).copied().unwrap_or_else(F::zero);
        let hi = p.get(e + n).copied().unwrap_or_else(F::zero);
        *slot = lo + c0 * hi;
    }
    out
}

/// Kummer quotient `e -> p[e + n]`, mirroring `Praxis.quotP` (`Praxis/Kummer.lean`).
pub fn quot_p<F: Field>(n: usize, p: &[F]) -> Vec<F> {
    let mut out = vec![F::zero(); n.saturating_sub(1)];
    for (e, slot) in out.iter_mut().enumerate() {
        *slot = p.get(e + n).copied().unwrap_or_else(F::zero);
    }
    out
}

/// Galois / Frobenius automorphism `sigma_s(a)[e] = beta^(s * e) * a[e]`,
/// mirroring `Praxis.frob` / `Praxis.sigma` (`Praxis/Kummer.lean`).
pub fn sigma<F: Field>(beta: F, s: usize, a: &[F]) -> KPoly<F> {
    let step = beta.pow([s as u64]);
    let mut cur = F::one();
    let mut out = Vec::with_capacity(a.len());
    for &ae in a {
        out.push(cur * ae);
        cur *= step;
    }
    out
}

/// Galois automorphism on a vector of vectors (like `v : Fin n -> Vec Fq N`).
pub fn sigma_vecs<F: Field>(beta: F, s: usize, a: &[Vec<F>]) -> Vec<Vec<F>> {
    let step = beta.pow([s as u64]);
    let mut cur = F::one();
    let mut out = Vec::with_capacity(a.len());
    for row in a {
        out.push(row.iter().map(|&x| cur * x).collect());
        cur *= step;
    }
    out
}

/// Multiplication in the Kummer field `F_q[X] / (X^n - c0)`, mirroring `Praxis.kmul`.
pub fn kmul<F: PrimeField>(params: &Params, a: &[F], b: &[F]) -> KPoly<F> {
    reduce_p(params.n, params.c0_field::<F>(), &raw_mul_fast(a, b))
}

/// `zOf v x : Fin n -> F_q` given by `e -> dot(v[e], x)`, mirroring `Praxis.zOf`.
pub fn z_of<F: Field>(v: &[Vec<F>], x: &[F]) -> KPoly<F> {
    v.iter()
        .map(|ve| ve.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum())
        .collect()
}

/// `lam v s = ∑_{e=0}^{n-1} s^e * v[e]`, mirroring `Praxis.lam` (`Praxis/Kummer.lean`).
pub fn lam<F: Field>(v: &[Vec<F>], s: F) -> Vec<F> {
    let n_cols = v[0].len();
    let mut out = vec![F::zero(); n_cols];
    let mut sp = F::one();
    for ve in v {
        for (dst, &val) in out.iter_mut().zip(ve.iter()) {
            *dst += sp * val;
        }
        sp *= s;
    }
    out
}

/// Precomputed `U` and `V` weight polynomials for an honest witness `x`:
/// - `u_poly = kmul(z, sigma_{m-1}(z))` (`Uw v x k = u_poly[k]`)
/// - `v_poly = kmul(z, sigma_m(z))` (`Vw v x j = v_poly[2*j]`)
///
/// Mirrors `Praxis.Uw` and `Praxis.Vw` (`Praxis/Kummer.lean`).
#[derive(Clone, Debug)]
pub struct HonestWeights<F: PrimeField + FftField = Fr> {
    pub z: KPoly<F>,
    pub u_poly: KPoly<F>,
    pub v_poly: KPoly<F>,
}

impl<F: PrimeField + FftField> HonestWeights<F> {
    pub fn compute_from_z(params: &Params, beta: F, z: KPoly<F>) -> Self {
        let zm1 = sigma(beta, params.m - 1, &z);
        let zm = sigma(beta, params.m, &z);
        let u_poly = kmul(params, &z, &zm1);
        let v_poly = kmul(params, &z, &zm);
        Self { z, u_poly, v_poly }
    }

    pub fn compute_streaming<H: FormOracle<F> + ?Sized>(
        params: &Params,
        beta: F,
        form_oracle: &H,
        seed: &Seed,
        x: &[F],
    ) -> Self {
        let z = form_oracle.eval_z(params, seed, x);
        Self::compute_from_z(params, beta, z)
    }

    pub fn compute(params: &Params, beta: F, v: &[Vec<F>], x: &[F]) -> Self {
        let z = z_of(v, x);
        Self::compute_from_z(params, beta, z)
    }

    pub fn uw(&self, k: usize) -> F {
        self.u_poly.get(k).copied().unwrap_or_else(F::zero)
    }

    pub fn vw(&self, j: usize) -> F {
        self.v_poly.get(2 * j).copied().unwrap_or_else(F::zero)
    }

    /// `wKey v x = Uw v x 0`.
    pub fn w_key(&self) -> F {
        self.uw(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{AdditiveGroup, UniformRand};
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn raw_fast_product_preserves_padding_and_coefficients() {
        let mut rng = StdRng::seed_from_u64(0xFA57);
        for n in [0, 8, 128, 192] {
            let a: Vec<_> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
            let mut b: Vec<_> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
            assert_eq!(raw_mul_fast(&a, &b), raw_mul(&a, &b));
            b.fill(Fr::ZERO);
            assert_eq!(raw_mul_fast(&a, &b), vec![Fr::ZERO; 2 * n]);
            if n > 0 {
                b[n - 1] = Fr::ONE;
                assert_eq!(raw_mul_fast(&a, &b), raw_mul(&a, &b));
            }
        }
        // BN254's base field has two-adicity one and must use the fallback.
        let a: Vec<_> = (0..192).map(|_| ark_bn254::Fq::rand(&mut rng)).collect();
        assert_eq!(raw_mul_fast(&a, &a), raw_mul(&a, &a));
    }
}
