use ark_bn254::Fr;
use ark_ff::{AdditiveGroup, BigInt, BigInteger, Field, PrimeField, Zero};
use rayon::prelude::*;

use crate::kummer::KPoly;
use crate::params::Params;

/// 256-bit seed (`Seed P` in `Praxis/Forms.lean`).
pub type Seed = [u8; 32];

/// Ring element in `R_q = F_q[Y] / (Y^d + 1)`, represented by its `d` coefficients.
pub type Rq<F = Fr> = Vec<F>;

/// Negacyclic multiplication in `F_q[Y] / (Y^d + 1)`, mirroring `Praxis.rqMul` (`Praxis/Forms.lean`).
pub fn rq_mul<F: Field>(a: &[F], b: &[F], d: usize) -> Rq<F> {
    debug_assert_eq!(a.len(), d);
    debug_assert_eq!(b.len(), d);
    let mut out = vec![F::zero(); d];
    for (j, &aj) in a.iter().enumerate().take(d) {
        if aj.is_zero() {
            continue;
        }
        for (k, &bk) in b.iter().enumerate().take(d) {
            let prod = aj * bk;
            let s = j + k;
            if s < d {
                out[s] += prod;
            } else {
                out[s - d] -= prod;
            }
        }
    }
    out
}

/// Matrix of ring elements `(rows x (1 + cols))`, mirroring `Praxis.FormMatrix`.
/// - `const_col[row]` corresponds to `A(row, none)`
/// - `mat[row][col]` corresponds to `A(row, some col)`
#[derive(Clone, Debug)]
pub struct FormMatrix<F: Field = Fr> {
    pub const_col: Vec<Rq<F>>,
    pub mat: Vec<Vec<Rq<F>>>,
}

/// Random oracle `H_seed : Seed -> FormMatrix`, mirroring `Praxis.FormOracle`.
pub trait FormOracle<F: PrimeField = Fr> {
    fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix<F>;

    /// This oracle as one that threads can share, if it is one. A caller may then evaluate
    /// forms on a second thread; with the default `None` every evaluation stays on the
    /// calling thread.
    fn as_sync(&self) -> Option<&(dyn FormOracle<F> + Sync)> {
        None
    }

    /// Evaluate `z_of(expand_form_vecs(params, &self.sample_forms(params, seed)), x)`
    /// without necessarily materializing `FormMatrix` or `v`.
    fn eval_z(&self, params: &Params, seed: &Seed, x: &[F]) -> KPoly<F> {
        if params.n == 0 {
            return Vec::new();
        }
        let form_mat = self.sample_forms(params, seed);
        let v = expand_form_vecs(params, &form_mat);
        crate::kummer::z_of(&v, x)
    }

    /// Evaluate `lam(expand_form_vecs(params, &self.sample_forms(params, seed)), s)`
    /// for every `s` in `s_points` without necessarily materializing `FormMatrix` or `v`.
    fn eval_lam_batch(&self, params: &Params, seed: &Seed, s_points: &[F]) -> Vec<Vec<F>> {
        if s_points.is_empty() {
            return Vec::new();
        }
        if params.n == 0 {
            return vec![vec![F::zero(); params.n_vars + 1]; s_points.len()];
        }
        let form_mat = self.sample_forms(params, seed);
        let v = expand_form_vecs(params, &form_mat);
        s_points
            .iter()
            .map(|&s| crate::kummer::lam(&v, s))
            .collect()
    }

    /// Evaluate `lam` at a single point `s`.
    fn eval_lam(&self, params: &Params, seed: &Seed, s: F) -> Vec<F> {
        self.eval_lam_batch(params, seed, &[s])
            .into_iter()
            .next()
            .unwrap_or_default()
    }
}

/// Concrete domain-separated BLAKE3 XOF instantiation of `H_seed`.
#[derive(Clone, Debug, Default)]
pub struct Blake3FormOracle;

impl Blake3FormOracle {
    /// Inherent default to BN254 `Fr` so `Blake3FormOracle.sample_forms(&p, &seed)` resolves without
    /// turbofish type annotations.
    pub fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix<Fr> {
        <Self as FormOracle<Fr>>::sample_forms(self, params, seed)
    }

    /// Field-generic helper to sample a `FormMatrix<F>` explicitly.
    pub fn sample_forms_for<F: PrimeField>(&self, params: &Params, seed: &Seed) -> FormMatrix<F> {
        <Self as FormOracle<F>>::sample_forms(self, params, seed)
    }

    fn row_hasher(seed: &Seed, row: usize) -> blake3::Hasher {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"zcash-praxis/H_seed/v1");
        hasher.update(seed);
        hasher.update(&(row as u64).to_le_bytes());
        hasher
    }

    fn fill_xof_from_row(
        row_h: &blake3::Hasher,
        col: Option<usize>,
        d: usize,
        xof_buf: &mut Vec<u8>,
    ) {
        let mut hasher = row_h.clone();
        match col {
            None => {
                hasher.update(&[0u8]);
            }
            Some(c) => {
                hasher.update(&[1u8]);
                hasher.update(&(c as u64).to_le_bytes());
            }
        }
        xof_buf.resize(d * 64, 0);
        let mut reader = hasher.finalize_xof();
        reader.fill(xof_buf);
    }

    fn sample_rq_with_radix<F: PrimeField>(
        row_h: &blake3::Hasher,
        col: Option<usize>,
        d: usize,
        poly_out: &mut [F],
        xof_buf: &mut Vec<u8>,
        radix: &WideRadix<F>,
    ) {
        debug_assert_eq!(poly_out.len(), d);
        Self::fill_xof_from_row(row_h, col, d, xof_buf);
        for (dst, chunk) in poly_out.iter_mut().zip(xof_buf.as_chunks::<64>().0) {
            *dst = radix.reduce_le(chunk);
        }
    }
}

/// Same value as `F::from_le_bytes_mod_order`, computed limb-wise: the input is split into
/// digits of `k` bytes (each below the modulus, so it converts directly) and combined by Horner
/// in radix `2^(8k)`, instead of one multiply per input byte.
struct WideRadix<F: PrimeField> {
    k: usize,
    radix: F,
    /// `2^(64 n)` for the `n` limbs of `F::BigInt`, when the modulus is within 3 bits of that
    /// width: an input of `2n` limbs is then `lo + hi * 2^(64 n)`, and each half drops below
    /// the modulus after at most 8 subtractions.
    halves: Option<F>,
}

impl<F: PrimeField> WideRadix<F> {
    const LIMBS: usize = <F::BigInt as BigInteger>::NUM_LIMBS;

    fn new() -> Self {
        let k = ((F::MODULUS_BIT_SIZE as usize - 1) / 8).max(1);
        let mut one = vec![0u8; k + 1];
        one[k] = 1;
        let halves = (F::MODULUS_BIT_SIZE as usize + 3 >= 64 * Self::LIMBS).then(|| {
            let mut one = vec![0u8; 8 * Self::LIMBS + 1];
            one[8 * Self::LIMBS] = 1;
            F::from_le_bytes_mod_order(&one)
        });
        Self {
            k,
            radix: F::from_le_bytes_mod_order(&one),
            halves,
        }
    }

    /// The element of a little-endian integer of `8 n` bytes, with `halves` set.
    #[inline]
    fn reduce_half(bytes: &[u8]) -> F {
        let mut v = F::BigInt::default();
        for (limb, b) in v.as_mut().iter_mut().zip(bytes.as_chunks::<8>().0) {
            *limb = u64::from_le_bytes(*b);
        }
        while v >= F::MODULUS {
            v.sub_with_borrow(&F::MODULUS);
        }
        F::from_bigint(v).expect("below the modulus")
    }

    #[inline]
    fn reduce_le(&self, bytes: &[u8]) -> F {
        if let Some(halves) = self.halves
            && bytes.len() == 16 * Self::LIMBS
        {
            let (lo, hi) = bytes.split_at(8 * Self::LIMBS);
            return Self::reduce_half(lo) + Self::reduce_half(hi) * halves;
        }
        // Most significant (possibly short) digit first, then the full digits downwards.
        let top = bytes.len() % self.k;
        let (head, body) = bytes.split_at(bytes.len() - top);
        let mut acc = F::from_le_bytes_mod_order(body);
        for digit in head.rchunks(self.k) {
            acc = acc * self.radix + F::from_le_bytes_mod_order(digit);
        }
        acc
    }
}

#[inline(always)]
fn reduce_fr_half_raw(bytes: &[u8]) -> BigInt<4> {
    let chunks = bytes.as_chunks::<8>().0;
    let mut v = BigInt([
        u64::from_le_bytes(chunks[0]),
        u64::from_le_bytes(chunks[1]),
        u64::from_le_bytes(chunks[2]),
        u64::from_le_bytes(chunks[3]),
    ]);
    while v >= Fr::MODULUS {
        v.sub_with_borrow(&Fr::MODULUS);
    }
    v
}

/// Decodes a 64-byte little-endian sample `lo + hi * 2^256` scaled by `R^-1` in Montgomery
/// form (`R = 2^256 mod r`), using one Montgomery multiplication instead of three. Because
/// Montgomery form stores `val * R mod r`, the raw limbs `.0.0` of the returned `Fr` equal
/// the standard integer `(lo + hi * 2^256) mod r`.
#[inline(always)]
fn decode_fr_inv_r(chunk: &[u8], r_const: Fr) -> Fr {
    let (lo, hi) = chunk.split_at(32);
    let u = Fr::new_unchecked(reduce_fr_half_raw(lo));
    let v = Fr::new_unchecked(reduce_fr_half_raw(hi));
    u + v * r_const
}

#[inline(always)]
fn add_u256_to_u320(dst: &mut [u64; 5], src: &[u64; 4]) {
    let (s0, c) = dst[0].overflowing_add(src[0]);
    let (s1, c) = dst[1].carrying_add(src[1], c);
    let (s2, c) = dst[2].carrying_add(src[2], c);
    let (s3, c) = dst[3].carrying_add(src[3], c);
    dst[0] = s0;
    dst[1] = s1;
    dst[2] = s2;
    dst[3] = s3;
    dst[4] += c as u64;
}

#[inline]
fn reduce_u320_to_fr(acc: [u64; 5], r_const: Fr) -> Fr {
    let mut lo = BigInt([acc[0], acc[1], acc[2], acc[3]]);
    while lo >= Fr::MODULUS {
        lo.sub_with_borrow(&Fr::MODULUS);
    }
    Fr::from_bigint(lo).expect("below modulus") + Fr::from(acc[4]) * r_const
}

enum ColSlot<F: Field> {
    Zero,
    Boolean(Vec<usize>),
    General(Vec<(usize, F)>),
}

#[inline]
fn accumulate_slot<F: Field>(out_row: &mut [F], poly: &[F], slot: &ColSlot<F>, d: usize) {
    match slot {
        ColSlot::Zero => {}
        ColSlot::Boolean(ones) => {
            for &s in ones {
                let split = d - s;
                for (dst, &src) in out_row[s..d].iter_mut().zip(poly[..split].iter()) {
                    *dst += src;
                }
                for (dst, &src) in out_row[..s].iter_mut().zip(poly[split..d].iter()) {
                    *dst -= src;
                }
            }
        }
        ColSlot::General(nonzeros) => {
            for &(s, coeff) in nonzeros {
                let split = d - s;
                if coeff.is_one() {
                    for (dst, &src) in out_row[s..d].iter_mut().zip(poly[..split].iter()) {
                        *dst += src;
                    }
                    for (dst, &src) in out_row[..s].iter_mut().zip(poly[split..d].iter()) {
                        *dst -= src;
                    }
                } else {
                    for (dst, &src) in out_row[s..d].iter_mut().zip(poly[..split].iter()) {
                        *dst += src * coeff;
                    }
                    for (dst, &src) in out_row[..s].iter_mut().zip(poly[split..d].iter()) {
                        *dst -= src * coeff;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_lam_cols<F: PrimeField>(
    seed: &Seed,
    d: usize,
    active_rows: usize,
    s_points: &[F],
    s_d_plus_1: &[F],
    s_pow_offset: &[Vec<F>],
    row_weights: &[Vec<F>],
    col_start: usize,
    col_count: usize,
    slices: &mut [&mut [F]],
) {
    const LEAF_COLS: usize = 16;
    if col_count == 0 {
        return;
    }
    if col_count <= LEAF_COLS {
        let num_pts = s_points.len();
        let mut acc = vec![vec![F::zero(); d]; num_pts];
        let mut poly = vec![F::zero(); d];
        let mut xof_buf = Vec::with_capacity(d * 64);
        let radix = WideRadix::<F>::new();
        let row_hashers: Vec<blake3::Hasher> = (0..active_rows)
            .map(|row| Blake3FormOracle::row_hasher(seed, row))
            .collect();

        for local_j in 0..col_count {
            let offset_in_slice = local_j * d;
            if offset_in_slice >= slices[0].len() {
                break;
            }
            let slot_count = (slices[0].len() - offset_in_slice).min(d);
            let j = col_start + local_j;

            for a in &mut acc {
                a.fill(F::zero());
            }
            for (row, rw) in row_weights.iter().enumerate().take(active_rows) {
                Blake3FormOracle::sample_rq_with_radix(
                    &row_hashers[row],
                    Some(j),
                    d,
                    &mut poly,
                    &mut xof_buf,
                    &radix,
                );
                for p_idx in 0..num_pts {
                    let w = rw[p_idx];
                    if w.is_zero() {
                        continue;
                    }
                    for (dst, &src) in acc[p_idx].iter_mut().zip(poly.iter()) {
                        *dst += w * src;
                    }
                }
            }

            for p_idx in 0..num_pts {
                let mut cur = F::zero();
                for (&sp, &av) in s_pow_offset[p_idx].iter().zip(acc[p_idx].iter()) {
                    cur += sp * av;
                }
                let col_out = &mut slices[p_idx][offset_in_slice..offset_in_slice + slot_count];
                col_out[0] = cur;
                let s = s_points[p_idx];
                let sd1 = s_d_plus_1[p_idx];
                for s_slot in 0..(slot_count - 1) {
                    cur = s * cur - sd1 * acc[p_idx][d - 1 - s_slot];
                    col_out[s_slot + 1] = cur;
                }
            }
        }
        return;
    }

    let mid = col_count / 2;
    let split_elem = mid * d;
    let mut left_slices = Vec::with_capacity(slices.len());
    let mut right_slices = Vec::with_capacity(slices.len());
    for slice in slices.iter_mut() {
        let s_full = std::mem::take(slice);
        let (l, r) = s_full.split_at_mut(split_elem);
        left_slices.push(l);
        right_slices.push(r);
    }

    rayon::join(
        || {
            eval_lam_cols(
                seed,
                d,
                active_rows,
                s_points,
                s_d_plus_1,
                s_pow_offset,
                row_weights,
                col_start,
                mid,
                &mut left_slices,
            )
        },
        || {
            eval_lam_cols(
                seed,
                d,
                active_rows,
                s_points,
                s_d_plus_1,
                s_pow_offset,
                row_weights,
                col_start + mid,
                col_count - mid,
                &mut right_slices,
            )
        },
    );
}

impl<F: PrimeField> FormOracle<F> for Blake3FormOracle {
    fn as_sync(&self) -> Option<&(dyn FormOracle<F> + Sync)> {
        Some(self)
    }

    fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix<F> {
        let d = params.ring_d;
        let radix = WideRadix::<F>::new();
        let (const_col, mat): (Vec<Rq<F>>, Vec<Vec<Rq<F>>>) = (0..params.rows)
            .into_par_iter()
            .map(|row| {
                let row_h = Self::row_hasher(seed, row);
                let mut c_rq = vec![F::zero(); d];
                let mut c_buf = Vec::with_capacity(d * 64);
                Self::sample_rq_with_radix(&row_h, None, d, &mut c_rq, &mut c_buf, &radix);
                let row_cols: Vec<Rq<F>> = (0..params.cols)
                    .into_par_iter()
                    .map_init(
                        || Vec::with_capacity(d * 64),
                        |xof_buf, col| {
                            let mut out = vec![F::zero(); d];
                            Self::sample_rq_with_radix(
                                &row_h,
                                Some(col),
                                d,
                                &mut out,
                                xof_buf,
                                &radix,
                            );
                            out
                        },
                    )
                    .collect();
                (c_rq, row_cols)
            })
            .unzip();
        FormMatrix { const_col, mat }
    }

    fn eval_z(&self, params: &Params, seed: &Seed, x: &[F]) -> KPoly<F> {
        if params.n == 0 {
            return Vec::new();
        }
        let mut z = vec![F::zero(); params.n];
        if x.is_empty() {
            return z;
        }
        let x0 = x[0];
        z[0] = x0;

        let d = params.ring_d;
        if d == 0 || params.rows == 0 {
            return z;
        }
        let active_rows = params.rows.min((params.n / d).saturating_sub(1));
        if active_rows == 0 {
            return z;
        }

        let eff_len = x.len().min(params.n_vars + 1);
        let mut col_slots = Vec::with_capacity(params.cols);
        let mut active_cols_indices = Vec::new();
        for j in 0..params.cols {
            let start = 1 + d * j;
            if start >= eff_len {
                col_slots.push(ColSlot::Zero);
                continue;
            }
            let end = (start + d).min(eff_len);
            let mut nonzeros = Vec::new();
            let mut all_one = true;
            for (s, &val) in x[start..end].iter().enumerate() {
                if !val.is_zero() {
                    if !val.is_one() {
                        all_one = false;
                    }
                    nonzeros.push((s, val));
                }
            }
            if nonzeros.is_empty() {
                col_slots.push(ColSlot::Zero);
            } else {
                active_cols_indices.push(j);
                if all_one {
                    let ones = nonzeros.into_iter().map(|(s, _)| s).collect();
                    col_slots.push(ColSlot::Boolean(ones));
                } else {
                    col_slots.push(ColSlot::General(nonzeros));
                }
            }
        }

        if active_rows >= 16 {
            if let (Some(&x0_fr), Some(z_all_fr), Some(col_slots_fr)) = (
                (&x0 as &dyn std::any::Any).downcast_ref::<Fr>(),
                (&mut z as &mut dyn std::any::Any).downcast_mut::<Vec<Fr>>(),
                (&col_slots as &dyn std::any::Any).downcast_ref::<Vec<ColSlot<Fr>>>(),
            ) {
                let mut one256 = [0u8; 33];
                one256[32] = 1;
                let r_const = Fr::from_le_bytes_mod_order(&one256);
                let z_fr = &mut z_all_fr[d..(active_rows + 1) * d];
                z_fr.par_chunks_exact_mut(d).enumerate().for_each_init(
                    || {
                        (
                            vec![Fr::ZERO; d],
                            Vec::with_capacity(d * 64),
                            vec![[0u64; 5]; d],
                            vec![[0u64; 5]; d],
                        )
                    },
                    |(poly, xof_buf, pos, neg), (row, out_row)| {
                        let row_h = Self::row_hasher(seed, row);
                        pos.fill([0u64; 5]);
                        neg.fill([0u64; 5]);
                        if !x0_fr.is_zero() {
                            Self::fill_xof_from_row(&row_h, None, d, xof_buf);
                            if x0_fr == Fr::ONE {
                                for (dst, chunk) in
                                    out_row.iter_mut().zip(xof_buf.as_chunks::<64>().0)
                                {
                                    *dst = decode_fr_inv_r(chunk, r_const);
                                }
                            } else {
                                for (dst, chunk) in
                                    out_row.iter_mut().zip(xof_buf.as_chunks::<64>().0)
                                {
                                    *dst = x0_fr * decode_fr_inv_r(chunk, r_const);
                                }
                            }
                        }
                        for &j in &active_cols_indices {
                            Self::fill_xof_from_row(&row_h, Some(j), d, xof_buf);
                            for (dst, chunk) in poly.iter_mut().zip(xof_buf.as_chunks::<64>().0) {
                                *dst = decode_fr_inv_r(chunk, r_const);
                            }
                            match &col_slots_fr[j] {
                                ColSlot::Zero => {}
                                ColSlot::Boolean(ones) => {
                                    for &s in ones {
                                        let split = d - s;
                                        for (dst, src) in
                                            pos[s..d].iter_mut().zip(poly[..split].iter())
                                        {
                                            add_u256_to_u320(dst, &src.0.0);
                                        }
                                        for (dst, src) in
                                            neg[..s].iter_mut().zip(poly[split..d].iter())
                                        {
                                            add_u256_to_u320(dst, &src.0.0);
                                        }
                                    }
                                }
                                slot @ ColSlot::General(_) => {
                                    accumulate_slot(out_row, poly, slot, d);
                                }
                            }
                        }
                        for k in 0..d {
                            out_row[k] = out_row[k] * r_const + reduce_u320_to_fr(pos[k], r_const)
                                - reduce_u320_to_fr(neg[k], r_const);
                        }
                    },
                );
                return z;
            }
            let radix = WideRadix::<F>::new();
            z[d..(active_rows + 1) * d]
                .par_chunks_exact_mut(d)
                .enumerate()
                .for_each_init(
                    || (vec![F::zero(); d], Vec::with_capacity(d * 64)),
                    |(poly, xof_buf), (row, out_row)| {
                        let row_h = Self::row_hasher(seed, row);
                        if x0.is_one() {
                            Self::sample_rq_with_radix(&row_h, None, d, out_row, xof_buf, &radix);
                        } else if !x0.is_zero() {
                            Self::sample_rq_with_radix(&row_h, None, d, poly, xof_buf, &radix);
                            for (dst, &src) in out_row.iter_mut().zip(poly.iter()) {
                                *dst = x0 * src;
                            }
                        }

                        for &j in &active_cols_indices {
                            Self::sample_rq_with_radix(&row_h, Some(j), d, poly, xof_buf, &radix);
                            accumulate_slot(out_row, poly, &col_slots[j], d);
                        }
                    },
                );
        } else {
            let radix = WideRadix::<F>::new();
            let row_hashers: Vec<blake3::Hasher> = (0..active_rows)
                .map(|row| Self::row_hasher(seed, row))
                .collect();
            if !active_cols_indices.is_empty() {
                let acc = active_cols_indices
                    .par_iter()
                    .fold(
                        || {
                            (
                                vec![F::zero(); active_rows * d],
                                vec![F::zero(); d],
                                Vec::<u8>::with_capacity(d * 64),
                            )
                        },
                        |(mut local_z, mut poly, mut xof_buf), &j| {
                            let slot = &col_slots[j];
                            for (row, row_h) in row_hashers.iter().enumerate() {
                                Self::sample_rq_with_radix(
                                    row_h,
                                    Some(j),
                                    d,
                                    &mut poly,
                                    &mut xof_buf,
                                    &radix,
                                );
                                let out_row = &mut local_z[row * d..(row + 1) * d];
                                accumulate_slot(out_row, &poly, slot, d);
                            }
                            (local_z, poly, xof_buf)
                        },
                    )
                    .map(|(local_z, _, _)| local_z)
                    .reduce(
                        || vec![F::zero(); active_rows * d],
                        |mut a, b| {
                            for (dst, &src) in a.iter_mut().zip(b.iter()) {
                                *dst += src;
                            }
                            a
                        },
                    );
                z[d..(active_rows + 1) * d].copy_from_slice(&acc);
            }

            if !x0.is_zero() {
                let mut poly = vec![F::zero(); d];
                let mut xof_buf = Vec::with_capacity(d * 64);
                for (row, row_h) in row_hashers.iter().enumerate() {
                    Self::sample_rq_with_radix(row_h, None, d, &mut poly, &mut xof_buf, &radix);
                    let out_row = &mut z[(row + 1) * d..(row + 2) * d];
                    if x0.is_one() {
                        for (dst, &src) in out_row.iter_mut().zip(poly.iter()) {
                            *dst += src;
                        }
                    } else {
                        for (dst, &src) in out_row.iter_mut().zip(poly.iter()) {
                            *dst += x0 * src;
                        }
                    }
                }
            }
        }

        z
    }

    fn eval_lam_batch(&self, params: &Params, seed: &Seed, s_points: &[F]) -> Vec<Vec<F>> {
        if s_points.is_empty() {
            return Vec::new();
        }
        let n_cols = params.n_vars + 1;
        let num_pts = s_points.len();
        let mut out = vec![vec![F::zero(); n_cols]; num_pts];
        if params.n == 0 {
            return out;
        }
        for row in &mut out {
            row[0] = F::one();
        }
        let d = params.ring_d;
        if d == 0 || params.rows == 0 {
            return out;
        }
        let active_rows = params.rows.min((params.n / d).saturating_sub(1));
        if active_rows == 0 {
            return out;
        }

        let mut s_d_plus_1 = Vec::with_capacity(num_pts);
        let mut s_pow_offset = Vec::with_capacity(num_pts);
        let mut row_weights = vec![vec![F::zero(); num_pts]; active_rows];
        for (p_idx, &s) in s_points.iter().enumerate() {
            let mut offsets = Vec::with_capacity(d);
            let mut cur_off = F::one();
            for _ in 0..d {
                offsets.push(cur_off);
                cur_off *= s;
            }
            // At loop exit, `cur_off == s^d`.
            let s_pow_d = cur_off;
            s_d_plus_1.push(s_pow_d + F::one());
            s_pow_offset.push(offsets);

            let mut cur_rw = s_pow_d;
            for rw_row in &mut row_weights {
                rw_row[p_idx] = cur_rw;
                cur_rw *= s_pow_d;
            }
        }

        // Constant column c = 0
        let radix = WideRadix::<F>::new();
        let mut const_acc = vec![vec![F::zero(); d]; num_pts];
        let mut poly = vec![F::zero(); d];
        let mut xof_buf = Vec::with_capacity(d * 64);
        for (row, rw) in row_weights.iter().enumerate().take(active_rows) {
            let row_h = Self::row_hasher(seed, row);
            Self::sample_rq_with_radix(&row_h, None, d, &mut poly, &mut xof_buf, &radix);
            for p_idx in 0..num_pts {
                let w = rw[p_idx];
                if w.is_zero() {
                    continue;
                }
                for (dst, &src) in const_acc[p_idx].iter_mut().zip(poly.iter()) {
                    *dst += w * src;
                }
            }
        }
        for p_idx in 0..num_pts {
            let mut sum = F::zero();
            for (&sp, &cv) in s_pow_offset[p_idx].iter().zip(const_acc[p_idx].iter()) {
                sum += sp * cv;
            }
            out[p_idx][0] += sum;
        }

        // Variable columns c = 1..=n_vars
        let active_cols = params.cols.min(params.n_vars.div_ceil(d));
        if active_cols > 0 && params.n_vars > 0 {
            let slice_len = (active_cols * d).min(params.n_vars);
            let mut slices: Vec<&mut [F]> =
                out.iter_mut().map(|v| &mut v[1..1 + slice_len]).collect();
            eval_lam_cols(
                seed,
                d,
                active_rows,
                s_points,
                &s_d_plus_1,
                &s_pow_offset,
                &row_weights,
                0,
                active_cols,
                &mut slices,
            );
        }

        out
    }
}

/// Pack witness slice into `slotPoly x j`, mirroring `Praxis.slotPoly` (`Praxis/Forms.lean`).
pub fn slot_poly<F: Field>(params: &Params, x: &[F], j: usize) -> Rq<F> {
    let d = params.ring_d;
    let mut out = vec![F::zero(); d];
    for (s, slot) in out.iter_mut().enumerate().take(d) {
        let idx = 1 + d * j + s;
        if idx < params.n_vars + 1 {
            *slot = x[idx];
        }
    }
    out
}

/// Evaluate the `e`-th linear form `phi A e x`, mirroring `Praxis.phi` (`Praxis/Forms.lean`).
pub fn phi<F: Field>(params: &Params, a: &FormMatrix<F>, e: usize, x: &[F]) -> F {
    let d = params.ring_d;
    let block = e / d;
    let offset = e % d;
    if block == 0 {
        if offset == 0 { x[0] } else { F::zero() }
    } else if block - 1 < params.rows {
        let row = block - 1;
        let mut acc = x[0] * a.const_col[row][offset];
        for j in 0..params.cols {
            let slot = slot_poly(params, x, j);
            let prod = rq_mul(&a.mat[row][j], &slot, d);
            acc += prod[offset];
        }
        acc
    } else {
        F::zero()
    }
}

/// Expand `FormMatrix` into explicit form vectors `v[e][c]` (`e in 0..n`, `c in 0..=N`),
/// mirroring `Praxis.formVec` (`Praxis/Forms.lean`).
///
/// Computed directly from the negacyclic multiplication structure in `O(n * N)` rather than
/// calling `phi` on unit vectors.
pub fn expand_form_vecs<F: Field>(params: &Params, a: &FormMatrix<F>) -> Vec<Vec<F>> {
    let d = params.ring_d;
    let n_cols = params.n_vars + 1;
    let mut v = vec![vec![F::zero(); n_cols]; params.n];

    // Block 0: e = 0 has v[0][0] = 1, all other entries 0.
    v[0][0] = F::one();

    // Blocks 1..=rows
    for row in 0..params.rows {
        let base_e = (row + 1) * d;
        // Constant column c = 0
        for offset in 0..d {
            v[base_e + offset][0] = a.const_col[row][offset];
        }
        // For column j and slot s, c = 1 + d*j + s contributes to offset = (t + s) mod d
        // with sign +1 if t + s < d, -1 if t + s >= d.
        for j in 0..params.cols {
            let poly = &a.mat[row][j];
            for s in 0..d {
                let c = 1 + d * j + s;
                if c >= n_cols {
                    break;
                }
                for offset in 0..d {
                    if offset >= s {
                        v[base_e + offset][c] = poly[offset - s];
                    } else {
                        v[base_e + offset][c] = -poly[offset + d - s];
                    }
                }
            }
        }
    }

    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kummer::{HonestWeights, lam, z_of};
    use ark_ff::{Field, One, Zero};
    use std::rc::Rc;
    use std::time::Instant;

    #[test]
    fn wide_radix_matches_from_le_bytes_mod_order() {
        fn check<F: PrimeField>() {
            let radix = WideRadix::<F>::new();
            let mut xof = blake3::Hasher::new().update(b"wide-radix").finalize_xof();
            let mut buf = [0u8; 97];
            for len in [0usize, 1, 30, 31, 32, 33, 62, 63, 64, 65, 96, 97] {
                for _ in 0..50 {
                    xof.fill(&mut buf);
                    assert_eq!(
                        radix.reduce_le(&buf[..len]),
                        F::from_le_bytes_mod_order(&buf[..len])
                    );
                }
            }
            assert_eq!(
                radix.reduce_le(&[0xff; 64]),
                F::from_le_bytes_mod_order(&[0xff; 64])
            );
            // Halves at and just below the modulus, and all ones.
            let p = F::MODULUS.to_bytes_le();
            let mut below = F::MODULUS;
            below.sub_with_borrow(&F::BigInt::from(1u64));
            let ones = vec![0xff; p.len()];
            for lo in [&p, &below.to_bytes_le(), &ones] {
                for hi in [&p, &below.to_bytes_le(), &ones] {
                    let bytes = [lo.as_slice(), hi.as_slice()].concat();
                    assert_eq!(radix.reduce_le(&bytes), F::from_le_bytes_mod_order(&bytes));
                }
            }
        }
        assert!(WideRadix::<Fr>::new().halves.is_some());
        check::<Fr>();
        check::<ark_bw6_761::Fr>();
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

    #[test]
    fn expand_form_vecs_matches_phi_exactly() {
        let params = Params::toy_bn254();
        let oracle = Blake3FormOracle;
        let seed = [42u8; 32];
        let a = oracle.sample_forms(&params, &seed);
        let v = expand_form_vecs(&params, &a);

        let x: Vec<Fr> = (0..=params.n_vars)
            .map(|i| Fr::from((i + 7) as u64))
            .collect();
        for (e, ve) in v.iter().enumerate().take(params.n) {
            let via_phi = phi(&params, &a, e, &x);
            let via_dot: Fr = ve.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
            assert_eq!(via_phi, via_dot, "mismatch at form index e={e}");
        }
    }

    #[test]
    fn sample_forms_parallel_matches_phi_and_is_deterministic() {
        let params = Params::for_bn254_circuit(5, 4, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
        let oracle = Blake3FormOracle;
        let seed = [0x37u8; 32];
        let a1 = oracle.sample_forms(&params, &seed);
        let a2 = oracle.sample_forms(&params, &seed);
        assert_eq!(a1.const_col, a2.const_col);
        assert_eq!(a1.mat, a2.mat);

        let v = expand_form_vecs(&params, &a1);
        let x: Vec<Fr> = (0..=params.n_vars)
            .map(|i| Fr::from((i * 3 + 1) as u64))
            .collect();
        for (e, ve) in v.iter().enumerate().take(params.n) {
            let via_phi = phi(&params, &a1, e, &x);
            let via_dot: Fr = ve.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
            assert_eq!(via_phi, via_dot, "mismatch at e={e}");
        }
    }

    #[test]
    fn streaming_eval_z_matches_expand_form_vecs_toy_bn254() {
        let oracle = Blake3FormOracle;
        let seed = [0x11u8; 32];

        // 1. active_rows = 3 (< 16) on Params::toy_bn254()
        let toy = Params::toy_bn254();
        let v_toy = expand_form_vecs(&toy, &oracle.sample_forms(&toy, &seed));
        let toy_cases: Vec<Vec<Fr>> = vec![
            // Boolean with an entire zero column (col 0: x[1..=2] = [0, 0])
            vec![Fr::one(), Fr::zero(), Fr::zero(), Fr::one(), Fr::zero()],
            // Dense Boolean witness
            vec![Fr::one(); toy.n_vars + 1],
            // All-zero x
            vec![Fr::zero(); toy.n_vars + 1],
            // Non-Boolean with x[0] != 1
            (0..=toy.n_vars).map(|i| Fr::from((i + 7) as u64)).collect(),
            // x[0] == 0 with non-zero body
            vec![
                Fr::zero(),
                Fr::from(2u64),
                Fr::zero(),
                Fr::from(3u64),
                Fr::from(5u64),
            ],
            // Shorter x
            vec![Fr::from(3u64), Fr::from(4u64)],
            // Longer x
            (0..(toy.n_vars + 4))
                .map(|i| Fr::from((i + 1) as u64))
                .collect(),
            // Empty x
            vec![],
        ];
        for (idx, x) in toy_cases.iter().enumerate() {
            assert_eq!(
                oracle.eval_z(&toy, &seed, x),
                z_of(&v_toy, x),
                "toy eval_z mismatch on case {idx}"
            );
        }

        // 2. active_rows = 31 (>= 16) + unaligned N = 5 (ring_d = 2, cols = 3)
        let deep = Params::for_bn254_circuit(5, 4, 4, 64, 2, 4, 8, 2, 2, 5).unwrap();
        assert!(deep.rows >= 16);
        let v_deep = expand_form_vecs(&deep, &oracle.sample_forms(&deep, &seed));
        let deep_cases: Vec<Vec<Fr>> = vec![
            vec![
                Fr::one(),
                Fr::zero(),
                Fr::zero(),
                Fr::one(),
                Fr::one(),
                Fr::zero(),
            ],
            vec![Fr::zero(); deep.n_vars + 1],
            (0..=deep.n_vars)
                .map(|i| Fr::from((i + 9) as u64))
                .collect(),
            vec![Fr::zero(), Fr::from(4u64), Fr::one(), Fr::from(6u64)],
            (0..(deep.n_vars + 5))
                .map(|i| Fr::from((i + 2) as u64))
                .collect(),
        ];
        for (idx, x) in deep_cases.iter().enumerate() {
            assert_eq!(
                oracle.eval_z(&deep, &seed, x),
                z_of(&v_deep, x),
                "deep rows eval_z mismatch on case {idx}"
            );
        }

        // 2b. active_rows >= 16 with ring_d = 8 mixing Zero, Boolean (s = 0 and s = d - 1),
        // and General columns across x0 in {0, 1, non-trivial}.
        let wide = Params::for_bn254_circuit(32, 4, 4, 256, 8, 16, 8, 2, 2, 5).unwrap();
        assert!(wide.rows >= 16 && wide.ring_d == 8 && wide.cols >= 4);
        let v_wide = expand_form_vecs(&wide, &oracle.sample_forms(&wide, &seed));
        for (idx, x0) in [Fr::zero(), Fr::one(), Fr::from(0x1234_5678u64)]
            .into_iter()
            .enumerate()
        {
            let mut x = vec![Fr::zero(); wide.n_vars + 1];
            x[0] = x0;
            // Col 0: Zero; Col 1: Boolean with shifts s=0 and s=d-1; Col 2: General; Col 3: all 1s.
            let d = wide.ring_d;
            x[1 + d] = Fr::one();
            x[1 + d + (d - 1)] = Fr::one();
            x[1 + 2 * d] = Fr::from(7u64);
            x[1 + 2 * d + 3] = Fr::from(11u64);
            x[1 + 2 * d + (d - 1)] = -Fr::from(5u64);
            for s in 0..d {
                x[1 + 3 * d + s] = Fr::one();
            }
            assert_eq!(
                oracle.eval_z(&wide, &seed, &x),
                z_of(&v_wide, &x),
                "wide Fr eval_z mismatch on case {idx}"
            );
        }

        // 3. Degenerate guards do not panic
        let mut deg = toy.clone();
        deg.n = 0;
        assert!(oracle.eval_z(&deg, &seed, &[Fr::one()]).is_empty());
        let mut deg_d0 = toy.clone();
        deg_d0.ring_d = 0;
        assert_eq!(
            oracle.eval_z(&deg_d0, &seed, &[Fr::from(5u64)]).len(),
            deg_d0.n
        );
    }

    #[test]
    fn streaming_eval_lam_matches_expand_form_vecs_toy_bn254() {
        let oracle = Blake3FormOracle;
        let seed = [0x29u8; 32];

        // 1. toy_bn254 (d = 2, cols = 2)
        let toy = Params::toy_bn254();
        let beta = toy.beta_fr().unwrap();
        let v_toy = expand_form_vecs(&toy, &oracle.sample_forms(&toy, &seed));
        let u = Fr::from(123_456_789u64);
        let i_root = (-Fr::one()).sqrt().expect("-1 has sqrt in BN254 Fr");
        assert_eq!(i_root.pow([toy.ring_d as u64]), -Fr::one());
        let s_points = vec![
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            -u,
            (-beta) * u,
            beta.pow([(toy.m - 1) as u64]) * u,
            i_root,
        ];
        let batch = oracle.eval_lam_batch(&toy, &seed, &s_points);
        assert_eq!(batch.len(), s_points.len());
        for (&s, got) in s_points.iter().zip(batch.iter()) {
            let expected = lam(&v_toy, s);
            assert_eq!(got, &expected, "eval_lam_batch mismatch at s={s:?}");
            assert_eq!(oracle.eval_lam(&toy, &seed, s), expected);
        }
        assert!(FormOracle::<Fr>::eval_lam_batch(&oracle, &toy, &seed, &[]).is_empty());

        // 2. Multi-leaf column-parallel path (cols = 40 > 16, unaligned N = 79, d = 2)
        let wide = Params::for_bn254_circuit(79, 4, 4, 8, 2, 2, 2, 2, 2, 5).unwrap();
        assert_eq!(wide.cols, 40);
        let v_wide = expand_form_vecs(&wide, &oracle.sample_forms(&wide, &seed));
        let wide_pts = vec![
            Fr::zero(),
            -u,
            (-wide.beta_fr().unwrap()) * u,
            wide.beta_fr().unwrap().pow([(wide.m - 1) as u64]) * u,
            i_root,
        ];
        let wide_batch = oracle.eval_lam_batch(&wide, &seed, &wide_pts);
        for (&s, got) in wide_pts.iter().zip(wide_batch.iter()) {
            assert_eq!(got, &lam(&v_wide, s), "wide eval_lam_batch mismatch");
        }
    }

    #[test]
    fn streaming_unaligned_n_matches_expand_form_vecs() {
        let params = Params::for_bn254_circuit(5, 4, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
        assert_eq!(params.cols * params.ring_d, 8);
        assert!(params.cols * params.ring_d > params.n_vars);

        let oracle = Blake3FormOracle;
        let seed = [0x7Au8; 32];
        let beta = params.beta_fr().unwrap();
        let v = expand_form_vecs(&params, &oracle.sample_forms(&params, &seed));

        let x = vec![
            Fr::one(),
            Fr::one(),
            Fr::zero(),
            Fr::one(),
            Fr::zero(),
            Fr::one(),
        ];
        assert_eq!(oracle.eval_z(&params, &seed, &x), z_of(&v, &x));

        let w_ref = HonestWeights::compute(&params, beta, &v, &x);
        let w_stream = HonestWeights::compute_streaming(&params, beta, &oracle, &seed, &x);
        assert_eq!(w_stream.z, w_ref.z);
        assert_eq!(w_stream.u_poly, w_ref.u_poly);
        assert_eq!(w_stream.v_poly, w_ref.v_poly);

        let u = Fr::from(987_654_321u64);
        let s_points = [
            Fr::zero(),
            -u,
            (-beta) * u,
            beta.pow([(params.m - 1) as u64]) * u,
        ];
        let lams = oracle.eval_lam_batch(&params, &seed, &s_points);
        for (&s, got) in s_points.iter().zip(lams.iter()) {
            assert_eq!(got, &lam(&v, s));
        }
    }

    #[test]
    fn custom_form_oracle_default_fallback_works() {
        // Deliberately non-Send, non-Sync custom FormOracle implementing ONLY sample_forms.
        struct NonSendOracle {
            _not_send: Rc<()>,
            inner: Blake3FormOracle,
        }
        impl FormOracle for NonSendOracle {
            fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix {
                self.inner.sample_forms(params, seed)
            }
        }

        let params = Params::toy_bn254();
        let beta = params.beta_fr().unwrap();
        let seed = [0x5Cu8; 32];
        let custom = NonSendOracle {
            _not_send: Rc::new(()),
            inner: Blake3FormOracle,
        };
        let v = expand_form_vecs(&params, &custom.sample_forms(&params, &seed));

        let x = vec![Fr::one(), Fr::one(), Fr::zero(), Fr::one(), Fr::zero()];
        assert_eq!(custom.eval_z(&params, &seed, &x), z_of(&v, &x));

        let w_ref = HonestWeights::compute(&params, beta, &v, &x);
        let w_custom = HonestWeights::compute_streaming(&params, beta, &custom, &seed, &x);
        assert_eq!(w_custom.z, w_ref.z);
        assert_eq!(w_custom.u_poly, w_ref.u_poly);
        assert_eq!(w_custom.v_poly, w_ref.v_poly);

        let s_pts = [Fr::zero(), Fr::from(17u64), -Fr::from(99u64)];
        let lams = custom.eval_lam_batch(&params, &seed, &s_pts);
        for (&s, got) in s_pts.iter().zip(lams.iter()) {
            assert_eq!(got, &lam(&v, s));
            assert_eq!(custom.eval_lam(&params, &seed, s), lam(&v, s));
        }
    }

    #[test]
    fn main_bn254_streaming_z_and_lam_low_memory() {
        let params = Params::main_bn254();
        assert_eq!(params.n, 4608);
        assert_eq!(params.n_vars, 391_693);

        let oracle = Blake3FormOracle;
        let seed = [0xA5u8; 32];
        let beta = params.beta_fr().unwrap();

        let mut x = vec![Fr::zero(); params.n_vars + 1];
        x[0] = Fr::one();
        for (i, slot) in x.iter_mut().enumerate().skip(1) {
            if i % 5 == 0 || i % 11 == 0 {
                *slot = Fr::one();
            }
        }

        let t0 = Instant::now();
        let z = oracle.eval_z(&params, &seed, &x);
        let z_elapsed = t0.elapsed();
        assert_eq!(z.len(), 4608);
        assert!(z.iter().any(|v| !v.is_zero()));

        let u = Fr::from(0xDEAD_BEEF_u64);
        let s_points = [-u, (-beta) * u, beta.pow([(params.m - 1) as u64]) * u];
        let t1 = Instant::now();
        let lams = oracle.eval_lam_batch(&params, &seed, &s_points);
        let lam_elapsed = t1.elapsed();
        assert_eq!(lams.len(), 3);
        for lam_vec in &lams {
            assert_eq!(lam_vec.len(), 391_694);
            assert!(lam_vec.iter().any(|v| !v.is_zero()));
        }

        if let Some(rss_kib) = current_rss_kib() {
            let rss_mib = (rss_kib as f64) / 1024.0;
            println!(
                "main_bn254 streaming: eval_z={z_elapsed:?}, eval_lam_batch(3)={lam_elapsed:?}, RSS={rss_mib:.1} MiB"
            );
            assert!(
                rss_kib < 512 * 1024,
                "RSS too high ({rss_mib:.1} MiB >= 512 MiB)"
            );
        }
    }
}
