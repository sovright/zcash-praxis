//! Fused, symbolic-limb high-fan-in BN254 Groth16 optimal Ate pairing verifier compiler
//! targeting Praxis's `U = 2,048` (`products_max = 2,047`) quadratic gate model (and
//! calibrated `Params::for_bn254_in_bn254()` with `u = 256`).
//!
//! Uses **3 × 88-bit limbs (`88 + 88 + 78 = 254` bits)** with exact 264-bit CRT checking
//! (`mod 2^264` + `mod q_BN254`, CRT modulus `2^264 * q ≈ 2^517.6 >> |E|`), giving:
//! 1. **4 gates per fused `Fq` reduction** (with dynamic tight `k_biased` / `carry` bit-widths,
//!    strictly preserving `|s_t| << q/2` per limb so `mod q` carry equations are exact over `Z`,
//!    unlike 2-limb `2x132` where `a_0 * b_0 ~ 2^264 > q`),
//! 2. **2-gate bit-linear CRT (`enforce_fq_const_lin_bits`)** for `const * var` linear forms
//!    (`mod 2^W` + `mod q`, reusing existing `Fq90Var` bit wires with 0 bilinear products),
//! 3. **Zero-cost linear algebra (`SymFq`)**: additions, subtractions, negations, and
//!    constant scalings use **0 Boolean variables and 0 gates**,
//! 4. **Fused `034 × 034` sparse line pairing** (10 output `Fq` coords instead of 12+12),
//! 5. **`2T + Q` affine double-and-add (`fused_g2_double_and_add_no_y2`)** eliminating `y2`
//!    and its 2 CRT checks across all 11 `w=4` NAF additions,
//! 6. **Unified `w = 4` NAF (`bn254_ate_naf4`)** for `B`, `delta`, and `c^{-(6x+2)}` accumulation
//!    (reducing Miller additions from 21 to 11 with precomputed `3B, 5B, 7B` and folded `fc_d`
//!    pairing factors, plus iteration-0 `c_inv2` reuse), folded `m_const * w0^k` selection,
//!    direct `G2` `-\pi_{p^2}(B)` Frobenius (`(x * c_{x,2}, y)`), and full `G2` subgroup
//!    enforcement (`[6x+2]B + \pi_p(B) - \pi_{p^2}(B) == -\pi_{p^3}(B)`).
//!
//! The compact reciprocal layout (`compile_compact_bn254`) also scales every line by an
//! element of `Fq2` (`ScaledLineFrame`), so each line pair stores 6 `Fq` coordinates
//! instead of 10.
//!
//! ## Why Granger–Scott / $T_2(\mathbb{F}_{p^6})$ Cyclotomic Squaring Is Unsound & Suboptimal Here
//!
//! 1. **Algebraic Unsoundness in the Fused Miller Loop**:
//!    In the fused Miller loop, line evaluations $\ell(P) = y_P - \lambda x_P w - \mu v w$
//!    do **not** have unit $\mathbb{F}_{p^{12}}/\mathbb{F}_{p^6}$ norm ($N(\ell(P)) = \ell(P)^{p^6+1} \ne 1$),
//!    so the accumulated Miller-loop value $F$ and witness $c$ (satisfying $c^\lambda = F \cdot w_0^k$)
//!    lie in general $\mathbb{F}_{p^{12}}^\times \setminus T_2(\mathbb{F}_{p^6})$, outside both
//!    $T_2(\mathbb{F}_{p^6})$ and the cyclotomic subgroup $G_{\Phi_6}(\mathbb{F}_{p^2})$.
//!    Granger–Scott squaring ($\text{GS}(g)$) only equals $g^2$ on $G_{\Phi_6}(\mathbb{F}_{p^2})$
//!    (not even on $T_2(\mathbb{F}_{p^6}) \setminus G_{\Phi_6}(\mathbb{F}_{p^2})$), so applying
//!    Granger–Scott or Karabina squaring to `f_sym` inside the fused Miller loop breaks
//!    completeness on valid proofs, and applying it to `c` without explicitly enforcing
//!    $c^{p^4 - p^2 + 1} = 1$ allows forgery with $c \notin G_{\Phi_6}(\mathbb{F}_{p^2})$.
//! 2. **Strict Dominance in Praxis's High-Fan-In CRT Gate Model**:
//!    Because `enforce_fq_bilinear_eq` reduces an entire `Fq` sum-of-products in 4 gates
//!    regardless of product fan-in (up to `U - 1`), gate count is determined strictly by the
//!    number of `Fq` CRT reductions, not `Fq` multiplications inside a reduction:
//!    - `SymFq12::square_fused` already takes 12 `Fq` CRT reductions (48 gates), matching
//!      full Granger–Scott's 12 output coordinates (0 savings).
//!    - Cayley $T_2(\mathbb{F}_{p^6})$ representation $c = (1 + g w)/(1 - g w)$ ($g \in \mathbb{F}_{p^6}$)
//!      does not enforce $c \in G_{\Phi_6}(\mathbb{F}_{p^2})$, omits $-1$, has degree-3 squaring
//!      $g' = 2g / (1 + v g^2)$ (forcing 12 CRT reductions per squaring), and adds 6 CRT
//!      projections per line pair.
//!    - Un-fusing `c` from the Miller loop to use Karabina 8-CRT compressed squaring for
//!      $c^{6x+2}$ saves $21 \times 12 = 252$ CRT calls in the loop, but adds $F_{\text{easy}}$,
//!      $c \in G_{\Phi_6}$ enforcement, 65 Karabina squarings, and 21 decompressions/muls
//!      ($> 18,800$ gates total), which is strictly worse than fused `SymFq12` + Opts 1–6.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use ark_bn254::{Fq, Fq2, Fq6, Fq12, Fr, G2Affine};
use ark_ec::AffineRepr;
use ark_ff::{AdditiveGroup, BigInteger, Field, One, PrimeField, Zero};
use praxis_core::{Gate, Params, PraxisError, Relation, Result};

use crate::compiler::{BitVar, BooleanRelationBuilder, MillerLoopLayout};
use crate::groth16_bridge::IronwoodGroth16Package;
use crate::groth16_pairing::{
    AffineLine, BN254_ATE_LOOP_COUNT, FullGroth16VerifierMetrics, Groth16PairingWitness,
    affine_add_g2, affine_double_g2, bn254_groth16_vk_constants, eval_line_at_g1, g2_frobenius_p,
    g2_neg_frobenius_p2,
};

const LIMB_BITS: usize = 88;
const TOP_LIMB_BITS: usize = 254 - 2 * LIMB_BITS; // 78 bits

// ---------------------------------------------------------------------------
// Exact signed arbitrary-precision integer helper for CRT witness computation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigU(Vec<u64>);

impl BigU {
    fn zero() -> Self {
        Self(Vec::new())
    }
    fn one() -> Self {
        Self(vec![1])
    }
    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }
    fn from_u128(v: u128) -> Self {
        let mut s = Self(vec![v as u64, (v >> 64) as u64]);
        s.trim();
        s
    }
    fn from_limbs(limbs: &[u64]) -> Self {
        let mut s = Self(limbs.to_vec());
        s.trim();
        s
    }
    fn cmp_mag(&self, other: &Self) -> std::cmp::Ordering {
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
        let mut carry = 0u128;
        for i in 0..n {
            let a = *self.0.get(i).unwrap_or(&0) as u128;
            let b = *other.0.get(i).unwrap_or(&0) as u128;
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry > 0 {
            out.push(carry as u64);
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn sub(&self, other: &Self) -> Self {
        debug_assert!(self.cmp_mag(other) != std::cmp::Ordering::Less);
        let mut out = Vec::with_capacity(self.0.len());
        let mut borrow = 0i128;
        for i in 0..self.0.len() {
            let a = self.0[i] as i128;
            let b = *other.0.get(i).unwrap_or(&0) as i128;
            let mut d = a - b - borrow;
            if d < 0 {
                d += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u64);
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
    fn shl_bits(&self, shift: usize) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let word_shift = shift / 64;
        let bit_shift = shift % 64;
        let mut out = vec![0u64; word_shift + self.0.len() + 1];
        let mut carry = 0u64;
        for (i, &w) in self.0.iter().enumerate() {
            if bit_shift == 0 {
                out[i + word_shift] = w;
            } else {
                out[i + word_shift] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
        }
        if carry != 0 {
            out[word_shift + self.0.len()] = carry;
        }
        let mut r = Self(out);
        r.trim();
        r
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
        debug_assert!(!den.is_zero());
        if self.cmp_mag(den) == std::cmp::Ordering::Less {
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
            if r.cmp_mag(den) != std::cmp::Ordering::Less {
                r = r.sub(den);
                q.set_bit(bit);
            }
        }
        q.trim();
        r.trim();
        (q, r)
    }
    /// Extract a slice of `width <= 128` bits starting at `offset`.
    fn extract_bits_u128(&self, offset: usize, width: usize) -> u128 {
        debug_assert!(width <= 128);
        let mut out = 0u128;
        for b in 0..width {
            if self.get_bit(offset + b) {
                out |= 1u128 << b;
            }
        }
        out
    }
    fn shr_exact_bits(&self, shift: usize) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        for b in 0..shift {
            debug_assert!(
                !self.get_bit(b),
                "shr_exact_bits({shift}) failed: bit {b} is non-zero"
            );
        }
        let total = self.bit_len();
        if total <= shift {
            return Self::zero();
        }
        let out_bits = total - shift;
        let mut out = Self(vec![0u64; out_bits.div_ceil(64)]);
        for b in 0..out_bits {
            if self.get_bit(shift + b) {
                out.set_bit(b);
            }
        }
        out.trim();
        out
    }
    fn to_u128(&self) -> u128 {
        debug_assert!(self.0.len() <= 2);
        let lo = *self.0.first().unwrap_or(&0) as u128;
        let hi = *self.0.get(1).unwrap_or(&0) as u128;
        lo | (hi << 64)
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
    fn mod_inv(a: &Self, m: &Self) -> Self {
        let signed_sub = |an: bool, am: &BigU, bn: bool, bm: &BigU| -> (bool, BigU) {
            let bn2 = !bn;
            if an == bn2 {
                (an, am.add(bm))
            } else {
                match am.cmp_mag(bm) {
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
        debug_assert_eq!(r0, BigU::one(), "a and m must be coprime");
        let rem = t0m.div_rem(m).1;
        if t0n && !rem.is_zero() {
            m.sub(&rem)
        } else {
            rem
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigI {
    neg: bool,
    mag: BigU,
}

impl BigI {
    fn zero() -> Self {
        Self {
            neg: false,
            mag: BigU::zero(),
        }
    }
    fn from_i128(v: i128) -> Self {
        if v == 0 {
            Self::zero()
        } else if v < 0 {
            Self {
                neg: true,
                mag: BigU::from_u128(v.unsigned_abs()),
            }
        } else {
            Self {
                neg: false,
                mag: BigU::from_u128(v as u128),
            }
        }
    }
    fn from_u128_3_limbs_90(limbs: [u128; 3]) -> Self {
        let mut acc = Self::zero();
        for (i, &v) in limbs.iter().enumerate() {
            if v != 0 {
                let mut mag = BigU::from_u128(v);
                mag = mag.shl_bits(LIMB_BITS * i);
                acc = acc.add(&Self { neg: false, mag });
            }
        }
        acc
    }
    fn from_signed_3_limbs_90(limbs: [i128; 3]) -> Self {
        let mut acc = Self::zero();
        for (i, &v) in limbs.iter().enumerate() {
            if v != 0 {
                let mut term = Self::from_i128(v);
                term.mag = term.mag.shl_bits(LIMB_BITS * i);
                acc = acc.add(&term);
            }
        }
        acc
    }
    fn neg(&self) -> Self {
        if self.mag.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                mag: self.mag.clone(),
            }
        }
    }
    fn add(&self, other: &Self) -> Self {
        if self.mag.is_zero() {
            return other.clone();
        }
        if other.mag.is_zero() {
            return self.clone();
        }
        if self.neg == other.neg {
            Self {
                neg: self.neg,
                mag: self.mag.add(&other.mag),
            }
        } else {
            match self.mag.cmp_mag(&other.mag) {
                std::cmp::Ordering::Greater => Self {
                    neg: self.neg,
                    mag: self.mag.sub(&other.mag),
                },
                std::cmp::Ordering::Less => Self {
                    neg: other.neg,
                    mag: other.mag.sub(&self.mag),
                },
                std::cmp::Ordering::Equal => Self::zero(),
            }
        }
    }
    fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }
    fn mul(&self, other: &Self) -> Self {
        if self.mag.is_zero() || other.mag.is_zero() {
            return Self::zero();
        }
        Self {
            neg: self.neg ^ other.neg,
            mag: self.mag.mul(&other.mag),
        }
    }
    fn div_exact_pos(&self, den: &BigU) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let (q, r) = self.mag.div_rem(den);
        debug_assert!(r.is_zero(), "exact division failed with non-zero remainder");
        Self {
            neg: self.neg && !q.is_zero(),
            mag: q,
        }
    }
    fn div_exact_pow2_90(&self) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let mag = self.mag.shr_exact_bits(LIMB_BITS);
        Self {
            neg: self.neg && !mag.is_zero(),
            mag,
        }
    }
    fn cmp_signed(&self, other: &Self) -> std::cmp::Ordering {
        if self.mag.is_zero() && other.mag.is_zero() {
            return std::cmp::Ordering::Equal;
        }
        let s_neg = self.neg && !self.mag.is_zero();
        let o_neg = other.neg && !other.mag.is_zero();
        match (s_neg, o_neg) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (false, false) => self.mag.cmp_mag(&other.mag),
            (true, true) => other.mag.cmp_mag(&self.mag),
        }
    }
    fn min_val(a: &Self, b: &Self) -> Self {
        if a.cmp_signed(b) != std::cmp::Ordering::Greater {
            a.clone()
        } else {
            b.clone()
        }
    }
    fn max_val(a: &Self, b: &Self) -> Self {
        if a.cmp_signed(b) != std::cmp::Ordering::Less {
            a.clone()
        } else {
            b.clone()
        }
    }
    fn div_floor_pos(&self, den: &BigU) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let (q, r) = self.mag.div_rem(den);
        if !self.neg {
            Self { neg: false, mag: q }
        } else if r.is_zero() {
            Self {
                neg: !q.is_zero(),
                mag: q,
            }
        } else {
            Self {
                neg: true,
                mag: q.add(&BigU::from_u128(1)),
            }
        }
    }
    fn div_ceil_pos(&self, den: &BigU) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let (q, r) = self.mag.div_rem(den);
        if !self.neg {
            let mag = if r.is_zero() {
                q
            } else {
                q.add(&BigU::from_u128(1))
            };
            Self { neg: false, mag }
        } else {
            Self {
                neg: !q.is_zero(),
                mag: q,
            }
        }
    }
    fn div_floor_pow2_90(&self) -> Self {
        let (q, has_rem) = self.mag.shr_90_rem();
        if self.mag.is_zero() {
            return Self::zero();
        }
        if !self.neg {
            Self { neg: false, mag: q }
        } else if !has_rem {
            Self {
                neg: !q.is_zero(),
                mag: q,
            }
        } else {
            Self {
                neg: true,
                mag: q.add(&BigU::from_u128(1)),
            }
        }
    }
    fn div_ceil_pow2_90(&self) -> Self {
        let (q, has_rem) = self.mag.shr_90_rem();
        if self.mag.is_zero() {
            return Self::zero();
        }
        if !self.neg {
            let mag = if !has_rem {
                q
            } else {
                q.add(&BigU::from_u128(1))
            };
            Self { neg: false, mag }
        } else {
            Self {
                neg: !q.is_zero(),
                mag: q,
            }
        }
    }
}

impl BigU {
    fn shr_90_rem(&self) -> (Self, bool) {
        if self.is_zero() {
            return (Self::zero(), false);
        }
        let rem_mask = (1u64 << (LIMB_BITS - 64)) - 1; // 24 bits for LIMB_BITS = 88
        let w0 = *self.0.first().unwrap_or(&0);
        let w1 = *self.0.get(1).unwrap_or(&0);
        let has_rem = (w0 != 0) || ((w1 & rem_mask) != 0);
        if self.0.len() <= 1 {
            return (Self::zero(), has_rem);
        }
        let bit_shift = LIMB_BITS - 64; // 24 for LIMB_BITS = 88
        let mut out = Vec::with_capacity(self.0.len() - 1);
        for w in 1..self.0.len() {
            let lo = self.0[w] >> bit_shift;
            let hi = self.0.get(w + 1).copied().unwrap_or(0) << (64 - bit_shift);
            out.push(lo | hi);
        }
        let mut q = Self(out);
        q.trim();
        (q, has_rem)
    }
}

fn fq_to_bigu(x: Fq) -> BigU {
    BigU::from_limbs(&x.into_bigint().0)
}

#[inline]
fn fq_low_u128(x: Fq) -> u128 {
    let limbs = x.into_bigint().0;
    (limbs[0] as u128) | ((limbs[1] as u128) << 64)
}

fn fq_mod_q(x: Fq) -> Fr {
    Fr::from_le_bytes_mod_order(&x.into_bigint().to_bytes_le())
}

fn i64_to_fq(v: i64) -> Fq {
    if v >= 0 {
        Fq::from(v as u64)
    } else {
        -Fq::from(v.unsigned_abs())
    }
}

fn i128_to_fq(v: i128) -> Fq {
    if v >= 0 {
        Fq::from(v as u128)
    } else {
        -Fq::from(v.unsigned_abs())
    }
}

/// Decompose a canonical BN254 `Fq` element into 3 little-endian 88-bit limbs (`88 + 88 + 78`).
fn fq_to_limbs_90(x: Fq) -> [u128; 3] {
    let raw = BigU::from_limbs(&x.into_bigint().0);
    [
        raw.extract_bits_u128(0, LIMB_BITS),
        raw.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(2 * LIMB_BITS, TOP_LIMB_BITS),
    ]
}

fn bn254_p_limbs_90() -> [u128; 3] {
    let raw = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
    [
        raw.extract_bits_u128(0, LIMB_BITS),
        raw.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(2 * LIMB_BITS, TOP_LIMB_BITS),
    ]
}

fn bn254_p_mod_q() -> Fr {
    Fr::from_le_bytes_mod_order(&<Fq as PrimeField>::MODULUS.to_bytes_le())
}

fn i128_to_fr(v: i128) -> Fr {
    if v >= 0 {
        Fr::from(v as u128)
    } else {
        -Fr::from(v.unsigned_abs())
    }
}

fn limb_bits_form(bits: &[BitVar]) -> Vec<(usize, Fr)> {
    let mut out = Vec::with_capacity(bits.len());
    let mut coeff = Fr::one();
    for &bv in bits {
        out.push((bv.0, coeff));
        coeff.double_in_place();
    }
    out
}

fn compact_form(terms: Vec<(usize, Fr)>) -> Vec<(usize, Fr)> {
    if terms.len() <= 1 {
        return terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
    }
    let mut sorted = terms;
    sorted.sort_unstable_by_key(|&(w, _)| w);
    let mut out: Vec<(usize, Fr)> = Vec::with_capacity(sorted.len());
    for (w, c) in sorted {
        if let Some(last) = out.last_mut()
            && last.0 == w
        {
            last.1 += c;
            continue;
        }
        out.push((w, c));
    }
    out.retain(|(_, c)| !c.is_zero());
    out
}

// ---------------------------------------------------------------------------
// 3 x 88-bit allocated Fq variable and zero-cost symbolic linear expression
// ---------------------------------------------------------------------------

/// Allocated BN254 `Fq` witness represented as 3 Boolean limbs (`88 + 88 + 78 = 254` bits)
/// laid out contiguously starting at `base_bit`. (Symbol name `Fq90Var` retained for API compatibility.)
#[derive(Clone, Copy, Debug)]
pub struct Fq90Var {
    pub base_bit: u32,
    pub value: Fq,
}

impl Fq90Var {
    pub fn alloc(b: &mut BooleanRelationBuilder, val: Fq) -> Self {
        let ls = fq_to_limbs_90(val);
        let widths = [LIMB_BITS, LIMB_BITS, TOP_LIMB_BITS];
        let base_bit_usize = b.num_vars() + 1;
        let base_bit = u32::try_from(base_bit_usize).expect("Fq90Var base_bit overflowed u32");
        for (i, &width) in widths.iter().enumerate() {
            let lv = ls[i];
            for bit in 0..width {
                let bv = b.alloc_bit(((lv >> bit) & 1) == 1);
                debug_assert_eq!(bv.0, base_bit_usize + i * LIMB_BITS + bit);
            }
        }
        Self {
            base_bit,
            value: val,
        }
    }

    #[inline]
    const fn limb_span(&self, idx: usize) -> (usize, usize) {
        match idx {
            0 => (self.base_bit as usize, LIMB_BITS),
            1 => (self.base_bit as usize + LIMB_BITS, LIMB_BITS),
            2 => (self.base_bit as usize + 2 * LIMB_BITS, TOP_LIMB_BITS),
            _ => panic!("Fq90Var limb index out of bounds"),
        }
    }

    #[inline]
    fn push_limb_form(&self, idx: usize, scale: Fr, out: &mut Vec<(usize, Fr)>) {
        let (start, len) = self.limb_span(idx);
        out.reserve(len);
        let mut coeff = Fr::one();
        for offset in 0..len {
            out.push((start + offset, scale * coeff));
            coeff.double_in_place();
        }
    }

    fn limb_form(&self, idx: usize) -> Vec<(usize, Fr)> {
        let (_, len) = self.limb_span(idx);
        let mut out = Vec::with_capacity(len);
        self.push_limb_form(idx, Fr::one(), &mut out);
        out
    }

    fn full_form(&self) -> Vec<(usize, Fr)> {
        let start = self.base_bit as usize;
        let mut out = Vec::with_capacity(254);
        let mut pow = Fr::one();
        for offset in 0..254 {
            out.push((start + offset, pow));
            pow.double_in_place();
        }
        out
    }
}

/// Symbolic integer linear combination of allocated `Fq90Var`s plus a 3×88-bit constant.
#[derive(Clone, Debug)]
pub struct SymFq {
    pub terms: Vec<(i64, Fq90Var)>,
    pub const_limbs: [i128; 3],
    pub fq_val: Fq,
}

impl SymFq {
    pub fn zero() -> Self {
        Self {
            terms: Vec::new(),
            const_limbs: [0; 3],
            fq_val: Fq::zero(),
        }
    }

    pub fn from_const(c: Fq) -> Self {
        let l = fq_to_limbs_90(c);
        Self {
            terms: Vec::new(),
            const_limbs: [l[0] as i128, l[1] as i128, l[2] as i128],
            fq_val: c,
        }
    }

    pub fn from_var(v: Fq90Var) -> Self {
        let val = v.value;
        Self {
            terms: vec![(1, v)],
            const_limbs: [0; 3],
            fq_val: val,
        }
    }

    pub fn is_zero_symbolic(&self) -> bool {
        self.terms.is_empty() && self.const_limbs == [0; 3]
    }

    pub fn is_const_symbolic(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn scale(&self, k: i64) -> Self {
        if k == 0 {
            return Self::zero();
        }
        let fq_k = if k >= 0 {
            Fq::from(k as u64)
        } else {
            -Fq::from(k.unsigned_abs())
        };
        let terms = self.terms.iter().map(|&(c, v)| (c * k, v)).collect();
        let k128 = k as i128;
        Self {
            terms,
            const_limbs: [
                self.const_limbs[0] * k128,
                self.const_limbs[1] * k128,
                self.const_limbs[2] * k128,
            ],
            fq_val: self.fq_val * fq_k,
        }
    }

    pub fn neg(&self) -> Self {
        self.scale(-1)
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for &(c, v) in &other.terms {
            if let Some(slot) = terms.iter_mut().find(|(_, tv)| tv.base_bit == v.base_bit) {
                slot.0 += c;
            } else {
                terms.push((c, v));
            }
        }
        terms.retain(|(c, _)| *c != 0);
        Self {
            terms,
            const_limbs: [
                self.const_limbs[0] + other.const_limbs[0],
                self.const_limbs[1] + other.const_limbs[1],
                self.const_limbs[2] + other.const_limbs[2],
            ],
            fq_val: self.fq_val + other.fq_val,
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    fn limb_ints(&self) -> [i128; 3] {
        let mut out = self.const_limbs;
        for (c, v) in &self.terms {
            let vl = fq_to_limbs_90(v.value);
            let c128 = *c as i128;
            for i in 0..3 {
                out[i] += c128 * (vl[i] as i128);
            }
        }
        out
    }

    fn limb_form(&self, idx: usize) -> Vec<(usize, Fr)> {
        let mut form = Vec::new();
        if self.const_limbs[idx] != 0 {
            form.push((0, i128_to_fr(self.const_limbs[idx])));
        }
        for &(c, v) in &self.terms {
            let c_fr = i128_to_fr(c as i128);
            v.push_limb_form(idx, c_fr, &mut form);
        }
        compact_form(form)
    }

    fn mod_q_form(&self) -> Vec<(usize, Fr)> {
        let mut form = Vec::new();
        let two_90 = Fr::from(1u128 << LIMB_BITS);
        let mut scale = Fr::one();
        for idx in 0..3 {
            if self.const_limbs[idx] != 0 {
                form.push((0, i128_to_fr(self.const_limbs[idx]) * scale));
            }
            for &(c, v) in &self.terms {
                let c_fr = i128_to_fr(c as i128) * scale;
                v.push_limb_form(idx, c_fr, &mut form);
            }
            scale *= two_90;
        }
        compact_form(form)
    }

    fn const_part_mod_p(&self) -> Fq {
        let two_90 = Fq::from(1u128 << LIMB_BITS);
        let two_180 = two_90 * two_90;
        i128_to_fq(self.const_limbs[0])
            + i128_to_fq(self.const_limbs[1]) * two_90
            + i128_to_fq(self.const_limbs[2]) * two_180
    }

    fn limb_bounds(&self) -> ([i128; 3], [i128; 3]) {
        let widths = [LIMB_BITS, LIMB_BITS, TOP_LIMB_BITS];
        let mut min_l = [0i128; 3];
        let mut max_l = [0i128; 3];
        for i in 0..3 {
            let max_v = ((1u128 << widths[i]) - 1) as i128;
            let c = self.const_limbs[i];
            if c > 0 {
                max_l[i] = c.max(max_v);
            } else if c < 0 {
                min_l[i] = c.min(-max_v);
            }
        }
        for &(c, _) in &self.terms {
            let c128 = c as i128;
            for i in 0..3 {
                let max_v = ((1u128 << widths[i]) - 1) as i128;
                if c128 >= 0 {
                    max_l[i] += c128 * max_v;
                } else {
                    min_l[i] += c128 * max_v;
                }
            }
        }
        (min_l, max_l)
    }
}

/// Bit-linear 2-gate CRT check over BN254 `Fq` for constant-linear expressions:
///
/// Enforces `const_term + ∑_j C_j * X_j ≡ R (mod p_BN254)` in **2 linear gates**
/// (`mod 2^W` with `W = max(16, k_bits + 2) <= 90` + `mod q`), reusing the existing
/// 254 Boolean wires of each `Fq90Var` with 0 bilinear products.
fn enforce_fq_const_lin_bits(
    b: &mut BooleanRelationBuilder,
    terms: &[(Fq, SymFq)],
    const_term: Fq,
    const_rhs: Fq,
    alloc_result: bool,
) -> Option<SymFq> {
    let mut var_map: BTreeMap<u32, (Fq90Var, Fq)> = BTreeMap::new();
    let mut acc_const = const_term;

    for (c_j, x_j) in terms {
        if c_j.is_zero() || x_j.is_zero_symbolic() {
            continue;
        }
        acc_const += *c_j * x_j.const_part_mod_p();
        for &(coeff, v) in &x_j.terms {
            let m = *c_j * i64_to_fq(coeff);
            if !m.is_zero() {
                var_map
                    .entry(v.base_bit)
                    .and_modify(|(_, acc)| *acc += m)
                    .or_insert((v, m));
            }
        }
    }

    let active: Vec<(Fq90Var, Fq)> = var_map
        .into_values()
        .filter(|(_, m)| !m.is_zero())
        .collect();

    if active.is_empty() {
        if alloc_result {
            return Some(SymFq::from_const(acc_const));
        } else {
            debug_assert_eq!(acc_const, const_rhs, "const-lin residual mismatch mod p");
            return None;
        }
    }

    let mut fq_sum = acc_const;
    for (v, m_u) in &active {
        fq_sum += *m_u * v.value;
    }

    let (r_var_opt, r_val, r_limbs) = if alloc_result {
        let r_var = Fq90Var::alloc(b, fq_sum);
        (Some(r_var), fq_sum, fq_to_limbs_90(fq_sum))
    } else {
        debug_assert_eq!(
            fq_sum, const_rhs,
            "const-lin zero/const residual mismatch mod p"
        );
        (None, const_rhs, fq_to_limbs_90(const_rhs))
    };

    let k_count = active.len();
    let k_max = 254usize * k_count;
    let k_bits = (usize::BITS - k_max.leading_zeros()).max(1) as usize;
    let w_bits = (k_bits + 2).clamp(16, LIMB_BITS);
    let w_mask: u128 = (1u128 << w_bits) - 1;

    let mut s_bigu = fq_to_bigu(acc_const);
    let mut s0: i128 = (fq_low_u128(acc_const) & w_mask) as i128;

    let mut wire_coeffs: Vec<(usize, u128, Fr)> = Vec::with_capacity(k_count * 254);
    for (v, m_u) in &active {
        let v_limbs = fq_to_limbs_90(v.value);
        let base = v.base_bit as usize;
        let mut cur = *m_u;
        for bit in 0..254usize {
            let v_bit = if bit < LIMB_BITS {
                ((v_limbs[0] >> bit) & 1) == 1
            } else if bit < 2 * LIMB_BITS {
                ((v_limbs[1] >> (bit - LIMB_BITS)) & 1) == 1
            } else {
                ((v_limbs[2] >> (bit - 2 * LIMB_BITS)) & 1) == 1
            };
            let a_w = fq_low_u128(cur) & w_mask;
            let a_q = fq_mod_q(cur);
            if v_bit {
                s_bigu = s_bigu.add(&fq_to_bigu(cur));
                s0 += a_w as i128;
            }
            wire_coeffs.push((base + bit, a_w, a_q));
            cur.double_in_place();
        }
    }

    let p_bigu = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
    let r_bigu = fq_to_bigu(r_val);
    let diff = s_bigu.sub(&r_bigu);
    let (k_bigu, rem) = diff.div_rem(&p_bigu);
    debug_assert!(rem.is_zero(), "const-lin CRT exact division failed");
    debug_assert!(
        k_bigu.bit_len() <= k_bits,
        "const-lin k_bigu exceeded {k_bits} bits"
    );
    let k_u64 = k_bigu.to_u128() as u64;
    let kb_vars = b.alloc_u64_bits(k_u64, k_bits);

    let p_limbs = bn254_p_limbs_90();
    for (j, _) in kb_vars.iter().enumerate().take(k_bits.min(w_bits)) {
        if ((k_u64 >> j) & 1) == 1 {
            s0 -= ((p_limbs[0] << j) & w_mask) as i128;
        }
    }
    s0 -= (r_limbs[0] & w_mask) as i128;
    debug_assert_eq!(s0 & (w_mask as i128), 0, "const-lin mod 2^W failed");
    let carry: i128 = s0 >> w_bits;

    let carry_min_mag = k_bits.min(w_bits) + 1;
    let carry_max = k_max as i128;
    let carry_bias_bits = (usize::BITS - carry_min_mag.leading_zeros()) as usize;
    let carry_bias: i128 = 1i128 << carry_bias_bits;
    let carry_biased = carry + carry_bias;
    debug_assert!(carry_biased >= 0, "const-lin carry_biased underflowed");
    let carry_span = carry_max + carry_bias;
    let carry_total_bits = (i128::BITS - carry_span.leading_zeros()) as usize;
    debug_assert!(
        (carry_biased as u128) < (1u128 << carry_total_bits),
        "const-lin carry_biased overflowed"
    );
    let carry_bits = b.alloc_u64_bits(carry_biased as u64, carry_total_bits);

    // Gate 1: E ≡ 0 (mod 2^W)
    let mut g_w = Gate::empty();
    let mut rhs_w: Vec<(usize, Fr)> = Vec::with_capacity(wire_coeffs.len() + k_bits + w_bits + 24);
    let c0_w = fq_low_u128(acc_const) & w_mask;
    if c0_w != 0 {
        rhs_w.push((0, Fr::from(c0_w)));
    }
    for &(wire, a_w, _) in &wire_coeffs {
        if a_w != 0 {
            rhs_w.push((wire, Fr::from(a_w)));
        }
    }
    for (j, kv) in kb_vars.iter().enumerate().take(k_bits.min(w_bits)) {
        let pj = (p_limbs[0] << j) & w_mask;
        if pj != 0 {
            rhs_w.push((kv.0, -Fr::from(pj)));
        }
    }
    if let Some(rv) = r_var_opt {
        let mut pow = Fr::one();
        let r_base = rv.base_bit as usize;
        for i in 0..w_bits {
            rhs_w.push((r_base + i, -pow));
            pow.double_in_place();
        }
    } else {
        let r_w = r_limbs[0] & w_mask;
        if r_w != 0 {
            rhs_w.push((0, -Fr::from(r_w)));
        }
    }
    let two_w_fr = Fr::from(1u128 << w_bits);
    rhs_w.push((0, Fr::from(carry_bias as u128) * two_w_fr));
    for (w, c) in limb_bits_form(&carry_bits) {
        rhs_w.push((w, -(c * two_w_fr)));
    }
    g_w.linear = compact_form(rhs_w);
    b.push_gate(g_w);

    // Gate 2: E ≡ 0 (mod q)
    let mut g_q = Gate::empty();
    let mut rhs_q: Vec<(usize, Fr)> = Vec::with_capacity(wire_coeffs.len() + k_bits + 260);
    let c0_q = fq_mod_q(acc_const);
    if !c0_q.is_zero() {
        rhs_q.push((0, c0_q));
    }
    for &(wire, _, a_q) in &wire_coeffs {
        if !a_q.is_zero() {
            rhs_q.push((wire, a_q));
        }
    }
    let mut p_pow = bn254_p_mod_q();
    for kv in &kb_vars {
        rhs_q.push((kv.0, -p_pow));
        p_pow.double_in_place();
    }
    if let Some(rv) = r_var_opt {
        for (w, c) in rv.full_form() {
            rhs_q.push((w, -c));
        }
    } else {
        let r_q = fq_mod_q(const_rhs);
        if !r_q.is_zero() {
            rhs_q.push((0, -r_q));
        }
    }
    g_q.linear = compact_form(rhs_q);
    b.push_gate(g_q);

    r_var_opt.map(SymFq::from_var)
}

#[inline]
fn interval_mul_add(
    min_acc: &mut BigI,
    max_acc: &mut BigI,
    coeff: i128,
    a_min: &BigI,
    a_max: &BigI,
    b_min: &BigI,
    b_max: &BigI,
) {
    let c_bi = BigI::from_i128(coeff);
    let p00 = c_bi.mul(&a_min.mul(b_min));
    let p01 = c_bi.mul(&a_min.mul(b_max));
    let p10 = c_bi.mul(&a_max.mul(b_min));
    let p11 = c_bi.mul(&a_max.mul(b_max));
    let lo = BigI::min_val(&BigI::min_val(&p00, &p01), &BigI::min_val(&p10, &p11));
    let hi = BigI::max_val(&BigI::max_val(&p00, &p01), &BigI::max_val(&p10, &p11));
    *min_acc = min_acc.add(&lo);
    *max_acc = max_acc.add(&hi);
}

#[inline]
fn interval_scale_add(
    min_acc: &mut BigI,
    max_acc: &mut BigI,
    coeff: i128,
    x_min: &BigI,
    x_max: &BigI,
) {
    let c_bi = BigI::from_i128(coeff);
    let p0 = c_bi.mul(x_min);
    let p1 = c_bi.mul(x_max);
    *min_acc = min_acc.add(&BigI::min_val(&p0, &p1));
    *max_acc = max_acc.add(&BigI::max_val(&p0, &p1));
}

/// Fused 3×88-bit bilinear CRT check over BN254 `Fq`:
///
/// Enforces:
/// ```text
///   ∑_m alpha_m * A_m * B_m + ∑_l beta_l * C_l ≡ R  (mod p_BN254)
/// ```
/// using **only 4 Praxis gates** (`t = 0, 1, 2` checking `mod 2^264` + 1 gate checking `mod q`),
/// with dynamically tightened `k_biased` and `carry_t` bit-widths derived strictly from exact
/// worst-case witness bounds over all Boolean assignments.
fn enforce_fq_bilinear_eq(
    b: &mut BooleanRelationBuilder,
    prods: &[(i64, SymFq, SymFq)],
    lins: &[(i64, SymFq)],
    const_rhs: Fq,
    alloc_result: bool,
) -> Option<Fq90Var> {
    let mut fq_sum = Fq::zero();
    for (alpha, a, bb) in prods {
        fq_sum += i64_to_fq(*alpha) * a.fq_val * bb.fq_val;
    }
    for (beta, c) in lins {
        fq_sum += i64_to_fq(*beta) * c.fq_val;
    }

    let (r_var_opt, r_limbs) = if alloc_result {
        let r_val = fq_sum;
        let r_var = Fq90Var::alloc(b, r_val);
        let rl = fq_to_limbs_90(r_val);
        (Some(r_var), rl)
    } else {
        debug_assert_eq!(
            fq_sum, const_rhs,
            "fused zero/const residual mismatch mod p"
        );
        (None, fq_to_limbs_90(const_rhs))
    };

    let prod_limbs: Vec<(i64, [i128; 3], [i128; 3])> = prods
        .iter()
        .map(|(alpha, a, bb)| (*alpha, a.limb_ints(), bb.limb_ints()))
        .collect();
    let lin_limbs: Vec<(i64, [i128; 3])> = lins
        .iter()
        .map(|(beta, c)| (*beta, c.limb_ints()))
        .collect();

    type ProdBoundsEntry = (i64, [i128; 3], [i128; 3], [i128; 3], [i128; 3]);
    let prod_bounds: Vec<ProdBoundsEntry> = prods
        .iter()
        .map(|(alpha, a, bb)| {
            let (amin, amax) = a.limb_bounds();
            let (bmin, bmax) = bb.limb_bounds();
            (*alpha, amin, amax, bmin, bmax)
        })
        .collect();
    let lin_bounds: Vec<(i64, [i128; 3], [i128; 3])> = lins
        .iter()
        .map(|(beta, c)| {
            let (cmin, cmax) = c.limb_bounds();
            (*beta, cmin, cmax)
        })
        .collect();

    let mut e_z = BigI::zero();
    for &(alpha, al, bl) in &prod_limbs {
        let ai = BigI::from_signed_3_limbs_90(al);
        let bi = BigI::from_signed_3_limbs_90(bl);
        e_z = e_z.add(&BigI::from_i128(alpha as i128).mul(&ai.mul(&bi)));
    }
    for &(beta, cl) in &lin_limbs {
        let ci = BigI::from_signed_3_limbs_90(cl);
        e_z = e_z.add(&BigI::from_i128(beta as i128).mul(&ci));
    }
    e_z = e_z.sub(&BigI::from_u128_3_limbs_90(r_limbs));

    // Exact worst-case integer interval [e_min, e_max] over all Boolean witness assignments
    let mut e_min = BigI::zero();
    let mut e_max = BigI::zero();
    for &(alpha, amin, amax, bmin, bmax) in &prod_bounds {
        let a_lo = BigI::from_signed_3_limbs_90(amin);
        let a_hi = BigI::from_signed_3_limbs_90(amax);
        let b_lo = BigI::from_signed_3_limbs_90(bmin);
        let b_hi = BigI::from_signed_3_limbs_90(bmax);
        interval_mul_add(
            &mut e_min,
            &mut e_max,
            alpha as i128,
            &a_lo,
            &a_hi,
            &b_lo,
            &b_hi,
        );
    }
    for &(beta, cmin, cmax) in &lin_bounds {
        let c_lo = BigI::from_signed_3_limbs_90(cmin);
        let c_hi = BigI::from_signed_3_limbs_90(cmax);
        interval_scale_add(&mut e_min, &mut e_max, beta as i128, &c_lo, &c_hi);
    }
    let r_widths = [LIMB_BITS, LIMB_BITS, TOP_LIMB_BITS];
    if alloc_result {
        let r_max_bigu = BigU(vec![1]).shl_bits(254).sub(&BigU::from_u128(1));
        e_min = e_min.sub(&BigI {
            neg: false,
            mag: r_max_bigu,
        });
    } else {
        let r_exact = BigI::from_u128_3_limbs_90(r_limbs);
        e_min = e_min.sub(&r_exact);
        e_max = e_max.sub(&r_exact);
    }

    let p_limbs = bn254_p_limbs_90();
    let p_bigu = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
    let k_signed = e_z.div_exact_pos(&p_bigu);

    let k_min = e_min.div_floor_pos(&p_bigu);
    let k_max = e_max.div_ceil_pos(&p_bigu);
    let (has_k_bias, k_bias_bits, k_bias_bigu) = if k_min.neg && !k_min.mag.is_zero() {
        let kb_bits = k_min.mag.sub(&BigU::from_u128(1)).bit_len();
        (true, kb_bits, BigU(vec![1]).shl_bits(kb_bits))
    } else {
        (false, 0usize, BigU::zero())
    };
    let k_biased_max = k_max.add(&BigI {
        neg: false,
        mag: k_bias_bigu.clone(),
    });
    assert!(!k_biased_max.neg, "k_biased_max must be non-negative");
    let k_total_bits = k_biased_max.mag.bit_len().max(1);
    assert!(
        k_total_bits <= 3 * LIMB_BITS,
        "CRT bound exceeded: k_total_bits = {k_total_bits} > {}",
        3 * LIMB_BITS
    );
    {
        let e_abs_max = if e_min.mag.cmp_mag(&e_max.mag) != std::cmp::Ordering::Less {
            e_min.mag.clone()
        } else {
            e_max.mag.clone()
        };
        let k_upper = BigU::one()
            .shl_bits(k_total_bits)
            .sub(&BigU::one())
            .sub(&k_bias_bigu);
        let k_abs_max = if k_bias_bigu.cmp_mag(&k_upper) != std::cmp::Ordering::Less {
            k_bias_bigu.clone()
        } else {
            k_upper
        };
        let total_e_bound = e_abs_max.add(&k_abs_max.mul(&p_bigu));
        let q_bigu = BigU::from_limbs(&<Fr as PrimeField>::MODULUS.0);
        let crt_mod = BigU::one().shl_bits(3 * LIMB_BITS).mul(&q_bigu);
        assert!(
            total_e_bound.cmp_mag(&crt_mod) == std::cmp::Ordering::Less,
            "CRT modulus 2^{} * q exceeded by total_e_bound",
            3 * LIMB_BITS
        );
    }

    let k_biased_bigi = k_signed.add(&BigI {
        neg: false,
        mag: k_bias_bigu.clone(),
    });
    debug_assert!(!k_biased_bigi.neg, "k_biased underflowed");
    debug_assert!(
        k_biased_bigi.mag.bit_len() <= k_total_bits,
        "k_biased overflowed dynamic bound {k_total_bits}: {} bits",
        k_biased_bigi.mag.bit_len()
    );

    let kb_widths = [
        k_total_bits.min(LIMB_BITS),
        k_total_bits.saturating_sub(LIMB_BITS).min(LIMB_BITS),
        k_total_bits.saturating_sub(2 * LIMB_BITS),
    ];
    let kb_limbs: [u128; 3] = [
        k_biased_bigi.mag.extract_bits_u128(0, kb_widths[0]),
        k_biased_bigi.mag.extract_bits_u128(LIMB_BITS, kb_widths[1]),
        k_biased_bigi
            .mag
            .extract_bits_u128(2 * LIMB_BITS, kb_widths[2]),
    ];

    let kb_bits: [Vec<BitVar>; 3] = std::array::from_fn(|idx| {
        let lv = kb_limbs[idx];
        (0..kb_widths[idx])
            .map(|bit| b.alloc_bit(((lv >> bit) & 1) == 1))
            .collect()
    });

    type LimbForms3 = [Vec<(usize, Fr)>; 3];
    type ProdFormEntry = (i64, LimbForms3, LimbForms3, bool, bool);
    type LinFormEntry = (i64, LimbForms3);

    let prod_forms: Vec<ProdFormEntry> = prods
        .iter()
        .map(|(alpha, a, bb)| {
            (
                *alpha,
                std::array::from_fn(|i| a.limb_form(i)),
                std::array::from_fn(|i| bb.limb_form(i)),
                a.is_const_symbolic(),
                bb.is_const_symbolic(),
            )
        })
        .collect();
    let lin_forms: Vec<LinFormEntry> = lins
        .iter()
        .map(|(beta, c)| (*beta, std::array::from_fn(|i| c.limb_form(i))))
        .collect();

    // 2. Limb gates t = 0, 1, 2 checking X ≡ 0 (mod 2^270)
    let two_90_fr = Fr::from(1u128 << LIMB_BITS);
    let bias_p = k_bias_bigu.mul(&p_bigu);
    let bias_p_limbs: [u128; 3] = [
        bias_p.extract_bits_u128(0, LIMB_BITS),
        bias_p.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        bias_p.extract_bits_u128(2 * LIMB_BITS, LIMB_BITS),
    ];

    let mut prev_carry = BigI::zero();
    let mut prev_carry_min = BigI::zero();
    let mut prev_carry_max = BigI::zero();
    let mut prev_carry_bits: Option<(Vec<BitVar>, Fr)> = None;

    for t in 0..3 {
        let mut s_t = prev_carry.clone();
        let mut s_t_min = prev_carry_min;
        let mut s_t_max = prev_carry_max;

        for (idx_p, &(alpha, al, bl)) in prod_limbs.iter().enumerate() {
            let a_bi = BigI::from_i128(alpha as i128);
            let (_, amin, amax, bmin, bmax) = prod_bounds[idx_p];
            for (i, &ali) in al.iter().enumerate().take(t + 1) {
                let j = t - i;
                let p_ij = BigI::from_i128(ali).mul(&BigI::from_i128(bl[j]));
                s_t = s_t.add(&a_bi.mul(&p_ij));
                interval_mul_add(
                    &mut s_t_min,
                    &mut s_t_max,
                    alpha as i128,
                    &BigI::from_i128(amin[i]),
                    &BigI::from_i128(amax[i]),
                    &BigI::from_i128(bmin[j]),
                    &BigI::from_i128(bmax[j]),
                );
            }
        }
        for (idx_l, &(beta, cl)) in lin_limbs.iter().enumerate() {
            s_t = s_t.add(&BigI::from_i128(beta as i128).mul(&BigI::from_i128(cl[t])));
            let (_, cmin, cmax) = lin_bounds[idx_l];
            interval_scale_add(
                &mut s_t_min,
                &mut s_t_max,
                beta as i128,
                &BigI::from_i128(cmin[t]),
                &BigI::from_i128(cmax[t]),
            );
        }
        s_t = s_t.sub(&BigI::from_i128(r_limbs[t] as i128));
        if alloc_result {
            let r_t_max = (1u128 << r_widths[t]) - 1;
            s_t_min = s_t_min.sub(&BigI::from_i128(r_t_max as i128));
        } else {
            let r_t_bi = BigI::from_i128(r_limbs[t] as i128);
            s_t_min = s_t_min.sub(&r_t_bi);
            s_t_max = s_t_max.sub(&r_t_bi);
        }

        for (i, &kbi) in kb_limbs.iter().enumerate().take(t + 1) {
            let j = t - i;
            let kp = BigI::from_i128(kbi as i128).mul(&BigI::from_i128(p_limbs[j] as i128));
            s_t = s_t.sub(&kp);
            if kb_widths[i] > 0 {
                let kb_i_max = BigI::from_i128(((1u128 << kb_widths[i]) - 1) as i128);
                let pj_bi = BigI::from_i128(p_limbs[j] as i128);
                s_t_min = s_t_min.sub(&kb_i_max.mul(&pj_bi));
            }
        }
        if bias_p_limbs[t] != 0 {
            let bp = BigI::from_i128(bias_p_limbs[t] as i128);
            s_t = s_t.add(&bp);
            s_t_min = s_t_min.add(&bp);
            s_t_max = s_t_max.add(&bp);
        }

        assert!(
            s_t_min.mag.bit_len() <= 250 && s_t_max.mag.bit_len() <= 250,
            "s_t exceeded q/2 safety margin at limb {t}"
        );

        let carry_t = s_t.div_exact_pow2_90();
        let carry_min = s_t_min.div_floor_pow2_90();
        let carry_max = s_t_max.div_ceil_pow2_90();

        let carry_bias_u128: u128 = if carry_min.neg && !carry_min.mag.is_zero() {
            let cb_bits = carry_min.mag.sub(&BigU::from_u128(1)).bit_len();
            1u128 << cb_bits
        } else {
            0u128
        };
        let carry_bias_fr = Fr::from(carry_bias_u128);
        let carry_span = carry_max.add(&BigI::from_i128(carry_bias_u128 as i128));
        assert!(!carry_span.neg, "carry_span underflowed at limb {t}");
        let carry_total_bits = carry_span.mag.bit_len().max(1);
        assert!(
            carry_total_bits <= 126,
            "carry_total_bits {carry_total_bits} exceeded 126 at limb {t}"
        );

        let carry_biased = carry_t.add(&BigI::from_i128(carry_bias_u128 as i128));
        debug_assert!(!carry_biased.neg, "carry_t underflowed at limb {t}");
        let carry_biased_u128 = carry_biased.mag.to_u128();
        debug_assert!(
            carry_biased_u128 < (1u128 << carry_total_bits),
            "carry_t overflowed dynamic {carry_total_bits} bits at limb {t}"
        );

        let carry_bits: Vec<BitVar> = (0..carry_total_bits)
            .map(|bit| b.alloc_bit(((carry_biased_u128 >> bit) & 1) == 1))
            .collect();

        let mut g = Gate::empty();
        let mut rhs_lin: Vec<(usize, Fr)> = Vec::new();

        for (idx_p, (alpha, af, bf, a_const, b_const)) in prod_forms.iter().enumerate() {
            let alpha_fr = i128_to_fr(*alpha as i128);
            let (_, al_int, bl_int) = prod_limbs[idx_p];
            for i in 0..=t {
                let j = t - i;
                if af[i].is_empty() || bf[j].is_empty() {
                    continue;
                }
                if *a_const {
                    let s = alpha_fr * i128_to_fr(al_int[i]);
                    for &(w, c) in &bf[j] {
                        rhs_lin.push((w, -(s * c)));
                    }
                } else if *b_const {
                    let s = alpha_fr * i128_to_fr(bl_int[j]);
                    for &(w, c) in &af[i] {
                        rhs_lin.push((w, -(s * c)));
                    }
                } else {
                    let lf: Vec<(usize, Fr)> =
                        af[i].iter().map(|&(w, c)| (w, alpha_fr * c)).collect();
                    g.add_product(lf, bf[j].clone());
                }
            }
        }

        for (beta, cf) in &lin_forms {
            let neg_beta = -i128_to_fr(*beta as i128);
            for &(w, c) in &cf[t] {
                rhs_lin.push((w, neg_beta * c));
            }
        }
        if let Some(rv) = r_var_opt {
            rv.push_limb_form(t, Fr::one(), &mut rhs_lin);
        } else if r_limbs[t] != 0 {
            rhs_lin.push((0, Fr::from(r_limbs[t])));
        }

        for (i, bits) in kb_bits.iter().enumerate().take(t + 1) {
            let j = t - i;
            let pj = Fr::from(p_limbs[j]);
            for (w, c) in limb_bits_form(bits) {
                rhs_lin.push((w, c * pj));
            }
        }

        if bias_p_limbs[t] != 0 {
            rhs_lin.push((0, -Fr::from(bias_p_limbs[t])));
        }

        if let Some((ref prev_bits, prev_bias_fr)) = prev_carry_bits {
            if !prev_bias_fr.is_zero() {
                rhs_lin.push((0, prev_bias_fr));
            }
            for (w, c) in limb_bits_form(prev_bits) {
                rhs_lin.push((w, -c));
            }
        }

        if carry_bias_u128 != 0 {
            rhs_lin.push((0, -(carry_bias_fr * two_90_fr)));
        }
        for (w, c) in limb_bits_form(&carry_bits) {
            rhs_lin.push((w, c * two_90_fr));
        }

        g.linear = compact_form(rhs_lin);
        b.push_gate(g);

        prev_carry = carry_t;
        prev_carry_min = carry_min;
        prev_carry_max = carry_max;
        prev_carry_bits = Some((carry_bits, carry_bias_fr));
    }

    // 3. Mod-q gate
    let mut g_q = Gate::empty();
    let mut rhs_q: Vec<(usize, Fr)> = Vec::new();

    for (alpha, a, bb) in prods {
        let alpha_fr = i128_to_fr(*alpha as i128);
        let af = a.mod_q_form();
        let bf = bb.mod_q_form();
        if af.is_empty() || bf.is_empty() {
            continue;
        }
        if a.is_const_symbolic() {
            let a_const_fr = af.iter().map(|&(_, c)| c).sum::<Fr>();
            let s = alpha_fr * a_const_fr;
            for (w, c) in bf {
                rhs_q.push((w, -(s * c)));
            }
        } else if bb.is_const_symbolic() {
            let b_const_fr = bf.iter().map(|&(_, c)| c).sum::<Fr>();
            let s = alpha_fr * b_const_fr;
            for (w, c) in af {
                rhs_q.push((w, -(s * c)));
            }
        } else {
            let lf: Vec<(usize, Fr)> = af.into_iter().map(|(w, c)| (w, alpha_fr * c)).collect();
            g_q.add_product(lf, bf);
        }
    }

    for (beta, c) in lins {
        let neg_beta = -i128_to_fr(*beta as i128);
        for (w, coeff) in c.mod_q_form() {
            rhs_q.push((w, neg_beta * coeff));
        }
    }

    if let Some(ref rv) = r_var_opt {
        rhs_q.extend(rv.full_form());
    } else {
        let r_mod_q = fq_mod_q(const_rhs);
        if !r_mod_q.is_zero() {
            rhs_q.push((0, r_mod_q));
        }
    }

    let p_mod_q = bn254_p_mod_q();
    let mut two_90_pow = Fr::one();
    for bits in &kb_bits {
        let scale = two_90_pow * p_mod_q;
        for (w, c) in limb_bits_form(bits) {
            rhs_q.push((w, c * scale));
        }
        two_90_pow *= two_90_fr;
    }

    if has_k_bias {
        let k_bias_mod_q = Fr::from(2u64).pow([k_bias_bits as u64]);
        rhs_q.push((0, -(k_bias_mod_q * p_mod_q)));
    }

    g_q.linear = compact_form(rhs_q);
    b.push_gate(g_q);

    r_var_opt
}

// ---------------------------------------------------------------------------
// Symbolic Fq2, G2, and Fq12 operations
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SymFq2 {
    c0: SymFq,
    c1: SymFq,
}

impl SymFq2 {
    fn from_const(v: Fq2) -> Self {
        Self {
            c0: SymFq::from_const(v.c0),
            c1: SymFq::from_const(v.c1),
        }
    }
    fn alloc(b: &mut BooleanRelationBuilder, v: Fq2) -> Self {
        Self {
            c0: SymFq::from_var(Fq90Var::alloc(b, v.c0)),
            c1: SymFq::from_var(Fq90Var::alloc(b, v.c1)),
        }
    }
    fn value(&self) -> Fq2 {
        Fq2::new(self.c0.fq_val, self.c1.fq_val)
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
    fn scale(&self, k: i64) -> Self {
        Self {
            c0: self.c0.scale(k),
            c1: self.c1.scale(k),
        }
    }
    fn conjugate(&self) -> Self {
        Self {
            c0: self.c0.clone(),
            c1: self.c1.neg(),
        }
    }
    fn mul_fused(b: &mut BooleanRelationBuilder, a: &Self, y: &Self) -> Self {
        let r0 = enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c0.clone()),
                (-1, a.c1.clone(), y.c1.clone()),
            ],
            &[],
            Fq::zero(),
            true,
        )
        .unwrap();
        let r1 = enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c1.clone()),
                (1, a.c1.clone(), y.c0.clone()),
            ],
            &[],
            Fq::zero(),
            true,
        )
        .unwrap();
        Self {
            c0: SymFq::from_var(r0),
            c1: SymFq::from_var(r1),
        }
    }
    fn enforce_mul_plus_lin_zero(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, lin: &Self) {
        enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c0.clone()),
                (-1, a.c1.clone(), y.c1.clone()),
            ],
            &[(1, lin.c0.clone())],
            Fq::zero(),
            false,
        );
        enforce_fq_bilinear_eq(
            b,
            &[
                (1, a.c0.clone(), y.c1.clone()),
                (1, a.c1.clone(), y.c0.clone()),
            ],
            &[(1, lin.c1.clone())],
            Fq::zero(),
            false,
        );
    }
}

#[derive(Clone, Debug)]
struct SymG1 {
    x: SymFq,
    y: SymFq,
}

#[derive(Clone, Debug)]
struct SymG2 {
    x: SymFq2,
    y: SymFq2,
    value: G2Affine,
}

impl SymG1 {
    fn neg(&self) -> Self {
        Self {
            x: self.x.clone(),
            y: self.y.neg(),
        }
    }
}

impl SymG2 {
    fn neg(&self) -> Self {
        Self {
            x: self.x.clone(),
            y: self.y.neg(),
            value: -self.value,
        }
    }
}

fn fused_g2_double_and_eval_at_g1(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    a: &SymG1,
) -> (SymG2, SymFq12) {
    let (t2, lam) = fused_g2_double_slope(b, t);
    let line = fused_line_034(b, &lam, &t.x, &t.y, a);
    (t2, line)
}

/// Affine doubling `T -> 2T` on BN254 `G2`, returning `2T` and the tangent slope.
fn fused_g2_double_slope(b: &mut BooleanRelationBuilder, t: &SymG2) -> (SymG2, SymFq2) {
    let (t2_val, line_val) = affine_double_g2(t.value);
    let lam = SymFq2::alloc(b, line_val.lambda);
    let x3 = SymFq2::alloc(b, t2_val.x);
    let y3 = SymFq2::alloc(b, t2_val.y);

    enforce_fq_bilinear_eq(
        b,
        &[
            (2, t.y.c0.clone(), lam.c0.clone()),
            (-2, t.y.c1.clone(), lam.c1.clone()),
            (-3, t.x.c0.clone(), t.x.c0.clone()),
            (3, t.x.c1.clone(), t.x.c1.clone()),
        ],
        &[],
        Fq::zero(),
        false,
    );
    enforce_fq_bilinear_eq(
        b,
        &[
            (2, t.y.c0.clone(), lam.c1.clone()),
            (2, t.y.c1.clone(), lam.c0.clone()),
            (-6, t.x.c0.clone(), t.x.c1.clone()),
        ],
        &[],
        Fq::zero(),
        false,
    );

    let rhs_x = t.x.scale(-2).sub(&x3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &lam, &rhs_x);

    let dx = t.x.sub(&x3);
    let neg_y_sum = t.y.neg().sub(&y3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx, &neg_y_sum);

    (
        SymG2 {
            x: x3,
            y: y3,
            value: t2_val,
        },
        lam,
    )
}

/// The line with slope `lam` through `(x, y)` on the twist, evaluated at `A` as the
/// sparse `034` element `y_A + (-lam * x_A) w + (lam * x - y) w^3`.
fn fused_line_034(
    b: &mut BooleanRelationBuilder,
    lam: &SymFq2,
    x: &SymFq2,
    y: &SymFq2,
    a: &SymG1,
) -> SymFq12 {
    let neg_lam_xa0 = enforce_fq_bilinear_eq(
        b,
        &[(-1, lam.c0.clone(), a.x.clone())],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_lam_xa1 = enforce_fq_bilinear_eq(
        b,
        &[(-1, lam.c1.clone(), a.x.clone())],
        &[],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_mu0 = enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam.c0.clone(), x.c0.clone()),
            (-1, lam.c1.clone(), x.c1.clone()),
        ],
        &[(-1, y.c0.clone())],
        Fq::zero(),
        true,
    )
    .unwrap();
    let neg_mu1 = enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam.c0.clone(), x.c1.clone()),
            (1, lam.c1.clone(), x.c0.clone()),
        ],
        &[(-1, y.c1.clone())],
        Fq::zero(),
        true,
    )
    .unwrap();

    SymFq12::from_sparse_034(
        a.y.clone(),
        SymFq2 {
            c0: SymFq::from_var(neg_lam_xa0),
            c1: SymFq::from_var(neg_lam_xa1),
        },
        SymFq2 {
            c0: SymFq::from_var(neg_mu0),
            c1: SymFq::from_var(neg_mu1),
        },
    )
}

fn fused_g2_double_and_add_no_y2(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    q: &SymG2,
    a: &SymG1,
) -> (SymG2, SymFq12, SymFq12) {
    let (t3, lam1, lam2) = fused_g2_double_and_add_no_y2_slopes(b, t, q);
    let line_dbl = fused_line_034(b, &lam1, &t.x, &t.y, a);
    let line_add = fused_line_034(b, &lam2, &q.x, &q.y, a);
    (t3, line_dbl, line_add)
}

/// Affine double-and-add `T -> 2T + Q` on BN254 `G2` eliminating `y2` and its 2 CRT checks,
/// returning `2T + Q`, the tangent slope at `T` and the slope of the line through `2T`
/// and `Q`.
///
/// Using `y2 = lam1 * (x_T - x2) - y_T`, the addition slope check `lam2 * (x_Q - x2) = y_Q - y2`
/// becomes `lam2 * (x_Q - x2) + lam1 * (x_T - x2) - (y_T + y_Q) == 0`, while `y3` is
/// computed directly from `Q = (x_Q, y_Q)` on the same line:
/// `lam2 * (x_Q - x3) - (y_Q + y3) == 0`. The addition line is evaluated through `Q`.
fn fused_g2_double_and_add_no_y2_slopes(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    q: &SymG2,
) -> (SymG2, SymFq2, SymFq2) {
    let (t2_val, line_dbl_val) = affine_double_g2(t.value);
    let (t3_val, line_add_val) = affine_add_g2(t2_val, q.value);

    let lam1 = SymFq2::alloc(b, line_dbl_val.lambda);
    let x2 = SymFq2::alloc(b, t2_val.x);
    let lam2 = SymFq2::alloc(b, line_add_val.lambda);
    let x3 = SymFq2::alloc(b, t3_val.x);
    let y3 = SymFq2::alloc(b, t3_val.y);

    // 1. Doubling slope: 2 * t.y * lam1 - 3 * t.x^2 == 0
    enforce_fq_bilinear_eq(
        b,
        &[
            (2, t.y.c0.clone(), lam1.c0.clone()),
            (-2, t.y.c1.clone(), lam1.c1.clone()),
            (-3, t.x.c0.clone(), t.x.c0.clone()),
            (3, t.x.c1.clone(), t.x.c1.clone()),
        ],
        &[],
        Fq::zero(),
        false,
    );
    enforce_fq_bilinear_eq(
        b,
        &[
            (2, t.y.c0.clone(), lam1.c1.clone()),
            (2, t.y.c1.clone(), lam1.c0.clone()),
            (-6, t.x.c0.clone(), t.x.c1.clone()),
        ],
        &[],
        Fq::zero(),
        false,
    );

    // 2. Doubling x2: lam1^2 - 2 * t.x - x2 == 0
    let rhs_x2 = t.x.scale(-2).sub(&x2);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam1, &lam1, &rhs_x2);

    // 3. Combined addition slope (eliminating y2):
    //    lam2 * (q.x - x2) + lam1 * (t.x - x2) - (t.y + q.y) == 0
    let dx_qx2 = q.x.sub(&x2);
    let dx_tx2 = t.x.sub(&x2);
    let neg_y_tq = t.y.neg().sub(&q.y);
    enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam2.c0.clone(), dx_qx2.c0.clone()),
            (-1, lam2.c1.clone(), dx_qx2.c1.clone()),
            (1, lam1.c0.clone(), dx_tx2.c0.clone()),
            (-1, lam1.c1.clone(), dx_tx2.c1.clone()),
        ],
        &[(1, neg_y_tq.c0)],
        Fq::zero(),
        false,
    );
    enforce_fq_bilinear_eq(
        b,
        &[
            (1, lam2.c0.clone(), dx_qx2.c1),
            (1, lam2.c1.clone(), dx_qx2.c0),
            (1, lam1.c0.clone(), dx_tx2.c1),
            (1, lam1.c1.clone(), dx_tx2.c0),
        ],
        &[(1, neg_y_tq.c1)],
        Fq::zero(),
        false,
    );

    // 4. Addition x3 and y3 via Q:
    let neg_x_sum = x2.neg().sub(&q.x).sub(&x3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam2, &lam2, &neg_x_sum);

    let dx_qx3 = q.x.sub(&x3);
    let neg_y_qy3 = q.y.neg().sub(&y3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam2, &dx_qx3, &neg_y_qy3);

    (
        SymG2 {
            x: x3,
            y: y3,
            value: t3_val,
        },
        lam1,
        lam2,
    )
}

fn fused_g2_add_with_target_and_eval_at_g1(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    q: &SymG2,
    target: &SymG2,
    a: &SymG1,
) -> SymFq12 {
    let lam = fused_g2_add_with_target_slope(b, t, q, target);
    fused_line_034(b, &lam, &t.x, &t.y, a)
}

/// Enforce `T + Q == target` on BN254 `G2`, returning the slope of the line through `T`
/// and `Q`.
fn fused_g2_add_with_target_slope(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    q: &SymG2,
    target: &SymG2,
) -> SymFq2 {
    let (_t3_val, line_val) = affine_add_g2(t.value, q.value);
    let lam = SymFq2::alloc(b, line_val.lambda);

    let dx_qt = q.x.sub(&t.x);
    let neg_dy_qt = t.y.sub(&q.y);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx_qt, &neg_dy_qt);

    let neg_x_sum = t.x.neg().sub(&q.x).sub(&target.x);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &lam, &neg_x_sum);

    let dx = t.x.sub(&target.x);
    let neg_y_sum = t.y.neg().sub(&target.y);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx, &neg_y_sum);

    lam
}

fn fused_g2_add_and_eval_at_g1(
    b: &mut BooleanRelationBuilder,
    t: &SymG2,
    q: &SymG2,
    a: &SymG1,
) -> (SymG2, SymFq12) {
    let (t3, lam) = fused_g2_add_slope(b, t, q);
    let line = fused_line_034(b, &lam, &t.x, &t.y, a);
    (t3, line)
}

/// Affine addition `T + Q` on BN254 `G2`, returning the sum and the slope of the line
/// through `T` and `Q`.
fn fused_g2_add_slope(b: &mut BooleanRelationBuilder, t: &SymG2, q: &SymG2) -> (SymG2, SymFq2) {
    let (t3_val, line_val) = affine_add_g2(t.value, q.value);
    let lam = SymFq2::alloc(b, line_val.lambda);
    let x3 = SymFq2::alloc(b, t3_val.x);
    let y3 = SymFq2::alloc(b, t3_val.y);

    let dx_qt = q.x.sub(&t.x);
    let neg_dy_qt = t.y.sub(&q.y);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx_qt, &neg_dy_qt);

    let neg_x_sum = t.x.neg().sub(&q.x).sub(&x3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &lam, &neg_x_sum);

    let dx = t.x.sub(&x3);
    let neg_y_sum = t.y.neg().sub(&y3);
    SymFq2::enforce_mul_plus_lin_zero(b, &lam, &dx, &neg_y_sum);

    (
        SymG2 {
            x: x3,
            y: y3,
            value: t3_val,
        },
        lam,
    )
}

fn fused_eval_const_line_at_g1(
    b: &mut BooleanRelationBuilder,
    line: &AffineLine,
    p: &SymG1,
) -> SymFq12 {
    let neg_lam = -line.lambda;
    let neg_mu = -line.mu;
    let l0 = enforce_fq_const_lin_bits(
        b,
        &[(neg_lam.c0, p.x.clone())],
        Fq::zero(),
        Fq::zero(),
        true,
    )
    .unwrap();
    let l1 = enforce_fq_const_lin_bits(
        b,
        &[(neg_lam.c1, p.x.clone())],
        Fq::zero(),
        Fq::zero(),
        true,
    )
    .unwrap();
    SymFq12::from_sparse_034(
        p.y.clone(),
        SymFq2 { c0: l0, c1: l1 },
        SymFq2::from_const(neg_mu),
    )
}

// ---------------------------------------------------------------------------
// Lines scaled by Fq2 for the compact reciprocal layout
// ---------------------------------------------------------------------------

/// Per-proof variables of the compact layout's lines.
///
/// Multiplying a line by a nonzero element of `Fq2` leaves the pairing check unchanged:
/// `Fq2^*` lies in `Fq6^*`, which the final exponentiation `(p^12 - 1) / r` sends to 1 since
/// `p^6 - 1` divides it. Such elements are also cubes and `r`-th powers in `Fq12^*`, so the
/// residue `c` still exists. `B`'s lines are divided by `x_A`, which is nonzero because 3 is
/// not a square modulo `p`, making their `w` coefficient `-lambda` itself. `delta`'s lines
/// are divided by `-lambda_delta * y_P` at `P = -C`, making theirs `x_P / y_P`. Then a
/// line costs 2 stored coordinates instead of 4, and a line pair 6 stored coordinates and
/// 4 constant-linear ones instead of 10 stored.
struct ScaledLineFrame {
    x_a: SymFq,
    inv_x_a: Fq,
    y_a_div_x_a: SymFq,
    x_p_div_y_p: SymFq,
    inv_y_p: SymFq,
    /// `(y_A / x_A) * (x_P / y_P)`
    u_x: SymFq,
    /// `(y_A / x_A) / y_P`
    u_inv: SymFq,
}

/// `B`'s line divided by `x_A`: `y_A / x_A + (-lambda) w + c w^3` with
/// `c * x_A = lambda * x_T - y_T`.
struct ScaledLine {
    neg_lam: SymFq2,
    c: SymFq2,
}

/// A constant line `(lambda, mu)` at `P` divided by `-lambda * y_P`:
/// `alpha + (x_P / y_P) w + c w^3` with `alpha = -1 / lambda` and `c = kappa / y_P`,
/// `kappa = mu / lambda`.
struct ScaledDeltaLine {
    alpha: Fq2,
    kappa: Fq2,
    c: SymFq2,
}

fn scaled_delta_consts(line: &AffineLine) -> Result<(Fq2, Fq2)> {
    let inv_lam = line
        .lambda
        .inverse()
        .ok_or_else(|| PraxisError::InvalidWitness("delta line has zero slope".into()))?;
    Ok((-inv_lam, line.mu * inv_lam))
}

fn scale_fq12(x: Fq12, s: Fq2) -> Fq12 {
    x * Fq12::new(Fq6::new(s, Fq2::zero(), Fq2::zero()), Fq6::zero())
}

impl ScaledLineFrame {
    fn alloc(b: &mut BooleanRelationBuilder, a: &SymG1, p: &SymG1) -> Result<Self> {
        let inv_x_a =
            a.x.fq_val
                .inverse()
                .ok_or_else(|| PraxisError::InvalidWitness("A has x = 0".into()))?;
        let inv_y_p_val =
            p.y.fq_val
                .inverse()
                .ok_or_else(|| PraxisError::InvalidWitness("C has y = 0".into()))?;

        let y_a_div_x_a = SymFq::from_var(Fq90Var::alloc(b, a.y.fq_val * inv_x_a));
        enforce_fq_bilinear_eq(
            b,
            &[(1, y_a_div_x_a.clone(), a.x.clone())],
            &[(-1, a.y.clone())],
            Fq::zero(),
            false,
        );
        let x_p_div_y_p = SymFq::from_var(Fq90Var::alloc(b, p.x.fq_val * inv_y_p_val));
        enforce_fq_bilinear_eq(
            b,
            &[(1, x_p_div_y_p.clone(), p.y.clone())],
            &[(-1, p.x.clone())],
            Fq::zero(),
            false,
        );
        let inv_y_p = SymFq::from_var(Fq90Var::alloc(b, inv_y_p_val));
        enforce_fq_bilinear_eq(
            b,
            &[(1, inv_y_p.clone(), p.y.clone())],
            &[],
            Fq::one(),
            false,
        );
        let u_x = enforce_fq_bilinear_eq(
            b,
            &[(1, y_a_div_x_a.clone(), x_p_div_y_p.clone())],
            &[],
            Fq::zero(),
            true,
        )
        .unwrap();
        let u_inv = enforce_fq_bilinear_eq(
            b,
            &[(1, y_a_div_x_a.clone(), inv_y_p.clone())],
            &[],
            Fq::zero(),
            true,
        )
        .unwrap();

        Ok(Self {
            x_a: a.x.clone(),
            inv_x_a,
            y_a_div_x_a,
            x_p_div_y_p,
            inv_y_p,
            u_x: SymFq::from_var(u_x),
            u_inv: SymFq::from_var(u_inv),
        })
    }

    /// `B`'s line with slope `lam` through `(x, y)`.
    fn line(
        &self,
        b: &mut BooleanRelationBuilder,
        lam: &SymFq2,
        x: &SymFq2,
        y: &SymFq2,
    ) -> ScaledLine {
        let c_val = (lam.value() * x.value() - y.value()) * Fq2::new(self.inv_x_a, Fq::zero());
        let c = SymFq2::alloc(b, c_val);
        enforce_fq_bilinear_eq(
            b,
            &[
                (1, c.c0.clone(), self.x_a.clone()),
                (-1, lam.c0.clone(), x.c0.clone()),
                (1, lam.c1.clone(), x.c1.clone()),
            ],
            &[(1, y.c0.clone())],
            Fq::zero(),
            false,
        );
        enforce_fq_bilinear_eq(
            b,
            &[
                (1, c.c1.clone(), self.x_a.clone()),
                (-1, lam.c0.clone(), x.c1.clone()),
                (-1, lam.c1.clone(), x.c0.clone()),
            ],
            &[(1, y.c1.clone())],
            Fq::zero(),
            false,
        );
        ScaledLine {
            neg_lam: lam.neg(),
            c,
        }
    }

    fn delta_line(
        &self,
        b: &mut BooleanRelationBuilder,
        line: &AffineLine,
    ) -> Result<ScaledDeltaLine> {
        let (alpha, kappa) = scaled_delta_consts(line)?;
        let mut coord = |k: Fq| {
            enforce_fq_const_lin_bits(
                b,
                &[(k, self.inv_y_p.clone())],
                Fq::zero(),
                Fq::zero(),
                true,
            )
            .unwrap()
        };
        let c = SymFq2 {
            c0: coord(kappa.c0),
            c1: coord(kappa.c1),
        };
        Ok(ScaledDeltaLine { alpha, kappa, c })
    }

    /// `(s + n w + c w^3) * (alpha + t w + d w^3)` for `s = y_A / x_A`, `n = -lambda` and
    /// `t = x_P / y_P`, with `w^6 = 9 + u`: the `w^0`, `w^2` and `w^4` coordinates
    /// `s alpha + (9 + u) c d`, `n t` and `n d + t c` are stored, while the `w` and `w^3`
    /// coordinates `s t + alpha n` and `kappa s / y_P + alpha c` are constant-linear in
    /// stored values.
    fn pair(&self, b: &mut BooleanRelationBuilder, l: &ScaledLine, d: &ScaledDeltaLine) -> SymFq12 {
        let u = &self.y_a_div_x_a;
        let x = &self.x_p_div_y_p;
        let (n0, n1) = (&l.neg_lam.c0, &l.neg_lam.c1);
        let (c0, c1) = (&l.c.c0, &l.c.c1);
        let (d0, d1) = (&d.c.c0, &d.c.c1);
        let (a0, a1) = (d.alpha.c0, d.alpha.c1);
        let mut stored = |prods: &[(i64, &SymFq, &SymFq)]| {
            let prods: Vec<_> = prods
                .iter()
                .map(|&(k, p, q)| (k, p.clone(), q.clone()))
                .collect();
            SymFq::from_var(enforce_fq_bilinear_eq(b, &prods, &[], Fq::zero(), true).unwrap())
        };
        let a0_sym = SymFq::from_const(a0);
        let a1_sym = SymFq::from_const(a1);
        let e0_0 = stored(&[
            (1, &a0_sym, u),
            (9, c0, d0),
            (-9, c1, d1),
            (-1, c0, d1),
            (-1, c1, d0),
        ]);
        let e0_1 = stored(&[
            (1, &a1_sym, u),
            (1, c0, d0),
            (-1, c1, d1),
            (9, c0, d1),
            (9, c1, d0),
        ]);
        let e2_0 = stored(&[(1, n0, x)]);
        let e2_1 = stored(&[(1, n1, x)]);
        let e4_0 = stored(&[(1, n0, d0), (-1, n1, d1), (1, x, c0)]);
        let e4_1 = stored(&[(1, n0, d1), (1, n1, d0), (1, x, c1)]);

        let mut linear = |terms: &[(Fq, &SymFq)]| {
            let terms: Vec<_> = terms.iter().map(|&(k, v)| (k, v.clone())).collect();
            enforce_fq_const_lin_bits(b, &terms, Fq::zero(), Fq::zero(), true).unwrap()
        };
        let e1_0 = linear(&[(Fq::one(), &self.u_x), (a0, n0), (-a1, n1)]);
        let e1_1 = linear(&[(a0, n1), (a1, n0)]);
        let e3_0 = linear(&[(d.kappa.c0, &self.u_inv), (a0, c0), (-a1, c1)]);
        let e3_1 = linear(&[(d.kappa.c1, &self.u_inv), (a0, c1), (a1, c0)]);

        let out = SymFq12 {
            c: [
                e0_0,
                e0_1,
                e2_0,
                e2_1,
                e4_0,
                e4_1,
                e1_0,
                e1_1,
                e3_0,
                e3_1,
                SymFq::zero(),
                SymFq::zero(),
            ],
        };
        debug_assert_eq!(out.fq12_val(), {
            let line = Fq12::new(
                Fq6::new(Fq2::new(u.fq_val, Fq::zero()), Fq2::zero(), Fq2::zero()),
                Fq6::new(l.neg_lam.value(), l.c.value(), Fq2::zero()),
            );
            let delta = Fq12::new(
                Fq6::new(d.alpha, Fq2::zero(), Fq2::zero()),
                Fq6::new(Fq2::new(x.fq_val, Fq::zero()), d.c.value(), Fq2::zero()),
            );
            line * delta
        });
        out
    }
}

// ---------------------------------------------------------------------------
// Exact Fq12 multiplication structure derived directly from `ark_bn254::Fq12`
// ---------------------------------------------------------------------------

fn fq12_to_coords(x: Fq12) -> [Fq; 12] {
    [
        x.c0.c0.c0, x.c0.c0.c1, x.c0.c1.c0, x.c0.c1.c1, x.c0.c2.c0, x.c0.c2.c1, x.c1.c0.c0,
        x.c1.c0.c1, x.c1.c1.c0, x.c1.c1.c1, x.c1.c2.c0, x.c1.c2.c1,
    ]
}

fn fq12_from_coords(c: [Fq; 12]) -> Fq12 {
    Fq12::new(
        Fq6::new(
            Fq2::new(c[0], c[1]),
            Fq2::new(c[2], c[3]),
            Fq2::new(c[4], c[5]),
        ),
        Fq6::new(
            Fq2::new(c[6], c[7]),
            Fq2::new(c[8], c[9]),
            Fq2::new(c[10], c[11]),
        ),
    )
}

fn fq_to_small_i64(x: Fq) -> i64 {
    if x.is_zero() {
        return 0;
    }
    for v in 1..=20i64 {
        if x == Fq::from(v as u64) {
            return v;
        }
        if x == -Fq::from(v as u64) {
            return -v;
        }
    }
    panic!("unexpected non-small basis product entry in Fq12 multiplication table");
}

fn fq12_mul_table() -> &'static [Vec<(i64, usize, usize)>; 12] {
    static TABLE: OnceLock<[Vec<(i64, usize, usize)>; 12]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut basis = [Fq12::zero(); 12];
        for i in 0..12 {
            let mut c = [Fq::zero(); 12];
            c[i] = Fq::one();
            basis[i] = fq12_from_coords(c);
        }
        let mut out: [Vec<(i64, usize, usize)>; 12] = std::array::from_fn(|_| Vec::new());
        for (u, &bu) in basis.iter().enumerate() {
            for (v, &bv) in basis.iter().enumerate() {
                let prod = fq12_to_coords(bu * bv);
                for (k, &pk) in prod.iter().enumerate() {
                    let alpha = fq_to_small_i64(pk);
                    if alpha != 0 {
                        out[k].push((alpha, u, v));
                    }
                }
            }
        }
        out
    })
}

#[derive(Clone, Debug)]
struct SymFq12 {
    c: [SymFq; 12],
}

impl SymFq12 {
    fn alloc(b: &mut BooleanRelationBuilder, val: Fq12) -> Self {
        let coords = fq12_to_coords(val);
        Self {
            c: std::array::from_fn(|i| SymFq::from_var(Fq90Var::alloc(b, coords[i]))),
        }
    }

    fn from_sparse_034(y_p: SymFq, d0: SymFq2, d1: SymFq2) -> Self {
        Self {
            c: [
                y_p,
                SymFq::zero(),
                SymFq::zero(),
                SymFq::zero(),
                SymFq::zero(),
                SymFq::zero(),
                d0.c0,
                d0.c1,
                d1.c0,
                d1.c1,
                SymFq::zero(),
                SymFq::zero(),
            ],
        }
    }

    /// Fused `Fq12 * Fq12` automatically skipping identically zero output coordinates
    /// (e.g., `034 × 034` sparse line pairing automatically emits only **10** CRT reductions
    /// instead of 12, saving 2 reductions per Miller loop step!).
    fn mul_fused(b: &mut BooleanRelationBuilder, a: &Self, y: &Self) -> Self {
        let table = fq12_mul_table();
        let out = std::array::from_fn(|k| {
            let mut prods = Vec::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || y.c[v].is_zero_symbolic() {
                    continue;
                }
                prods.push((alpha, a.c[u].clone(), y.c[v].clone()));
            }
            if prods.is_empty() {
                return SymFq::zero();
            }
            let r = enforce_fq_bilinear_eq(b, &prods, &[], Fq::zero(), true).unwrap();
            SymFq::from_var(r)
        });
        Self { c: out }
    }

    fn square_fused(b: &mut BooleanRelationBuilder, a: &Self) -> Self {
        let table = fq12_mul_table();
        let out = std::array::from_fn(|k| {
            let mut pairs: std::collections::BTreeMap<(usize, usize), i64> =
                std::collections::BTreeMap::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || a.c[v].is_zero_symbolic() {
                    continue;
                }
                let key = if u <= v { (u, v) } else { (v, u) };
                *pairs.entry(key).or_insert(0) += alpha;
            }
            let mut prods = Vec::new();
            for ((u, v), coeff) in pairs {
                if coeff != 0 {
                    prods.push((coeff, a.c[u].clone(), a.c[v].clone()));
                }
            }
            if prods.is_empty() {
                return SymFq::zero();
            }
            let r = enforce_fq_bilinear_eq(b, &prods, &[], Fq::zero(), true).unwrap();
            SymFq::from_var(r)
        });
        Self { c: out }
    }

    fn fq12_val(&self) -> Fq12 {
        fq12_from_coords(std::array::from_fn(|i| self.c[i].fq_val))
    }

    // Callers establish that at least one operand is nonzero, making the quotient unique.
    fn quotient(
        b: &mut BooleanRelationBuilder,
        numerator: &Self,
        denominator: &Self,
    ) -> Result<Self> {
        let inverse = denominator
            .fq12_val()
            .inverse()
            .ok_or_else(|| PraxisError::InvalidWitness("zero divisor in Miller loop".into()))?;
        let out = Self::alloc(b, numerator.fq12_val() * inverse);
        Self::enforce_mul_eq_lin(b, &out, denominator, numerator);
        Ok(out)
    }

    // h' * line = h². Both layouts start h at c and make c a unit, so this equation
    // also forces both h' and line to be units at every doubling.
    fn square_div_line(b: &mut BooleanRelationBuilder, h: &Self, line: &Self) -> Result<Self> {
        Self::product_div(b, h, h, line)
    }

    // out * denominator = a * y without storing a * y. Callers make one side a unit,
    // which makes the other side one too and the quotient unique.
    fn product_div(
        b: &mut BooleanRelationBuilder,
        a: &Self,
        y: &Self,
        denominator: &Self,
    ) -> Result<Self> {
        let inverse = denominator.fq12_val().inverse().ok_or_else(|| {
            PraxisError::InvalidWitness("zero divisor in reciprocal Miller loop".into())
        })?;
        let out = Self::alloc(b, a.fq12_val() * y.fq12_val() * inverse);
        Self::enforce_mul_eq_mul(b, &out, denominator, a, y);
        Ok(out)
    }

    fn inverse(b: &mut BooleanRelationBuilder, a: &Self) -> Result<Self> {
        let value = a.fq12_val().inverse().ok_or_else(|| {
            PraxisError::InvalidWitness("zero divisor in reciprocal Miller loop".into())
        })?;
        let out = Self::alloc(b, value);
        Self::enforce_mul_eq_const(b, &out, a, Fq12::one());
        Ok(out)
    }

    fn enforce_mul_eq_const(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, target: Fq12) {
        let table = fq12_mul_table();
        let target_c = fq12_to_coords(target);
        for (k, &tk) in target_c.iter().enumerate() {
            let mut prods = Vec::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || y.c[v].is_zero_symbolic() {
                    continue;
                }
                prods.push((alpha, a.c[u].clone(), y.c[v].clone()));
            }
            enforce_fq_bilinear_eq(b, &prods, &[], tk, false);
        }
    }

    fn enforce_mul_eq_lin(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, rhs: &Self) {
        let table = fq12_mul_table();
        for (k, row) in table.iter().enumerate() {
            let mut prods = Vec::new();
            for &(alpha, u, v) in row {
                if a.c[u].is_zero_symbolic() || y.c[v].is_zero_symbolic() {
                    continue;
                }
                prods.push((alpha, a.c[u].clone(), y.c[v].clone()));
            }
            let lins = if rhs.c[k].is_zero_symbolic() {
                Vec::new()
            } else {
                vec![(-1, rhs.c[k].clone())]
            };
            enforce_fq_bilinear_eq(b, &prods, &lins, Fq::zero(), false);
        }
    }

    fn enforce_mul_eq_mul(
        b: &mut BooleanRelationBuilder,
        a1: &Self,
        b1: &Self,
        a2: &Self,
        b2: &Self,
    ) {
        let table = fq12_mul_table();
        for row in table {
            let mut prods = Vec::new();
            for &(alpha, u, v) in row {
                if !a1.c[u].is_zero_symbolic() && !b1.c[v].is_zero_symbolic() {
                    prods.push((alpha, a1.c[u].clone(), b1.c[v].clone()));
                }
                if !a2.c[u].is_zero_symbolic() && !b2.c[v].is_zero_symbolic() {
                    prods.push((-alpha, a2.c[u].clone(), b2.c[v].clone()));
                }
            }
            enforce_fq_bilinear_eq(b, &prods, &[], Fq::zero(), false);
        }
    }

    fn frobenius_fused(b: &mut BooleanRelationBuilder, a: &Self, power: usize) -> Self {
        let mut mat = [[Fq::zero(); 12]; 12];
        for u in 0..12 {
            let mut c = [Fq::zero(); 12];
            c[u] = Fq::one();
            let mut e = fq12_from_coords(c);
            e.frobenius_map_in_place(power);
            let res = fq12_to_coords(e);
            for k in 0..12 {
                mat[k][u] = res[k];
            }
        }
        let out = std::array::from_fn(|k| {
            let mut terms = Vec::new();
            for (u, &m) in mat[k].iter().enumerate() {
                if m.is_zero() || a.c[u].is_zero_symbolic() {
                    continue;
                }
                terms.push((m, a.c[u].clone()));
            }
            if terms.is_empty() {
                return SymFq::zero();
            }
            if terms.len() == 1 {
                if terms[0].0 == Fq::one() {
                    return terms[0].1.clone();
                }
                if terms[0].0 == -Fq::one() {
                    return terms[0].1.neg();
                }
            }
            enforce_fq_const_lin_bits(b, &terms, Fq::zero(), Fq::zero(), true).unwrap()
        });
        Self { c: out }
    }
}

fn bn254_p_minus_1_div(d: u64) -> [u64; 4] {
    let mut p_m1 = <Fq as PrimeField>::MODULUS.0;
    p_m1[0] -= 1;
    let mut out = [0u64; 4];
    let mut rem = 0u128;
    for i in (0..4).rev() {
        let cur = (rem << 64) | (p_m1[i] as u128);
        out[i] = (cur / (d as u128)) as u64;
        rem = cur % (d as u128);
    }
    debug_assert_eq!(rem, 0);
    out
}

fn bn254_p2_minus_1_div(d: u64) -> [u64; 8] {
    let p = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
    let p2_m1 = p.mul(&p).sub(&BigU::from_u128(1));
    let mut out = [0u64; 8];
    let mut rem = 0u128;
    for i in (0..8).rev() {
        let limb = *p2_m1.0.get(i).unwrap_or(&0) as u128;
        let cur = (rem << 64) | limb;
        out[i] = (cur / (d as u128)) as u64;
        rem = cur % (d as u128);
    }
    debug_assert_eq!(rem, 0);
    out
}

fn fused_g2_frobenius_p(b: &mut BooleanRelationBuilder, q: &SymG2) -> SymG2 {
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let cx = xi.pow(bn254_p_minus_1_div(3));
    let cy = xi.pow(bn254_p_minus_1_div(2));
    let x_conj = q.x.conjugate();
    let y_conj = q.y.conjugate();
    let x_out = SymFq2 {
        c0: enforce_fq_const_lin_bits(
            b,
            &[(cx.c0, x_conj.c0.clone()), (-cx.c1, x_conj.c1.clone())],
            Fq::zero(),
            Fq::zero(),
            true,
        )
        .unwrap(),
        c1: enforce_fq_const_lin_bits(
            b,
            &[(cx.c1, x_conj.c0), (cx.c0, x_conj.c1)],
            Fq::zero(),
            Fq::zero(),
            true,
        )
        .unwrap(),
    };
    let y_out = SymFq2 {
        c0: enforce_fq_const_lin_bits(
            b,
            &[(cy.c0, y_conj.c0.clone()), (-cy.c1, y_conj.c1.clone())],
            Fq::zero(),
            Fq::zero(),
            true,
        )
        .unwrap(),
        c1: enforce_fq_const_lin_bits(
            b,
            &[(cy.c1, y_conj.c0), (cy.c0, y_conj.c1)],
            Fq::zero(),
            Fq::zero(),
            true,
        )
        .unwrap(),
    };
    SymG2 {
        x: x_out,
        y: y_out,
        value: g2_frobenius_p(q.value),
    }
}

fn fused_g2_neg_frobenius_p2(b: &mut BooleanRelationBuilder, q: &SymG2) -> SymG2 {
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let cx2 = xi.pow(bn254_p2_minus_1_div(3));
    let cy2 = xi.pow(bn254_p2_minus_1_div(2));
    debug_assert!(cx2.c1.is_zero(), "xi^((p^2-1)/3) must lie in Fp");
    debug_assert_eq!(cy2, -Fq2::one(), "xi^((p^2-1)/2) must equal -1");

    let x_out = SymFq2 {
        c0: enforce_fq_const_lin_bits(b, &[(cx2.c0, q.x.c0.clone())], Fq::zero(), Fq::zero(), true)
            .unwrap(),
        c1: enforce_fq_const_lin_bits(b, &[(cx2.c0, q.x.c1.clone())], Fq::zero(), Fq::zero(), true)
            .unwrap(),
    };
    SymG2 {
        x: x_out,
        y: q.y.clone(),
        value: g2_neg_frobenius_p2(q.value),
    }
}

/// Compute `-pi_{p^3}(B)` directly from `q1 = pi_p(B)`:
/// since `pi_{p^2}(x, y) = (x * cx2, -y)`, `-pi_{p^3}(x, y) = (q1.x * cx2, q1.y)`.
fn fused_g2_neg_frobenius_p3_from_p(
    b: &mut BooleanRelationBuilder,
    q1: &SymG2,
    b_orig: &SymG2,
) -> SymG2 {
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let cx2 = xi.pow(bn254_p2_minus_1_div(3));
    debug_assert!(cx2.c1.is_zero());

    let x_out = SymFq2 {
        c0: enforce_fq_const_lin_bits(
            b,
            &[(cx2.c0, q1.x.c0.clone())],
            Fq::zero(),
            Fq::zero(),
            true,
        )
        .unwrap(),
        c1: enforce_fq_const_lin_bits(
            b,
            &[(cx2.c0, q1.x.c1.clone())],
            Fq::zero(),
            Fq::zero(),
            true,
        )
        .unwrap(),
    };
    let expected = -g2_frobenius_p(g2_frobenius_p(g2_frobenius_p(b_orig.value)));
    debug_assert_eq!(
        expected,
        G2Affine::new_unchecked(q1.value.x * cx2, q1.value.y)
    );
    SymG2 {
        x: x_out,
        y: q1.y.clone(),
        value: expected,
    }
}

fn fused_select_scaled_w0_pow(
    b: &mut BooleanRelationBuilder,
    k: u8,
    m_const: Fq12,
    w0: Fq12,
) -> SymFq12 {
    let k0 = b.alloc_bit(k == 1);
    let k1 = b.alloc_bit(k == 2);
    let mut g = Gate::empty();
    g.add_product(vec![(k0.0, Fr::one())], vec![(k1.0, Fr::one())]);
    b.push_gate(g);

    let p0 = m_const;
    let p1 = m_const * w0;
    let p2 = m_const * w0.square();
    let c0 = fq12_to_coords(p0);
    let c1 = fq12_to_coords(p1);
    let c2 = fq12_to_coords(p2);
    let selected = fq12_to_coords(match k {
        0 => p0,
        1 => p1,
        2 => p2,
        _ => unreachable!(),
    });

    let out = std::array::from_fn(|idx| {
        let v = Fq90Var::alloc(b, selected[idx]);
        let l0 = fq_to_limbs_90(c0[idx]);
        let l1 = fq_to_limbs_90(c1[idx]);
        let l2 = fq_to_limbs_90(c2[idx]);
        for t in 0..3 {
            let mut gl = Gate::empty();
            let mut lin = v.limb_form(t);
            let f0 = Fr::from(l0[t]);
            let d1 = Fr::from(l1[t]) - f0;
            let d2 = Fr::from(l2[t]) - f0;
            lin.push((0, -f0));
            lin.push((k0.0, -d1));
            lin.push((k1.0, -d2));
            gl.linear = compact_form(lin);
            b.push_gate(gl);
        }
        SymFq::from_var(v)
    });
    SymFq12 { c: out }
}

/// Signed width-4 NAF (`w = 4`) of `6x + 2` from LSB to MSB.
fn bn254_ate_naf4() -> Vec<i8> {
    let mut k = BN254_ATE_LOOP_COUNT;
    let mut naf = Vec::with_capacity(66);
    while k > 0 {
        if k & 1 == 1 {
            let mut d = (k & 15) as i8;
            if d >= 8 {
                d -= 16;
            }
            naf.push(d);
            if d >= 0 {
                k -= d as u128;
            } else {
                k += (-d) as u128;
            }
        } else {
            naf.push(0);
        }
        k >>= 1;
    }
    naf
}

fn fused_enforce_g1_on_curve(b: &mut BooleanRelationBuilder, p: &SymG1) {
    let x2 =
        enforce_fq_bilinear_eq(b, &[(1, p.x.clone(), p.x.clone())], &[], Fq::zero(), true).unwrap();
    let x2_sym = SymFq::from_var(x2);
    enforce_fq_bilinear_eq(
        b,
        &[(1, p.y.clone(), p.y.clone()), (-1, x2_sym, p.x.clone())],
        &[],
        Fq::from(3u64),
        false,
    );
}

fn fused_enforce_g2_on_curve(b: &mut BooleanRelationBuilder, q: &SymG2) {
    let x2 = SymFq2::mul_fused(b, &q.x, &q.x);
    let b_twist = Fq2::from(3u64) * Fq2::new(Fq::from(9u64), Fq::one()).inverse().unwrap();
    enforce_fq_bilinear_eq(
        b,
        &[
            (1, q.y.c0.clone(), q.y.c0.clone()),
            (-1, q.y.c1.clone(), q.y.c1.clone()),
            (-1, x2.c0.clone(), q.x.c0.clone()),
            (1, x2.c1.clone(), q.x.c1.clone()),
        ],
        &[],
        b_twist.c0,
        false,
    );
    enforce_fq_bilinear_eq(
        b,
        &[
            (2, q.y.c0.clone(), q.y.c1.clone()),
            (-1, x2.c0.clone(), q.x.c1.clone()),
            (-1, x2.c1.clone(), q.x.c0.clone()),
        ],
        &[],
        b_twist.c1,
        false,
    );
}

struct Bn254LambdaRootCache {
    inv_lam_div_3_le: Vec<u8>,
    s: u32,
    t_le: Vec<u8>,
    k_mul: u8,
    m_le: Vec<u8>,
    c_gen_init: Fq12,
    zeta3: Fq12,
    zeta3_sq: Fq12,
}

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

fn bn254_lambda_root_cache(w0: Fq12) -> &'static Bn254LambdaRootCache {
    static CACHE: OnceLock<Bn254LambdaRootCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        let p = BigU::from_limbs(&<Fq as PrimeField>::MODULUS.0);
        let r = BigU::from_limbs(&<Fr as PrimeField>::MODULUS.0);
        let p12_m1 = p.pow_u32(12).sub(&BigU::one());
        let (cofac, rem) = p12_m1.div_rem(&r);
        debug_assert!(rem.is_zero());

        let s_ate = BigU::from_u128(BN254_ATE_LOOP_COUNT);
        let p2 = p.mul(&p);
        let p3 = p2.mul(&p);
        let lam = s_ate.add(&p).add(&p3).sub(&p2);
        let (lam_div_3, rem3) = lam.div_rem_u64(3);
        debug_assert_eq!(rem3, 0);
        let inv_lam_div_3_le = BigU::mod_inv(&lam_div_3, &cofac).to_le_bytes();

        let mut s = 0u32;
        let mut t = cofac;
        loop {
            let (q, r3) = t.div_rem_u64(3);
            if r3 == 0 {
                s += 1;
                t = q;
            } else {
                break;
            }
        }
        debug_assert!(s >= 1);
        let t_le = t.to_le_bytes();
        let (_, t_mod3) = t.div_rem_u64(3);
        let (k_mul, m_big) = if t_mod3 == 1 {
            let num = t.add(&t).add(&BigU::one());
            let (q, rem_m) = num.div_rem_u64(3);
            debug_assert_eq!(rem_m, 0);
            (2u8, q)
        } else {
            let num = t.add(&BigU::one());
            let (q, rem_m) = num.div_rem_u64(3);
            debug_assert_eq!(rem_m, 0);
            (1u8, q)
        };
        let m_le = m_big.to_le_bytes();
        let c_gen_init = fq12_pow_le_bytes(w0, &t_le);
        let mut zeta3 = c_gen_init;
        for _ in 0..(s - 1) {
            zeta3 = zeta3.square() * zeta3;
        }
        let zeta3_sq = zeta3.square();
        Bn254LambdaRootCache {
            inv_lam_div_3_le,
            s,
            t_le,
            k_mul,
            m_le,
            c_gen_init,
            zeta3,
            zeta3_sq,
        }
    })
}

fn solve_bn254_lambda_root_w4(f_total: Fq12, w0: Fq12) -> Result<(Fq12, Fq12, u8)> {
    let cache = bn254_lambda_root_cache(w0);
    let w0_pows = [Fq12::one(), w0, w0.square()];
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
        PraxisError::InvalidWitness("no k in {0,1,2} makes f_total_w4 * w0^k a cube".into())
    })?;
    let y = f_total * w0_pows[k as usize];

    let mut r_cur = fq12_pow_le_bytes(y, &cache.m_le);
    let mut b = fq12_pow_le_bytes(y, &cache.t_le);
    if cache.k_mul == 2 {
        b = b.square();
    }
    let mut c_gen = cache.c_gen_init;
    let mut cur_s = cache.s;
    while !b.is_one() {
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
        let mut d = c_gen;
        for _ in 0..(cur_s - i - 1) {
            d = d.square() * d;
        }
        let d_cube = d.square() * d;
        let mut b_top = b;
        for _ in 0..(i - 1) {
            b_top = b_top.square() * b_top;
        }
        if b_top == cache.zeta3 {
            r_cur *= d.square();
            b *= d_cube.square();
        } else if b_top == cache.zeta3_sq {
            r_cur *= d;
            b *= d_cube;
        } else {
            return Err(PraxisError::InvalidWitness(
                "unexpected 3-Sylow order in w=4 cube root".into(),
            ));
        }
        c_gen = d_cube;
        cur_s = i;
    }
    debug_assert_eq!(r_cur.square() * r_cur, y);

    let c = fq12_pow_le_bytes(r_cur, &cache.inv_lam_div_3_le);
    let c_inv = c
        .inverse()
        .ok_or_else(|| PraxisError::InvalidWitness("w=4 residue c is zero".into()))?;
    Ok((c, c_inv, k))
}

enum DeltaW4Step {
    Double(AffineLine),
    DoubleAndAdd(AffineLine, AffineLine),
}

struct DeltaW4Precomp {
    ld_dd: AffineLine,
    ld_2d_d: AffineLine,
    ld_3d_2d: AffineLine,
    ld_5d_2d: AffineLine,
    steps: Vec<DeltaW4Step>,
    frob1_line: AffineLine,
    frob2_line: AffineLine,
}

fn precompute_delta_w4_lines(delta: G2Affine, naf4: &[i8]) -> DeltaW4Precomp {
    let (d2, ld_dd) = affine_double_g2(delta);
    let (d3, ld_2d_d) = affine_add_g2(d2, delta);
    let (d5, ld_3d_2d) = affine_add_g2(d3, d2);
    let (d7, ld_5d_2d) = affine_add_g2(d5, d2);
    let neg_d3 = -d3;
    let neg_d5 = -d5;
    let neg_d7 = -d7;
    let neg_delta = -delta;

    let mut t = delta;
    let mut steps = Vec::with_capacity(naf4.len() - 1);
    for &digit4 in naf4.iter().rev().skip(1) {
        let (t2, l_dbl) = affine_double_g2(t);
        if digit4 == 0 {
            t = t2;
            steps.push(DeltaW4Step::Double(l_dbl));
        } else {
            let q_d = match digit4 {
                3 => d3,
                5 => d5,
                7 => d7,
                -3 => neg_d3,
                -5 => neg_d5,
                -7 => neg_d7,
                1 => delta,
                -1 => neg_delta,
                other => unreachable!("unexpected w=4 NAF digit {other}"),
            };
            let (t3, l_add) = affine_add_g2(t2, q_d);
            t = t3;
            steps.push(DeltaW4Step::DoubleAndAdd(l_dbl, l_add));
        }
    }

    let q1 = g2_frobenius_p(delta);
    let q2 = g2_neg_frobenius_p2(delta);
    let (t_f1, frob1_line) = affine_add_g2(t, q1);
    let (_t_f2, frob2_line) = affine_add_g2(t_f1, q2);

    DeltaW4Precomp {
        ld_dd,
        ld_2d_d,
        ld_3d_2d,
        ld_5d_2d,
        steps,
        frob1_line,
        frob2_line,
    }
}

/// Compile the **complete BN254 Groth16 optimal Ate pairing verifier** into an unpadded
/// Praxis `Relation<Fr>` using 3×88-bit symbolic-limb CRT gates (`mod 2^264` + `mod q`),
/// bit-linear 2-gate `const * var` CRT, `2T + Q` double-and-add, unified `w = 4` NAF for
/// `B`, `delta`, and `c` accumulation (with iteration-0 `c_inv2` reuse),
/// `G2` subgroup enforcement (`t_f2 == -pi_{p^3}(B)`), and fused `034 × 034` sparse line pairing.
pub fn compile_fused_groth16_pairing_verifier(
    pkg: &IronwoodGroth16Package,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    MillerLoopLayout::Forward.compile_bn254(pkg, None)
}

/// Compile the **complete BN254 Groth16 optimal Ate pairing verifier** padded to `params`
/// (e.g. `Params::for_bn254_in_bn254()`), returning `(rel, witness, metrics)` verified with
/// `rel.check_in_shape(params)`.
pub fn compile_fused_groth16_pairing_verifier_in_params(
    pkg: &IronwoodGroth16Package,
    params: &Params,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    MillerLoopLayout::Forward.compile_bn254(pkg, Some(params))
}

impl MillerLoopLayout {
    /// Compile the fused BN254 verifier with this accumulator layout. With no
    /// supplied parameters the relation is returned at its exact circuit size.
    pub fn compile_bn254(
        self,
        pkg: &IronwoodGroth16Package,
        params: Option<&Params>,
    ) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
        match self {
            Self::CompactReciprocal => compile_compact_bn254(pkg, params),
            Self::Forward | Self::Reciprocal => compile_fused_groth16_core(pkg, params, self),
        }
    }
}

/// Evaluate the native `w = 4` Miller loop with the given line evaluations at `A` and
/// `-C`, and solve its residue `(c, c^{-1}, k)`.
fn solve_bn254_miller_residue(
    pkg: &IronwoodGroth16Package,
    pw: &Groth16PairingWitness,
    naf4: &[i8],
    delta_w4: &DeltaW4Precomp,
    line_b: impl Fn(&AffineLine) -> Fq12,
    line_d: impl Fn(&AffineLine) -> Result<Fq12>,
) -> Result<(Fq12, Fq12, u8)> {
    let b_pt = pkg.proof.b;
    let (b2_pt, l_bb) = affine_double_g2(b_pt);
    let (b3_pt, l_2b_b) = affine_add_g2(b2_pt, b_pt);
    let (b5_pt, l_3b_2b) = affine_add_g2(b3_pt, b2_pt);
    let (b7_pt, l_5b_2b) = affine_add_g2(b5_pt, b2_pt);
    let neg_b3_pt = -b3_pt;
    let neg_b5_pt = -b5_pt;
    let neg_b7_pt = -b7_pt;
    let neg_b_pt = -b_pt;

    let p2_val = line_b(&l_bb) * line_d(&delta_w4.ld_dd)?;
    let p3_step_val = line_b(&l_2b_b) * line_d(&delta_w4.ld_2d_d)?;
    let p5_step_val = line_b(&l_3b_2b) * line_d(&delta_w4.ld_3d_2d)?;
    let p7_step_val = line_b(&l_5b_2b) * line_d(&delta_w4.ld_5d_2d)?;

    let f3_pair_val = p2_val * p3_step_val;
    let f5_pair_val = f3_pair_val * (p2_val * p5_step_val);
    let f7_pair_val = f5_pair_val * (p2_val * p7_step_val);
    let f_m3_pair_val = f3_pair_val
        .inverse()
        .ok_or_else(|| PraxisError::InvalidWitness("f3_pair_val is zero".into()))?;
    let f_m5_pair_val = f5_pair_val
        .inverse()
        .ok_or_else(|| PraxisError::InvalidWitness("f5_pair_val is zero".into()))?;
    let f_m7_pair_val = f7_pair_val
        .inverse()
        .ok_or_else(|| PraxisError::InvalidWitness("f7_pair_val is zero".into()))?;

    let mut t_b = b_pt;
    let mut f_val = Fq12::one();
    for (&digit4, d_step) in naf4.iter().rev().skip(1).zip(delta_w4.steps.iter()) {
        f_val.square_in_place();
        match d_step {
            DeltaW4Step::Double(l_d) => {
                debug_assert_eq!(digit4, 0);
                let (t2, l_b) = affine_double_g2(t_b);
                t_b = t2;
                f_val *= line_b(&l_b) * line_d(l_d)?;
            }
            DeltaW4Step::DoubleAndAdd(l_d_dbl, l_d_add) => {
                let (q_b, f_d_pair) = match digit4 {
                    5 => (b5_pt, f5_pair_val),
                    7 => (b7_pt, f7_pair_val),
                    -3 => (neg_b3_pt, f_m3_pair_val),
                    -5 => (neg_b5_pt, f_m5_pair_val),
                    -7 => (neg_b7_pt, f_m7_pair_val),
                    1 => (b_pt, Fq12::one()),
                    -1 => (neg_b_pt, Fq12::one()),
                    other => unreachable!("unexpected w=4 NAF digit {other}"),
                };
                let (t2, l_b_dbl) = affine_double_g2(t_b);
                let (t3, l_b_add) = affine_add_g2(t2, q_b);
                t_b = t3;
                let lp_dbl = line_b(&l_b_dbl) * line_d(l_d_dbl)?;
                let lp_add = line_b(&l_b_add) * line_d(l_d_add)?;
                f_val *= lp_dbl * lp_add * f_d_pair;
            }
        }
    }
    let q1_b = g2_frobenius_p(b_pt);
    let q2_b = g2_neg_frobenius_p2(b_pt);
    let (t_bf1, l_b1) = affine_add_g2(t_b, q1_b);
    f_val *= line_b(&l_b1) * line_d(&delta_w4.frob1_line)?;
    let (_t_bf2, l_b2) = affine_add_g2(t_bf1, q2_b);
    f_val *= line_b(&l_b2) * line_d(&delta_w4.frob2_line)?;

    solve_bn254_lambda_root_w4(f_val * pw.m_const, pw.w0)
}

/// Allocate the proof `(A, B, C)` and enforce curve membership with zero-residual gates.
fn alloc_bn254_proof(
    b: &mut BooleanRelationBuilder,
    pkg: &IronwoodGroth16Package,
) -> (SymG1, SymG2, SymG1) {
    let a_sym = SymG1 {
        x: SymFq::from_var(Fq90Var::alloc(b, pkg.proof.a.x)),
        y: SymFq::from_var(Fq90Var::alloc(b, pkg.proof.a.y)),
    };
    fused_enforce_g1_on_curve(b, &a_sym);

    let b_sym = SymG2 {
        x: SymFq2::alloc(b, pkg.proof.b.x),
        y: SymFq2::alloc(b, pkg.proof.b.y),
        value: pkg.proof.b,
    };
    fused_enforce_g2_on_curve(b, &b_sym);

    let c_sym = SymG1 {
        x: SymFq::from_var(Fq90Var::alloc(b, pkg.proof.c.x)),
        y: SymFq::from_var(Fq90Var::alloc(b, pkg.proof.c.y)),
    };
    fused_enforce_g1_on_curve(b, &c_sym);

    (a_sym, b_sym, c_sym)
}

/// Final pairing identity: `f_end * (M_const * w0^k) * c^(p^2) - c^p * c^(p^3) == 0`.
fn enforce_bn254_final_identity_parts(
    b: &mut BooleanRelationBuilder,
    f_end: &SymFq12,
    c: &SymFq12,
    k: u8,
    m_const: Fq12,
    w0: Fq12,
) {
    let mw0_k_sym = fused_select_scaled_w0_pow(b, k, m_const, w0);
    let f_mw = SymFq12::mul_fused(b, f_end, &mw0_k_sym);

    let c_p = SymFq12::frobenius_fused(b, c, 1);
    let c_p2 = SymFq12::frobenius_fused(b, c, 2);
    let c_p3 = SymFq12::frobenius_fused(b, c, 3);

    SymFq12::enforce_mul_eq_mul(b, &f_mw, &c_p2, &c_p, &c_p3);
}

fn enforce_bn254_final_identity(
    b: &mut BooleanRelationBuilder,
    f_end: &SymFq12,
    c: &SymFq12,
    k: u8,
    pw: &Groth16PairingWitness,
) {
    enforce_bn254_final_identity_parts(b, f_end, c, k, pw.m_const, pw.w0);
}

fn build_bn254_verifier(
    b: BooleanRelationBuilder,
    params: Option<&Params>,
    miller_loop_steps: usize,
    k_residue: u8,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    let (rel, witness) = match params {
        Some(p) => b.build(p)?,
        None => b.build_unpadded(),
    };
    let metrics = FullGroth16VerifierMetrics {
        num_vars: rel.n_vars,
        num_gates: rel.gates.len(),
        max_products_per_gate: rel.gates.iter().map(|g| g.products()).max().unwrap_or(0),
        miller_loop_steps,
        k_residue,
    };
    Ok((rel, witness, metrics))
}

/// Compile the **complete BN254 Groth16 optimal Ate pairing verifier `Relation<Fr>`** purely from
/// `(vk, public_inputs)` — **without needing any Groth16 proof**.
///
/// The encryptor runs this to lock a Praxis WE / `ZVP2` ciphertext to a future proof; when the
/// decryptor later produces a valid `pkg` for `(vk, public_inputs)` and compiles its witness via
/// [`compile_fused_groth16_pairing_verifier`] (or [`compile_fused_groth16_pairing_verifier_in_params`]),
/// the resulting `Relation<Fr>` is gate-for-gate identical and `rel.is_witness(&wit)` holds.
pub fn compile_fused_groth16_relation_from_vk(
    vk: &ark_groth16::VerifyingKey<ark_bn254::Bn254>,
    public_inputs: &[Fr],
    params: Option<&Params>,
) -> Result<(Relation<Fr>, FullGroth16VerifierMetrics)> {
    let (m_const, w0) = bn254_groth16_vk_constants(vk, public_inputs)?;
    let dummy_a = ark_bn254::G1Affine::generator();
    let dummy_b = ark_bn254::G2Affine::generator();
    let dummy_c = ark_bn254::G1Affine::generator();
    let (rel, _dummy_wit, metrics) = compile_fused_groth16_from_parts(
        vk.delta_g2,
        m_const,
        w0,
        dummy_a,
        dummy_b,
        dummy_c,
        Fq12::one(),
        Fq12::one(),
        0,
        params,
        MillerLoopLayout::Forward,
    )?;
    Ok((rel, metrics))
}

fn compile_fused_groth16_core(
    pkg: &IronwoodGroth16Package,
    params: Option<&Params>,
    layout: MillerLoopLayout,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    debug_assert_ne!(layout, MillerLoopLayout::CompactReciprocal);
    let pw = Groth16PairingWitness::compute(pkg)?;
    debug_assert!(!pkg.proof.a.is_zero() && !pkg.proof.b.is_zero() && !pkg.proof.c.is_zero());
    let naf4 = bn254_ate_naf4();
    debug_assert_eq!(naf4.len(), 66);
    debug_assert_eq!(*naf4.last().unwrap(), 1);
    debug_assert!(!naf4.iter().rev().skip(1).any(|&d| d == 3));

    // Precompute w=4 delta lines and evaluate native w=4 Miller loop to solve (c_w4, c_inv_w4, k_w4)
    let delta_w4 = precompute_delta_w4_lines(pkg.vk.delta_g2, &naf4);
    let a_pt = pkg.proof.a;
    let neg_c_pt = -pkg.proof.c;
    let (c_w4, c_inv_w4, k_w4) = solve_bn254_miller_residue(
        pkg,
        &pw,
        &naf4,
        &delta_w4,
        |l| eval_line_at_g1(l, a_pt),
        |l| Ok(eval_line_at_g1(l, neg_c_pt)),
    )?;
    compile_fused_groth16_from_parts(
        pkg.vk.delta_g2,
        pw.m_const,
        pw.w0,
        pkg.proof.a,
        pkg.proof.b,
        pkg.proof.c,
        c_w4,
        c_inv_w4,
        k_w4,
        params,
        layout,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_fused_groth16_from_parts(
    delta_g2: G2Affine,
    m_const: Fq12,
    w0: Fq12,
    proof_a: ark_bn254::G1Affine,
    proof_b: G2Affine,
    proof_c: ark_bn254::G1Affine,
    c_w4: Fq12,
    c_inv_w4: Fq12,
    k_w4: u8,
    params: Option<&Params>,
    layout: MillerLoopLayout,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    let naf4 = bn254_ate_naf4();
    let delta_w4 = precompute_delta_w4_lines(delta_g2, &naf4);
    let mut b = BooleanRelationBuilder::new();

    // 1. Allocate proof (A, B, C) and enforce curve membership with zero-residual gates
    let a_sym = SymG1 {
        x: SymFq::from_var(Fq90Var::alloc(&mut b, proof_a.x)),
        y: SymFq::from_var(Fq90Var::alloc(&mut b, proof_a.y)),
    };
    fused_enforce_g1_on_curve(&mut b, &a_sym);

    let b_sym = SymG2 {
        x: SymFq2::alloc(&mut b, proof_b.x),
        y: SymFq2::alloc(&mut b, proof_b.y),
        value: proof_b,
    };
    fused_enforce_g2_on_curve(&mut b, &b_sym);

    let c_sym = SymG1 {
        x: SymFq::from_var(Fq90Var::alloc(&mut b, proof_c.x)),
        y: SymFq::from_var(Fq90Var::alloc(&mut b, proof_c.y)),
    };
    fused_enforce_g1_on_curve(&mut b, &c_sym);

    let neg_c_sym = c_sym.neg();
    let neg_b_sym = b_sym.neg();

    // 2. Allocate c, c_inv ∈ Fq12* and enforce c * c_inv == 1 with 0 output vars
    let c_fq12 = SymFq12::alloc(&mut b, c_w4);
    let c_inv_fq12 = SymFq12::alloc(&mut b, c_inv_w4);
    SymFq12::enforce_mul_eq_const(&mut b, &c_fq12, &c_inv_fq12, Fq12::one());

    // Precompute c2, c3, c5, c7 and c_inv2 (c_inv2 is reused on Miller loop iter 0!)
    let c2 = SymFq12::square_fused(&mut b, &c_fq12);
    let c3 = SymFq12::mul_fused(&mut b, &c2, &c_fq12);
    let c5 = SymFq12::mul_fused(&mut b, &c3, &c2);
    let c7 = SymFq12::mul_fused(&mut b, &c5, &c2);
    let mut first_square =
        (layout == MillerLoopLayout::Forward).then(|| SymFq12::square_fused(&mut b, &c_inv_fq12));

    // Precompute 2B, 3B, 5B, 7B + pairing-line factors f_{d, pair} = f_{d,B}(A) * f_{d,delta}(-C)
    let (b2_sym, lb_bb) = fused_g2_double_and_eval_at_g1(&mut b, &b_sym, &a_sym);
    let (b3_sym, lb_2b_b) = fused_g2_add_and_eval_at_g1(&mut b, &b2_sym, &b_sym, &a_sym);
    let (b5_sym, lb_3b_2b) = fused_g2_add_and_eval_at_g1(&mut b, &b3_sym, &b2_sym, &a_sym);
    let (b7_sym, lb_5b_2b) = fused_g2_add_and_eval_at_g1(&mut b, &b5_sym, &b2_sym, &a_sym);
    let neg_b3_sym = b3_sym.neg();
    let neg_b5_sym = b5_sym.neg();
    let neg_b7_sym = b7_sym.neg();

    let ld_dd = fused_eval_const_line_at_g1(&mut b, &delta_w4.ld_dd, &neg_c_sym);
    let ld_2d_d = fused_eval_const_line_at_g1(&mut b, &delta_w4.ld_2d_d, &neg_c_sym);
    let ld_3d_2d = fused_eval_const_line_at_g1(&mut b, &delta_w4.ld_3d_2d, &neg_c_sym);
    let ld_5d_2d = fused_eval_const_line_at_g1(&mut b, &delta_w4.ld_5d_2d, &neg_c_sym);

    let p2_sym = SymFq12::mul_fused(&mut b, &lb_bb, &ld_dd);
    let p3_step_sym = SymFq12::mul_fused(&mut b, &lb_2b_b, &ld_2d_d);
    let p5_step_sym = SymFq12::mul_fused(&mut b, &lb_3b_2b, &ld_3d_2d);
    let p7_step_sym = SymFq12::mul_fused(&mut b, &lb_5b_2b, &ld_5d_2d);

    let f3_pair = SymFq12::mul_fused(&mut b, &p2_sym, &p3_step_sym);
    let f3_p2 = SymFq12::mul_fused(&mut b, &f3_pair, &p2_sym);
    let f5_pair = SymFq12::mul_fused(&mut b, &f3_p2, &p5_step_sym);
    let f5_p2 = SymFq12::mul_fused(&mut b, &f5_pair, &p2_sym);

    let f7_pair = SymFq12::mul_fused(&mut b, &f5_p2, &p7_step_sym);
    let fc_p5 = SymFq12::quotient(&mut b, &f5_pair, &c5)?;
    let fc_p7 = SymFq12::quotient(&mut b, &f7_pair, &c7)?;
    let fc_m3 = SymFq12::quotient(&mut b, &c3, &f3_pair)?;
    let fc_m5 = SymFq12::quotient(&mut b, &c5, &f5_pair)?;
    let fc_m7 = SymFq12::quotient(&mut b, &c7, &f7_pair)?;

    // 3. Fused 65-step optimal Ate Miller loop with w=4 NAF for (B, delta, c),
    //    2T + Q no-y2, 034 x 034 sparse pairing, and iter-0 c_inv2 reuse.
    let mut t_sym = b_sym.clone();
    let mut accumulator = match layout {
        MillerLoopLayout::Forward => c_inv_fq12.clone(),
        MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => c_fq12.clone(),
    };

    for (&digit4, d_step) in naf4.iter().rev().skip(1).zip(delta_w4.steps.iter()) {
        // Keep the forward layout's original allocation order for stored ciphertexts.
        let forward_square = (layout == MillerLoopLayout::Forward).then(|| {
            first_square
                .take()
                .unwrap_or_else(|| SymFq12::square_fused(&mut b, &accumulator))
        });
        let double_with_line =
            |b: &mut BooleanRelationBuilder, line: &SymFq12| match &forward_square {
                Some(square) => Ok(SymFq12::mul_fused(b, square, line)),
                None => SymFq12::square_div_line(b, &accumulator, line),
            };

        match d_step {
            DeltaW4Step::Double(l_d_line) => {
                debug_assert_eq!(digit4, 0);
                let (t2, l_b) = fused_g2_double_and_eval_at_g1(&mut b, &t_sym, &a_sym);
                t_sym = t2;
                let l_d = fused_eval_const_line_at_g1(&mut b, l_d_line, &neg_c_sym);
                let l_pair = SymFq12::mul_fused(&mut b, &l_b, &l_d);
                accumulator = double_with_line(&mut b, &l_pair)?;
            }
            DeltaW4Step::DoubleAndAdd(l_d_dbl_line, l_d_add_line) => {
                let (q_add, fc_d) = match digit4 {
                    5 => (&b5_sym, &fc_p5),
                    7 => (&b7_sym, &fc_p7),
                    -3 => (&neg_b3_sym, &fc_m3),
                    -5 => (&neg_b5_sym, &fc_m5),
                    -7 => (&neg_b7_sym, &fc_m7),
                    1 => (&b_sym, &c_inv_fq12),
                    -1 => (&neg_b_sym, &c_fq12),
                    other => unreachable!("unexpected w=4 NAF digit {other}"),
                };
                let (t3, l_b_dbl, l_b_add) =
                    fused_g2_double_and_add_no_y2(&mut b, &t_sym, q_add, &a_sym);
                t_sym = t3;
                let l_d_dbl = fused_eval_const_line_at_g1(&mut b, l_d_dbl_line, &neg_c_sym);
                let l_d_add = fused_eval_const_line_at_g1(&mut b, l_d_add_line, &neg_c_sym);
                let l_pair_dbl = SymFq12::mul_fused(&mut b, &l_b_dbl, &l_d_dbl);
                let l_pair_add = SymFq12::mul_fused(&mut b, &l_b_add, &l_d_add);
                let doubled = double_with_line(&mut b, &l_pair_dbl)?;
                let l_add_fc = SymFq12::mul_fused(&mut b, &l_pair_add, fc_d);
                accumulator = match layout {
                    MillerLoopLayout::Forward => SymFq12::mul_fused(&mut b, &doubled, &l_add_fc),
                    MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => {
                        SymFq12::quotient(&mut b, &doubled, &l_add_fc)?
                    }
                };
            }
        }
    }

    // 4. Two Frobenius steps Q1 = pi_p(B), Q2 = -pi_{p^2}(B), plus G2 subgroup check
    //    T_f2 == -pi_{p^3}(B) (holds iff B ∈ G2, closing the h2 cofactor vulnerability).
    let q1_sym = fused_g2_frobenius_p(&mut b, &b_sym);
    let q2_sym = fused_g2_neg_frobenius_p2(&mut b, &b_sym);
    let neg_q3_sym = fused_g2_neg_frobenius_p3_from_p(&mut b, &q1_sym, &b_sym);

    let (t_f1, l_b1) = fused_g2_add_and_eval_at_g1(&mut b, &t_sym, &q1_sym, &a_sym);
    let l_d1 = fused_eval_const_line_at_g1(&mut b, &delta_w4.frob1_line, &neg_c_sym);
    let l_pair1 = SymFq12::mul_fused(&mut b, &l_b1, &l_d1);
    // The reciprocal layout's step consumes h = 1/f and returns to forward coordinates.
    let f_1 = match layout {
        MillerLoopLayout::Forward => SymFq12::mul_fused(&mut b, &accumulator, &l_pair1),
        MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => {
            SymFq12::quotient(&mut b, &l_pair1, &accumulator)?
        }
    };

    let l_b2 = fused_g2_add_with_target_and_eval_at_g1(&mut b, &t_f1, &q2_sym, &neg_q3_sym, &a_sym);
    let l_d2 = fused_eval_const_line_at_g1(&mut b, &delta_w4.frob2_line, &neg_c_sym);
    let l_pair2 = SymFq12::mul_fused(&mut b, &l_b2, &l_d2);
    let f_end = SymFq12::mul_fused(&mut b, &f_1, &l_pair2);

    // 5. Final pairing identity: f_end * (M_const * w0^k) * c^(p^2) - c^p * c^(p^3) == 0
    enforce_bn254_final_identity_parts(&mut b, &f_end, &c_fq12, k_w4, m_const, w0);
    build_bn254_verifier(b, params, naf4.len() - 1, k_w4)
}

/// The compact reciprocal layout of the BN254 verifier. It tracks `h = 1/f` like the
/// reciprocal layout, and scales every line by an element of `Fq2` (`ScaledLineFrame`).
/// It stores no `c^{-1}`: every line pair is nonzero, as its lines have the nonzero `w^0`
/// coefficients `y_A / x_A` (`G1` has odd order, so no point has `y = 0`) and
/// `-1 / lambda`, so `h' * l_pair = h^2` and the final `f_end * h = l_pair1 * l_pair2`
/// make each `h`, and with it `c`, a unit.
fn compile_compact_bn254(
    pkg: &IronwoodGroth16Package,
    params: Option<&Params>,
) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics)> {
    let pw = Groth16PairingWitness::compute(pkg)?;
    debug_assert!(!pkg.proof.a.is_zero() && !pkg.proof.b.is_zero() && !pkg.proof.c.is_zero());
    let naf4 = bn254_ate_naf4();
    debug_assert_eq!(naf4.len(), 66);
    debug_assert_eq!(*naf4.last().unwrap(), 1);
    debug_assert!(!naf4.iter().rev().skip(1).any(|&d| matches!(d, 3 | 1 | -1)));

    let delta_w4 = precompute_delta_w4_lines(pkg.vk.delta_g2, &naf4);
    let a_pt = pkg.proof.a;
    let neg_c_pt = -pkg.proof.c;
    let inv_x_a = Fq2::new(
        a_pt.x
            .inverse()
            .ok_or_else(|| PraxisError::InvalidWitness("A has x = 0".into()))?,
        Fq::zero(),
    );
    let inv_y_p = Fq2::new(
        neg_c_pt
            .y
            .inverse()
            .ok_or_else(|| PraxisError::InvalidWitness("C has y = 0".into()))?,
        Fq::zero(),
    );
    let (c_w4, _, k_w4) = solve_bn254_miller_residue(
        pkg,
        &pw,
        &naf4,
        &delta_w4,
        |l| scale_fq12(eval_line_at_g1(l, a_pt), inv_x_a),
        |l| {
            let (alpha, _) = scaled_delta_consts(l)?;
            Ok(scale_fq12(eval_line_at_g1(l, neg_c_pt), alpha * inv_y_p))
        },
    )?;

    let mut b = BooleanRelationBuilder::new();
    let (a_sym, b_sym, c_sym) = alloc_bn254_proof(&mut b, pkg);
    let frame = ScaledLineFrame::alloc(&mut b, &a_sym, &c_sym.neg())?;

    let c_fq12 = SymFq12::alloc(&mut b, c_w4);

    // 2B, 3B, 5B and 7B, and the line pairs of their Miller functions at (A, B) and (-C, delta).
    let (b2_sym, lam) = fused_g2_double_slope(&mut b, &b_sym);
    let lb_bb = frame.line(&mut b, &lam, &b_sym.x, &b_sym.y);
    let (b3_sym, lam) = fused_g2_add_slope(&mut b, &b2_sym, &b_sym);
    let lb_2b_b = frame.line(&mut b, &lam, &b2_sym.x, &b2_sym.y);
    let (b5_sym, lam) = fused_g2_add_slope(&mut b, &b3_sym, &b2_sym);
    let lb_3b_2b = frame.line(&mut b, &lam, &b3_sym.x, &b3_sym.y);
    let (b7_sym, lam) = fused_g2_add_slope(&mut b, &b5_sym, &b2_sym);
    let lb_5b_2b = frame.line(&mut b, &lam, &b5_sym.x, &b5_sym.y);

    let ld_dd = frame.delta_line(&mut b, &delta_w4.ld_dd)?;
    let ld_2d_d = frame.delta_line(&mut b, &delta_w4.ld_2d_d)?;
    let ld_3d_2d = frame.delta_line(&mut b, &delta_w4.ld_3d_2d)?;
    let ld_5d_2d = frame.delta_line(&mut b, &delta_w4.ld_5d_2d)?;

    let p2 = frame.pair(&mut b, &lb_bb, &ld_dd);
    let p3_step = frame.pair(&mut b, &lb_2b_b, &ld_2d_d);
    let p5_step = frame.pair(&mut b, &lb_3b_2b, &ld_3d_2d);
    let p7_step = frame.pair(&mut b, &lb_5b_2b, &ld_5d_2d);

    // The loop starts at f = 1/c, so h = 1/f = c. Its first step doubles B with the
    // tangents at B and delta, which are 2B and p2 above: h_1 = c^2 / p2.
    debug_assert!(matches!(
        delta_w4.steps.first(),
        Some(DeltaW4Step::Double(l)) if l.lambda == delta_w4.ld_dd.lambda && l.mu == delta_w4.ld_dd.mu
    ));
    let h_1 = SymFq12::square_div_line(&mut b, &c_fq12, &p2)?;

    // Each NAF digit d multiplies f by f_d / c^d, f_d being the line pairs' Miller function
    // of d: f_3 = p2 * p3_step, f_5 = f_3 * p2 * p5_step, f_7 = f_5 * p2 * p7_step. Since
    // p2 / c^2 = 1 / h_1, each factor follows from the previous one in one equation. The
    // compact loop divides by the factor's inverse, so the digits 5 and 7 use c^d / f_d.
    let fc_m3 = SymFq12::product_div(&mut b, &c_fq12, &h_1, &p3_step)?;
    let fc_p3 = SymFq12::inverse(&mut b, &fc_m3)?;
    let fc_p5 = SymFq12::product_div(&mut b, &fc_p3, &p5_step, &h_1)?;
    let fc_m5 = SymFq12::product_div(&mut b, &fc_m3, &h_1, &p5_step)?;
    let fc_p7 = SymFq12::product_div(&mut b, &fc_p5, &p7_step, &h_1)?;
    let fc_m7 = SymFq12::product_div(&mut b, &fc_m5, &h_1, &p7_step)?;

    let neg_b3_sym = b3_sym.neg();
    let neg_b5_sym = b5_sym.neg();
    let neg_b7_sym = b7_sym.neg();

    // Miller loop on h = 1/f from its second step.
    let mut t_sym = b2_sym.clone();
    let mut h = h_1;
    for (&digit4, d_step) in naf4.iter().rev().skip(2).zip(delta_w4.steps.iter().skip(1)) {
        match d_step {
            DeltaW4Step::Double(l_d_line) => {
                debug_assert_eq!(digit4, 0);
                let (t2, lam) = fused_g2_double_slope(&mut b, &t_sym);
                let l_b = frame.line(&mut b, &lam, &t_sym.x, &t_sym.y);
                t_sym = t2;
                let l_d = frame.delta_line(&mut b, l_d_line)?;
                let l_pair = frame.pair(&mut b, &l_b, &l_d);
                h = SymFq12::square_div_line(&mut b, &h, &l_pair)?;
            }
            DeltaW4Step::DoubleAndAdd(l_d_dbl_line, l_d_add_line) => {
                let (q_add, fc_d) = match digit4 {
                    5 => (&b5_sym, &fc_m5),
                    7 => (&b7_sym, &fc_m7),
                    -3 => (&neg_b3_sym, &fc_p3),
                    -5 => (&neg_b5_sym, &fc_p5),
                    -7 => (&neg_b7_sym, &fc_p7),
                    other => unreachable!("unexpected w=4 NAF digit {other}"),
                };
                let (t3, lam_dbl, lam_add) =
                    fused_g2_double_and_add_no_y2_slopes(&mut b, &t_sym, q_add);
                let l_b_dbl = frame.line(&mut b, &lam_dbl, &t_sym.x, &t_sym.y);
                let l_b_add = frame.line(&mut b, &lam_add, &q_add.x, &q_add.y);
                t_sym = t3;
                let l_d_dbl = frame.delta_line(&mut b, l_d_dbl_line)?;
                let l_d_add = frame.delta_line(&mut b, l_d_add_line)?;
                let l_pair_dbl = frame.pair(&mut b, &l_b_dbl, &l_d_dbl);
                let l_pair_add = frame.pair(&mut b, &l_b_add, &l_d_add);
                let doubled = SymFq12::square_div_line(&mut b, &h, &l_pair_dbl)?;
                // h' * l_pair_add = doubled * fc_d. Both factors on the right are units.
                h = SymFq12::product_div(&mut b, &doubled, fc_d, &l_pair_add)?;
            }
        }
    }

    // Frobenius steps Q1 = pi_p(B), Q2 = -pi_{p^2}(B), with T_f2 == -pi_{p^3}(B) enforcing B ∈ G2.
    let q1_sym = fused_g2_frobenius_p(&mut b, &b_sym);
    let q2_sym = fused_g2_neg_frobenius_p2(&mut b, &b_sym);
    let neg_q3_sym = fused_g2_neg_frobenius_p3_from_p(&mut b, &q1_sym, &b_sym);

    let (t_f1, lam) = fused_g2_add_slope(&mut b, &t_sym, &q1_sym);
    let l_b1 = frame.line(&mut b, &lam, &t_sym.x, &t_sym.y);
    let l_d1 = frame.delta_line(&mut b, &delta_w4.frob1_line)?;
    let l_pair1 = frame.pair(&mut b, &l_b1, &l_d1);
    let lam = fused_g2_add_with_target_slope(&mut b, &t_f1, &q2_sym, &neg_q3_sym);
    let l_b2 = frame.line(&mut b, &lam, &t_f1.x, &t_f1.y);
    let l_d2 = frame.delta_line(&mut b, &delta_w4.frob2_line)?;
    let l_pair2 = frame.pair(&mut b, &l_b2, &l_d2);
    // f_end * h = l_pair1 * l_pair2 returns to forward coordinates in one step.
    let f_end = SymFq12::product_div(&mut b, &l_pair1, &l_pair2, &h)?;

    enforce_bn254_final_identity(&mut b, &f_end, &c_fq12, k_w4, &pw);
    build_bn254_verifier(b, params, naf4.len() - 1, k_w4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16_bridge::prove_full_ironwood_action_groth16;
    use crate::ironwood_crypto::FullIronwoodActionWitness;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn fused_bn254_groth16_pairing_verifier_compiles_verifies_and_compresses_dramatically() {
        let mut rng = StdRng::seed_from_u64(0xF05E_D001);
        let wit = FullIronwoodActionWitness::sample(2026, 250_000_000, 100_000_000, true);
        let action_pub = wit.derive_public(true, true).unwrap();
        let (_pk, pkg) = prove_full_ironwood_action_groth16(action_pub, &wit, true, &mut rng)
            .expect("Groth16 prove");
        assert!(pkg.verify().unwrap());

        let (rel, praxis_wit, metrics) =
            compile_fused_groth16_pairing_verifier(&pkg).expect("fused Groth16 compile");
        assert!(rel.is_witness(&praxis_wit));

        let params = Params::for_bn254_in_bn254();
        params.validate_bn254().expect("for_bn254_in_bn254 valid");
        rel.check_in_shape(&params)
            .expect("compressed fused verifier must fit Params::for_bn254_in_bn254");

        // Verify M2 strict reduction below prior 3x90 baseline (3,108,940 vars / 15,765 gates)
        assert!(
            metrics.num_vars < 3_108_940,
            "expected < 3,108,940 vars, got {}",
            metrics.num_vars
        );
        assert!(
            metrics.num_gates < 15_765,
            "expected < 15,765 gates, got {}",
            metrics.num_gates
        );
        assert!(
            metrics.max_products_per_gate <= params.products_max,
            "exceeded for_bn254_in_bn254 products_max: {} > {}",
            metrics.max_products_per_gate,
            params.products_max
        );

        let (rel_p, wit_p, m_p) = compile_fused_groth16_pairing_verifier_in_params(&pkg, &params)
            .expect("compile_fused_groth16_pairing_verifier_in_params");
        assert!(rel_p.check_in_shape(&params).is_ok());
        assert!(rel_p.is_witness(&wit_p));
        assert_eq!(m_p.num_vars, params.n_vars);
        assert_eq!(m_p.num_gates, params.gates_max);

        let mut bad_wit = praxis_wit;
        bad_wit[1] = Fr::one() - bad_wit[1];
        assert!(!rel.is_witness(&bad_wit));
    }

    #[test]
    fn const_lin_bits_and_bn254_ate_naf4_verify_exact_arithmetic() {
        // 1. Verify bn254_ate_naf4 reconstructs BN254_ATE_LOOP_COUNT = 6x + 2 identically
        let naf4 = bn254_ate_naf4();
        assert_eq!(naf4.len(), 66);
        assert_eq!(naf4[65], 1);
        let mut recon = 0i128;
        for (i, &d) in naf4.iter().enumerate() {
            recon += (d as i128) * (1i128 << i);
        }
        assert_eq!(recon as u128, BN254_ATE_LOOP_COUNT);

        // 2. Verify enforce_fq_const_lin_bits for K=1, K=2, negative coeffs, and zero-residual check
        let mut b = BooleanRelationBuilder::new();
        let x_val = Fq::from(0xDEAD_BEEF_CAFE_1234u64) * Fq::from(1_000_000_007u64);
        let y_val = -Fq::from(0x1234_5678_9ABC_DEF0u64);
        let x = Fq90Var::alloc(&mut b, x_val);
        let y = Fq90Var::alloc(&mut b, y_val);
        let sx = SymFq::from_var(x)
            .scale(3)
            .sub(&SymFq::from_const(Fq::from(7u64)));
        let sy = SymFq::from_var(y).neg();

        let c1 = Fq::from(999_999_937u64).pow([5]);
        let c2 = -Fq::from(777_777_763u64).pow([3]);
        let c0 = Fq::from(42u64);
        let expected = c0 + c1 * sx.fq_val + c2 * sy.fq_val;

        let out = enforce_fq_const_lin_bits(
            &mut b,
            &[(c1, sx.clone()), (c2, sy.clone())],
            c0,
            Fq::zero(),
            true,
        )
        .unwrap();
        assert_eq!(out.fq_val, expected);
        enforce_fq_const_lin_bits(&mut b, &[(c1, sx), (c2, sy)], c0, expected, false);

        let (rel, wit) = b.build_unpadded();
        assert!(rel.is_witness(&wit));

        let mut bad = wit.clone();
        bad[1] = Fr::one() - bad[1];
        assert!(!rel.is_witness(&bad));
    }

    #[test]
    fn fq90_var_copy_layout_matches_contiguous_bits_and_symfq_forms() {
        let mut b = BooleanRelationBuilder::new();
        let x_val = Fq::from(123_456_789u64);
        let y_val = Fq::from(987_654_321u64);
        let x = Fq90Var::alloc(&mut b, x_val);
        let y = Fq90Var::alloc(&mut b, y_val);

        assert_eq!(x.base_bit, 1);
        assert_eq!(y.base_bit, 255);
        assert_eq!(b.num_vars(), 508);

        // Verify Copy semantics (no .clone() needed) and exact limb/full bit forms
        let x_copy = x;
        assert_eq!(x_copy.base_bit, x.base_bit);
        assert_eq!(x_copy.value, x_val);

        let full = x.full_form();
        assert_eq!(full.len(), 254);
        let mut expected_pow = Fr::one();
        for (i, &(wire, coeff)) in full.iter().enumerate() {
            assert_eq!(wire, 1 + i);
            assert_eq!(coeff, expected_pow);
            expected_pow.double_in_place();
        }

        assert_eq!(x.limb_form(0).len(), LIMB_BITS);
        assert_eq!(x.limb_form(1).len(), LIMB_BITS);
        assert_eq!(x.limb_form(2).len(), TOP_LIMB_BITS);
        assert_eq!(x.limb_form(0)[0], (1, Fr::one()));
        assert_eq!(x.limb_form(1)[0], (1 + LIMB_BITS, Fr::one()));
        assert_eq!(x.limb_form(2)[0], (1 + 2 * LIMB_BITS, Fr::one()));

        // SymFq::add deduplicates by base_bit and SymFq::mod_q_form compacts identically
        let sx = SymFq::from_var(x);
        let sy = SymFq::from_var(y);
        let lin = sx.scale(3).add(&sx.scale(-1)).sub(&sy.scale(2));
        assert_eq!(lin.terms.len(), 2);
        assert_eq!(lin.terms[0].0, 2);
        assert_eq!(lin.terms[0].1.base_bit, x.base_bit);
        assert_eq!(lin.terms[1].0, -2);
        assert_eq!(lin.terms[1].1.base_bit, y.base_bit);
        assert_eq!(lin.fq_val, x_val * Fq::from(2u64) - y_val * Fq::from(2u64));
        assert_eq!(lin.limb_form(0).len(), 2 * LIMB_BITS);
        assert_eq!(lin.mod_q_form().len(), 508);

        let zero_lin = sx.sub(&sx);
        assert!(zero_lin.terms.is_empty());
        assert!(zero_lin.mod_q_form().is_empty());
    }
}
