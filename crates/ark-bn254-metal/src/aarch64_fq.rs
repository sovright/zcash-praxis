//! Hand-tuned `aarch64` assembly BN254 `Fq` Montgomery arithmetic for Apple Silicon.
//!
//! `arkworks`'s `asm` feature only targets `x86_64`; on Apple Silicon (`aarch64`),
//! `ark-ff` falls back to generic Rust loops. This module provides branchless
//! `adds`/`adcs`/`subs`/`sbcs`/`csel` `aarch64` primitives operating directly on
//! `ark_bn254::Fq`'s 4×64-bit little-endian Montgomery representation (`Fq.0.0`),
//! with automatic generic fallback on non-`aarch64` targets.

#[cfg(target_arch = "aarch64")]
use std::marker::PhantomData;

use ark_bn254::{Fq, Fq2};
#[cfg(target_arch = "aarch64")]
use ark_ff::{BigInt, Fp};

#[cfg(target_arch = "aarch64")]
use crate::fq_mont::{FQ_INV, FQ_MODULUS};

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn from_limbs(limbs: [u64; 4]) -> Fq {
    Fp(BigInt(limbs), PhantomData)
}

/// Branchless BN254 `Fq` addition (`(a + b) mod p`).
#[inline(always)]
pub fn fq_add_fast(a: Fq, b: Fq) -> Fq {
    #[cfg(target_arch = "aarch64")]
    {
        let al = a.0.0;
        let bl = b.0.0;
        let (r0, r1, r2, r3): (u64, u64, u64, u64);
        // SAFETY: Pure register-to-register aarch64 arithmetic with no memory access.
        unsafe {
            core::arch::asm!(
                "adds {s0}, {a0}, {b0}",
                "adcs {s1}, {a1}, {b1}",
                "adcs {s2}, {a2}, {b2}",
                "adc  {s3}, {a3}, {b3}",
                "subs {t0}, {s0}, {p0}",
                "sbcs {t1}, {s1}, {p1}",
                "sbcs {t2}, {s2}, {p2}",
                "sbcs {t3}, {s3}, {p3}",
                "csel {s0}, {t0}, {s0}, cs",
                "csel {s1}, {t1}, {s1}, cs",
                "csel {s2}, {t2}, {s2}, cs",
                "csel {s3}, {t3}, {s3}, cs",
                a0 = in(reg) al[0],
                a1 = in(reg) al[1],
                a2 = in(reg) al[2],
                a3 = in(reg) al[3],
                b0 = in(reg) bl[0],
                b1 = in(reg) bl[1],
                b2 = in(reg) bl[2],
                b3 = in(reg) bl[3],
                p0 = in(reg) FQ_MODULUS[0],
                p1 = in(reg) FQ_MODULUS[1],
                p2 = in(reg) FQ_MODULUS[2],
                p3 = in(reg) FQ_MODULUS[3],
                s0 = out(reg) r0,
                s1 = out(reg) r1,
                s2 = out(reg) r2,
                s3 = out(reg) r3,
                t0 = out(reg) _,
                t1 = out(reg) _,
                t2 = out(reg) _,
                t3 = out(reg) _,
                options(pure, nomem, nostack),
            );
        }
        from_limbs([r0, r1, r2, r3])
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a + b
    }
}

/// Branchless BN254 `Fq` subtraction (`(a - b) mod p`).
#[inline(always)]
pub fn fq_sub_fast(a: Fq, b: Fq) -> Fq {
    #[cfg(target_arch = "aarch64")]
    {
        let al = a.0.0;
        let bl = b.0.0;
        let (r0, r1, r2, r3): (u64, u64, u64, u64);
        // SAFETY: Pure register-to-register aarch64 arithmetic with no memory access.
        unsafe {
            core::arch::asm!(
                "subs {d0}, {a0}, {b0}",
                "sbcs {d1}, {a1}, {b1}",
                "sbcs {d2}, {a2}, {b2}",
                "sbcs {d3}, {a3}, {b3}",
                // Save carry (CS = no borrow, CC = borrow) via CSETM mask:
                // mask = 0 if no borrow, all-ones if borrow.
                "sbc  {mask}, xzr, xzr",
                "and  {t0}, {p0}, {mask}",
                "and  {t1}, {p1}, {mask}",
                "and  {t2}, {p2}, {mask}",
                "and  {t3}, {p3}, {mask}",
                "adds {d0}, {d0}, {t0}",
                "adcs {d1}, {d1}, {t1}",
                "adcs {d2}, {d2}, {t2}",
                "adc  {d3}, {d3}, {t3}",
                a0 = in(reg) al[0],
                a1 = in(reg) al[1],
                a2 = in(reg) al[2],
                a3 = in(reg) al[3],
                b0 = in(reg) bl[0],
                b1 = in(reg) bl[1],
                b2 = in(reg) bl[2],
                b3 = in(reg) bl[3],
                p0 = in(reg) FQ_MODULUS[0],
                p1 = in(reg) FQ_MODULUS[1],
                p2 = in(reg) FQ_MODULUS[2],
                p3 = in(reg) FQ_MODULUS[3],
                d0 = out(reg) r0,
                d1 = out(reg) r1,
                d2 = out(reg) r2,
                d3 = out(reg) r3,
                mask = out(reg) _,
                t0 = out(reg) _,
                t1 = out(reg) _,
                t2 = out(reg) _,
                t3 = out(reg) _,
                options(pure, nomem, nostack),
            );
        }
        from_limbs([r0, r1, r2, r3])
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a - b
    }
}

/// Single-limb CIOS multiply-accumulate + Montgomery reduction step on `aarch64`:
/// computes `(t + a * bi + m * p) >> 64` where `m = (t[0] + a[0] * bi) * FQ_INV mod 2^64`.
///
/// Because `p < 2^254`, `t < 2p < 2^255` holds as a strict invariant across all 4 steps
/// without needing a 5th accumulator limb.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn cios_step(t: &mut [u64; 4], a: &[u64; 4], bi: u64) {
    let mut r0 = t[0];
    let mut r1 = t[1];
    let mut r2 = t[2];
    let mut r3 = t[3];
    // SAFETY: Pure register-to-register aarch64 arithmetic with read-only pointer to `a` and `FQ_MODULUS`.
    unsafe {
        core::arch::asm!(
            // Load a[0..4] and compute t + a * bi -> (r0, r1, r2, r3, c_hi)
            "ldp  {a0}, {a1}, [{a_ptr}]",
            "ldp  {a2}, {a3}, [{a_ptr}, #16]",

            "mul   {lo}, {a0}, {bi}",
            "umulh {hi}, {a0}, {bi}",
            "adds  {r0}, {r0}, {lo}",
            "adcs  {r1}, {r1}, {hi}",
            "adcs  {r2}, {r2}, xzr",
            "adcs  {r3}, {r3}, xzr",
            "adc   {chi}, xzr, xzr",

            "mul   {lo}, {a1}, {bi}",
            "umulh {hi}, {a1}, {bi}",
            "adds  {r1}, {r1}, {lo}",
            "adcs  {r2}, {r2}, {hi}",
            "adcs  {r3}, {r3}, xzr",
            "adc   {chi}, {chi}, xzr",

            "mul   {lo}, {a2}, {bi}",
            "umulh {hi}, {a2}, {bi}",
            "adds  {r2}, {r2}, {lo}",
            "adcs  {r3}, {r3}, {hi}",
            "adc   {chi}, {chi}, xzr",

            "mul   {lo}, {a3}, {bi}",
            "umulh {hi}, {a3}, {bi}",
            "adds  {r3}, {r3}, {lo}",
            "adc   {chi}, {chi}, {hi}",

            // m = r0 * FQ_INV mod 2^64
            "mul   {m}, {r0}, {inv}",

            // Load p[0..4] and compute (r + m * p) >> 64
            "ldp  {a0}, {a1}, [{p_ptr}]",
            "ldp  {a2}, {a3}, [{p_ptr}, #16]",

            "mul   {lo}, {a0}, {m}",
            "umulh {hi}, {a0}, {m}",
            "adds  xzr, {r0}, {lo}",
            "adcs  {r0}, {r1}, {hi}",
            "adcs  {r1}, {r2}, xzr",
            "adcs  {r2}, {r3}, xzr",
            "adc   {r3}, {chi}, xzr",

            "mul   {lo}, {a1}, {m}",
            "umulh {hi}, {a1}, {m}",
            "adds  {r0}, {r0}, {lo}",
            "adcs  {r1}, {r1}, {hi}",
            "adcs  {r2}, {r2}, xzr",
            "adc   {r3}, {r3}, xzr",

            "mul   {lo}, {a2}, {m}",
            "umulh {hi}, {a2}, {m}",
            "adds  {r1}, {r1}, {lo}",
            "adcs  {r2}, {r2}, {hi}",
            "adc   {r3}, {r3}, xzr",

            "mul   {lo}, {a3}, {m}",
            "umulh {hi}, {a3}, {m}",
            "adds  {r2}, {r2}, {lo}",
            "adc   {r3}, {r3}, {hi}",

            a_ptr = in(reg) a.as_ptr(),
            p_ptr = in(reg) FQ_MODULUS.as_ptr(),
            bi = in(reg) bi,
            inv = in(reg) FQ_INV,
            r0 = inout(reg) r0,
            r1 = inout(reg) r1,
            r2 = inout(reg) r2,
            r3 = inout(reg) r3,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            lo = out(reg) _,
            hi = out(reg) _,
            chi = out(reg) _,
            m = out(reg) _,
            options(readonly, nostack),
        );
    }
    t[0] = r0;
    t[1] = r1;
    t[2] = r2;
    t[3] = r3;
}

/// Branchless conditional reduction `if t >= p { t -= p }` on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn reduce_once_aarch64(t: [u64; 4]) -> [u64; 4] {
    let (r0, r1, r2, r3): (u64, u64, u64, u64);
    // SAFETY: Pure register-to-register aarch64 arithmetic with no memory access.
    unsafe {
        core::arch::asm!(
            "subs {t0}, {s0}, {p0}",
            "sbcs {t1}, {s1}, {p1}",
            "sbcs {t2}, {s2}, {p2}",
            "sbcs {t3}, {s3}, {p3}",
            "csel {s0}, {t0}, {s0}, cs",
            "csel {s1}, {t1}, {s1}, cs",
            "csel {s2}, {t2}, {s2}, cs",
            "csel {s3}, {t3}, {s3}, cs",
            s0 = inout(reg) t[0] => r0,
            s1 = inout(reg) t[1] => r1,
            s2 = inout(reg) t[2] => r2,
            s3 = inout(reg) t[3] => r3,
            p0 = in(reg) FQ_MODULUS[0],
            p1 = in(reg) FQ_MODULUS[1],
            p2 = in(reg) FQ_MODULUS[2],
            p3 = in(reg) FQ_MODULUS[3],
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    [r0, r1, r2, r3]
}

/// Unreduced 256-bit addition on `aarch64`: for `a, b in [0, p)`, returns `a + b in [0, 2p)`
/// in 4 instructions without conditional subtraction (safe direct input to `cios_step` since
/// `2p < 2^255` and `(2p)^2 / 2^256 + p < 2p`, with intermediate limb sums staying `< 3p < 2^256`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fq_add_unreduced_limbs(al: [u64; 4], bl: [u64; 4]) -> [u64; 4] {
    let (r0, r1, r2, r3): (u64, u64, u64, u64);
    // SAFETY: Pure register-to-register aarch64 arithmetic with no memory access.
    unsafe {
        core::arch::asm!(
            "adds {s0}, {a0}, {b0}",
            "adcs {s1}, {a1}, {b1}",
            "adcs {s2}, {a2}, {b2}",
            "adc  {s3}, {a3}, {b3}",
            a0 = in(reg) al[0],
            a1 = in(reg) al[1],
            a2 = in(reg) al[2],
            a3 = in(reg) al[3],
            b0 = in(reg) bl[0],
            b1 = in(reg) bl[1],
            b2 = in(reg) bl[2],
            b3 = in(reg) bl[3],
            s0 = out(reg) r0,
            s1 = out(reg) r1,
            s2 = out(reg) r2,
            s3 = out(reg) r3,
            options(pure, nomem, nostack),
        );
    }
    [r0, r1, r2, r3]
}

/// Hand-tuned `aarch64` CIOS Montgomery multiplication accepting lazy `[0, 2p)` inputs.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fq_mul_lazy_limbs(al: [u64; 4], bl: [u64; 4]) -> Fq {
    let mut t = [0u64; 4];
    cios_step(&mut t, &al, bl[0]);
    cios_step(&mut t, &al, bl[1]);
    cios_step(&mut t, &al, bl[2]);
    cios_step(&mut t, &al, bl[3]);
    from_limbs(reduce_once_aarch64(t))
}

/// Hand-tuned `aarch64` CIOS Montgomery multiplication in BN254 `Fq`.
#[inline(always)]
pub fn fq_mul_fast(a: Fq, b: Fq) -> Fq {
    #[cfg(target_arch = "aarch64")]
    {
        fq_mul_lazy_limbs(a.0.0, b.0.0)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b
    }
}

/// Hand-tuned `aarch64` Montgomery squaring in BN254 `Fq`.
#[inline(always)]
pub fn fq_sqr_fast(a: Fq) -> Fq {
    fq_mul_fast(a, a)
}

/// Fast `Fq2` addition using `aarch64` `Fq` asm primitives.
#[inline(always)]
pub fn fq2_add_fast(a: Fq2, b: Fq2) -> Fq2 {
    Fq2::new(fq_add_fast(a.c0, b.c0), fq_add_fast(a.c1, b.c1))
}

/// Fast `Fq2` subtraction using `aarch64` `Fq` asm primitives.
#[inline(always)]
pub fn fq2_sub_fast(a: Fq2, b: Fq2) -> Fq2 {
    Fq2::new(fq_sub_fast(a.c0, b.c0), fq_sub_fast(a.c1, b.c1))
}

/// Fast Karatsuba `Fq2` multiplication (`u^2 = -1`: 3 `Fq` muls + lazy `[0, 2p)` sums).
#[inline(always)]
pub fn fq2_mul_fast(a: Fq2, b: Fq2) -> Fq2 {
    let v0 = fq_mul_fast(a.c0, b.c0);
    let v1 = fq_mul_fast(a.c1, b.c1);
    let c0 = fq_sub_fast(v0, v1);
    #[cfg(target_arch = "aarch64")]
    let s = fq_mul_lazy_limbs(
        fq_add_unreduced_limbs(a.c0.0.0, a.c1.0.0),
        fq_add_unreduced_limbs(b.c0.0.0, b.c1.0.0),
    );
    #[cfg(not(target_arch = "aarch64"))]
    let s = fq_mul_fast(fq_add_fast(a.c0, a.c1), fq_add_fast(b.c0, b.c1));
    let c1 = fq_sub_fast(fq_sub_fast(s, v0), v1);
    Fq2::new(c0, c1)
}

/// Fast complex `Fq2` squaring (`u^2 = -1`: 2 `Fq` muls + lazy `[0, 2p)` sums).
#[inline(always)]
pub fn fq2_sqr_fast(a: Fq2) -> Fq2 {
    #[cfg(target_arch = "aarch64")]
    {
        let diff = fq_sub_fast(a.c0, a.c1);
        let c0 = fq_mul_lazy_limbs(fq_add_unreduced_limbs(a.c0.0.0, a.c1.0.0), diff.0.0);
        let c1 = fq_mul_lazy_limbs(fq_add_unreduced_limbs(a.c0.0.0, a.c0.0.0), a.c1.0.0);
        Fq2::new(c0, c1)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let c0 = fq_mul_fast(fq_add_fast(a.c0, a.c1), fq_sub_fast(a.c0, a.c1));
        let ab = fq_mul_fast(a.c0, a.c1);
        let c1 = fq_add_fast(ab, ab);
        Fq2::new(c0, c1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{Field, One, Zero};

    #[test]
    fn aarch64_fq_matches_arkworks_on_boundaries_and_random_inputs() {
        let p_minus_1 = -Fq::one();
        let edges = [
            Fq::zero(),
            Fq::one(),
            p_minus_1,
            Fq::from(2u64),
            -Fq::from(2u64),
            Fq::from(0xdead_beef_cafe_babe_u64),
        ];
        for &a in &edges {
            for &b in &edges {
                assert_eq!(fq_add_fast(a, b), a + b);
                assert_eq!(fq_sub_fast(a, b), a - b);
                assert_eq!(fq_mul_fast(a, b), a * b);
            }
            assert_eq!(fq_sqr_fast(a), a.square());
        }

        // Deterministic PRNG sweep of 4,096 random pairs.
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        let mut cur_a = Fq::from(7u64);
        let mut cur_b = Fq::from(11u64);
        for _ in 0..4096 {
            cur_a = cur_a * Fq::from(next_u64()) + Fq::from(next_u64());
            cur_b = cur_b * Fq::from(next_u64()) + Fq::from(next_u64());
            assert_eq!(fq_add_fast(cur_a, cur_b), cur_a + cur_b);
            assert_eq!(fq_sub_fast(cur_a, cur_b), cur_a - cur_b);
            assert_eq!(fq_mul_fast(cur_a, cur_b), cur_a * cur_b);
            assert_eq!(fq_sqr_fast(cur_a), cur_a.square());

            let q_a = Fq2::new(cur_a, cur_b);
            let q_b = Fq2::new(cur_b, cur_a + p_minus_1);
            assert_eq!(fq2_add_fast(q_a, q_b), q_a + q_b);
            assert_eq!(fq2_sub_fast(q_a, q_b), q_a - q_b);
            assert_eq!(fq2_mul_fast(q_a, q_b), q_a * q_b);
            assert_eq!(fq2_sqr_fast(q_a), q_a.square());
        }
        // Boundary Fq2 test: (p-1) + (p-1)u squared & multiplied
        let max_q = Fq2::new(p_minus_1, p_minus_1);
        assert_eq!(fq2_mul_fast(max_q, max_q), max_q * max_q);
        assert_eq!(fq2_sqr_fast(max_q), max_q.square());
    }
}
