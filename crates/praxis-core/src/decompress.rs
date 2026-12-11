//! Fast BN254 point decompression on the CPU for the decrypt folds.
//!
//! Square roots dominate decryption once Kangaroo is on the GPU. This module computes them
//! with fixed-window exponentiation (`Fq`) and a two-exponentiation complex method (`Fq2`).
//! Every candidate root is verified against the curve equation, and anything unusual
//! (flags, non-canonical x, non-residue) is delegated to arkworks so results and errors are
//! identical to the reference path. A CUDA device decompresses whole rows itself (see
//! `fold_rows_device` in `wire`) and hands back what it does not vouch for.

use std::sync::OnceLock;

use ark_bn254::{Fq, Fq2, G1Affine, G2Affine};
use ark_ec::short_weierstrass::SWCurveConfig;
use ark_ff::{BigInt, BigInteger, Field, PrimeField, Zero};
use ark_serialize::CanonicalDeserialize;

use crate::error::{PraxisError, Result};

struct Consts {
    /// `(p + 1) / 4`
    e_sqrt: [u64; 4],
    /// `(p - 3) / 4`
    e_inv_sqrt: [u64; 4],
    half: Fq,
}

fn consts() -> &'static Consts {
    static C: OnceLock<Consts> = OnceLock::new();
    C.get_or_init(|| {
        let mut e1 = Fq::MODULUS;
        e1.add_with_carry(&BigInt::<4>::from(1u64));
        e1.div2();
        e1.div2();
        let mut e3 = e1;
        e3.sub_with_borrow(&BigInt::<4>::from(1u64));
        Consts {
            e_sqrt: e1.0,
            e_inv_sqrt: e3.0,
            half: Fq::from(2u64).inverse().expect("2 is invertible"),
        }
    })
}

/// `a^e` with a fixed 4-bit window (254 squarings + 64 multiplications).
fn pow_w4(a: Fq, e: &[u64; 4]) -> Fq {
    let mut tbl = [Fq::ONE; 16];
    for i in 1..16 {
        tbl[i] = tbl[i - 1] * a;
    }
    let mut r = Fq::ONE;
    for nib in (0..64).rev() {
        if nib != 63 {
            r.square_in_place();
            r.square_in_place();
            r.square_in_place();
            r.square_in_place();
        }
        let d = ((e[nib / 16] >> ((nib % 16) * 4)) & 15) as usize;
        if d != 0 {
            r *= tbl[d];
        }
    }
    r
}

fn g1_rhs(x: Fq) -> Fq {
    x.square() * x + <ark_bn254::g1::Config as SWCurveConfig>::COEFF_B
}

fn g2_rhs(x: Fq2) -> Fq2 {
    x.square() * x + <ark_bn254::g2::Config as SWCurveConfig>::COEFF_B
}

/// Candidate square root of `a` in `Fq2 = Fq[u]/(u^2 + 1)` using two `Fq` exponentiations.
/// The result is only meaningful when `a.c1 != 0` and `a` is a square; callers must verify.
fn fq2_sqrt_candidate(a: Fq2) -> Fq2 {
    let c = consts();
    let norm = a.c0.square() + a.c1.square();
    let alpha = pow_w4(norm, &c.e_sqrt);
    let delta = (a.c0 + alpha) * c.half;
    // t = delta^((p-3)/4): x0 = delta * t is sqrt(delta) or sqrt(-delta), and 1/x0 = ±t.
    let t = pow_w4(delta, &c.e_inv_sqrt);
    let x0 = delta * t;
    let other = a.c1 * c.half * t;
    if x0.square() == delta {
        Fq2::new(x0, other)
    } else {
        Fq2::new(-other, x0)
    }
}

/// Parses a canonical base-field coordinate from 32 little-endian bytes.
fn parse_fq(bytes: &[u8]) -> Option<Fq> {
    let mut limbs = [0u64; 4];
    for (l, c) in limbs.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *l = u64::from_le_bytes(*c);
    }
    Fq::from_bigint(BigInt(limbs))
}

fn split_flags(slot: &[u8], buf: &mut [u8]) -> Option<bool> {
    if slot.len() != buf.len() {
        return None;
    }
    buf.copy_from_slice(slot);
    let last = buf.len() - 1;
    let flags = buf[last] >> 6;
    buf[last] &= 0x3f;
    match flags {
        0b00 => Some(false),
        0b10 => Some(true),
        _ => None,
    }
}

fn g1_err(e: ark_serialize::SerializationError) -> PraxisError {
    PraxisError::DecryptionError(format!("G1 deserialize failed: {e}"))
}

fn g2_err(e: ark_serialize::SerializationError) -> PraxisError {
    PraxisError::DecryptionError(format!("G2 deserialize failed: {e}"))
}

fn g1_reference(slot: &[u8]) -> Result<G1Affine> {
    if slot.len() != 32 {
        return Err(g1_err(ark_serialize::SerializationError::InvalidData));
    }
    if (slot[31] & 0x40) != 0 && (slot[31] != 0x40 || slot[..31].iter().any(|&b| b != 0)) {
        return Err(PraxisError::DecryptionError(
            "G1 deserialize failed: non-canonical infinity encoding".into(),
        ));
    }
    G1Affine::deserialize_compressed(slot).map_err(g1_err)
}

fn g2_reference(slot: &[u8]) -> Result<G2Affine> {
    if slot.len() != 64 {
        return Err(g2_err(ark_serialize::SerializationError::InvalidData));
    }
    if (slot[63] & 0x40) != 0 && (slot[63] != 0x40 || slot[..63].iter().any(|&b| b != 0)) {
        return Err(PraxisError::DecryptionError(
            "G2 deserialize failed: non-canonical infinity encoding".into(),
        ));
    }
    let aff = G2Affine::deserialize_compressed_unchecked(slot).map_err(g2_err)?;
    if !aff.is_on_curve() {
        return Err(PraxisError::DecryptionError(
            "G2 point is not on curve".into(),
        ));
    }
    Ok(aff)
}

fn g1_parse(slot: &[u8]) -> Option<(Fq, bool)> {
    let mut buf = [0u8; 32];
    let largest = split_flags(slot, &mut buf)?;
    Some((parse_fq(&buf)?, largest))
}

fn g2_parse(slot: &[u8]) -> Option<(Fq2, bool)> {
    let mut buf = [0u8; 64];
    let largest = split_flags(slot, &mut buf)?;
    Some((
        Fq2::new(parse_fq(&buf[..32])?, parse_fq(&buf[32..])?),
        largest,
    ))
}

fn g1_finish(slot: &[u8], x: Fq, largest: bool, y: Fq) -> Result<G1Affine> {
    if y.square() != g1_rhs(x) {
        return g1_reference(slot);
    }
    let neg = -y;
    let y = if (y > neg) == largest { y } else { neg };
    Ok(G1Affine::new_unchecked(x, y))
}

fn g2_finish(slot: &[u8], x: Fq2, largest: bool, y: Fq2) -> Result<G2Affine> {
    if y.square() != g2_rhs(x) {
        return g2_reference(slot);
    }
    let neg = -y;
    let y = if (y > neg) == largest { y } else { neg };
    Ok(G2Affine::new_unchecked(x, y))
}

pub(crate) fn g1_decompress(slot: &[u8]) -> Result<G1Affine> {
    match g1_parse(slot) {
        Some((x, largest)) => {
            let y = pow_w4(g1_rhs(x), &consts().e_sqrt);
            g1_finish(slot, x, largest, y)
        }
        None => g1_reference(slot),
    }
}

/// Decompresses a G2 point and checks it is on the curve (no subgroup check).
pub(crate) fn g2_decompress(slot: &[u8]) -> Result<G2Affine> {
    match g2_parse(slot) {
        Some((x, largest)) => {
            let rhs = g2_rhs(x);
            if rhs.c1.is_zero() {
                return g2_reference(slot);
            }
            g2_finish(slot, x, largest, fq2_sqrt_candidate(rhs))
        }
        None => g2_reference(slot),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Fr, G1Projective, G2Projective};
    use ark_ec::{CurveGroup, PrimeGroup};
    use ark_ff::UniformRand;
    use ark_serialize::CanonicalSerialize;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn matches_arkworks_on_valid_and_invalid_slots() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut g1 = Vec::new();
        let mut g2 = Vec::new();
        for i in 0..3000u64 {
            let s = if i == 0 {
                Fr::zero()
            } else {
                Fr::rand(&mut rng)
            };
            let mut b = Vec::new();
            (G1Projective::generator() * s)
                .into_affine()
                .serialize_compressed(&mut b)
                .unwrap();
            g1.push(b);
            let mut b = Vec::new();
            (G2Projective::generator() * s)
                .into_affine()
                .serialize_compressed(&mut b)
                .unwrap();
            g2.push(b);
        }
        // Corrupt some slots: x off-curve, non-canonical x, bad flags.
        for k in 1..200 {
            g1[k * 7][k % 31] ^= 1 << (k % 8);
            g2[k * 7][k % 63] ^= 1 << (k % 8);
        }
        g1[5] = vec![0xff; 32];
        g2[5] = vec![0xff; 64];
        for (i, s) in g1.iter().enumerate() {
            assert_eq!(g1_decompress(s).ok(), g1_reference(s).ok(), "g1 {i}");
        }
        for (i, s) in g2.iter().enumerate() {
            assert_eq!(g2_decompress(s).ok(), g2_reference(s).ok(), "g2 {i}");
        }
        // The corruptions above must leave both valid and rejected slots.
        for ok in [true, false] {
            assert!(g1.iter().any(|s| g1_reference(s).is_ok() == ok));
            assert!(g2.iter().any(|s| g2_reference(s).is_ok() == ok));
        }
    }

    #[test]
    fn rejects_wrong_slot_lengths_even_after_a_valid_infinity() {
        let mut g1 = [0; 33];
        g1[31] = 0x40;
        let mut g2 = [0; 65];
        g2[63] = 0x40;
        for len in [0, 31, 33] {
            assert!(matches!(
                g1_decompress(&g1[..len]),
                Err(PraxisError::DecryptionError(_))
            ));
        }
        for len in [0, 63, 65] {
            assert!(matches!(
                g2_decompress(&g2[..len]),
                Err(PraxisError::DecryptionError(_))
            ));
        }
    }

    #[test]
    fn rejects_non_canonical_infinity_encodings() {
        use ark_ec::AffineRepr;
        let mut g1_inf = [0u8; 32];
        g1_inf[31] = 0x40;
        assert!(g1_decompress(&g1_inf).unwrap().is_zero());

        let mut g1_bad_payload = g1_inf;
        g1_bad_payload[0] = 1;
        assert!(g1_decompress(&g1_bad_payload).is_err());

        let mut g1_bad_flag = g1_inf;
        g1_bad_flag[31] = 0xc0;
        assert!(g1_decompress(&g1_bad_flag).is_err());

        let mut g2_inf = [0u8; 64];
        g2_inf[63] = 0x40;
        assert!(g2_decompress(&g2_inf).unwrap().is_zero());

        let mut g2_bad_payload = g2_inf;
        g2_bad_payload[0] = 1;
        assert!(g2_decompress(&g2_bad_payload).is_err());

        let mut g2_bad_flag = g2_inf;
        g2_bad_flag[63] = 0xc0;
        assert!(g2_decompress(&g2_bad_flag).is_err());
    }
}
