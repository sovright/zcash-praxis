//! Koshelev batch point compression for BN254 `G1` triples (`[Kos21, Kos25]`).
//!
//! Packs 3 BN254 `G1Affine` points into a **96-byte (768-bit) self-framing record**
//! (exact same 32 bytes/point as standard compressed `G1`), decompressed using a
//! **single sixth root in `Fq`** instead of 3 separate square roots (~2.5× less
//! arithmetic per point).
//!
//! ## Wire Layout (96 bytes per 3 `G1` points)
//! - **Koshelev mode** (marked by `(rec[31] & 0xc0) == 0xc0`, impossible in standard
//!   arkworks `SWFlags`):
//!   - Bytes `0..32`:  `u2 = x2 / x1` (254 bits LE) | `0xc0` in byte 31
//!   - Bytes `32..64`: `u3 = x3 / x1` (254 bits LE) | `(k & 3) << 6` in byte 63
//!   - Bytes `64..96`: `s = (v3 - 1) / (v2 - 1)` (254 bits LE) | `((k >> 2) & 1) << 6` in byte 95
//!
//!   Here `k ∈ {0..5}` is the canonical rank of `t = y1 / x1` among the 6 sixth roots
//!   `{t * zeta6^m}`. Compression requires **zero exponentiations** (only a shared
//!   Montgomery batch inversion + 2 muls + 3 negations per triple).
//! - **Self-framing fallback** (when any point is infinity or a degenerate denominator
//!   vanishes, probability ~`1/p` on random points):
//!   - Stores the 3 standard 32-byte arkworks compressed `G1` points directly in `0..96`.

use ark_bn254::{Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::AffineRepr;
use ark_ff::{BigInt, Field, One, PrimeField, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, SerializationError};
use rayon::prelude::*;

use super::GpuBackend;
use crate::aarch64_fq::{fq_add_fast, fq_mul_fast, fq_sqr_fast, fq_sub_fast};
use crate::booth::{
    batch_enc1_affine_batched_cpu, batch_enc2_affine_batched_cpu, batch_inversion_serial,
};
#[cfg(target_os = "macos")]
use crate::fq_mont::GpuU256;

/// 6^{-1} mod ((p - 1) / 18) for BN254 sixth-root extraction.
const SIXTH_ROOT_EXP: [u64; 4] = [
    0x8069_cd98_c2e9_5794,
    0x0962_6f99_b1df_5799,
    0x43ca_d3d1_ee4a_ba9c,
    0x023d_885f_647f_ed57,
];

/// Primitive 9th root of unity `eta9` and `eta9^2` in canonical form.
#[inline]
fn eta9() -> Fq {
    Fq::from_bigint(BigInt([
        0xf814_a485_8404_5d1b,
        0x6c5b_bc0a_82ef_e67e,
        0xbd1b_1670_0b09_8668,
        0x1cdb_58ce_0c8d_774a,
    ]))
    .expect("valid eta9")
}

#[inline]
fn eta9_sq() -> Fq {
    Fq::from_bigint(BigInt([
        0xc76a_943b_e21e_5919,
        0x685a_d354_a538_4d15,
        0x5374_25ab_7226_92d3,
        0x1408_9413_642a_493f,
    ]))
    .expect("valid eta9^2")
}

/// Primitive 6th root of unity `zeta6` and `zeta6^2` in canonical form.
#[inline]
fn zeta6_1() -> Fq {
    Fq::from_bigint(BigInt([
        0xe4bd_44e5_607c_fd49,
        0xc28f_069f_bb96_6e3d,
        0x5e6d_d9e7_e0ac_ccb0,
        0x3064_4e72_e131_a029,
    ]))
    .expect("valid zeta6^1")
}

#[inline]
fn zeta6_2() -> Fq {
    Fq::from_bigint(BigInt([
        0xe4bd_44e5_607c_fd48,
        0xc28f_069f_bb96_6e3d,
        0x5e6d_d9e7_e0ac_ccb0,
        0x3064_4e72_e131_a029,
    ]))
    .expect("valid zeta6^2")
}

#[inline]
fn write_fq_le(v: Fq, dst: &mut [u8]) {
    let limbs = v.into_bigint().0;
    for (i, &w) in limbs.iter().enumerate() {
        dst[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
}

#[inline]
fn read_fq_le_masked(src: &[u8]) -> Option<Fq> {
    let mut limbs = [0u64; 4];
    for (i, slot) in limbs.iter_mut().enumerate() {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&src[i * 8..(i + 1) * 8]);
        *slot = u64::from_le_bytes(buf);
    }
    limbs[3] &= 0x3fff_ffff_ffff_ffff;
    Fq::from_bigint(BigInt(limbs))
}

#[inline]
fn fq_sixth_root_cpu(z: Fq) -> Option<Fq> {
    let r = z.pow(SIXTH_ROOT_EXP);
    let r2 = fq_sqr_fast(r);
    if fq_mul_fast(fq_sqr_fast(r2), r2) == z {
        return Some(r);
    }
    let r_e1 = fq_mul_fast(r, eta9());
    let r2_1 = fq_sqr_fast(r_e1);
    if fq_mul_fast(fq_sqr_fast(r2_1), r2_1) == z {
        return Some(r_e1);
    }
    let r_e2 = fq_mul_fast(r, eta9_sq());
    let r2_2 = fq_sqr_fast(r_e2);
    if fq_mul_fast(fq_sqr_fast(r2_2), r2_2) == z {
        return Some(r_e2);
    }
    None
}

/// Rank `k ∈ 0..6` of `t` among `{t * zeta6^m}` in canonical integer ordering.
#[inline]
fn sixth_root_rank(t: Fq, z1: Fq, z2: Fq) -> u8 {
    let t1 = fq_mul_fast(t, z1);
    let t2 = fq_mul_fast(t, z2);
    let cands = [t, t1, t2, -t, -t1, -t2];
    let t_bi = t.into_bigint();
    let mut rank = 0u8;
    for &c in &cands[1..] {
        if c.into_bigint() < t_bi {
            rank += 1;
        }
    }
    rank
}

/// Select the unique element of `{t0 * zeta6^m}` with canonical rank `want_rank ∈ 0..6`.
#[inline]
fn select_sixth_root_by_rank(t0: Fq, want_rank: u8, z1: Fq, z2: Fq) -> Fq {
    let t1 = fq_mul_fast(t0, z1);
    let t2 = fq_mul_fast(t0, z2);
    let cands = [t0, t1, t2, -t0, -t1, -t2];
    let bis = cands.map(|c| c.into_bigint());
    for m in 0..6 {
        let mut rank = 0u8;
        for j in 0..6 {
            if j != m && bis[j] < bis[m] {
                rank += 1;
            }
        }
        if rank == want_rank {
            return cands[m];
        }
    }
    t0
}

fn write_fallback_triple(pts: &[G1Affine; 3], dst: &mut [u8]) -> Result<(), SerializationError> {
    for (i, pt) in pts.iter().enumerate() {
        let mut slot = &mut dst[i * 32..(i + 1) * 32];
        pt.serialize_compressed(&mut slot)?;
    }
    Ok(())
}

/// Batch-compress `3 * num_records` `G1Affine` points into `96 * num_records` bytes
/// using Koshelev's sixth-root 3-point encoding (zero exponentiations, shared batch inversion).
pub fn koshelev_compress_g1_triples(pts: &[G1Affine]) -> Result<Vec<u8>, SerializationError> {
    if !pts.len().is_multiple_of(3) {
        return Err(SerializationError::InvalidData);
    }
    let num_records = pts.len() / 3;
    let mut out = vec![0u8; num_records * 96];
    if num_records == 0 {
        return Ok(out);
    }

    let z1 = zeta6_1();
    let z2 = zeta6_2();
    let one = Fq::one();

    const CHUNK_RECS: usize = 512;
    out.par_chunks_mut(CHUNK_RECS * 96)
        .zip(pts.par_chunks(CHUNK_RECS * 3))
        .try_for_each(|(out_chunk, pt_chunk)| -> Result<(), SerializationError> {
            let n = pt_chunk.len() / 3;
            // Collect (x1, y1, y2 - y1) to batch-invert in one shot (3 inversions per record).
            let mut inv_buf = Vec::with_capacity(n * 3);
            let mut valid = vec![false; n];
            for i in 0..n {
                let p1 = pt_chunk[i * 3];
                let p2 = pt_chunk[i * 3 + 1];
                let p3 = pt_chunk[i * 3 + 2];
                if let (Some((x1, y1)), Some((_x2, y2)), Some((_x3, _y3))) =
                    (p1.xy(), p2.xy(), p3.xy())
                {
                    let dy21 = fq_sub_fast(y2, y1);
                    if !x1.is_zero() && !y1.is_zero() && !dy21.is_zero() {
                        valid[i] = true;
                        inv_buf.push(x1);
                        inv_buf.push(y1);
                        inv_buf.push(dy21);
                    }
                }
            }
            batch_inversion_serial(&mut inv_buf);

            let mut inv_cursor = 0usize;
            for i in 0..n {
                let rec = &mut out_chunk[i * 96..(i + 1) * 96];
                let triple = [pt_chunk[i * 3], pt_chunk[i * 3 + 1], pt_chunk[i * 3 + 2]];
                if !valid[i] {
                    write_fallback_triple(&triple, rec)?;
                    continue;
                }
                let inv_x1 = inv_buf[inv_cursor];
                let inv_y1 = inv_buf[inv_cursor + 1];
                let inv_dy21 = inv_buf[inv_cursor + 2];
                inv_cursor += 3;

                let (x1, y1) = triple[0].xy().unwrap();
                let (x2, _y2) = triple[1].xy().unwrap();
                let (x3, y3) = triple[2].xy().unwrap();

                let u2 = fq_mul_fast(x2, inv_x1);
                let u3 = fq_mul_fast(x3, inv_x1);
                // s = (v3 - 1) / (v2 - 1) = (y3 - y1) / (y2 - y1)
                let s = fq_mul_fast(fq_sub_fast(y3, y1), inv_dy21);

                // Check non-degeneracy of decompressor denominator D * M != 0.
                let b_val = fq_sub_fast(fq_mul_fast(fq_sqr_fast(u2), u2), one);
                let a_val = fq_sub_fast(fq_mul_fast(fq_sqr_fast(u3), u3), one);
                let s2 = fq_sqr_fast(s);
                let d_val = fq_sub_fast(a_val, fq_mul_fast(s2, b_val));
                let rn = {
                    let t = fq_mul_fast(
                        fq_mul_fast(s, fq_sub_fast(one, s)),
                        fq_sub_fast(fq_mul_fast(s, b_val), a_val),
                    );
                    let t2 = fq_add_fast(t, t);
                    fq_add_fast(t2, t2)
                };
                let d2 = fq_sqr_fast(d_val);
                let m_val = fq_mul_fast(fq_sqr_fast(rn), fq_sub_fast(d2, rn));
                if d_val.is_zero() || m_val.is_zero() {
                    write_fallback_triple(&triple, rec)?;
                    continue;
                }

                let t = fq_mul_fast(y1, inv_x1);
                let k = sixth_root_rank(t, z1, z2);
                debug_assert!(k < 6);
                let _ = (x1, inv_y1);

                write_fq_le(u2, &mut rec[0..32]);
                write_fq_le(u3, &mut rec[32..64]);
                write_fq_le(s, &mut rec[64..96]);
                rec[31] |= 0xc0; // Koshelev marker
                rec[63] |= (k & 3) << 6;
                rec[95] |= ((k >> 2) & 1) << 6;
            }
            Ok(())
        })?;

    Ok(out)
}

/// CPU batch-decompression of 96-byte Koshelev `G1` triple records (1 sixth root per 3 points,
/// shared Montgomery batch inversion per chunk).
pub fn koshelev_decompress_g1_triples_cpu(
    records: &[u8],
) -> Result<Vec<G1Affine>, SerializationError> {
    if !records.len().is_multiple_of(96) {
        return Err(SerializationError::InvalidData);
    }
    let num_records = records.len() / 96;
    if num_records == 0 {
        return Ok(Vec::new());
    }

    let z1 = zeta6_1();
    let z2 = zeta6_2();
    let one = Fq::one();
    let three = Fq::from(3u64);

    let mut out = vec![G1Affine::identity(); num_records * 3];
    const CHUNK_RECS: usize = 256;

    out.par_chunks_mut(CHUNK_RECS * 3)
        .zip(records.par_chunks(CHUNK_RECS * 96))
        .try_for_each(|(out_chunk, rec_chunk)| -> Result<(), SerializationError> {
            let n = rec_chunk.len() / 96;
            struct Prep {
                u2: Fq,
                u3: Fq,
                s: Fq,
                d: Fq,
                nv: Fq,
                rn: Fq,
                m: Fq,
                k: u8,
            }
            let mut preps: Vec<Option<Prep>> = Vec::with_capacity(n);
            let mut dm_buf = Vec::with_capacity(n);

            for i in 0..n {
                let rec = &rec_chunk[i * 96..(i + 1) * 96];
                if (rec[31] & 0xc0) != 0xc0 {
                    preps.push(None);
                    continue;
                }
                let k = ((rec[63] >> 6) & 3) | (((rec[95] >> 6) & 1) << 2);
                if k >= 6 || (rec[95] & 0x80) != 0 {
                    return Err(SerializationError::InvalidData);
                }
                let u2 = read_fq_le_masked(&rec[0..32]).ok_or(SerializationError::InvalidData)?;
                let u3 = read_fq_le_masked(&rec[32..64]).ok_or(SerializationError::InvalidData)?;
                let s = read_fq_le_masked(&rec[64..96]).ok_or(SerializationError::InvalidData)?;

                let b_val = fq_sub_fast(fq_mul_fast(fq_sqr_fast(u2), u2), one);
                let a_val = fq_sub_fast(fq_mul_fast(fq_sqr_fast(u3), u3), one);
                let s2 = fq_sqr_fast(s);
                let d = fq_sub_fast(a_val, fq_mul_fast(s2, b_val));
                let nv = fq_sub_fast(
                    fq_mul_fast(fq_sub_fast(fq_add_fast(s, s), s2), b_val),
                    a_val,
                );
                let rn = {
                    let t = fq_mul_fast(
                        fq_mul_fast(s, fq_sub_fast(one, s)),
                        fq_sub_fast(fq_mul_fast(s, b_val), a_val),
                    );
                    let t2 = fq_add_fast(t, t);
                    fq_add_fast(t2, t2)
                };
                let d2 = fq_sqr_fast(d);
                let m = fq_mul_fast(fq_sqr_fast(rn), fq_sub_fast(d2, rn));
                let dm = fq_mul_fast(d, m);
                if dm.is_zero() {
                    return Err(SerializationError::InvalidData);
                }
                dm_buf.push(dm);
                preps.push(Some(Prep {
                    u2,
                    u3,
                    s,
                    d,
                    nv,
                    rn,
                    m,
                    k,
                }));
            }

            batch_inversion_serial(&mut dm_buf);

            let mut inv_cursor = 0usize;
            for (i, prep_opt) in preps.into_iter().enumerate() {
                let dst = &mut out_chunk[i * 3..(i + 1) * 3];
                let Some(p) = prep_opt else {
                    let rec = &rec_chunk[i * 96..(i + 1) * 96];
                    for j in 0..3 {
                        let mut slot = &rec[j * 32..(j + 1) * 32];
                        crate::enc::check_canonical_g1_infinity(slot)?;
                        dst[j] = G1Affine::deserialize_compressed(&mut slot)?;
                    }
                    continue;
                };
                let dm_inv = dm_buf[inv_cursor];
                inv_cursor += 1;

                let inv_d = fq_mul_fast(dm_inv, p.m);
                let inv_m = fq_mul_fast(dm_inv, p.d);

                let t_tilde6 = fq_mul_fast(three, inv_m);
                let t_tilde = fq_sixth_root_cpu(t_tilde6).ok_or(SerializationError::InvalidData)?;
                let t0 = fq_mul_fast(t_tilde, p.d);
                let t = select_sixth_root_by_rank(t0, p.k, z1, z2);

                let inv_d2 = fq_sqr_fast(inv_d);
                let r = fq_mul_fast(p.rn, inv_d2);
                let x1 = fq_mul_fast(r, fq_sqr_fast(t));
                let y1 = fq_mul_fast(x1, t);

                let v2 = fq_mul_fast(p.nv, inv_d);
                let v3 = fq_add_fast(one, fq_mul_fast(p.s, fq_sub_fast(v2, one)));

                dst[0] = G1Affine::new_unchecked(x1, y1);
                dst[1] = G1Affine::new_unchecked(fq_mul_fast(p.u2, x1), fq_mul_fast(v2, y1));
                dst[2] = G1Affine::new_unchecked(fq_mul_fast(p.u3, x1), fq_mul_fast(v3, y1));
            }
            Ok(())
        })?;

    Ok(out)
}

/// Hybrid 70% Metal GPU / 30% CPU batch-decompression of 96-byte Koshelev `G1` triple records.
pub fn koshelev_decompress_g1_triples(
    backend: &GpuBackend,
    records: &[u8],
) -> Result<Vec<G1Affine>, SerializationError> {
    if !records.len().is_multiple_of(96) {
        return Err(SerializationError::InvalidData);
    }
    let num_records = records.len() / 96;
    if num_records == 0 {
        return Ok(Vec::new());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend
        && num_records >= 128
    {
        if num_records >= 1024 {
            let gpu_recs = (num_records * 7) / 10;
            let (gpu_bytes, cpu_bytes) = records.split_at(gpu_recs * 96);
            let (gpu_res, cpu_res) = rayon::join(
                || {
                    ctx.metal
                        .g1_koshelev_decompress_batch(gpu_bytes)
                        .map(|raw| {
                            raw.into_par_iter()
                                .map(|p| {
                                    p.to_affine_checked().ok_or(SerializationError::InvalidData)
                                })
                                .collect::<Result<Vec<G1Affine>, SerializationError>>()
                        })
                },
                || koshelev_decompress_g1_triples_cpu(cpu_bytes),
            );
            if let Some(g_res) = gpu_res {
                let mut combined = g_res?;
                combined.extend(cpu_res?);
                return Ok(combined);
            }
        } else if let Some(raw) = ctx.metal.g1_koshelev_decompress_batch(records) {
            return raw
                .into_par_iter()
                .map(|p| p.to_affine_checked().ok_or(SerializationError::InvalidData))
                .collect();
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    koshelev_decompress_g1_triples_cpu(records)
}

#[inline]
fn fq_mul9_fast(a: Fq) -> Fq {
    let a2 = fq_add_fast(a, a);
    let a4 = fq_add_fast(a2, a2);
    let a8 = fq_add_fast(a4, a4);
    fq_add_fast(a8, a)
}

#[inline]
fn fq_mul18_fast(a: Fq) -> Fq {
    let a9 = fq_mul9_fast(a);
    fq_add_fast(a9, a9)
}

fn write_fallback_g2(pt: &G2Affine, dst: &mut [u8]) -> Result<(), SerializationError> {
    let mut slot = &mut dst[..64];
    pt.serialize_compressed(&mut slot)
}

/// Batch-compress `G2Affine` points into 64-byte self-framing Koshelev `[Kos21]` sixth-root
/// records (zero exponentiations, shared Montgomery batch inversion).
///
/// Layout per 64 bytes:
/// - Koshelev mode (`(rec[31] & 0x80) != 0`, impossible in standard arkworks `G2` because `x0 < p < 2^254`):
///   - `0..32`: `alpha = x1/x0` (254 bits LE) | `0x80` | `((k & 1) << 6)`
///   - `32..64`: `beta = y1/y0` (254 bits LE) | `(((k >> 1) & 3) << 6)`
/// - Fallback mode (`(rec[31] & 0x80) == 0`): standard 64-byte arkworks compressed `G2Affine`.
pub fn koshelev_compress_g2(pts: &[G2Affine]) -> Result<Vec<u8>, SerializationError> {
    let count = pts.len();
    let mut out = vec![0u8; count * 64];
    if count == 0 {
        return Ok(out);
    }

    let z1 = zeta6_1();
    let z2 = zeta6_2();
    let one = Fq::one();
    let three = Fq::from(3u64);

    const CHUNK: usize = 512;
    out.par_chunks_mut(CHUNK * 64)
        .zip(pts.par_chunks(CHUNK))
        .try_for_each(|(out_chunk, pt_chunk)| -> Result<(), SerializationError> {
            let n = pt_chunk.len();
            let mut inv_buf = Vec::with_capacity(n * 2);
            let mut valid = vec![false; n];
            for i in 0..n {
                if let Some((x, y)) = pt_chunk[i].xy()
                    && !x.c0.is_zero()
                    && !y.c0.is_zero()
                {
                    valid[i] = true;
                    inv_buf.push(x.c0);
                    inv_buf.push(y.c0);
                }
            }
            batch_inversion_serial(&mut inv_buf);

            let mut inv_cursor = 0usize;
            for i in 0..n {
                let rec = &mut out_chunk[i * 64..(i + 1) * 64];
                if !valid[i] {
                    write_fallback_g2(&pt_chunk[i], rec)?;
                    continue;
                }
                let inv_x0 = inv_buf[inv_cursor];
                let inv_y0 = inv_buf[inv_cursor + 1];
                inv_cursor += 2;

                let (x, y) = pt_chunk[i].xy().unwrap();
                let alpha = fq_mul_fast(x.c1, inv_x0);
                let beta = fq_mul_fast(y.c1, inv_y0);

                let omb2 = fq_sub_fast(one, fq_sqr_fast(beta));
                let a0 = fq_sub_fast(fq_mul9_fast(omb2), fq_add_fast(beta, beta));
                let a1 = fq_add_fast(omb2, fq_mul18_fast(beta));
                let a2 = fq_sqr_fast(alpha);
                let c0 = fq_sub_fast(one, fq_add_fast(fq_add_fast(a2, a2), a2));
                let c1 = fq_mul_fast(alpha, fq_sub_fast(three, a2));
                let b0 = fq_sub_fast(fq_mul9_fast(c0), c1);
                let b1 = fq_add_fast(c0, fq_mul9_fast(c1));
                let diff = fq_sub_fast(fq_mul_fast(a0, b1), fq_mul_fast(a1, b0));
                let b1_3 = fq_mul_fast(fq_sqr_fast(b1), b1);
                let m = fq_mul_fast(fq_mul_fast(fq_sqr_fast(a1), diff), b1_3);
                let d = fq_mul_fast(b1, m);
                if d.is_zero() {
                    write_fallback_g2(&pt_chunk[i], rec)?;
                    continue;
                }

                let t = fq_mul_fast(y.c0, inv_x0);
                let k = sixth_root_rank(t, z1, z2);
                debug_assert!(k < 6);

                write_fq_le(alpha, &mut rec[0..32]);
                write_fq_le(beta, &mut rec[32..64]);
                rec[31] |= 0x80 | ((k & 1) << 6);
                rec[63] |= ((k >> 1) & 3) << 6;
            }
            Ok(())
        })?;

    Ok(out)
}

/// CPU batch-decompression of 64-byte Koshelev `G2` records (1 sixth root in `Fq` per point,
/// shared Montgomery batch inversion per chunk).
pub fn koshelev_decompress_g2_cpu(
    records: &[u8],
    skip_subgroup_check: bool,
) -> Result<Vec<G2Affine>, SerializationError> {
    if !records.len().is_multiple_of(64) {
        return Err(SerializationError::InvalidData);
    }
    let count = records.len() / 64;
    if count == 0 {
        return Ok(Vec::new());
    }

    let z1 = zeta6_1();
    let z2 = zeta6_2();
    let one = Fq::one();
    let three = Fq::from(3u64);

    let mut out = vec![G2Affine::identity(); count];
    const CHUNK: usize = 256;

    out.par_chunks_mut(CHUNK)
        .zip(records.par_chunks(CHUNK * 64))
        .try_for_each(|(out_chunk, rec_chunk)| -> Result<(), SerializationError> {
            let n = rec_chunk.len() / 64;
            struct Prep {
                alpha: Fq,
                beta: Fq,
                a1: Fq,
                b1: Fq,
                m: Fq,
                k: u8,
            }
            let mut preps: Vec<Option<Prep>> = Vec::with_capacity(n);
            let mut d_buf = Vec::with_capacity(n);

            for i in 0..n {
                let rec = &rec_chunk[i * 64..(i + 1) * 64];
                if (rec[31] & 0x80) == 0 {
                    preps.push(None);
                    continue;
                }
                let k = ((rec[31] >> 6) & 1) | (((rec[63] >> 6) & 3) << 1);
                if k >= 6 {
                    return Err(SerializationError::InvalidData);
                }
                let alpha =
                    read_fq_le_masked(&rec[0..32]).ok_or(SerializationError::InvalidData)?;
                let beta =
                    read_fq_le_masked(&rec[32..64]).ok_or(SerializationError::InvalidData)?;

                let omb2 = fq_sub_fast(one, fq_sqr_fast(beta));
                let a0 = fq_sub_fast(fq_mul9_fast(omb2), fq_add_fast(beta, beta));
                let a1 = fq_add_fast(omb2, fq_mul18_fast(beta));
                let a2 = fq_sqr_fast(alpha);
                let c0 = fq_sub_fast(one, fq_add_fast(fq_add_fast(a2, a2), a2));
                let c1 = fq_mul_fast(alpha, fq_sub_fast(three, a2));
                let b0 = fq_sub_fast(fq_mul9_fast(c0), c1);
                let b1 = fq_add_fast(c0, fq_mul9_fast(c1));
                let diff = fq_sub_fast(fq_mul_fast(a0, b1), fq_mul_fast(a1, b0));
                let b1_3 = fq_mul_fast(fq_sqr_fast(b1), b1);
                let m = fq_mul_fast(fq_mul_fast(fq_sqr_fast(a1), diff), b1_3);
                let d = fq_mul_fast(b1, m);
                if d.is_zero() {
                    return Err(SerializationError::InvalidData);
                }
                d_buf.push(d);
                preps.push(Some(Prep {
                    alpha,
                    beta,
                    a1,
                    b1,
                    m,
                    k,
                }));
            }

            batch_inversion_serial(&mut d_buf);

            let mut inv_cursor = 0usize;
            for (i, prep_opt) in preps.into_iter().enumerate() {
                let Some(p) = prep_opt else {
                    let mut slot = &rec_chunk[i * 64..(i + 1) * 64];
                    crate::enc::check_canonical_g2_infinity(slot)?;
                    out_chunk[i] = if skip_subgroup_check {
                        let pt = G2Affine::deserialize_compressed_unchecked(&mut slot)?;
                        if !pt.is_on_curve() {
                            return Err(SerializationError::InvalidData);
                        }
                        pt
                    } else {
                        G2Affine::deserialize_compressed(&mut slot)?
                    };
                    continue;
                };
                let d_inv = d_buf[inv_cursor];
                inv_cursor += 1;

                let inv_b1 = fq_mul_fast(d_inv, p.m);
                let inv_m = fq_mul_fast(d_inv, p.b1);
                let t_tilde = fq_sixth_root_cpu(fq_mul_fast(three, inv_m))
                    .ok_or(SerializationError::InvalidData)?;
                let t0 = fq_mul_fast(t_tilde, p.b1);
                let t = select_sixth_root_by_rank(t0, p.k, z1, z2);

                let r2 = fq_mul_fast(p.a1, inv_b1);
                let x0 = fq_mul_fast(r2, fq_sqr_fast(t));
                let y0 = fq_mul_fast(x0, t);
                let pt = G2Affine::new_unchecked(
                    Fq2::new(x0, fq_mul_fast(p.alpha, x0)),
                    Fq2::new(y0, fq_mul_fast(p.beta, y0)),
                );
                if !skip_subgroup_check && !pt.is_in_correct_subgroup_assuming_on_curve() {
                    return Err(SerializationError::InvalidData);
                }
                out_chunk[i] = pt;
            }
            Ok(())
        })?;

    Ok(out)
}

/// Hybrid 70% Metal GPU / 30% CPU batch-decompression of 64-byte Koshelev `G2` records.
pub fn koshelev_decompress_g2(
    backend: &GpuBackend,
    records: &[u8],
    skip_subgroup_check: bool,
) -> Result<Vec<G2Affine>, SerializationError> {
    if !records.len().is_multiple_of(64) {
        return Err(SerializationError::InvalidData);
    }
    let count = records.len() / 64;
    if count == 0 {
        return Ok(Vec::new());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend
        && count >= 128
    {
        let convert =
            |raw: Vec<crate::fq_mont::GpuG2Affine>| -> Result<Vec<G2Affine>, SerializationError> {
                raw.into_par_iter()
                    .map(|p| {
                        let pt = p
                            .to_affine_checked()
                            .ok_or(SerializationError::InvalidData)?;
                        if !skip_subgroup_check && !pt.is_in_correct_subgroup_assuming_on_curve() {
                            return Err(SerializationError::InvalidData);
                        }
                        Ok(pt)
                    })
                    .collect()
            };
        if count >= 1024 {
            let gpu_count = (count * 7) / 10;
            let (gpu_bytes, cpu_bytes) = records.split_at(gpu_count * 64);
            let (gpu_res, cpu_res) = rayon::join(
                || {
                    ctx.metal
                        .g2_koshelev_decompress_batch(gpu_bytes)
                        .map(convert)
                },
                || koshelev_decompress_g2_cpu(cpu_bytes, skip_subgroup_check),
            );
            if let Some(g_res) = gpu_res {
                let mut combined = g_res?;
                combined.extend(cpu_res?);
                return Ok(combined);
            }
        } else if let Some(raw) = ctx.metal.g2_koshelev_decompress_batch(records) {
            return convert(raw);
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    koshelev_decompress_g2_cpu(records, skip_subgroup_check)
}

/// Direct fixed-base `G1` scalar encoding into 96-byte Koshelev triples (`3 * k` scalars -> `96 * k` bytes).
/// Uses simultaneous GPU (single-command-buffer 5-pass encode+compress) + CPU batched-affine 16-bit comb.
pub fn batch_enc1_koshelev_into(
    backend: &GpuBackend,
    scalars: &[Fr],
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    if !scalars.len().is_multiple_of(3) {
        return Err(SerializationError::InvalidData);
    }
    let count = scalars.len();
    out.resize(count * 32, 0);
    if count == 0 {
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend
        && count >= 768
    {
        let num_records = count / 3;
        // Split on triple boundaries: ~60% GPU, ~40% CPU in parallel for large batches.
        if num_records >= 1024 {
            let gpu_recs = (num_records * 3) / 5;
            let gpu_scalars_len = gpu_recs * 3;
            let (gpu_s, cpu_s) = scalars.split_at(gpu_scalars_len);
            let (gpu_out, cpu_out) = out.split_at_mut(gpu_recs * 96);
            let gpu_u256: Vec<GpuU256> = gpu_s
                .par_iter()
                .map(|s| GpuU256::from_fr_canonical(*s))
                .collect();
            if let Some(job) = ctx.metal.submit_enc1_koshelev_async(&gpu_u256) {
                let pts = batch_enc1_affine_batched_cpu(cpu_s);
                let enc = koshelev_compress_g1_triples(&pts)?;
                cpu_out.copy_from_slice(&enc);
                if job.wait_into(gpu_out) {
                    return Ok(());
                }
                let pts = batch_enc1_affine_batched_cpu(gpu_s);
                let enc = koshelev_compress_g1_triples(&pts)?;
                gpu_out.copy_from_slice(&enc);
                return Ok(());
            }
        }
        let gpu_u256: Vec<GpuU256> = scalars
            .par_iter()
            .map(|s| GpuU256::from_fr_canonical(*s))
            .collect();
        if ctx.metal.batch_enc1_koshelev(&gpu_u256, out) {
            return Ok(());
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    let pts = batch_enc1_affine_batched_cpu(scalars);
    let enc = koshelev_compress_g1_triples(&pts)?;
    out.copy_from_slice(&enc);
    Ok(())
}

/// Direct fixed-base `G2` scalar encoding into 64-byte Koshelev `G2` records (`k` scalars -> `64 * k` bytes).
/// Uses simultaneous GPU (single-command-buffer 5-pass encode+compress) + CPU batched-affine 14-bit comb.
pub fn batch_enc2_koshelev_into(
    backend: &GpuBackend,
    scalars: &[Fr],
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    let count = scalars.len();
    out.resize(count * 64, 0);
    if count == 0 {
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend
        && count >= 256
    {
        if count >= 1024 {
            let gpu_count = (count * 3) / 5;
            let (gpu_s, cpu_s) = scalars.split_at(gpu_count);
            let (gpu_out, cpu_out) = out.split_at_mut(gpu_count * 64);
            let gpu_u256: Vec<GpuU256> = gpu_s
                .par_iter()
                .map(|s| GpuU256::from_fr_canonical(*s))
                .collect();
            if let Some(job) = ctx.metal.submit_enc2_koshelev_async(&gpu_u256) {
                let pts = batch_enc2_affine_batched_cpu(cpu_s);
                let enc = koshelev_compress_g2(&pts)?;
                cpu_out.copy_from_slice(&enc);
                if job.wait_into(gpu_out) {
                    return Ok(());
                }
                let pts = batch_enc2_affine_batched_cpu(gpu_s);
                let enc = koshelev_compress_g2(&pts)?;
                gpu_out.copy_from_slice(&enc);
                return Ok(());
            }
        }
        let gpu_u256: Vec<GpuU256> = scalars
            .par_iter()
            .map(|s| GpuU256::from_fr_canonical(*s))
            .collect();
        if ctx.metal.batch_enc2_koshelev(&gpu_u256, out) {
            return Ok(());
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    let pts = batch_enc2_affine_batched_cpu(scalars);
    let enc = koshelev_compress_g2(&pts)?;
    out.copy_from_slice(&enc);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::{batch_decompress_g1, batch_enc1_affine, batch_enc1_compressed_into};
    use ark_bn254::Fr;
    use std::time::Instant;

    #[test]
    fn koshelev_g1_triples_roundtrip_cpu_and_gpu_including_degenerate_and_invalid() {
        let gpu = GpuBackend::auto();
        let cpu = GpuBackend::disabled();

        // 4,500 points = 1,500 triples (exercises hybrid 70/30 GPU+CPU split),
        // including identity and duplicate points to test self-framing fallback!
        let n = 4500usize;
        let mut scalars: Vec<Fr> = (0..n)
            .map(|i| {
                Fr::from(
                    (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(1),
                )
            })
            .collect();
        scalars[0] = Fr::from(0u64); // triple 0 has infinity -> fallback
        scalars[3] = Fr::from(7u64);
        scalars[4] = Fr::from(7u64); // triple 1 has y1 == y2 -> fallback

        let pts = batch_enc1_affine(&cpu, &scalars);
        let compressed = koshelev_compress_g1_triples(&pts).unwrap();
        assert_eq!(compressed.len(), n * 32);

        // Verify triple 0 & 1 fell back, while triple 2 used Koshelev marker 0xc0.
        assert_ne!(compressed[31] & 0xc0, 0xc0);
        assert_ne!(compressed[96 + 31] & 0xc0, 0xc0);
        assert_eq!(compressed[192 + 31] & 0xc0, 0xc0);

        let dec_cpu = koshelev_decompress_g1_triples(&cpu, &compressed).unwrap();
        let dec_gpu = koshelev_decompress_g1_triples(&gpu, &compressed).unwrap();
        assert_eq!(dec_cpu, pts, "Koshelev CPU decompression mismatch");
        assert_eq!(dec_gpu, pts, "Koshelev GPU decompression mismatch");

        // Reject invalid rank k = 6
        let mut bad = compressed[192..192 + 128 * 96].to_vec();
        bad[63] = (bad[63] & 0x3f) | (2 << 6);
        bad[95] = (bad[95] & 0x3f) | (1 << 6); // k = 6 (invalid!)
        assert!(koshelev_decompress_g1_triples(&cpu, &bad).is_err());
        assert!(koshelev_decompress_g1_triples(&gpu, &bad).is_err());

        // Quick throughput comparison: Koshelev vs standard G1 decompression on 15,000 points
        let bench_n = 15_000usize;
        let bench_scalars: Vec<Fr> = (1..=bench_n as u64)
            .map(|i| Fr::from(i.wrapping_mul(0x517c_c1b7_2722_0a95)))
            .collect();
        let bench_pts = batch_enc1_affine(&gpu, &bench_scalars);
        let mut std_bytes = Vec::new();
        let (mut p_scr, mut z_scr) = (Vec::new(), Vec::new());
        batch_enc1_compressed_into(&gpu, &bench_scalars, &mut p_scr, &mut z_scr, &mut std_bytes)
            .unwrap();
        let kosh_bytes = koshelev_compress_g1_triples(&bench_pts).unwrap();

        let t0 = Instant::now();
        let std_dec = batch_decompress_g1(&gpu, &std_bytes).unwrap();
        let std_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let kosh_dec = koshelev_decompress_g1_triples(&gpu, &kosh_bytes).unwrap();
        let kosh_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(std_dec, bench_pts);
        assert_eq!(kosh_dec, bench_pts);
        eprintln!(
            "[bench 15k G1 decompress] standard={std_ms:.2}ms vs Koshelev={kosh_ms:.2}ms ({:.2}x faster)",
            std_ms / kosh_ms
        );
    }

    #[test]
    fn koshelev_g2_and_gpu_direct_encode_roundtrip() {
        use crate::enc::{batch_decompress_g2, batch_enc2_affine, batch_enc2_compressed_into};
        let gpu = GpuBackend::auto();
        let cpu = GpuBackend::disabled();

        // 1. Direct GPU+CPU batch_enc1_koshelev_into parity with CPU koshelev_compress_g1_triples
        let n1 = 3600usize;
        let mut s1: Vec<Fr> = (0..n1)
            .map(|i| {
                Fr::from(
                    (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(1),
                )
            })
            .collect();
        s1[0] = Fr::from(0u64); // fallback triple
        s1[3] = Fr::from(42u64);
        s1[4] = Fr::from(42u64); // fallback triple (dy21 == 0)
        let mut g1_kosh_gpu = Vec::new();
        batch_enc1_koshelev_into(&gpu, &s1, &mut g1_kosh_gpu).unwrap();
        let pts1 = batch_enc1_affine(&cpu, &s1);
        let g1_kosh_cpu = koshelev_compress_g1_triples(&pts1).unwrap();
        assert_eq!(
            g1_kosh_gpu, g1_kosh_cpu,
            "GPU vs CPU Koshelev G1 bytes mismatch"
        );
        assert_eq!(
            koshelev_decompress_g1_triples(&gpu, &g1_kosh_gpu).unwrap(),
            pts1
        );

        // 2. Koshelev G2 64-byte sixth-root compress/decompress + GPU direct batch_enc2_koshelev_into
        let n2 = 2048usize;
        let mut s2: Vec<Fr> = (0..n2)
            .map(|i| {
                Fr::from(
                    (i as u64)
                        .wrapping_mul(0x517c_c1b7_2722_0a95)
                        .wrapping_add(3),
                )
            })
            .collect();
        s2[0] = Fr::from(0u64); // identity -> fallback
        let pts2 = batch_enc2_affine(&cpu, &s2);
        let g2_kosh_cpu = koshelev_compress_g2(&pts2).unwrap();
        assert_eq!(g2_kosh_cpu.len(), n2 * 64);
        assert_eq!(g2_kosh_cpu[31] & 0x80, 0, "infinity must use fallback");
        assert_ne!(
            g2_kosh_cpu[64 + 31] & 0x80,
            0,
            "finite point should use Koshelev G2"
        );

        let mut g2_kosh_gpu = Vec::new();
        batch_enc2_koshelev_into(&gpu, &s2, &mut g2_kosh_gpu).unwrap();
        assert_eq!(
            g2_kosh_gpu, g2_kosh_cpu,
            "GPU vs CPU Koshelev G2 bytes mismatch"
        );

        let dec2_cpu = koshelev_decompress_g2(&cpu, &g2_kosh_cpu, false).unwrap();
        let dec2_gpu = koshelev_decompress_g2(&gpu, &g2_kosh_gpu, false).unwrap();
        let dec2_gpu_nosg = koshelev_decompress_g2(&gpu, &g2_kosh_gpu, true).unwrap();
        assert_eq!(dec2_cpu, pts2, "Koshelev G2 CPU decompress mismatch");
        assert_eq!(dec2_gpu, pts2, "Koshelev G2 GPU decompress mismatch");
        assert_eq!(
            dec2_gpu_nosg, pts2,
            "Koshelev G2 GPU skip-subgroup mismatch"
        );

        // Reject invalid rank k = 6 in Koshelev G2
        let mut bad2 = g2_kosh_cpu[64..64 + 128 * 64].to_vec();
        bad2[31] = (bad2[31] & 0x3f) | 0x80; // bit 6 = 0
        bad2[63] = (bad2[63] & 0x3f) | (3 << 6); // upper 2 bits = 3 -> k = 6 (invalid!)
        assert!(koshelev_decompress_g2(&cpu, &bad2, true).is_err());
        assert!(koshelev_decompress_g2(&gpu, &bad2, true).is_err());

        // Quick throughput comparison: Koshelev G2 vs standard G2 decompression on 4,096 points
        let bench_n = 4096usize;
        let bench_s: Vec<Fr> = (1..=bench_n as u64)
            .map(|i| Fr::from(i.wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .collect();
        let mut std_g2 = Vec::new();
        let (mut p_scr, mut z_scr) = (Vec::new(), Vec::new());
        batch_enc2_compressed_into(&gpu, &bench_s, &mut p_scr, &mut z_scr, &mut std_g2).unwrap();
        let mut kosh_g2 = Vec::new();
        batch_enc2_koshelev_into(&gpu, &bench_s, &mut kosh_g2).unwrap();

        let t0 = Instant::now();
        let std_dec = batch_decompress_g2(&gpu, &std_g2).unwrap();
        let std_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let kosh_dec = koshelev_decompress_g2(&gpu, &kosh_g2, true).unwrap();
        let kosh_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(std_dec, kosh_dec);
        eprintln!(
            "[bench 4k G2 decompress] standard={std_ms:.2}ms vs Koshelev={kosh_ms:.2}ms ({:.2}x faster)",
            std_ms / kosh_ms
        );
    }
}
