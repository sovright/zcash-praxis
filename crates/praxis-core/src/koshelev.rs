//! Koshelev 3-point BN254 `G1` batch compression & decompression (`[Kos21, Kos25]`)
//! for `ZCPX` v5 (`WIRE_VERSION_BN254_KOSHELEV = 5`).
//!
//! Encodes 3 `G1Affine` points into a self-framing 96-byte record (exact same 32 bytes/point
//! as standard compressed `G1`) decompressed by a single sixth root in `Fq`. Automatically
//! dispatches to Metal GPU (`ark_bn254_metal::koshelev_decompress_g1_triples`) when the
//! `gpu` feature is enabled and a Metal device is available.

use crate::MemoryPreset;
use ark_bn254::{Fq, Fq2, Fr, G1Affine, G2Affine};
#[cfg(not(feature = "gpu"))]
use ark_ec::AffineRepr;
use ark_ff::{BigInt, Field, One, PrimeField, Zero};
#[cfg(not(feature = "gpu"))]
use ark_serialize::CanonicalSerialize;
use ark_serialize::{CanonicalDeserialize, SerializationError};
use rayon::prelude::*;

const SIXTH_ROOT_EXP: [u64; 4] = [
    0x8069_cd98_c2e9_5794,
    0x0962_6f99_b1df_5799,
    0x43ca_d3d1_ee4a_ba9c,
    0x023d_885f_647f_ed57,
];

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

#[cfg(not(feature = "gpu"))]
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

fn batch_inv_serial(v: &mut [Fq]) {
    if v.is_empty() {
        return;
    }
    let mut prod = Fq::one();
    let mut tmp = Vec::with_capacity(v.len());
    for x in v.iter() {
        tmp.push(prod);
        if !x.is_zero() {
            prod *= x;
        }
    }
    let mut inv = prod.inverse().expect("non-zero product");
    for (x, p) in v.iter_mut().zip(tmp.iter()).rev() {
        if !x.is_zero() {
            let next_inv = inv * *x;
            *x = inv * *p;
            inv = next_inv;
        }
    }
}

#[inline]
fn fq_sixth_root_cpu(z: Fq) -> Option<Fq> {
    let r = z.pow(SIXTH_ROOT_EXP);
    let r2 = r.square();
    if r2.square() * r2 == z {
        return Some(r);
    }
    let r_e1 = r * eta9();
    let r2_1 = r_e1.square();
    if r2_1.square() * r2_1 == z {
        return Some(r_e1);
    }
    let r_e2 = r * eta9_sq();
    let r2_2 = r_e2.square();
    if r2_2.square() * r2_2 == z {
        return Some(r_e2);
    }
    None
}

#[cfg(not(feature = "gpu"))]
#[inline]
fn sixth_root_rank(t: Fq, z1: Fq, z2: Fq) -> u8 {
    let t1 = t * z1;
    let t2 = t * z2;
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

#[inline]
fn select_sixth_root_by_rank(t0: Fq, want_rank: u8, z1: Fq, z2: Fq) -> Fq {
    let t1 = t0 * z1;
    let t2 = t0 * z2;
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

#[cfg(not(feature = "gpu"))]
fn write_fallback_triple(pts: &[G1Affine; 3], dst: &mut [u8]) -> Result<(), SerializationError> {
    for (i, pt) in pts.iter().enumerate() {
        let mut slot = &mut dst[i * 32..(i + 1) * 32];
        pt.serialize_compressed(&mut slot)?;
    }
    Ok(())
}

/// Compress `3 * k` `G1Affine` points into `96 * k` bytes of Koshelev records.
pub fn compress_g1_triples_into(
    pts: &[G1Affine],
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    if !pts.len().is_multiple_of(3) {
        return Err(SerializationError::InvalidData);
    }
    let num_records = pts.len() / 3;
    out.resize(num_records * 96, 0);
    if num_records == 0 {
        return Ok(());
    }

    #[cfg(feature = "gpu")]
    {
        let compressed = crate::gpu::koshelev_compress_g1_triples(pts)?;
        out.copy_from_slice(&compressed);
        Ok(())
    }

    #[cfg(not(feature = "gpu"))]
    {
        let z1 = zeta6_1();
        let z2 = zeta6_2();
        let one = Fq::one();
        const CHUNK_RECS: usize = 512;
        out.par_chunks_mut(CHUNK_RECS * 96)
            .zip(pts.par_chunks(CHUNK_RECS * 3))
            .try_for_each(|(out_chunk, pt_chunk)| -> Result<(), SerializationError> {
                let n = pt_chunk.len() / 3;
                let mut inv_buf = Vec::with_capacity(n * 3);
                let mut valid = vec![false; n];
                for i in 0..n {
                    let p1 = pt_chunk[i * 3];
                    let p2 = pt_chunk[i * 3 + 1];
                    let p3 = pt_chunk[i * 3 + 2];
                    if let (Some((x1, y1)), Some((_x2, y2)), Some((_x3, _y3))) =
                        (p1.xy(), p2.xy(), p3.xy())
                    {
                        let dy21 = y2 - y1;
                        if !x1.is_zero() && !y1.is_zero() && !dy21.is_zero() {
                            valid[i] = true;
                            inv_buf.push(x1);
                            inv_buf.push(y1);
                            inv_buf.push(dy21);
                        }
                    }
                }
                batch_inv_serial(&mut inv_buf);

                let mut inv_cursor = 0usize;
                for i in 0..n {
                    let rec = &mut out_chunk[i * 96..(i + 1) * 96];
                    let triple = [pt_chunk[i * 3], pt_chunk[i * 3 + 1], pt_chunk[i * 3 + 2]];
                    if !valid[i] {
                        write_fallback_triple(&triple, rec)?;
                        continue;
                    }
                    let inv_x1 = inv_buf[inv_cursor];
                    let _inv_y1 = inv_buf[inv_cursor + 1];
                    let inv_dy21 = inv_buf[inv_cursor + 2];
                    inv_cursor += 3;

                    let (_x1, y1) = triple[0].xy().unwrap();
                    let (x2, _y2) = triple[1].xy().unwrap();
                    let (x3, y3) = triple[2].xy().unwrap();

                    let u2 = x2 * inv_x1;
                    let u3 = x3 * inv_x1;
                    let s = (y3 - y1) * inv_dy21;

                    let b_val = u2.square() * u2 - one;
                    let a_val = u3.square() * u3 - one;
                    let s2 = s.square();
                    let d_val = a_val - s2 * b_val;
                    let rn = {
                        let t = (s * (one - s)) * (s * b_val - a_val);
                        let t2 = t + t;
                        t2 + t2
                    };
                    let m_val = rn.square() * (d_val.square() - rn);
                    if d_val.is_zero() || m_val.is_zero() {
                        write_fallback_triple(&triple, rec)?;
                        continue;
                    }

                    let t = y1 * inv_x1;
                    let k = sixth_root_rank(t, z1, z2);
                    write_fq_le(u2, &mut rec[0..32]);
                    write_fq_le(u3, &mut rec[32..64]);
                    write_fq_le(s, &mut rec[64..96]);
                    rec[31] |= 0xc0;
                    rec[63] |= (k & 3) << 6;
                    rec[95] |= ((k >> 2) & 1) << 6;
                }
                Ok(())
            })
    }
}

/// Decompress `96 * k` bytes of Koshelev `G1` triple records into `3 * k` `G1Affine` points,
/// automatically dispatching to Metal GPU when `--features gpu` is active.
pub fn decompress_g1_triples(records: &[u8]) -> Result<Vec<G1Affine>, SerializationError> {
    if !records.len().is_multiple_of(96) {
        return Err(SerializationError::InvalidData);
    }
    let num_records = records.len() / 96;
    if num_records == 0 {
        return Ok(Vec::new());
    }

    #[cfg(all(feature = "gpu", target_os = "macos"))]
    if let Some(ctx) = crate::gpu::GpuContext::global() {
        let backend = crate::gpu::GpuBackend::Device(ctx.clone());
        return crate::gpu::koshelev_decompress_g1_triples(&backend, records);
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

                let b_val = u2.square() * u2 - one;
                let a_val = u3.square() * u3 - one;
                let s2 = s.square();
                let d = a_val - s2 * b_val;
                let nv = ((s + s) - s2) * b_val - a_val;
                let rn = {
                    let t = (s * (one - s)) * (s * b_val - a_val);
                    let t2 = t + t;
                    t2 + t2
                };
                let m = rn.square() * (d.square() - rn);
                let dm = d * m;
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

            batch_inv_serial(&mut dm_buf);

            let mut inv_cursor = 0usize;
            for (i, prep_opt) in preps.into_iter().enumerate() {
                let dst = &mut out_chunk[i * 3..(i + 1) * 3];
                let Some(p) = prep_opt else {
                    let rec = &rec_chunk[i * 96..(i + 1) * 96];
                    for j in 0..3 {
                        let mut slot = &rec[j * 32..(j + 1) * 32];
                        if (slot[31] & 0x40) != 0
                            && (slot[31] != 0x40 || slot[..31].iter().any(|&b| b != 0))
                        {
                            return Err(SerializationError::InvalidData);
                        }
                        dst[j] = G1Affine::deserialize_compressed(&mut slot)?;
                    }
                    continue;
                };
                let dm_inv = dm_buf[inv_cursor];
                inv_cursor += 1;

                let inv_d = dm_inv * p.m;
                let inv_m = dm_inv * p.d;

                let t_tilde =
                    fq_sixth_root_cpu(three * inv_m).ok_or(SerializationError::InvalidData)?;
                let t0 = t_tilde * p.d;
                let t = select_sixth_root_by_rank(t0, p.k, z1, z2);

                let r = p.rn * inv_d.square();
                let x1 = r * t.square();
                let y1 = x1 * t;
                let v2 = p.nv * inv_d;
                let v3 = one + p.s * (v2 - one);

                dst[0] = G1Affine::new_unchecked(x1, y1);
                dst[1] = G1Affine::new_unchecked(p.u2 * x1, v2 * y1);
                dst[2] = G1Affine::new_unchecked(p.u3 * x1, v3 * y1);
            }
            Ok(())
        })?;

    Ok(out)
}

/// Direct fixed-base `G1` scalar encoding into 96-byte Koshelev triples (`3 * k` scalars -> `96 * k` bytes).
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn batch_enc1_koshelev_into(
    scalars: &[Fr],
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    batch_enc1_koshelev_into_with(scalars, out, MemoryPreset::ENCRYPT_DEFAULT)
}

/// [`batch_enc1_koshelev_into`] for a stream: without the `gpu` feature the points come from
/// the comb tables of a given memory preset.
pub(crate) fn batch_enc1_koshelev_into_with(
    scalars: &[Fr],
    out: &mut Vec<u8>,
    memory: MemoryPreset,
) -> Result<(), SerializationError> {
    if !scalars.len().is_multiple_of(3) {
        return Err(SerializationError::InvalidData);
    }
    #[cfg(feature = "gpu")]
    {
        let _ = memory;
        let backend = crate::gpu::GpuBackend::auto();
        crate::gpu::batch_enc1_koshelev_into(&backend, scalars, out)
    }

    #[cfg(not(feature = "gpu"))]
    {
        let aff = crate::groups::Bn254Groups::batch_enc1_affine_with(scalars, memory);
        compress_g1_triples_into(&aff, out)
    }
}

#[cfg(not(feature = "gpu"))]
#[inline]
fn fq_mul9(a: Fq) -> Fq {
    let a2 = a + a;
    let a4 = a2 + a2;
    let a8 = a4 + a4;
    a8 + a
}

#[cfg(not(feature = "gpu"))]
#[inline]
fn fq_mul18(a: Fq) -> Fq {
    let a9 = fq_mul9(a);
    a9 + a9
}

#[cfg(not(feature = "gpu"))]
fn write_fallback_g2(pt: &G2Affine, dst: &mut [u8]) -> Result<(), SerializationError> {
    let mut slot = &mut dst[..64];
    pt.serialize_compressed(&mut slot)
}

/// Compress `G2Affine` points into 64-byte self-framing Koshelev `[Kos21]` sixth-root records.
pub fn compress_g2_into(pts: &[G2Affine], out: &mut Vec<u8>) -> Result<(), SerializationError> {
    out.resize(pts.len() * 64, 0);
    if pts.is_empty() {
        return Ok(());
    }

    #[cfg(feature = "gpu")]
    {
        let compressed = crate::gpu::koshelev_compress_g2(pts)?;
        out.copy_from_slice(&compressed);
        Ok(())
    }

    #[cfg(not(feature = "gpu"))]
    {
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
                batch_inv_serial(&mut inv_buf);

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
                    let alpha = x.c1 * inv_x0;
                    let beta = y.c1 * inv_y0;

                    let omb2 = one - beta.square();
                    let a0 = fq_mul9(omb2) - (beta + beta);
                    let a1 = omb2 + fq_mul18(beta);
                    let a2 = alpha.square();
                    let c0 = one - (a2 + a2 + a2);
                    let c1 = alpha * (three - a2);
                    let b0 = fq_mul9(c0) - c1;
                    let b1 = c0 + fq_mul9(c1);
                    let diff = a0 * b1 - a1 * b0;
                    let b1_3 = b1.square() * b1;
                    let m = (a1.square() * diff) * b1_3;
                    let d = b1 * m;
                    if d.is_zero() {
                        write_fallback_g2(&pt_chunk[i], rec)?;
                        continue;
                    }

                    let k = sixth_root_rank(y.c0 * inv_x0, z1, z2);
                    write_fq_le(alpha, &mut rec[0..32]);
                    write_fq_le(beta, &mut rec[32..64]);
                    rec[31] |= 0x80 | ((k & 1) << 6);
                    rec[63] |= ((k >> 1) & 3) << 6;
                }
                Ok(())
            })
    }
}

/// Direct fixed-base `G2` scalar encoding into 64-byte Koshelev `G2` records (`k` scalars -> `64 * k` bytes).
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn batch_enc2_koshelev_into(
    scalars: &[Fr],
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    batch_enc2_koshelev_into_with(scalars, out, MemoryPreset::ENCRYPT_DEFAULT)
}

/// [`batch_enc2_koshelev_into`] for a stream: off Metal the points come from the comb tables
/// of a given memory preset, with the `gpu` feature too, where that is the faster path.
pub(crate) fn batch_enc2_koshelev_into_with(
    scalars: &[Fr],
    out: &mut Vec<u8>,
    memory: MemoryPreset,
) -> Result<(), SerializationError> {
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    {
        let _ = memory;
        let backend = crate::gpu::GpuBackend::auto();
        crate::gpu::batch_enc2_koshelev_into(&backend, scalars, out)
    }

    #[cfg(not(all(feature = "gpu", target_os = "macos")))]
    {
        let aff = crate::groups::Bn254Groups::batch_enc2_affine_with(scalars, memory);
        compress_g2_into(&aff, out)
    }
}

/// Decompress `64 * k` bytes of Koshelev `G2` records (1 sixth root in `Fq` per point,
/// subgroup check deferred to caller's batched `G2SubgroupChecker` when `skip_subgroup_check` is true).
pub fn decompress_g2(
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

    #[cfg(all(feature = "gpu", target_os = "macos"))]
    if let Some(ctx) = crate::gpu::GpuContext::global() {
        let backend = crate::gpu::GpuBackend::Device(ctx.clone());
        return crate::gpu::koshelev_decompress_g2(&backend, records, skip_subgroup_check);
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

                let omb2 = one - beta.square();
                let a2 = alpha.square();
                let b2 = beta + beta;
                let omb2_9 = {
                    let t2 = omb2 + omb2;
                    let t4 = t2 + t2;
                    t4 + t4 + omb2
                };
                let b_18 = {
                    let t2 = b2 + b2;
                    let t4 = t2 + t2;
                    t4 + t4 + b2
                };
                let a0 = omb2_9 - b2;
                let a1 = omb2 + b_18;
                let c0 = one - (a2 + a2 + a2);
                let c1 = alpha * (three - a2);
                let c0_9 = {
                    let t2 = c0 + c0;
                    let t4 = t2 + t2;
                    t4 + t4 + c0
                };
                let c1_9 = {
                    let t2 = c1 + c1;
                    let t4 = t2 + t2;
                    t4 + t4 + c1
                };
                let b0 = c0_9 - c1;
                let b1 = c0 + c1_9;
                let diff = a0 * b1 - a1 * b0;
                let b1_3 = b1.square() * b1;
                let m = (a1.square() * diff) * b1_3;
                let d = b1 * m;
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

            batch_inv_serial(&mut d_buf);

            let mut inv_cursor = 0usize;
            for (i, prep_opt) in preps.into_iter().enumerate() {
                let Some(p) = prep_opt else {
                    let mut slot = &rec_chunk[i * 64..(i + 1) * 64];
                    if (slot[63] & 0x40) != 0
                        && (slot[63] != 0x40 || slot[..63].iter().any(|&b| b != 0))
                    {
                        return Err(SerializationError::InvalidData);
                    }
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

                let inv_b1 = d_inv * p.m;
                let inv_m = d_inv * p.b1;
                let t_tilde =
                    fq_sixth_root_cpu(three * inv_m).ok_or(SerializationError::InvalidData)?;
                let t0 = t_tilde * p.b1;
                let t = select_sixth_root_by_rank(t0, p.k, z1, z2);

                let r2 = p.a1 * inv_b1;
                let x0 = r2 * t.square();
                let y0 = x0 * t;
                let pt =
                    G2Affine::new_unchecked(Fq2::new(x0, p.alpha * x0), Fq2::new(y0, p.beta * y0));
                if !skip_subgroup_check && !pt.is_in_correct_subgroup_assuming_on_curve() {
                    return Err(SerializationError::InvalidData);
                }
                out_chunk[i] = pt;
            }
            Ok(())
        })?;

    Ok(out)
}
