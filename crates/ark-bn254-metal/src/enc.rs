use ark_bn254::{Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
#[cfg(target_os = "macos")]
use ark_ff::{Field, Zero};
use ark_serialize::{CanonicalDeserialize, SerializationError};
#[cfg(target_os = "macos")]
use rayon::prelude::*;

use super::GpuBackend;
#[cfg(target_os = "macos")]
use super::fq_mont::GpuU256;
#[cfg(target_os = "macos")]
use crate::booth::batch_inversion_serial;
use crate::booth::{
    PAR_THRESHOLD, batch_enc1_affine_batched_cpu, batch_enc1_compressed_batched_cpu,
    batch_enc1_compressed_into_cpu, batch_enc2_affine_batched_cpu,
    batch_enc2_compressed_batched_cpu, batch_enc2_compressed_into_cpu,
};

#[cfg(target_os = "macos")]
const HYBRID_CPU_GPU_THRESHOLD: usize = 4096;

#[cfg(target_os = "macos")]
fn gpu_enc1_to_affine(
    metal: &super::metal_backend::MetalContext,
    exps: &[Fr],
) -> Option<Vec<G1Affine>> {
    let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
        exps.iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    } else {
        exps.par_iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    };
    let gpu_proj = metal.batch_enc1_proj(&scalars)?;
    if gpu_proj.len() < PAR_THRESHOLD {
        let proj: Vec<G1Projective> = gpu_proj
            .iter()
            .copied()
            .map(|p| p.to_projective())
            .collect();
        let mut z_s: Vec<Fq> = proj.iter().map(|p| p.z).collect();
        batch_inversion_serial(&mut z_s);
        Some(
            proj.iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G1Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect(),
        )
    } else {
        let proj: Vec<G1Projective> = gpu_proj
            .par_iter()
            .copied()
            .map(|p| p.to_projective())
            .collect();
        let mut z_s: Vec<Fq> = proj.par_iter().map(|p| p.z).collect();
        ark_ff::batch_inversion(&mut z_s);
        Some(
            proj.par_iter()
                .zip(z_s.par_iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G1Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect(),
        )
    }
}

#[cfg(target_os = "macos")]
fn gpu_enc2_to_affine(
    metal: &super::metal_backend::MetalContext,
    exps: &[Fr],
) -> Option<Vec<G2Affine>> {
    let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
        exps.iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    } else {
        exps.par_iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    };
    let gpu_proj = metal.batch_enc2_proj(&scalars)?;
    if gpu_proj.len() < PAR_THRESHOLD {
        let proj: Vec<G2Projective> = gpu_proj
            .iter()
            .copied()
            .map(|p| p.to_projective())
            .collect();
        let mut z_s: Vec<Fq2> = proj.iter().map(|p| p.z).collect();
        batch_inversion_serial(&mut z_s);
        Some(
            proj.iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect(),
        )
    } else {
        let proj: Vec<G2Projective> = gpu_proj
            .par_iter()
            .copied()
            .map(|p| p.to_projective())
            .collect();
        let mut z_s: Vec<Fq2> = proj.par_iter().map(|p| p.z).collect();
        ark_ff::batch_inversion(&mut z_s);
        Some(
            proj.par_iter()
                .zip(z_s.par_iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect(),
        )
    }
}

#[cfg(target_os = "macos")]
fn gpu_enc1_compressed_into_slice(
    metal: &super::metal_backend::MetalContext,
    exps: &[Fr],
    _proj_scratch: &mut Vec<G1Projective>,
    _z_scratch: &mut Vec<Fq>,
    out_slice: &mut [u8],
) -> Option<Result<(), SerializationError>> {
    let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
        exps.iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    } else {
        exps.par_iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    };
    // Single Metal command buffer: Booth scalar mul + on-GPU Montgomery batch
    // normalization + direct compressed 32-byte write (zero CPU field ops).
    if metal.batch_enc1_compressed(&scalars, out_slice) {
        Some(Ok(()))
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn gpu_enc2_compressed_into_slice(
    metal: &super::metal_backend::MetalContext,
    exps: &[Fr],
    _proj_scratch: &mut Vec<G2Projective>,
    _z_scratch: &mut Vec<Fq2>,
    out_slice: &mut [u8],
) -> Option<Result<(), SerializationError>> {
    let scalars: Vec<GpuU256> = if exps.len() < PAR_THRESHOLD {
        exps.iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    } else {
        exps.par_iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect()
    };
    // Single Metal command buffer: Booth scalar mul + on-GPU Fq2 Montgomery batch
    // normalization + direct compressed 64-byte write (zero CPU field ops).
    if metal.batch_enc2_compressed(&scalars, out_slice) {
        Some(Ok(()))
    } else {
        None
    }
}

/// Fixed-base `G1` batch encoding returning normalized affine points via simultaneous
/// Metal GPU + CPU 16-bit batched-affine execution when enabled, falling back to CPU.
pub fn batch_enc1_affine(backend: &GpuBackend, exps: &[Fr]) -> Vec<G1Affine> {
    if exps.is_empty() {
        return Vec::new();
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        if exps.len() >= HYBRID_CPU_GPU_THRESHOLD {
            let split = exps.len() / 2;
            let (gpu_exps, cpu_exps) = exps.split_at(split);
            let (gpu_res, cpu_res) = rayon::join(
                || gpu_enc1_to_affine(&ctx.metal, gpu_exps),
                || batch_enc1_affine_batched_cpu(cpu_exps),
            );
            if let Some(mut combined) = gpu_res {
                combined.extend_from_slice(&cpu_res);
                return combined;
            }
        } else if let Some(res) = gpu_enc1_to_affine(&ctx.metal, exps) {
            return res;
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    batch_enc1_affine_batched_cpu(exps)
}

/// Fixed-base `G2` batch encoding returning normalized affine points via simultaneous
/// Metal GPU + CPU 14-bit batched-affine execution when enabled, falling back to CPU.
pub fn batch_enc2_affine(backend: &GpuBackend, exps: &[Fr]) -> Vec<G2Affine> {
    if exps.is_empty() {
        return Vec::new();
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        if exps.len() >= HYBRID_CPU_GPU_THRESHOLD {
            let split = (exps.len() * 13) / 20;
            let (gpu_exps, cpu_exps) = exps.split_at(split);
            let (gpu_res, cpu_res) = rayon::join(
                || gpu_enc2_to_affine(&ctx.metal, gpu_exps),
                || batch_enc2_affine_batched_cpu(cpu_exps),
            );
            if let Some(mut combined) = gpu_res {
                combined.extend_from_slice(&cpu_res);
                return combined;
            }
        } else if let Some(res) = gpu_enc2_to_affine(&ctx.metal, exps) {
            return res;
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    batch_enc2_affine_batched_cpu(exps)
}

/// Fused fixed-base `G1` batch encode + normalize + compressed serialize into `out`,
/// running Metal GPU and 16-bit batched-affine CPU concurrently for large batches.
pub fn batch_enc1_compressed_into(
    backend: &GpuBackend,
    exps: &[Fr],
    proj_scratch: &mut Vec<G1Projective>,
    z_scratch: &mut Vec<Fq>,
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    if exps.is_empty() {
        out.clear();
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        out.resize(exps.len() * 32, 0);
        if exps.len() >= HYBRID_CPU_GPU_THRESHOLD {
            let split = exps.len() / 2;
            let (gpu_exps, cpu_exps) = exps.split_at(split);
            let (gpu_out, cpu_out) = out.split_at_mut(split * 32);
            let gpu_scalars: Vec<GpuU256> = gpu_exps
                .par_iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect();
            if let Some(job) = ctx.metal.submit_enc1_compressed_async(&gpu_scalars) {
                // All CPU cores run batched-affine encoding while Metal GPU executes asynchronously.
                let cpu_res = batch_enc1_compressed_batched_cpu(cpu_exps, cpu_out);
                if job.wait_into(gpu_out) {
                    return cpu_res;
                }
                cpu_res?;
                return batch_enc1_compressed_batched_cpu(gpu_exps, gpu_out);
            }
        } else if let Some(res) =
            gpu_enc1_compressed_into_slice(&ctx.metal, exps, proj_scratch, z_scratch, out)
        {
            return res;
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    if exps.len() >= PAR_THRESHOLD {
        out.resize(exps.len() * 32, 0);
        return batch_enc1_compressed_batched_cpu(exps, out);
    }
    batch_enc1_compressed_into_cpu(exps, proj_scratch, z_scratch, out)
}

/// Fused fixed-base `G2` batch encode + normalize + compressed serialize into `out`,
/// running Metal GPU and 14-bit batched-affine CPU concurrently for large batches.
pub fn batch_enc2_compressed_into(
    backend: &GpuBackend,
    exps: &[Fr],
    proj_scratch: &mut Vec<G2Projective>,
    z_scratch: &mut Vec<Fq2>,
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    if exps.is_empty() {
        out.clear();
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        out.resize(exps.len() * 64, 0);
        if exps.len() >= HYBRID_CPU_GPU_THRESHOLD {
            let split = (exps.len() * 13) / 20;
            let (gpu_exps, cpu_exps) = exps.split_at(split);
            let (gpu_out, cpu_out) = out.split_at_mut(split * 64);
            let gpu_scalars: Vec<GpuU256> = gpu_exps
                .par_iter()
                .copied()
                .map(GpuU256::from_fr_canonical)
                .collect();
            if let Some(job) = ctx.metal.submit_enc2_compressed_async(&gpu_scalars) {
                // All CPU cores run batched-affine encoding while Metal GPU executes asynchronously.
                let cpu_res = batch_enc2_compressed_batched_cpu(cpu_exps, cpu_out);
                if job.wait_into(gpu_out) {
                    return cpu_res;
                }
                cpu_res?;
                return batch_enc2_compressed_batched_cpu(gpu_exps, gpu_out);
            }
        } else if let Some(res) =
            gpu_enc2_compressed_into_slice(&ctx.metal, exps, proj_scratch, z_scratch, out)
        {
            return res;
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    if exps.len() >= PAR_THRESHOLD {
        out.resize(exps.len() * 64, 0);
        return batch_enc2_compressed_batched_cpu(exps, out);
    }
    batch_enc2_compressed_into_cpu(exps, proj_scratch, z_scratch, out)
}

#[inline]
pub(crate) fn check_canonical_g1_infinity(slot: &[u8]) -> Result<(), SerializationError> {
    if (slot[31] & 0x40) != 0 && (slot[31] != 0x40 || slot[..31].iter().any(|&b| b != 0)) {
        return Err(SerializationError::InvalidData);
    }
    Ok(())
}

#[inline]
pub(crate) fn check_canonical_g2_infinity(slot: &[u8]) -> Result<(), SerializationError> {
    if (slot[63] & 0x40) != 0 && (slot[63] != 0x40 || slot[..63].iter().any(|&b| b != 0)) {
        return Err(SerializationError::InvalidData);
    }
    Ok(())
}

/// CPU fallback for batch `G1` compressed decompression.
fn batch_decompress_g1_cpu(in_bytes: &[u8]) -> Result<Vec<G1Affine>, SerializationError> {
    if in_bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !in_bytes.len().is_multiple_of(32) {
        return Err(SerializationError::InvalidData);
    }
    let count = in_bytes.len() / 32;
    let decode_one = |mut slot: &[u8]| -> Result<G1Affine, SerializationError> {
        check_canonical_g1_infinity(slot)?;
        G1Affine::deserialize_compressed(&mut slot)
    };
    if count < PAR_THRESHOLD {
        in_bytes
            .as_chunks::<32>()
            .0
            .iter()
            .map(|s| decode_one(s.as_slice()))
            .collect()
    } else {
        #[cfg(target_os = "macos")]
        {
            in_bytes.par_chunks_exact(32).map(decode_one).collect()
        }
        #[cfg(not(target_os = "macos"))]
        {
            in_bytes
                .as_chunks::<32>()
                .0
                .iter()
                .map(|s| decode_one(s.as_slice()))
                .collect()
        }
    }
}

/// Batch-decompress 32-byte arkworks compressed BN254 `G1` points, running ~70% on Metal
/// GPU and ~30% on CPU simultaneously for large batches (matching Praxis Section 7.1).
///
/// Rejects non-canonical `x >= p`, off-curve points, and malformed infinity flags with
/// `SerializationError::InvalidData`.
pub fn batch_decompress_g1(
    backend: &GpuBackend,
    in_bytes: &[u8],
) -> Result<Vec<G1Affine>, SerializationError> {
    if in_bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !in_bytes.len().is_multiple_of(32) {
        return Err(SerializationError::InvalidData);
    }
    let count = in_bytes.len() / 32;

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend
        && count >= PAR_THRESHOLD
    {
        if count >= HYBRID_CPU_GPU_THRESHOLD {
            let gpu_count = (count * 7) / 10;
            let (gpu_bytes, cpu_bytes) = in_bytes.split_at(gpu_count * 32);
            let (gpu_res, cpu_res) = rayon::join(
                || {
                    ctx.metal.g1_decompress_batch(gpu_bytes).map(|raw| {
                        raw.into_par_iter()
                            .map(|p| p.to_affine_checked().ok_or(SerializationError::InvalidData))
                            .collect::<Result<Vec<G1Affine>, SerializationError>>()
                    })
                },
                || batch_decompress_g1_cpu(cpu_bytes),
            );
            if let Some(g_res) = gpu_res {
                let mut combined = g_res?;
                combined.extend(cpu_res?);
                return Ok(combined);
            }
        } else if let Some(raw) = ctx.metal.g1_decompress_batch(in_bytes) {
            return raw
                .into_par_iter()
                .map(|p| p.to_affine_checked().ok_or(SerializationError::InvalidData))
                .collect();
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = (backend, count);

    batch_decompress_g1_cpu(in_bytes)
}

/// CPU fallback for batch `G2` compressed decompression (curve check only; subgroup check
/// is performed separately by the caller's batched `G2SubgroupChecker` when enabled).
fn batch_decompress_g2_cpu(in_bytes: &[u8]) -> Result<Vec<G2Affine>, SerializationError> {
    if in_bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !in_bytes.len().is_multiple_of(64) {
        return Err(SerializationError::InvalidData);
    }
    let count = in_bytes.len() / 64;
    let decode_one = |mut slot: &[u8]| -> Result<G2Affine, SerializationError> {
        check_canonical_g2_infinity(slot)?;
        let pt = G2Affine::deserialize_compressed_unchecked(&mut slot)?;
        if !pt.is_on_curve() {
            return Err(SerializationError::InvalidData);
        }
        Ok(pt)
    };
    if count < PAR_THRESHOLD {
        in_bytes
            .as_chunks::<64>()
            .0
            .iter()
            .map(|s| decode_one(s.as_slice()))
            .collect()
    } else {
        #[cfg(target_os = "macos")]
        {
            in_bytes.par_chunks_exact(64).map(decode_one).collect()
        }
        #[cfg(not(target_os = "macos"))]
        {
            in_bytes
                .as_chunks::<64>()
                .0
                .iter()
                .map(|s| decode_one(s.as_slice()))
                .collect()
        }
    }
}

/// Batch-decompress 64-byte arkworks compressed BN254 `G2` points (validating canonical
/// `Fq2` coordinates and curve membership, leaving prime-order subgroup validation to the
/// caller's batched RLC checker), running ~70% on Metal GPU and ~30% on CPU concurrently.
pub fn batch_decompress_g2(
    backend: &GpuBackend,
    in_bytes: &[u8],
) -> Result<Vec<G2Affine>, SerializationError> {
    if in_bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !in_bytes.len().is_multiple_of(64) {
        return Err(SerializationError::InvalidData);
    }
    let count = in_bytes.len() / 64;

    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend
        && count >= 128
    {
        if count >= 1024 {
            let gpu_count = (count * 7) / 10;
            let (gpu_bytes, cpu_bytes) = in_bytes.split_at(gpu_count * 64);
            let (gpu_res, cpu_res) = rayon::join(
                || {
                    ctx.metal.g2_decompress_batch(gpu_bytes).map(|raw| {
                        raw.into_par_iter()
                            .map(|p| p.to_affine_checked().ok_or(SerializationError::InvalidData))
                            .collect::<Result<Vec<G2Affine>, SerializationError>>()
                    })
                },
                || batch_decompress_g2_cpu(cpu_bytes),
            );
            if let Some(g_res) = gpu_res {
                let mut combined = g_res?;
                combined.extend(cpu_res?);
                return Ok(combined);
            }
        } else if let Some(raw) = ctx.metal.g2_decompress_batch(in_bytes) {
            return raw
                .into_par_iter()
                .map(|p| p.to_affine_checked().ok_or(SerializationError::InvalidData))
                .collect();
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = (backend, count);

    batch_decompress_g2_cpu(in_bytes)
}

/// True batched-affine 16-bit signed Booth `G1` fixed-base encoding directly on the Metal GPU
/// (16 windows of affine additions sharing `fq_batch_inv_32` per window, zero Z-normalization).
/// Falls back to CPU batched-affine when Metal is unavailable.
pub fn batch_enc1_affine_batched_gpu(backend: &GpuBackend, exps: &[Fr]) -> Vec<G1Affine> {
    if exps.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let scalars: Vec<GpuU256> = exps
            .par_iter()
            .copied()
            .map(GpuU256::from_fr_canonical)
            .collect();
        if let Some(raw) = ctx.metal.batch_enc1_affine_gpu(&scalars) {
            return raw
                .into_par_iter()
                .map(|p| p.to_affine_checked().expect("valid GPU affine G1 point"))
                .collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;
    batch_enc1_affine_batched_cpu(exps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::{AffineRepr, CurveGroup};
    use ark_serialize::CanonicalSerialize;

    #[test]
    fn gpu_on_device_compress_and_decompress_match_arkworks_bit_for_bit() {
        let gpu = GpuBackend::auto();
        let cpu = GpuBackend::disabled();

        // Include 0 (infinity), 1, -1, and 5,000 non-trivial scalars to exercise hybrid split.
        let mut exps = Vec::with_capacity(5004);
        exps.push(Fr::from(0u64));
        exps.push(Fr::from(1u64));
        exps.push(-Fr::from(1u64));
        for i in 2..5003u64 {
            exps.push(Fr::from(i.wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        }

        // G1 compressed parity
        let mut gpu_g1_bytes = Vec::new();
        let mut cpu_g1_bytes = Vec::new();
        let (mut p1, mut z1) = (Vec::new(), Vec::new());
        batch_enc1_compressed_into(&gpu, &exps, &mut p1, &mut z1, &mut gpu_g1_bytes).unwrap();
        batch_enc1_compressed_into(&cpu, &exps, &mut p1, &mut z1, &mut cpu_g1_bytes).unwrap();
        assert_eq!(
            gpu_g1_bytes, cpu_g1_bytes,
            "G1 GPU compressed bytes mismatch"
        );

        // G2 compressed parity
        let mut gpu_g2_bytes = Vec::new();
        let mut cpu_g2_bytes = Vec::new();
        let (mut p2, mut z2) = (Vec::new(), Vec::new());
        batch_enc2_compressed_into(&gpu, &exps, &mut p2, &mut z2, &mut gpu_g2_bytes).unwrap();
        batch_enc2_compressed_into(&cpu, &exps, &mut p2, &mut z2, &mut cpu_g2_bytes).unwrap();
        assert_eq!(
            gpu_g2_bytes, cpu_g2_bytes,
            "G2 GPU compressed bytes mismatch"
        );

        // G1 hybrid GPU+CPU decompression parity
        let dec_gpu = batch_decompress_g1(&gpu, &gpu_g1_bytes).unwrap();
        let dec_cpu = batch_decompress_g1(&cpu, &gpu_g1_bytes).unwrap();
        assert_eq!(dec_gpu, dec_cpu, "G1 GPU decompression mismatch");
        assert_eq!(dec_gpu[0], G1Affine::identity());
        assert_eq!(dec_gpu[1], G1Affine::generator());
        assert_eq!(
            dec_gpu[2],
            (-G1Affine::generator().into_group()).into_affine()
        );

        // Reject invalid off-curve / non-canonical / bad-infinity bytes (both CPU & GPU)
        let mut bad = gpu_g1_bytes[..512 * 32].to_vec();
        bad[31] = 0xc0; // infinity + y_neg flag set (invalid)
        assert!(batch_decompress_g1(&gpu, &bad).is_err());
        assert!(batch_decompress_g1(&cpu, &bad).is_err());

        // Non-canonical infinity with nonzero x payload must be rejected identically on CPU & GPU
        let mut bad_inf_payload = gpu_g1_bytes[..512 * 32].to_vec();
        bad_inf_payload[0..32].fill(0);
        bad_inf_payload[0] = 1;
        bad_inf_payload[31] = 0x40;
        assert!(batch_decompress_g1(&gpu, &bad_inf_payload).is_err());
        assert!(batch_decompress_g1(&cpu, &bad_inf_payload).is_err());

        let mut bad2 = gpu_g1_bytes[..512 * 32].to_vec();
        for b in &mut bad2[0..32] {
            *b = 0xff; // non-canonical x >= p
        }
        bad2[31] = 0x3f;
        assert!(batch_decompress_g1(&gpu, &bad2).is_err());

        // G2 hybrid GPU+CPU decompression parity
        let dec2_gpu = batch_decompress_g2(&gpu, &gpu_g2_bytes).unwrap();
        let dec2_cpu = batch_decompress_g2(&cpu, &gpu_g2_bytes).unwrap();
        assert_eq!(dec2_gpu, dec2_cpu, "G2 GPU decompression mismatch");
        assert_eq!(dec2_gpu[0], G2Affine::identity());
        assert_eq!(dec2_gpu[1], G2Affine::generator());
        assert_eq!(
            dec2_gpu[2],
            (-G2Affine::generator().into_group()).into_affine()
        );

        // Reject invalid G2 bad-infinity flag and nonzero-payload infinity on BOTH CPU & GPU
        let mut bad_g2 = gpu_g2_bytes[..128 * 64].to_vec();
        bad_g2[63] = 0xc0;
        assert!(batch_decompress_g2(&gpu, &bad_g2).is_err());
        assert!(batch_decompress_g2(&cpu, &bad_g2).is_err());

        let mut bad_g2_payload = gpu_g2_bytes[..128 * 64].to_vec();
        bad_g2_payload[0..64].fill(0);
        bad_g2_payload[0] = 1;
        bad_g2_payload[63] = 0x40;
        assert!(batch_decompress_g2(&gpu, &bad_g2_payload).is_err());
        assert!(batch_decompress_g2(&cpu, &bad_g2_payload).is_err());

        // Also check direct serialize_compressed on generator matches byte-for-byte
        let mut ref_gen = Vec::new();
        G1Affine::generator()
            .serialize_compressed(&mut ref_gen)
            .unwrap();
        assert_eq!(&gpu_g1_bytes[32..64], ref_gen.as_slice());

        // True batched-affine 16-bit GPU fixed-base parity + benchmark vs Jacobian 16-bit
        let aff_gpu = batch_enc1_affine_batched_gpu(&gpu, &exps);
        let aff_cpu = batch_enc1_affine(&cpu, &exps);
        assert_eq!(aff_gpu, aff_cpu, "GPU batched-affine G1 enc1 mismatch");

        let bench_n = 32_768usize;
        let bench_s: Vec<Fr> = (0..bench_n as u64)
            .map(|i| Fr::from(i.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1)))
            .collect();
        let t0 = std::time::Instant::now();
        let res_aff = batch_enc1_affine_batched_gpu(&gpu, &bench_s);
        let aff_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = std::time::Instant::now();
        let res_hyb = batch_enc1_affine(&gpu, &bench_s);
        let hyb_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(res_aff, res_hyb);
        eprintln!(
            "[bench 32k G1 enc1] gpu_batched_affine={aff_ms:.2}ms vs hybrid_proj={hyb_ms:.2}ms"
        );
    }
}
