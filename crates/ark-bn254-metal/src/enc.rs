use ark_bn254::{Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
#[cfg(target_os = "macos")]
use ark_ff::{Field, Zero};
#[cfg(target_os = "macos")]
use ark_serialize::CanonicalSerialize;
use ark_serialize::SerializationError;
#[cfg(target_os = "macos")]
use rayon::prelude::*;

use super::GpuBackend;
#[cfg(target_os = "macos")]
use super::fq_mont::GpuU256;
use crate::booth::{
    PAR_THRESHOLD, batch_enc1_affine_batched_cpu, batch_enc1_compressed_batched_cpu,
    batch_enc1_compressed_into_cpu, batch_enc2_affine_batched_cpu,
    batch_enc2_compressed_batched_cpu, batch_enc2_compressed_into_cpu,
};
#[cfg(target_os = "macos")]
use crate::booth::batch_inversion_serial;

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
        let proj: Vec<G1Projective> = gpu_proj.iter().copied().map(|p| p.to_projective()).collect();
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
        let proj: Vec<G2Projective> = gpu_proj.iter().copied().map(|p| p.to_projective()).collect();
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
    proj_scratch: &mut Vec<G1Projective>,
    z_scratch: &mut Vec<Fq>,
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
    let gpu_proj = metal.batch_enc1_proj(&scalars)?;
    if exps.len() < PAR_THRESHOLD {
        proj_scratch.clear();
        proj_scratch.extend(gpu_proj.iter().copied().map(|p| p.to_projective()));
        z_scratch.clear();
        z_scratch.extend(proj_scratch.iter().map(|p| p.z));
        batch_inversion_serial(z_scratch);
        for ((g, &z_inv), mut slot) in proj_scratch
            .iter()
            .zip(z_scratch.iter())
            .zip(out_slice.chunks_exact_mut(32))
        {
            let aff = if g.is_zero() {
                G1Affine::identity()
            } else {
                let z2 = z_inv.square();
                G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
            };
            if let Err(e) = aff.serialize_compressed(&mut slot) {
                return Some(Err(e));
            }
        }
        return Some(Ok(()));
    }

    proj_scratch.resize(exps.len(), G1Projective::zero());
    proj_scratch
        .par_iter_mut()
        .zip(gpu_proj.par_iter())
        .for_each(|(dst, gp)| *dst = gp.to_projective());
    z_scratch.resize(exps.len(), Fq::zero());
    z_scratch
        .par_iter_mut()
        .zip(proj_scratch.par_iter())
        .for_each(|(dst, p)| *dst = p.z);
    ark_ff::batch_inversion(z_scratch);
    Some(
        proj_scratch
            .par_iter()
            .zip(z_scratch.par_iter())
            .zip(out_slice.par_chunks_exact_mut(32))
            .try_for_each(|((g, &z_inv), mut slot)| {
                let aff = if g.is_zero() {
                    G1Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)
            }),
    )
}

#[cfg(target_os = "macos")]
fn gpu_enc2_compressed_into_slice(
    metal: &super::metal_backend::MetalContext,
    exps: &[Fr],
    proj_scratch: &mut Vec<G2Projective>,
    z_scratch: &mut Vec<Fq2>,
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
    let gpu_proj = metal.batch_enc2_proj(&scalars)?;
    if exps.len() < PAR_THRESHOLD {
        proj_scratch.clear();
        proj_scratch.extend(gpu_proj.iter().copied().map(|p| p.to_projective()));
        z_scratch.clear();
        z_scratch.extend(proj_scratch.iter().map(|p| p.z));
        batch_inversion_serial(z_scratch);
        for ((g, &z_inv), mut slot) in proj_scratch
            .iter()
            .zip(z_scratch.iter())
            .zip(out_slice.chunks_exact_mut(64))
        {
            let aff = if g.is_zero() {
                G2Affine::identity()
            } else {
                let z2 = z_inv.square();
                G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
            };
            if let Err(e) = aff.serialize_compressed(&mut slot) {
                return Some(Err(e));
            }
        }
        return Some(Ok(()));
    }

    proj_scratch.resize(exps.len(), G2Projective::zero());
    proj_scratch
        .par_iter_mut()
        .zip(gpu_proj.par_iter())
        .for_each(|(dst, gp)| *dst = gp.to_projective());
    z_scratch.resize(exps.len(), Fq2::zero());
    z_scratch
        .par_iter_mut()
        .zip(proj_scratch.par_iter())
        .for_each(|(dst, p)| *dst = p.z);
    ark_ff::batch_inversion(z_scratch);
    Some(
        proj_scratch
            .par_iter()
            .zip(z_scratch.par_iter())
            .zip(out_slice.par_chunks_exact_mut(64))
            .try_for_each(|((g, &z_inv), mut slot)| {
                let aff = if g.is_zero() {
                    G2Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)
            }),
    )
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
            let (gpu_res, cpu_res) = rayon::join(
                || {
                    gpu_enc1_compressed_into_slice(
                        &ctx.metal,
                        gpu_exps,
                        proj_scratch,
                        z_scratch,
                        gpu_out,
                    )
                },
                || batch_enc1_compressed_batched_cpu(cpu_exps, cpu_out),
            );
            if let Some(g_ok) = gpu_res {
                g_ok?;
                return cpu_res;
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
            let (gpu_res, cpu_res) = rayon::join(
                || {
                    gpu_enc2_compressed_into_slice(
                        &ctx.metal,
                        gpu_exps,
                        proj_scratch,
                        z_scratch,
                        gpu_out,
                    )
                },
                || batch_enc2_compressed_batched_cpu(cpu_exps, cpu_out),
            );
            if let Some(g_ok) = gpu_res {
                g_ok?;
                return cpu_res;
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
