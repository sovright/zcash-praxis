//! Metal GPU Pippenger Multi-Scalar Multiplication (MSM) for BN254 `G1`.
//!
//! Uses signed Booth window decomposition (`c = 12` bits -> `22` windows × `2,048`
//! buckets = `45,056` independent GPU buckets) with CPU schedule preparation and
//! zero-atomic 1-thread-per-bucket GPU accumulation, falling back transparently to
//! `ark_ec::VariableBaseMSM::msm_unchecked` for small inputs or when GPU is disabled.

use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::VariableBaseMSM;
use ark_ff::Zero;
#[cfg(target_os = "macos")]
use ark_ff::{AdditiveGroup, PrimeField};
#[cfg(target_os = "macos")]
use rayon::prelude::*;

use super::GpuBackend;
#[cfg(target_os = "macos")]
use super::fq_mont::GpuG1Affine;

#[cfg(target_os = "macos")]
const MSM_GPU_THRESHOLD: usize = 2048;

#[cfg(target_os = "macos")]
fn msm_g1_gpu(
    metal: &super::metal_backend::MetalContext,
    pts: &[G1Affine],
    scalars: &[Fr],
) -> Option<G1Projective> {
    let n = pts.len();
    debug_assert_eq!(n, scalars.len());
    if n == 0 || n > (1usize << 30) {
        return None;
    }

    // Window width c = 12 (signed Booth: digits in [-2048, +2048], 2048 buckets/window, 22 windows).
    const C: usize = 12;
    const HALF: u32 = 1 << (C - 1); // 2048
    const RADIX: u32 = 1 << C; // 4096
    const MASK: u64 = (RADIX as u64) - 1;
    const NUM_WINDOWS: usize = 255_usize.div_ceil(C); // 22
    const BUCKETS_PER_WIN: usize = HALF as usize; // 2048
    const TOTAL_BUCKETS: usize = NUM_WINDOWS * BUCKETS_PER_WIN; // 45,056

    // Convert scalars to canonical limbs once in parallel.
    let limbs_vec: Vec<[u64; 4]> = scalars.par_iter().map(|s| s.into_bigint().0).collect();

    // Decode signed Booth digits for all scalars across all windows:
    // digits[i * NUM_WINDOWS + w] = signed digit in [-2048, +2048].
    // Compute per-window bucket schedules in parallel across windows.
    // First compute carry-propagated digits per scalar (fast serial 22-step loop per scalar, parallel over scalars).
    let encoded_digits: Vec<[i16; NUM_WINDOWS]> = limbs_vec
        .par_iter()
        .map(|limbs| {
            let mut out = [0i16; NUM_WINDOWS];
            let mut carry = 0u32;
            for (w, slot) in out.iter_mut().enumerate() {
                let bit = w * C;
                let limb_idx = bit / 64;
                let bit_in_limb = bit % 64;
                let lo = limbs[limb_idx] >> bit_in_limb;
                let hi = if bit_in_limb + C > 64 && limb_idx < 3 {
                    limbs[limb_idx + 1] << (64 - bit_in_limb)
                } else {
                    0
                };
                let u_i = ((lo | hi) & MASK) as u32;
                let val = u_i + carry;
                if val > HALF {
                    carry = 1;
                    *slot = -((RADIX - val) as i16);
                } else {
                    carry = 0;
                    *slot = val as i16;
                }
            }
            out
        })
        .collect();

    // Build per-window bucket CSR schedules in parallel across the 22 windows.
    let win_schedules: Vec<(Vec<u32>, Vec<u32>)> = (0..NUM_WINDOWS)
        .into_par_iter()
        .map(|w| {
            let mut counts = vec![0u32; BUCKETS_PER_WIN];
            for digits in &encoded_digits {
                let d = digits[w];
                if d != 0 {
                    let b = d.unsigned_abs() as usize - 1;
                    counts[b] += 1;
                }
            }
            let mut offsets = vec![0u32; BUCKETS_PER_WIN + 1];
            let mut sum = 0u32;
            for b in 0..BUCKETS_PER_WIN {
                offsets[b] = sum;
                sum += counts[b];
            }
            offsets[BUCKETS_PER_WIN] = sum;

            let mut entries = vec![0u32; sum as usize];
            let mut write_pos = offsets[..BUCKETS_PER_WIN].to_vec();
            for (pt_idx, digits) in encoded_digits.iter().enumerate() {
                let d = digits[w];
                if d != 0 {
                    let b = d.unsigned_abs() as usize - 1;
                    let sign = u32::from(d < 0);
                    let pos = write_pos[b] as usize;
                    entries[pos] = ((pt_idx as u32) << 1) | sign;
                    write_pos[b] += 1;
                }
            }
            (offsets, entries)
        })
        .collect();

    // Concatenate per-window schedules into a single flat CSR buffer for one GPU dispatch.
    let total_entries: usize = win_schedules.iter().map(|(_, e)| e.len()).sum();
    if total_entries == 0 {
        return Some(G1Projective::zero());
    }
    let mut flat_offsets = Vec::with_capacity(TOTAL_BUCKETS + 1);
    let mut flat_entries = Vec::with_capacity(total_entries);
    let mut base_off = 0u32;
    for (offs, ents) in &win_schedules {
        for &o in &offs[..BUCKETS_PER_WIN] {
            flat_offsets.push(base_off + o);
        }
        flat_entries.extend_from_slice(ents);
        base_off += ents.len() as u32;
    }
    flat_offsets.push(base_off);

    let gpu_pts: Vec<GpuG1Affine> = pts
        .par_iter()
        .copied()
        .map(GpuG1Affine::from_affine)
        .collect();
    let gpu_buckets =
        metal.g1_msm_buckets(&gpu_pts, &flat_entries, &flat_offsets, TOTAL_BUCKETS)?;

    // Parallel running-sum reduction per window, then Horner combination across 22 windows.
    let window_sums: Vec<G1Projective> = (0..NUM_WINDOWS)
        .into_par_iter()
        .map(|w| {
            let slice = &gpu_buckets[w * BUCKETS_PER_WIN..(w + 1) * BUCKETS_PER_WIN];
            let mut running = G1Projective::zero();
            let mut sum = G1Projective::zero();
            for b in slice.iter().rev() {
                let pt = b.to_projective();
                if !pt.is_zero() {
                    running += pt;
                }
                sum += running;
            }
            sum
        })
        .collect();

    let mut total = G1Projective::zero();
    for w_sum in window_sums.into_iter().rev() {
        for _ in 0..C {
            total.double_in_place();
        }
        total += w_sum;
    }
    Some(total)
}

/// Multi-scalar multiplication in BN254 `G1` using Metal GPU Pippenger bucket accumulation
/// for large inputs (`>= 2,048` points), falling back transparently to `ark-ec` CPU MSM.
pub fn msm_g1(backend: &GpuBackend, pts: &[G1Affine], scalars: &[Fr]) -> G1Projective {
    assert_eq!(pts.len(), scalars.len(), "msm_g1: length mismatch");
    if pts.is_empty() {
        return G1Projective::zero();
    }

    #[cfg(target_os = "macos")]
    if pts.len() >= MSM_GPU_THRESHOLD
        && let GpuBackend::Device(ctx) = backend
        && let Some(res) = msm_g1_gpu(&ctx.metal, pts, scalars)
    {
        return res;
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    G1Projective::msm_unchecked(pts, scalars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::batch_enc1_affine;

    #[test]
    fn gpu_pippenger_msm_g1_matches_arkworks_cpu_exactly() {
        let gpu = GpuBackend::auto();
        let cpu = GpuBackend::disabled();

        let n = 4096usize;
        let pt_scalars: Vec<Fr> = (0..n)
            .map(|i| {
                Fr::from(
                    (i as u64)
                        .wrapping_mul(0x517c_c1b7_2722_0a95)
                        .wrapping_add(1),
                )
            })
            .collect();
        let pts = batch_enc1_affine(&cpu, &pt_scalars);
        let mut scalars: Vec<Fr> = (0..n)
            .map(|i| Fr::from((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .collect();
        scalars[0] = Fr::from(0u64);
        scalars[1] = Fr::from(1u64);
        scalars[2] = -Fr::from(1u64);

        let expected = msm_g1(&cpu, &pts, &scalars);
        let got = msm_g1(&gpu, &pts, &scalars);
        assert_eq!(got, expected, "GPU Pippenger G1 MSM mismatch");

        // All-zero scalars -> identity
        let zeros = vec![Fr::from(0u64); n];
        assert!(msm_g1(&gpu, &pts, &zeros).is_zero());
    }
}
