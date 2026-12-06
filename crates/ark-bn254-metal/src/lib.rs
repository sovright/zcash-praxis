//! Optional Metal GPU compute backend for BN254 field arithmetic, fixed-base
//! 10-bit signed Booth point encoding, and parallel `Fq12` Pollard's Kangaroo.
//!
//! Automatically falls back to the CPU `Bn254Groups` backend when Metal is unavailable
//! (e.g., non-macOS hosts, sandboxed environments without IOKit GPU access, or when
//! `PRAXIS_DISABLE_GPU` is set).

pub mod aarch64_fq;
pub mod booth;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
mod cuda_backend;
pub mod enc;
pub mod fq_mont;
pub mod kangaroo;
pub mod koshelev;
#[cfg(target_os = "macos")]
mod metal_backend;
pub mod msm;
pub mod xtr_bsgs;

#[cfg(any(target_os = "macos", feature = "cuda"))]
use std::sync::Arc;
use std::sync::OnceLock;

use ark_bn254::{Fq, Fq2};
use ark_ff::Field;

#[cfg(target_os = "macos")]
use self::fq_mont::{GpuFq2, GpuU256};

pub use enc::{
    batch_decompress_g1, batch_decompress_g2, batch_enc1_affine, batch_enc1_compressed_into,
    batch_enc2_affine, batch_enc2_compressed_into,
};
pub use kangaroo::find_t_kangaroo_parallel;
pub use koshelev::{
    batch_enc1_koshelev_into, batch_enc2_koshelev_into, koshelev_compress_g1_triples,
    koshelev_compress_g2, koshelev_decompress_g1_triples, koshelev_decompress_g2,
};
pub use msm::msm_g1;
pub use xtr_bsgs::{XtrBabyPrecomp, find_t_xtr_bsgs};

fn gpu_disabled_by_env() -> bool {
    std::env::var("PRAXIS_DISABLE_GPU")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

/// Handle to an initialized Metal compute context (macOS) or an unconstructible
/// zero-sized stub on non-macOS platforms.
#[cfg(target_os = "macos")]
#[derive(Clone, Debug)]
pub struct GpuContext {
    pub(crate) metal: Arc<metal_backend::MetalContext>,
}

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
#[derive(Clone, Debug)]
pub struct GpuContext {
    pub(crate) cuda: Arc<cuda_backend::CudaBackend>,
}

#[cfg(not(any(target_os = "macos", feature = "cuda")))]
#[derive(Clone, Debug)]
pub struct GpuContext {
    _private: (),
}

impl GpuContext {
    /// Attempt to initialize the Metal GPU backend.
    ///
    /// Returns `None` if `PRAXIS_DISABLE_GPU` is truthy (`"1"|"true"|"yes"`),
    /// on non-macOS targets, if no Metal device is exposed, or if shader compilation fails.
    pub fn try_init() -> Option<Self> {
        if gpu_disabled_by_env() {
            return None;
        }
        #[cfg(target_os = "macos")]
        {
            let metal = metal_backend::MetalContext::try_init()?;
            Some(Self {
                metal: Arc::new(metal),
            })
        }
        #[cfg(all(feature = "cuda", not(target_os = "macos")))]
        {
            let cuda = cuda_backend::CudaBackend::try_init()?;
            Some(Self {
                cuda: Arc::new(cuda),
            })
        }
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        {
            None
        }
    }

    /// Cached global `GpuContext` initialized once on first access.
    pub fn global() -> Option<&'static Self> {
        static GLOBAL_CTX: OnceLock<Option<GpuContext>> = OnceLock::new();
        GLOBAL_CTX.get_or_init(Self::try_init).as_ref()
    }

    /// Human-readable GPU device name.
    pub fn device_name(&self) -> &str {
        #[cfg(target_os = "macos")]
        {
            self.metal.device_name()
        }
        #[cfg(all(feature = "cuda", not(target_os = "macos")))]
        {
            &self.cuda.device_name
        }
        #[cfg(not(any(target_os = "macos", feature = "cuda")))]
        {
            ""
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn kangaroo_device(&self) -> &metal_backend::MetalContext {
        &self.metal
    }

    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    pub(crate) fn kangaroo_device(&self) -> &cuda_backend::CudaBackend {
        &self.cuda
    }
}

/// Explicit backend selector allowing tests and callers to route between the live
/// GPU device and deterministic CPU fallback.
#[derive(Clone, Debug)]
pub enum GpuBackend {
    Device(GpuContext),
    Disabled,
}

impl GpuBackend {
    /// Auto-detect and select the global GPU device if available, else `Disabled`.
    pub fn auto() -> Self {
        match GpuContext::global() {
            Some(ctx) => Self::Device(ctx.clone()),
            None => Self::Disabled,
        }
    }

    /// Force CPU fallback regardless of hardware GPU availability.
    pub fn disabled() -> Self {
        Self::Disabled
    }

    /// Returns `true` if backed by a live GPU device.
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Device(_))
    }

    /// Returns the GPU device name if backed by a live GPU device.
    pub fn device_name(&self) -> Option<&str> {
        match self {
            Self::Device(ctx) => Some(ctx.device_name()),
            Self::Disabled => None,
        }
    }
}

/// Batch Montgomery addition in BN254 `Fq`.
pub fn fq_mont_add_batch(backend: &GpuBackend, a: &[Fq], b: &[Fq]) -> Vec<Fq> {
    assert_eq!(a.len(), b.len(), "fq_mont_add_batch: length mismatch");
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuU256> = a.iter().copied().map(GpuU256::from_fq).collect();
        let gb: Vec<GpuU256> = b.iter().copied().map(GpuU256::from_fq).collect();
        if let Some(out) = ctx.metal.fq_add_batch(&ga, &gb) {
            return out.into_iter().map(GpuU256::to_fq).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

/// Batch Montgomery subtraction in BN254 `Fq`.
pub fn fq_mont_sub_batch(backend: &GpuBackend, a: &[Fq], b: &[Fq]) -> Vec<Fq> {
    assert_eq!(a.len(), b.len(), "fq_mont_sub_batch: length mismatch");
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuU256> = a.iter().copied().map(GpuU256::from_fq).collect();
        let gb: Vec<GpuU256> = b.iter().copied().map(GpuU256::from_fq).collect();
        if let Some(out) = ctx.metal.fq_sub_batch(&ga, &gb) {
            return out.into_iter().map(GpuU256::to_fq).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

/// Batch Montgomery multiplication in BN254 `Fq`.
pub fn fq_mont_mul_batch(backend: &GpuBackend, a: &[Fq], b: &[Fq]) -> Vec<Fq> {
    assert_eq!(a.len(), b.len(), "fq_mont_mul_batch: length mismatch");
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuU256> = a.iter().copied().map(GpuU256::from_fq).collect();
        let gb: Vec<GpuU256> = b.iter().copied().map(GpuU256::from_fq).collect();
        if let Some(out) = ctx.metal.fq_mul_batch(&ga, &gb) {
            return out.into_iter().map(GpuU256::to_fq).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect()
}

/// Batch Montgomery squaring in BN254 `Fq`.
pub fn fq_mont_square_batch(backend: &GpuBackend, a: &[Fq]) -> Vec<Fq> {
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuU256> = a.iter().copied().map(GpuU256::from_fq).collect();
        if let Some(out) = ctx.metal.fq_sqr_batch(&ga) {
            return out.into_iter().map(GpuU256::to_fq).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().map(|&x| x.square()).collect()
}

/// Batch Montgomery addition in BN254 `Fq2`.
pub fn fq2_mont_add_batch(backend: &GpuBackend, a: &[Fq2], b: &[Fq2]) -> Vec<Fq2> {
    assert_eq!(a.len(), b.len(), "fq2_mont_add_batch: length mismatch");
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuFq2> = a.iter().copied().map(GpuFq2::from_fq2).collect();
        let gb: Vec<GpuFq2> = b.iter().copied().map(GpuFq2::from_fq2).collect();
        if let Some(out) = ctx.metal.fq2_add_batch(&ga, &gb) {
            return out.into_iter().map(GpuFq2::to_fq2).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

/// Batch Montgomery subtraction in BN254 `Fq2`.
pub fn fq2_mont_sub_batch(backend: &GpuBackend, a: &[Fq2], b: &[Fq2]) -> Vec<Fq2> {
    assert_eq!(a.len(), b.len(), "fq2_mont_sub_batch: length mismatch");
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuFq2> = a.iter().copied().map(GpuFq2::from_fq2).collect();
        let gb: Vec<GpuFq2> = b.iter().copied().map(GpuFq2::from_fq2).collect();
        if let Some(out) = ctx.metal.fq2_sub_batch(&ga, &gb) {
            return out.into_iter().map(GpuFq2::to_fq2).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect()
}

/// Batch Montgomery multiplication in BN254 `Fq2`.
pub fn fq2_mont_mul_batch(backend: &GpuBackend, a: &[Fq2], b: &[Fq2]) -> Vec<Fq2> {
    assert_eq!(a.len(), b.len(), "fq2_mont_mul_batch: length mismatch");
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuFq2> = a.iter().copied().map(GpuFq2::from_fq2).collect();
        let gb: Vec<GpuFq2> = b.iter().copied().map(GpuFq2::from_fq2).collect();
        if let Some(out) = ctx.metal.fq2_mul_batch(&ga, &gb) {
            return out.into_iter().map(GpuFq2::to_fq2).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect()
}

/// Batch Montgomery squaring in BN254 `Fq2`.
pub fn fq2_mont_square_batch(backend: &GpuBackend, a: &[Fq2]) -> Vec<Fq2> {
    if a.is_empty() {
        return Vec::new();
    }
    #[cfg(target_os = "macos")]
    if let GpuBackend::Device(ctx) = backend {
        let ga: Vec<GpuFq2> = a.iter().copied().map(GpuFq2::from_fq2).collect();
        if let Some(out) = ctx.metal.fq2_sqr_batch(&ga) {
            return out.into_iter().map(GpuFq2::to_fq2).collect();
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    a.iter().map(|&x| x.square()).collect()
}

/// CUDA fixed-base comb: `scalars` holds four little-endian limbs per scalar, and `out`
/// receives the compressed encoding of each `scalar * G` as little-endian words (`4` per G1
/// point, `8` per G2 point). A slot whose last word has both of its top bits set is not an
/// encoding: the device hit an exceptional addition there and the caller computes that
/// point. `None` if the device call fails (the caller falls back to the CPU).
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_fixed_base(
    ctx: &GpuContext,
    scalars: &[u64],
    g2: bool,
    out: &mut Vec<u64>,
) -> Option<()> {
    ctx.cuda.comb_compressed(scalars, g2, out)
}

/// Group sums of a device row fold: `None` for a group with a strip the device rejected.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn fold_sums<P: Send + std::iter::Sum<P>>(
    out: &cuda_backend::FoldOutput,
    words: usize,
    point: impl Fn(&[u64]) -> P + Sync,
) -> Vec<Option<P>> {
    use rayon::prelude::*;
    out.sums
        .par_chunks_exact(words * out.per_group)
        .zip(out.status.par_chunks_exact(out.per_group))
        .map(|(strips, status)| {
            // A strip the device accepted holds at least one point, so its `z` is not zero.
            status
                .iter()
                .all(|&st| st == 0)
                .then(|| strips.chunks_exact(words).map(&point).sum())
        })
        .collect()
}

/// A G1 point from the device's Jacobian Montgomery limbs (`z == 0`, which arkworks reads as
/// the identity, for an empty sum).
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn jacobian_g1(c: &[u64]) -> ark_bn254::G1Projective {
    let f = |c: &[u64]| ark_bn254::Fq::new_unchecked(ark_ff::BigInt([c[0], c[1], c[2], c[3]]));
    ark_bn254::G1Projective {
        x: f(&c[0..4]),
        y: f(&c[4..8]),
        z: f(&c[8..12]),
    }
}

/// [`jacobian_g1`] over G2.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn jacobian_g2(c: &[u64]) -> ark_bn254::G2Projective {
    use ark_bn254::{Fq, Fq2};
    let f = |c: &[u64]| Fq::new_unchecked(ark_ff::BigInt([c[0], c[1], c[2], c[3]]));
    let f2 = |c: &[u64]| Fq2::new(f(&c[0..4]), f(&c[4..8]));
    ark_bn254::G2Projective {
        x: f2(&c[0..8]),
        y: f2(&c[8..16]),
        z: f2(&c[16..24]),
    }
}

/// CUDA row folds for decryption: `slots` holds `groups * group_len` compressed G1 points in
/// the arkworks encoding, four little-endian words each. Returns the sum of each group, or
/// `None` for a group that holds anything but finite points with canonical coordinates on
/// the curve, or whose sum hit an exceptional addition: the caller folds such a group
/// itself. Returns `None` if the device call fails.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_fold_g1(
    ctx: &GpuContext,
    slots: &[u64],
    groups: usize,
    group_len: usize,
) -> Option<Vec<Option<ark_bn254::G1Projective>>> {
    use ark_bn254::Fq;
    let out = ctx
        .cuda
        .fold_groups(slots, groups, group_len, false, None)?;
    let f = |c: &[u64]| Fq::new_unchecked(ark_ff::BigInt([c[0], c[1], c[2], c[3]]));
    Some(fold_sums(&out, 12, |c| ark_bn254::G1Projective {
        x: f(&c[0..4]),
        y: f(&c[4..8]),
        z: f(&c[8..12]),
    }))
}

/// CUDA decompression of the compressed G1 points in `slots` (four little-endian words each,
/// as for [`cuda_fold_g1`]): each point, or `None` for a slot that holds anything but a finite
/// point with canonical coordinates on the curve, which the caller decodes itself. Returns
/// `None` if the device call fails.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_decompress_g1(
    ctx: &GpuContext,
    slots: &[u64],
) -> Option<Vec<Option<ark_bn254::G1Affine>>> {
    use ark_bn254::Fq;
    use rayon::prelude::*;
    let (pts, status) = ctx.cuda.decompress(slots, false)?;
    let f = |c: &[u64]| Fq::new_unchecked(ark_ff::BigInt([c[0], c[1], c[2], c[3]]));
    Some(
        pts.par_chunks_exact(8)
            .zip(status.par_iter())
            .map(|(c, &st)| {
                (st == 0).then(|| ark_bn254::G1Affine::new_unchecked(f(&c[0..4]), f(&c[4..8])))
            })
            .collect(),
    )
}

/// [`cuda_decompress_g1`] for G2 points (eight words a slot; on the curve, the subgroup is
/// not checked).
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_decompress_g2(
    ctx: &GpuContext,
    slots: &[u64],
) -> Option<Vec<Option<ark_bn254::G2Affine>>> {
    use ark_bn254::{Fq, Fq2};
    use rayon::prelude::*;
    let (pts, status) = ctx.cuda.decompress(slots, true)?;
    let f = |c: &[u64]| Fq::new_unchecked(ark_ff::BigInt([c[0], c[1], c[2], c[3]]));
    let f2 = |c: &[u64]| Fq2::new(f(&c[0..4]), f(&c[4..8]));
    Some(
        pts.par_chunks_exact(16)
            .zip(status.par_iter())
            .map(|(c, &st)| {
                (st == 0).then(|| ark_bn254::G2Affine::new_unchecked(f2(&c[0..8]), f2(&c[8..16])))
            })
            .collect(),
    )
}

/// [`cuda_fold_g1`] for G2 points (eight words a slot; on the curve, the subgroup is not
/// checked). Given an MSM (the scalars of one vector over the points in slot order, its shape
/// and layout, as for [`cuda_planned_msm_g2`]), the device also runs it while it holds the
/// points, for the caller's subgroup check. Returns the group sums and, with an MSM, its
/// result, which means nothing unless every group has a sum.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
#[allow(clippy::type_complexity)]
pub fn cuda_fold_g2(
    ctx: &GpuContext,
    slots: &[u64],
    groups: usize,
    group_len: usize,
    msm: Option<(&[[u64; 4]], (usize, u32, u32), MsmLayout<'_>)>,
) -> Option<(
    Vec<Option<ark_bn254::G2Projective>>,
    Option<PlannedBuckets<ark_bn254::G2Projective>>,
)> {
    let asked = msm.is_some();
    let msm = msm.map(|(scalars, shape, layout)| cuda_backend::MsmRequest {
        scalars: scalars.as_flattened(),
        shape,
        layout,
    });
    let mut out = ctx.cuda.fold_groups(slots, groups, group_len, true, msm)?;
    let planned = match out.msm.take() {
        Some(m) => Some(planned_buckets(m, 24, jacobian_g2)),
        None if asked => return None,
        None => None,
    };
    Some((fold_sums(&out, 24, jacobian_g2), planned))
}

/// Validates the bucket layout before it reaches the device (out-of-range reads there are UB).
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn bucket_layout_ok(n_pts: usize, idx: &[u32], starts: &[u32]) -> bool {
    use rayon::prelude::*;
    n_pts <= 1 << 31
        && idx.len() <= u32::MAX as usize
        && starts.first() == Some(&0)
        && starts.last().is_some_and(|&e| e as usize == idx.len())
        && starts.par_windows(2).all(|w| w[0] <= w[1])
        && idx
            .par_iter()
            .all(|&e| ((e & 0x7fff_ffff) as usize) < n_pts)
}

/// CUDA bucket sums for a Pippenger MSM over G1: bucket `b` is the sum of the finite points
/// `pts[idx[k] & 0x7fff_ffff]` (negated when bit 31 is set) for `k` in
/// `starts[b]..starts[b + 1]`. `None` entries hit an exceptional addition and must be
/// recomputed by the caller. Indexed points must not be the identity.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_bucket_sums_g1(
    ctx: &GpuContext,
    pts: &[ark_bn254::G1Affine],
    idx: &[u32],
    starts: &[u32],
) -> Option<Vec<Option<ark_bn254::G1Projective>>> {
    use ark_bn254::Fq;
    use ark_ff::{BigInt, Zero};
    use rayon::prelude::*;
    if !bucket_layout_ok(pts.len(), idx, starts) {
        return None;
    }
    let raw: Vec<u64> = pts
        .par_iter()
        .flat_map_iter(|p| [p.x.0.0, p.y.0.0].into_iter().flatten())
        .collect();
    let (out, status) = ctx.cuda.bucket_sums(&raw, idx, starts, false)?;
    let f = |c: &[u64]| Fq::new_unchecked(BigInt([c[0], c[1], c[2], c[3]]));
    Some(
        out.par_chunks_exact(12)
            .zip(status.par_iter())
            .map(|(c, &st)| {
                if st != 0 {
                    return None;
                }
                let z = f(&c[8..12]);
                Some(if z.is_zero() {
                    ark_bn254::G1Projective::zero()
                } else {
                    ark_bn254::G1Projective {
                        x: f(&c[0..4]),
                        y: f(&c[4..8]),
                        z,
                    }
                })
            })
            .collect(),
    )
}

/// Signed-window MSMs over G1 bucketed and summed on the device: `scalars` holds `sets`
/// vectors of `pts.len()` scalars, each below `2^(c * n_win - 2)`, for `shape = (sets, c,
/// n_win)`, `n_win` windows of `c` bits. Given the entry count of every bucket
/// (`[set][window][2^(c-1)]`), `layout` cuts the entries, laid out bucket after bucket in
/// that order, into segments: the segment starts (as for [`cuda_bucket_sums_g1`]) and each
/// bucket's first segment, then the segment count. Returns each window's `sum_b b * B_b` over
/// its buckets, or, when a segment hit an exceptional addition, the segment sums and entries
/// for the caller to finish. A point that is the identity must have zero scalars.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_planned_msm_g1(
    ctx: &GpuContext,
    pts: &[ark_bn254::G1Affine],
    scalars: &[[u64; 4]],
    shape: (usize, u32, u32),
    layout: impl FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)>,
) -> Option<PlannedBuckets<ark_bn254::G1Projective>> {
    use rayon::prelude::*;
    let raw: Vec<u64> = pts
        .par_iter()
        .flat_map_iter(|p| [p.x.0.0, p.y.0.0].into_iter().flatten())
        .collect();
    let out = ctx
        .cuda
        .planned_bucket_sums(&raw, scalars.as_flattened(), shape, layout, false)?;
    Some(planned_buckets(out, 12, jacobian_g1))
}

/// [`cuda_planned_msm_g1`] over G2.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_planned_msm_g2(
    ctx: &GpuContext,
    pts: &[ark_bn254::G2Affine],
    scalars: &[[u64; 4]],
    shape: (usize, u32, u32),
    layout: impl FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)>,
) -> Option<PlannedBuckets<ark_bn254::G2Projective>> {
    use rayon::prelude::*;
    let raw: Vec<u64> = pts
        .par_iter()
        .flat_map_iter(|p| {
            [p.x.c0.0.0, p.x.c1.0.0, p.y.c0.0.0, p.y.c1.0.0]
                .into_iter()
                .flatten()
        })
        .collect();
    let out = ctx
        .cuda
        .planned_bucket_sums(&raw, scalars.as_flattened(), shape, layout, true)?;
    Some(planned_buckets(out, 24, jacobian_g2))
}

/// Cuts the counted buckets of a device MSM into segments: given each bucket's entry count,
/// the segment starts and each bucket's first segment (see [`cuda_planned_msm_g1`]).
pub type MsmLayout<'a> = Box<dyn FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)> + 'a>;

/// What [`cuda_planned_msm_g1`] and [`cuda_planned_msm_g2`] return.
pub enum PlannedBuckets<G> {
    /// Each window's sum over its buckets, windows in order, set after set.
    Windows(Vec<G>),
    /// Each segment's sum (`None` for one the caller must sum itself) and the entries.
    Segments(Vec<Option<G>>, Vec<u32>),
}

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn planned_buckets<G: Send>(
    out: cuda_backend::PlannedSums,
    words: usize,
    point: impl Fn(&[u64]) -> G + Sync,
) -> PlannedBuckets<G> {
    use rayon::prelude::*;
    match out {
        cuda_backend::PlannedSums::Windows(w) => {
            PlannedBuckets::Windows(w.chunks_exact(words).map(&point).collect())
        }
        cuda_backend::PlannedSums::Segments { sums, status, idx } => {
            let sums = sums
                .par_chunks_exact(words)
                .zip(status.par_iter())
                .map(|(c, &st)| (st == 0).then(|| point(c)))
                .collect();
            PlannedBuckets::Segments(sums, idx)
        }
    }
}

/// CUDA bucket sums over G2; see [`cuda_bucket_sums_g1`].
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_bucket_sums_g2(
    ctx: &GpuContext,
    pts: &[ark_bn254::G2Affine],
    idx: &[u32],
    starts: &[u32],
) -> Option<Vec<Option<ark_bn254::G2Projective>>> {
    use ark_bn254::{Fq, Fq2};
    use ark_ff::{BigInt, Zero};
    use rayon::prelude::*;
    if !bucket_layout_ok(pts.len(), idx, starts) {
        return None;
    }
    let raw: Vec<u64> = pts
        .par_iter()
        .flat_map_iter(|p| {
            [p.x.c0.0.0, p.x.c1.0.0, p.y.c0.0.0, p.y.c1.0.0]
                .into_iter()
                .flatten()
        })
        .collect();
    let (out, status) = ctx.cuda.bucket_sums(&raw, idx, starts, true)?;
    let f = |c: &[u64]| Fq::new_unchecked(BigInt([c[0], c[1], c[2], c[3]]));
    let f2 = |c: &[u64]| Fq2::new(f(&c[0..4]), f(&c[4..8]));
    Some(
        out.par_chunks_exact(24)
            .zip(status.par_iter())
            .map(|(c, &st)| {
                if st != 0 {
                    return None;
                }
                let z = f2(&c[16..24]);
                Some(if z.is_zero() {
                    ark_bn254::G2Projective::zero()
                } else {
                    ark_bn254::G2Projective {
                        x: f2(&c[0..8]),
                        y: f2(&c[8..16]),
                        z,
                    }
                })
            })
            .collect(),
    )
}

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub use cuda_backend::{TracePass, TraceSession};

/// Slots (log2) of the largest table [`cuda_trace_session`] can allocate now.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_trace_table_log2(ctx: &GpuContext) -> u32 {
    ctx.cuda.trace_table_log2()
}

/// Device buffers for `n` trace chains that advance `steps` values per launch, over an empty
/// hash table of `2^table_log2` slots. `steps` must be a multiple of 12, the order of the
/// recurrence. `None` also when the device lacks the memory.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_trace_session(
    ctx: &GpuContext,
    n: usize,
    steps: usize,
    table_log2: u32,
) -> Option<TraceSession> {
    ctx.cuda.trace_session(n, steps, table_log2)
}

/// Loads each chain's window (its next twelve values, oldest first) with the six coefficients
/// of their recurrence, and queues the first launch of a pass over the session's table.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_trace_start(
    ctx: &GpuContext,
    sess: &mut TraceSession,
    windows: &[ark_bn254::Fq],
    coeffs: &[ark_bn254::Fq; 6],
    pass: TracePass,
) -> Option<()> {
    let limbs = |xs: &[ark_bn254::Fq]| xs.iter().flat_map(|x| x.0.0).collect::<Vec<u64>>();
    ctx.cuda
        .trace_start(sess, &limbs(windows), &limbs(coeffs), pass)
}

/// Queues a launch that carries every chain on from where the last one left it. In a lookup
/// pass this discards the last launch's matches.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_trace_continue(ctx: &GpuContext, sess: &mut TraceSession) -> Option<()> {
    ctx.cuda.trace_continue(sess)
}

/// Waits for the queued launches of an insert pass; `None` when the table could not take
/// every value.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_trace_wait(ctx: &GpuContext, sess: &TraceSession) -> Option<()> {
    ctx.cuda.trace_wait(sess)
}

/// Waits for the queued lookup launch and replaces `out` with `(place, index)` pairs, in no
/// particular order: the value at `place = i * steps + q` (value `q` of chain `i` in this
/// launch) may equal the one an insert pass stored under `index`.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_trace_hits(ctx: &GpuContext, sess: &TraceSession, out: &mut Vec<u64>) -> Option<()> {
    ctx.cuda.trace_hits(sess, out)
}

/// Device tables for [`cuda_interp`].
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub struct InterpPlan(cuda_backend::InterpDev);

#[cfg(all(feature = "cuda", not(target_os = "macos")))]
fn fr_words(a: &[ark_bn254::Fr]) -> &[u64] {
    const _: () = assert!(size_of::<ark_bn254::Fr>() == 32 && align_of::<ark_bn254::Fr>() == 8);
    // SAFETY: `Fr` is a transparent wrapper chain over `[u64; 4]` (plus a zero-sized marker).
    unsafe { std::slice::from_raw_parts(a.as_ptr().cast::<u64>(), a.len() * 4) }
}

/// Uploads the tables of a batched subproduct-tree interpolation with `k` slots per slice
/// (a power of two, at least 32) and 16-slot leaves; leaf `l` covers the points
/// `lstart[l]..lstart[l + 1]`. `mat[(l*16 + i)*16 + c]` is coefficient `c` of the leaf's
/// weighted basis polynomial for its `i`-th point. For merge level `m` (NTT size
/// `n = 32 << m`), `hl`/`hr[m*k + p*n + i]` hold the size-`n` NTT of the left/right child
/// root polynomial of node `p`, bit-reversed within the block and scaled by `1/n`.
/// `tw[j] = w^j`, `twi[j] = w^-j` for `j < k/2`, with `w` the order-`k` root used for the NTTs.
/// `tables` is `[mat, hl, hr, tw, twi]`.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_interp_plan(
    ctx: &GpuContext,
    k: usize,
    lstart: &[u32],
    tables: [&[ark_bn254::Fr]; 5],
) -> Option<InterpPlan> {
    ctx.cuda
        .interp_plan(k, lstart, tables.map(fr_words))
        .map(InterpPlan)
}

/// Interpolates `u` slices at once: on entry `vals[t*u + s]` is the weight of point `t` in
/// slice `s`, on success it is coefficient `t` of that slice's polynomial. Returns `None`,
/// leaving `vals` untouched, if the device cannot run it.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_interp(
    ctx: &GpuContext,
    plan: &InterpPlan,
    vals: &mut [ark_bn254::Fr],
    u: usize,
) -> Option<()> {
    // SAFETY: as in `fr_words`.
    let raw =
        unsafe { std::slice::from_raw_parts_mut(vals.as_mut_ptr().cast::<u64>(), vals.len() * 4) };
    ctx.cuda.interp(&plan.0, raw, u)
}

/// Computes both weighted Lagrange interpolants `sum_i w[i] * prod_{j != i} (X - xs[j])` for
/// `wa` and `wb` in one batched device pass. Returns `None` if the device cannot run it.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_interp_pair(
    ctx: &GpuContext,
    xs: &[ark_bn254::Fr],
    wa: &[ark_bn254::Fr],
    wb: &[ark_bn254::Fr],
) -> Option<(Vec<ark_bn254::Fr>, Vec<ark_bn254::Fr>)> {
    use ark_bn254::Fr;
    use ark_ff::{BigInt, FftField, Field};
    use rayon::prelude::*;
    let n_pts = xs.len();
    if n_pts == 0 || wa.len() != n_pts || wb.len() != n_pts {
        return None;
    }
    let leaves = n_pts.div_ceil(15).next_power_of_two().max(2);
    let k = leaves.checked_mul(16)?;
    let levels = leaves.trailing_zeros() as usize;
    let omega = Fr::get_root_of_unity(k as u64)?;
    let omega_inv = omega.inverse()?;
    let powers = |w: Fr| -> Vec<u64> {
        const CHUNK: usize = 1 << 12;
        let mut tw = vec![0u64; 2 * k];
        tw.par_chunks_mut(4 * CHUNK)
            .enumerate()
            .for_each(|(c, out)| {
                let mut cur = w.pow([(c * CHUNK) as u64]);
                for o in out.as_chunks_mut::<4>().0 {
                    o.copy_from_slice(&cur.0.0);
                    cur *= w;
                }
            });
        tw
    };
    let (tw, twi) = rayon::join(|| powers(omega), || powers(omega_inv));
    let mut consts = Vec::with_capacity(levels + 1);
    consts.push(Fr::ONE);
    for lvl in 0..levels {
        let n = 32usize << lvl;
        consts.push(Fr::from(n as u64).inverse()?);
    }
    let (ra, rb) = ctx.cuda.interp_pair(
        fr_words(xs),
        fr_words(wa),
        fr_words(wb),
        k,
        &tw,
        &twi,
        fr_words(&consts),
    )?;
    let to_fr = |raw: Vec<u64>| -> Vec<Fr> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| Fr::new_unchecked(BigInt(*c)))
            .collect()
    };
    Some((to_fr(ra), to_fr(rb)))
}

/// CUDA in-place NTT over the BN254 scalar field: `a[i] <- sum_j a[j] * omega^(i*j)` in natural
/// order. `a.len()` must be a power of two and `omega` a root of unity of that order. Returns
/// `None`, leaving `a` untouched, if the device cannot run it.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub fn cuda_fr_ntt(ctx: &GpuContext, a: &mut [ark_bn254::Fr], omega: ark_bn254::Fr) -> Option<()> {
    use ark_bn254::Fr;
    use ark_ff::Field;
    use rayon::prelude::*;
    let n = a.len();
    // SAFETY: `Fr` is a transparent wrapper chain over `[u64; 4]` (plus a zero-sized marker).
    const _: () = assert!(size_of::<Fr>() == 32 && align_of::<Fr>() == 8);
    let raw = unsafe { std::slice::from_raw_parts_mut(a.as_mut_ptr().cast::<u64>(), n * 4) };
    ctx.cuda.fr_ntt(raw, omega.0.0, || {
        const CHUNK: usize = 1 << 12;
        let mut tw = vec![0u64; 2 * n];
        tw.par_chunks_mut(4 * CHUNK)
            .enumerate()
            .for_each(|(c, out)| {
                let mut w = omega.pow([(c * CHUNK) as u64]);
                for o in out.as_chunks_mut::<4>().0 {
                    o.copy_from_slice(&w.0.0);
                    w *= omega;
                }
            });
        tw
    })
}

/// `ho = (ax * bx - z0 * r) / z` over the BN254 scalar field on the device, where
/// `ax = z0 * p1a + g * p0a`, `bx = z0 * p1b + g * p0b`,
/// `polys = [p1a, p1b, p0a, p0b, z0, r, z]` and `g` is given by `pd[k] = g(omega^k)`, which
/// repeats with period `pd.len()` (`deg(ax), deg(bx) < n`). The quotient is
/// evaluated on the coset `offset1 * <omega>` of the size-`n` domain, interpolated back, and
/// re-checked on `offset2 * <omega>` (the two cosets together determine a polynomial of
/// degree below `2n`).
///
/// Returns the `n` coefficients of `ho`, whether `z` has a root on the first coset, and
/// whether `ax * bx - z0 * r != ho * z` somewhere on the second. `None` when the device
/// declines.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
#[allow(clippy::type_complexity)]
pub fn cuda_fr_quotient(
    ctx: &GpuContext,
    n: usize,
    polys: [&[ark_bn254::Fr]; 7],
    pd: &[ark_bn254::Fr],
    omega: ark_bn254::Fr,
    (offset1, offset2): (ark_bn254::Fr, ark_bn254::Fr),
) -> Option<(Vec<ark_bn254::Fr>, bool, bool)> {
    use ark_bn254::Fr;
    use ark_ff::{BigInt, Field, One};
    use rayon::prelude::*;
    const LO: usize = cuda_backend::FR_SCALE_LO;
    if n < 2 * LO || !n.is_power_of_two() || polys.iter().any(|p| p.len() > n) {
        return None;
    }
    let (omega_inv, off1_inv) = (omega.inverse()?, offset1.inverse()?);
    let n_inv = Fr::from(n as u64).inverse()?;
    // `c * g^i` for `i < len`, as limbs.
    let powers = |c: Fr, g: Fr, len: usize| -> Vec<u64> {
        const CHUNK: usize = 1 << 12;
        let mut out = vec![0u64; 4 * len];
        out.par_chunks_mut(4 * CHUNK)
            .enumerate()
            .for_each(|(k, o)| {
                let mut w = c * g.pow([(k * CHUNK) as u64]);
                for o in o.as_chunks_mut::<4>().0 {
                    o.copy_from_slice(&w.0.0);
                    w *= g;
                }
            });
        out
    };
    let scale = |c: Fr, g: Fr| {
        (
            powers(c, g.pow([LO as u64]), n / LO),
            powers(Fr::one(), g, LO),
        )
    };
    let (tw, twi) = rayon::join(
        || powers(Fr::one(), omega, n / 2),
        || powers(Fr::one(), omega_inv, n / 2),
    );
    let (to1, from1, to2, plain_inv) = (
        scale(Fr::one(), offset1),
        scale(n_inv, off1_inv),
        scale(Fr::one(), offset2),
        scale(n_inv, Fr::one()),
    );
    // SAFETY: `Fr` is a transparent wrapper chain over `[u64; 4]` (plus a zero-sized marker).
    const _: () = assert!(size_of::<Fr>() == 32 && align_of::<Fr>() == 8);
    let raw =
        |p: &[Fr]| unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<u64>(), p.len() * 4) };
    let (ho, z_zero, nonzero) = ctx.cuda.fr_quotient(
        n,
        polys.map(raw),
        raw(pd),
        [&tw, &twi],
        [
            (&to1.0, &to1.1),
            (&from1.0, &from1.1),
            (&to2.0, &to2.1),
            (&plain_inv.0, &plain_inv.1),
        ],
        &Fr::one().0.0,
    )?;
    let ho = ho
        .par_chunks_exact(4)
        .map(|c| Fr::new_unchecked(BigInt([c[0], c[1], c[2], c[3]])))
        .collect();
    Some((ho, z_zero, nonzero))
}
