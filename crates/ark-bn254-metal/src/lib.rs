//! Optional Metal GPU compute backend for BN254 field arithmetic, fixed-base
//! 10-bit signed Booth point encoding, and parallel `Fq12` Pollard's Kangaroo.
//!
//! Automatically falls back to the CPU `Bn254Groups` backend when Metal is unavailable
//! (e.g., non-macOS hosts, sandboxed environments without IOKit GPU access, or when
//! `PRAXIS_DISABLE_GPU` is set).

pub mod aarch64_fq;
pub mod booth;
pub mod enc;
pub mod fq_mont;
pub mod kangaroo;
pub mod koshelev;
#[cfg(target_os = "macos")]
mod metal_backend;
pub mod msm;
pub mod xtr_bsgs;

#[cfg(target_os = "macos")]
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

#[cfg(not(target_os = "macos"))]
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
        #[cfg(not(target_os = "macos"))]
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
        #[cfg(not(target_os = "macos"))]
        {
            ""
        }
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
