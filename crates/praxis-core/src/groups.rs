use std::hash::Hash;
use std::marker::PhantomData;
use std::sync::OnceLock;

use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_bw6_761::{
    BW6_761, Fq as Bw6Fq, Fq6 as Bw6Fq6, Fr as Bw6Fr, G1Affine as Bw6G1Affine,
    G1Projective as Bw6G1Projective, G2Affine as Bw6G2Affine, G2Projective as Bw6G2Projective,
};
use ark_ec::short_weierstrass::{Affine, Projective, SWCurveConfig};
use ark_ec::{
    AffineRepr, CurveGroup, PrimeGroup,
    pairing::{MillerLoopOutput, Pairing, PairingOutput},
};
use ark_ff::{AdditiveGroup, FftField, Field, One, PrimeField, Zero};
use ark_serialize::{CanonicalSerialize, SerializationError};
use rayon::prelude::*;

use crate::memory::MemoryPreset;

/// Abstract Type-3 bilinear group over a prime scalar field `Self::Scalar`,
/// mirroring `Praxis.BilinearGroups` (`Praxis/Setting.lean`).
pub trait BilinearGroups: Sized {
    type Scalar: PrimeField + FftField + From<u64> + Send + Sync;
    type G1: Clone + PartialEq + Eq + Send + Sync;
    type G2: Clone + PartialEq + Eq + Send + Sync;
    type GT: Clone + PartialEq + Eq + Hash + std::fmt::Debug + Send + Sync;

    fn enc1(s: Self::Scalar) -> Self::G1;
    fn enc2(s: Self::Scalar) -> Self::G2;
    fn enc_t(s: Self::Scalar) -> Self::GT;

    fn g1_zero() -> Self::G1;
    fn g2_zero() -> Self::G2;
    fn gt_zero() -> Self::GT;

    fn g1_add(a: &Self::G1, b: &Self::G1) -> Self::G1;
    fn g2_add(a: &Self::G2, b: &Self::G2) -> Self::G2;
    fn gt_add(a: &Self::GT, b: &Self::GT) -> Self::GT;

    /// In-place `GT` group addition (`*a += *b`), avoiding 384B/576B value copies in tight loops.
    #[inline(always)]
    fn gt_add_assign(a: &mut Self::GT, b: &Self::GT) {
        *a = Self::gt_add(a, b);
    }

    fn gt_sub(a: &Self::GT, b: &Self::GT) -> Self::GT;
    fn gt_neg(a: &Self::GT) -> Self::GT;
    fn gt_is_zero(a: &Self::GT) -> bool;

    /// Returns `true` if `a` has an invalid non-group representation (e.g., `Fq12::zero()` in BN254).
    fn gt_is_invalid(_a: &Self::GT) -> bool {
        false
    }

    fn g1_scalar_mul(a: &Self::G1, s: Self::Scalar) -> Self::G1;
    fn g2_scalar_mul(a: &Self::G2, s: Self::Scalar) -> Self::G2;
    fn gt_scalar_mul(a: &Self::GT, s: Self::Scalar) -> Self::GT;

    fn pair(a: &Self::G1, b: &Self::G2) -> Self::GT;

    /// Batched multi-pairing `∑_i pair(a[i], b[i])`.
    fn multi_pairing(a: &[Self::G1], b: &[Self::G2]) -> Self::GT {
        debug_assert_eq!(a.len(), b.len());
        let mut acc = Self::gt_zero();
        for (ai, bi) in a.iter().zip(b.iter()) {
            acc = Self::gt_add(&acc, &Self::pair(ai, bi));
        }
        acc
    }

    /// Canonical byte serialization of a `GT` element for KDF key derivation.
    fn serialize_gt(a: &Self::GT) -> Vec<u8>;

    /// Zero-allocation canonical `u64` tag for Kangaroo jump selection and DP checks.
    fn gt_u64_tag(elem: &Self::GT) -> u64;

    /// Optional hardware-accelerated parallel Kangaroo hook.
    #[doc(hidden)]
    fn try_gpu_kangaroo_parallel(
        target: &Self::GT,
        base: &Self::GT,
        max_abs: u128,
        step_factor: f64,
    ) -> Option<Option<i128>> {
        let _ = (target, base, max_abs, step_factor);
        None
    }

    /// Optional hardware-accelerated multi-stage windowed discrete-log hook that
    /// builds the baby-step table once and reuses it across progressive bounds.
    #[doc(hidden)]
    fn try_gpu_windowed_dlog(
        target: &Self::GT,
        base: &Self::GT,
        bounds: &[u128],
    ) -> Option<Option<i128>> {
        let _ = (target, base, bounds);
        None
    }

    /// Optional exact windowed discrete-log search specialised to the group structure, using
    /// a lookup table of at most `table_bytes` bytes.
    /// `None` means "not available"; `Some(None)` means "no solution in `[-max_abs, max_abs]`".
    #[doc(hidden)]
    fn try_structured_dlog(
        target: &Self::GT,
        base: &Self::GT,
        max_abs: u128,
        expected_abs: f64,
        table_bytes: u64,
    ) -> Option<Option<i128>> {
        let _ = (target, base, max_abs, expected_abs, table_bytes);
        None
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Generic exponent-space bilinear group (`G1 = G2 = GT = F`, `pair(a, b) = a * b`),
/// mirroring `Praxis.expGroups` (`Praxis/Setting.lean`).
///
/// Useful for instant algebraic verification and KAT cross-checking over any prime field `F`.
#[derive(Clone, Copy, Debug)]
pub struct ExpGroupsFor<F: PrimeField>(PhantomData<F>);

/// BN254 `Fr` exponent-space bilinear group (type alias preserving zero-annotation callers).
pub type ExpGroups = ExpGroupsFor<Fr>;

/// BW6-761 `Fr` exponent-space bilinear group.
pub type ExpGroupsBw6761 = ExpGroupsFor<Bw6Fr>;

impl<F: PrimeField + FftField> BilinearGroups for ExpGroupsFor<F> {
    type Scalar = F;
    type G1 = F;
    type G2 = F;
    type GT = F;

    fn enc1(s: F) -> F {
        s
    }
    fn enc2(s: F) -> F {
        s
    }
    fn enc_t(s: F) -> F {
        s
    }

    fn g1_zero() -> F {
        F::zero()
    }
    fn g2_zero() -> F {
        F::zero()
    }
    fn gt_zero() -> F {
        F::zero()
    }

    fn g1_add(a: &F, b: &F) -> F {
        *a + *b
    }
    fn g2_add(a: &F, b: &F) -> F {
        *a + *b
    }
    fn gt_add(a: &F, b: &F) -> F {
        *a + *b
    }
    #[inline(always)]
    fn gt_add_assign(a: &mut F, b: &F) {
        *a += *b;
    }

    fn gt_sub(a: &F, b: &F) -> F {
        *a - *b
    }
    fn gt_neg(a: &F) -> F {
        -*a
    }
    fn gt_is_zero(a: &F) -> bool {
        a.is_zero()
    }

    fn g1_scalar_mul(a: &F, s: F) -> F {
        *a * s
    }
    fn g2_scalar_mul(a: &F, s: F) -> F {
        *a * s
    }
    fn gt_scalar_mul(a: &F, s: F) -> F {
        *a * s
    }

    fn pair(a: &F, b: &F) -> F {
        *a * *b
    }

    fn serialize_gt(a: &F) -> Vec<u8> {
        let mut out = Vec::new();
        a.serialize_compressed(&mut out)
            .expect("Scalar serialization cannot fail");
        out
    }

    #[inline(always)]
    fn gt_u64_tag(elem: &F) -> u64 {
        splitmix64(elem.into_bigint().as_ref()[0])
    }
}

const BOOTH_W: usize = 10;
const BOOTH_NUM_WINDOWS: usize = 255_usize.div_ceil(BOOTH_W); // 26
const BOOTH_HALF: usize = 1 << (BOOTH_W - 1); // 512
const BOOTH_RADIX: usize = 1 << BOOTH_W; // 1024
const BOOTH_MASK: u64 = (BOOTH_RADIX as u64) - 1; // 1023
const BOOTH_TOP_BITS: usize = 254 - (BOOTH_NUM_WINDOWS - 1) * BOOTH_W; // 4
const BOOTH_TOP_MAX: usize = 1 << BOOTH_TOP_BITS; // 16
pub(crate) const PAR_THRESHOLD: usize = 512;
#[cfg(feature = "gpu")]
const GPU_ENC_THRESHOLD: usize = 512;

pub(crate) fn batch_inversion_serial<F: Field>(v: &mut [F]) {
    if v.is_empty() {
        return;
    }
    let mut prod = F::one();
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

/// Whether tests must find a working device: on a GPU runner, `PRAXIS_REQUIRE_CUDA` turns
/// "no device, skipping" into a failure so the device paths cannot go untested unnoticed.
#[cfg(test)]
pub(crate) fn test_device_required() -> bool {
    cfg!(all(
        any(feature = "cuda", feature = "hip"),
        not(target_os = "macos")
    )) && std::env::var_os("PRAXIS_REQUIRE_CUDA").is_some()
}

/// One batch on its way through a [`CudaEncPipe`]. The buffers travel with it and are
/// reused from batch to batch.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
#[derive(Default)]
pub(crate) struct CombBatch {
    pub(crate) exps: Vec<Fr>,
    /// Four limbs per exponent, as the device takes them.
    scalars: Vec<u64>,
    /// Compressed slots or v5 records, empty on device failure for a CPU retry.
    pub(crate) raw: Vec<u64>,
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
impl CombBatch {
    /// The device has already resolved fallback records and checked the final
    /// flags. In v5, flags inside a record are data, not per-point status bits.
    pub(crate) fn koshelev_into(
        &self,
        out: &mut Vec<u8>,
        retry: impl FnOnce(&[Fr], &mut Vec<u8>) -> Result<(), SerializationError>,
    ) -> Result<(), SerializationError> {
        if self.raw.is_empty() {
            return retry(&self.exps, out);
        }
        out.resize(self.raw.len() * 8, 0);
        for (bytes, w) in out.as_chunks_mut::<8>().0.iter_mut().zip(&self.raw) {
            *bytes = w.to_le_bytes();
        }
        Ok(())
    }
}

/// Background CUDA fixed-base worker: batches are submitted and collected in FIFO order, so
/// the caller can write one batch while the device computes the next. The worker thread only
/// moves words to the device and back; the scalars' limbs are the caller's part.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
pub(crate) struct CudaEncPipe {
    tx: std::sync::mpsc::SyncSender<CombBatch>,
    rx: std::sync::mpsc::Receiver<CombBatch>,
    inflight: usize,
    spare: Vec<CombBatch>,
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
impl CudaEncPipe {
    /// A worker for the G1 comb, or the G2 comb if `g2`.
    pub(crate) fn new(g2: bool, koshelev: bool) -> Option<Self> {
        let ctx = crate::gpu::GpuContext::global()?;
        let (tx, job_rx) = std::sync::mpsc::sync_channel::<CombBatch>(1);
        let (res_tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("praxis-cuda-enc".into())
            .spawn(move || {
                for mut batch in job_rx {
                    let _s = crate::prof::span(if g2 {
                        "enc.cuda_comb_g2"
                    } else {
                        "enc.cuda_comb_g1"
                    });
                    // Whatever happens on the device, the batch goes back to the caller.
                    let CombBatch { scalars, raw, .. } = &mut batch;
                    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if koshelev {
                            crate::gpu::cuda_fixed_base_koshelev(ctx, scalars, g2, raw)
                        } else {
                            crate::gpu::cuda_fixed_base(ctx, scalars, g2, raw)
                        }
                    }));
                    if !matches!(done, Ok(Some(()))) {
                        batch.raw.clear();
                    }
                    if res_tx.send(batch).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            tx,
            rx,
            inflight: 0,
            spare: Vec::new(),
        })
    }

    pub(crate) fn inflight(&self) -> usize {
        self.inflight
    }

    /// Queue the batch in `exps`, leaving an empty vector there; `false`, with `exps`
    /// untouched, if the worker is gone.
    pub(crate) fn submit(&mut self, exps: &mut Vec<Fr>) -> bool {
        let mut batch = self.spare.pop().unwrap_or_default();
        batch.exps.clear();
        std::mem::swap(&mut batch.exps, exps);
        cuda_comb_scalars(&batch.exps, &mut batch.scalars);
        match crate::coop::send(&self.tx, batch) {
            Ok(()) => {
                self.inflight += 1;
                true
            }
            Err(mut batch) => {
                std::mem::swap(&mut batch.exps, exps);
                false
            }
        }
    }

    /// Oldest queued batch with its device result.
    pub(crate) fn collect(&mut self) -> Option<CombBatch> {
        if self.inflight == 0 {
            return None;
        }
        self.inflight -= 1;
        crate::coop::recv(&self.rx)
    }

    /// Hands a collected batch back so that the next one reuses its buffers.
    pub(crate) fn recycle(&mut self, batch: CombBatch) {
        self.spare.push(batch);
    }
}

/// The limbs of `exps` as the device comb takes them.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn cuda_comb_scalars(exps: &[Fr], scalars: &mut Vec<u64>) {
    scalars.resize(exps.len() * 4, 0);
    scalars
        .par_chunks_exact_mut(4)
        .zip(exps.par_iter())
        .for_each(|(limbs, e)| limbs.copy_from_slice(&e.into_bigint().0));
}

/// The device comb for `exps`: compressed encodings as words (see [`enc_from_raw`]). `None`
/// without a device.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
pub(crate) fn cuda_comb(exps: &[Fr], g2: bool) -> Option<Vec<u64>> {
    let ctx = crate::gpu::GpuContext::global()?;
    let _s = crate::prof::span(if g2 {
        "enc.cuda_comb_g2"
    } else {
        "enc.cuda_comb_g1"
    });
    let (mut scalars, mut raw) = (Vec::new(), Vec::new());
    cuda_comb_scalars(exps, &mut scalars);
    crate::gpu::cuda_fixed_base(ctx, &scalars, g2, &mut raw)?;
    Some(raw)
}

/// Writes the device comb's compressed encodings (`raw`, `words` little-endian words per
/// point) to `out`. A point the device left to the host, an exceptional addition, is computed
/// with `redo`.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn enc_from_raw<P: SWCurveConfig>(
    exps: &[Fr],
    raw: &[u64],
    words: usize,
    redo: impl Fn(Fr) -> Projective<P> + Sync,
    out: &mut Vec<u8>,
) -> Result<(), SerializationError> {
    /// The encoding's flag bits, on top of its last word: infinity, and both for "not computed".
    const INFINITY: u64 = 1 << 62;
    const FLAGS: u64 = 3 << 62;
    if raw.len() != exps.len() * words {
        return Err(SerializationError::InvalidData);
    }
    out.resize(exps.len() * words * 8, 0);
    out.par_chunks_exact_mut(words * 8)
        .zip(raw.par_chunks_exact(words))
        .zip(exps.par_iter())
        .try_for_each(|((mut slot, c), e)| {
            let flags = c[words - 1] & FLAGS;
            // Infinity is only right for the zero scalar.
            if flags == FLAGS || (flags == INFINITY && !e.is_zero()) {
                return redo(*e).into_affine().serialize_compressed(&mut slot);
            }
            for (bytes, w) in slot.as_chunks_mut::<8>().0.iter_mut().zip(c) {
                bytes.copy_from_slice(&w.to_le_bytes());
            }
            Ok(())
        })
}

/// Exponents per batch-affine block (one shared inversion per window).
const COMB_BLOCK: usize = 512;
/// Points per shared inversion while building a comb window; bounds the build's scratch memory.
const COMB_BUILD_BLOCK: usize = 1024;

/// Signed-window fixed-base comb table with a runtime window width, used by the batch-affine
/// encoder. Every window stores `2^(w-1)` affine multiples `1..=2^(w-1)` of `2^(w*i) * G`.
struct CombTable<P: SWCurveConfig> {
    w: usize,
    n_win: usize,
    table: Vec<Affine<P>>,
}

impl<P: SWCurveConfig> CombTable<P> {
    fn build(w: usize) -> Self {
        let _s = crate::prof::span("enc.comb_table_build");
        assert!((4..=16).contains(&w));
        let n_win = 255_usize.div_ceil(w);
        let half = 1usize << (w - 1);
        let mut bases = Vec::with_capacity(n_win);
        let mut cur = Projective::<P>::generator();
        for _ in 0..n_win {
            bases.push(cur);
            for _ in 0..w {
                cur.double_in_place();
            }
        }
        let mut table = vec![Affine::<P>::identity(); n_win * half];
        // Built on plain threads rather than the rayon pool: this runs inside a `OnceLock`
        // initializer, and a pool worker blocked on that lock could be the very worker a
        // rayon-based build is waiting for. The pool only sets how many windows run at once.
        let threads = rayon::current_num_threads().max(1);
        for (dst_group, base_group) in table.chunks_mut(threads * half).zip(bases.chunks(threads)) {
            std::thread::scope(|s| {
                for (dst, win_base) in dst_group.chunks_mut(half).zip(base_group) {
                    s.spawn(move || Self::fill_window(dst, *win_base));
                }
            });
        }
        Self { w, n_win, table }
    }

    /// Writes the affine multiples `1..=dst.len()` of `base`, without touching the rayon pool.
    fn fill_window(dst: &mut [Affine<P>], base: Projective<P>) {
        let mut proj = Vec::with_capacity(COMB_BUILD_BLOCK);
        let mut z_inv = Vec::with_capacity(COMB_BUILD_BLOCK);
        let mut acc = base;
        for block in dst.chunks_mut(COMB_BUILD_BLOCK) {
            proj.clear();
            for _ in 0..block.len() {
                proj.push(acc);
                acc += base;
            }
            // `base` has prime order, so none of these multiples is the identity and every
            // `z` is invertible.
            z_inv.clear();
            z_inv.extend(proj.iter().map(|g| g.z));
            batch_inversion_serial(&mut z_inv);
            for ((aff, g), z_inv) in block.iter_mut().zip(&proj).zip(&z_inv) {
                let z2 = z_inv.square();
                *aff = Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv);
            }
        }
    }

    /// Signed digits of `s` (`|digit| <= 2^(w-1)`), least-significant window first.
    #[inline]
    fn digits(&self, s: Fr, out: &mut [i32]) {
        let limbs = s.into_bigint().0;
        let w = self.w;
        let half = 1u32 << (w - 1);
        let mask = (1u64 << w) - 1;
        let mut carry = 0u32;
        for (i, slot) in out.iter_mut().enumerate() {
            let bit = i * w;
            let limb_idx = bit / 64;
            let bit_in_limb = bit % 64;
            let lo = if limb_idx < 4 {
                limbs[limb_idx] >> bit_in_limb
            } else {
                0
            };
            let hi = if bit_in_limb + w > 64 && limb_idx < 3 {
                limbs[limb_idx + 1] << (64 - bit_in_limb)
            } else {
                0
            };
            let val = ((lo | hi) & mask) as u32 + carry;
            if val > half {
                carry = 1;
                *slot = -(((1u32 << w) - val) as i32);
            } else {
                carry = 0;
                *slot = val as i32;
            }
        }
        debug_assert_eq!(carry, 0);
    }

    /// Fixed-base comb for one block of scalars using affine additions with one batched
    /// inversion per window (~6M per add instead of ~11M Jacobian mixed add, and no final
    /// normalization). Returns affine results (`infinity` for zero scalars).
    fn mul_block(&self, exps: &[Fr]) -> Vec<Affine<P>> {
        let n = exps.len();
        let nw = self.n_win;
        let half = 1usize << (self.w - 1);
        let mut digits = vec![0i32; n * nw];
        for (d, &e) in digits.chunks_exact_mut(nw).zip(exps) {
            self.digits(e, d);
        }
        let mut acc = vec![Affine::<P>::identity(); n];
        let mut q = vec![Affine::<P>::identity(); n];
        let mut den = vec![P::BaseField::one(); n];
        let mut act = vec![false; n];
        for w in 0..nw {
            #[cfg(target_arch = "x86_64")]
            if w + 1 < nw {
                for k in 0..n {
                    let d = digits[k * nw + w + 1];
                    if d != 0 {
                        let idx = (w + 1) * half + (d.unsigned_abs() as usize - 1);
                        // SAFETY: prefetch is a hint; idx is in bounds.
                        unsafe {
                            std::arch::x86_64::_mm_prefetch(
                                self.table.as_ptr().add(idx) as *const i8,
                                std::arch::x86_64::_MM_HINT_T0,
                            );
                        }
                    }
                }
            }
            for k in 0..n {
                let d = digits[k * nw + w];
                den[k] = P::BaseField::one();
                act[k] = false;
                if d == 0 {
                    continue;
                }
                let mut pt = self.table[w * half + (d.unsigned_abs() as usize - 1)];
                if d < 0 {
                    pt.y = -pt.y;
                }
                if acc[k].infinity {
                    acc[k] = pt;
                } else {
                    let dx = pt.x - acc[k].x;
                    if dx.is_zero() {
                        acc[k] = (Projective::<P>::from(acc[k]) + pt).into_affine();
                    } else {
                        den[k] = dx;
                        q[k] = pt;
                        act[k] = true;
                    }
                }
            }
            batch_inversion_serial(&mut den);
            for k in 0..n {
                if act[k] {
                    let a = &mut acc[k];
                    let lambda = (q[k].y - a.y) * den[k];
                    let x3 = lambda.square() - a.x - q[k].x;
                    a.y = lambda * (a.x - x3) - a.y;
                    a.x = x3;
                }
            }
        }
        acc
    }

    fn encode_compressed(
        &self,
        exps: &[Fr],
        stride: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        let block = COMB_BLOCK;
        out.resize(exps.len() * stride, 0);
        exps.par_chunks(block)
            .zip(out.par_chunks_mut(block * stride))
            .try_for_each(|(e, o)| {
                let affs = self.mul_block(e);
                for (aff, mut slot) in affs.iter().zip(o.chunks_exact_mut(stride)) {
                    aff.serialize_compressed(&mut slot)?;
                }
                Ok(())
            })
    }
}

/// The `G1` comb table for a memory preset, built on first use and kept for the process.
fn g1_comb(memory: MemoryPreset) -> &'static CombTable<ark_bn254::g1::Config> {
    static T: [OnceLock<CombTable<ark_bn254::g1::Config>>; 3] = [const { OnceLock::new() }; 3];
    T[memory as usize].get_or_init(|| CombTable::build(memory.encrypt_window_bits()))
}

/// The `G2` comb table for a memory preset, built on first use and kept for the process.
fn g2_comb(memory: MemoryPreset) -> &'static CombTable<ark_bn254::g2::Config> {
    static T: [OnceLock<CombTable<ark_bn254::g2::Config>>; 3] = [const { OnceLock::new() }; 3];
    T[memory as usize].get_or_init(|| CombTable::build(memory.encrypt_window_bits()))
}

/// Precomputed 10-bit signed Booth fixed-base comb table (`26` windows, `12,816` affine points,
/// ~901 KiB, L2-cache resident, shared directly with the Metal GPU shader) for BN254 `G1Projective`.
///
/// Replaces 254 doublings + ~127 projective adds (~381 ops) with at most **26 mixed
/// projective-affine additions/subtractions** and zero heap allocations per scalar.
struct G1FixedTable {
    table: Vec<G1Affine>,
}

impl G1FixedTable {
    fn build() -> Self {
        Self::from_base(G1Projective::generator())
    }

    fn from_base(base: G1Projective) -> Self {
        let mut bases = Vec::with_capacity(BOOTH_NUM_WINDOWS);
        let mut cur = base;
        for _ in 0..BOOTH_NUM_WINDOWS {
            bases.push(cur);
            for _ in 0..BOOTH_W {
                cur.double_in_place();
            }
        }
        let chunks: Vec<Vec<G1Affine>> = bases
            .into_par_iter()
            .enumerate()
            .map(|(i, win_base)| {
                let count = if i + 1 == BOOTH_NUM_WINDOWS {
                    BOOTH_TOP_MAX
                } else {
                    BOOTH_HALF
                };
                let mut proj = Vec::with_capacity(count);
                let mut acc = win_base;
                for _ in 0..count {
                    proj.push(acc);
                    acc += win_base;
                }
                G1Projective::normalize_batch(&proj)
            })
            .collect();
        let mut table = Vec::with_capacity((BOOTH_NUM_WINDOWS - 1) * BOOTH_HALF + BOOTH_TOP_MAX);
        for chunk in chunks {
            table.extend(chunk);
        }
        Self { table }
    }

    #[inline]
    fn mul(&self, s: Fr) -> G1Projective {
        let limbs = s.into_bigint().0;
        let mut acc = G1Projective::zero();
        let mut carry = 0u32;
        for i in 0..BOOTH_NUM_WINDOWS {
            let bit = i * BOOTH_W;
            let limb_idx = bit / 64;
            let bit_in_limb = bit % 64;
            let lo = limbs[limb_idx] >> bit_in_limb;
            let hi = if bit_in_limb + BOOTH_W > 64 && limb_idx < 3 {
                limbs[limb_idx + 1] << (64 - bit_in_limb)
            } else {
                0
            };
            let u_i = ((lo | hi) & BOOTH_MASK) as u32;
            let val = u_i + carry;
            if val > BOOTH_HALF as u32 {
                let mag = (BOOTH_RADIX as u32 - val) as usize;
                carry = 1;
                if mag != 0 {
                    acc -= &self.table[i * BOOTH_HALF + (mag - 1)];
                }
            } else {
                carry = 0;
                if val != 0 {
                    acc += &self.table[i * BOOTH_HALF + (val as usize - 1)];
                }
            }
        }
        debug_assert_eq!(carry, 0);
        acc
    }
}

/// Precomputed 10-bit signed Booth fixed-base comb table (`26` windows, `12,816` affine points,
/// ~1.66 MiB, L2-cache resident) for BN254 `G2Projective`.
struct G2FixedTable {
    table: Vec<G2Affine>,
}

impl G2FixedTable {
    fn build() -> Self {
        Self::from_base(G2Projective::generator())
    }

    fn from_base(base: G2Projective) -> Self {
        let mut bases = Vec::with_capacity(BOOTH_NUM_WINDOWS);
        let mut cur = base;
        for _ in 0..BOOTH_NUM_WINDOWS {
            bases.push(cur);
            for _ in 0..BOOTH_W {
                cur.double_in_place();
            }
        }
        let chunks: Vec<Vec<G2Affine>> = bases
            .into_par_iter()
            .enumerate()
            .map(|(i, win_base)| {
                let count = if i + 1 == BOOTH_NUM_WINDOWS {
                    BOOTH_TOP_MAX
                } else {
                    BOOTH_HALF
                };
                let mut proj = Vec::with_capacity(count);
                let mut acc = win_base;
                for _ in 0..count {
                    proj.push(acc);
                    acc += win_base;
                }
                G2Projective::normalize_batch(&proj)
            })
            .collect();
        let mut table = Vec::with_capacity((BOOTH_NUM_WINDOWS - 1) * BOOTH_HALF + BOOTH_TOP_MAX);
        for chunk in chunks {
            table.extend(chunk);
        }
        Self { table }
    }

    #[inline]
    fn mul(&self, s: Fr) -> G2Projective {
        let limbs = s.into_bigint().0;
        let mut acc = G2Projective::zero();
        let mut carry = 0u32;
        for i in 0..BOOTH_NUM_WINDOWS {
            let bit = i * BOOTH_W;
            let limb_idx = bit / 64;
            let bit_in_limb = bit % 64;
            let lo = limbs[limb_idx] >> bit_in_limb;
            let hi = if bit_in_limb + BOOTH_W > 64 && limb_idx < 3 {
                limbs[limb_idx + 1] << (64 - bit_in_limb)
            } else {
                0
            };
            let u_i = ((lo | hi) & BOOTH_MASK) as u32;
            let val = u_i + carry;
            if val > BOOTH_HALF as u32 {
                let mag = (BOOTH_RADIX as u32 - val) as usize;
                carry = 1;
                if mag != 0 {
                    acc -= &self.table[i * BOOTH_HALF + (mag - 1)];
                }
            } else {
                carry = 0;
                if val != 0 {
                    acc += &self.table[i * BOOTH_HALF + (val as usize - 1)];
                }
            }
        }
        debug_assert_eq!(carry, 0);
        acc
    }
}

/// Table construction and arkworks pairings can enter Rayon. Holding a
/// OnceLock initializer across that work can deadlock if the last free worker
/// asks for the same value. Concurrent cold callers may build duplicates, but
/// only the first completed value is published.
#[inline]
fn get_or_build_parallel<T>(slot: &OnceLock<T>, build: impl FnOnce() -> T) -> &T {
    if let Some(value) = slot.get() {
        return value;
    }
    let value = build();
    slot.get_or_init(|| value)
}

static G1_FIXED_TABLE: OnceLock<G1FixedTable> = OnceLock::new();
static G2_FIXED_TABLE: OnceLock<G2FixedTable> = OnceLock::new();
static GT_GEN: OnceLock<PairingOutput<Bn254>> = OnceLock::new();

#[inline]
fn g1_table() -> &'static G1FixedTable {
    get_or_build_parallel(&G1_FIXED_TABLE, G1FixedTable::build)
}

#[inline]
fn g2_table() -> &'static G2FixedTable {
    get_or_build_parallel(&G2_FIXED_TABLE, G2FixedTable::build)
}

/// Real BN254 elliptic-curve bilinear pairing group via `ark-bn254`, accelerated with
/// cached 10-bit signed Booth fixed-base comb tables for `G1` and `G2` encodings.
///
/// Uses additive notation for `GT = PairingOutput<Bn254>` (which wraps `Fq12` multiplicatively).
#[derive(Clone, Copy, Debug)]
pub struct Bn254Groups;

impl Bn254Groups {
    /// Parallel fixed-base `G1` batch encoding returning normalized affine points.
    pub fn batch_enc1_affine(exps: &[Fr]) -> Vec<G1Affine> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && cfg!(target_os = "macos")
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc1_affine(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
            );
        }
        Self::batch_enc1_affine_cpu(exps)
    }

    /// [`Self::batch_enc1_affine`] for a stream: off Metal, the batch-affine comb with the
    /// CPU tables of a given memory preset, whose points come out normalized.
    #[cfg_attr(feature = "gpu", allow(dead_code))]
    pub(crate) fn batch_enc1_affine_with(exps: &[Fr], memory: MemoryPreset) -> Vec<G1Affine> {
        if cfg!(all(feature = "gpu", target_os = "macos")) || exps.len() < PAR_THRESHOLD {
            return Self::batch_enc1_affine(exps);
        }
        let comb = g1_comb(memory);
        exps.par_chunks(COMB_BLOCK)
            .flat_map_iter(|block| comb.mul_block(block))
            .collect()
    }

    pub(crate) fn batch_enc1_affine_cpu(exps: &[Fr]) -> Vec<G1Affine> {
        let tbl = g1_table();
        if exps.len() < PAR_THRESHOLD {
            let proj: Vec<G1Projective> = exps.iter().map(|&e| tbl.mul(e)).collect();
            let mut z_s: Vec<ark_bn254::Fq> = proj.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            return proj
                .iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G1Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect();
        }
        let proj: Vec<G1Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        G1Projective::normalize_batch(&proj)
    }

    /// Parallel fixed-base `G2` batch encoding returning normalized affine points.
    pub fn batch_enc2_affine(exps: &[Fr]) -> Vec<G2Affine> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && cfg!(target_os = "macos")
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc2_affine(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
            );
        }
        Self::batch_enc2_affine_cpu(exps)
    }

    /// [`Self::batch_enc2_affine`] for a stream, as [`Self::batch_enc1_affine_with`].
    #[cfg_attr(all(feature = "gpu", target_os = "macos"), allow(dead_code))]
    pub(crate) fn batch_enc2_affine_with(exps: &[Fr], memory: MemoryPreset) -> Vec<G2Affine> {
        if cfg!(all(feature = "gpu", target_os = "macos")) || exps.len() < PAR_THRESHOLD {
            return Self::batch_enc2_affine(exps);
        }
        let comb = g2_comb(memory);
        exps.par_chunks(COMB_BLOCK)
            .flat_map_iter(|block| comb.mul_block(block))
            .collect()
    }

    pub(crate) fn batch_enc2_affine_cpu(exps: &[Fr]) -> Vec<G2Affine> {
        let tbl = g2_table();
        if exps.len() < PAR_THRESHOLD {
            let proj: Vec<G2Projective> = exps.iter().map(|&e| tbl.mul(e)).collect();
            let mut z_s: Vec<ark_bn254::Fq2> = proj.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            return proj
                .iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect();
        }
        let proj: Vec<G2Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        G2Projective::normalize_batch(&proj)
    }

    /// Fused fixed-base `G1` batch encode + normalize + compressed serialize into reusable scratch.
    /// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
    pub fn batch_enc1_compressed_into(
        exps: &[Fr],
        proj_scratch: &mut Vec<G1Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        Self::batch_enc1_compressed_into_with(
            exps,
            proj_scratch,
            z_scratch,
            out,
            MemoryPreset::ENCRYPT_DEFAULT,
        )
    }

    /// [`Self::batch_enc1_compressed_into`] with the CPU tables of a given memory preset.
    pub(crate) fn batch_enc1_compressed_into_with(
        exps: &[Fr],
        proj_scratch: &mut Vec<G1Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq>,
        out: &mut Vec<u8>,
        memory: MemoryPreset,
    ) -> Result<(), SerializationError> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && cfg!(target_os = "macos")
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc1_compressed_into(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
                proj_scratch,
                z_scratch,
                out,
            );
        }
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        if exps.len() >= PAR_THRESHOLD
            && let Some(raw) = cuda_comb(exps, false)
        {
            return Self::enc1_from_raw(exps, &raw, out);
        }
        Self::batch_enc1_compressed_into_cpu(exps, proj_scratch, z_scratch, out, memory)
    }

    pub(crate) fn batch_enc1_compressed_into_cpu(
        exps: &[Fr],
        proj_scratch: &mut Vec<G1Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq>,
        out: &mut Vec<u8>,
        memory: MemoryPreset,
    ) -> Result<(), SerializationError> {
        if exps.is_empty() {
            out.clear();
            return Ok(());
        }
        let tbl = g1_table();
        if exps.len() < PAR_THRESHOLD {
            proj_scratch.clear();
            proj_scratch.extend(exps.iter().map(|&e| tbl.mul(e)));
            z_scratch.clear();
            z_scratch.extend(proj_scratch.iter().map(|p| p.z));
            batch_inversion_serial(z_scratch);
            out.resize(exps.len() * 32, 0);
            for ((g, &z_inv), mut slot) in proj_scratch
                .iter()
                .zip(z_scratch.iter())
                .zip(out.chunks_exact_mut(32))
            {
                let aff = if g.is_zero() {
                    G1Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)?;
            }
            return Ok(());
        }

        g1_comb(memory).encode_compressed(exps, 32, out)
    }

    /// Compressed encodings of the device comb's G1 points for `exps` (see [`enc_from_raw`]).
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    pub(crate) fn enc1_from_raw(
        exps: &[Fr],
        raw: &[u64],
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        let tbl = g1_table();
        enc_from_raw::<ark_bn254::g1::Config>(exps, raw, 4, |e| tbl.mul(e), out)
    }

    /// Fused fixed-base `G2` batch encode + normalize + compressed serialize into reusable scratch.
    /// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
    pub fn batch_enc2_compressed_into(
        exps: &[Fr],
        proj_scratch: &mut Vec<G2Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq2>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        Self::batch_enc2_compressed_into_with(
            exps,
            proj_scratch,
            z_scratch,
            out,
            MemoryPreset::ENCRYPT_DEFAULT,
        )
    }

    /// [`Self::batch_enc2_compressed_into`] with the CPU tables of a given memory preset.
    pub(crate) fn batch_enc2_compressed_into_with(
        exps: &[Fr],
        proj_scratch: &mut Vec<G2Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq2>,
        out: &mut Vec<u8>,
        memory: MemoryPreset,
    ) -> Result<(), SerializationError> {
        #[cfg(feature = "gpu")]
        if exps.len() >= GPU_ENC_THRESHOLD
            && cfg!(target_os = "macos")
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return crate::gpu::batch_enc2_compressed_into(
                &crate::gpu::GpuBackend::Device(ctx.clone()),
                exps,
                proj_scratch,
                z_scratch,
                out,
            );
        }
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        if exps.len() >= PAR_THRESHOLD
            && let Some(raw) = cuda_comb(exps, true)
        {
            return Self::enc2_from_raw(exps, &raw, out);
        }
        Self::batch_enc2_compressed_into_cpu(exps, proj_scratch, z_scratch, out, memory)
    }

    pub(crate) fn batch_enc2_compressed_into_cpu(
        exps: &[Fr],
        proj_scratch: &mut Vec<G2Projective>,
        z_scratch: &mut Vec<ark_bn254::Fq2>,
        out: &mut Vec<u8>,
        memory: MemoryPreset,
    ) -> Result<(), SerializationError> {
        if exps.is_empty() {
            out.clear();
            return Ok(());
        }
        let tbl = g2_table();
        if exps.len() < PAR_THRESHOLD {
            proj_scratch.clear();
            proj_scratch.extend(exps.iter().map(|&e| tbl.mul(e)));
            z_scratch.clear();
            z_scratch.extend(proj_scratch.iter().map(|p| p.z));
            batch_inversion_serial(z_scratch);
            out.resize(exps.len() * 64, 0);
            for ((g, &z_inv), mut slot) in proj_scratch
                .iter()
                .zip(z_scratch.iter())
                .zip(out.chunks_exact_mut(64))
            {
                let aff = if g.is_zero() {
                    G2Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)?;
            }
            return Ok(());
        }

        g2_comb(memory).encode_compressed(exps, 64, out)
    }

    /// Compressed encodings of the device comb's G2 points for `exps` (see [`enc_from_raw`]).
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    pub(crate) fn enc2_from_raw(
        exps: &[Fr],
        raw: &[u64],
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        let tbl = g2_table();
        enc_from_raw::<ark_bn254::g2::Config>(exps, raw, 8, |e| tbl.mul(e), out)
    }

    /// Batched multi-pairing reusing pre-normalized `G1Affine` inputs.
    pub fn multi_pairing_g1_affine(a: &[G1Affine], b: &[G2Projective]) -> PairingOutput<Bn254> {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return PairingOutput::zero();
        }
        let b_aff: Vec<G2Affine> = if b.len() < PAR_THRESHOLD {
            let mut z_s: Vec<ark_bn254::Fq2> = b.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            b.iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect()
        } else {
            G2Projective::normalize_batch(b)
        };
        Bn254::multi_pairing(a.iter().copied(), b_aff)
    }
}

impl BilinearGroups for Bn254Groups {
    type Scalar = Fr;
    type G1 = G1Projective;
    type G2 = G2Projective;
    type GT = PairingOutput<Bn254>;

    fn enc1(s: Fr) -> Self::G1 {
        g1_table().mul(s)
    }

    fn enc2(s: Fr) -> Self::G2 {
        g2_table().mul(s)
    }

    fn enc_t(s: Fr) -> Self::GT {
        let gt_g = *get_or_build_parallel(&GT_GEN, || {
            Bn254::pairing(G1Affine::generator(), G2Affine::generator())
        });
        gt_g * s
    }

    fn g1_zero() -> Self::G1 {
        G1Projective::zero()
    }

    fn g2_zero() -> Self::G2 {
        G2Projective::zero()
    }

    fn gt_zero() -> Self::GT {
        PairingOutput::zero()
    }

    fn g1_add(a: &Self::G1, b: &Self::G1) -> Self::G1 {
        *a + *b
    }

    fn g2_add(a: &Self::G2, b: &Self::G2) -> Self::G2 {
        *a + *b
    }

    fn gt_add(a: &Self::GT, b: &Self::GT) -> Self::GT {
        *a + *b
    }

    #[inline(always)]
    fn gt_add_assign(a: &mut Self::GT, b: &Self::GT) {
        a.0 *= &b.0;
    }

    fn gt_sub(a: &Self::GT, b: &Self::GT) -> Self::GT {
        *a - *b
    }

    fn gt_neg(a: &Self::GT) -> Self::GT {
        -*a
    }

    fn gt_is_zero(a: &Self::GT) -> bool {
        a.0.is_one()
    }

    fn gt_is_invalid(a: &Self::GT) -> bool {
        a.0.is_zero()
    }

    fn g1_scalar_mul(a: &Self::G1, s: Fr) -> Self::G1 {
        *a * s
    }

    fn g2_scalar_mul(a: &Self::G2, s: Fr) -> Self::G2 {
        *a * s
    }

    fn gt_scalar_mul(a: &Self::GT, s: Fr) -> Self::GT {
        *a * s
    }

    fn pair(a: &Self::G1, b: &Self::G2) -> Self::GT {
        Bn254::pairing(a.into_affine(), b.into_affine())
    }

    fn multi_pairing(a: &[Self::G1], b: &[Self::G2]) -> Self::GT {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return PairingOutput::zero();
        }
        let a_aff = G1Projective::normalize_batch(a);
        let b_aff = G2Projective::normalize_batch(b);
        Bn254::multi_pairing(a_aff, b_aff)
    }

    fn serialize_gt(a: &Self::GT) -> Vec<u8> {
        let mut out = Vec::new();
        a.0.serialize_compressed(&mut out)
            .expect("Fq12 serialization cannot fail");
        out
    }

    #[inline(always)]
    fn gt_u64_tag(elem: &Self::GT) -> u64 {
        splitmix64(elem.0.c0.c0.c0.0.0[0])
    }

    fn try_structured_dlog(
        target: &Self::GT,
        base: &Self::GT,
        max_abs: u128,
        expected_abs: f64,
        table_bytes: u64,
    ) -> Option<Option<i128>> {
        crate::trace_bsgs::find_t(&target.0, &base.0, max_abs, expected_abs, table_bytes)
    }

    #[cfg(feature = "gpu")]
    fn try_gpu_kangaroo_parallel(
        target: &Self::GT,
        base: &Self::GT,
        max_abs: u128,
        step_factor: f64,
    ) -> Option<Option<i128>> {
        let ctx = crate::prof::time("dec.dlog.gpu_init", crate::gpu::GpuContext::global)?;
        let backend = crate::gpu::GpuBackend::Device(ctx.clone());
        // Prefer XTR trace-recurrence BSGS (6 Fq muls/candidate) for all practical
        // sub-Gaussian windows (up to ~4.6e18); fall back to Pollard's Kangaroo for
        // ultra-wide worst-case theoretical bounds.
        //
        // Only Metal runs it on the device. Elsewhere it would run on the host alone, which
        // is several times slower than the device walk below.
        if cfg!(target_os = "macos") && max_abs <= (1u128 << 62) {
            return Some(crate::gpu::find_t_xtr_bsgs(&backend, target, base, max_abs));
        }
        Some(crate::gpu::find_t_kangaroo_parallel(
            &backend,
            target,
            base,
            max_abs,
            step_factor,
        ))
    }

    #[cfg(feature = "gpu")]
    fn try_gpu_windowed_dlog(
        target: &Self::GT,
        base: &Self::GT,
        bounds: &[u128],
    ) -> Option<Option<i128>> {
        // As above: off Metal the staged search with the device walk is the faster one.
        if !cfg!(target_os = "macos") {
            return None;
        }
        let ctx = crate::gpu::GpuContext::global()?;
        let backend = crate::gpu::GpuBackend::Device(ctx.clone());
        let xtr_bounds: Vec<u128> = bounds
            .iter()
            .copied()
            .filter(|&b| b > (1u128 << 20) && b <= (1u128 << 62))
            .collect();
        if let Some(&widest_xtr) = xtr_bounds.last() {
            // Build the XTR baby-step table ONCE and reuse it across Stage 0, Stage 1, and Stage 2.
            if let Some(precomp) = crate::gpu::XtrBabyPrecomp::build(&backend, base, widest_xtr) {
                for &b in &xtr_bounds {
                    if let Some(t) = precomp.search(&backend, target, b) {
                        return Some(Some(t));
                    }
                }
            }
        }
        // If all XTR windows missed and the final bound exceeds 2^62, fall back to Kangaroo.
        if let Some(&last_b) = bounds.last()
            && last_b > (1u128 << 62)
        {
            return Some(crate::gpu::find_t_kangaroo_parallel(
                &backend, target, base, last_b, 16.0,
            ));
        }
        Some(None)
    }
}

const BW6_BOOTH_W: usize = 11;
const BW6_BOOTH_HALF: usize = 1 << (BW6_BOOTH_W - 1); // 1024
const BW6_BOOTH_RADIX: usize = 1 << BW6_BOOTH_W; // 2048
const BW6_BOOTH_MASK: u64 = (BW6_BOOTH_RADIX as u64) - 1; // 2047
const BW6_BOOTH_NUM_WINDOWS: usize = 378_usize.div_ceil(BW6_BOOTH_W); // 35
const BW6_BOOTH_TOP_BITS: usize = 377 - (BW6_BOOTH_NUM_WINDOWS - 1) * BW6_BOOTH_W; // 3
const BW6_BOOTH_TOP_MAX: usize = 1 << BW6_BOOTH_TOP_BITS; // 8

/// Precomputed 11-bit signed Booth fixed-base comb table (`35` windows, `34,824` affine points)
/// for BW6-761 `G1Projective` (377-bit scalar field).
struct Bw6G1FixedTable {
    table: Vec<Bw6G1Affine>,
}

impl Bw6G1FixedTable {
    fn build() -> Self {
        Self::from_base(Bw6G1Projective::generator())
    }

    fn from_base(base: Bw6G1Projective) -> Self {
        let mut bases = Vec::with_capacity(BW6_BOOTH_NUM_WINDOWS);
        let mut cur = base;
        for _ in 0..BW6_BOOTH_NUM_WINDOWS {
            bases.push(cur);
            for _ in 0..BW6_BOOTH_W {
                cur.double_in_place();
            }
        }
        let chunks: Vec<Vec<Bw6G1Affine>> = bases
            .into_par_iter()
            .enumerate()
            .map(|(i, win_base)| {
                let count = if i + 1 == BW6_BOOTH_NUM_WINDOWS {
                    BW6_BOOTH_TOP_MAX
                } else {
                    BW6_BOOTH_HALF
                };
                let mut proj = Vec::with_capacity(count);
                let mut acc = win_base;
                for _ in 0..count {
                    proj.push(acc);
                    acc += win_base;
                }
                Bw6G1Projective::normalize_batch(&proj)
            })
            .collect();
        let mut table =
            Vec::with_capacity((BW6_BOOTH_NUM_WINDOWS - 1) * BW6_BOOTH_HALF + BW6_BOOTH_TOP_MAX);
        for chunk in chunks {
            table.extend(chunk);
        }
        Self { table }
    }

    #[inline]
    fn mul(&self, s: Bw6Fr) -> Bw6G1Projective {
        let limbs = s.into_bigint().0;
        let mut acc = Bw6G1Projective::zero();
        let mut carry = 0u32;
        for i in 0..BW6_BOOTH_NUM_WINDOWS {
            let bit = i * BW6_BOOTH_W;
            let limb_idx = bit / 64;
            let bit_in_limb = bit % 64;
            let lo = limbs[limb_idx] >> bit_in_limb;
            let hi = if bit_in_limb + BW6_BOOTH_W > 64 && limb_idx < 5 {
                limbs[limb_idx + 1] << (64 - bit_in_limb)
            } else {
                0
            };
            let u_i = ((lo | hi) & BW6_BOOTH_MASK) as u32;
            let val = u_i + carry;
            if val > BW6_BOOTH_HALF as u32 {
                let mag = (BW6_BOOTH_RADIX as u32 - val) as usize;
                carry = 1;
                if mag != 0 {
                    acc -= &self.table[i * BW6_BOOTH_HALF + (mag - 1)];
                }
            } else {
                carry = 0;
                if val != 0 {
                    acc += &self.table[i * BW6_BOOTH_HALF + (val as usize - 1)];
                }
            }
        }
        debug_assert_eq!(carry, 0);
        acc
    }
}

/// Precomputed 11-bit signed Booth fixed-base comb table (`35` windows, `34,824` affine points)
/// for BW6-761 `G2Projective` (377-bit scalar field).
struct Bw6G2FixedTable {
    table: Vec<Bw6G2Affine>,
}

impl Bw6G2FixedTable {
    fn build() -> Self {
        Self::from_base(Bw6G2Projective::generator())
    }

    fn from_base(base: Bw6G2Projective) -> Self {
        let mut bases = Vec::with_capacity(BW6_BOOTH_NUM_WINDOWS);
        let mut cur = base;
        for _ in 0..BW6_BOOTH_NUM_WINDOWS {
            bases.push(cur);
            for _ in 0..BW6_BOOTH_W {
                cur.double_in_place();
            }
        }
        let chunks: Vec<Vec<Bw6G2Affine>> = bases
            .into_par_iter()
            .enumerate()
            .map(|(i, win_base)| {
                let count = if i + 1 == BW6_BOOTH_NUM_WINDOWS {
                    BW6_BOOTH_TOP_MAX
                } else {
                    BW6_BOOTH_HALF
                };
                let mut proj = Vec::with_capacity(count);
                let mut acc = win_base;
                for _ in 0..count {
                    proj.push(acc);
                    acc += win_base;
                }
                Bw6G2Projective::normalize_batch(&proj)
            })
            .collect();
        let mut table =
            Vec::with_capacity((BW6_BOOTH_NUM_WINDOWS - 1) * BW6_BOOTH_HALF + BW6_BOOTH_TOP_MAX);
        for chunk in chunks {
            table.extend(chunk);
        }
        Self { table }
    }

    #[inline]
    fn mul(&self, s: Bw6Fr) -> Bw6G2Projective {
        let limbs = s.into_bigint().0;
        let mut acc = Bw6G2Projective::zero();
        let mut carry = 0u32;
        for i in 0..BW6_BOOTH_NUM_WINDOWS {
            let bit = i * BW6_BOOTH_W;
            let limb_idx = bit / 64;
            let bit_in_limb = bit % 64;
            let lo = limbs[limb_idx] >> bit_in_limb;
            let hi = if bit_in_limb + BW6_BOOTH_W > 64 && limb_idx < 5 {
                limbs[limb_idx + 1] << (64 - bit_in_limb)
            } else {
                0
            };
            let u_i = ((lo | hi) & BW6_BOOTH_MASK) as u32;
            let val = u_i + carry;
            if val > BW6_BOOTH_HALF as u32 {
                let mag = (BW6_BOOTH_RADIX as u32 - val) as usize;
                carry = 1;
                if mag != 0 {
                    acc -= &self.table[i * BW6_BOOTH_HALF + (mag - 1)];
                }
            } else {
                carry = 0;
                if val != 0 {
                    acc += &self.table[i * BW6_BOOTH_HALF + (val as usize - 1)];
                }
            }
        }
        debug_assert_eq!(carry, 0);
        acc
    }
}

static BW6_G1_FIXED_TABLE: OnceLock<Bw6G1FixedTable> = OnceLock::new();
static BW6_G2_FIXED_TABLE: OnceLock<Bw6G2FixedTable> = OnceLock::new();
static BW6_GT_GEN: OnceLock<PairingOutput<BW6_761>> = OnceLock::new();

#[inline]
fn bw6_g1_table() -> &'static Bw6G1FixedTable {
    get_or_build_parallel(&BW6_G1_FIXED_TABLE, Bw6G1FixedTable::build)
}

#[inline]
fn bw6_g2_table() -> &'static Bw6G2FixedTable {
    get_or_build_parallel(&BW6_G2_FIXED_TABLE, Bw6G2FixedTable::build)
}

/// Real BW6-761 elliptic-curve bilinear pairing group via `ark-bw6-761`, accelerated with
/// cached 10-bit signed Booth fixed-base comb tables (`38` windows for 377-bit scalars) for
/// `G1` and `G2` encodings.
#[derive(Clone, Copy, Debug)]
pub struct Bw6761Groups;

/// Work around an `ark-ec 0.5.0` bug in `BW6::multi_miller_loop` where `> 4` non-zero pairs
/// get split into multiple 4-pair chunks and re-multiply `f_u` per chunk. Calling `multi_miller_loop`
/// on chunks of `<= 4` non-zero pairs keeps `1` chunk per call, and multiplying the resulting `Fq6`
/// Miller outputs before a single `final_exponentiation` yields exact multi-pairings for any length.
fn bw6_multi_pairing_affine(
    a_aff: &[Bw6G1Affine],
    b_aff: &[Bw6G2Affine],
) -> PairingOutput<BW6_761> {
    debug_assert_eq!(a_aff.len(), b_aff.len());
    let nz_pairs: Vec<(Bw6G1Affine, Bw6G2Affine)> = a_aff
        .iter()
        .copied()
        .zip(b_aff.iter().copied())
        .filter(|(a, b)| !a.is_zero() && !b.is_zero())
        .collect();
    if nz_pairs.is_empty() {
        return PairingOutput::zero();
    }
    let mlo_prod: Bw6Fq6 = if nz_pairs.len() <= 4 {
        BW6_761::multi_miller_loop(
            nz_pairs.iter().map(|(a, _)| *a),
            nz_pairs.iter().map(|(_, b)| *b),
        )
        .0
    } else {
        nz_pairs
            .par_chunks(4)
            .map(|chunk| {
                BW6_761::multi_miller_loop(
                    chunk.iter().map(|(a, _)| *a),
                    chunk.iter().map(|(_, b)| *b),
                )
                .0
            })
            .reduce(Bw6Fq6::one, |acc, x| acc * x)
    };
    BW6_761::final_exponentiation(MillerLoopOutput(mlo_prod))
        .expect("BW6-761 final exponentiation of non-zero Miller product succeeds")
}

impl Bw6761Groups {
    /// Parallel fixed-base `G1` batch encoding returning normalized affine points.
    pub fn batch_enc1_affine(exps: &[Bw6Fr]) -> Vec<Bw6G1Affine> {
        let tbl = bw6_g1_table();
        if exps.len() < PAR_THRESHOLD {
            let proj: Vec<Bw6G1Projective> = exps.iter().map(|&e| tbl.mul(e)).collect();
            let mut z_s: Vec<Bw6Fq> = proj.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            return proj
                .iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        Bw6G1Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        Bw6G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect();
        }
        let proj: Vec<Bw6G1Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        Bw6G1Projective::normalize_batch(&proj)
    }

    /// Parallel fixed-base `G2` batch encoding returning normalized affine points.
    pub fn batch_enc2_affine(exps: &[Bw6Fr]) -> Vec<Bw6G2Affine> {
        let tbl = bw6_g2_table();
        if exps.len() < PAR_THRESHOLD {
            let proj: Vec<Bw6G2Projective> = exps.iter().map(|&e| tbl.mul(e)).collect();
            let mut z_s: Vec<Bw6Fq> = proj.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            return proj
                .iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        Bw6G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        Bw6G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect();
        }
        let proj: Vec<Bw6G2Projective> = exps.par_iter().map(|&e| tbl.mul(e)).collect();
        Bw6G2Projective::normalize_batch(&proj)
    }

    /// Fused fixed-base `G1` batch encode + normalize + compressed serialize (`96B`/pt) into reusable scratch.
    pub fn batch_enc1_compressed_into(
        exps: &[Bw6Fr],
        proj_scratch: &mut Vec<Bw6G1Projective>,
        z_scratch: &mut Vec<Bw6Fq>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        if exps.is_empty() {
            out.clear();
            return Ok(());
        }
        let tbl = bw6_g1_table();
        if exps.len() < PAR_THRESHOLD {
            proj_scratch.clear();
            proj_scratch.extend(exps.iter().map(|&e| tbl.mul(e)));
            z_scratch.clear();
            z_scratch.extend(proj_scratch.iter().map(|p| p.z));
            batch_inversion_serial(z_scratch);
            out.resize(exps.len() * 96, 0);
            for ((g, &z_inv), mut slot) in proj_scratch
                .iter()
                .zip(z_scratch.iter())
                .zip(out.chunks_exact_mut(96))
            {
                let aff = if g.is_zero() {
                    Bw6G1Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    Bw6G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)?;
            }
            return Ok(());
        }

        proj_scratch.resize(exps.len(), Bw6G1Projective::zero());
        proj_scratch
            .par_iter_mut()
            .zip(exps.par_iter())
            .for_each(|(dst, &e)| *dst = tbl.mul(e));
        z_scratch.resize(exps.len(), Bw6Fq::zero());
        z_scratch
            .par_iter_mut()
            .zip(proj_scratch.par_iter())
            .for_each(|(dst, p)| *dst = p.z);
        ark_ff::batch_inversion(z_scratch);
        out.resize(exps.len() * 96, 0);
        proj_scratch
            .par_iter()
            .zip(z_scratch.par_iter())
            .zip(out.par_chunks_exact_mut(96))
            .try_for_each(|((g, &z_inv), mut slot)| {
                let aff = if g.is_zero() {
                    Bw6G1Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    Bw6G1Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)
            })
    }

    /// Fused fixed-base `G2` batch encode + normalize + compressed serialize (`96B`/pt) into reusable scratch.
    pub fn batch_enc2_compressed_into(
        exps: &[Bw6Fr],
        proj_scratch: &mut Vec<Bw6G2Projective>,
        z_scratch: &mut Vec<Bw6Fq>,
        out: &mut Vec<u8>,
    ) -> Result<(), SerializationError> {
        if exps.is_empty() {
            out.clear();
            return Ok(());
        }
        let tbl = bw6_g2_table();
        if exps.len() < PAR_THRESHOLD {
            proj_scratch.clear();
            proj_scratch.extend(exps.iter().map(|&e| tbl.mul(e)));
            z_scratch.clear();
            z_scratch.extend(proj_scratch.iter().map(|p| p.z));
            batch_inversion_serial(z_scratch);
            out.resize(exps.len() * 96, 0);
            for ((g, &z_inv), mut slot) in proj_scratch
                .iter()
                .zip(z_scratch.iter())
                .zip(out.chunks_exact_mut(96))
            {
                let aff = if g.is_zero() {
                    Bw6G2Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    Bw6G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)?;
            }
            return Ok(());
        }

        proj_scratch.resize(exps.len(), Bw6G2Projective::zero());
        proj_scratch
            .par_iter_mut()
            .zip(exps.par_iter())
            .for_each(|(dst, &e)| *dst = tbl.mul(e));
        z_scratch.resize(exps.len(), Bw6Fq::zero());
        z_scratch
            .par_iter_mut()
            .zip(proj_scratch.par_iter())
            .for_each(|(dst, p)| *dst = p.z);
        ark_ff::batch_inversion(z_scratch);
        out.resize(exps.len() * 96, 0);
        proj_scratch
            .par_iter()
            .zip(z_scratch.par_iter())
            .zip(out.par_chunks_exact_mut(96))
            .try_for_each(|((g, &z_inv), mut slot)| {
                let aff = if g.is_zero() {
                    Bw6G2Affine::identity()
                } else {
                    let z2 = z_inv.square();
                    Bw6G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                };
                aff.serialize_compressed(&mut slot)
            })
    }

    /// Batched multi-pairing reusing pre-normalized `G1Affine` inputs.
    pub fn multi_pairing_g1_affine(
        a: &[Bw6G1Affine],
        b: &[Bw6G2Projective],
    ) -> PairingOutput<BW6_761> {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return PairingOutput::zero();
        }
        let b_aff: Vec<Bw6G2Affine> = if b.len() < PAR_THRESHOLD {
            let mut z_s: Vec<Bw6Fq> = b.iter().map(|p| p.z).collect();
            batch_inversion_serial(&mut z_s);
            b.iter()
                .zip(z_s.iter())
                .map(|(g, &z_inv)| {
                    if g.is_zero() {
                        Bw6G2Affine::identity()
                    } else {
                        let z2 = z_inv.square();
                        Bw6G2Affine::new_unchecked(g.x * z2, g.y * z2 * z_inv)
                    }
                })
                .collect()
        } else {
            Bw6G2Projective::normalize_batch(b)
        };
        bw6_multi_pairing_affine(a, &b_aff)
    }
}

impl BilinearGroups for Bw6761Groups {
    type Scalar = Bw6Fr;
    type G1 = Bw6G1Projective;
    type G2 = Bw6G2Projective;
    type GT = PairingOutput<BW6_761>;

    fn enc1(s: Bw6Fr) -> Self::G1 {
        bw6_g1_table().mul(s)
    }

    fn enc2(s: Bw6Fr) -> Self::G2 {
        bw6_g2_table().mul(s)
    }

    fn enc_t(s: Bw6Fr) -> Self::GT {
        let gt_g = *get_or_build_parallel(&BW6_GT_GEN, || {
            BW6_761::pairing(Bw6G1Affine::generator(), Bw6G2Affine::generator())
        });
        gt_g * s
    }

    fn g1_zero() -> Self::G1 {
        Bw6G1Projective::zero()
    }

    fn g2_zero() -> Self::G2 {
        Bw6G2Projective::zero()
    }

    fn gt_zero() -> Self::GT {
        PairingOutput::zero()
    }

    fn g1_add(a: &Self::G1, b: &Self::G1) -> Self::G1 {
        *a + *b
    }

    fn g2_add(a: &Self::G2, b: &Self::G2) -> Self::G2 {
        *a + *b
    }

    fn gt_add(a: &Self::GT, b: &Self::GT) -> Self::GT {
        *a + *b
    }

    #[inline(always)]
    fn gt_add_assign(a: &mut Self::GT, b: &Self::GT) {
        a.0 *= &b.0;
    }

    fn gt_sub(a: &Self::GT, b: &Self::GT) -> Self::GT {
        *a - *b
    }

    fn gt_neg(a: &Self::GT) -> Self::GT {
        -*a
    }

    fn gt_is_zero(a: &Self::GT) -> bool {
        a.0.is_one()
    }

    fn gt_is_invalid(a: &Self::GT) -> bool {
        a.0.is_zero()
    }

    fn g1_scalar_mul(a: &Self::G1, s: Bw6Fr) -> Self::G1 {
        *a * s
    }

    fn g2_scalar_mul(a: &Self::G2, s: Bw6Fr) -> Self::G2 {
        *a * s
    }

    fn gt_scalar_mul(a: &Self::GT, s: Bw6Fr) -> Self::GT {
        *a * s
    }

    fn pair(a: &Self::G1, b: &Self::G2) -> Self::GT {
        BW6_761::pairing(a.into_affine(), b.into_affine())
    }

    fn multi_pairing(a: &[Self::G1], b: &[Self::G2]) -> Self::GT {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return PairingOutput::zero();
        }
        let a_aff = Bw6G1Projective::normalize_batch(a);
        let b_aff = Bw6G2Projective::normalize_batch(b);
        bw6_multi_pairing_affine(&a_aff, &b_aff)
    }

    fn serialize_gt(a: &Self::GT) -> Vec<u8> {
        let mut out = Vec::new();
        a.0.serialize_compressed(&mut out)
            .expect("Fq6 serialization cannot fail");
        out
    }

    #[inline(always)]
    fn gt_u64_tag(elem: &Self::GT) -> u64 {
        splitmix64(elem.0.c0.c0.0.0[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn fixed_base_comb_tables_match_bn254_scalar_mul_exactly() {
        let mut rng = StdRng::seed_from_u64(0xC04B_2540);
        let mut scalars = vec![
            Fr::zero(),
            Fr::one(),
            -Fr::one(), // r - 1
            Fr::from(255u64),
            Fr::from(256u64),
            Fr::from(512u64),  // 2^9
            Fr::from(513u64),  // 2^9 + 1
            Fr::from(1023u64), // 2^10 - 1
            Fr::from(1024u64), // 2^10
        ];
        // Powers of two and adjacent values across all 254 bits
        let two = Fr::from(2u64);
        let mut pow2 = Fr::from(2u64);
        for _ in 1..254 {
            scalars.push(pow2);
            scalars.push(pow2 - Fr::one());
            scalars.push(pow2 + Fr::one());
            pow2 *= two;
        }
        // Multi-window carry chains: 513 + sum_{i=1}^{24} 1023 * 1024^i, and 513 + 1023 * 1024^i
        let radix = Fr::from(1024u64);
        let mut chain = Fr::from(513u64);
        let mut r_pow = radix;
        for _ in 1..BOOTH_NUM_WINDOWS - 1 {
            chain += Fr::from(1023u64) * r_pow;
            scalars.push(chain);
            r_pow *= radix;
        }
        // Top window boundary carry chain
        let mut top_chain = Fr::from(513u64);
        let mut r_pow2 = radix;
        for _ in 1..BOOTH_NUM_WINDOWS - 1 {
            top_chain += Fr::from(1023u64) * r_pow2;
            r_pow2 *= radix;
        }
        top_chain += Fr::from(15u64) * r_pow2;
        scalars.push(top_chain);

        for _ in 0..64 {
            scalars.push(Fr::rand(&mut rng));
        }
        let g1_batch = Bn254Groups::batch_enc1_affine(&scalars);
        let g2_batch = Bn254Groups::batch_enc2_affine(&scalars);
        for (idx, &s) in scalars.iter().enumerate() {
            let exp1 = (G1Projective::generator() * s).into_affine();
            let exp2 = (G2Projective::generator() * s).into_affine();
            assert_eq!(
                Bn254Groups::enc1(s).into_affine(),
                exp1,
                "enc1 mismatch at idx {idx}"
            );
            assert_eq!(
                Bn254Groups::enc2(s).into_affine(),
                exp2,
                "enc2 mismatch at idx {idx}"
            );
            assert_eq!(g1_batch[idx], exp1, "batch_enc1 mismatch at idx {idx}");
            assert_eq!(g2_batch[idx], exp2, "batch_enc2 mismatch at idx {idx}");
        }
    }

    #[test]
    fn fixed_base_comb_tables_zero_base_returns_identity() {
        let g1_zero = G1FixedTable::from_base(G1Projective::zero());
        let g2_zero = G2FixedTable::from_base(G2Projective::zero());
        let mut rng = StdRng::seed_from_u64(0x0000_2E20);
        let tests = [
            Fr::zero(),
            Fr::one(),
            -Fr::one(),
            Fr::from(513u64),
            Fr::rand(&mut rng),
        ];
        for s in tests {
            assert!(g1_zero.mul(s).is_zero());
            assert!(g2_zero.mul(s).is_zero());
        }
    }

    #[test]
    fn batch_enc_compressed_into_matches_serialize_compressed() {
        let mut rng = StdRng::seed_from_u64(0xBA7C_1234);
        let mut p1_scratch = Vec::new();
        let mut z1_scratch = Vec::new();
        let mut out1 = Vec::new();
        let mut p2_scratch = Vec::new();
        let mut z2_scratch = Vec::new();
        let mut out2 = Vec::new();

        for len in [0usize, 1, 7, 511, 512, 600] {
            let mut exps: Vec<Fr> = (0..len).map(|_| Fr::rand(&mut rng)).collect();
            if len > 0 {
                exps[0] = Fr::zero();
            }
            if len > 2 {
                exps[len - 1] = -Fr::one();
            }

            Bn254Groups::batch_enc1_compressed_into(
                &exps,
                &mut p1_scratch,
                &mut z1_scratch,
                &mut out1,
            )
            .unwrap();
            let aff1 = Bn254Groups::batch_enc1_affine(&exps);
            let mut expected1 = Vec::with_capacity(len * 32);
            for pt in &aff1 {
                pt.serialize_compressed(&mut expected1).unwrap();
            }
            assert_eq!(out1, expected1, "G1 compressed mismatch for len={len}");

            Bn254Groups::batch_enc2_compressed_into(
                &exps,
                &mut p2_scratch,
                &mut z2_scratch,
                &mut out2,
            )
            .unwrap();
            let aff2 = Bn254Groups::batch_enc2_affine(&exps);
            let mut expected2 = Vec::with_capacity(len * 64);
            for pt in &aff2 {
                pt.serialize_compressed(&mut expected2).unwrap();
            }
            assert_eq!(out2, expected2, "G2 compressed mismatch for len={len}");
        }
    }

    #[test]
    fn cold_cache_caller_can_wait_for_the_only_worker_to_use_the_same_cache() {
        use std::sync::{Arc, mpsc};
        use std::time::Duration;

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let slot = Arc::new(OnceLock::new());
        let worker_slot = Arc::clone(&slot);
        let (tx, rx) = mpsc::channel();
        let value = get_or_build_parallel(&slot, || {
            // Force a second caller into the same cold cache while the first
            // caller needs that worker. A lock held during build blocks both.
            pool.spawn(move || {
                let value = get_or_build_parallel(&worker_slot, || 1);
                let _ = tx.send(*value);
            });
            assert_eq!(rx.recv_timeout(Duration::from_secs(10)), Ok(1));
            2
        });
        assert_eq!(*value, 1);
        assert_eq!(
            *get_or_build_parallel(&slot, || panic!("warm cache rebuilt")),
            1
        );
    }

    /// The comb tables are built inside a `OnceLock` initializer that pool workers may be
    /// waiting on, so the build has to finish with every rayon worker unavailable.
    #[test]
    fn comb_table_build_does_not_need_the_rayon_pool() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::Duration;

        static PARKED: AtomicUsize = AtomicUsize::new(0);
        static RELEASE: AtomicBool = AtomicBool::new(false);
        let parker = std::thread::spawn(|| {
            rayon::broadcast(|_| {
                PARKED.fetch_add(1, Ordering::SeqCst);
                while !RELEASE.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
        });
        while PARKED.load(Ordering::SeqCst) < rayon::current_num_threads() {
            std::thread::sleep(Duration::from_millis(1));
        }

        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let table = CombTable::<ark_bn254::g1::Config>::build(8);
            let _ = tx.send(table);
        });
        let built = rx.recv_timeout(Duration::from_secs(120));
        RELEASE.store(true, Ordering::SeqCst);
        parker.join().unwrap();

        let table = built.expect("comb table build waited on the rayon pool");
        assert_eq!(table.table.len(), 255usize.div_ceil(8) * 128);
        let g = G1Projective::generator();
        assert_eq!(table.table[0], g.into_affine());
        assert_eq!(table.table[127], (g * Fr::from(128u64)).into_affine());
        assert_eq!(
            table.table[128 + 2],
            (g * Fr::from(3u64 << 8)).into_affine()
        );
    }

    #[test]
    fn batch_enc_compressed_into_matches_reference_on_window_edge_exponents() {
        // Exponents around the comb window boundaries of every memory preset and the group
        // order, where the signed digits carry, repeated to fill several batch-affine blocks.
        let two = Fr::from(2u64);
        let mut edge = vec![Fr::zero(), Fr::one(), two, Fr::from(3u64), -Fr::one(), -two];
        for bits in [
            11u64, 12, 13, 14, 15, 16, 17, 24, 28, 31, 32, 48, 64, 127, 128, 240, 250, 252, 253,
        ] {
            let p = two.pow([bits]);
            edge.extend([p - Fr::one(), p, p + Fr::one(), -p, -(p + Fr::one())]);
        }
        let half = (-Fr::one()) / two;
        edge.extend([half, half + Fr::one(), half - Fr::one()]);
        let exps: Vec<Fr> = edge.iter().cycle().take(3 * 512 + 17).copied().collect();

        let mut expected1 = Vec::with_capacity(exps.len() * 32);
        for pt in &Bn254Groups::batch_enc1_affine(&exps) {
            pt.serialize_compressed(&mut expected1).unwrap();
        }
        let mut expected2 = Vec::with_capacity(exps.len() * 64);
        for pt in &Bn254Groups::batch_enc2_affine(&exps) {
            pt.serialize_compressed(&mut expected2).unwrap();
        }

        for memory in MemoryPreset::ALL {
            let (mut p1, mut z1, mut out1) = (Vec::new(), Vec::new(), Vec::new());
            Bn254Groups::batch_enc1_compressed_into_with(
                &exps, &mut p1, &mut z1, &mut out1, memory,
            )
            .unwrap();
            assert!(out1 == expected1, "G1 mismatch at memory={memory}");

            let (mut p2, mut z2, mut out2) = (Vec::new(), Vec::new(), Vec::new());
            Bn254Groups::batch_enc2_compressed_into_with(
                &exps, &mut p2, &mut z2, &mut out2, memory,
            )
            .unwrap();
            assert!(out2 == expected2, "G2 mismatch at memory={memory}");
        }
    }

    #[test]
    fn gt_u64_tag_consistent_and_non_degenerate_for_exp_groups() {
        use std::collections::HashSet;

        let a = ExpGroups::enc_t(Fr::from(123_456u64));
        let b = ExpGroups::enc_t(Fr::from(789_012u64));
        let sum_ab = ExpGroups::gt_add(&a, &b);
        let sum_ba = ExpGroups::gt_add(&b, &a);
        assert_eq!(
            ExpGroups::gt_u64_tag(&sum_ab),
            ExpGroups::gt_u64_tag(&sum_ba)
        );
        assert_eq!(
            ExpGroups::gt_u64_tag(&ExpGroups::gt_sub(&sum_ab, &b)),
            ExpGroups::gt_u64_tag(&a)
        );

        let mut repeated = ExpGroups::gt_zero();
        for _ in 0..7 {
            repeated = ExpGroups::gt_add(&repeated, &a);
        }
        let scaled = ExpGroups::gt_scalar_mul(&a, Fr::from(7u64));
        assert_eq!(
            ExpGroups::gt_u64_tag(&repeated),
            ExpGroups::gt_u64_tag(&scaled)
        );

        let mut tags = HashSet::new();
        for k in 0..64u64 {
            let elem = ExpGroups::enc_t(Fr::from(k));
            tags.insert(ExpGroups::gt_u64_tag(&elem));
        }
        assert_eq!(tags.len(), 64);
    }

    #[test]
    fn gt_u64_tag_consistent_and_non_degenerate_for_bn254_groups() {
        use std::collections::HashSet;

        let a = Bn254Groups::enc_t(Fr::from(123_456u64));
        let b = Bn254Groups::enc_t(Fr::from(789_012u64));
        let sum_ab = Bn254Groups::gt_add(&a, &b);
        let sum_ba = Bn254Groups::gt_add(&b, &a);
        assert_eq!(
            Bn254Groups::gt_u64_tag(&sum_ab),
            Bn254Groups::gt_u64_tag(&sum_ba)
        );
        assert_eq!(
            Bn254Groups::gt_u64_tag(&Bn254Groups::gt_sub(&sum_ab, &b)),
            Bn254Groups::gt_u64_tag(&a)
        );

        let mut repeated = Bn254Groups::gt_zero();
        for _ in 0..7 {
            repeated = Bn254Groups::gt_add(&repeated, &a);
        }
        let scaled = Bn254Groups::gt_scalar_mul(&a, Fr::from(7u64));
        assert_eq!(
            Bn254Groups::gt_u64_tag(&repeated),
            Bn254Groups::gt_u64_tag(&scaled)
        );

        let mut tags = HashSet::new();
        for k in 0..64u64 {
            let elem = Bn254Groups::enc_t(Fr::from(k));
            tags.insert(Bn254Groups::gt_u64_tag(&elem));
        }
        assert_eq!(tags.len(), 64);
    }

    #[test]
    fn bw6_761_fixed_base_comb_tables_match_scalar_mul_exactly() {
        let mut rng = StdRng::seed_from_u64(0xC04B_7610);
        let mut scalars = vec![
            Bw6Fr::zero(),
            Bw6Fr::one(),
            -Bw6Fr::one(),
            Bw6Fr::from(255u64),
            Bw6Fr::from(256u64),
            Bw6Fr::from(512u64),
            Bw6Fr::from(513u64),
            Bw6Fr::from(1023u64),
            Bw6Fr::from(1024u64),
        ];
        // Powers of two and adjacent values across all 377 bits
        let two = Bw6Fr::from(2u64);
        let mut pow2 = Bw6Fr::from(2u64);
        for _ in 1..377 {
            scalars.push(pow2);
            scalars.push(pow2 - Bw6Fr::one());
            scalars.push(pow2 + Bw6Fr::one());
            pow2 *= two;
        }
        // Multi-window carry chains across 38 windows
        let radix = Bw6Fr::from(1024u64);
        let mut chain = Bw6Fr::from(513u64);
        let mut r_pow = radix;
        for _ in 1..BW6_BOOTH_NUM_WINDOWS - 1 {
            chain += Bw6Fr::from(1023u64) * r_pow;
            scalars.push(chain);
            r_pow *= radix;
        }
        // Top 7-bit window carry chain (i = 37)
        let mut top_chain = Bw6Fr::from(513u64);
        let mut r_pow2 = radix;
        for _ in 1..BW6_BOOTH_NUM_WINDOWS - 1 {
            top_chain += Bw6Fr::from(1023u64) * r_pow2;
            r_pow2 *= radix;
        }
        top_chain += Bw6Fr::from(100u64) * r_pow2;
        scalars.push(top_chain);

        for _ in 0..64 {
            scalars.push(Bw6Fr::rand(&mut rng));
        }

        let g1_batch = Bw6761Groups::batch_enc1_affine(&scalars);
        let g2_batch = Bw6761Groups::batch_enc2_affine(&scalars);
        for (idx, &s) in scalars.iter().enumerate() {
            let exp1 = (Bw6G1Projective::generator() * s).into_affine();
            let exp2 = (Bw6G2Projective::generator() * s).into_affine();
            assert_eq!(
                Bw6761Groups::enc1(s).into_affine(),
                exp1,
                "bw6 enc1 mismatch at idx {idx}"
            );
            assert_eq!(
                Bw6761Groups::enc2(s).into_affine(),
                exp2,
                "bw6 enc2 mismatch at idx {idx}"
            );
            assert_eq!(g1_batch[idx], exp1, "bw6 batch_enc1 mismatch at idx {idx}");
            assert_eq!(g2_batch[idx], exp2, "bw6 batch_enc2 mismatch at idx {idx}");
        }
    }

    #[test]
    fn bw6_761_zero_base_and_batch_compressed_into_and_tags() {
        use std::collections::HashSet;

        let g1_zero = Bw6G1FixedTable::from_base(Bw6G1Projective::zero());
        let g2_zero = Bw6G2FixedTable::from_base(Bw6G2Projective::zero());
        let mut rng = StdRng::seed_from_u64(0xB761_2E20);
        for s in [
            Bw6Fr::zero(),
            Bw6Fr::one(),
            -Bw6Fr::one(),
            Bw6Fr::from(513u64),
            Bw6Fr::rand(&mut rng),
        ] {
            assert!(g1_zero.mul(s).is_zero());
            assert!(g2_zero.mul(s).is_zero());
        }

        let mut p1_scratch = Vec::new();
        let mut z1_scratch = Vec::new();
        let mut out1 = Vec::new();
        let mut p2_scratch = Vec::new();
        let mut z2_scratch = Vec::new();
        let mut out2 = Vec::new();

        for len in [0usize, 1, 7, 511, 512, 600] {
            let mut exps: Vec<Bw6Fr> = (0..len).map(|_| Bw6Fr::rand(&mut rng)).collect();
            if len > 0 {
                exps[0] = Bw6Fr::zero();
            }
            if len > 2 {
                exps[len - 1] = -Bw6Fr::one();
            }
            Bw6761Groups::batch_enc1_compressed_into(
                &exps,
                &mut p1_scratch,
                &mut z1_scratch,
                &mut out1,
            )
            .unwrap();
            assert_eq!(out1.len(), len * 96);
            let aff1 = Bw6761Groups::batch_enc1_affine(&exps);
            let mut exp1 = Vec::with_capacity(len * 96);
            for pt in &aff1 {
                pt.serialize_compressed(&mut exp1).unwrap();
            }
            assert_eq!(out1, exp1, "BW6 G1 compressed mismatch for len={len}");

            Bw6761Groups::batch_enc2_compressed_into(
                &exps,
                &mut p2_scratch,
                &mut z2_scratch,
                &mut out2,
            )
            .unwrap();
            assert_eq!(out2.len(), len * 96);
            let aff2 = Bw6761Groups::batch_enc2_affine(&exps);
            let mut exp2 = Vec::with_capacity(len * 96);
            for pt in &aff2 {
                pt.serialize_compressed(&mut exp2).unwrap();
            }
            assert_eq!(out2, exp2, "BW6 G2 compressed mismatch for len={len}");
        }

        // Bilinearity, multi_pairing, multi_pairing_g1_affine, serialize_gt (576B), gt_u64_tag
        let a = Bw6Fr::from(123_456u64);
        let b = Bw6Fr::from(789_012u64);
        let p = Bw6761Groups::pair(&Bw6761Groups::enc1(a), &Bw6761Groups::enc2(b));
        let et = Bw6761Groups::enc_t(a * b);
        assert_eq!(p, et);
        assert_eq!(Bw6761Groups::serialize_gt(&et).len(), 576);
        assert_eq!(Bw6761Groups::gt_u64_tag(&p), Bw6761Groups::gt_u64_tag(&et));

        let g1s = vec![Bw6761Groups::enc1(a), Bw6761Groups::enc1(b)];
        let g1_affs: Vec<_> = g1s.iter().map(|g| g.into_affine()).collect();
        let g2s = vec![Bw6761Groups::enc2(b), Bw6761Groups::enc2(a)];
        let mp = Bw6761Groups::multi_pairing(&g1s, &g2s);
        let mp_aff = Bw6761Groups::multi_pairing_g1_affine(&g1_affs, &g2s);
        assert_eq!(mp, mp_aff);
        assert_eq!(mp, Bw6761Groups::enc_t(a * b + b * a));

        // > 4 pairs (exercises multiple 4-pair Miller chunks and zero pairs)
        let mut big_g1 = Vec::new();
        let mut big_g2 = Vec::new();
        let mut big_sum = Bw6Fr::zero();
        for idx in 0..17usize {
            let s1 = if idx == 5 {
                Bw6Fr::zero()
            } else {
                Bw6Fr::rand(&mut rng)
            };
            let s2 = if idx == 9 {
                Bw6Fr::zero()
            } else {
                Bw6Fr::rand(&mut rng)
            };
            big_g1.push(Bw6761Groups::enc1(s1));
            big_g2.push(Bw6761Groups::enc2(s2));
            big_sum += s1 * s2;
        }
        let big_g1_aff: Vec<_> = big_g1.iter().map(|g| g.into_affine()).collect();
        let big_exp = Bw6761Groups::enc_t(big_sum);
        assert_eq!(Bw6761Groups::multi_pairing(&big_g1, &big_g2), big_exp);
        assert_eq!(
            Bw6761Groups::multi_pairing_g1_affine(&big_g1_aff, &big_g2),
            big_exp
        );

        let mut tags = HashSet::new();
        for k in 0..64u64 {
            tags.insert(Bw6761Groups::gt_u64_tag(&Bw6761Groups::enc_t(Bw6Fr::from(
                k,
            ))));
        }
        assert_eq!(tags.len(), 64);

        // ExpGroupsBw6761 sanity
        assert_eq!(
            ExpGroupsBw6761::gt_u64_tag(&ExpGroupsBw6761::gt_zero()),
            ExpGroupsBw6761::gt_u64_tag(&ExpGroupsBw6761::enc_t(Bw6Fr::zero()))
        );
    }

    /// The device's encodings are copied; a slot it flags, and an infinity that cannot be
    /// right, are computed on the host.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_encodings_are_copied_and_flagged_slots_recomputed() {
        let exps = [Fr::zero(), Fr::from(7u64), -Fr::from(3u64), Fr::from(5u64)];
        let cpu = |e: &Fr, g2: bool| -> Vec<u8> {
            let mut b = Vec::new();
            if g2 {
                Bn254Groups::enc2(*e)
                    .into_affine()
                    .serialize_compressed(&mut b)
            } else {
                Bn254Groups::enc1(*e)
                    .into_affine()
                    .serialize_compressed(&mut b)
            }
            .expect("serialize");
            b
        };
        for (g2, words) in [(false, 4usize), (true, 8)] {
            let want: Vec<u8> = exps.iter().flat_map(|e| cpu(e, g2)).collect();
            let mut raw: Vec<u64> = want
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            // Slot 1: left to the host. Slot 3: infinity for a non-zero scalar.
            raw[words..2 * words].fill(0);
            raw[2 * words - 1] = 3 << 62;
            raw[3 * words..].fill(0);
            raw[4 * words - 1] = 1 << 62;
            let mut out = Vec::new();
            if g2 {
                Bn254Groups::enc2_from_raw(&exps, &raw, &mut out)
            } else {
                Bn254Groups::enc1_from_raw(&exps, &raw, &mut out)
            }
            .expect("encode");
            assert_eq!(out, want, "g2 = {g2}");
        }
    }
}
