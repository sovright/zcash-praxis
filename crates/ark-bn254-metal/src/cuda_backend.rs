//! CUDA (NVRTC + driver API, dynamically loaded) backend: `Fq12` Kangaroo, fixed-base comb,
//! square roots, bucket sums and trace chains.
//!
//! Every entry point returns `None` when the device cannot take the work, and the caller
//! then runs its CPU path. Shapes are checked before anything reaches the device, transfers
//! are waited for before their host buffers or results are used, and a panic inside the
//! dynamically loaded driver bindings (a missing symbol, say) is reported as `None` too.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use ark_ec::short_weierstrass::{Affine, Projective, SWCurveConfig};
use ark_ec::{AdditiveGroup, CurveGroup, PrimeGroup};
use ark_ff::{Field, One, PrimeField};
use bytemuck::Pod;
#[cfg(not(feature = "hip"))]
use cudarc::driver::sys::CUdevice_attribute;
#[cfg(not(feature = "hip"))]
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DeviceRepr, LaunchConfig,
    PushKernelArg,
};
#[cfg(not(feature = "hip"))]
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

// With `hip`, the same backend drives an AMD device through bindings of the same shape.
#[cfg(feature = "hip")]
use crate::hip::{
    DevicePtr, DeviceRepr, HipContext as CudaContext, HipFunction as CudaFunction,
    HipSlice as CudaSlice, HipStream as CudaStream, LaunchConfig, PushKernelArg,
};

use crate::fq_mont::{GpuKangarooDp, GpuKangarooJump, GpuKangarooParams, GpuKangarooWalker};

const KANGAROO_SRC: &str = concat!(
    include_str!("cuda/kangaroo.cu"),
    include_str!("cuda/comb.cu"),
    include_str!("cuda/sqrt.cu"),
    include_str!("cuda/enc.cu"),
    include_str!("cuda/msm.cu"),
    include_str!("cuda/ntt.cu"),
    include_str!("cuda/fold.cu"),
    include_str!("cuda/koshelev.cu")
);

/// A device table of `omega^k` for `k < n/2`, with its `(n, omega)`.
type TwiddleTable = (usize, [u64; 4], CudaSlice<u64>);

/// Device tables of a batched interpolation (see `CudaBackend::interp_plan`).
#[derive(Debug)]
pub(crate) struct InterpDev {
    k: usize,
    n_pts: usize,
    lstart: CudaSlice<u32>,
    mat: CudaSlice<u64>,
    /// One buffer of `k` elements per merge level.
    hl: Vec<CudaSlice<u64>>,
    hr: Vec<CudaSlice<u64>>,
    tw: CudaSlice<u64>,
    twi: CudaSlice<u64>,
}

impl Drop for InterpDev {
    fn drop(&mut self) {
        free_on_this_thread(&self.mat);
    }
}

/// A buffer of `len` `Fr` elements (each 4 `u64` Montgomery limbs) held on the device.
#[derive(Debug)]
pub(crate) struct DeviceFrBuf {
    buf: CudaSlice<u64>,
    len: usize,
}

impl Drop for DeviceFrBuf {
    fn drop(&mut self) {
        free_on_this_thread(&self.buf);
    }
}

/// Device tables for batched size-`u` row IFFT + `u^-1 * delta_inv[t]^j` coset scaling.
#[derive(Debug)]
pub(crate) struct CosetScaleDev {
    u: usize,
    n_pts: usize,
    log_u: u32,
    lo_shift: u32,
    lo_mask: u32,
    hi_len: u32,
    mu_inv_tw: CudaSlice<u64>,
    lo: CudaSlice<u64>,
    hi: CudaSlice<u64>,
}

impl Drop for CosetScaleDev {
    fn drop(&mut self) {
        free_on_this_thread(&self.mu_inv_tw);
    }
}

/// Source of polynomial coefficients for [`CudaBackend::fr_quotient`].
pub(crate) enum FrPolySrc<'a> {
    Host(&'a [u64]),
    Dev(&'a DeviceFrBuf),
}

impl FrPolySrc<'_> {
    fn elem_len(&self) -> Option<usize> {
        match self {
            Self::Host(s) => s.len().is_multiple_of(4).then_some(s.len() / 4),
            Self::Dev(d) => Some(d.len),
        }
    }
}

#[derive(Debug)]
pub(crate) struct CudaBackend {
    stream: Arc<CudaStream>,
    /// The stream of the decrypt row folds, which run beside the quotient's device work: on
    /// one stream, each copy or wait of a fold would queue behind that work. On HIP the
    /// default stream, as everything else.
    fold_stream: Arc<CudaStream>,
    kangaroo_fn: CudaFunction,
    /// Walkers per Kangaroo launch on this device.
    kangaroo_walkers: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    fq12_mul_fn: CudaFunction,
    block_dim: u32,
    comb_g1_fn: CudaFunction,
    comb_g2_fn: CudaFunction,
    compress_g1_fn: CudaFunction,
    compress_g2_fn: CudaFunction,
    normalize_g1_fn: CudaFunction,
    normalize_g2_fn: CudaFunction,
    g1_koshelev_encode_fn: CudaFunction,
    g2_koshelev_encode_fn: CudaFunction,
    table_extend_g1_fn: CudaFunction,
    table_extend_g2_fn: CudaFunction,
    table_affine_g1_fn: CudaFunction,
    table_affine_g2_fn: CudaFunction,
    comb: std::sync::Mutex<Option<CombTables>>,
    curve_consts: std::sync::Mutex<Option<CudaSlice<u64>>>,
    trace_keys_fn: CudaFunction,
    trace_fn: CudaFunction,
    bucket_g1_fn: CudaFunction,
    bucket_g2_fn: CudaFunction,
    msm_count_fn: CudaFunction,
    msm_scatter_fn: CudaFunction,
    window_part_g1_fn: CudaFunction,
    window_part_g2_fn: CudaFunction,
    window_merge_g1_fn: CudaFunction,
    window_merge_g2_fn: CudaFunction,
    g1_decompress_fn: CudaFunction,
    g2_decompress_fn: CudaFunction,
    g1_koshelev_decompress_fn: CudaFunction,
    g2_koshelev_decompress_fn: CudaFunction,
    g1_strip_sum_fn: CudaFunction,
    g1_strip_sum_masked_fn: CudaFunction,
    g2_strip_sum_fn: CudaFunction,
    fold_part_g1_fn: CudaFunction,
    fold_part_g2_fn: CudaFunction,
    fr_eval_strided_fn: CudaFunction,
    ntt_stage_fn: CudaFunction,
    ntt_bitrev_fn: CudaFunction,
    fr_scale_fn: CudaFunction,
    fr_fill_powers_fn: CudaFunction,
    fr_pad_copy_fn: CudaFunction,
    coset_bitrev_scale_fn: CudaFunction,
    fr_mul_sub_fn: CudaFunction,
    fr_sub_mul_fn: CudaFunction,
    fr_mul_add_per_fn: CudaFunction,
    fr_div_fn: CudaFunction,
    fr_any_fn: CudaFunction,
    interp_fns: [CudaFunction; 8],
    ntt_tw: std::sync::Mutex<Vec<TwiddleTable>>,
    pub(crate) device_name: String,
}

/// An MSM over the points a device call holds (see [`CudaBackend::planned_bucket_sums`]):
/// `sets * n` scalars of 4 limbs, the shape `(sets, c, n_win)` and the segment layout.
pub(crate) struct MsmRequest<'a> {
    pub(crate) scalars: &'a [u64],
    pub(crate) shape: (usize, u32, u32),
    pub(crate) layout: crate::MsmLayout<'a>,
}

/// What [`CudaBackend::planned_bucket_sums`] returns.
pub(crate) enum PlannedSums {
    /// Each window's `sum_b b * B_b` over its buckets `B_1 .. B_half` (Jacobian Montgomery
    /// limbs), windows in order, set after set.
    Windows(Vec<u64>),
    /// A segment hit an exceptional addition: every segment's sum (Jacobian Montgomery limbs)
    /// and status (non-zero: the host must sum that segment itself), and the entries.
    Segments {
        sums: Vec<u64>,
        status: Vec<u32>,
        idx: Vec<u32>,
    },
}

/// What a row fold brings back from the device (see `CudaBackend::fold_groups`).
pub(crate) struct FoldOutput {
    /// Partial Jacobian sums (Montgomery limbs), in group order.
    pub(crate) sums: Vec<u64>,
    /// One per partial sum. A nonzero status sends the whole group to the host.
    pub(crate) status: Vec<u32>,
    /// Partial sums per group after any device reduction.
    pub(crate) per_group: usize,
    /// The MSM over the same points, when one was asked for.
    pub(crate) msm: Option<PlannedSums>,
}

/// What the launches of a pass of trace chains do with the session's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TracePass {
    /// Stores every value: value `q` of chain `i` under index `i * lane + q`, over the
    /// `lane` values the pass may run for.
    Insert { lane: usize },
    /// Reports the stored indices each value may equal.
    Lookup,
}

/// Device buffers for a set of trace chains and their hash table (see `trace_keys` and
/// `trace_table` in cuda/kangaroo.cu): the chains' windows, which each launch advances in
/// place, the recurrence coefficients, the keys of a launch, the table, and what the last
/// lookup launch found in it.
#[derive(Debug)]
pub struct TraceSession {
    state: CudaSlice<u64>,
    coeffs: CudaSlice<u64>,
    /// The keys of the last launch, value by value across the chains.
    keys: CudaSlice<u64>,
    table: CudaSlice<u64>,
    hits: CudaSlice<u64>,
    /// The hit count and the status of the launches since it was last cleared.
    meta: CudaSlice<u32>,
    table_log2: u32,
    pass: TracePass,
    /// Values each chain has produced in this pass.
    done: usize,
    n: u32,
    steps: u32,
}

impl Drop for TraceSession {
    fn drop(&mut self) {
        free_on_this_thread(&self.state);
    }
}

/// Device-resident fixed-base comb tables (affine, Montgomery limbs).
#[derive(Debug)]
struct CombTables {
    w: u32,
    n_win: u32,
    g1: CudaSlice<u64>,
    g2: CudaSlice<u64>,
    one1: CudaSlice<u64>,
    one2: CudaSlice<u64>,
    /// `p - 2` and `(p - 1) / 2`, for the inversion and the sign of y in cuda/enc.cu.
    enc_consts: CudaSlice<u64>,
    /// Scalar and result buffers of the last G1 and G2 batch, reused while the size repeats.
    scratch: [Option<CombScratch>; 2],
}

/// Device buffers of one fixed-base batch of `n` scalars.
#[derive(Debug)]
struct CombScratch {
    n: usize,
    scalars: CudaSlice<u64>,
    /// The comb's Jacobian points.
    jac: CudaSlice<u64>,
    /// Their compressed encodings.
    enc: CudaSlice<u64>,
}

/// `pow[k * n_win + win] = 2^(w * win + k) * G` for `k < w`, affine: what `table_extend` in
/// cuda/enc.cu builds window `win` of a comb table from.
///
/// Serial, never on the rayon pool: the caller holds the table lock, and pool workers
/// waiting for that lock could not serve it.
fn comb_window_powers<P: SWCurveConfig>(w: usize, n_win: usize) -> Vec<Affine<P>> {
    let mut cur = Projective::<P>::generator();
    let mut doublings = Vec::with_capacity(w * n_win);
    for _ in 0..w * n_win {
        doublings.push(cur.into_affine());
        cur.double_in_place();
    }
    (0..w * n_win)
        .map(|i| doublings[(i % n_win) * w + i / n_win])
        .collect()
}

pub(crate) struct KangarooCudaSession {
    walkers: CudaSlice<u64>,
    jumps: CudaSlice<u64>,
    dps: CudaSlice<u64>,
    dp_count: CudaSlice<u32>,
    params: GpuKangarooParams,
}

impl Drop for KangarooCudaSession {
    fn drop(&mut self) {
        free_on_this_thread(&self.walkers);
    }
}

fn to_u64s<T: Pod>(v: &[T]) -> Vec<u64> {
    bytemuck::pod_collect_to_vec(v)
}

fn from_u64s<T: Pod>(v: &[u64]) -> Vec<T> {
    bytemuck::pod_collect_to_vec(v)
}

const fn words<T>() -> usize {
    std::mem::size_of::<T>() / 8
}

const _: () = assert!(std::mem::size_of::<GpuKangarooDp>().is_multiple_of(8));
const _: () = assert!(std::mem::size_of::<GpuKangarooWalker>().is_multiple_of(8));
const _: () = assert!(std::mem::size_of::<GpuKangarooJump>().is_multiple_of(8));

fn lock_or_clear_opt<T>(m: &std::sync::Mutex<Option<T>>) -> std::sync::MutexGuard<'_, Option<T>> {
    m.lock().unwrap_or_else(|e| {
        let mut g = e.into_inner();
        *g = None;
        g
    })
}

fn lock_or_clear_vec<T>(m: &std::sync::Mutex<Vec<T>>) -> std::sync::MutexGuard<'_, Vec<T>> {
    m.lock().unwrap_or_else(|e| {
        let mut g = e.into_inner();
        g.clear();
        g
    })
}

/// Threads per block for the Kangaroo, fixed-base comb and square-root kernels.
const BLOCK_DIM: u32 = 128;
/// Fewest Kangaroo walkers stepped per launch. A T4 steps 50 M a second at 2^12 walkers and
/// 55 to 60 M at any count from 2^13 up: with [`BLOCK_DIM`] threads per block, two blocks
/// for each of its 40 multiprocessors, which is the rule for every device (see
/// [`kangaroo_capacity`]).
#[cfg(not(feature = "hip"))]
const KANGAROO_WALKERS: usize = 1 << 12;
/// An RX 9070 XT keeps scaling to about 2^16 walkers (32 M steps/s at 2^12 walkers, 123 M at
/// 2^16, 134 M at 2^18).
#[cfg(feature = "hip")]
const KANGAROO_WALKERS: usize = 1 << 16;
/// Most Kangaroo walkers stepped per launch, whatever the device.
#[cfg(not(feature = "hip"))]
const KANGAROO_WALKERS_MAX: usize = 1 << 16;
/// Threads per block for the bucket-sum kernel.
const MSM_BLOCK_DIM: u32 = 64;
/// Points one device thread adds in a row fold.
const FOLD_STRIP: u32 = 64;
/// Window width of the device fixed-base comb tables: a point costs `ceil(255 / w)`
/// additions, 16 of them here, for tables of 32 MiB (G1) and 64 MiB (G2).
const COMB_W: usize = 16;
/// The width on a device with memory to spare: 13 additions, for tables of 416 MiB and
/// 832 MiB.
const COMB_W_WIDE: usize = 20;
/// Free device memory the wide tables ask for: themselves, 2 GiB more while the G2 table
/// is built, and room for the batches of whatever else uses the device.
const COMB_W_WIDE_FREE: usize = 6 << 30;
/// Values in a trace chain's window: the recurrence has order 12.
const TRACE_WINDOW: usize = 12;
/// Limbs of a window, and of the six coefficients.
const TRACE_WINDOW_WORDS: usize = 4 * TRACE_WINDOW;
const TRACE_COEFF_WORDS: usize = 4 * 6;
/// Matches a lookup launch keeps. A match needs a slot with the upper half of the key, so
/// beyond the one being searched for they are a handful in billions of values.
const TRACE_MAX_HITS: u32 = 1 << 14;
/// Slots (log2) of a bucket of the trace table: `TRACE_BUCKET` in cuda/kangaroo.cu.
const TRACE_BUCKET_LOG2: u32 = 3;
/// Threads per block of the table pass, which has a thread per key.
const TRACE_TABLE_BLOCK_DIM: u32 = 256;
/// Threads per block of the scalar-field kernels.
const FR_BLOCK_DIM: u32 = 256;
/// Elements one `fr_div` thread inverts together (`FR_DIV_CHUNK` in cuda/ntt.cu).
const FR_DIV_CHUNK: u32 = 32;
/// Entries of the low power table of `fr_scale` (see cuda/ntt.cu).
pub(crate) const FR_SCALE_LO: usize = 2048;
/// Slots per leaf of a batched interpolation (see cuda/ntt.cu).
const INTERP_LEAF: usize = 16;
/// Device twiddle tables kept between transforms.
const NTT_TWIDDLE_TABLES: usize = 16;
/// Points one `compress_*` thread normalizes together (`ENC_K` in cuda/enc.cu).
const ENC_CHUNK: u32 = 32;

/// Runs a device call, turning a panic in the driver bindings into `None`.
fn guarded<T>(f: impl FnOnce() -> Option<T>) -> Option<T> {
    catch_unwind(AssertUnwindSafe(f)).ok().flatten()
}

/// Makes the context of `buf` current on the calling thread, which is about to free device
/// memory. cudarc frees a buffer on the thread that drops it and, where the context is not
/// current, keeps the memory and records the failure for the next device call to report.
/// The AMD bindings select the device in each call.
fn free_on_this_thread<T>(buf: &CudaSlice<T>) {
    #[cfg(not(feature = "hip"))]
    let _ = buf.context().bind_to_thread();
    #[cfg(feature = "hip")]
    let _ = buf;
}

/// The compute capabilities (`major * 10 + minor`) the installed NVRTC compiles for, or
/// `None` when it cannot say (the query is newer than CUDA 11.1).
#[cfg(not(feature = "hip"))]
fn nvrtc_archs() -> Option<Vec<i32>> {
    use cudarc::nvrtc::sys;
    // A library without the two entry points panics in the loader.
    guarded(|| {
        let mut n = 0;
        // SAFETY: a valid out-pointer.
        let rc = unsafe { sys::nvrtcGetNumSupportedArchs(&mut n) };
        if rc != sys::nvrtcResult::NVRTC_SUCCESS {
            return None;
        }
        let mut archs = vec![0; usize::try_from(n).ok()?];
        // SAFETY: `archs` holds the `n` entries the call writes.
        let rc = unsafe { sys::nvrtcGetSupportedArchs(archs.as_mut_ptr()) };
        (rc == sys::nvrtcResult::NVRTC_SUCCESS).then_some(archs)
    })
}

/// The compute capability to compile for on a device of capability `device`: the newest the
/// compiler supports that is not newer than the device, because code built for an older
/// capability loads on a newer device but not the other way round. `None` when the compiler
/// no longer targets anything as old as the device. Without the compiler's list, the
/// device's own capability.
#[cfg(not(feature = "hip"))]
fn compile_arch(device: i32, supported: Option<&[i32]>) -> Option<i32> {
    match supported {
        Some(archs) => archs.iter().copied().filter(|&a| a <= device).max(),
        None => Some(device),
    }
}

/// Kangaroo walkers per launch for a device with `multiprocessors` of them: two blocks of
/// [`BLOCK_DIM`] walkers for each, within [`KANGAROO_WALKERS`] and [`KANGAROO_WALKERS_MAX`].
/// Without the count, the fewest.
#[cfg(not(feature = "hip"))]
fn kangaroo_capacity(multiprocessors: Option<i32>) -> usize {
    let blocks = multiprocessors
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    (2 * blocks * BLOCK_DIM as usize).clamp(KANGAROO_WALKERS, KANGAROO_WALKERS_MAX)
}

/// `len` as a kernel dimension.
fn dim(len: usize) -> Option<u32> {
    u32::try_from(len).ok()
}

impl CudaBackend {
    /// Returns `None` if the selected runtime or compiler is missing, no device
    /// is present, or the kernels fail to compile.
    pub(crate) fn try_init() -> Option<Self> {
        #[cfg(not(feature = "hip"))]
        {
            // cudarc's dynamic loader panics when a shared library or one of its symbols is
            // absent, so probe first and stay quiet on machines without CUDA, or with a
            // library of that name that is not the driver.
            // SAFETY: the probes only open the CUDA driver and NVRTC shared libraries and
            // look up one entry point in each; nothing is called.
            let libs_present = unsafe {
                cudarc::driver::sys::is_culib_present()
                    && cudarc::nvrtc::sys::is_culib_present()
                    && cudarc::driver::sys::culib()
                        .get::<unsafe extern "C" fn()>(b"cuInit\0")
                        .is_ok()
                    && cudarc::nvrtc::sys::culib()
                        .get::<unsafe extern "C" fn()>(b"nvrtcCreateProgram\0")
                        .is_ok()
            };
            if !libs_present {
                if std::env::var_os("PRAXIS_CUDA_DEBUG").is_some() {
                    eprintln!("praxis-cuda: CUDA driver or NVRTC library unavailable");
                }
                return None;
            }
        }
        // A library that lacks another expected symbol still panics inside cudarc.
        guarded(Self::init)
    }

    fn init() -> Option<Self> {
        // The first device the kernels can be built for and loaded on.
        #[cfg(not(feature = "hip"))]
        let (ctx, module) = {
            let debug_cuda = std::env::var_os("PRAXIS_CUDA_DEBUG").is_some();
            let devices = CudaContext::device_count()
                .inspect_err(|e| {
                    if debug_cuda {
                        eprintln!("praxis-cuda: device discovery failed: {e}");
                    }
                })
                .ok()?;
            if debug_cuda && devices == 0 {
                eprintln!("praxis-cuda: no devices found");
            }
            let devices = usize::try_from(devices).ok()?;
            let supported = nvrtc_archs();
            (0..devices).find_map(|ordinal| {
                let ctx = CudaContext::new(ordinal).ok()?;
                // The events cudarc creates per allocation to order streams only cost
                // driver calls here: a buffer is shared between streams only once the
                // stream that wrote it has been synchronized, and every call except the
                // async `trace_start`/`trace_continue` pipeline (which stays strictly on
                // `self.stream`) synchronizes its stream before returning.
                // SAFETY: as above.
                unsafe { ctx.disable_event_tracking() };
                // A thread waiting for the device sleeps instead of spinning, and leaves its
                // core to the host work beside it. A scheduling hint: a driver that refuses
                // it only costs host time.
                let _ = ctx.set_blocking_synchronize();
                let major = ctx
                    .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                    .ok()?;
                let minor = ctx
                    .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
                    .ok()?;
                let arch = compile_arch(major * 10 + minor, supported.as_deref())?;
                let opts = CompileOptions {
                    options: vec![format!("--gpu-architecture=compute_{arch}")],
                    ..Default::default()
                };
                let ptx = match compile_ptx_with_opts(KANGAROO_SRC, opts) {
                    Ok(ptx) => ptx,
                    Err(e) => {
                        if debug_cuda {
                            eprintln!("praxis-cuda: NVRTC compile failed on device {ordinal} (compute_{arch}): {e}");
                        }
                        return None;
                    }
                };
                let module = match ctx.load_module(ptx) {
                    Ok(m) => m,
                    Err(e) => {
                        if debug_cuda {
                            eprintln!("praxis-cuda: module load failed on device {ordinal} (compute_{arch}): {e}");
                        }
                        return None;
                    }
                };
                Some((ctx, module))
            })?
        };
        #[cfg(not(feature = "hip"))]
        let kangaroo_walkers = kangaroo_capacity(
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                .ok(),
        );
        #[cfg(feature = "hip")]
        let (ctx, module) = {
            let debug_hip = std::env::var_os("PRAXIS_CUDA_DEBUG").is_some();
            let devices = CudaContext::device_count()
                .inspect_err(|e| {
                    if debug_hip {
                        eprintln!("praxis-hip: device discovery failed: {e}");
                    }
                })
                .ok()?;
            if debug_hip && devices == 0 {
                eprintln!("praxis-hip: no devices found");
            }
            // Prefer the device with the most total VRAM (e.g. a discrete RX GPU over an iGPU),
            // falling back across all reported HIP devices if compilation fails.
            let mut candidates: Vec<(usize, usize, Arc<CudaContext>)> = (0..devices)
                .filter_map(|ordinal| {
                    let ctx = CudaContext::new(ordinal)
                        .inspect_err(|e| {
                            if debug_hip {
                                eprintln!("praxis-hip: cannot initialize device {ordinal}: {e}");
                            }
                        })
                        .ok()?;
                    let total_mem = ctx.mem_get_info().map(|(_, total)| total).unwrap_or(0);
                    Some((total_mem, ordinal, ctx))
                })
                .collect();
            candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            candidates.into_iter().find_map(|(_, ordinal, ctx)| {
                match ctx.compile(KANGAROO_SRC, &["-O3"]) {
                    Ok(module) => Some((ctx, module)),
                    Err(e) => {
                        if debug_hip {
                            eprintln!("praxis-hip: compile failed on device {ordinal}: {e}");
                        }
                        None
                    }
                }
            })?
        };
        #[cfg(feature = "hip")]
        let kangaroo_walkers = KANGAROO_WALKERS;
        let kangaroo_fn = module.load_function("kangaroo_step").ok()?;
        let fq12_mul_fn = module.load_function("fq12_mul_batch").ok()?;
        let device_name = ctx.name().unwrap_or_else(|_| "GPU device".into());
        #[cfg(not(feature = "hip"))]
        let fold_stream = ctx.new_stream().ok()?;
        #[cfg(feature = "hip")]
        let fold_stream = ctx.default_stream();
        Some(Self {
            stream: ctx.default_stream(),
            fold_stream,
            kangaroo_fn,
            kangaroo_walkers,
            fq12_mul_fn,
            block_dim: BLOCK_DIM,
            comb_g1_fn: module.load_function("comb_g1").ok()?,
            comb_g2_fn: module.load_function("comb_g2").ok()?,
            compress_g1_fn: module.load_function("compress_g1").ok()?,
            compress_g2_fn: module.load_function("compress_g2").ok()?,
            normalize_g1_fn: module.load_function("normalize_g1").ok()?,
            normalize_g2_fn: module.load_function("normalize_g2").ok()?,
            g1_koshelev_encode_fn: module.load_function("g1_koshelev_encode").ok()?,
            g2_koshelev_encode_fn: module.load_function("g2_koshelev_encode").ok()?,
            table_extend_g1_fn: module.load_function("table_extend_g1").ok()?,
            table_extend_g2_fn: module.load_function("table_extend_g2").ok()?,
            table_affine_g1_fn: module.load_function("table_affine_g1").ok()?,
            table_affine_g2_fn: module.load_function("table_affine_g2").ok()?,
            comb: std::sync::Mutex::new(None),
            curve_consts: std::sync::Mutex::new(None),
            trace_keys_fn: module.load_function("trace_keys").ok()?,
            trace_fn: module.load_function("trace_table").ok()?,
            bucket_g1_fn: module.load_function("bucket_sum_g1").ok()?,
            bucket_g2_fn: module.load_function("bucket_sum_g2").ok()?,
            msm_count_fn: module.load_function("msm_count").ok()?,
            msm_scatter_fn: module.load_function("msm_scatter").ok()?,
            window_part_g1_fn: module.load_function("window_part_g1").ok()?,
            window_part_g2_fn: module.load_function("window_part_g2").ok()?,
            window_merge_g1_fn: module.load_function("window_merge_g1").ok()?,
            window_merge_g2_fn: module.load_function("window_merge_g2").ok()?,
            g1_decompress_fn: module.load_function("g1_decompress").ok()?,
            g2_decompress_fn: module.load_function("g2_decompress").ok()?,
            g1_koshelev_decompress_fn: module.load_function("g1_koshelev_decompress").ok()?,
            g2_koshelev_decompress_fn: module.load_function("g2_koshelev_decompress").ok()?,
            g1_strip_sum_fn: module.load_function("strip_sum_g1").ok()?,
            g1_strip_sum_masked_fn: module.load_function("strip_sum_g1_masked").ok()?,
            g2_strip_sum_fn: module.load_function("strip_sum_g2").ok()?,
            fold_part_g1_fn: module.load_function("fold_part_g1").ok()?,
            fold_part_g2_fn: module.load_function("fold_part_g2").ok()?,
            fr_eval_strided_fn: module.load_function("fr_eval_strided").ok()?,
            ntt_stage_fn: module.load_function("fr_ntt_stage").ok()?,
            ntt_bitrev_fn: module.load_function("fr_bitrev").ok()?,
            fr_scale_fn: module.load_function("fr_scale").ok()?,
            fr_fill_powers_fn: module.load_function("fr_fill_powers").ok()?,
            fr_pad_copy_fn: module.load_function("fr_pad_copy").ok()?,
            coset_bitrev_scale_fn: module.load_function("coset_bitrev_scale").ok()?,
            fr_mul_sub_fn: module.load_function("fr_mul_sub").ok()?,
            fr_sub_mul_fn: module.load_function("fr_sub_mul").ok()?,
            fr_mul_add_per_fn: module.load_function("fr_mul_add_per").ok()?,
            fr_div_fn: module.load_function("fr_div").ok()?,
            fr_any_fn: module.load_function("fr_any").ok()?,
            interp_fns: [
                module.load_function("interp_leaf").ok()?,
                module.load_function("interp_expand").ok()?,
                module.load_function("interp_fwd").ok()?,
                module.load_function("interp_inv").ok()?,
                module.load_function("interp_merge").ok()?,
                module.load_function("interp_out").ok()?,
                module.load_function("s0_leaf").ok()?,
                module.load_function("s0_merge").ok()?,
            ],
            ntt_tw: std::sync::Mutex::new(Vec::new()),
            device_name,
        })
    }

    /// Runs device work on the calling thread, turning a panic in the driver bindings into
    /// `None`. The context is made current first: the work may free a cached buffer before
    /// its first device call (see `free_on_this_thread`).
    fn on_device<T>(&self, f: impl FnOnce() -> Option<T>) -> Option<T> {
        guarded(|| {
            #[cfg(not(feature = "hip"))]
            self.stream.context().bind_to_thread().ok()?;
            f()
        })
    }

    /// Copies `src` to a new device buffer and waits for the copy: the driver may return
    /// from an asynchronous copy before it has read `src`, which the caller is free to drop.
    fn upload<T: DeviceRepr>(&self, src: &[T]) -> Option<CudaSlice<T>> {
        Self::upload_on(&self.stream, src)
    }

    /// [`Self::upload`] on stream `s`.
    fn upload_on<T: DeviceRepr>(s: &Arc<CudaStream>, src: &[T]) -> Option<CudaSlice<T>> {
        let dst = s.clone_htod(src).ok()?;
        s.synchronize().ok()?;
        Some(dst)
    }

    /// Copies `src` over the whole of `dst` and waits for the copy.
    fn upload_into<T: DeviceRepr>(&self, src: &[T], dst: &mut CudaSlice<T>) -> Option<()> {
        if src.len() != dst.len() {
            return None;
        }
        self.stream.memcpy_htod(src, dst).ok()?;
        self.stream.synchronize().ok()
    }

    /// Copies a device buffer to the host after everything queued before it, and waits: the
    /// result is complete, and any failure of the queued work is reported, before it is used.
    fn download<T: DeviceRepr, S: DevicePtr<T>>(&self, src: &S) -> Option<Vec<T>> {
        Self::download_on(&self.stream, src)
    }

    /// [`Self::download`] on stream `s`.
    fn download_on<T: DeviceRepr, S: DevicePtr<T>>(s: &Arc<CudaStream>, src: &S) -> Option<Vec<T>> {
        let out = s.clone_dtoh(src).ok()?;
        if s.synchronize().is_err() {
            // The copy may still be writing to `out`; leaking it is the safe way out.
            std::mem::forget(out);
            return None;
        }
        Some(out)
    }

    /// The most Kangaroo walkers worth stepping at once on this device.
    pub(crate) fn kangaroo_walkers(&self) -> usize {
        self.kangaroo_walkers
    }

    pub(crate) fn create_kangaroo_session(
        &self,
        walkers: &[GpuKangarooWalker],
        jumps: &[GpuKangarooJump],
        params: GpuKangarooParams,
    ) -> Option<KangarooCudaSession> {
        // The kernel reads 32 jumps and `n_walkers` walkers.
        if jumps.len() != 32
            || params.n_walkers == 0
            || walkers.len() != params.n_walkers as usize
            || params.max_dps == 0
        {
            return None;
        }
        let dp_words = (params.max_dps as usize).checked_mul(words::<GpuKangarooDp>())?;
        self.on_device(|| {
            Some(KangarooCudaSession {
                walkers: self.upload(&to_u64s(walkers))?,
                jumps: self.upload(&to_u64s(jumps))?,
                dps: self.stream.alloc_zeros::<u64>(dp_words).ok()?,
                dp_count: self.stream.alloc_zeros::<u32>(1).ok()?,
                params,
            })
        })
    }

    pub(crate) fn step_kangaroo_session(
        &self,
        session: &mut KangarooCudaSession,
    ) -> Option<Vec<GpuKangarooDp>> {
        self.on_device(|| {
            let s = &self.stream;
            s.memset_zeros(&mut session.dp_count).ok()?;
            let p = session.params;
            let cfg = LaunchConfig {
                grid_dim: (p.n_walkers.div_ceil(self.block_dim), 1, 1),
                block_dim: (self.block_dim, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b = s.launch_builder(&self.kangaroo_fn);
            b.arg(&mut session.walkers)
                .arg(&session.jumps)
                .arg(&mut session.dps)
                .arg(&mut session.dp_count)
                .arg(&p.dp_mask)
                .arg(&p.n_walkers)
                .arg(&p.steps_per_dispatch)
                .arg(&p.max_dps);
            // SAFETY: argument types/order match `kangaroo_step` in cuda/kangaroo.cu and all
            // buffers are sized from `params`, checked in `create_kangaroo_session`.
            unsafe { b.launch(cfg) }.ok()?;
            // The kernel counts every distinguished point but stores at most `max_dps`.
            let count = self.download(&session.dp_count)?[0].min(p.max_dps) as usize;
            if count == 0 {
                return Some(Vec::new());
            }
            let raw = self.download(&session.dps.slice(0..count * words::<GpuKangarooDp>()))?;
            Some(from_u64s(&raw))
        })
    }

    pub(crate) fn read_walkers(
        &self,
        session: &mut KangarooCudaSession,
    ) -> Option<Vec<GpuKangarooWalker>> {
        self.on_device(|| Some(from_u64s(&self.download(&session.walkers)?)))
    }

    pub(crate) fn write_walkers(
        &self,
        session: &mut KangarooCudaSession,
        walkers: &[GpuKangarooWalker],
    ) -> bool {
        if walkers.len() != session.params.n_walkers as usize {
            return false;
        }
        self.on_device(|| self.upload_into(&to_u64s(walkers), &mut session.walkers))
            .is_some()
    }

    /// Builds `table[win * half + (mag - 1)] = mag * 2^(w * win) * G` (affine, `half =
    /// 2^(w - 1)`) on the device from the window powers `pow` (see `comb_window_powers`).
    fn comb_table(
        &self,
        pow: &[u64],
        (w, n_win): (usize, usize),
        one: &CudaSlice<u64>,
        consts: &CudaSlice<u64>,
        g2: bool,
    ) -> Option<CudaSlice<u64>> {
        let s = &self.stream;
        let field_words = if g2 { 8 } else { 4 };
        let half = 1usize << (w - 1);
        let total = n_win.checked_mul(half)?;
        let (n_win32, half32, total32) = (dim(n_win)?, dim(half)?, dim(total)?);
        if pow.len() != w * n_win * 2 * field_words {
            return None;
        }
        let (extend, affine) = if g2 {
            (&self.table_extend_g2_fn, &self.table_affine_g2_fn)
        } else {
            (&self.table_extend_g1_fn, &self.table_affine_g1_fn)
        };
        let bd = BLOCK_DIM;
        let cfg = |threads: u32| LaunchConfig {
            grid_dim: (threads.div_ceil(bd), 1, 1),
            block_dim: (bd, 1, 1),
            shared_mem_bytes: 0,
        };
        let d_pow = self.upload(pow)?;
        // SAFETY: every launch below reads only entries an earlier one wrote.
        let mut jac = unsafe { s.alloc::<u64>(total.checked_mul(3 * field_words)?) }.ok()?;
        // `m` entries of each window are filled; `m == 2^k` once the seed is in.
        let (mut m, mut k) = (0u32, 0u32);
        while m < half32 {
            let mut l = s.launch_builder(extend);
            l.arg(&mut jac)
                .arg(&d_pow)
                .arg(one)
                .arg(&n_win32)
                .arg(&half32)
                .arg(&m)
                .arg(&k);
            // SAFETY: matches `table_extend_g1`/`table_extend_g2` in cuda/enc.cu; `jac` holds
            // `n_win * half` points, `d_pow` holds `w * n_win`, and `k + 1 < w`.
            unsafe { l.launch(cfg(n_win32 * m.max(1))) }.ok()?;
            drop(l);
            if m == 0 {
                m = 1;
            } else {
                m *= 2;
                k += 1;
            }
        }
        // SAFETY: `table_affine` writes every one of the `total` points.
        let mut table = unsafe { s.alloc::<u64>(total.checked_mul(2 * field_words)?) }.ok()?;
        let mut l = s.launch_builder(affine);
        l.arg(&jac)
            .arg(one)
            .arg(consts)
            .arg(&mut table)
            .arg(&total32);
        // SAFETY: matches `table_affine_g1`/`table_affine_g2` in cuda/enc.cu; both buffers
        // hold `total` points.
        unsafe { l.launch(cfg(total32.div_ceil(ENC_CHUNK))) }.ok()?;
        drop(l);
        // `jac` and `d_pow` are freed on return: the kernels that read them must be done.
        s.synchronize().ok()?;
        Some(table)
    }

    /// The comb window for this device: the wide one where its tables fit comfortably.
    fn comb_window(&self) -> usize {
        match self.stream.context().mem_get_info() {
            Ok((free, _)) if free >= COMB_W_WIDE_FREE => COMB_W_WIDE,
            _ => COMB_W,
        }
    }

    fn build_comb_tables(&self, w: usize) -> Option<CombTables> {
        let n_win = 255_usize.div_ceil(w);
        let p1: Vec<u64> = comb_window_powers::<ark_bn254::g1::Config>(w, n_win)
            .iter()
            .flat_map(|p| [p.x.0.0, p.y.0.0])
            .flatten()
            .collect();
        let p2: Vec<u64> = comb_window_powers::<ark_bn254::g2::Config>(w, n_win)
            .iter()
            .flat_map(|p| [p.x.c0.0.0, p.x.c1.0.0, p.y.c0.0.0, p.y.c1.0.0])
            .flatten()
            .collect();
        let one = ark_bn254::Fq::one().0.0;
        let one1 = self.upload(&one)?;
        let one2 = self.upload(&[one, [0u64; 4]].concat())?;
        let enc_consts = self.upload(
            &[
                (-ark_bn254::Fq::from(2u64)).into_bigint().0,
                ark_bn254::Fq::MODULUS_MINUS_ONE_DIV_TWO.0,
            ]
            .concat(),
        )?;
        Some(CombTables {
            w: w as u32,
            n_win: n_win as u32,
            g1: self.comb_table(&p1, (w, n_win), &one1, &enc_consts, false)?,
            g2: self.comb_table(&p2, (w, n_win), &one2, &enc_consts, true)?,
            one1,
            one2,
            enc_consts,
            scratch: [None, None],
        })
    }

    fn comb_tables<'a>(&self, slot: &'a mut Option<CombTables>) -> Option<&'a mut CombTables> {
        if slot.is_none() {
            let w = self.comb_window();
            let built = self.build_comb_tables(w).or_else(|| {
                (w != COMB_W)
                    .then(|| self.build_comb_tables(COMB_W))
                    .flatten()
            })?;
            *slot = Some(built);
        }
        slot.as_mut()
    }

    /// Fixed-base comb on the device, normalized and compressed there: fills `out` with the
    /// arkworks compressed encoding of each `scalars[i] * G` as little-endian words (`4` for
    /// G1, `8` for G2). A slot with both flag bits set (the top two bits of its last word) is
    /// not an encoding: the device met an exceptional addition and the host computes that
    /// point. In Koshelev mode, retry the entire batch on an exceptional addition.
    pub(crate) fn comb_compressed(
        &self,
        scalars: &[u64],
        g2: bool,
        koshelev: bool,
        out: &mut Vec<u64>,
    ) -> Option<()> {
        if scalars.is_empty() || !scalars.len().is_multiple_of(4) {
            return None;
        }
        let n = scalars.len() / 4;
        if koshelev && !g2 && !n.is_multiple_of(3) {
            return None;
        }
        let n32 = dim(n)?;
        let words = if g2 { 8 } else { 4 };
        let out_words = n.checked_mul(words)?;
        self.on_device(|| {
            let mut guard = lock_or_clear_opt(&self.comb);
            let t = self.comb_tables(&mut guard)?;
            let s = &self.stream;
            let (f, compress, table, one) = if g2 {
                (&self.comb_g2_fn, &self.compress_g2_fn, &t.g2, &t.one2)
            } else {
                (&self.comb_g1_fn, &self.compress_g1_fn, &t.g1, &t.one1)
            };
            // Batches come in runs of one size; allocating and freeing device memory for
            // each would cost about as much as a small batch itself.
            let scratch = &mut t.scratch[g2 as usize];
            if scratch.as_ref().is_none_or(|sc| sc.n != n) {
                *scratch = None;
                *scratch = Some(CombScratch {
                    n,
                    // SAFETY: filled from `scalars` before the kernel reads it.
                    scalars: unsafe { s.alloc::<u64>(scalars.len()) }.ok()?,
                    // SAFETY: the comb writes every one of the `n` points.
                    jac: unsafe { s.alloc::<u64>(3 * out_words) }.ok()?,
                    // SAFETY: the compression writes every one of the `n` slots.
                    enc: unsafe { s.alloc::<u64>(out_words) }.ok()?,
                });
            }
            let sc = scratch.as_mut()?;
            self.upload_into(scalars, &mut sc.scalars)?;
            let bd = BLOCK_DIM;
            let cfg = LaunchConfig {
                grid_dim: (n32.div_ceil(bd), 1, 1),
                block_dim: (bd, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = s.launch_builder(f);
            l.arg(&sc.scalars)
                .arg(table)
                .arg(one)
                .arg(&mut sc.jac)
                .arg(&n32)
                .arg(&t.w)
                .arg(&t.n_win);
            // SAFETY: matches `comb_g1`/`comb_g2` in cuda/comb.cu; buffers sized for `n`.
            unsafe { l.launch(cfg) }.ok()?;
            drop(l);
            let cfg = LaunchConfig {
                grid_dim: (n32.div_ceil(ENC_CHUNK).div_ceil(bd), 1, 1),
                block_dim: (bd, 1, 1),
                shared_mem_bytes: 0,
            };
            if koshelev {
                let normalize = if g2 {
                    &self.normalize_g2_fn
                } else {
                    &self.normalize_g1_fn
                };
                let mut l = s.launch_builder(normalize);
                l.arg(&mut sc.jac).arg(one).arg(&t.enc_consts).arg(&n32);
                // SAFETY: normalize_* updates x and y in place for n points.
                unsafe { l.launch(cfg) }.ok()?;
                drop(l);
                let mut constants = lock_or_clear_opt(&self.curve_consts);
                let consts = self.curve_consts(&mut constants)?;
                let (encode, records) = if g2 {
                    (&self.g2_koshelev_encode_fn, n32)
                } else {
                    (&self.g1_koshelev_encode_fn, n32 / 3)
                };
                let mut l = s.launch_builder(encode);
                l.arg(&sc.jac).arg(consts).arg(&mut sc.enc).arg(&records);
                // SAFETY: block_batch_inv requires 128 threads. Each record consumes
                // three G1 points or one G2 point and fills the corresponding slots.
                unsafe {
                    l.launch(LaunchConfig {
                        grid_dim: (records.div_ceil(128), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .ok()?;
            } else {
                let mut l = s.launch_builder(compress);
                l.arg(&sc.jac)
                    .arg(one)
                    .arg(&t.enc_consts)
                    .arg(&mut sc.enc)
                    .arg(&n32);
                // SAFETY: matches compress_g1/compress_g2 in cuda/enc.cu, sized for n.
                unsafe { l.launch(cfg) }.ok()?;
            }
            out.resize(out_words, 0);
            s.memcpy_dtoh(&sc.enc, out.as_mut_slice()).ok()?;
            if s.synchronize().is_err() {
                // The copy may still be writing to `out`; leaking it is the safe way out.
                std::mem::forget(std::mem::take(out));
                return None;
            }
            // Both flags on the final word are reserved in either v5 format, even
            // for standard fallback records. Never send an exceptional result to the wire.
            if koshelev
                && out
                    .chunks_exact(if g2 { 8 } else { 12 })
                    .any(|r| r[r.len() - 1] >> 62 == 3)
            {
                return None;
            }
            Some(())
        })
    }

    /// Uploads the constants of the fold kernels on first use (layout in cuda/sqrt.cu and
    /// cuda/fold.cu).
    fn curve_consts<'a>(&self, slot: &'a mut Option<CudaSlice<u64>>) -> Option<&'a CudaSlice<u64>> {
        use ark_bn254::Fq;
        use ark_ff::{BigInteger, MontFp, PrimeField};
        if slot.is_none() {
            let b2 = <ark_bn254::g2::Config as ark_ec::short_weierstrass::SWCurveConfig>::COEFF_B;
            let three: Fq = MontFp!("3");
            let half = Fq::from(2u64).inverse()?;
            let mut e1 = Fq::MODULUS;
            e1.add_with_carry(&ark_ff::BigInt::<4>::from(1u64));
            e1.div2();
            e1.div2();
            let mut e3 = e1;
            e3.sub_with_borrow(&ark_ff::BigInt::<4>::from(1u64));
            // The limbs of `R mod p` read as an integer and put in Montgomery form: `R^2`.
            let r2 = Fq::from_bigint(Fq::one().0)?;
            let mut p_minus_2 = Fq::MODULUS;
            p_minus_2.sub_with_borrow(&ark_ff::BigInt::<4>::from(2u64));
            // ((p - 1) / 18 - 1) / 6 for inverse sixth roots in cuda/fold.cu.
            let inv_sixth_exp: [u64; 4] = [
                0xe67b_8f84_f3c8_44b7,
                0x9b7a_1651_f05f_de51,
                0x0d8e_f729_fc75_5885,
                0x0072_b4df_e0e6_62ab,
            ];
            let eta9 = Fq::from_bigint(ark_ff::BigInt([
                0xf814_a485_8404_5d1b,
                0x6c5b_bc0a_82ef_e67e,
                0xbd1b_1670_0b09_8668,
                0x1cdb_58ce_0c8d_774a,
            ]))?;
            let eta9_sq = Fq::from_bigint(ark_ff::BigInt([
                0xc76a_943b_e21e_5919,
                0x685a_d354_a538_4d15,
                0x5374_25ab_7226_92d3,
                0x1408_9413_642a_493f,
            ]))?;
            let zeta6_1 = Fq::from_bigint(ark_ff::BigInt([
                0xe4bd_44e5_607c_fd49,
                0xc28f_069f_bb96_6e3d,
                0x5e6d_d9e7_e0ac_ccb0,
                0x3064_4e72_e131_a029,
            ]))?;
            let zeta6_2 = Fq::from_bigint(ark_ff::BigInt([
                0xe4bd_44e5_607c_fd48,
                0xc28f_069f_bb96_6e3d,
                0x5e6d_d9e7_e0ac_ccb0,
                0x3064_4e72_e131_a029,
            ]))?;
            let c: Vec<u64> = [
                three.0.0,
                b2.c0.0.0,
                b2.c1.0.0,
                half.0.0,
                e1.0,
                e3.0,
                r2.0.0,
                Fq::MODULUS_MINUS_ONE_DIV_TWO.0,
                Fq::one().0.0,
                p_minus_2.0,
                inv_sixth_exp,
                eta9.0.0,
                eta9_sq.0.0,
                zeta6_1.0.0,
                zeta6_2.0.0,
                three.inverse()?.0.0,
            ]
            .concat();
            *slot = Some(self.upload(&c)?);
        }
        slot.as_ref()
    }

    /// Reduce long rows before downloading their partial sums. Keep short
    /// rows on the direct path to avoid a second launch.
    fn finish_fold(
        &self,
        sums: CudaSlice<u64>,
        status: CudaSlice<u32>,
        per_group: usize,
        g2: bool,
        msm: Option<PlannedSums>,
    ) -> Option<FoldOutput> {
        let s = &self.fold_stream;
        let point_words = if g2 { 24 } else { 12 };
        if per_group == 0
            || !status.len().is_multiple_of(per_group)
            || sums.len() != status.len().checked_mul(point_words)?
        {
            return None;
        }
        // Keep enough independent lanes for the device, while cutting the
        // download and the host additions by up to 16x on large rows.
        let (sums, status, per_group) = if per_group >= 256 {
            let parts = per_group.div_ceil(16);
            let count = (status.len() / per_group).checked_mul(parts)?;
            let (n, strips, width) = (dim(count)?, dim(per_group)?, dim(parts)?);
            let words = count.checked_mul(point_words)?;
            // SAFETY: fold_part writes every sum and status before the download.
            let mut out = unsafe { s.alloc::<u64>(words) }.ok()?;
            let mut bad = unsafe { s.alloc::<u32>(count) }.ok()?;
            let mut l = s.launch_builder(if g2 {
                &self.fold_part_g2_fn
            } else {
                &self.fold_part_g1_fn
            });
            l.arg(&sums)
                .arg(&status)
                .arg(&mut out)
                .arg(&mut bad)
                .arg(&n)
                .arg(&strips)
                .arg(&width);
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(MSM_BLOCK_DIM), 1, 1),
                block_dim: (MSM_BLOCK_DIM, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: fold_part_g1/g2 read per_group strips and write parts
            // Jacobians and statuses per row. Both buffers have that shape.
            unsafe { l.launch(cfg) }.ok()?;
            (out, bad, parts)
        } else {
            (sums, status, per_group)
        };
        Some(FoldOutput {
            sums: Self::download_on(s, &sums)?,
            status: Self::download_on(s, &status)?,
            per_group,
            msm,
        })
    }

    /// Row folds (see cuda/fold.cu): `slots` holds `groups * group_len` compressed points as
    /// little-endian words, `4` per G1 slot and `8` per G2 slot. The device decompresses and
    /// checks them and sums each group in strips. With an MSM request over the points in slot
    /// order it also runs that MSM (as [`Self::planned_bucket_sums`]) while it holds the
    /// points; it means nothing if any strip is rejected.
    pub(crate) fn fold_groups(
        &self,
        slots: &[u64],
        groups: usize,
        group_len: usize,
        g2: bool,
        msm: Option<MsmRequest<'_>>,
    ) -> Option<FoldOutput> {
        self.fold_groups_as(slots, groups, group_len, g2, false, msm)
    }

    pub(crate) fn fold_groups_as(
        &self,
        slots: &[u64],
        groups: usize,
        group_len: usize,
        g2: bool,
        koshelev: bool,
        msm: Option<MsmRequest<'_>>,
    ) -> Option<FoldOutput> {
        let fq = if g2 { 2 } else { 1 };
        let n = groups.checked_mul(group_len)?;
        if n == 0 || slots.len() != n.checked_mul(4 * fq)? || (koshelev && !g2) {
            return None;
        }
        let (n32, len32) = (dim(n)?, dim(group_len)?);
        let per_group = group_len.div_ceil(FOLD_STRIP as usize);
        let strips = groups.checked_mul(per_group)?;
        let strips32 = dim(strips)?;
        self.on_device(|| {
            let s = &self.fold_stream;
            let d_one = Self::upload_one(s, g2)?;
            let (pts, rejected) = if koshelev {
                self.decompress_koshelev_g2_on_device(s, slots, n32)?
            } else {
                self.decompress_on_device(s, slots, n32, g2)?
            };
            // SAFETY: the kernel writes every one of the `strips` sums and statuses.
            let mut out = unsafe { s.alloc::<u64>(strips.checked_mul(12 * fq)?) }.ok()?;
            // SAFETY: as above.
            let mut status = unsafe { s.alloc::<u32>(strips) }.ok()?;
            let cfg = LaunchConfig {
                grid_dim: (strips32.div_ceil(MSM_BLOCK_DIM), 1, 1),
                block_dim: (MSM_BLOCK_DIM, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = s.launch_builder(if g2 {
                &self.g2_strip_sum_fn
            } else {
                &self.g1_strip_sum_fn
            });
            l.arg(&pts)
                .arg(&rejected)
                .arg(&d_one)
                .arg(&mut out)
                .arg(&mut status)
                .arg(&n32)
                .arg(&len32)
                .arg(&FOLD_STRIP);
            // SAFETY: matches `strip_sum_g1`/`strip_sum_g2` in cuda/fold.cu: `n = groups *
            // group_len` points and statuses, one output per strip.
            unsafe { l.launch(cfg) }.ok()?;
            let msm = match msm {
                Some(m) => {
                    Some(self.planned_msm_on(s, &pts, &d_one, n, m.scalars, m.shape, m.layout, g2)?)
                }
                None => None,
            };
            self.finish_fold(out, status, per_group, g2, msm)
        })
    }

    /// Folds `groups` G1 rows encoded as active Koshelev 96-byte triples (`12` `u64` words each)
    /// with a 3-bit mask per triple (`masks[t]` selects points of triple `t`).
    pub(crate) fn fold_groups_koshelev_g1(
        &self,
        recs: &[u64],
        masks: &[u32],
        groups: usize,
        group_triples: usize,
    ) -> Option<FoldOutput> {
        let n_rec = groups.checked_mul(group_triples)?;
        if n_rec == 0 || recs.len() != n_rec.checked_mul(12)? || masks.len() != n_rec {
            return None;
        }
        let group_len = group_triples.checked_mul(3)?;
        let n_pts = n_rec.checked_mul(3)?;
        let (n_rec32, n_pts32, len32) = (dim(n_rec)?, dim(n_pts)?, dim(group_len)?);
        let per_group = group_len.div_ceil(FOLD_STRIP as usize);
        let strips = groups.checked_mul(per_group)?;
        let strips32 = dim(strips)?;
        self.on_device(|| {
            let s = &self.fold_stream;
            let d_one = Self::upload_one(s, false)?;
            let (pts, rejected) = self.decompress_koshelev_g1_on_device(s, recs, n_rec32)?;
            let d_masks = Self::upload_on(s, masks)?;
            // SAFETY: the kernel writes every one of the `strips` sums and statuses.
            let mut out = unsafe { s.alloc::<u64>(strips.checked_mul(12)?) }.ok()?;
            // SAFETY: as above.
            let mut status = unsafe { s.alloc::<u32>(strips) }.ok()?;
            let cfg = LaunchConfig {
                grid_dim: (strips32.div_ceil(MSM_BLOCK_DIM), 1, 1),
                block_dim: (MSM_BLOCK_DIM, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = s.launch_builder(&self.g1_strip_sum_masked_fn);
            l.arg(&pts)
                .arg(&rejected)
                .arg(&d_masks)
                .arg(&d_one)
                .arg(&mut out)
                .arg(&mut status)
                .arg(&n_pts32)
                .arg(&len32)
                .arg(&FOLD_STRIP);
            // SAFETY: matches `strip_sum_g1_masked` in cuda/fold.cu.
            unsafe { l.launch(cfg) }.ok()?;
            self.finish_fold(out, status, per_group, false, None)
        })
    }

    pub(crate) fn decompress_koshelev_g1(&self, recs: &[u64]) -> Option<(Vec<u64>, Vec<u32>)> {
        if recs.is_empty() || !recs.len().is_multiple_of(12) {
            return None;
        }
        let n_rec32 = dim(recs.len() / 12)?;
        self.on_device(|| {
            let s = &self.fold_stream;
            let (pts, status) = self.decompress_koshelev_g1_on_device(s, recs, n_rec32)?;
            Some((Self::download_on(s, &pts)?, Self::download_on(s, &status)?))
        })
    }

    pub(crate) fn decompress_koshelev_g2(&self, slots: &[u64]) -> Option<(Vec<u64>, Vec<u32>)> {
        if slots.is_empty() || !slots.len().is_multiple_of(8) {
            return None;
        }
        let n32 = dim(slots.len() / 8)?;
        self.on_device(|| {
            let s = &self.fold_stream;
            let (pts, status) = self.decompress_koshelev_g2_on_device(s, slots, n32)?;
            Some((Self::download_on(s, &pts)?, Self::download_on(s, &status)?))
        })
    }

    fn decompress_koshelev_g1_on_device(
        &self,
        s: &Arc<CudaStream>,
        recs: &[u64],
        n_rec: u32,
    ) -> Option<(CudaSlice<u64>, CudaSlice<u32>)> {
        let mut guard = lock_or_clear_opt(&self.curve_consts);
        let consts = self.curve_consts(&mut guard)?;
        let d_recs = Self::upload_on(s, recs)?;
        let n_pts = (n_rec as usize).checked_mul(3)?;
        // SAFETY: `g1_koshelev_decompress` writes all `3 * n_rec` points and statuses.
        let mut pts = unsafe { s.alloc::<u64>(n_pts.checked_mul(8)?) }.ok()?;
        let mut status = unsafe { s.alloc::<u32>(n_pts) }.ok()?;
        const KOSH_BLOCK: u32 = 128;
        let cfg = LaunchConfig {
            grid_dim: (n_rec.div_ceil(KOSH_BLOCK), 1, 1),
            block_dim: (KOSH_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = s.launch_builder(&self.g1_koshelev_decompress_fn);
        l.arg(&d_recs)
            .arg(consts)
            .arg(&mut pts)
            .arg(&mut status)
            .arg(&n_rec);
        // SAFETY: matches `g1_koshelev_decompress` in cuda/fold.cu.
        unsafe { l.launch(cfg) }.ok()?;
        Some((pts, status))
    }

    fn decompress_koshelev_g2_on_device(
        &self,
        s: &Arc<CudaStream>,
        slots: &[u64],
        n: u32,
    ) -> Option<(CudaSlice<u64>, CudaSlice<u32>)> {
        let mut guard = lock_or_clear_opt(&self.curve_consts);
        let consts = self.curve_consts(&mut guard)?;
        let d_slots = Self::upload_on(s, slots)?;
        // SAFETY: `g2_koshelev_decompress` writes all `n` points and statuses.
        let mut pts = unsafe { s.alloc::<u64>((n as usize).checked_mul(16)?) }.ok()?;
        let mut status = unsafe { s.alloc::<u32>(n as usize) }.ok()?;
        const KOSH_BLOCK: u32 = 128;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(KOSH_BLOCK), 1, 1),
            block_dim: (KOSH_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = s.launch_builder(&self.g2_koshelev_decompress_fn);
        l.arg(&d_slots)
            .arg(consts)
            .arg(&mut pts)
            .arg(&mut status)
            .arg(&n);
        // SAFETY: matches `g2_koshelev_decompress` in cuda/fold.cu.
        unsafe { l.launch(cfg) }.ok()?;
        Some((pts, status))
    }

    /// Decompresses `slots` (as for [`Self::fold_groups`]) on the device: affine Montgomery
    /// limbs, `8` words per G1 point and `16` per G2 point, and a status per point, non-zero
    /// for a slot that is anything other than a finite point with canonical coordinates on
    /// the curve.
    pub(crate) fn decompress(&self, slots: &[u64], g2: bool) -> Option<(Vec<u64>, Vec<u32>)> {
        let words = if g2 { 8 } else { 4 };
        let n = slots.len() / words;
        if n == 0 || slots.len() != n * words {
            return None;
        }
        let n32 = dim(n)?;
        self.on_device(|| {
            let s = &self.fold_stream;
            let (pts, status) = self.decompress_on_device(s, slots, n32, g2)?;
            Some((Self::download_on(s, &pts)?, Self::download_on(s, &status)?))
        })
    }

    /// Uploads the `n` compressed points of `slots` and queues their decompression on stream
    /// `s`: the points and statuses of [`Self::decompress`], left on the device.
    fn decompress_on_device(
        &self,
        s: &Arc<CudaStream>,
        slots: &[u64],
        n: u32,
        g2: bool,
    ) -> Option<(CudaSlice<u64>, CudaSlice<u32>)> {
        let fq = if g2 { 2 } else { 1 };
        let mut guard = lock_or_clear_opt(&self.curve_consts);
        let consts = self.curve_consts(&mut guard)?;
        let d_slots = Self::upload_on(s, slots)?;
        // SAFETY: the kernel writes every one of the `n` points and statuses.
        let mut pts = unsafe { s.alloc::<u64>((n as usize).checked_mul(8 * fq)?) }.ok()?;
        // SAFETY: as above.
        let mut status = unsafe { s.alloc::<u32>(n as usize) }.ok()?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(BLOCK_DIM), 1, 1),
            block_dim: (BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = s.launch_builder(if g2 {
            &self.g2_decompress_fn
        } else {
            &self.g1_decompress_fn
        });
        l.arg(&d_slots)
            .arg(consts)
            .arg(&mut pts)
            .arg(&mut status)
            .arg(&n);
        // SAFETY: matches `g1_decompress`/`g2_decompress` in cuda/fold.cu; buffers sized for
        // `n`, and `slots` holds `n` slots.
        unsafe { l.launch(cfg) }.ok()?;
        Some((pts, status))
    }

    /// The field's one in Montgomery form, as the point kernels take it.
    fn upload_one(s: &Arc<CudaStream>, g2: bool) -> Option<CudaSlice<u64>> {
        let one = ark_bn254::Fq::one().0.0;
        if g2 {
            Self::upload_on(s, &[one, [0u64; 4]].concat())
        } else {
            Self::upload_on(s, &one)
        }
    }

    /// Per-bucket point sums (see `bucket_sum_one` in cuda/msm.cu). `pts` holds affine
    /// Montgomery limbs (`8` words per G1 point, `16` per G2 point); bucket `b` sums the
    /// entries `idx[starts[b]..starts[b + 1]]`. Returns Jacobian limbs and a per-bucket
    /// status (non-zero: the host must recompute that bucket).
    pub(crate) fn bucket_sums(
        &self,
        pts: &[u64],
        idx: &[u32],
        starts: &[u32],
        g2: bool,
    ) -> Option<(Vec<u64>, Vec<u32>)> {
        if !pts.len().is_multiple_of(if g2 { 16 } else { 8 }) {
            return None;
        }
        self.on_device(|| {
            let d_one = Self::upload_one(&self.stream, g2)?;
            let d_pts = self.upload(pts)?;
            self.bucket_sums_of(&self.stream, &d_pts, &d_one, idx, starts, g2)
        })
    }

    /// [`Self::bucket_sums`] on stream `s` over points that are already on the device.
    fn bucket_sums_of(
        &self,
        s: &Arc<CudaStream>,
        d_pts: &CudaSlice<u64>,
        d_one: &CudaSlice<u64>,
        idx: &[u32],
        starts: &[u32],
        g2: bool,
    ) -> Option<(Vec<u64>, Vec<u32>)> {
        if starts.len() < 2 || idx.is_empty() {
            return None;
        }
        let d_idx = Self::upload_on(s, idx)?;
        let d_starts = Self::upload_on(s, starts)?;
        let (out, status) = self.bucket_sums_launch(s, d_pts, d_one, &d_idx, &d_starts, g2)?;
        Some((Self::download_on(s, &out)?, Self::download_on(s, &status)?))
    }

    /// Queues the bucket sums of [`Self::bucket_sums_of`] over entries and bucket starts
    /// already on the device, leaving the sums and statuses there.
    fn bucket_sums_launch(
        &self,
        s: &Arc<CudaStream>,
        d_pts: &CudaSlice<u64>,
        d_one: &CudaSlice<u64>,
        d_idx: &CudaSlice<u32>,
        d_starts: &CudaSlice<u32>,
        g2: bool,
    ) -> Option<(CudaSlice<u64>, CudaSlice<u32>)> {
        let nb = d_starts.len().checked_sub(1)?;
        if nb == 0 {
            return None;
        }
        let nb32 = dim(nb)?;
        let out_words = nb.checked_mul(if g2 { 24 } else { 12 })?;
        // SAFETY: the kernel writes every one of the `nb` outputs and statuses.
        let mut out = unsafe { s.alloc::<u64>(out_words) }.ok()?;
        // SAFETY: as above.
        let mut status = unsafe { s.alloc::<u32>(nb) }.ok()?;
        let bd = MSM_BLOCK_DIM;
        debug_assert!(
            !g2 || bd <= 64,
            "bucket_sum_g2 has __launch_bounds__(64, 1) on HIP"
        );
        let cfg = LaunchConfig {
            grid_dim: (nb32.div_ceil(bd), 1, 1),
            block_dim: (bd, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = s.launch_builder(if g2 {
            &self.bucket_g2_fn
        } else {
            &self.bucket_g1_fn
        });
        l.arg(d_pts)
            .arg(d_idx)
            .arg(d_starts)
            .arg(d_one)
            .arg(&mut out)
            .arg(&mut status)
            .arg(&nb32);
        // SAFETY: matches `bucket_sum_g1`/`bucket_sum_g2` in cuda/msm.cu; the starts are
        // non-decreasing and bounded by the entry count, and every entry indexes a point
        // (checked by the callers, or written by `msm_scatter` from such a layout).
        unsafe { l.launch(cfg) }.ok()?;
        Some((out, status))
    }

    /// Bucket sums of signed-window MSMs whose layout the device works out: `sets` vectors of
    /// `n` scalars (4 limbs each, `scalars[set * n + i]` for point `i` of `pts`, laid out as
    /// for [`Self::bucket_sums`]) in `n_win` windows of `c` bits, enough that the top
    /// window never carries out. The device counts the entries of each bucket and lays them
    /// out bucket after bucket, in the order of the counts (`[set][window][2^(c-1)]`, see
    /// `msm_count` in cuda/msm.cu). Given the counts, `layout` cuts that list into the
    /// segments to sum, as segment starts (as for [`Self::bucket_sums`]), and gives each
    /// bucket's first segment (one entry per bucket, then the segment count). The device sums
    /// the segments and then each window's buckets.
    pub(crate) fn planned_bucket_sums(
        &self,
        pts: &[u64],
        scalars: &[u64],
        (sets, c, n_win): (usize, u32, u32),
        layout: impl FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)>,
        g2: bool,
    ) -> Option<PlannedSums> {
        let n = pts.len() / if g2 { 16 } else { 8 };
        if pts.len() != n * if g2 { 16 } else { 8 } {
            return None;
        }
        self.on_device(|| {
            let s = &self.stream;
            let d_one = Self::upload_one(s, g2)?;
            let d_pts = Self::upload_on(s, pts)?;
            self.planned_msm_on(s, &d_pts, &d_one, n, scalars, (sets, c, n_win), layout, g2)
        })
    }

    /// [`Self::planned_bucket_sums`] on stream `s` over `n` points already on the device.
    #[allow(clippy::too_many_arguments)]
    fn planned_msm_on(
        &self,
        s: &Arc<CudaStream>,
        d_pts: &CudaSlice<u64>,
        d_one: &CudaSlice<u64>,
        n: usize,
        scalars: &[u64],
        (sets, c, n_win): (usize, u32, u32),
        layout: impl FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)>,
        g2: bool,
    ) -> Option<PlannedSums> {
        // Bit 31 of an entry is the sign.
        if n == 0
            || sets == 0
            || n_win == 0
            || n > 1 << 31
            || d_pts.len() < n * if g2 { 16 } else { 8 }
            || scalars.len() != n.checked_mul(sets)?.checked_mul(4)?
            || !(2..=16).contains(&c)
        {
            return None;
        }
        let max_bits = (c as usize).checked_mul(n_win as usize)?;
        if max_bits < 256 {
            let limit_bit = max_bits - 1;
            let limb = limit_bit / 64;
            let shift = limit_bit % 64;
            let bad = scalars
                .chunks_exact(4)
                .any(|s| s[limb + 1..].iter().any(|&w| w != 0) || (s[limb] >> shift) != 0);
            if bad {
                return None;
            }
        }
        let per_set = (n_win as usize).checked_mul(1 << (c - 1))?;
        let (n32, sets32, total32) = (dim(n)?, dim(sets)?, dim(n.checked_mul(sets)?)?);
        let buckets = per_set.checked_mul(sets)?;
        let d_scalars = Self::upload_on(s, scalars)?;
        let mut counts = s.alloc_zeros::<u32>(buckets).ok()?;
        let cfg = LaunchConfig {
            grid_dim: (total32.div_ceil(BLOCK_DIM), 1, 1),
            block_dim: (BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut l = s.launch_builder(&self.msm_count_fn);
        l.arg(&d_scalars)
            .arg(&mut counts)
            .arg(&n32)
            .arg(&sets32)
            .arg(&c)
            .arg(&n_win);
        // SAFETY: matches `msm_count` in cuda/msm.cu: `sets * n` scalars and
        // `sets * n_win * 2^(c-1)` counts.
        unsafe { l.launch(cfg) }.ok()?;
        let counts = Self::download_on(s, &counts)?;
        // Each bucket's first entry: what the buckets before it hold.
        let mut starts = Vec::with_capacity(buckets);
        let mut entries = 0u32;
        for &k in &counts {
            starts.push(entries);
            entries = entries.checked_add(k)?;
        }
        let windows = sets.checked_mul(n_win as usize)?;
        let point = if g2 { 24 } else { 12 };
        if entries == 0 {
            return Some(PlannedSums::Windows(vec![
                0u64;
                windows.checked_mul(point)?
            ]));
        }
        let (seg_starts, bucket_segs) = layout(&counts)?;
        // Every segment reads entries the scatter writes, and every bucket names segments
        // that exist.
        let ordered = |v: &[u32], last: u32| {
            v.first() == Some(&0) && v.last() == Some(&last) && v.windows(2).all(|w| w[0] <= w[1])
        };
        let segments = u32::try_from(seg_starts.len().checked_sub(1)?).ok()?;
        if !ordered(&seg_starts, entries)
            || bucket_segs.len() != buckets + 1
            || !ordered(&bucket_segs, segments)
        {
            return None;
        }
        let mut d_cursor = Self::upload_on(s, &starts)?;
        // SAFETY: `msm_scatter` writes every one of them: each bucket's range holds exactly
        // its count.
        let mut d_idx = unsafe { s.alloc::<u32>(entries as usize) }.ok()?;
        let mut l = s.launch_builder(&self.msm_scatter_fn);
        l.arg(&d_scalars)
            .arg(&mut d_cursor)
            .arg(&mut d_idx)
            .arg(&n32)
            .arg(&sets32)
            .arg(&c)
            .arg(&n_win);
        // SAFETY: matches `msm_scatter` in cuda/msm.cu; it repeats the digits `msm_count`
        // counted, so each cursor stays within its bucket's range of `d_idx`.
        unsafe { l.launch(cfg) }.ok()?;
        let d_segs = Self::upload_on(s, &seg_starts)?;
        let (sums, status) = self.bucket_sums_launch(s, d_pts, d_one, &d_idx, &d_segs, g2)?;
        let d_bucket_segs = Self::upload_on(s, &bucket_segs)?;
        // Each window's buckets in runs of up to 8, summed in parallel, then joined pairwise,
        // a level at a time, until one run per window is left.
        let (half, log_len) = (1u32 << (c - 1), (c - 1).min(3));
        let parts = half >> log_len;
        let runs = windows.checked_mul(parts as usize)?;
        let alloc = |n: usize| -> Option<(CudaSlice<u64>, CudaSlice<u64>, CudaSlice<u32>)> {
            let words = n.checked_mul(point)?;
            // SAFETY: a kernel writes every one of the runs' sums and statuses before they
            // are read.
            unsafe { Some((s.alloc(words).ok()?, s.alloc(words).ok()?, s.alloc(n).ok()?)) }
        };
        let (mut loc, mut run, mut st) = alloc(runs)?;
        let grid = |threads: u32| LaunchConfig {
            grid_dim: (threads.div_ceil(MSM_BLOCK_DIM), 1, 1),
            block_dim: (MSM_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        };
        let (windows32, runs32) = (dim(windows)?, dim(runs)?);
        let part = [&self.window_part_g1_fn, &self.window_part_g2_fn][g2 as usize];
        let mut l = s.launch_builder(part);
        l.arg(&sums)
            .arg(&status)
            .arg(&d_bucket_segs)
            .arg(&mut loc)
            .arg(&mut run)
            .arg(&mut st)
            .arg(&windows32)
            .arg(&half)
            .arg(&parts);
        // SAFETY: matches `window_part_g1`/`window_part_g2` in cuda/msm.cu: `bucket_segs`
        // holds `windows * half + 1` ordered segment indices, bounded by the segment count,
        // and `parts` divides `half`.
        unsafe { l.launch(grid(runs32)) }.ok()?;
        let (mut loc2, mut run2, mut st2) = alloc((runs / 2).max(1))?;
        let merge = [&self.window_merge_g1_fn, &self.window_merge_g2_fn][g2 as usize];
        let (mut width, mut shift) = (runs, log_len);
        // A window's runs are a power of two in number, so a pair never spans two windows.
        while width > windows {
            let pairs = dim(width / 2)?;
            let mut l = s.launch_builder(merge);
            l.arg(&loc)
                .arg(&run)
                .arg(&st)
                .arg(&mut loc2)
                .arg(&mut run2)
                .arg(&mut st2)
                .arg(&pairs)
                .arg(&shift);
            // SAFETY: matches `window_merge_g1`/`window_merge_g2` in cuda/msm.cu: it reads
            // `2 * pairs` runs, all written, and writes `pairs` into buffers of half as many.
            unsafe { l.launch(grid(pairs)) }.ok()?;
            std::mem::swap(&mut loc, &mut loc2);
            std::mem::swap(&mut run, &mut run2);
            std::mem::swap(&mut st, &mut st2);
            (width, shift) = (width / 2, shift + 1);
        }
        let window_status = Self::download_on(s, &st.slice(..windows))?;
        if window_status.iter().all(|&st| st == 0) {
            let out = loc.slice(..windows * point);
            return Some(PlannedSums::Windows(Self::download_on(s, &out)?));
        }
        Some(PlannedSums::Segments {
            sums: Self::download_on(s, &sums)?,
            status: Self::download_on(s, &status)?,
            idx: Self::download_on(s, &d_idx)?,
        })
    }

    /// Slots (log2) of the largest trace table the device's free memory has room for.
    pub(crate) fn trace_table_log2(&self) -> u32 {
        let free = self
            .on_device(|| self.stream.context().mem_get_info().ok())
            .map_or(0, |(free, _)| free);
        // Three quarters of what is free, in 8-byte slots.
        (free / 4 * 3 / 8).checked_ilog2().unwrap_or(0)
    }

    /// Allocates device buffers for `n` trace chains that advance `steps` values per launch,
    /// over an empty table of `2^table_log2` slots. `steps` must be a multiple of the window,
    /// which a launch then leaves in order.
    pub(crate) fn trace_session(
        &self,
        n: usize,
        steps: usize,
        table_log2: u32,
    ) -> Option<TraceSession> {
        // The kernel indexes `state[12 * i + j]` with `i < n` and reports `i * steps + q`.
        if n == 0 || steps == 0 || !steps.is_multiple_of(TRACE_WINDOW) {
            return None;
        }
        // The kernel addresses the table by buckets of `TRACE_BUCKET_LOG2` slots.
        if table_log2 < TRACE_BUCKET_LOG2 || table_log2 > self.trace_table_log2() {
            return None;
        }
        let (n32, steps32) = (dim(n)?, dim(steps)?);
        let state_words = n.checked_mul(TRACE_WINDOW_WORDS)?;
        // One table thread per key of a launch.
        let keys = n.checked_mul(steps)?;
        dim(keys.div_ceil(TRACE_TABLE_BLOCK_DIM as usize))?;
        self.on_device(|| {
            let s = &self.stream;
            Some(TraceSession {
                state: s.alloc_zeros::<u64>(state_words).ok()?,
                coeffs: s.alloc_zeros::<u64>(TRACE_COEFF_WORDS).ok()?,
                // SAFETY: a launch writes every key before the table pass reads it.
                keys: unsafe { s.alloc::<u64>(keys) }.ok()?,
                table: s.alloc_zeros::<u64>(1usize << table_log2).ok()?,
                hits: s.alloc_zeros::<u64>(2 * TRACE_MAX_HITS as usize).ok()?,
                meta: s.alloc_zeros::<u32>(2).ok()?,
                table_log2,
                pass: TracePass::Lookup,
                done: 0,
                n: n32,
                steps: steps32,
            })
        })
    }

    /// Uploads a window per chain and the six coefficients (Montgomery limbs), and queues the
    /// first launch of a pass. `state` and `coeffs` must hold exactly the session's values,
    /// and an insert pass must keep its indices `n * lane` below `u32::MAX`.
    pub(crate) fn trace_start(
        &self,
        sess: &mut TraceSession,
        state: &[u64],
        coeffs: &[u64],
        pass: TracePass,
    ) -> Option<()> {
        if let TracePass::Insert { lane } = pass {
            let indices = (sess.n as usize).checked_mul(lane)?;
            if indices >= u32::MAX as usize || lane < sess.steps as usize {
                return None;
            }
        }
        self.on_device(|| {
            self.upload_into(state, &mut sess.state)?;
            self.upload_into(coeffs, &mut sess.coeffs)?;
            self.stream.memset_zeros(&mut sess.meta).ok()
        })?;
        sess.pass = pass;
        sess.done = 0;
        self.trace_launch(sess)
    }

    /// Queues a launch that carries every chain on from where the last one left it. For a
    /// lookup pass the last launch's matches must have been read: this clears them.
    pub(crate) fn trace_continue(&self, sess: &mut TraceSession) -> Option<()> {
        match sess.pass {
            TracePass::Insert { lane } => {
                if sess.done + sess.steps as usize > lane {
                    return None;
                }
            }
            TracePass::Lookup => {
                self.on_device(|| self.stream.memset_zeros(&mut sess.meta).ok())?;
            }
        }
        self.trace_launch(sess)
    }

    fn trace_launch(&self, sess: &mut TraceSession) -> Option<()> {
        self.on_device(|| {
            debug_assert!(
                self.block_dim <= 128,
                "trace_keys has __launch_bounds__(128, 1) on HIP"
            );
            let cfg = LaunchConfig {
                grid_dim: (sess.n.div_ceil(self.block_dim), 1, 1),
                block_dim: (self.block_dim, 1, 1),
                shared_mem_bytes: 0,
            };
            let mask = (1u64 << (sess.table_log2 - TRACE_BUCKET_LOG2)) - 1;
            let (lookup, lane) = match sess.pass {
                TracePass::Insert { lane } => (0u32, lane as u64),
                TracePass::Lookup => (1u32, 0u64),
            };
            let done = sess.done as u64;
            let mut l = self.stream.launch_builder(&self.trace_keys_fn);
            l.arg(&mut sess.state)
                .arg(&sess.coeffs)
                .arg(&sess.n)
                .arg(&sess.steps)
                .arg(&mut sess.keys);
            // SAFETY: matches `trace_keys` in cuda/kangaroo.cu; `trace_session` sized the
            // windows and the keys for these `n` and `steps`.
            unsafe { l.launch(cfg) }.ok()?;
            let keys = sess.n as usize * sess.steps as usize;
            let cfg = LaunchConfig {
                grid_dim: (dim(keys.div_ceil(TRACE_TABLE_BLOCK_DIM as usize))?, 1, 1),
                block_dim: (TRACE_TABLE_BLOCK_DIM, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut l = self.stream.launch_builder(&self.trace_fn);
            l.arg(&sess.keys)
                .arg(&sess.n)
                .arg(&sess.steps)
                .arg(&mut sess.table)
                .arg(&mask)
                .arg(&lookup)
                .arg(&lane)
                .arg(&done)
                .arg(&mut sess.hits)
                .arg(&TRACE_MAX_HITS)
                .arg(&mut sess.meta);
            // SAFETY: matches `trace_table` in cuda/kangaroo.cu; the buffers were sized by
            // `trace_session` for these `n`, `steps`, `mask` and `TRACE_MAX_HITS`, and are
            // owned by the session, which outlives the queued kernel (`trace_wait` or
            // `trace_hits`, or the buffers' drop, waits for it).
            unsafe { l.launch(cfg) }.ok()?;
            Some(())
        })?;
        sess.done += sess.steps as usize;
        Some(())
    }

    /// Waits for the queued launches and reads `[matches, status]`. `None` when a launch met
    /// a run of full buckets too long to walk, which the table cannot recover from.
    fn trace_meta(&self, sess: &TraceSession) -> Option<u32> {
        let meta = self.download(&sess.meta)?;
        (meta[1] == 0).then_some(meta[0])
    }

    /// Waits for the queued launches of an insert pass. `None` when the table could not take
    /// every value.
    pub(crate) fn trace_wait(&self, sess: &TraceSession) -> Option<()> {
        self.on_device(|| self.trace_meta(sess).map(|_| ()))
    }

    /// Waits for the queued lookup launch and replaces `out` with its matches, as
    /// `(place, index)` pairs in no particular order: the value at `place = i * steps + q`,
    /// value `q` of chain `i` in this launch, may equal the one stored under `index`. `None`
    /// also when there were more matches than the session keeps.
    pub(crate) fn trace_hits(&self, sess: &TraceSession, out: &mut Vec<u64>) -> Option<()> {
        self.on_device(|| {
            let count = self.trace_meta(sess)?;
            if count > TRACE_MAX_HITS {
                return None;
            }
            out.clear();
            if count > 0 {
                out.extend(self.download(&sess.hits.slice(0..2 * count as usize))?);
            }
            Some(())
        })
    }

    #[cfg(test)]
    pub(crate) fn fq12_mul_batch(
        &self,
        a: &[crate::fq_mont::GpuFq12],
        b: &[crate::fq_mont::GpuFq12],
    ) -> Option<Vec<crate::fq_mont::GpuFq12>> {
        if a.len() != b.len() {
            return None;
        }
        let s = &self.stream;
        let n = dim(a.len())?;
        let da = self.upload(&to_u64s(a))?;
        let db = self.upload(&to_u64s(b))?;
        let mut out = s.alloc_zeros::<u64>(a.len() * 48).ok()?;
        let mut l = s.launch_builder(&self.fq12_mul_fn);
        l.arg(&da).arg(&db).arg(&mut out).arg(&n);
        // SAFETY: matches `fq12_mul_batch` signature; buffers hold `n` Fq12 values.
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(self.block_dim), 1, 1),
            block_dim: (self.block_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { l.launch(cfg) }.ok()?;
        Some(from_u64s(&self.download(&out)?))
    }

    /// One thread per element of `threads`, for the scalar-field kernels.
    fn fr_cfg(threads: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (threads.div_ceil(FR_BLOCK_DIM), 1, 1),
            block_dim: (FR_BLOCK_DIM, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Evaluate interleaved polynomials at each point. Inputs and output are
    /// Montgomery limbs, with one row of `stride` field elements per point.
    pub(crate) fn fr_eval_strided(
        &self,
        coeffs: &[u64],
        xs: &[u64],
        stride: usize,
    ) -> Option<Vec<u64>> {
        if !coeffs.len().is_multiple_of(4)
            || !xs.len().is_multiple_of(4)
            || xs.is_empty()
            || stride == 0
            || stride > coeffs.len() / 4
        {
            return None;
        }
        let len = dim(coeffs.len() / 4)?;
        let words = xs.len().checked_mul(stride)?;
        let n = dim(words / 4)?;
        let stride = dim(stride)?;
        self.on_device(|| {
            let s = &self.stream;
            let coeffs = self.upload(coeffs)?;
            let xs = self.upload(xs)?;
            // SAFETY: fr_eval_strided writes all n elements before the download.
            let mut out = unsafe { s.alloc::<u64>(words) }.ok()?;
            let mut l = s.launch_builder(&self.fr_eval_strided_fn);
            l.arg(&coeffs)
                .arg(&xs)
                .arg(&mut out)
                .arg(&len)
                .arg(&stride)
                .arg(&n);
            // SAFETY: matches fr_eval_strided in cuda/ntt.cu. Each lane starts
            // below len because stride <= len, and xs has n / stride points.
            unsafe { l.launch(Self::fr_cfg(n)) }.ok()?;
            self.download(&out)
        })
    }

    /// Queues the size-`n` transform of `work` (`n` elements, natural order) and returns the
    /// buffer its natural-order result is written to; `work` is overwritten. `tw` holds
    /// `omega^k` for `k < n/2`.
    fn queue_ntt(
        &self,
        work: &mut CudaSlice<u64>,
        tw: &CudaSlice<u64>,
        n: u32,
    ) -> Option<CudaSlice<u64>> {
        let s = &self.stream;
        let mut half = n / 2;
        while half >= 1 {
            let mut l = s.launch_builder(&self.ntt_stage_fn);
            l.arg(&mut *work).arg(tw).arg(&n).arg(&half);
            // SAFETY: matches `fr_ntt_stage` in cuda/ntt.cu; `work` holds `n` elements and
            // `tw` `n/2`.
            unsafe { l.launch(Self::fr_cfg(n / 2)) }.ok()?;
            half /= 2;
        }
        // SAFETY: `fr_bitrev` writes every element.
        let mut out = unsafe { s.alloc::<u64>(work.len()) }.ok()?;
        let log_n = n.trailing_zeros();
        let mut l = s.launch_builder(&self.ntt_bitrev_fn);
        l.arg(&*work).arg(&mut out).arg(&n).arg(&log_n);
        // SAFETY: matches `fr_bitrev` in cuda/ntt.cu; both buffers hold `n` elements.
        unsafe { l.launch(Self::fr_cfg(n)) }.ok()?;
        Some(out)
    }

    /// In-place natural-order NTT of `a` (`n` Fr elements as Montgomery limbs, `n` a power
    /// of two): `a[i] <- sum_j a[j] * omega^(i*j)`. `twiddles()` must return `omega^k` for
    /// `k < n/2`; it is called when the table for `(n, omega)` is not cached, without the
    /// cache's lock held, so it may run on the rayon pool. `a` is only written on success.
    pub(crate) fn fr_ntt(
        &self,
        a: &mut [u64],
        omega: [u64; 4],
        twiddles: impl FnOnce() -> Vec<u64>,
    ) -> Option<()> {
        let n = a.len() / 4;
        if !a.len().is_multiple_of(4) || n < 2 || !n.is_power_of_two() || n > 1 << 28 {
            return None;
        }
        let cached = |cache: &[TwiddleTable]| cache.iter().position(|e| e.0 == n && e.1 == omega);
        // Made with the lock released (the guard goes at the end of the first statement): a
        // pool worker that waits for the jobs of `twiddles()` may take up another NTT, which
        // would then wait for that lock forever.
        let have = cached(&lock_or_clear_vec(&self.ntt_tw)).is_some();
        let fresh = (!have).then(twiddles);
        let out = self.on_device(|| {
            let n32 = dim(n)?;
            // Held until the result is back: an evicted table must not be freed under the
            // kernels that read it.
            let mut cache = lock_or_clear_vec(&self.ntt_tw);
            let pos = match cached(&cache) {
                Some(pos) => pos,
                // Evicted since: the caller falls back to the CPU.
                None => {
                    let tw = fresh?;
                    if tw.len() != 2 * n {
                        return None;
                    }
                    let d_tw = self.upload(&tw)?;
                    if cache.len() >= NTT_TWIDDLE_TABLES {
                        cache.remove(0);
                    }
                    cache.push((n, omega, d_tw));
                    cache.len() - 1
                }
            };
            let mut d_a = self.upload(a)?;
            let d_out = self.queue_ntt(&mut d_a, &cache[pos].2, n32)?;
            self.download(&d_out)
        })?;
        a.copy_from_slice(&out);
        Some(())
    }

    /// `ho = (ax * bx - z0 * r) / z` with `ax = z0 * p1a + g * p0a` and
    /// `bx = z0 * p1b + g * p0b`, for `polys = [p1a, p1b, p0a, p0b, z0, r, z]` (coefficients
    /// as Montgomery limbs, at most `n` elements each; `n` a power of two with
    /// `deg(ax), deg(bx) < n` and `deg(ax * bx - z0 * r) < 2n`). `g` is given by its
    /// evaluations `pd` on the size-`n` domain, which repeat with period `pd.len() / 4` (a
    /// power of two). The quotient is computed from evaluations on a first coset and
    /// re-checked on a second, all on the device.
    ///
    /// `tws` holds `omega^k` and `omega^-k` for `k < n/2`. Each scale is a pair of power
    /// tables `(hi, lo)` with `hi[k] * lo[j]` the factor of element `FR_SCALE_LO * k + j`:
    /// `to1`/`to2` map coefficients onto the cosets, `from1` maps the first coset's inverse
    /// transform back (including `1/n`) and `plain_inv` is the constant `1/n`. `one` is the
    /// Montgomery one.
    ///
    /// Returns the `n` coefficients of `ho` (those past the true degree are zero exactly
    /// when the division is exact on the first coset), whether `z` vanished on the first
    /// coset, and whether `ax * bx - z0 * r - ho * z` is non-zero somewhere on the second.
    #[allow(clippy::type_complexity)]
    pub(crate) fn fr_quotient(
        &self,
        n: usize,
        polys: [FrPolySrc<'_>; 7],
        pd: &[u64],
        tw_tables: [(&[u64], &[u64]); 2],
        scales: [(&[u64], &[u64]); 4],
        one: &[u64; 4],
    ) -> Option<(Vec<u64>, bool, bool)> {
        let period = pd.len() / 4;
        let half = n / 2;
        if n < 2 * FR_SCALE_LO
            || !n.is_power_of_two()
            || n > 1 << 26
            || tw_tables
                .iter()
                .any(|(hi, lo)| hi.len() != 4 * (half / FR_SCALE_LO) || lo.len() != 4 * FR_SCALE_LO)
            || polys.iter().any(|p| p.elem_len().is_none_or(|len| len > n))
            || pd.len() != 4 * period
            || period == 0
            || !period.is_power_of_two()
            || period > n
            || scales
                .iter()
                .any(|(hi, lo)| hi.len() != 4 * (n / FR_SCALE_LO) || lo.len() != 4 * FR_SCALE_LO)
        {
            return None;
        }
        self.on_device(|| self.fr_quotient_checked(n, polys, pd, tw_tables, scales, one))
    }

    /// [`Self::fr_quotient`] once the shapes are checked.
    #[allow(clippy::type_complexity)]
    fn fr_quotient_checked(
        &self,
        n: usize,
        polys: [FrPolySrc<'_>; 7],
        pd: &[u64],
        [tw_t, twi_t]: [(&[u64], &[u64]); 2],
        [to1, from1, to2, plain_inv]: [(&[u64], &[u64]); 4],
        one: &[u64; 4],
    ) -> Option<(Vec<u64>, bool, bool)> {
        let s = &self.stream;
        let n32 = dim(n)?;
        let half32 = dim(n / 2)?;
        // Copy and zero-extend a device buffer of `in_len` Frs into a fresh `n`-element buffer.
        let pad_dev = |inp: &CudaSlice<u64>, in_len: usize| -> Option<CudaSlice<u64>> {
            let in32 = dim(in_len)?;
            // SAFETY: `fr_pad_copy` writes all `n` elements.
            let mut out = unsafe { s.alloc::<u64>(4 * n) }.ok()?;
            let mut l = s.launch_builder(&self.fr_pad_copy_fn);
            l.arg(inp).arg(&mut out).arg(&in32).arg(&n32);
            // SAFETY: matches `fr_pad_copy` in cuda/ntt.cu; `inp` has `in_len <= n` elements.
            unsafe { l.launch(Self::fr_cfg(n32)) }.ok()?;
            Some(out)
        };
        // A polynomial's coefficients, zero-extended to `n`.
        let padded = |src: &FrPolySrc<'_>| -> Option<CudaSlice<u64>> {
            match *src {
                FrPolySrc::Dev(d) => pad_dev(&d.buf, d.len),
                FrPolySrc::Host(v) => {
                    if v.len() == 4 * n {
                        return self.upload(v);
                    }
                    let mut d = s.alloc_zeros::<u64>(4 * n).ok()?;
                    if !v.is_empty() {
                        s.memcpy_htod(v, &mut d).ok()?;
                        s.synchronize().ok()?;
                    }
                    Some(d)
                }
            }
        };
        let tables = |(hi, lo): (&[u64], &[u64])| Some((self.upload(hi)?, self.upload(lo)?));
        let fill_tw = |(hi, lo): (&[u64], &[u64])| -> Option<CudaSlice<u64>> {
            let (d_hi, d_lo) = tables((hi, lo))?;
            // SAFETY: `fr_fill_powers` writes all `n / 2` elements.
            let mut out = unsafe { s.alloc::<u64>(2 * n) }.ok()?;
            let mut l = s.launch_builder(&self.fr_fill_powers_fn);
            l.arg(&mut out).arg(&d_hi).arg(&d_lo).arg(&half32);
            // SAFETY: matches `fr_fill_powers` in cuda/ntt.cu; tables cover `n / 2` elements.
            unsafe { l.launch(Self::fr_cfg(half32)) }.ok()?;
            Some(out)
        };
        let (d_tw, d_twi) = (fill_tw(tw_t)?, fill_tw(twi_t)?);
        let (t_to1, t_from1, t_to2) = (tables(to1)?, tables(from1)?, tables(to2)?);
        let t_plain_inv = tables(plain_inv)?;
        let d_one = self.upload(one)?;
        // out[i] = inp[i] * hi[i / FR_SCALE_LO] * lo[i % FR_SCALE_LO]
        let scaled = |inp: &CudaSlice<u64>,
                      (hi, lo): &(CudaSlice<u64>, CudaSlice<u64>)|
         -> Option<CudaSlice<u64>> {
            // SAFETY: `fr_scale` writes every element.
            let mut out = unsafe { s.alloc::<u64>(4 * n) }.ok()?;
            let mut l = s.launch_builder(&self.fr_scale_fn);
            l.arg(inp).arg(&mut out).arg(hi).arg(lo).arg(&n32);
            // SAFETY: matches `fr_scale` in cuda/ntt.cu; the tables cover `n` elements.
            unsafe { l.launch(Self::fr_cfg(n32)) }.ok()?;
            Some(out)
        };
        // The transform of `inp * scale`, leaving `inp` as it was.
        let on_coset = |inp: &CudaSlice<u64>,
                        scale: &(CudaSlice<u64>, CudaSlice<u64>)|
         -> Option<CudaSlice<u64>> {
            self.queue_ntt(&mut scaled(inp, scale)?, &d_tw, n32)
        };
        let d_pd = self.upload(pd)?;
        let mask = dim(pd.len() / 4)? - 1;
        let [p1a, p1b, p0a, p0b, z0, r, z] = polys;
        let d_z0 = padded(&z0)?;
        // ax = z0 * p1a + g * p0a and bx likewise, by cyclic products of size `n`.
        let (d_ax, d_bx) = {
            let e_z0 = self.queue_ntt(&mut pad_dev(&d_z0, n)?, &d_tw, n32)?;
            let product = |p1: &FrPolySrc<'_>, p0: &FrPolySrc<'_>| -> Option<CudaSlice<u64>> {
                let mut e = self.queue_ntt(&mut padded(p1)?, &d_tw, n32)?;
                let e_p0 = self.queue_ntt(&mut padded(p0)?, &d_tw, n32)?;
                let mut l = s.launch_builder(&self.fr_mul_add_per_fn);
                l.arg(&mut e)
                    .arg(&e_z0)
                    .arg(&e_p0)
                    .arg(&d_pd)
                    .arg(&n32)
                    .arg(&mask);
                // SAFETY: matches `fr_mul_add_per` in cuda/ntt.cu; the buffers hold `n`
                // elements and `pd` holds `mask + 1`.
                unsafe { l.launch(Self::fr_cfg(n32)) }.ok()?;
                drop(l);
                let raw = self.queue_ntt(&mut e, &d_twi, n32)?;
                scaled(&raw, &t_plain_inv)
            };
            (product(&p1a, &p0a)?, product(&p1b, &p0b)?)
        };
        let (d_r, d_z) = (padded(&r)?, padded(&z)?);

        // out = a * b - c * d
        let mul_sub = |a: &CudaSlice<u64>,
                       b: &CudaSlice<u64>,
                       c: &CudaSlice<u64>,
                       d: &CudaSlice<u64>|
         -> Option<CudaSlice<u64>> {
            // SAFETY: `fr_mul_sub` writes every element.
            let mut out = unsafe { s.alloc::<u64>(4 * n) }.ok()?;
            let mut l = s.launch_builder(&self.fr_mul_sub_fn);
            l.arg(a).arg(b).arg(c).arg(d).arg(&mut out).arg(&n32);
            // SAFETY: matches `fr_mul_sub` in cuda/ntt.cu; every buffer holds `n` elements.
            unsafe { l.launch(Self::fr_cfg(n32)) }.ok()?;
            Some(out)
        };
        // ax * bx - z0 * r on a coset.
        let numerator = |scale: &(CudaSlice<u64>, CudaSlice<u64>)| -> Option<CudaSlice<u64>> {
            let e_ax = on_coset(&d_ax, scale)?;
            let e_bx = on_coset(&d_bx, scale)?;
            let e_z0 = on_coset(&d_z0, scale)?;
            let e_r = on_coset(&d_r, scale)?;
            mul_sub(&e_ax, &e_bx, &e_z0, &e_r)
        };

        // First coset: num = (ax * bx - z0 * r) / z, then back to coefficients.
        let mut num = numerator(&t_to1)?;
        let mut z_zero = s.alloc_zeros::<u32>(1).ok()?;
        {
            let e_z = on_coset(&d_z, &t_to1)?;
            let mut l = s.launch_builder(&self.fr_div_fn);
            l.arg(&mut num)
                .arg(&e_z)
                .arg(&d_one)
                .arg(&mut z_zero)
                .arg(&n32);
            // SAFETY: matches `fr_div` in cuda/ntt.cu; `n` is a multiple of its chunk.
            unsafe { l.launch(Self::fr_cfg(n32 / FR_DIV_CHUNK)) }.ok()?;
        }
        let d_ho = scaled(&self.queue_ntt(&mut num, &d_twi, n32)?, &t_from1)?;
        drop(num);
        let ho = self.download(&d_ho)?;

        // Second coset: ax * bx - z0 * r - ho * z must vanish.
        let mut diff = numerator(&t_to2)?;
        let mut nonzero = s.alloc_zeros::<u32>(1).ok()?;
        {
            let e_ho = on_coset(&d_ho, &t_to2)?;
            let e_z = on_coset(&d_z, &t_to2)?;
            let mut l = s.launch_builder(&self.fr_sub_mul_fn);
            l.arg(&mut diff).arg(&e_ho).arg(&e_z).arg(&n32);
            // SAFETY: matches `fr_sub_mul` in cuda/ntt.cu; every buffer holds `n` elements.
            unsafe { l.launch(Self::fr_cfg(n32)) }.ok()?;
            drop(l);
            let mut l = s.launch_builder(&self.fr_any_fn);
            l.arg(&diff).arg(&mut nonzero).arg(&n32);
            // SAFETY: matches `fr_any` in cuda/ntt.cu.
            unsafe { l.launch(Self::fr_cfg(n32)) }.ok()?;
        }
        let z_zero = self.download(&z_zero)?[0] != 0;
        let nonzero = self.download(&nonzero)?[0] != 0;
        Some((ho, z_zero, nonzero))
    }

    /// Uploads a batched-interpolation plan (see cuda/ntt.cu): `k` slots per slice, leaf `l`
    /// covering points `lstart[l]..lstart[l + 1]` with a 16x16 matrix in `mat`, and per
    /// merge level `k` elements of bit-reversed, `1/n`-scaled child-root NTTs in `hl`/`hr`.
    pub(crate) fn interp_plan(
        &self,
        k: usize,
        lstart: &[u32],
        [mat, hl, hr, tw, twi]: [&[u64]; 5],
    ) -> Option<InterpDev> {
        if !k.is_power_of_two() || !(2 * INTERP_LEAF..=1 << 28).contains(&k) {
            return None;
        }
        let leaves = k / INTERP_LEAF;
        let levels = leaves.trailing_zeros() as usize;
        let n_pts = *lstart.last()? as usize;
        if lstart.len() != leaves + 1
            || lstart[0] != 0
            || lstart
                .windows(2)
                .any(|w| w[1] < w[0] || (w[1] - w[0]) as usize > INTERP_LEAF)
            || mat.len() != k * INTERP_LEAF * 4
            || hl.len() != levels * k * 4
            || hr.len() != hl.len()
            || tw.len() != k * 2
            || twi.len() != k * 2
        {
            return None;
        }
        self.on_device(|| {
            let per_level = |h: &[u64]| -> Option<Vec<CudaSlice<u64>>> {
                h.chunks_exact(k * 4).map(|c| self.upload(c)).collect()
            };
            Some(InterpDev {
                k,
                n_pts,
                lstart: self.upload(lstart)?,
                mat: self.upload(mat)?,
                hl: per_level(hl)?,
                hr: per_level(hr)?,
                tw: self.upload(tw)?,
                twi: self.upload(twi)?,
            })
        })
    }

    /// `vals[t*u + s]` holds the weight of point `t` in slice `s`; on success it holds
    /// coefficient `t` of slice `s`'s interpolant. `vals` is only written on success.
    /// Runs the interpolation tree on `d_v` (`plan.n_pts * u` Frs) in place on `self.stream`.
    fn interp_in_place_on_device(
        &self,
        plan: &InterpDev,
        d_v: &mut CudaSlice<u64>,
        u: usize,
    ) -> Option<()> {
        let s = &self.stream;
        let k = plan.k;
        let total = u.checked_mul(k)?;
        // SAFETY: `interp_leaf` writes all of `d_b`.
        let mut d_b = unsafe { s.alloc::<u64>(total * 4) }.ok()?;
        // SAFETY: `interp_expand` writes all of `d_a` before each level reads it.
        let mut d_a = unsafe { s.alloc::<u64>(total * 8) }.ok()?;
        let (total32, u32_, k32) = (dim(total)?, dim(u)?, dim(k)?);
        let [leaf, expand, fwd, inv, merge, out, _, _] = &self.interp_fns;
        let mut l = s.launch_builder(leaf);
        l.arg(&*d_v)
            .arg(&plan.mat)
            .arg(&plan.lstart)
            .arg(&mut d_b)
            .arg(&total32)
            .arg(&u32_)
            .arg(&k32);
        // SAFETY: matches `interp_leaf` in cuda/ntt.cu; buffer sizes checked by caller and
        // the leaf ranges when the plan was made.
        unsafe { l.launch(Self::fr_cfg(total32)) }.ok()?;
        drop(l);
        let mut n = 2 * INTERP_LEAF as u32;
        for (hl, hr) in plan.hl.iter().zip(&plan.hr) {
            let h = n / 2;
            let stride = k32 / n;
            let mut l = s.launch_builder(expand);
            l.arg(&d_b)
                .arg(&mut d_a)
                .arg(&plan.tw)
                .arg(&total32)
                .arg(&h)
                .arg(&stride);
            // SAFETY: matches `interp_expand`; `d_a` holds `2 * total` elements.
            unsafe { l.launch(Self::fr_cfg(total32)) }.ok()?;
            drop(l);
            let mut half = h / 2;
            while half >= 1 {
                let stride = k32 / (2 * half);
                let mut l = s.launch_builder(fwd);
                l.arg(&mut d_a)
                    .arg(&plan.tw)
                    .arg(&total32)
                    .arg(&half)
                    .arg(&stride);
                // SAFETY: matches `interp_fwd`; `d_a` holds `2 * total` elements
                // (`total` pairs).
                unsafe { l.launch(Self::fr_cfg(total32)) }.ok()?;
                half /= 2;
            }
            let mut l = s.launch_builder(merge);
            l.arg(&d_a)
                .arg(hl)
                .arg(hr)
                .arg(&mut d_b)
                .arg(&total32)
                .arg(&n)
                .arg(&k32);
            // SAFETY: matches `interp_merge`; `hl`/`hr` hold `k` elements each.
            unsafe { l.launch(Self::fr_cfg(total32)) }.ok()?;
            drop(l);
            let pairs = total32 / 2;
            let mut half = 1u32;
            while half < n {
                let stride = k32 / (2 * half);
                let mut l = s.launch_builder(inv);
                l.arg(&mut d_b)
                    .arg(&plan.twi)
                    .arg(&pairs)
                    .arg(&half)
                    .arg(&stride);
                // SAFETY: matches `interp_inv`; `d_b` holds `total` elements.
                unsafe { l.launch(Self::fr_cfg(pairs)) }.ok()?;
                half *= 2;
            }
            n *= 2;
        }
        let n_out = dim(plan.n_pts * u)?;
        let mut l = s.launch_builder(out);
        l.arg(&d_b).arg(d_v).arg(&n_out).arg(&u32_).arg(&k32);
        // SAFETY: matches `interp_out`; `d_v` holds `n_pts * u` elements and `n_pts <= k`.
        unsafe { l.launch(Self::fr_cfg(n_out)) }.ok()?;
        Some(())
    }

    pub(crate) fn interp(&self, plan: &InterpDev, vals: &mut [u64], u: usize) -> Option<()> {
        let k = plan.k;
        let total = u.checked_mul(k)?;
        if u == 0 || plan.n_pts.checked_mul(u * 4)? != vals.len() || total >= 1 << 30 {
            return None;
        }
        let out = self.on_device(|| {
            let mut d_v = self.upload(vals)?;
            self.interp_in_place_on_device(plan, &mut d_v, u)?;
            self.download(&d_v)
        })?;
        vals.copy_from_slice(&out);
        Some(())
    }

    /// Uploads reusable tables for batched size-`u` gate-coset IFFT + `delta_inv^j` scaling.
    pub(crate) fn coset_scale_plan(
        &self,
        u: usize,
        n_pts: usize,
        mu_inv_tw: &[u64],
        lo: &[u64],
        hi: &[u64],
    ) -> Option<CosetScaleDev> {
        if !u.is_power_of_two() || u < 2 || n_pts == 0 || mu_inv_tw.len() != u * 2 {
            return None;
        }
        let log_u = u.trailing_zeros();
        let lo_shift = log_u / 2;
        let lo_len = 1usize << lo_shift;
        let hi_len = u >> lo_shift;
        if lo.len() != n_pts.checked_mul(lo_len)?.checked_mul(4)?
            || hi.len() != n_pts.checked_mul(hi_len)?.checked_mul(4)?
        {
            return None;
        }
        let hi_len32 = dim(hi_len)?;
        self.on_device(|| {
            Some(CosetScaleDev {
                u,
                n_pts,
                log_u,
                lo_shift,
                lo_mask: (lo_len - 1) as u32,
                hi_len: hi_len32,
                mu_inv_tw: self.upload(mu_inv_tw)?,
                lo: self.upload(lo)?,
                hi: self.upload(hi)?,
            })
        })
    }

    /// Runs the per-row size-`u` inverse DFT + `u^-1 * delta_inv^j` scaling and the batched
    /// interpolation on the device, keeping the resulting `n_pts * u` polynomial coefficients
    /// resident on the device and optionally downloading them to the host.
    pub(crate) fn interp_coset_dev(
        &self,
        plan: &InterpDev,
        coset: &CosetScaleDev,
        vals: &[u64],
        download_host: bool,
    ) -> Option<(DeviceFrBuf, Option<Vec<u64>>)> {
        let u = coset.u;
        let n_pts = plan.n_pts;
        let elem_len = n_pts.checked_mul(u)?;
        let total = u.checked_mul(plan.k)?;
        if n_pts != coset.n_pts || vals.len() != elem_len.checked_mul(4)? || total >= 1 << 30 {
            return None;
        }
        let (elem32, u32_, pairs32) = (dim(elem_len)?, dim(u)?, dim(elem_len / 2)?);
        self.on_device(|| {
            let s = &self.stream;
            let mut d_v = self.upload(vals)?;
            let fwd = &self.interp_fns[2];
            let mut half = u32_ / 2;
            while half >= 1 {
                let stride = u32_ / (2 * half);
                let mut l = s.launch_builder(fwd);
                l.arg(&mut d_v)
                    .arg(&coset.mu_inv_tw)
                    .arg(&pairs32)
                    .arg(&half)
                    .arg(&stride);
                // SAFETY: matches `interp_fwd` on `n_pts` contiguous blocks of size `u`.
                unsafe { l.launch(Self::fr_cfg(pairs32)) }.ok()?;
                half /= 2;
            }
            {
                let mut l = s.launch_builder(&self.coset_bitrev_scale_fn);
                l.arg(&mut d_v)
                    .arg(&coset.lo)
                    .arg(&coset.hi)
                    .arg(&elem32)
                    .arg(&u32_)
                    .arg(&coset.log_u)
                    .arg(&coset.lo_shift)
                    .arg(&coset.lo_mask)
                    .arg(&coset.hi_len);
                // SAFETY: matches `coset_bitrev_scale` in cuda/ntt.cu; sizes checked above.
                unsafe { l.launch(Self::fr_cfg(elem32)) }.ok()?;
            }
            self.interp_in_place_on_device(plan, &mut d_v, u)?;
            let host = if download_host {
                Some(self.download(&d_v)?)
            } else {
                s.synchronize().ok()?;
                None
            };
            Some((
                DeviceFrBuf {
                    buf: d_v,
                    len: elem_len,
                },
                host,
            ))
        })
    }

    /// Computes both interpolants `sum_i w[i] * prod_{j != i} (X - xs[j])` for `wa` and `wb`
    /// in a single batched subproduct-tree pass on the device. Every leaf holds at most 15
    /// points in 16 slots so no polynomial wraps modulo `n` at any merge level `n = 32..=k`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn interp_pair(
        &self,
        xs: &[u64],
        wa: &[u64],
        wb: &[u64],
        k: usize,
        tw: &[u64],
        twi: &[u64],
        consts: &[u64],
    ) -> Option<(Vec<u64>, Vec<u64>)> {
        let n_pts = xs.len() / 4;
        if !xs.len().is_multiple_of(4)
            || n_pts == 0
            || wa.len() != xs.len()
            || wb.len() != xs.len()
            || !k.is_power_of_two()
            || !(2 * INTERP_LEAF..=1 << 24).contains(&k)
        {
            return None;
        }
        let leaves = k / INTERP_LEAF;
        let log_leaves = leaves.trailing_zeros();
        let levels = log_leaves as usize;
        if n_pts > leaves * (INTERP_LEAF - 1)
            || n_pts.div_ceil(leaves) > INTERP_LEAF - 1
            || tw.len() != k * 2
            || twi.len() != k * 2
            || consts.len() != (levels + 1) * 4
        {
            return None;
        }
        let total = 3usize.checked_mul(k)?;
        let (n_pts32, leaves32, k32, total32) = (dim(n_pts)?, dim(leaves)?, dim(k)?, dim(total)?);
        self.on_device(|| {
            let s = &self.stream;
            let d_xs = self.upload(xs)?;
            let d_wa = self.upload(wa)?;
            let d_wb = self.upload(wb)?;
            let d_tw = self.upload(tw)?;
            let d_twi = self.upload(twi)?;
            let d_consts = self.upload(consts)?;
            // SAFETY: `s0_leaf` writes all `3 * k` slots of `d_b`.
            let mut d_b = unsafe { s.alloc::<u64>(total * 4) }.ok()?;
            // SAFETY: `interp_expand` writes all `6 * k` slots of `d_a` before each level.
            let mut d_a = unsafe { s.alloc::<u64>(total * 8) }.ok()?;
            let [_, expand, fwd, inv, _, _, s0_leaf, s0_merge] = &self.interp_fns;
            let mut l = s.launch_builder(s0_leaf);
            l.arg(&d_xs)
                .arg(&d_wa)
                .arg(&d_wb)
                .arg(&mut d_b)
                .arg(&d_consts)
                .arg(&n_pts32)
                .arg(&leaves32)
                .arg(&log_leaves)
                .arg(&k32);
            // SAFETY: matches `s0_leaf` in cuda/ntt.cu; buffer lengths checked above.
            unsafe { l.launch(Self::fr_cfg(leaves32)) }.ok()?;
            drop(l);
            let mut n = 2 * INTERP_LEAF as u32;
            for lvl in 0..levels {
                let h = n / 2;
                let stride = k32 / n;
                let mut l = s.launch_builder(expand);
                l.arg(&d_b)
                    .arg(&mut d_a)
                    .arg(&d_tw)
                    .arg(&total32)
                    .arg(&h)
                    .arg(&stride);
                // SAFETY: matches `interp_expand`; `d_a` holds `2 * total` elements.
                unsafe { l.launch(Self::fr_cfg(total32)) }.ok()?;
                drop(l);
                let mut half = h / 2;
                while half >= 1 {
                    let stride = k32 / (2 * half);
                    let mut l = s.launch_builder(fwd);
                    l.arg(&mut d_a)
                        .arg(&d_tw)
                        .arg(&total32)
                        .arg(&half)
                        .arg(&stride);
                    // SAFETY: matches `interp_fwd`; `d_a` holds `2 * total` elements.
                    unsafe { l.launch(Self::fr_cfg(total32)) }.ok()?;
                    half /= 2;
                }
                let inv_idx = (lvl + 1) as u32;
                let with_t = u32::from(lvl + 1 < levels);
                let mut l = s.launch_builder(s0_merge);
                l.arg(&d_a)
                    .arg(&mut d_b)
                    .arg(&d_consts)
                    .arg(&inv_idx)
                    .arg(&k32)
                    .arg(&n)
                    .arg(&with_t);
                // SAFETY: matches `s0_merge`; `d_a` holds `6 * k` and `d_b` holds `3 * k`.
                unsafe { l.launch(Self::fr_cfg(k32)) }.ok()?;
                drop(l);
                let pairs = total32 / 2;
                let mut half = 1u32;
                while half < n {
                    let stride = k32 / (2 * half);
                    let mut l = s.launch_builder(inv);
                    l.arg(&mut d_b)
                        .arg(&d_twi)
                        .arg(&pairs)
                        .arg(&half)
                        .arg(&stride);
                    // SAFETY: matches `interp_inv`; `d_b` holds `total` elements.
                    unsafe { l.launch(Self::fr_cfg(pairs)) }.ok()?;
                    half *= 2;
                }
                n *= 2;
            }
            let a_out = self.download(&d_b.slice(k * 4..(k + n_pts) * 4))?;
            let b_out = self.download(&d_b.slice(2 * k * 4..(2 * k + n_pts) * 4))?;
            Some((a_out, b_out))
        })
    }
}

/// Whether tests must find a working device (`PRAXIS_REQUIRE_CUDA` set to anything).
#[cfg(test)]
pub(crate) fn test_device_required() -> bool {
    std::env::var_os("PRAXIS_REQUIRE_CUDA").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fq_mont::GpuFq12;
    use ark_bn254::{Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
    use ark_ec::CurveGroup;
    use ark_ff::{BigInt, PrimeField, Zero};

    /// The device, or `None` to skip. On a GPU runner `PRAXIS_REQUIRE_CUDA` turns a backend
    /// that does not come up into a failure, so the kernels cannot go untested unnoticed.
    fn device() -> Option<CudaBackend> {
        let dev = CudaBackend::try_init();
        if dev.is_none() {
            assert!(
                !test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but the GPU backend did not initialize"
            );
            eprintln!("no GPU device; skipping");
        }
        dev
    }

    fn fq(seed: u64) -> Fq {
        Fq::from_le_bytes_mod_order(blake3::hash(&seed.to_le_bytes()).as_bytes())
    }

    fn fr(seed: u64) -> Fr {
        Fr::from_le_bytes_mod_order(blake3::hash(&seed.to_le_bytes()).as_bytes())
    }

    fn fq12(seed: u64) -> Fq12 {
        let f2 = |k: u64| Fq2::new(fq(seed * 12 + k), fq(seed * 12 + k + 1));
        Fq12::new(
            Fq6::new(f2(0), f2(2), f2(4)),
            Fq6::new(f2(6), f2(8), f2(10)),
        )
    }

    fn limbs_fq(c: &[u64]) -> Fq {
        Fq::new_unchecked(BigInt([c[0], c[1], c[2], c[3]]))
    }

    fn limbs_fq2(c: &[u64]) -> Fq2 {
        Fq2::new(limbs_fq(&c[0..4]), limbs_fq(&c[4..8]))
    }

    fn g1_words(p: &G1Affine) -> [[u64; 4]; 2] {
        [p.x.0.0, p.y.0.0]
    }

    fn g2_words(p: &G2Affine) -> [[u64; 4]; 4] {
        [p.x.c0.0.0, p.x.c1.0.0, p.y.c0.0.0, p.y.c1.0.0]
    }

    #[test]
    fn fq12_mul_matches_cpu() {
        let Some(dev) = device() else { return };
        let a: Vec<Fq12> = (0..257).map(fq12).collect();
        let b: Vec<Fq12> = (1000..1257).map(fq12).collect();
        let ga: Vec<GpuFq12> = a.iter().map(|x| GpuFq12::from_fq12(*x)).collect();
        let gb: Vec<GpuFq12> = b.iter().map(|x| GpuFq12::from_fq12(*x)).collect();
        let out = dev.fq12_mul_batch(&ga, &gb).expect("launch");
        for i in 0..a.len() {
            assert_eq!(out[i].to_fq12(), a[i] * b[i], "mismatch at {i}");
        }
    }

    /// Scalars with every window shape: zero, small, all-ones windows, and random.
    fn comb_scalars() -> Vec<Fr> {
        let mut v = vec![Fr::zero(), Fr::from(1u64), Fr::from(2u64), -Fr::from(1u64)];
        v.push(Fr::from(0x8000u64));
        v.push(Fr::from(0xffff_ffff_ffff_ffffu64));
        v.extend((0..300).map(fr));
        v
    }

    #[test]
    fn comb_matches_cpu() {
        use ark_serialize::CanonicalSerialize;
        let Some(dev) = device() else { return };
        let exps = comb_scalars();
        let sc: Vec<u64> = exps.iter().flat_map(|e| e.into_bigint().0).collect();
        // Both flag bits: not an encoding, the host computes the point.
        let left_to_host = |slot: &[u64]| slot[slot.len() - 1] >> 62 == 3;
        let bytes =
            |slot: &[u64]| -> Vec<u8> { slot.iter().flat_map(|w| w.to_le_bytes()).collect() };

        let mut raw = Vec::new();
        dev.comb_compressed(&sc, false, false, &mut raw)
            .expect("G1 comb");
        assert_eq!(raw.len(), exps.len() * 4);
        let mut redo = 0;
        for (slot, e) in raw.as_chunks::<4>().0.iter().zip(&exps) {
            if left_to_host(slot) {
                redo += 1;
                continue;
            }
            let mut want = Vec::new();
            (G1Projective::generator() * e)
                .into_affine()
                .serialize_compressed(&mut want)
                .expect("serialize");
            assert_eq!(bytes(slot), want, "G1 encoding of {e}");
        }
        assert!(redo <= 2, "{redo} G1 results left to the host");

        dev.comb_compressed(&sc, true, false, &mut raw)
            .expect("G2 comb");
        assert_eq!(raw.len(), exps.len() * 8);
        let mut redo = 0;
        for (slot, e) in raw.as_chunks::<8>().0.iter().zip(&exps) {
            if left_to_host(slot) {
                redo += 1;
                continue;
            }
            let mut want = Vec::new();
            (G2Projective::generator() * e)
                .into_affine()
                .serialize_compressed(&mut want)
                .expect("serialize");
            assert_eq!(bytes(slot), want, "G2 encoding of {e}");
        }
        assert!(redo <= 2, "{redo} G2 results left to the host");

        // Malformed input never reaches the device.
        assert!(
            dev.comb_compressed(&sc[..5], false, false, &mut raw)
                .is_none()
        );
        assert!(dev.comb_compressed(&[], true, false, &mut raw).is_none());
    }

    #[test]
    fn koshelev_comb_matches_cpu_records() {
        let Some(dev) = device() else { return };
        let mut exps: Vec<_> = (0..3 * 261).map(fr).collect();
        // Include infinity in every position, equal y, and a zero sixth-root
        // denominator with distinct first and second points. End in a partial block.
        for (i, triple) in [[0u64, 1, 2], [1, 0, 3], [2, 3, 0], [3, 3, 1], [3, 4, 3]]
            .into_iter()
            .enumerate()
        {
            exps[3 * i..3 * i + 3].copy_from_slice(&triple.map(Fr::from));
        }
        exps[15] = -Fr::one();
        let sc: Vec<u64> = exps.iter().flat_map(|e| e.into_bigint().0).collect();
        let mut raw = Vec::new();
        assert!(
            dev.comb_compressed(&sc[4..], false, true, &mut raw)
                .is_none()
        );
        assert!(
            dev.comb_compressed(&sc[1..], true, true, &mut raw)
                .is_none()
        );
        // The group order forces a final exceptional addition in the comb.
        // Even in the middle of a triple this must request a CPU retry.
        let mut exceptional = sc[4..16].to_vec();
        exceptional[4..8].copy_from_slice(&Fr::MODULUS.0);
        for g2 in [false, true] {
            assert!(
                dev.comb_compressed(&exceptional, g2, true, &mut raw)
                    .is_none()
            );
        }
        let g1: Vec<_> = exps
            .iter()
            .map(|e| (G1Projective::generator() * e).into_affine())
            .collect();
        let g2: Vec<_> = exps
            .iter()
            .map(|e| (G2Projective::generator() * e).into_affine())
            .collect();
        let cases = [
            (
                false,
                crate::koshelev::koshelev_compress_g1_triples(&g1).unwrap(),
            ),
            (true, crate::koshelev::koshelev_compress_g2(&g2).unwrap()),
        ];
        for (g2, want) in cases {
            dev.comb_compressed(&sc, g2, true, &mut raw)
                .expect("v5 device comb");
            assert_eq!(raw.len() * 8, want.len());
            for (i, (word, expected)) in raw.iter().zip(want.as_chunks::<8>().0).enumerate() {
                assert_eq!(&word.to_le_bytes(), expected, "g2={g2} word {i}");
            }
        }
    }

    /// A compressed G1 point as the device takes it: four little-endian words.
    fn g1_slot(p: &G1Affine) -> [u64; 4] {
        use ark_serialize::CanonicalSerialize;
        let mut bytes = [0u8; 32];
        p.serialize_compressed(&mut bytes[..]).expect("serialize");
        let mut words = [0u64; 4];
        for (w, c) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *w = u64::from_le_bytes(*c);
        }
        words
    }

    #[test]
    fn fold_groups_match_cpu() {
        let Some(dev) = device() else { return };
        // Three groups of 150 points: two full strips and a short one per group.
        let (groups, len) = (3usize, 150usize);
        let pts: Vec<G1Affine> = (1..=(groups * len) as u64)
            .map(|k| (G1Projective::generator() * fr(k)).into_affine())
            .collect();
        let mut slots: Vec<[u64; 4]> = pts.iter().map(g1_slot).collect();
        // Both signs of y must come up for the test to mean anything.
        assert!(slots.iter().any(|s| s[3] >> 63 == 1) && slots.iter().any(|s| s[3] >> 63 == 0));
        let strip = FOLD_STRIP as usize;
        let check = |slots: &[[u64; 4]], bad: &[usize]| {
            let out = dev
                .fold_groups(slots.as_flattened(), groups, len, false, None)
                .expect("fold");
            let per_group = out.per_group;
            assert_eq!(per_group, len.div_ceil(strip));
            assert_eq!(out.status.len(), groups * per_group);
            assert!(out.msm.is_none());
            let sums = out.sums.as_chunks::<12>().0;
            for (t, (c, &st)) in sums.iter().zip(&out.status).enumerate() {
                let (g, s) = (t / per_group, t % per_group);
                let lo = g * len + s * strip;
                let hi = (lo + strip).min((g + 1) * len);
                if bad.iter().any(|b| (lo..hi).contains(b)) {
                    assert_ne!(st, 0, "strip {t} must be left to the host");
                    continue;
                }
                assert_eq!(st, 0, "strip {t}");
                let sum = G1Projective {
                    x: limbs_fq(&c[0..4]),
                    y: limbs_fq(&c[4..8]),
                    z: limbs_fq(&c[8..12]),
                };
                let want: G1Projective = pts[lo..hi].iter().sum();
                assert_eq!(sum.into_affine(), want.into_affine(), "strip {t}");
            }
        };
        check(&slots, &[]);

        // Everything that is not a finite point with a canonical x on the curve goes back to
        // the host, strip by strip: the infinity flag, both flags, x = p, an x with no y, and
        // a strip that starts with the same point twice (a doubling, which the device
        // formulas do not cover).
        let off_curve = (1u64..)
            .map(Fq::from)
            .find(|x| G1Affine::get_point_from_x_unchecked(*x, false).is_none())
            .expect("a non-residue");
        slots[3] = [0, 0, 0, 1 << 62];
        slots[70][3] |= 3 << 62;
        slots[149] = Fq::MODULUS.0;
        slots[200] = off_curve.into_bigint().0;
        slots[301] = slots[300];
        check(&slots, &[3, 70, 149, 200, 301]);

        let flat = slots.as_flattened();
        assert!(dev.fold_groups(&flat[..7], 1, 2, false, None).is_none());
        assert!(dev.fold_groups(&[], 0, 150, false, None).is_none());
        // G2 slots are twice as long.
        assert!(dev.fold_groups(&flat[..8], 1, 2, true, None).is_none());
    }

    #[test]
    fn g2_fold_groups_and_msm_match_cpu() {
        use ark_serialize::CanonicalSerialize;
        let Some(dev) = device() else { return };
        const NEG: u32 = 1 << 31;
        let (groups, len) = (2usize, 100usize);
        let pts: Vec<G2Affine> = (1..=(groups * len) as u64)
            .map(|k| (G2Projective::generator() * fr(k)).into_affine())
            .collect();
        let mut slots: Vec<[u64; 8]> = pts
            .iter()
            .map(|p| {
                let mut bytes = [0u8; 64];
                p.serialize_compressed(&mut bytes[..]).expect("serialize");
                let mut words = [0u64; 8];
                for (w, c) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    *w = u64::from_le_bytes(*c);
                }
                words
            })
            .collect();
        assert!(slots.iter().any(|s| s[7] >> 63 == 1) && slots.iter().any(|s| s[7] >> 63 == 0));
        let n = groups * len;
        let jac = |c: &[u64]| G2Projective {
            x: limbs_fq2(&c[0..8]),
            y: limbs_fq2(&c[8..16]),
            z: limbs_fq2(&c[16..24]),
        };
        // An MSM over the decompressed points: 128-bit scalars in 17 windows of 8 bits, one
        // segment per non-empty bucket.
        let (c, n_win) = (8u32, 17u32);
        fn one_segment_per_bucket(counts: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
            let (mut seg_starts, mut bucket_segs, mut at) = (Vec::new(), Vec::new(), 0u32);
            for &k in counts {
                bucket_segs.push(seg_starts.len() as u32);
                if k > 0 {
                    seg_starts.push(at);
                    at += k;
                }
            }
            bucket_segs.push(seg_starts.len() as u32);
            seg_starts.push(at);
            Some((seg_starts, bucket_segs))
        }
        let scalars: Vec<[u64; 4]> = (0..n as u64)
            .map(|i| {
                let l = fr(1000 + i).into_bigint().0;
                [l[0], l[1], 0, 0]
            })
            .collect();
        let fold = |slots: &[[u64; 8]], scalars: &[[u64; 4]]| {
            let msm = Some(MsmRequest {
                scalars: scalars.as_flattened(),
                shape: (1, c, n_win),
                layout: Box::new(one_segment_per_bucket),
            });
            dev.fold_groups(slots.as_flattened(), groups, len, true, msm)
                .expect("fold")
        };
        let out = fold(&slots, &scalars);
        let strip = FOLD_STRIP as usize;
        assert_eq!(out.per_group, len.div_ceil(strip));
        assert!(out.status.iter().all(|&st| st == 0));
        for (t, c) in out.sums.as_chunks::<24>().0.iter().enumerate() {
            let (g, s) = (t / out.per_group, t % out.per_group);
            let lo = g * len + s * strip;
            let want: G2Projective = pts[lo..(lo + strip).min((g + 1) * len)].iter().sum();
            assert_eq!(jac(c).into_affine(), want.into_affine(), "strip {t}");
        }
        let Some(PlannedSums::Windows(windows)) = out.msm else {
            panic!("an exceptional addition among independent points")
        };
        let got = windows
            .as_chunks::<24>()
            .0
            .iter()
            .rev()
            .fold(G2Projective::zero(), |acc, w| {
                (0..c).fold(acc, |a, _| a + a) + jac(w)
            });
        let want: G2Projective = pts
            .iter()
            .zip(&scalars)
            .map(|(p, s)| *p * Fr::from_bigint(BigInt(*s)).expect("128 bits"))
            .sum();
        assert_eq!(got.into_affine(), want.into_affine());

        // A point twice under the same scalar, alone in its buckets: every window adds it to
        // itself, which the device leaves to the host.
        let mut twice = slots.clone();
        twice[8] = twice[7];
        let mut lone = vec![[0u64; 4]; n];
        lone[7] = scalars[7];
        lone[8] = scalars[7];
        let out = fold(&twice, &lone);
        let Some(PlannedSums::Segments { status, idx, .. }) = out.msm else {
            panic!("the repeated point must come back to the host")
        };
        assert!(status.iter().any(|&st| st != 0));
        assert!(idx.iter().all(|&e| matches!(e & !NEG, 7 | 8)));

        // A slot that is not a point is reported, whatever the MSM then holds.
        slots[120] = [u64::MAX; 8];
        let out = fold(&slots, &scalars);
        let bad: Vec<usize> = (0..out.status.len())
            .filter(|&t| out.status[t] != 0)
            .collect();
        assert_eq!(bad, [out.per_group]);
    }

    #[test]
    fn fr_eval_strided_checks_shapes_and_handles_partial_rows() {
        use ark_ff::Field;
        let Some(dev) = device() else { return };
        let coeffs: Vec<_> = (0..37).map(fr).collect();
        let xs = [Fr::ZERO, Fr::ONE, -Fr::ONE, fr(37), fr(38)];
        let a = crate::fr_words(&coeffs);
        let b = crate::fr_words(&xs);
        for stride in [0, coeffs.len() + 1, usize::MAX] {
            assert!(dev.fr_eval_strided(a, b, stride).is_none());
        }
        assert!(dev.fr_eval_strided(a, &[], 1).is_none());
        assert!(dev.fr_eval_strided(&a[1..], b, 1).is_none());
        assert!(dev.fr_eval_strided(a, &b[1..], 1).is_none());

        for stride in [1, 6, 16, coeffs.len()] {
            let got = dev
                .fr_eval_strided(a, b, stride)
                .expect("device evaluation");
            let mut want = vec![Fr::ZERO; xs.len() * stride];
            for (row, x) in want.chunks_mut(stride).zip(xs) {
                for (i, &c) in coeffs.iter().enumerate() {
                    row[i % stride] += c * x.pow([(i / stride) as u64]);
                }
            }
            assert_eq!(got, crate::fr_words(&want), "stride {stride}");
        }
    }

    #[test]
    fn fr_ntt_matches_the_transform_and_makes_twiddles_unlocked() {
        use ark_ff::{FftField, Field};
        let Some(dev) = device() else { return };
        let n = 16usize;
        let omega = Fr::get_root_of_unity(n as u64).expect("a root of order 16");
        let vals: Vec<Fr> = (0..n as u64).map(fr).collect();
        let mut a: Vec<u64> = vals.iter().flat_map(|v| v.0.0).collect();
        let mut made = false;
        dev.fr_ntt(&mut a, omega.0.0, || {
            // The twiddles may run on the rayon pool, so the cache must not be locked here.
            assert!(dev.ntt_tw.try_lock().is_ok(), "made under the cache lock");
            made = true;
            (0..n as u64 / 2).flat_map(|k| omega.pow([k]).0.0).collect()
        })
        .expect("ntt");
        assert!(made);
        for (i, got) in a.as_chunks::<4>().0.iter().enumerate() {
            let want: Fr = (0..n).map(|j| vals[j] * omega.pow([(i * j) as u64])).sum();
            assert_eq!(Fr::new_unchecked(BigInt(*got)), want, "element {i}");
        }
    }

    #[test]
    fn interp_pair_matches_evaluation() {
        use ark_ff::{FftField, Field};
        let Some(dev) = device() else { return };
        for n_pts in [1usize, 2, 15, 16, 17, 65, 500] {
            let xs: Vec<Fr> = (0..n_pts as u64).map(|i| fr(i * 17 + 3)).collect();
            let wa: Vec<Fr> = (0..n_pts as u64)
                .map(|i| if i % 3 == 0 { Fr::ZERO } else { fr(i * 7 + 5) })
                .collect();
            let wb: Vec<Fr> = (0..n_pts as u64)
                .map(|i| {
                    if i < (n_pts / 2) as u64 {
                        Fr::ZERO
                    } else {
                        fr(i * 11 + 2)
                    }
                })
                .collect();
            let leaves = n_pts.div_ceil(15).next_power_of_two().max(2);
            let k = leaves * INTERP_LEAF;
            let levels = leaves.trailing_zeros() as usize;
            let omega = Fr::get_root_of_unity(k as u64).expect("root");
            let omega_inv = omega.inverse().expect("inv");
            let tw: Vec<u64> = (0..k as u64 / 2).flat_map(|j| omega.pow([j]).0.0).collect();
            let twi: Vec<u64> = (0..k as u64 / 2)
                .flat_map(|j| omega_inv.pow([j]).0.0)
                .collect();
            let mut consts = vec![Fr::ONE];
            for lvl in 0..levels {
                let n = (2 * INTERP_LEAF) << lvl;
                consts.push(Fr::from(n as u64).inverse().expect("inv_n"));
            }
            let flat = |v: &[Fr]| -> Vec<u64> { v.iter().flat_map(|x| x.0.0).collect() };
            let (ra, rb) = dev
                .interp_pair(
                    &flat(&xs),
                    &flat(&wa),
                    &flat(&wb),
                    k,
                    &tw,
                    &twi,
                    &flat(&consts),
                )
                .expect("interp_pair");
            let to_fr = |raw: &[u64]| -> Vec<Fr> {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| Fr::new_unchecked(BigInt(*c)))
                    .collect()
            };
            let (pa, pb) = (to_fr(&ra), to_fr(&rb));
            let eval = |coeffs: &[Fr], x: Fr| -> Fr {
                coeffs.iter().rev().fold(Fr::ZERO, |acc, &c| acc * x + c)
            };
            for (idx, &x) in xs.iter().enumerate() {
                let others: Fr = xs
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| j != idx)
                    .map(|(_, &xj)| x - xj)
                    .product();
                assert_eq!(eval(&pa, x), wa[idx] * others, "a n={n_pts} idx={idx}");
                assert_eq!(eval(&pb, x), wb[idx] * others, "b n={n_pts} idx={idx}");
            }
        }
    }

    #[test]
    fn koshelev_roots_match_cpu_for_all_ranks_and_reject_bad_records() {
        use crate::koshelev::{koshelev_decompress_g1_triples_cpu, koshelev_decompress_g2_cpu};
        let Some(dev) = device() else { return };
        // These two tuples have nonzero denominators and six distinct roots.
        // Vary only the rank so the decoder must order the scaled roots correctly.
        let mut g1 = [[0u64; 12]; 10];
        let mut g2 = [[0u64; 8]; 10];
        for k in 0..8 {
            g1[k][0] = 2;
            g1[k][4] = 3;
            g1[k][8] = 2;
            g1[k][3] = 3 << 62;
            g1[k][7] = ((k as u64) & 3) << 62;
            g1[k][11] = ((k as u64) >> 2) << 62;
            g2[k][0] = 1;
            g2[k][4] = 2;
            g2[k][3] = (2 | ((k as u64) & 1)) << 62;
            g2[k][7] = ((k as u64) >> 1) << 62;
        }
        // After the two out-of-range ranks, test a zero denominator and
        // a nonzero denominator for which m*r^6 = 3 has no solution.
        g1[8][3] = 3 << 62;
        g2[8][3] = 2 << 62;
        g1[9] = g1[0];
        g1[9][8] = 4;
        g2[9] = g2[0];
        g2[9][4] = 1;

        let (a, sa) = dev.decompress_koshelev_g1(g1.as_flattened()).unwrap();
        let (b, sb) = dev.decompress_koshelev_g2(g2.as_flattened()).unwrap();
        let bytes = |words: &[u64]| {
            words
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        };
        for i in 0..g1.len() {
            let want1 = koshelev_decompress_g1_triples_cpu(&bytes(&g1[i]));
            let want2 = koshelev_decompress_g2_cpu(&bytes(&g2[i]), true);
            assert_eq!(want1.is_ok(), i < 6);
            assert_eq!(want2.is_ok(), i < 6);
            assert_eq!(sa[3 * i..3 * i + 3], [u32::from(i >= 6); 3]);
            assert_eq!(sb[i], u32::from(i >= 6));
            if i < 6 {
                for (j, point) in want1.unwrap().iter().enumerate() {
                    let off = 8 * (3 * i + j);
                    assert_eq!(a[off..off + 8], *g1_words(point).as_flattened());
                }
                assert_eq!(
                    b[16 * i..16 * i + 16],
                    *g2_words(&want2.unwrap()[0]).as_flattened()
                );
            }
        }
    }

    #[test]
    fn long_row_folds_keep_partial_sums_and_rejections_in_their_own_rows() {
        let Some(dev) = device() else { return };
        // The last strip and the last reduction part are both partial. Repeated
        // triples also exercise equal projective sums in the reduction.
        let triples = 5_900;
        let count = 3 * triples;
        let g1 = [3u64, 5, 11].map(|k| (G1Projective::generator() * Fr::from(k)).into_affine());
        let g2 = [3u64, 5, 11].map(|k| (G2Projective::generator() * Fr::from(k)).into_affine());
        let words = |bytes: Vec<u8>| {
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| u64::from_le_bytes(b))
                .collect::<Vec<_>>()
        };
        let mut recs =
            words(crate::koshelev::koshelev_compress_g1_triples(&g1).unwrap()).repeat(3 * triples);
        let mut slots =
            words(crate::koshelev::koshelev_compress_g2(&g2).unwrap()).repeat(3 * triples);
        let mut masks = vec![7; 3 * triples];
        masks[..triples].fill(0);
        recs[2 * triples * 12 - 1] |= 1 << 63;
        slots[2 * count * 8 - 1] |= 3 << 62;
        // Negate 18 strips in the last G2 row. Each reduction lane first
        // cancels opposite sums, then adds more points to the identity.
        let neg_triples = 384;
        let neg = words(crate::koshelev::koshelev_compress_g2(&g2.map(|p| -p)).unwrap());
        slots[2 * count * 8..][..neg.len() * neg_triples].copy_from_slice(&neg.repeat(neg_triples));
        let out = dev
            .fold_groups_koshelev_g1(&recs, &masks, 3, triples)
            .unwrap();
        assert!(out.per_group < count.div_ceil(FOLD_STRIP as usize));
        let sum = G1Projective::generator() * Fr::from(19 * triples as u64);
        assert_eq!(
            crate::fold_sums(&out, 12, crate::jacobian_g1),
            [Some(G1Projective::ZERO), None, Some(sum)]
        );
        let out = dev
            .fold_groups_as(&slots, 3, count, true, true, None)
            .unwrap();
        assert!(out.per_group < count.div_ceil(FOLD_STRIP as usize));
        let sum = |n: usize| G2Projective::generator() * Fr::from(19 * n as u64);
        assert_eq!(
            crate::fold_sums(&out, 24, crate::jacobian_g2),
            [
                Some(sum(triples)),
                None,
                Some(sum(triples - 2 * neg_triples))
            ]
        );
    }

    #[test]
    fn koshelev_decompress_and_fold_match_cpu() {
        use ark_bn254::{G1Affine, G1Projective, G2Affine, G2Projective};
        use ark_ec::CurveGroup;
        let Some(dev) = device() else { return };
        let n_triples = 300usize;
        let g1_pts: Vec<G1Affine> = (1..=(n_triples * 3) as u64)
            .map(|i| (G1Projective::generator() * Fr::from(i * 19 + 7)).into_affine())
            .collect();
        let g1_bytes = crate::koshelev::koshelev_compress_g1_triples(&g1_pts).expect("enc g1");
        let g1_words: Vec<u64> = g1_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        let (raw_g1, st_g1) = dev.decompress_koshelev_g1(&g1_words).expect("gpu kosh g1");
        assert!(st_g1.iter().all(|&s| s == 0));
        let fq = |c: &[u64]| Fq::new_unchecked(BigInt([c[0], c[1], c[2], c[3]]));
        for (i, want) in g1_pts.iter().enumerate() {
            let got = G1Affine::new_unchecked(
                fq(&raw_g1[i * 8..i * 8 + 4]),
                fq(&raw_g1[i * 8 + 4..i * 8 + 8]),
            );
            assert_eq!(got, *want, "g1 idx {i}");
        }
        // Masked fold over 3 groups of 100 triples each.
        let masks: Vec<u32> = (0..n_triples).map(|i| ((i % 7) + 1) as u32).collect();
        let out_g1 = dev
            .fold_groups_koshelev_g1(&g1_words, &masks, 3, 100)
            .expect("fold kosh g1");
        assert!(out_g1.status.iter().all(|&s| s == 0));
        for g in 0..3 {
            let mut got = G1Projective::ZERO;
            for s in 0..out_g1.per_group {
                let off = (g * out_g1.per_group + s) * 12;
                let p = G1Projective {
                    x: fq(&out_g1.sums[off..off + 4]),
                    y: fq(&out_g1.sums[off + 4..off + 8]),
                    z: fq(&out_g1.sums[off + 8..off + 12]),
                };
                if !p.z.is_zero() {
                    got += p;
                }
            }
            let mut want = G1Projective::ZERO;
            for t in 0..100 {
                let m = masks[g * 100 + t];
                for j in 0..3 {
                    if (m >> j) & 1 != 0 {
                        want += g1_pts[(g * 100 + t) * 3 + j];
                    }
                }
            }
            assert_eq!(got.into_affine(), want.into_affine(), "g1 fold group {g}");
        }

        // Koshelev G2 1-point sixth-root decompression and fold.
        let n_g2 = 260usize;
        let g2_pts: Vec<G2Affine> = (1..=n_g2 as u64)
            .map(|i| (G2Projective::generator() * Fr::from(i * 23 + 11)).into_affine())
            .collect();
        let g2_bytes = crate::koshelev::koshelev_compress_g2(&g2_pts).expect("enc g2");
        let g2_words: Vec<u64> = g2_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        let (raw_g2, st_g2) = dev.decompress_koshelev_g2(&g2_words).expect("gpu kosh g2");
        assert!(st_g2.iter().all(|&s| s == 0));
        let fq2 = |c: &[u64]| Fq2::new(fq(&c[0..4]), fq(&c[4..8]));
        for (i, want) in g2_pts.iter().enumerate() {
            let got = G2Affine::new_unchecked(
                fq2(&raw_g2[i * 16..i * 16 + 8]),
                fq2(&raw_g2[i * 16 + 8..i * 16 + 16]),
            );
            assert_eq!(got, *want, "g2 idx {i}");
        }
        let out_g2 = dev
            .fold_groups_as(&g2_words, 2, 130, true, true, None)
            .expect("fold kosh g2");
        assert!(out_g2.status.iter().all(|&s| s == 0));
        for g in 0..2 {
            let mut got = G2Projective::ZERO;
            for s in 0..out_g2.per_group {
                let off = (g * out_g2.per_group + s) * 24;
                let p = G2Projective {
                    x: fq2(&out_g2.sums[off..off + 8]),
                    y: fq2(&out_g2.sums[off + 8..off + 16]),
                    z: fq2(&out_g2.sums[off + 16..off + 24]),
                };
                if !p.z.is_zero() {
                    got += p;
                }
            }
            let want: G2Projective = g2_pts[g * 130..(g + 1) * 130].iter().copied().sum();
            assert_eq!(got.into_affine(), want.into_affine(), "g2 fold group {g}");
        }
    }

    #[test]
    fn bucket_sums_match_cpu() {
        let Some(dev) = device() else { return };
        const NEG: u32 = 1 << 31;
        // Buckets: a long run, a negated entry, an empty bucket, a single point, a repeated
        // point (exceptional addition), an identity followed by finite points, and identities
        // only.
        let idx: Vec<u32> = (0..40)
            .chain([40, 41 | NEG, 42])
            .chain([43])
            .chain([44, 44])
            .chain([45, 0, 1 | NEG])
            .chain([45, 45 | NEG])
            .collect();
        let starts = [0u32, 40, 43, 43, 44, 46, 49, 51];
        let nb = starts.len() - 1;

        let mut p1: Vec<G1Affine> = (1..=45)
            .map(|k| (G1Projective::generator() * fr(k)).into_affine())
            .collect();
        p1.push(G1Affine::identity());
        let raw: Vec<u64> = p1.iter().flat_map(g1_words).flatten().collect();
        let (out, status) = dev
            .bucket_sums(&raw, &idx, &starts, false)
            .expect("G1 buckets");
        assert_eq!((out.len(), status.len()), (nb * 12, nb));
        for b in 0..nb {
            let want: G1Projective = idx[starts[b] as usize..starts[b + 1] as usize]
                .iter()
                .map(|&e| {
                    let p = G1Projective::from(p1[(e & !NEG) as usize]);
                    if e & NEG != 0 { -p } else { p }
                })
                .sum();
            if b == 4 {
                assert_ne!(status[b], 0, "a doubling must be left to the host");
                continue;
            }
            assert_eq!(status[b], 0, "bucket {b}");
            let c = &out[b * 12..(b + 1) * 12];
            let z = limbs_fq(&c[8..12]);
            let got = if z.is_zero() {
                G1Projective::zero()
            } else {
                G1Projective {
                    x: limbs_fq(&c[0..4]),
                    y: limbs_fq(&c[4..8]),
                    z,
                }
            };
            assert_eq!(got, want, "G1 bucket {b}");
        }

        let mut p2: Vec<G2Affine> = (1..=45)
            .map(|k| (G2Projective::generator() * fr(k)).into_affine())
            .collect();
        p2.push(G2Affine::identity());
        let raw: Vec<u64> = p2.iter().flat_map(g2_words).flatten().collect();
        let (out, status) = dev
            .bucket_sums(&raw, &idx, &starts, true)
            .expect("G2 buckets");
        assert_eq!((out.len(), status.len()), (nb * 24, nb));
        for b in 0..nb {
            if b == 4 {
                assert_ne!(status[b], 0);
                continue;
            }
            let want: G2Projective = idx[starts[b] as usize..starts[b + 1] as usize]
                .iter()
                .map(|&e| {
                    let p = G2Projective::from(p2[(e & !NEG) as usize]);
                    if e & NEG != 0 { -p } else { p }
                })
                .sum();
            assert_eq!(status[b], 0, "bucket {b}");
            let c = &out[b * 24..(b + 1) * 24];
            let z = limbs_fq2(&c[16..24]);
            let got = if z.is_zero() {
                G2Projective::zero()
            } else {
                G2Projective {
                    x: limbs_fq2(&c[0..8]),
                    y: limbs_fq2(&c[8..16]),
                    z,
                }
            };
            assert_eq!(got, want, "G2 bucket {b}");
        }
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn compile_arch_follows_the_compiler_and_the_device() {
        let older = [50, 52, 60, 61, 70, 75, 80, 86, 87, 90];
        let newer = [75, 80, 86, 87, 89, 90, 100, 120];
        // A capability both compilers list, and a card newer than the older compiler.
        assert_eq!(compile_arch(75, Some(&older)), Some(75));
        assert_eq!(compile_arch(75, Some(&newer)), Some(75));
        assert_eq!(compile_arch(120, Some(&older)), Some(90));
        // A capability between two that are listed, and a card the newer compiler dropped.
        assert_eq!(compile_arch(89, Some(&older)), Some(87));
        assert_eq!(compile_arch(61, Some(&newer)), None);
        assert_eq!(compile_arch(61, None), Some(61));
    }

    #[cfg(not(feature = "hip"))]
    #[test]
    fn kangaroo_capacity_follows_the_multiprocessor_count() {
        // A T4 has 40 multiprocessors; a card with 170 gets two blocks of walkers for each.
        assert_eq!(kangaroo_capacity(Some(40)), 10_240);
        assert_eq!(kangaroo_capacity(Some(170)), 2 * 170 * 128);
        // Small, unknown and implausible counts stay within the bounds.
        assert_eq!(kangaroo_capacity(Some(8)), 1 << 12);
        assert_eq!(kangaroo_capacity(None), 1 << 12);
        assert_eq!(kangaroo_capacity(Some(-1)), 1 << 12);
        assert_eq!(kangaroo_capacity(Some(100_000)), 1 << 16);
    }

    /// Kangaroo steps per second by walker count: the figures behind [`KANGAROO_WALKERS`]
    /// and [`kangaroo_capacity`]. Run with `--ignored --nocapture` on a device.
    #[test]
    #[ignore = "prints device throughput"]
    fn kangaroo_throughput_by_walkers() {
        let dev = device().expect("device");
        let jumps: Vec<GpuKangarooJump> = (0..32u64)
            .map(|k| GpuKangarooJump {
                pt: GpuFq12::from_fq12(fq12(1000 + k)),
                dist_lo: k + 1,
                dist_hi: 0,
            })
            .collect();
        let picked = dev.kangaroo_walkers();
        let mut counts: Vec<usize> = (10..=17).map(|log| 1 << log).collect();
        if !counts.contains(&picked) {
            counts.push(picked);
        }
        for n in counts {
            let walkers: Vec<GpuKangarooWalker> = (0..n as u64)
                .map(|k| GpuKangarooWalker {
                    pt: GpuFq12::from_fq12(fq12(k % 64)),
                    dist_lo: 0,
                    dist_hi: 0,
                    is_tame: (k & 1) as u32,
                    walker_id: k as u32,
                })
                .collect();
            // No point is distinguished under this mask, so a launch only steps.
            let params = GpuKangarooParams {
                dp_mask: u64::MAX,
                n_walkers: n as u32,
                steps_per_dispatch: 256,
                max_dps: 1024,
                _pad: 0,
            };
            let mut sess = dev
                .create_kangaroo_session(&walkers, &jumps, params)
                .expect("session");
            dev.step_kangaroo_session(&mut sess).expect("warm-up");
            let mut best = f64::MAX;
            for _ in 0..4 {
                let t = std::time::Instant::now();
                dev.step_kangaroo_session(&mut sess).expect("launch");
                best = best.min(t.elapsed().as_secs_f64());
            }
            let rate = (n * 256) as f64 / best / 1e6;
            if n == picked {
                println!("{n} walkers, the device's count: {rate:.1} M steps/s");
            } else {
                println!("{n} walkers: {rate:.1} M steps/s");
            }
        }
    }

    /// Trace-chain values per second by chain count, stored and looked up: the device's side
    /// of the table search. Run with `--ignored --nocapture` on a device.
    #[test]
    #[ignore = "prints device throughput"]
    fn trace_throughput_by_chains() {
        let dev = device().expect("device");
        let (steps, launches, log2) = (85 * TRACE_WINDOW, 2usize, 28u32);
        for n in [1usize << 12, 1 << 14, 1 << 16] {
            let mut sess = dev.trace_session(n, steps, log2).expect("session");
            let state: Vec<u64> = (0..(n * TRACE_WINDOW) as u64)
                .flat_map(|k| Fq::from(k + 3).0.0)
                .collect();
            let coeffs: Vec<u64> = (0..6u64).flat_map(|k| Fq::from(k + 7).0.0).collect();
            let mut rate = |pass| {
                let t = std::time::Instant::now();
                dev.trace_start(&mut sess, &state, &coeffs, pass)
                    .expect("start");
                for _ in 1..launches {
                    dev.trace_wait(&sess).expect("wait");
                    dev.trace_continue(&mut sess).expect("launch");
                }
                dev.trace_wait(&sess).expect("wait");
                (n * steps * launches) as f64 / t.elapsed().as_secs_f64() / 1e6
            };
            let lane = steps * launches;
            let stored = rate(TracePass::Insert { lane });
            let found = rate(TracePass::Lookup);
            println!("{n} chains: {stored:.0} M values/s stored, {found:.0} M values/s looked up");
        }
    }

    #[test]
    fn trace_shapes_are_checked_before_the_device() {
        let Some(dev) = device() else { return };
        assert!(dev.trace_session(0, 12, 10).is_none());
        assert!(dev.trace_session(2, 8, 10).is_none());
        assert!(dev.trace_session(2, 12, 60).is_none());
        assert!(dev.trace_session(3, usize::MAX / 36 * 12, 10).is_none());
        assert!(dev.trace_session(usize::MAX, 12, 10).is_none());
        let mut sess = dev.trace_session(2, 24, 10).expect("session");
        let state = vec![0u64; 2 * TRACE_WINDOW_WORDS];
        let coeffs = vec![0u64; TRACE_COEFF_WORDS];
        let look = TracePass::Lookup;
        assert!(
            dev.trace_start(&mut sess, &state[1..], &coeffs, look)
                .is_none()
        );
        assert!(
            dev.trace_start(&mut sess, &state, &coeffs[1..], look)
                .is_none()
        );
        // Indices that do not fit a slot, and a lane shorter than a launch.
        let wide = TracePass::Insert { lane: 1 << 31 };
        assert!(dev.trace_start(&mut sess, &state, &coeffs, wide).is_none());
        let short = TracePass::Insert { lane: 12 };
        assert!(dev.trace_start(&mut sess, &state, &coeffs, short).is_none());
        let lane = TracePass::Insert { lane: 48 };
        assert!(dev.trace_start(&mut sess, &state, &coeffs, lane).is_some());
        assert!(dev.trace_continue(&mut sess).is_some());
        // The lane is used up.
        assert!(dev.trace_continue(&mut sess).is_none());
        assert!(dev.trace_wait(&sess).is_some());
    }

    /// The window and keys of `count` values of a chain, as the kernel computes them.
    fn trace_reference(w: &mut [Fq; TRACE_WINDOW], k: &[Fq; 6], count: usize) -> Vec<u64> {
        (0..count)
            .map(|q| {
                let j = q % TRACE_WINDOW;
                let at = |off: usize| w[(j + off) % TRACE_WINDOW];
                let old = w[j];
                let mut acc = k[5] * at(6);
                for i in 1..6 {
                    acc += k[i - 1] * (at(TRACE_WINDOW - i) + at(i));
                }
                w[j] = acc - old;
                old.0.0[0] ^ old.0.0[1].rotate_left(32)
            })
            .collect()
    }

    /// An insert pass stores every value of every chain under its index, launch after
    /// launch, and a lookup pass over the same chains finds each of them again.
    #[test]
    fn trace_table_stores_and_finds_every_value() {
        let Some(dev) = device() else { return };
        let (n, steps, launches, log2) = (48usize, 3 * TRACE_WINDOW, 2usize, 13u32);
        let lane = steps * launches;
        let windows: Vec<[Fq; TRACE_WINDOW]> = (0..n as u64)
            .map(|i| std::array::from_fn(|j| Fq::from(1 + 100 * i + j as u64).pow([5])))
            .collect();
        let k: [Fq; 6] = std::array::from_fn(|i| Fq::from(7 + i as u64).pow([3]));
        let state: Vec<u64> = windows.iter().flatten().flat_map(|x| x.0.0).collect();
        let coeffs: Vec<u64> = k.iter().flat_map(|x| x.0.0).collect();
        let keys: Vec<Vec<u64>> = windows
            .iter()
            .map(|w| trace_reference(&mut w.clone(), &k, lane))
            .collect();

        let mut sess = dev.trace_session(n, steps, log2).expect("session");
        dev.trace_start(&mut sess, &state, &coeffs, TracePass::Insert { lane })
            .expect("insert");
        dev.trace_continue(&mut sess).expect("second launch");
        dev.trace_wait(&sess).expect("inserted");
        let upper = 0xffff_ffff_0000_0000u64;
        let mut stored: Vec<u64> = dev.download(&sess.table).expect("table");
        stored.retain(|&e| e != 0);
        stored.sort_unstable();
        let mut want: Vec<u64> = (0..n)
            .flat_map(|i| (0..lane).map(move |q| (i, q)))
            .map(|(i, q)| (keys[i][q] & upper) | (i * lane + q + 1) as u64)
            .collect();
        want.sort_unstable();
        assert!(
            stored == want,
            "the table does not hold the reference entries"
        );

        let mut hits = Vec::new();
        dev.trace_start(&mut sess, &state, &coeffs, TracePass::Lookup)
            .expect("lookup");
        for launch in 0..launches {
            dev.trace_hits(&sess, &mut hits).expect("hits");
            let mut got: Vec<(u64, u64)> = hits
                .as_chunks::<2>()
                .0
                .iter()
                .map(|h| (h[0], h[1]))
                .collect();
            got.sort_unstable();
            let want: Vec<(u64, u64)> = (0..n)
                .flat_map(|i| (0..steps).map(move |q| (i, q)))
                .map(|(i, q)| {
                    (
                        (i * steps + q) as u64,
                        (i * lane + launch * steps + q) as u64,
                    )
                })
                .collect();
            assert_eq!(got, want, "launch {launch}");
            if launch + 1 < launches {
                dev.trace_continue(&mut sess).expect("next lookup");
            }
        }
    }

    /// A table too full to take a value is reported, not looped over.
    #[test]
    fn trace_table_reports_when_it_is_full() {
        let Some(dev) = device() else { return };
        let (n, steps) = (64usize, 4 * TRACE_WINDOW);
        let mut sess = dev.trace_session(n, steps, 10).expect("session");
        let state: Vec<u64> = (0..(n * TRACE_WINDOW) as u64)
            .flat_map(|x| Fq::from(x + 1).pow([5]).0.0)
            .collect();
        let coeffs: Vec<u64> = (0..6u64).flat_map(|x| Fq::from(x + 7).0.0).collect();
        // 3072 values for 1024 slots.
        dev.trace_start(
            &mut sess,
            &state,
            &coeffs,
            TracePass::Insert { lane: steps },
        )
        .expect("insert");
        assert!(dev.trace_wait(&sess).is_none());
    }

    /// Device memory may be freed on a thread that has made no device call.
    #[test]
    fn buffers_freed_on_a_fresh_thread_leave_the_device_usable() {
        let Some(dev) = device() else { return };
        let comb = |n: u64| {
            let sc: Vec<u64> = (0..n).flat_map(|k| fr(k).into_bigint().0).collect();
            dev.comb_compressed(&sc, false, false, &mut Vec::new())
                .expect("comb");
        };
        let sess = dev.trace_session(2, 12, 10).expect("session");
        std::thread::scope(|s| {
            s.spawn(move || drop(sess));
        });
        comb(8);
        // A batch of another size frees the cached scratch before its first device call.
        std::thread::scope(|s| {
            s.spawn(|| comb(16));
        });
        comb(8);
    }

    #[test]
    fn comb_table_matches_scalar_multiplication() {
        let Some(dev) = device() else { return };
        let (w, n_win) = (5usize, 51usize);
        let half = 1usize << (w - 1);
        let one = Fq::one().0.0;
        let consts = dev
            .upload(&[(-Fq::from(2u64)).into_bigint().0].concat())
            .expect("consts");
        // Entry `i` of a table is this multiple of the generator.
        let multiple = |i: usize| {
            Fr::from(2u64).pow([(w * (i / half)) as u64]) * Fr::from((i % half + 1) as u64)
        };

        let pow: Vec<u64> = comb_window_powers::<ark_bn254::g1::Config>(w, n_win)
            .iter()
            .flat_map(|p| [p.x.0.0, p.y.0.0])
            .flatten()
            .collect();
        let one1 = dev.upload(&one).expect("one");
        let table = dev
            .comb_table(&pow, (w, n_win), &one1, &consts, false)
            .expect("G1 table");
        let table = dev.download(&table).expect("download");
        for (i, c) in table.as_chunks::<8>().0.iter().enumerate() {
            let want = (G1Projective::generator() * multiple(i)).into_affine();
            assert_eq!((limbs_fq(&c[0..4]), limbs_fq(&c[4..8])), (want.x, want.y));
        }
        assert_eq!(table.len(), n_win * half * 8);

        let pow: Vec<u64> = comb_window_powers::<ark_bn254::g2::Config>(w, n_win)
            .iter()
            .flat_map(|p| [p.x.c0.0.0, p.x.c1.0.0, p.y.c0.0.0, p.y.c1.0.0])
            .flatten()
            .collect();
        let one2 = dev.upload(&[one, [0u64; 4]].concat()).expect("one");
        let table = dev
            .comb_table(&pow, (w, n_win), &one2, &consts, true)
            .expect("G2 table");
        let table = dev.download(&table).expect("download");
        for (i, c) in table.as_chunks::<16>().0.iter().enumerate() {
            let want = (G2Projective::generator() * multiple(i)).into_affine();
            assert_eq!(
                (limbs_fq2(&c[0..8]), limbs_fq2(&c[8..16])),
                (want.x, want.y)
            );
        }
        assert_eq!(table.len(), n_win * half * 16);
    }
}
