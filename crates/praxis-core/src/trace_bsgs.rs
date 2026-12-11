//! Trace-based baby-step giant-step discrete log for BN254 `GT`.
//!
//! Pairing outputs lie in the cyclotomic subgroup of `Fq12`, where conjugation is inversion.
//! The twelve conjugates of an element `g` over `Fq` therefore pair up as inverses, its
//! characteristic polynomial is palindromic, and every `Fq`-linear coordinate follows that
//! polynomial's recurrence along `x_n = h * g^n`. For `phi(x) = x.c0.c0.c0`, which `x` and
//! `x^-1` share:
//!
//! `phi_(n+12) = k1 (phi_(n+11) + phi_(n+1)) + k2 (phi_(n+10) + phi_(n+2)) + ...
//!             + k5 (phi_(n+7) + phi_(n+5)) + k6 phi_(n+6) - phi_n`
//!
//! Baby steps (`g^n`) and giant steps (`h * G^k`) then cost six `Fq` multiplications instead
//! of an `Fq12` multiplication, and one stored value covers `+n` and `-n`. This is the
//! recurrence of `ark_bn254_metal::xtr_bsgs`; here it runs on the CPU or a CUDA/HIP device
//! against a table sized by the caller's budget. Giant steps run from the centre outwards
//! because honest `t` is concentrated around zero. Every candidate is verified with a full
//! exponentiation, so a returned `t` is always exact.

use ark_bn254::{Fq, Fq2, Fq6, Fq12};
use ark_ff::{AdditiveGroup, Field, One, Zero};
use rayon::prelude::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Values a walker keeps: the order of the recurrence.
const WINDOW: usize = 12;
/// Values per walker and batch on the CPU.
const CHAIN: usize = 682 * WINDOW;
/// Values per walker and launch on a device.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEVICE_CHAIN: usize = 85 * WINDOW;
/// Most walkers in a device launch.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEVICE_WALKERS: usize = 1 << 14;
/// Bytes per table slot.
const SLOT_BYTES: u64 = 8;
/// Target load factor of the table.
const LOAD: f64 = 0.7;
/// Smallest table worth building, as a power-of-two fraction of the ideal size. The search
/// time grows linearly as the table shrinks; a table more than `2^4` times smaller than ideal
/// measured slower than the Kangaroo search it replaces.
const MAX_SHRINK_LOG2: u32 = 4;
/// Ranges of `2^100` and above are not searched.
const MAX_RANGE: u128 = 1 << 100;

/// The coordinate the search follows.
#[inline(always)]
fn phi(x: &Fq12) -> Fq {
    x.c0.c0.c0
}

#[inline(always)]
fn key(a: &Fq) -> u64 {
    (a.0).0[0] ^ (a.0).0[1].rotate_left(32)
}

#[inline(always)]
fn prefetch(p: *const AtomicU64) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: prefetch has no architectural side effects, even for invalid addresses.
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

struct Table {
    slots: Vec<AtomicU64>,
    mask: usize,
}

impl Table {
    /// Zeroed table of `2^log2` slots, or `None` when the allocation fails.
    fn new(log2: u32) -> Option<Self> {
        let n = 1usize << log2;
        let layout = std::alloc::Layout::array::<AtomicU64>(n).ok()?;
        // SAFETY: the layout is non-zero-sized; an all-zero bit pattern is a valid
        // `AtomicU64`, and the pointer comes from the global allocator with this layout.
        let slots = unsafe {
            let p = std::alloc::alloc_zeroed(layout) as *mut AtomicU64;
            if p.is_null() {
                return None;
            }
            Vec::from_raw_parts(p, n, n)
        };
        Some(Self { slots, mask: n - 1 })
    }

    #[inline(always)]
    fn atoms(&self) -> &[AtomicU64] {
        &self.slots
    }

    #[inline(always)]
    fn insert(&self, k: u64, n: u32) {
        let at = self.atoms();
        let entry = (k & 0xffff_ffff_0000_0000) | (n as u64 + 1);
        let mut i = (k as usize) & self.mask;
        loop {
            if at[i].load(Ordering::Relaxed) == 0
                && at[i]
                    .compare_exchange(0, entry, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                return;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn lookup(&self, k: u64, mut hit: impl FnMut(u32)) {
        let at = self.atoms();
        let tag = k >> 32;
        let mut i = (k as usize) & self.mask;
        loop {
            let e = at[i].load(Ordering::Relaxed);
            if e == 0 {
                return;
            }
            if e >> 32 == tag {
                hit((e as u32).wrapping_sub(1));
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Baby-step count that minimises the expected work for an expected `|t|` of `expected_abs`.
fn ideal_baby_steps(max_abs: u128, expected_abs: f64) -> u64 {
    let e = expected_abs.clamp(1.0, (max_abs as f64).max(1.0));
    (e.sqrt().ceil() as u64).max(1 << 10)
}

/// Slots (log2) of the table that holds `m` baby steps at the target load factor.
fn log2_slots_for(m: u64) -> u32 {
    ((m as f64 / LOAD).ceil() as u64)
        .next_power_of_two()
        .trailing_zeros()
}

/// Bytes of the table that makes [`find_t`] fastest for this search. A smaller budget still
/// works, more slowly, down to `1 / 2^MAX_SHRINK_LOG2` of this size.
pub(crate) fn ideal_table_bytes(max_abs: u128, expected_abs: f64) -> u64 {
    SLOT_BYTES << log2_slots_for(ideal_baby_steps(max_abs, expected_abs))
}

/// Slots (log2) the table may use under a budget of `table_bytes`, or `None` when the budget
/// is too small for a table worth building.
fn budget_log2_slots(m_ideal: u64, table_bytes: u64) -> Option<u32> {
    let budget_slots = table_bytes / SLOT_BYTES;
    if budget_slots == 0 {
        return None;
    }
    let max_log2 = budget_slots.ilog2().min(31);
    (max_log2 + MAX_SHRINK_LOG2 >= log2_slots_for(m_ideal)).then_some(max_log2)
}

/// Upper bound, in bytes, on the table [`find_t`] allocates under a budget of `table_bytes`;
/// `0` when it declines the search and allocates nothing.
pub(crate) fn planned_table_bytes(max_abs: u128, expected_abs: f64, table_bytes: u64) -> u64 {
    let m_ideal = ideal_baby_steps(max_abs, expected_abs);
    match budget_log2_slots(m_ideal, table_bytes) {
        Some(max_log2) if max_abs < MAX_RANGE => {
            SLOT_BYTES << max_log2.min(log2_slots_for(m_ideal))
        }
        _ => 0,
    }
}

fn pow_i128(base: &Fq12, e: i128) -> Fq12 {
    let a = e.unsigned_abs();
    let mut r = base.pow([a as u64, (a >> 64) as u64]);
    if e < 0 {
        r.conjugate_in_place();
    }
    r
}

/// Coefficients `k1..k6` of the recurrence along the powers of `g` (see the module docs).
///
/// With `r_i = g^(p^i) + g^-(p^i)` for `i` in `0..6`, the characteristic polynomial of `g` is
/// `X^6 Q(X + 1/X)` for `Q(T) = prod (T - r_i)`, whose coefficients lie in `Fq`.
fn recurrence_coeffs(g: &Fq12) -> [Fq; 6] {
    // Q, lowest coefficient first.
    let mut q = [Fq6::ZERO; 7];
    q[0] = Fq6::ONE;
    let mut conj = *g;
    for deg in 0..6 {
        let r = conj.c0.double();
        for j in (1..=deg + 1).rev() {
            q[j] = q[j - 1] - q[j] * r;
        }
        q[0] = -(q[0] * r);
        conj.frobenius_map_in_place(1);
    }
    debug_assert!(
        q.iter()
            .all(|c| c.c1.is_zero() && c.c2.is_zero() && c.c0.c1.is_zero())
    );
    // `X^6 (X + 1/X)^j` puts `binom(j, (j - d) / 2)` on `X^(6 + d)` and on `X^(6 - d)`; `k_i`
    // is minus the coefficient at distance `d = 6 - i` from the centre.
    let binom = |n: u64, r: u64| (0..r).fold(1u64, |b, i| b * (n - i) / (i + 1));
    std::array::from_fn(|idx| {
        let d = 5 - idx;
        let c: Fq = (d..=6)
            .step_by(2)
            .map(|j| q[j].c0.c0 * Fq::from(binom(j as u64, ((j - d) / 2) as u64)))
            .sum();
        -c
    })
}

/// Emits one key per value from a walker's window (its next [`WINDOW`] values, oldest first)
/// and leaves the window on the values that follow. `out.len()` is a multiple of [`WINDOW`].
#[inline]
fn chain_keys(window: &mut [Fq], k: &[Fq; 6], out: &mut [u64]) {
    let w: &mut [Fq; WINDOW] = window.try_into().expect("one window");
    debug_assert!(out.len().is_multiple_of(WINDOW));
    for group in out.as_chunks_mut::<WINDOW>().0 {
        for j in 0..WINDOW {
            let at = |off: usize| w[(j + off) % WINDOW];
            let old = w[j];
            group[j] = key(&old);
            let pairs = [
                at(11) + at(1),
                at(10) + at(2),
                at(9) + at(3),
                at(8) + at(4),
                at(7) + at(5),
                at(6),
            ];
            w[j] = Fq::sum_of_products(k, &pairs) - old;
        }
    }
}

/// The 12 `Fq` coordinates of an `Fq12` element in tower order.
#[inline(always)]
fn fq12_coords(a: &Fq12) -> [Fq; 12] {
    [
        a.c0.c0.c0, a.c0.c0.c1, a.c0.c1.c0, a.c0.c1.c1, a.c0.c2.c0, a.c0.c2.c1, a.c1.c0.c0,
        a.c1.c0.c1, a.c1.c1.c0, a.c1.c1.c1, a.c1.c2.c0, a.c1.c2.c1,
    ]
}

/// Linear weights `w` such that `phi(a * b) == Fq::sum_of_products(&fq12_coords(a), &w)`
/// for all `a` in BN254 `Fq12`. Costs 12 `Fq` multiplies with one reduction per window entry
/// instead of a full `Fq12` multiplication (54 `Fq` multiplies).
fn phi_mul_weights(b: &Fq12) -> [Fq; 12] {
    // BN254 Fq6 non-residue is xi = 9 + u over Fq2 = Fq[u] / (u^2 + 1).
    let nr = |y: Fq2| {
        let y0_9 = y.c0.double().double().double() + y.c0;
        let y1_9 = y.c1.double().double().double() + y.c1;
        Fq2::new(y0_9 - y.c1, y.c0 + y1_9)
    };
    let t0 = b.c0.c0;
    let t1 = nr(b.c0.c2);
    let t2 = nr(b.c0.c1);
    let t3 = nr(b.c1.c2);
    let t4 = nr(b.c1.c1);
    let t5 = nr(b.c1.c0);
    [
        t0.c0, -t0.c1, t1.c0, -t1.c1, t2.c0, -t2.c1, t3.c0, -t3.c1, t4.c0, -t4.c1, t5.c0, -t5.c1,
    ]
}

/// Precomputed `phi_mul_weights(step^q)` for `q = 1..WINDOW`.
fn step_window_weights(step: &Fq12) -> [[Fq; 12]; WINDOW - 1] {
    let mut cur = *step;
    std::array::from_fn(|q| {
        let w = phi_mul_weights(&cur);
        if q + 2 < WINDOW {
            cur *= step;
        }
        w
    })
}

/// Fills one walker's `WINDOW` values `phi(start * step^q)` for `q = 0..WINDOW`.
#[inline]
fn fill_window(out: &mut [Fq], start: &Fq12, weights: &[[Fq; 12]; WINDOW - 1]) {
    let coords = fq12_coords(start);
    out[0] = phi(start);
    for q in 1..WINDOW {
        out[q] = Fq::sum_of_products(&coords, &weights[q - 1]);
    }
}

/// Baby-pass windows: walker `i` starts at `base^(i * lane)` and steps by `base`.
fn baby_windows(base: &Fq12, walkers: usize, lane: usize) -> Vec<Fq> {
    const CHUNK: usize = 64;
    let weights = step_window_weights(base);
    let stride = base.pow([lane as u64]);
    let mut out = vec![Fq::ZERO; walkers * WINDOW];
    out.par_chunks_mut(CHUNK * WINDOW)
        .enumerate()
        .for_each(|(c, buf)| {
            let lo = c * CHUNK;
            let cnt = buf.len() / WINDOW;
            let mut cur = base.pow([(lo * lane) as u64]);
            for (k, slot) in buf.as_chunks_mut::<WINDOW>().0.iter_mut().enumerate() {
                fill_window(slot, &cur, &weights);
                if k + 1 < cnt {
                    cur *= stride;
                }
            }
        });
    out
}

/// Giant-pass windows: even walker `2i` starts at `target * giant^i` (stepping by `lane_step`),
/// odd walker `2i + 1` starts at `target * giant^(-i - 1)` (stepping by `lane_step_inv`).
fn giant_windows(
    target: &Fq12,
    giant: &Fq12,
    lane_step: &Fq12,
    lane_step_inv: &Fq12,
    walkers: usize,
) -> Vec<Fq> {
    const CHUNK: usize = 64;
    debug_assert!(walkers.is_multiple_of(2));
    let w_even = step_window_weights(lane_step);
    let w_odd = step_window_weights(lane_step_inv);
    let mut giant_inv = *giant;
    giant_inv.conjugate_in_place();
    let mut out = vec![Fq::ZERO; walkers * WINDOW];
    out.par_chunks_mut(2 * CHUNK * WINDOW)
        .enumerate()
        .for_each(|(c, buf)| {
            let lo = c * CHUNK;
            let pairs = buf.len() / (2 * WINDOW);
            let mut cur_e = *target * giant.pow([lo as u64]);
            let mut cur_o = *target * giant_inv.pow([(lo + 1) as u64]);
            for (k, pair_buf) in buf
                .as_chunks_mut::<{ 2 * WINDOW }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let (e_slot, o_slot) = pair_buf.split_at_mut(WINDOW);
                fill_window(e_slot, &cur_e, &w_even);
                fill_window(o_slot, &cur_o, &w_odd);
                if k + 1 < pairs {
                    cur_e *= giant;
                    cur_o *= giant_inv;
                }
            }
        });
    out
}

/// Runs the two passes of a search for walkers that each follow one sequence: the baby pass
/// stores every value in a table the engine keeps, the giant pass looks values up in it.
trait Engine {
    /// Walkers and values per walker in a batch; the latter is a multiple of [`WINDOW`].
    fn shape(&self) -> (usize, usize);
    /// The baby pass: `batches` batches from one window per walker, into an empty table of
    /// `2^log2` slots. Value `q` of walker `i` is stored as baby step
    /// `i * batches * steps + q`.
    fn baby(&mut self, log2: u32, windows: Vec<Fq>, coeffs: &[Fq; 6], batches: usize)
    -> Option<()>;
    /// Loads the giant walkers' windows and queues their first batch.
    fn giant(&mut self, windows: Vec<Fq>, coeffs: &[Fq; 6]) -> Option<()>;
    /// Completes the queued giant batch: `hits` receives `(place, baby step)` for every
    /// stored baby step that value `place = walker * steps + q` of the batch may equal. With
    /// `more`, queues the batch that follows.
    fn giant_next(&mut self, hits: &mut Vec<(usize, u32)>, more: bool) -> Option<()>;
}

struct CpuEngine {
    walkers: usize,
    steps: usize,
    table: Option<Table>,
    windows: Vec<Fq>,
    coeffs: [Fq; 6],
}

impl CpuEngine {
    fn new(walkers: usize, steps: usize) -> Self {
        Self {
            walkers,
            steps,
            table: None,
            windows: Vec::new(),
            coeffs: [Fq::ZERO; 6],
        }
    }
}

impl Engine for CpuEngine {
    fn shape(&self) -> (usize, usize) {
        (self.walkers, self.steps)
    }
    fn baby(
        &mut self,
        log2: u32,
        mut windows: Vec<Fq>,
        coeffs: &[Fq; 6],
        batches: usize,
    ) -> Option<()> {
        (windows.len() == self.walkers * WINDOW).then_some(())?;
        let table = Table::new(log2)?;
        let steps = self.steps;
        windows.par_chunks_mut(WINDOW).enumerate().for_each_init(
            || vec![0u64; steps],
            |keys, (i, w)| {
                let at = table.atoms();
                for r in 0..batches {
                    chain_keys(w, coeffs, keys);
                    let n0 = (i * batches + r) * steps;
                    for (s, &k) in keys.iter().enumerate() {
                        if let Some(&ahead) = keys.get(s + 12) {
                            prefetch(&at[(ahead as usize) & table.mask]);
                        }
                        table.insert(k, (n0 + s) as u32);
                    }
                }
            },
        );
        self.table = Some(table);
        Some(())
    }
    fn giant(&mut self, windows: Vec<Fq>, coeffs: &[Fq; 6]) -> Option<()> {
        (windows.len() == self.walkers * WINDOW).then_some(())?;
        self.windows = windows;
        self.coeffs = *coeffs;
        Some(())
    }
    fn giant_next(&mut self, hits: &mut Vec<(usize, u32)>, _more: bool) -> Option<()> {
        let (table, coeffs, steps) = (self.table.as_ref()?, self.coeffs, self.steps);
        let found = Mutex::new(Vec::new());
        self.windows
            .par_chunks_mut(WINDOW)
            .enumerate()
            .for_each_init(
                || vec![0u64; steps],
                |keys, (w, window)| {
                    let at = table.atoms();
                    chain_keys(window, &coeffs, keys);
                    for (s, &k) in keys.iter().enumerate() {
                        if let Some(&ahead) = keys.get(s + 12) {
                            prefetch(&at[(ahead as usize) & table.mask]);
                        }
                        table.lookup(k, |j| {
                            found.lock().expect("hits lock").push((w * steps + s, j))
                        });
                    }
                },
            );
        *hits = found.into_inner().expect("hits lock");
        Some(())
    }
}

/// Chains on a device, which also keeps the table: the host only checks the few values a
/// giant batch finds in it.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
struct CudaEngine {
    ctx: &'static crate::gpu::GpuContext,
    sess: Option<crate::gpu::TraceSession>,
    walkers: usize,
    steps: usize,
    raw: Vec<u64>,
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
impl CudaEngine {
    fn new(ctx: &'static crate::gpu::GpuContext, walkers: usize, steps: usize) -> Self {
        Self {
            ctx,
            sess: None,
            walkers,
            steps,
            raw: Vec::new(),
        }
    }
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
impl Engine for CudaEngine {
    fn shape(&self) -> (usize, usize) {
        (self.walkers, self.steps)
    }
    fn baby(
        &mut self,
        log2: u32,
        windows: Vec<Fq>,
        coeffs: &[Fq; 6],
        batches: usize,
    ) -> Option<()> {
        use crate::gpu::TracePass;
        let ctx = self.ctx;
        let mut sess = crate::gpu::cuda_trace_session(ctx, self.walkers, self.steps, log2)?;
        let lane = batches.checked_mul(self.steps)?;
        crate::gpu::cuda_trace_start(ctx, &mut sess, &windows, coeffs, TracePass::Insert { lane })?;
        for _ in 1..batches {
            crate::gpu::cuda_trace_continue(ctx, &mut sess)?;
        }
        crate::gpu::cuda_trace_wait(ctx, &sess)?;
        self.sess = Some(sess);
        Some(())
    }
    fn giant(&mut self, windows: Vec<Fq>, coeffs: &[Fq; 6]) -> Option<()> {
        let pass = crate::gpu::TracePass::Lookup;
        crate::gpu::cuda_trace_start(self.ctx, self.sess.as_mut()?, &windows, coeffs, pass)
    }
    fn giant_next(&mut self, hits: &mut Vec<(usize, u32)>, more: bool) -> Option<()> {
        let sess = self.sess.as_mut()?;
        crate::gpu::cuda_trace_hits(self.ctx, sess, &mut self.raw)?;
        if more {
            crate::gpu::cuda_trace_continue(self.ctx, sess)?;
        }
        hits.clear();
        hits.extend(
            self.raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|h| (h[0] as usize, h[1] as u32)),
        );
        Some(())
    }
}

/// Finds `t` in `[-max_abs, max_abs]` with `target == base^t`, using a lookup table of at
/// most `table_bytes` bytes.
///
/// Returns `None` when the method does not apply (inputs outside the cyclotomic subgroup, a
/// range that does not fit, or a table budget too small to beat the generic search),
/// `Some(None)` when no such `t` exists in the range, and `Some(Some(t))` for a verified
/// solution. `expected_abs` is the expected `|t|` and only tunes the baby/giant split.
pub(crate) fn find_t(
    target: &Fq12,
    base: &Fq12,
    max_abs: u128,
    expected_abs: f64,
    table_bytes: u64,
) -> Option<Option<i128>> {
    let is_cyclotomic = |x: &Fq12| {
        let mut c = *x;
        c.conjugate_in_place();
        c * x == Fq12::one()
    };
    let m_ideal = ideal_baby_steps(max_abs, expected_abs);
    let max_log2 = budget_log2_slots(m_ideal, table_bytes)?;
    if max_abs >= MAX_RANGE || !is_cyclotomic(base) || !is_cyclotomic(target) {
        return None;
    }
    let m_cap = ((1u64 << max_log2) as f64 * LOAD) as u64;
    let m_target = m_ideal.min(m_cap) as usize;

    // A device keeps the table in its own memory, as far as that has room for the budget.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if m_target >= 1 << 20
        && let Some(ctx) = crate::gpu::GpuContext::global()
    {
        let dev_log2 = max_log2.min(crate::gpu::cuda_trace_table_log2(ctx));
        if dev_log2 + MAX_SHRINK_LOG2 >= log2_slots_for(m_ideal) {
            let m_dev = m_ideal.min(((1u64 << dev_log2) as f64 * LOAD) as u64) as usize;
            let walkers = (DEVICE_WALKERS.min(m_dev / DEVICE_CHAIN) & !1).max(2);
            let mut eng = CudaEngine::new(ctx, walkers, DEVICE_CHAIN);
            if let Some(res) = search(&mut eng, target, base, max_abs, m_dev, dev_log2) {
                return Some(res);
            }
        }
    }
    let steps = (CHAIN.min(m_target / 2) / WINDOW).max(1) * WINDOW;
    let walkers = ((rayon::current_num_threads().max(1) * 4).min(m_target / steps) & !1).max(2);
    let mut eng = CpuEngine::new(walkers, steps);
    search(&mut eng, target, base, max_abs, m_target, max_log2)
}

/// Returns `None` only when the engine or the table allocation fails, or the range needs
/// more giant-step batches than fit in a `usize`.
fn search(
    eng: &mut dyn Engine,
    target: &Fq12,
    base: &Fq12,
    max_abs: u128,
    m_target: usize,
    max_log2: u32,
) -> Option<Option<i128>> {
    let (walkers, steps) = eng.shape();
    let batch = walkers * steps;
    // Baby count rounded down to whole batches (never below one batch).
    let m = (m_target / batch).max(1) * batch;
    let log2 = log2_slots_for(m as u64).clamp(4, max_log2.max(4));
    if m as u64 >= 1u64 << 32 || (m as u64) > (1u64 << log2) * 9 / 10 {
        return None;
    }
    let pow_u = |x: &Fq12, e: usize| x.pow([e as u64]);

    // Baby steps: a_n = phi(base^n) for n in [0, m). Walker i covers `lane` consecutive n
    // from i * lane.
    let s_baby = crate::prof::span("dec.dlog.table.baby");
    let n_baby_batches = m / batch;
    let lane = n_baby_batches * steps;
    eng.baby(
        log2,
        baby_windows(base, walkers, lane),
        &recurrence_coeffs(base),
        n_baby_batches,
    )?;
    drop(s_baby);

    // Giant steps: b_k = phi(target * G^k) with G = base^M, M = 2m - 1.
    // b_k == a_j  <=>  target * G^k == base^(+-j)  <=>  t == +-j - k*M.
    // The walkers move outwards together: with H = walkers / 2 and q counting a walker's
    // values, even walker 2i covers k = i + q*H and odd walker 2i + 1 covers k = -(i + q*H) - 1.
    // Both kinds step by G^(+-H), which share one recurrence.
    let _s_giant = crate::prof::span("dec.dlog.table.giant");
    let big_m = (2 * m - 1) as u128;
    let giant = pow_u(base, big_m as usize);
    let half = walkers / 2;
    let lane_step = pow_u(&giant, half);
    let mut lane_step_inv = lane_step;
    lane_step_inv.conjugate_in_place();
    eng.giant(
        giant_windows(target, &giant, &lane_step, &lane_step_inv, walkers),
        &recurrence_coeffs(&lane_step),
    )?;
    let k_max = max_abs / big_m + 2;
    let n_batches = usize::try_from(k_max / (half * steps) as u128)
        .ok()?
        .checked_add(1)?;
    let found = AtomicBool::new(false);
    let answer: Mutex<Option<i128>> = Mutex::new(None);
    let mut hits = Vec::new();
    for r in 0..n_batches {
        let more = r + 1 < n_batches;
        eng.giant_next(&mut hits, more)?;
        hits.par_iter().for_each(|&(place, j)| {
            let (w, s) = (place / steps, place % steps);
            let q = r as u128 * steps as u128 + s as u128;
            let out = (q * half as u128 + (w / 2) as u128) as i128;
            let kk = if w % 2 == 0 { out } else { -out - 1 };
            for cand in [
                j as i128 - kk * big_m as i128,
                -(j as i128) - kk * big_m as i128,
            ] {
                if cand.unsigned_abs() <= max_abs && pow_i128(base, cand) == *target {
                    *answer.lock().expect("answer lock") = Some(cand);
                    found.store(true, Ordering::Relaxed);
                }
            }
        });
        if found.load(Ordering::Relaxed) {
            // Drain the batch queued above before the session is dropped.
            if more {
                eng.giant_next(&mut hits, false)?;
            }
            break;
        }
    }
    Some(*answer.lock().expect("answer lock"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Bn254, G1Affine, G2Affine};
    use ark_ec::{AffineRepr, pairing::Pairing};

    const MIB: u64 = 1 << 20;

    /// A search on the device, with shapes small enough to run several batches of both
    /// passes, finds what the same search on the CPU does.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn cuda_search_matches_cpu_search() {
        let Some(ctx) = crate::gpu::GpuContext::global() else {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no CUDA device came up"
            );
            eprintln!("no device; skipping");
            return;
        };
        let base = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let (walkers, steps, m_target, max_log2) = (16, 2 * WINDOW, 4 * 16 * 2 * WINDOW, 12);
        let max_abs = 3_000_000u128;
        for t in [0i128, 5, -1, 123_456, -2_999_999, 3_000_000, 3_000_001] {
            let target = pow_i128(&base, t);
            let want = Some((t.unsigned_abs() <= max_abs).then_some(t));
            let mut cuda = CudaEngine::new(ctx, walkers, steps);
            let got = search(&mut cuda, &target, &base, max_abs, m_target, max_log2);
            assert_eq!(got, want, "device, t={t}");
            let mut cpu = CpuEngine::new(walkers, steps);
            let got = search(&mut cpu, &target, &base, max_abs, m_target, max_log2);
            assert_eq!(got, want, "cpu, t={t}");
        }
    }

    /// The recurrence must reproduce `phi` along a geometric progression in `GT`.
    #[test]
    fn chain_follows_the_powers() {
        let e = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let (g, h) = (e.pow([0x1234_5678_9abc_def1u64]), e.pow([0xfeed_f00du64]));
        let coeffs = recurrence_coeffs(&g);
        let mut inv = g;
        inv.conjugate_in_place();
        assert_eq!(coeffs, recurrence_coeffs(&inv));
        let weights = step_window_weights(&g);
        let mut window = vec![Fq::ZERO; WINDOW];
        fill_window(&mut window, &h, &weights);
        let mut keys = vec![0u64; 3 * WINDOW];
        chain_keys(&mut window, &coeffs, &mut keys);
        let mut x = h;
        for (n, &k) in keys.iter().enumerate() {
            assert_eq!(k, key(&phi(&x)), "value {n}");
            x *= g;
        }
        let mut want_window = vec![Fq::ZERO; WINDOW];
        fill_window(&mut want_window, &x, &weights);
        assert_eq!(window, want_window);
    }

    #[test]
    fn finds_signed_offsets_and_rejects_out_of_range() {
        let base = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let max_abs = 40_000_000u128;
        for t in [
            0i128,
            1,
            -1,
            2047,
            -2048,
            1_234_567,
            -9_876_543,
            39_999_999,
            40_000_000,
            -40_000_000,
        ] {
            let target = pow_i128(&base, t);
            assert_eq!(
                find_t(&target, &base, max_abs, 1.0e6, MIB),
                Some(Some(t)),
                "t={t}"
            );
            assert_eq!(
                find_t(&target, &base, max_abs, 1.0, MIB),
                Some(Some(t)),
                "t={t}"
            );
        }
        // Large enough for the CUDA engine when one is available.
        let wide = 1u128 << 46;
        for t in [(1i128 << 44) + 12_345, -(1i128 << 45) - 7, -3] {
            let target = pow_i128(&base, t);
            let e = (1u64 << 42) as f64;
            assert_eq!(
                find_t(&target, &base, wide, e, 64 * MIB),
                Some(Some(t)),
                "t={t}"
            );
        }
        let outside = pow_i128(&base, 40_000_001);
        assert_eq!(find_t(&outside, &base, max_abs, 1.0e6, MIB), Some(None));
        let non_cyclotomic = base + Fq12::one();
        assert_eq!(find_t(&non_cyclotomic, &base, max_abs, 1.0e6, MIB), None);
    }

    #[test]
    fn table_budget_bounds_the_table_and_gates_the_method() {
        let base = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let max_abs = 1u128 << 40;
        let expected = (1u64 << 36) as f64;
        // sqrt(2^36) = 2^18 baby steps at load 0.7 need 2^19 slots.
        let ideal = ideal_table_bytes(max_abs, expected);
        assert_eq!(ideal, SLOT_BYTES << 19);

        let t = (1i128 << 35) + 99;
        let target = pow_i128(&base, t);
        assert_eq!(find_t(&target, &base, max_abs, expected, 0), None);
        // One step below the smallest table worth building.
        let floor = ideal >> MAX_SHRINK_LOG2;
        assert_eq!(find_t(&target, &base, max_abs, expected, floor - 1), None);
        // Degenerate zero-width bounds do not panic.
        assert!(ideal_table_bytes(0, 0.0) > 0);
        // Any budget from the floor upwards finds the same answer.
        for budget in [floor, ideal / 2, ideal, 64 * ideal] {
            assert_eq!(
                find_t(&target, &base, max_abs, expected, budget),
                Some(Some(t)),
                "budget={budget}"
            );
        }
    }
}
