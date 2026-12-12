use ark_ff::PrimeField;
use rand::Rng;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::groups::BilinearGroups;
use crate::params::{Params, i128_to_field, u128_to_field};

/// Uniform sample from `Fin g x (Fin N -> Fin g)`, mirroring `Praxis.SearchSample`
/// (`Praxis/Search.lean` and `Praxis/Algebra/Definitions/Sampler.lean`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchSample {
    pub w0: u64,
    pub w: Vec<u64>,
}

impl SearchSample {
    pub fn random<R: Rng>(params: &Params, rng: &mut R) -> Self {
        let w0 = rng.gen_range(0..params.g);
        let w = (0..params.n_vars)
            .map(|_| rng.gen_range(0..params.g))
            .collect();
        Self { w0, w }
    }

    /// `centerA (widths P) = (N * (g + 1) + 1) / 2` (exact integer division).
    pub fn center_a(params: &Params) -> i128 {
        let num = (params.n_vars as i128) * (params.g as i128 + 1) + 1;
        num / 2
    }

    /// `rInt w = centeredZ (widths P) w`, length `N + 1`.
    pub fn r_int(&self, params: &Params) -> Vec<i128> {
        self.r_int_iter(params).collect()
    }

    pub(crate) fn r_int_iter(&self, params: &Params) -> impl Iterator<Item = i128> {
        debug_assert_eq!(self.w.len(), params.n_vars);
        let tail = self.w.iter().map(|&wi| 2 + i128::from(wi));
        let r0 = Self::center_a(params) + 2 + i128::from(self.w0) - tail.clone().sum::<i128>() / 2;
        std::iter::once(r0).chain(tail)
    }

    /// `rField w = centeredF w`, length `N + 1` in prime field `F`.
    pub fn r_field<F: PrimeField>(&self, params: &Params) -> Vec<F> {
        self.r_int_iter(params).map(i128_to_field).collect()
    }
}

/// Exact integer floor `cX (toInt x) = floor(muX x)`, mirroring `Praxis.cX` (`Praxis/Search.lean`).
///
/// Works for any `x` with `x[i] in {0, 1}` (or general small non-negative integer coordinates).
pub fn c_x<F: PrimeField>(params: &Params, x: &[F]) -> i128 {
    debug_assert_eq!(x.len(), params.n_vars + 1);
    let center_a = SearchSample::center_a(params);
    // Since g is odd, h = (g + 1) / 2 + 1 is an exact integer.
    let h = (params.g as i128 + 1) / 2 + 1;
    let mut sum_2x_minus_1: i128 = 0;
    for &xi in &x[1..] {
        let val = xi.into_bigint().as_ref()[0] as i128;
        sum_2x_minus_1 += 2 * val - 1;
    }
    let num = 2 * (center_a + h) + sum_2x_minus_1 * h;
    num.div_euclid(2)
}

/// Exact Baby-Step Giant-Step discrete-log search in `B::GT` for `t in [-max_abs, max_abs]`
/// satisfying `target == t * base`.
///
/// Replaces Lean's naive linear scan `findT` (`Praxis/Dec.lean`) with `O(sqrt(max_abs))`
/// group operations while guaranteeing exact agreement on `[-max_abs, max_abs]`.
pub fn find_t_bsgs<B: BilinearGroups>(target: &B::GT, base: &B::GT, max_abs: u64) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    if B::gt_is_zero(base) {
        return if B::gt_is_zero(target) { Some(0) } else { None };
    }
    if B::gt_is_zero(target) {
        return Some(0);
    }

    let span = 2u128 * (max_abs as u128) + 1;
    let m = (span as f64).sqrt().ceil() as u64 + 1;

    let mut baby: HashMap<B::GT, u64> = HashMap::with_capacity(m as usize);
    let mut cur = B::gt_zero();
    for j in 0..m {
        baby.entry(cur.clone()).or_insert(j);
        cur = B::gt_add(&cur, base);
    }

    let giant_neg = B::gt_neg(&cur);
    let shift = B::gt_scalar_mul(base, i128_to_field::<B::Scalar>(max_abs as i128));
    let mut gamma = B::gt_add(target, &shift);

    let max_steps = (span / (m as u128)) + 2;
    for i in 0..max_steps {
        if let Some(&j) = baby.get(&gamma) {
            let s = i * (m as u128) + (j as u128);
            if s < span {
                return Some((s as i128) - (max_abs as i128));
            }
        }
        gamma = B::gt_add(&gamma, &giant_neg);
    }
    None
}

/// Distinguished-point key pairing the 64-bit `gt_u64_tag` with the exact `GT` element.
///
/// Hashing only the 8-byte `u64` tag avoids SipHashing 384-byte `Fq12` elements on every
/// DP table access while `PartialEq`/`Eq` preserves 100% exact `GT` equality.
pub(crate) struct DpKey<GT>(pub(crate) u64, pub(crate) GT);

impl<GT: PartialEq> PartialEq for DpKey<GT> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl<GT: Eq> Eq for DpKey<GT> {}

impl<GT> Hash for DpKey<GT> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

pub(crate) type DpTable<GT> = HashMap<DpKey<GT>, (bool, u128)>;

/// Low-memory Pollard's Kangaroo (lambda) discrete-log search in `B::GT` for
/// `t in [-max_abs, max_abs]` satisfying `target == t * base`.
///
/// Uses distinguished points (DP) and symmetric tame/wild walks with `O(sqrt(max_abs))`
/// expected group operations and negligible memory. Supports `max_abs` up to `u128`
/// (needed for `Params::main_bn254()` where `t_bound ~ 6.8e20`).
pub fn find_t_kangaroo<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    find_t_kangaroo_with_budget::<B>(target, base, max_abs, 16.0)
}

#[inline]
pub(crate) fn diff_u128_to_i128(s: u128, max_abs: u128) -> Option<i128> {
    if s >= max_abs {
        i128::try_from(s - max_abs).ok()
    } else {
        let abs_neg = max_abs - s;
        if abs_neg == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(abs_neg).ok().map(|v| -v)
        }
    }
}

#[inline]
#[cfg(test)]
pub(crate) fn parallel_kangaroo_layout(w: u128, num_threads: usize) -> (usize, u128, u128) {
    let sqrt_w = (w as f64).sqrt().max(4.0);
    let half_threads = ((num_threads / 2).max(1) as u128).min((w / 4).max(1)) as usize;
    let mean_jump = (((half_threads as f64) * sqrt_w / 2.0)
        .min((w as f64) / 8.0)
        .max(2.0) as u128)
        .min((w / 8).max(2));
    let stride = (w / (4u128 * (half_threads as u128))).max(1);
    (half_threads, mean_jump, stride)
}

fn find_t_kangaroo_with_budget<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
    step_factor: f64,
) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    if B::gt_is_zero(base) {
        return if B::gt_is_zero(target) { Some(0) } else { None };
    }
    if B::gt_is_zero(target) {
        return Some(0);
    }
    if max_abs <= 64 {
        return find_t_bsgs::<B>(target, base, max_abs as u64);
    }

    // Shift interval [-max_abs, max_abs] -> [0, W] where W = 2 * max_abs.
    // Solve `shifted = s * base` for `s in [0, W]`, then `t = s - max_abs`.
    let w = 2u128.saturating_mul(max_abs);
    let shift = B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(max_abs));
    let shifted = B::gt_add(target, &shift);

    // Choose mean jump size ~ sqrt(W) / 2 and 32 jump buckets.
    const NUM_JUMPS: usize = 32;
    let sqrt_w = (w as f64).sqrt().max(4.0);
    let mean_jump = (sqrt_w / 2.0).max(2.0) as u128;

    // Build well-spread pseudorandom jump sizes in [1, 2*mean_jump] with gcd = 1
    // (critical so tame and wild walks are never trapped in disjoint modular cosets!).
    let mut jump_sizes = [0u128; NUM_JUMPS];
    let mut jump_elems = Vec::with_capacity(NUM_JUMPS);
    let upper = (2 * mean_jump).max(4);
    let mut xof = blake3::Hasher::new()
        .update(b"zcash-praxis/kangaroo-jumps/v1")
        .update(&w.to_le_bytes())
        .finalize_xof();
    let mut buf = [0u8; 16];
    for (idx, slot) in jump_sizes.iter_mut().enumerate() {
        let j = match idx {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => {
                xof.fill(&mut buf);
                1 + (u128::from_le_bytes(buf) % upper)
            }
        };
        *slot = j;
        jump_elems.push(B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(j)));
    }

    // Distinguished point mask: store roughly 1 in 2^dp_bits steps so DP table stays tiny.
    let dp_bits = ((sqrt_w.log2() / 2.0).floor() as u32).clamp(1, 20);
    let dp_mask: u64 = (1u64 << dp_bits) - 1;

    // Tame kangaroo starts at W/2 (i.e., t = 0); Wild kangaroo starts at `shifted` (offset 0).
    // Interleave tame and wild steps so we terminate immediately on first DP collision.
    let mut tame_pos: u128 = w / 2;
    let mut tame_pt = B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(tame_pos));

    let mut wild_dist: u128 = 0;
    let mut wild_pt = shifted.clone();

    // Maps distinguished GT point -> (is_tame, distance_or_pos).
    let mut dps: DpTable<B::GT> = HashMap::new();

    // Generous step budget (~step_factor * sqrt(W) + 256) to make false negatives negligible for valid targets.
    let max_steps = ((step_factor * sqrt_w).ceil() as u64).saturating_add(256);

    for _ in 0..max_steps {
        // Step tame kangaroo
        let fp_t = B::gt_u64_tag(&tame_pt);
        if (fp_t & dp_mask) == 0 {
            let key = DpKey(fp_t, tame_pt.clone());
            if let Some(&(other_is_tame, other_val)) = dps.get(&key) {
                if !other_is_tame && tame_pos >= other_val {
                    let s = tame_pos - other_val;
                    if s <= w
                        && let Some(t) = diff_u128_to_i128(s, max_abs)
                        && B::gt_scalar_mul(base, i128_to_field::<B::Scalar>(t)) == *target
                    {
                        return Some(t);
                    }
                }
            } else {
                dps.insert(key, (true, tame_pos));
            }
        }
        let j_t = ((fp_t >> 32) as usize) & (NUM_JUMPS - 1);
        tame_pos = tame_pos.saturating_add(jump_sizes[j_t]);
        tame_pt = B::gt_add(&tame_pt, &jump_elems[j_t]);

        // Step wild kangaroo
        let fp_w = B::gt_u64_tag(&wild_pt);
        if (fp_w & dp_mask) == 0 {
            let key = DpKey(fp_w, wild_pt.clone());
            if let Some(&(other_is_tame, other_val)) = dps.get(&key) {
                if other_is_tame && other_val >= wild_dist {
                    let s = other_val - wild_dist;
                    if s <= w
                        && let Some(t) = diff_u128_to_i128(s, max_abs)
                        && B::gt_scalar_mul(base, i128_to_field::<B::Scalar>(t)) == *target
                    {
                        return Some(t);
                    }
                }
            } else {
                dps.insert(key, (false, wild_dist));
            }
        }
        let j_w = ((fp_w >> 32) as usize) & (NUM_JUMPS - 1);
        wild_dist = wild_dist.saturating_add(jump_sizes[j_w]);
        wild_pt = B::gt_add(&wild_pt, &jump_elems[j_w]);
    }

    None
}

/// Multi-threaded Pollard's Kangaroo discrete-log search using `num_threads` parallel
/// walkers sharing a synchronized distinguished-point table.
pub fn find_t_kangaroo_parallel<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
    num_threads: usize,
) -> Option<i128>
where
    B::GT: Eq + Hash + Send + Sync,
{
    find_t_kangaroo_parallel_staged::<B>(target, base, max_abs, num_threads, 32.0, true)
}

fn find_t_kangaroo_parallel_with_budget<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
    num_threads: usize,
    step_factor: f64,
) -> Option<i128>
where
    B::GT: Eq + Hash + Send + Sync,
{
    find_t_kangaroo_parallel_staged::<B>(target, base, max_abs, num_threads, step_factor, false)
}

/// Whether this build uses the shared CUDA/HIP Kangaroo kernels.
const CUDA_KANGAROO: bool = cfg!(all(
    any(feature = "cuda", feature = "hip"),
    not(target_os = "macos")
));

/// `last_stage` marks the search after which nothing else is tried.
fn find_t_kangaroo_parallel_staged<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
    num_threads: usize,
    step_factor: f64,
    last_stage: bool,
) -> Option<i128>
where
    B::GT: Eq + Hash + Send + Sync,
{
    if num_threads <= 1 || max_abs <= 1_000 {
        return find_t_kangaroo_with_budget::<B>(target, base, max_abs, step_factor);
    }
    if B::gt_is_zero(base) {
        return if B::gt_is_zero(target) { Some(0) } else { None };
    }
    if B::gt_is_zero(target) {
        return Some(0);
    }
    match B::try_gpu_kangaroo_parallel(target, base, max_abs, step_factor) {
        Some(Some(t)) => return Some(t),
        // A CUDA walk that ran out of steps (or of room for distinguished points) has not
        // shown that there is no solution. An earlier stage moves on to the next one; the
        // last stage hands over to the CPU walk. The Metal backend keeps its behaviour.
        Some(None) if !(last_stage && CUDA_KANGAROO) => return None,
        _ => {}
    }
    find_t_kangaroo_parallel_cpu::<B>(target, base, max_abs, num_threads, step_factor)
}

pub(crate) fn find_t_kangaroo_parallel_cpu<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    max_abs: u128,
    num_threads: usize,
    step_factor: f64,
) -> Option<i128>
where
    B::GT: Eq + Hash + Send + Sync,
{
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    // Galbraith-Pollard-Ruprai (2010) 3-Kangaroo:
    // Searches `t in [-max_abs, +max_abs]` using three forward-drifting herds:
    //   - `Tame`    starting across `[max_abs / 4, 3 * max_abs / 4)`
    //   - `WildPos` starting at `+target + offset` (position `t + offset`)
    //   - `WildNeg` starting at `-target + offset` (position `-t + offset`)
    // Since `max(t, -t) = |t| in [0, max_abs]`, one of the two Wild herds is guaranteed
    // to lie in `[0, max_abs]` (half the interval width `M` instead of `2M`), and
    // `WildPos <-> WildNeg` collisions directly yield `2t = d_neg - d_pos`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Herd {
        Tame,
        WildPos,
        WildNeg,
    }

    const NUM_JUMPS: usize = 32;
    const NUM_ESCAPES: usize = 32;

    let n_threads = num_threads.max(3);
    // Effective half-interval width M = max_abs (one of ±t lies in [0, M]).
    let m_width = max_abs.max(2);
    let sqrt_m = (m_width as f64).sqrt().max(4.0);
    let per_herd = (n_threads / 3).max(1);
    let total_walkers = 3 * per_herd;
    // Optimal GPR 3-kangaroo mean jump ~ (total_walkers / 3) * sqrt(M) / 2, scaled by herd count.
    let mean_jump =
        (((total_walkers as f64) * sqrt_m / 4.0).round() as u128).clamp(4, (m_width / 4).max(4));
    let stride = (m_width / (4 * (per_herd as u128)).max(1)).max(1);
    let upper = (2 * mean_jump).max(4);

    let neg_target = B::gt_neg(target);

    let mut jump_sizes = [0u128; NUM_JUMPS];
    let mut jump_elems = Vec::with_capacity(NUM_JUMPS);
    let mut xof = blake3::Hasher::new()
        .update(b"zcash-praxis/kangaroo-3herd-jumps/v1")
        .update(&m_width.to_le_bytes())
        .finalize_xof();
    let mut buf = [0u8; 16];
    for (idx, slot) in jump_sizes.iter_mut().enumerate() {
        let j = match idx {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => {
                xof.fill(&mut buf);
                1 + (u128::from_le_bytes(buf) % upper)
            }
        };
        *slot = j;
        jump_elems.push(B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(j)));
    }

    // Distinct large escape jumps around (2 * mean_jump)..=(8 * mean_jump) used to break
    // same-herd DP merges without altering the shared deterministic jump function J(P).
    let mut escape_dists = [0u128; NUM_ESCAPES];
    let mut escape_points = Vec::with_capacity(NUM_ESCAPES);
    let esc_min = (2 * mean_jump).max(1);
    let esc_max = 8u128
        .saturating_mul(mean_jump)
        .max(esc_min.saturating_add(NUM_ESCAPES as u128));
    let esc_range = (esc_max - esc_min).saturating_add(1);
    let mut esc_xof = blake3::Hasher::new()
        .update(b"praxis-kangaroo-3herd-escape")
        .update(&m_width.to_le_bytes())
        .finalize_xof();
    for idx in 0..NUM_ESCAPES {
        let d = loop {
            esc_xof.fill(&mut buf);
            let cand = esc_min + (u128::from_le_bytes(buf) % esc_range);
            if cand > 0 && !escape_dists[..idx].contains(&cand) {
                break cand;
            }
        };
        escape_dists[idx] = d;
        escape_points.push(B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(d)));
    }

    let dp_bits = ((sqrt_m.log2() / 2.0).floor() as u32).clamp(1, 20);
    let dp_mask: u64 = (1u64 << dp_bits) - 1;
    let sqrt_2m = ((2u128.saturating_mul(m_width)) as f64).sqrt().max(4.0);
    let max_steps_per_thread = ((step_factor * sqrt_2m / (total_walkers as f64)).ceil() as u64)
        .saturating_add((1u64 << dp_bits) * 4 + 512);

    type ThreeHerdDpTable<GT> = HashMap<DpKey<GT>, (Herd, u128)>;
    let dps: Mutex<ThreeHerdDpTable<B::GT>> = Mutex::new(HashMap::new());
    let found_flag = AtomicBool::new(false);
    let answer: Mutex<Option<i128>> = Mutex::new(None);

    let try_candidate = |t: i128| -> bool {
        if t.unsigned_abs() <= max_abs
            && B::gt_scalar_mul(base, i128_to_field::<B::Scalar>(t)) == *target
        {
            *answer.lock().unwrap() = Some(t);
            found_flag.store(true, Ordering::Relaxed);
            true
        } else {
            false
        }
    };

    std::thread::scope(|s| {
        for tid in 0..total_walkers {
            let herd = match tid % 3 {
                0 => Herd::Tame,
                1 => Herd::WildPos,
                _ => Herd::WildNeg,
            };
            let k_idx_usize = tid / 3;
            let k_idx = k_idx_usize as u128;
            let dps = &dps;
            let found_flag = &found_flag;
            let jump_elems = &jump_elems;
            let escape_dists = &escape_dists;
            let escape_points = &escape_points;
            let neg_target = &neg_target;
            let try_candidate = &try_candidate;

            s.spawn(move || {
                let offset = k_idx.saturating_mul(stride);
                let mut pos_or_dist = match herd {
                    Herd::Tame => (m_width / 2).saturating_add(offset),
                    Herd::WildPos | Herd::WildNeg => offset,
                };
                let mut pt = match herd {
                    Herd::Tame => B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(pos_or_dist)),
                    Herd::WildPos => {
                        let mut p = target.clone();
                        if offset > 0 {
                            let off_pt = B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(offset));
                            B::gt_add_assign(&mut p, &off_pt);
                        }
                        p
                    }
                    Herd::WildNeg => {
                        let mut p = neg_target.clone();
                        if offset > 0 {
                            let off_pt = B::gt_scalar_mul(base, u128_to_field::<B::Scalar>(offset));
                            B::gt_add_assign(&mut p, &off_pt);
                        }
                        p
                    }
                };
                let mut escapes_taken: usize = 0;

                for step in 0..max_steps_per_thread {
                    if (step & 63) == 0 && found_flag.load(Ordering::Relaxed) {
                        return;
                    }
                    let fp = B::gt_u64_tag(&pt);
                    if (fp & dp_mask) == 0 {
                        if found_flag.load(Ordering::Relaxed) {
                            return;
                        }
                        let dp_hit = {
                            let key = DpKey(fp, pt.clone());
                            let mut guard = dps.lock().unwrap();
                            if let Some(&entry) = guard.get(&key) {
                                Some(entry)
                            } else {
                                guard.insert(key, (herd, pos_or_dist));
                                None
                            }
                        };
                        if let Some((other_herd, other_val)) = dp_hit {
                            if other_herd != herd {
                                let cand_t: Option<i128> = match (herd, other_herd) {
                                    (Herd::Tame, Herd::WildPos) => {
                                        diff_u128_to_i128(pos_or_dist, other_val)
                                    }
                                    (Herd::WildPos, Herd::Tame) => {
                                        diff_u128_to_i128(other_val, pos_or_dist)
                                    }
                                    (Herd::Tame, Herd::WildNeg) => {
                                        diff_u128_to_i128(other_val, pos_or_dist)
                                    }
                                    (Herd::WildNeg, Herd::Tame) => {
                                        diff_u128_to_i128(pos_or_dist, other_val)
                                    }
                                    (Herd::WildPos, Herd::WildNeg) => {
                                        diff_u128_to_i128(other_val, pos_or_dist)
                                            .filter(|d| (d & 1) == 0)
                                            .map(|d| d >> 1)
                                    }
                                    (Herd::WildNeg, Herd::WildPos) => {
                                        diff_u128_to_i128(pos_or_dist, other_val)
                                            .filter(|d| (d & 1) == 0)
                                            .map(|d| d >> 1)
                                    }
                                    _ => None,
                                };
                                if let Some(t) = cand_t
                                    && try_candidate(t)
                                {
                                    return;
                                }
                            } else {
                                // Same-herd DP hit means this walker merged onto an existing
                                // same-herd trail; take a deterministic escape jump off-trail.
                                let esc_idx = (tid.wrapping_mul(13).wrapping_add(escapes_taken))
                                    & (NUM_ESCAPES - 1);
                                escapes_taken = escapes_taken.wrapping_add(1);
                                pos_or_dist = pos_or_dist.saturating_add(escape_dists[esc_idx]);
                                B::gt_add_assign(&mut pt, &escape_points[esc_idx]);
                                continue;
                            }
                        }
                    }
                    let j = ((fp >> 32) as usize) & (NUM_JUMPS - 1);
                    pos_or_dist = pos_or_dist.saturating_add(jump_sizes[j]);
                    B::gt_add_assign(&mut pt, &jump_elems[j]);
                }
            });
        }
    });

    answer.into_inner().unwrap()
}

/// Automatically select exact BSGS for small bounds (`<= 2^20`) or parallel low-memory
/// Pollard's Kangaroo for larger bounds.
pub fn find_t_auto<B: BilinearGroups>(target: &B::GT, base: &B::GT, max_abs: u128) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    if max_abs <= (1u128 << 20) {
        find_t_bsgs::<B>(target, base, max_abs as u64)
    } else {
        find_t_kangaroo_parallel::<B>(target, base, max_abs, rayon::current_num_threads())
    }
}

/// Honest-witness standard deviation `sigma_t ≈ sqrt((N + 4) / 48) * g` for `t = <r, x> - c_x`.
#[inline]
pub fn honest_t_sigma(n_vars: usize, g: u64) -> f64 {
    (((n_vars as f64 + 4.0) / 48.0).sqrt() * (g as f64)).max(1.0)
}

/// Progressive 3-stage sub-Gaussian discrete-log search in `B::GT` over `[-t_bound, +t_bound]`:
/// - Stage 0 searches `[-2 * sigma_t, +2 * sigma_t]` (when strictly narrower than `t_bound`
///   and above the BSGS threshold `2^20`), capturing `~95.45%` of honest witnesses in `sqrt(3)`
///   (`1.73x`) fewer Kangaroo steps (`step_factor = 6.0`).
/// - Stage 1 searches `[-6 * sigma_t, +6 * sigma_t]` (when strictly narrower than `t_bound`),
///   using BSGS if `<= 2^20` or parallel Kangaroo (`step_factor = 8.0`) otherwise.
/// - Stage 2 falls back to `find_t_auto::<B>(target, base, t_bound)` on miss (or when earlier
///   stages are skipped), preserving 100% worst-case completeness (`Praxis.correctness`).
pub fn find_t_auto_windowed<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    n_vars: usize,
    g: u64,
    t_bound: u128,
) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    find_t_auto_windowed_with_table::<B>(target, base, n_vars, g, t_bound, 0)
}

/// Width of the window the table search covers and the expected `|t|` inside it.
fn dlog_table_window(n_vars: usize, g: u64) -> (f64, f64) {
    let sigma_t = honest_t_sigma(n_vars, g);
    // E|t| = sigma * sqrt(2 / pi) for a centred normal.
    ((6.0 * sigma_t).ceil(), 0.8 * sigma_t)
}

/// Lookup-table size, in bytes, at which [`find_t_auto_windowed_with_table`] is fastest for
/// these parameters on BN254. A smaller table still helps, down to 1/16 of this size; a
/// larger budget is never used.
pub fn dlog_table_ideal_bytes(n_vars: usize, g: u64) -> u64 {
    let (wide_f, expected) = dlog_table_window(n_vars, g);
    crate::trace_bsgs::ideal_table_bytes(wide_f as u128, expected)
}

/// Upper bound, in bytes, on the lookup table [`find_t_auto_windowed_with_table`] allocates on
/// BN254 for these parameters under a budget of `table_bytes`: the smaller of the budget
/// (rounded down to a power of two) and [`dlog_table_ideal_bytes`], or `0` when the budget is
/// too small for a table and the search runs Kangaroo instead.
pub fn dlog_table_max_bytes(n_vars: usize, g: u64, t_bound: u128, table_bytes: u64) -> u64 {
    let (wide_f, expected) = dlog_table_window(n_vars, g);
    if !dlog_table_window_applies(wide_f, t_bound) {
        return 0;
    }
    crate::trace_bsgs::planned_table_bytes(wide_f as u128, expected, table_bytes)
}

/// Table searches that ran to completion, so tests can tell the table path from a fallback.
#[cfg(test)]
pub(crate) static TABLE_SEARCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Whether the `6 * sigma_t` window is worth a table search inside `[-t_bound, t_bound]`.
fn dlog_table_window_applies(wide_f: f64, t_bound: u128) -> bool {
    wide_f.is_finite() && wide_f > (1u128 << 20) as f64 && wide_f < (t_bound as f64)
}

/// [`find_t_auto_windowed`] with a lookup table of at most `table_bytes` bytes.
///
/// When the group has a structured search (BN254) and the budget is large enough to beat
/// Kangaroo, the whole `6 * sigma_t` window is searched centre-out with a baby-step
/// giant-step table instead of stages 0 and 1. With `table_bytes == 0` no table is allocated
/// and this is exactly [`find_t_auto_windowed`].
///
/// Every returned `t` satisfies `t * base == target`, so the budget never changes the value
/// found. It can change whether a value is found: the table search is exhaustive over the
/// window, whereas the Kangaroo stages it replaces give up after a bounded number of steps.
/// A table miss continues with the same full-range search as [`find_t_auto_windowed`].
pub fn find_t_auto_windowed_with_table<B: BilinearGroups>(
    target: &B::GT,
    base: &B::GT,
    n_vars: usize,
    g: u64,
    t_bound: u128,
    table_bytes: u64,
) -> Option<i128>
where
    B::GT: Eq + Hash,
{
    if B::gt_is_zero(base) {
        return if B::gt_is_zero(target) { Some(0) } else { None };
    }
    if B::gt_is_zero(target) {
        return Some(0);
    }

    let sigma_t = honest_t_sigma(n_vars, g);

    // Centre-out structured search over the whole 6-sigma window, when the caller allows a
    // table and the group offers one.
    let (wide_f, expected_abs) = dlog_table_window(n_vars, g);
    let mut windows_done = false;
    if table_bytes > 0 && dlog_table_window_applies(wide_f, t_bound) {
        let hit = crate::prof::time("dec.dlog.table", || {
            B::try_structured_dlog(target, base, wide_f as u128, expected_abs, table_bytes)
        });
        #[cfg(test)]
        if hit.is_some() {
            TABLE_SEARCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        match hit {
            Some(Some(t)) => return Some(t),
            Some(None) => windows_done = true,
            None => {}
        }
    }

    let stage0_f = (2.0 * sigma_t).ceil();
    let stage1_f = (6.0 * sigma_t).ceil();

    // Collect progressive bounds so GPU XTR BSGS builds the baby-step table ONCE and reuses
    // it across Stage 0 (±2σ_t), Stage 1 (±6σ_t), and Stage 2 (±t_bound).
    let mut gpu_bounds = Vec::with_capacity(3);
    if !windows_done && stage0_f.is_finite() && stage0_f > 0.0 && stage0_f < (t_bound as f64) {
        let b0 = (stage0_f as u128).max(1);
        if b0 > (1u128 << 20) && b0 < t_bound {
            gpu_bounds.push(b0);
        }
    }
    if !windows_done && stage1_f.is_finite() && stage1_f > 0.0 && stage1_f < (t_bound as f64) {
        let b1 = (stage1_f as u128).max(1);
        if b1 > (1u128 << 20) && b1 < t_bound && gpu_bounds.last().copied() != Some(b1) {
            gpu_bounds.push(b1);
        }
    }
    if t_bound > (1u128 << 20) {
        gpu_bounds.push(t_bound);
    }
    if !gpu_bounds.is_empty()
        && let Some(res) = B::try_gpu_windowed_dlog(target, base, &gpu_bounds)
    {
        return res;
    }

    if !windows_done && stage0_f.is_finite() && stage0_f > 0.0 && stage0_f < (t_bound as f64) {
        let stage0_bound = (stage0_f as u128).max(1);
        if stage0_bound > (1u128 << 20)
            && stage0_bound < t_bound
            && let Some(t) = crate::prof::time("dec.dlog.kangaroo_2sigma", || {
                find_t_kangaroo_parallel_with_budget::<B>(
                    target,
                    base,
                    stage0_bound,
                    rayon::current_num_threads(),
                    6.0,
                )
            })
        {
            return Some(t);
        }
    }

    if !windows_done && stage1_f.is_finite() && stage1_f > 0.0 && stage1_f < (t_bound as f64) {
        let stage1_bound = (stage1_f as u128).max(1);
        if stage1_bound < t_bound {
            let _s = crate::prof::span("dec.dlog.kangaroo_6sigma");
            let hit = if stage1_bound <= (1u128 << 20) {
                find_t_bsgs::<B>(target, base, stage1_bound as u64)
            } else {
                find_t_kangaroo_parallel_with_budget::<B>(
                    target,
                    base,
                    stage1_bound,
                    rayon::current_num_threads(),
                    8.0,
                )
            };
            if hit.is_some() {
                return hit;
            }
        }
    }

    crate::prof::time("dec.dlog.full_range", || {
        find_t_auto::<B>(target, base, t_bound)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groups::{Bn254Groups, ExpGroups};
    use crate::params::i128_to_fr;
    use ark_bn254::Fr;

    #[test]
    fn bsgs_finds_positive_negative_and_zero_t() {
        let base = Fr::from(1234567u64);
        for t in [-30i128, -17, -1, 0, 1, 13, 30] {
            let target = i128_to_fr(t) * base;
            let found = find_t_bsgs::<ExpGroups>(&target, &base, 30);
            assert_eq!(found, Some(t));
        }
        let out_of_range = i128_to_fr(35) * base;
        assert_eq!(find_t_bsgs::<ExpGroups>(&out_of_range, &base, 30), None);
    }

    #[test]
    fn kangaroo_finds_signed_offsets_in_exp_groups() {
        let base = Fr::from(987654321u64);
        let max_abs = 50_000u128;
        for t in [-42_123i128, -1337, -1, 0, 1, 7777, 49_999] {
            let target = i128_to_fr(t) * base;
            let found = find_t_kangaroo::<ExpGroups>(&target, &base, max_abs);
            assert_eq!(found, Some(t), "kangaroo failed at t={t}");
        }
    }

    #[test]
    fn kangaroo_finds_signed_offsets_on_real_bn254_gt() {
        let base = Bn254Groups::enc_t(Fr::from(42u64));
        let max_abs = 1_000u128;
        for t in [-512i128, 0, 389] {
            let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
            let found = find_t_kangaroo::<Bn254Groups>(&target, &base, max_abs);
            assert_eq!(found, Some(t), "BN254 kangaroo failed at t={t}");
        }
    }

    #[test]
    fn parallel_kangaroo_finds_signed_offsets() {
        let base = Fr::from(314159265u64);
        let max_abs = 80_000u128;
        for t in [-71_234i128, -99, 0, 65_432] {
            let target = i128_to_fr(t) * base;
            let found = find_t_kangaroo_parallel::<ExpGroups>(&target, &base, max_abs, 4);
            assert_eq!(found, Some(t), "parallel kangaroo failed at t={t}");
        }
    }

    #[test]
    fn find_t_auto_dispatches_parallel_kangaroo_above_bsgs_threshold() {
        let base = Fr::from(271828182u64);
        let max_abs = 2_000_000u128; // > 2^20 (1_048_576)
        for t in [-1_950_000i128, -1_048_577, -17, 0, 1_048_577, 1_876_543] {
            let target = i128_to_fr(t) * base;
            let found = find_t_auto::<ExpGroups>(&target, &base, max_abs);
            assert_eq!(found, Some(t), "find_t_auto failed at t={t}");
        }

        // Also exercise BN254 GT above 2^20
        let bn_base = Bn254Groups::enc_t(Fr::from(99u64));
        let bn_t = -1_300_000i128;
        let bn_target = Bn254Groups::gt_scalar_mul(&bn_base, i128_to_fr(bn_t));
        assert_eq!(
            find_t_auto::<Bn254Groups>(&bn_target, &bn_base, max_abs),
            Some(bn_t)
        );
    }

    #[test]
    fn find_t_auto_windowed_in_window_and_zero() {
        let base = Fr::from(1122334455u64);

        // Zero target and zero base edge cases
        assert_eq!(
            find_t_auto_windowed::<ExpGroups>(&Fr::from(0u64), &base, 64, 1_001, 2_000_000),
            Some(0)
        );
        assert_eq!(
            find_t_auto_windowed::<ExpGroups>(
                &Fr::from(0u64),
                &Fr::from(0u64),
                64,
                1_001,
                2_000_000
            ),
            Some(0)
        );
        assert_eq!(
            find_t_auto_windowed::<ExpGroups>(&base, &Fr::from(0u64), 64, 1_001, 2_000_000),
            None
        );

        // Case A: stage1_bound <= 2^20 (BSGS Stage 1)
        let n_vars_a = 16;
        let g_a = 1_001u64;
        let t_bound_a = 2_000_000u128;
        let sigma_a = honest_t_sigma(n_vars_a, g_a);
        let s1_a = (6.0 * sigma_a).ceil() as i128;
        assert!((s1_a as u128) <= (1u128 << 20));
        for t in [-s1_a, -100, 0, 100, s1_a] {
            let target = i128_to_fr(t) * base;
            assert_eq!(
                find_t_auto_windowed::<ExpGroups>(&target, &base, n_vars_a, g_a, t_bound_a),
                Some(t),
                "in-window BSGS Stage 1 failed at t={t}"
            );
        }

        // Case B: stage1_bound > 2^20 (parallel Kangaroo Stage 1)
        let n_vars_b = 16;
        let g_b = 300_001u64;
        let t_bound_b = 3_000_000u128;
        let sigma_b = honest_t_sigma(n_vars_b, g_b);
        let s1_b = (6.0 * sigma_b).ceil() as i128;
        assert!((s1_b as u128) > (1u128 << 20));
        assert!((s1_b as u128) < t_bound_b);
        for t in [-s1_b + 10, -500_000, 750_000, s1_b - 10] {
            let target = i128_to_fr(t) * base;
            assert_eq!(
                find_t_auto_windowed::<ExpGroups>(&target, &base, n_vars_b, g_b, t_bound_b),
                Some(t),
                "in-window parallel Kangaroo Stage 1 failed at t={t}"
            );
        }
    }

    #[test]
    fn find_t_auto_windowed_with_table_matches_tableless_search_on_bn254() {
        let base = Bn254Groups::enc_t(Fr::from(0x7ab1e_u64));
        let n_vars = 16;
        let g = 300_001u64;
        let t_bound = 3_000_000u128;
        let window = (6.0 * honest_t_sigma(n_vars, g)).ceil() as i128;
        assert!((window as u128) > (1u128 << 20) && (window as u128) < t_bound);
        let ideal = dlog_table_ideal_bytes(n_vars, g);
        assert!(ideal > 0 && ideal <= 1 << 20);
        // The reported table size is the budget capped at the ideal, or nothing at all.
        assert_eq!(dlog_table_max_bytes(n_vars, g, t_bound, 0), 0);
        assert_eq!(dlog_table_max_bytes(n_vars, g, t_bound, ideal / 32), 0);
        assert_eq!(
            dlog_table_max_bytes(n_vars, g, t_bound, ideal / 16),
            ideal / 16
        );
        assert_eq!(
            dlog_table_max_bytes(n_vars, g, t_bound, 3 * ideal / 4),
            ideal / 2
        );
        assert_eq!(dlog_table_max_bytes(n_vars, g, t_bound, 64 * ideal), ideal);
        assert_eq!(dlog_table_max_bytes(n_vars, g, window as u128, ideal), 0);

        // Inside the window the table answers; outside it the table reports a miss and the
        // full-range fallback still finds `t`.
        for t in [
            0i128,
            1,
            -1,
            123_456,
            -window + 3,
            window - 3,
            2_900_000,
            -2_999_999,
        ] {
            let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
            for table_bytes in [0, ideal / 16, ideal, 64 * ideal] {
                assert_eq!(
                    find_t_auto_windowed_with_table::<Bn254Groups>(
                        &target,
                        &base,
                        n_vars,
                        g,
                        t_bound,
                        table_bytes
                    ),
                    Some(t),
                    "t={t} table_bytes={table_bytes}"
                );
            }
        }
        let out_of_range = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(3_000_001));
        assert_eq!(
            find_t_auto_windowed_with_table::<Bn254Groups>(
                &out_of_range,
                &base,
                n_vars,
                g,
                t_bound,
                ideal
            ),
            None
        );
    }

    #[test]
    fn find_t_auto_windowed_stage2_fallback_preserves_completeness() {
        let base = Fr::from(5566778899u64);

        // 1. stage1_bound <= 2^20 < t_bound (Stage 1 BSGS misses -> Stage 2 Kangaroo hits)
        let n_vars_1 = 4;
        let g_1 = 1_001u64;
        let t_bound_1 = 2_000_000u128;
        let s1_1 = (6.0 * honest_t_sigma(n_vars_1, g_1)).ceil() as i128;
        assert!((s1_1 as u128) < (1u128 << 20));
        for t in [-(s1_1 + 1), s1_1 + 1, -1_750_000, 1_900_000] {
            let target = i128_to_fr(t) * base;
            assert_eq!(
                find_t_auto_windowed::<ExpGroups>(&target, &base, n_vars_1, g_1, t_bound_1),
                Some(t),
                "Stage 2 fallback (BSGS -> Kangaroo) failed at t={t}"
            );
        }

        // 2. 2^20 < stage1_bound < t_bound (Stage 1 Kangaroo misses -> Stage 2 Kangaroo hits)
        let n_vars_2 = 16;
        let g_2 = 300_001u64;
        let t_bound_2 = 3_000_000u128;
        let s1_2 = (6.0 * honest_t_sigma(n_vars_2, g_2)).ceil() as i128;
        assert!((s1_2 as u128) > (1u128 << 20));
        assert!((s1_2 as u128) < t_bound_2);
        for t in [-(s1_2 + 5), s1_2 + 5, -2_750_000, 2_800_000] {
            let target = i128_to_fr(t) * base;
            assert_eq!(
                find_t_auto_windowed::<ExpGroups>(&target, &base, n_vars_2, g_2, t_bound_2),
                Some(t),
                "Stage 2 fallback (Kangaroo -> Kangaroo) failed at t={t}"
            );
        }

        // 3. 6 * sigma_t >= t_bound (Stage 1 skipped -> Stage 2 handles full bound)
        let n_vars_3 = 1_000;
        let g_3 = 5u64;
        let t_bound_3 = 100u128;
        assert!(6.0 * honest_t_sigma(n_vars_3, g_3) >= t_bound_3 as f64);
        for t in [-100i128, -42, 0, 99] {
            let target = i128_to_fr(t) * base;
            assert_eq!(
                find_t_auto_windowed::<ExpGroups>(&target, &base, n_vars_3, g_3, t_bound_3),
                Some(t),
                "Stage 1 skip failed at t={t}"
            );
        }

        // 4. Out-of-range target returns None (both BSGS bound and Kangaroo bound)
        let out_small = i128_to_fr(101) * base;
        assert_eq!(
            find_t_auto_windowed::<ExpGroups>(&out_small, &base, n_vars_3, g_3, t_bound_3),
            None
        );
        let out_large = i128_to_fr(t_bound_1 as i128 + 123_456) * base;
        assert_eq!(
            find_t_auto_windowed::<ExpGroups>(&out_large, &base, n_vars_1, g_1, t_bound_1),
            None
        );
    }

    #[test]
    fn empirical_r_int_minus_c_x_stays_within_six_sigma_t() {
        use ark_ff::{One, Zero};
        use rand::{SeedableRng, rngs::StdRng};

        let params = Params::for_bn254_circuit(256, 4, 4, 8, 2, 2, 2, 2, 2, 1_000_001).unwrap();
        let sigma_t = honest_t_sigma(params.n_vars, params.g);
        let mut rng = StdRng::seed_from_u64(0x5167_A7E5_0001);

        let trials = 64usize;
        let mut sum_sq = 0.0f64;
        for _ in 0..trials {
            let sample = SearchSample::random(&params, &mut rng);
            let r_int = sample.r_int(&params);
            let mut x = Vec::with_capacity(params.n_vars + 1);
            x.push(Fr::one());
            for _ in 0..params.n_vars {
                x.push(if rng.gen_bool(0.5) {
                    Fr::one()
                } else {
                    Fr::zero()
                });
            }
            let cx = c_x(&params, &x);
            let inner: i128 = r_int
                .iter()
                .zip(x.iter())
                .map(|(&ri, &xi)| if xi.is_zero() { 0 } else { ri })
                .sum();
            let t = inner - cx;
            assert!(
                (t.abs() as f64) <= 6.0 * sigma_t,
                "honest |t| = {} exceeded 6*sigma_t = {:.1}",
                t.abs(),
                6.0 * sigma_t
            );
            assert!((t.unsigned_abs()) <= params.t_bound);
            let tf = t as f64;
            sum_sq += tf * tf;
        }
        let rms = (sum_sq / (trials as f64)).sqrt();
        assert!(
            rms > 0.4 * sigma_t && rms < 1.6 * sigma_t,
            "empirical RMS {rms:.1} unexpectedly far from sigma_t {sigma_t:.1}"
        );
    }

    #[test]
    fn parallel_kangaroo_reproducers_exp_groups_and_stress() {
        use rand::{SeedableRng, rngs::StdRng};

        // Exact Challenger Iteration 1 reproducers (threads = 7, max_abs = 4_000_000)
        for (i, t) in [
            (34u64, -4_000_000i128),
            (57, 4_000_000),
            (67, 4_000_000),
            (82, -4_000_000),
            (127, 4_000_000),
            (138, -4_000_000),
        ] {
            let base = ExpGroups::enc_t(Fr::from(987_654_321u64 + i));
            let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
            assert_eq!(
                find_t_kangaroo_parallel::<ExpGroups>(&target, &base, 4_000_000, 7),
                Some(t),
                "ExpGroups reproducer failed for i={i}, t={t}"
            );
        }

        // Mixed boundary and random stress across threads = [7, 10, 16] and
        // max_abs = [(1 << 20) + 1, 4_000_000] (144 trials total)
        let mut rng = StdRng::seed_from_u64(0xCAFE_BEEF_2026_0002);
        for &threads in &[7usize, 10, 16] {
            for &max_abs in &[(1u128 << 20) + 1, 4_000_000u128] {
                let bound = max_abs as i128;
                let boundary_targets = [
                    -bound,
                    bound,
                    -(bound - 1),
                    bound - 1,
                    -bound,
                    bound,
                    -(bound - 1),
                    bound - 1,
                ];
                for (trial, &t) in boundary_targets.iter().enumerate() {
                    let base = ExpGroups::enc_t(Fr::from(
                        100_000_000u64 + (threads as u64) * 1_000 + trial as u64,
                    ));
                    let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
                    assert_eq!(
                        find_t_kangaroo_parallel::<ExpGroups>(&target, &base, max_abs, threads),
                        Some(t),
                        "boundary miss: threads={threads}, max_abs={max_abs}, trial={trial}, t={t}"
                    );
                }
                for trial in 0..16usize {
                    let base = ExpGroups::enc_t(Fr::from(rng.r#gen::<u64>().max(1)));
                    let t = rng.gen_range(-bound..=bound);
                    let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
                    assert_eq!(
                        find_t_kangaroo_parallel::<ExpGroups>(&target, &base, max_abs, threads),
                        Some(t),
                        "random miss: threads={threads}, max_abs={max_abs}, trial={trial}, t={t}"
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_kangaroo_reproducers_bn254_groups() {
        for (i, t) in [(37u64, 2_000_000i128), (86u64, -2_000_000i128)] {
            let base = Bn254Groups::enc_t(Fr::from(987_654_321u64 + i));
            let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
            assert_eq!(
                find_t_kangaroo_parallel::<Bn254Groups>(&target, &base, 2_000_000, 7),
                Some(t),
                "Bn254Groups reproducer failed for i={i}, t={t}"
            );
        }
    }

    #[test]
    fn find_t_auto_windowed_completeness_100_trials() {
        use rand::{SeedableRng, rngs::StdRng};

        let n_vars = 16usize;
        let g = 300_001u64;
        let t_bound = 3_000_000u128;
        let bound = t_bound as i128;
        let mut rng = StdRng::seed_from_u64(0xA110_C0DE_0100);

        for trial in 0..100usize {
            let base = ExpGroups::enc_t(Fr::from(987_654_321u64 + trial as u64));
            let t = match trial {
                0 => -bound,
                1 => bound,
                2 => -(bound - 1),
                3 => bound - 1,
                _ => rng.gen_range(-bound..=bound),
            };
            let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
            assert_eq!(
                find_t_auto_windowed::<ExpGroups>(&target, &base, n_vars, g, t_bound),
                Some(t),
                "find_t_auto_windowed missed trial={trial}, t={t}"
            );
        }
    }

    #[test]
    fn parallel_kangaroo_layout_no_u128_truncation_above_2_pow_64() {
        let p65 = Params::for_bn254_circuit(511, 4, 4, 8, 4, 2, 2, 2, 2, (1u64 << 56) - 1)
            .expect("valid 2^65 bound params");
        assert_eq!(p65.t_bound, 1u128 << 65);

        let bounds = [
            1_001u128,
            1u128 << 65,
            (1u128 << 65) + 2,
            Params::main_bn254().t_bound,
            p65.t_bound,
        ];
        for &max_abs in &bounds {
            let w = 2u128.saturating_mul(max_abs);
            for &num_threads in &[1usize, 7, 10, 16] {
                let (half_threads, mean_jump, stride) = parallel_kangaroo_layout(w, num_threads);
                assert_eq!(
                    half_threads,
                    (num_threads / 2).max(1),
                    "unexpected half_threads for max_abs={max_abs}, num_threads={num_threads}"
                );
                assert!(stride > 0, "stride must be positive for max_abs={max_abs}");
                assert!(
                    mean_jump >= 2 && mean_jump <= (w / 8).max(2),
                    "mean_jump={mean_jump} out of bounds for w={w}"
                );
            }
        }

        // Small w < 4 * (num_threads / 2) still clamps half_threads cleanly to w / 4 >= 1.
        let (half_small, mean_small, stride_small) = parallel_kangaroo_layout(4, 16);
        assert_eq!(half_small, 1);
        assert_eq!(mean_small, 2);
        assert_eq!(stride_small, 1);

        // Signed difference helper avoids u128 -> i128 wrap above i128::MAX.
        let big = (i128::MAX as u128) + 10;
        assert_eq!(diff_u128_to_i128(big, (i128::MAX as u128) + 5), Some(5));
        assert_eq!(diff_u128_to_i128((i128::MAX as u128) + 5, big), Some(-5));
        assert_eq!(
            diff_u128_to_i128(0, (i128::MAX as u128) + 1),
            Some(i128::MIN)
        );

        // Windowed search on a 2^65 bound resolves Stage 1 targets cleanly.
        let base = ExpGroups::enc_t(Fr::from(424242u64));
        for t in [-12i128, 0, 12] {
            let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
            assert_eq!(
                find_t_auto_windowed::<ExpGroups>(&target, &base, 4, 5, 1u128 << 65),
                Some(t)
            );
        }
    }
}
