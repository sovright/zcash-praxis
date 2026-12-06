//! Parallel Pollard's Kangaroo discrete-log solver in BN254 `GT` (`Fq12`)
//! using Apple Silicon Metal GPU walkers with automatic CPU fallback (BSGS + GPR 3-Kangaroo).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use ark_bn254::{Bn254, Fr};
use ark_ec::pairing::PairingOutput;
use ark_ff::{One, Zero};

use super::GpuBackend;
#[cfg(any(target_os = "macos", all(feature = "cuda", not(target_os = "macos"))))]
use super::fq_mont::{
    GpuFq12, GpuKangarooDp, GpuKangarooJump, GpuKangarooParams, GpuKangarooWalker,
};

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn gt_u64_tag(elem: &PairingOutput<Bn254>) -> u64 {
    splitmix64(elem.0.c0.c0.c0.0.0[0])
}

#[inline]
fn i128_to_fr(v: i128) -> Fr {
    if v >= 0 {
        Fr::from(v as u128)
    } else {
        -Fr::from(v.unsigned_abs())
    }
}

#[inline]
fn diff_u128_to_i128(a: u128, b: u128) -> Option<i128> {
    if a >= b {
        i128::try_from(a - b).ok()
    } else {
        let d = b - a;
        if d == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(d).ok().map(|v| -v)
        }
    }
}

struct DpKey(u64, PairingOutput<Bn254>);

impl PartialEq for DpKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}
impl Eq for DpKey {}
impl Hash for DpKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

#[cfg(any(target_os = "macos", all(feature = "cuda", not(target_os = "macos"))))]
fn parallel_kangaroo_layout(w: u128, num_threads: usize) -> (usize, u128, u128) {
    let half_threads = (num_threads / 2).max(1);
    let sqrt_w = (w as f64).sqrt().max(4.0);
    let mean_jump =
        (((half_threads as f64) * sqrt_w / 2.0).round() as u128).clamp(4, (w / 4).max(4));
    let stride = (w / (4 * (half_threads as u128)).max(1)).max(1);
    (half_threads, mean_jump, stride)
}

fn find_t_bsgs(
    target: &PairingOutput<Bn254>,
    base: &PairingOutput<Bn254>,
    max_abs: u64,
) -> Option<i128> {
    if base.0.is_one() {
        return if target.0.is_one() { Some(0) } else { None };
    }
    if target.0.is_one() {
        return Some(0);
    }
    let span = 2u128 * (max_abs as u128) + 1;
    let m = (span as f64).sqrt().ceil() as u64 + 1;
    let mut baby: HashMap<PairingOutput<Bn254>, u64> = HashMap::with_capacity(m as usize);
    let mut cur = PairingOutput::<Bn254>(ark_bn254::Fq12::one());
    for j in 0..m {
        baby.entry(cur).or_insert(j);
        cur.0 *= &base.0;
    }
    let giant_neg = -cur;
    let shift = *base * Fr::from(max_abs);
    let mut gamma = *target + shift;
    let max_steps = (span / (m as u128)) + 2;
    for i in 0..max_steps {
        if let Some(&j) = baby.get(&gamma) {
            let s = i * (m as u128) + (j as u128);
            if s < span {
                return Some((s as i128) - (max_abs as i128));
            }
        }
        gamma.0 *= &giant_neg.0;
    }
    None
}

fn find_t_kangaroo_cpu_fallback(
    target: &PairingOutput<Bn254>,
    base: &PairingOutput<Bn254>,
    max_abs: u128,
    step_factor: f64,
) -> Option<i128> {
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    if max_abs <= 1_000 {
        return find_t_bsgs(target, base, max_abs as u64);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Herd {
        Tame,
        WildPos,
        WildNeg,
    }

    const NUM_JUMPS: usize = 32;
    const NUM_ESCAPES: usize = 32;

    let n_threads = rayon::current_num_threads().max(3);
    let m_width = max_abs.max(2);
    let sqrt_m = (m_width as f64).sqrt().max(4.0);
    let per_herd = (n_threads / 3).max(1);
    let total_walkers = 3 * per_herd;
    let mean_jump =
        (((total_walkers as f64) * sqrt_m / 4.0).round() as u128).clamp(4, (m_width / 4).max(4));
    let stride = (m_width / (4 * (per_herd as u128)).max(1)).max(1);
    let upper = (2 * mean_jump).max(4);
    let neg_target = -*target;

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
        jump_elems.push(*base * Fr::from(j));
    }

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
        escape_points.push(*base * Fr::from(d));
    }

    let dp_bits = ((sqrt_m.log2() / 2.0).floor() as u32).clamp(1, 20);
    let dp_mask: u64 = (1u64 << dp_bits) - 1;
    let sqrt_2m = ((2u128.saturating_mul(m_width)) as f64).sqrt().max(4.0);
    let max_steps_per_thread = ((step_factor * sqrt_2m / (total_walkers as f64)).ceil() as u64)
        .saturating_add((1u64 << dp_bits) * 4 + 512);

    type ThreeHerdDpTable = HashMap<DpKey, (Herd, u128)>;
    let dps: Mutex<ThreeHerdDpTable> = Mutex::new(HashMap::new());
    let found_flag = AtomicBool::new(false);
    let answer: Mutex<Option<i128>> = Mutex::new(None);

    let try_candidate = |t: i128| -> bool {
        if t.unsigned_abs() <= max_abs && (*base * i128_to_fr(t)) == *target {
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
            let k_idx = (tid / 3) as u128;
            let dps = &dps;
            let found_flag = &found_flag;
            let jump_elems = &jump_elems;
            let escape_dists = &escape_dists;
            let escape_points = &escape_points;
            let try_candidate = &try_candidate;

            s.spawn(move || {
                let offset = k_idx.saturating_mul(stride);
                let mut pos_or_dist = match herd {
                    Herd::Tame => (m_width / 2).saturating_add(offset),
                    Herd::WildPos | Herd::WildNeg => offset,
                };
                let mut pt = match herd {
                    Herd::Tame => *base * Fr::from(pos_or_dist),
                    Herd::WildPos => {
                        let mut p = *target;
                        if offset > 0 {
                            p.0 *= &(*base * Fr::from(offset)).0;
                        }
                        p
                    }
                    Herd::WildNeg => {
                        let mut p = neg_target;
                        if offset > 0 {
                            p.0 *= &(*base * Fr::from(offset)).0;
                        }
                        p
                    }
                };
                let mut escapes_taken: usize = 0;

                for step in 0..max_steps_per_thread {
                    if (step & 63) == 0 && found_flag.load(Ordering::Relaxed) {
                        return;
                    }
                    let fp = gt_u64_tag(&pt);
                    if (fp & dp_mask) == 0 {
                        if found_flag.load(Ordering::Relaxed) {
                            return;
                        }
                        let dp_hit = {
                            let key = DpKey(fp, pt);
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
                                let esc_idx = (tid.wrapping_mul(13).wrapping_add(escapes_taken))
                                    & (NUM_ESCAPES - 1);
                                escapes_taken = escapes_taken.wrapping_add(1);
                                pos_or_dist = pos_or_dist.saturating_add(escape_dists[esc_idx]);
                                pt.0 *= &escape_points[esc_idx].0;
                                continue;
                            }
                        }
                    }
                    let j = ((fp >> 32) as usize) & (NUM_JUMPS - 1);
                    pos_or_dist = pos_or_dist.saturating_add(jump_sizes[j]);
                    pt.0 *= &jump_elems[j].0;
                }
            });
        }
    });

    answer.into_inner().unwrap()
}

/// Parallel Pollard's Kangaroo discrete-log search in BN254 `GT` using Metal GPU walkers
/// when enabled, falling back cleanly to multi-threaded CPU execution when disabled or unavailable.
pub fn find_t_kangaroo_parallel(
    backend: &GpuBackend,
    target: &PairingOutput<Bn254>,
    base: &PairingOutput<Bn254>,
    max_abs: u128,
    step_factor: f64,
) -> Option<i128> {
    if base.0.is_zero() || target.0.is_zero() {
        return None;
    }
    if base.0.is_one() {
        return if target.0.is_one() { Some(0) } else { None };
    }
    if target.0.is_one() {
        return Some(0);
    }
    if max_abs <= 64 {
        return find_t_bsgs(target, base, max_abs as u64);
    }

    #[cfg(any(target_os = "macos", all(feature = "cuda", not(target_os = "macos"))))]
    if let GpuBackend::Device(ctx) = backend
        && let Some(res) = try_gpu_kangaroo(ctx, target, base, max_abs, step_factor)
    {
        return res;
    }

    #[cfg(not(any(target_os = "macos", all(feature = "cuda", not(target_os = "macos")))))]
    let _ = backend;

    find_t_kangaroo_cpu_fallback(target, base, max_abs, step_factor)
}

#[cfg(any(target_os = "macos", all(feature = "cuda", not(target_os = "macos"))))]
fn try_gpu_kangaroo(
    ctx: &super::GpuContext,
    target: &PairingOutput<Bn254>,
    base: &PairingOutput<Bn254>,
    max_abs: u128,
    step_factor: f64,
) -> Option<Option<i128>> {
    const NUM_JUMPS: usize = 32;
    const NUM_ESCAPES: usize = 32;

    let w = 2u128.saturating_mul(max_abs);
    let shift = *base * Fr::from(max_abs);
    let shifted = *target + shift;

    let sqrt_w = (w as f64).sqrt().max(4.0);
    let dev = ctx.kangaroo_device();
    // Walkers the device steps at once; past its capacity more walkers only add the per-walker
    // cost of reaching a distinguished point.
    #[cfg(target_os = "macos")]
    let max_walkers = 4096;
    #[cfg(not(target_os = "macos"))]
    let max_walkers = dev.kangaroo_walkers();
    // More than 4,096 walkers only where each still walks 256 steps or more: shorter walks
    // need distinguished points so dense that the report buffer outgrows the search.
    let target_walkers = ((sqrt_w / 16.0).round() as usize)
        .clamp(16, max_walkers.min(4096))
        .max(((sqrt_w / 256.0) as usize).min(max_walkers));
    let (half_walkers, mean_jump, stride) = parallel_kangaroo_layout(w, target_walkers);
    let n_walkers = 2 * half_walkers;
    let upper = (2 * mean_jump).max(4);

    let mut jumps = Vec::with_capacity(NUM_JUMPS);
    let mut xof = blake3::Hasher::new()
        .update(b"zcash-praxis/kangaroo-jumps/v1")
        .update(&w.to_le_bytes())
        .finalize_xof();
    let mut buf = [0u8; 16];
    for idx in 0..NUM_JUMPS {
        let j = match idx {
            0 => 1,
            1 => 2,
            2 => 3,
            _ => {
                xof.fill(&mut buf);
                1 + (u128::from_le_bytes(buf) % upper)
            }
        };
        let pt = *base * Fr::from(j);
        jumps.push(GpuKangarooJump {
            pt: GpuFq12::from_fq12(pt.0),
            dist_lo: j as u64,
            dist_hi: (j >> 64) as u64,
        });
    }

    let mut escape_dists = [0u128; NUM_ESCAPES];
    let mut escape_points = Vec::with_capacity(NUM_ESCAPES);
    let esc_min = (2 * mean_jump).max(1);
    let esc_max = 8u128
        .saturating_mul(mean_jump)
        .max(esc_min.saturating_add(NUM_ESCAPES as u128));
    let esc_range = (esc_max - esc_min).saturating_add(1);
    let mut esc_xof = blake3::Hasher::new()
        .update(b"praxis-kangaroo-escape")
        .update(&w.to_le_bytes())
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
        escape_points.push(*base * Fr::from(d));
    }

    // Metal keeps the distinguished-point rate and launch length it was tuned with.
    #[cfg(target_os = "macos")]
    let (dp_bits, steps_per_dispatch) = {
        let dp_bits = ((sqrt_w.log2() / 2.0).floor() as u32).clamp(1, 20);
        let steps = (1u32 << dp_bits).saturating_mul(4).clamp(32, 4096);
        (dp_bits, steps)
    };
    #[cfg(not(target_os = "macos"))]
    let (dp_bits, steps_per_dispatch) = {
        // Every walker runs about `2^dp_bits` steps past a collision before it reports one,
        // so with many walkers the distinguished points must be denser: keep that cost below
        // a quarter of `sqrt(w)`.
        let per_walker = sqrt_w / (n_walkers as f64);
        let dp_bits = ((sqrt_w.log2() / 2.0).floor() as u32)
            .min((per_walker / 4.0).log2().floor().max(1.0) as u32)
            .clamp(1, 20);
        // A found collision is only seen at the end of a launch: keep one launch near 1/16
        // of the expected walk.
        let steps = (1u32 << dp_bits)
            .saturating_mul(4)
            .min((per_walker / 16.0).ceil() as u32)
            .clamp(32, 4096);
        (dp_bits, steps)
    };
    let dp_mask: u64 = (1u64 << dp_bits) - 1;
    let max_steps_per_walker = ((step_factor * sqrt_w / (n_walkers as f64)).ceil() as u64)
        .saturating_add((1u64 << dp_bits) * 8 + 512);
    let max_dps = (n_walkers * ((steps_per_dispatch as usize >> dp_bits).max(1) * 4 + 8)).max(1024);

    let mut walkers = Vec::with_capacity(n_walkers);
    let stride_pt = *base * Fr::from(stride);
    let mut tame_pt = *base * Fr::from(w / 2);
    let mut wild_pt = shifted;

    for k_idx_usize in 0..half_walkers {
        let k_idx = k_idx_usize as u128;
        let offset = k_idx.saturating_mul(stride);
        let tame_pos = (w / 2).saturating_add(offset);
        let wild_dist = offset;

        if w == u128::MAX {
            tame_pt = *base * Fr::from(tame_pos);
            wild_pt = shifted + (*base * Fr::from(wild_dist));
        }

        let tame_id = (2 * k_idx_usize) as u32;
        walkers.push(GpuKangarooWalker {
            pt: GpuFq12::from_fq12(tame_pt.0),
            dist_lo: tame_pos as u64,
            dist_hi: (tame_pos >> 64) as u64,
            is_tame: 1,
            walker_id: tame_id,
        });

        let wild_id = (2 * k_idx_usize + 1) as u32;
        walkers.push(GpuKangarooWalker {
            pt: GpuFq12::from_fq12(wild_pt.0),
            dist_lo: wild_dist as u64,
            dist_hi: (wild_dist >> 64) as u64,
            is_tame: 0,
            walker_id: wild_id,
        });

        if w != u128::MAX {
            tame_pt.0 *= &stride_pt.0;
            wild_pt.0 *= &stride_pt.0;
        }
    }

    let params = GpuKangarooParams {
        dp_mask,
        n_walkers: u32::try_from(n_walkers).ok()?,
        steps_per_dispatch,
        max_dps: u32::try_from(max_dps).ok()?,
        _pad: 0,
    };

    #[allow(unused_mut)]
    let mut session = dev.create_kangaroo_session(&walkers, &jumps, params)?;
    // Metal keys distinguished points by the element, as before. The other devices report
    // many more of them and key them by a 128-bit fingerprint (the tag and one more limb): a
    // false match only costs the check against `target` below, or a needless escape.
    #[cfg(target_os = "macos")]
    let dp_key = |rec: &GpuKangarooDp| DpKey(rec.tag, PairingOutput(rec.pt.to_fq12()));
    #[cfg(not(target_os = "macos"))]
    let dp_key = |rec: &GpuKangarooDp| {
        (
            rec.tag,
            bytemuck::cast_ref::<GpuFq12, [u64; 48]>(&rec.pt)[44],
        )
    };
    let mut dps = HashMap::new();
    let mut escapes_taken = vec![0usize; n_walkers];
    let mut steps_run = 0u64;

    while steps_run < max_steps_per_walker {
        let emitted = dev.step_kangaroo_session(&mut session)?;
        steps_run = steps_run.saturating_add(steps_per_dispatch as u64);

        let mut need_escape = Vec::new();
        for rec in emitted {
            let is_tame = rec.is_tame != 0;
            let dist = ((rec.dist_hi as u128) << 64) | (rec.dist_lo as u128);
            let wid = rec.walker_id as usize;
            let key = dp_key(&rec);

            if let Some(&(other_tame, other_val)) = dps.get(&key) {
                if other_tame != is_tame {
                    let (tame_pos, wild_dist) = if is_tame {
                        (dist, other_val)
                    } else {
                        (other_val, dist)
                    };
                    if tame_pos >= wild_dist {
                        let s_val = tame_pos - wild_dist;
                        if s_val <= w
                            && let Some(t) = diff_u128_to_i128(s_val, max_abs)
                            && (*base * i128_to_fr(t)) == *target
                        {
                            return Some(Some(t));
                        }
                    }
                } else if wid < n_walkers {
                    need_escape.push(wid);
                }
            } else {
                dps.insert(key, (is_tame, dist));
            }
        }

        if !need_escape.is_empty() {
            need_escape.sort_unstable();
            need_escape.dedup();
            let mut cur_walkers = dev.read_walkers(&mut session)?;
            for wid in need_escape {
                let esc_idx =
                    (wid.wrapping_mul(13).wrapping_add(escapes_taken[wid])) & (NUM_ESCAPES - 1);
                escapes_taken[wid] = escapes_taken[wid].wrapping_add(1);
                let cur_dist =
                    ((cur_walkers[wid].dist_hi as u128) << 64) | (cur_walkers[wid].dist_lo as u128);
                let next_dist = cur_dist.saturating_add(escape_dists[esc_idx]);
                let cur_pt = PairingOutput(cur_walkers[wid].pt.to_fq12());
                let next_pt = cur_pt + escape_points[esc_idx];
                cur_walkers[wid].pt = GpuFq12::from_fq12(next_pt.0);
                cur_walkers[wid].dist_lo = next_dist as u64;
                cur_walkers[wid].dist_hi = (next_dist >> 64) as u64;
            }
            if !dev.write_walkers(&mut session, &cur_walkers) {
                return None;
            }
        }
    }

    Some(None)
}

#[cfg(all(test, feature = "cuda", not(target_os = "macos")))]
mod cuda_tests {
    use super::*;
    use ark_bn254::{Fr, G1Affine, G2Affine};
    use ark_ec::{AffineRepr, pairing::Pairing};

    /// The walk itself must find the logarithm on the device: `find_t_kangaroo_parallel`
    /// would hide a broken kernel behind its CPU fallback.
    #[test]
    fn device_walk_finds_signed_offsets() {
        let Some(ctx) = crate::GpuContext::global() else {
            assert!(
                !crate::cuda_backend::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but the CUDA backend did not initialize"
            );
            eprintln!("no CUDA device; skipping");
            return;
        };
        let base = Bn254::pairing(G1Affine::generator(), G2Affine::generator());
        let max_abs = 1u128 << 30;
        for t in [123_456_789i64, -987_654_321] {
            let target = base * Fr::from(t);
            assert_eq!(
                try_gpu_kangaroo(ctx, &target, &base, max_abs, 32.0),
                Some(Some(t as i128)),
                "t={t}"
            );
        }
    }
}
