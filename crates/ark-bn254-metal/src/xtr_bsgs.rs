//! XTR-style palindromic trace-recurrence Baby-Step Giant-Step (BSGS) discrete-log solver
//! for BN254 `GT` (`Fq12` cyclotomic subgroup).
//!
//! For any element `g ∈ GT`, conjugation in `Fq12 / Fq6` equals inversion (`g^{p^6} = g^{-1}`),
//! so the degree-12 characteristic polynomial of `g` over `Fp` is monic and palindromic:
//!
//! `P_g(X) = X^12 + c_1(X^11 + X) + c_2(X^10 + X^2) + c_3(X^9 + X^3)
//!          + c_4(X^8 + X^4) + c_5(X^7 + X^5) + c_6 X^6 + 1`.
//!
//! Consequently, any `Fp`-linear functional `phi(x)` of `x.c0` (the coordinates shared by
//! `x` and `x^{-1}`), such as `phi(x) = x.c0.c0.c0`, satisfies `phi(x) = phi(x^{-1})` and
//! advances along geometric progressions `h * g^n` via the 6-multiplication, 11-addition
//! base-field recurrence:
//!
//! `phi_{n+6} = k_1(phi_{n+5} + phi_{n-5}) + k_2(phi_{n+4} + phi_{n-4})
//!            + k_3(phi_{n+3} + phi_{n-3}) + k_4(phi_{n+2} + phi_{n-2})
//!            + k_5(phi_{n+1} + phi_{n-1}) + k_6 phi_n - phi_{n-6}`
//!
//! where `k_i = -c_i ∈ Fp`. This replaces full `Fq12` multiplications (~54 `Fq` muls) with
//! just 6 `Fq` multiplications per candidate, runs outward from `t = 0` to exploit the
//! sub-Gaussian witness distribution, and filters giant steps through a GPU bitmap.

use ark_bn254::{Bn254, Fq, Fq6, Fq12};
use ark_ec::pairing::PairingOutput;
use ark_ff::{Field, One, Zero};
use rayon::prelude::*;

use super::GpuBackend;
#[cfg(target_os = "macos")]
use super::fq_mont::{GpuU256, GpuXtrCoeffs, GpuXtrSeed};
use super::kangaroo::find_t_kangaroo_parallel;

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Extract the `Fp` coordinate shared by `x` and `x^{-1}` in `GT`.
#[inline(always)]
pub fn xtr_phi(x: &Fq12) -> Fq {
    x.c0.c0.c0
}

/// 64-bit fingerprint of a canonical `Fq` element (matches the Metal `xtr_fingerprint` kernel).
#[inline(always)]
pub fn xtr_fingerprint_fq(val: &Fq) -> u64 {
    splitmix64(val.0.0[0])
}

/// Fast check that `x` lies in the unitary/cyclotomic subgroup `x * conj(x) == 1`.
#[inline]
fn is_unitary_fq12(x: &Fq12) -> bool {
    let conj = Fq12::new(x.c0, -x.c1);
    (*x * conj).is_one()
}

/// Cyclotomic inverse (`x^{p^6} = (x.c0, -x.c1)`) for unitary `x ∈ GT`.
#[inline]
fn unitary_inv(x: &Fq12) -> Fq12 {
    Fq12::new(x.c0, -x.c1)
}

/// Compute `x^e` in `Fq12` for a `u128` exponent using square-and-multiply.
fn fq12_pow_u128(mut base: Fq12, mut exp: u128) -> Fq12 {
    let mut acc = Fq12::one();
    while exp > 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base.square_in_place();
        }
    }
    acc
}

/// Compute `x^e` in `GT` for a signed `i128` exponent.
fn gt_pow_i128(base: &Fq12, exp: i128) -> Fq12 {
    if exp >= 0 {
        fq12_pow_u128(*base, exp as u128)
    } else {
        unitary_inv(&fq12_pow_u128(*base, exp.unsigned_abs()))
    }
}

/// Compute the 6 negated palindromic characteristic-polynomial coefficients
/// `k = [-c_1, -c_2, -c_3, -c_4, -c_5, -c_6] ∈ Fq^6` for `g ∈ GT`.
pub fn xtr_charpoly_coeffs(g: Fq12) -> [Fq; 6] {
    // r_i = g^{p^i} + g^{-p^i} = 2 * (g^{p^i}).c0 ∈ Fq6 for i = 0..6.
    let mut roots = [Fq6::zero(); 6];
    let mut cur = g;
    for slot in &mut roots {
        *slot = cur.c0 + cur.c0;
        cur.frobenius_map_in_place(1);
    }

    // Q(T) = prod_{i=0..5} (T - r_i) = T^6 + a_5 T^5 + ... + a_0, with a_i ∈ Fp.
    let mut poly = [Fq6::zero(); 7];
    poly[0] = Fq6::one();
    for (deg, &r) in roots.iter().enumerate() {
        for j in (1..=deg + 1).rev() {
            poly[j] = poly[j - 1] - poly[j] * r;
        }
        poly[0] = -(poly[0] * r);
    }

    // All coefficients of Q(T) lie in Fp (c0.c0 only).
    let mut a = [Fq::zero(); 6];
    for i in 0..6 {
        debug_assert!(poly[i].c0.c1.is_zero());
        debug_assert!(poly[i].c1.is_zero());
        debug_assert!(poly[i].c2.is_zero());
        a[i] = poly[i].c0.c0;
    }

    // Substitute T = X + X^{-1} and multiply by X^6:
    //   c_1 = a_5
    //   c_2 = a_4 + 6
    //   c_3 = a_3 + 5 a_5
    //   c_4 = a_2 + 4 a_4 + 15
    //   c_5 = a_1 + 3 a_3 + 10 a_5
    //   c_6 = a_0 + 2 a_2 + 6 a_4 + 20
    let c1 = a[5];
    let c2 = a[4] + Fq::from(6u64);
    let c3 = a[3] + Fq::from(5u64) * a[5];
    let c4 = a[2] + Fq::from(4u64) * a[4] + Fq::from(15u64);
    let c5 = a[1] + Fq::from(3u64) * a[3] + Fq::from(10u64) * a[5];
    let c6 = a[0] + Fq::from(2u64) * a[2] + Fq::from(6u64) * a[4] + Fq::from(20u64);

    [-c1, -c2, -c3, -c4, -c5, -c6]
}

/// Advance the 12-element ring buffer by 1 step using 6 `Fq` muls + 11 `Fq` adds/subs.
#[inline]
pub fn xtr_step_cpu(w: &mut [Fq; 12], pos: &mut usize, k: &[Fq; 6]) -> Fq {
    let p = *pos;
    let at = |off: usize| -> Fq {
        let idx = p + off;
        w[if idx >= 12 { idx - 12 } else { idx }]
    };
    let s1 = crate::aarch64_fq::fq_add_fast(at(11), at(1));
    let s2 = crate::aarch64_fq::fq_add_fast(at(10), at(2));
    let s3 = crate::aarch64_fq::fq_add_fast(at(9), at(3));
    let s4 = crate::aarch64_fq::fq_add_fast(at(8), at(4));
    let s5 = crate::aarch64_fq::fq_add_fast(at(7), at(5));
    let mid = at(6);

    let mut acc = crate::aarch64_fq::fq_mul_fast(k[0], s1);
    acc = crate::aarch64_fq::fq_add_fast(acc, crate::aarch64_fq::fq_mul_fast(k[1], s2));
    acc = crate::aarch64_fq::fq_add_fast(acc, crate::aarch64_fq::fq_mul_fast(k[2], s3));
    acc = crate::aarch64_fq::fq_add_fast(acc, crate::aarch64_fq::fq_mul_fast(k[3], s4));
    acc = crate::aarch64_fq::fq_add_fast(acc, crate::aarch64_fq::fq_mul_fast(k[4], s5));
    acc = crate::aarch64_fq::fq_add_fast(acc, crate::aarch64_fq::fq_mul_fast(k[5], mid));
    let next = crate::aarch64_fq::fq_sub_fast(acc, w[p]);
    w[p] = next;
    *pos = if p == 11 { 0 } else { p + 1 };
    next
}

/// Build the 12 initial `phi(start * step^i)` values (`i = 0..12`).
fn make_seed_fq(start: Fq12, step: Fq12) -> [Fq; 12] {
    let mut w = [Fq::zero(); 12];
    let mut cur = start;
    for slot in &mut w {
        *slot = xtr_phi(&cur);
        cur *= step;
    }
    w
}

/// Cache-friendly 256-bucket radix-partitioned open-addressed hash table mapping
/// `fp: u64 -> j: u32` in **8 bytes per slot** (`(fp_tag_32 << 32) | j`), fitting
/// each probe in a single cache line and cutting table RAM by >2× vs separate arrays.
struct XtrBabyTable {
    buckets: Vec<XtrBucket>,
}

struct XtrBucket {
    /// Packed `((fp >> 24) as u32) << 32 | (j as u64)`, with `u64::MAX` as empty sentinel.
    slots: Vec<u64>,
    mask: usize,
}

impl XtrBabyTable {
    const EMPTY: u64 = u64::MAX;
    const NUM_BUCKETS: usize = 256;

    #[inline(always)]
    fn pack(fp: u64, j: u32) -> u64 {
        let tag = ((fp >> 24) as u32) as u64;
        (tag << 32) | (j as u64)
    }

    fn from_fps(baby_fps: &[u64]) -> Self {
        if baby_fps.len() < 16_384 {
            let cap = (baby_fps.len().saturating_mul(2))
                .next_power_of_two()
                .max(64);
            let mask = cap - 1;
            let mut slots = vec![Self::EMPTY; cap];
            for (j, &fp) in baby_fps.iter().enumerate() {
                let mut idx = (fp as usize) & mask;
                while slots[idx] != Self::EMPTY {
                    idx = (idx + 1) & mask;
                }
                slots[idx] = Self::pack(fp, j as u32);
            }
            return Self {
                buckets: vec![XtrBucket { slots, mask }],
            };
        }

        // Parallel 2-pass radix partition into 256 L2-resident buckets by top byte of fp.
        let n_chunks = rayon::current_num_threads().max(1);
        let chunk_len = baby_fps.len().div_ceil(n_chunks);
        let per_chunk: Vec<Vec<Vec<(u64, u32)>>> = (0..n_chunks)
            .into_par_iter()
            .map(|cid| {
                let start = (cid * chunk_len).min(baby_fps.len());
                let end = (start + chunk_len).min(baby_fps.len());
                let mut local: Vec<Vec<(u64, u32)>> = (0..Self::NUM_BUCKETS)
                    .map(|_| Vec::with_capacity((end - start) / Self::NUM_BUCKETS + 8))
                    .collect();
                for (offset, &fp) in baby_fps[start..end].iter().enumerate() {
                    let b = (fp >> 56) as usize;
                    local[b].push((fp, (start + offset) as u32));
                }
                local
            })
            .collect();

        let buckets: Vec<XtrBucket> = (0..Self::NUM_BUCKETS)
            .into_par_iter()
            .map(|b| {
                let count: usize = per_chunk.iter().map(|c| c[b].len()).sum();
                let cap = ((count.saturating_mul(4)) / 3 + 1)
                    .next_power_of_two()
                    .max(64);
                let mask = cap - 1;
                let mut slots = vec![Self::EMPTY; cap];
                for chunk in &per_chunk {
                    for &(fp, j) in &chunk[b] {
                        let mut idx = (fp as usize) & mask;
                        while slots[idx] != Self::EMPTY {
                            idx = (idx + 1) & mask;
                        }
                        slots[idx] = Self::pack(fp, j);
                    }
                }
                XtrBucket { slots, mask }
            })
            .collect();

        Self { buckets }
    }

    #[inline]
    fn probe(&self, fp: u64, mut f: impl FnMut(u32) -> bool) -> bool {
        let bucket = if self.buckets.len() == 1 {
            &self.buckets[0]
        } else {
            &self.buckets[(fp >> 56) as usize]
        };
        let want_tag = ((fp >> 24) as u32) as u64;
        let mut idx = (fp as usize) & bucket.mask;
        loop {
            let entry = bucket.slots[idx];
            if entry == Self::EMPTY {
                return false;
            }
            if (entry >> 32) == want_tag && f(entry as u32) {
                return true;
            }
            idx = (idx + 1) & bucket.mask;
        }
    }
}

fn max_baby_bits() -> u32 {
    std::env::var("PRAXIS_BSGS_MAX_BABY_BITS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|b| b.clamp(12, 28))
        .unwrap_or(25) // default: 33,554,432 entries (~512 MiB packed 8B/slot table + 128 MiB GPU bitmap)
}

/// Verify candidate `t` in `[-max_abs, max_abs]` against `base^t == target` in full `Fq12`.
#[inline]
fn verify_candidate(target: &Fq12, base: &Fq12, max_abs: u128, t: i128) -> bool {
    t.unsigned_abs() <= max_abs && gt_pow_i128(base, t) == *target
}

/// CPU XTR-trace BSGS (used for small bounds and as deterministic fallback when GPU is disabled).
fn find_t_xtr_bsgs_cpu(target: &Fq12, base: &Fq12, max_abs: u128, m_baby: usize) -> Option<i128> {
    let baby_count = m_baby + 1;
    let base_coeffs = xtr_charpoly_coeffs(*base);

    // Parallel baby-step generation across rayon threads.
    let n_threads = rayon::current_num_threads().max(1);
    let baby_fps: Vec<u64> = if baby_count < 4096 {
        let mut w = make_seed_fq(Fq12::one(), *base);
        let mut pos = 0usize;
        let mut out = Vec::with_capacity(baby_count);
        for &v in w.iter().take(baby_count) {
            out.push(xtr_fingerprint_fq(&v));
        }
        for _ in 12..baby_count {
            let v = xtr_step_cpu(&mut w, &mut pos, &base_coeffs);
            out.push(xtr_fingerprint_fq(&v));
        }
        out
    } else {
        let chunk = baby_count.div_ceil(n_threads).max(12);
        let n_chunks = baby_count.div_ceil(chunk);
        let chunk_vecs: Vec<Vec<u64>> = (0..n_chunks)
            .into_par_iter()
            .map(|cid| {
                let start = cid * chunk;
                let len = (baby_count - start).min(chunk);
                let start_pt = fq12_pow_u128(*base, start as u128);
                let mut w = make_seed_fq(start_pt, *base);
                let mut pos = 0usize;
                let mut local = Vec::with_capacity(len);
                for &v in w.iter().take(len) {
                    local.push(xtr_fingerprint_fq(&v));
                }
                for _ in 12..len {
                    let v = xtr_step_cpu(&mut w, &mut pos, &base_coeffs);
                    local.push(xtr_fingerprint_fq(&v));
                }
                local
            })
            .collect();
        let mut all = Vec::with_capacity(baby_count);
        for v in chunk_vecs {
            all.extend_from_slice(&v);
        }
        all
    };

    let table = XtrBabyTable::from_fps(&baby_fps);
    search_giant_steps_with_table(target, base, max_abs, m_baby, &table)
}

fn search_giant_steps_with_table(
    target: &Fq12,
    base: &Fq12,
    max_abs: u128,
    m_baby: usize,
    table: &XtrBabyTable,
) -> Option<i128> {
    let n_threads = rayon::current_num_threads().max(1);
    // Giant steps: stride S = 2*M + 1, outward from k = 0.
    let stride = (2u128 * (m_baby as u128)) + 1;
    let max_k = max_abs.div_ceil(stride) + 1;
    let g_step = unitary_inv(&fq12_pow_u128(*base, stride));
    let target_inv = unitary_inv(target);

    // Interleaved outward giant steps across threads (2 lanes per thread: +k and -k).
    let half_lanes = if max_k <= 2048 {
        1usize
    } else {
        n_threads.min(max_k as usize)
    };
    let g_lane = fq12_pow_u128(g_step, half_lanes as u128);
    let giant_coeffs = xtr_charpoly_coeffs(g_lane);
    let steps_per_lane = max_k.div_ceil(half_lanes as u128);

    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    let found = AtomicBool::new(false);
    let answer: Mutex<Option<i128>> = Mutex::new(None);

    let check_fp = |fp: u64, signed_k: i128| -> Option<i128> {
        let mut hit = None;
        table.probe(fp, |j| {
            let center = signed_k * (stride as i128);
            let t_pos = center + (j as i128);
            if verify_candidate(target, base, max_abs, t_pos) {
                hit = Some(t_pos);
                return true;
            }
            if j != 0 {
                let t_neg = center - (j as i128);
                if verify_candidate(target, base, max_abs, t_neg) {
                    hit = Some(t_neg);
                    return true;
                }
            }
            false
        });
        hit
    };

    (0..(2 * half_lanes)).into_par_iter().for_each(|lane_id| {
        if found.load(Ordering::Relaxed) {
            return;
        }
        let l = (lane_id / 2) as u128;
        let is_neg = (lane_id & 1) == 1;
        let base_start = if is_neg { target_inv } else { *target };
        let start_pt = base_start * fq12_pow_u128(g_step, l);
        let mut w = make_seed_fq(start_pt, g_lane);
        let mut pos = 0usize;

        let init_len = steps_per_lane.min(12) as usize;
        for (step, &v) in w.iter().take(init_len).enumerate() {
            if found.load(Ordering::Relaxed) {
                return;
            }
            let k = l + (step as u128) * (half_lanes as u128);
            if k <= max_k {
                let signed_k = if is_neg { -(k as i128) } else { k as i128 };
                if let Some(t) = check_fp(xtr_fingerprint_fq(&v), signed_k) {
                    if !found.swap(true, Ordering::AcqRel) {
                        *answer.lock().unwrap() = Some(t);
                    }
                    return;
                }
            }
        }
        for step in 12..steps_per_lane {
            if (step & 1023) == 0 && found.load(Ordering::Relaxed) {
                return;
            }
            let v = xtr_step_cpu(&mut w, &mut pos, &giant_coeffs);
            let k = l + step * (half_lanes as u128);
            if k <= max_k {
                let signed_k = if is_neg { -(k as i128) } else { k as i128 };
                if let Some(t) = check_fp(xtr_fingerprint_fq(&v), signed_k) {
                    if !found.swap(true, Ordering::AcqRel) {
                        *answer.lock().unwrap() = Some(t);
                    }
                    return;
                }
            }
        }
    });

    answer.into_inner().unwrap()
}

/// GPU-accelerated XTR trace-recurrence BSGS over `[-max_abs, +max_abs]`.
#[cfg(target_os = "macos")]
fn find_t_xtr_bsgs_gpu(
    metal: &super::metal_backend::MetalContext,
    target: &Fq12,
    base: &Fq12,
    max_abs: u128,
    m_baby: usize,
) -> Option<Option<i128>> {
    let baby_count = m_baby + 1;
    let base_coeffs_fq = xtr_charpoly_coeffs(*base);
    let base_coeffs = GpuXtrCoeffs {
        k: base_coeffs_fq.map(GpuU256::from_fq),
    };

    // 1. Generate baby-step fingerprints and GPU bitmap in one pass.
    // Use up to 16,384 lanes to saturate Apple Silicon GPUs (16-40 cores).
    let n_baby_lanes = (baby_count / 64).clamp(1, 16_384);
    let baby_steps_per_lane = baby_count.div_ceil(n_baby_lanes).max(12);
    let baby_lane_stride = fq12_pow_u128(*base, baby_steps_per_lane as u128);
    let n_cpu = rayon::current_num_threads().max(1);
    let baby_chunk = n_baby_lanes.div_ceil(n_cpu);
    let baby_seeds: Vec<GpuXtrSeed> = (0..n_cpu)
        .into_par_iter()
        .flat_map(|cid| {
            let start_lane = cid * baby_chunk;
            let end_lane = (start_lane + baby_chunk).min(n_baby_lanes);
            let mut local = Vec::with_capacity(end_lane.saturating_sub(start_lane));
            if start_lane < end_lane {
                let mut cur_pt = fq12_pow_u128(*base, (start_lane * baby_steps_per_lane) as u128);
                for _ in start_lane..end_lane {
                    let w_fq = make_seed_fq(cur_pt, *base);
                    local.push(GpuXtrSeed {
                        w: w_fq.map(GpuU256::from_fq),
                        pos: 0,
                        _pad: 0,
                    });
                    cur_pt *= baby_lane_stride;
                }
            }
            local
        })
        .collect();

    // 2-bit Bloom filter bitmap with ~32x as many bits as baby steps (<0.4% false-positive rate).
    let bitmap_bits = (baby_count.saturating_mul(32))
        .next_power_of_two()
        .clamp(1024, 1 << 30); // cap at 128 MiB bitmap
    let bitmap_words = bitmap_bits / 32;
    let bitmap_mask = (bitmap_bits as u64) - 1;

    let (mut baby_fps, bitmap_buf) = metal.xtr_generate_baby_steps(
        &baby_seeds,
        base_coeffs,
        baby_steps_per_lane as u32,
        bitmap_words,
    )?;
    baby_fps.truncate(baby_count);
    let table = XtrBabyTable::from_fps(&baby_fps);

    // 2. Outward-from-center interleaved giant steps on GPU (up to 16,384 lanes).
    let stride = (2u128 * (m_baby as u128)) + 1;
    let max_k = max_abs.div_ceil(stride) + 1;
    let g_step = unitary_inv(&fq12_pow_u128(*base, stride));
    let target_inv = unitary_inv(target);

    let half_lanes = (max_k as usize).clamp(1, 8_192);
    let n_giant_lanes = 2 * half_lanes;
    let g_lane = fq12_pow_u128(g_step, half_lanes as u128);
    let giant_coeffs_fq = xtr_charpoly_coeffs(g_lane);
    let giant_coeffs = GpuXtrCoeffs {
        k: giant_coeffs_fq.map(GpuU256::from_fq),
    };

    let giant_chunk = half_lanes.div_ceil(n_cpu);
    let giant_seeds: Vec<GpuXtrSeed> = (0..n_cpu)
        .into_par_iter()
        .flat_map(|cid| {
            let start_l = cid * giant_chunk;
            let end_l = (start_l + giant_chunk).min(half_lanes);
            let mut local = Vec::with_capacity(2 * end_l.saturating_sub(start_l));
            if start_l < end_l {
                let g_pow = fq12_pow_u128(g_step, start_l as u128);
                let mut pos_pt = *target * g_pow;
                let mut neg_pt = target_inv * g_pow;
                for _ in start_l..end_l {
                    local.push(GpuXtrSeed {
                        w: make_seed_fq(pos_pt, g_lane).map(GpuU256::from_fq),
                        pos: 0,
                        _pad: 0,
                    });
                    local.push(GpuXtrSeed {
                        w: make_seed_fq(neg_pt, g_lane).map(GpuU256::from_fq),
                        pos: 0,
                        _pad: 0,
                    });
                    pos_pt *= g_step;
                    neg_pt *= g_step;
                }
            }
            local
        })
        .collect();

    let total_steps_per_lane = max_k.div_ceil(half_lanes as u128);
    let steps_per_dispatch = (total_steps_per_lane as u32).clamp(12, 4096);
    // Size hit buffer generously to avoid overflow (~0.4% bitmap FP rate).
    let candidates_per_dispatch = n_giant_lanes * (steps_per_dispatch as usize);
    let max_hits = (candidates_per_dispatch / 16).clamp(65_536, 4_194_304);

    let session = metal.create_xtr_giant_session(
        &giant_seeds,
        giant_coeffs,
        bitmap_buf,
        bitmap_mask,
        steps_per_dispatch,
        max_hits,
    )?;

    let mut wave_step_base: u128 = 0;
    let mut wave: u64 = 0;
    while wave_step_base < total_steps_per_lane {
        let emit_initial = wave == 0;
        let (hits, overflowed) = metal.step_xtr_giant_session(&session, emit_initial)?;
        for h in hits {
            let l = (h.lane_id / 2) as u128;
            let is_neg = (h.lane_id & 1) == 1;
            let global_step = wave_step_base + (h.step_in_lane as u128);
            let k = l + global_step * (half_lanes as u128);
            if k > max_k {
                continue;
            }
            let signed_k = if is_neg { -(k as i128) } else { k as i128 };
            let mut found_t = None;
            table.probe(h.fp, |j| {
                let center = signed_k * (stride as i128);
                let t_pos = center + (j as i128);
                if verify_candidate(target, base, max_abs, t_pos) {
                    found_t = Some(t_pos);
                    return true;
                }
                if j != 0 {
                    let t_neg = center - (j as i128);
                    if verify_candidate(target, base, max_abs, t_neg) {
                        found_t = Some(t_neg);
                        return true;
                    }
                }
                false
            });
            if let Some(t) = found_t {
                return Some(Some(t));
            }
        }
        if overflowed {
            // Hit buffer saturated (e.g., very high PRAXIS_BSGS_MAX_BABY_BITS): fall back to
            // exact CPU giant steps so no valid candidate is ever dropped.
            return None;
        }
        wave_step_base += steps_per_dispatch as u128;
        wave += 1;
    }

    Some(None)
}

/// Precomputed XTR baby-step table (plus GPU Bloom filter bitmap on macOS) built from
/// `base` alone, allowing decryption to overlap baby-step construction with `Alpha`-sector
/// decompression and pairings (matching Figure 11 of the Praxis paper).
pub struct XtrBabyPrecomp {
    base: Fq12,
    m_baby: usize,
    table: XtrBabyTable,
    #[cfg(target_os = "macos")]
    gpu_bitmap: Option<(super::metal_backend::SharedMetalBuffer, u64)>,
}

// SAFETY: `SharedMetalBuffer` holds an immutable GPU bitmap buffer after `xtr_generate_baby_steps`
// finishes (`waitUntilCompleted`); it is only read during giant-step filtering.
unsafe impl Send for XtrBabyPrecomp {}
unsafe impl Sync for XtrBabyPrecomp {}

impl XtrBabyPrecomp {
    /// Build the XTR baby-step table for `(base, max_abs)`. Returns `None` if `base` is
    /// trivial, not unitary, or `max_abs` exceeds the BSGS regime (`> 2^62`).
    pub fn build(backend: &GpuBackend, base: &PairingOutput<Bn254>, max_abs: u128) -> Option<Self> {
        if base.0.is_one() || max_abs == 0 || max_abs > (1u128 << 62) || !is_unitary_fq12(&base.0) {
            return None;
        }
        let max_m = 1usize << max_baby_bits();
        let m_baby = (((max_abs as f64) / 2.0).sqrt().ceil() as usize).clamp(16, max_m);
        let baby_count = m_baby + 1;
        let base_coeffs_fq = xtr_charpoly_coeffs(base.0);

        #[cfg(target_os = "macos")]
        if max_abs > 65_536
            && let GpuBackend::Device(ctx) = backend
        {
            let base_coeffs = GpuXtrCoeffs {
                k: base_coeffs_fq.map(GpuU256::from_fq),
            };
            let n_baby_lanes = (baby_count / 64).clamp(1, 16_384);
            let baby_steps_per_lane = baby_count.div_ceil(n_baby_lanes).max(12);
            let baby_lane_stride = fq12_pow_u128(base.0, baby_steps_per_lane as u128);
            let n_cpu = rayon::current_num_threads().max(1);
            let baby_chunk = n_baby_lanes.div_ceil(n_cpu);
            let baby_seeds: Vec<GpuXtrSeed> = (0..n_cpu)
                .into_par_iter()
                .flat_map(|cid| {
                    let start_lane = cid * baby_chunk;
                    let end_lane = (start_lane + baby_chunk).min(n_baby_lanes);
                    let mut local = Vec::with_capacity(end_lane.saturating_sub(start_lane));
                    if start_lane < end_lane {
                        let mut cur_pt =
                            fq12_pow_u128(base.0, (start_lane * baby_steps_per_lane) as u128);
                        for _ in start_lane..end_lane {
                            let w_fq = make_seed_fq(cur_pt, base.0);
                            local.push(GpuXtrSeed {
                                w: w_fq.map(GpuU256::from_fq),
                                pos: 0,
                                _pad: 0,
                            });
                            cur_pt *= baby_lane_stride;
                        }
                    }
                    local
                })
                .collect();

            let bitmap_bits = (baby_count.saturating_mul(32))
                .next_power_of_two()
                .clamp(1024, 1 << 30);
            let bitmap_words = bitmap_bits / 32;
            let bitmap_mask = (bitmap_bits as u64) - 1;

            if let Some((mut baby_fps, bitmap_buf)) = ctx.metal.xtr_generate_baby_steps(
                &baby_seeds,
                base_coeffs,
                baby_steps_per_lane as u32,
                bitmap_words,
            ) {
                baby_fps.truncate(baby_count);
                let table = XtrBabyTable::from_fps(&baby_fps);
                return Some(Self {
                    base: base.0,
                    m_baby,
                    table,
                    gpu_bitmap: Some((bitmap_buf, bitmap_mask)),
                });
            }
        }

        #[cfg(not(target_os = "macos"))]
        let _ = backend;

        // CPU baby-step generation fallback
        let n_threads = rayon::current_num_threads().max(1);
        let baby_fps: Vec<u64> = if baby_count < 4096 {
            let mut w = make_seed_fq(Fq12::one(), base.0);
            let mut pos = 0usize;
            let mut out = Vec::with_capacity(baby_count);
            for &v in w.iter().take(baby_count) {
                out.push(xtr_fingerprint_fq(&v));
            }
            for _ in 12..baby_count {
                let v = xtr_step_cpu(&mut w, &mut pos, &base_coeffs_fq);
                out.push(xtr_fingerprint_fq(&v));
            }
            out
        } else {
            let chunk = baby_count.div_ceil(n_threads).max(12);
            let n_chunks = baby_count.div_ceil(chunk);
            let chunk_vecs: Vec<Vec<u64>> = (0..n_chunks)
                .into_par_iter()
                .map(|cid| {
                    let start = cid * chunk;
                    let len = (baby_count - start).min(chunk);
                    let start_pt = fq12_pow_u128(base.0, start as u128);
                    let mut w = make_seed_fq(start_pt, base.0);
                    let mut pos = 0usize;
                    let mut local = Vec::with_capacity(len);
                    for &v in w.iter().take(len) {
                        local.push(xtr_fingerprint_fq(&v));
                    }
                    for _ in 12..len {
                        let v = xtr_step_cpu(&mut w, &mut pos, &base_coeffs_fq);
                        local.push(xtr_fingerprint_fq(&v));
                    }
                    local
                })
                .collect();
            let mut all = Vec::with_capacity(baby_count);
            for v in chunk_vecs {
                all.extend_from_slice(&v);
            }
            all
        };

        Some(Self {
            base: base.0,
            m_baby,
            table: XtrBabyTable::from_fps(&baby_fps),
            #[cfg(target_os = "macos")]
            gpu_bitmap: None,
        })
    }

    /// Run outward-from-center giant steps against this precomputed baby-step table.
    pub fn search(
        &self,
        backend: &GpuBackend,
        target: &PairingOutput<Bn254>,
        max_abs: u128,
    ) -> Option<i128> {
        if target.0.is_one() {
            return Some(0);
        }
        if max_abs == 0 || !is_unitary_fq12(&target.0) {
            return None;
        }
        let target_fq = &target.0;
        let base_fq = &self.base;
        let m_baby = self.m_baby;
        let table = &self.table;

        #[cfg(target_os = "macos")]
        if let (GpuBackend::Device(ctx), Some((bitmap_buf, bitmap_mask))) =
            (backend, self.gpu_bitmap.as_ref())
        {
            let bitmap_buf = bitmap_buf.clone();
            let bitmap_mask = *bitmap_mask;
            let stride = (2u128 * (m_baby as u128)) + 1;
            let max_k = max_abs.div_ceil(stride) + 1;
            let g_step = unitary_inv(&fq12_pow_u128(*base_fq, stride));
            let target_inv = unitary_inv(target_fq);

            let half_lanes = (max_k as usize).clamp(1, 8_192);
            let n_giant_lanes = 2 * half_lanes;
            let g_lane = fq12_pow_u128(g_step, half_lanes as u128);
            let giant_coeffs_fq = xtr_charpoly_coeffs(g_lane);
            let giant_coeffs = GpuXtrCoeffs {
                k: giant_coeffs_fq.map(GpuU256::from_fq),
            };

            let n_cpu = rayon::current_num_threads().max(1);
            let giant_chunk = half_lanes.div_ceil(n_cpu);
            let giant_seeds: Vec<GpuXtrSeed> = (0..n_cpu)
                .into_par_iter()
                .flat_map(|cid| {
                    let start_l = cid * giant_chunk;
                    let end_l = (start_l + giant_chunk).min(half_lanes);
                    let mut local = Vec::with_capacity(2 * end_l.saturating_sub(start_l));
                    if start_l < end_l {
                        let g_pow = fq12_pow_u128(g_step, start_l as u128);
                        let mut pos_pt = *target_fq * g_pow;
                        let mut neg_pt = target_inv * g_pow;
                        for _ in start_l..end_l {
                            local.push(GpuXtrSeed {
                                w: make_seed_fq(pos_pt, g_lane).map(GpuU256::from_fq),
                                pos: 0,
                                _pad: 0,
                            });
                            local.push(GpuXtrSeed {
                                w: make_seed_fq(neg_pt, g_lane).map(GpuU256::from_fq),
                                pos: 0,
                                _pad: 0,
                            });
                            pos_pt *= g_step;
                            neg_pt *= g_step;
                        }
                    }
                    local
                })
                .collect();

            let total_steps_per_lane = max_k.div_ceil(half_lanes as u128);
            let steps_per_dispatch = (total_steps_per_lane as u32).clamp(12, 2048);
            let candidates_per_dispatch = n_giant_lanes * (steps_per_dispatch as usize);
            let max_hits = (candidates_per_dispatch / 16).clamp(65_536, 4_194_304);

            if let Some(session) = ctx.metal.create_xtr_giant_session(
                &giant_seeds,
                giant_coeffs,
                bitmap_buf,
                bitmap_mask,
                steps_per_dispatch,
                max_hits,
            ) {
                let mut wave_step_base: u128 = 0;
                let mut wave: u64 = 0;
                let mut gpu_complete = true;
                while wave_step_base < total_steps_per_lane {
                    let emit_initial = wave == 0;
                    let Some((hits, overflowed)) =
                        ctx.metal.step_xtr_giant_session(&session, emit_initial)
                    else {
                        gpu_complete = false;
                        break;
                    };
                    for h in hits {
                        let l = (h.lane_id / 2) as u128;
                        let is_neg = (h.lane_id & 1) == 1;
                        let global_step = wave_step_base + (h.step_in_lane as u128);
                        let k = l + global_step * (half_lanes as u128);
                        if k > max_k {
                            continue;
                        }
                        let signed_k = if is_neg { -(k as i128) } else { k as i128 };
                        let mut found_t = None;
                        table.probe(h.fp, |j| {
                            let center = signed_k * (stride as i128);
                            let t_pos = center + (j as i128);
                            if verify_candidate(target_fq, base_fq, max_abs, t_pos) {
                                found_t = Some(t_pos);
                                return true;
                            }
                            if j != 0 {
                                let t_neg = center - (j as i128);
                                if verify_candidate(target_fq, base_fq, max_abs, t_neg) {
                                    found_t = Some(t_neg);
                                    return true;
                                }
                            }
                            false
                        });
                        if let Some(t) = found_t {
                            return Some(t);
                        }
                    }
                    if overflowed {
                        gpu_complete = false;
                        break;
                    }
                    wave_step_base += steps_per_dispatch as u128;
                    wave += 1;
                }
                if gpu_complete {
                    return None;
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        let _ = backend;

        // CPU giant-step fallback reusing `&self.table` directly (no table rebuild).
        search_giant_steps_with_table(target_fq, base_fq, max_abs, m_baby, table)
    }
}

/// Exact XTR trace-recurrence BSGS discrete-log solver in BN254 `GT` for
/// `t ∈ [-max_abs, +max_abs]` satisfying `target == t * base`.
///
/// Uses Metal GPU acceleration when available and `max_abs > 65_536`, with automatic
/// CPU XTR-trace fallback. Falls back to `find_t_kangaroo_parallel` if either `base`
/// or `target` does not lie in the cyclotomic subgroup `GT`.
pub fn find_t_xtr_bsgs(
    backend: &GpuBackend,
    target: &PairingOutput<Bn254>,
    base: &PairingOutput<Bn254>,
    max_abs: u128,
) -> Option<i128> {
    if base.0.is_one() {
        return if target.0.is_one() { Some(0) } else { None };
    }
    if target.0.is_one() {
        return Some(0);
    }
    if max_abs == 0 {
        return None;
    }

    // XTR trace recurrence requires unitary/cyclotomic elements (x^{p^6} = x^{-1}).
    if !is_unitary_fq12(&base.0) || !is_unitary_fq12(&target.0) {
        return find_t_kangaroo_parallel(backend, target, base, max_abs, 16.0);
    }

    let max_m = 1usize << max_baby_bits();
    let ideal_m = (((max_abs as f64) / 2.0).sqrt().ceil() as usize).clamp(16, max_m);

    #[cfg(target_os = "macos")]
    if max_abs > 65_536
        && let GpuBackend::Device(ctx) = backend
        && let Some(res) = find_t_xtr_bsgs_gpu(&ctx.metal, &target.0, &base.0, max_abs, ideal_m)
    {
        return res;
    }

    #[cfg(not(target_os = "macos"))]
    let _ = backend;

    find_t_xtr_bsgs_cpu(&target.0, &base.0, max_abs, ideal_m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Fr, G1Affine, G2Affine};
    use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};

    fn sample_gt_base(seed: u64) -> PairingOutput<Bn254> {
        let a = (G1Affine::generator() * Fr::from(seed)).into_affine();
        let b =
            (G2Affine::generator() * Fr::from(seed.wrapping_mul(7).wrapping_add(3))).into_affine();
        Bn254::pairing(a, b)
    }

    #[test]
    fn xtr_recurrence_matches_fq12_powers_exactly() {
        let base = sample_gt_base(0x7777);
        let h = sample_gt_base(0x8888);
        let coeffs = xtr_charpoly_coeffs(base.0);

        let mut w = make_seed_fq(h.0, base.0);
        let mut pos = 0usize;
        let mut cur = h.0;
        for step in 0..200 {
            let expected = xtr_phi(&cur);
            let got = if step < 12 {
                w[step]
            } else {
                xtr_step_cpu(&mut w, &mut pos, &coeffs)
            };
            assert_eq!(got, expected, "mismatch at step {step}");
            // Also verify symmetry phi(x) == phi(x^{-1})
            assert_eq!(xtr_phi(&cur), xtr_phi(&unitary_inv(&cur)));
            cur *= base.0;
        }
    }

    #[test]
    fn xtr_bsgs_finds_positive_negative_zero_and_boundary_targets() {
        let base = sample_gt_base(0x1234);
        let cpu = GpuBackend::disabled();
        let gpu = GpuBackend::auto();

        for (max_abs, t) in [
            (100u128, 0i128),
            (100, 1),
            (100, -1),
            (100, 100),
            (100, -100),
            (100_000, 73_911),
            (100_000, -99_999),
            (2_000_000, 1_876_543),
            (2_000_000, -1_234_567),
        ] {
            let target = PairingOutput::<Bn254>(gt_pow_i128(&base.0, t));
            assert_eq!(find_t_xtr_bsgs(&cpu, &target, &base, max_abs), Some(t));
            assert_eq!(find_t_xtr_bsgs(&gpu, &target, &base, max_abs), Some(t));
        }

        // Out-of-range target returns None
        let out_of_range = PairingOutput::<Bn254>(gt_pow_i128(&base.0, 200_001));
        assert_eq!(find_t_xtr_bsgs(&cpu, &out_of_range, &base, 100_000), None);
        assert_eq!(find_t_xtr_bsgs(&gpu, &out_of_range, &base, 100_000), None);
    }
}
