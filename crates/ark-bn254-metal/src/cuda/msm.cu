
// ---- Bucket sums for Pippenger MSM: one thread per bucket, Jacobian mixed adds ----

// out[b] = sum of the points listed in idx[starts[b] .. starts[b + 1]); bit 31 of an entry
// negates the point. z == 0 marks an empty bucket; status[b] != 0 marks an exceptional
// addition (equal or opposite operands), which the host recomputes.
template <class F>
__device__ __forceinline__ void bucket_sum_one(const Aff<F> *pts, const u32 *idx, const u32 *starts,
                                               const F *one_p, Jac<F> *out, u32 *status, u32 nb) {
    u32 b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    Jac<F> acc = {};
    bool inf = true, bad = false;
    for (u32 k = starts[b], end = starts[b + 1]; k < end; ++k) {
        u32 e = idx[k];
        Aff<F> p = pts[e & 0x7fffffffu];
        // (0, 0) cannot lie on y^2 = x^3 + b (b != 0), so it uniquely encodes the identity.
        if (is_zero(p.x) && is_zero(p.y)) continue;
        if (e >> 31) p.y = fsub(fzero(p.y), p.y);
        if (!jac_madd(acc, inf, p, one_p)) { bad = true; break; }
    }
    if (inf || bad) acc.z = fzero(acc.z);
    out[b] = acc;
    status[b] = bad ? 1u : 0u;
}

extern "C" __global__ void bucket_sum_g1(const Aff<U256> *pts, const u32 *idx, const u32 *starts,
                                         const U256 *one_p, Jac<U256> *out, u32 *status, u32 nb) {
    bucket_sum_one<U256>(pts, idx, starts, one_p, out, status, nb);
}

#if defined(__HIP__)
extern "C" __global__ __launch_bounds__(64, 1) void bucket_sum_g2(
    const Aff<Fq2> *pts, const u32 *idx, const u32 *starts,
    const Fq2 *one_p, Jac<Fq2> *out, u32 *status, u32 nb) {
    bucket_sum_one<Fq2>(pts, idx, starts, one_p, out, status, nb);
}
#else
extern "C" __global__ void bucket_sum_g2(const Aff<Fq2> *pts, const u32 *idx, const u32 *starts,
                                         const Fq2 *one_p, Jac<Fq2> *out, u32 *status, u32 nb) {
    bucket_sum_one<Fq2>(pts, idx, starts, one_p, out, status, nb);
}
#endif

// ---- Window sums of a bucket MSM: the running-sum combine, on the device ----

// a = 2a in Jacobian coordinates (dbl-2009-l, a = 0); z == 0 is the identity.
template <class F>
#if defined(__HIP__)
__device__ __noinline__ void jac_dbl(Jac<F> &a) {
#else
__device__ __forceinline__ void jac_dbl(Jac<F> &a) {
#endif
    F A = fsqr(a.x), B = fsqr(a.y), C = fsqr(B);
    F D = fsub(fsub(fsqr(fadd(a.x, B)), A), C); D = fadd(D, D);
    F E = fadd(fadd(A, A), A);
    F x3 = fsub(fsqr(E), fadd(D, D));
    F c8 = fadd(C, C); c8 = fadd(c8, c8); c8 = fadd(c8, c8);
    F y3 = fsub(fmul(E, fsub(D, x3)), c8);
    F z3 = fmul(a.y, a.z); z3 = fadd(z3, z3);
    a.x = x3; a.y = y3; a.z = z3;
}

// a += b for Jacobian points with every case covered (add-2007-bl, doubling when the operands
// are equal); z == 0 is the identity.
template <class F>
#if defined(__HIP__)
__device__ __noinline__ void jac_add(Jac<F> &a, const Jac<F> &b) {
#else
__device__ __forceinline__ void jac_add(Jac<F> &a, const Jac<F> &b) {
#endif
    if (is_zero(b.z)) return;
    if (is_zero(a.z)) { a = b; return; }
    F z1z1 = fsqr(a.z), z2z2 = fsqr(b.z);
    F u1 = fmul(a.x, z2z2), u2 = fmul(b.x, z1z1);
    F s1 = fmul(fmul(a.y, b.z), z2z2), s2 = fmul(fmul(b.y, a.z), z1z1);
    F h = fsub(u2, u1), r = fsub(s2, s1);
    if (is_zero(h)) {
        if (is_zero(r)) jac_dbl(a);
        else a.z = fzero(a.z);
        return;
    }
    r = fadd(r, r);
    F i = fadd(h, h); i = fsqr(i);
    F j = fmul(h, i), v = fmul(u1, i);
    F x3 = fsub(fsub(fsqr(r), j), fadd(v, v));
    F sj = fmul(s1, j);
    F y3 = fsub(fmul(r, fsub(v, x3)), fadd(sj, sj));
    F z3 = fmul(fsub(fsub(fsqr(fadd(a.z, b.z)), z1z1), z2z2), h);
    a.x = x3; a.y = y3; a.z = z3;
}

// A window of `half` buckets in `parts` runs of len = half / parts buckets, run k holding
// buckets b = k * len + 1 ..= (k + 1) * len. For run t = w * parts + k, where B_b adds up the
// segment sums segs[bucket_segs[g] .. bucket_segs[g + 1]) of bucket g = w * half + b - 1:
// run[t] = sum_b B_b and loc[t] = sum_b (b - k * len) * B_b, by a running sum from its top
// bucket. part_status[t] != 0 when one of those segments has a non-zero status (an
// exceptional addition: its sum is not the segment's).
template <class F>
__device__ __forceinline__ void window_part_one(const Jac<F> *segs, const u32 *seg_status,
                                                const u32 *bucket_segs, Jac<F> *loc, Jac<F> *run,
                                                u32 *part_status, u32 windows, u32 half,
                                                u32 parts) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= windows * parts) return;
    u32 w = t / parts, k = t - w * parts, len = half / parts;
    Jac<F> running = {}, res = {};
    u32 bad = 0;
    for (u32 b = len; b-- > 0;) {
        u32 g = w * half + k * len + b;
        for (u32 sg = bucket_segs[g], end = bucket_segs[g + 1]; sg < end; ++sg) {
            bad |= seg_status[sg];
            jac_add(running, segs[sg]);
        }
        jac_add(res, running);
    }
    loc[t] = res;
    run[t] = running;
    part_status[t] = bad ? 1u : 0u;
}

// One level of joining runs pairwise: runs 2i and 2i + 1 (the left one 2^shift buckets wide)
// become run i, with run = run_l + run_r and loc = loc_l + loc_r + 2^shift * run_r, so loc
// stays sum_b (b - first) * B_b for the run's buckets after its first. Halving the runs until
// one per window is left makes loc the window's sum_b b * B_b. Statuses are OR'ed.
template <class F>
__device__ __forceinline__ void window_merge_one(const Jac<F> *loc, const Jac<F> *run,
                                                 const u32 *status, Jac<F> *loc_out,
                                                 Jac<F> *run_out, u32 *status_out, u32 pairs,
                                                 u32 shift) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    Jac<F> r = run[2 * i + 1], l = loc[2 * i], s = run[2 * i];
    jac_add(l, loc[2 * i + 1]);
    jac_add(s, r);
    for (u32 j = 0; j < shift; ++j) jac_dbl(r);
    jac_add(l, r);
    loc_out[i] = l;
    run_out[i] = s;
    status_out[i] = status[2 * i] | status[2 * i + 1];
}

extern "C" __global__ void window_part_g1(const Jac<U256> *segs, const u32 *seg_status,
                                          const u32 *bucket_segs, Jac<U256> *loc, Jac<U256> *run,
                                          u32 *part_status, u32 windows, u32 half, u32 parts) {
    window_part_one<U256>(segs, seg_status, bucket_segs, loc, run, part_status, windows, half,
                          parts);
}

#if defined(__HIP__)
extern "C" __global__ __launch_bounds__(64, 1) void window_part_g2(
    const Jac<Fq2> *segs, const u32 *seg_status, const u32 *bucket_segs,
    Jac<Fq2> *loc, Jac<Fq2> *run, u32 *part_status, u32 windows, u32 half, u32 parts) {
    window_part_one<Fq2>(segs, seg_status, bucket_segs, loc, run, part_status, windows, half,
                         parts);
}
#else
extern "C" __global__ void window_part_g2(const Jac<Fq2> *segs, const u32 *seg_status,
                                          const u32 *bucket_segs, Jac<Fq2> *loc, Jac<Fq2> *run,
                                          u32 *part_status, u32 windows, u32 half, u32 parts) {
    window_part_one<Fq2>(segs, seg_status, bucket_segs, loc, run, part_status, windows, half,
                         parts);
}
#endif

extern "C" __global__ void window_merge_g1(const Jac<U256> *loc, const Jac<U256> *run,
                                           const u32 *status, Jac<U256> *loc_out,
                                           Jac<U256> *run_out, u32 *status_out, u32 pairs,
                                           u32 shift) {
    window_merge_one<U256>(loc, run, status, loc_out, run_out, status_out, pairs, shift);
}

#if defined(__HIP__)
extern "C" __global__ __launch_bounds__(64, 1) void window_merge_g2(
    const Jac<Fq2> *loc, const Jac<Fq2> *run, const u32 *status, Jac<Fq2> *loc_out,
    Jac<Fq2> *run_out, u32 *status_out, u32 pairs, u32 shift) {
    window_merge_one<Fq2>(loc, run, status, loc_out, run_out, status_out, pairs, shift);
}
#else
extern "C" __global__ void window_merge_g2(const Jac<Fq2> *loc, const Jac<Fq2> *run,
                                           const u32 *status, Jac<Fq2> *loc_out,
                                           Jac<Fq2> *run_out, u32 *status_out, u32 pairs,
                                           u32 shift) {
    window_merge_one<Fq2>(loc, run, status, loc_out, run_out, status_out, pairs, shift);
}
#endif

// ---- Bucket layout of signed-window MSMs, planned on the device ----

// The signed c-bit digits of a scalar of 4 limbs, from the lowest window: a window's value
// plus the carry, less 2^c (carrying one) when above 2^(c-1). Calls f(window, digit) for each
// nonzero digit. The caller picks n_win so that the top window never carries out.
template <class Fn>
__device__ __forceinline__ void signed_digits(const u64 *s, u32 c, u32 n_win, Fn f) {
    const u32 half = 1u << (c - 1);
    const u64 mask = (1ull << c) - 1;
    u32 carry = 0;
    for (u32 j = 0; j < n_win; ++j) {
        u32 bit = j * c, li = bit >> 6, bo = bit & 63;
        u64 lo = li < 4 ? (s[li] >> bo) : 0;
        u64 hi = (bo + c > 64 && li < 3) ? (s[li + 1] << (64 - bo)) : 0;
        u32 val = (u32)((lo | hi) & mask) + carry;
        carry = val > half ? 1u : 0u;
        int d = carry ? (int)val - (int)(1u << c) : (int)val;
        if (d != 0) f(j, d);
    }
}

// For `sets` vectors of `n` scalars over the same points (scalars[set * n + i]): counts each
// bucket's entries, counts[(set * n_win + j) * half + |d| - 1] for digit d of window j. The
// counts start zeroed.
extern "C" __global__ void msm_count(const U256 *scalars, u32 *counts, u32 n, u32 sets, u32 c,
                                     u32 n_win) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)n * (u64)sets) return;
    const u32 half = 1u << (c - 1);
    u32 *base = counts + (u64)(t / n) * n_win * half;
    signed_digits(scalars[t].l, c, n_win, [&](u32 j, int d) {
        atomicAdd(base + j * half + (u32)(d < 0 ? -d : d) - 1, 1u);
    });
}

// The entries of the buckets counted by msm_count: cursor (as laid out for counts) holds each
// bucket's first position in idx and advances past it; the entry is the point index, with bit
// 31 set for a negative digit. Order within a bucket is whatever the atomics give.
extern "C" __global__ void msm_scatter(const U256 *scalars, u32 *cursor, u32 *idx, u32 n, u32 sets,
                                       u32 c, u32 n_win) {
    u64 t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (u64)n * (u64)sets) return;
    const u32 half = 1u << (c - 1);
    u64 set = t / n;
    u32 i = (u32)(t - set * n);
    u32 *base = cursor + set * n_win * half;
    signed_digits(scalars[t].l, c, n_win, [&](u32 j, int d) {
        u32 at = atomicAdd(base + j * half + (u32)(d < 0 ? -d : d) - 1, 1u);
        idx[at] = i | (d < 0 ? 0x80000000u : 0u);
    });
}
