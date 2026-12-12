
// ---- Decrypt row folds: decompress, verify and sum compressed points on the device ----
// consts as for the square roots above, plus [6] = R^2 mod p (to Montgomery form) and
// [7] = (p - 1) / 2 (plain integer).

__device__ __forceinline__ bool lt256(U256 a, U256 b) {
    for (int i = 3; i >= 0; --i)
        if (a.l[i] != b.l[i]) return a.l[i] < b.l[i];
    return false;
}
__device__ __forceinline__ bool eq(U256 a, U256 b) {
    return ((a.l[0] ^ b.l[0]) | (a.l[1] ^ b.l[1]) | (a.l[2] ^ b.l[2]) | (a.l[3] ^ b.l[3])) == 0;
}
__device__ __forceinline__ bool eq(Fq2 a, Fq2 b) { return eq(a.c0, b.c0) && eq(a.c1, b.c1); }
__device__ __forceinline__ bool fq_canonical(U256 a) {
    U256 p; p.l[0] = P0; p.l[1] = P1; p.l[2] = P2; p.l[3] = P3;
    return lt256(a, p);
}
// Whether y is the larger of {y, -y} as integers, the order arkworks' sign flag uses.
__device__ __forceinline__ bool is_largest(U256 y, const U256 *consts) {
    U256 one = {}; one.l[0] = 1;
    return lt256(consts[7], fq_mul(y, one));
}
__device__ __forceinline__ bool is_largest(Fq2 y, const U256 *consts) {
    return is_largest(is_zero(y.c1) ? y.c0 : y.c1, consts);
}
__device__ __forceinline__ bool from_slot(U256 w, const U256 *consts, U256 *x) {
    if (!fq_canonical(w)) return false;
    *x = fq_mul(w, consts[6]);
    return true;
}
__device__ __forceinline__ bool from_slot(Fq2 w, const U256 *consts, Fq2 *x) {
    return from_slot(w.c0, consts, &x->c0) && from_slot(w.c1, consts, &x->c1);
}
__device__ __forceinline__ u64 take_flags(U256 *w) {
    u64 flags = w->l[3] >> 62;
    w->l[3] &= 0x3fffffffffffffffull;
    return flags;
}
__device__ __forceinline__ u64 take_flags(Fq2 *w) { return take_flags(&w->c1); }
// y with y^2 = x^3 + b, or false when there is none (or the method does not apply).
__device__ __forceinline__ bool curve_y(U256 x, const U256 *consts, U256 *y) {
    U256 rhs = fq_add(fq_mul(fq_sqr(x), x), consts[0]);
    *y = fq_pow(rhs, consts[4]);
    return eq(fq_sqr(*y), rhs);
}
__device__ __forceinline__ bool curve_y(Fq2 x, const U256 *consts, Fq2 *y) {
    Fq2 b; b.c0 = consts[1]; b.c1 = consts[2];
    Fq2 rhs = fq2_add(fq2_mul(fq2_sqr(x), x), b);
    // `fq2_sqrt` assumes `rhs.c1 != 0`; points with `rhs.c1 == 0` fall back to the host.
    if (is_zero(rhs.c1)) return false;
    *y = fq2_sqrt(rhs, consts);
    return eq(fq2_sqr(*y), rhs);
}

// pts[i] = the point in slot i (arkworks compressed encoding as little-endian words, the two
// flag bits on top). status[i] != 0 marks a slot that is anything other than a finite point
// with canonical coordinates on the curve; the host decides what such a slot means.
template <class F>
__device__ __forceinline__ void decompress_one(const F *slots, const U256 *consts, Aff<F> *pts,
                                               u32 *status, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    F w = slots[i];
    u64 flags = take_flags(&w);
    Aff<F> p = {};
    u32 st = 1;
    // Bit 0: infinity. Bit 1: y is the larger of the two roots.
    if ((flags & 1) == 0 && from_slot(w, consts, &p.x) && curve_y(p.x, consts, &p.y)) {
        if (is_largest(p.y, consts) != (flags == 2)) p.y = fsub(fzero(p.y), p.y);
        st = 0;
    }
    pts[i] = p;
    status[i] = st;
}

extern "C" __global__ void g1_decompress(const U256 *slots, const U256 *consts, Aff<U256> *pts,
                                         u32 *status, u32 n) {
    decompress_one<U256>(slots, consts, pts, status, n);
}

// The n points are groups of group_len. Thread t sums one strip of at most `strip`
// consecutive points of one group; out[t].z == 0 never happens for a good strip.
// status[t] != 0: the strip holds a rejected slot or hit an exceptional addition.
template <class F>
__device__ __forceinline__ void strip_sum_one(const Aff<F> *pts, const u32 *rejected, const F *one_p,
                                              Jac<F> *out, u32 *status, u32 n, u32 group_len,
                                              u32 strip) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    u32 per_group = 1u + (group_len - 1u) / strip;
    u32 g = t / per_group;
    u64 lo = (u64)g * group_len + (u64)(t % per_group) * strip;
    if (lo >= n) return;
    u64 group_end = (u64)(g + 1) * group_len;
    u64 hi = lo + strip < group_end ? lo + strip : group_end;
    if (hi > n) hi = n;
    Jac<F> acc = {};
    bool inf = true, bad = false;
    for (u64 k = lo; k < hi && !bad; ++k) bad = rejected[k] != 0 || !jac_madd(acc, inf, pts[k], one_p);
    if (inf || bad) acc.z = fzero(acc.z);
    out[t] = acc;
    status[t] = bad ? 1u : 0u;
}

extern "C" __global__ void strip_sum_g1(const Aff<U256> *pts, const u32 *rejected, const U256 *one_p,
                                        Jac<U256> *out, u32 *status, u32 n, u32 group_len,
                                        u32 strip) {
    strip_sum_one<U256>(pts, rejected, one_p, out, status, n, group_len, strip);
}

extern "C" __global__ void g2_decompress(const Fq2 *slots, const U256 *consts, Aff<Fq2> *pts,
                                         u32 *status, u32 n) {
    decompress_one<Fq2>(slots, consts, pts, status, n);
}

#if defined(__HIP__)
extern "C" __global__ __launch_bounds__(64, 1) void strip_sum_g2(
    const Aff<Fq2> *pts, const u32 *rejected, const Fq2 *one_p,
    Jac<Fq2> *out, u32 *status, u32 n, u32 group_len, u32 strip) {
    strip_sum_one<Fq2>(pts, rejected, one_p, out, status, n, group_len, strip);
}
#else
extern "C" __global__ void strip_sum_g2(const Aff<Fq2> *pts, const u32 *rejected, const Fq2 *one_p,
                                        Jac<Fq2> *out, u32 *status, u32 n, u32 group_len,
                                        u32 strip) {
    strip_sum_one<Fq2>(pts, rejected, one_p, out, status, n, group_len, strip);
}
#endif

// ---- Koshelev sixth-root G1 (3-point) and G2 (1-point) decompression (ZCPX v5) ----
// Uses consts[8..15]: [8]=1, [9]=p-2, [10]=(p-19)/108, [11]=eta9, [12]=eta9^2,
// [13]=zeta6^1, [14]=zeta6^2, [15]=1/3 (all Montgomery except [9], [10]; consts[0]=3 in Montgomery).

__device__ __forceinline__ U256 fq_mul9(U256 a) {
    U256 a2 = fq_dbl(a);
    U256 a4 = fq_dbl(a2);
    U256 a8 = fq_dbl(a4);
    return fq_add(a8, a);
}

// Solve m*r^6 = 3 without inverting m. Let z = m/3, h = (p-1)/18,
// e = (h-1)/6. For a nonzero sixth power z, z*(z^e)^6 = z^h is a cube
// root of unity. Multiplying by eta9 or eta9^2 covers the other two cases.
// Check the equation explicitly so non-residues still take the CPU path.
__device__ __forceinline__ bool kosh_root(U256 m, const U256 *consts, U256 *out) {
    U256 z = fq_mul(m, consts[15]);
    U256 r = fq_pow(z, consts[10]);
    U256 r2 = fq_sqr(r);
    U256 check = fq_mul(z, fq_mul(fq_sqr(r2), r2));
    if (eq(check, consts[8])) { *out = r; return true; }
    U256 eta3 = fq_mul(consts[11], consts[12]);
    if (eq(check, eta3)) { *out = fq_mul(r, consts[11]); return true; }
    if (eq(check, fq_sqr(eta3))) { *out = fq_mul(r, consts[12]); return true; }
    return false;
}

// Rank the scaled roots t = scale*r as on the wire, but return the corresponding
// unscaled r. This lets both decoders cancel the scale in the point formulas.
__device__ __forceinline__ U256 select_kosh_root(U256 root, U256 scale, u32 want_rank,
                                                 const U256 *consts) {
    U256 t0 = fq_mul(root, scale);
    U256 zero = {};
    U256 one_raw = {}; one_raw.l[0] = 1;
    U256 half = consts[7];
    U256 x0 = fq_mul(t0, one_raw);
    bool n0 = lt256(half, x0);
    if (n0) x0 = fq_sub(zero, x0);
    U256 x1 = fq_mul(fq_mul(t0, consts[13]), one_raw);
    bool n1 = lt256(half, x1);
    if (n1) x1 = fq_sub(zero, x1);
    U256 x2 = fq_mul(fq_mul(t0, consts[14]), one_raw);
    bool n2 = lt256(half, x2);
    if (n2) x2 = fq_sub(zero, x2);

    u32 r0 = (u32)lt256(x1, x0) + (u32)lt256(x2, x0);
    u32 r1 = (u32)lt256(x0, x1) + (u32)lt256(x2, x1);
    bool upper = want_rank >= 3u;
    u32 target = upper ? (5u - want_rank) : want_rank;
    u32 idx = (r0 == target) ? 0u : (r1 == target) ? 1u : 2u;
    bool neg = ((idx == 0u) ? n0 : (idx == 1u) ? n1 : n2) ^ upper;
    U256 res = (idx == 0u) ? root : fq_mul(root, (idx == 1u) ? consts[13] : consts[14]);
    return neg ? fq_sub(zero, res) : res;
}

// Keep the same nonzero-denominator checks as the CPU decoder. The encoder
// also uses them to select the standard fallback.
__device__ __forceinline__ U256 kosh_g1_den(U256 u2, U256 u3, U256 s, const U256 *consts,
                                             U256 &d, U256 &nv, U256 &rn, U256 &m) {
    U256 one = consts[8];
    U256 b_val = fq_sub(fq_mul(fq_sqr(u2), u2), one);
    U256 a_val = fq_sub(fq_mul(fq_sqr(u3), u3), one);
    U256 s2 = fq_sqr(s);
    d = fq_sub(a_val, fq_mul(s2, b_val));
    nv = fq_sub(fq_mul(fq_sub(fq_dbl(s), s2), b_val), a_val);
    U256 t = fq_mul(fq_mul(s, fq_sub(one, s)), fq_sub(fq_mul(s, b_val), a_val));
    rn = fq_dbl(fq_dbl(t));
    U256 d2 = fq_sqr(d);
    m = fq_mul(fq_sqr(rn), fq_sub(d2, rn));
    return fq_mul(d, m);
}

__device__ __forceinline__ U256 kosh_g2_den(U256 alpha, U256 beta, const U256 *consts,
                                             U256 &a1, U256 &b1, U256 &m) {
    U256 one = consts[8];
    U256 three = consts[0];
    U256 omb2 = fq_sub(one, fq_sqr(beta));
    U256 a0 = fq_sub(fq_mul9(omb2), fq_dbl(beta));
    a1 = fq_add(omb2, fq_dbl(fq_mul9(beta)));
    U256 a2 = fq_sqr(alpha);
    U256 c0 = fq_sub(one, fq_add(fq_dbl(a2), a2));
    U256 c1 = fq_mul(alpha, fq_sub(three, a2));
    U256 b0 = fq_sub(fq_mul9(c0), c1);
    b1 = fq_add(c0, fq_mul9(c1));
    U256 diff = fq_sub(fq_mul(a0, b1), fq_mul(a1, b0));
    U256 b1_3 = fq_mul(fq_sqr(b1), b1);
    m = fq_mul(fq_mul(fq_sqr(a1), diff), b1_3);
    return fq_mul(b1, m);
}

// Decompresses `n_rec` 96-byte Koshelev G1 triples into
// `3 * n_rec` affine Montgomery points; non-Koshelev/invalid triples get status = 1.
extern "C" __global__ void g1_koshelev_decompress(const U256 *recs, const U256 *consts,
                                                  Aff<U256> *pts, u32 *status, u32 n_rec) {
    u32 r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rec) return;
    u64 base = 3ull * r;
    U256 w0 = recs[base], w1 = recs[base + 1], w2 = recs[base + 2];
    u64 f0 = take_flags(&w0);
    u64 f1 = take_flags(&w1);
    u64 f2 = take_flags(&w2);
    u32 k = (u32)(f1 | ((f2 & 1ull) << 2));
    U256 u2, u3, s, d, nv, rn, m, root;
    bool ok = f0 == 3ull && k < 6u && (f2 & 2ull) == 0ull
           && from_slot(w0, consts, &u2) && from_slot(w1, consts, &u3)
           && from_slot(w2, consts, &s)
           && !is_zero(kosh_g1_den(u2, u3, s, consts, d, nv, rn, m))
           && kosh_root(m, consts, &root);
    Aff<U256> p0 = {}, p1 = {}, p2 = {};
    if (ok) {
        U256 u = select_kosh_root(root, d, k, consts);
        // t = d*u, so x1 = rn*t^2/d^2 = rn*u^2 and y2 = (nv/d)*y1 = nv*x1*u.
        p0.x = fq_mul(rn, fq_sqr(u));
        U256 xu = fq_mul(p0.x, u);
        p0.y = fq_mul(d, xu);
        p1.x = fq_mul(u2, p0.x);
        p1.y = fq_mul(nv, xu);
        p2.x = fq_mul(u3, p0.x);
        p2.y = fq_add(p0.y, fq_mul(s, fq_sub(p1.y, p0.y)));
    }
    pts[base] = p0;
    pts[base + 1] = p1;
    pts[base + 2] = p2;
    status[base] = status[base + 1] = status[base + 2] = ok ? 0u : 1u;
}

// Decompresses `n` 64-byte Koshelev G2 records into affine
// Montgomery points; non-Koshelev/invalid slots get status = 1.
extern "C" __global__ void g2_koshelev_decompress(const Fq2 *slots, const U256 *consts,
                                                  Aff<Fq2> *pts, u32 *status, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fq2 w = slots[i];
    u64 f0 = take_flags(&w.c0);
    u64 f1 = take_flags(&w.c1);
    u32 k = (u32)((f0 & 1ull) | (f1 << 1));
    U256 alpha, beta, a1, b1, m, root;
    bool ok = (f0 & 2ull) != 0ull && k < 6u
           && from_slot(w.c0, consts, &alpha) && from_slot(w.c1, consts, &beta)
           && !is_zero(kosh_g2_den(alpha, beta, consts, a1, b1, m))
           && kosh_root(m, consts, &root);
    Aff<Fq2> p = {};
    if (ok) {
        U256 u = select_kosh_root(root, b1, k, consts);
        U256 t = fq_mul(b1, u);
        // x0 = (a1/b1)*t^2 = a1*u*t.
        p.x.c0 = fq_mul(a1, fq_mul(u, t));
        p.x.c1 = fq_mul(alpha, p.x.c0);
        p.y.c0 = fq_mul(p.x.c0, t);
        p.y.c1 = fq_mul(beta, p.y.c0);
    }
    pts[i] = p;
    status[i] = ok ? 0u : 1u;
}

// Like `strip_sum_g1`, but `pts` holds `groups * (3 * group_triples)` points from active
// Koshelev triples and `masks[t]` (3 bits) selects which points of triple `t` enter the sum.
extern "C" __global__ void strip_sum_g1_masked(const Aff<U256> *pts, const u32 *rejected,
                                               const u32 *masks, const U256 *one_p,
                                               Jac<U256> *out, u32 *status, u32 n_pts,
                                               u32 group_len, u32 strip) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    u32 per_group = 1u + (group_len - 1u) / strip;
    u32 g = t / per_group;
    u64 lo = (u64)g * group_len + (u64)(t % per_group) * strip;
    if (lo >= n_pts) return;
    u64 group_end = (u64)(g + 1) * group_len;
    u64 hi = lo + strip < group_end ? lo + strip : group_end;
    if (hi > n_pts) hi = n_pts;
    Jac<U256> acc = {};
    bool inf = true, bad = false;
    for (u64 k = lo; k < hi && !bad; ++k) {
        if (rejected[k] != 0u) {
            bad = true;
        } else if ((masks[k / 3] >> (u32)(k % 3)) & 1u) {
            bad = !jac_madd(acc, inf, pts[k], one_p);
        }
    }
    if (inf || bad) acc.z = fzero(acc.z);
    out[t] = acc;
    status[t] = bad ? 1u : 0u;
}

// Combine strips within a row before download. Each lane steps by the row's
// output length so neighboring lanes read neighboring Jacobians. A rejected
// input invalidates its group even if its coordinates are the identity.
template <class F>
__device__ __forceinline__ void fold_part(const Jac<F> *sums, const u32 *status,
                                          Jac<F> *out, u32 *bad, u32 n, u32 strips, u32 parts) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u64 base = (u64)(i / parts) * strips;
    Jac<F> acc = {};
    u32 rejected = 0;
    for (u64 j = i % parts; j < strips; j += parts) {
        if (status[base + j]) { rejected = 1; break; }
        jac_add(acc, sums[base + j]);
    }
    out[i] = acc;
    bad[i] = rejected;
}

extern "C" __global__ void fold_part_g1(const Jac<U256> *sums, const u32 *status, Jac<U256> *out,
                                        u32 *bad, u32 n, u32 strips, u32 parts) {
    fold_part(sums, status, out, bad, n, strips, parts);
}

extern "C" __global__ __launch_bounds__(64, 1) void fold_part_g2(
    const Jac<Fq2> *sums, const u32 *status, Jac<Fq2> *out, u32 *bad, u32 n, u32 strips, u32 parts) {
    fold_part(sums, status, out, bad, n, strips, parts);
}
