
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
    u32 per_group = (group_len + strip - 1) / strip;
    u32 g = t / per_group;
    u64 lo = (u64)g * group_len + (u64)(t % per_group) * strip;
    if (lo >= n) return;
    u64 group_end = (u64)(g + 1) * group_len;
    u64 hi = lo + strip < group_end ? lo + strip : group_end;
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

extern "C" __global__ void strip_sum_g2(const Aff<Fq2> *pts, const u32 *rejected, const Fq2 *one_p,
                                        Jac<Fq2> *out, u32 *status, u32 n, u32 group_len,
                                        u32 strip) {
    strip_sum_one<Fq2>(pts, rejected, one_p, out, status, n, group_len, strip);
}
