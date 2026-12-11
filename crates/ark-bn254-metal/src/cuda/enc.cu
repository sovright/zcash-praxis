
// ---- Fixed-base encode tail: Jacobian points to arkworks compressed encodings ----
// A slot is the encoding's bytes as little-endian words, the two flag bits on top of the last
// word: the plain x with "y is the larger root" in bit 63, or all zero with the infinity bit.
// Both flags together are not an encoding: they mark a point the host must compute itself.
// consts: [0] = p - 2, [1] = (p - 1) / 2 (plain integers).

#define ENC_K 32
#define ENC_NEG (1ull << 63)
#define ENC_INF (1ull << 62)

__device__ __forceinline__ U256 fq_plain(U256 a) {
    U256 one = {}; one.l[0] = 1;
    return fq_mul(a, one);
}

// a > (p - 1) / 2 for a plain a, i.e. a > -a.
__device__ __forceinline__ bool gt_half(U256 a, U256 half) {
    for (int i = 3; i >= 0; --i) {
        if (a.l[i] != half.l[i]) return a.l[i] > half.l[i];
    }
    return false;
}

__device__ __forceinline__ U256 finv(U256 a, U256 pm2) { return fq_pow(a, pm2); }
__device__ __forceinline__ Fq2 finv(Fq2 a, U256 pm2) {
    U256 ni = fq_pow(fq_add(fq_sqr(a.c0), fq_sqr(a.c1)), pm2);
    Fq2 r;
    r.c0 = fq_mul(a.c0, ni);
    r.c1 = fq_sub(fzero(a.c1), fq_mul(a.c1, ni));
    return r;
}

__device__ __forceinline__ U256 encode(U256 x, U256 y, U256 half) {
    U256 o = fq_plain(x);
    if (gt_half(fq_plain(y), half)) o.l[3] |= ENC_NEG;
    return o;
}
// Fq2 orders by c1 first.
__device__ __forceinline__ Fq2 encode(Fq2 x, Fq2 y, U256 half) {
    Fq2 o;
    o.c0 = fq_plain(x.c0);
    o.c1 = fq_plain(x.c1);
    U256 y1 = fq_plain(y.c1);
    bool neg = is_zero(y1) ? gt_half(fq_plain(y.c0), half) : gt_half(y1, half);
    if (neg) o.c1.l[3] |= ENC_NEG;
    return o;
}
__device__ __forceinline__ U256 flagged(U256, u64 f) { U256 o = {}; o.l[3] = f; return o; }
__device__ __forceinline__ Fq2 flagged(Fq2, u64 f) { Fq2 o = {}; o.c1.l[3] = f; return o; }

// For v5, write affine x/y in place for the record kernel. Preserve the original z to
// distinguish finite points from infinity and exceptional additions.
// Each thread normalizes ENC_K consecutive points with one shared inversion. A point with
// z == 0 is infinity when its x is zero too and is left to the host otherwise (see `comb_one`).
template <class F>
__device__ __forceinline__ void compress_chunk(const Jac<F> *in, const F *one_p,
                                               const U256 *consts, F *out, u32 n,
                                               Jac<F> *normalized = nullptr) {
    u32 lo = (blockIdx.x * blockDim.x + threadIdx.x) * ENC_K;
    if (lo >= n) return;
    u32 cnt = n - lo < ENC_K ? n - lo : ENC_K;
    F pre[ENC_K];
    F acc = *one_p;
    for (u32 i = 0; i < cnt; ++i) {
        F z = in[lo + i].z;
        if (!is_zero(z)) acc = fmul(acc, z);
        pre[i] = acc;
    }
    F inv = finv(acc, consts[0]);
    U256 half = consts[1];
    for (int i = (int)cnt - 1; i >= 0; --i) {
        Jac<F> p = in[lo + i];
        if (is_zero(p.z)) {
            if (!normalized) out[lo + i] = flagged(p.x, is_zero(p.x) ? ENC_INF : (ENC_NEG | ENC_INF));
            continue;
        }
        F zi = i ? fmul(inv, pre[i - 1]) : inv;
        inv = fmul(inv, p.z);
        F z2 = fsqr(zi);
        F x = fmul(p.x, z2);
        F y = fmul(fmul(p.y, z2), zi);
        if (normalized) {
            normalized[lo + i].x = x;
            normalized[lo + i].y = y;
        } else {
            out[lo + i] = encode(x, y, half);
        }
    }
}

extern "C" __global__ void compress_g1(const Jac<U256> *in, const U256 *one_p, const U256 *consts,
                                       U256 *out, u32 n) {
    compress_chunk<U256>(in, one_p, consts, out, n);
}

extern "C" __global__ void compress_g2(const Jac<Fq2> *in, const Fq2 *one_p, const U256 *consts,
                                       Fq2 *out, u32 n) {
    compress_chunk<Fq2>(in, one_p, consts, out, n);
}

// Separate entry points keep v1/v3 compression free of a run-time format branch.
extern "C" __global__ void normalize_g1(Jac<U256> *pts, const U256 *one_p,
                                        const U256 *consts, u32 n) {
    compress_chunk<U256>(pts, one_p, consts, nullptr, n, pts);
}

extern "C" __global__ void normalize_g2(Jac<Fq2> *pts, const Fq2 *one_p,
                                        const U256 *consts, u32 n) {
    compress_chunk<Fq2>(pts, one_p, consts, nullptr, n, pts);
}

// ---- Fixed-base comb tables, built on the device ----
// jac[win * half + i] = (i + 1) * B_win for B_win = 2^(w * win) * G, by doubling the filled
// prefix: with m entries per window filled, entry m + i is entry i plus m * B_win, except the
// last, 2m * B_win, which that sum would double. Both multiples come from
// pow[k * n_win + win] = 2^k * B_win (affine), m = 2^k. The launch with m == 0 seeds entry 0.
template <class F>
__device__ __forceinline__ void table_extend(Jac<F> *jac, const Aff<F> *pow, const F *one_p,
                                             u32 n_win, u32 half, u32 m, u32 k) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    u32 per = m ? m : 1;
    if (idx >= n_win * per) return;
    u32 win = idx / per, i = idx % per;
    Jac<F> *base = jac + (u64)win * half;
    Jac<F> o = {};
    bool inf = true;
    if (m != 0 && i + 1 < m) { o = base[i]; inf = false; }
    // Onto the identity the addition copies the point: the seed and each window's last entry.
    // Elsewhere the operands are distinct multiples below 2m, so it is never exceptional.
    Aff<F> p = pow[(inf && m ? k + 1 : k) * n_win + win];
    jac_madd(o, inf, p, one_p);
    base[m + i] = o;
}

extern "C" __global__ void table_extend_g1(Jac<U256> *jac, const Aff<U256> *pow,
                                           const U256 *one_p, u32 n_win, u32 half, u32 m,
                                           u32 k) {
    table_extend<U256>(jac, pow, one_p, n_win, half, m, k);
}

extern "C" __global__ void table_extend_g2(Jac<Fq2> *jac, const Aff<Fq2> *pow, const Fq2 *one_p,
                                           u32 n_win, u32 half, u32 m, u32 k) {
    table_extend<Fq2>(jac, pow, one_p, n_win, half, m, k);
}

// Jacobian to affine (Montgomery), ENC_K points per thread with one shared inversion. No
// table entry is the identity.
template <class F>
__device__ __forceinline__ void table_affine(const Jac<F> *in, const F *one_p,
                                             const U256 *consts, Aff<F> *out, u32 n) {
    u32 lo = (blockIdx.x * blockDim.x + threadIdx.x) * ENC_K;
    if (lo >= n) return;
    u32 cnt = n - lo < ENC_K ? n - lo : ENC_K;
    F pre[ENC_K];
    F acc = *one_p;
    for (u32 i = 0; i < cnt; ++i) {
        acc = fmul(acc, in[lo + i].z);
        pre[i] = acc;
    }
    F inv = finv(acc, consts[0]);
    for (int i = (int)cnt - 1; i >= 0; --i) {
        Jac<F> p = in[lo + i];
        F zi = i ? fmul(inv, pre[i - 1]) : inv;
        inv = fmul(inv, p.z);
        F z2 = fsqr(zi);
        Aff<F> o;
        o.x = fmul(p.x, z2);
        o.y = fmul(fmul(p.y, z2), zi);
        out[lo + i] = o;
    }
}

extern "C" __global__ void table_affine_g1(const Jac<U256> *in, const U256 *one_p,
                                           const U256 *consts, Aff<U256> *out, u32 n) {
    table_affine<U256>(in, one_p, consts, out, n);
}

extern "C" __global__ void table_affine_g2(const Jac<Fq2> *in, const Fq2 *one_p,
                                           const U256 *consts, Aff<Fq2> *out, u32 n) {
    table_affine<Fq2>(in, one_p, consts, out, n);
}
