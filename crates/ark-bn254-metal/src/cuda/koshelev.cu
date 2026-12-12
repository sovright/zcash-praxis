
// ZCPX v5 records from the comb's normalized points. The constants and
// denominator checks are shared with the decoder in fold.cu.
__device__ __forceinline__ u64 sixth_root_rank(U256 t, const U256 *consts) {
    U256 zero = {};
    U256 x = fq_plain(t);
    U256 y = fq_plain(fq_mul(t, consts[13]));
    U256 z = fq_plain(fq_mul(t, consts[14]));
    return lt256(y, x) + lt256(z, x) + lt256(fq_sub(zero, x), x)
         + lt256(fq_sub(zero, y), x) + lt256(fq_sub(zero, z), x);
}

// A record ending in both flags cannot be a v5 record or an ordinary fallback.
// Use this marker for an exceptional comb addition so the host retries the batch.
template <class F>
__device__ __forceinline__ bool comb_failed(const Jac<F> &p) {
    return is_zero(p.z) && !is_zero(p.x);
}

template <class F>
__device__ __forceinline__ F kosh_fallback(const Jac<F> &p, U256 half) {
    return is_zero(p.z) ? flagged(p.x, ENC_INF) : encode(p.x, p.y, half);
}

// 16-lane batched Montgomery inversion in shared memory for a 128-thread block.
__device__ __forceinline__ U256 block_batch_inv(U256 val, bool ok, const U256 *consts) {
    __shared__ U256 s_dm[128];
    __shared__ U256 s_pre[128];
    u32 tid = threadIdx.x;
    U256 one = consts[8];
    s_dm[tid] = ok ? val : one;
    __syncthreads();
    if ((tid & 15u) == 0u) {
        u32 base = tid;
        U256 acc = one;
        for (u32 i = 0; i < 16u; ++i) {
            s_pre[base + i] = acc;
            acc = fq_mul(acc, s_dm[base + i]);
        }
        U256 inv = fq_pow(acc, consts[9]);
        for (int i = 15; i >= 0; --i) {
            U256 cur = s_dm[base + (u32)i];
            s_dm[base + (u32)i] = fq_mul(inv, s_pre[base + (u32)i]);
            inv = fq_mul(inv, cur);
        }
    }
    __syncthreads();
    return s_dm[tid];
}

// All 128 threads participate in the inversion, including the last partial block.
extern "C" __global__ void g1_koshelev_encode(const Jac<U256> *pts, const U256 *consts,
                                              U256 *out, u32 records) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    Jac<U256> a = {}, b = {}, c = {};
    if (i < records) {
        a = pts[3 * i];
        b = pts[3 * i + 1];
        c = pts[3 * i + 2];
    }
    U256 dy = fq_sub(b.y, a.y);
    bool ok = !is_zero(a.z) && !is_zero(b.z) && !is_zero(c.z)
           && !is_zero(a.x) && !is_zero(a.y) && !is_zero(dy);
    U256 inv = block_batch_inv(fq_mul(a.x, dy), ok, consts);
    if (i >= records) return;
    out += 3 * i;
    if (ok) {
        U256 xi = fq_mul(dy, inv);
        U256 u2 = fq_mul(b.x, xi);
        U256 u3 = fq_mul(c.x, xi);
        U256 s = fq_mul(fq_sub(c.y, a.y), fq_mul(a.x, inv));
        U256 d, nv, rn, m;
        if (!is_zero(kosh_g1_den(u2, u3, s, consts, d, nv, rn, m))) {
            u64 k = sixth_root_rank(fq_mul(a.y, xi), consts);
            u2 = fq_plain(u2); u2.l[3] |= ENC_NEG | ENC_INF;
            u3 = fq_plain(u3); u3.l[3] |= (k & 3ull) << 62;
            s = fq_plain(s); s.l[3] |= (k >> 2) << 62;
            out[0] = u2; out[1] = u3; out[2] = s;
            return;
        }
    }
    out[0] = kosh_fallback(a, consts[7]);
    out[1] = kosh_fallback(b, consts[7]);
    out[2] = (comb_failed(a) || comb_failed(b) || comb_failed(c))
           ? flagged(c.x, ENC_NEG | ENC_INF) : kosh_fallback(c, consts[7]);
}

extern "C" __global__ void g2_koshelev_encode(const Jac<Fq2> *pts, const U256 *consts,
                                              Fq2 *out, u32 records) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    Jac<Fq2> p = {};
    if (i < records) p = pts[i];
    bool ok = !is_zero(p.z) && !is_zero(p.x.c0) && !is_zero(p.y.c0);
    U256 inv = block_batch_inv(fq_mul(p.x.c0, p.y.c0), ok, consts);
    if (i >= records) return;
    if (ok) {
        U256 xi = fq_mul(p.y.c0, inv);
        U256 alpha = fq_mul(p.x.c1, xi);
        U256 beta = fq_mul(p.y.c1, fq_mul(p.x.c0, inv));
        U256 a1, b1, m;
        if (!is_zero(kosh_g2_den(alpha, beta, consts, a1, b1, m))) {
            u64 k = sixth_root_rank(fq_mul(p.y.c0, xi), consts);
            Fq2 rec = {fq_plain(alpha), fq_plain(beta)};
            rec.c0.l[3] |= ENC_NEG | ((k & 1ull) << 62);
            rec.c1.l[3] |= (k >> 1) << 62;
            out[i] = rec;
            return;
        }
    }
    out[i] = comb_failed(p) ? flagged(p.x, ENC_NEG | ENC_INF) : kosh_fallback(p, consts[7]);
}
