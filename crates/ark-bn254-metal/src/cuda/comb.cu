
// ---- Fixed-base signed-window comb (G1 over Fq, G2 over Fq2), Jacobian mixed adds ----

__device__ __forceinline__ bool is_zero(U256 a) { return (a.l[0] | a.l[1] | a.l[2] | a.l[3]) == 0; }
__device__ __forceinline__ bool is_zero(Fq2 a) { return is_zero(a.c0) && is_zero(a.c1); }
__device__ __forceinline__ U256 fzero(U256) { U256 z = {}; return z; }
__device__ __forceinline__ Fq2 fzero(Fq2) { Fq2 z = {}; return z; }
__device__ __forceinline__ U256 fadd(U256 a, U256 b) { return fq_add(a, b); }
__device__ __forceinline__ U256 fsub(U256 a, U256 b) { return fq_sub(a, b); }
__device__ __forceinline__ U256 fmul(U256 a, U256 b) { return fq_mul(a, b); }
__device__ __forceinline__ Fq2 fadd(Fq2 a, Fq2 b) { return fq2_add(a, b); }
__device__ __forceinline__ Fq2 fsub(Fq2 a, Fq2 b) { return fq2_sub(a, b); }
__device__ __forceinline__ Fq2 fmul(Fq2 a, Fq2 b) { return fq2_mul(a, b); }
__device__ __forceinline__ U256 fsqr(U256 a) { return fq_sqr(a); }
__device__ __forceinline__ Fq2 fsqr(Fq2 a) { return fq2_sqr(a); }

template <class F> struct Aff { F x, y; };
template <class F> struct Jac { F x, y, z; };

// acc += p for an affine p that is not the identity (madd-2007-bl); `inf` says acc is still
// the identity. False on an exceptional addition (equal or opposite operands): acc is then
// left as it was.
template <class F>
__device__ __forceinline__ bool jac_madd(Jac<F> &acc, bool &inf, const Aff<F> &p, const F *one_p) {
    if (inf) {
        acc.x = p.x; acc.y = p.y; acc.z = *one_p; inf = false;
        return true;
    }
    F z1z1 = fsqr(acc.z);
    F u2 = fmul(p.x, z1z1);
    F s2 = fmul(fmul(p.y, acc.z), z1z1);
    F h = fsub(u2, acc.x);
    if (is_zero(h)) return false;
    F hh = fsqr(h);
    F ii = fadd(hh, hh); ii = fadd(ii, ii);
    F j = fmul(h, ii);
    F r = fsub(s2, acc.y); r = fadd(r, r);
    F v = fmul(acc.x, ii);
    F x3 = fsub(fsub(fsqr(r), j), fadd(v, v));
    F yj = fmul(acc.y, j);
    F y3 = fsub(fmul(r, fsub(v, x3)), fadd(yj, yj));
    F zh = fadd(acc.z, h);
    acc.z = fsub(fsub(fsqr(zh), z1z1), hh);
    acc.x = x3; acc.y = y3;
    return true;
}

// out[i] = scalars[i] * G using table[win * half + (mag - 1)] = mag * 2^(w*win) * G (affine,
// Montgomery). z == 0 with x == 0 is infinity; z == 0 with x != 0 marks an exceptional addition,
// which the host recomputes.
template <class F>
__device__ __forceinline__ void comb_one(const U256 *scalars, const Aff<F> *table, const F *one_p,
                                         Jac<F> *out, u32 n, u32 w, u32 n_win) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    U256 s = scalars[i];
    const u32 half = 1u << (w - 1);
    const u64 mask = (1ull << w) - 1;
    Jac<F> acc = {};
    bool inf = true, bad = false;
    u32 carry = 0;
    for (u32 win = 0; win < n_win; ++win) {
        u32 bit = win * w, li = bit >> 6, bo = bit & 63;
        u64 lo = li < 4 ? (s.l[li] >> bo) : 0;
        u64 hi = (bo + w > 64 && li < 3) ? (s.l[li + 1] << (64 - bo)) : 0;
        u32 val = (u32)((lo | hi) & mask) + carry;
        bool neg = val > half;
        u32 mag = neg ? (1u << w) - val : val;
        carry = neg ? 1 : 0;
        if (mag == 0) continue;
        Aff<F> p = table[win * half + (mag - 1)];
        if (neg) p.y = fsub(fzero(p.y), p.y);
        if (!jac_madd(acc, inf, p, one_p)) { bad = true; break; }
    }
    if (inf || bad) acc.z = fzero(acc.z);
    if (bad) acc.x = *one_p;
    out[i] = acc;
}

extern "C" __global__ void comb_g1(const U256 *scalars, const Aff<U256> *table, const U256 *one_p,
                                   Jac<U256> *out, u32 n, u32 w, u32 n_win) {
    comb_one<U256>(scalars, table, one_p, out, n, w, n_win);
}

extern "C" __global__ void comb_g2(const U256 *scalars, const Aff<Fq2> *table, const Fq2 *one_p,
                                   Jac<Fq2> *out, u32 n, u32 w, u32 n_win) {
    comb_one<Fq2>(scalars, table, one_p, out, n, w, n_win);
}
