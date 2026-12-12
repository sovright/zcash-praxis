
// BN254 scalar-field (Fr) radix-2 NTT.
#define R0 0x43e1f593f0000001ull
#define R1 0x2833e84879b97091ull
#define R2 0xb85045b68181585dull
#define R3 0x30644e72e131a029ull
#define FR_INV32 0xefffffffu

#if defined(__HIP__)
__device__ __forceinline__ U256 fr_reduce_once(U256 a) {
    U256 d;
    u64 borrow = 0;
    d.l[0] = __builtin_subcll(a.l[0], R0, borrow, &borrow);
    d.l[1] = __builtin_subcll(a.l[1], R1, borrow, &borrow);
    d.l[2] = __builtin_subcll(a.l[2], R2, borrow, &borrow);
    d.l[3] = __builtin_subcll(a.l[3], R3, borrow, &borrow);
    return borrow ? a : d;
}

__device__ __forceinline__ U256 fr_add(U256 a, U256 b) {
    U256 s;
    u64 carry = 0;
    s.l[0] = __builtin_addcll(a.l[0], b.l[0], carry, &carry);
    s.l[1] = __builtin_addcll(a.l[1], b.l[1], carry, &carry);
    s.l[2] = __builtin_addcll(a.l[2], b.l[2], carry, &carry);
    s.l[3] = __builtin_addcll(a.l[3], b.l[3], carry, &carry);
    // r < 2^254 so a + b never overflows 256 bits.
    return fr_reduce_once(s);
}

__device__ __forceinline__ U256 fr_sub(U256 a, U256 b) {
    U256 d;
    u64 borrow = 0;
    d.l[0] = __builtin_subcll(a.l[0], b.l[0], borrow, &borrow);
    d.l[1] = __builtin_subcll(a.l[1], b.l[1], borrow, &borrow);
    d.l[2] = __builtin_subcll(a.l[2], b.l[2], borrow, &borrow);
    d.l[3] = __builtin_subcll(a.l[3], b.l[3], borrow, &borrow);
    if (borrow) {
        u64 carry = 0;
        d.l[0] = __builtin_addcll(d.l[0], R0, carry, &carry);
        d.l[1] = __builtin_addcll(d.l[1], R1, carry, &carry);
        d.l[2] = __builtin_addcll(d.l[2], R2, carry, &carry);
        d.l[3] = __builtin_addcll(d.l[3], R3, carry, &carry);
    }
    return d;
}
#else
__device__ __forceinline__ U256 fr_reduce_once(U256 a) {
    U256 d;
    u64 t0, t1, t2, t3, borrow;
    asm("sub.cc.u64 %0, %5, %9;\n\t"
        "subc.cc.u64 %1, %6, %10;\n\t"
        "subc.cc.u64 %2, %7, %11;\n\t"
        "subc.cc.u64 %3, %8, %12;\n\t"
        "subc.u64 %4, 0, 0;"
        : "=l"(t0), "=l"(t1), "=l"(t2), "=l"(t3), "=l"(borrow)
        : "l"(a.l[0]), "l"(a.l[1]), "l"(a.l[2]), "l"(a.l[3]),
          "l"(R0), "l"(R1), "l"(R2), "l"(R3));
    if (borrow) return a;
    d.l[0] = t0; d.l[1] = t1; d.l[2] = t2; d.l[3] = t3;
    return d;
}

__device__ __forceinline__ U256 fr_add(U256 a, U256 b) {
    U256 s;
    asm("add.cc.u64 %0, %4, %8;\n\t"
        "addc.cc.u64 %1, %5, %9;\n\t"
        "addc.cc.u64 %2, %6, %10;\n\t"
        "addc.u64 %3, %7, %11;"
        : "=l"(s.l[0]), "=l"(s.l[1]), "=l"(s.l[2]), "=l"(s.l[3])
        : "l"(a.l[0]), "l"(a.l[1]), "l"(a.l[2]), "l"(a.l[3]),
          "l"(b.l[0]), "l"(b.l[1]), "l"(b.l[2]), "l"(b.l[3]));
    // r < 2^254 so a + b never overflows 256 bits.
    return fr_reduce_once(s);
}

__device__ __forceinline__ U256 fr_sub(U256 a, U256 b) {
    U256 d;
    u64 borrow;
    asm("sub.cc.u64 %0, %5, %9;\n\t"
        "subc.cc.u64 %1, %6, %10;\n\t"
        "subc.cc.u64 %2, %7, %11;\n\t"
        "subc.cc.u64 %3, %8, %12;\n\t"
        "subc.u64 %4, 0, 0;"
        : "=l"(d.l[0]), "=l"(d.l[1]), "=l"(d.l[2]), "=l"(d.l[3]), "=l"(borrow)
        : "l"(a.l[0]), "l"(a.l[1]), "l"(a.l[2]), "l"(a.l[3]),
          "l"(b.l[0]), "l"(b.l[1]), "l"(b.l[2]), "l"(b.l[3]));
    if (borrow) {
        asm("add.cc.u64 %0, %0, %4;\n\t"
            "addc.cc.u64 %1, %1, %5;\n\t"
            "addc.cc.u64 %2, %2, %6;\n\t"
            "addc.u64 %3, %3, %7;"
            : "+l"(d.l[0]), "+l"(d.l[1]), "+l"(d.l[2]), "+l"(d.l[3])
            : "l"(R0), "l"(R1), "l"(R2), "l"(R3));
    }
    return d;
}
#endif

// Same 8 x 32-bit CIOS as `fq_mul`, over the scalar-field modulus.
__device__ __forceinline__ U256 fr_mul(U256 a, U256 b) {
    const u32 P[8] = {
        (u32)R0, (u32)(R0 >> 32), (u32)R1, (u32)(R1 >> 32),
        (u32)R2, (u32)(R2 >> 32), (u32)R3, (u32)(R3 >> 32)};
    u32 x[8], y[8], t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = (u32)a.l[i]; x[2 * i + 1] = (u32)(a.l[i] >> 32);
        y[2 * i] = (u32)b.l[i]; y[2 * i + 1] = (u32)(b.l[i] >> 32);
    }
    u32 t8 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u64 bi = y[i];
        u64 acc = (u64)t[0] + (u64)x[0] * bi;
        u32 m = (u32)acc * FR_INV32;
        u64 red = (u64)(u32)acc + (u64)m * P[0];
        u64 c1 = acc >> 32, c2 = red >> 32;
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            acc = (u64)t[j] + (u64)x[j] * bi + c1;
            c1 = acc >> 32;
            red = (u64)(u32)acc + (u64)m * P[j] + c2;
            c2 = red >> 32;
            t[j - 1] = (u32)red;
        }
        u64 top = (u64)t8 + c1 + c2;
        t[7] = (u32)top;
        t8 = (u32)(top >> 32);
    }
    U256 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) out.l[i] = (u64)t[2 * i] | ((u64)t[2 * i + 1] << 32);
    return fr_reduce_once(out);
}

// One output per (point, residue). With stride 1 this is ordinary Horner
// evaluation. Otherwise each row gives f(X) mod (X^stride - xs[row]).
extern "C" __global__ void fr_eval_strided(const U256 *coeffs, const U256 *xs, U256 *out,
                                           u32 len, u32 stride, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 r = i % stride;
    U256 x = xs[i / stride];
    // The last block may be short. Start at the last coefficient in this lane.
    u32 k = r + ((len - 1 - r) / stride) * stride;
    U256 v = coeffs[k];
    while (k >= stride) {
        k -= stride;
        v = fr_add(fr_mul(v, x), coeffs[k]);
    }
    out[i] = v;
}

// One Gentleman-Sande stage over `n` elements: `half` is the butterfly span and
// `tw[k] = omega^k` for `k < n/2`. Natural-order input yields bit-reversed output
// after the stages `half = n/2, n/4, .., 1`.
extern "C" __global__ void fr_ntt_stage(U256 *a, const U256 *tw, u32 n, u32 half) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n / 2) return;
    u32 j = t & (half - 1);
    u32 i = ((t - j) << 1) | j;
    U256 u = a[i], v = a[i + half];
    a[i] = fr_add(u, v);
    a[i + half] = fr_mul(fr_sub(u, v), tw[j * (n / 2 / half)]);
}

extern "C" __global__ void fr_bitrev(const U256 *in, U256 *out, u32 n, u32 log_n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 br = (log_n == 0u) ? 0u : (__brev(i) >> (32u - log_n));
    out[br] = in[i];
}

// ---- Pointwise helpers for device-resident polynomial arithmetic ----

// out[i] = in[i] * hi[i >> 11] * lo[i & 2047]: scaling by `c * g^i` from two power tables.
extern "C" __global__ void fr_scale(const U256 *in, U256 *out, const U256 *hi, const U256 *lo, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = fr_mul(in[i], fr_mul(hi[i >> 11], lo[i & 2047]));
}

// out[i] = hi[i >> 11] * lo[i & 2047]: materialize `c * g^i` twiddle table on the device.
extern "C" __global__ void fr_fill_powers(U256 *out, const U256 *hi, const U256 *lo, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = fr_mul(hi[i >> 11], lo[i & 2047]);
}

// out[i] = i < in_len ? in[i] : 0
extern "C" __global__ void fr_pad_copy(const U256 *in, U256 *out, u32 in_len, u32 out_len) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_len) return;
    if (i < in_len) {
        out[i] = in[i];
    } else {
        U256 z = {};
        out[i] = z;
    }
}

// Bit-reverse each size-`u` row in-place and scale element `j` of row `t` by
// `lo[t * (1 << lo_shift) + (j & lo_mask)] * hi[t * hi_len + (j >> lo_shift)]`.
extern "C" __global__ void coset_bitrev_scale(U256 *vals, const U256 *lo, const U256 *hi,
                                              u32 total, u32 u, u32 log_u, u32 lo_shift,
                                              u32 lo_mask, u32 hi_len) {
    u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    u32 row = idx >> log_u;
    u32 j = idx & (u - 1);
    u32 br = (log_u == 0u) ? 0u : (__brev(j) >> (32u - log_u));
    if (j > br) return;
    u32 base = row << log_u;
    U256 a = vals[base + j];
    U256 b = vals[base + br];
    U256 sb = fr_mul(lo[(row << lo_shift) + (br & lo_mask)], hi[row * hi_len + (br >> lo_shift)]);
    if (j == br) {
        vals[base + j] = fr_mul(a, sb);
        return;
    }
    U256 sj = fr_mul(lo[(row << lo_shift) + (j & lo_mask)], hi[row * hi_len + (j >> lo_shift)]);
    vals[base + j] = fr_mul(b, sj);
    vals[base + br] = fr_mul(a, sb);
}

// out[i] = a[i] * b[i] - c[i] * d[i]
extern "C" __global__ void fr_mul_sub(const U256 *a, const U256 *b, const U256 *c, const U256 *d,
                                      U256 *out, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = fr_sub(fr_mul(a[i], b[i]), fr_mul(c[i], d[i]));
}

// acc[i] -= b[i] * c[i]
extern "C" __global__ void fr_sub_mul(U256 *acc, const U256 *b, const U256 *c, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = fr_sub(acc[i], fr_mul(b[i], c[i]));
}

// a[i] = a[i] * b[i] + c[i] * pd[i & mask]
extern "C" __global__ void fr_mul_add_per(U256 *a, const U256 *b, const U256 *c, const U256 *pd,
                                          u32 n, u32 mask) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = fr_add(fr_mul(a[i], b[i]), fr_mul(c[i], pd[i & mask]));
}

#define FR_DIV_CHUNK 32
// a[i] /= z[i], one batched inversion per FR_DIV_CHUNK elements (`n` a multiple of it).
// `*flag` is set when some z[i] is zero (the chunk's outputs are then meaningless).
extern "C" __global__ void fr_div(U256 *a, const U256 *z, const U256 *one, u32 *flag, u32 n) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    u32 lo = t * FR_DIV_CHUNK;
    if (lo >= n) return;
    U256 pre[FR_DIV_CHUNK];
    U256 acc = *one;
    for (int k = 0; k < FR_DIV_CHUNK; ++k) {
        pre[k] = acc;
        acc = fr_mul(acc, z[lo + k]);
    }
    if ((acc.l[0] | acc.l[1] | acc.l[2] | acc.l[3]) == 0) {
        *flag = 1;
        return;
    }
    // acc^(r - 2)
    const u64 e[4] = {R0 - 2, R1, R2, R3};
    U256 inv = *one;
    for (int bit = 253; bit >= 0; --bit) {
        inv = fr_mul(inv, inv);
        if ((e[bit >> 6] >> (bit & 63)) & 1) inv = fr_mul(inv, acc);
    }
    for (int k = FR_DIV_CHUNK - 1; k >= 0; --k) {
        U256 zi = z[lo + k];
        a[lo + k] = fr_mul(a[lo + k], fr_mul(inv, pre[k]));
        inv = fr_mul(inv, zi);
    }
}

// `*flag` is set when some a[i] is non-zero.
extern "C" __global__ void fr_any(const U256 *a, u32 *flag, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (a[i].l[0] | a[i].l[1] | a[i].l[2] | a[i].l[3]) *flag = 1;
}

// ---- Batched interpolation on a fixed point set (see `InterpDev` in cuda_backend.rs) ----
// Each of the `u` slices owns `K` slots (`K` a power of two): 16-slot leaves, merged pairwise
// by size-`n` NTTs for `n = 32, 64, .., K`. `tw[j] = w_K^j`, `twi[j] = w_K^-j` for `j < K/2`.

// b[s*K + l*16 + k] = sum_i vals[(lstart[l] + i)*u + s] * mat[(l*16 + i)*16 + k].
extern "C" __global__ void interp_leaf(const U256 *vals, const U256 *mat, const u32 *lstart,
                                       U256 *b, u32 total, u32 u, u32 K) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    u32 s = t / K, e = t & (K - 1), l = e >> 4, k = e & 15;
    u32 st = lstart[l], cnt = lstart[l + 1] - st;
    U256 acc;
    acc.l[0] = acc.l[1] = acc.l[2] = acc.l[3] = 0;
    for (u32 i = 0; i < cnt; i++)
        acc = fr_add(acc, fr_mul(vals[(st + i) * u + s], mat[((l * 16 + i) << 4) + k]));
    b[t] = acc;
}

// Zero-extends every `h`-slot child of `b` to `2h` slots of `a` and applies the first
// Gentleman-Sande stage of the size-`2h` NTT.
extern "C" __global__ void interp_expand(const U256 *b, U256 *a, const U256 *tw, u32 total,
                                         u32 h, u32 stride) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    u32 j = g & (h - 1), base = (g - j) << 1;
    U256 x = b[g];
    a[base + j] = x;
    a[base + j + h] = fr_mul(x, tw[j * stride]);
}

// One Gentleman-Sande stage of span `half` over every block; `stride = K / (2*half)`.
extern "C" __global__ void interp_fwd(U256 *a, const U256 *tw, u32 pairs, u32 half, u32 stride) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= pairs) return;
    u32 j = t & (half - 1);
    u32 i = ((t - j) << 1) | j;
    U256 x = a[i], y = a[i + half];
    a[i] = fr_add(x, y);
    a[i + half] = fr_mul(fr_sub(x, y), tw[j * stride]);
}

// One Cooley-Tukey stage (the inverse of `interp_fwd` up to a factor 2).
extern "C" __global__ void interp_inv(U256 *a, const U256 *twi, u32 pairs, u32 half, u32 stride) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= pairs) return;
    u32 j = t & (half - 1);
    u32 i = ((t - j) << 1) | j;
    U256 x = a[i], y = fr_mul(a[i + half], twi[j * stride]);
    a[i] = fr_add(x, y);
    a[i + half] = fr_sub(x, y);
}

// b[node] = NTT(left) * hr + NTT(right) * hl, pointwise over size-`n` blocks.
extern "C" __global__ void interp_merge(const U256 *a, const U256 *hl, const U256 *hr, U256 *b,
                                        u32 total, u32 n, u32 K) {
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    u32 i = g & (n - 1), base = (g - i) << 1, e = g & (K - 1);
    b[g] = fr_add(fr_mul(a[base + i], hr[e]), fr_mul(a[base + n + i], hl[e]));
}

// vals[q*u + s] = b[s*K + q].
extern "C" __global__ void interp_out(const U256 *b, U256 *vals, u32 total, u32 u, u32 K) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    vals[t] = b[(t % u) * K + t / u];
}

// ---- Batched two-interpolant subproduct-tree pass (`cuda_interp_pair`) ----
// `b` holds three `K`-slot slices: slice 0 is the vanishing polynomial T, slices 1 and 2 are
// the interpolants A and B. Every leaf covers at most 15 points in its 16 slots, so at every
// merge level `n = 32..K` every polynomial has degree < n with no cyclic wrap-around.

extern "C" __global__ void s0_leaf(
    const U256 *xs, const U256 *wa, const U256 *wb, U256 *b,
    const U256 *consts, u32 n_pts, u32 leaves, u32 log_leaves, u32 K)
{
    u32 l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= leaves) return;
    u32 st = (u32)(((u64)l * n_pts) >> log_leaves);
    u32 ed = (u32)(((u64)(l + 1) * n_pts) >> log_leaves);
    u32 cnt = ed - st;
    if (cnt > 15u) return;

    U256 zero;
    zero.l[0] = zero.l[1] = zero.l[2] = zero.l[3] = 0;
    U256 T[16], A[16], B[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        T[d] = zero;
        A[d] = zero;
        B[d] = zero;
    }
    T[0] = consts[0];
    for (u32 i = 0; i < cnt; ++i) {
        U256 xi = xs[st + i];
        T[i + 1] = T[i];
        for (int d = (int)i; d >= 1; --d) {
            T[d] = fr_sub(T[d - 1], fr_mul(T[d], xi));
        }
        T[0] = fr_sub(zero, fr_mul(T[0], xi));
    }
    for (u32 i = 0; i < cnt; ++i) {
        U256 wai = wa[st + i];
        U256 wbi = wb[st + i];
        if ((wai.l[0] | wai.l[1] | wai.l[2] | wai.l[3] |
             wbi.l[0] | wbi.l[1] | wbi.l[2] | wbi.l[3]) == 0) continue;
        U256 xi = xs[st + i];
        U256 q = T[cnt];
        for (int d = (int)cnt - 1; d >= 0; --d) {
            A[d] = fr_add(A[d], fr_mul(wai, q));
            B[d] = fr_add(B[d], fr_mul(wbi, q));
            if (d > 0) q = fr_add(T[d], fr_mul(xi, q));
        }
    }
    u64 K64 = (u64)K;
    u64 off = (u64)l << 4;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
        b[off + d] = T[d];
        b[K64 + off + d] = A[d];
        b[2 * K64 + off + d] = B[d];
    }
}

extern "C" __global__ void s0_merge(
    const U256 *a, U256 *b, const U256 *consts, u32 inv_idx, u32 K, u32 n, u32 with_t)
{
    u32 g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= K) return;
    u32 i = g & (n - 1);
    u64 base = (u64)(g - i) << 1;
    u64 K64 = (u64)K;
    u64 s2 = 2 * K64;
    U256 inv_n = consts[inv_idx];
    U256 tl = a[base + i];
    U256 tr = a[base + n + i];
    U256 tl_s = fr_mul(tl, inv_n);
    U256 tr_s = fr_mul(tr, inv_n);
    if (with_t) {
        b[g] = fr_mul(tl_s, tr);
    }
    U256 al = a[s2 + base + i];
    U256 ar = a[s2 + base + n + i];
    b[K64 + g] = fr_add(fr_mul(al, tr_s), fr_mul(ar, tl_s));
    U256 bl = a[2 * s2 + base + i];
    U256 br = a[2 * s2 + base + n + i];
    b[2 * K64 + g] = fr_add(fr_mul(bl, tr_s), fr_mul(br, tl_s));
}
