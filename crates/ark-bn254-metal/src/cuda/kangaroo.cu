// BN254 Fq12 Pollard's Kangaroo walker kernel (CUDA port of shaders/bn254.metal).
typedef unsigned long long u64;
typedef unsigned int u32;

struct U256 { u64 l[4]; };
struct Fq2 { U256 c0, c1; };
struct Fq6 { Fq2 c0, c1, c2; };
struct Fq12 { Fq6 c0, c1; };

struct Walker { Fq12 pt; u64 dist_lo, dist_hi; u32 is_tame, walker_id; };
struct Jump { Fq12 pt; u64 dist_lo, dist_hi; };
struct Dp { Fq12 pt; u64 tag, dist_lo, dist_hi; u32 is_tame, walker_id; };

#define P0 0x3c208c16d87cfd47ull
#define P1 0x97816a916871ca8dull
#define P2 0xb85045b68181585dull
#define P3 0x30644e72e131a029ull
#define FQ_INV 0x87d20782e4866389ull

#if defined(__HIP__)
// HIP (AMD): clang's add/subtract-with-carry builtins instead of PTX carry chains.
__device__ __forceinline__ U256 fq_reduce_once(U256 a) {
    U256 d;
    u64 borrow = 0;
    d.l[0] = __builtin_subcll(a.l[0], P0, borrow, &borrow);
    d.l[1] = __builtin_subcll(a.l[1], P1, borrow, &borrow);
    d.l[2] = __builtin_subcll(a.l[2], P2, borrow, &borrow);
    d.l[3] = __builtin_subcll(a.l[3], P3, borrow, &borrow);
    return borrow ? a : d;
}

__device__ __forceinline__ U256 fq_add(U256 a, U256 b) {
    U256 s;
    u64 carry = 0;
    s.l[0] = __builtin_addcll(a.l[0], b.l[0], carry, &carry);
    s.l[1] = __builtin_addcll(a.l[1], b.l[1], carry, &carry);
    s.l[2] = __builtin_addcll(a.l[2], b.l[2], carry, &carry);
    s.l[3] = __builtin_addcll(a.l[3], b.l[3], carry, &carry);
    // p < 2^254 so a + b < 2^255 never overflows 256 bits.
    return fq_reduce_once(s);
}

__device__ __forceinline__ U256 fq_sub(U256 a, U256 b) {
    U256 d;
    u64 borrow = 0;
    d.l[0] = __builtin_subcll(a.l[0], b.l[0], borrow, &borrow);
    d.l[1] = __builtin_subcll(a.l[1], b.l[1], borrow, &borrow);
    d.l[2] = __builtin_subcll(a.l[2], b.l[2], borrow, &borrow);
    d.l[3] = __builtin_subcll(a.l[3], b.l[3], borrow, &borrow);
    if (borrow) {
        u64 carry = 0;
        d.l[0] = __builtin_addcll(d.l[0], P0, carry, &carry);
        d.l[1] = __builtin_addcll(d.l[1], P1, carry, &carry);
        d.l[2] = __builtin_addcll(d.l[2], P2, carry, &carry);
        d.l[3] = __builtin_addcll(d.l[3], P3, carry, &carry);
    }
    return d;
}
#else
__device__ __forceinline__ U256 fq_reduce_once(U256 a) {
    U256 d;
    u64 t0, t1, t2, t3, borrow;
    asm("sub.cc.u64 %0, %5, %9;\n\t"
        "subc.cc.u64 %1, %6, %10;\n\t"
        "subc.cc.u64 %2, %7, %11;\n\t"
        "subc.cc.u64 %3, %8, %12;\n\t"
        "subc.u64 %4, 0, 0;"
        : "=l"(t0), "=l"(t1), "=l"(t2), "=l"(t3), "=l"(borrow)
        : "l"(a.l[0]), "l"(a.l[1]), "l"(a.l[2]), "l"(a.l[3]),
          "l"(P0), "l"(P1), "l"(P2), "l"(P3));
    if (borrow) return a;
    d.l[0] = t0; d.l[1] = t1; d.l[2] = t2; d.l[3] = t3;
    return d;
}

__device__ __forceinline__ U256 fq_add(U256 a, U256 b) {
    U256 s;
    asm("add.cc.u64 %0, %4, %8;\n\t"
        "addc.cc.u64 %1, %5, %9;\n\t"
        "addc.cc.u64 %2, %6, %10;\n\t"
        "addc.u64 %3, %7, %11;"
        : "=l"(s.l[0]), "=l"(s.l[1]), "=l"(s.l[2]), "=l"(s.l[3])
        : "l"(a.l[0]), "l"(a.l[1]), "l"(a.l[2]), "l"(a.l[3]),
          "l"(b.l[0]), "l"(b.l[1]), "l"(b.l[2]), "l"(b.l[3]));
    // p < 2^254 so a + b < 2^255 never overflows 256 bits.
    return fq_reduce_once(s);
}

__device__ __forceinline__ U256 fq_sub(U256 a, U256 b) {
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
            : "l"(P0), "l"(P1), "l"(P2), "l"(P3));
    }
    return d;
}

#endif

__device__ __forceinline__ U256 fq_dbl(U256 a) { return fq_add(a, a); }

#if defined(__HIP__)
// HIP (AMD): Montgomery multiplication over 9 x 29-bit limbs with lazy carries. A product of
// two limbs is below 2^58, so a 64-bit column takes every product that lands in it (at most
// 18) with one multiply-add each and no carry flag: on this ISA a carry goes through a mask
// register and stalls the pipeline. The limbs make the Montgomery radix 2^261, so `a` is
// taken shifted left by 5 bits and the result is `a * b / 2^256` as with 64-bit limbs.
__device__ __noinline__ U256 fq_mul(U256 a, U256 b) {
    const u32 M = 0x1fffffffu;
    const u32 P[9] = {0x187cfd47u, 0x10460b6u, 0x1c72a34fu, 0x2d522d0u, 0x1585d978u,
                      0x2db40c0u, 0xa6e141u, 0xe5c2634u, 0x30644eu};
    const u32 N0 = 0x4866389u; // -p^-1 mod 2^29
    u32 x[9], y[9];
    x[0] = (u32)(a.l[0] << 5) & M;
    x[1] = (u32)(a.l[0] >> 24) & M;
    x[2] = (u32)((a.l[0] >> 53) | (a.l[1] << 11)) & M;
    x[3] = (u32)(a.l[1] >> 18) & M;
    x[4] = (u32)((a.l[1] >> 47) | (a.l[2] << 17)) & M;
    x[5] = (u32)(a.l[2] >> 12) & M;
    x[6] = (u32)((a.l[2] >> 41) | (a.l[3] << 23)) & M;
    x[7] = (u32)(a.l[3] >> 6) & M;
    x[8] = (u32)(a.l[3] >> 35);
    y[0] = (u32)b.l[0] & M;
    y[1] = (u32)(b.l[0] >> 29) & M;
    y[2] = (u32)((b.l[0] >> 58) | (b.l[1] << 6)) & M;
    y[3] = (u32)(b.l[1] >> 23) & M;
    y[4] = (u32)((b.l[1] >> 52) | (b.l[2] << 12)) & M;
    y[5] = (u32)(b.l[2] >> 17) & M;
    y[6] = (u32)((b.l[2] >> 46) | (b.l[3] << 18)) & M;
    y[7] = (u32)(b.l[3] >> 11) & M;
    y[8] = (u32)(b.l[3] >> 40);
    u64 t[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        u64 xi = x[i];
#pragma unroll
        for (int j = 0; j < 9; ++j) t[j] += xi * y[j];
        u64 m = ((u32)t[0] * N0) & M;
#pragma unroll
        for (int j = 0; j < 9; ++j) t[j] += m * P[j];
        // The low limb is now zero: drop it and carry its upper bits into the next column.
        u64 carry = t[0] >> 29;
#pragma unroll
        for (int j = 0; j < 8; ++j) t[j] = t[j + 1];
        t[8] = 0;
        t[0] += carry;
    }
    u64 r[9], carry = 0;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        u64 v = t[j] + carry;
        r[j] = v & M;
        carry = v >> 29;
    }
    U256 out;
    out.l[0] = r[0] | (r[1] << 29) | (r[2] << 58);
    out.l[1] = (r[2] >> 6) | (r[3] << 23) | (r[4] << 52);
    out.l[2] = (r[4] >> 12) | (r[5] << 17) | (r[6] << 46);
    out.l[3] = (r[6] >> 18) | (r[7] << 11) | (r[8] << 40);
    return fq_reduce_once(out);
}
#else
// Montgomery CIOS over 8 x 32-bit limbs: every product is one native 32x32->64
// multiply. 64-bit limbs cost ~7 such multiplies per product on GPUs without a
// 64-bit integer multiplier (e.g. T4).
__device__ __noinline__ U256 fq_mul(U256 a, U256 b) {
    const u32 P[8] = {
        (u32)P0, (u32)(P0 >> 32), (u32)P1, (u32)(P1 >> 32),
        (u32)P2, (u32)(P2 >> 32), (u32)P3, (u32)(P3 >> 32)};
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
        u32 m = (u32)acc * (u32)FQ_INV;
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
    return fq_reduce_once(out);
}
#endif

#if defined(__HIP__)
// HIP (AMD): Montgomery squaring over the same limbs as `fq_mul`. The square is summed first,
// each of the 36 cross products once and then doubled, plus the 9 squares; the reduction
// follows. A column stays below 2^63. `a` is taken shifted left by 2 bits, which makes the
// result `a^2 / 2^257`, doubled at the end.
__device__ __noinline__ U256 fq_sqr(U256 a) {
    const u32 M = 0x1fffffffu;
    const u32 P[9] = {0x187cfd47u, 0x10460b6u, 0x1c72a34fu, 0x2d522d0u, 0x1585d978u,
                      0x2db40c0u, 0xa6e141u, 0xe5c2634u, 0x30644eu};
    const u32 N0 = 0x4866389u; // -p^-1 mod 2^29
    u32 x[9];
    x[0] = (u32)(a.l[0] << 2) & M;
    x[1] = (u32)(a.l[0] >> 27) & M;
    x[2] = (u32)((a.l[0] >> 56) | (a.l[1] << 8)) & M;
    x[3] = (u32)(a.l[1] >> 21) & M;
    x[4] = (u32)((a.l[1] >> 50) | (a.l[2] << 14)) & M;
    x[5] = (u32)(a.l[2] >> 15) & M;
    x[6] = (u32)((a.l[2] >> 44) | (a.l[3] << 20)) & M;
    x[7] = (u32)(a.l[3] >> 9) & M;
    x[8] = (u32)(a.l[3] >> 38);
    u64 w[18] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u64 xi = x[i];
#pragma unroll
        for (int j = i + 1; j < 9; ++j) w[i + j] += xi * x[j];
    }
#pragma unroll
    for (int k = 1; k < 16; ++k) w[k] <<= 1;
#pragma unroll
    for (int i = 0; i < 9; ++i) w[2 * i] += (u64)x[i] * x[i];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        u64 m = ((u32)w[i] * N0) & M;
#pragma unroll
        for (int j = 0; j < 9; ++j) w[i + j] += m * P[j];
        // The low limb is now zero: carry its upper bits into the next column.
        w[i + 1] += w[i] >> 29;
    }
    u64 r[9], carry = 0;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        u64 v = w[9 + j] + carry;
        r[j] = v & M;
        carry = v >> 29;
    }
    U256 out;
    out.l[0] = r[0] | (r[1] << 29) | (r[2] << 58);
    out.l[1] = (r[2] >> 6) | (r[3] << 23) | (r[4] << 52);
    out.l[2] = (r[4] >> 12) | (r[5] << 17) | (r[6] << 46);
    out.l[3] = (r[6] >> 18) | (r[7] << 11) | (r[8] << 40);
    out = fq_reduce_once(out);
    return fq_add(out, out);
}
#else
// Montgomery squaring: 36 limb products for the square instead of 64, then a separate reduction.
__device__ __noinline__ U256 fq_sqr(U256 a) {
    const u32 P[8] = {
        (u32)P0, (u32)(P0 >> 32), (u32)P1, (u32)(P1 >> 32),
        (u32)P2, (u32)(P2 >> 32), (u32)P3, (u32)(P3 >> 32)};
    u32 x[8], w[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[2 * i] = (u32)a.l[i]; x[2 * i + 1] = (u32)(a.l[i] >> 32);
    }
    u64 acc, c = 0;
    w[0] = 0;
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        acc = (u64)x[0] * x[j] + c;
        w[j] = (u32)acc; c = acc >> 32;
    }
    w[8] = (u32)c;
#pragma unroll
    for (int i = 1; i < 7; ++i) {
        c = 0;
#pragma unroll
        for (int j = i + 1; j < 8; ++j) {
            acc = (u64)w[i + j] + (u64)x[i] * x[j] + c;
            w[i + j] = (u32)acc; c = acc >> 32;
        }
        w[i + 8] = (u32)c;
    }
    w[15] = 0;
#pragma unroll
    for (int k = 15; k >= 1; --k) w[k] = (w[k] << 1) | (w[k - 1] >> 31);
    c = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u64 sq = (u64)x[i] * x[i];
        acc = (u64)w[2 * i] + (u32)sq + c;
        w[2 * i] = (u32)acc; c = acc >> 32;
        acc = (u64)w[2 * i + 1] + (sq >> 32) + c;
        w[2 * i + 1] = (u32)acc; c = acc >> 32;
    }
    u64 c2 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 m = w[i] * (u32)FQ_INV;
        c = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = (u64)w[i + j] + (u64)m * P[j] + c;
            w[i + j] = (u32)acc; c = acc >> 32;
        }
        acc = (u64)w[i + 8] + c + c2;
        w[i + 8] = (u32)acc; c2 = acc >> 32;
    }
    U256 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) out.l[i] = (u64)w[8 + 2 * i] | ((u64)w[9 + 2 * i] << 32);
    return fq_reduce_once(out);
}
#endif

__device__ __forceinline__ Fq2 fq2_add(Fq2 a, Fq2 b) { Fq2 r; r.c0 = fq_add(a.c0, b.c0); r.c1 = fq_add(a.c1, b.c1); return r; }
__device__ __forceinline__ Fq2 fq2_sub(Fq2 a, Fq2 b) { Fq2 r; r.c0 = fq_sub(a.c0, b.c0); r.c1 = fq_sub(a.c1, b.c1); return r; }
__device__ __forceinline__ Fq2 fq2_dbl(Fq2 a) { Fq2 r; r.c0 = fq_dbl(a.c0); r.c1 = fq_dbl(a.c1); return r; }

#if defined(__HIP__)
// HIP (AMD): leaf Fq2 multiply using unsigned 9 x 29-bit CIOS with lazy reduction.
// Computes c0 = a0*b0 + (-a1)*b1 and c1 = a0*b1 + a1*b0 with one 9-limb accumulator at a
// time: two Montgomery reductions instead of three, zero nested calls, and all products
// compile to native unsigned v_mad_co_u64_u32 with low register pressure (no spills in
// bucket_sum_g2 / strip_sum_g2).
__device__ __noinline__ Fq2 fq2_mul(Fq2 a, Fq2 b) {
    const u32 M = 0x1fffffffu;
    const u32 P[9] = {0x187cfd47u, 0x10460b6u, 0x1c72a34fu, 0x2d522d0u, 0x1585d978u,
                      0x2db40c0u, 0xa6e141u, 0xe5c2634u, 0x30644eu};
    const u32 N0 = 0x4866389u;
    auto unpack_sh5 = [](U256 v, u32 o[9]) {
        const u32 M = 0x1fffffffu;
        o[0] = (u32)(v.l[0] << 5) & M;
        o[1] = (u32)(v.l[0] >> 24) & M;
        o[2] = (u32)((v.l[0] >> 53) | (v.l[1] << 11)) & M;
        o[3] = (u32)(v.l[1] >> 18) & M;
        o[4] = (u32)((v.l[1] >> 47) | (v.l[2] << 17)) & M;
        o[5] = (u32)(v.l[2] >> 12) & M;
        o[6] = (u32)((v.l[2] >> 41) | (v.l[3] << 23)) & M;
        o[7] = (u32)(v.l[3] >> 6) & M;
        o[8] = (u32)(v.l[3] >> 35);
    };
    auto unpack = [](U256 v, u32 o[9]) {
        const u32 M = 0x1fffffffu;
        o[0] = (u32)v.l[0] & M;
        o[1] = (u32)(v.l[0] >> 29) & M;
        o[2] = (u32)((v.l[0] >> 58) | (v.l[1] << 6)) & M;
        o[3] = (u32)(v.l[1] >> 23) & M;
        o[4] = (u32)((v.l[1] >> 52) | (v.l[2] << 12)) & M;
        o[5] = (u32)(v.l[2] >> 17) & M;
        o[6] = (u32)((v.l[2] >> 46) | (v.l[3] << 18)) & M;
        o[7] = (u32)(v.l[3] >> 11) & M;
        o[8] = (u32)(v.l[3] >> 40);
    };
    auto cios2 = [&](const u32 x0[9], const u32 y0[9], const u32 x1[9], const u32 y1[9]) -> U256 {
        u64 t[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            u64 xi0 = x0[i], xi1 = x1[i];
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                t[j] += xi0 * y0[j];
                t[j] += xi1 * y1[j];
            }
            u64 m = ((u32)t[0] * N0) & M;
#pragma unroll
            for (int j = 0; j < 9; ++j) t[j] += m * P[j];
            u64 carry = t[0] >> 29;
#pragma unroll
            for (int j = 0; j < 8; ++j) t[j] = t[j + 1];
            t[8] = 0;
            t[0] += carry;
        }
        u64 r[9], carry = 0;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            u64 v = t[j] + carry;
            r[j] = v & M;
            carry = v >> 29;
        }
        U256 out;
        out.l[0] = r[0] | (r[1] << 29) | (r[2] << 58);
        out.l[1] = (r[2] >> 6) | (r[3] << 23) | (r[4] << 52);
        out.l[2] = (r[4] >> 12) | (r[5] << 17) | (r[6] << 46);
        out.l[3] = (r[6] >> 18) | (r[7] << 11) | (r[8] << 40);
        return fq_reduce_once(out);
    };
    U256 zero = {};
    U256 neg_a1 = fq_sub(zero, a.c1);
    u32 x0[9], y0[9], y1[9], xn1[9];
    unpack_sh5(a.c0, x0);
    unpack(b.c0, y0);
    unpack(b.c1, y1);
    unpack_sh5(neg_a1, xn1);
    Fq2 r;
    r.c0 = cios2(x0, y0, xn1, y1);
    u32 x1[9];
    unpack_sh5(a.c1, x1);
    r.c1 = cios2(x0, y1, x1, y0);
    return r;
}

// HIP (AMD): leaf Fq2 squaring (no nested fq_mul calls).
__device__ __noinline__ Fq2 fq2_sqr(Fq2 a) {
    const u32 M = 0x1fffffffu;
    const u32 P[9] = {0x187cfd47u, 0x10460b6u, 0x1c72a34fu, 0x2d522d0u, 0x1585d978u,
                      0x2db40c0u, 0xa6e141u, 0xe5c2634u, 0x30644eu};
    const u32 N0 = 0x4866389u;
    auto mul29 = [&](U256 u, U256 v) -> U256 {
        u32 x[9], y[9];
        x[0] = (u32)(u.l[0] << 5) & M;
        x[1] = (u32)(u.l[0] >> 24) & M;
        x[2] = (u32)((u.l[0] >> 53) | (u.l[1] << 11)) & M;
        x[3] = (u32)(u.l[1] >> 18) & M;
        x[4] = (u32)((u.l[1] >> 47) | (u.l[2] << 17)) & M;
        x[5] = (u32)(u.l[2] >> 12) & M;
        x[6] = (u32)((u.l[2] >> 41) | (u.l[3] << 23)) & M;
        x[7] = (u32)(u.l[3] >> 6) & M;
        x[8] = (u32)(u.l[3] >> 35);
        y[0] = (u32)v.l[0] & M;
        y[1] = (u32)(v.l[0] >> 29) & M;
        y[2] = (u32)((v.l[0] >> 58) | (v.l[1] << 6)) & M;
        y[3] = (u32)(v.l[1] >> 23) & M;
        y[4] = (u32)((v.l[1] >> 52) | (v.l[2] << 12)) & M;
        y[5] = (u32)(v.l[2] >> 17) & M;
        y[6] = (u32)((v.l[2] >> 46) | (v.l[3] << 18)) & M;
        y[7] = (u32)(v.l[3] >> 11) & M;
        y[8] = (u32)(v.l[3] >> 40);
        u64 t[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            u64 xi = x[i];
#pragma unroll
            for (int j = 0; j < 9; ++j) t[j] += xi * y[j];
            u64 m = ((u32)t[0] * N0) & M;
#pragma unroll
            for (int j = 0; j < 9; ++j) t[j] += m * P[j];
            u64 carry = t[0] >> 29;
#pragma unroll
            for (int j = 0; j < 8; ++j) t[j] = t[j + 1];
            t[8] = 0;
            t[0] += carry;
        }
        u64 r[9], carry = 0;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            u64 val = t[j] + carry;
            r[j] = val & M;
            carry = val >> 29;
        }
        U256 out;
        out.l[0] = r[0] | (r[1] << 29) | (r[2] << 58);
        out.l[1] = (r[2] >> 6) | (r[3] << 23) | (r[4] << 52);
        out.l[2] = (r[4] >> 12) | (r[5] << 17) | (r[6] << 46);
        out.l[3] = (r[6] >> 18) | (r[7] << 11) | (r[8] << 40);
        return fq_reduce_once(out);
    };
    U256 m = mul29(a.c0, a.c1);
    Fq2 r;
    r.c0 = mul29(fq_add(a.c0, a.c1), fq_sub(a.c0, a.c1));
    r.c1 = fq_add(m, m);
    return r;
}
#else
__device__ __noinline__ Fq2 fq2_mul(Fq2 a, Fq2 b) {
    U256 v0 = fq_mul(a.c0, b.c0);
    U256 v1 = fq_mul(a.c1, b.c1);
    U256 s = fq_mul(fq_add(a.c0, a.c1), fq_add(b.c0, b.c1));
    Fq2 r;
    r.c0 = fq_sub(v0, v1);
    r.c1 = fq_sub(fq_sub(s, v0), v1);
    return r;
}

__device__ __noinline__ Fq2 fq2_sqr(Fq2 a) {
    U256 m = fq_mul(a.c0, a.c1);
    Fq2 r;
    r.c0 = fq_mul(fq_add(a.c0, a.c1), fq_sub(a.c0, a.c1));
    r.c1 = fq_add(m, m);
    return r;
}
#endif

// (9 + u) * a
__device__ __forceinline__ Fq2 fq2_mul_by_nonresidue(Fq2 a) {
    Fq2 f = fq2_dbl(fq2_dbl(fq2_dbl(a)));
    Fq2 r;
    r.c0 = fq_sub(fq_add(f.c0, a.c0), a.c1);
    r.c1 = fq_add(fq_add(f.c1, a.c1), a.c0);
    return r;
}

__device__ __forceinline__ Fq6 fq6_add(Fq6 a, Fq6 b) { Fq6 r; r.c0 = fq2_add(a.c0, b.c0); r.c1 = fq2_add(a.c1, b.c1); r.c2 = fq2_add(a.c2, b.c2); return r; }
__device__ __forceinline__ Fq6 fq6_sub(Fq6 a, Fq6 b) { Fq6 r; r.c0 = fq2_sub(a.c0, b.c0); r.c1 = fq2_sub(a.c1, b.c1); r.c2 = fq2_sub(a.c2, b.c2); return r; }

__device__ __forceinline__ Fq6 fq6_mul(Fq6 x, Fq6 y) {
    Fq2 d = x.c0, e = x.c1, f = x.c2;
    Fq2 a = y.c0, b = y.c1, c = y.c2;
    Fq2 ad = fq2_mul(d, a);
    Fq2 be = fq2_mul(e, b);
    Fq2 cf = fq2_mul(f, c);
    Fq2 t0 = fq2_sub(fq2_sub(fq2_mul(fq2_add(e, f), fq2_add(b, c)), be), cf);
    Fq2 t1 = fq2_sub(fq2_sub(fq2_mul(fq2_add(d, e), fq2_add(a, b)), ad), be);
    Fq2 t2 = fq2_sub(fq2_add(fq2_sub(fq2_mul(fq2_add(d, f), fq2_add(a, c)), ad), be), cf);
    Fq6 r;
    r.c0 = fq2_add(ad, fq2_mul_by_nonresidue(t0));
    r.c1 = fq2_add(t1, fq2_mul_by_nonresidue(cf));
    r.c2 = t2;
    return r;
}

__device__ __forceinline__ Fq6 fq6_mul_by_nonresidue(Fq6 a) {
    Fq6 r; r.c0 = fq2_mul_by_nonresidue(a.c2); r.c1 = a.c0; r.c2 = a.c1; return r;
}

__device__ __forceinline__ Fq12 fq12_mul(Fq12 a, Fq12 b) {
    Fq6 v0 = fq6_mul(a.c0, b.c0);
    Fq6 v1 = fq6_mul(a.c1, b.c1);
    Fq12 r;
    r.c1 = fq6_sub(fq6_sub(fq6_mul(fq6_add(a.c0, a.c1), fq6_add(b.c0, b.c1)), v0), v1);
    r.c0 = fq6_add(v0, fq6_mul_by_nonresidue(v1));
    return r;
}

__device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

extern "C" __global__ void fq12_mul_batch(const Fq12 *a, const Fq12 *b, Fq12 *out, u32 n) {
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) out[gid] = fq12_mul(a[gid], b[gid]);
}

struct TraceHit { u64 at, index; };

// Slots of a table bucket: eight 8-byte slots are one 64-byte line.
#define TRACE_BUCKET 8
// Longest run of full buckets a table pass walks before it gives up and raises the status.
#define TRACE_PROBES 512u

// Chains of the Fq coordinate phi(x) = x.c0.c0.c0 along x_n = h * g^n. Conjugation is
// inversion on GT, so the characteristic polynomial of g over Fq is palindromic of degree 12
// and phi obeys its recurrence:
//   phi[n+12] = k0 (phi[n+11] + phi[n+1]) + k1 (phi[n+10] + phi[n+2]) + k2 (phi[n+9] + phi[n+3])
//             + k3 (phi[n+8] + phi[n+4]) + k4 (phi[n+7] + phi[n+5]) + k5 phi[n+6] - phi[n].
// A walker keeps its next twelve values in a window, oldest first. This step returns the
// 64-bit key of the value at place j, the oldest when the steps are taken with j = 0..11 in
// turn, and replaces it by the value twelve places on.
__device__ __forceinline__ u64 trace_step(U256 *w, const U256 *k, int j) {
    U256 old = w[j];
    U256 acc = fq_mul(k[5], w[(j + 6) % 12]);
#pragma unroll
    for (int i = 1; i < 6; i++)
        acc = fq_add(acc, fq_mul(k[i - 1], fq_add(w[(j + 12 - i) % 12], w[(j + i) % 12])));
    w[j] = fq_sub(acc, old);
    return old.l[0] ^ ((old.l[1] << 32) | (old.l[1] >> 32));
}

// Trace chains. Walker i advances its window state[12i..12i+12] by `steps` values, a multiple
// of 12, so the window is stored in order, and leaves the key of its value q in
// keys[q*n + i].
#if defined(__HIP__)
// HIP (AMD): keep the window in registers and pre-shifted recurrence coefficients in LDS,
// accumulating all six 9 x 29-bit products into one 17-limb sum before a single Montgomery
// reduction (567 multiply-adds per step instead of 6 * 162 = 972, with no call overhead).
// Worst-case column sum is ~0.797 * 2^64 (up to 7 products fit before u64 overflow); inputs
// must be reduced (< p).
extern "C" __global__ __launch_bounds__(128, 1) void trace_keys(
    U256 *state, const U256 *coeffs, u32 n, u32 steps, u64 *keys)
{
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 M = 0x1fffffffu;
    const u32 P[9] = {0x187cfd47u, 0x10460b6u, 0x1c72a34fu, 0x2d522d0u, 0x1585d978u,
                      0x2db40c0u, 0xa6e141u, 0xe5c2634u, 0x30644eu};
    const u32 N0 = 0x4866389u;
    auto unpack = [](U256 a, u32 out[9]) {
        const u32 M = 0x1fffffffu;
        out[0] = (u32)a.l[0] & M;
        out[1] = (u32)(a.l[0] >> 29) & M;
        out[2] = (u32)((a.l[0] >> 58) | (a.l[1] << 6)) & M;
        out[3] = (u32)(a.l[1] >> 23) & M;
        out[4] = (u32)((a.l[1] >> 52) | (a.l[2] << 12)) & M;
        out[5] = (u32)(a.l[2] >> 17) & M;
        out[6] = (u32)((a.l[2] >> 46) | (a.l[3] << 18)) & M;
        out[7] = (u32)(a.l[3] >> 11) & M;
        out[8] = (u32)(a.l[3] >> 40);
    };
    __shared__ u32 k29[6][9];
    if (threadIdx.x < 6) {
        U256 c = coeffs[threadIdx.x];
#pragma unroll
        for (int b = 0; b < 5; ++b) c = fq_dbl(c);
        unpack(c, k29[threadIdx.x]);
    }
    __syncthreads();
    if (gid >= n) return;
    U256 *mine = state + 12 * (u64)gid;
    U256 w[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) w[i] = mine[i];
    u64 *out = keys + gid;
    for (u32 s = 0; s < steps; ++s) {
        U256 old = w[0];
        out[(u64)s * n] = old.l[0] ^ ((old.l[1] << 32) | (old.l[1] >> 32));
        u64 acc[17] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        auto add_prod = [&](U256 val, int r) {
            u32 y[9];
            unpack(val, y);
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                u32 ki = k29[r][i];
#pragma unroll
                for (int j = 0; j < 9; ++j) acc[i + j] += (u64)ki * (u64)y[j];
            }
        };
        add_prod(w[6], 5);
        add_prod(fq_add(w[11], w[1]), 0);
        add_prod(fq_add(w[10], w[2]), 1);
        add_prod(fq_add(w[9],  w[3]), 2);
        add_prod(fq_add(w[8],  w[4]), 3);
        add_prod(fq_add(w[7],  w[5]), 4);
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            u32 m = ((u32)acc[i] * N0) & M;
#pragma unroll
            for (int j = 0; j < 9; ++j) acc[i + j] += (u64)m * (u64)P[j];
            acc[i + 1] += acc[i] >> 29;
        }
        u64 r[9], carry = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            u64 v = acc[9 + j] + carry;
            r[j] = v & M;
            carry = v >> 29;
        }
        r[8] = carry;
        U256 nxt;
        nxt.l[0] = r[0] | (r[1] << 29) | (r[2] << 58);
        nxt.l[1] = (r[2] >> 6) | (r[3] << 23) | (r[4] << 52);
        nxt.l[2] = (r[4] >> 12) | (r[5] << 17) | (r[6] << 46);
        nxt.l[3] = (r[6] >> 18) | (r[7] << 11) | (r[8] << 40);
        nxt = fq_sub(fq_reduce_once(nxt), old);
#pragma unroll
        for (int i = 0; i < 11; ++i) w[i] = w[i + 1];
        w[11] = nxt;
    }
#pragma unroll
    for (int i = 0; i < 12; ++i) mine[i] = w[i];
}
#else
extern "C" __global__ void trace_keys(
    U256 *state, const U256 *coeffs, u32 n, u32 steps, u64 *keys)
{
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    U256 *mine = state + 12 * (u64)gid;
    U256 w[12], k[6];
    for (int i = 0; i < 12; i++) w[i] = mine[i];
    for (int i = 0; i < 6; i++) k[i] = coeffs[i];
    u64 *out = keys + gid;
    for (u32 s = 0; s < steps; s += 12) {
#pragma unroll
        for (int j = 0; j < 12; j++) out[(u64)(s + j) * n] = trace_step(w, k, j);
    }
    for (int i = 0; i < 12; i++) mine[i] = w[i];
}
#endif

// One pass of the keys of `trace_keys` over a hash table on the device, a thread per key: the
// walk through the table depends on the data, and kept apart from the chains it holds up
// nothing but itself.
//
// The table has `mask + 1` buckets of TRACE_BUCKET slots. A slot is 0 when free and otherwise
// holds the upper half of a key over `index + 1`. A key belongs to the bucket of its low bits;
// a bucket fills from its first slot, and a value that finds its bucket full goes to the next
// one, so a pass reads a bucket in one piece and moves on only from a full one.
//
// With `lookup == 0`, value q of walker i is stored under index i*lane + done + q. With
// `lookup != 0`, every stored index whose slot carries the upper half of value q's key is
// reported as (i*steps + q, index); meta[0] counts the reports and the first `max_hits` are
// kept. meta[1] becomes nonzero when a run of TRACE_PROBES full buckets was met, after which
// the table cannot be relied on.
extern "C" __global__ void trace_table(
    const u64 *keys, u32 n, u32 steps,
    u64 *table, u64 mask, u32 lookup, u64 lane, u64 done,
    TraceHit *hits, u32 max_hits, u32 *meta)
{
    u64 id = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (u64)n * steps) return;
    u64 gid = id % n, q = id / n;
    u64 key = keys[id];
    const u64 upper = 0xffffffff00000000ull;
    u64 at = (lookup ? gid * steps : gid * lane + done) + q;
    u64 bucket = key & mask;
    u32 probes = 0;
    if (lookup) {
        for (;;) {
            const u64 *b = table + bucket * TRACE_BUCKET;
            u64 e[TRACE_BUCKET];
#pragma unroll
            for (int t = 0; t < TRACE_BUCKET; t++) e[t] = b[t];
#pragma unroll
            for (int t = 0; t < TRACE_BUCKET; t++) {
                if (e[t] != 0 && (e[t] & upper) == (key & upper)) {
                    u32 h = atomicAdd(&meta[0], 1u);
                    if (h < max_hits) {
                        hits[h].at = at;
                        hits[h].index = (e[t] & ~upper) - 1;
                    }
                }
            }
            // Buckets fill in slot order: a free last slot ends the run.
            if (e[TRACE_BUCKET - 1] == 0) break;
            bucket = (bucket + 1) & mask;
            if (++probes == TRACE_PROBES) { atomicOr(&meta[1], 1u); break; }
        }
    } else {
        if (((at + 1ull) >> 32) != 0ull) {
            atomicOr(&meta[1], 2u);
            return;
        }
        u64 entry = (key & upper) | (at + 1);
        for (;;) {
            u64 *b = table + bucket * TRACE_BUCKET;
            // A slot is tried only after the ones before it were seen taken, which keeps the
            // taken slots of a bucket a prefix of it.
            int t = 0;
            for (; t < TRACE_BUCKET; t++)
                if (b[t] == 0 && atomicCAS(&b[t], 0ull, entry) == 0) break;
            if (t < TRACE_BUCKET) break;
            bucket = (bucket + 1) & mask;
            if (++probes == TRACE_PROBES) { atomicOr(&meta[1], 1u); break; }
        }
    }
}

extern "C" __global__ void kangaroo_step(
    Walker *walkers, const Jump *jumps, Dp *dps, u32 *dp_count,
    u64 dp_mask, u32 n_walkers, u32 steps, u32 max_dps)
{
    __shared__ Fq12 s_jump_pt[32];
    __shared__ u64 s_jump_lo[32], s_jump_hi[32];
    for (u32 i = threadIdx.x; i < 32; i += blockDim.x) {
        s_jump_pt[i] = jumps[i].pt;
        s_jump_lo[i] = jumps[i].dist_lo;
        s_jump_hi[i] = jumps[i].dist_hi;
    }
    __syncthreads();

    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_walkers) return;
    Walker w = walkers[gid];
    for (u32 step = 0; step < steps; ++step) {
        u64 fp = splitmix64(w.pt.c0.c0.c0.l[0]);
        if ((fp & dp_mask) == 0) {
            u32 slot = atomicAdd(dp_count, 1u);
            if (slot < max_dps) {
                Dp rec;
                rec.pt = w.pt;
                rec.tag = fp;
                rec.dist_lo = w.dist_lo;
                rec.dist_hi = w.dist_hi;
                rec.is_tame = w.is_tame;
                rec.walker_id = w.walker_id;
                dps[slot] = rec;
            }
        }
        u32 j = (u32)((fp >> 32) & 31ull);
        w.pt = fq12_mul(w.pt, s_jump_pt[j]);
        u64 jl = s_jump_lo[j], jh = s_jump_hi[j];
        u64 new_lo = w.dist_lo + jl;
        u64 carry = new_lo < w.dist_lo ? 1ull : 0ull;
        u64 new_hi = w.dist_hi + jh + carry;
        if (new_hi < w.dist_hi || (carry != 0 && new_hi == w.dist_hi)) {
            w.dist_lo = ~0ull;
            w.dist_hi = ~0ull;
        } else {
            w.dist_lo = new_lo;
            w.dist_hi = new_hi;
        }
    }
    walkers[gid] = w;
}
