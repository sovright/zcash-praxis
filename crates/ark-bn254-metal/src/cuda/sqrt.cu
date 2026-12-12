
// ---- Square roots for point decompression ----
// consts: [0] = G1 b, [1..2] = G2 twist b (c0, c1), [3] = 1/2 (all Montgomery),
//         [4] = (p+1)/4, [5] = (p-3)/4 (plain integers).

#if defined(__HIP__)
// HIP (AMD): keep exponentiation in the 9 x 29-bit Montgomery domain (R = 2^261) with a
// fixed 3-bit sliding-window chain over (p - 3) / 4, keeping {a, a^3, a^5, a^7} in VGPRs
// (eliminating the 512-byte local tab[16] scratch spill and ~300 pack/unpack round-trips).
struct Fq29 { u32 l[9]; };

__device__ __forceinline__ Fq29 fq29_unpack(U256 a) {
    const u32 M = 0x1fffffffu;
    Fq29 x;
    x.l[0] = (u32)a.l[0] & M;
    x.l[1] = (u32)(a.l[0] >> 29) & M;
    x.l[2] = (u32)((a.l[0] >> 58) | (a.l[1] << 6)) & M;
    x.l[3] = (u32)(a.l[1] >> 23) & M;
    x.l[4] = (u32)((a.l[1] >> 52) | (a.l[2] << 12)) & M;
    x.l[5] = (u32)(a.l[2] >> 17) & M;
    x.l[6] = (u32)((a.l[2] >> 46) | (a.l[3] << 18)) & M;
    x.l[7] = (u32)(a.l[3] >> 11) & M;
    x.l[8] = (u32)(a.l[3] >> 40);
    return x;
}

__device__ __forceinline__ U256 fq29_pack(Fq29 r) {
    U256 out;
    out.l[0] = (u64)r.l[0] | ((u64)r.l[1] << 29) | ((u64)r.l[2] << 58);
    out.l[1] = ((u64)r.l[2] >> 6) | ((u64)r.l[3] << 23) | ((u64)r.l[4] << 52);
    out.l[2] = ((u64)r.l[4] >> 12) | ((u64)r.l[5] << 17) | ((u64)r.l[6] << 46);
    out.l[3] = ((u64)r.l[6] >> 18) | ((u64)r.l[7] << 11) | ((u64)r.l[8] << 40);
    return fq_reduce_once(out);
}

__device__ __forceinline__ Fq29 fq29_mul(Fq29 x, Fq29 y) {
    const u32 M = 0x1fffffffu;
    const u32 P[9] = {0x187cfd47u, 0x10460b6u, 0x1c72a34fu, 0x2d522d0u, 0x1585d978u,
                      0x2db40c0u, 0xa6e141u, 0xe5c2634u, 0x30644eu};
    const u32 N0 = 0x4866389u;
    u64 t[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        u64 xi = x.l[i];
#pragma unroll
        for (int j = 0; j < 9; ++j) t[j] += xi * y.l[j];
        u64 m = ((u32)t[0] * N0) & M;
#pragma unroll
        for (int j = 0; j < 9; ++j) t[j] += m * P[j];
        u64 carry = t[0] >> 29;
#pragma unroll
        for (int j = 0; j < 8; ++j) t[j] = t[j + 1];
        t[8] = 0;
        t[0] += carry;
    }
    Fq29 r;
    u64 carry = 0;
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        u64 v = t[j] + carry;
        r.l[j] = (u32)v & M;
        carry = v >> 29;
    }
    return r;
}

__device__ __forceinline__ Fq29 fq29_sqr(Fq29 x) {
    const u32 M = 0x1fffffffu;
    const u32 P[9] = {0x187cfd47u, 0x10460b6u, 0x1c72a34fu, 0x2d522d0u, 0x1585d978u,
                      0x2db40c0u, 0xa6e141u, 0xe5c2634u, 0x30644eu};
    const u32 N0 = 0x4866389u;
    u64 w[17] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u64 xi = x.l[i];
#pragma unroll
        for (int j = i + 1; j < 9; ++j) w[i + j] += xi * x.l[j];
    }
#pragma unroll
    for (int k = 1; k < 16; ++k) w[k] <<= 1;
#pragma unroll
    for (int i = 0; i < 9; ++i) w[2 * i] += (u64)x.l[i] * x.l[i];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        u64 m = ((u32)w[i] * N0) & M;
#pragma unroll
        for (int j = 0; j < 9; ++j) w[i + j] += m * P[j];
        w[i + 1] += w[i] >> 29;
    }
    Fq29 r;
    u64 carry = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        u64 v = w[9 + j] + carry;
        r.l[j] = (u32)v & M;
        carry = v >> 29;
    }
    r.l[8] = (u32)carry;
    return r;
}

__device__ __forceinline__ bool u256_eq4(U256 a, u64 l0, u64 l1, u64 l2, u64 l3) {
    return ((a.l[0] ^ l0) | (a.l[1] ^ l1) | (a.l[2] ^ l2) | (a.l[3] ^ l3)) == 0ull;
}

// Fast zero-spill addition-chain exponentiation for the four BN254 exponents used by the
// kernels (`a` must be reduced, a < p; falls back to zero-scratch binary square-and-multiply
// for any other exponent e >= 1):
//   (p - 3) / 4 -> mode 0, (p + 1) / 4 -> mode 1, p - 2 -> mode 2,
//   inverse sixth root exponent (p - 19) / 108 -> mode 3.
__device__ __noinline__ U256 fq_pow(U256 a, U256 e) {
    static const unsigned char STEPS[55] = {
        29, 12, 16, 23, 23, 22,  9, 20, 17, 21,  8, 42, 17, 19, 30, 24, 26, 14, 14,
        14, 33, 38, 13, 30,  9, 13, 22, 15, 38, 14, 18, 12, 26, 14, 31, 27, 22,  8,
        21,  8, 23,  4, 20, 24, 21, 34, 14, 14,  4, 31,  9, 23, 15, 18, 16
    };
    // Starting at 7, each byte updates e = (e << (step >> 2)) + 2*(step & 3) + 1.
    static const unsigned char STEPS6[64] = {
        22, 13,  8, 17, 19, 15,  9, 35, 17, 17, 26, 18, 13, 25, 13, 27, 19, 14,  9,
        22, 23, 15,  4, 27, 18, 18,  4, 16, 30,  4, 17, 13, 19, 14, 30,  4, 22, 27,
         9, 34, 15, 15, 19,  4, 22, 27,  4, 17, 23, 14,  9, 27,  9, 20, 23,  4, 23,
         4, 12, 20, 16, 22, 14,  9
    };
    int mode =
        u256_eq4(e, 0x4f082305b61f3f51ull, 0x65e05aa45a1c72a3ull,
                    0x6e14116da0605617ull, 0x0c19139cb84c680aull) ? 0 :
        u256_eq4(e, 0x4f082305b61f3f52ull, 0x65e05aa45a1c72a3ull,
                    0x6e14116da0605617ull, 0x0c19139cb84c680aull) ? 1 :
        u256_eq4(e, 0x3c208c16d87cfd45ull, 0x97816a916871ca8dull,
                    0xb85045b68181585dull, 0x30644e72e131a029ull) ? 2 :
        u256_eq4(e, 0xe67b8f84f3c844b7ull, 0x9b7a1651f05fde51ull,
                    0x0d8ef729fc755885ull, 0x0072b4dfe0e662abull) ? 3 : -1;
    Fq29 a256 = fq29_unpack(a);
    U256 a261 = a;
#pragma unroll
    for (int k = 0; k < 5; ++k) a261 = fq_dbl(a261);
    Fq29 a1 = fq29_unpack(a261);
    if (mode < 0) {
        Fq29 r = a1;
        bool started = false;
#pragma nounroll
        for (int i = 253; i >= 0; --i) {
            bool bit = ((e.l[i >> 6] >> (i & 63)) & 1ull) != 0ull;
            if (started) {
                r = fq29_sqr(r);
                if (bit) r = fq29_mul(r, a1);
            } else if (bit) {
                started = true;
            }
        }
        Fq29 one256;
        one256.l[0] = 0x58f0d9du;  one256.l[1] = 0x1aea1c6eu; one256.l[2] = 0x11c2cf74u;
        one256.l[3] = 0x11d651ebu; one256.l[4] = 0x1462c0a7u; one256.l[5] = 0x11b7bc3cu;
        one256.l[6] = 0x1cbd99bau; one256.l[7] = 0x183340fbu; one256.l[8] = 0xe0a77u;
        return fq29_pack(fq29_mul(r, one256));
    }
    Fq29 a2 = fq29_sqr(a1);
    Fq29 a3 = fq29_mul(a2, a1);
    Fq29 a5 = fq29_mul(a3, a2);
    Fq29 a7 = fq29_mul(a5, a2);
    Fq29 r = (mode == 3) ? a7 : a3;
    const unsigned char *chain = (mode == 3) ? STEPS6 : STEPS;
    int n_steps = (mode == 3) ? 64 : 55;
#pragma nounroll
    for (int i = 0; i < n_steps; ++i) {
        u32 step = chain[i];
        u32 sq = step >> 2;
        u32 idx = step & 3u;
#pragma nounroll
        for (u32 k = 0; k < sq; ++k) r = fq29_sqr(r);
        Fq29 m = (idx & 2u) ? ((idx & 1u) ? a7 : a5) : ((idx & 1u) ? a3 : a1);
        r = fq29_mul(r, m);
    }
    if (mode == 2) {
        r = fq29_sqr(r);
        r = fq29_sqr(r);
    }
    Fq29 tail = a256;
    if (mode == 0 || mode == 3) {
        tail.l[0] = 0x58f0d9du;  tail.l[1] = 0x1aea1c6eu; tail.l[2] = 0x11c2cf74u;
        tail.l[3] = 0x11d651ebu; tail.l[4] = 0x1462c0a7u; tail.l[5] = 0x11b7bc3cu;
        tail.l[6] = 0x1cbd99bau; tail.l[7] = 0x183340fbu; tail.l[8] = 0xe0a77u;
    }
    return fq29_pack(fq29_mul(r, tail));
}
#else
// a^e for e >= 1 (254 bits at most): sliding 5-bit windows over the odd powers a, a^3, .., a^31.
__device__ __noinline__ U256 fq_pow(U256 a, U256 e) {
    U256 tab[16];
    tab[0] = a;
    U256 a2 = fq_sqr(a);
    for (int k = 1; k < 16; ++k) tab[k] = fq_mul(tab[k - 1], a2);
    U256 r = a;
    bool started = false;
    int i = 253;
    while (i >= 0) {
        if (!((e.l[i >> 6] >> (i & 63)) & 1)) {
            if (started) r = fq_sqr(r);
            --i;
            continue;
        }
        // The widest window [lo, i] of at most 5 bits that ends in a set bit.
        int lo = i > 4 ? i - 4 : 0;
        while (!((e.l[lo >> 6] >> (lo & 63)) & 1)) ++lo;
        u32 v = 0;
        for (int k = i; k >= lo; --k) v = (v << 1) | (u32)((e.l[k >> 6] >> (k & 63)) & 1);
        if (started) {
            for (int k = i; k >= lo; --k) r = fq_sqr(r);
            r = fq_mul(r, tab[v >> 1]);
        } else {
            r = tab[v >> 1];
            started = true;
        }
        i = lo - 1;
    }
    return r;
}
#endif

// Candidate square root of a in Fq2 = Fq[u]/(u^2 + 1) from two Fq exponentiations; only
// meaningful when a.c1 != 0 and a is a square, so callers verify it.
__device__ __forceinline__ Fq2 fq2_sqrt(Fq2 a, const U256 *consts) {
    U256 half = consts[3];
    U256 norm = fq_add(fq_sqr(a.c0), fq_sqr(a.c1));
    U256 alpha = fq_pow(norm, consts[4]);
    U256 delta = fq_mul(fq_add(a.c0, alpha), half);
    U256 t = fq_pow(delta, consts[5]);
    U256 x0 = fq_mul(delta, t);
    U256 a1h = fq_mul(a.c1, half);
    U256 other = fq_mul(a1h, t);
    U256 x0sq = fq_sqr(x0);
    bool qr = (x0sq.l[0] == delta.l[0]) && (x0sq.l[1] == delta.l[1]) &&
              (x0sq.l[2] == delta.l[2]) && (x0sq.l[3] == delta.l[3]);
    Fq2 r;
    if (qr) { r.c0 = x0; r.c1 = other; }
    else { U256 z; z.l[0] = z.l[1] = z.l[2] = z.l[3] = 0; r.c0 = fq_sub(z, other); r.c1 = x0; }
    return r;
}
