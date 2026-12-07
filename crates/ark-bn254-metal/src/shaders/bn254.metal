#include <metal_stdlib>
using namespace metal;

// BN254 base field Fq parameters (little-endian 8 x 32-bit limbs)
// Apple GPUs emulate 64-bit integer multiplication in software, whereas 32x32->64
// multiply-accumulate is native. Little-endian uint[8] has the exact same 32-byte
// ABI layout as little-endian u64[4] on aarch64.
// p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
constant uint FQ_P[8] = {
    0xd87cfd47u, 0x3c208c16u,
    0x6871ca8du, 0x97816a91u,
    0x8181585du, 0xb85045b6u,
    0xe131a029u, 0x30644e72u
};

// R = 2^256 mod p (Montgomery representation of 1)
constant uint FQ_ONE[8] = {
    0xc58f0d9du, 0xd35d438du,
    0xf5c70b3du, 0x0a78eb28u,
    0x7879462cu, 0x666ea36fu,
    0x9a07df2fu, 0x0e0a77c1u
};

// R^2 mod p (for converting canonical Fq to Montgomery form)
constant uint FQ_R2[8] = {
    0x538afa89u, 0xf32cfc5bu,
    0xd44501fbu, 0xb5e71911u,
    0x0a417ff6u, 0x47ab1effu,
    0xcab8351fu, 0x06d89f71u
};

// p - 2 (for Fermat inversion a^{p-2} mod p)
constant uint FQ_P_MINUS_2[8] = {
    0xd87cfd45u, 0x3c208c16u,
    0x6871ca8du, 0x97816a91u,
    0x8181585du, 0xb85045b6u,
    0xe131a029u, 0x30644e72u
};

// (p + 1) / 4 (for square root a^{(p+1)/4} mod p since p == 3 mod 4)
constant uint FQ_P_PLUS_1_DIV_4[8] = {
    0xb61f3f52u, 0x4f082305u,
    0x5a1c72a3u, 0x65e05aa4u,
    0xa0605617u, 0x6e14116du,
    0xb84c680au, 0x0c19139cu
};

// (p - 1) / 2 (for canonical y-sign flag check)
constant uint FQ_HALF_P[8] = {
    0x6c3e7ea3u, 0x9e10460bu,
    0xb438e546u, 0xcbc0b548u,
    0x40c0ac2eu, 0xdc2822dbu,
    0x7098d014u, 0x18322739u
};

// 6^{-1} mod ((p - 1) / 18) for Koshelev sixth-root batch G1 decompression
constant uint FQ_SIXTH_ROOT_EXP[8] = {
    0xc2e95794u, 0x8069cd98u,
    0xb1df5799u, 0x09626f99u,
    0xee4aba9cu, 0x43cad3d1u,
    0x647fed57u, 0x023d885fu
};

// Primitive 9th root of unity eta9 and eta9^2 in Montgomery form
constant uint FQ_ETA9[8] = {
    0x37a81ebau, 0x7e304262u,
    0x687cc3f0u, 0x9c994bacu,
    0xb035df60u, 0x6de743a0u,
    0xf332fb84u, 0x1626899cu
};
constant uint FQ_ETA9_SQ[8] = {
    0x6840b77bu, 0x1813fcc8u,
    0xa8a3cc4fu, 0x913e188eu,
    0xf3ed8652u, 0x5381472bu,
    0x162d4b98u, 0x15caa67fu
};

// Primitive 6th root of unity zeta6^1 and zeta6^2 in Montgomery form
// (zeta6^3 = -1, zeta6^4 = -zeta6^1, zeta6^5 = -zeta6^2)
constant uint FQ_ZETA6_1[8] = {
    0x00fa1bf2u, 0xca8d8005u,
    0x68b39769u, 0xf0c5d614u,
    0xad0d4418u, 0x0e201271u,
    0xbad856e6u, 0x04290f65u
};
constant uint FQ_ZETA6_2[8] = {
    0x13e80b9cu, 0x3350c88eu,
    0xdb5e56b9u, 0x7dce557cu,
    0xb615564au, 0x6001b4b8u,
    0x020217e0u, 0x2682e617u
};

// BN254 G2 twist curve constant b' = 3 / (9 + u) in Montgomery form, and 1/2 in Fq.
constant uint FQ_TWIST_B0[8] = {
    0x77b802a8u, 0x3bf938e3u,
    0x3633535du, 0x020b1b27u,
    0x49755260u, 0x26b7edf0u,
    0x4384a86du, 0x2514c632u
};
constant uint FQ_TWIST_B1[8] = {
    0xd1dcff67u, 0x38e7ecccu,
    0x93ce0d3eu, 0x65f0b37du,
    0x22ac00aau, 0xd749d0ddu,
    0x4a688d4du, 0x0141b9ceu
};
constant uint FQ_INV2[8] = {
    0x4f060572u, 0x87bee7d2u,
    0x2f1c6ae5u, 0xd0fd2addu,
    0xfcfd4f44u, 0x8f5f7492u,
    0x3d9cbfacu, 0x1f37631au
};

// -p^{-1} mod 2^32
constant uint FQ_INV32 = 0xe4866389u;

struct GpuU256 {
    uint limbs[8];
};

struct GpuFq2 {
    GpuU256 c0;
    GpuU256 c1;
};

struct GpuFq6 {
    GpuFq2 c0;
    GpuFq2 c1;
    GpuFq2 c2;
};

struct GpuFq12 {
    GpuFq6 c0;
    GpuFq6 c1;
};

struct GpuG1Affine {
    GpuU256 x;
    GpuU256 y;
    uint infinity;
    uint _pad;
};

struct GpuG1Proj {
    GpuU256 x;
    GpuU256 y;
    GpuU256 z;
};

struct GpuG2Affine {
    GpuFq2 x;
    GpuFq2 y;
    uint infinity;
    uint _pad;
};

struct GpuG2Proj {
    GpuFq2 x;
    GpuFq2 y;
    GpuFq2 z;
};

struct GpuKangarooParams {
    ulong dp_mask;
    uint n_walkers;
    uint steps_per_dispatch;
    uint max_dps;
    uint _pad;
};

struct GpuKangarooWalker {
    GpuFq12 pt;
    ulong dist_lo;
    ulong dist_hi;
    uint is_tame;
    uint walker_id;
};

struct GpuKangarooJump {
    GpuFq12 pt;
    ulong dist_lo;
    ulong dist_hi;
};

struct GpuKangarooDp {
    GpuFq12 pt;
    ulong tag;
    ulong dist_lo;
    ulong dist_hi;
    uint is_tame;
    uint walker_id;
};

// ============================================================================
// Fq (254-bit prime field, 8x32-bit limbs in Montgomery form)
// ============================================================================

inline GpuU256 fq_zero() {
    GpuU256 z;
    for (uint i = 0u; i < 8u; ++i) {
        z.limbs[i] = 0u;
    }
    return z;
}

inline GpuU256 fq_one() {
    GpuU256 o;
    for (uint i = 0u; i < 8u; ++i) {
        o.limbs[i] = FQ_ONE[i];
    }
    return o;
}

inline bool fq_is_zero(GpuU256 a) {
    uint acc = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        acc |= a.limbs[i];
    }
    return acc == 0u;
}

inline bool fq_eq(GpuU256 a, GpuU256 b) {
    uint acc = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        acc |= (a.limbs[i] ^ b.limbs[i]);
    }
    return acc == 0u;
}

inline GpuU256 fq_reduce_once(GpuU256 a) {
    GpuU256 d;
    long borrow = 0l;
    for (uint i = 0u; i < 8u; ++i) {
        long diff = long(a.limbs[i]) - long(FQ_P[i]) + borrow;
        d.limbs[i] = uint(diff);
        borrow = diff >> 32;
    }
    return (borrow == 0l) ? d : a;
}

// Lazy unreduced addition: for a, b in [0, p), returns a + b in [0, 2p) without subtraction
// (safe direct input to fq_mont_mul since p < 2^254 implies (2p)^2/2^256 + p < 2p).
inline GpuU256 fq_add_unreduced(GpuU256 a, GpuU256 b) {
    GpuU256 s;
    ulong carry = 0ul;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        ulong sum = ulong(a.limbs[i]) + ulong(b.limbs[i]) + carry;
        s.limbs[i] = uint(sum);
        carry = sum >> 32;
    }
    return s;
}

inline GpuU256 fq_add(GpuU256 a, GpuU256 b) {
    return fq_reduce_once(fq_add_unreduced(a, b));
}

inline GpuU256 fq_sub(GpuU256 a, GpuU256 b) {
    GpuU256 d;
    long borrow = 0l;
    for (uint i = 0u; i < 8u; ++i) {
        long diff = long(a.limbs[i]) - long(b.limbs[i]) + borrow;
        d.limbs[i] = uint(diff);
        borrow = diff >> 32;
    }
    if (borrow != 0l) {
        ulong carry = 0ul;
        for (uint i = 0u; i < 8u; ++i) {
            ulong sum = ulong(d.limbs[i]) + ulong(FQ_P[i]) + carry;
            d.limbs[i] = uint(sum);
            carry = sum >> 32;
        }
    }
    return d;
}

inline GpuU256 fq_neg(GpuU256 a) {
    if (fq_is_zero(a)) {
        return a;
    }
    GpuU256 d;
    long borrow = 0l;
    for (uint i = 0u; i < 8u; ++i) {
        long diff = long(FQ_P[i]) - long(a.limbs[i]) + borrow;
        d.limbs[i] = uint(diff);
        borrow = diff >> 32;
    }
    return d;
}

inline GpuU256 fq_dbl(GpuU256 a) {
    return fq_add(a, a);
}

// Native 8x32-bit CIOS Montgomery multiplication (unrolled for Apple GPU IMAD pipeline).
// Because p < 2^254, for lazy inputs a, b < 2p we have (t + a*b[i] + m*p) / 2^32 < 3p < 2^256
// and final output < 2p, so no 9th carry limb is needed and a single conditional subtraction yields [0, p).
inline GpuU256 fq_mont_mul(GpuU256 a, GpuU256 b) {
    uint t[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        ulong bi = ulong(b.limbs[i]);
        ulong carry = 0ul;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            ulong acc = ulong(t[j]) + ulong(a.limbs[j]) * bi + carry;
            t[j] = uint(acc);
            carry = acc >> 32;
        }
        uint m = t[0] * FQ_INV32;
        ulong ml = ulong(m);
        ulong carry2 = (ulong(t[0]) + ml * ulong(FQ_P[0])) >> 32;
        #pragma unroll
        for (uint j = 1u; j < 8u; ++j) {
            ulong acc = ulong(t[j]) + ml * ulong(FQ_P[j]) + carry2;
            t[j - 1] = uint(acc);
            carry2 = acc >> 32;
        }
        t[7] = uint(carry + carry2);
    }
    GpuU256 out;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        out.limbs[i] = t[i];
    }
    return fq_reduce_once(out);
}

// Dedicated 8x32-bit Montgomery squaring (28 off-diagonal + 8 diagonal = 36 muls vs 64).
inline GpuU256 fq_mont_sqr(GpuU256 a) {
    uint r[16] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    // 1. Off-diagonal terms a[i] * a[j] for i < j
    #pragma unroll
    for (uint i = 0u; i < 7u; ++i) {
        ulong ai = ulong(a.limbs[i]);
        ulong carry = 0ul;
        #pragma unroll
        for (uint j = i + 1u; j < 8u; ++j) {
            ulong acc = ulong(r[i + j]) + ai * ulong(a.limbs[j]) + carry;
            r[i + j] = uint(acc);
            carry = acc >> 32;
        }
        r[i + 8u] = uint(carry);
    }
    // 2. Double off-diagonal terms and add diagonal squares a[i]^2
    ulong c_dbl = 0ul;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        ulong v = (ulong(r[i]) << 1u) | c_dbl;
        r[i] = uint(v);
        c_dbl = v >> 32;
    }
    ulong c_diag = 0ul;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        ulong sq = ulong(a.limbs[i]) * ulong(a.limbs[i]);
        ulong lo = ulong(r[2u * i]) + uint(sq) + c_diag;
        r[2u * i] = uint(lo);
        ulong hi = ulong(r[2u * i + 1u]) + (sq >> 32) + (lo >> 32);
        r[2u * i + 1u] = uint(hi);
        c_diag = hi >> 32;
    }
    // 3. Montgomery reduction of the 16-limb product (r < p^2 < 2^508)
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint m = r[i] * FQ_INV32;
        ulong ml = ulong(m);
        ulong carry = (ulong(r[i]) + ml * ulong(FQ_P[0])) >> 32;
        #pragma unroll
        for (uint j = 1u; j < 8u; ++j) {
            ulong acc = ulong(r[i + j]) + ml * ulong(FQ_P[j]) + carry;
            r[i + j] = uint(acc);
            carry = acc >> 32;
        }
        uint k = i + 8u;
        while (carry != 0ul && k < 16u) {
            ulong acc = ulong(r[k]) + carry;
            r[k] = uint(acc);
            carry = acc >> 32;
            ++k;
        }
    }
    GpuU256 out;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        out.limbs[i] = r[i + 8u];
    }
    return fq_reduce_once(out);
}

// Convert from Montgomery form to canonical [0, p) by multiplying by 1.
inline GpuU256 fq_from_mont(GpuU256 a) {
    GpuU256 one_raw;
    one_raw.limbs[0] = 1u;
    for (uint i = 1u; i < 8u; ++i) {
        one_raw.limbs[i] = 0u;
    }
    return fq_mont_mul(a, one_raw);
}

// Convert from canonical [0, p) to Montgomery form by multiplying by R^2 mod p.
inline GpuU256 fq_to_mont(GpuU256 a) {
    GpuU256 r2;
    for (uint i = 0u; i < 8u; ++i) {
        r2.limbs[i] = FQ_R2[i];
    }
    return fq_mont_mul(a, r2);
}

// Returns true iff canonical a >= FQ_P (non-canonical input).
inline bool fq_geq_p(GpuU256 a) {
    for (int i = 7; i >= 0; --i) {
        if (a.limbs[i] != FQ_P[i]) {
            return a.limbs[i] > FQ_P[i];
        }
    }
    return true;
}

// Returns true iff canonical a > (p - 1) / 2 (arkworks YIsNegative flag).
inline bool fq_gt_half_p(GpuU256 a) {
    for (int i = 7; i >= 0; --i) {
        if (a.limbs[i] != FQ_HALF_P[i]) {
            return a.limbs[i] > FQ_HALF_P[i];
        }
    }
    return false;
}

// Binary exponentiation a^exp in Fq (Montgomery form).
inline GpuU256 fq_pow_const(GpuU256 base, constant uint exp[8]) {
    GpuU256 res = fq_one();
    GpuU256 cur = base;
    for (uint i = 0u; i < 8u; ++i) {
        uint w = exp[i];
        uint bits = (i == 7u) ? 30u : 32u;
        for (uint b = 0u; b < bits; ++b) {
            if ((w & 1u) != 0u) {
                res = fq_mont_mul(res, cur);
            }
            cur = fq_mont_sqr(cur);
            w >>= 1u;
        }
    }
    return res;
}

inline GpuU256 fq_inv(GpuU256 a) {
    if (fq_is_zero(a)) return a;
    return fq_pow_const(a, FQ_P_MINUS_2);
}

inline GpuU256 fq_sqrt(GpuU256 a) {
    return fq_pow_const(a, FQ_P_PLUS_1_DIV_4);
}

// ============================================================================
// Fq2 = Fq[u] / (u^2 + 1), NONRESIDUE = -1
// ============================================================================

inline GpuFq2 fq2_zero() {
    GpuFq2 z;
    z.c0 = fq_zero();
    z.c1 = fq_zero();
    return z;
}

inline GpuFq2 fq2_one() {
    GpuFq2 o;
    o.c0 = fq_one();
    o.c1 = fq_zero();
    return o;
}

inline bool fq2_is_zero(GpuFq2 a) {
    return fq_is_zero(a.c0) && fq_is_zero(a.c1);
}

inline bool fq2_eq(GpuFq2 a, GpuFq2 b) {
    return fq_eq(a.c0, b.c0) && fq_eq(a.c1, b.c1);
}

inline GpuFq2 fq2_add(GpuFq2 a, GpuFq2 b) {
    GpuFq2 r;
    r.c0 = fq_add(a.c0, b.c0);
    r.c1 = fq_add(a.c1, b.c1);
    return r;
}

inline GpuFq2 fq2_sub(GpuFq2 a, GpuFq2 b) {
    GpuFq2 r;
    r.c0 = fq_sub(a.c0, b.c0);
    r.c1 = fq_sub(a.c1, b.c1);
    return r;
}

inline GpuFq2 fq2_neg(GpuFq2 a) {
    GpuFq2 r;
    r.c0 = fq_neg(a.c0);
    r.c1 = fq_neg(a.c1);
    return r;
}

inline GpuFq2 fq2_dbl(GpuFq2 a) {
    GpuFq2 r;
    r.c0 = fq_dbl(a.c0);
    r.c1 = fq_dbl(a.c1);
    return r;
}

inline GpuFq2 fq2_mul(GpuFq2 a, GpuFq2 b) {
    GpuU256 v0 = fq_mont_mul(a.c0, b.c0);
    GpuU256 v1 = fq_mont_mul(a.c1, b.c1);
    GpuU256 sa = fq_add_unreduced(a.c0, a.c1);
    GpuU256 sb = fq_add_unreduced(b.c0, b.c1);
    GpuU256 s = fq_mont_mul(sa, sb);
    GpuFq2 r;
    r.c0 = fq_sub(v0, v1);
    r.c1 = fq_sub(fq_sub(s, v0), v1);
    return r;
}

inline GpuFq2 fq2_sqr(GpuFq2 a) {
    GpuU256 sum = fq_add_unreduced(a.c0, a.c1);
    GpuU256 diff = fq_sub(a.c0, a.c1);
    GpuFq2 r;
    r.c0 = fq_mont_mul(sum, diff);
    r.c1 = fq_mont_mul(fq_add_unreduced(a.c0, a.c0), a.c1);
    return r;
}

// Multiply Fq2 by Fq6 nonresidue (9 + u): (9*c0 - c1) + u*(9*c1 + c0)
inline GpuFq2 fq2_mul_by_nonresidue(GpuFq2 a) {
    GpuFq2 f = fq2_dbl(fq2_dbl(fq2_dbl(a))); // 8*a
    GpuFq2 r;
    r.c0 = fq_sub(fq_add(f.c0, a.c0), a.c1);
    r.c1 = fq_add(fq_add(f.c1, a.c1), a.c0);
    return r;
}

// ============================================================================
// Fq6 = Fq2[v] / (v^3 - (9 + u)) & Fq12 = Fq6[w] / (w^2 - v)
// ============================================================================

inline GpuFq6 fq6_add(GpuFq6 a, GpuFq6 b) {
    GpuFq6 r;
    r.c0 = fq2_add(a.c0, b.c0);
    r.c1 = fq2_add(a.c1, b.c1);
    r.c2 = fq2_add(a.c2, b.c2);
    return r;
}

inline GpuFq6 fq6_sub(GpuFq6 a, GpuFq6 b) {
    GpuFq6 r;
    r.c0 = fq2_sub(a.c0, b.c0);
    r.c1 = fq2_sub(a.c1, b.c1);
    r.c2 = fq2_sub(a.c2, b.c2);
    return r;
}

inline GpuFq6 fq6_mul(GpuFq6 d_e_f, GpuFq6 a_b_c) {
    GpuFq2 d = d_e_f.c0;
    GpuFq2 e = d_e_f.c1;
    GpuFq2 f = d_e_f.c2;

    GpuFq2 a = a_b_c.c0;
    GpuFq2 b = a_b_c.c1;
    GpuFq2 c = a_b_c.c2;

    GpuFq2 ad = fq2_mul(d, a);
    GpuFq2 be = fq2_mul(e, b);
    GpuFq2 cf = fq2_mul(f, c);

    GpuFq2 x = fq2_sub(fq2_sub(fq2_mul(fq2_add(e, f), fq2_add(b, c)), be), cf);
    GpuFq2 y = fq2_sub(fq2_sub(fq2_mul(fq2_add(d, e), fq2_add(a, b)), ad), be);
    GpuFq2 z = fq2_sub(fq2_add(fq2_sub(fq2_mul(fq2_add(d, f), fq2_add(a, c)), ad), be), cf);

    GpuFq6 r;
    r.c0 = fq2_add(ad, fq2_mul_by_nonresidue(x));
    r.c1 = fq2_add(y, fq2_mul_by_nonresidue(cf));
    r.c2 = z;
    return r;
}

inline GpuFq6 fq6_mul_by_nonresidue(GpuFq6 fe) {
    GpuFq6 r;
    r.c0 = fq2_mul_by_nonresidue(fe.c2);
    r.c1 = fe.c0;
    r.c2 = fe.c1;
    return r;
}

inline GpuFq12 fq12_mul(GpuFq12 a, GpuFq12 b) {
    GpuFq6 v0 = fq6_mul(a.c0, b.c0);
    GpuFq6 v1 = fq6_mul(a.c1, b.c1);
    GpuFq6 sum_a = fq6_add(a.c0, a.c1);
    GpuFq6 sum_b = fq6_add(b.c0, b.c1);
    GpuFq12 r;
    r.c1 = fq6_sub(fq6_sub(fq6_mul(sum_a, sum_b), v0), v1);
    r.c0 = fq6_add(v0, fq6_mul_by_nonresidue(v1));
    return r;
}

// ============================================================================
// G1 & G2 Jacobian Arithmetic (COEFF_A = 0, dbl-2009-l & madd-2007-bl)
// ============================================================================

inline GpuG1Proj g1_proj_zero() {
    GpuG1Proj z;
    z.x = fq_one();
    z.y = fq_one();
    z.z = fq_zero();
    return z;
}

inline GpuG1Proj g1_double(GpuG1Proj p) {
    if (fq_is_zero(p.z)) {
        return p;
    }
    GpuU256 a = fq_mont_sqr(p.x);
    GpuU256 b = fq_mont_sqr(p.y);
    GpuU256 c = fq_mont_sqr(b);

    GpuU256 d = fq_dbl(fq_dbl(fq_mont_mul(p.x, b)));
    GpuU256 e = fq_add(a, fq_dbl(a));

    GpuU256 z3 = fq_dbl(fq_mont_mul(p.z, p.y));
    GpuU256 x3 = fq_sub(fq_mont_sqr(e), fq_dbl(d));
    GpuU256 c8 = fq_dbl(fq_dbl(fq_dbl(c)));
    GpuU256 y3 = fq_sub(fq_mont_mul(e, fq_sub(d, x3)), c8);

    GpuG1Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

inline GpuG1Proj g1_madd(GpuG1Proj acc, GpuG1Affine other) {
    if (other.infinity != 0u) {
        return acc;
    }
    if (fq_is_zero(acc.z)) {
        GpuG1Proj out;
        out.x = other.x;
        out.y = other.y;
        out.z = fq_one();
        return out;
    }
    GpuU256 z1z1 = fq_mont_sqr(acc.z);
    GpuU256 u2 = fq_mont_mul(other.x, z1z1);
    GpuU256 s2 = fq_mont_mul(fq_mont_mul(acc.z, other.y), z1z1);

    if (fq_eq(acc.x, u2)) {
        if (fq_eq(acc.y, s2)) {
            return g1_double(acc);
        } else {
            return g1_proj_zero();
        }
    }

    GpuU256 h = fq_sub(u2, acc.x);
    GpuU256 hh = fq_mont_sqr(h);
    GpuU256 i = fq_dbl(fq_dbl(hh));
    GpuU256 j = fq_neg(fq_mont_mul(h, i));
    GpuU256 r = fq_dbl(fq_sub(s2, acc.y));
    GpuU256 v = fq_mont_mul(acc.x, i);

    GpuU256 x3 = fq_sub(fq_add(fq_mont_sqr(r), j), fq_dbl(v));
    GpuU256 y3 = fq_add(fq_mont_mul(r, fq_sub(v, x3)), fq_mont_mul(fq_dbl(acc.y), j));
    GpuU256 z3 = fq_dbl(fq_mont_mul(acc.z, h));

    GpuG1Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

inline GpuG2Proj g2_proj_zero() {
    GpuG2Proj z;
    z.x = fq2_one();
    z.y = fq2_one();
    z.z = fq2_zero();
    return z;
}

inline GpuG2Proj g2_double(GpuG2Proj p) {
    if (fq2_is_zero(p.z)) {
        return p;
    }
    GpuFq2 a = fq2_sqr(p.x);
    GpuFq2 b = fq2_sqr(p.y);
    GpuFq2 c = fq2_sqr(b);

    GpuFq2 d = fq2_dbl(fq2_dbl(fq2_mul(p.x, b)));
    GpuFq2 e = fq2_add(a, fq2_dbl(a));

    GpuFq2 z3 = fq2_dbl(fq2_mul(p.z, p.y));
    GpuFq2 x3 = fq2_sub(fq2_sqr(e), fq2_dbl(d));
    GpuFq2 c8 = fq2_dbl(fq2_dbl(fq2_dbl(c)));
    GpuFq2 y3 = fq2_sub(fq2_mul(e, fq2_sub(d, x3)), c8);

    GpuG2Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

inline GpuG2Proj g2_madd(GpuG2Proj acc, GpuG2Affine other) {
    if (other.infinity != 0u) {
        return acc;
    }
    if (fq2_is_zero(acc.z)) {
        GpuG2Proj out;
        out.x = other.x;
        out.y = other.y;
        out.z = fq2_one();
        return out;
    }
    GpuFq2 z1z1 = fq2_sqr(acc.z);
    GpuFq2 u2 = fq2_mul(other.x, z1z1);
    GpuFq2 s2 = fq2_mul(fq2_mul(acc.z, other.y), z1z1);

    if (fq2_eq(acc.x, u2)) {
        if (fq2_eq(acc.y, s2)) {
            return g2_double(acc);
        } else {
            return g2_proj_zero();
        }
    }

    GpuFq2 h = fq2_sub(u2, acc.x);
    GpuFq2 hh = fq2_sqr(h);
    GpuFq2 i = fq2_dbl(fq2_dbl(hh));
    GpuFq2 j = fq2_neg(fq2_mul(h, i));
    GpuFq2 r = fq2_dbl(fq2_sub(s2, acc.y));
    GpuFq2 v = fq2_mul(acc.x, i);

    GpuFq2 x3 = fq2_sub(fq2_add(fq2_sqr(r), j), fq2_dbl(v));
    GpuFq2 y3 = fq2_add(fq2_mul(r, fq2_sub(v, x3)), fq2_mul(fq2_dbl(acc.y), j));
    GpuFq2 z3 = fq2_dbl(fq2_mul(acc.z, h));

    GpuG2Proj out;
    out.x = x3;
    out.y = y3;
    out.z = z3;
    return out;
}

// ============================================================================
// Batch Fq & Fq2 Compute Kernels
// ============================================================================

kernel void fq_add_batch(
    device const GpuU256* a [[buffer(0)]],
    device const GpuU256* b [[buffer(1)]],
    device GpuU256* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_add(a[gid], b[gid]);
}

kernel void fq_sub_batch(
    device const GpuU256* a [[buffer(0)]],
    device const GpuU256* b [[buffer(1)]],
    device GpuU256* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_sub(a[gid], b[gid]);
}

kernel void fq_mul_batch(
    device const GpuU256* a [[buffer(0)]],
    device const GpuU256* b [[buffer(1)]],
    device GpuU256* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_mont_mul(a[gid], b[gid]);
}

kernel void fq_sqr_batch(
    device const GpuU256* a [[buffer(0)]],
    device GpuU256* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq_mont_sqr(a[gid]);
}

kernel void fq2_add_batch(
    device const GpuFq2* a [[buffer(0)]],
    device const GpuFq2* b [[buffer(1)]],
    device GpuFq2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_add(a[gid], b[gid]);
}

kernel void fq2_sub_batch(
    device const GpuFq2* a [[buffer(0)]],
    device const GpuFq2* b [[buffer(1)]],
    device GpuFq2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_sub(a[gid], b[gid]);
}

kernel void fq2_mul_batch(
    device const GpuFq2* a [[buffer(0)]],
    device const GpuFq2* b [[buffer(1)]],
    device GpuFq2* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_mul(a[gid], b[gid]);
}

kernel void fq2_sqr_batch(
    device const GpuFq2* a [[buffer(0)]],
    device GpuFq2* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = fq2_sqr(a[gid]);
}

// ============================================================================
// 10-bit Signed Booth Batch Encoding Kernels (G1 & G2)
// ============================================================================

kernel void batch_enc1_proj(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG1Affine* table [[buffer(1)]],
    device GpuG1Proj* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    GpuU256 s = scalars[gid];
    GpuG1Proj acc = g1_proj_zero();
    uint carry = 0u;
    for (uint i = 0u; i < 26u; ++i) {
        uint bit = i * 10u;
        uint limb_idx = bit / 32u;
        uint bit_in_limb = bit % 32u;
        uint lo = s.limbs[limb_idx] >> bit_in_limb;
        uint hi = (bit_in_limb + 10u > 32u && limb_idx < 7u)
            ? (s.limbs[limb_idx + 1u] << (32u - bit_in_limb))
            : 0u;
        uint u_i = (lo | hi) & 1023u;
        uint val = u_i + carry;
        if (val > 512u) {
            uint mag = 1024u - val;
            carry = 1u;
            if (mag != 0u) {
                GpuG1Affine pt = table[i * 512u + (mag - 1u)];
                pt.y = fq_neg(pt.y);
                acc = g1_madd(acc, pt);
            }
        } else {
            carry = 0u;
            if (val != 0u) {
                GpuG1Affine pt = table[i * 512u + (val - 1u)];
                acc = g1_madd(acc, pt);
            }
        }
    }
    out[gid] = acc;
}

kernel void batch_enc2_proj(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG2Affine* table [[buffer(1)]],
    device GpuG2Proj* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    GpuU256 s = scalars[gid];
    GpuG2Proj acc = g2_proj_zero();
    uint carry = 0u;
    for (uint i = 0u; i < 26u; ++i) {
        uint bit = i * 10u;
        uint limb_idx = bit / 32u;
        uint bit_in_limb = bit % 32u;
        uint lo = s.limbs[limb_idx] >> bit_in_limb;
        uint hi = (bit_in_limb + 10u > 32u && limb_idx < 7u)
            ? (s.limbs[limb_idx + 1u] << (32u - bit_in_limb))
            : 0u;
        uint u_i = (lo | hi) & 1023u;
        uint val = u_i + carry;
        if (val > 512u) {
            uint mag = 1024u - val;
            carry = 1u;
            if (mag != 0u) {
                GpuG2Affine pt = table[i * 512u + (mag - 1u)];
                pt.y = fq2_neg(pt.y);
                acc = g2_madd(acc, pt);
            }
        } else {
            carry = 0u;
            if (val != 0u) {
                GpuG2Affine pt = table[i * 512u + (val - 1u)];
                acc = g2_madd(acc, pt);
            }
        }
    }
    out[gid] = acc;
}

// ============================================================================
// Parallel Fq12 Pollard's Kangaroo Kernel
// ============================================================================

inline ulong splitmix64(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31u);
}

kernel void kangaroo_step(
    device GpuKangarooWalker* walkers [[buffer(0)]],
    device const GpuKangarooJump* jumps [[buffer(1)]],
    device GpuKangarooDp* dps [[buffer(2)]],
    device atomic_uint* dp_count [[buffer(3)]],
    constant GpuKangarooParams& params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n_walkers) return;
    GpuKangarooWalker w = walkers[gid];
    for (uint step = 0u; step < params.steps_per_dispatch; ++step) {
        ulong low64 = ulong(w.pt.c0.c0.c0.limbs[0]) | (ulong(w.pt.c0.c0.c0.limbs[1]) << 32u);
        ulong fp = splitmix64(low64);
        if ((fp & params.dp_mask) == 0ul) {
            uint slot = atomic_fetch_add_explicit(dp_count, 1u, memory_order_relaxed);
            if (slot < params.max_dps) {
                GpuKangarooDp rec;
                rec.pt = w.pt;
                rec.tag = fp;
                rec.dist_lo = w.dist_lo;
                rec.dist_hi = w.dist_hi;
                rec.is_tame = w.is_tame;
                rec.walker_id = w.walker_id;
                dps[slot] = rec;
            }
        }
        uint j = uint((fp >> 32u) & 31ul);
        GpuKangarooJump jmp = jumps[j];
        w.pt = fq12_mul(w.pt, jmp.pt);
        ulong new_lo = w.dist_lo + jmp.dist_lo;
        ulong carry = (new_lo < w.dist_lo) ? 1ul : 0ul;
        ulong new_hi = w.dist_hi + jmp.dist_hi + carry;
        if (new_hi < w.dist_hi || (carry != 0ul && new_hi == w.dist_hi)) {
            w.dist_lo = 0xfffffffffffffffful;
            w.dist_hi = 0xfffffffffffffffful;
        } else {
            w.dist_lo = new_lo;
            w.dist_hi = new_hi;
        }
    }
    walkers[gid] = w;
}

// ============================================================================
// XTR-Style Palindromic Trace Recurrence BSGS Kernels (6 Fq muls + 11 Fq adds)
// ============================================================================

struct GpuXtrCoeffs {
    GpuU256 k[6];
};

struct GpuXtrSeed {
    GpuU256 w[12];
    uint pos;
    uint _pad;
};

struct GpuXtrParams {
    ulong bitmap_mask;
    uint n_lanes;
    uint steps_per_lane;
    uint max_hits;
    uint emit_initial;
};

struct GpuXtrHit {
    ulong fp;
    uint lane_id;
    uint step_in_lane;
};

inline ulong xtr_fingerprint(GpuU256 val) {
    ulong low64 = ulong(val.limbs[0]) | (ulong(val.limbs[1]) << 32u);
    return splitmix64(low64);
}

inline uint ring12_add(uint pos, uint off) {
    uint s = pos + off;
    return (s >= 12u) ? (s - 12u) : s;
}

// Advance the palindromic degree-12 recurrence by 1 step:
//   next = k[0]*(w[-1]+w[-11]) + k[1]*(w[-2]+w[-10]) + k[2]*(w[-3]+w[-9])
//        + k[3]*(w[-4]+w[-8])  + k[4]*(w[-5]+w[-7])  + k[5]*w[-6] - w[-12]
// Cost: 6 Fq Montgomery multiplications + 11 Fq additions/subtractions.
inline GpuU256 xtr_step(thread GpuU256 w[12], thread uint& pos, constant GpuXtrCoeffs& coeffs) {
    GpuU256 s1 = fq_add(w[ring12_add(pos, 11u)], w[ring12_add(pos, 1u)]);
    GpuU256 s2 = fq_add(w[ring12_add(pos, 10u)], w[ring12_add(pos, 2u)]);
    GpuU256 s3 = fq_add(w[ring12_add(pos, 9u)],  w[ring12_add(pos, 3u)]);
    GpuU256 s4 = fq_add(w[ring12_add(pos, 8u)],  w[ring12_add(pos, 4u)]);
    GpuU256 s5 = fq_add(w[ring12_add(pos, 7u)],  w[ring12_add(pos, 5u)]);
    GpuU256 mid = w[ring12_add(pos, 6u)];

    GpuU256 acc = fq_mont_mul(coeffs.k[0], s1);
    acc = fq_add(acc, fq_mont_mul(coeffs.k[1], s2));
    acc = fq_add(acc, fq_mont_mul(coeffs.k[2], s3));
    acc = fq_add(acc, fq_mont_mul(coeffs.k[3], s4));
    acc = fq_add(acc, fq_mont_mul(coeffs.k[4], s5));
    acc = fq_add(acc, fq_mont_mul(coeffs.k[5], mid));
    acc = fq_sub(acc, w[pos]);

    w[pos] = acc;
    pos = (pos == 11u) ? 0u : (pos + 1u);
    return acc;
}

kernel void xtr_trace_baby_steps(
    device const GpuXtrSeed* seeds [[buffer(0)]],
    constant GpuXtrCoeffs& coeffs [[buffer(1)]],
    device ulong* out_fps [[buffer(2)]],
    device atomic_uint* bitmap [[buffer(3)]],
    constant GpuXtrParams& params [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n_lanes) return;
    GpuXtrSeed seed = seeds[gid];
    GpuU256 w[12];
    for (uint i = 0u; i < 12u; ++i) {
        w[i] = seed.w[i];
    }
    uint pos = seed.pos;
    uint base_idx = gid * params.steps_per_lane;
    uint init_count = min(params.steps_per_lane, 12u);
    for (uint step = 0u; step < init_count; ++step) {
        ulong fp = xtr_fingerprint(w[ring12_add(pos, step)]);
        out_fps[base_idx + step] = fp;
        ulong b1 = fp & params.bitmap_mask;
        ulong b2 = (fp >> 32u) & params.bitmap_mask;
        atomic_fetch_or_explicit(&bitmap[b1 >> 5u], 1u << (uint(b1) & 31u), memory_order_relaxed);
        atomic_fetch_or_explicit(&bitmap[b2 >> 5u], 1u << (uint(b2) & 31u), memory_order_relaxed);
    }
    for (uint step = 12u; step < params.steps_per_lane; ++step) {
        GpuU256 val = xtr_step(w, pos, coeffs);
        ulong fp = xtr_fingerprint(val);
        out_fps[base_idx + step] = fp;
        ulong b1 = fp & params.bitmap_mask;
        ulong b2 = (fp >> 32u) & params.bitmap_mask;
        atomic_fetch_or_explicit(&bitmap[b1 >> 5u], 1u << (uint(b1) & 31u), memory_order_relaxed);
        atomic_fetch_or_explicit(&bitmap[b2 >> 5u], 1u << (uint(b2) & 31u), memory_order_relaxed);
    }
}

kernel void xtr_trace_giant_steps(
    device GpuXtrSeed* seeds [[buffer(0)]],
    constant GpuXtrCoeffs& coeffs [[buffer(1)]],
    device const uint* bitmap [[buffer(2)]],
    device GpuXtrHit* hits [[buffer(3)]],
    device atomic_uint* hit_count [[buffer(4)]],
    constant GpuXtrParams& params [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.n_lanes) return;
    GpuXtrSeed seed = seeds[gid];
    GpuU256 w[12];
    for (uint i = 0u; i < 12u; ++i) {
        w[i] = seed.w[i];
    }
    uint pos = seed.pos;
    uint start_step = 0u;
    if (params.emit_initial != 0u) {
        uint init_count = min(params.steps_per_lane, 12u);
        for (uint step = 0u; step < init_count; ++step) {
            ulong fp = xtr_fingerprint(w[ring12_add(pos, step)]);
            ulong b1 = fp & params.bitmap_mask;
            ulong b2 = (fp >> 32u) & params.bitmap_mask;
            if (((bitmap[b1 >> 5u] & (1u << (uint(b1) & 31u))) != 0u) &&
                ((bitmap[b2 >> 5u] & (1u << (uint(b2) & 31u))) != 0u)) {
                uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
                if (slot < params.max_hits) {
                    GpuXtrHit h;
                    h.fp = fp;
                    h.lane_id = gid;
                    h.step_in_lane = step;
                    hits[slot] = h;
                }
            }
        }
        start_step = init_count;
    }
    for (uint step = start_step; step < params.steps_per_lane; ++step) {
        GpuU256 val = xtr_step(w, pos, coeffs);
        ulong fp = xtr_fingerprint(val);
        ulong b1 = fp & params.bitmap_mask;
        ulong b2 = (fp >> 32u) & params.bitmap_mask;
        if (((bitmap[b1 >> 5u] & (1u << (uint(b1) & 31u))) != 0u) &&
            ((bitmap[b2 >> 5u] & (1u << (uint(b2) & 31u))) != 0u)) {
            uint slot = atomic_fetch_add_explicit(hit_count, 1u, memory_order_relaxed);
            if (slot < params.max_hits) {
                GpuXtrHit h;
                h.fp = fp;
                h.lane_id = gid;
                h.step_in_lane = step;
                hits[slot] = h;
            }
        }
    }
    for (uint i = 0u; i < 12u; ++i) {
        seed.w[i] = w[i];
    }
    seed.pos = pos;
    seeds[gid] = seed;
}

// ============================================================================
// On-GPU Batched Affine Normalization + Direct Compressed Serialization
// ============================================================================

inline GpuFq2 fq2_inv(GpuFq2 a) {
    // (c0 + c1*u)^{-1} = (c0 - c1*u) / (c0^2 + c1^2)
    GpuU256 norm = fq_add(fq_mont_sqr(a.c0), fq_mont_sqr(a.c1));
    GpuU256 inv_norm = fq_inv(norm);
    GpuFq2 r;
    r.c0 = fq_mont_mul(a.c0, inv_norm);
    r.c1 = fq_mont_mul(fq_neg(a.c1), inv_norm);
    return r;
}

inline void write_u256_le_bytes(GpuU256 v, device uchar* dst) {
    for (uint i = 0u; i < 8u; ++i) {
        uint w = v.limbs[i];
        dst[i * 4u + 0u] = uchar(w & 0xffu);
        dst[i * 4u + 1u] = uchar((w >> 8u) & 0xffu);
        dst[i * 4u + 2u] = uchar((w >> 16u) & 0xffu);
        dst[i * 4u + 3u] = uchar((w >> 24u) & 0xffu);
    }
}

inline GpuU256 read_u256_le_bytes(device const uchar* src) {
    GpuU256 v;
    for (uint i = 0u; i < 8u; ++i) {
        v.limbs[i] = uint(src[i * 4u + 0u])
                   | (uint(src[i * 4u + 1u]) << 8u)
                   | (uint(src[i * 4u + 2u]) << 16u)
                   | (uint(src[i * 4u + 3u]) << 24u);
    }
    return v;
}

// Each GPU thread normalizes and compresses up to 64 G1 projective points using
// a single Montgomery batch inversion, writing 32-byte arkworks compressed points
// directly into shared memory.
kernel void g1_proj_normalize_compress_batch(
    device const GpuG1Proj* pts [[buffer(0)]],
    device uchar* out_bytes [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint CHUNK = 64u;
    uint start = gid * CHUNK;
    if (start >= count) return;
    uint len = min(CHUNK, count - start);

    GpuU256 prefix[CHUNK];
    GpuU256 prod = fq_one();
    for (uint i = 0u; i < len; ++i) {
        prefix[i] = prod;
        GpuU256 z = pts[start + i].z;
        if (!fq_is_zero(z)) {
            prod = fq_mont_mul(prod, z);
        }
    }

    GpuU256 inv = fq_inv(prod);
    for (int i = int(len) - 1; i >= 0; --i) {
        uint idx = start + uint(i);
        GpuG1Proj p = pts[idx];
        device uchar* dst = out_bytes + idx * 32u;
        if (fq_is_zero(p.z)) {
            for (uint b = 0u; b < 31u; ++b) dst[b] = 0u;
            dst[31] = 0x40u; // SWFlags::PointAtInfinity
        } else {
            GpuU256 z_inv = fq_mont_mul(inv, prefix[i]);
            inv = fq_mont_mul(inv, p.z);
            GpuU256 z2 = fq_mont_sqr(z_inv);
            GpuU256 x_aff = fq_mont_mul(p.x, z2);
            GpuU256 y_aff = fq_mont_mul(p.y, fq_mont_mul(z2, z_inv));
            GpuU256 x_canon = fq_from_mont(x_aff);
            GpuU256 y_canon = fq_from_mont(y_aff);
            write_u256_le_bytes(x_canon, dst);
            if (fq_gt_half_p(y_canon)) {
                dst[31] |= 0x80u; // SWFlags::YIsNegative
            }
        }
    }
}

// Each GPU thread normalizes and compresses up to 32 G2 projective points using
// a single Fq2 Montgomery batch inversion, writing 64-byte arkworks compressed
// points directly into shared memory.
kernel void g2_proj_normalize_compress_batch(
    device const GpuG2Proj* pts [[buffer(0)]],
    device uchar* out_bytes [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint CHUNK = 32u;
    uint start = gid * CHUNK;
    if (start >= count) return;
    uint len = min(CHUNK, count - start);

    GpuFq2 prefix[CHUNK];
    GpuFq2 prod = fq2_one();
    for (uint i = 0u; i < len; ++i) {
        prefix[i] = prod;
        GpuFq2 z = pts[start + i].z;
        if (!fq2_is_zero(z)) {
            prod = fq2_mul(prod, z);
        }
    }

    GpuFq2 inv = fq2_inv(prod);
    for (int i = int(len) - 1; i >= 0; --i) {
        uint idx = start + uint(i);
        GpuG2Proj p = pts[idx];
        device uchar* dst = out_bytes + idx * 64u;
        if (fq2_is_zero(p.z)) {
            for (uint b = 0u; b < 63u; ++b) dst[b] = 0u;
            dst[63] = 0x40u; // SWFlags::PointAtInfinity
        } else {
            GpuFq2 z_inv = fq2_mul(inv, prefix[i]);
            inv = fq2_mul(inv, p.z);
            GpuFq2 z2 = fq2_sqr(z_inv);
            GpuFq2 x_aff = fq2_mul(p.x, z2);
            GpuFq2 y_aff = fq2_mul(p.y, fq2_mul(z2, z_inv));
            GpuU256 x0 = fq_from_mont(x_aff.c0);
            GpuU256 x1 = fq_from_mont(x_aff.c1);
            GpuU256 y0 = fq_from_mont(y_aff.c0);
            GpuU256 y1 = fq_from_mont(y_aff.c1);
            write_u256_le_bytes(x0, dst);
            write_u256_le_bytes(x1, dst + 32u);
            bool y_neg = fq_is_zero(y1) ? fq_gt_half_p(y0) : fq_gt_half_p(y1);
            if (y_neg) {
                dst[63] |= 0x80u; // SWFlags::YIsNegative
            }
        }
    }
}

// ============================================================================
// On-GPU Batch G1 Compressed Point Decompression (y = (x^3 + 3)^{(p+1)/4})
// ============================================================================

// Decompresses `count` 32-byte arkworks compressed BN254 G1 points into GpuG1Affine.
// Sets `infinity = 0` for valid finite points, `1` for point at infinity, and `2`
// for invalid/non-canonical/off-curve encodings so the host rejects them cleanly.
kernel void g1_decompress_batch(
    device const uchar* in_bytes [[buffer(0)]],
    device GpuG1Affine* out_pts [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    device const uchar* src = in_bytes + gid * 32u;
    uchar top = src[31];
    bool is_inf = (top & 0x40u) != 0u;
    bool y_neg = (top & 0x80u) != 0u;

    GpuU256 x_canon = read_u256_le_bytes(src);
    x_canon.limbs[7] &= 0x3fffffffu;

    GpuG1Affine out;
    if (is_inf) {
        // Canonical infinity requires all non-flag bits to be zero and y_neg == false.
        if (!fq_is_zero(x_canon) || y_neg) {
            out.x = fq_zero();
            out.y = fq_zero();
            out.infinity = 2u; // invalid
            out._pad = 0u;
        } else {
            out.x = fq_zero();
            out.y = fq_zero();
            out.infinity = 1u;
            out._pad = 0u;
        }
        out_pts[gid] = out;
        return;
    }

    if (fq_geq_p(x_canon)) {
        out.x = fq_zero();
        out.y = fq_zero();
        out.infinity = 2u; // non-canonical x >= p
        out._pad = 0u;
        out_pts[gid] = out;
        return;
    }

    GpuU256 x_mont = fq_to_mont(x_canon);
    GpuU256 x2 = fq_mont_sqr(x_mont);
    GpuU256 x3 = fq_mont_mul(x2, x_mont);
    GpuU256 three = fq_add(fq_dbl(fq_one()), fq_one());
    GpuU256 rhs = fq_add(x3, three);
    GpuU256 y_mont = fq_sqrt(rhs);
    if (!fq_eq(fq_mont_sqr(y_mont), rhs)) {
        out.x = fq_zero();
        out.y = fq_zero();
        out.infinity = 2u; // not on curve (no sqrt)
        out._pad = 0u;
        out_pts[gid] = out;
        return;
    }

    GpuU256 y_canon = fq_from_mont(y_mont);
    if (fq_gt_half_p(y_canon) != y_neg) {
        y_mont = fq_neg(y_mont);
    }
    out.x = x_mont;
    out.y = y_mont;
    out.infinity = 0u;
    out._pad = 0u;
    out_pts[gid] = out;
}

// ============================================================================
// On-GPU Pippenger G1 MSM Bucket Accumulation (zero atomics, 1 thread/bucket)
// ============================================================================

// Each thread accumulates all affine points scheduled into bucket `gid`.
// `entries[k]` packs `(point_index << 1) | sign_bit` (sign_bit = 1 -> negate y).
kernel void g1_msm_buckets(
    device const GpuG1Affine* pts [[buffer(0)]],
    device const uint* entries [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device GpuG1Proj* out_buckets [[buffer(3)]],
    constant uint& num_buckets [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_buckets) return;
    uint start = offsets[gid];
    uint end = offsets[gid + 1u];
    GpuG1Proj acc = g1_proj_zero();
    for (uint k = start; k < end; ++k) {
        uint e = entries[k];
        GpuG1Affine pt = pts[e >> 1u];
        if ((e & 1u) != 0u) {
            pt.y = fq_neg(pt.y);
        }
        acc = g1_madd(acc, pt);
    }
    out_buckets[gid] = acc;
}

// ============================================================================
// Koshelev Batch G1 Decompression (1 sixth root per 3 G1 points = 96B record)
// ============================================================================

inline GpuU256 fq_load_const(constant uint c[8]) {
    GpuU256 r;
    for (uint i = 0u; i < 8u; ++i) r.limbs[i] = c[i];
    return r;
}

inline bool fq_lt_canon(GpuU256 a, GpuU256 b) {
    for (int i = 7; i >= 0; --i) {
        if (a.limbs[i] != b.limbs[i]) {
            return a.limbs[i] < b.limbs[i];
        }
    }
    return false;
}

inline GpuG1Affine decompress_single_g1_inline(device const uchar* src) {
    uchar top = src[31];
    bool is_inf = (top & 0x40u) != 0u;
    bool y_neg = (top & 0x80u) != 0u;
    GpuU256 x_canon = read_u256_le_bytes(src);
    x_canon.limbs[7] &= 0x3fffffffu;
    GpuG1Affine out;
    if (is_inf) {
        out.x = fq_zero();
        out.y = fq_zero();
        out.infinity = (!fq_is_zero(x_canon) || y_neg) ? 2u : 1u;
        out._pad = 0u;
        return out;
    }
    if (fq_geq_p(x_canon)) {
        out.x = fq_zero();
        out.y = fq_zero();
        out.infinity = 2u;
        out._pad = 0u;
        return out;
    }
    GpuU256 x_mont = fq_to_mont(x_canon);
    GpuU256 rhs = fq_add(fq_mont_mul(fq_mont_sqr(x_mont), x_mont), fq_add(fq_dbl(fq_one()), fq_one()));
    GpuU256 y_mont = fq_sqrt(rhs);
    if (!fq_eq(fq_mont_sqr(y_mont), rhs)) {
        out.x = fq_zero();
        out.y = fq_zero();
        out.infinity = 2u;
        out._pad = 0u;
        return out;
    }
    if (fq_gt_half_p(fq_from_mont(y_mont)) != y_neg) {
        y_mont = fq_neg(y_mont);
    }
    out.x = x_mont;
    out.y = y_mont;
    out.infinity = 0u;
    out._pad = 0u;
    return out;
}

// Compute a sixth root of `z` in Fq (Montgomery form); returns false if `z` is not a 6th power.
inline bool fq_sixth_root(GpuU256 z, thread GpuU256& out) {
    GpuU256 r = fq_pow_const(z, FQ_SIXTH_ROOT_EXP);
    GpuU256 r2 = fq_mont_sqr(r);
    GpuU256 r6 = fq_mont_mul(fq_mont_sqr(r2), r2);
    if (fq_eq(r6, z)) {
        out = r;
        return true;
    }
    GpuU256 r_e1 = fq_mont_mul(r, fq_load_const(FQ_ETA9));
    GpuU256 r2_1 = fq_mont_sqr(r_e1);
    if (fq_eq(fq_mont_mul(fq_mont_sqr(r2_1), r2_1), z)) {
        out = r_e1;
        return true;
    }
    GpuU256 r_e2 = fq_mont_mul(r, fq_load_const(FQ_ETA9_SQ));
    GpuU256 r2_2 = fq_mont_sqr(r_e2);
    if (fq_eq(fq_mont_mul(fq_mont_sqr(r2_2), r2_2), z)) {
        out = r_e2;
        return true;
    }
    return false;
}

// Pass 1: Compute DM = D * M for each Koshelev record (1 thread per record, zero spills).
kernel void g1_koshelev_prep_dm(
    device const uchar* in_records [[buffer(0)]],
    device GpuU256* dm_buf [[buffer(1)]],
    constant uint& num_records [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_records) return;
    device const uchar* rec = in_records + gid * 96u;
    if ((rec[31] & 0xc0u) != 0xc0u) {
        dm_buf[gid] = fq_zero();
        return;
    }
    GpuU256 u2_c = read_u256_le_bytes(rec);
    u2_c.limbs[7] &= 0x3fffffffu;
    GpuU256 u3_c = read_u256_le_bytes(rec + 32u);
    u3_c.limbs[7] &= 0x3fffffffu;
    GpuU256 s_c = read_u256_le_bytes(rec + 64u);
    s_c.limbs[7] &= 0x3fffffffu;
    if (fq_geq_p(u2_c) || fq_geq_p(u3_c) || fq_geq_p(s_c)) {
        dm_buf[gid] = fq_zero();
        return;
    }
    GpuU256 one = fq_one();
    GpuU256 u2 = fq_to_mont(u2_c);
    GpuU256 u3 = fq_to_mont(u3_c);
    GpuU256 s = fq_to_mont(s_c);
    GpuU256 B = fq_sub(fq_mont_mul(fq_mont_sqr(u2), u2), one);
    GpuU256 A = fq_sub(fq_mont_mul(fq_mont_sqr(u3), u3), one);
    GpuU256 s2 = fq_mont_sqr(s);
    GpuU256 D = fq_sub(A, fq_mont_mul(s2, B));
    GpuU256 Rn = fq_dbl(fq_dbl(fq_mont_mul(fq_mont_mul(s, fq_sub(one, s)), fq_sub(fq_mont_mul(s, B), A))));
    GpuU256 M = fq_mont_mul(fq_mont_sqr(Rn), fq_sub(fq_mont_sqr(D), Rn));
    dm_buf[gid] = fq_mont_mul(D, M);
}

// Pass 2: In-place Montgomery batch inversion of dm_buf (32 elements per thread).
kernel void fq_batch_inv_32(
    device GpuU256* vals [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint CHUNK = 32u;
    uint start = gid * CHUNK;
    if (start >= count) return;
    uint len = min(CHUNK, count - start);

    GpuU256 prefix[CHUNK];
    GpuU256 prod = fq_one();
    for (uint i = 0u; i < len; ++i) {
        prefix[i] = prod;
        GpuU256 v = vals[start + i];
        if (!fq_is_zero(v)) {
            prod = fq_mont_mul(prod, v);
        }
    }
    GpuU256 inv = fq_inv(prod);
    for (int i = int(len) - 1; i >= 0; --i) {
        uint idx = start + uint(i);
        GpuU256 v = vals[idx];
        if (!fq_is_zero(v)) {
            vals[idx] = fq_mont_mul(inv, prefix[i]);
            inv = fq_mont_mul(inv, v);
        }
    }
}

// Pass 3: Full-occupancy 1-thread-per-record Koshelev G1 triple decompression (zero register spills).
kernel void g1_koshelev_decompress_batch(
    device const uchar* in_records [[buffer(0)]],
    device const GpuU256* dm_inv_buf [[buffer(1)]],
    device GpuG1Affine* out_pts [[buffer(2)]],
    constant uint& num_records [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_records) return;
    device const uchar* rec = in_records + gid * 96u;
    device GpuG1Affine* dst = out_pts + gid * 3u;

    if ((rec[31] & 0xc0u) != 0xc0u) {
        dst[0] = decompress_single_g1_inline(rec);
        dst[1] = decompress_single_g1_inline(rec + 32u);
        dst[2] = decompress_single_g1_inline(rec + 64u);
        return;
    }

    uint want_rank = uint((rec[63] >> 6u) & 3u) | (uint((rec[95] >> 6u) & 1u) << 2u);
    GpuU256 dm_inv = dm_inv_buf[gid];
    if (want_rank >= 6u || (rec[95] & 0x80u) != 0u || fq_is_zero(dm_inv)) {
        GpuG1Affine bad;
        bad.x = fq_zero();
        bad.y = fq_zero();
        bad.infinity = 2u;
        bad._pad = 0u;
        dst[0] = bad;
        dst[1] = bad;
        dst[2] = bad;
        return;
    }

    GpuU256 u2_c = read_u256_le_bytes(rec);
    u2_c.limbs[7] &= 0x3fffffffu;
    GpuU256 u3_c = read_u256_le_bytes(rec + 32u);
    u3_c.limbs[7] &= 0x3fffffffu;
    GpuU256 s_c = read_u256_le_bytes(rec + 64u);
    s_c.limbs[7] &= 0x3fffffffu;
    if (fq_geq_p(u2_c) || fq_geq_p(u3_c) || fq_geq_p(s_c)) {
        GpuG1Affine bad;
        bad.x = fq_zero();
        bad.y = fq_zero();
        bad.infinity = 2u;
        bad._pad = 0u;
        dst[0] = bad;
        dst[1] = bad;
        dst[2] = bad;
        return;
    }

    GpuU256 one = fq_one();
    GpuU256 u2 = fq_to_mont(u2_c);
    GpuU256 u3 = fq_to_mont(u3_c);
    GpuU256 s = fq_to_mont(s_c);

    GpuU256 B = fq_sub(fq_mont_mul(fq_mont_sqr(u2), u2), one);
    GpuU256 A = fq_sub(fq_mont_mul(fq_mont_sqr(u3), u3), one);
    GpuU256 s2 = fq_mont_sqr(s);
    GpuU256 D = fq_sub(A, fq_mont_mul(s2, B));
    GpuU256 Nv = fq_sub(fq_mont_mul(fq_sub(fq_dbl(s), s2), B), A);
    GpuU256 Rn = fq_dbl(fq_dbl(fq_mont_mul(fq_mont_mul(s, fq_sub(one, s)), fq_sub(fq_mont_mul(s, B), A))));
    GpuU256 M = fq_mont_mul(fq_mont_sqr(Rn), fq_sub(fq_mont_sqr(D), Rn));

    GpuU256 inv_D = fq_mont_mul(dm_inv, M);
    GpuU256 inv_M = fq_mont_mul(dm_inv, D);

    GpuU256 three = fq_add(fq_dbl(one), one);
    GpuU256 t_tilde;
    if (!fq_sixth_root(fq_mont_mul(three, inv_M), t_tilde)) {
        GpuG1Affine bad;
        bad.x = fq_zero();
        bad.y = fq_zero();
        bad.infinity = 2u;
        bad._pad = 0u;
        dst[0] = bad;
        dst[1] = bad;
        dst[2] = bad;
        return;
    }

    GpuU256 t0 = fq_mont_mul(t_tilde, D);
    GpuU256 t1 = fq_mont_mul(t0, fq_load_const(FQ_ZETA6_1));
    GpuU256 t2 = fq_mont_mul(t0, fq_load_const(FQ_ZETA6_2));
    GpuU256 cands[6] = { t0, t1, t2, fq_neg(t0), fq_neg(t1), fq_neg(t2) };
    GpuU256 cands_c[6];
    for (uint m = 0u; m < 6u; ++m) {
        cands_c[m] = fq_from_mont(cands[m]);
    }
    GpuU256 t = t0;
    for (uint m = 0u; m < 6u; ++m) {
        uint rank = 0u;
        for (uint j = 0u; j < 6u; ++j) {
            if (j != m && fq_lt_canon(cands_c[j], cands_c[m])) {
                rank += 1u;
            }
        }
        if (rank == want_rank) {
            t = cands[m];
            break;
        }
    }

    GpuU256 r = fq_mont_mul(Rn, fq_mont_sqr(inv_D));
    GpuU256 x1 = fq_mont_mul(r, fq_mont_sqr(t));
    GpuU256 y1 = fq_mont_mul(x1, t);
    GpuU256 v2 = fq_mont_mul(Nv, inv_D);
    GpuU256 v3 = fq_add(one, fq_mont_mul(s, fq_sub(v2, one)));

    GpuG1Affine p1;
    p1.x = x1;
    p1.y = y1;
    p1.infinity = 0u;
    p1._pad = 0u;

    GpuG1Affine p2;
    p2.x = fq_mont_mul(u2, x1);
    p2.y = fq_mont_mul(v2, y1);
    p2.infinity = 0u;
    p2._pad = 0u;

    GpuG1Affine p3;
    p3.x = fq_mont_mul(u3, x1);
    p3.y = fq_mont_mul(v3, y1);
    p3.infinity = 0u;
    p3._pad = 0u;

    dst[0] = p1;
    dst[1] = p2;
    dst[2] = p3;
}

// ============================================================================
// On-GPU 16-bit Signed Booth G1 Fixed-Base Encoder (16 windows vs 26)
// ============================================================================

kernel void batch_enc1_proj_16(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG1Affine* table [[buffer(1)]],
    device GpuG1Proj* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    GpuU256 s = scalars[gid];
    GpuG1Proj acc = g1_proj_zero();
    uint carry = 0u;
    for (uint i = 0u; i < 16u; ++i) {
        // Window i is at bit 16*i: lies inside uint limb (i >> 1), shift (i & 1) * 16.
        uint limb_idx = i >> 1u;
        uint u_i = ((i & 1u) == 0u) ? (s.limbs[limb_idx] & 0xffffu) : (s.limbs[limb_idx] >> 16u);
        uint val = u_i + carry;
        if (val > 32768u) {
            uint mag = 65536u - val;
            carry = 1u;
            if (mag != 0u) {
                GpuG1Affine pt = table[i * 32768u + (mag - 1u)];
                pt.y = fq_neg(pt.y);
                acc = g1_madd(acc, pt);
            }
        } else {
            carry = 0u;
            if (val != 0u) {
                GpuG1Affine pt = table[i * 32768u + (val - 1u)];
                acc = g1_madd(acc, pt);
            }
        }
    }
    out[gid] = acc;
}

// ============================================================================
// On-GPU Batch G2 Compressed Point Decompression (y^2 = x^3 + 3/(9+u) in Fq2)
// ============================================================================

inline bool fq2_sqrt(GpuFq2 a, thread GpuFq2& out) {
    if (fq_is_zero(a.c1)) {
        GpuU256 r = fq_sqrt(a.c0);
        if (fq_eq(fq_mont_sqr(r), a.c0)) {
            out.c0 = r;
            out.c1 = fq_zero();
            return true;
        }
        GpuU256 neg_c0 = fq_neg(a.c0);
        GpuU256 ri = fq_sqrt(neg_c0);
        if (fq_eq(fq_mont_sqr(ri), neg_c0)) {
            out.c0 = fq_zero();
            out.c1 = ri;
            return true;
        }
        return false;
    }

    // Norm N = a0^2 + a1^2; delta = sqrt(N) in Fq
    GpuU256 norm = fq_add(fq_mont_sqr(a.c0), fq_mont_sqr(a.c1));
    GpuU256 delta = fq_sqrt(norm);
    if (!fq_eq(fq_mont_sqr(delta), norm)) {
        return false;
    }

    GpuU256 inv2 = fq_load_const(FQ_INV2);
    GpuU256 t0 = fq_mont_mul(fq_add(a.c0, delta), inv2);
    GpuU256 x = fq_sqrt(t0);
    if (!fq_eq(fq_mont_sqr(x), t0)) {
        t0 = fq_mont_mul(fq_sub(a.c0, delta), inv2);
        x = fq_sqrt(t0);
        if (!fq_eq(fq_mont_sqr(x), t0)) {
            return false;
        }
    }
    if (fq_is_zero(x)) {
        return false;
    }
    GpuU256 y = fq_mont_mul(a.c1, fq_inv(fq_dbl(x)));
    out.c0 = x;
    out.c1 = y;
    return fq2_eq(fq2_sqr(out), a);
}

// Decompresses `count` 64-byte arkworks compressed BN254 G2 points into GpuG2Affine.
// Sets `infinity = 0` for valid finite points, `1` for infinity, `2` for invalid/off-curve.
kernel void g2_decompress_batch(
    device const uchar* in_bytes [[buffer(0)]],
    device GpuG2Affine* out_pts [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    device const uchar* src = in_bytes + gid * 64u;
    uchar top = src[63];
    bool is_inf = (top & 0x40u) != 0u;
    bool y_neg = (top & 0x80u) != 0u;

    GpuU256 x0_c = read_u256_le_bytes(src);
    GpuU256 x1_c = read_u256_le_bytes(src + 32u);
    x1_c.limbs[7] &= 0x3fffffffu;

    GpuG2Affine out;
    if (is_inf) {
        out.x = fq2_zero();
        out.y = fq2_zero();
        out.infinity = (!fq_is_zero(x0_c) || !fq_is_zero(x1_c) || y_neg) ? 2u : 1u;
        out._pad = 0u;
        out_pts[gid] = out;
        return;
    }

    if (fq_geq_p(x0_c) || fq_geq_p(x1_c)) {
        out.x = fq2_zero();
        out.y = fq2_zero();
        out.infinity = 2u;
        out._pad = 0u;
        out_pts[gid] = out;
        return;
    }

    GpuFq2 x_mont;
    x_mont.c0 = fq_to_mont(x0_c);
    x_mont.c1 = fq_to_mont(x1_c);

    GpuFq2 b_twist;
    b_twist.c0 = fq_load_const(FQ_TWIST_B0);
    b_twist.c1 = fq_load_const(FQ_TWIST_B1);

    GpuFq2 rhs = fq2_add(fq2_mul(fq2_sqr(x_mont), x_mont), b_twist);
    GpuFq2 y_mont;
    if (!fq2_sqrt(rhs, y_mont)) {
        out.x = fq2_zero();
        out.y = fq2_zero();
        out.infinity = 2u;
        out._pad = 0u;
        out_pts[gid] = out;
        return;
    }

    GpuU256 y0_c = fq_from_mont(y_mont.c0);
    GpuU256 y1_c = fq_from_mont(y_mont.c1);
    bool got_neg = fq_is_zero(y1_c) ? fq_gt_half_p(y0_c) : fq_gt_half_p(y1_c);
    if (got_neg != y_neg) {
        y_mont = fq2_neg(y_mont);
    }

    out.x = x_mont;
    out.y = y_mont;
    out.infinity = 0u;
    out._pad = 0u;
    out_pts[gid] = out;
}

// ============================================================================
// On-GPU 14-bit Signed Booth G2 Fixed-Base Encoder (19 windows vs 26)
// ============================================================================

kernel void batch_enc2_proj_14(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG2Affine* table [[buffer(1)]],
    device GpuG2Proj* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    GpuU256 s = scalars[gid];
    GpuG2Proj acc = g2_proj_zero();
    uint carry = 0u;
    for (uint i = 0u; i < 19u; ++i) {
        uint bit = i * 14u;
        uint limb_idx = bit / 32u;
        uint bit_in_limb = bit % 32u;
        uint lo = s.limbs[limb_idx] >> bit_in_limb;
        uint hi = (bit_in_limb + 14u > 32u && limb_idx < 7u)
            ? (s.limbs[limb_idx + 1u] << (32u - bit_in_limb))
            : 0u;
        uint u_i = (lo | hi) & 16383u;
        uint val = u_i + carry;
        if (val > 8192u) {
            uint mag = 16384u - val;
            carry = 1u;
            if (mag != 0u) {
                GpuG2Affine pt = table[i * 8192u + (mag - 1u)];
                pt.y = fq2_neg(pt.y);
                acc = g2_madd(acc, pt);
            }
        } else {
            carry = 0u;
            if (val != 0u) {
                GpuG2Affine pt = table[i * 8192u + (val - 1u)];
                acc = g2_madd(acc, pt);
            }
        }
    }
    out[gid] = acc;
}

// ============================================================================
// Koshelev G2 64-Byte Sixth-Root Compression & Decompression ([Kos21])
// + On-GPU Koshelev 3xG1 & G2 Compression from Projective
// ============================================================================

inline GpuU256 fq_mul9(GpuU256 a) {
    return fq_add(fq_dbl(fq_dbl(fq_dbl(a))), a);
}

inline GpuU256 fq_mul18(GpuU256 a) {
    return fq_dbl(fq_mul9(a));
}

inline uint fq_sixth_root_rank(GpuU256 t_mont) {
    GpuU256 t1 = fq_mont_mul(t_mont, fq_load_const(FQ_ZETA6_1));
    GpuU256 t2 = fq_mont_mul(t_mont, fq_load_const(FQ_ZETA6_2));
    GpuU256 cands[5] = { t1, t2, fq_neg(t_mont), fq_neg(t1), fq_neg(t2) };
    GpuU256 t_c = fq_from_mont(t_mont);
    uint rank = 0u;
    for (uint m = 0u; m < 5u; ++m) {
        if (fq_lt_canon(fq_from_mont(cands[m]), t_c)) {
            rank += 1u;
        }
    }
    return rank;
}

inline GpuG2Affine decompress_single_g2_inline(device const uchar* src) {
    uchar top = src[63];
    bool is_inf = (top & 0x40u) != 0u;
    bool y_neg = (top & 0x80u) != 0u;
    GpuU256 x0_c = read_u256_le_bytes(src);
    GpuU256 x1_c = read_u256_le_bytes(src + 32u);
    x1_c.limbs[7] &= 0x3fffffffu;

    GpuG2Affine out;
    if (is_inf) {
        out.x = fq2_zero();
        out.y = fq2_zero();
        out.infinity = (!fq_is_zero(x0_c) || !fq_is_zero(x1_c) || y_neg) ? 2u : 1u;
        out._pad = 0u;
        return out;
    }
    if (fq_geq_p(x0_c) || fq_geq_p(x1_c)) {
        out.x = fq2_zero();
        out.y = fq2_zero();
        out.infinity = 2u;
        out._pad = 0u;
        return out;
    }
    GpuFq2 x_mont;
    x_mont.c0 = fq_to_mont(x0_c);
    x_mont.c1 = fq_to_mont(x1_c);
    GpuFq2 b_twist;
    b_twist.c0 = fq_load_const(FQ_TWIST_B0);
    b_twist.c1 = fq_load_const(FQ_TWIST_B1);
    GpuFq2 rhs = fq2_add(fq2_mul(fq2_sqr(x_mont), x_mont), b_twist);
    GpuFq2 y_mont;
    if (!fq2_sqrt(rhs, y_mont)) {
        out.x = fq2_zero();
        out.y = fq2_zero();
        out.infinity = 2u;
        out._pad = 0u;
        return out;
    }
    GpuU256 y0_c = fq_from_mont(y_mont.c0);
    GpuU256 y1_c = fq_from_mont(y_mont.c1);
    bool got_neg = fq_is_zero(y1_c) ? fq_gt_half_p(y0_c) : fq_gt_half_p(y1_c);
    if (got_neg != y_neg) {
        y_mont = fq2_neg(y_mont);
    }
    out.x = x_mont;
    out.y = y_mont;
    out.infinity = 0u;
    out._pad = 0u;
    return out;
}

inline void write_g1_compressed_inline(GpuG1Affine p, device uchar* dst) {
    if (p.infinity != 0u) {
        for (uint b = 0u; b < 31u; ++b) dst[b] = 0u;
        dst[31] = 0x40u;
    } else {
        GpuU256 x_c = fq_from_mont(p.x);
        GpuU256 y_c = fq_from_mont(p.y);
        write_u256_le_bytes(x_c, dst);
        if (fq_gt_half_p(y_c)) {
            dst[31] |= 0x80u;
        }
    }
}

inline void write_g2_compressed_inline(GpuG2Affine p, device uchar* dst) {
    if (p.infinity != 0u) {
        for (uint b = 0u; b < 63u; ++b) dst[b] = 0u;
        dst[63] = 0x40u;
    } else {
        GpuU256 x0 = fq_from_mont(p.x.c0);
        GpuU256 x1 = fq_from_mont(p.x.c1);
        GpuU256 y0 = fq_from_mont(p.y.c0);
        GpuU256 y1 = fq_from_mont(p.y.c1);
        write_u256_le_bytes(x0, dst);
        write_u256_le_bytes(x1, dst + 32u);
        bool y_neg = fq_is_zero(y1) ? fq_gt_half_p(y0) : fq_gt_half_p(y1);
        if (y_neg) {
            dst[63] |= 0x80u;
        }
    }
}

// Pass 1 (Koshelev G2 Decompress): Compute D = B1 * M for each 64-byte Koshelev G2 record.
kernel void g2_koshelev_prep_d(
    device const uchar* in_records [[buffer(0)]],
    device GpuU256* d_buf [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    device const uchar* rec = in_records + gid * 64u;
    if ((rec[31] & 0x80u) == 0u) {
        d_buf[gid] = fq_zero();
        return;
    }
    GpuU256 alpha_c = read_u256_le_bytes(rec);
    alpha_c.limbs[7] &= 0x3fffffffu;
    GpuU256 beta_c = read_u256_le_bytes(rec + 32u);
    beta_c.limbs[7] &= 0x3fffffffu;
    if (fq_geq_p(alpha_c) || fq_geq_p(beta_c)) {
        d_buf[gid] = fq_zero();
        return;
    }
    GpuU256 one = fq_one();
    GpuU256 three = fq_add(fq_dbl(one), one);
    GpuU256 alpha = fq_to_mont(alpha_c);
    GpuU256 beta = fq_to_mont(beta_c);

    GpuU256 omb2 = fq_sub(one, fq_mont_sqr(beta));
    GpuU256 A0 = fq_sub(fq_mul9(omb2), fq_dbl(beta));
    GpuU256 A1 = fq_add(omb2, fq_mul18(beta));
    GpuU256 a2 = fq_mont_sqr(alpha);
    GpuU256 c0 = fq_sub(one, fq_add(fq_dbl(a2), a2));
    GpuU256 c1 = fq_mont_mul(alpha, fq_sub(three, a2));
    GpuU256 B0 = fq_sub(fq_mul9(c0), c1);
    GpuU256 B1 = fq_add(c0, fq_mul9(c1));
    GpuU256 diff = fq_sub(fq_mont_mul(A0, B1), fq_mont_mul(A1, B0));
    GpuU256 B1_3 = fq_mont_mul(fq_mont_sqr(B1), B1);
    GpuU256 M = fq_mont_mul(fq_mont_mul(fq_mont_sqr(A1), diff), B1_3);
    d_buf[gid] = fq_mont_mul(B1, M);
}

// Pass 3 (Koshelev G2 Decompress): Full-occupancy 1-thread-per-point Koshelev G2 decompression.
kernel void g2_koshelev_decompress_batch(
    device const uchar* in_records [[buffer(0)]],
    device const GpuU256* d_inv_buf [[buffer(1)]],
    device GpuG2Affine* out_pts [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    device const uchar* rec = in_records + gid * 64u;
    if ((rec[31] & 0x80u) == 0u) {
        out_pts[gid] = decompress_single_g2_inline(rec);
        return;
    }

    uint want_rank = uint((rec[31] >> 6u) & 1u) | (uint((rec[63] >> 6u) & 3u) << 1u);
    GpuU256 d_inv = d_inv_buf[gid];
    if (want_rank >= 6u || fq_is_zero(d_inv)) {
        GpuG2Affine bad;
        bad.x = fq2_zero();
        bad.y = fq2_zero();
        bad.infinity = 2u;
        bad._pad = 0u;
        out_pts[gid] = bad;
        return;
    }

    GpuU256 alpha_c = read_u256_le_bytes(rec);
    alpha_c.limbs[7] &= 0x3fffffffu;
    GpuU256 beta_c = read_u256_le_bytes(rec + 32u);
    beta_c.limbs[7] &= 0x3fffffffu;
    if (fq_geq_p(alpha_c) || fq_geq_p(beta_c)) {
        GpuG2Affine bad;
        bad.x = fq2_zero();
        bad.y = fq2_zero();
        bad.infinity = 2u;
        bad._pad = 0u;
        out_pts[gid] = bad;
        return;
    }

    GpuU256 one = fq_one();
    GpuU256 three = fq_add(fq_dbl(one), one);
    GpuU256 alpha = fq_to_mont(alpha_c);
    GpuU256 beta = fq_to_mont(beta_c);

    GpuU256 omb2 = fq_sub(one, fq_mont_sqr(beta));
    GpuU256 A0 = fq_sub(fq_mul9(omb2), fq_dbl(beta));
    GpuU256 A1 = fq_add(omb2, fq_mul18(beta));
    GpuU256 a2 = fq_mont_sqr(alpha);
    GpuU256 c0 = fq_sub(one, fq_add(fq_dbl(a2), a2));
    GpuU256 c1 = fq_mont_mul(alpha, fq_sub(three, a2));
    GpuU256 B0 = fq_sub(fq_mul9(c0), c1);
    GpuU256 B1 = fq_add(c0, fq_mul9(c1));
    GpuU256 diff = fq_sub(fq_mont_mul(A0, B1), fq_mont_mul(A1, B0));
    GpuU256 B1_3 = fq_mont_mul(fq_mont_sqr(B1), B1);
    GpuU256 M = fq_mont_mul(fq_mont_mul(fq_mont_sqr(A1), diff), B1_3);

    GpuU256 inv_B1 = fq_mont_mul(d_inv, M);
    GpuU256 inv_M = fq_mont_mul(d_inv, B1);

    GpuU256 t_tilde;
    if (!fq_sixth_root(fq_mont_mul(three, inv_M), t_tilde)) {
        GpuG2Affine bad;
        bad.x = fq2_zero();
        bad.y = fq2_zero();
        bad.infinity = 2u;
        bad._pad = 0u;
        out_pts[gid] = bad;
        return;
    }

    GpuU256 t0 = fq_mont_mul(t_tilde, B1);
    GpuU256 t1 = fq_mont_mul(t0, fq_load_const(FQ_ZETA6_1));
    GpuU256 t2 = fq_mont_mul(t0, fq_load_const(FQ_ZETA6_2));
    GpuU256 cands[6] = { t0, t1, t2, fq_neg(t0), fq_neg(t1), fq_neg(t2) };
    GpuU256 cands_c[6];
    for (uint m = 0u; m < 6u; ++m) {
        cands_c[m] = fq_from_mont(cands[m]);
    }
    GpuU256 t = t0;
    for (uint m = 0u; m < 6u; ++m) {
        uint rank = 0u;
        for (uint j = 0u; j < 6u; ++j) {
            if (j != m && fq_lt_canon(cands_c[j], cands_c[m])) {
                rank += 1u;
            }
        }
        if (rank == want_rank) {
            t = cands[m];
            break;
        }
    }

    GpuU256 r2 = fq_mont_mul(A1, inv_B1);
    GpuU256 x0 = fq_mont_mul(r2, fq_mont_sqr(t));
    GpuU256 y0 = fq_mont_mul(x0, t);

    GpuG2Affine out;
    out.x.c0 = x0;
    out.x.c1 = fq_mont_mul(alpha, x0);
    out.y.c0 = y0;
    out.y.c1 = fq_mont_mul(beta, y0);
    out.infinity = 0u;
    out._pad = 0u;
    out_pts[gid] = out;
}

// Normalize GpuG1Proj -> GpuG1Affine in chunks of 64 (1 fq_inv per 64 points).
kernel void g1_proj_to_affine_chunk(
    device const GpuG1Proj* pts [[buffer(0)]],
    device GpuG1Affine* out_aff [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint CHUNK = 64u;
    uint start = gid * CHUNK;
    if (start >= count) return;
    uint len = min(CHUNK, count - start);

    GpuU256 prefix[CHUNK];
    GpuU256 prod = fq_one();
    for (uint i = 0u; i < len; ++i) {
        prefix[i] = prod;
        GpuU256 z = pts[start + i].z;
        if (!fq_is_zero(z)) {
            prod = fq_mont_mul(prod, z);
        }
    }
    GpuU256 inv = fq_inv(prod);
    for (int i = int(len) - 1; i >= 0; --i) {
        uint idx = start + uint(i);
        GpuG1Proj p = pts[idx];
        GpuG1Affine a;
        if (fq_is_zero(p.z)) {
            a.x = fq_zero();
            a.y = fq_zero();
            a.infinity = 1u;
        } else {
            GpuU256 z_inv = fq_mont_mul(inv, prefix[i]);
            inv = fq_mont_mul(inv, p.z);
            GpuU256 z2 = fq_mont_sqr(z_inv);
            a.x = fq_mont_mul(p.x, z2);
            a.y = fq_mont_mul(p.y, fq_mont_mul(z2, z_inv));
            a.infinity = 0u;
        }
        a._pad = 0u;
        out_aff[idx] = a;
    }
}

// Prepare [x1, y2 - y1] per G1 triple for Koshelev on-GPU compression.
kernel void g1_koshelev_comp_prep(
    device const GpuG1Affine* pts [[buffer(0)]],
    device GpuU256* inv_buf [[buffer(1)]],
    constant uint& num_records [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_records) return;
    GpuG1Affine p1 = pts[gid * 3u];
    GpuG1Affine p2 = pts[gid * 3u + 1u];
    GpuG1Affine p3 = pts[gid * 3u + 2u];
    if (p1.infinity != 0u || p2.infinity != 0u || p3.infinity != 0u) {
        inv_buf[gid * 2u] = fq_zero();
        inv_buf[gid * 2u + 1u] = fq_zero();
        return;
    }
    GpuU256 dy21 = fq_sub(p2.y, p1.y);
    if (fq_is_zero(p1.x) || fq_is_zero(p1.y) || fq_is_zero(dy21)) {
        inv_buf[gid * 2u] = fq_zero();
        inv_buf[gid * 2u + 1u] = fq_zero();
        return;
    }
    inv_buf[gid * 2u] = p1.x;
    inv_buf[gid * 2u + 1u] = dy21;
}

// Encode 96-byte Koshelev G1 triples directly on GPU (with self-framing fallback).
kernel void g1_koshelev_comp_encode(
    device const GpuG1Affine* pts [[buffer(0)]],
    device const GpuU256* inv_buf [[buffer(1)]],
    device uchar* out_records [[buffer(2)]],
    constant uint& num_records [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_records) return;
    device uchar* rec = out_records + gid * 96u;
    GpuG1Affine p1 = pts[gid * 3u];
    GpuG1Affine p2 = pts[gid * 3u + 1u];
    GpuG1Affine p3 = pts[gid * 3u + 2u];
    GpuU256 inv_x1 = inv_buf[gid * 2u];
    GpuU256 inv_dy21 = inv_buf[gid * 2u + 1u];

    if (fq_is_zero(inv_x1) || fq_is_zero(inv_dy21)) {
        write_g1_compressed_inline(p1, rec);
        write_g1_compressed_inline(p2, rec + 32u);
        write_g1_compressed_inline(p3, rec + 64u);
        return;
    }

    GpuU256 one = fq_one();
    GpuU256 u2 = fq_mont_mul(p2.x, inv_x1);
    GpuU256 u3 = fq_mont_mul(p3.x, inv_x1);
    GpuU256 s = fq_mont_mul(fq_sub(p3.y, p1.y), inv_dy21);

    GpuU256 B = fq_sub(fq_mont_mul(fq_mont_sqr(u2), u2), one);
    GpuU256 A = fq_sub(fq_mont_mul(fq_mont_sqr(u3), u3), one);
    GpuU256 s2 = fq_mont_sqr(s);
    GpuU256 D = fq_sub(A, fq_mont_mul(s2, B));
    GpuU256 Rn = fq_dbl(fq_dbl(fq_mont_mul(fq_mont_mul(s, fq_sub(one, s)), fq_sub(fq_mont_mul(s, B), A))));
    GpuU256 M = fq_mont_mul(fq_mont_sqr(Rn), fq_sub(fq_mont_sqr(D), Rn));
    if (fq_is_zero(D) || fq_is_zero(M)) {
        write_g1_compressed_inline(p1, rec);
        write_g1_compressed_inline(p2, rec + 32u);
        write_g1_compressed_inline(p3, rec + 64u);
        return;
    }

    uint k = fq_sixth_root_rank(fq_mont_mul(p1.y, inv_x1));
    write_u256_le_bytes(fq_from_mont(u2), rec);
    write_u256_le_bytes(fq_from_mont(u3), rec + 32u);
    write_u256_le_bytes(fq_from_mont(s), rec + 64u);
    rec[31] |= 0xc0u;
    rec[63] |= uchar((k & 3u) << 6u);
    rec[95] |= uchar(((k >> 2u) & 1u) << 6u);
}

// Normalize GpuG2Proj -> GpuG2Affine in chunks of 32 (1 fq2_inv per 32 points).
kernel void g2_proj_to_affine_chunk(
    device const GpuG2Proj* pts [[buffer(0)]],
    device GpuG2Affine* out_aff [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint CHUNK = 32u;
    uint start = gid * CHUNK;
    if (start >= count) return;
    uint len = min(CHUNK, count - start);

    GpuFq2 prefix[CHUNK];
    GpuFq2 prod = fq2_one();
    for (uint i = 0u; i < len; ++i) {
        prefix[i] = prod;
        GpuFq2 z = pts[start + i].z;
        if (!fq2_is_zero(z)) {
            prod = fq2_mul(prod, z);
        }
    }
    GpuFq2 inv = fq2_inv(prod);
    for (int i = int(len) - 1; i >= 0; --i) {
        uint idx = start + uint(i);
        GpuG2Proj p = pts[idx];
        GpuG2Affine a;
        if (fq2_is_zero(p.z)) {
            a.x = fq2_zero();
            a.y = fq2_zero();
            a.infinity = 1u;
        } else {
            GpuFq2 z_inv = fq2_mul(inv, prefix[i]);
            inv = fq2_mul(inv, p.z);
            GpuFq2 z2 = fq2_sqr(z_inv);
            a.x = fq2_mul(p.x, z2);
            a.y = fq2_mul(p.y, fq2_mul(z2, z_inv));
            a.infinity = 0u;
        }
        a._pad = 0u;
        out_aff[idx] = a;
    }
}

// Prepare [x0, y0] per G2 point for Koshelev on-GPU compression.
kernel void g2_koshelev_comp_prep(
    device const GpuG2Affine* pts [[buffer(0)]],
    device GpuU256* inv_buf [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    GpuG2Affine p = pts[gid];
    if (p.infinity != 0u || fq_is_zero(p.x.c0) || fq_is_zero(p.y.c0)) {
        inv_buf[gid * 2u] = fq_zero();
        inv_buf[gid * 2u + 1u] = fq_zero();
        return;
    }
    inv_buf[gid * 2u] = p.x.c0;
    inv_buf[gid * 2u + 1u] = p.y.c0;
}

// Encode 64-byte Koshelev G2 records directly on GPU (with self-framing fallback).
kernel void g2_koshelev_comp_encode(
    device const GpuG2Affine* pts [[buffer(0)]],
    device const GpuU256* inv_buf [[buffer(1)]],
    device uchar* out_records [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    device uchar* rec = out_records + gid * 64u;
    GpuG2Affine p = pts[gid];
    GpuU256 inv_x0 = inv_buf[gid * 2u];
    GpuU256 inv_y0 = inv_buf[gid * 2u + 1u];

    if (fq_is_zero(inv_x0) || fq_is_zero(inv_y0)) {
        write_g2_compressed_inline(p, rec);
        return;
    }

    GpuU256 one = fq_one();
    GpuU256 three = fq_add(fq_dbl(one), one);
    GpuU256 alpha = fq_mont_mul(p.x.c1, inv_x0);
    GpuU256 beta = fq_mont_mul(p.y.c1, inv_y0);

    GpuU256 omb2 = fq_sub(one, fq_mont_sqr(beta));
    GpuU256 A0 = fq_sub(fq_mul9(omb2), fq_dbl(beta));
    GpuU256 A1 = fq_add(omb2, fq_mul18(beta));
    GpuU256 a2 = fq_mont_sqr(alpha);
    GpuU256 c0 = fq_sub(one, fq_add(fq_dbl(a2), a2));
    GpuU256 c1 = fq_mont_mul(alpha, fq_sub(three, a2));
    GpuU256 B0 = fq_sub(fq_mul9(c0), c1);
    GpuU256 B1 = fq_add(c0, fq_mul9(c1));
    GpuU256 diff = fq_sub(fq_mont_mul(A0, B1), fq_mont_mul(A1, B0));
    GpuU256 B1_3 = fq_mont_mul(fq_mont_sqr(B1), B1);
    GpuU256 M = fq_mont_mul(fq_mont_mul(fq_mont_sqr(A1), diff), B1_3);
    GpuU256 D = fq_mont_mul(B1, M);
    if (fq_is_zero(D)) {
        write_g2_compressed_inline(p, rec);
        return;
    }

    uint k = fq_sixth_root_rank(fq_mont_mul(p.y.c0, inv_x0));
    write_u256_le_bytes(fq_from_mont(alpha), rec);
    write_u256_le_bytes(fq_from_mont(beta), rec + 32u);
    rec[31] |= uchar(0x80u | ((k & 1u) << 6u));
    rec[63] |= uchar(((k >> 1u) & 3u) << 6u);
}

// ============================================================================
// True Batched-Affine 16-bit Signed Booth G1 Fixed-Base on Metal GPU
// (2 muls + 1 sqr per window + shared 32-way Montgomery batch inversion)
// ============================================================================

inline void booth16_digit(
    GpuU256 s,
    uint w,
    uchar carry_in,
    thread uint& mag_out,
    thread bool& neg_out,
    thread uchar& carry_out
) {
    uint limb_idx = w >> 1u;
    uint u_i = ((w & 1u) == 0u) ? (s.limbs[limb_idx] & 0xffffu) : (s.limbs[limb_idx] >> 16u);
    uint val = u_i + uint(carry_in);
    if (val > 32768u) {
        mag_out = 65536u - val;
        neg_out = true;
        carry_out = 1u;
    } else {
        mag_out = val;
        neg_out = false;
        carry_out = 0u;
    }
}

kernel void g1_enc16_aff_init(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG1Affine* table [[buffer(1)]],
    device GpuG1Affine* acc [[buffer(2)]],
    device uchar* carries [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uint mag;
    bool neg;
    uchar carry_out;
    booth16_digit(scalars[gid], 0u, 0u, mag, neg, carry_out);
    carries[gid] = carry_out;
    if (mag == 0u) {
        GpuG1Affine inf;
        inf.x = fq_zero();
        inf.y = fq_zero();
        inf.infinity = 1u;
        inf._pad = 0u;
        acc[gid] = inf;
    } else {
        GpuG1Affine pt = table[mag - 1u];
        if (neg) {
            pt.y = fq_neg(pt.y);
        }
        pt.infinity = 0u;
        pt._pad = 0u;
        acc[gid] = pt;
    }
}

kernel void g1_enc16_aff_prep_dx(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG1Affine* table [[buffer(1)]],
    device const GpuG1Affine* acc [[buffer(2)]],
    device const uchar* carries [[buffer(3)]],
    device GpuU256* dx_buf [[buffer(4)]],
    constant uint2& params [[buffer(5)]], // x = window, y = count
    uint gid [[thread_position_in_grid]]
) {
    uint w = params.x;
    uint count = params.y;
    if (gid >= count) return;
    uint mag;
    bool neg;
    uchar carry_out;
    booth16_digit(scalars[gid], w, carries[gid], mag, neg, carry_out);
    if (mag == 0u) {
        dx_buf[gid] = fq_zero();
        return;
    }
    GpuG1Affine p = acc[gid];
    if (p.infinity != 0u) {
        dx_buf[gid] = fq_zero();
        return;
    }
    GpuG1Affine q = table[w * 32768u + (mag - 1u)];
    if (neg) {
        q.y = fq_neg(q.y);
    }
    if (fq_eq(p.x, q.x)) {
        if (fq_eq(p.y, q.y)) {
            dx_buf[gid] = fq_dbl(p.y);
        } else {
            dx_buf[gid] = fq_zero();
        }
    } else {
        dx_buf[gid] = fq_sub(q.x, p.x);
    }
}

kernel void g1_enc16_aff_add(
    device const GpuU256* scalars [[buffer(0)]],
    device const GpuG1Affine* table [[buffer(1)]],
    device GpuG1Affine* acc [[buffer(2)]],
    device uchar* carries [[buffer(3)]],
    device const GpuU256* dx_inv_buf [[buffer(4)]],
    constant uint2& params [[buffer(5)]], // x = window, y = count
    uint gid [[thread_position_in_grid]]
) {
    uint w = params.x;
    uint count = params.y;
    if (gid >= count) return;
    uint mag;
    bool neg;
    uchar carry_out;
    booth16_digit(scalars[gid], w, carries[gid], mag, neg, carry_out);
    carries[gid] = carry_out;
    if (mag == 0u) return;

    GpuG1Affine q = table[w * 32768u + (mag - 1u)];
    if (neg) {
        q.y = fq_neg(q.y);
    }
    q.infinity = 0u;
    q._pad = 0u;

    GpuG1Affine p = acc[gid];
    if (p.infinity != 0u) {
        acc[gid] = q;
        return;
    }

    GpuU256 inv = dx_inv_buf[gid];
    if (fq_eq(p.x, q.x)) {
        if (!fq_eq(p.y, q.y) || fq_is_zero(inv)) {
            GpuG1Affine inf;
            inf.x = fq_zero();
            inf.y = fq_zero();
            inf.infinity = 1u;
            inf._pad = 0u;
            acc[gid] = inf;
            return;
        }
        GpuU256 x2 = fq_mont_sqr(p.x);
        GpuU256 num = fq_add(fq_dbl(x2), x2);
        GpuU256 lam = fq_mont_mul(num, inv);
        GpuU256 x3 = fq_sub(fq_mont_sqr(lam), fq_dbl(p.x));
        GpuU256 y3 = fq_sub(fq_mont_mul(lam, fq_sub(p.x, x3)), p.y);
        GpuG1Affine res;
        res.x = x3;
        res.y = y3;
        res.infinity = 0u;
        res._pad = 0u;
        acc[gid] = res;
        return;
    }

    GpuU256 lam = fq_mont_mul(fq_sub(q.y, p.y), inv);
    GpuU256 x3 = fq_sub(fq_sub(fq_mont_sqr(lam), p.x), q.x);
    GpuU256 y3 = fq_sub(fq_mont_mul(lam, fq_sub(p.x, x3)), p.y);
    GpuG1Affine res;
    res.x = x3;
    res.y = y3;
    res.infinity = 0u;
    res._pad = 0u;
    acc[gid] = res;
}

kernel void g1_affine_compress_batch(
    device const GpuG1Affine* pts [[buffer(0)]],
    device uchar* out_bytes [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    write_g1_compressed_inline(pts[gid], out_bytes + gid * 32u);
}
