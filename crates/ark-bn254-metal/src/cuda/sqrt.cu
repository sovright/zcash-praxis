
// ---- Square roots for point decompression ----
// consts: [0] = G1 b, [1..2] = G2 twist b (c0, c1), [3] = 1/2 (all Montgomery),
//         [4] = (p+1)/4, [5] = (p-3)/4 (plain integers).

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
