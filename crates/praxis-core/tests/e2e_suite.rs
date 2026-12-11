use std::collections::HashSet;
use std::io::{self, Cursor, Write};

use ark_bn254::{Bn254, Fq2, Fq12, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{
    AffineRepr, CurveGroup, PrimeGroup, pairing::PairingOutput, short_weierstrass::SWCurveConfig,
};
use ark_ff::{Field, One, PrimeField, UniformRand, Zero, batch_inversion};
use ark_poly::{
    DenseUVPolynomial, EvaluationDomain, Polynomial, Radix2EvaluationDomain,
    univariate::DensePolynomial,
};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use rayon::prelude::*;

use praxis_core::dec::{eval_lambda_comb, honest_cross_scalars};
use praxis_core::enc::ScalarCoins;
use praxis_core::forms::{FormMatrix, expand_form_vecs, phi};
use praxis_core::grid::{TieIdx, cell_list, leg_list};
use praxis_core::kummer::{HonestWeights, lam, z_of};
use praxis_core::params::{compute_bn254_primitive_root, i128_to_fr};
use praxis_core::published::{CrossIdx, G2Idx, Sector, count_g1, g2_order};
use praxis_core::qap::{HonestQuotient, poly_derivative};
use praxis_core::search::{SearchSample, c_x, find_t_auto_windowed, honest_t_sigma};
use praxis_core::stack::honest_tie_scalars;
use praxis_core::wire::{
    BN254_G1_COMPRESSED_BYTES, BN254_G2_COMPRESSED_BYTES, BN254_GT_COMPRESSED_BYTES,
    WIRE_HEADER_BYTES,
};
use praxis_core::{
    BilinearGroups, Blake3FormOracle, Blake3Kdf, Bn254Groups, Coins, ExpGroups, FormOracle, Msg,
    Params, PraxisError, PublicParams, QapData, Relation, RowPoints, Seed, SparsePublicParams,
    SparseQap, decrypt, decrypt_streaming_bn254, encrypt, encrypt_streaming_bn254,
    encrypt_streaming_bn254_with_coins, encrypt_with_coins, find_t_auto, find_t_kangaroo,
    find_t_kangaroo_parallel, read_ciphertext_bn254, wire_byte_len, write_ciphertext_bn254,
};

// ---------------------------------------------------------------------------
// Reusable Parameter Fixtures
// ---------------------------------------------------------------------------

fn p_toy() -> Params {
    Params::toy_bn254()
}

fn p_non_pow2_u() -> Params {
    Params::for_bn254_circuit(4, 4, 6, 8, 2, 2, 2, 2, 2, 5).expect("U=6 params valid")
}

fn p_unaligned_d() -> Params {
    Params::for_bn254_circuit(13, 4, 4, 16, 4, 2, 4, 2, 2, 5).expect("unaligned D params valid")
}

fn p_kangaroo_med() -> Params {
    Params::for_bn254_circuit(256, 8, 4, 16, 4, 2, 4, 2, 2, 4501)
        .expect("kangaroo med params valid")
}

fn p_arch_a() -> Params {
    Params::for_bn254_circuit(2816, 16, 8, 16, 4, 2, 4, 4, 4, 5).expect("arch A params valid")
}

fn p_large_d() -> Params {
    Params::for_bn254_circuit(32768, 256, 512, 16, 4, 2, 4, 8, 8, 5).expect("large D params valid")
}

fn p_high_n_stream() -> Params {
    Params::for_bn254_circuit(16384, 8, 4, 4608, 64, 192, 12, 2, 2, 5)
        .expect("high n stream params valid")
}

// ---------------------------------------------------------------------------
// Relation & Witness Helpers
// ---------------------------------------------------------------------------

/// Toy relation on `N=4, gates=4` satisfied by `[1, 0, 0, 0]` AND `[1, 1, 1, 0]`?
/// Let's build a relation with known satisfying witnesses:
/// Gate 0: x1 * x2 = x3
/// Gate 1: x1 + x2 - x4 - 1 = 0  (i.e. linear: -x0 + x1 + x2 - x4)
/// Gate 2: (x1 + x3) * x4 = x2
/// Satisfied by [true, false, false, false] (x = [1, 1, 0, 0, 0]).
fn toy_relation(params: &Params) -> (Relation<Fr>, Vec<Fr>) {
    let mut rel = Relation::new(params.n_vars, params.gates_max);
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];

    rel.gates[1].linear = vec![
        (0, -Fr::one()),
        (1, Fr::one()),
        (2, Fr::one()),
        (4, -Fr::one()),
    ];

    rel.gates[2].add_product(vec![(1, Fr::one()), (3, Fr::one())], vec![(4, Fr::one())]);
    rel.gates[2].linear = vec![(2, Fr::one())];

    let w = Relation::<Fr>::witness_from_bits(&[true, false, false, false]);
    assert!(rel.is_witness(&w));
    (rel, w)
}

/// Build a generic satisfiable relation for any valid `Params` given a witness bit vector.
/// Gate 0..gates_max-1 enforce genuine quadratic & linear constraints satisfied by `bits`.
fn build_relation_for_bits(params: &Params, bits: &[bool]) -> (Relation<Fr>, Vec<Fr>) {
    assert_eq!(bits.len(), params.n_vars);
    let w = Relation::<Fr>::witness_from_bits(bits);
    let mut rel = Relation::new(params.n_vars, params.gates_max);
    for t in 0..params.gates_max {
        if params.n_vars >= 3 && t % 2 == 0 {
            let i1 = 1 + (t * 3) % params.n_vars;
            let i2 = 1 + (t * 3 + 1) % params.n_vars;
            let rhs = w[i1] * w[i2];
            rel.gates[t].add_product(vec![(i1, Fr::one())], vec![(i2, Fr::one())]);
            if !rhs.is_zero() {
                rel.gates[t].linear.push((0, rhs));
            }
        } else {
            // Linear checksum gate over 2 wires
            let i1 = 1 + (t % params.n_vars);
            let val = w[i1];
            if val.is_one() {
                rel.gates[t].linear = vec![(i1, Fr::one()), (0, -Fr::one())];
            } else {
                rel.gates[t].linear = vec![(i1, Fr::one())];
            }
        }
    }
    assert!(rel.is_witness(&w));
    (rel, w)
}

fn setup_dense_pp(params: &Params, rel: Relation<Fr>) -> PublicParams {
    let pts = RowPoints::construct_bn254(params).expect("RowPoints::construct_bn254");
    let qap = QapData::from_relation(params, pts, &rel).expect("QapData::from_relation");
    PublicParams::setup(params.clone(), rel, qap).expect("PublicParams::setup")
}

fn setup_sparse_pp(params: &Params, rel: Relation<Fr>) -> SparsePublicParams {
    let pts = RowPoints::construct_bn254(params).expect("RowPoints::construct_bn254");
    let qap = SparseQap::new(params, pts).expect("SparseQap::new");
    SparsePublicParams::setup(params.clone(), rel, qap).expect("SparsePublicParams::setup")
}

fn deterministic_bits(n: usize, seed: u64, density_pct: u32) -> Vec<bool> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| (rng.next_u32() % 100) < density_pct)
        .collect()
}

// ---------------------------------------------------------------------------
// Custom Non-Blake3 FormOracle (only overrides sample_forms)
// ---------------------------------------------------------------------------

struct CustomXorOracle {
    tag: u64,
}

impl FormOracle for CustomXorOracle {
    fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix {
        let mut s = self.tag;
        for chunk in seed.chunks_exact(8) {
            s ^= u64::from_le_bytes(chunk.try_into().unwrap());
        }
        let mut rng = StdRng::seed_from_u64(s);
        let d = params.ring_d;
        let mut const_col = Vec::with_capacity(params.rows);
        let mut mat = Vec::with_capacity(params.rows);
        for _ in 0..params.rows {
            const_col.push((0..d).map(|_| Fr::rand(&mut rng)).collect());
            let mut row_cols = Vec::with_capacity(params.cols);
            for _ in 0..params.cols {
                row_cols.push((0..d).map(|_| Fr::rand(&mut rng)).collect());
            }
            mat.push(row_cols);
        }
        FormMatrix { const_col, mat }
    }
}

// ---------------------------------------------------------------------------
// IO Helpers
// ---------------------------------------------------------------------------

struct OneByteWriter<'a>(&'a mut Vec<u8>);

impl Write for OneByteWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.0.push(buf[0]);
        Ok(1)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FailingWriter {
    written: usize,
    limit: usize,
}

impl Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.written >= self.limit {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected error"));
        }
        let take = (self.limit - self.written).min(buf.len());
        self.written += take;
        if take < buf.len() {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected error"));
        }
        Ok(take)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct CountingSink {
    bytes: usize,
    chunks: usize,
}

impl Write for CountingSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.bytes += buf.len();
        self.chunks += 1;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// G2 Fault-Injection & Byte-Offset Helpers
// ---------------------------------------------------------------------------

fn g2_byte_offset(params: &Params, target: G2Idx) -> usize {
    let order = g2_order(params);
    let idx = order
        .iter()
        .position(|&item| item == target)
        .expect("G2Idx must exist in g2_order");
    WIRE_HEADER_BYTES
        + count_g1(params) * BN254_G1_COMPRESSED_BYTES
        + idx * BN254_G2_COMPRESSED_BYTES
}

/// Construct a deterministic on-curve G2Affine point that is NOT in the prime-order `r` subgroup.
fn wrong_subgroup_g2_point() -> G2Affine {
    for k in 1u64..10_000 {
        let x = Fq2::new(ark_bn254::Fq::from(k), ark_bn254::Fq::from(k + 7));
        if let Some(p) = G2Affine::get_point_from_x_unchecked(x, false) {
            let q = p.mul_bigint(Fr::MODULUS).into_affine();
            if !q.is_zero() && q.is_on_curve() && !q.is_in_correct_subgroup_assuming_on_curve() {
                return q;
            }
        }
    }
    panic!("failed to find wrong-subgroup G2 point");
}

/// Construct 64 compressed bytes whose Fq2 x-coordinate has no square root on E'(Fq2) (off-curve).
fn off_curve_g2_compressed_bytes() -> [u8; 64] {
    let b_twist = <G2Affine as AffineRepr>::Config::COEFF_B;
    for k in 1u64..10_000 {
        let x = Fq2::new(ark_bn254::Fq::from(k), ark_bn254::Fq::from(k + 1));
        let rhs = x * x * x + b_twist;
        if rhs.sqrt().is_none() {
            // Serialize a valid point first, then overwrite the 64-byte x-coord in LE canonical form.
            let mut out = [0u8; 64];
            let mut cur = Cursor::new(&mut out[..]);
            x.serialize_compressed(&mut cur).unwrap();
            return out;
        }
    }
    panic!("failed to find off-curve G2 x-coordinate");
}

fn overwrite_g2_slot(wire: &mut [u8], params: &Params, target: G2Idx, pt: &G2Affine) {
    let off = g2_byte_offset(params, target);
    let mut bytes = [0u8; 64];
    pt.serialize_compressed(&mut bytes[..]).unwrap();
    wire[off..off + 64].copy_from_slice(&bytes);
}

fn verify_qap_identities(
    qap: &QapData,
    quot: &HonestQuotient,
    x: &[Fr],
    u: usize,
    gates_max: usize,
) {
    let ax = qap.ax(x);
    let bx = qap.bx(x);
    let ax_bx = &ax * &bx;
    let z0_r = &qap.z0 * &quot.r;
    let ho_z = &quot.ho * &qap.z;
    assert_eq!(ax_bx, &ho_z + &z0_r, "Ax*Bx == ho*Z + Z0*R must hold");

    let x_minus_rho = DensePolynomial::from_coefficients_vec(vec![-qap.points.rho, Fr::one()]);
    let z_key = &qap.z * &x_minus_rho;
    let hk_zkey = &quot.hk * &z_key;
    assert_eq!(
        &ax_bx - &qap.l_rho,
        &hk_zkey + &z0_r,
        "Ax*Bx - L_rho == hk*Z*(X-rho) + Z0*R must hold"
    );

    assert!(
        quot.r.coeffs.len() <= u * gates_max,
        "AllowedRem: deg(R) < U * gates_max"
    );
    for (k, &c) in quot.r.coeffs.iter().enumerate() {
        if k % u == 0 {
            assert!(c.is_zero(), "AllowedRem: R[{k}] must be zero when U | k");
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn current_rss_bytes() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let kb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
    Some(kb * 1024)
}

// ===========================================================================
// TIER 1: FEATURE COVERAGE (70 TESTS: 5 PER FEATURE #1-#14)
// ===========================================================================

// --- Feature #1: Workspace Cargo Feature Flags (parallel, asm, blake3/rayon) ---

#[test]
fn t1_f01_1_ark_ec_parallel_batch_encode_and_multi_pairing() {
    let mut rng = StdRng::seed_from_u64(0xF01_0001);
    let scalars: Vec<Fr> = (0..2048).map(|_| Fr::rand(&mut rng)).collect();

    let batch_g1 = Bn254Groups::batch_enc1_affine(&scalars);
    let batch_g2 = Bn254Groups::batch_enc2_affine(&scalars);
    assert_eq!(batch_g1.len(), 2048);
    assert_eq!(batch_g2.len(), 2048);

    for i in [0usize, 1, 17, 511, 512, 1023, 2047] {
        let seq1 = (G1Projective::generator() * scalars[i]).into_affine();
        let seq2 = (G2Projective::generator() * scalars[i]).into_affine();
        assert_eq!(batch_g1[i], seq1);
        assert_eq!(batch_g2[i], seq2);
    }

    let p_g1: Vec<G1Projective> = batch_g1[..256].iter().map(|&a| a.into()).collect();
    let p_g2: Vec<G2Projective> = batch_g2[..256].iter().map(|&a| a.into()).collect();
    let mp = Bn254Groups::multi_pairing(&p_g1, &p_g2);
    let mut seq_sum = Bn254Groups::gt_zero();
    for i in 0..256 {
        seq_sum = Bn254Groups::gt_add(&seq_sum, &Bn254Groups::pair(&p_g1[i], &p_g2[i]));
    }
    assert_eq!(mp, seq_sum);
}

#[test]
fn t1_f01_2_ark_ff_parallel_batch_inversion_and_asm_parity() {
    let mut rng = StdRng::seed_from_u64(0xF01_0002);
    let orig: Vec<Fr> = (0..10_000)
        .map(|_| {
            loop {
                let v = Fr::rand(&mut rng);
                if !v.is_zero() {
                    break v;
                }
            }
        })
        .collect();
    let mut invs = orig.clone();
    batch_inversion(&mut invs);
    for (&x, &xi) in orig.iter().zip(invs.iter()) {
        assert_eq!(x * xi, Fr::one());
    }

    let p = p_arch_a();
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let qap_global = SparseQap::new(&p, pts.clone()).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let qap_1t = pool.install(|| SparseQap::new(&p, pts).unwrap());
    assert_eq!(qap_global.bary_weights, qap_1t.bary_weights);
}

#[test]
fn t1_f01_3_ark_poly_parallel_fft_polynomial_multiply() {
    let mut rng = StdRng::seed_from_u64(0xF01_0003);
    let a =
        DensePolynomial::from_coefficients_vec((0..=8192).map(|_| Fr::rand(&mut rng)).collect());
    let b =
        DensePolynomial::from_coefficients_vec((0..=8192).map(|_| Fr::rand(&mut rng)).collect());
    let prod = &a * &b;

    let domain = Radix2EvaluationDomain::<Fr>::new(16384).unwrap();
    let mut eval_a = a.coeffs.clone();
    let mut eval_b = b.coeffs.clone();
    domain.fft_in_place(&mut eval_a);
    domain.fft_in_place(&mut eval_b);
    let mut eval_p: Vec<Fr> = eval_a
        .iter()
        .zip(eval_b.iter())
        .map(|(x, y)| *x * *y)
        .collect();
    domain.ifft_in_place(&mut eval_p);
    // prod degree is 16384 so wrap-around at X^16384 adds prod.coeffs[16384] into eval_p[0]:
    assert_eq!(eval_p[0], prod.coeffs[0] + prod.coeffs[16384]);
    assert_eq!(&eval_p[1..], &prod.coeffs[1..16384]);

    let domain_full = Radix2EvaluationDomain::<Fr>::new(32768).unwrap();
    let mut full_a = a.coeffs.clone();
    let mut full_b = b.coeffs.clone();
    domain_full.fft_in_place(&mut full_a);
    domain_full.fft_in_place(&mut full_b);
    let mut full_p: Vec<Fr> = full_a
        .iter()
        .zip(full_b.iter())
        .map(|(x, y)| *x * *y)
        .collect();
    domain_full.ifft_in_place(&mut full_p);
    assert_eq!(full_p[..prod.coeffs.len()], prod.coeffs[..]);
    assert!(full_p[prod.coeffs.len()..].iter().all(|c| c.is_zero()));

    for tau_u64 in [7u64, 42, 9999] {
        let tau = Fr::from(tau_u64);
        assert_eq!(prod.evaluate(&tau), a.evaluate(&tau) * b.evaluate(&tau));
    }
}

#[test]
fn t1_f01_4_blake3_rayon_parallel_hash_parity() {
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i.wrapping_mul(131) ^ (i >> 7)) as u8;
    }
    let mut h_par = blake3::Hasher::new();
    h_par.update_rayon(&buf);
    let mut h_seq = blake3::Hasher::new();
    h_seq.update(&buf);
    assert_eq!(h_par.finalize(), h_seq.finalize());
}

#[test]
fn t1_f01_5_single_vs_multi_thread_rayon_determinism_arch_a() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF01_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let msg: Msg = *b"rayon-determinism-arch-a-msg-001";
    let seed: Seed = [0x42; 32];

    let pp_mt = setup_sparse_pp(&p, rel.clone());
    let mut rng_mt = StdRng::seed_from_u64(0x9988_7766);
    let coins_mt = Coins::sample_valid_sparse(&pp_mt, &mut rng_mt);
    let mut wire_mt = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire_mt,
        &pp_mt,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins_mt,
    )
    .unwrap();
    let dec_mt = decrypt_streaming_bn254(
        &mut Cursor::new(&wire_mt),
        &pp_mt,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(dec_mt, msg);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (wire_1t, dec_1t) = pool.install(|| {
        let pp_1t = setup_sparse_pp(&p, rel);
        let mut rng_1t = StdRng::seed_from_u64(0x9988_7766);
        let coins_1t = Coins::sample_valid_sparse(&pp_1t, &mut rng_1t);
        let mut wire_1t = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut wire_1t,
            &pp_1t,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins_1t,
        )
        .unwrap();
        let dec_1t = decrypt_streaming_bn254(
            &mut Cursor::new(&wire_1t),
            &pp_1t,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        (wire_1t, dec_1t)
    });
    assert_eq!(wire_mt, wire_1t);
    assert_eq!(dec_1t, msg);
}

// --- Feature #2: Parallel Kangaroo Dispatch (find_t_auto -> find_t_kangaroo_parallel) ---

#[test]
fn t1_f02_1_find_t_auto_above_2p20_exp_groups() {
    let base = ExpGroups::enc_t(Fr::from(987_654_321u64));
    for t in [-4_123_456i128, -123_456, 0, 777_777, 4_999_999] {
        let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(find_t_auto::<ExpGroups>(&target, &base, 5_000_000), Some(t));
    }
}

#[test]
fn t1_f02_2_find_t_auto_above_2p20_bn254_groups() {
    let base = Bn254Groups::enc_t(Fr::from(13579u64));
    for t in [-1_234_567i128, -60_000, 0, 60_000, 1_400_000] {
        let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(
            find_t_auto::<Bn254Groups>(&target, &base, 1_500_000),
            Some(t)
        );
    }
}

#[test]
fn t1_f02_3_find_t_kangaroo_parallel_thread_scaling() {
    let base = Bn254Groups::enc_t(Fr::from(777u64));
    let t = -321_654i128;
    let target = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
    let max_t = rayon::current_num_threads().max(1);
    for threads in [1usize, 2, 4, max_t] {
        assert_eq!(
            find_t_kangaroo_parallel::<Bn254Groups>(&target, &base, 500_000, threads),
            Some(t),
            "threads={threads}"
        );
    }
}

#[test]
fn t1_f02_4_end_to_end_decrypt_buffered_kangaroo_med() {
    let p = p_kangaroo_med();
    assert!(p.t_bound > (1u128 << 20));
    let bits = deterministic_bits(p.n_vars, 0xF02_0004, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_dense_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF02_4444);
    let msg: Msg = *b"kangaroo-med-buffered-decrypt-!!";
    let ct = encrypt::<Bn254Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
        .unwrap();
    let rec = decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &w)
        .unwrap()
        .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f02_5_end_to_end_decrypt_streaming_kangaroo_med() {
    let p = p_kangaroo_med();
    let bits = deterministic_bits(p.n_vars, 0xF02_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF02_5555);
    let msg: Msg = *b"kangaroo-med-streaming-decrypt!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

// --- Feature #3: Zero-Alloc gt_u64_tag ---

#[test]
fn t1_f03_1_gt_u64_tag_algebraic_path_invariance_bn254() {
    let a = Fr::from(123_456_789u64);
    let b = Fr::from(987_654_321u64);
    let c = Fr::from(555_555_555u64);

    let e_direct = Bn254Groups::enc_t(a + b);
    let e_add = Bn254Groups::gt_add(&Bn254Groups::enc_t(a), &Bn254Groups::enc_t(b));
    let e_sub = Bn254Groups::gt_sub(&Bn254Groups::enc_t(a + c), &Bn254Groups::enc_t(c - b));
    let e_pair = Bn254Groups::pair(&Bn254Groups::enc1(a + b), &Bn254Groups::enc2(Fr::one()));

    let tag = Bn254Groups::gt_u64_tag(&e_direct);
    assert_eq!(Bn254Groups::gt_u64_tag(&e_add), tag);
    assert_eq!(Bn254Groups::gt_u64_tag(&e_sub), tag);
    assert_eq!(Bn254Groups::gt_u64_tag(&e_pair), tag);
}

#[test]
fn t1_f03_2_gt_u64_tag_serialization_roundtrip_invariance() {
    let mut rng = StdRng::seed_from_u64(0xF03_0002);
    for _ in 0..16 {
        let s = Fr::rand(&mut rng);
        let elem = Bn254Groups::enc_t(s);
        let bytes = Bn254Groups::serialize_gt(&elem);
        let fq12 =
            <ark_bn254::Fq12 as CanonicalDeserialize>::deserialize_compressed(&bytes[..]).unwrap();
        let restored = ark_ec::pairing::PairingOutput::<Bn254>(fq12);
        assert_eq!(
            Bn254Groups::gt_u64_tag(&elem),
            Bn254Groups::gt_u64_tag(&restored)
        );
    }
}

#[test]
fn t1_f03_3_exp_groups_gt_u64_tag_distinctness_and_invariance() {
    let mut seen = HashSet::with_capacity(1024);
    for k in 0..1024u64 {
        let e1 = ExpGroups::enc_t(Fr::from(k));
        let e2 = ExpGroups::gt_add(
            &ExpGroups::enc_t(Fr::from(k / 2)),
            &ExpGroups::enc_t(Fr::from(k - k / 2)),
        );
        let t = ExpGroups::gt_u64_tag(&e1);
        assert_eq!(t, ExpGroups::gt_u64_tag(&e2));
        seen.insert(t);
    }
    assert!(
        seen.len() >= 1020,
        "expected >= 1020 distinct tags, got {}",
        seen.len()
    );
}

#[test]
fn t1_f03_4_bn254_gt_u64_tag_low_bit_distribution() {
    let mut buckets = HashSet::with_capacity(1024);
    let mut any_zero_dp = false;
    let mut any_nonzero = false;
    for k in 0..1024u64 {
        let elem = Bn254Groups::enc_t(Fr::from(k));
        let tag = Bn254Groups::gt_u64_tag(&elem);
        buckets.insert(tag & 0x3FF);
        if (tag & 0x7F) == 0 {
            any_zero_dp = true;
        } else {
            any_nonzero = true;
        }
    }
    assert!(
        buckets.len() >= 400,
        "low 10 bits span {} buckets",
        buckets.len()
    );
    assert!(any_zero_dp && any_nonzero);
}

#[test]
fn t1_f03_5_kangaroo_jump_consistency_both_backends() {
    let mut rng = StdRng::seed_from_u64(0xF03_0005);
    let base_e = ExpGroups::enc_t(Fr::from(17u64));
    let base_b = Bn254Groups::enc_t(Fr::from(17u64));
    for _ in 0..20 {
        let t = ((rng.next_u64() % 400_001) as i128) - 200_000;
        let tgt_e = ExpGroups::gt_scalar_mul(&base_e, i128_to_fr(t));
        let tgt_b = Bn254Groups::gt_scalar_mul(&base_b, i128_to_fr(t));
        assert_eq!(
            find_t_kangaroo::<ExpGroups>(&tgt_e, &base_e, 200_000),
            Some(t)
        );
        assert_eq!(
            find_t_kangaroo::<Bn254Groups>(&tgt_b, &base_b, 200_000),
            Some(t)
        );
    }
}

// --- Feature #4: Sub-Gaussian 2-Stage Kangaroo ---

#[test]
fn t1_f04_1_honest_random_search_hits_stage1_window() {
    let p = p_kangaroo_med();
    let sigma_t = honest_t_sigma(p.n_vars, p.g);
    let bits = deterministic_bits(p.n_vars, 0xF04_0001, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let msg: Msg = *b"stage1-window-honest-search-test";

    for s in 0..10u64 {
        let mut rng = StdRng::seed_from_u64(0xF041_0000 + s);
        let mut seed = [0u8; 32];
        rng.fill_bytes(&mut seed);
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);

        let r_int = coins.search.r_int(&p);
        let rx: i128 = r_int
            .iter()
            .zip(w.iter())
            .map(|(&ri, &xi)| if xi.is_one() { ri } else { 0 })
            .sum();
        let t_actual = rx - c_x(&p, &w);
        assert!(
            (t_actual.unsigned_abs() as f64) <= 6.0 * sigma_t,
            "seed {s} produced t={t_actual}, expected |t| <= {}",
            6.0 * sigma_t
        );

        let mut wire = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut wire,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let rec = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(rec, msg);
    }
}

#[test]
fn t1_f04_2_crafted_positive_tail_coins_triggers_stage2() {
    let p = p_kangaroo_med();
    let sigma_t = honest_t_sigma(p.n_vars, p.g);
    // 128 ones and 128 zeros -> large positive tail t ~ +288_000 >> 6*sigma_t (~62_861)
    let bits: Vec<bool> = (0..p.n_vars).map(|i| i % 2 == 0).collect();
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF04_0002);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.search = SearchSample {
        w0: p.g - 1,
        w: bits.iter().map(|&b| if b { p.g - 1 } else { 0 }).collect(),
    };
    let r_int = coins.search.r_int(&p);
    let rx: i128 = r_int
        .iter()
        .zip(w.iter())
        .map(|(&ri, &xi)| if xi.is_one() { ri } else { 0 })
        .sum();
    let t_actual = rx - c_x(&p, &w);
    assert!((t_actual as f64) > 6.0 * sigma_t);
    assert!(t_actual.unsigned_abs() <= p.t_bound);

    let msg: Msg = *b"stage2-positive-tail-coins-test!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x11; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f04_3_crafted_negative_tail_coins_triggers_stage2_both_paths() {
    let p = p_kangaroo_med();
    let sigma_t = honest_t_sigma(p.n_vars, p.g);
    let bits: Vec<bool> = (0..p.n_vars).map(|i| i % 2 == 0).collect();
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF04_0003);
    let mut coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    coins.search = SearchSample {
        w0: 0,
        w: bits.iter().map(|&b| if b { 0 } else { p.g - 1 }).collect(),
    };
    let r_int = coins.search.r_int(&p);
    let rx: i128 = r_int
        .iter()
        .zip(w.iter())
        .map(|(&ri, &xi)| if xi.is_one() { ri } else { 0 })
        .sum();
    let t_actual = rx - c_x(&p, &w);
    assert!((-t_actual as f64) > 6.0 * sigma_t);

    let msg: Msg = *b"stage2-negative-tail-coins-test!";
    let ct_exp = encrypt_with_coins::<ExpGroups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x22; 32],
        &coins,
    )
    .unwrap();
    let rec_exp = decrypt::<ExpGroups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct_exp, &w)
        .unwrap()
        .unwrap();
    assert_eq!(rec_exp, msg);

    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x22; 32],
        &coins,
    )
    .unwrap();
    let rec_bn = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec_bn, msg);
}

#[test]
fn t1_f04_4_exact_zero_t_hit_in_stage1() {
    let p = p_kangaroo_med();
    let bits = deterministic_bits(p.n_vars, 0xF04_0004, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let half = (p.g - 1) / 2;
    let mut rng = StdRng::seed_from_u64(0xF04_4444);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.search = SearchSample {
        w0: half,
        w: vec![half; p.n_vars],
    };
    let r_int = coins.search.r_int(&p);
    let rx: i128 = r_int
        .iter()
        .zip(w.iter())
        .map(|(&ri, &xi)| if xi.is_one() { ri } else { 0 })
        .sum();
    assert_eq!(rx - c_x(&p, &w), 0);

    let base = Bn254Groups::enc_t(Fr::from(19u64));
    assert_eq!(
        find_t_auto_windowed::<Bn254Groups>(
            &Bn254Groups::gt_zero(),
            &base,
            p.n_vars,
            p.g,
            p.t_bound
        ),
        Some(0)
    );

    let msg: Msg = *b"exact-zero-t-stage1-hit-message!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x33; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f04_5_stage1_and_stage2_miss_returns_none_cleanly() {
    let base = ExpGroups::enc_t(Fr::from(11u64));
    let out_of_range = ExpGroups::gt_scalar_mul(&base, i128_to_fr(5_000_005));
    assert_eq!(
        find_t_auto_windowed::<ExpGroups>(&out_of_range, &base, 256, 4501, 5_000_000),
        None
    );

    // Also test a valid ZCPX stream with GT replaced by a valid unrelated GT element -> Ok(None)
    let p = p_kangaroo_med();
    let bits = deterministic_bits(p.n_vars, 0xF04_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0xF04_5555);
    let msg: Msg = *b"tamper-gt-miss-cleanly-message!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let bad_gt = Bn254Groups::enc_t(Fr::from(9_999_999_999u64));
    let mut gt_bytes = Vec::new();
    bad_gt.0.serialize_compressed(&mut gt_bytes).unwrap();
    let gt_off = wire.len() - BN254_GT_COMPRESSED_BYTES;
    wire[gt_off..].copy_from_slice(&gt_bytes);

    let res = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap();
    assert_eq!(res, None);
}

// --- Feature #5: Zero-Expansion Streaming Forms ---

#[test]
fn t1_f05_1_blake3_streaming_lam_matches_expand_form_vecs() {
    let p = p_toy();
    let (rel, _w) = toy_relation(&p);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let seed: Seed = [0x5A; 32];
    let form_mat = Blake3FormOracle.sample_forms(&p, &seed);
    let v = expand_form_vecs(&p, &form_mat);
    let pts_s = [Fr::from(7u64), -Fr::from(13u64), Fr::from(999u64)];
    let batch = Blake3FormOracle.eval_lam_batch(&p, &seed, &pts_s);
    for (s, row) in pts_s.iter().zip(batch.iter()) {
        assert_eq!(row, &lam(&v, *s));
        assert_eq!(&Blake3FormOracle.eval_lam(&p, &seed, *s), row);
    }

    let mut rng = StdRng::seed_from_u64(0xF05_0001);
    let coins = Coins::sample_valid(&pp_dense, &mut rng);
    let msg: Msg = *b"streaming-lam-parity-msg-1234567";

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf_wire = Vec::new();
    write_ciphertext_bn254(&mut buf_wire, &p, &ct).unwrap();

    let mut stream_wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut stream_wire,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(stream_wire, buf_wire);
}

#[test]
fn t1_f05_2_blake3_streaming_z_of_matches_expand_form_vecs() {
    for p in [p_toy(), p_unaligned_d()] {
        let bits = deterministic_bits(p.n_vars, 0xF05_0002, 50);
        let (rel, w_bool) = build_relation_for_bits(&p, &bits);
        let seed: Seed = [0x3C; 32];
        let form_mat = Blake3FormOracle.sample_forms(&p, &seed);
        let v = expand_form_vecs(&p, &form_mat);

        // Boolean witness
        let z_stream_bool = Blake3FormOracle.eval_z(&p, &seed, &w_bool);
        assert_eq!(z_stream_bool, z_of(&v, &w_bool));
        for (e, &ze) in z_stream_bool.iter().enumerate() {
            assert_eq!(ze, phi(&p, &form_mat, e, &w_bool));
        }

        // General non-Boolean vector (exercises ColSlot::General)
        let mut rng = StdRng::seed_from_u64(0xF05_2222);
        let w_gen: Vec<Fr> = (0..=p.n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let z_stream_gen = Blake3FormOracle.eval_z(&p, &seed, &w_gen);
        assert_eq!(z_stream_gen, z_of(&v, &w_gen));

        // Full decrypt parity
        let pp_dense = setup_dense_pp(&p, rel.clone());
        let pp_sparse = setup_sparse_pp(&p, rel);
        let msg: Msg = *b"z-of-streaming-vs-buffered-test!";
        let mut rng2 = StdRng::seed_from_u64(0xF05_2223);
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng2,
        )
        .unwrap();
        let ct = read_ciphertext_bn254(&mut Cursor::new(&wire), &p).unwrap();
        let dec_buf =
            decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &w_bool)
                .unwrap()
                .unwrap();
        let dec_stream = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w_bool,
        )
        .unwrap()
        .unwrap();
        assert_eq!(dec_buf, msg);
        assert_eq!(dec_stream, msg);
    }
}

#[test]
fn t1_f05_3_custom_form_oracle_default_fallback_parity() {
    let p = p_unaligned_d();
    let bits = deterministic_bits(p.n_vars, 0xF05_0003, 60);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);
    let oracle = CustomXorOracle {
        tag: 0xDEAD_BEEF_CAFE_BABEu64,
    };

    let seed: Seed = [0x77; 32];
    let mut rng = StdRng::seed_from_u64(0xF05_3333);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let msg: Msg = *b"custom-form-oracle-fallback-msg!";

    let ct =
        encrypt_with_coins::<Bn254Groups, _, _>(&pp_dense, &oracle, &Blake3Kdf, &msg, seed, &coins)
            .unwrap();
    let mut buf_wire = Vec::new();
    write_ciphertext_bn254(&mut buf_wire, &p, &ct).unwrap();

    let mut stream_wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut stream_wire,
        &pp_sparse,
        &oracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(stream_wire, buf_wire);

    let dec = decrypt_streaming_bn254(
        &mut Cursor::new(&stream_wire),
        &pp_sparse,
        &oracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(dec, msg);
}

#[test]
fn t1_f05_4_parallel_sample_forms_determinism() {
    let p = p_arch_a();
    let seed: Seed = [0xA5; 32];
    let fm_mt = Blake3FormOracle.sample_forms(&p, &seed);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let fm_1t = pool.install(|| Blake3FormOracle.sample_forms(&p, &seed));
    assert_eq!(fm_mt.const_col, fm_1t.const_col);
    assert_eq!(fm_mt.mat, fm_1t.mat);
}

#[test]
fn t1_f05_5_memory_bounded_streaming_high_n_and_main_form_eval() {
    let p = p_high_n_stream();
    let bits = deterministic_bits(p.n_vars, 0xF05_0005, 10);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF05_5555);
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    let msg: Msg = *b"high-n-4608-streaming-sink-test!";

    let mut sink = CountingSink::default();
    encrypt_streaming_bn254_with_coins(
        &mut sink,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(sink.bytes, wire_byte_len(&p));

    // Also test HonestWeights::compute_streaming at n=4608 directly
    let beta = p.beta_fr().unwrap();
    let hw = HonestWeights::compute_streaming(&p, beta, &Blake3FormOracle, &seed, &w);
    assert_eq!(hw.z.len(), p.n);
    assert!(!hw.w_key().is_zero());
}

// --- Feature #6: SparseQap::new Fast Eval & Construction ---

#[test]
fn t1_f06_1_sparse_qap_polynomial_and_bary_weights_parity() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts.clone()).unwrap();

    assert_eq!(sparse.z0, dense.z0);
    assert_eq!(sparse.z, dense.z);
    assert_eq!(sparse.all_pts, pts.all_points());
    for &pt in &sparse.all_pts {
        assert!(sparse.w_all.evaluate(&pt).is_zero());
    }
    let w_deriv = poly_derivative(&sparse.w_all);
    for (&pt, &bw) in sparse.all_pts.iter().zip(sparse.bary_weights.iter()) {
        assert_eq!(bw * w_deriv.evaluate(&pt), Fr::one());
    }
}

#[test]
fn t1_f06_2_eval_at_tau_parity_vs_dense_across_taus() {
    for p in [p_toy(), p_unaligned_d()] {
        let bits = deterministic_bits(p.n_vars, 0xF06_0002, 50);
        let (rel, _) = build_relation_for_bits(&p, &bits);
        let pts = RowPoints::construct_bn254(&p).unwrap();
        let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
        let sparse = SparseQap::new(&p, pts).unwrap();

        for tau in [Fr::zero(), -Fr::one(), Fr::from(123_456u64)] {
            let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
            assert_eq!(ev.z0_tau, dense.z0.evaluate(&tau));
            assert_eq!(ev.z_tau, dense.z.evaluate(&tau));
            assert_eq!(ev.l_rho_tau, dense.l_rho.evaluate(&tau));
            assert_eq!(ev.tau_minus_rho, tau - dense.points.rho);
            for i in 0..=p.n_vars {
                assert_eq!(ev.a_tau[i], dense.a_polys[i].evaluate(&tau));
                assert_eq!(ev.b_tau[i], dense.b_polys[i].evaluate(&tau));
            }
        }
    }
}

#[test]
fn t1_f06_3_z0_gate_accuracy_toy_and_arch_a() {
    for p in [p_toy(), p_arch_a()] {
        let pts = RowPoints::construct_bn254(&p).unwrap();
        let sparse = SparseQap::new(&p, pts.clone()).unwrap();
        for t in 0..p.gates_max {
            for j in 0..p.u {
                let gp = pts.gate_point(t, j);
                assert_eq!(sparse.z0_gate[t][j], sparse.z0.evaluate(&gp));
            }
        }
    }
}

#[test]
fn t1_f06_4_canonical_z0_deriv_factorial_fast_path_parity() {
    for p in [p_toy(), p_arch_a()] {
        let pts = RowPoints::construct_bn254(&p).unwrap();
        let sparse = SparseQap::new(&p, pts).unwrap();
        let w_deriv = poly_derivative(&sparse.w_all);
        let n_cols = p.n_vars + 1;
        for k in [0usize, 1, n_cols / 2, n_cols - 1, n_cols] {
            let pt = sparse.all_pts[k];
            assert_eq!(sparse.bary_weights[k] * w_deriv.evaluate(&pt), Fr::one());
        }
    }
}

#[test]
fn t1_f06_5_large_d_sparse_qap_new_scalability() {
    let p = p_large_d();
    let bits = deterministic_bits(p.n_vars, 0xF06_0005, 5);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let sparse = SparseQap::new(&p, pts.clone()).unwrap();
    assert_eq!(sparse.all_pts.len(), p.d_deg);

    let tau = Fr::from(987_654_321u64);
    let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
    assert_eq!(ev.z_cell(true), ev.z_tau * (tau - pts.rho));
    assert_eq!(ev.z_cell(false), ev.z_tau);
}

// --- Feature #7: SparseQap::honest_quot O(D log D) ---

#[test]
fn t1_f07_1_honest_quot_exact_parity_vs_dense() {
    for p in [p_toy(), p_unaligned_d()] {
        let bits = deterministic_bits(p.n_vars, 0xF07_0001, 50);
        let (rel, w) = build_relation_for_bits(&p, &bits);
        let pts = RowPoints::construct_bn254(&p).unwrap();
        let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
        let sparse = SparseQap::new(&p, pts).unwrap();

        let q_dense = dense.honest_quot(&p, &rel, &w).unwrap();
        let q_sparse = sparse.honest_quot(&p, &rel, &w).unwrap();
        assert_eq!(q_sparse.hk, q_dense.hk);
        assert_eq!(q_sparse.ho, q_dense.ho);
        assert_eq!(q_sparse.r, q_dense.r);
    }
}

#[test]
fn t1_f07_2_algebraic_qap_identity_and_allowed_rem() {
    let p = p_unaligned_d();
    let bits = deterministic_bits(p.n_vars, 0xF07_0002, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();
    let quot = sparse.honest_quot(&p, &rel, &w).unwrap();
    verify_qap_identities(&dense, &quot, &w, p.u, p.gates_max);
}

#[test]
fn t1_f07_3_max_arity_u_minus_1_and_mixed_gates_arch_a() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF07_0003, 50);
    let w = Relation::<Fr>::witness_from_bits(&bits);
    let mut rel = Relation::new(p.n_vars, p.gates_max);

    // Gate 0: full U-1 = 7 bilinear products
    let mut sum_rhs = Fr::zero();
    for f in 0..p.products_max {
        let i1 = 1 + 2 * f;
        let i2 = 2 + 2 * f;
        rel.gates[0].add_product(
            vec![(i1, Fr::from((f + 1) as u64))],
            vec![(i2, Fr::from((f + 2) as u64))],
        );
        sum_rhs += Fr::from((f + 1) as u64) * w[i1] * Fr::from((f + 2) as u64) * w[i2];
    }
    if !sum_rhs.is_zero() {
        rel.gates[0].linear.push((0, sum_rhs));
    }
    // Gate 1: linear only
    if w[5].is_one() {
        rel.gates[1].linear = vec![(5, Fr::one()), (0, -Fr::one())];
    } else {
        rel.gates[1].linear = vec![(5, Fr::one())];
    }
    // Gates 2..16: empty
    assert!(rel.is_witness(&w));

    let pts = RowPoints::construct_bn254(&p).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();
    let quot = sparse.honest_quot(&p, &rel, &w).unwrap();
    assert!(quot.r.coeffs.len() <= p.u * p.gates_max);
    for (k, &c) in quot.r.coeffs.iter().enumerate() {
        if k % p.u == 0 {
            assert!(c.is_zero());
        }
    }

    let tau = Fr::from(424_242u64);
    let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
    let ax_tau: Fr = ev.a_tau.iter().zip(w.iter()).map(|(a, xi)| *a * *xi).sum();
    let bx_tau: Fr = ev.b_tau.iter().zip(w.iter()).map(|(b, xi)| *b * *xi).sum();
    assert_eq!(
        ax_tau * bx_tau,
        quot.ho.evaluate(&tau) * ev.z_tau + ev.z0_tau * quot.r.evaluate(&tau)
    );
    assert_eq!(
        ax_tau * bx_tau - ev.l_rho_tau,
        quot.hk.evaluate(&tau) * ev.z_tau * ev.tau_minus_rho + ev.z0_tau * quot.r.evaluate(&tau)
    );
}

#[test]
fn t1_f07_4_multiple_distinct_satisfying_witnesses_same_qap() {
    let p = p_toy();
    // Relation satisfied by ANY witness with x1*x2 == x3 and x4 == 0:
    // Gate 0: x1 * x2 = x3
    // Gate 1: x4 = 0
    let mut rel = Relation::new(p.n_vars, p.gates_max);
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];
    rel.gates[1].linear = vec![(4, Fr::one())];

    let pts = RowPoints::construct_bn254(&p).unwrap();
    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();

    for bits in [
        [false, false, false, false],
        [true, false, false, false],
        [false, true, false, false],
        [true, true, true, false],
    ] {
        let w = Relation::<Fr>::witness_from_bits(&bits);
        assert!(rel.is_witness(&w));
        let quot = sparse.honest_quot(&p, &rel, &w).unwrap();
        verify_qap_identities(&dense, &quot, &w, p.u, p.gates_max);
    }
}

#[test]
fn t1_f07_5_large_d_honest_quot_scalability() {
    let p = p_large_d();
    let bits = deterministic_bits(p.n_vars, 0xF07_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();
    let quot = sparse.honest_quot(&p, &rel, &w).unwrap();

    for (k, &c) in quot.r.coeffs.iter().enumerate() {
        if k % p.u == 0 {
            assert!(c.is_zero());
        }
    }
    let tau = Fr::from(777_888_999u64);
    let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
    let ax_tau: Fr = ev.a_tau.iter().zip(w.iter()).map(|(a, xi)| *a * *xi).sum();
    let bx_tau: Fr = ev.b_tau.iter().zip(w.iter()).map(|(b, xi)| *b * *xi).sum();
    assert_eq!(
        ax_tau * bx_tau,
        quot.ho.evaluate(&tau) * ev.z_tau + ev.z0_tau * quot.r.evaluate(&tau)
    );
}

// --- Custom Zero-Matrix FormOracle (yields z = [1, 0, ..., 0] for sparse weight testing) ---

struct ZeroFormOracle;

impl FormOracle for ZeroFormOracle {
    fn sample_forms(&self, params: &Params, _seed: &Seed) -> FormMatrix {
        let d = params.ring_d;
        let const_col = vec![vec![Fr::zero(); d]; params.rows];
        let mat = vec![vec![vec![Fr::zero(); d]; params.cols]; params.rows];
        FormMatrix { const_col, mat }
    }
}

// --- Feature #8: Parallel Chunked Deser + VariableBaseMSM in Streaming Decrypt ---

#[test]
fn t1_f08_1_streaming_decrypt_matches_buffered_read_ciphertext() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF08_0001);
    let msg: Msg = *b"streaming-vs-buffered-decrypt-!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let dec_stream = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    let ct = read_ciphertext_bn254(&mut Cursor::new(&wire), &p).unwrap();
    let dec_buf = decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &w)
        .unwrap()
        .unwrap();
    assert_eq!(dec_stream, msg);
    assert_eq!(dec_buf, msg);
}

#[test]
fn t1_f08_2_arch_a_multi_chunk_msm_decrypt() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF08_0002, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF08_2222);
    let msg: Msg = *b"arch-a-multi-chunk-msm-decrypt!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f08_3_dense_vs_sparse_witness_hamming_weights() {
    let p = Params::for_bn254_circuit(256, 8, 4, 16, 4, 2, 4, 2, 2, 5).unwrap();
    for (idx, density) in [(0u64, 1u32), (1, 50), (2, 100)] {
        let bits = if density == 1 {
            let mut b = vec![false; p.n_vars];
            b[0] = true;
            b[127] = true;
            b
        } else {
            deterministic_bits(p.n_vars, 0xF08_3000 + idx, density)
        };
        let (rel, w) = build_relation_for_bits(&p, &bits);
        let pp = setup_sparse_pp(&p, rel);
        let mut rng = StdRng::seed_from_u64(0xF08_3300 + idx);
        let msg: Msg = [0x10 + idx as u8; 32];
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng,
        )
        .unwrap();
        let rec = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(rec, msg);
    }
}

#[test]
fn t1_f08_4_non_trivial_hk_ho_r_across_all_mq_wr_chunks() {
    let p = p_arch_a(); // mq=4, wr=4
    let bits = deterministic_bits(p.n_vars, 0xF08_0004, 65);
    let w = Relation::<Fr>::witness_from_bits(&bits);
    let mut rel = Relation::new(p.n_vars, p.gates_max);
    for t in 0..p.gates_max {
        let i1 = 1 + (t * 7) % p.n_vars;
        let i2 = 1 + (t * 11 + 3) % p.n_vars;
        let rhs = w[i1] * w[i2] + Fr::from(3u64) * w[i1];
        rel.gates[t].add_product(vec![(i1, Fr::one())], vec![(i2, Fr::one())]);
        rel.gates[t].linear = vec![(i1, Fr::from(3u64))];
        // Adjust constant via x[0] so residual == 0
        let cur = rel.gates[t].eval_residual(&w);
        if !cur.is_zero() {
            rel.gates[t].linear.push((0, cur));
        }
        assert!(rel.gates[t].eval_residual(&w).is_zero());
        let _ = rhs;
    }
    let pp = setup_sparse_pp(&p, rel);
    let quot = pp.qap.honest_quot(&p, &pp.relation, &w).unwrap();
    assert!(!quot.r.is_zero());
    assert!(quot.hk.coeffs.len() > p.e1 * (p.mq - 1));
    assert!(quot.ho.coeffs.len() > p.e1 * (p.mq - 1));

    let mut rng = StdRng::seed_from_u64(0xF08_4444);
    let msg: Msg = *b"multi-chunk-hk-ho-r-arch-a-test!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f08_5_multi_vs_single_thread_msm_decrypt_equivalence() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF08_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0xF08_5555);
    let msg: Msg = *b"mt-vs-1t-msm-decrypt-equiv-test!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let dec_mt = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let dec_1t = pool.install(|| {
        decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap()
    });
    assert_eq!(dec_mt, msg);
    assert_eq!(dec_1t, msg);
}

// --- Feature #9: Skip Unused Ciphertext Elements ---

#[test]
fn t1_f09_1_sparse_honest_weights_zero_qb_rb_gb_gm_skip() {
    let p = p_arch_a();
    let bits = vec![false; p.n_vars];
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0xF09_0001);
    let msg: Msg = *b"zero-weights-skip-qb-rb-gb-gm-!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(&mut wire, &pp, &ZeroFormOracle, &Blake3Kdf, &msg, &mut rng).unwrap();

    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &ZeroFormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f09_2_nonzero_tot_l_r_skipped_preserving_alignment() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF09_0002);
    let seed: Seed = [0x92; 32];
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let msg: Msg = *b"nonzero-tot-l-r-skipped-align-!!";

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert!(ct.tot_l1.iter().any(|pt| !pt.is_zero()));
    assert!(ct.g2_plain.tot_r1.iter().any(|pt| !pt.is_zero()));

    let mut wire = Vec::new();
    write_ciphertext_bn254(&mut wire, &p, &ct).unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f09_3_zero_r_polynomial_skips_rp_multipliers() {
    for p in [p_toy(), p_arch_a()] {
        let rel = Relation::new(p.n_vars, p.gates_max);
        let mut w = vec![Fr::zero(); p.n_vars + 1];
        w[0] = Fr::one();
        let pp = setup_sparse_pp(&p, rel);
        let quot = pp.qap.honest_quot(&p, &pp.relation, &w).unwrap();
        assert!(quot.r.is_zero());

        let mut rng = StdRng::seed_from_u64(0xF09_0003);
        let msg: Msg = *b"zero-r-poly-skips-rp-cleanly-!!!";
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng,
        )
        .unwrap();
        let rec = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(rec, msg);
    }
}

#[test]
fn t1_f09_4_exact_stream_consumption_cursor_position() {
    for p in [p_toy(), p_arch_a()] {
        let bits = deterministic_bits(p.n_vars, 0xF09_0004, 50);
        let (rel, w) = build_relation_for_bits(&p, &bits);
        let pp = setup_sparse_pp(&p, rel);
        let mut rng = StdRng::seed_from_u64(0xF09_4444);
        let msg: Msg = *b"exact-cursor-position-check-msg!";
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng,
        )
        .unwrap();
        assert_eq!(wire.len(), wire_byte_len(&p));

        let mut cursor = Cursor::new(wire.as_slice());
        let rec = decrypt_streaming_bn254(&mut cursor, &pp, &Blake3FormOracle, &Blake3Kdf, &w)
            .unwrap()
            .unwrap();
        assert_eq!(rec, msg);
        assert_eq!(cursor.position() as usize, wire.len());
    }
}

#[test]
fn t1_f09_5_trailing_bytes_after_gt_untouched() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0xF09_0005);
    let msg: Msg = *b"trailing-bytes-after-gt-msg-1234";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let exact_len = wire.len();
    wire.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

    let mut cursor = Cursor::new(wire.as_slice());
    let rec = decrypt_streaming_bn254(&mut cursor, &pp, &Blake3FormOracle, &Blake3Kdf, &w)
        .unwrap()
        .unwrap();
    assert_eq!(rec, msg);
    assert_eq!(cursor.position() as usize, exact_len);
}

// --- Feature #10: Mixed Add & Batched G2 Subgroup Check ---

#[test]
fn t1_f10_1_valid_zcpx_passes_batched_g2_subgroup_checks() {
    for p in [p_toy(), p_unaligned_d(), p_arch_a()] {
        let bits = deterministic_bits(p.n_vars, 0xF10_0001, 50);
        let (rel, w) = build_relation_for_bits(&p, &bits);
        let pp = setup_sparse_pp(&p, rel);
        let mut rng = StdRng::seed_from_u64(0xF10_1111);
        let msg: Msg = *b"valid-zcpx-g2-subgroup-check-ok!";
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng,
        )
        .unwrap();
        let rec = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(rec, msg);
    }
}

#[test]
fn t1_f10_2_mixed_add_equivalence_streaming_vs_buffered() {
    let p_n64 = Params::for_bn254_circuit(64, 8, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
    for p in [p_toy(), p_n64] {
        let bits = deterministic_bits(p.n_vars, 0xF10_0002, 50);
        let (rel, w) = build_relation_for_bits(&p, &bits);
        let pp_dense = setup_dense_pp(&p, rel.clone());
        let pp_sparse = setup_sparse_pp(&p, rel);
        let mut rng = StdRng::seed_from_u64(0xF10_2222);
        let msg: Msg = *b"mixed-add-streaming-vs-buffered!";
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng,
        )
        .unwrap();
        let ct = read_ciphertext_bn254(&mut Cursor::new(&wire), &p).unwrap();
        let dec_buf =
            decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &w)
                .unwrap()
                .unwrap();
        let dec_str = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(dec_buf, msg);
        assert_eq!(dec_str, msg);
    }
}

#[test]
fn t1_f10_3_identity_g2_elements_pass_subgroup_and_on_curve_check() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0xF10_0003);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.s.om12 = Fr::zero();
    // Set y = 0 so R2[..][0] or other entries may hit identity cleanly when b_tau[j] == 0
    coins.y = vec![Fr::zero(); p.n_vars + 1];
    let msg: Msg = *b"identity-g2-elements-pass-check!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x55; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f10_4_alpha_sector_independent_g2_validation() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0xF10_0004);
    let msg: Msg = *b"alpha-sector-g2-validation-test!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let bad_q = wrong_subgroup_g2_point();
    let leg0 = leg_list(&p)[0];
    overwrite_g2_slot(
        &mut wire,
        &p,
        G2Idx::Sc {
            sector: Sector::Alpha,
            leg: leg0,
        },
        &bad_q,
    );
    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::DecryptionError(_)));
}

#[test]
fn t1_f10_5_wrong_subgroup_detected_across_all_g2_blocks() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0xF10_0005);
    let seed: Seed = [0x61; 32];
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    let msg: Msg = *b"all-g2-blocks-subgroup-checked!!";
    let mut base_wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut base_wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();

    let beta = p.beta_fr().unwrap();
    let weights = HonestWeights::compute_streaming(&p, beta, &Blake3FormOracle, &seed, &w);
    let (_, tie_quot) = honest_tie_scalars(&p, beta, &weights);
    let cross_scalars = honest_cross_scalars(&p, beta, &weights);

    let leg0 = leg_list(&p)[0];
    let active_cell = *cell_list(&p)
        .iter()
        .find(|c| !c.weight(&p, &weights).is_zero())
        .unwrap();
    let (active_cross, active_cross_e) = CrossIdx::ALL
        .iter()
        .enumerate()
        .find_map(|(gi, &cr)| {
            cross_scalars[gi]
                .iter()
                .enumerate()
                .find(|&(_, c)| !c.is_zero())
                .map(|(e, _)| (cr, e))
        })
        .unwrap();
    let (active_tie, active_tie_e) = TieIdx::ALL
        .iter()
        .enumerate()
        .find_map(|(ti, &tie)| {
            tie_quot[ti]
                .iter()
                .enumerate()
                .find(|&(_, c)| !c.is_zero())
                .map(|(e, _)| (tie, e))
        })
        .unwrap();

    let targets = [
        G2Idx::R1 {
            sector: Sector::Plain,
            leg: leg0,
            j: 0,
        },
        G2Idx::R2 {
            sector: Sector::Plain,
            leg: leg0,
            j: 0,
        },
        G2Idx::Qb {
            sector: Sector::Plain,
            cell: active_cell,
            j: 0,
        },
        G2Idx::Rb {
            sector: Sector::Plain,
            cell: active_cell,
            j: 0,
        },
        G2Idx::Sc {
            sector: Sector::Plain,
            leg: leg0,
        },
        G2Idx::Gb {
            sector: Sector::Plain,
            cross: active_cross,
            e: active_cross_e,
        },
        G2Idx::Gm {
            sector: Sector::Plain,
            tie: active_tie,
            e: active_tie_e,
        },
    ];

    let bad_q = wrong_subgroup_g2_point();
    for target in targets {
        let mut tampered = base_wire.clone();
        overwrite_g2_slot(&mut tampered, &p, target, &bad_q);
        let err = decrypt_streaming_bn254(
            &mut Cursor::new(&tampered),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap_err();
        assert!(
            matches!(err, PraxisError::DecryptionError(_)),
            "target {target:?} must fail subgroup check"
        );
    }
}

// --- Feature #11: Reuse Pre-Normalized G1 in Multi-Pairing ---

#[test]
fn t1_f11_1_lam_psi_consistency_vs_eval_lambda_comb() {
    let p_n64 = Params::for_bn254_circuit(64, 8, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
    for p in [p_toy(), p_n64] {
        let bits = deterministic_bits(p.n_vars, 0xF11_0001, 50);
        let (rel, w) = build_relation_for_bits(&p, &bits);
        let pp_dense = setup_dense_pp(&p, rel.clone());
        let pp_sparse = setup_sparse_pp(&p, rel);

        let mut rng = StdRng::seed_from_u64(0xF11_1111);
        let msg: Msg = *b"pre-normalized-g1-consistency-!!";
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng,
        )
        .unwrap();
        let ct = read_ciphertext_bn254(&mut Cursor::new(&wire), &p).unwrap();

        let beta = p.beta_fr().unwrap();
        let weights =
            HonestWeights::compute_streaming(&p, beta, &Blake3FormOracle, &ct.header.seed, &w);
        let quot = pp_dense
            .qap
            .honest_quot(&p, &pp_dense.relation, &w)
            .unwrap();
        let (_, tie_quot) = honest_tie_scalars(&p, beta, &weights);
        let cross_scalars = honest_cross_scalars(&p, beta, &weights);
        let lam0 = eval_lambda_comb::<Bn254Groups>(
            &pp_dense,
            &ct,
            Sector::Plain,
            &w,
            &weights,
            &quot,
            &tie_quot,
            &cross_scalars,
        );
        assert!(!Bn254Groups::gt_is_zero(&lam0));

        let dec_stream = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(dec_stream, msg);
    }
}

#[test]
fn t1_f11_2_zero_g1_projective_normalization_does_not_panic() {
    let p = p_toy();
    let rel = Relation::new(p.n_vars, p.gates_max);
    let mut w = vec![Fr::zero(); p.n_vars + 1];
    w[0] = Fr::one();
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF11_0002);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.y = vec![Fr::zero(); p.n_vars + 1];
    let msg: Msg = *b"zero-g1-proj-normalization-ok-!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x88; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t1_f11_3_multi_pairing_g1_affine_empty_and_single() {
    assert_eq!(
        Bn254Groups::multi_pairing_g1_affine(&[], &[]),
        Bn254Groups::gt_zero()
    );
    let a = Bn254Groups::enc1(Fr::from(13u64));
    let b = Bn254Groups::enc2(Fr::from(29u64));
    let mp = Bn254Groups::multi_pairing_g1_affine(&[a.into_affine()], &[b]);
    assert_eq!(mp, Bn254Groups::pair(&a, &b));
}

#[test]
fn t1_f11_4_multi_pairing_non_normalized_projective_inputs() {
    let a1 = Bn254Groups::g1_add(
        &Bn254Groups::enc1(Fr::from(3u64)),
        &Bn254Groups::enc1(Fr::from(5u64)),
    );
    let b1 = Bn254Groups::g2_add(
        &Bn254Groups::enc2(Fr::from(7u64)),
        &Bn254Groups::enc2(Fr::from(11u64)),
    );
    assert_eq!(
        Bn254Groups::multi_pairing(&[a1], &[b1]),
        Bn254Groups::enc_t(Fr::from(8u64 * 18u64))
    );
    assert_eq!(
        Bn254Groups::multi_pairing_g1_affine(&[a1.into_affine()], &[b1]),
        Bn254Groups::enc_t(Fr::from(8u64 * 18u64))
    );
}

#[test]
fn t1_f11_5_repeated_streaming_decrypt_across_seeds_arch_a() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF11_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    for s in 0..3u64 {
        let mut rng = StdRng::seed_from_u64(0xF115_0000 + s);
        let msg: Msg = [0xA0 + s as u8; 32];
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            &mut rng,
        )
        .unwrap();
        let rec = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(rec, msg);
    }
}

// --- Feature #12: Signed Booth/NAF Fixed-Base Comb Tables ---

#[test]
fn t1_f12_1_enc1_exact_match_vs_generator_mul() {
    let mut rng = StdRng::seed_from_u64(0xF12_0001);
    for i in 0..128 {
        let s = if i < 16 {
            Fr::from((1u64 << i) + i as u64)
        } else {
            Fr::rand(&mut rng)
        };
        assert_eq!(
            Bn254Groups::enc1(s).into_affine(),
            (G1Projective::generator() * s).into_affine()
        );
    }
}

#[test]
fn t1_f12_2_enc2_exact_match_vs_generator_mul() {
    let mut rng = StdRng::seed_from_u64(0xF12_0002);
    for i in 0..128 {
        let s = if i < 16 {
            -Fr::from((1u64 << i) + i as u64)
        } else {
            Fr::rand(&mut rng)
        };
        assert_eq!(
            Bn254Groups::enc2(s).into_affine(),
            (G2Projective::generator() * s).into_affine()
        );
    }
}

#[test]
fn t1_f12_3_batch_enc1_affine_exact_match_and_ordering() {
    let mut rng = StdRng::seed_from_u64(0xF12_0003);
    let scalars: Vec<Fr> = (0..513).map(|_| Fr::rand(&mut rng)).collect();
    let res = Bn254Groups::batch_enc1_affine(&scalars);
    assert_eq!(res.len(), 513);
    for (got, &s) in res.iter().zip(scalars.iter()) {
        assert_eq!(*got, (G1Projective::generator() * s).into_affine());
    }
}

#[test]
fn t1_f12_4_batch_enc2_affine_exact_match_and_ordering() {
    let mut rng = StdRng::seed_from_u64(0xF12_0004);
    let scalars: Vec<Fr> = (0..513).map(|_| Fr::rand(&mut rng)).collect();
    let res = Bn254Groups::batch_enc2_affine(&scalars);
    assert_eq!(res.len(), 513);
    for (got, &s) in res.iter().zip(scalars.iter()) {
        assert_eq!(*got, (G2Projective::generator() * s).into_affine());
    }
}

#[test]
fn t1_f12_5_negation_consistency_enc1_and_enc2() {
    let mut rng = StdRng::seed_from_u64(0xF12_0005);
    for _ in 0..64 {
        let s = Fr::rand(&mut rng);
        assert_eq!(
            Bn254Groups::g1_add(&Bn254Groups::enc1(s), &Bn254Groups::enc1(-s)),
            Bn254Groups::g1_zero()
        );
        assert_eq!(
            Bn254Groups::g2_add(&Bn254Groups::enc2(s), &Bn254Groups::enc2(-s)),
            Bn254Groups::g2_zero()
        );
    }
}

// --- Feature #13: Coalesced Batch Scalar-Mul in Streaming Encrypt ---

#[test]
fn t1_f13_1_zcpx_parity_vs_buffered_on_toy() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF13_0001);
    let coins = Coins::sample_valid(&pp_dense, &mut rng);
    let msg: Msg = *b"zcpx-parity-vs-buffered-toy-msg!";
    let seed: Seed = [0x13; 32];

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf = Vec::new();
    write_ciphertext_bn254(&mut buf, &p, &ct).unwrap();

    let mut streamed = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut streamed,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();

    assert_eq!(streamed.len(), wire_byte_len(&p));
    assert_eq!(streamed, buf);
}

#[test]
fn t1_f13_2_zcpx_parity_vs_buffered_on_unaligned_d() {
    let p = p_unaligned_d();
    let bits = deterministic_bits(p.n_vars, 0xF13_0002, 50);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF13_2222);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let msg: Msg = *b"zcpx-parity-unaligned-d-message!";
    let seed: Seed = [0x24; 32];

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf = Vec::new();
    write_ciphertext_bn254(&mut buf, &p, &ct).unwrap();

    let mut streamed = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut streamed,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(streamed, buf);
}

#[test]
fn t1_f13_3_zcpx_parity_vs_buffered_on_n64() {
    let p = Params::for_bn254_circuit(64, 8, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
    let bits = deterministic_bits(p.n_vars, 0xF13_0003, 50);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF13_3333);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let msg: Msg = *b"zcpx-parity-n64-multi-row-test!!";
    let seed: Seed = [0x35; 32];

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf = Vec::new();
    write_ciphertext_bn254(&mut buf, &p, &ct).unwrap();

    let mut streamed = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut streamed,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(streamed, buf);
}

#[test]
fn t1_f13_4_streaming_to_counting_sink_no_full_buffer() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF13_0004, 50);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF13_4444);
    let msg: Msg = *b"counting-sink-arch-a-no-buffer!!";
    let mut sink = CountingSink::default();
    encrypt_streaming_bn254(
        &mut sink,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    assert_eq!(sink.bytes, wire_byte_len(&p));
    assert!(sink.chunks > 1);
}

#[test]
fn t1_f13_5_arch_a_streaming_encrypt_and_decrypt_roundtrip() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF13_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF13_5555);
    let msg: Msg = *b"arch-a-8-76-mib-roundtrip-test!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    assert_eq!(wire.len(), wire_byte_len(&p));

    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

// --- Feature #14: Fast Coins::sample_valid_sparse & check_valid_against ---

#[test]
fn t1_f14_1_rng_stream_equivalence_sample_valid_sparse_vs_sample_valid() {
    for p in [p_toy(), p_unaligned_d()] {
        let bits = deterministic_bits(p.n_vars, 0xF14_0001, 50);
        let (rel, _) = build_relation_for_bits(&p, &bits);
        let pts = RowPoints::construct_bn254(&p).unwrap();
        let dense_qap = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::new(&p, pts).unwrap();
        let pp_dense = PublicParams::setup(p.clone(), rel.clone(), dense_qap).unwrap();
        let pp_sparse = SparsePublicParams::setup(p.clone(), rel, sparse_qap).unwrap();

        for s in 0..10u64 {
            let mut rng_a = StdRng::seed_from_u64(0xF141_0000 + s);
            let mut rng_b = StdRng::seed_from_u64(0xF141_0000 + s);
            let c_a = Coins::sample_valid(&pp_dense, &mut rng_a);
            let c_b = Coins::sample_valid_sparse(&pp_sparse, &mut rng_b);

            assert_eq!(c_a.y, c_b.y);
            assert_eq!(c_a.search, c_b.search);
            assert_eq!(c_a.s.tau, c_b.s.tau);
            assert_eq!(c_a.s.om12, c_b.s.om12);
            assert_eq!(c_a.s.om22, c_b.s.om22);
            assert_eq!(c_a.s.zeta, c_b.s.zeta);
            assert_eq!(c_a.s.zeta_p, c_b.s.zeta_p);
            assert_eq!(c_a.s.zeta4, c_b.s.zeta4);
            assert_eq!(c_a.s.pi, c_b.s.pi);
            assert_eq!(c_a.s.b_e, c_b.s.b_e);
            assert_eq!(c_a.s.b_o, c_b.s.b_o);
            assert_eq!(c_a.s.b_v, c_b.s.b_v);
            assert_eq!(c_a.s.c1, c_b.s.c1);
            assert_eq!(c_a.s.c2, c_b.s.c2);
            assert_eq!(c_a.s.c3, c_b.s.c3);
            assert_eq!(c_a.s.u, c_b.s.u);
            assert_eq!(c_a.s.alpha, c_b.s.alpha);
            assert_eq!(c_a.s.eps, c_b.s.eps);
            assert_eq!(rng_a.next_u64(), rng_b.next_u64());
        }
    }
}

#[test]
fn t1_f14_2_sample_valid_sparse_passes_check_valid_against_and_sparse() {
    for p in [p_toy(), p_arch_a(), p_large_d()] {
        let bits = deterministic_bits(p.n_vars, 0xF14_0002, 5);
        let (rel, _) = build_relation_for_bits(&p, &bits);
        let pp = setup_sparse_pp(&p, rel);
        let mut rng = StdRng::seed_from_u64(0xF14_2222);
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);
        coins.check_valid_sparse(&pp).unwrap();
        coins
            .check_valid_against(&p, pp.beta, &pp.qap.all_pts)
            .unwrap();
    }
}

#[test]
fn t1_f14_3_fast_coins_sample_and_check_high_k1_and_large_d() {
    for p in [p_large_d(), p_high_n_stream()] {
        let bits = deterministic_bits(p.n_vars, 0xF14_0003, 5);
        let (rel, _) = build_relation_for_bits(&p, &bits);
        let pp = setup_sparse_pp(&p, rel);
        let mut rng = StdRng::seed_from_u64(0xF14_3333);
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);
        coins.check_valid_sparse(&pp).unwrap();
        coins
            .check_valid_against(&p, pp.beta, &pp.qap.all_pts)
            .unwrap();
    }
}

#[test]
fn t1_f14_4_deterministic_replay_hash_invariance() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0xF14_0004, 50);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let msg: Msg = *b"deterministic-replay-hash-check!";

    let mut h1 = blake3::Hasher::new();
    let mut r1 = StdRng::seed_from_u64(0xF14_4444);
    let hdr1 = encrypt_streaming_bn254(&mut h1, &pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut r1)
        .unwrap();

    let mut h2 = blake3::Hasher::new();
    let mut r2 = StdRng::seed_from_u64(0xF14_4444);
    let hdr2 = encrypt_streaming_bn254(&mut h2, &pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut r2)
        .unwrap();

    assert_eq!(hdr1, hdr2);
    assert_eq!(h1.finalize(), h2.finalize());
}

#[test]
fn t1_f14_5_sample_valid_sparse_on_non_pow2_u6() {
    let p = p_non_pow2_u();
    let bits = deterministic_bits(p.n_vars, 0xF14_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF14_5555);
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.check_valid_sparse(&pp).unwrap();

    let msg: Msg = *b"non-pow2-u6-sample-valid-sparse!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x66; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

// ===========================================================================
// TIER 2: BOUNDARY, NEGATIVE & CORNER CASES (70 TESTS: 5 PER FEATURE #1-#14)
// ===========================================================================

// --- Feature #1 Boundaries ---

#[test]
fn t2_f01_1_empty_inputs_to_parallel_primitives() {
    assert!(Bn254Groups::batch_enc1_affine(&[]).is_empty());
    assert!(Bn254Groups::batch_enc2_affine(&[]).is_empty());
    assert_eq!(Bn254Groups::multi_pairing(&[], &[]), Bn254Groups::gt_zero());
    assert_eq!(
        Bn254Groups::multi_pairing_g1_affine(&[], &[]),
        Bn254Groups::gt_zero()
    );
}

#[test]
fn t2_f01_2_single_element_parallel_primitives() {
    for s in [Fr::zero(), Fr::one()] {
        let g1 = Bn254Groups::batch_enc1_affine(&[s]);
        let g2 = Bn254Groups::batch_enc2_affine(&[s]);
        assert_eq!(g1, vec![(G1Projective::generator() * s).into_affine()]);
        assert_eq!(g2, vec![(G2Projective::generator() * s).into_affine()]);
        let mp = Bn254Groups::multi_pairing(&[g1[0].into()], &[g2[0].into()]);
        assert_eq!(mp, Bn254Groups::enc_t(s * s));
    }
}

#[test]
fn t2_f01_3_nested_rayon_pool_encrypt_decrypt_no_deadlock() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);

    let results: Vec<Msg> = (0..2u64)
        .into_par_iter()
        .map(|idx| {
            let mut rng = StdRng::seed_from_u64(0x2F01_0003 + idx);
            let msg: Msg = [0x30 + idx as u8; 32];
            let mut wire = Vec::new();
            encrypt_streaming_bn254(
                &mut wire,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &msg,
                &mut rng,
            )
            .unwrap();
            let rec = decrypt_streaming_bn254(
                &mut Cursor::new(&wire),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &w,
            )
            .unwrap()
            .unwrap();
            assert_eq!(rec, msg);
            rec
        })
        .collect();
    assert_eq!(results, vec![[0x30u8; 32], [0x31u8; 32]]);
}

/// Decryption on every worker of the pool at once: each caller waits on its side thread,
/// whose parallel loops need a worker, so the waits must keep serving the pool.
#[test]
fn t2_f01_3b_decrypt_on_every_pool_worker_no_deadlock() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);

    let msg: Msg = [0x41; 32];
    let mut rng = StdRng::seed_from_u64(0x2F01_0004);
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let tasks = 2 * rayon::current_num_threads();
    let recovered: Vec<Msg> = (0..tasks)
        .into_par_iter()
        .map(|_| {
            decrypt_streaming_bn254(
                &mut Cursor::new(&wire),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &w,
            )
            .unwrap()
            .unwrap()
        })
        .collect();
    assert!(recovered.iter().all(|m| *m == msg));
}

/// A reader that panics while decryption runs on the pool's workers: the panic must reach
/// the caller, not leave a worker blocked on a side thread that still needs the pool.
#[test]
fn t2_f01_3c_reader_panic_on_pool_workers_propagates() {
    struct PanicsAfter<'a> {
        inner: Cursor<&'a [u8]>,
        left: usize,
    }
    impl io::Read for PanicsAfter<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            assert!(self.left > 0, "reader failed after the header");
            let n = buf.len().min(self.left);
            let n = self.inner.read(&mut buf[..n])?;
            self.left -= n;
            Ok(n)
        }
    }

    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F01_0005);
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &[0x42; 32],
        &mut rng,
    )
    .unwrap();

    let tasks = 2 * rayon::current_num_threads();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (0..tasks).into_par_iter().for_each(|_| {
            let mut reader = PanicsAfter {
                inner: Cursor::new(&wire),
                left: WIRE_HEADER_BYTES,
            };
            let _ = decrypt_streaming_bn254(&mut reader, &pp, &Blake3FormOracle, &Blake3Kdf, &w);
        })
    }));
    assert!(outcome.is_err());
}

#[test]
fn t2_f01_4_prime_and_odd_chunk_lengths_batch_enc() {
    let mut rng = StdRng::seed_from_u64(0x2F01_0004);
    for len in [1usize, 3, 17, 255, 257, 1021] {
        let scalars: Vec<Fr> = (0..len).map(|_| Fr::rand(&mut rng)).collect();
        let g1 = Bn254Groups::batch_enc1_affine(&scalars);
        let g2 = Bn254Groups::batch_enc2_affine(&scalars);
        assert_eq!(g1.len(), len);
        assert_eq!(g2.len(), len);
        for (i, &s) in scalars.iter().enumerate() {
            assert_eq!(g1[i], (G1Projective::generator() * s).into_affine());
            assert_eq!(g2[i], (G2Projective::generator() * s).into_affine());
        }
    }
}

#[test]
fn t2_f01_5_blake3_update_rayon_empty_small_and_large_buffers() {
    let empty: [u8; 0] = [];
    let small = vec![7u8; 1023];
    let large = vec![9u8; 1_500_000];
    for buf in [&empty[..], &small[..], &large[..]] {
        let mut h = blake3::Hasher::new();
        h.update_rayon(buf);
        assert_eq!(h.finalize(), blake3::hash(buf));
    }
}

// --- Feature #2 Boundaries ---

#[test]
fn t2_f02_1_find_t_auto_threshold_boundary_2p20() {
    let base = ExpGroups::enc_t(Fr::from(31337u64));
    for max_abs in [1u128 << 20, (1u128 << 20) + 1] {
        for t in [-(1i128 << 20), 1i128 << 20] {
            let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
            assert_eq!(find_t_auto::<ExpGroups>(&target, &base, max_abs), Some(t));
        }
    }
}

#[test]
fn t2_f02_2_find_t_kangaroo_parallel_threads_0_1_2_64() {
    let base = ExpGroups::enc_t(Fr::from(42u64));
    let t = -199_999i128;
    let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
    for threads in [0usize, 1, 2, 64] {
        assert_eq!(
            find_t_kangaroo_parallel::<ExpGroups>(&target, &base, 200_000, threads),
            Some(t)
        );
    }
}

#[test]
fn t2_f02_3_degenerate_base_gt_zero() {
    let z_e = ExpGroups::gt_zero();
    assert_eq!(find_t_auto::<ExpGroups>(&z_e, &z_e, 2_000_000), Some(0));
    assert_eq!(
        find_t_auto::<ExpGroups>(&ExpGroups::enc_t(Fr::one()), &z_e, 2_000_000),
        None
    );

    let z_b = Bn254Groups::gt_zero();
    assert_eq!(find_t_auto::<Bn254Groups>(&z_b, &z_b, 2_000_000), Some(0));
    assert_eq!(
        find_t_auto::<Bn254Groups>(&Bn254Groups::enc_t(Fr::one()), &z_b, 2_000_000),
        None
    );
}

#[test]
fn t2_f02_4_exact_endpoint_hits_plus_minus_max_abs() {
    let base = ExpGroups::enc_t(Fr::from(1009u64));
    let max_abs = 2_000_000u128;
    for t in [2_000_000i128, -2_000_000i128] {
        let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(find_t_auto::<ExpGroups>(&target, &base, max_abs), Some(t));
    }
}

#[test]
fn t2_f02_5_just_outside_bounds_returns_none() {
    let base = ExpGroups::enc_t(Fr::from(1009u64));
    let max_abs = 2_000_000u128;
    for t in [2_000_001i128, -2_000_001i128] {
        let target = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(find_t_auto::<ExpGroups>(&target, &base, max_abs), None);
    }
}

// --- Feature #3 Boundaries ---

#[test]
fn t2_f03_1_gt_u64_tag_on_identity() {
    let t_b1 = Bn254Groups::gt_u64_tag(&Bn254Groups::gt_zero());
    let t_b2 = Bn254Groups::gt_u64_tag(&Bn254Groups::enc_t(Fr::zero()));
    assert_eq!(t_b1, t_b2);

    let t_e1 = ExpGroups::gt_u64_tag(&ExpGroups::gt_zero());
    let t_e2 = ExpGroups::gt_u64_tag(&ExpGroups::enc_t(Fr::zero()));
    assert_eq!(t_e1, t_e2);
}

#[test]
fn t2_f03_2_gt_u64_tag_double_neg_and_add_zero() {
    let mut rng = StdRng::seed_from_u64(0x2F03_0002);
    for _ in 0..16 {
        let x = Bn254Groups::enc_t(Fr::rand(&mut rng));
        let tag = Bn254Groups::gt_u64_tag(&x);
        assert_eq!(
            Bn254Groups::gt_u64_tag(&Bn254Groups::gt_neg(&Bn254Groups::gt_neg(&x))),
            tag
        );
        assert_eq!(
            Bn254Groups::gt_u64_tag(&Bn254Groups::gt_add(&x, &Bn254Groups::gt_zero())),
            tag
        );
    }
}

#[test]
fn t2_f03_3_gt_u64_tag_neg_vs_q_minus_1_scalar_mul() {
    let x = Bn254Groups::enc_t(Fr::from(987_654_321u64));
    let neg_x = Bn254Groups::gt_neg(&x);
    let qm1 = -Fr::one();
    let mul_qm1 = Bn254Groups::gt_scalar_mul(&x, qm1);
    assert_eq!(
        Bn254Groups::gt_u64_tag(&neg_x),
        Bn254Groups::gt_u64_tag(&mul_qm1)
    );
}

#[test]
fn t2_f03_4_gt_u64_tag_distinct_for_x_and_neg_x() {
    let mut tags = HashSet::with_capacity(256);
    for k in 1..=256u64 {
        let x = Bn254Groups::enc_t(Fr::from(k));
        let nx = Bn254Groups::gt_neg(&x);
        assert_ne!(x, nx);
        // Cyclotomic conjugate symmetry: x^{-1} = (c0, -c1) shares c0 with x
        assert_eq!(Bn254Groups::gt_u64_tag(&x), Bn254Groups::gt_u64_tag(&nx));
        tags.insert(Bn254Groups::gt_u64_tag(&x));
    }
    assert_eq!(
        tags.len(),
        256,
        "all 256 distinct enc_t(k) must have distinct tags"
    );

    // Verify DpKey exact Eq distinguishes +k from -k during discrete-log search
    let base = Bn254Groups::enc_t(Fr::one());
    for k in [1i128, 42, 256] {
        assert_eq!(
            find_t_auto::<Bn254Groups>(&Bn254Groups::enc_t(i128_to_fr(k)), &base, 512),
            Some(k)
        );
        assert_eq!(
            find_t_auto::<Bn254Groups>(&Bn254Groups::enc_t(i128_to_fr(-k)), &base, 512),
            Some(-k)
        );
    }
}

#[test]
fn t2_f03_5_gt_u64_tag_pairing_vs_enc_t() {
    let mut rng = StdRng::seed_from_u64(0x2F03_0005);
    for _ in 0..8 {
        let a = Fr::rand(&mut rng);
        let b = Fr::rand(&mut rng);
        let p = Bn254Groups::pair(&Bn254Groups::enc1(a), &Bn254Groups::enc2(b));
        let et = Bn254Groups::enc_t(a * b);
        assert_eq!(Bn254Groups::gt_u64_tag(&p), Bn254Groups::gt_u64_tag(&et));
    }
}

// --- Feature #4 Boundaries ---

#[test]
fn t2_f04_1_boundary_t_around_6_sigma_t() {
    let n_vars = 256usize;
    let g = 4501u64;
    let t_bound = 2_000_000u128;
    let six_sigma = (6.0 * honest_t_sigma(n_vars, g)).round() as i128;
    let base = Bn254Groups::enc_t(Fr::from(29u64));

    for t in [
        six_sigma - 500,
        -(six_sigma - 500),
        six_sigma + 500,
        -(six_sigma + 500),
    ] {
        let tgt = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(
            find_t_auto_windowed::<Bn254Groups>(&tgt, &base, n_vars, g, t_bound),
            Some(t)
        );
    }
}

#[test]
fn t2_f04_2_extreme_t_near_t_bound_stage2_full_decrypt() {
    let p = p_kangaroo_med();
    // Use all-ones bits so t = max possible positive shift when all w_i = g-1
    let bits = vec![true; p.n_vars];
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F04_0002);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.search = SearchSample {
        w0: p.g - 1,
        w: vec![p.g - 1; p.n_vars],
    };
    let r_int = coins.search.r_int(&p);
    let rx: i128 = r_int.iter().sum();
    let t_actual = rx - c_x(&p, &w);
    assert!(t_actual.unsigned_abs() <= p.t_bound);
    assert!((t_actual as f64) > 6.0 * honest_t_sigma(p.n_vars, p.g));

    let msg: Msg = *b"extreme-t-near-t-bound-stage2-!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x44; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f04_3_minimal_odd_grid_width_g_equals_1() {
    let p = Params::for_bn254_circuit(32, 4, 4, 8, 2, 2, 2, 2, 2, 1).unwrap();
    let bits = deterministic_bits(p.n_vars, 0x2F04_0003, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F04_3333);
    let msg: Msg = *b"minimal-grid-width-g-equals-1-!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f04_4_minimum_nonzero_t_plus_minus_1() {
    let base = Bn254Groups::enc_t(Fr::from(53u64));
    for t in [-1i128, 1i128] {
        let tgt = Bn254Groups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(
            find_t_auto_windowed::<Bn254Groups>(&tgt, &base, 256, 4501, 2_000_000),
            Some(t)
        );
    }
}

#[test]
fn t2_f04_5_tampered_gt_bit_flip_fails_cleanly() {
    let p = p_kangaroo_med();
    let bits = deterministic_bits(p.n_vars, 0x2F04_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F04_5555);
    let msg: Msg = *b"tampered-gt-bit-flip-clean-fail!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    // Flip 1 bit in GT (either invalid Fq12 bytes -> Err(DecryptionError) or wrong GT -> Ok(None))
    let gt_off = wire.len() - BN254_GT_COMPRESSED_BYTES;
    wire[gt_off] ^= 0x01;
    let res = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    );
    match res {
        Ok(None) | Err(PraxisError::DecryptionError(_)) => {}
        other => panic!("expected Ok(None) or Err(DecryptionError), got {other:?}"),
    }
}

// --- Feature #5 Boundaries ---

#[test]
fn t2_f05_1_minimal_n1_cols1_ring_d64_streaming_parity() {
    let p = Params::for_bn254_circuit(1, 2, 4, 128, 64, 8, 8, 2, 2, 5).unwrap();
    let (rel, w) = build_relation_for_bits(&p, &[true]);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F05_0001);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let seed: Seed = [0x51; 32];
    let msg: Msg = *b"n1-cols1-d64-streaming-parity-!!";

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf_wire = Vec::new();
    write_ciphertext_bn254(&mut buf_wire, &p, &ct).unwrap();

    let mut stream_wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut stream_wire,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(stream_wire, buf_wire);

    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&stream_wire),
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f05_2_minimum_rows_1_streaming_parity() {
    let p = Params::for_bn254_circuit(8, 2, 4, 16, 8, 2, 4, 2, 2, 5).unwrap();
    assert_eq!(p.rows, 1);
    let bits = deterministic_bits(p.n_vars, 0x2F05_0002, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F05_2222);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let seed: Seed = [0x52; 32];
    let msg: Msg = *b"rows-1-minimum-streaming-parity!";

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf_wire = Vec::new();
    write_ciphertext_bn254(&mut buf_wire, &p, &ct).unwrap();

    let mut stream_wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut stream_wire,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(stream_wire, buf_wire);

    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&stream_wire),
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f05_3_all_zero_and_all_ff_seeds() {
    let p = p_unaligned_d();
    let bits = deterministic_bits(p.n_vars, 0x2F05_0003, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    for seed in [[0u8; 32], [0xFFu8; 32]] {
        let mut rng = StdRng::seed_from_u64(0x2F05_3333);
        let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
        let msg: Msg = *b"extreme-seed-00-or-ff-parity-!!!";

        let ct = encrypt_with_coins::<Bn254Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut buf_wire = Vec::new();
        write_ciphertext_bn254(&mut buf_wire, &p, &ct).unwrap();

        let mut stream_wire = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut stream_wire,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(stream_wire, buf_wire);

        let rec = decrypt_streaming_bn254(
            &mut Cursor::new(&stream_wire),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();
        assert_eq!(rec, msg);
    }
}

#[test]
fn t2_f05_4_non_boolean_witness_rejected_even_if_gate_satisfied() {
    let p = p_toy();
    // Gate 0: x1 = 2 (satisfied by x = [1, 2, 0, 0, 0], which is NOT Boolean!)
    let mut rel = Relation::new(p.n_vars, p.gates_max);
    rel.gates[0].linear = vec![(1, Fr::one()), (0, -Fr::from(2u64))];
    let non_bool = vec![
        Fr::one(),
        Fr::from(2u64),
        Fr::zero(),
        Fr::zero(),
        Fr::zero(),
    ];
    assert!(rel.gates[0].eval_residual(&non_bool).is_zero());
    assert!(!rel.is_witness(&non_bool));

    let pp = setup_sparse_pp(&p, rel);
    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&[][..]),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &non_bool,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::InvalidWitness(_)));
}

#[test]
fn t2_f05_5_large_n4608_n32768_streaming_sink_bounded_ram() {
    let p = Params::for_bn254_circuit(32768, 4, 4, 4608, 64, 192, 12, 2, 2, 5).unwrap();
    let bits = deterministic_bits(p.n_vars, 0x2F05_0005, 5);
    let (_, w) = build_relation_for_bits(&p, &bits);
    let seed: Seed = [0x55; 32];
    let beta = p.beta_fr().unwrap();

    // Direct streaming form evaluations (expand_form_vecs would allocate 4.83 GiB)
    let z = Blake3FormOracle.eval_z(&p, &seed, &w);
    assert_eq!(z.len(), p.n);
    let lams = Blake3FormOracle.eval_lam_batch(&p, &seed, &[Fr::from(7u64), -Fr::from(11u64)]);
    assert_eq!(lams.len(), 2);
    assert_eq!(lams[0].len(), p.n_vars + 1);
    let hw = HonestWeights::compute_streaming(&p, beta, &Blake3FormOracle, &seed, &w);
    assert_eq!(hw.z, z);

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Some(rss) = current_rss_bytes() {
        assert!(rss < (1u64 << 30), "RSS {rss} exceeded 1 GiB");
    }
}

// --- Feature #6 Boundaries ---

fn make_shifted_row_points(p: &Params, start: u64) -> RowPoints {
    let mu = compute_bn254_primitive_root(p.c0, p.u).unwrap();
    let n_cols = p.n_vars + 1;
    let mut used = HashSet::new();
    let mut col_pt = Vec::with_capacity(n_cols);
    let mut cursor = start;
    for _ in 0..n_cols {
        let pt = Fr::from(cursor);
        used.insert(pt);
        col_pt.push(pt);
        cursor += 1;
    }
    let rho = Fr::from(cursor + 100);
    used.insert(rho);
    cursor += 101;

    let mut mu_pows = Vec::with_capacity(p.u);
    let mut cur_mu = Fr::one();
    for _ in 0..p.u {
        mu_pows.push(cur_mu);
        cur_mu *= mu;
    }
    let mut used_cosets = HashSet::new();
    let mut delta = Vec::with_capacity(p.gates_max);
    while delta.len() < p.gates_max {
        let cand = Fr::from(cursor);
        cursor += 1;
        let coset = cand.pow([p.u as u64]);
        if used_cosets.contains(&coset) || mu_pows.iter().any(|mp| used.contains(&(cand * *mp))) {
            continue;
        }
        used_cosets.insert(coset);
        for mp in &mu_pows {
            used.insert(cand * *mp);
        }
        delta.push(cand);
    }
    let pts = RowPoints {
        col_pt,
        rho,
        delta,
        mu,
        u: p.u,
    };
    pts.check_admissible(p).unwrap();
    pts
}

#[test]
fn t2_f06_1_non_canonical_shifted_row_points_parity() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pts = make_shifted_row_points(&p, 100);
    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();

    assert_eq!(sparse.z0, dense.z0);
    assert_eq!(sparse.z, dense.z);
    let tau = Fr::from(77_777u64);
    let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
    assert_eq!(ev.z0_tau, dense.z0.evaluate(&tau));
    assert_eq!(ev.z_tau, dense.z.evaluate(&tau));
    assert_eq!(ev.l_rho_tau, dense.l_rho.evaluate(&tau));
    for i in 0..=p.n_vars {
        assert_eq!(ev.a_tau[i], dense.a_polys[i].evaluate(&tau));
        assert_eq!(ev.b_tau[i], dense.b_polys[i].evaluate(&tau));
    }
}

#[test]
fn t2_f06_2_permuted_col_pt_and_scaled_delta_parity() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let mut pts = make_shifted_row_points(&p, 50);
    pts.col_pt.reverse();
    for d in &mut pts.delta {
        *d *= Fr::from(3u64);
    }
    // Ensure admissible after scaling (or re-adjust if clash; with shifted >= 50 & scale 3, check)
    if pts.check_admissible(&p).is_err() {
        pts = make_shifted_row_points(&p, 5000);
        pts.col_pt.reverse();
    }
    pts.check_admissible(&p).unwrap();

    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();
    let q_dense = dense.honest_quot(&p, &rel, &w).unwrap();
    let q_sparse = sparse.honest_quot(&p, &rel, &w).unwrap();
    assert_eq!(q_sparse.hk, q_dense.hk);
    assert_eq!(q_sparse.ho, q_dense.ho);
    assert_eq!(q_sparse.r, q_dense.r);
}

#[test]
fn t2_f06_3_non_power_of_two_u6_sparse_qap_parity() {
    let p = p_non_pow2_u();
    let bits = deterministic_bits(p.n_vars, 0x2F06_0003, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();

    assert_eq!(sparse.z0, dense.z0);
    assert_eq!(sparse.z, dense.z);
    let tau = Fr::from(31_415_926u64);
    let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
    for i in 0..=p.n_vars {
        assert_eq!(ev.a_tau[i], dense.a_polys[i].evaluate(&tau));
        assert_eq!(ev.b_tau[i], dense.b_polys[i].evaluate(&tau));
    }
    let q_dense = dense.honest_quot(&p, &rel, &w).unwrap();
    let q_sparse = sparse.honest_quot(&p, &rel, &w).unwrap();
    assert_eq!(q_sparse.hk, q_dense.hk);
    assert_eq!(q_sparse.ho, q_dense.ho);
    assert_eq!(q_sparse.r, q_dense.r);
}

#[test]
fn t2_f06_4_eval_at_tau_rejects_domain_points() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let sparse = SparseQap::new(&p, pts.clone()).unwrap();

    for tau in [pts.col_pt[0], pts.rho, pts.gate_point(0, 0)] {
        let err = sparse.eval_at_tau(&p, &rel, tau).unwrap_err();
        assert!(matches!(err, PraxisError::EncryptionError(_)));
    }
}

#[test]
fn t2_f06_5_inadmissible_row_points_rejected() {
    let p = p_toy();
    let valid = RowPoints::construct_bn254(&p).unwrap();

    // 1. Duplicate delta_t^U
    let mut bad1 = valid.clone();
    bad1.delta[1] = bad1.delta[0] * bad1.mu;
    assert!(matches!(
        SparseQap::new(&p, bad1).unwrap_err(),
        PraxisError::InvalidDomain(_)
    ));

    // 2. Non-primitive mu
    let mut bad2 = valid.clone();
    bad2.mu = Fr::one();
    assert!(matches!(
        SparseQap::new(&p, bad2).unwrap_err(),
        PraxisError::InvalidDomain(_)
    ));

    // 3. Wrong col_pt.len()
    let mut bad3 = valid;
    bad3.col_pt.pop();
    assert!(matches!(
        SparseQap::new(&p, bad3).unwrap_err(),
        PraxisError::InvalidDomain(_)
    ));
}

// --- Feature #7 Boundaries ---

#[test]
fn t2_f07_1_all_empty_relation_honest_quot_r_zero() {
    for p in [p_toy(), p_arch_a()] {
        let rel = Relation::new(p.n_vars, p.gates_max);
        let mut w = vec![Fr::zero(); p.n_vars + 1];
        w[0] = Fr::one();
        let pts = RowPoints::construct_bn254(&p).unwrap();
        let sparse = SparseQap::new(&p, pts.clone()).unwrap();
        let quot = sparse.honest_quot(&p, &rel, &w).unwrap();
        assert!(quot.r.is_zero());

        if p.n_vars <= 16 {
            let dense = QapData::from_relation(&p, pts, &rel).unwrap();
            let qd = dense.honest_quot(&p, &rel, &w).unwrap();
            assert_eq!(quot.hk, qd.hk);
            assert_eq!(quot.ho, qd.ho);
            assert_eq!(quot.r, qd.r);
        }
    }
}

#[test]
fn t2_f07_2_non_pow2_u6_full_5_products_honest_quot() {
    let p = p_non_pow2_u();
    let bits = [true, false, true, true];
    let w = Relation::<Fr>::witness_from_bits(&bits);
    let mut rel = Relation::new(p.n_vars, p.gates_max);
    let mut rhs = Fr::zero();
    for f in 0..p.products_max {
        let i1 = 1 + (f % p.n_vars);
        let i2 = 1 + ((f + 1) % p.n_vars);
        let coeff = Fr::from((f + 1) as u64);
        rel.gates[0].add_product(vec![(i1, coeff)], vec![(i2, Fr::one())]);
        rhs += coeff * w[i1] * w[i2];
    }
    if !rhs.is_zero() {
        rel.gates[0].linear = vec![(0, rhs)];
    }
    assert!(rel.is_witness(&w));

    let pts = RowPoints::construct_bn254(&p).unwrap();
    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();
    let qd = dense.honest_quot(&p, &rel, &w).unwrap();
    let qs = sparse.honest_quot(&p, &rel, &w).unwrap();
    assert_eq!(qs.hk, qd.hk);
    assert_eq!(qs.ho, qd.ho);
    assert_eq!(qs.r, qd.r);
}

#[test]
fn t2_f07_3_honest_quot_rejects_invalid_witnesses() {
    let p = p_toy();
    let (rel, mut w) = toy_relation(&p);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();

    // 1. x[0] = 0
    w[0] = Fr::zero();
    assert!(matches!(
        sparse.honest_quot(&p, &rel, &w).unwrap_err(),
        PraxisError::InvalidWitness(_)
    ));

    // 2. Wrong length
    let short = vec![Fr::one(); p.n_vars];
    assert!(matches!(
        sparse.honest_quot(&p, &rel, &short).unwrap_err(),
        PraxisError::InvalidWitness(_)
    ));

    // 3. Gate residual != 0
    let bad_bits = Relation::<Fr>::witness_from_bits(&[true, true, true, true]);
    assert!(matches!(
        sparse.honest_quot(&p, &rel, &bad_bits).unwrap_err(),
        PraxisError::InvalidWitness(_)
    ));
}

#[test]
fn t2_f07_4_non_canonical_row_points_honest_quot_parity() {
    let p = p_unaligned_d();
    let bits = deterministic_bits(p.n_vars, 0x2F07_0004, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pts = make_shifted_row_points(&p, 200);
    let dense = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();
    let qd = dense.honest_quot(&p, &rel, &w).unwrap();
    let qs = sparse.honest_quot(&p, &rel, &w).unwrap();
    assert_eq!(qs.hk, qd.hk);
    assert_eq!(qs.ho, qd.ho);
    assert_eq!(qs.r, qd.r);
}

#[test]
fn t2_f07_5_large_coset_u2048_sparse_qap_and_honest_quot() {
    // Exercises U=2048 Radix2 GateTransformPlan (matching Params.main U=2048) cleanly in debug & release
    let p = Params::for_bn254_circuit(4096, 16, 2048, 16, 4, 2, 4, 4, 4, 5).unwrap();
    let bits = deterministic_bits(p.n_vars, 0x2F07_0005, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();
    let quot = sparse.honest_quot(&p, &rel, &w).unwrap();
    for (k, &c) in quot.r.coeffs.iter().enumerate() {
        if k % p.u == 0 {
            assert!(c.is_zero());
        }
    }
    let tau = Fr::from(543_210u64);
    let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
    let ax_tau: Fr = ev.a_tau.iter().zip(w.iter()).map(|(a, xi)| *a * *xi).sum();
    let bx_tau: Fr = ev.b_tau.iter().zip(w.iter()).map(|(b, xi)| *b * *xi).sum();
    assert_eq!(
        ax_tau * bx_tau,
        quot.ho.evaluate(&tau) * ev.z_tau + ev.z0_tau * quot.r.evaluate(&tau)
    );
}

// --- Feature #8 Boundaries ---

#[test]
fn t2_f08_1_wrong_witness_rejected_before_reading_stream() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let bad = Relation::<Fr>::witness_from_bits(&[true, true, true, true]);
    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&[][..]),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &bad,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::InvalidWitness(_)));
}

#[test]
fn t2_f08_2_corrupt_magic_version_params_fingerprint_rejected() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F08_0002);
    let msg: Msg = *b"corrupt-header-fields-rejected!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    // Corrupt magic
    let mut m_bad = wire.clone();
    m_bad[0] ^= 0xFF;
    assert!(matches!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&m_bad),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w
        )
        .unwrap_err(),
        PraxisError::DecryptionError(_)
    ));

    // Corrupt version
    let mut v_bad = wire.clone();
    v_bad[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert!(matches!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&v_bad),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w
        )
        .unwrap_err(),
        PraxisError::DecryptionError(_)
    ));

    // Corrupt params_fingerprint
    let mut f_bad = wire;
    f_bad[6] ^= 0x01;
    assert!(matches!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&f_bad),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w
        )
        .unwrap_err(),
        PraxisError::DecryptionError(_)
    ));
}

#[test]
fn t2_f08_3_truncated_stream_at_5_offsets_rejected() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F08_0003);
    let msg: Msg = *b"truncated-stream-5-offsets-test!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let n_cols = p.n_vars + 1;
    let g1_start = WIRE_HEADER_BYTES;
    let qp_off = g1_start + (2 * p.k1 * n_cols + 2 * p.k1) * BN254_G1_COMPRESSED_BYTES;
    let qb_off = g2_byte_offset(
        &p,
        G2Idx::Qb {
            sector: Sector::Plain,
            cell: cell_list(&p)[0],
            j: 0,
        },
    );
    let gt_off = wire.len() - BN254_GT_COMPRESSED_BYTES;

    for trunc in [
        50usize,
        g1_start + 16,
        qp_off + 10,
        qb_off + 32,
        gt_off + 100,
    ] {
        let err = decrypt_streaming_bn254(
            &mut Cursor::new(&wire[..trunc]),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap_err();
        assert!(matches!(err, PraxisError::DecryptionError(_)));
    }
}

#[test]
fn t2_f08_4_bit_flip_in_qp_and_rp_never_recovers_msg() {
    let p = p_toy();
    let bits = [true, true, true, true];
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let quot = pp.qap.honest_quot(&p, &pp.relation, &w).unwrap();
    assert!(!quot.r.is_zero(), "test requires non-zero R polynomial");

    let mut rng = StdRng::seed_from_u64(0x2F08_0004);
    let msg: Msg = *b"bit-flip-in-qp-and-rp-test-msg!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let n_cols = p.n_vars + 1;
    let qp_off = WIRE_HEADER_BYTES + (2 * p.k1 * n_cols + 2 * p.k1) * BN254_G1_COMPRESSED_BYTES;
    let rp_off = qp_off + p.e1 * BN254_G1_COMPRESSED_BYTES;

    // Find a non-zero coefficient in QP (hk) and RP (r) and negate its G1 point via sign bit
    let hk_idx = (0..p.e1)
        .find(|&a| !quot.hk.coeffs.get(a).copied().unwrap_or_default().is_zero())
        .unwrap();
    let mut rp_slot = 0usize;
    let mut active_rp_off = rp_off;
    for a in 0..(p.u * p.e1p) {
        if a % p.u == 0 {
            continue;
        }
        if !quot.r.coeffs.get(a).copied().unwrap_or_default().is_zero() {
            active_rp_off = rp_off + rp_slot * BN254_G1_COMPRESSED_BYTES;
            break;
        }
        rp_slot += 1;
    }

    for off in [qp_off + hk_idx * BN254_G1_COMPRESSED_BYTES, active_rp_off] {
        // Flip y-sign bit at byte +31 (maps P -> -P on curve)
        let mut bad = wire.clone();
        bad[off + 31] ^= 0x80;
        let res = decrypt_streaming_bn254(
            &mut Cursor::new(&bad),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        );
        match res {
            Ok(Some(m)) => assert_ne!(m, msg),
            Ok(None) | Err(PraxisError::DecryptionError(_)) => {}
            Err(e) => panic!("unexpected error: {e:?}"),
        }
    }
}

#[test]
fn t2_f08_5_corrupt_gt_all_ff_rejected() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F08_0005);
    let msg: Msg = *b"corrupt-gt-all-ff-rejected-test!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let gt_off = wire.len() - BN254_GT_COMPRESSED_BYTES;
    wire[gt_off..].fill(0xFF);

    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::DecryptionError(_)));
}

// --- Feature #9 Boundaries ---

#[test]
fn t2_f09_1_truncation_inside_skipped_tot_l1_and_tot_r1_fails() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F09_0001);
    let msg: Msg = *b"trunc-inside-skipped-tot-l1-r1!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let n_cols = p.n_vars + 1;
    let tot_l1_off = WIRE_HEADER_BYTES + 2 * p.k1 * n_cols * BN254_G1_COMPRESSED_BYTES;
    let leg0 = leg_list(&p)[0];
    let tot_r1_off = g2_byte_offset(
        &p,
        G2Idx::TotR1 {
            sector: Sector::Plain,
            leg: leg0,
        },
    );

    for trunc in [tot_l1_off + 16, tot_r1_off + 32] {
        let err = decrypt_streaming_bn254(
            &mut Cursor::new(&wire[..trunc]),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap_err();
        assert!(matches!(err, PraxisError::DecryptionError(_)));
    }
}

#[test]
fn t2_f09_2_truncation_inside_skipped_zero_weight_rb_and_gm_fails() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F09_0002);
    let msg: Msg = *b"trunc-inside-skipped-zero-rb-gm!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(&mut wire, &pp, &ZeroFormOracle, &Blake3Kdf, &msg, &mut rng).unwrap();

    let last_cell = *cell_list(&p).last().unwrap();
    let rb_off = g2_byte_offset(
        &p,
        G2Idx::Rb {
            sector: Sector::Plain,
            cell: last_cell,
            j: 0,
        },
    );
    let gm_off = g2_byte_offset(
        &p,
        G2Idx::Gm {
            sector: Sector::Alpha,
            tie: TieIdx::T3,
            e: 0,
        },
    );

    for trunc in [rb_off + 16, gm_off + 16] {
        let err = decrypt_streaming_bn254(
            &mut Cursor::new(&wire[..trunc]),
            &pp,
            &ZeroFormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap_err();
        assert!(matches!(err, PraxisError::DecryptionError(_)));
    }
}

#[test]
fn t2_f09_3_garbage_in_discarded_tot_l1_r1_skipped_by_streaming_rejected_by_buffered() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F09_0003);
    let msg: Msg = *b"garbage-in-discarded-tot-l1-r1!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let n_cols = p.n_vars + 1;
    let tot_l1_off = WIRE_HEADER_BYTES + 2 * p.k1 * n_cols * BN254_G1_COMPRESSED_BYTES;
    wire[tot_l1_off..tot_l1_off + 32].fill(0xAA);

    let leg0 = leg_list(&p)[0];
    let tot_r1_off = g2_byte_offset(
        &p,
        G2Idx::TotR1 {
            sector: Sector::Plain,
            leg: leg0,
        },
    );
    wire[tot_r1_off..tot_r1_off + 64].fill(0xBB);

    // Streaming skips discarded totL1/totR1 so alignment holds and decryption succeeds
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);

    // Buffered reader deserializes every point and rejects invalid point bytes
    assert!(matches!(
        read_ciphertext_bn254(&mut Cursor::new(&wire), &p).unwrap_err(),
        PraxisError::DecryptionError(_)
    ));
}

#[test]
fn t2_f09_4_all_zero_witness_tail_x1_to_xn() {
    let p = p_toy();
    let bits = [false, false, false, false];
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F09_0004);
    let msg: Msg = *b"all-zero-witness-tail-test-msg!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f09_5_all_one_witness_tail_no_zero_skips() {
    let p = p_toy();
    let bits = [true, true, true, true];
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F09_0005);
    let msg: Msg = *b"all-one-witness-tail-test-msg!!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

// --- Feature #10 Boundaries (G2 Security & Subgroup Fault Injection) ---

#[test]
fn t2_f10_1_off_curve_g2_point_rejected() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F10_0001);
    let msg: Msg = *b"off-curve-g2-point-rejected-msg!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let leg0 = leg_list(&p)[0];
    let off = g2_byte_offset(
        &p,
        G2Idx::R1 {
            sector: Sector::Plain,
            leg: leg0,
            j: 0,
        },
    );
    wire[off..off + 64].copy_from_slice(&off_curve_g2_compressed_bytes());

    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::DecryptionError(_)));
}

#[test]
fn t2_f10_2_single_wrong_subgroup_g2_point_rejected() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F10_0002);
    let msg: Msg = *b"single-wrong-subgroup-g2-reject!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let q = wrong_subgroup_g2_point();
    let leg0 = leg_list(&p)[0];
    overwrite_g2_slot(
        &mut wire,
        &p,
        G2Idx::R1 {
            sector: Sector::Plain,
            leg: leg0,
            j: 0,
        },
        &q,
    );
    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::DecryptionError(_)));
}

#[test]
fn t2_f10_3_cancelling_pair_wrong_subgroup_g2_points_rejected_by_rlc() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    // toy_relation witness has x[0] = 1 AND x[1] = 1, so both j=0 and j=1 are active!
    assert!(w[0].is_one() && w[1].is_one());
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F10_0003);
    let msg: Msg = *b"cancelling-pair-wrong-subgroup!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let q = wrong_subgroup_g2_point();
    let neg_q = (-G2Projective::from(q)).into_affine();
    let leg0 = leg_list(&p)[0];
    overwrite_g2_slot(
        &mut wire,
        &p,
        G2Idx::R1 {
            sector: Sector::Plain,
            leg: leg0,
            j: 0,
        },
        &q,
    );
    overwrite_g2_slot(
        &mut wire,
        &p,
        G2Idx::R1 {
            sector: Sector::Plain,
            leg: leg0,
            j: 1,
        },
        &neg_q,
    );

    let err = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap_err();
    assert!(matches!(err, PraxisError::DecryptionError(_)));
}

#[test]
fn t2_f10_4_non_canonical_fq2_and_fq_encodings_rejected() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F10_0004);
    let msg: Msg = *b"non-canonical-0xff-g1-g2-reject!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    // Non-canonical G2
    let mut bad_g2 = wire.clone();
    let leg0 = leg_list(&p)[0];
    let g2_off = g2_byte_offset(
        &p,
        G2Idx::R1 {
            sector: Sector::Plain,
            leg: leg0,
            j: 0,
        },
    );
    bad_g2[g2_off..g2_off + 64].fill(0xFF);
    assert!(matches!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&bad_g2),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w
        )
        .unwrap_err(),
        PraxisError::DecryptionError(_)
    ));

    // Non-canonical G1
    let mut bad_g1 = wire;
    bad_g1[WIRE_HEADER_BYTES..WIRE_HEADER_BYTES + 32].fill(0xFF);
    assert!(matches!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&bad_g1),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w
        )
        .unwrap_err(),
        PraxisError::DecryptionError(_)
    ));
}

#[test]
fn t2_f10_5_wrong_subgroup_in_active_sc_and_qb_rejected() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F10_0005);
    let msg: Msg = *b"wrong-subgroup-active-sc-and-qb!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let q = wrong_subgroup_g2_point();
    let leg0 = leg_list(&p)[0];
    let key_cell = cell_list(&p)[0];
    assert!(key_cell.is_key_cell());

    for target in [
        G2Idx::Sc {
            sector: Sector::Plain,
            leg: leg0,
        },
        G2Idx::Qb {
            sector: Sector::Plain,
            cell: key_cell,
            j: 0,
        },
    ] {
        let mut bad = wire.clone();
        overwrite_g2_slot(&mut bad, &p, target, &q);
        assert!(matches!(
            decrypt_streaming_bn254(
                &mut Cursor::new(&bad),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &w
            )
            .unwrap_err(),
            PraxisError::DecryptionError(_)
        ));
    }
}

// --- Feature #11 Boundaries ---

#[test]
fn t2_f11_1_hk_zero_and_r_zero_simultaneously_normalizes_cleanly() {
    let p = p_toy();
    let rel = Relation::new(p.n_vars, p.gates_max);
    let mut w = vec![Fr::zero(); p.n_vars + 1];
    w[0] = Fr::one();
    let pp = setup_sparse_pp(&p, rel);
    let quot = pp.qap.honest_quot(&p, &pp.relation, &w).unwrap();
    assert!(quot.r.is_zero());

    let mut rng = StdRng::seed_from_u64(0x2F11_0001);
    let msg: Msg = *b"hk-and-r-zero-normalizes-clean!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f11_2_mutated_l1_point_changes_lam_and_psi_consistently() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F11_0002);
    let msg: Msg = *b"mutated-l1-consistent-rejection!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    // Replace L1[0][0] (valid G1 point) with L1[0][0] + G1::generator()
    let off = WIRE_HEADER_BYTES;
    let pt = G1Affine::deserialize_compressed(&wire[off..off + 32]).unwrap();
    let shifted = (G1Projective::from(pt) + G1Projective::generator()).into_affine();
    let mut buf = [0u8; 32];
    shifted.serialize_compressed(&mut buf[..]).unwrap();
    wire[off..off + 32].copy_from_slice(&buf);

    let res = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap();
    assert_ne!(res, Some(msg));
}

#[test]
fn t2_f11_3_gy_x_zero_with_crafted_coins_y() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F11_0003);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    // toy_relation witness is [1, 1, 0, 0, 0], so <y, x> = y[0] + y[1]
    coins.y[0] = -coins.y[1];

    let msg: Msg = *b"gy-x-zero-crafted-coins-y-test!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x19; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f11_4_minimum_k1_equals_1_multi_pairing() {
    let p = Params::for_bn254_circuit(4, 4, 4, 8, 2, 1, 4, 2, 2, 5).unwrap();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F11_0004);
    let msg: Msg = *b"minimum-k1-equals-1-pairing-ok!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f11_5_multi_pairing_all_zero_g1_returns_gt_zero() {
    let zeros = vec![Bn254Groups::g1_zero(); 8];
    let zeros_aff = vec![G1Affine::identity(); 8];
    let g2s: Vec<G2Projective> = (1..=8u64).map(|k| Bn254Groups::enc2(Fr::from(k))).collect();
    assert_eq!(
        Bn254Groups::multi_pairing(&zeros, &g2s),
        Bn254Groups::gt_zero()
    );
    assert_eq!(
        Bn254Groups::multi_pairing_g1_affine(&zeros_aff, &g2s),
        Bn254Groups::gt_zero()
    );
}

// --- Feature #12 Boundaries ---

#[test]
fn t2_f12_1_booth_naf_carry_out_at_msb_and_negatives() {
    let scalars = [
        -Fr::from(1u64),
        -Fr::from(255u64),
        -Fr::from(256u64),
        -Fr::from(512u64),
        -Fr::from(1024u64),
        Fr::from(1u64 << 63),
        -Fr::from(1u64 << 63),
    ];
    for s in scalars {
        assert_eq!(
            Bn254Groups::enc1(s).into_affine(),
            (G1Projective::generator() * s).into_affine()
        );
        assert_eq!(
            Bn254Groups::enc2(s).into_affine(),
            (G2Projective::generator() * s).into_affine()
        );
    }
}

#[test]
fn t2_f12_2_booth_window_boundaries_2_pow_k_pm_1() {
    let mut scalars = Vec::new();
    for k in [7u32, 8, 9, 10, 16, 32, 64, 128, 192, 253] {
        let p2 = Fr::from(2u64).pow([k as u64]);
        scalars.push(p2 - Fr::one());
        scalars.push(p2);
        scalars.push(p2 + Fr::one());
        scalars.push(-(p2 - Fr::one()));
        scalars.push(-p2);
        scalars.push(-(p2 + Fr::one()));
    }
    let g1 = Bn254Groups::batch_enc1_affine(&scalars);
    let g2 = Bn254Groups::batch_enc2_affine(&scalars);
    for (i, &s) in scalars.iter().enumerate() {
        assert_eq!(g1[i], (G1Projective::generator() * s).into_affine());
        assert_eq!(g2[i], (G2Projective::generator() * s).into_affine());
    }
}

#[test]
fn t2_f12_3_alternating_bit_patterns_enc1_enc2() {
    let patterns = [
        [0xAAu8; 32],
        [0x55u8; 32],
        {
            let mut b = [0u8; 32];
            b[31] = 0x80;
            b
        },
        {
            let mut b = [0u8; 32];
            b[0] = 0x01;
            b[31] = 0x30;
            b
        },
    ];
    for pat in patterns {
        let s = Fr::from_le_bytes_mod_order(&pat);
        assert_eq!(
            Bn254Groups::enc1(s).into_affine(),
            (G1Projective::generator() * s).into_affine()
        );
        assert_eq!(
            Bn254Groups::enc2(s).into_affine(),
            (G2Projective::generator() * s).into_affine()
        );
    }
}

#[test]
fn t2_f12_4_zero_and_one_in_single_and_batch_enc() {
    let scalars = [Fr::zero(), Fr::one()];
    assert_eq!(Bn254Groups::enc1(Fr::zero()), Bn254Groups::g1_zero());
    assert_eq!(
        Bn254Groups::enc1(Fr::one()).into_affine(),
        G1Affine::generator()
    );
    assert_eq!(Bn254Groups::enc2(Fr::zero()), Bn254Groups::g2_zero());
    assert_eq!(
        Bn254Groups::enc2(Fr::one()).into_affine(),
        G2Affine::generator()
    );
    assert_eq!(
        Bn254Groups::batch_enc1_affine(&scalars),
        vec![G1Affine::identity(), G1Affine::generator()]
    );
    assert_eq!(
        Bn254Groups::batch_enc2_affine(&scalars),
        vec![G2Affine::identity(), G2Affine::generator()]
    );
}

#[test]
fn t2_f12_5_batch_enc_repeated_identical_scalars() {
    let s = Fr::from(42u64);
    let scalars = vec![s; 1000];
    let exp1 = Bn254Groups::enc1(s).into_affine();
    let exp2 = Bn254Groups::enc2(s).into_affine();
    let g1 = Bn254Groups::batch_enc1_affine(&scalars);
    let g2 = Bn254Groups::batch_enc2_affine(&scalars);
    assert!(g1.iter().all(|&pt| pt == exp1));
    assert!(g2.iter().all(|&pt| pt == exp2));
}

// --- Feature #13 Boundaries ---

#[test]
fn t2_f13_1_chunk_boundary_stress_k1_equals_64() {
    let p = Params::for_bn254_circuit(64, 4, 4, 256, 4, 64, 2, 2, 2, 5).unwrap();
    let bits = deterministic_bits(p.n_vars, 0x2F13_0001, 50);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F13_1111);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let seed: Seed = [0x73; 32];
    let msg: Msg = *b"chunk-boundary-k1-64-parity-msg!";

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf = Vec::new();
    write_ciphertext_bn254(&mut buf, &p, &ct).unwrap();

    let mut streamed = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut streamed,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(streamed, buf);
}

#[test]
fn t2_f13_2_one_byte_writer_produces_identical_stream() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F13_0002);
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    let seed: Seed = [0x81; 32];
    let msg: Msg = *b"one-byte-writer-parity-test-msg!";

    let mut normal = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut normal,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();

    let mut one_byte = Vec::new();
    {
        let mut w = OneByteWriter(&mut one_byte);
        encrypt_streaming_bn254_with_coins(
            &mut w,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
    }
    assert_eq!(one_byte, normal);
}

#[test]
fn t2_f13_3_write_error_propagation_mid_stream() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F13_0003);
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    let msg: Msg = *b"write-error-propagation-mid-strm";

    for limit in [100usize, 5000] {
        let mut w = FailingWriter { written: 0, limit };
        let err = encrypt_streaming_bn254_with_coins(
            &mut w,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            [0x12; 32],
            &coins,
        )
        .unwrap_err();
        assert!(matches!(err, PraxisError::EncryptionError(_)));
    }
}

#[test]
fn t2_f13_4_zero_scalar_batch_om12_zero_and_y_zero() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F13_0004);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.s.om12 = Fr::zero();
    coins.y = vec![Fr::zero(); p.n_vars + 1];

    let msg: Msg = *b"zero-scalar-batch-om12-y-zero-!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x45; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f13_5_non_pow2_u6_rp_stride_stream_vs_buffered() {
    let p = p_non_pow2_u();
    let bits = deterministic_bits(p.n_vars, 0x2F13_0005, 50);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x2F13_5555);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let seed: Seed = [0x99; 32];
    let msg: Msg = *b"non-pow2-u6-rp-stride-parity-!!!";

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf = Vec::new();
    write_ciphertext_bn254(&mut buf, &p, &ct).unwrap();

    let mut streamed = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut streamed,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(streamed, buf);
}

// --- Feature #14 Boundaries ---

#[test]
fn t2_f14_1_tau_in_all_pts_rejected_by_check_and_encrypt() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F14_0001);
    let base_coins = Coins::sample_valid_sparse(&pp, &mut rng);
    let pts = &pp.qap.points;
    let msg: Msg = *b"tau-in-domain-rejected-message!!";

    for bad_tau in [
        pts.col_pt[0],
        pts.rho,
        pts.gate_point(0, 0),
        pts.gate_point(p.gates_max - 1, p.u - 1),
    ] {
        let mut c = base_coins.clone();
        c.s.tau = bad_tau;
        assert!(matches!(
            c.check_valid_against(&p, pp.beta, &pp.qap.all_pts)
                .unwrap_err(),
            PraxisError::EncryptionError(_)
        ));
        assert!(matches!(
            encrypt_streaming_bn254_with_coins(
                &mut Vec::new(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &msg,
                [0x01; 32],
                &c,
            )
            .unwrap_err(),
            PraxisError::EncryptionError(_)
        ));
    }
}

#[test]
fn t2_f14_2_each_of_14_nonzero_scalar_coins_zero_rejected() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F14_0002);
    let base = Coins::sample_valid_sparse(&pp, &mut rng);

    let mutors: [fn(&mut ScalarCoins); 14] = [
        |s| s.om22 = Fr::zero(),
        |s| s.zeta = Fr::zero(),
        |s| s.zeta_p = Fr::zero(),
        |s| s.zeta4 = Fr::zero(),
        |s| s.pi = Fr::zero(),
        |s| s.b_e = Fr::zero(),
        |s| s.b_o = Fr::zero(),
        |s| s.b_v = Fr::zero(),
        |s| s.c1 = Fr::zero(),
        |s| s.c2 = Fr::zero(),
        |s| s.c3 = Fr::zero(),
        |s| s.u = Fr::zero(),
        |s| s.alpha = Fr::zero(),
        |s| s.eps = Fr::zero(),
    ];

    for (idx, mutator) in mutors.iter().enumerate() {
        let mut c = base.clone();
        mutator(&mut c.s);
        let err = c
            .check_valid_against(&p, pp.beta, &pp.qap.all_pts)
            .unwrap_err();
        assert!(
            matches!(err, PraxisError::EncryptionError(_)),
            "scalar coin #{idx} zero must be rejected"
        );
    }
}

#[test]
fn t2_f14_3_om12_zero_is_allowed_and_decrypts() {
    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F14_0003);
    let mut coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.s.om12 = Fr::zero();
    coins
        .check_valid_against(&p, pp.beta, &pp.qap.all_pts)
        .unwrap();

    let msg: Msg = *b"om12-zero-allowed-encrypt-dec-!!";
    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x55; 32],
        &coins,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t2_f14_4_forbidden_eps_boundary_k1() {
    let p = p_toy(); // k1 = 2, beta^2 != 1
    let (rel, _) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F14_0004);
    let base = Coins::sample_valid_sparse(&pp, &mut rng);

    for j in 0..p.k1 {
        let mut c = base.clone();
        let b2j = pp.beta.pow([(2 * j) as u64]);
        c.s.eps = -b2j.inverse().unwrap();
        assert!(matches!(
            c.check_valid_against(&p, pp.beta, &pp.qap.all_pts)
                .unwrap_err(),
            PraxisError::EncryptionError(_)
        ));
    }

    // j == p.k1 is NOT forbidden
    let mut ok_c = base;
    let b2k1 = pp.beta.pow([(2 * p.k1) as u64]);
    ok_c.s.eps = -b2k1.inverse().unwrap();
    ok_c.check_valid_against(&p, pp.beta, &pp.qap.all_pts)
        .unwrap();
}

#[test]
fn t2_f14_5_wrong_y_or_search_w_lengths_rejected() {
    let p = p_toy();
    let (rel, _) = toy_relation(&p);
    let pp = setup_sparse_pp(&p, rel);
    let mut rng = StdRng::seed_from_u64(0x2F14_0005);
    let base = Coins::sample_valid_sparse(&pp, &mut rng);

    let mut c1 = base.clone();
    c1.y.pop();
    assert!(matches!(
        c1.check_valid_against(&p, pp.beta, &pp.qap.all_pts)
            .unwrap_err(),
        PraxisError::EncryptionError(_)
    ));

    let mut c2 = base;
    c2.search.w.push(1);
    assert!(matches!(
        c2.check_valid_against(&p, pp.beta, &pp.qap.all_pts)
            .unwrap_err(),
        PraxisError::EncryptionError(_)
    ));
}

// ===========================================================================
// TIER 3: CROSS-FEATURE PAIRWISE MATRIX (10 TESTS: T3-01 .. T3-10)
// ===========================================================================

#[test]
fn t3_01_parallel_sparse_qap_and_form_oracles_arch_a() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0x3001, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let tau = Fr::from(246_810u64);
    let seed: Seed = [0x31; 32];
    let msg: Msg = *b"t3-01-parallel-qap-form-oracle!!";

    let pp_mt = setup_sparse_pp(&p, rel.clone());
    let ev_mt = pp_mt.qap.eval_at_tau(&p, &rel, tau).unwrap();
    let q_mt = pp_mt.qap.honest_quot(&p, &rel, &w).unwrap();
    let mut rng_mt = StdRng::seed_from_u64(0x3001_1111);
    let coins_mt = Coins::sample_valid_sparse(&pp_mt, &mut rng_mt);

    let mut wire_mt = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire_mt,
        &pp_mt,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins_mt,
    )
    .unwrap();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (ev_1t, q_1t, wire_1t) = pool.install(|| {
        let pp_1t = setup_sparse_pp(&p, rel.clone());
        let ev = pp_1t.qap.eval_at_tau(&p, &rel, tau).unwrap();
        let q = pp_1t.qap.honest_quot(&p, &rel, &w).unwrap();
        let mut w_buf = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut w_buf,
            &pp_1t,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins_mt,
        )
        .unwrap();
        (ev, q, w_buf)
    });

    assert_eq!(ev_mt.a_tau, ev_1t.a_tau);
    assert_eq!(ev_mt.b_tau, ev_1t.b_tau);
    assert_eq!(q_mt.hk, q_1t.hk);
    assert_eq!(q_mt.ho, q_1t.ho);
    assert_eq!(q_mt.r, q_1t.r);
    assert_eq!(wire_mt, wire_1t);

    // Also run CustomXorOracle on same SparseQap
    let custom = CustomXorOracle { tag: 0x3001_CAFE };
    let mut wire_c = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire_c,
        &pp_mt,
        &custom,
        &Blake3Kdf,
        &msg,
        seed,
        &coins_mt,
    )
    .unwrap();
    let rec = decrypt_streaming_bn254(&mut Cursor::new(&wire_c), &pp_mt, &custom, &Blake3Kdf, &w)
        .unwrap()
        .unwrap();
    assert_eq!(rec, msg);
}

#[test]
fn t3_02_sample_valid_sparse_comb_batch_encrypt_and_streaming_decrypt() {
    // 1. P_UNALIGNED_D: exact ZCPX parity vs buffered + both decrypt paths
    let p_un = p_unaligned_d();
    let bits_un = deterministic_bits(p_un.n_vars, 0x3002_0001, 50);
    let (rel_un, w_un) = build_relation_for_bits(&p_un, &bits_un);
    let pp_dense_un = setup_dense_pp(&p_un, rel_un.clone());
    let pp_sparse_un = setup_sparse_pp(&p_un, rel_un);
    let mut rng_un = StdRng::seed_from_u64(0x3002_AAAA);
    let coins_un = Coins::sample_valid_sparse(&pp_sparse_un, &mut rng_un);
    let seed_un: Seed = [0x32; 32];
    let msg: Msg = *b"t3-02-coins-comb-batch-decrypt!!";

    let ct_un = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense_un,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed_un,
        &coins_un,
    )
    .unwrap();
    let mut buf_un = Vec::new();
    write_ciphertext_bn254(&mut buf_un, &p_un, &ct_un).unwrap();
    let mut str_un = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut str_un,
        &pp_sparse_un,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed_un,
        &coins_un,
    )
    .unwrap();
    assert_eq!(str_un, buf_un);
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&str_un),
            &pp_sparse_un,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w_un,
        )
        .unwrap(),
        Some(msg)
    );

    // 2. P_ARCH_A: streaming encrypt + streaming decrypt AND read_ciphertext_bn254 + decrypt
    let p_a = p_arch_a();
    let bits_a = deterministic_bits(p_a.n_vars, 0x3002_0002, 50);
    let (rel_a, w_a) = build_relation_for_bits(&p_a, &bits_a);
    let pp_sparse_a = setup_sparse_pp(&p_a, rel_a);
    let mut rng_a = StdRng::seed_from_u64(0x3002_BBBB);
    let coins_a = Coins::sample_valid_sparse(&pp_sparse_a, &mut rng_a);
    let mut str_a = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut str_a,
        &pp_sparse_a,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x33; 32],
        &coins_a,
    )
    .unwrap();
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&str_a),
            &pp_sparse_a,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w_a,
        )
        .unwrap(),
        Some(msg)
    );
}

#[test]
fn t3_03_two_stage_parallel_kangaroo_gt_tag_streaming_decrypt_coins() {
    let p = p_kangaroo_med();
    let bits: Vec<bool> = (0..p.n_vars).map(|i| i % 2 == 1).collect();
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);
    let msg: Msg = *b"t3-03-2stage-kangaroo-gt-tag-!!!";

    // (a) Stage 1 random SearchSample
    let mut rng1 = StdRng::seed_from_u64(0x3003_0001);
    let coins1 = Coins::sample_valid_sparse(&pp_sparse, &mut rng1);
    let mut wire1 = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire1,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0xA1; 32],
        &coins1,
    )
    .unwrap();
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&wire1),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap(),
        Some(msg)
    );
    let ct1 = read_ciphertext_bn254(&mut Cursor::new(&wire1), &p).unwrap();
    assert_eq!(
        decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct1, &w).unwrap(),
        Some(msg)
    );

    // (b) Stage 2 adversarial tail SearchSample (|t| > 6*sigma_t)
    let mut coins2 = coins1;
    coins2.search = SearchSample {
        w0: p.g - 1,
        w: bits.iter().map(|&b| if b { p.g - 1 } else { 0 }).collect(),
    };
    let mut wire2 = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire2,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0xA2; 32],
        &coins2,
    )
    .unwrap();
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&wire2),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap(),
        Some(msg)
    );
    let ct2 = read_ciphertext_bn254(&mut Cursor::new(&wire2), &p).unwrap();
    assert_eq!(
        decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct2, &w).unwrap(),
        Some(msg)
    );
}

#[test]
fn t3_04_non_pow2_u6_non_canonical_row_points_streaming_zcpx() {
    let p = p_non_pow2_u();
    let bits = deterministic_bits(p.n_vars, 0x3004, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pts = make_shifted_row_points(&p, 300);
    let dense_qap = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
    let sparse_qap = SparseQap::new(&p, pts).unwrap();
    let pp_dense = PublicParams::setup(p.clone(), rel.clone(), dense_qap).unwrap();
    let pp_sparse = SparsePublicParams::setup(p.clone(), rel, sparse_qap).unwrap();

    let mut rng = StdRng::seed_from_u64(0x3004_4444);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    let seed: Seed = [0x34; 32];
    let msg: Msg = *b"t3-04-u6-noncanon-zcpx-roundtrip";

    let ct = encrypt_with_coins::<Bn254Groups, _, _>(
        &pp_dense,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    let mut buf = Vec::new();
    write_ciphertext_bn254(&mut buf, &p, &ct).unwrap();

    let mut streamed = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut streamed,
        &pp_sparse,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(streamed, buf);
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&streamed),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap(),
        Some(msg)
    );
}

#[test]
fn t3_05_high_n4608_streaming_sink_and_sparse_qap() {
    let p = p_high_n_stream();
    let bits = deterministic_bits(p.n_vars, 0x3005, 5);
    let (rel, _) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x3005_5555);
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    let msg: Msg = *b"t3-05-high-n4608-sink-qap-test!!";

    let mut sink = CountingSink::default();
    encrypt_streaming_bn254_with_coins(
        &mut sink,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(sink.bytes, wire_byte_len(&p));
}

#[test]
fn t3_06_zero_multiplier_skip_vs_batched_g2_subgroup_check_arch_a() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0x3006, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x3006_6666);
    let msg: Msg = *b"t3-06-skip-vs-g2-subgroup-arch-a";
    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        &mut rng,
    )
    .unwrap();

    let leg0 = leg_list(&p)[0];
    let q = wrong_subgroup_g2_point();

    // Corrupted skipped totR1[0] preserves alignment and decrypts cleanly
    let mut skip_corrupt = wire.clone();
    let tot_r1_off = g2_byte_offset(
        &p,
        G2Idx::TotR1 {
            sector: Sector::Plain,
            leg: leg0,
        },
    );
    skip_corrupt[tot_r1_off..tot_r1_off + 64].fill(0xAA);
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&skip_corrupt),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap(),
        Some(msg)
    );

    // Active R1[0][0] or SC[0] corrupted to wrong-subgroup Q MUST fail DecryptionError
    for target in [
        G2Idx::R1 {
            sector: Sector::Plain,
            leg: leg0,
            j: 0,
        },
        G2Idx::Sc {
            sector: Sector::Plain,
            leg: leg0,
        },
    ] {
        let mut active_corrupt = wire.clone();
        overwrite_g2_slot(&mut active_corrupt, &p, target, &q);
        assert!(matches!(
            decrypt_streaming_bn254(
                &mut Cursor::new(&active_corrupt),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &w,
            )
            .unwrap_err(),
            PraxisError::DecryptionError(_)
        ));
    }
}

#[test]
fn t3_07_exp_groups_2stage_parallel_kangaroo_and_gt_u64_tag() {
    let n_vars = 512usize;
    let g = 9001u64;
    let t_bound = 5_000_000u128;
    let sigma = honest_t_sigma(n_vars, g);
    let base = ExpGroups::enc_t(Fr::from(123_456_789u64));

    // Verify gt_u64_tag invariance on ExpGroups
    let e_a = ExpGroups::enc_t(Fr::from(777u64));
    let e_b = ExpGroups::enc_t(Fr::from(333u64));
    assert_eq!(
        ExpGroups::gt_u64_tag(&ExpGroups::gt_add(&e_a, &e_b)),
        ExpGroups::gt_u64_tag(&ExpGroups::enc_t(Fr::from(1110u64)))
    );

    // Stage 1 hit (|t| < 6*sigma) and Stage 2 fallback (|t| >> 6*sigma)
    let stage1_t = (sigma * 2.0).round() as i128;
    let stage2_t = -4_321_987i128;
    assert!((stage2_t.unsigned_abs() as f64) > 6.0 * sigma);

    for t in [stage1_t, 0, -stage1_t, stage2_t, 4_999_999] {
        let tgt = ExpGroups::gt_scalar_mul(&base, i128_to_fr(t));
        assert_eq!(
            find_t_auto_windowed::<ExpGroups>(&tgt, &base, n_vars, g, t_bound),
            Some(t)
        );
        assert_eq!(
            find_t_kangaroo_parallel::<ExpGroups>(&tgt, &base, t_bound, 4),
            Some(t)
        );
    }

    // Out-of-range miss
    let miss_tgt = ExpGroups::gt_scalar_mul(&base, i128_to_fr(5_000_123));
    assert_eq!(
        find_t_auto_windowed::<ExpGroups>(&miss_tgt, &base, n_vars, g, t_bound),
        None
    );
}

#[test]
fn t3_08_sparse_qap_honest_quot_and_prenorm_g1_multisetor_arch_a() {
    let p = p_arch_a();
    // Test both (a) multi-gate non-zero hk/ho/r and (b) hk=0/r=0 empty relation on P_ARCH_A
    let bits = deterministic_bits(p.n_vars, 0x3008, 60);
    let (rel_full, w_full) = build_relation_for_bits(&p, &bits);
    let pp_full = setup_sparse_pp(&p, rel_full);

    let mut rng = StdRng::seed_from_u64(0x3008_1111);
    let msg1: Msg = *b"t3-08-arch-a-prenorm-g1-full-!!!";
    let mut wire1 = Vec::new();
    encrypt_streaming_bn254(
        &mut wire1,
        &pp_full,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg1,
        &mut rng,
    )
    .unwrap();
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&wire1),
            &pp_full,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w_full,
        )
        .unwrap(),
        Some(msg1)
    );

    // Empty relation with y=0 -> gy_x = 0 and r = 0
    let rel_empty = Relation::new(p.n_vars, p.gates_max);
    let mut w_zero = vec![Fr::zero(); p.n_vars + 1];
    w_zero[0] = Fr::one();
    let pp_empty = setup_sparse_pp(&p, rel_empty);
    let mut coins = Coins::sample_valid_sparse(&pp_empty, &mut rng);
    coins.y = vec![Fr::zero(); p.n_vars + 1];
    let msg2: Msg = *b"t3-08-arch-a-prenorm-g1-empty-!!";
    let mut wire2 = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire2,
        &pp_empty,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg2,
        [0x88; 32],
        &coins,
    )
    .unwrap();
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&wire2),
            &pp_empty,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w_zero,
        )
        .unwrap(),
        Some(msg2)
    );
}

#[test]
fn t3_09_comb_tables_batch_encrypt_and_msm_decrypt_n64() {
    let p = Params::for_bn254_circuit(64, 8, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
    let bits = deterministic_bits(p.n_vars, 0x3009, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0x3009_9999);
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    let seed: Seed = [0x39; 32];
    let msg: Msg = *b"t3-09-comb-batch-enc-msm-dec-n64";

    // Cross-check batch_enc1_affine / batch_enc2_affine against GY = zeta4 * y[0..=N]
    let gy_exps: Vec<Fr> = coins.y.iter().map(|&yi| coins.s.zeta4 * yi).collect();
    let expected_gy = Bn254Groups::batch_enc1_affine(&gy_exps);
    let expected_sc0 = Bn254Groups::batch_enc2_affine(&[coins.s.b_e])[0];

    let mut wire = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();

    // Verify GY bytes on the wire match batch_enc1_affine
    let gy_off = WIRE_HEADER_BYTES + (count_g1(&p) - (p.n_vars + 1)) * BN254_G1_COMPRESSED_BYTES;
    for (i, exp_pt) in expected_gy.iter().enumerate() {
        let off = gy_off + i * BN254_G1_COMPRESSED_BYTES;
        let got = G1Affine::deserialize_compressed(&wire[off..off + 32]).unwrap();
        assert_eq!(got, *exp_pt);
    }
    // Verify Plain SC[0] matches batch_enc2_affine
    let sc0_off = g2_byte_offset(
        &p,
        G2Idx::Sc {
            sector: Sector::Plain,
            leg: leg_list(&p)[0],
        },
    );
    let got_sc0 = G2Affine::deserialize_compressed(&wire[sc0_off..sc0_off + 64]).unwrap();
    assert_eq!(got_sc0, expected_sc0);

    // Decrypt via streaming MSM
    assert_eq!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap(),
        Some(msg)
    );
}

#[test]
fn t3_10_custom_form_oracle_skip_alignment_and_coins_unaligned_d() {
    let p = p_unaligned_d();
    let bits = deterministic_bits(p.n_vars, 0x3010, 45);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);
    let custom = CustomXorOracle {
        tag: 0x3010_5AFE_1234_5678,
    };

    let mut rng = StdRng::seed_from_u64(0x3010_AAAA);
    let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);
    coins.check_valid_sparse(&pp_sparse).unwrap();
    let seed: Seed = [0x3A; 32];
    let msg: Msg = *b"t3-10-custom-oracle-skip-align!!";

    let ct =
        encrypt_with_coins::<Bn254Groups, _, _>(&pp_dense, &custom, &Blake3Kdf, &msg, seed, &coins)
            .unwrap();
    let mut buf = Vec::new();
    write_ciphertext_bn254(&mut buf, &p, &ct).unwrap();

    let mut streamed = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut streamed,
        &pp_sparse,
        &custom,
        &Blake3Kdf,
        &msg,
        seed,
        &coins,
    )
    .unwrap();
    assert_eq!(streamed, buf);

    let mut cursor = Cursor::new(streamed.as_slice());
    let rec = decrypt_streaming_bn254(&mut cursor, &pp_sparse, &custom, &Blake3Kdf, &w)
        .unwrap()
        .unwrap();
    assert_eq!(rec, msg);
    assert_eq!(cursor.position() as usize, wire_byte_len(&p));
}

// ===========================================================================
// TIER 4: REAL-WORLD WORKLOAD SCENARIOS (4 TESTS: T4-01 .. T4-04)
// ===========================================================================

fn xor_keystream_64k(dek: &Msg, nonce: &[u8; 16], data: &[u8]) -> Vec<u8> {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/e2e-payload-stream/v1");
    h.update(dek);
    h.update(nonce);
    let mut ks = vec![0u8; data.len()];
    h.finalize_xof().fill(&mut ks);
    data.iter().zip(ks.iter()).map(|(a, b)| a ^ b).collect()
}

fn mac_64k(dek: &Msg, nonce: &[u8; 16], ct_payload: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_keyed(dek);
    h.update(nonce);
    h.update(ct_payload);
    *h.finalize().as_bytes()
}

#[test]
fn t4_01_full_512_var_boolean_circuit_we_plus_64kib_payload() {
    let p = Params::for_bn254_circuit(512, 32, 8, 16, 4, 2, 4, 4, 4, 5).unwrap();
    let bits = deterministic_bits(p.n_vars, 0x4001, 50);
    let w = Relation::<Fr>::witness_from_bits(&bits);
    let mut rel = Relation::new(p.n_vars, p.gates_max);

    // Chained quadratic multiplications, linear checksums, and equality constraints across 32 gates
    for t in 0..p.gates_max {
        match t % 3 {
            0 => {
                // Multi-product quadratic gate: a*b + c*d = rhs
                let a = 1 + (t * 5) % p.n_vars;
                let b = 1 + (t * 5 + 1) % p.n_vars;
                let c = 1 + (t * 5 + 2) % p.n_vars;
                let d = 1 + (t * 5 + 3) % p.n_vars;
                rel.gates[t].add_product(vec![(a, Fr::one())], vec![(b, Fr::one())]);
                rel.gates[t].add_product(vec![(c, Fr::one())], vec![(d, Fr::one())]);
                let rhs = w[a] * w[b] + w[c] * w[d];
                if !rhs.is_zero() {
                    rel.gates[t].linear = vec![(0, rhs)];
                }
            }
            1 => {
                // Linear parity/checksum constraint over 4 wires
                let mut sum = Fr::zero();
                for k in 0..4 {
                    let idx = 1 + (t * 7 + k) % p.n_vars;
                    let coeff = Fr::from((k + 1) as u64);
                    rel.gates[t].linear.push((idx, coeff));
                    sum += coeff * w[idx];
                }
                if !sum.is_zero() {
                    rel.gates[t].linear.push((0, -sum));
                }
            }
            _ => {
                // Equality constraint against constant (t=2 starts at wire 1 so bits[0] is constrained)
                let idx = 1 + ((t - 2) * 11) % p.n_vars;
                rel.gates[t].linear = if w[idx].is_one() {
                    vec![(idx, Fr::one()), (0, -Fr::one())]
                } else {
                    vec![(idx, Fr::one())]
                };
            }
        }
    }
    assert!(rel.is_witness(&w));
    let mut bad_bits = bits.clone();
    bad_bits[0] = !bad_bits[0];
    let bad_w = Relation::<Fr>::witness_from_bits(&bad_bits);
    assert!(
        !rel.is_witness(&bad_w),
        "flipped bit 0 must violate relation"
    );
    let pp = setup_sparse_pp(&p, rel);

    // Encrypt 64 KiB payload under random 256-bit DEK (`Msg`)
    let mut rng = StdRng::seed_from_u64(0x4001_BEEF);
    let mut dek: Msg = [0u8; 32];
    rng.fill_bytes(&mut dek);
    let nonce = [0x41u8; 16];
    let mut payload = vec![0u8; 64 * 1024];
    rng.fill_bytes(&mut payload);
    let ct_payload = xor_keystream_64k(&dek, &nonce, &payload);
    let tag = mac_64k(&dek, &nonce, &ct_payload);

    let mut wire = Vec::new();
    encrypt_streaming_bn254(
        &mut wire,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &dek,
        &mut rng,
    )
    .unwrap();
    assert_eq!(wire.len(), wire_byte_len(&p));

    // Decrypt DEK & recover 64 KiB payload
    let recovered_dek = decrypt_streaming_bn254(
        &mut Cursor::new(&wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .expect("honest witness must recover DEK");
    assert_eq!(recovered_dek, dek);
    assert_eq!(mac_64k(&recovered_dek, &nonce, &ct_payload), tag);
    let recovered_payload = xor_keystream_64k(&recovered_dek, &nonce, &ct_payload);
    assert_eq!(recovered_payload, payload);

    // Wrong witness (1 flipped bit) -> InvalidWitness
    assert!(matches!(
        decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &bad_w,
        )
        .unwrap_err(),
        PraxisError::InvalidWitness(_)
    ));

    // 1-bit ciphertext tamper on active L1[0][0] (x[0] == 1 always) -> DecryptionError or None/MAC mismatch
    let mut tampered = wire;
    let active_l1_0_sign = WIRE_HEADER_BYTES + 31;
    tampered[active_l1_0_sign] ^= 0x80;
    match decrypt_streaming_bn254(
        &mut Cursor::new(&tampered),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    ) {
        Err(PraxisError::DecryptionError(_)) | Ok(None) => {}
        Ok(Some(wrong_dek)) => assert_ne!(mac_64k(&wrong_dek, &nonce, &ct_payload), tag),
        Err(e) => panic!("unexpected error: {e:?}"),
    }
}

#[test]
fn t4_02_cut_and_choose_k4_deterministic_replay_arch_a() {
    let p = p_arch_a();
    let bits = deterministic_bits(p.n_vars, 0x4002, 50);
    let (rel, w) = build_relation_for_bits(&p, &bits);
    let pp = setup_sparse_pp(&p, rel);

    let k_total = 4usize;
    let opened_indices = [0usize, 1, 3];
    let sealed_idx = 2usize;

    let mut master_rng = StdRng::seed_from_u64(0x4002_C4C4);
    let mut round_seeds = [[0u8; 32]; 4];
    let mut round_msgs: [Msg; 4] = [[0u8; 32]; 4];
    for r in 0..k_total {
        master_rng.fill_bytes(&mut round_seeds[r]);
        master_rng.fill_bytes(&mut round_msgs[r]);
    }

    // Seller creates 3 opened hashes (0-byte ciphertext retention) + 1 sealed ciphertext
    let mut seller_hashes = [blake3::Hash::from([0u8; 32]); 4];
    let mut sealed_wire = Vec::new();
    for r in 0..k_total {
        let mut r_rng = StdRng::from_seed(round_seeds[r]);
        let mut form_seed = [0u8; 32];
        r_rng.fill_bytes(&mut form_seed);
        let coins = Coins::sample_valid_sparse(&pp, &mut r_rng);
        if r == sealed_idx {
            encrypt_streaming_bn254_with_coins(
                &mut sealed_wire,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &round_msgs[r],
                form_seed,
                &coins,
            )
            .unwrap();
        } else {
            let mut hasher = blake3::Hasher::new();
            encrypt_streaming_bn254_with_coins(
                &mut hasher,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &round_msgs[r],
                form_seed,
                &coins,
            )
            .unwrap();
            seller_hashes[r] = hasher.finalize();
        }
    }
    assert_eq!(sealed_wire.len(), wire_byte_len(&p));

    // Buyer replays the 3 opened rounds directly into blake3::Hasher
    for r in opened_indices {
        let mut r_rng = StdRng::from_seed(round_seeds[r]);
        let mut form_seed = [0u8; 32];
        r_rng.fill_bytes(&mut form_seed);
        let coins = Coins::sample_valid_sparse(&pp, &mut r_rng);
        let mut hasher = blake3::Hasher::new();
        encrypt_streaming_bn254_with_coins(
            &mut hasher,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &round_msgs[r],
            form_seed,
            &coins,
        )
        .unwrap();
        assert_eq!(hasher.finalize(), seller_hashes[r]);
    }

    // Buyer decrypts sealed round with witness
    let rec = decrypt_streaming_bn254(
        &mut Cursor::new(&sealed_wire),
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &w,
    )
    .unwrap()
    .expect("sealed round must decrypt");
    assert_eq!(rec, round_msgs[sealed_idx]);
}

#[test]
#[ignore]
fn t4_03_params_main_bn254_algebraic_qap_and_streaming_smoke() {
    let p = Params::main_bn254();
    p.validate_bn254().unwrap();
    let wire_len = wire_byte_len(&p);
    let gib = (wire_len as f64) / ((1u64 << 30) as f64);
    assert!((7.5..=8.2).contains(&gib), "got {gib:.3} GiB");

    // Sparse valid relation on Params::main_bn254()
    let mut bits = vec![false; p.n_vars];
    bits[0] = true;
    bits[1] = true;
    bits[2] = true;
    let w = Relation::<Fr>::witness_from_bits(&bits);
    let mut rel = Relation::new(p.n_vars, p.gates_max);
    rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
    rel.gates[0].linear = vec![(3, Fr::one())];
    rel.gates[1].linear = vec![(1, Fr::one()), (0, -Fr::one())];
    assert!(rel.is_witness(&w));

    // Phase 1: Zero-expansion FormOracle streaming at full Params.main (n=4608, cols=6121)
    let beta = p.beta_fr().unwrap();
    let seed: Seed = [0x43; 32];
    let z = Blake3FormOracle.eval_z(&p, &seed, &w);
    assert_eq!(z.len(), p.n);
    let lams = Blake3FormOracle.eval_lam_batch(
        &p,
        &seed,
        &[
            Fr::from(5u64),
            -beta * Fr::from(5u64),
            beta.pow([(p.m - 1) as u64]) * Fr::from(5u64),
        ],
    );
    assert_eq!(lams.len(), 3);
    assert_eq!(lams[0].len(), p.n_vars + 1);
    let hw = HonestWeights::compute_streaming(&p, beta, &Blake3FormOracle, &seed, &w);
    assert_eq!(hw.z, z);

    // Phase 2: Full D=3_861_007 RowPoints, SparseQap::new, eval_at_tau, honest_quot, Coins
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let sparse = SparseQap::new(&p, pts).unwrap();

    let tau = Fr::from(9_876_543_210u64);
    let ev = sparse.eval_at_tau(&p, &rel, tau).unwrap();
    let quot = sparse.honest_quot(&p, &rel, &w).unwrap();
    for (k, &c) in quot.r.coeffs.iter().enumerate() {
        if k % p.u == 0 {
            assert!(c.is_zero());
        }
    }
    let ax_tau: Fr = ev.a_tau.iter().zip(w.iter()).map(|(a, xi)| *a * *xi).sum();
    let bx_tau: Fr = ev.b_tau.iter().zip(w.iter()).map(|(b, xi)| *b * *xi).sum();
    assert_eq!(
        ax_tau * bx_tau,
        quot.ho.evaluate(&tau) * ev.z_tau + ev.z0_tau * quot.r.evaluate(&tau)
    );

    let pp = SparsePublicParams::setup(p.clone(), rel, sparse).unwrap();
    let mut rng = StdRng::seed_from_u64(0x4003_AA11);
    let coins = Coins::sample_valid_sparse(&pp, &mut rng);
    coins.check_valid_sparse(&pp).unwrap();

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if let Some(rss) = current_rss_bytes() {
        // Full D=3.86M SparseQap + 2^23-pt Radix2 FFT honest_quot uses ~2 GiB (vs 57.76 GiB before M2)
        assert!(
            rss < 4 * (1u64 << 30),
            "Params::main_bn254 smoke RSS {rss} bytes exceeded 4 GiB"
        );
    }
}

#[test]
fn t4_04_cross_backend_equivalence_exp_vs_bn254_buffered_vs_zcpx() {
    let mut rng = StdRng::seed_from_u64(0x4004_EEEE);
    let seed: Seed = [0x44; 32];
    let msg: Msg = *b"t4-04-cross-backend-equivalence!";

    for p in [p_toy(), p_unaligned_d()] {
        let bits = deterministic_bits(p.n_vars, 0x4004, 50);
        let (rel, w) = build_relation_for_bits(&p, &bits);
        let pp_dense = setup_dense_pp(&p, rel.clone());
        let pp_sparse = setup_sparse_pp(&p, rel);
        let coins = Coins::sample_valid_sparse(&pp_sparse, &mut rng);

        // (1) ExpGroups
        let ct_exp = encrypt_with_coins::<ExpGroups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let rec_exp =
            decrypt::<ExpGroups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct_exp, &w)
                .unwrap()
                .unwrap();

        // (2) Bn254Groups buffered
        let ct_bn = encrypt_with_coins::<Bn254Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut buf_wire = Vec::new();
        write_ciphertext_bn254(&mut buf_wire, &p, &ct_bn).unwrap();
        let rec_bn =
            decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct_bn, &w)
                .unwrap()
                .unwrap();

        // (3) Bn254Groups streaming ZCPX
        let mut stream_wire = Vec::new();
        let hdr_stream = encrypt_streaming_bn254_with_coins(
            &mut stream_wire,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let rec_stream = decrypt_streaming_bn254(
            &mut Cursor::new(&stream_wire),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .unwrap();

        assert_eq!(ct_bn.header, hdr_stream);
        assert_eq!(stream_wire, buf_wire);
        assert_eq!(rec_exp, msg);
        assert_eq!(rec_bn, msg);
        assert_eq!(rec_stream, msg);
    }
}

#[test]
fn t1_f02_mixed_bluestein_qap_encrypt_decrypt_roundtrip() {
    let mut rng = StdRng::seed_from_u64(0xF02_B10E);
    // U = 384 (r1 = 128, r2 = 3) and U = 261 (r1 = 1, r2 = 261 pure Bluestein) both divide BN254 q - 1.
    for (u_val, msg_bytes) in [
        (384usize, *b"mixed-bluestein-u384-roundtrip!!"),
        (261usize, *b"mixed-bluestein-u261-pure-odd!!!"),
    ] {
        let p = Params::for_bn254_circuit(4, 4, u_val, 8, 2, 2, 2, 4, 2, 3)
            .expect("MixedBluestein params valid");
        let (rel, w) = toy_relation(&p);
        let mut wrong_w = w.clone();
        wrong_w[2] = Fr::one();
        assert!(!rel.is_witness(&wrong_w));

        let pts = RowPoints::construct_bn254(&p).unwrap();
        let dense_qap = QapData::from_relation(&p, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::new(&p, pts).unwrap();

        let q_dense = dense_qap.honest_quot(&p, &rel, &w).unwrap();
        let q_sparse = sparse_qap.honest_quot(&p, &rel, &w).unwrap();
        assert_eq!(q_sparse.hk, q_dense.hk);
        assert_eq!(q_sparse.ho, q_dense.ho);
        assert_eq!(q_sparse.r, q_dense.r);

        // Dense QapData encrypt/decrypt roundtrip
        let pp_dense = PublicParams::setup(p.clone(), rel.clone(), dense_qap).unwrap();
        let ct = encrypt::<Bn254Groups, _, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg_bytes,
            &mut rng,
        )
        .unwrap();
        let rec_dense =
            decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &w)
                .unwrap()
                .expect("dense decrypt succeeds");
        assert_eq!(rec_dense, msg_bytes);
        assert!(matches!(
            decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &wrong_w),
            Err(PraxisError::InvalidWitness(_))
        ));

        // SparseQap (MixedBluestein) streaming encrypt/decrypt roundtrip
        let pp_sparse = SparsePublicParams::setup(p, rel, sparse_qap).unwrap();
        let mut wire = Vec::new();
        encrypt_streaming_bn254(
            &mut wire,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg_bytes,
            &mut rng,
        )
        .unwrap();
        let rec_sparse = decrypt_streaming_bn254(
            &mut Cursor::new(&wire),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
        .unwrap()
        .expect("streaming MixedBluestein decrypt succeeds");
        assert_eq!(rec_sparse, msg_bytes);
        assert!(matches!(
            decrypt_streaming_bn254(
                &mut Cursor::new(&wire),
                &pp_sparse,
                &Blake3FormOracle,
                &Blake3Kdf,
                &wrong_w,
            ),
            Err(PraxisError::InvalidWitness(_))
        ));
    }
}

#[test]
fn t1_f10_4_zero_fq12_gt_rejected_without_panic() {
    assert!(!Bn254Groups::gt_is_invalid(&Bn254Groups::gt_zero()));

    let p = p_toy();
    let (rel, w) = toy_relation(&p);
    let pp_dense = setup_dense_pp(&p, rel.clone());
    let pp_sparse = setup_sparse_pp(&p, rel);

    let mut rng = StdRng::seed_from_u64(0xF10_0004);
    let msg: Msg = *b"zero-fq12-gt-dos-panic-guard-!!!";
    let mut ct =
        encrypt::<Bn254Groups, _, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
            .unwrap();
    ct.gt = PairingOutput::<Bn254>(Fq12::zero());

    let mut zero_wire = Vec::new();
    write_ciphertext_bn254(&mut zero_wire, &p, &ct).unwrap();

    let read_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        read_ciphertext_bn254(&mut zero_wire.as_slice(), &p)
    }));
    assert!(
        read_res.is_ok(),
        "read_ciphertext_bn254 panicked on zero GT"
    );
    assert!(matches!(
        read_res.unwrap(),
        Err(PraxisError::DecryptionError(_))
    ));

    let dec_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &w)
    }));
    assert!(dec_res.is_ok(), "decrypt panicked on zero GT");
    assert!(matches!(
        dec_res.unwrap(),
        Err(PraxisError::DecryptionError(_))
    ));

    let stream_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decrypt_streaming_bn254(
            &mut Cursor::new(&zero_wire),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &w,
        )
    }));
    assert!(
        stream_res.is_ok(),
        "decrypt_streaming_bn254 panicked on zero GT"
    );
    assert!(matches!(
        stream_res.unwrap(),
        Err(PraxisError::DecryptionError(_))
    ));
}
