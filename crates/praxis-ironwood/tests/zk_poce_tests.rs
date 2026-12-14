use std::io::Cursor;

use ark_bn254::{Bn254, Fq, Fq2, Fq12, Fr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveConfig, CurveGroup, pairing::Pairing};
use ark_ff::{Field, One, PrimeField, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ff::PrimeField as FfPrimeField;
use pasta_curves::pallas;
use praxis_core::{Coins, RowPoints, SparsePublicParams, SparseQap, WIRE_HEADER_BYTES};
use rand::{SeedableRng, rngs::StdRng};

use praxis_ironwood::arch_a_we::{ArchAPairingManifest, build_arch_a_pairing_relation};
use praxis_ironwood::ironwood_crypto::{FullIronwoodActionWitness, spend_auth_g};
use praxis_ironwood::mq_commit::fr_to_hex;
use praxis_ironwood::vwe_swap::{sample_vwe_arch_a_statement, vwe_arch_a_praxis_params};
use praxis_ironwood::zk_poce::{
    AdaptorCurve, AdaptorCurveId, MAX_ZVP2_CT_BYTES, MAX_ZVP2_HEADER_BYTES, MAX_ZVP2_PROOF_BYTES,
    Secp256k1Curve, Secp256k1Fr, ZVP2_MAGIC, ZVP2_VERSION,
    check_zkpoce_coins_r1cs_satisfied_for_test, claim_zkpoce_adaptor_secret,
    claim_zkpoce_adaptor_secret_with_curve, compute_factored_exponents_native,
    create_zkpoce_bundle, create_zkpoce_bundle_with_curve, read_zkpoce_bundle,
    secp256k1_from_evm_uncompressed, secp256k1_from_sec1_compressed, secp256k1_to_evm_uncompressed,
    secp256k1_to_sec1_compressed, setup_zkpoce_params, verify_zkpoce_bundle,
    verify_zkpoce_bundle_with_curve, write_zkpoce_bundle, zkpoce_benchmark_report,
};

fn make_statement(seed: u64) -> (ArchAPairingManifest, praxis_ironwood::ArchAPairingWitness) {
    let iw = FullIronwoodActionWitness::sample(seed, 120_000_000, 45_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    sample_vwe_arch_a_statement(&action_pub, format!("zk-PoCE statement seed={seed}"))
}

fn find_off_subgroup_on_curve_g2() -> G2Affine {
    // BN254 twist curve: y^2 = x^3 + b', where b' = 3 / (9 + u)
    let xi = Fq2::new(Fq::from(9u64), Fq::one());
    let b_twist = Fq2::from(3u64) * xi.inverse().unwrap();
    for k in 1u64..1000 {
        let x = Fq2::new(Fq::from(k), Fq::one());
        let rhs = x.square() * x + b_twist;
        if let Some(y) = rhs.sqrt() {
            let pt = G2Affine::new_unchecked(x, y);
            assert!(pt.is_on_curve());
            if !pt.is_in_correct_subgroup_assuming_on_curve() {
                return pt;
            }
        }
    }
    unreachable!("off-subgroup on-curve G2 point always found quickly");
}

/// Returns a nonzero `G2` point of order `10069`, the smallest prime factor of the cofactor.
fn order_10069_g2_torsion() -> G2Affine {
    let mut q = <ark_bn254::g2::Config as CurveConfig>::COFACTOR.to_vec();
    let mut rem = 0u128;
    for limb in q.iter_mut().rev() {
        let cur = (rem << 64) | u128::from(*limb);
        *limb = (cur / 10_069) as u64;
        rem = cur % 10_069;
    }
    assert_eq!(rem, 0);
    let t = find_off_subgroup_on_curve_g2()
        .mul_bigint(Fr::MODULUS)
        .into_affine()
        .mul_bigint(&q)
        .into_affine();
    assert!(!t.is_zero() && t.mul_bigint([10_069u64]).is_zero());
    t
}

#[test]
fn zvp2_honest_roundtrip_pallas_and_secp256k1_evm_including_large_scalars() {
    let mut rng = StdRng::seed_from_u64(0x2702_A001);
    let params = vwe_arch_a_praxis_params();
    let crs_summary = setup_zkpoce_params(&params).expect("CRS setup");
    assert!(crs_summary.num_public_inputs <= 32);
    println!(
        "zk-PoCE CRS ready: {} constraints, {} public inputs, {} slot vars",
        crs_summary.num_constraints, crs_summary.num_public_inputs, crs_summary.num_slot_vars
    );

    // 1. PallasSpendAuth with adaptor_secret >= 2^254 (bit 254 set, < q_Pallas)
    let (manifest_1, wit_1) = make_statement(101);
    let mut big_pallas_bytes = [0u8; 32];
    big_pallas_bytes[0] = 0x5A;
    big_pallas_bytes[31] = 0x40; // 2^254 + 0x5A < q_Pallas
    let pallas_secret = Option::<pallas::Scalar>::from(pallas::Scalar::from_repr(big_pallas_bytes))
        .expect("2^254 + 0x5A fits pallas::Scalar");
    let expected_y_pallas = spend_auth_g() * pallas_secret;

    let bundle_p = create_zkpoce_bundle(&manifest_1, pallas_secret, &mut rng)
        .expect("create Pallas ZVP2 bundle");
    let mut wire_p = Vec::new();
    write_zkpoce_bundle(&mut wire_p, &bundle_p).expect("write ZVP2");
    let parsed_p = read_zkpoce_bundle(&mut Cursor::new(&wire_p)).expect("read ZVP2");

    let rep_p = verify_zkpoce_bundle(&parsed_p, Some(&expected_y_pallas))
        .expect("verify Pallas ZVP2 bundle");
    assert_eq!(rep_p.adaptor_curve, AdaptorCurveId::PallasSpendAuth);
    assert!(rep_p.soundness_bits >= 128.0);

    let claimed_p = claim_zkpoce_adaptor_secret(&parsed_p, &wit_1).expect("claim Pallas secret");
    assert_eq!(claimed_p, pallas_secret);
    assert_eq!(spend_auth_g() * claimed_p, expected_y_pallas);

    // 2. Second DISTINCT Arch A manifest sharing the SAME cached CRS!
    let (manifest_2, wit_2) = make_statement(202);
    assert_ne!(manifest_1.delta_const_hex, manifest_2.delta_const_hex);

    // Secp256k1 with adaptor_secret >= 2^255 (bit 255 set, < n_secp256k1)
    let mut big_secp_bytes = [0u8; 32];
    big_secp_bytes[0] = 0x77;
    big_secp_bytes[31] = 0xAA; // > 2^255 < n_secp256k1
    let secp_secret = Secp256k1Fr::from_le_bytes_mod_order(&big_secp_bytes);
    assert!(secp_secret.into_bigint().0[3] >= (1u64 << 62)); // >= 2^254
    let expected_y_secp = Secp256k1Curve::generator_mul(&secp_secret);

    let bundle_s =
        create_zkpoce_bundle_with_curve::<Secp256k1Curve, _>(&manifest_2, secp_secret, &mut rng)
            .expect("create Secp256k1 ZVP2 bundle");
    let mut wire_s = Vec::new();
    write_zkpoce_bundle(&mut wire_s, &bundle_s).expect("write Secp256k1 ZVP2");
    let parsed_s = read_zkpoce_bundle(&mut Cursor::new(&wire_s)).expect("read Secp256k1 ZVP2");

    let rep_s =
        verify_zkpoce_bundle_with_curve::<Secp256k1Curve>(&parsed_s, Some(&expected_y_secp))
            .expect("verify Secp256k1 ZVP2 bundle");
    assert_eq!(rep_s.adaptor_curve, AdaptorCurveId::Secp256k1);

    // Check SEC1 33-byte & EVM 64-byte encoding compatibility
    let sec1 = secp256k1_to_sec1_compressed(&expected_y_secp).unwrap();
    let evm = secp256k1_to_evm_uncompressed(&expected_y_secp).unwrap();
    assert_eq!(
        secp256k1_from_sec1_compressed(&sec1).unwrap(),
        expected_y_secp
    );
    assert_eq!(
        secp256k1_from_evm_uncompressed(&evm).unwrap(),
        expected_y_secp
    );

    let claimed_s = claim_zkpoce_adaptor_secret_with_curve::<Secp256k1Curve>(&parsed_s, &wit_2)
        .expect("claim Secp256k1 secret");
    assert_eq!(claimed_s, secp_secret);
    assert_eq!(Secp256k1Curve::generator_mul(&claimed_s), expected_y_secp);

    // Cross-curve mismatch must be rejected
    assert!(verify_zkpoce_bundle(&parsed_s, None).is_err());
    assert!(verify_zkpoce_bundle_with_curve::<Secp256k1Curve>(&parsed_p, None).is_err());
}

#[test]
fn zvp2_adversarial_cheat_suite_rejects_every_attack() {
    let mut rng = StdRng::seed_from_u64(0xBAD0_C4EA);
    let (manifest, wit) = make_statement(777);
    let adaptor_secret = pallas::Scalar::from(0x1337_CAFE_BABEu64);
    let expected_y = spend_auth_g() * adaptor_secret;

    let bundle =
        create_zkpoce_bundle(&manifest, adaptor_secret, &mut rng).expect("create honest bundle");
    assert!(verify_zkpoce_bundle(&bundle, Some(&expected_y)).is_ok());

    let params = &manifest.praxis_params;
    let num_g1 = praxis_core::published::count_g1(params);
    let num_g2 = praxis_core::published::count_g2(params);
    let g1_start = WIRE_HEADER_BYTES;
    let g2_start = g1_start + num_g1 * 32;
    let gt_start = g2_start + num_g2 * 64;

    // 1. Flipped valid G1 element in CT -> MUST fail
    {
        let mut bad = bundle.clone();
        let pt =
            G1Affine::deserialize_compressed(&bad.ciphertext[g1_start..g1_start + 32]).unwrap();
        let flipped = (pt.into_group() + G1Affine::generator()).into_affine();
        flipped
            .serialize_compressed(&mut bad.ciphertext[g1_start..g1_start + 32])
            .unwrap();
        assert!(verify_zkpoce_bundle(&bad, Some(&expected_y)).is_err());
    }

    // 2. Flipped valid G2 element in CT -> MUST fail
    {
        let mut bad = bundle.clone();
        let pt =
            G2Affine::deserialize_compressed(&bad.ciphertext[g2_start..g2_start + 64]).unwrap();
        let flipped = (pt.into_group() + G2Affine::generator()).into_affine();
        flipped
            .serialize_compressed(&mut bad.ciphertext[g2_start..g2_start + 64])
            .unwrap();
        assert!(verify_zkpoce_bundle(&bad, Some(&expected_y)).is_err());
    }

    // 3. Wrong Y and tampered d_offset -> MUST fail
    {
        let wrong_y = spend_auth_g() * pallas::Scalar::from(99999u64);
        assert!(verify_zkpoce_bundle(&bundle, Some(&wrong_y)).is_err());

        let mut bad_d = bundle.clone();
        let mut d_bytes = [0u8; 32];
        for (i, slot) in d_bytes.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&bad_d.header.d_offset_hex[2 * i..2 * i + 2], 16).unwrap();
        }
        d_bytes[0] ^= 1;
        bad_d.header.d_offset_hex = d_bytes.iter().map(|b| format!("{b:02x}")).collect();
        assert!(verify_zkpoce_bundle(&bad_d, Some(&expected_y)).is_err());
    }

    // 4. Tampered CT.gt (both wrong mu_r exponent AND non-mu_r Fq12 element) -> MUST fail
    {
        // 4a. Wrong exponent in mu_r
        let mut bad_gt = bundle.clone();
        let gt =
            Fq12::deserialize_compressed(&bad_gt.ciphertext[gt_start..gt_start + 384]).unwrap();
        let gt_gen = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let wrong_gt = gt * gt_gen;
        wrong_gt
            .serialize_compressed(&mut bad_gt.ciphertext[gt_start..gt_start + 384])
            .unwrap();
        assert!(verify_zkpoce_bundle(&bad_gt, Some(&expected_y)).is_err());

        // 4b. Non-mu_r element (gt^r != 1)
        let mut bad_non_mur = bundle.clone();
        let non_mur = Fq12::from(7u64);
        assert_ne!(non_mur.pow(Fr::MODULUS), Fq12::one());
        non_mur
            .serialize_compressed(&mut bad_non_mur.ciphertext[gt_start..gt_start + 384])
            .unwrap();
        assert!(verify_zkpoce_bundle(&bad_non_mur, Some(&expected_y)).is_err());
    }

    // 5. Corrupted cm in ZCPX header -> MUST fail
    {
        let mut bad_cm = bundle.clone();
        bad_cm.ciphertext[70] ^= 0x80; // cm is at bytes 70..102
        assert!(verify_zkpoce_bundle(&bad_cm, Some(&expected_y)).is_err());
    }

    // 6. Invalid r_sample range (tampered z_si >= 2^252, or z_si < 2^144) -> MUST fail
    {
        let mut bad_z_hi = bundle.clone();
        bad_z_hi.proof.sigma.z_si[15][31] = 0x10; // == 2^252
        assert!(verify_zkpoce_bundle(&bad_z_hi, Some(&expected_y)).is_err());

        let mut bad_z_lo = bundle.clone();
        bad_z_lo.proof.sigma.z_si[0] = [0u8; 32]; // < 2^144
        bad_z_lo.proof.sigma.z_si[0][0] = 5;
        assert!(verify_zkpoce_bundle(&bad_z_lo, Some(&expected_y)).is_err());
    }

    // 7. Bad coins (tau in RowPoints, zero unit scalar, forbidden eps, w >= g, w0 >= g)
    //    Verified via factored exponents AND direct R1CS constraint system satisfaction!
    {
        let (rel, _) = build_arch_a_pairing_relation(&manifest, None).unwrap();
        let pts = RowPoints::construct_bn254(params).unwrap();
        let qap = SparseQap::new(params, pts).unwrap();
        let pp = SparsePublicParams::setup(params.clone(), rel, qap).unwrap();
        let base_coins = Coins::sample_valid_sparse(&pp, &mut rng);
        let seed = [0x55u8; 32];

        assert!(check_zkpoce_coins_r1cs_satisfied_for_test(&manifest, &base_coins).unwrap());

        // 7a. tau in RowPoints
        let mut bad_tau = base_coins.clone();
        bad_tau.s.tau = pp.qap.points.rho;
        assert!(
            compute_factored_exponents_native(&pp, &bad_tau, &seed, Fr::from(3u64), Fr::from(5u64))
                .is_err()
        );
        assert!(!check_zkpoce_coins_r1cs_satisfied_for_test(&manifest, &bad_tau).unwrap());

        // 7b. zero unit scalar
        let mut bad_zero = base_coins.clone();
        bad_zero.s.zeta = Fr::zero();
        assert!(
            compute_factored_exponents_native(
                &pp,
                &bad_zero,
                &seed,
                Fr::from(3u64),
                Fr::from(5u64)
            )
            .is_err()
        );
        assert!(!check_zkpoce_coins_r1cs_satisfied_for_test(&manifest, &bad_zero).unwrap());

        // 7c. forbidden eps (eps * beta^2 == -1)
        let mut bad_eps = base_coins.clone();
        bad_eps.s.eps = -pp.beta.square().inverse().unwrap();
        assert!(
            compute_factored_exponents_native(&pp, &bad_eps, &seed, Fr::from(3u64), Fr::from(5u64))
                .is_err()
        );
        assert!(!check_zkpoce_coins_r1cs_satisfied_for_test(&manifest, &bad_eps).unwrap());

        // 7d. w0 >= g and w[i] >= g (checked directly by ZkPoceCircuit ValidCoins constraints!)
        let mut bad_w0 = base_coins.clone();
        bad_w0.search.w0 = params.g;
        assert!(!check_zkpoce_coins_r1cs_satisfied_for_test(&manifest, &bad_w0).unwrap());

        let mut bad_wi = base_coins;
        bad_wi.search.w[0] = params.g + 1;
        assert!(!check_zkpoce_coins_r1cs_satisfied_for_test(&manifest, &bad_wi).unwrap());
    }

    // 8. Tampered Groth16 proof / Sigma proof / Comm_slot / VK digest -> MUST fail
    {
        let mut bad_g16 = bundle.clone();
        bad_g16.proof.groth16_proof.a =
            (bad_g16.proof.groth16_proof.a.into_group() + G1Affine::generator()).into_affine();
        assert!(verify_zkpoce_bundle(&bad_g16, Some(&expected_y)).is_err());

        let mut bad_comm = bundle.clone();
        bad_comm.proof.comm_slot =
            (bad_comm.proof.comm_slot.into_group() + G1Affine::generator()).into_affine();
        assert!(verify_zkpoce_bundle(&bad_comm, Some(&expected_y)).is_err());

        let mut bad_sigma = bundle.clone();
        bad_sigma.proof.sigma.z_e1 += Fr::one();
        assert!(verify_zkpoce_bundle(&bad_sigma, Some(&expected_y)).is_err());

        let mut bad_vk = bundle.clone();
        bad_vk.header.vk_digest_hex = "00".repeat(32);
        assert!(verify_zkpoce_bundle(&bad_vk, Some(&expected_y)).is_err());
    }

    // 9. Wrong manifest / statement -> MUST fail
    {
        let mut bad_man = bundle.clone();
        bad_man.header.manifest.delta_const_hex = fr_to_hex(&Fr::from(999999u64));
        assert!(verify_zkpoce_bundle(&bad_man, Some(&expected_y)).is_err());
    }

    // 10. Invalid G2 subgroup point in CT (on-curve G2Affine NOT in prime-order r subgroup) -> MUST fail
    {
        let off_sub_g2 = find_off_subgroup_on_curve_g2();
        let mut bad_sub = bundle.clone();
        off_sub_g2
            .serialize_compressed(&mut bad_sub.ciphertext[g2_start..g2_start + 64])
            .unwrap();
        assert!(verify_zkpoce_bundle(&bad_sub, Some(&expected_y)).is_err());
    }

    // 10b. Invalid G2 subgroup point in in-memory groth16_proof.b (bypassing wire deserialization) -> MUST fail
    {
        let off_sub_g2 = find_off_subgroup_on_curve_g2();
        let mut bad_g16_b = bundle.clone();
        bad_g16_b.proof.groth16_proof.b = off_sub_g2;
        let err =
            verify_zkpoce_bundle_with_curve::<praxis_ironwood::zk_poce::PallasSpendAuthCurve>(
                &bad_g16_b,
                Some(&expected_y),
            )
            .unwrap_err();
        assert!(
            err.contains("subgroup") || err.contains("on-curve"),
            "unexpected error for off-subgroup groth16_proof.b: {err}"
        );
    }

    // 11. Truncated / oversized ZVP2 wire deserialization -> MUST fail
    {
        let mut wire = Vec::new();
        write_zkpoce_bundle(&mut wire, &bundle).unwrap();

        // Bad magic
        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert!(read_zkpoce_bundle(&mut Cursor::new(&bad_magic)).is_err());

        // Bad version
        let mut bad_ver = wire.clone();
        bad_ver[4] = 99;
        assert!(read_zkpoce_bundle(&mut Cursor::new(&bad_ver)).is_err());

        // Truncated
        let truncated = &wire[..wire.len() - 100];
        assert!(read_zkpoce_bundle(&mut Cursor::new(truncated)).is_err());

        // Oversized header len (> MAX_ZVP2_HEADER_BYTES)
        let mut huge_hdr = Vec::new();
        huge_hdr.extend_from_slice(ZVP2_MAGIC);
        huge_hdr.extend_from_slice(&ZVP2_VERSION.to_le_bytes());
        huge_hdr.extend_from_slice(&((MAX_ZVP2_HEADER_BYTES as u32) + 1).to_le_bytes());
        assert!(read_zkpoce_bundle(&mut Cursor::new(&huge_hdr)).is_err());

        // Oversized proof len (> MAX_ZVP2_PROOF_BYTES)
        let hlen = u32::from_le_bytes(wire[8..12].try_into().unwrap()) as usize;
        let mut huge_proof = wire[..12 + hlen].to_vec();
        huge_proof.extend_from_slice(&((MAX_ZVP2_PROOF_BYTES as u32) + 1).to_le_bytes());
        assert!(read_zkpoce_bundle(&mut Cursor::new(&huge_proof)).is_err());

        // Oversized CT len (> MAX_ZVP2_CT_BYTES)
        let mut fake_ct_hdr = ZVP2_MAGIC.to_vec();
        fake_ct_hdr.extend_from_slice(&ZVP2_VERSION.to_le_bytes());
        let mut hdr_mod = bundle.header.clone();
        hdr_mod.ct_len = MAX_ZVP2_CT_BYTES + 1;
        let hdr_bytes = serde_json::to_vec(&hdr_mod).unwrap();
        fake_ct_hdr.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        fake_ct_hdr.extend_from_slice(&hdr_bytes);
        let plen = u32::from_le_bytes(wire[12 + hlen..16 + hlen].try_into().unwrap()) as usize;
        fake_ct_hdr.extend_from_slice(&wire[12 + hlen..16 + hlen + plen]);
        fake_ct_hdr.extend_from_slice(&(MAX_ZVP2_CT_BYTES + 1).to_le_bytes());
        assert!(read_zkpoce_bundle(&mut Cursor::new(&fake_ct_hdr)).is_err());
    }

    // 12. Wrong buyer pairing witness cannot claim
    let mut bad_wit = wit;
    bad_wit.ax += Fr::one();
    assert!(claim_zkpoce_adaptor_secret(&bundle, &bad_wit).is_err());

    // 13. Non-Arch-A params (e.g. Params::toy_bn254()) return Err cleanly instead of panicking
    assert!(setup_zkpoce_params(&praxis_core::Params::toy_bn254()).is_err());
}

#[test]
fn zkpoce_vs_cut_and_choose_benchmark_shows_20x_wire_reduction_at_k40() {
    let report = zkpoce_benchmark_report(40).expect("benchmark k=40 ZVWE vs ZVP2");
    println!(
        "Benchmark (k=40 ZVWE vs k=1 ZVP2): ZVWE={} bytes ({:.2} MiB), ZVP2={} bytes ({:.2} MiB), ratio={:.2}x, constraints={}, ZVP2(lock={:.1}ms, verify={:.1}ms, claim={:.1}ms), ZVWE(lock={:.1}ms, verify={:.1}ms, claim={:.1}ms)",
        report.zvwe_wire_bytes,
        report.zvwe_wire_bytes as f64 / (1024.0 * 1024.0),
        report.zvp2_wire_bytes,
        report.zvp2_wire_bytes as f64 / (1024.0 * 1024.0),
        report.wire_compression_ratio,
        report.r1cs_constraints,
        report.zvp2_lock_ms,
        report.zvp2_verify_ms,
        report.zvp2_claim_ms,
        report.zvwe_lock_ms,
        report.zvwe_verify_ms,
        report.zvwe_claim_ms,
    );
    assert!(report.wire_compression_ratio > 19.0);
    assert!(report.zvp2_wire_bytes < 5 * 1024 * 1024);
}

#[test]
fn zvp2_poseidon_v2_streaming_verify_and_constraint_reduction() {
    use praxis_ironwood::zk_poce::{
        PallasSpendAuthCurve, ZkPoceKdfMode, create_zkpoce_bundle_with_curve_and_kdf,
        setup_zkpoce_params_with_kdf, verify_zkpoce_stream_with_curve,
    };
    let (manifest, pairing_wit) = make_statement(2027);
    let blake3_crs =
        setup_zkpoce_params_with_kdf(&manifest.praxis_params, ZkPoceKdfMode::Blake3V1).unwrap();
    let poseidon_crs =
        setup_zkpoce_params_with_kdf(&manifest.praxis_params, ZkPoceKdfMode::PoseidonV2).unwrap();
    assert!(
        poseidon_crs.num_constraints + 95_000 < blake3_crs.num_constraints,
        "expected PoseidonV2 ({}) to save >95k R1CS constraints vs Blake3V1 ({})",
        poseidon_crs.num_constraints,
        blake3_crs.num_constraints
    );
    assert_ne!(blake3_crs.vk_digest_hex, poseidon_crs.vk_digest_hex);

    let mut rng = StdRng::seed_from_u64(0x905E_1D04);
    let secret = pallas::Scalar::from(0xCAFE_BABE_1234_5678u64);
    let expected_y = spend_auth_g() * secret;

    let bundle = create_zkpoce_bundle_with_curve_and_kdf::<PallasSpendAuthCurve, _>(
        &manifest,
        secret,
        ZkPoceKdfMode::PoseidonV2,
        &mut rng,
    )
    .expect("PoseidonV2 lock");
    assert_eq!(bundle.header.kdf_mode, ZkPoceKdfMode::PoseidonV2);

    let mut wire = Vec::new();
    write_zkpoce_bundle(&mut wire, &bundle).expect("write ZVP2 PoseidonV2");

    // Constant-RAM streaming verifier (Read + Seek)
    let mut cur = Cursor::new(&wire);
    let stream_rep =
        verify_zkpoce_stream_with_curve::<PallasSpendAuthCurve, _>(&mut cur, Some(&expected_y))
            .expect("streaming verify PoseidonV2");
    assert_eq!(stream_rep.vk_digest_hex, poseidon_crs.vk_digest_hex);

    // An order-10069 component in one CT G2 point fails the subgroup checks in both folds
    {
        let params = &manifest.praxis_params;
        let g2_start = WIRE_HEADER_BYTES + praxis_core::published::count_g1(params) * 32;
        let slot = g2_start..g2_start + 64;
        let mut bad = bundle.clone();
        let pt = G2Affine::deserialize_compressed(&bad.ciphertext[slot.clone()]).unwrap();
        (pt + order_10069_g2_torsion())
            .into_affine()
            .serialize_compressed(&mut bad.ciphertext[slot])
            .unwrap();
        let mut bad_wire = Vec::new();
        write_zkpoce_bundle(&mut bad_wire, &bad).unwrap();
        let err = verify_zkpoce_stream_with_curve::<PallasSpendAuthCurve, _>(
            &mut Cursor::new(&bad_wire),
            Some(&expected_y),
        )
        .unwrap_err();
        assert!(err.contains("subgroup"), "{err}");
        let err = verify_zkpoce_bundle(&bad, Some(&expected_y)).unwrap_err();
        assert!(err.contains("subgroup"), "{err}");
    }

    // Buffered read + verify + claim
    let parsed = read_zkpoce_bundle(&mut Cursor::new(&wire)).expect("read ZVP2 PoseidonV2");
    verify_zkpoce_bundle(&parsed, Some(&expected_y)).expect("buffered verify PoseidonV2");
    let claimed = claim_zkpoce_adaptor_secret(&parsed, &pairing_wit).expect("claim PoseidonV2");
    assert_eq!(claimed, secret);
}
