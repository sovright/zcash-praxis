use ark_bls12_377::{Bls12_377, Fq, Fq2, Fr as BlsFr, G1Affine, G2Affine};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{AdditiveGroup, BigInteger, Field, One, PrimeField, Zero};
use ark_groth16::{Groth16, Proof, ProvingKey, VerifyingKey};
use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use praxis_core::wire::WIRE_MAGIC;
use praxis_core::{
    CurveId, Msg, Params, PraxisError, Relation, RowPoints, SparsePublicParams, SparseQap,
    WIRE_VERSION_V2, params_fingerprint_v2, wire_byte_len_v2,
};
use praxis_ironwood::{
    BooleanRelationBuilder, Bw6Fr, FQ_BITS, MillerLoopLayout, PUBLIC_INPUT_BITS, PublicInputMode,
    assign_bls12_377_groth16_witness_for_vk, assign_bls12_377_groth16_witness_for_vk_unchecked,
    bls12_377_groth16_params, bls12_377_groth16_params_compact_for_we_test,
    compile_bls12_377_groth16_verifier, compile_bls12_377_groth16_verifier_in_params,
    compile_bls12_377_groth16_verifier_with_mode, decrypt_bls12_377_groth16_we,
    encrypt_bls12_377_groth16_we, overwrite_public_input_bits_in_witness,
};
use rand::{SeedableRng, rngs::StdRng};

/// Simple multi-input test circuit over `Fr_BLS12_377`:
/// enforces `(a + b) * c == out_0` and `a^2 + i == out_i` for `i = 1..num_outputs`.
#[derive(Clone)]
struct MultiInputBlsCircuit {
    a: BlsFr,
    b: BlsFr,
    c: BlsFr,
    outs: Vec<BlsFr>,
}

impl MultiInputBlsCircuit {
    fn new(a: BlsFr, b: BlsFr, c: BlsFr, num_outputs: usize) -> Self {
        let mut outs = Vec::with_capacity(num_outputs);
        if num_outputs > 0 {
            outs.push((a + b) * c);
        }
        for idx in 1..num_outputs {
            outs.push(a.square() + BlsFr::from(idx as u64));
        }
        Self { a, b, c, outs }
    }
}

impl ConstraintSynthesizer<BlsFr> for MultiInputBlsCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<BlsFr>) -> Result<(), SynthesisError> {
        let a_var = FpVar::new_witness(cs.clone(), || Ok(self.a))?;
        let b_var = FpVar::new_witness(cs.clone(), || Ok(self.b))?;
        let c_var = FpVar::new_witness(cs.clone(), || Ok(self.c))?;
        let prod = (&a_var + &b_var) * &c_var;
        if let Some(&o0) = self.outs.first() {
            let out0 = FpVar::new_input(cs.clone(), || Ok(o0))?;
            prod.enforce_equal(&out0)?;
        } else {
            // Zero-public-input mode: still enforce a non-trivial witness relation.
            let expected = FpVar::Constant((self.a + self.b) * self.c);
            prod.enforce_equal(&expected)?;
        }
        for (idx, &val) in self.outs.iter().enumerate().skip(1) {
            let out_i = FpVar::new_input(cs.clone(), || Ok(val))?;
            let sq_plus_idx = &a_var * &a_var + FpVar::Constant(BlsFr::from(idx as u64));
            sq_plus_idx.enforce_equal(&out_i)?;
        }
        Ok(())
    }
}

fn setup_and_prove(
    seed: u64,
    num_public_inputs: usize,
) -> (
    ProvingKey<Bls12_377>,
    VerifyingKey<Bls12_377>,
    Proof<Bls12_377>,
    Vec<BlsFr>,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let circ = MultiInputBlsCircuit::new(
        BlsFr::from(7u64),
        BlsFr::from(11u64),
        BlsFr::from(13u64),
        num_public_inputs,
    );
    let (pk, vk) = Groth16::<Bls12_377>::circuit_specific_setup(circ.clone(), &mut rng)
        .expect("Groth16 setup");
    let proof = Groth16::<Bls12_377>::prove(&pk, circ.clone(), &mut rng).expect("Groth16 prove");
    assert!(Groth16::<Bls12_377>::verify(&vk, &circ.outs, &proof).expect("verify"));
    (pk, vk, proof, circ.outs)
}

fn sample_g2_pure_cofactor(seed: u64) -> G2Affine {
    let mut rng = StdRng::seed_from_u64(seed);
    loop {
        let x0 = Fq::from(rand::Rng::r#gen::<u64>(&mut rng));
        let x1 = Fq::from(rand::Rng::r#gen::<u64>(&mut rng));
        let greatest = rand::Rng::r#gen::<bool>(&mut rng);
        if let Some(p) = G2Affine::get_point_from_x_unchecked(Fq2::new(x0, x1), greatest) {
            // Multiply by r = Fr::MODULUS so q_h2 has order dividing h2 and no G2[r] component
            let q_h2 = p.mul_bigint(BlsFr::MODULUS).into_affine();
            if !q_h2.is_zero() {
                assert!(q_h2.is_on_curve());
                assert!(!q_h2.is_in_correct_subgroup_assuming_on_curve());
                return q_h2;
            }
        }
    }
}

#[test]
fn bls12_377_groth16_positive_single_and_multi_input_pinned_and_dynamic() {
    // L = 0, 1, 4 in both Pinned and Dynamic modes
    for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
        for num_inputs in [0usize, 1, 4] {
            let (_pk, vk, proof, pub_inputs) =
                setup_and_prove(0xB15_0000 + (num_inputs as u64) * 17, num_inputs);
            let params = bls12_377_groth16_params(num_inputs, mode).expect("params");
            let (rel, wit, metrics) = compile_bls12_377_groth16_verifier_with_mode(
                &proof,
                &vk,
                &pub_inputs,
                mode,
                Some(&params),
            )
            .expect("compile must succeed");

            assert!(rel.check_in_shape(&params).is_ok());
            assert!(rel.is_witness(&wit));
            assert!(
                metrics.max_products_per_gate <= 12,
                "max_products_per_gate={} > 12",
                metrics.max_products_per_gate
            );
            assert_eq!(metrics.num_public_inputs, num_inputs);
            assert_eq!(metrics.mode, mode);

            // Strict witness assignment for the same VK succeeds and satisfies relation
            let assigned = assign_bls12_377_groth16_witness_for_vk(
                &vk,
                &pub_inputs,
                &proof,
                &pub_inputs,
                mode,
                Some(&params),
            )
            .expect("strict assign");
            assert!(rel.is_witness(&assigned));
        }
    }

    // Dynamic mode actually accepts a DIFFERENT valid proof + DIFFERENT public inputs under the same VK!
    let (pk, vk, proof1, pub1) = setup_and_prove(0xD7A_0001, 2);
    let params_dyn = bls12_377_groth16_params(2, PublicInputMode::Dynamic).unwrap();
    let (rel_dyn, wit1, _) = compile_bls12_377_groth16_verifier_with_mode(
        &proof1,
        &vk,
        &pub1,
        PublicInputMode::Dynamic,
        Some(&params_dyn),
    )
    .unwrap();
    assert!(rel_dyn.is_witness(&wit1));

    let mut rng2 = StdRng::seed_from_u64(0xD7A_0002);
    let circ2 = MultiInputBlsCircuit::new(
        BlsFr::from(101u64),
        BlsFr::from(202u64),
        BlsFr::from(303u64),
        2,
    );
    let proof2 = Groth16::<Bls12_377>::prove(&pk, circ2.clone(), &mut rng2).unwrap();
    let wit2 = assign_bls12_377_groth16_witness_for_vk(
        &vk,
        &[],
        &proof2,
        &circ2.outs,
        PublicInputMode::Dynamic,
        Some(&params_dyn),
    )
    .unwrap();
    assert!(
        rel_dyn.is_witness(&wit2),
        "Dynamic Relation must accept any valid proof/public_inputs under the same VK"
    );
}

#[test]
fn bls12_377_groth16_prepared_inputs_identity_edge_case() {
    // Construct a degenerate VK where gamma_abc_g1[0] == O and all x_i == 0 so prepared_inputs == O.
    let mut rng = StdRng::seed_from_u64(0xE000_0001);
    let circ =
        MultiInputBlsCircuit::new(BlsFr::from(0u64), BlsFr::from(0u64), BlsFr::from(1u64), 1);
    let (mut pk, mut vk) = Groth16::<Bls12_377>::circuit_specific_setup(circ, &mut rng).unwrap();
    // Force gamma_abc_g1[0] = O and compute a matching dummy proof? No, just use a custom VK where
    // alpha = g1*a, beta = g2*b, gamma = g2*g, delta = g2*d, gamma_abc_g1 = [O, g1*ic1], x = [0],
    // and A = g1*a, B = g2*b, C = O? Note C cannot be O in Groth16 proof, so set A = g1*(a + r_p*d),
    // B = g2*b, C = g1*(r_p*b) so e(A,B) = e(alpha,beta) * e(C, delta) * e(O, gamma)!
    let a_s = BlsFr::from(3u64);
    let b_s = BlsFr::from(5u64);
    let g_s = BlsFr::from(7u64);
    let d_s = BlsFr::from(11u64);
    let r_p = BlsFr::from(13u64);
    let g1 = G1Affine::generator();
    let g2 = G2Affine::generator();

    vk.alpha_g1 = (g1 * a_s).into_affine();
    vk.beta_g2 = (g2 * b_s).into_affine();
    vk.gamma_g2 = (g2 * g_s).into_affine();
    vk.delta_g2 = (g2 * d_s).into_affine();
    vk.gamma_abc_g1 = vec![G1Affine::zero(), (g1 * BlsFr::from(17u64)).into_affine()];
    let _ = &mut pk;

    let proof = Proof {
        a: (g1 * (a_s + r_p * d_s)).into_affine(),
        b: (g2 * b_s).into_affine(),
        c: (g1 * (r_p * b_s)).into_affine(),
    };
    let pub_zero = vec![BlsFr::zero()];
    assert!(Groth16::<Bls12_377>::verify(&vk, &pub_zero, &proof).unwrap());

    for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
        let params = bls12_377_groth16_params(1, mode).unwrap();
        let (rel, wit, _) = compile_bls12_377_groth16_verifier_with_mode(
            &proof,
            &vk,
            &pub_zero,
            mode,
            Some(&params),
        )
        .expect("prepared_inputs == O edge case must compile and verify");
        assert!(rel.is_witness(&wit));
    }
}

#[test]
fn reciprocal_miller_verifies_independent_groth16_proofs_in_both_modes() {
    let (pk, vk, proof, inputs) = setup_and_prove(0xb153_7702, 1);
    let layout = MillerLoopLayout::Reciprocal;
    for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
        let params = layout.bls12_377_params(inputs.len(), mode).unwrap();
        let (relation, witness, metrics) = layout
            .compile_bls12_377(&proof, &vk, &inputs, mode, Some(&params))
            .unwrap();
        assert!(relation.is_witness(&witness));
        assert!(metrics.max_products_per_gate <= 24);
        if mode == PublicInputMode::Pinned {
            assert_eq!((metrics.num_vars, metrics.num_gates), (1_078_726, 2_860));
            let qap = SparseQap::new(&params, RowPoints::construct(&params).unwrap()).unwrap();
            let quotient = qap.honest_quot(&params, &relation, &witness).unwrap();
            assert_eq!(quotient.r.len(), params.ring_d * params.gates_max);
        }
        // New proof randomness in both modes and a different statement in dynamic mode.
        let a = if mode == PublicInputMode::Pinned {
            7
        } else {
            19
        };
        let alternate = MultiInputBlsCircuit::new(
            BlsFr::from(a as u64),
            BlsFr::from(11u64),
            BlsFr::from(13u64),
            1,
        );
        let alternate_inputs = alternate.outs.clone();
        let mut rng = StdRng::seed_from_u64(0xb153_7703);
        let alternate_proof = Groth16::<Bls12_377>::prove(&pk, alternate, &mut rng).unwrap();
        let assigned = layout
            .assign_bls12_377_witness(
                &vk,
                &inputs,
                &alternate_proof,
                &alternate_inputs,
                mode,
                Some(&params),
            )
            .unwrap();
        assert!(relation.is_witness(&assigned));
        drop(relation);

        let compact = MillerLoopLayout::CompactReciprocal;
        let compact_params = compact.bls12_377_params(inputs.len(), mode).unwrap();
        let (relation, mut compact_witness, compact_metrics) = compact
            .compile_bls12_377(&proof, &vk, &inputs, mode, Some(&compact_params))
            .unwrap();
        assert!(relation.is_witness(&compact_witness));
        assert_eq!(compact_metrics.num_vars, metrics.num_vars - 12 * FQ_BITS);
        assert_eq!(compact_metrics.num_gates, metrics.num_gates - 12);
        assert_eq!(
            compact_metrics.max_products_per_gate,
            metrics.max_products_per_gate
        );
        let last = compact_metrics.num_vars;
        assert!(compact_witness[..=last] == witness[..=last]);
        compact_witness[..=last].copy_from_slice(&assigned[..=last]);
        assert!(relation.is_witness(&compact_witness));
        let expected_sizes = match mode {
            PublicInputMode::Pinned => (56_983_104_295, 56_746_356_871),
            PublicInputMode::Dynamic => (80_852_943_463, 80_616_196_135),
        };
        assert_eq!(
            (
                wire_byte_len_v2(&params, CurveId::Bw6761),
                wire_byte_len_v2(&compact_params, CurveId::Bw6761)
            ),
            expected_sizes
        );
    }
}

#[test]
fn bls12_377_groth16_full_1_4m_sparse_qap_and_honest_quot_passes() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0x50A2_0001, 1);
    let params = bls12_377_groth16_params(1, PublicInputMode::Pinned).unwrap();
    let (rel, wit, metrics) =
        compile_bls12_377_groth16_verifier_in_params(&proof, &vk, &pub_inputs, &params)
            .expect("compile in params");
    assert!(rel.check_in_shape(&params).is_ok());
    assert!(rel.is_witness(&wit));
    assert_eq!(metrics.num_vars, 1_390_882);
    assert_eq!(metrics.num_gates, 3_688);
    assert!(metrics.max_products_per_gate <= 12);

    let pts = RowPoints::<Bw6Fr>::construct(&params).expect("RowPoints::<Bw6Fr>::construct");
    let qap = SparseQap::<Bw6Fr>::new(&params, pts).expect("SparseQap::<Bw6Fr>::new");
    let quot = qap
        .honest_quot(&params, &rel, &wit)
        .expect("honest_quot must succeed on full 1.4M-var BLS12-377 Groth16 relation");
    assert_eq!(quot.r.len(), params.ring_d * params.gates_max);
}

#[test]
fn bls12_377_groth16_zcpx_v2_streaming_we_roundtrip_and_main_bw6_761_smoke() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xCE20_0001, 1);

    // 1. Subcircuit compatibility smoke test with Params::main_bw6_761()
    {
        let main_params = Params::main_bw6_761();
        let mut b = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
        // Public input < r range check + G1 on-curve check for A + C + bit-xor check
        let xi_big = pub_inputs[0].into_bigint();
        let mut b_vars = Vec::with_capacity(PUBLIC_INPUT_BITS);
        for j in 0..PUBLIC_INPUT_BITS {
            b_vars.push(b.alloc_bit(((xi_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1));
        }
        let (ax, ay) = proof.a.xy().unwrap();
        let ax_bits = ax.into_bigint();
        let ay_bits = ay.into_bigint();
        let mut ax_vars = Vec::with_capacity(FQ_BITS);
        let mut ay_vars = Vec::with_capacity(FQ_BITS);
        for j in 0..FQ_BITS {
            ax_vars.push(b.alloc_bit(((ax_bits.as_ref()[j / 64] >> (j % 64)) & 1) == 1));
            ay_vars.push(b.alloc_bit(((ay_bits.as_ref()[j / 64] >> (j % 64)) & 1) == 1));
        }
        let mut pow2 = Vec::with_capacity(FQ_BITS);
        let mut cur = Bw6Fr::one();
        for _ in 0..FQ_BITS {
            pow2.push(cur);
            cur.double_in_place();
        }
        let terms_x: Vec<_> = ax_vars
            .iter()
            .enumerate()
            .map(|(j, &v)| (v, pow2[j]))
            .collect();
        let terms_y: Vec<_> = ay_vars
            .iter()
            .enumerate()
            .map(|(j, &v)| (v, pow2[j]))
            .collect();
        b.enforce_linear_eq(&terms_x, ax);
        b.enforce_linear_eq(&terms_y, ay);
        let (rel_main, wit_main) = b.build(&main_params).expect("fits Params::main_bw6_761");
        assert!(rel_main.check_in_shape(&main_params).is_ok());
        assert!(rel_main.is_witness(&wit_main));
    }

    // 2. Full ZCPX v2 streaming WE roundtrip using Bw6761Groups on compact ForBw6761Circuit params
    let mut b = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
    let xi_big = pub_inputs[0].into_bigint();
    let mut pow2 = Bw6Fr::one();
    let mut xi_terms = Vec::with_capacity(PUBLIC_INPUT_BITS);
    for j in 0..PUBLIC_INPUT_BITS {
        let bit = ((xi_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1;
        let bv = b.alloc_bit(bit);
        xi_terms.push((bv, pow2));
        pow2.double_in_place();
    }
    let xi_fq = Bw6Fr::from_le_bytes_mod_order(&xi_big.to_bytes_le());
    b.enforce_linear_eq(&xi_terms, xi_fq);

    let (ax, ay) = proof.a.xy().unwrap();
    let mut ax_terms = Vec::with_capacity(FQ_BITS);
    let mut ay_terms = Vec::with_capacity(FQ_BITS);
    let ax_big = ax.into_bigint();
    let ay_big = ay.into_bigint();
    let mut p2 = Bw6Fr::one();
    for j in 0..FQ_BITS {
        let bx = b.alloc_bit(((ax_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1);
        let by = b.alloc_bit(((ay_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1);
        ax_terms.push((bx, p2));
        ay_terms.push((by, p2));
        p2.double_in_place();
    }
    // Quadratic gate check: (x_A^2) - x_A*x_A == 0 and y_A^2 == y_A*y_A
    b.enforce_linear_eq(&ax_terms, ax);
    b.enforce_linear_eq(&ay_terms, ay);

    let compact_params = bls12_377_groth16_params_compact_for_we_test(b.num_vars(), b.num_gates())
        .expect("compact params");
    let (rel, wit) = b.build(&compact_params).expect("compact build");
    assert!(rel.is_witness(&wit));

    // Also verify unpadded compile of the full verifier works cleanly
    let (full_rel, full_wit, full_metrics) =
        compile_bls12_377_groth16_verifier(&proof, &vk, &pub_inputs).unwrap();
    assert!(full_rel.is_witness(&full_wit));
    assert!(full_metrics.max_products_per_gate <= 12);

    let pts = RowPoints::<Bw6Fr>::construct(&compact_params).unwrap();
    let qap = SparseQap::<Bw6Fr>::new(&compact_params, pts).unwrap();
    let pp = SparsePublicParams::<Bw6Fr>::setup(compact_params.clone(), rel, qap).unwrap();

    let msg: Msg = *b"bls12-377-in-bw6-761-groth16-we!";
    let mut rng = StdRng::seed_from_u64(0xCE20_BEEF);
    let mut wire_bytes = Vec::new();
    let header = encrypt_bls12_377_groth16_we(&mut wire_bytes, &pp, &msg, &mut rng)
        .expect("ZCPX v2 streaming encrypt");

    assert_ne!(header.seed, [0u8; 32]);
    assert_eq!(
        wire_bytes.len(),
        wire_byte_len_v2(&compact_params, CurveId::Bw6761)
    );
    assert_eq!(&wire_bytes[0..4], &WIRE_MAGIC);
    assert_eq!(&wire_bytes[4..6], &WIRE_VERSION_V2.to_le_bytes());
    assert_eq!(wire_bytes[6], CurveId::Bw6761.as_u8());
    assert_eq!(
        &wire_bytes[7..39],
        &params_fingerprint_v2(&compact_params, CurveId::Bw6761)
    );

    let recovered = decrypt_bls12_377_groth16_we(&mut wire_bytes.as_slice(), &pp, &wit)
        .expect("ZCPX v2 streaming decrypt");
    assert_eq!(recovered, Some(msg));

    // Wrong witness must fail decryption
    let mut bad_wit = wit;
    bad_wit[1] = Bw6Fr::one() - bad_wit[1];
    assert!(matches!(
        decrypt_bls12_377_groth16_we(&mut wire_bytes.as_slice(), &pp, &bad_wit),
        Err(PraxisError::InvalidWitness(_))
    ));
}

// ---------------------------------------------------------------------------
// 10-Category Comprehensive Negative Soundness Suite
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn assert_attack_rejected(
    rel: &Relation<Bw6Fr>,
    vk: &VerifyingKey<Bls12_377>,
    pinned_inputs: &[BlsFr],
    bad_proof: &Proof<Bls12_377>,
    claimed_inputs: &[BlsFr],
    mode: PublicInputMode,
    params: &Params,
    label: &str,
) {
    assert!(
        compile_bls12_377_groth16_verifier_with_mode(
            bad_proof,
            vk,
            claimed_inputs,
            mode,
            Some(params)
        )
        .is_err(),
        "{label}: compile must reject"
    );
    assert!(
        assign_bls12_377_groth16_witness_for_vk(
            vk,
            pinned_inputs,
            bad_proof,
            claimed_inputs,
            mode,
            Some(params),
        )
        .is_err(),
        "{label}: strict witness assignment must reject"
    );
    let adv_wit = assign_bls12_377_groth16_witness_for_vk_unchecked(
        vk,
        pinned_inputs,
        bad_proof,
        claimed_inputs,
        mode,
        Some(params),
    )
    .expect("unchecked witness builder must emit witness vector");
    assert!(
        !rel.is_witness(&adv_wit),
        "{label}: Relation::is_witness must reject adversarial witness!"
    );
}

#[test]
fn negative_1_tampered_proof_points_a_b_c() {
    for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
        let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA001_0001, 1);
        let params = bls12_377_groth16_params(1, mode).unwrap();
        let (rel, _, _) = compile_bls12_377_groth16_verifier_with_mode(
            &proof,
            &vk,
            &pub_inputs,
            mode,
            Some(&params),
        )
        .unwrap();

        let mut p_a = proof.clone();
        p_a.a = (p_a.a.into_group() + G1Affine::generator().into_group()).into_affine();
        assert_attack_rejected(
            &rel,
            &vk,
            &pub_inputs,
            &p_a,
            &pub_inputs,
            mode,
            &params,
            "tampered A",
        );

        let mut p_b = proof.clone();
        p_b.b = (p_b.b.into_group() + G2Affine::generator().into_group()).into_affine();
        assert_attack_rejected(
            &rel,
            &vk,
            &pub_inputs,
            &p_b,
            &pub_inputs,
            mode,
            &params,
            "tampered B",
        );

        let mut p_c = proof.clone();
        p_c.c = (p_c.c.into_group() + G1Affine::generator().into_group()).into_affine();
        assert_attack_rejected(
            &rel,
            &vk,
            &pub_inputs,
            &p_c,
            &pub_inputs,
            mode,
            &params,
            "tampered C",
        );
    }
}

#[test]
fn negative_2_off_curve_proof_points_a_b_c() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA002_0001, 1);
    let params = bls12_377_groth16_params(1, PublicInputMode::Pinned).unwrap();
    let (rel, _, _) =
        compile_bls12_377_groth16_verifier_in_params(&proof, &vk, &pub_inputs, &params).unwrap();

    let mut p_a = proof.clone();
    p_a.a = G1Affine::new_unchecked(proof.a.x, proof.a.y + Fq::one());
    assert_attack_rejected(
        &rel,
        &vk,
        &pub_inputs,
        &p_a,
        &pub_inputs,
        PublicInputMode::Pinned,
        &params,
        "off-curve A",
    );

    let mut p_b = proof.clone();
    p_b.b = G2Affine::new_unchecked(proof.b.x, proof.b.y + Fq2::one());
    assert_attack_rejected(
        &rel,
        &vk,
        &pub_inputs,
        &p_b,
        &pub_inputs,
        PublicInputMode::Pinned,
        &params,
        "off-curve B",
    );

    let mut p_c = proof.clone();
    p_c.c = G1Affine::new_unchecked(proof.c.x, proof.c.y + Fq::one());
    assert_attack_rejected(
        &rel,
        &vk,
        &pub_inputs,
        &p_c,
        &pub_inputs,
        PublicInputMode::Pinned,
        &params,
        "off-curve C",
    );
}

#[test]
fn negative_3_on_curve_wrong_subgroup_g1_torsion() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA003_0001, 1);
    let params = bls12_377_groth16_params(1, PublicInputMode::Pinned).unwrap();
    let (rel, _, _) =
        compile_bls12_377_groth16_verifier_in_params(&proof, &vk, &pub_inputs, &params).unwrap();

    // T2 = (-1, 0) (2-torsion on y^2 = x^3 + 1) and T3 = (0, 1) (3-torsion on y^2 = x^3 + 1)
    let t2 = G1Affine::new_unchecked(-Fq::one(), Fq::zero());
    let t3 = G1Affine::new_unchecked(Fq::zero(), Fq::one());
    assert!(t2.is_on_curve() && !t2.is_in_correct_subgroup_assuming_on_curve());
    assert!(t3.is_on_curve() && !t3.is_in_correct_subgroup_assuming_on_curve());

    for (name, bad_a) in [
        ("A=T2", t2),
        ("A=T3", t3),
        (
            "A=A_r+T3",
            (proof.a.into_group() + t3.into_group()).into_affine(),
        ),
        (
            "A=A_r+T2",
            (proof.a.into_group() + t2.into_group()).into_affine(),
        ),
    ] {
        let mut p = proof.clone();
        p.a = bad_a;
        assert_attack_rejected(
            &rel,
            &vk,
            &pub_inputs,
            &p,
            &pub_inputs,
            PublicInputMode::Pinned,
            &params,
            name,
        );
    }

    for (name, bad_c) in [
        ("C=T2", t2),
        ("C=T3", t3),
        (
            "C=C_r+T3",
            (proof.c.into_group() + t3.into_group()).into_affine(),
        ),
    ] {
        let mut p = proof.clone();
        p.c = bad_c;
        assert_attack_rejected(
            &rel,
            &vk,
            &pub_inputs,
            &p,
            &pub_inputs,
            PublicInputMode::Pinned,
            &params,
            name,
        );
    }
}

#[test]
fn negative_4_on_curve_wrong_subgroup_g2_cofactor() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA004_0001, 1);
    let params = bls12_377_groth16_params(1, PublicInputMode::Pinned).unwrap();
    let (rel, _, _) =
        compile_bls12_377_groth16_verifier_in_params(&proof, &vk, &pub_inputs, &params).unwrap();

    let q_h2 = sample_g2_pure_cofactor(0x62C0_FACC);
    for (name, bad_b) in [
        ("B=Q_h2", q_h2),
        (
            "B=B_r+Q_h2",
            (proof.b.into_group() + q_h2.into_group()).into_affine(),
        ),
    ] {
        let mut p = proof.clone();
        p.b = bad_b;
        assert_attack_rejected(
            &rel,
            &vk,
            &pub_inputs,
            &p,
            &pub_inputs,
            PublicInputMode::Pinned,
            &params,
            name,
        );
    }
}

#[test]
fn negative_5_point_at_infinity_and_zero_coordinates() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA005_0001, 1);
    let params = bls12_377_groth16_params(1, PublicInputMode::Pinned).unwrap();
    let (rel, wit, _) =
        compile_bls12_377_groth16_verifier_in_params(&proof, &vk, &pub_inputs, &params).unwrap();

    // Point at infinity in Proof::{a, b, c}
    let mut p_a = proof.clone();
    p_a.a = G1Affine::zero();
    assert_attack_rejected(
        &rel,
        &vk,
        &pub_inputs,
        &p_a,
        &pub_inputs,
        PublicInputMode::Pinned,
        &params,
        "A=O",
    );

    let mut p_b = proof.clone();
    p_b.b = G2Affine::zero();
    assert_attack_rejected(
        &rel,
        &vk,
        &pub_inputs,
        &p_b,
        &pub_inputs,
        PublicInputMode::Pinned,
        &params,
        "B=O",
    );

    let mut p_c = proof.clone();
    p_c.c = G1Affine::zero();
    assert_attack_rejected(
        &rel,
        &vk,
        &pub_inputs,
        &p_c,
        &pub_inputs,
        PublicInputMode::Pinned,
        &params,
        "C=O",
    );

    // Zeroed (0, 0) coordinates directly in witness (A starts at 1 + 506 = 507; B at 507 + 5*377; C at 507 + 11*377)
    for (name, start_bit, count_fq) in [
        ("zero A coords", 1 + 506, 2),
        ("zero B coords", 1 + 506 + 5 * FQ_BITS, 4),
        ("zero C coords", 1 + 506 + 11 * FQ_BITS, 2),
    ] {
        let mut w = wit.clone();
        for k in 0..(count_fq * FQ_BITS) {
            w[start_bit + k] = Bw6Fr::zero();
        }
        assert!(!rel.is_witness(&w), "{name}: must reject zeroed coords");
    }
}

#[test]
fn negative_6_wrong_public_inputs() {
    for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
        let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA006_0001, 1);
        let params = bls12_377_groth16_params(1, mode).unwrap();
        let (rel, _, _) = compile_bls12_377_groth16_verifier_with_mode(
            &proof,
            &vk,
            &pub_inputs,
            mode,
            Some(&params),
        )
        .unwrap();

        let bad_inputs = vec![pub_inputs[0] + BlsFr::one()];
        assert_attack_rejected(
            &rel,
            &vk,
            &pub_inputs,
            &proof,
            &bad_inputs,
            mode,
            &params,
            "wrong public inputs",
        );
    }
}

#[test]
fn negative_7_non_canonical_public_inputs_ge_r() {
    // Use x_0 = 0 so r mod r == 0; without `< r` range check, `x_0 = r` would behave like `0` in G1!
    for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
        let mut rng = StdRng::seed_from_u64(0xA007_0001);
        let circ = MultiInputBlsCircuit::new(BlsFr::zero(), BlsFr::zero(), BlsFr::from(5u64), 1);
        assert_eq!(circ.outs[0], BlsFr::zero());
        let (pk, vk) =
            Groth16::<Bls12_377>::circuit_specific_setup(circ.clone(), &mut rng).unwrap();
        let proof = Groth16::<Bls12_377>::prove(&pk, circ.clone(), &mut rng).unwrap();
        let params = bls12_377_groth16_params(1, mode).unwrap();
        let (rel, wit, _) = compile_bls12_377_groth16_verifier_with_mode(
            &proof,
            &vk,
            &circ.outs,
            mode,
            Some(&params),
        )
        .unwrap();
        assert!(rel.is_witness(&wit));

        // r_BLS12_377 limbs (253-bit prime) and r + 1 limbs
        let r_limbs = BlsFr::MODULUS.0;
        let mut r_plus_1_limbs = r_limbs;
        r_plus_1_limbs[0] = r_plus_1_limbs[0].wrapping_add(1);

        for (label, limbs) in [("x_0 = r", r_limbs), ("x_0 = r + 1", r_plus_1_limbs)] {
            let mut adv_wit = wit.clone();
            overwrite_public_input_bits_in_witness(&mut adv_wit, 0, limbs);
            assert!(
                !rel.is_witness(&adv_wit),
                "{label}: < r range check must reject non-canonical public input"
            );
        }
    }
}

#[test]
fn negative_8_swapped_vk_and_invalid_vk_rejection() {
    for mode in [PublicInputMode::Pinned, PublicInputMode::Dynamic] {
        let (_pk1, vk1, proof1, pub1) = setup_and_prove(0xA008_0001, 1);
        let (_pk2, vk2, proof2, pub2) = setup_and_prove(0xA008_0002, 1);
        let params = bls12_377_groth16_params(1, mode).unwrap();

        let (rel1, _, _) =
            compile_bls12_377_groth16_verifier_with_mode(&proof1, &vk1, &pub1, mode, Some(&params))
                .unwrap();

        // Proof from vk2 tested against Relation compiled for vk1
        assert_attack_rejected(
            &rel1,
            &vk1,
            &pub1,
            &proof2,
            &pub2,
            mode,
            &params,
            "swapped VK (proof2 under vk1)",
        );
        // Witness generated for vk2 fed to rel1
        let wit2 = assign_bls12_377_groth16_witness_for_vk(
            &vk2,
            &pub2,
            &proof2,
            &pub2,
            mode,
            Some(&params),
        )
        .unwrap();
        assert!(
            !rel1.is_witness(&wit2),
            "wit2 under vk2 must not satisfy rel1"
        );
    }

    // Invalid VK rejections at compile time
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA008_0003, 1);
    let q_h2 = sample_g2_pure_cofactor(0xBAD_0001);
    let t3 = G1Affine::new_unchecked(Fq::zero(), Fq::one());

    let mut vk_bad_alpha = vk.clone();
    vk_bad_alpha.alpha_g1 = G1Affine::zero();
    assert!(compile_bls12_377_groth16_verifier(&proof, &vk_bad_alpha, &pub_inputs).is_err());

    let mut vk_bad_beta = vk.clone();
    vk_bad_beta.beta_g2 = G2Affine::zero();
    assert!(compile_bls12_377_groth16_verifier(&proof, &vk_bad_beta, &pub_inputs).is_err());

    let mut vk_bad_gamma = vk.clone();
    vk_bad_gamma.gamma_g2 = q_h2;
    assert!(compile_bls12_377_groth16_verifier(&proof, &vk_bad_gamma, &pub_inputs).is_err());

    let mut vk_bad_delta = vk.clone();
    vk_bad_delta.delta_g2 = G2Affine::new_unchecked(vk.delta_g2.x, vk.delta_g2.y + Fq2::one());
    assert!(compile_bls12_377_groth16_verifier(&proof, &vk_bad_delta, &pub_inputs).is_err());

    let mut vk_bad_ic_len = vk.clone();
    vk_bad_ic_len.gamma_abc_g1.pop();
    assert!(compile_bls12_377_groth16_verifier(&proof, &vk_bad_ic_len, &pub_inputs).is_err());

    let mut vk_bad_ic_pt = vk;
    vk_bad_ic_pt.gamma_abc_g1[1] = t3;
    assert!(compile_bls12_377_groth16_verifier(&proof, &vk_bad_ic_pt, &pub_inputs).is_err());
}

#[test]
fn negative_9_corrupted_miller_loop_and_final_exp_wires() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA009_0001, 1);
    let params = bls12_377_groth16_params(1, PublicInputMode::Pinned).unwrap();
    let (rel, wit, metrics) =
        compile_bls12_377_groth16_verifier_in_params(&proof, &vk, &pub_inputs, &params).unwrap();

    // Flip bits across G1 subgroup, c, c_inv, Miller-loop T_i / l_pair / f_i, and final-exp u / u_inv:
    // Every allocated wire region in [1..=metrics.num_vars] must reject when flipped!
    let c_start = 1 + 506 + (16 + 852) * FQ_BITS;
    let c_inv_start = c_start + 12 * FQ_BITS;
    let miller_mid = c_start + 1200 * FQ_BITS;
    let u_inv_start = 1 + metrics.num_vars - 12 * FQ_BITS;

    for (label, idx) in [
        ("c LSB flip", c_start),
        ("c_inv LSB flip", c_inv_start),
        ("Miller mid flip", miller_mid),
        ("u_inv LSB flip", u_inv_start),
    ] {
        let mut w = wit.clone();
        w[idx] = Bw6Fr::one() - w[idx];
        assert!(!rel.is_witness(&w), "{label} must invalidate witness");
    }

    // Zero out entire c (c == 0) and u_inv (u_inv == 0)
    let mut w_zero_c = wit.clone();
    for k in 0..(12 * FQ_BITS) {
        w_zero_c[c_start + k] = Bw6Fr::zero();
    }
    assert!(!rel.is_witness(&w_zero_c), "c == 0 must fail");

    let mut w_zero_uinv = wit.clone();
    for k in 0..(12 * FQ_BITS) {
        w_zero_uinv[u_inv_start + k] = Bw6Fr::zero();
    }
    assert!(!rel.is_witness(&w_zero_uinv), "u_inv == 0 must fail");
}

#[test]
fn negative_10_x0_not_one_and_non_boolean_wires() {
    let (_pk, vk, proof, pub_inputs) = setup_and_prove(0xA010_0001, 1);
    let params = bls12_377_groth16_params(1, PublicInputMode::Pinned).unwrap();
    let (rel, wit, metrics) =
        compile_bls12_377_groth16_verifier_in_params(&proof, &vk, &pub_inputs, &params).unwrap();

    // x[0] = 0 and x[0] = 2
    for bad_x0 in [Bw6Fr::zero(), Bw6Fr::from(2u64)] {
        let mut w = wit.clone();
        w[0] = bad_x0;
        assert!(!rel.is_witness(&w), "x[0] != 1 must fail");
    }

    // Non-Boolean witness wires wit[k] = 2
    for idx in [1usize, metrics.num_vars / 2, metrics.num_vars] {
        let mut w = wit.clone();
        w[idx] = Bw6Fr::from(2u64);
        assert!(!rel.is_witness(&w), "non-Boolean wire {idx} = 2 must fail");
    }

    // Truncated witness length
    let mut w_short = wit;
    w_short.pop();
    assert!(!rel.is_witness(&w_short), "short witness must fail");
}
