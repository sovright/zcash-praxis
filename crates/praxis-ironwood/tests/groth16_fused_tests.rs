use ark_bn254::{Bn254, Fq, Fq2, Fq12, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup};
use ark_ff::{BigInteger, Field, One, PrimeField, Zero};
use ark_groth16::Groth16;
use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use group::Group;
use rand::{SeedableRng, rngs::StdRng};

use praxis_core::{Params, PraxisError};
use praxis_ironwood::MillerLoopLayout;
use praxis_ironwood::groth16_bridge::{
    IronwoodGroth16Package, prove_full_ironwood_action_groth16, prove_ironwood_action_groth16,
};
use praxis_ironwood::groth16_fused::{
    compile_fused_groth16_pairing_verifier, compile_fused_groth16_pairing_verifier_in_params,
};
use praxis_ironwood::groth16_pairing::{eval_line_at_g1, g2_frobenius_p, g2_neg_frobenius_p2};
use praxis_ironwood::ironwood_crypto::FullIronwoodActionWitness;
use praxis_ironwood::trustless_circuit::prove_trustless_ironwood_pay;
use praxis_ironwood::types::IronwoodActionPublic;
use praxis_ironwood::usecases::sample_merchant_payment;

use pasta_curves::pallas;

const BASELINE_VARS: usize = 3_108_940;
const BASELINE_GATES: usize = 15_765;

#[derive(Clone)]
struct MultiPubTestCircuit {
    n_pub: usize,
    x: Option<Fr>,
    pubs: Vec<Option<Fr>>,
}

impl MultiPubTestCircuit {
    fn empty(n_pub: usize) -> Self {
        Self {
            n_pub,
            x: None,
            pubs: vec![None; n_pub],
        }
    }

    fn with_witness(n_pub: usize, x: Fr) -> (Self, Vec<Fr>) {
        let mut pubs_val = Vec::with_capacity(n_pub);
        let mut cur = x * x + Fr::from(7u64);
        for i in 0..n_pub {
            pubs_val.push(cur);
            cur = cur * x + Fr::from((i as u64) + 3);
        }
        let pubs = pubs_val.iter().map(|&v| Some(v)).collect();
        (
            Self {
                n_pub,
                x: Some(x),
                pubs,
            },
            pubs_val,
        )
    }
}

impl ConstraintSynthesizer<Fr> for MultiPubTestCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let x_var = FpVar::new_witness(cs.clone(), || {
            self.x.ok_or(SynthesisError::AssignmentMissing)
        })?;
        let mut expected = &x_var * &x_var + FpVar::Constant(Fr::from(7u64));
        for i in 0..self.n_pub {
            let p_var = FpVar::new_input(cs.clone(), || {
                self.pubs[i].ok_or(SynthesisError::AssignmentMissing)
            })?;
            expected.enforce_equal(&p_var)?;
            expected = &expected * &x_var + FpVar::Constant(Fr::from((i as u64) + 3));
        }
        Ok(())
    }
}

fn fq_to_254_fr_bits(val: Fq) -> [Fr; 254] {
    let bytes = val.into_bigint().to_bytes_le();
    let mut out = [Fr::zero(); 254];
    for (i, slot) in out.iter_mut().enumerate() {
        let bit = (bytes[i / 8] >> (i % 8)) & 1;
        *slot = if bit == 1 { Fr::one() } else { Fr::zero() };
    }
    out
}

fn overwrite_fq_254_bits(wit: &mut [Fr], start: usize, val: Fq) {
    let bits = fq_to_254_fr_bits(val);
    wit[start..start + 254].copy_from_slice(&bits);
}

fn find_unique_fq_offset(wit: &[Fr], val: Fq) -> usize {
    let bits = fq_to_254_fr_bits(val);
    let mut found = None;
    for idx in 1..=wit.len() - 254 {
        if wit[idx..idx + 254] == bits {
            assert!(
                found.is_none(),
                "expected unique 254-bit Fq match in witness"
            );
            found = Some(idx);
        }
    }
    found.expect("expected 254-bit Fq value in witness")
}

fn find_first_fq_offset(wit: &[Fr], val: Fq) -> usize {
    let bits = fq_to_254_fr_bits(val);
    for idx in 1..=wit.len() - 254 {
        if wit[idx..idx + 254] == bits {
            return idx;
        }
    }
    panic!("expected 254-bit Fq value in witness");
}

fn find_g2_cofactor_point() -> G2Affine {
    for k in 1u64..100 {
        let x = Fq2::new(Fq::from(k), Fq::one());
        if let Some(pt) = G2Affine::get_point_from_x_unchecked(x, false)
            && pt.is_on_curve()
            && !pt.is_in_correct_subgroup_assuming_on_curve()
        {
            return pt;
        }
    }
    panic!("failed to find BN254 G2 cofactor point");
}

fn dummy_action_public() -> IronwoodActionPublic {
    let g = pallas::Point::generator();
    IronwoodActionPublic {
        rt: pallas::Base::from(1u64),
        cv_net: g,
        nf_old: pallas::Base::from(2u64),
        rk: g,
        cm_x: pallas::Base::from(3u64),
        enable_spends: true,
        enable_outputs: true,
    }
}

#[test]
fn reciprocal_miller_relations_accept_independent_proofs_of_the_same_statement() {
    let mut rng = StdRng::seed_from_u64(0xAC_C016);
    let (pk, vk) =
        Groth16::<Bn254>::circuit_specific_setup(MultiPubTestCircuit::empty(1), &mut rng).unwrap();
    let mut package = |x: u64| {
        let (circuit, inputs) = MultiPubTestCircuit::with_witness(1, Fr::from(x));
        IronwoodGroth16Package {
            proof: Groth16::<Bn254>::prove(&pk, circuit, &mut rng).unwrap(),
            public_inputs: inputs,
            vk: vk.clone(),
            action_public: dummy_action_public(),
        }
    };
    let original = Params::for_bn254_in_bn254();
    let mut num_vars = Vec::new();
    for layout in [
        MillerLoopLayout::Reciprocal,
        MillerLoopLayout::CompactReciprocal,
    ] {
        let (relation, witness, metrics) = layout.compile_bn254(&package(41), None).unwrap();
        assert!(relation.is_witness(&witness));
        assert!(metrics.num_vars <= original.n_vars * 4 / 5);
        assert!(metrics.num_gates <= original.gates_max * 4 / 5);
        assert!(metrics.max_products_per_gate <= original.products_max);
        num_vars.push(metrics.num_vars);
        drop(witness);

        let (_, mut second_witness, _) = layout.compile_bn254(&package(41), None).unwrap();
        assert!(relation.is_witness(&second_witness));
        let mid = second_witness.len() / 2;
        second_witness[mid] = Fr::one() - second_witness[mid];
        assert!(!relation.is_witness(&second_witness));
        drop(second_witness);

        let (_, other_statement, _) = layout.compile_bn254(&package(42), None).unwrap();
        assert!(!relation.is_witness(&other_statement));
    }
    assert!(num_vars[1] < num_vars[0]);
}

#[test]
fn m2_compressed_fused_verifier_strictly_reduces_counts_and_fits_params_bn254_in_bn254() {
    let params = Params::for_bn254_in_bn254();
    params
        .validate_bn254()
        .expect("Params::for_bn254_in_bn254 must validate");

    let mut rng = StdRng::seed_from_u64(0x2026_0201);
    let iw = FullIronwoodActionWitness::sample(2001, 200_000_000, 100_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();

    // 1. prove_ironwood_action_groth16
    let (_pk1, pkg1) = prove_ironwood_action_groth16(
        action_pub.clone(),
        200_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    assert!(pkg1.verify().unwrap());

    // 2. prove_full_ironwood_action_groth16
    let (_pk2, pkg2) = prove_full_ironwood_action_groth16(action_pub, &iw, true, &mut rng).unwrap();
    assert!(pkg2.verify().unwrap());

    // 3. prove_trustless_ironwood_pay
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(111u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(222u64);
    let (pay_pub, pay_wit) =
        sample_merchant_payment(2002, 100_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let (_pk3, pkg3, _) = prove_trustless_ironwood_pay(
        pay_pub,
        &pay_wit,
        &merchant_gd,
        &merchant_pkd,
        50_000_000,
        Fr::from(0x1111_2222u64),
        2_950_000,
        Fr::from(0x3333_4444u64),
        Fr::from(99u64),
        &mut rng,
    )
    .unwrap();
    assert!(pkg3.verify().unwrap());

    for (label, pkg) in [
        ("action_binding", &pkg1),
        ("full_action", &pkg2),
        ("trustless_pay", &pkg3),
    ] {
        let (rel, wit, metrics) = compile_fused_groth16_pairing_verifier(pkg)
            .unwrap_or_else(|e| panic!("{label} compile failed: {e}"));
        assert!(
            metrics.num_vars < BASELINE_VARS,
            "{label}: num_vars {} >= baseline {BASELINE_VARS}",
            metrics.num_vars
        );
        assert!(
            metrics.num_gates < BASELINE_GATES,
            "{label}: num_gates {} >= baseline {BASELINE_GATES}",
            metrics.num_gates
        );
        assert!(
            metrics.max_products_per_gate <= params.products_max,
            "{label}: max_products_per_gate {} > {}",
            metrics.max_products_per_gate,
            params.products_max
        );
        assert_eq!(metrics.miller_loop_steps, 65);
        assert_eq!(rel.n_vars, metrics.num_vars);
        assert_eq!(rel.gates.len(), metrics.num_gates);
        rel.check_in_shape(&params)
            .unwrap_or_else(|e| panic!("{label}: check_in_shape failed: {e}"));
        assert!(rel.is_witness(&wit), "{label}: valid witness rejected");

        let (rel_p, wit_p, m_p) = compile_fused_groth16_pairing_verifier_in_params(pkg, &params)
            .unwrap_or_else(|e| panic!("{label} compile_in_params failed: {e}"));
        assert!(rel_p.check_in_shape(&params).is_ok());
        assert!(rel_p.is_witness(&wit_p));
        assert_eq!(m_p.num_vars, params.n_vars);
        assert_eq!(m_p.num_gates, params.gates_max);
    }
}

#[test]
fn m2_single_and_multi_public_input_ark_groth16_proofs_match_native_and_fit_params() {
    let params = Params::for_bn254_in_bn254();
    let mut rng = StdRng::seed_from_u64(0x2026_0202);
    let action_public = dummy_action_public();

    for n_pub in [1usize, 2, 4, 5, 8] {
        let (pk, vk) =
            Groth16::<Bn254>::circuit_specific_setup(MultiPubTestCircuit::empty(n_pub), &mut rng)
                .unwrap();
        let (circuit, public_inputs) =
            MultiPubTestCircuit::with_witness(n_pub, Fr::from(17u64 + n_pub as u64));
        let proof = Groth16::<Bn254>::prove(&pk, circuit, &mut rng).unwrap();
        assert!(Groth16::<Bn254>::verify(&vk, &public_inputs, &proof).unwrap());

        let pkg = IronwoodGroth16Package {
            action_public: action_public.clone(),
            public_inputs,
            proof,
            vk,
        };
        let (rel, wit, metrics) = compile_fused_groth16_pairing_verifier(&pkg).unwrap();
        assert!(metrics.num_vars < BASELINE_VARS);
        assert!(metrics.num_gates < BASELINE_GATES);
        assert!(metrics.max_products_per_gate <= params.products_max);
        assert!(rel.check_in_shape(&params).is_ok());
        assert!(
            rel.is_witness(&wit),
            "n_pub={n_pub}: valid proof must satisfy compiled relation"
        );
    }
}

#[test]
fn m2_rejects_tampered_proofs_public_inputs_cofactor_g2_and_swapped_vks() {
    let mut rng = StdRng::seed_from_u64(0x2026_0203);
    let iw = FullIronwoodActionWitness::sample(2003, 150_000_000, 60_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();

    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub.clone(),
        150_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    assert!(pkg.verify().unwrap());

    // 1. Tampered proof.a (wrong on-curve + off-curve)
    let wrong_a =
        (G1Projective::from(pkg.proof.a) + G1Projective::from(G1Affine::generator())).into_affine();
    let mut bad_a_on = pkg.clone();
    bad_a_on.proof.a = wrong_a;
    assert!(compile_fused_groth16_pairing_verifier(&bad_a_on).is_err());

    let mut bad_a_off = pkg.clone();
    bad_a_off.proof.a = G1Affine::new_unchecked(pkg.proof.a.x, pkg.proof.a.y + Fq::one());
    assert!(compile_fused_groth16_pairing_verifier(&bad_a_off).is_err());

    // 2. Tampered proof.b (wrong on-curve + off-curve + h2 cofactor non-G2 point)
    let wrong_b =
        (G2Projective::from(pkg.proof.b) + G2Projective::from(G2Affine::generator())).into_affine();
    let mut bad_b_on = pkg.clone();
    bad_b_on.proof.b = wrong_b;
    assert!(compile_fused_groth16_pairing_verifier(&bad_b_on).is_err());

    let mut bad_b_off = pkg.clone();
    bad_b_off.proof.b = G2Affine::new_unchecked(
        pkg.proof.b.x,
        pkg.proof.b.y + Fq2::new(Fq::one(), Fq::zero()),
    );
    assert!(compile_fused_groth16_pairing_verifier(&bad_b_off).is_err());

    let cof_b = find_g2_cofactor_point();
    let mut bad_b_cof = pkg.clone();
    bad_b_cof.proof.b = cof_b;
    assert!(compile_fused_groth16_pairing_verifier(&bad_b_cof).is_err());

    // 3. Tampered proof.c (wrong on-curve + off-curve)
    let wrong_c =
        (G1Projective::from(pkg.proof.c) + G1Projective::from(G1Affine::generator())).into_affine();
    let mut bad_c_on = pkg.clone();
    bad_c_on.proof.c = wrong_c;
    assert!(compile_fused_groth16_pairing_verifier(&bad_c_on).is_err());

    let mut bad_c_off = pkg.clone();
    bad_c_off.proof.c = G1Affine::new_unchecked(pkg.proof.c.x, pkg.proof.c.y + Fq::one());
    assert!(compile_fused_groth16_pairing_verifier(&bad_c_off).is_err());

    // 4. Tampered public_inputs (modified, truncated, extra)
    let mut mod_pub = pkg.clone();
    mod_pub.public_inputs[0] += Fr::one();
    assert!(compile_fused_groth16_pairing_verifier(&mod_pub).is_err());

    let mut trunc_pub = pkg.clone();
    trunc_pub.public_inputs.pop();
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&trunc_pub),
        Err(PraxisError::InvalidWitness(_))
    ));

    let mut extra_pub = pkg.clone();
    extra_pub.public_inputs.push(Fr::from(123u64));
    assert!(matches!(
        compile_fused_groth16_pairing_verifier(&extra_pub),
        Err(PraxisError::InvalidWitness(_))
    ));

    // 5. Swapped VK (same circuit shape, different setup)
    let (_pk_other, pkg_other) = prove_ironwood_action_groth16(
        action_pub,
        150_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    let swapped_vk = IronwoodGroth16Package {
        vk: pkg_other.vk,
        ..pkg
    };
    assert!(compile_fused_groth16_pairing_verifier(&swapped_vk).is_err());
}

#[test]
fn m2_witness_tampering_bit_flips_non_boolean_wrong_len_and_cheating_prover_rejected() {
    let params = Params::for_bn254_in_bn254();
    let mut rng = StdRng::seed_from_u64(0x2026_0204);

    // Setup single circuit VK and prove two distinct statements (pub1 != pub2) under the SAME VK
    let (pk, vk) =
        Groth16::<Bn254>::circuit_specific_setup(MultiPubTestCircuit::empty(2), &mut rng).unwrap();
    let (c1, pub1) = MultiPubTestCircuit::with_witness(2, Fr::from(41u64));
    let (c2, pub2) = MultiPubTestCircuit::with_witness(2, Fr::from(97u64));
    let proof1 = Groth16::<Bn254>::prove(&pk, c1, &mut rng).unwrap();
    let proof2 = Groth16::<Bn254>::prove(&pk, c2, &mut rng).unwrap();
    assert_ne!(proof1.a, proof2.a);
    assert_ne!(pub1, pub2);

    let action_public = dummy_action_public();
    let pkg1 = IronwoodGroth16Package {
        action_public: action_public.clone(),
        public_inputs: pub1,
        proof: proof1,
        vk: vk.clone(),
    };
    let pkg2 = IronwoodGroth16Package {
        action_public,
        public_inputs: pub2,
        proof: proof2,
        vk,
    };

    let (rel, wit, _) = compile_fused_groth16_pairing_verifier_in_params(&pkg1, &params).unwrap();
    assert!(rel.check_in_shape(&params).is_ok());
    assert!(rel.is_witness(&wit));

    // 1. Witness bit flips at 0, 1, mid, last
    for idx in [0usize, 1, wit.len() / 2, wit.len() - 1] {
        let mut flipped = wit.clone();
        flipped[idx] = Fr::one() - flipped[idx];
        assert!(
            !rel.is_witness(&flipped),
            "bit flip at index {idx} must be rejected"
        );
    }

    // 2. Non-Boolean witness value (Fr::from(2u64))
    let mut non_bool = wit.clone();
    non_bool[1] = Fr::from(2u64);
    assert!(!rel.is_witness(&non_bool));

    // 3. Wrong witness lengths
    assert!(!rel.is_witness(&wit[..wit.len() - 1]));
    let mut too_long = wit.clone();
    too_long.push(Fr::zero());
    assert!(!rel.is_witness(&too_long));
    assert!(!rel.is_witness(&[]));

    // 4. Direct witness overwrite of A, B (including h2 cofactor B), and C
    let wrong_a = (G1Projective::from(pkg1.proof.a) + G1Projective::from(G1Affine::generator()))
        .into_affine();
    let mut bad_wit_a_on = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_a_on, 1, wrong_a.x);
    overwrite_fq_254_bits(&mut bad_wit_a_on, 1 + 254, wrong_a.y);
    assert!(!rel.is_witness(&bad_wit_a_on));

    let mut bad_wit_a_off = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_a_off, 1 + 254, pkg1.proof.a.y + Fq::one());
    assert!(!rel.is_witness(&bad_wit_a_off));

    let b_off = find_unique_fq_offset(&wit, pkg1.proof.b.x.c0);
    let wrong_b = (G2Projective::from(pkg1.proof.b) + G2Projective::from(G2Affine::generator()))
        .into_affine();
    let mut bad_wit_b_on = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off, wrong_b.x.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off + 254, wrong_b.x.c1);
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off + 2 * 254, wrong_b.y.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_on, b_off + 3 * 254, wrong_b.y.c1);
    assert!(!rel.is_witness(&bad_wit_b_on));

    let cof_b = find_g2_cofactor_point();
    let mut bad_wit_b_cof = wit.clone();
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off, cof_b.x.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off + 254, cof_b.x.c1);
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off + 2 * 254, cof_b.y.c0);
    overwrite_fq_254_bits(&mut bad_wit_b_cof, b_off + 3 * 254, cof_b.y.c1);
    assert!(!rel.is_witness(&bad_wit_b_cof));

    let c_off = find_unique_fq_offset(&wit, pkg1.proof.c.x);
    let wrong_c = (G1Projective::from(pkg1.proof.c) + G1Projective::from(G1Affine::generator()))
        .into_affine();
    let mut bad_wit_c_on = wit;
    overwrite_fq_254_bits(&mut bad_wit_c_on, c_off, wrong_c.x);
    overwrite_fq_254_bits(&mut bad_wit_c_on, c_off + 254, wrong_c.y);
    assert!(!rel.is_witness(&bad_wit_c_on));

    // 5. Cheating prover: honest intermediate curve/Miller/Frobenius/CRT witness for a wrong
    //    on-curve proof (pkg2 under the SAME vk with A' = pkg2.proof.a != pkg1.proof.a)
    //    must still be rejected by rel1 (bound to pub1's M_const)!
    let (_rel2, cheated_wit, _) =
        compile_fused_groth16_pairing_verifier_in_params(&pkg2, &params).unwrap();
    assert!(!rel.is_witness(&cheated_wit));
}

#[test]
fn m2_fused_verifier_boundary_n_pub_zero_l_zero_and_rejects_identity_vk_or_proof() {
    let mut rng = StdRng::seed_from_u64(0x2026_0299);
    let (pk0, vk0) =
        Groth16::<Bn254>::circuit_specific_setup(MultiPubTestCircuit::empty(0), &mut rng).unwrap();
    let (c0, pub0) = MultiPubTestCircuit::with_witness(0, Fr::from(13u64));
    let proof0 = Groth16::<Bn254>::prove(&pk0, c0, &mut rng).unwrap();
    assert!(Groth16::<Bn254>::verify(&vk0, &pub0, &proof0).unwrap());

    // 1. n_pub == 0 must compile & verify
    let pkg0 = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: pub0,
        proof: proof0.clone(),
        vk: vk0.clone(),
    };
    let (rel0, wit0, _) = compile_fused_groth16_pairing_verifier(&pkg0).unwrap();
    assert!(rel0.is_witness(&wit0));

    // 2. L == O (with non-zero proof.{a,b,c}) must compile & verify
    let mut vk_lz = vk0.clone();
    vk_lz.gamma_abc_g1 = vec![G1Affine::zero()];
    vk_lz.delta_g2 = vk_lz.beta_g2;
    let mut proof_lz = proof0.clone();
    proof_lz.a = (G1Projective::from(vk_lz.alpha_g1) * Fr::from(2u64)).into_affine();
    proof_lz.b = vk_lz.beta_g2;
    proof_lz.c = vk_lz.alpha_g1;
    assert!(Groth16::<Bn254>::verify(&vk_lz, &[], &proof_lz).unwrap());
    let pkg_lz = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: vec![],
        proof: proof_lz,
        vk: vk_lz,
    };
    let (rel_lz, wit_lz, _) = compile_fused_groth16_pairing_verifier(&pkg_lz).unwrap();
    assert!(rel_lz.is_witness(&wit_lz));

    // 3. Valid ark-groth16 proof with proof.a == O (e(O,B)*e(-alpha,-beta)*e(-alpha,beta) = 1) -> Err (not silent false!)
    let mut vk_a0 = vk0.clone();
    vk_a0.gamma_abc_g1 = vec![G1Affine::zero()];
    vk_a0.delta_g2 = -vk_a0.beta_g2;
    let mut proof_a0 = proof0.clone();
    proof_a0.a = G1Affine::zero();
    proof_a0.b = G2Affine::generator();
    proof_a0.c = vk_a0.alpha_g1;
    assert!(Groth16::<Bn254>::verify(&vk_a0, &[], &proof_a0).unwrap());
    let pkg_a0 = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: vec![],
        proof: proof_a0,
        vk: vk_a0,
    };
    assert!(compile_fused_groth16_pairing_verifier(&pkg_a0).is_err());

    // 4. Valid ark-groth16 proof with proof.c == O (e(alpha,beta)*e(-O,delta)*e(-alpha,beta) = 1) -> Err (not silent false!)
    let mut vk_c0 = vk0.clone();
    vk_c0.gamma_abc_g1 = vec![G1Affine::zero()];
    let mut proof_c0 = proof0.clone();
    proof_c0.a = vk_c0.alpha_g1;
    proof_c0.b = vk_c0.beta_g2;
    proof_c0.c = G1Affine::zero();
    assert!(Groth16::<Bn254>::verify(&vk_c0, &[], &proof_c0).unwrap());
    let pkg_c0 = IronwoodGroth16Package {
        action_public: dummy_action_public(),
        public_inputs: vec![],
        proof: proof_c0,
        vk: vk_c0,
    };
    assert!(compile_fused_groth16_pairing_verifier(&pkg_c0).is_err());

    // 5. proof.b == O and vk.{alpha_g1, beta_g2, gamma_g2, delta_g2} == O -> Err (no unwrap panic!)
    let mut pkg_b0 = pkg0.clone();
    pkg_b0.proof.b = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_b0).is_err());

    let mut pkg_vka0 = pkg0.clone();
    pkg_vka0.vk.alpha_g1 = G1Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vka0).is_err());

    let mut pkg_vkb0 = pkg0.clone();
    pkg_vkb0.vk.beta_g2 = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vkb0).is_err());

    let mut pkg_vkg0 = pkg0.clone();
    pkg_vkg0.vk.gamma_g2 = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vkg0).is_err());

    let mut pkg_vkd0 = pkg0;
    pkg_vkd0.vk.delta_g2 = G2Affine::zero();
    assert!(compile_fused_groth16_pairing_verifier(&pkg_vkd0).is_err());
}

fn test_g2_scalar_mul_be_bits(pt: G2Affine, bits_be: &[bool]) -> G2Projective {
    let mut acc = G2Projective::zero();
    let p_proj = G2Projective::from(pt);
    for &bit in bits_be {
        acc = acc.double();
        if bit {
            acc += p_proj;
        }
    }
    acc
}

fn test_affine_double_g2(t: G2Affine) -> (G2Affine, Fq2, Fq2) {
    let three = Fq2::from(3u64);
    let two = Fq2::from(2u64);
    let lam = (three * t.x.square()) * (two * t.y).inverse().unwrap();
    let x3 = lam.square() - two * t.x;
    let y3 = lam * (t.x - x3) - t.y;
    let mu = t.y - lam * t.x;
    (G2Affine::new_unchecked(x3, y3), lam, mu)
}

fn test_affine_add_g2(t: G2Affine, q: G2Affine) -> (G2Affine, Fq2, Fq2) {
    let lam = (q.y - t.y) * (q.x - t.x).inverse().unwrap();
    let x3 = lam.square() - t.x - q.x;
    let y3 = lam * (t.x - x3) - t.y;
    let mu = t.y - lam * t.x;
    (G2Affine::new_unchecked(x3, y3), lam, mu)
}

fn eval_sparse_034_fq12(y_p: Fq, lam: Fq2, mu: Fq2, x_p: Fq) -> Fq12 {
    let line = praxis_ironwood::groth16_pairing::AffineLine { lambda: lam, mu };
    eval_line_at_g1(&line, G1Affine::new_unchecked(x_p, y_p))
}

#[test]
fn m2_negative_witness_c_c_inv_and_k_selector_soundness() {
    let params = Params::for_bn254_in_bn254();
    let mut rng = StdRng::seed_from_u64(0x2026_0301);
    let iw = FullIronwoodActionWitness::sample(3001, 150_000_000, 60_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        150_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    let (rel, wit, _) = compile_fused_groth16_pairing_verifier_in_params(&pkg, &params).unwrap();
    assert!(rel.is_witness(&wit));

    // 1. Locate c_fq12 and c_inv_fq12 from the c * c_inv == 1 gate block (gates 32..36; gate 35 is mod-q)
    let g_c_modq = &rel.gates[35];
    assert!(!g_c_modq.left.is_empty());
    let c_base = g_c_modq
        .left
        .iter()
        .flat_map(|f| f.iter().map(|&(w, _)| w))
        .min()
        .expect("c_fq12 min wire");
    let c_inv_base = g_c_modq
        .right
        .iter()
        .flat_map(|f| f.iter().map(|&(w, _)| w))
        .min()
        .expect("c_inv_fq12 min wire");
    assert_ne!(c_base, c_inv_base);

    // Overwrite c = 0 -> c * c_inv == 1 rejects
    let mut bad_c0 = wit.clone();
    bad_c0[c_base..c_base + 12 * 254].fill(Fr::zero());
    assert!(!rel.is_witness(&bad_c0), "c = 0 must be rejected");

    // Overwrite c_inv = 0 -> c * c_inv == 1 rejects
    let mut bad_cinv0 = wit.clone();
    bad_cinv0[c_inv_base..c_inv_base + 12 * 254].fill(Fr::zero());
    assert!(!rel.is_witness(&bad_cinv0), "c_inv = 0 must be rejected");

    // Flip 1 bit of c (non-zero c with c * c_inv != 1)
    let mut bad_c_flip = wit.clone();
    bad_c_flip[c_base] = Fr::one() - bad_c_flip[c_base];
    assert!(
        !rel.is_witness(&bad_c_flip),
        "flipped c bit must be rejected"
    );

    // 2. Locate unique (k0, k1) selector gate: 1 product of single-var terms, empty linear
    let sel_idx = rel
        .gates
        .iter()
        .position(|g| {
            g.left.len() == 1
                && g.right.len() == 1
                && g.left[0].len() == 1
                && g.right[0].len() == 1
                && g.linear.is_empty()
                && g.left[0][0].1 == Fr::one()
                && g.right[0][0].1 == Fr::one()
                && g.left[0][0].0 != g.right[0][0].0
        })
        .expect("k0 * k1 == 0 selector gate must exist");
    let k0_wire = rel.gates[sel_idx].left[0][0].0;
    let k1_wire = rel.gates[sel_idx].right[0][0].0;

    // Overwrite (k0, k1) = (1, 1) -> k0 * k1 == 0 rejects
    let mut bad_k11 = wit.clone();
    bad_k11[k0_wire] = Fr::one();
    bad_k11[k1_wire] = Fr::one();
    assert!(!rel.is_witness(&bad_k11), "(k0, k1) = (1, 1) must reject");

    // Wrong k (valid k0 * k1 == 0 and valid all-36 mw0_k limb selection gates, wrong k relative to F)
    let cur_is_k0 = wit[k0_wire].is_zero() && wit[k1_wire].is_zero();
    let (new_k0, new_k1) = if cur_is_k0 {
        (Fr::one(), Fr::zero())
    } else {
        (Fr::zero(), Fr::zero())
    };
    let mut bad_wrong_k = wit;
    bad_wrong_k[k0_wire] = new_k0;
    bad_wrong_k[k1_wire] = new_k1;
    // Update the 36 mw0_k limb gates (sel_idx + 1 .. sel_idx + 37) to satisfy selection for new k
    for g in &rel.gates[sel_idx + 1..sel_idx + 37] {
        let mut const_term = Fr::zero();
        let mut k0_coeff = Fr::zero();
        let mut k1_coeff = Fr::zero();
        let mut limb_wires: Vec<(usize, Fr)> = Vec::new();
        for &(w, c) in &g.linear {
            if w == 0 {
                const_term = c;
            } else if w == k0_wire {
                k0_coeff = c;
            } else if w == k1_wire {
                k1_coeff = c;
            } else {
                limb_wires.push((w, c));
            }
        }
        // gate enforces sum(limb_wires) + const_term + k0*k0_coeff + k1*k1_coeff == 0
        let target_fr = -(const_term + new_k0 * k0_coeff + new_k1 * k1_coeff);
        let target_bytes = target_fr.into_bigint().to_bytes_le();
        limb_wires.sort_by_key(|&(w, _)| w);
        for (bit_i, &(w, _)) in limb_wires.iter().enumerate() {
            let bit_val = (target_bytes[bit_i / 8] >> (bit_i % 8)) & 1;
            bad_wrong_k[w] = if bit_val == 1 { Fr::one() } else { Fr::zero() };
        }
        assert!(
            g.eval_residual(&bad_wrong_k).is_zero(),
            "mw0_k selection gate must remain satisfied for wrong k"
        );
    }
    assert!(
        !rel.is_witness(&bad_wrong_k),
        "wrong k (mw0_k mismatch) must be rejected by final pairing equation"
    );
}

#[test]
fn m2_negative_cofactor_torsion_frobenius_and_zero_point_overwrites() {
    let params = Params::for_bn254_in_bn254();
    let mut rng = StdRng::seed_from_u64(0x2026_0302);
    let iw = FullIronwoodActionWitness::sample(3002, 150_000_000, 60_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (_pk, pkg) = prove_ironwood_action_groth16(
        action_pub,
        150_000_000,
        &iw.nk,
        &iw.rho_old,
        &iw.psi_old,
        &mut rng,
    )
    .unwrap();
    let (rel, wit, _) = compile_fused_groth16_pairing_verifier_in_params(&pkg, &params).unwrap();
    assert!(rel.is_witness(&wit));

    // Construct pure h2-cofactor point [r] * cof_b and 10069-torsion point
    let cof_b = find_g2_cofactor_point();
    let r_bits_be: Vec<bool> = <Fr as PrimeField>::MODULUS
        .to_bytes_le()
        .iter()
        .rev()
        .flat_map(|&byte| (0..8).rev().map(move |b| ((byte >> b) & 1) == 1))
        .collect();
    let pure_h2_b = test_g2_scalar_mul_be_bits(cof_b, &r_bits_be).into_affine();
    assert!(!pure_h2_b.is_zero());
    assert!(pure_h2_b.is_on_curve());
    assert!(!pure_h2_b.is_in_correct_subgroup_assuming_on_curve());

    // Package-level rejection of pure h2 cofactor
    let mut bad_pkg_h2 = pkg.clone();
    bad_pkg_h2.proof.b = pure_h2_b;
    assert!(compile_fused_groth16_pairing_verifier(&bad_pkg_h2).is_err());

    // 1. Direct in-witness overwrites of A = (0,0), B = (0,0), C = (0,0)
    let mut bad_a0 = wit.clone();
    bad_a0[1..1 + 2 * 254].fill(Fr::zero());
    assert!(!rel.is_witness(&bad_a0), "A=(0,0) in-witness must reject");

    let b_off = find_unique_fq_offset(&wit, pkg.proof.b.x.c0);
    let mut bad_b0 = wit.clone();
    bad_b0[b_off..b_off + 4 * 254].fill(Fr::zero());
    assert!(!rel.is_witness(&bad_b0), "B=(0,0) in-witness must reject");

    let c_off = find_unique_fq_offset(&wit, pkg.proof.c.x);
    let mut bad_c0 = wit.clone();
    bad_c0[c_off..c_off + 2 * 254].fill(Fr::zero());
    assert!(!rel.is_witness(&bad_c0), "C=(0,0) in-witness must reject");

    // 2. Direct in-witness overwrites of B with pure h2 cofactor and (B.x, 0)
    let mut bad_b_h2 = wit.clone();
    overwrite_fq_254_bits(&mut bad_b_h2, b_off, pure_h2_b.x.c0);
    overwrite_fq_254_bits(&mut bad_b_h2, b_off + 254, pure_h2_b.x.c1);
    overwrite_fq_254_bits(&mut bad_b_h2, b_off + 2 * 254, pure_h2_b.y.c0);
    overwrite_fq_254_bits(&mut bad_b_h2, b_off + 3 * 254, pure_h2_b.y.c1);
    assert!(
        !rel.is_witness(&bad_b_h2),
        "pure h2 B in-witness must reject"
    );

    let mut bad_b_y0 = wit.clone();
    bad_b_y0[b_off + 2 * 254..b_off + 4 * 254].fill(Fr::zero());
    assert!(
        !rel.is_witness(&bad_b_y0),
        "B=(x, 0) 2-torsion spoof must reject"
    );

    // 3. Direct witness overwrites of Frobenius points q1 = pi_p(B), q2 = -pi_{p^2}(B), neg_q3 = -pi_{p^3}(B)
    let q1 = g2_frobenius_p(pkg.proof.b);
    let q2 = g2_neg_frobenius_p2(pkg.proof.b);
    let neg_q3 = -g2_frobenius_p(g2_frobenius_p(g2_frobenius_p(pkg.proof.b)));

    let q1_off = find_unique_fq_offset(&wit, q1.x.c0);
    let q2_off = find_unique_fq_offset(&wit, q2.x.c0);
    let nq3_off = find_unique_fq_offset(&wit, neg_q3.x.c0);

    // Spoof trace-1 q1 := B
    let mut bad_q1_trace1 = wit.clone();
    overwrite_fq_254_bits(&mut bad_q1_trace1, q1_off, pkg.proof.b.x.c0);
    overwrite_fq_254_bits(&mut bad_q1_trace1, q1_off + 254, pkg.proof.b.x.c1);
    assert!(
        !rel.is_witness(&bad_q1_trace1),
        "trace-1 spoof q1=B must reject"
    );

    for (name, off, pt) in [
        ("q1", q1_off, cof_b),
        ("q2", q2_off, cof_b),
        ("neg_q3", nq3_off, cof_b),
    ] {
        let mut bad_q = wit.clone();
        overwrite_fq_254_bits(&mut bad_q, off, pt.x.c0);
        overwrite_fq_254_bits(&mut bad_q, off + 254, pt.x.c1);
        assert!(
            !rel.is_witness(&bad_q),
            "{name} overwrite with cofactor must reject"
        );
    }
}

#[test]
fn m2_negative_crt_kb_carry_noncanonical_and_miller_intermediates() {
    let params = Params::for_bn254_in_bn254();
    let mut rng = StdRng::seed_from_u64(0x2026_0303);
    let iw = FullIronwoodActionWitness::sample(3003, 150_000_000, 60_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();

    // Find a proof where A.x + p < 2^254 so non-canonical A.x + p fits in 254 bits
    let mut chosen_pkg = None;
    let p_bytes = <Fq as PrimeField>::MODULUS.0;
    let limit_top = (1u64 << 62) - p_bytes[3] - 1;
    for _ in 0..32 {
        let (_pk, cand) = prove_ironwood_action_groth16(
            action_pub.clone(),
            150_000_000,
            &iw.nk,
            &iw.rho_old,
            &iw.psi_old,
            &mut rng,
        )
        .unwrap();
        if cand.proof.a.x.into_bigint().0[3] < limit_top {
            chosen_pkg = Some(cand);
            break;
        }
    }
    let pkg = chosen_pkg.expect("expected A.x < 2^254 - p within 32 samples");
    let (rel, wit, _) = compile_fused_groth16_pairing_verifier_in_params(&pkg, &params).unwrap();
    assert!(rel.is_witness(&wit));

    // 1. Non-canonical A.x + p overwrite
    let ax_limbs = pkg.proof.a.x.into_bigint().0;
    let mut sum_limbs = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let s = (ax_limbs[i] as u128) + (p_bytes[i] as u128) + carry;
        sum_limbs[i] = s as u64;
        carry = s >> 64;
    }
    assert_eq!(carry, 0);
    assert!(sum_limbs[3] < (1u64 << 62));
    let mut bad_noncanon = wit.clone();
    for i in 0..254 {
        let bit = (sum_limbs[i / 64] >> (i % 64)) & 1;
        bad_noncanon[1 + i] = if bit == 1 { Fr::one() } else { Fr::zero() };
    }
    assert!(
        !rel.is_witness(&bad_noncanon),
        "non-canonical A.x + p must be rejected"
    );

    // 2. CRT kb_bits and carry_bits flips in A.x^2 gate block (gates 0..4, aux wires >= 763)
    let mut tested_aux = 0usize;
    let mut seen = std::collections::BTreeSet::new();
    for g in &rel.gates[0..4] {
        for &(w, _) in &g.linear {
            if w >= 763 && seen.insert(w) {
                let mut bad = wit.clone();
                bad[w] = Fr::one() - bad[w];
                assert!(
                    !rel.is_witness(&bad),
                    "bilinear CRT aux wire {w} flip must reject"
                );
                tested_aux += 1;
                if tested_aux >= 16 {
                    break;
                }
            }
        }
    }
    assert!(tested_aux >= 8);

    // 3. CRT kb_bits / carry_bits flips in a 2-gate const_lin_bits block (0 products)
    let const_lin_gate = rel
        .gates
        .iter()
        .find(|g| g.products() == 0 && g.linear.len() > 260)
        .expect("const_lin gate must exist");
    let max_wire = const_lin_gate.linear.iter().map(|&(w, _)| w).max().unwrap();
    let mut bad_cl = wit.clone();
    bad_cl[max_wire] = Fr::one() - bad_cl[max_wire];
    assert!(
        !rel.is_witness(&bad_cl),
        "const_lin aux wire {max_wire} flip must reject"
    );

    // 4. Intermediate w=4 (3B, 5B, 7B) and Miller-loop (lam, x2, l_b, l_d, l_pair) wire flips
    let (b2, lam_bb, mu_bb) = test_affine_double_g2(pkg.proof.b);
    let (b3, _, _) = test_affine_add_g2(b2, pkg.proof.b);
    let (b5, _, _) = test_affine_add_g2(b3, b2);
    let (b7, _, _) = test_affine_add_g2(b5, b2);
    let lb_bb = eval_sparse_034_fq12(pkg.proof.a.y, lam_bb, mu_bb, pkg.proof.a.x);

    // Step 1 of Miller loop (iter_idx = 0, digit4 = 0): T starts at B -> 2B
    // Note b2 == T after iter 0, lam_bb == lam of step 0; let's also compute step 1 (2B -> 4B)!
    let (b4, lam_2b, mu_2b) = test_affine_double_g2(b2);
    let lb_4b = eval_sparse_034_fq12(pkg.proof.a.y, lam_2b, mu_2b, pkg.proof.a.x);

    for (label, target_fq, unique) in [
        ("2B.x.c0", b2.x.c0, false),
        ("3B.x.c0", b3.x.c0, true),
        ("5B.x.c0", b5.x.c0, true),
        ("7B.x.c0", b7.x.c0, true),
        ("4B.x.c0", b4.x.c0, true),
        ("4B.y.c0", b4.y.c0, true),
        ("lam_2b.c0", lam_2b.c0, true),
        ("l_b_bb.d0.c0", lb_bb.c1.c0.c0, false),
        ("l_b_4b.d0.c0", lb_4b.c1.c0.c0, true),
    ] {
        let off = if unique {
            find_unique_fq_offset(&wit, target_fq)
        } else {
            find_first_fq_offset(&wit, target_fq)
        };
        let mut bad_mid = wit.clone();
        bad_mid[off] = Fr::one() - bad_mid[off];
        assert!(
            !rel.is_witness(&bad_mid),
            "intermediate {label} wire flip must reject"
        );
    }
}
