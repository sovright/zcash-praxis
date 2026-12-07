//! Zcash Ironwood (NU6.3) witness encryption integration for `praxis-core`.
//!
//! Bridges Ironwood's Pasta/Pallas shielded pool types (aligned with `zcash/ironwood`)
//! with Praxis witness encryption over BN254 (aligned with `psivesely/praxis-lean`).

pub mod alpenglow_snark;
pub mod arch_a_we;
pub mod bls12_381;
pub mod bn254_verifier;
pub mod compiler;
pub mod eagen_groth16;
pub mod envelope;
pub mod groth16_2chain;
pub mod groth16_bls12_377;
pub mod groth16_bridge;
pub mod groth16_fused;
pub mod groth16_pairing;
pub mod ironwood_crypto;
pub mod ironwood_in_groth16;
pub mod k6_curve;
pub mod kat;
pub mod merkle_folding;
pub mod mq_commit;
pub mod pallas_in_groth16;
pub mod poseidon_constants;
pub mod rpc;
pub mod secure_apps;
pub mod sinsemilla;
pub mod sinsemilla_generators;
pub mod solana_alpenglow;
pub mod solana_rpc;
pub mod trustless_circuit;
pub mod types;
pub mod usecases;
pub mod vwe_swap;
pub mod zk_poce;

pub use alpenglow_snark::{
    ALPENGLOW_SHA256_MERKLE_DEPTH, ALPENGLOW_SNARK_COMMITTEE, AlpenglowBlsSha256Circuit,
    AlpenglowBlsSha256Witness, AlpenglowZkVmGroth16Bridge, BlsFq2Var, BlsFq6Var, BlsFq12Var,
    BlsFqVar, BlsG1EmulatedVar, compute_bls12_381_final_exp_witness,
    enforce_bls12_381_final_exp_witness_var, sha256_compress_native, sha256_compress_var,
    sha256_hash_64_native, sha256_hash_64_var, sha256_merkle_root_native, sha256_native,
    sha256_solana_transfer_leaf_native, sha256_var,
};
pub use arch_a_we::{
    ArchAPairingManifest, ArchAPairingWitness, arch_a_pairing_we_params,
    build_arch_a_pairing_relation, decrypt_arch_a_pairing_we, encrypt_arch_a_pairing_we,
    sample_arch_a_pairing_statement,
};
pub use bls12_381::{
    Bls12_381, Bls12_381Config, Bls12_381Fq, Bls12_381Fq2, Bls12_381Fq12, Bls12_381Fr,
    Bls12_381G1Affine, Bls12_381G1Projective, Bls12_381G2Affine, Bls12_381G2Projective,
    bls12_381_aggregate_pks, bls12_381_aggregate_sigs, bls12_381_hash_to_g2,
    bls12_381_keygen_from_seed, bls12_381_sign, bls12_381_verify_aggregate,
};
pub use bn254_verifier::{
    Bn254G1Var, Bn254G2Var, Groth16RelationSummary, NonNativeFq2Var, NonNativeFqVar,
    compile_groth16_proof_curve_checks,
};
pub use compiler::{BitVar, BooleanRelationBuilder, MillerLoopLayout};
pub use eagen_groth16::{
    CurvePolyFq2, EAGEN_MACRO_STEPS, EagenDivisorWitness, EagenGroth16Metrics,
    EagenMacroStepWitness, compile_eagen_groth16_verifier_in_params, derive_eagen_challenge_point,
    expected_lines_log_deriv,
};
pub use envelope::{
    EnvelopePrefix, aead_decrypt, aead_encrypt, open_envelope_payload, read_envelope_prefix,
    write_envelope_prefix,
};
pub use groth16_2chain::{
    Cp6Groth16PairingWitness, FpCpVar, Fr2, Fr6, SymFpCp, TwoChainGroth16Metrics,
    compile_cp6_2chain_groth16_verifier, compile_native_2chain_groth16_in_params_main,
    cp6_2chain_params,
};
pub use groth16_bls12_377::{
    BLS12_377_ATE_X, BLS12_377_MILLER_STEPS, Bls12_377Groth16Metrics, Bw6Fr, FQ_BITS,
    PUBLIC_INPUT_BITS, PUBLIC_INPUT_STRIDE, PublicInputMode,
    assign_bls12_377_groth16_witness_for_vk, assign_bls12_377_groth16_witness_for_vk_unchecked,
    bls12_377_groth16_params, bls12_377_groth16_params_compact_for_we_test,
    compile_bls12_377_groth16_verifier, compile_bls12_377_groth16_verifier_in_params,
    compile_bls12_377_groth16_verifier_with_mode, decrypt_bls12_377_groth16_we,
    encrypt_bls12_377_groth16_we, overwrite_public_input_bits_in_witness,
};
pub use groth16_bridge::{
    IronwoodActionBindingCircuit, IronwoodActionStatementCircuit, IronwoodGroth16Package,
    prove_full_ironwood_action_groth16, prove_ironwood_action_groth16,
};
pub use groth16_fused::{
    SymFq, compile_fused_groth16_pairing_verifier,
    compile_fused_groth16_pairing_verifier_in_params, compile_fused_groth16_relation_from_vk,
};
pub use groth16_pairing::{
    FullGroth16VerifierMetrics, Groth16PairingWitness, NonNativeFq12Var, affine_miller_loop,
    bn254_groth16_vk_constants, compile_full_groth16_pairing_verifier,
};
pub use ironwood_crypto::{
    FullIronwoodActionWitness, IronwoodActionCoreWitness, commit_ivk_r, derive_nullifier,
    extract_p, ivk_q, merkle_q, note_commit_r, note_q, nullifier_k, poseidon_hash_2,
    poseidon_permute, spend_auth_g, spend_auth_rk, value_commit, value_commit_r, value_commit_v,
};
pub use ironwood_in_groth16::{
    FOLDED_ACTION_NUM_CLEAR_PUBLIC_INPUTS, FoldedDepth32ActionGroth16Circuit,
    FoldedDepth32ActionMetrics, FoldedDepth32ActionProof, FoldedDepth32VerifyingKey,
    FullActionPublicPallas, FullIronwoodPallasActionMetrics, IronwoodFullActionGroth16Circuit,
    alloc_pallas_scalar_bits, alloc_u64_bits_le, compute_ironwood_merkle_root_prefix,
    folded_depth32_verifying_key, ironwood_commit_ivk_var, ironwood_derive_nullifier_fast_var,
    ironwood_merkle_crh_var, ironwood_merkle_crh_var_with_level_bits, ironwood_merkle_root_var,
    ironwood_note_commit_var, one_hot_bits_var, pallas_fixed_base_mul_add_4bit,
    pallas_incomplete_add_fast, pallas_scalar_to_bits_le, prove_folded_depth32_action_groth16,
    prove_folded_depth32_raw_circuit_for_test, prove_full_ironwood_pallas_action_groth16,
    sinsemilla_double_and_add_var, sinsemilla_hash_to_point_var, sinsemilla_lookup_var,
    verify_folded_depth32_action_groth16, verify_folded_depth32_action_groth16_timed,
};
pub use k6_curve::{CP6_ATE_C0, CP6_ATE_C1, Cp6};
pub use kat::{
    CiphertextExpKat, CoinsKat, CommitIvkKat, DecTraceKat, DeriveNullifierKat, EncDecKat,
    FixedBasesKat, FormMatrixKat, GateKat, HonestQuotientKat, IRONWOOD_COMMIT, IRONWOOD_REPO,
    IRONWOOD_TOOLCHAIN, IncompleteAddKat, IronwoodLeanKatBundle, KAT_VERSION, KatError,
    KatFormOracle, KummerKat, MerkleCrhKat, MerkleRootKat, NoteCommitKat, PRAXIS_LEAN_COMMIT,
    PRAXIS_LEAN_REPO, PRAXIS_LEAN_TOOLCHAIN, PallasPointKat, ParamsKat, PoseidonHash2Kat,
    PoseidonPermuteKat, PraxisLeanKatBundle, QapKat, RelationKat, RowPointsKat, SectorG2ExpKat,
    SinsemillaGeneratorSampleKat, SinsemillaHashKat, SinsemillaStepKat, SparseTermKat, ZeroKdf,
    bytes32_to_hex, fp_from_le_hex, fp_to_le_hex, fq_from_le_hex, fq_to_le_hex, fr_from_le_hex,
    fr_to_le_hex, generate_ironwood_lean_kat_bundle, generate_praxis_lean_kat_bundle,
    hex_to_bytes32, point_from_kat, point_opt_from_kat, point_opt_to_kat, point_to_kat,
    verify_ironwood_lean_kat_bundle, verify_praxis_lean_kat_bundle,
};
pub use merkle_folding::{
    FoldedMerkleAccumulator, FoldedMerkleDeciderWitness, MerkleFoldedOutput, MerkleFoldingBases,
    MerkleFoldingSrs, MerkleStepCircuit, MerkleStepFoldRecord, MerkleStepPublicInputs,
    MerkleStepShape, VerifiedMerkleFolding, commit_pallas_node_bn254, commit_pedersen_slot,
    merkle_step_matrices, pallas_var_to_bn254_halves, poseidon_bn254_hash_4_var,
    prove_depth32_merkle_folding, prove_depth32_merkle_folding_with_bases,
    validate_levels_per_step, verify_depth32_merkle_folding,
};
pub use mq_commit::{
    MQ_NUM_EQUATIONS, MQ_PRODUCTS_PER_GATE, bytes16_to_bits, fr_from_hex, fr_to_hex,
    mq_commit_enforce, mq_commit_eval, mq_digest_from_hex, mq_digest_to_hex,
};
pub use pallas_in_groth16::{
    IronwoodPallasInGroth16Circuit, PallasFpArk, PallasFpVar, PallasInGroth16Metrics,
    PallasPointVar, ironwood_derive_nullifier_var, ironwood_poseidon_hash_2_var,
    pallas_ark_from_raw, pallas_ark_to_bn254_halves, pallas_ark_to_pasta, pasta_to_pallas_ark,
    prove_ironwood_pallas_in_groth16,
};
pub use rpc::{
    FatPointerSignature, FatPointerToBftBlock, FinalityMode, GetBlockResponse,
    GetBlockchainInfoResponse, GetRawTransactionResponse, MAX_RPC_RESPONSE_BYTES, MockRpcState,
    MockSampleFixture, MockZcashRpcServer, RpcError, RpcFinalizedBlockResult, RpcFinalizedTxResult,
    RpcOrchardBundle, TflBlockFinality, TflBlockHeightAndHash, TflProbe, ZcashRpcClient,
    ZcashRpcConfig, canonical_le_hex_to_bytes, canonical_network_name,
    display_hash_hex_to_internal_bytes, extract_validated_bundle,
    internal_bytes_to_display_hash_hex, networks_compatible, rpc_block_hash_to_fr,
    verify_finalized_snapshot_header_digest,
};
pub use secure_apps::{
    BuyerPaymentProof, FinalizedBlockSnapshot, MerchantListingSecret, SecureMarketplaceManifest,
    SecureSwapClaimResult, SecureSwapManifest, SecureSwapOffer, SecurityProfile,
    SerializedGroth16Proof, UnlockAuthorization, claim_secure_swap, create_buyer_payment_proof,
    create_marketplace_listing, create_secure_swap_offer, decrypt_marketplace_listing,
    derive_secure_swap_secret, encrypt_secure_swap, inspect_marketplace_listing,
    secure_listing_context, secure_swap_context, verify_payment_and_issue_unlock,
};
pub use sinsemilla::{
    SINSEMILLA_K, commit_ivk, commit_ivk_chunks, compute_merkle_root, incomplete_add,
    merkle_chunks, merkle_crh, note_commit, note_commit_chunks, sinsemilla_hash,
    sinsemilla_hash_to_point, sinsemilla_s, sinsemilla_step,
};
pub use solana_alpenglow::{
    ALPENGLOW_COMMITTEE_SIZE, ALPENGLOW_MERKLE_DEPTH, AlpenglowEpochValset,
    AlpenglowFinalityCircuit, AlpenglowFinalityStatement, AlpenglowFinalityWitness,
    AlpenglowGroth16Proof, AlpenglowQuorumMode, AlpenglowValidator, Frost2of2KeyPackage,
    RedPallasAdaptorPreSig, RedPallasSignature, SolanaAlpenglowDemoReport, SolanaEscrowClaimSig,
    SolanaEscrowPda, SolanaEscrowState, SolanaFlowALock, SolanaFlowBLock, ZcashRefundTxPlan,
    alpenglow_cert_digests, alpenglow_proof_to_groth16_package, build_alpenglow_arch_a_statement,
    compile_alpenglow_fused_groth16_verifier, complete_redpallas_adaptor_sig,
    create_redpallas_adaptor_presig, frost_2of2_adaptor_presign, frost_2of2_keygen,
    frost_2of2_sign_refund_tx, initialize_solana_escrow, prove_alpenglow_finality_groth16,
    refund_solana_escrow, run_solana_alpenglow_demo, sign_solana_escrow_claim, solana_flow_a_claim,
    solana_flow_a_lock, solana_flow_a_verify_before_paying, solana_flow_b_claim,
    solana_flow_b_lock, solana_flow_b_verify_before_paying, solana_merkle_root,
    solana_transfer_leaf, verify_alpenglow_finality_groth16, verify_and_claim_solana_escrow,
    verify_redpallas_adaptor_presig, verify_redpallas_sig,
};
#[cfg(feature = "solana-rpc")]
pub use solana_rpc::live_client::{
    SolanaLiveClient, build_claim_escrow_ix, build_initialize_escrow_ix, build_refund_escrow_ix,
    derive_escrow_pda,
};
pub use solana_rpc::{
    ALPENGLOW_VOTOR_DOMAIN, AlpenglowRpcCertificateBundle, MockSolanaAlpenglowRpcServer,
    SolanaAlpenglowRpcClient, bls_g1_from_hex, bls_g1_to_hex, bls_g2_from_hex, bls_g2_to_hex,
    votor_vote_message,
};
pub use trustless_circuit::{
    TrustlessIronwoodPayCircuit, TrustlessIronwoodSwapCircuit, finalized_block_header_digest,
    merchant_pallas_addr_digest, poseidon_bn254_hash_2, poseidon_bn254_hash_4,
    poseidon_bn254_merkle_root_32, poseidon_bn254_permute, prove_trustless_ironwood_pay,
    prove_trustless_ironwood_swap, trustless_note_leaf, trustless_pay_verifying_key,
};
pub use types::{
    IronwoodActionPublic, IronwoodMerklePath, IronwoodNote, MERKLE_DEPTH, ZcashRpcOrchardAction,
    ZcashRpcOrchardBundle, ZcashRpcOrchardFlags, pallas_base_to_bn254_digest,
};
pub use usecases::{
    AtomicSwapManifest, FullIronwoodActionWitnessJson, IronwoodActionPublicJson,
    PayToDecryptManifest, PayToDecryptReceipt, PayToDecryptReceiptJson, PayToDecryptResult,
    atomic_swap_praxis_params, build_atomic_swap_relation, build_pay_to_decrypt_relation,
    claim_atomic_swap, compute_pay_auth_digest, compute_swap_lock_digest, decrypt_pay_to_decrypt,
    derive_swap_secret, encrypt_atomic_swap, encrypt_pay_to_decrypt, pallas_base_from_hex,
    pallas_base_to_hex, pallas_point_from_hex, pallas_point_to_hex, pay_listing_context,
    pay_to_decrypt_praxis_params, sample_merchant_payment,
};
pub use vwe_swap::{
    VweAdaptorBundle, VweBundleHeader, VweClosedRoundMeta, VweOpenedRound, VweRoundCommitment,
    VweVerificationReport, ZVWE_MAGIC, ZVWE_VERSION, binomial_f64, create_vwe_adaptor_bundle,
    decrypt_vwe_adaptor_secret, derive_fiat_shamir_open_set, read_vwe_bundle,
    sample_vwe_arch_a_statement, verify_vwe_bundle_before_paying, vwe_arch_a_praxis_params,
    write_vwe_bundle,
};
pub use zk_poce::{
    AdaptorCurve, AdaptorCurveId, Ed25519Affine, Ed25519Curve, Ed25519Fq, Ed25519Fr,
    Ed25519Projective, FactoredExponents, MAX_ZKPOCE_BENCHMARK_ROUNDS, MAX_ZVP2_CT_BYTES,
    MAX_ZVP2_HEADER_BYTES, MAX_ZVP2_PROOF_BYTES, PallasSpendAuthCurve, PoseidonKdf,
    Secp256k1Affine, Secp256k1Curve, Secp256k1Fq, Secp256k1Fr, Secp256k1Projective,
    ZK_POCE_BUNDLE_KIND, ZVP2_MAGIC, ZVP2_VERSION, ZkPoceBenchmarkReport, ZkPoceBundle,
    ZkPoceBundleHeader, ZkPoceCrsSummary, ZkPoceKdfMode, ZkPoceProof, ZkPoceSigmaProof,
    ZkPoceVerificationReport, claim_zkpoce_adaptor_secret, claim_zkpoce_adaptor_secret_with_curve,
    claim_zkpoce_stream_with_curve, compute_factored_exponents_native, create_zkpoce_bundle,
    create_zkpoce_bundle_with_curve, create_zkpoce_bundle_with_curve_and_kdf,
    create_zkpoce_stream_with_curve_and_kdf, ed25519_from_rfc8032_compressed,
    ed25519_to_rfc8032_compressed, read_zkpoce_bundle, secp256k1_from_evm_uncompressed,
    secp256k1_from_sec1_compressed, secp256k1_to_evm_uncompressed, secp256k1_to_sec1_compressed,
    setup_zkpoce_params, setup_zkpoce_params_with_kdf, verify_zkpoce_bundle,
    verify_zkpoce_bundle_with_curve, verify_zkpoce_stream_with_curve, write_zkpoce_bundle,
    zkpoce_benchmark_report, zkpoce_benchmark_report_with_kdf,
};

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Fr;
    use group::Group;
    use pasta_curves::pallas;
    use praxis_core::{
        Blake3FormOracle, Blake3Kdf, Bn254Groups, Msg, Params, PublicParams, QapData, Relation,
        RowPoints, decrypt, encrypt,
    };
    use rand::{SeedableRng, rngs::StdRng};

    fn sample_ironwood_action_public() -> IronwoodActionPublic {
        let g = pallas::Point::generator();
        IronwoodActionPublic {
            rt: pallas::Base::from(0x1111_2222_3333_4444u64),
            cv_net: g * pallas::Scalar::from(7u64),
            nf_old: pallas::Base::from(0xAAAA_BBBB_CCCC_DDDDu64),
            rk: g * pallas::Scalar::from(13u64),
            cm_x: pallas::Base::from(0x5555_6666_7777_8888u64),
            enable_spends: true,
            enable_outputs: true,
        }
    }

    #[test]
    fn groth16_wrapper_for_ironwood_action_verifies() {
        let mut rng = StdRng::seed_from_u64(0x1204_0001);
        let action_pub = sample_ironwood_action_public();
        let nk = pallas::Base::from(999u64);
        let rho = pallas::Base::from(12345u64);
        let rseed = pallas::Base::from(67890u64);

        let (_pk, pkg) =
            prove_ironwood_action_groth16(action_pub, 50_000_000, &nk, &rho, &rseed, &mut rng)
                .expect("Groth16 proof generation must succeed");
        assert!(pkg.verify().expect("Groth16 verification must run"));

        // Tampering with a public input invalidates the proof
        let mut bad_pkg = pkg;
        bad_pkg.public_inputs[0] += Fr::from(1u64);
        assert!(!bad_pkg.verify().unwrap());
    }

    #[test]
    fn end_to_end_praxis_we_for_ironwood_predicate_on_bn254() {
        // Compile a small Ironwood-bound predicate (checking an 8-bit secret opening whose
        // XOR with the low byte of the IronwoodActionPublic digest equals a target mask,
        // plus an AND-parity check) into a Praxis Relation, and run real BN254 pairing WE!
        let action_pub = sample_ironwood_action_public();
        let action_byte = action_pub.canonical_bytes()[0];
        let secret_opening: u8 = 0b1011_0101;
        let expected_xor: u8 = secret_opening ^ action_byte;

        // Allocate 8 bits for secret_opening and 4 bits for pairwise AND checks (N = 12).
        let mut builder = BooleanRelationBuilder::new();
        let secret_bits = builder.alloc_u64_bits(secret_opening as u64, 8);
        let action_bits = builder.alloc_u64_bits(action_byte as u64, 8);
        let xor_bits = builder.alloc_u64_bits(expected_xor as u64, 8);

        // Pin action_bits and xor_bits to the public Ironwood Action digest byte and target,
        // and enforce secret_bits[i] XOR action_bits[i] == xor_bits[i].
        // Using 24 vars, 24 gates, U = 4, n = 8, ring_d = 2, K1 = 2, K2 = 2, Mq = 4, Wr = 4, g = 5.
        for i in 0..8 {
            builder.enforce_const(action_bits[i], ((action_byte >> i) & 1) == 1);
            builder.enforce_const(xor_bits[i], ((expected_xor >> i) & 1) == 1);
            builder.enforce_xor(secret_bits[i], action_bits[i], xor_bits[i]);
        }

        let params = Params::for_bn254_circuit(24, 24, 4, 8, 2, 2, 2, 4, 4, 5)
            .expect("valid BN254 circuit params");
        let (rel, witness) = builder.build(&params).unwrap();
        assert!(rel.is_witness(&witness));

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = QapData::from_relation(&params, pts, &rel).unwrap();
        let pp = PublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x1204_BEEF);
        let payload: Msg = *b"ironwood-nu6.3-witness-encrypted";
        let ct =
            encrypt::<Bn254Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &payload, &mut rng)
                .unwrap();
        assert!(ct.check_counts(&params));

        // Decrypt with valid Ironwood witness on real BN254 pairings
        let decrypted =
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &witness)
                .unwrap()
                .expect("valid Ironwood witness must decrypt");
        assert_eq!(decrypted, payload);

        // Flip a bit in the secret witness -> rejected
        let mut wrong_bits = vec![false; 24];
        for i in 0..8 {
            wrong_bits[i] = (((secret_opening ^ 1) >> i) & 1) == 1;
            wrong_bits[8 + i] = ((action_byte >> i) & 1) == 1;
            wrong_bits[16 + i] = ((expected_xor >> i) & 1) == 1;
        }
        let wrong_witness = Relation::<Fr>::witness_from_bits(&wrong_bits);
        assert!(
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &wrong_witness)
                .is_err()
        );
    }

    #[test]
    fn full_ironwood_action_to_groth16_to_praxis_pairing_relation() {
        let mut rng = StdRng::seed_from_u64(0x1204_A001);
        let wit = FullIronwoodActionWitness::sample(1337, 250_000_000, 100_000_000, true);
        let action_pub = wit
            .derive_public(true, true)
            .expect("full Ironwood action public derivation");
        assert!(wit.satisfies_full_action_spec(&action_pub, true));

        let (_pk, pkg) = prove_full_ironwood_action_groth16(action_pub, &wit, true, &mut rng)
            .expect("full Ironwood Action Groth16 proving");
        assert!(pkg.verify().expect("Groth16 verify"));

        let (rel, praxis_wit, metrics) =
            compile_full_groth16_pairing_verifier(&pkg).expect("compile full Groth16 verifier");
        assert!(rel.is_witness(&praxis_wit));
        assert!(metrics.num_vars > 0 && metrics.num_gates > 0);
        assert!(metrics.max_products_per_gate <= 4);

        let mut bad_wit = praxis_wit;
        bad_wit[0] = Fr::from(1u64) - bad_wit[0];
        assert!(!rel.is_witness(&bad_wit));
    }
}
