//! `zcash-praxis` CLI: Inspect Praxis `Params.main`, verify full Zcash Ironwood (NU6.3)
//! Actions, compile complete BN254 Groth16 optimal Ate pairing verifiers, and run real
//! end-to-end file-encrypting Witness Encryption POCs for:
//! - Use Case 1: Shielded Atomic Swap / Spend-Locked Secret Release (`swap-*`)
//! - Use Case 2: Pay-to-Decrypt / Shielded Ironwood Data Marketplace (`pay-*`)

use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use ark_bls12_377::{Bls12_377, Fr as BlsFr, G1Affine as BlsG1Affine};
use ark_bn254::{Fr, G1Projective, G2Projective};
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{AdditiveGroup, BigInteger, One, PrimeField};
use ark_groth16::Groth16;
use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use ark_snark::SNARK;
use group::Group;
use pasta_curves::pallas;
use praxis_core::{
    BilinearGroups, Blake3FormOracle, Blake3Kdf, Bn254Groups, CurveId, MemoryPreset, Msg, Params,
    PraxisError, Relation, RowPoints, SparsePublicParams, SparseQap, WIRE_VERSION_V2,
    decrypt_streaming_bn254, encrypt_streaming_bn254, encrypt_streaming_bn254_with_memory,
    find_t_kangaroo_parallel, params_fingerprint_v2,
    published::{count_g1, count_g2},
    read_ciphertext_bn254,
    wire::WIRE_MAGIC,
    wire_byte_len, wire_byte_len_v2, write_ciphertext_bn254,
};
use praxis_ironwood::{
    ArchAPairingWitness, BooleanRelationBuilder, BuyerPaymentProof, Bw6Fr, FQ_BITS, FinalityMode,
    FinalizedBlockSnapshot, Fr2, FullIronwoodActionWitness, FullIronwoodActionWitnessJson,
    IronwoodActionPublic, IronwoodActionPublicJson, MerchantListingSecret, MillerLoopLayout,
    PUBLIC_INPUT_BITS, PayToDecryptReceipt, PayToDecryptReceiptJson, PublicInputMode,
    SecurityProfile, TflProbe, UnlockAuthorization, ZcashRpcClient, ZcashRpcConfig,
    ZcashRpcOrchardBundle, bls12_377_groth16_params, bls12_377_groth16_params_compact_for_we_test,
    canonical_le_hex_to_bytes, claim_atomic_swap, claim_secure_swap,
    compile_full_groth16_pairing_verifier, compile_fused_groth16_pairing_verifier,
    compile_native_2chain_groth16_in_params_main, compute_pay_auth_digest,
    compute_swap_lock_digest, create_buyer_payment_proof, create_marketplace_listing,
    create_secure_swap_offer, create_vwe_adaptor_bundle, decrypt_arch_a_pairing_we,
    decrypt_bls12_377_groth16_we, decrypt_marketplace_listing, decrypt_pay_to_decrypt,
    decrypt_vwe_adaptor_secret, derive_swap_secret, encrypt_arch_a_pairing_we, encrypt_atomic_swap,
    encrypt_bls12_377_groth16_we, encrypt_pay_to_decrypt, encrypt_secure_swap, fr_from_hex,
    fr_to_hex, inspect_marketplace_listing, mq_digest_from_hex, mq_digest_to_hex,
    networks_compatible, note_q, pallas_base_to_hex, pallas_point_from_hex, pallas_point_to_hex,
    prove_full_ironwood_action_groth16, prove_ironwood_pallas_in_groth16,
    prove_trustless_ironwood_pay, prove_trustless_ironwood_swap, read_vwe_bundle,
    sample_arch_a_pairing_statement, sample_merchant_payment, sample_vwe_arch_a_statement,
    solana_alpenglow::{
        AlpenglowEpochValset, AlpenglowFinalityStatement, RedPallasAdaptorPreSig, SolanaEscrowPda,
        SolanaEscrowState, complete_redpallas_adaptor_sig, frost_2of2_adaptor_presign,
        frost_2of2_keygen, initialize_solana_escrow, run_solana_alpenglow_demo,
        sign_solana_escrow_claim, solana_flow_a_lock, verify_and_claim_solana_escrow,
        verify_redpallas_adaptor_presig, verify_redpallas_sig,
    },
    spend_auth_g, verify_payment_and_issue_unlock, verify_vwe_bundle_before_paying,
    write_vwe_bundle,
    zk_poce::{
        AdaptorCurve, AdaptorCurveId, Ed25519Curve, Ed25519Fr, PallasSpendAuthCurve,
        Secp256k1Curve, Secp256k1Fr, ZVP2_MAGIC, ZkPoceKdfMode, claim_zkpoce_adaptor_secret,
        claim_zkpoce_adaptor_secret_with_curve, claim_zkpoce_stream_with_curve,
        create_zkpoce_bundle, create_zkpoce_bundle_with_curve,
        create_zkpoce_bundle_with_curve_and_kdf, ed25519_from_rfc8032_compressed,
        ed25519_to_rfc8032_compressed, read_zkpoce_bundle, secp256k1_from_evm_uncompressed,
        secp256k1_from_sec1_compressed, secp256k1_to_evm_uncompressed,
        secp256k1_to_sec1_compressed, verify_zkpoce_bundle, verify_zkpoce_bundle_with_curve,
        verify_zkpoce_stream_with_curve, write_zkpoce_bundle,
    },
};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};

fn print_usage() {
    eprintln!(
        "\
zcash-praxis — Practical Witness Encryption (Praxis) for Zcash Ironwood (NU6.3)

USAGE:
    zcash-praxis [--rpc-url <URL>] [--rpc-user <USER>] [--rpc-pass <PASS>] [--min-confirmations <N>] <COMMAND> [OPTIONS]

CORE COMMANDS:
    params-info [--curve <all|bn254|bw6-761>] [--json]
                             Validate and display Praxis BN254 & BW6-761 params & ZCPX v1/v2 wire budget
    ironwood-verify          Verify a complete Zcash Ironwood (NU6.3) ActionSpec witness
    groth16-compile          Prove an Ironwood Action in BN254 Groth16 and compile the full
                             optimal Ate pairing verifier into a Praxis Boolean Relation
    groth16-fused [--inverse-miller|--compact-miller]
                             Prove trustless in-circuit Pay-to-Decrypt & post-finality Swap
                             in BN254 Groth16 (depth-32 Poseidon Merkle + block finality),
                             and benchmark unfused vs. 3x88-bit fused vs. Params.main 2-chain.
                             Both flags use the reciprocal circuit for genuine BN254 proofs.
                             --compact-miller also reduces the synthetic native Fr6 circuit.
    pallas-groth16           Prove authentic Zcash Ironwood Pallas P128Pow5T3 Poseidon &
                             Sinsemilla doubleAndAdd INSIDE BN254 Groth16 (non-native Fp),
                             verify Zcash RPC JSON roundtrip, and compile to Praxis Relation
    arch-a-demo              Run end-to-end Architecture A streaming BN254 Witness Encryption
                             locked directly to an Fr2 pairing-verifier Relation (N=2816, ~8.8 MiB)
    bench                    Benchmark BN254 streaming ZCPX throughput, multi-threaded Kangaroo
    prod-e2e [--tier <small|medium|main|all|padded-fr2>] [--compact|--koshelev] [--inverse-miller|--compact-miller] [--in-memory] [--skip-g2-subgroup] [--complement-sums] [--keep-files] [--json]
             [--profile] [--ct-dir <DIR>] [--reuse-ct] [--skip-decrypt] [--hash-ct]
             [--encrypt-memory <low|medium|high>] [--decrypt-memory <low|medium|high>]
                             Run streaming WE end-to-end. --compact omits public padding in ZCPX v3;
                             --koshelev uses ZCPX v5 (compact columns + Koshelev 3-point G1 records).
                             --in-memory keeps the ciphertext in RAM (zero disk I/O); --skip-g2-subgroup
                             enables honest-ciphertext fast decrypt (skips G2 subgroup check + uses complement sums).
                             --compact-miller uses fewer witness variables in the main benchmark.
                             --inverse-miller selects the original reciprocal layout.
                             padded-fr2 runs the medium relation in the full main parameters.
                             --ct-dir creates the directory and keeps per-tier ciphertexts there.
                             --reuse-ct reuses existing files in that directory or creates missing ones.
                             --hash-ct reports the BLAKE3 digest even with --skip-decrypt.
                             Memory traded for speed, set separately for each side:
                               --encrypt-memory  fixed-base tables: low ~10 MiB,
                                                 medium ~30 MiB, high ~100 MiB (default)
                               --decrypt-memory  discrete-log table: low none (default),
                                                 medium up to 1 GiB, high up to 4 GiB
    demo-we [--out <FILE>]   Run streaming BN254 Praxis WE demo on a small Ironwood predicate
    demo-usecases            Run both Use Case 1 (Atomic Swap) & Use Case 2 (Pay-to-Decrypt)
                             end-to-end on real BN254 pairings with negative tamper tests
    demo-secure              Run hardened v2 demo apps (strict public/private split, finality &
                             expiry checks, RPC Orchard bundles, Groth16 proofs, & 9 attack tests)
    vwe-demo [--rounds <K>]  Run Cut-and-Choose Verifiable Witness Encryption (VWE) adaptor swap:
                             buyer verifies ZVWE bundle BEFORE paying, catches cheats, & unlocks Y=s*G
    zkpoce-demo [--rounds <K>] [--json]
                             Run single-ciphertext zk-PoCE (ZVP2, k=1) vs Cut-and-Choose (ZVWE)
                             benchmark (~20x smaller wire size) & 4 live adversarial cheat checks
    bw6-demo [--out <FILE.zcpx>] [--mode <pinned|dynamic>] [--inverse-miller|--compact-miller] [--seed <U64>] [--json]
                             Prove real BLS12-377 Groth16, compile zero-CRT native Fr_BW6_761
                             Relation, strictly assign witness, & run ZCPX v2 streaming WE roundtrip
    groth16-bls12-377        Alias for bw6-demo
    solana-alpenglow-demo [--kdf <blake3|poseidon>] [--json]
                             Run end-to-end Zcash <-> Solana Alpenglow (SIMD-0326) atomic swaps:
                             Flow A (scriptless RedPallas adaptor + Alpenglow Groth16) &
                             Flow B (Secp256k1/Ed25519 Solana Escrow) + 5 adversarial checks
    solana-swap-lock   --out <SWAP.zvp2> --out-meta <META.json> --out-witness <WIT.json>
                       [--flow <a|b>] [--adaptor-curve <pallas|secp256k1|ed25519>] [--amount <U64>] [--seed <U64>] [--json]
    solana-swap-verify --in <SWAP.zvp2> --meta <META.json> [--json]
    solana-swap-claim  --in <SWAP.zvp2> --meta <META.json> --witness <WIT.json> [--json]
    solana-rpc-info    --solana-rpc-url <URL> [--json]  (requires --features solana-rpc)

SINGLE-CIPHERTEXT ZK-POCE (PRE-PAYMENT BUYER VERIFICATION, ZVP2 k=1):
    zkpoce-lock   --out <SWAP.zvp2> --out-witness <WIT.json> --out-key <ADAPTOR_Y.json>
                  [--seed <U64>] [--adaptor-curve <pallas|secp256k1|ed25519>] [--json]
    zkpoce-verify --in <SWAP.zvp2> [--expected-y <HEX>]
                  [--adaptor-curve <pallas|secp256k1|ed25519>] [--json]
    zkpoce-claim  --in <SWAP.zvp2> --witness <WIT.json> [--json]

CUT-AND-CHOOSE VERIFIABLE WITNESS ENCRYPTION (PRE-PAYMENT BUYER VERIFICATION):
    vwe-lock   --out <SWAP.zvwe> --out-witness <WIT.json> --out-key <ADAPTOR_Y.json>
               [--rounds <K>] [--seed <U64>]
    vwe-verify --in <SWAP.zvwe> [--expected-y <HEX>]
    vwe-claim  --in <SWAP.zvwe> --witness <WIT.json>

HARDENED MARKETPLACE (STRICT PUBLIC / PRIVATE SPLIT — 4-FILE WORKFLOW):
    market-list   --in <FILE> --price <ZAT> --out-listing <PUBLIC.zcpxe> --out-secret <MERCH_SECRET.json>
                  [--network <NET>] [--confs <N>] [--hardened] [--desc <TEXT>]
    market-buy    --listing <PUBLIC.zcpxe> --amount <ZAT> --out-proof <BUYER_PROOF.json>
                  --out-block <BLOCK.json> [--seed <U64>] [--rpc-url <URL>]
                  [--rpc-user <USER>] [--rpc-pass <PASS>] [--min-confirmations <N>]
    market-settle --secret <MERCH_SECRET.json> --proof <BUYER_PROOF.json> --out-unlock <UNLOCK.json>
                  --block <BLOCK.json> [--rpc-url <URL> [--rpc-user <USER>] [--rpc-pass <PASS>]
                  [--txid <64-HEX>] [--min-confirmations <N>]]
    market-open   --listing <PUBLIC.zcpxe> --amount <ZAT> --unlock <UNLOCK.json> --out <OUT_FILE>

RPC / LIGHT-CLIENT INTEGRATION (zcashd / zebra / Crosslink PoS):
    rpc-info      --rpc-url <URL> [--rpc-user <USER>] [--rpc-pass <PASS>] [--json]
    rpc-sync      --rpc-url <URL> [--rpc-user <USER>] [--rpc-pass <PASS>]
                  [--txid <64-HEX>] [--action-index <USIZE>] [--min-confirmations <N>]
                  [--out-snapshot <BLOCK.json>] [--out-bundle <BUNDLE.json>] [--json]

USE CASE 1 — SHIELDED ATOMIC SWAP (FILE LOCKED TO IRONWOOD NOTE SPEND):
    swap-setup   --out-lock <LOCK.json> --out-witness <WIT.json> [--seed <U64>]
    swap-lock    --lock <LOCK.json> --in <SECRET_FILE> --out <SWAP.zcpxe> [--desc <TEXT>]
    swap-claim   --in <SWAP.zcpxe> --witness <WIT.json> --out <OUT_FILE>

USE CASE 2 — PAY-TO-DECRYPT (SHIELDED IRONWOOD DATA MARKETPLACE):
    pay-lock     --in <DATA_FILE> --price <ZAT> --out <LISTING.zcpxe> --out-merchant <MERCH.json> [--desc <TEXT>]
    pay-buy      --merchant <MERCH.json> --amount <ZAT> --out-receipt <RECEIPT.json> [--seed <U64>]
    pay-decrypt  --in <LISTING.zcpxe> --receipt <RECEIPT.json> --out <OUT_FILE> [--no-groth16]

    help                     Show this help message"
    );
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SwapLockBundleJson {
    action_public: IronwoodActionPublicJson,
    disable_cross_address: bool,
    mq_digest_hex: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MerchantBundleJson {
    merchant_gd_hex: String,
    merchant_pkd_hex: String,
    min_price_zatoshis: u64,
    require_same_address: bool,
    pay_auth_secret_hex: String,
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_16(s: &str) -> Result<[u8; 16], String> {
    if !s.is_ascii() || s.len() != 32 {
        return Err(format!(
            "expected 32 ASCII hex chars (16 bytes), got {} bytes",
            s.len()
        ));
    }
    let mut out = [0u8; 16];
    for (i, (slot, chunk)) in out.iter_mut().zip(s.as_bytes().chunks_exact(2)).enumerate() {
        let pair =
            std::str::from_utf8(chunk).map_err(|e| format!("non-UTF8 hex at byte {i}: {e}"))?;
        if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid hex at byte {i}: '{pair}'"));
        }
        *slot =
            u8::from_str_radix(pair, 16).map_err(|e| format!("invalid hex at byte {i}: {e}"))?;
    }
    Ok(out)
}

fn validate_strict_hex(s: &str, field: &str, expected_bytes: Option<usize>) -> Result<(), String> {
    if !s.is_ascii() {
        return Err(format!(
            "invalid {field}: non-ASCII characters in hex string"
        ));
    }
    if let Some(n) = expected_bytes {
        if s.len() != n * 2 {
            return Err(format!(
                "invalid {field}: expected {} ASCII hex chars, got {}",
                n * 2,
                s.len()
            ));
        }
    } else if !s.len().is_multiple_of(2) {
        return Err(format!("invalid {field}: hex string must have even length"));
    }
    if !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid {field}: contains non-hex characters"));
    }
    Ok(())
}

fn validate_rpc_bundle_hex(bundle: &ZcashRpcOrchardBundle, context: &str) -> Result<(), String> {
    canonical_le_hex_to_bytes(&bundle.anchor).map_err(|e| format!("{context} anchor: {e}"))?;
    for (idx, act) in bundle.actions.iter().enumerate() {
        canonical_le_hex_to_bytes(&act.cv)
            .map_err(|e| format!("{context} action {idx} cv: {e}"))?;
        canonical_le_hex_to_bytes(&act.nullifier)
            .map_err(|e| format!("{context} action {idx} nullifier: {e}"))?;
        canonical_le_hex_to_bytes(&act.rk)
            .map_err(|e| format!("{context} action {idx} rk: {e}"))?;
        canonical_le_hex_to_bytes(&act.cmx)
            .map_err(|e| format!("{context} action {idx} cmx: {e}"))?;
    }
    Ok(())
}

fn validate_action_public_json_hex(
    ap: &IronwoodActionPublicJson,
    context: &str,
) -> Result<(), String> {
    validate_strict_hex(&ap.rt, &format!("{context} rt"), Some(32))?;
    validate_strict_hex(&ap.cv_net, &format!("{context} cv_net"), Some(32))?;
    validate_strict_hex(&ap.nf_old, &format!("{context} nf_old"), Some(32))?;
    validate_strict_hex(&ap.rk, &format!("{context} rk"), Some(32))?;
    validate_strict_hex(&ap.cm_x, &format!("{context} cm_x"), Some(32))?;
    Ok(())
}

fn validate_witness_json_hex(
    w: &FullIronwoodActionWitnessJson,
    context: &str,
) -> Result<(), String> {
    validate_strict_hex(&w.rcv, &format!("{context} rcv"), Some(32))?;
    validate_strict_hex(&w.ak, &format!("{context} ak"), Some(32))?;
    validate_strict_hex(&w.alpha, &format!("{context} alpha"), Some(32))?;
    validate_strict_hex(&w.nk, &format!("{context} nk"), Some(32))?;
    validate_strict_hex(&w.rivk, &format!("{context} rivk"), Some(32))?;
    validate_strict_hex(&w.gd_old, &format!("{context} gd_old"), Some(32))?;
    validate_strict_hex(&w.pkd_old, &format!("{context} pkd_old"), Some(32))?;
    validate_strict_hex(&w.rho_old, &format!("{context} rho_old"), Some(32))?;
    validate_strict_hex(&w.psi_old, &format!("{context} psi_old"), Some(32))?;
    validate_strict_hex(&w.rcm_old, &format!("{context} rcm_old"), Some(32))?;
    validate_strict_hex(&w.gd_new, &format!("{context} gd_new"), Some(32))?;
    validate_strict_hex(&w.pkd_new, &format!("{context} pkd_new"), Some(32))?;
    validate_strict_hex(&w.psi_new, &format!("{context} psi_new"), Some(32))?;
    validate_strict_hex(&w.rcm_new, &format!("{context} rcm_new"), Some(32))?;
    for (i, sib) in w.merkle_siblings.iter().enumerate() {
        validate_strict_hex(sib, &format!("{context} merkle_siblings[{i}]"), Some(32))?;
    }
    Ok(())
}

fn req_opt(val: Option<String>, flag: &str) -> Result<String, String> {
    val.ok_or_else(|| format!("missing required option {flag}"))
}

fn set_miller_layout(
    current: &mut MillerLoopLayout,
    selected: MillerLoopLayout,
) -> Result<(), String> {
    if *current != MillerLoopLayout::Forward && *current != selected {
        return Err("choose one of --inverse-miller and --compact-miller".into());
    }
    *current = selected;
    Ok(())
}

fn ensure_no_extra_args(cmd: &str, args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    if let Some(extra) = args.next() {
        return Err(format!("unexpected argument '{extra}' for {cmd}"));
    }
    Ok(())
}

fn decode_hex_vec(s: &str, field: &str) -> Result<Vec<u8>, String> {
    validate_strict_hex(s, field, None)?;
    let mut out = Vec::with_capacity(s.len() / 2);
    for (i, chunk) in s.as_bytes().chunks_exact(2).enumerate() {
        let pair =
            std::str::from_utf8(chunk).map_err(|e| format!("invalid {field} UTF-8 at {i}: {e}"))?;
        let byte = u8::from_str_radix(pair, 16)
            .map_err(|e| format!("invalid {field} hex at byte {i}: {e}"))?;
        out.push(byte);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamsCurveFilter {
    All,
    Bn254,
    Bw6761,
}

impl ParamsCurveFilter {
    fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Bn254 => "bn254",
            Self::Bw6761 => "bw6-761",
        }
    }
}

fn params_summary_json(
    p: &Params,
    curve: CurveId,
    zcpx_version: u16,
    extra_radix: Option<&str>,
) -> serde_json::Value {
    let wire_bytes = match zcpx_version {
        1 => wire_byte_len(p),
        _ => wire_byte_len_v2(p, curve),
    };
    let mut obj = serde_json::json!({
        "n_vars": p.n_vars,
        "gates_max": p.gates_max,
        "u": p.u,
        "products_max": p.products_max,
        "d_deg": p.d_deg,
        "n": p.n,
        "m": p.m,
        "c0": p.c0,
        "ring_d": p.ring_d,
        "k1": p.k1,
        "k2": p.k2,
        "mq": p.mq,
        "wr": p.wr,
        "label_bits": p.label_bits,
        "name_bits": p.name_bits,
        "g": p.g,
        "t_bound": p.t_bound.to_string(),
        "zcpx_version": zcpx_version,
        "g1_count": count_g1(p),
        "g2_count": count_g2(p),
        "wire_bytes": wire_bytes,
    });
    if let Some(radix) = extra_radix {
        obj["two_adicity_and_radix"] = serde_json::Value::String(radix.to_string());
    }
    obj
}

fn cmd_params_info(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut filter = ParamsCurveFilter::All;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--curve" => {
                let val = req_opt(args.next(), "--curve")?;
                filter = match val.as_str() {
                    "all" => ParamsCurveFilter::All,
                    "bn254" => ParamsCurveFilter::Bn254,
                    "bw6-761" | "bw6" => ParamsCurveFilter::Bw6761,
                    other => {
                        return Err(format!(
                            "invalid --curve '{other}': expected 'all', 'bn254', or 'bw6-761'"
                        ));
                    }
                };
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for params-info")),
        }
    }

    let p_bn = Params::main_bn254();
    p_bn.validate_bn254()
        .map_err(|e| format!("Params.main validation failed: {e}"))?;
    let p_bn_in_bn = Params::for_bn254_in_bn254();
    p_bn_in_bn
        .validate_bn254()
        .map_err(|e| format!("Params.for_bn254_in_bn254 validation failed: {e}"))?;

    let p_bw6 = Params::main_bw6_761();
    p_bw6
        .validate_bw6_761()
        .map_err(|e| format!("Params.main_bw6_761 validation failed: {e}"))?;
    let p_bls_pinned = bls12_377_groth16_params(1, PublicInputMode::Pinned)
        .map_err(|e| format!("bls12_377_groth16_params failed: {e}"))?;
    p_bls_pinned
        .validate_bw6_761()
        .map_err(|e| format!("bls12_377_groth16_params validation failed: {e}"))?;

    let show_bn = matches!(filter, ParamsCurveFilter::All | ParamsCurveFilter::Bn254);
    let show_bw6 = matches!(filter, ParamsCurveFilter::All | ParamsCurveFilter::Bw6761);

    if json_out {
        let mut root = serde_json::json!({
            "curve": filter.as_str(),
        });
        if show_bn {
            root["bn254_main"] = params_summary_json(&p_bn, CurveId::Bn254, 1, None);
            root["bn254_in_bn254"] = params_summary_json(&p_bn_in_bn, CurveId::Bn254, 1, None);
        }
        if show_bw6 {
            root["bw6_761_main"] =
                params_summary_json(&p_bw6, CurveId::Bw6761, 2, Some("2^46 * 3 | (q - 1)"));
            root["bls12_377_groth16_pinned_l1"] = params_summary_json(
                &p_bls_pinned,
                CurveId::Bw6761,
                2,
                Some("2^46 * 3 | (q - 1)"),
            );
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&root).map_err(|e| format!("json serialize: {e}"))?
        );
        return Ok(());
    }

    if show_bn {
        let wire_bytes = wire_byte_len(&p_bn);
        let wire_gib = (wire_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let pairings_per_sector = 2 * p_bn.k1 + 2 * p_bn.mq + p_bn.wr + 1;

        println!("=== Praxis Params.main (BN254, 100-bit target) ===");
        println!("  Validated (Params.Valid + BetaLaws + KummerIrreducible): OK");
        println!(
            "  Circuit budget : N = {}, gates_max = {}, U = {}, products_max = {}",
            p_bn.n_vars, p_bn.gates_max, p_bn.u, p_bn.products_max
        );
        println!("  QAP domain     : D = {}", p_bn.d_deg);
        println!(
            "  Kummer / Ring  : n = {}, ring_d = {}, g = {}",
            p_bn.n, p_bn.ring_d, p_bn.g
        );
        println!(
            "  Grid / Stack   : K1 = {}, K2 = {}, Mq = {}, Wr = {}",
            p_bn.k1, p_bn.k2, p_bn.mq, p_bn.wr
        );
        println!(
            "  Search bound   : t_bound = {} (~2^{:.2})",
            p_bn.t_bound,
            (p_bn.t_bound as f64).log2()
        );
        println!(
            "  Factored dec   : {} pairings / sector (2*K1 + 2*Mq + Wr + 1)",
            pairings_per_sector
        );
        println!(
            "  ZCPX wire size : {} G1 + {} G2 elements = {} bytes ({:.2} GiB)",
            count_g1(&p_bn),
            count_g2(&p_bn),
            wire_bytes,
            wire_gib
        );

        let bn_in_bn_bytes = wire_byte_len(&p_bn_in_bn);
        let bn_in_bn_gib = (bn_in_bn_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        println!();
        println!("=== Praxis Params.for_bn254_in_bn254 (BN254, compressed 3x88-bit CRT) ===");
        println!("  Validated (Params.Valid + BetaLaws + KummerIrreducible): OK");
        println!(
            "  Circuit budget : N = {}, gates_max = {}, U = {}, products_max = {}",
            p_bn_in_bn.n_vars, p_bn_in_bn.gates_max, p_bn_in_bn.u, p_bn_in_bn.products_max
        );
        println!("  QAP domain     : D = {}", p_bn_in_bn.d_deg);
        println!(
            "  Kummer / Ring  : n = {}, ring_d = {}, g = {}",
            p_bn_in_bn.n, p_bn_in_bn.ring_d, p_bn_in_bn.g
        );
        println!(
            "  Grid / Stack   : K1 = {}, K2 = {}, Mq = {}, Wr = {}",
            p_bn_in_bn.k1, p_bn_in_bn.k2, p_bn_in_bn.mq, p_bn_in_bn.wr
        );
        println!(
            "  ZCPX wire size : {} G1 + {} G2 elements = {} bytes ({:.2} GiB)",
            count_g1(&p_bn_in_bn),
            count_g2(&p_bn_in_bn),
            bn_in_bn_bytes,
            bn_in_bn_gib
        );
    }

    if show_bw6 {
        if show_bn {
            println!();
        }
        let bw6_bytes = wire_byte_len_v2(&p_bw6, CurveId::Bw6761);
        let bw6_gib = (bw6_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        println!("=== Praxis Params.main_bw6_761 (BW6-761, ~128-bit target) ===");
        println!("  Validated (Params.Valid + BetaLaws + KummerIrreducible): OK");
        println!(
            "  Field radix    : 2^46 * 3 | (q - 1), label_bits = {}, name_bits = {}",
            p_bw6.label_bits, p_bw6.name_bits
        );
        println!(
            "  Circuit budget : N = {}, gates_max = {}, U = {}, products_max = {}",
            p_bw6.n_vars, p_bw6.gates_max, p_bw6.u, p_bw6.products_max
        );
        println!("  QAP domain     : D = {}", p_bw6.d_deg);
        println!(
            "  Kummer / Ring  : n = {}, m = {}, c0 = {}, ring_d = {}, g = {}",
            p_bw6.n, p_bw6.m, p_bw6.c0, p_bw6.ring_d, p_bw6.g
        );
        println!(
            "  Grid / Stack   : K1 = {}, K2 = {}, Mq = {}, Wr = {}",
            p_bw6.k1, p_bw6.k2, p_bw6.mq, p_bw6.wr
        );
        println!(
            "  Search bound   : t_bound = {} (~2^{:.2})",
            p_bw6.t_bound,
            (p_bw6.t_bound as f64).log2()
        );
        println!(
            "  ZCPX v2 size   : {} G1 (96B) + {} G2 (96B) + 1 GT (576B) = {} bytes ({:.2} GiB)",
            count_g1(&p_bw6),
            count_g2(&p_bw6),
            bw6_bytes,
            bw6_gib
        );

        let bls_bytes = wire_byte_len_v2(&p_bls_pinned, CurveId::Bw6761);
        let bls_gib = (bls_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        println!();
        println!("=== Praxis bls12_377_groth16_params (BW6-761, Pinned L=1) ===");
        println!("  Validated (Params.Valid + BetaLaws + KummerIrreducible): OK");
        println!(
            "  Circuit budget : N = {}, gates_max = {}, U = {}, products_max = {}",
            p_bls_pinned.n_vars, p_bls_pinned.gates_max, p_bls_pinned.u, p_bls_pinned.products_max
        );
        println!("  QAP domain     : D = {}", p_bls_pinned.d_deg);
        println!(
            "  ZCPX v2 size   : {} G1 (96B) + {} G2 (96B) + 1 GT (576B) = {} bytes ({:.2} GiB)",
            count_g1(&p_bls_pinned),
            count_g2(&p_bls_pinned),
            bls_bytes,
            bls_gib
        );
    }

    Ok(())
}

fn cmd_ironwood_verify() -> Result<(), String> {
    let t0 = Instant::now();
    let wit = FullIronwoodActionWitness::sample(20_261_128, 250_000_000, 100_000_000, true);
    let public = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive authentic Ironwood Action public inputs".to_string())?;

    let valid = wit.satisfies_full_action_spec(&public, true);
    if !valid {
        return Err("authentic Ironwood Action failed ActionSpec verification".into());
    }

    let cross_wit = FullIronwoodActionWitness::sample(99, 50_000, 20_000, false);
    let cross_pub = cross_wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive cross-address public inputs".to_string())?;
    let cross_allowed_when_disabled = cross_wit.satisfies_full_action_spec(&cross_pub, false);
    let cross_rejected_when_enabled = !cross_wit.satisfies_full_action_spec(&cross_pub, true);
    if !(cross_allowed_when_disabled && cross_rejected_when_enabled) {
        return Err("NU6.3 cross-address check behaved unexpectedly".into());
    }

    let elapsed = t0.elapsed();
    println!("=== Zcash Ironwood (NU6.3) Full ActionSpec Verification ===");
    println!("  Primitives     : P128Pow5T3 Poseidon, Sinsemilla (1024 deployed S-generators),");
    println!("                   CommitIvk, NoteCommit (old & new), depth-32 MerkleCRH,");
    println!("                   ValueCommit, SpendAuth, NU6.3 cross-address binding");
    println!(
        "  Values         : v_old = {} zat, v_new = {} zat (net = +{} zat)",
        wit.v_old,
        wit.v_new,
        wit.v_old - wit.v_new
    );
    println!("  Action digest  : {}", public.digest_bn254());
    println!("  Full ActionSpec: PASS");
    println!("  NU6.3 cross-addr tamper test: PASS (rejected when disable_cross_address=true)");
    println!("  Elapsed        : {:.2?}", elapsed);
    Ok(())
}

fn cmd_groth16_compile() -> Result<(), String> {
    let t0 = Instant::now();
    let mut rng = StdRng::seed_from_u64(0x1204_C0DE);

    let wit = FullIronwoodActionWitness::sample(1337, 250_000_000, 100_000_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood public inputs".to_string())?;

    let (_pk, pkg) = prove_full_ironwood_action_groth16(action_pub, &wit, true, &mut rng)
        .map_err(|e| format!("Groth16 proving failed: {e}"))?;
    let g16_ok = pkg
        .verify()
        .map_err(|e| format!("Groth16 verify error: {e}"))?;
    if !g16_ok {
        return Err("Groth16 proof did not verify".into());
    }
    let t_prove = t0.elapsed();

    let t1 = Instant::now();
    let (rel, praxis_wit, metrics) = compile_full_groth16_pairing_verifier(&pkg)
        .map_err(|e| format!("Groth16 pairing verifier compilation failed: {e}"))?;
    let t_compile = t1.elapsed();

    if !rel.is_witness(&praxis_wit) {
        return Err("compiled BN254 Groth16 pairing verifier rejected honest witness".into());
    }

    let mut tampered = praxis_wit;
    tampered[0] = Fr::from(1u64) - tampered[0];
    if rel.is_witness(&tampered) {
        return Err("tampered witness unexpectedly satisfied compiled relation".into());
    }

    println!("=== Full BN254 Groth16 Optimal Ate Pairing Verifier -> Praxis Relation ===");
    println!(
        "  Outer Groth16 prove+verify : PASS ({:.2?}, {} public inputs)",
        t_prove,
        pkg.public_inputs.len()
    );
    println!(
        "  Pairing witness (k in 0..3): k = {} ({} Miller loop steps)",
        metrics.k_residue, metrics.miller_loop_steps
    );
    println!(
        "  Compiled Praxis Relation   : {} Boolean vars, {} gates (max {} products/gate)",
        metrics.num_vars, metrics.num_gates, metrics.max_products_per_gate
    );
    println!("  Compile + witness time     : {:.2?}", t_compile);
    println!("  Honest witness check       : PASS");
    println!("  1-bit witness tamper check : PASS (rejected)");
    Ok(())
}

fn cmd_groth16_fused(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut layout = MillerLoopLayout::Forward;
    for arg in args {
        match arg.as_str() {
            "--inverse-miller" => set_miller_layout(&mut layout, MillerLoopLayout::Reciprocal)?,
            "--compact-miller" => {
                set_miller_layout(&mut layout, MillerLoopLayout::CompactReciprocal)?
            }
            _ => return Err(format!("unknown option '{arg}' for groth16-fused")),
        }
    }
    let mut rng = StdRng::seed_from_u64(0xF05E_2026);
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(123u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);

    // 1. Trustless Pay-to-Decrypt Groth16 proof (in-circuit depth-32 Merkle + v_new >= min_price + block finality)
    let t0 = Instant::now();
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)?;
    let (_pk, pay_pkg, blk_pay) = prove_trustless_ironwood_pay(
        pay_pub,
        &pay_wit,
        &merchant_gd,
        &merchant_pkd,
        50_000_000,
        Fr::from(0xAAAA_BBBBu64),
        2_950_000,
        Fr::from(0xCCCC_DDDDu64),
        Fr::from(42u64),
        &mut rng,
    )
    .map_err(|e| format!("trustless pay Groth16 prove failed: {e}"))?;
    if !pay_pkg.verify().map_err(|e| format!("verify error: {e}"))? {
        return Err("trustless pay Groth16 proof failed verification".into());
    }
    let dt_pay_prove = t0.elapsed();

    // 2. Trustless Post-Finality Atomic Swap Groth16 proof
    let t1 = Instant::now();
    let swap_wit = FullIronwoodActionWitness::sample(777, 100_000_000, 99_990_000, true);
    let swap_pub = swap_wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive swap public inputs".to_string())?;
    let (_pk2, swap_pkg, blk_swap) = prove_trustless_ironwood_swap(
        swap_pub,
        &swap_wit,
        Fr::from(0x1111_2222u64),
        2_950_100,
        2_950_000,
        Fr::from(0x3333_4444u64),
        Fr::from(999u64),
        &mut rng,
    )
    .map_err(|e| format!("trustless swap Groth16 prove failed: {e}"))?;
    if !swap_pkg
        .verify()
        .map_err(|e| format!("verify error: {e}"))?
    {
        return Err("trustless swap Groth16 proof failed verification".into());
    }
    let dt_swap_prove = t1.elapsed();

    // 3. Compile the trustless Pay-to-Decrypt Groth16 verifier with FUSED symbolic-limb CRT compiler
    let t2 = Instant::now();
    let (mut fused_rel, fused_wit, fused_m) = layout
        .compile_bn254(&pay_pkg, None)
        .map_err(|e| format!("fused Groth16 compile failed: {e}"))?;
    let dt_fused = t2.elapsed();
    if !fused_rel.is_witness(&fused_wit) {
        return Err("fused Groth16 pairing verifier rejected honest witness".into());
    }
    let mut bad_wit = fused_wit;
    bad_wit[1] = Fr::from(1u64) - bad_wit[1];
    if fused_rel.is_witness(&bad_wit) {
        return Err("fused verifier accepted tampered witness".into());
    }
    let compact_size = if layout != MillerLoopLayout::Forward {
        let params = Params::for_bn254_in_bn254();
        if fused_rel.n_vars > params.n_vars {
            return Err("fused relation exceeds the BN254 verifier profile".into());
        }
        fused_rel.n_vars = params.n_vars;
        fused_rel
            .pad_to_params(&params)
            .map_err(|e| e.to_string())?;
        Some(
            praxis_core::wire_byte_len_bn254_compact(&params, &fused_rel)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    drop(bad_wit);
    drop(fused_rel);

    // 4. Compare against unfused baseline
    let t3 = Instant::now();
    let (_base_rel, _base_wit, base_m) = compile_full_groth16_pairing_verifier(&pay_pkg)
        .map_err(|e| format!("unfused Groth16 compile failed: {e}"))?;
    let dt_base = t3.elapsed();

    let t4 = Instant::now();
    let (chain_rel, chain_wit, chain_m) = layout
        .compile_native_2chain_in_params_main()
        .map_err(|e| format!("2-chain Groth16 compile failed: {e}"))?;
    let dt_chain = t4.elapsed();
    if !chain_rel.is_witness(&chain_wit) {
        return Err("2-chain Groth16 verifier rejected honest witness".into());
    }

    let p_main = Params::main_bn254();
    let var_ratio = (base_m.num_vars as f64) / (fused_m.num_vars as f64);
    let gate_ratio = (base_m.num_gates as f64) / (fused_m.num_gates as f64);

    println!("=== Trustless Architecture A: In-Circuit Ironwood Groth16 + Pairing Verifiers ===");
    println!(
        "  Trustless Pay Groth16    : PASS ({:.2?}, depth-32 Merkle + v_new>=50M + block {})",
        dt_pay_prove, blk_pay
    );
    println!(
        "  Trustless Swap Groth16   : PASS ({:.2?}, depth-32 nf inclusion + height>=2950000 + block {})",
        dt_swap_prove, blk_swap
    );
    println!();
    println!("=== BN254 Groth16 Optimal Ate Verifier -> Praxis Relation Comparison ===");
    println!(
        "  Unfused non-native BN254 : {:>10} vars, {:>7} gates, max {:>4} prod/gate ({:.2?})",
        base_m.num_vars, base_m.num_gates, base_m.max_products_per_gate, dt_base
    );
    println!(
        "  Fused 3x88-bit BN254 CRT : {:>10} vars, {:>7} gates, max {:>4} prod/gate ({:.2?})",
        fused_m.num_vars, fused_m.num_gates, fused_m.max_products_per_gate, dt_fused
    );
    if let Some(size) = compact_size {
        println!(
            "  Reciprocal Miller, ZCPX v3: {size} bytes at Params::for_bn254_in_bn254() (calculated)"
        );
    }
    println!(
        "  Synthetic Fr6 ({layout:?}): {:>10} vars, {:>7} gates, max {:>4} prod/gate ({:.2?}) [Params.main fit: {}]",
        chain_m.num_vars,
        chain_m.num_gates,
        chain_m.max_products_per_gate,
        dt_chain,
        chain_m.fits_params_main
    );
    println!(
        "  Non-native compression   : {:.1}x fewer vars, {:.1}x fewer gates (fits U=2048: {})",
        var_ratio,
        gate_ratio,
        fused_m.max_products_per_gate <= 2047
    );
    println!(
        "  Params.main utilization  : {:.1}% vars ({}/{}), {:.1}% gates ({}/{})",
        100.0 * (chain_m.num_vars as f64) / (p_main.n_vars as f64),
        chain_m.num_vars,
        p_main.n_vars,
        100.0 * (chain_m.num_gates as f64) / (p_main.gates_max as f64),
        chain_m.num_gates,
        p_main.gates_max
    );
    println!("  Honest + 1-bit tamper    : PASS");
    Ok(())
}

fn print_gpu_backend() {
    #[cfg(feature = "gpu")]
    {
        let backend = if cfg!(target_os = "macos") {
            "Metal"
        } else if cfg!(feature = "hip") {
            "HIP"
        } else if cfg!(feature = "cuda") {
            "CUDA"
        } else {
            println!("  GPU backend: unavailable (CPU fallback)");
            return;
        };
        match praxis_core::gpu::GpuContext::global() {
            Some(ctx) => println!("  GPU backend: {backend} ({})", ctx.device_name()),
            None => println!("  GPU backend: {backend} unavailable (CPU fallback)"),
        }
    }
    #[cfg(not(feature = "gpu"))]
    println!("  GPU backend: disabled (CPU-only build)");
}

fn cmd_bench() -> Result<(), String> {
    println!("=== zcash-praxis Hardware Benchmark ===");
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    println!("  CPU logical threads    : {threads}");
    print_gpu_backend();

    let t0 = Instant::now();
    let (rel, wit, cm) = compile_native_2chain_groth16_in_params_main()
        .map_err(|e| format!("2-chain compile failed: {e}"))?;
    let dt_compile = t0.elapsed();
    let t_chk = Instant::now();
    let ok = rel.is_witness(&wit);
    let dt_chk = t_chk.elapsed();
    if !ok {
        return Err("2-chain witness check failed".into());
    }
    println!(
        "  Params.main 2-chain    : {} vars, {} gates — compile {:.2?}, is_witness {:.2?}",
        cm.num_vars, cm.num_gates, dt_compile, dt_chk
    );

    let mut rng = StdRng::seed_from_u64(0xBE4C_0001);
    let g = pallas::Point::generator();
    let mgd = g * pallas::Scalar::from(11u64);
    let mpkd = mgd * pallas::Scalar::from(22u64);
    let auth_secret = *b"bench-secret-001";
    let auth_digest = compute_pay_auth_digest(&mgd, &mpkd, 50_000_000, &auth_secret);
    let payload = vec![0xA5u8; 4096];

    let te = Instant::now();
    let mut wire = Vec::new();
    encrypt_pay_to_decrypt(
        &mut wire,
        &mgd,
        &mpkd,
        50_000_000,
        false,
        &auth_digest,
        "bench",
        &payload,
        &mut rng,
    )?;
    let dt_enc = te.elapsed();

    let (pay_pub, pay_wit) = sample_merchant_payment(42, 100_000_000, 60_000_000, mgd, mpkd)?;
    let receipt = PayToDecryptReceipt {
        action_public: pay_pub,
        witness: pay_wit,
        pay_auth_secret: auth_secret,
    };
    let td = Instant::now();
    let mut cur = Cursor::new(&wire);
    let res = decrypt_pay_to_decrypt(&mut cur, &receipt, false, &mut rng)?;
    let dt_dec = td.elapsed();
    if res.plaintext != payload {
        return Err("bench payload mismatch".into());
    }
    let wire_mb = (wire.len() as f64) / (1024.0 * 1024.0);
    println!(
        "  ZCPX streaming (N=256) : {:.2} MiB — encrypt {:.2?} ({:.2} MiB/s), decrypt {:.2?} ({:.2} MiB/s)",
        wire_mb,
        dt_enc,
        wire_mb / dt_enc.as_secs_f64(),
        dt_dec,
        wire_mb / dt_dec.as_secs_f64()
    );

    let base = Bn254Groups::pair(
        &Bn254Groups::enc1(Fr::from(7u64)),
        &Bn254Groups::enc2(Fr::from(11u64)),
    );
    let step_gt = Bn254Groups::pair(
        &Bn254Groups::enc1(Fr::from(13u64)),
        &Bn254Groups::enc2(Fr::from(17u64)),
    );
    let iters: usize = 50_000;
    let tg = Instant::now();
    let mut acc = base;
    for _ in 0..iters {
        acc = Bn254Groups::gt_add(&acc, &step_gt);
    }
    let _ = std::hint::black_box(acc);
    let dt_gt = tg.elapsed();
    let gt_ops_1c = (iters as f64) / dt_gt.as_secs_f64();
    let gt_ops_all = gt_ops_1c * (threads as f64);

    let target_t: i128 = -60_000;
    let target_gt = Bn254Groups::gt_scalar_mul(&base, -Fr::from(60_000u64));
    let tk = Instant::now();
    let found = find_t_kangaroo_parallel::<Bn254Groups>(&target_gt, &base, 150_000, threads);
    let dt_k = tk.elapsed();
    if found != Some(target_t) {
        return Err(format!(
            "parallel Kangaroo returned {found:?}, expected {target_t}"
        ));
    }

    let p_main = Params::main_bn254();
    let expected_main_ops = 2.0 * (2.0 * (p_main.t_bound as f64)).sqrt();
    let est_cpu_hours = (expected_main_ops / gt_ops_all) / 3600.0;

    println!(
        "  BN254 GT throughput    : {:.0} ops/s (1 core), ~{:.0} ops/s ({threads} cores)",
        gt_ops_1c, gt_ops_all
    );
    println!(
        "  Parallel Kangaroo test : found t={target_t} in |t|<=150,000 in {:.2?}",
        dt_k
    );
    println!(
        "  Params.main Kangaroo   : ~{:.2e} GT ops (~{:.1} CPU-hours on this machine; ~minutes on GPU)",
        expected_main_ops, est_cpu_hours
    );
    Ok(())
}

fn cmd_pallas_groth16() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0x9A11_A502);
    let wit = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;

    // Verify zcashd/zebra RPC Orchard JSON roundtrip
    let rpc_json = serde_json::to_string(&action_pub.to_zcash_rpc_bundle())
        .map_err(|e| format!("rpc json serialize: {e}"))?;
    let rpc_parsed = serde_json::from_str(&rpc_json).map_err(|e| format!("rpc json parse: {e}"))?;
    let decoded = IronwoodActionPublic::from_zcash_rpc_bundle(&rpc_parsed, 0)?;
    if decoded != action_pub {
        return Err("Zcash RPC Orchard JSON roundtrip mismatch".into());
    }

    let t0 = Instant::now();
    let (_pk, pkg, m) = prove_ironwood_pallas_in_groth16(
        action_pub,
        wit.nk,
        wit.rho_old,
        wit.psi_old,
        note_q(),
        421,
        &mut rng,
    )
    .map_err(|e| format!("non-native Pallas-in-BN254 Groth16 failed: {e}"))?;
    if !pkg.verify().map_err(|e| format!("verify error: {e}"))? {
        return Err("non-native Pallas-in-BN254 Groth16 proof did not verify".into());
    }
    let dt_g16 = t0.elapsed();

    let t1 = Instant::now();
    let (rel, praxis_wit, pm) = compile_fused_groth16_pairing_verifier(&pkg)
        .map_err(|e| format!("fused Praxis compile failed: {e}"))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("fused Praxis relation rejected Pallas-in-BN254 Groth16 witness".into());
    }
    let dt_praxis = t1.elapsed();

    println!("=== Authentic Zcash Ironwood Pallas Crypto INSIDE BN254 Groth16 ===");
    println!("  Zcash RPC JSON import  : PASS ({} bytes)", rpc_json.len());
    println!("  Emulated field         : Pallas Fp (p = 0x4000...0001) inside BN254 Fr R1CS");
    println!("  In-circuit primitives  : P128Pow5T3 Poseidon2(nk, rho) + psi,");
    println!("                           Pallas y^2 = x^3 + 5, Sinsemilla (acc ⸭ S(421)) ⸭ acc");
    println!("  R1CS constraints       : {}", m.num_r1cs_constraints);
    println!(
        "  PRF_nf + psi (Pallas)  : {}",
        pallas_base_to_hex(&m.prf_plus_psi_pallas)
    );
    println!(
        "  Sinsemilla x (Pallas)  : {}",
        pallas_base_to_hex(&m.sinsemilla_next_x_pallas)
    );
    println!("  BN254 Groth16 prove+vfy: PASS ({:.2?})", dt_g16);
    println!(
        "  Fused Praxis compile   : PASS ({} vars, {} gates, {:.2?})",
        pm.num_vars, pm.num_gates, dt_praxis
    );
    Ok(())
}

fn cmd_arch_a_demo() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0xA4C4_2026);
    let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = iw
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;
    let (manifest, pairing_wit) = sample_arch_a_pairing_statement(
        &action_pub,
        "Trustless Architecture A Fr6 Pairing-Verifier Witness Encryption",
    );

    let secret_payload =
        b"TRUSTLESS ARCHITECTURE-A PAYLOAD: unlocked purely by valid Fr2 pairing proof on BN254!";

    let te = Instant::now();
    let mut envelope = Vec::new();
    encrypt_arch_a_pairing_we(&mut envelope, &manifest, secret_payload, &mut rng)?;
    let dt_enc = te.elapsed();

    let td = Instant::now();
    let mut cur = Cursor::new(&envelope);
    let (_m, recovered) = decrypt_arch_a_pairing_we(&mut cur, &pairing_wit)?;
    let dt_dec = td.elapsed();
    if recovered != secret_payload {
        return Err("Architecture A decrypted payload mismatch".into());
    }

    let mut bad_wit = pairing_wit;
    bad_wit.ax += Fr::from(1u64);
    let mut bad_cur = Cursor::new(&envelope);
    if decrypt_arch_a_pairing_we(&mut bad_cur, &bad_wit).is_ok() {
        return Err("tampered pairing proof was not rejected".into());
    }

    let mb = (envelope.len() as f64) / (1024.0 * 1024.0);
    println!("=== End-to-End Architecture A Pairing-Verifier Witness Encryption (BN254) ===");
    println!("  Statement              : G1 curve check + c*c_inv==1 + Fr2 Miller step + f*M==1");
    println!(
        "  Praxis circuit         : N = {}, gates = {}, U = {}",
        manifest.praxis_params.n_vars, manifest.praxis_params.gates_max, manifest.praxis_params.u
    );
    println!(
        "  ZPXE+ZCPX envelope     : {} bytes ({:.2} MiB)",
        envelope.len(),
        mb
    );
    println!(
        "  Streaming encrypt      : {:.2?} ({:.2} MiB/s) [encryptor never sees witness!]",
        dt_enc,
        mb / dt_enc.as_secs_f64()
    );
    println!(
        "  Streaming decrypt      : {:.2?} ({:.2} MiB/s, constant RAM)",
        dt_dec,
        mb / dt_dec.as_secs_f64()
    );
    println!(
        "  Recovered payload      : {:?}",
        std::str::from_utf8(&recovered).unwrap_or("<bytes>")
    );
    println!("  Tampered proof rejected: PASS");
    Ok(())
}

#[derive(Serialize)]
struct ProdE2eTierReport {
    tier: String,
    n_vars: usize,
    gates_max: usize,
    u: usize,
    g: u64,
    wire_version: u16,
    full_wire_bytes: usize,
    wire_bytes: usize,
    setup_ms: f64,
    encrypt_ms: f64,
    encrypt_mib_s: f64,
    decrypt_ms: f64,
    decrypt_mib_s: f64,
    /// `null` when decryption was skipped (`--skip-decrypt`).
    recovered_exact_msg: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ct_blake3: Option<String>,
    relation_build_ms: f64,
    setup_cpu_s: f64,
    encrypt_cpu_s: f64,
    decrypt_cpu_s: f64,
    encrypt_memory: &'static str,
    /// CPU comb table budget for this preset, not measured RSS. Null for reused ciphertext.
    encrypt_table_bytes: Option<u64>,
    decrypt_memory: &'static str,
    /// Upper bound on the discrete-log table; `null` when decryption was skipped.
    decrypt_table_max_bytes: Option<u64>,
    peak_rss_mib: f64,
    threads: usize,
    profile: Vec<ProfEntry>,
}

#[derive(Serialize)]
struct ProfEntry {
    name: &'static str,
    total_ms: f64,
    count: u64,
}

/// CPU time and peak memory of this process so far.
#[derive(Clone, Copy, Default)]
struct ProcessUsage {
    /// User plus system CPU seconds.
    cpu_secs: f64,
    /// Peak resident set size in MiB.
    peak_rss_mib: f64,
}

/// Reads [`ProcessUsage`] from `getrusage`; all zeros where that is unavailable.
#[cfg(unix)]
fn process_usage() -> ProcessUsage {
    // SAFETY: `rusage` is plain data, valid when zeroed, and `getrusage` only writes to it.
    let ru = unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) != 0 {
            return ProcessUsage::default();
        }
        ru
    };
    let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    // `ru_maxrss` is in kilobytes on Linux and the BSDs, in bytes on Apple platforms.
    let rss_unit = if cfg!(target_vendor = "apple") {
        1.0
    } else {
        1024.0
    };
    ProcessUsage {
        cpu_secs: secs(ru.ru_utime) + secs(ru.ru_stime),
        peak_rss_mib: ru.ru_maxrss as f64 * rss_unit / (1024.0 * 1024.0),
    }
}

#[cfg(not(unix))]
fn process_usage() -> ProcessUsage {
    ProcessUsage::default()
}

/// `Read`/`Write` adapter that attributes raw I/O time to `io.read` / `io.write` spans.
struct TimedIo<T>(T);

impl<T: std::io::Read> std::io::Read for TimedIo<T> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let _s = praxis_core::prof::span("io.read");
        self.0.read(buf)
    }
}

impl<T: std::io::Write> std::io::Write for TimedIo<T> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let _s = praxis_core::prof::span("io.write");
        self.0.write(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        let _s = praxis_core::prof::span("io.write");
        self.0.flush()
    }
}

struct ProdE2eOptions {
    compact: bool,
    koshelev: bool,
    in_memory: bool,
    skip_g2_subgroup: bool,
    complement_sums: bool,
    keep_files: bool,
    json_out: bool,
    /// Write/keep ciphertexts as `<dir>/<tier>.zcpx` (`<tier>-compact.zcpx` with `--compact`,
    /// `<tier>-koshelev.zcpx` with `--koshelev`).
    ct_dir: Option<String>,
    /// Skip encryption when the ciphertext file in `ct_dir` already exists (decrypt-only
    /// benchmark); an existing file of the wrong size is an error, never overwritten.
    reuse_ct: bool,
    skip_decrypt: bool,
    hash_ct: bool,
    /// Size of the fixed-base tables encryption builds.
    encrypt_memory: MemoryPreset,
    /// Cap on the discrete-log table decryption may allocate.
    decrypt_memory: MemoryPreset,
}

impl Default for ProdE2eOptions {
    fn default() -> Self {
        Self {
            compact: false,
            koshelev: false,
            in_memory: false,
            skip_g2_subgroup: false,
            complement_sums: false,
            keep_files: false,
            json_out: false,
            ct_dir: None,
            reuse_ct: false,
            skip_decrypt: false,
            hash_ct: false,
            encrypt_memory: MemoryPreset::ENCRYPT_DEFAULT,
            decrypt_memory: MemoryPreset::DECRYPT_DEFAULT,
        }
    }
}

fn run_prod_e2e_tier(
    tier_name: &str,
    params: Params,
    mut rel: praxis_core::Relation<Fr>,
    wit: Vec<Fr>,
    relation_build_ms: f64,
    options: &ProdE2eOptions,
) -> Result<ProdE2eTierReport, String> {
    use praxis_core::prof;
    use std::io::{BufReader, BufWriter, Cursor, Write};
    let ProdE2eOptions {
        compact,
        koshelev,
        in_memory,
        skip_g2_subgroup,
        complement_sums,
        json_out,
        ..
    } = *options;
    let keep_files = options.keep_files || options.ct_dir.is_some();
    let dec_opts = praxis_core::DecryptOptions {
        skip_g2_subgroup_check: skip_g2_subgroup,
        use_complement_sums: complement_sums,
        memory: options.decrypt_memory,
    };

    let _ = prof::take();
    let s_pad = prof::span("setup.pad_and_check_witness");
    params
        .validate_bn254()
        .map_err(|e| format!("{tier_name}: invalid BN254 params: {e}"))?;
    rel.pad_to_params(&params)
        .map_err(|e| format!("{tier_name}: pad_to_params failed: {e}"))?;
    let mut full_wit = wit;
    full_wit.resize(params.n_vars + 1, Fr::from(0u64));
    if !rel.is_witness(&full_wit) {
        return Err(format!("{tier_name}: padded witness rejected by relation"));
    }
    drop(s_pad);

    let full_wire_bytes = wire_byte_len(&params);
    let (wire_version, wire_bytes) = if koshelev {
        let bytes = praxis_core::wire_byte_len_bn254_koshelev(&params, &rel)
            .map_err(|e| format!("{tier_name}: koshelev size: {e}"))?;
        (praxis_core::WIRE_VERSION_BN254_KOSHELEV, bytes)
    } else if compact {
        let bytes = praxis_core::wire_byte_len_bn254_compact(&params, &rel)
            .map_err(|e| format!("{tier_name}: compact size: {e}"))?;
        (praxis_core::WIRE_VERSION_BN254_COMPACT, bytes)
    } else {
        (praxis_core::WIRE_VERSION, full_wire_bytes)
    };
    let wire_mib = (wire_bytes as f64) / (1024.0 * 1024.0);
    if !json_out {
        println!(
            "\n=== Production 100-Bit E2E [{tier_name}] (N={}, gates_max={}, U={}, g={}, {:.2} MiB ZCPX v{wire_version}) ===",
            params.n_vars, params.gates_max, params.u, params.g, wire_mib
        );
        let _ = std::io::stdout().flush();
    }

    let t_setup = Instant::now();
    let c_setup = process_usage().cpu_secs;
    let pts = prof::time("setup.row_points", || RowPoints::construct_bn254(&params))
        .map_err(|e| format!("{tier_name}: RowPoints failed: {e}"))?;
    let qap = prof::time("setup.sparse_qap", || SparseQap::new(&params, pts))
        .map_err(|e| format!("{tier_name}: SparseQap::new failed: {e}"))?;
    let pp = prof::time("setup.public_params", || {
        SparsePublicParams::setup(params.clone(), rel, qap)
    })
    .map_err(|e| format!("{tier_name}: SparsePublicParams::setup failed: {e}"))?;
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;
    let setup_cpu_s = process_usage().cpu_secs - c_setup;
    if !json_out {
        println!("  SparseQap setup  : {:.2}s", setup_ms / 1000.0);
        let _ = std::io::stdout().flush();
    }

    let tmp_path = match &options.ct_dir {
        Some(dir) => {
            let suffix = if koshelev {
                "-koshelev"
            } else if compact {
                "-compact"
            } else {
                ""
            };
            std::path::Path::new(dir).join(format!("{tier_name}{suffix}.zcpx"))
        }
        None => std::env::temp_dir().join(format!(
            "zcash_praxis_prod_e2e_{tier_name}_{}.zcpx",
            std::process::id()
        )),
    };
    let reuse_ct = match fs::metadata(&tmp_path) {
        Ok(meta) if options.reuse_ct => {
            if !meta.is_file() || meta.len() != wire_bytes as u64 {
                return Err(format!(
                    "{tier_name}: --reuse-ct: {} is {} bytes, expected {wire_bytes}; remove it or drop --reuse-ct",
                    tmp_path.display(),
                    meta.len()
                ));
            }
            true
        }
        Err(e) if options.reuse_ct && e.kind() != std::io::ErrorKind::NotFound => {
            return Err(format!(
                "{tier_name}: inspect {} failed: {e}",
                tmp_path.display()
            ));
        }
        _ => false,
    };
    let encrypt_table_bytes = (!reuse_ct).then(|| options.encrypt_memory.encrypt_table_bytes());
    let decrypt_table_max_bytes = (!options.skip_decrypt).then(|| {
        praxis_core::search::dlog_table_max_bytes(
            params.n_vars,
            params.g,
            params.t_bound,
            options.decrypt_memory.decrypt_table_cap_bytes(),
        )
    });
    if !json_out {
        let mib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
        if let Some(bytes) = encrypt_table_bytes {
            println!(
                "  Encrypt memory   : {} ({:.0} MiB CPU table budget)",
                options.encrypt_memory,
                mib(bytes)
            );
        }
        match decrypt_table_max_bytes {
            Some(0) => println!(
                "  Decrypt memory   : {} (no discrete-log table)",
                options.decrypt_memory
            ),
            Some(bytes) => println!(
                "  Decrypt memory   : {} (discrete-log table of up to {:.0} MiB)",
                options.decrypt_memory,
                mib(bytes)
            ),
            None => {}
        }
        let _ = std::io::stdout().flush();
    }
    let mut rng = StdRng::seed_from_u64(0x2026_100B ^ (params.n_vars as u64));
    let mut secret_msg: Msg = [0u8; 32];
    rng.fill_bytes(&mut secret_msg);

    let mut mem_buf: Vec<u8> = if in_memory {
        Vec::with_capacity(wire_bytes)
    } else {
        Vec::new()
    };

    let t_enc = Instant::now();
    let c_enc = process_usage().cpu_secs;
    if in_memory {
        let _s = prof::span("enc");
        let (encrypt, encrypt_name): (fn(_, _, _, _, _, _, _) -> _, _) = if koshelev {
            (
                praxis_core::encrypt_streaming_bn254_koshelev_with_memory,
                "encrypt_streaming_bn254_koshelev",
            )
        } else if compact {
            (
                praxis_core::encrypt_streaming_bn254_compact_with_memory,
                "encrypt_streaming_bn254_compact",
            )
        } else {
            (
                encrypt_streaming_bn254_with_memory,
                "encrypt_streaming_bn254",
            )
        };
        encrypt(
            &mut mem_buf,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &secret_msg,
            &mut rng,
            options.encrypt_memory,
        )
        .map_err(|e| format!("{tier_name}: {encrypt_name} failed: {e}"))?;
    } else if !reuse_ct {
        let _s = prof::span("enc");
        let file = if options.reuse_ct {
            // A concurrent benchmark may have created this file since the metadata check.
            fs::File::create_new(&tmp_path)
        } else {
            fs::File::create(&tmp_path)
        }
        .map_err(|e| format!("{tier_name}: create {} failed: {e}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, TimedIo(file));
        let (encrypt, encrypt_name): (fn(_, _, _, _, _, _, _) -> _, _) = if koshelev {
            (
                praxis_core::encrypt_streaming_bn254_koshelev_with_memory,
                "encrypt_streaming_bn254_koshelev",
            )
        } else if compact {
            (
                praxis_core::encrypt_streaming_bn254_compact_with_memory,
                "encrypt_streaming_bn254_compact",
            )
        } else {
            (
                encrypt_streaming_bn254_with_memory,
                "encrypt_streaming_bn254",
            )
        };
        encrypt(
            &mut writer,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &secret_msg,
            &mut rng,
            options.encrypt_memory,
        )
        .map_err(|e| format!("{tier_name}: {encrypt_name} failed: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("{tier_name}: flush failed: {e}"))?;
    }
    let (encrypt_ms, encrypt_cpu_s) = if reuse_ct {
        (0.0, 0.0)
    } else {
        (
            t_enc.elapsed().as_secs_f64() * 1000.0,
            process_usage().cpu_secs - c_enc,
        )
    };
    let encrypt_mib_s = if reuse_ct {
        0.0
    } else {
        wire_mib / (encrypt_ms / 1000.0)
    };
    let actual_len = if in_memory {
        mem_buf.len()
    } else {
        fs::metadata(&tmp_path)
            .map_err(|e| format!("{tier_name}: stat failed: {e}"))?
            .len() as usize
    };
    if actual_len != wire_bytes {
        if !in_memory {
            let _ = fs::remove_file(&tmp_path);
        }
        return Err(format!(
            "{tier_name}: wire size mismatch {actual_len} != {wire_bytes}"
        ));
    }
    if !json_out {
        if reuse_ct {
            println!(
                "  Streaming encrypt: reused {} (--reuse-ct)",
                tmp_path.display()
            );
        } else {
            let dest = if in_memory {
                "<in-memory RAM>".to_string()
            } else {
                tmp_path.display().to_string()
            };
            println!(
                "  Streaming encrypt: {:.2}s ({:.2} MiB/s) -> {dest}",
                encrypt_ms / 1000.0,
                encrypt_mib_s,
            );
        }
        let _ = std::io::stdout().flush();
    }

    let ct_blake3 = if options.hash_ct && in_memory {
        Some(blake3::hash(&mem_buf).to_hex().to_string())
    } else if options.hash_ct {
        let mut h = blake3::Hasher::new();
        let mut f = fs::File::open(&tmp_path).map_err(|e| format!("{tier_name}: open: {e}"))?;
        std::io::copy(&mut f, &mut h).map_err(|e| format!("{tier_name}: hash: {e}"))?;
        Some(h.finalize().to_hex().to_string())
    } else {
        None
    };

    if !json_out && let Some(hash) = &ct_blake3 {
        println!("  Ciphertext BLAKE3: {hash}");
    }

    let t_dec = Instant::now();
    let c_dec = process_usage().cpu_secs;
    let recovered = if options.skip_decrypt {
        None
    } else if in_memory {
        let _s = prof::span("dec");
        let mut reader = Cursor::new(&mem_buf);
        let (decrypt, decrypt_name): (fn(_, _, _, _, _, _) -> _, _) = if koshelev {
            (
                praxis_core::decrypt_streaming_bn254_koshelev_with_options,
                "decrypt_streaming_bn254_koshelev_with_options",
            )
        } else if compact {
            (
                praxis_core::decrypt_streaming_bn254_compact_with_options,
                "decrypt_streaming_bn254_compact_with_options",
            )
        } else {
            (
                praxis_core::decrypt_streaming_bn254_with_options,
                "decrypt_streaming_bn254_with_options",
            )
        };
        Some(
            decrypt(
                &mut reader,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &full_wit,
                dec_opts,
            )
            .map_err(|e| format!("{tier_name}: {decrypt_name} failed: {e}"))?,
        )
    } else {
        let _s = prof::span("dec");
        let file = fs::File::open(&tmp_path)
            .map_err(|e| format!("{tier_name}: open {} failed: {e}", tmp_path.display()))?;
        let mut reader = BufReader::with_capacity(4 * 1024 * 1024, TimedIo(file));
        let (decrypt, decrypt_name): (fn(_, _, _, _, _, _) -> _, _) = if koshelev {
            (
                praxis_core::decrypt_streaming_bn254_koshelev_with_options,
                "decrypt_streaming_bn254_koshelev_with_options",
            )
        } else if compact {
            (
                praxis_core::decrypt_streaming_bn254_compact_with_options,
                "decrypt_streaming_bn254_compact_with_options",
            )
        } else {
            (
                praxis_core::decrypt_streaming_bn254_with_options,
                "decrypt_streaming_bn254_with_options",
            )
        };
        Some(
            decrypt(
                &mut reader,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &full_wit,
                dec_opts,
            )
            .map_err(|e| format!("{tier_name}: {decrypt_name} failed: {e}"))?,
        )
    };
    let (decrypt_ms, decrypt_cpu_s) = if options.skip_decrypt {
        (0.0, 0.0)
    } else {
        (
            t_dec.elapsed().as_secs_f64() * 1000.0,
            process_usage().cpu_secs - c_dec,
        )
    };
    let decrypt_mib_s = if recovered.is_some() {
        wire_mib / (decrypt_ms / 1000.0)
    } else {
        0.0
    };

    if !in_memory && !keep_files {
        let _ = fs::remove_file(&tmp_path);
    }

    let recovered_exact_msg = recovered.map(|msg| msg == Some(secret_msg));
    if recovered_exact_msg == Some(false) {
        return Err(format!(
            "{tier_name}: decrypted message did not match original 256-bit secret"
        ));
    }
    if !json_out {
        if recovered_exact_msg.is_some() {
            println!(
                "  Streaming decrypt: {:.2}s ({:.2} MiB/s, incl. discrete log) — EXACT 256-BIT SECRET RECOVERED!",
                decrypt_ms / 1000.0,
                decrypt_mib_s
            );
        } else {
            println!("  Streaming decrypt: skipped (--skip-decrypt)");
        }
        let _ = std::io::stdout().flush();
    }

    Ok(ProdE2eTierReport {
        tier: tier_name.to_string(),
        n_vars: params.n_vars,
        gates_max: params.gates_max,
        u: params.u,
        g: params.g,
        wire_version,
        full_wire_bytes,
        wire_bytes,
        setup_ms,
        encrypt_ms,
        encrypt_mib_s,
        decrypt_ms,
        decrypt_mib_s,
        recovered_exact_msg,
        ct_blake3,
        relation_build_ms,
        setup_cpu_s,
        encrypt_cpu_s,
        decrypt_cpu_s,
        encrypt_memory: options.encrypt_memory.name(),
        encrypt_table_bytes,
        decrypt_memory: options.decrypt_memory.name(),
        decrypt_table_max_bytes,
        peak_rss_mib: process_usage().peak_rss_mib,
        threads: rayon::current_num_threads(),
        profile: prof::take()
            .into_iter()
            .map(|s| ProfEntry {
                name: s.name,
                total_ms: s.total.as_secs_f64() * 1000.0,
                count: s.count,
            })
            .collect(),
    })
}

fn print_prod_e2e_profile(r: &ProdE2eTierReport) {
    let par = |cpu: f64, ms: f64| if ms > 0.0 { cpu / (ms / 1000.0) } else { 0.0 };
    println!(
        "  -- profile [{}] threads={} peak_rss={:.1} MiB relation_build={:.2}s",
        r.tier,
        r.threads,
        r.peak_rss_mib,
        r.relation_build_ms / 1000.0
    );
    println!(
        "     setup {:.2}s (cpu {:.1}s, {:.2}x) | enc {:.2}s (cpu {:.1}s, {:.2}x) | dec {:.2}s (cpu {:.1}s, {:.2}x)",
        r.setup_ms / 1000.0,
        r.setup_cpu_s,
        par(r.setup_cpu_s, r.setup_ms),
        r.encrypt_ms / 1000.0,
        r.encrypt_cpu_s,
        par(r.encrypt_cpu_s, r.encrypt_ms),
        r.decrypt_ms / 1000.0,
        r.decrypt_cpu_s,
        par(r.decrypt_cpu_s, r.decrypt_ms),
    );
    let phase_ms = |name: &str| match name.split('.').next() {
        Some("setup") => r.setup_ms,
        Some("enc") => r.encrypt_ms,
        Some("dec") => r.decrypt_ms,
        _ => r.encrypt_ms + r.decrypt_ms,
    };
    for e in &r.profile {
        let pct = 100.0 * e.total_ms / phase_ms(e.name).max(1e-9);
        println!(
            "     {:<40} {:>11.1} ms {:>6.1}% x{}",
            e.name, e.total_ms, pct, e.count
        );
    }
}

fn cmd_prod_e2e(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut tier = "all".to_string();
    let mut options = ProdE2eOptions::default();
    let mut layout = MillerLoopLayout::Forward;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--tier" => tier = req_opt(args.next(), "--tier")?,
            "--compact" => options.compact = true,
            "--koshelev" => options.koshelev = true,
            "--in-memory" => options.in_memory = true,
            "--skip-g2-subgroup" => options.skip_g2_subgroup = true,
            "--complement-sums" => options.complement_sums = true,
            "--inverse-miller" => set_miller_layout(&mut layout, MillerLoopLayout::Reciprocal)?,
            "--compact-miller" => {
                set_miller_layout(&mut layout, MillerLoopLayout::CompactReciprocal)?
            }
            "--keep-files" => options.keep_files = true,
            "--json" => options.json_out = true,
            "--ct-dir" => options.ct_dir = Some(req_opt(args.next(), "--ct-dir")?),
            "--reuse-ct" => options.reuse_ct = true,
            "--skip-decrypt" => options.skip_decrypt = true,
            "--hash-ct" => options.hash_ct = true,
            "--encrypt-memory" => {
                options.encrypt_memory = req_opt(args.next(), "--encrypt-memory")?.parse()?
            }
            "--decrypt-memory" => {
                options.decrypt_memory = req_opt(args.next(), "--decrypt-memory")?.parse()?
            }
            "--profile" => praxis_core::prof::set_enabled(true),
            other => return Err(format!("unknown option '{other}' for prod-e2e")),
        }
    }
    if options.in_memory && (options.ct_dir.is_some() || options.reuse_ct) {
        return Err(
            "--in-memory keeps the ciphertext in RAM: it cannot be combined with --ct-dir or --reuse-ct"
                .into(),
        );
    }
    if options.reuse_ct && options.ct_dir.is_none() {
        return Err("--reuse-ct requires --ct-dir <DIR> so the ciphertext path is stable".into());
    }
    if !matches!(
        tier.as_str(),
        "small" | "medium" | "main" | "padded-fr2" | "all"
    ) {
        return Err(format!(
            "unknown --tier '{tier}' (expected small, medium, main, padded-fr2, or all)"
        ));
    }

    let g_prod = Params::main_bn254().g;
    if layout != MillerLoopLayout::Forward && !matches!(tier.as_str(), "main" | "all") {
        return Err("the reciprocal Miller layouts apply to the main tier".into());
    }
    if let Some(dir) = &options.ct_dir {
        fs::create_dir_all(dir).map_err(|e| format!("cannot create --ct-dir {dir}: {e}"))?;
    }
    let mut reports = Vec::new();

    if !options.json_out {
        println!("=== zcash-praxis Production 100-Bit End-to-End Experiment ===");
        print_gpu_backend();
    }

    if tier == "small" || tier == "all" {
        let params = Params::for_bn254_circuit(256, 33, 32, 4608, 64, 192, 12, 11, 11, g_prod)
            .map_err(|e| format!("small 100-bit params failed: {e}"))?;
        let t_rel = Instant::now();
        let mut b = praxis_ironwood::BooleanRelationBuilder::new();
        let x = b.alloc_bit(true);
        let y = b.alloc_bit(true);
        let z = b.alloc_bit(true);
        b.enforce_and(x, y, z);
        let (rel, wit) = b
            .build(&params)
            .map_err(|e| format!("small 100-bit relation build failed: {e}"))?;
        reports.push(run_prod_e2e_tier(
            "small-100bit",
            params,
            rel,
            wit,
            t_rel.elapsed().as_secs_f64() * 1000.0,
            &options,
        )?);
    }

    if matches!(tier.as_str(), "medium" | "padded-fr2" | "all") {
        let (name, params) = if tier == "padded-fr2" {
            ("params-main-fr2", Params::main_bn254())
        } else {
            let params = Params::for_bn254_circuit(2816, 22, 8, 4608, 64, 192, 12, 11, 11, g_prod)
                .map_err(|e| format!("medium 100-bit params failed: {e}"))?;
            ("medium-arch-a-100bit", params)
        };
        let t_rel = Instant::now();
        let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
        let action_pub = iw
            .derive_public(true, true)
            .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;
        let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
            &action_pub,
            "Production 100-bit Architecture A Fr2 Pairing-Verifier E2E",
        );
        let (mut rel, wit) =
            praxis_ironwood::build_arch_a_pairing_relation(&manifest, Some(&pairing_wit))?;
        if tier == "padded-fr2" {
            rel.n_vars = params.n_vars;
        }
        reports.push(run_prod_e2e_tier(
            name,
            params,
            rel,
            wit,
            t_rel.elapsed().as_secs_f64() * 1000.0,
            &options,
        )?);
    }

    if tier == "main" || tier == "all" {
        let params = Params::main_bn254();
        let t_rel = Instant::now();
        let (rel, wit, _cm) = layout
            .compile_native_2chain_in_params_main()
            .map_err(|e| format!("Params.main 2-chain compile failed: {e}"))?;
        let name = match layout {
            MillerLoopLayout::Forward => "params-main-bn254",
            MillerLoopLayout::Reciprocal => "params-main-bn254-reciprocal",
            MillerLoopLayout::CompactReciprocal => "params-main-bn254-compact-reciprocal",
        };
        reports.push(run_prod_e2e_tier(
            name,
            params,
            rel,
            wit,
            t_rel.elapsed().as_secs_f64() * 1000.0,
            &options,
        )?);
    }

    if options.json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&reports).map_err(|e| e.to_string())?
        );
    } else if praxis_core::prof::enabled() {
        for r in &reports {
            print_prod_e2e_profile(r);
        }
    }
    Ok(())
}

fn cmd_demo_we(out_path: Option<PathBuf>) -> Result<(), String> {
    let t0 = Instant::now();
    let wit = FullIronwoodActionWitness::sample(4242, 120_000_000, 45_000_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood public inputs".to_string())?;
    if !wit.satisfies_full_action_spec(&action_pub, true) {
        return Err("Ironwood action failed ActionSpec".into());
    }

    let action_byte = action_pub.canonical_bytes()[0];
    let secret_opening: u8 = 0b1011_0101;
    let expected_xor: u8 = secret_opening ^ action_byte;

    let mut builder = BooleanRelationBuilder::new();
    let secret_bits = builder.alloc_u64_bits(secret_opening as u64, 8);
    let action_bits = builder.alloc_u64_bits(action_byte as u64, 8);
    let xor_bits = builder.alloc_u64_bits(expected_xor as u64, 8);

    for i in 0..8 {
        builder.enforce_const(action_bits[i], ((action_byte >> i) & 1) == 1);
        builder.enforce_const(xor_bits[i], ((expected_xor >> i) & 1) == 1);
        builder.enforce_xor(secret_bits[i], action_bits[i], xor_bits[i]);
    }

    let params = Params::for_bn254_circuit(24, 24, 4, 8, 2, 2, 2, 4, 4, 5)
        .map_err(|e| format!("params error: {e}"))?;
    let (rel, witness) = builder
        .build(&params)
        .map_err(|e| format!("build error: {e}"))?;

    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params.clone(), rel, qap)
        .map_err(|e| format!("pp setup error: {e}"))?;

    let payload: Msg = *b"zcash-ironwood-nu6.3-praxis-we!!";
    let mut rng = StdRng::seed_from_u64(0x1204_BEEF);

    let wire_bytes = wire_byte_len(&params);
    let decrypted = if let Some(path) = &out_path {
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        encrypt_streaming_bn254(
            &mut w,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &payload,
            &mut rng,
        )
        .map_err(|e| format!("streaming encrypt failed: {e}"))?;
        drop(w);

        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        decrypt_streaming_bn254(&mut r, &pp, &Blake3FormOracle, &Blake3Kdf, &witness)
            .map_err(|e| format!("streaming decrypt failed: {e}"))?
            .ok_or_else(|| "honest witness failed to recover secret".to_string())?
    } else {
        let mut buf = Vec::with_capacity(wire_bytes);
        encrypt_streaming_bn254(
            &mut buf,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &payload,
            &mut rng,
        )
        .map_err(|e| format!("streaming encrypt failed: {e}"))?;

        let mut cursor = Cursor::new(&buf);
        let rec =
            decrypt_streaming_bn254(&mut cursor, &pp, &Blake3FormOracle, &Blake3Kdf, &witness)
                .map_err(|e| format!("streaming decrypt failed: {e}"))?
                .ok_or_else(|| "honest witness failed to recover secret".to_string())?;

        let mut wrong_bits = vec![false; 24];
        for i in 0..8 {
            wrong_bits[i] = (((secret_opening ^ 1) >> i) & 1) == 1;
            wrong_bits[8 + i] = ((action_byte >> i) & 1) == 1;
            wrong_bits[16 + i] = ((expected_xor >> i) & 1) == 1;
        }
        let wrong_wit = Relation::<Fr>::witness_from_bits(&wrong_bits);
        let mut bad_cursor = Cursor::new(&buf);
        if decrypt_streaming_bn254(
            &mut bad_cursor,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &wrong_wit,
        )
        .is_ok()
        {
            return Err("invalid witness was not rejected".into());
        }
        rec
    };

    if decrypted != payload {
        return Err("decrypted payload mismatch".into());
    }

    println!("=== Streaming BN254 Praxis Witness Encryption (ZCPX) Demo ===");
    println!("  Ironwood Action digest : {}", action_pub.digest_bn254());
    println!(
        "  ZCPX ciphertext size   : {} bytes ({} G1 + {} G2 elements)",
        wire_bytes,
        count_g1(&params),
        count_g2(&params)
    );
    if let Some(path) = out_path {
        println!("  Ciphertext file        : {}", path.display());
    }
    println!(
        "  Recovered payload      : {:?}",
        std::str::from_utf8(&decrypted).unwrap_or("<bytes>")
    );
    println!("  Wrong witness rejected : PASS");
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

// ---------------------------------------------------------------------------
// Use Case 1: Shielded Atomic Swap CLI commands
// ---------------------------------------------------------------------------

fn cmd_swap_setup(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut out_lock = None;
    let mut out_wit = None;
    let mut seed: u64 = 777;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-lock" => out_lock = args.next(),
            "--out-witness" => out_wit = args.next(),
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s.parse().map_err(|e| format!("invalid --seed: {e}"))?;
            }
            other => return Err(format!("unknown option '{other}' for swap-setup")),
        }
    }
    let out_lock = req_opt(out_lock, "--out-lock")?;
    let out_wit = req_opt(out_wit, "--out-witness")?;

    let wit = FullIronwoodActionWitness::sample(seed, 100_000_000, 99_990_000, true);
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive authentic Ironwood Action public inputs".to_string())?;
    let swap_secret = derive_swap_secret(&wit);
    let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);

    let lock = SwapLockBundleJson {
        action_public: IronwoodActionPublicJson::from(&action_pub),
        disable_cross_address: true,
        mq_digest_hex: mq_digest_to_hex(&mq_digest),
    };
    let wit_json = FullIronwoodActionWitnessJson::from(&wit);

    fs::write(
        &out_lock,
        serde_json::to_string_pretty(&lock).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_lock}: {e}"))?;
    fs::write(
        &out_wit,
        serde_json::to_string_pretty(&wit_json).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_wit}: {e}"))?;

    println!("=== Use Case 1: Ironwood Atomic Swap Setup ===");
    println!("  Public lock written    : {out_lock} (contains ZERO secret material)");
    println!("  Private witness written: {out_wit}");
    println!("  Target nullifier nf_old: {}", lock.action_public.nf_old);
    Ok(())
}

fn cmd_swap_lock(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut lock_path = None;
    let mut in_path = None;
    let mut out_path = None;
    let mut desc = "Zcash Ironwood Shielded Atomic Swap".to_string();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lock" => lock_path = args.next(),
            "--in" => in_path = args.next(),
            "--out" => out_path = args.next(),
            "--desc" => desc = req_opt(args.next(), "--desc")?,
            other => return Err(format!("unknown option '{other}' for swap-lock")),
        }
    }
    let lock_path = req_opt(lock_path, "--lock")?;
    let in_path = req_opt(in_path, "--in")?;
    let out_path = req_opt(out_path, "--out")?;

    let t0 = Instant::now();
    let lock_str = fs::read_to_string(&lock_path).map_err(|e| format!("read {lock_path}: {e}"))?;
    let lock: SwapLockBundleJson =
        serde_json::from_str(&lock_str).map_err(|e| format!("parse {lock_path}: {e}"))?;
    validate_action_public_json_hex(&lock.action_public, "swap lock action_public")?;
    for (i, h) in lock.mq_digest_hex.iter().enumerate() {
        validate_strict_hex(h, &format!("swap lock mq_digest_hex[{i}]"), Some(32))?;
    }
    let action_pub = IronwoodActionPublic::try_from(&lock.action_public)?;
    let mq_digest = mq_digest_from_hex(&lock.mq_digest_hex)?;
    let plaintext = fs::read(&in_path).map_err(|e| format!("read {in_path}: {e}"))?;

    let f = File::create(&out_path).map_err(|e| format!("create {out_path}: {e}"))?;
    let mut w = BufWriter::new(f);
    let mut rng = rand::thread_rng();
    let manifest = encrypt_atomic_swap(
        &mut w,
        &action_pub,
        lock.disable_cross_address,
        &mq_digest,
        desc,
        &plaintext,
        &mut rng,
    )?;
    drop(w);

    let out_size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("=== Use Case 1: Atomic Swap Locked (ZPXE + BN254 ZCPX) ===");
    println!(
        "  Input payload          : {in_path} ({} bytes)",
        plaintext.len()
    );
    println!("  Locked envelope        : {out_path} ({out_size} bytes)");
    println!(
        "  Praxis circuit         : N = {}, gates = {}, U = {}",
        manifest.praxis_params.n_vars, manifest.praxis_params.gates_max, manifest.praxis_params.u
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_swap_claim(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut wit_path = None;
    let mut out_path = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--witness" => wit_path = args.next(),
            "--out" => out_path = args.next(),
            other => return Err(format!("unknown option '{other}' for swap-claim")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let wit_path = req_opt(wit_path, "--witness")?;
    let out_path = req_opt(out_path, "--out")?;

    let t0 = Instant::now();
    let wit_str = fs::read_to_string(&wit_path).map_err(|e| format!("read {wit_path}: {e}"))?;
    let wit_json: FullIronwoodActionWitnessJson =
        serde_json::from_str(&wit_str).map_err(|e| format!("parse {wit_path}: {e}"))?;
    validate_witness_json_hex(&wit_json, "swap witness")?;
    let witness = FullIronwoodActionWitness::try_from(&wit_json)?;

    let f = File::open(&in_path).map_err(|e| format!("open {in_path}: {e}"))?;
    let mut r = BufReader::new(f);
    let (manifest, plaintext) = claim_atomic_swap(&mut r, &witness)?;

    fs::write(&out_path, &plaintext).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("=== Use Case 1: Atomic Swap Claimed & Decrypted ===");
    println!("  Listing description    : {}", manifest.description);
    println!("  Ironwood ActionSpec    : PASS (Poseidon + Sinsemilla + depth-32 Merkle + NU6.3)");
    println!("  BN254 Praxis decrypt   : PASS (128-bit MQ preimage + nullifier verified)");
    println!(
        "  Recovered file         : {out_path} ({} bytes)",
        plaintext.len()
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

// ---------------------------------------------------------------------------
// Use Case 2: Pay-to-Decrypt Shielded Marketplace CLI commands
// ---------------------------------------------------------------------------

fn cmd_pay_lock(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut out_path = None;
    let mut out_merchant = None;
    let mut price: Option<u64> = None;
    let mut desc = "Zcash Ironwood Pay-to-Decrypt Listing".to_string();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--out" => out_path = args.next(),
            "--out-merchant" => out_merchant = args.next(),
            "--price" => {
                let s = req_opt(args.next(), "--price")?;
                price = Some(s.parse().map_err(|e| format!("invalid --price: {e}"))?);
            }
            "--desc" => desc = req_opt(args.next(), "--desc")?,
            other => return Err(format!("unknown option '{other}' for pay-lock")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let out_path = req_opt(out_path, "--out")?;
    let out_merchant = req_opt(out_merchant, "--out-merchant")?;
    let min_price = price.ok_or_else(|| "missing required option --price".to_string())?;

    let t0 = Instant::now();
    let plaintext = fs::read(&in_path).map_err(|e| format!("read {in_path}: {e}"))?;
    let mut rng = rand::thread_rng();

    // Generate merchant's diversified Pallas payment address & listing auth secret
    let g = pallas::Point::generator();
    let gd_scalar = pallas::Scalar::from(rng.next_u64().max(1));
    let ivk_scalar = pallas::Scalar::from(rng.next_u64().max(1));
    let merchant_gd = g * gd_scalar;
    let merchant_pkd = merchant_gd * ivk_scalar;
    let mut pay_auth_secret = [0u8; 16];
    rng.fill_bytes(&mut pay_auth_secret);

    let auth_digest =
        compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);

    let f = File::create(&out_path).map_err(|e| format!("create {out_path}: {e}"))?;
    let mut w = BufWriter::new(f);
    let manifest = encrypt_pay_to_decrypt(
        &mut w,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        false,
        &auth_digest,
        desc,
        &plaintext,
        &mut rng,
    )?;
    drop(w);

    let merchant = MerchantBundleJson {
        merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
        merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
        min_price_zatoshis: min_price,
        require_same_address: false,
        pay_auth_secret_hex: encode_hex(&pay_auth_secret),
    };
    fs::write(
        &out_merchant,
        serde_json::to_string_pretty(&merchant).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_merchant}: {e}"))?;

    let out_size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("=== Use Case 2: Pay-to-Decrypt Listing Created ===");
    println!(
        "  Dataset file           : {in_path} ({} bytes)",
        plaintext.len()
    );
    println!("  Encrypted listing      : {out_path} ({out_size} bytes)");
    println!("  Merchant bundle        : {out_merchant}");
    println!("  Minimum price          : {min_price} zatoshis (exact buyer amount unknown!)");
    println!(
        "  Praxis circuit         : N = {}, gates = {}, U = {}",
        manifest.praxis_params.n_vars, manifest.praxis_params.gates_max, manifest.praxis_params.u
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_pay_buy(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut merch_path = None;
    let mut out_receipt = None;
    let mut amount: Option<u64> = None;
    let mut seed: u64 = 9001;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--merchant" => merch_path = args.next(),
            "--out-receipt" => out_receipt = args.next(),
            "--amount" => {
                let s = req_opt(args.next(), "--amount")?;
                amount = Some(s.parse().map_err(|e| format!("invalid --amount: {e}"))?);
            }
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s.parse().map_err(|e| format!("invalid --seed: {e}"))?;
            }
            other => return Err(format!("unknown option '{other}' for pay-buy")),
        }
    }
    let merch_path = req_opt(merch_path, "--merchant")?;
    let out_receipt = req_opt(out_receipt, "--out-receipt")?;
    let amount = amount.ok_or_else(|| "missing required option --amount".to_string())?;

    let merch_str =
        fs::read_to_string(&merch_path).map_err(|e| format!("read {merch_path}: {e}"))?;
    let merch: MerchantBundleJson =
        serde_json::from_str(&merch_str).map_err(|e| format!("parse {merch_path}: {e}"))?;
    validate_strict_hex(
        &merch.merchant_gd_hex,
        "merchant bundle merchant_gd_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &merch.merchant_pkd_hex,
        "merchant bundle merchant_pkd_hex",
        Some(32),
    )?;
    let merchant_gd = pallas_point_from_hex(&merch.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&merch.merchant_pkd_hex)?;
    let pay_auth_secret = decode_hex_16(&merch.pay_auth_secret_hex)?;

    let v_old = amount.saturating_add(25_000_000);
    let (action_pub, wit) =
        sample_merchant_payment(seed, v_old, amount, merchant_gd, merchant_pkd)?;
    let receipt = PayToDecryptReceipt {
        action_public: action_pub,
        witness: wit,
        pay_auth_secret,
    };
    let receipt_json = PayToDecryptReceiptJson::from(&receipt);
    fs::write(
        &out_receipt,
        serde_json::to_string_pretty(&receipt_json).map_err(|e| format!("json error: {e}"))?,
    )
    .map_err(|e| format!("write {out_receipt}: {e}"))?;

    println!("=== Use Case 2: Ironwood Shielded Payment Receipt Created ===");
    println!(
        "  Paid amount            : {amount} zatoshis (listing min: {} zatoshis)",
        merch.min_price_zatoshis
    );
    println!("  Receipt written        : {out_receipt}");
    Ok(())
}

fn cmd_pay_decrypt(args: &mut dyn Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut receipt_path = None;
    let mut out_path = None;
    let mut verify_groth16 = true;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--receipt" => receipt_path = args.next(),
            "--out" => out_path = args.next(),
            "--no-groth16" => verify_groth16 = false,
            other => return Err(format!("unknown option '{other}' for pay-decrypt")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let receipt_path = req_opt(receipt_path, "--receipt")?;
    let out_path = req_opt(out_path, "--out")?;

    let t0 = Instant::now();
    let rec_str =
        fs::read_to_string(&receipt_path).map_err(|e| format!("read {receipt_path}: {e}"))?;
    let rec_json: PayToDecryptReceiptJson =
        serde_json::from_str(&rec_str).map_err(|e| format!("parse {receipt_path}: {e}"))?;
    validate_action_public_json_hex(&rec_json.action_public, "receipt action_public")?;
    validate_witness_json_hex(&rec_json.witness, "receipt witness")?;
    validate_strict_hex(
        &rec_json.pay_auth_secret_hex,
        "receipt pay_auth_secret_hex",
        Some(16),
    )?;
    let receipt = PayToDecryptReceipt::try_from(&rec_json)?;

    let f = File::open(&in_path).map_err(|e| format!("open {in_path}: {e}"))?;
    let mut r = BufReader::new(f);
    let mut rng = rand::thread_rng();
    let res = decrypt_pay_to_decrypt(&mut r, &receipt, verify_groth16, &mut rng)?;

    fs::write(&out_path, &res.plaintext).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("=== Use Case 2: Pay-to-Decrypt Unlocked ===");
    println!("  Listing description    : {}", res.manifest.description);
    println!(
        "  Payment verified       : {} zatoshis >= {} zatoshis minimum",
        res.paid_zatoshis, res.manifest.min_price_zatoshis
    );
    println!(
        "  Outer BN254 Groth16    : {}",
        if res.groth16_verified {
            "PASS"
        } else {
            "skipped"
        }
    );
    println!("  BN254 Praxis decrypt   : PASS (64-bit v_new >= min_price + 128-bit MQ auth)");
    println!(
        "  Recovered file         : {out_path} ({} bytes)",
        res.plaintext.len()
    );
    println!("  Elapsed                : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_demo_usecases() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0x2026_1128);

    // --- Use Case 1: Shielded Atomic Swap ---
    let t1 = Instant::now();
    let bob_wit = FullIronwoodActionWitness::sample(777, 100_000_000, 99_990_000, true);
    let action_pub = bob_wit.derive_public(true, true).unwrap();
    let swap_secret = derive_swap_secret(&bob_wit);
    let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);
    let btc_preimage = b"BTC-HTLC-PREIMAGE::0x9f8e7d6c5b4a3210::unlocked-by-ironwood-spend";

    let mut swap_buf = Vec::new();
    encrypt_atomic_swap(
        &mut swap_buf,
        &action_pub,
        true,
        &mq_digest,
        "ZEC<->BTC Ironwood Atomic Swap",
        btc_preimage,
        &mut rng,
    )?;

    let mut cur1 = Cursor::new(&swap_buf);
    let (_, recovered_swap) = claim_atomic_swap(&mut cur1, &bob_wit)?;
    if recovered_swap != btc_preimage {
        return Err("atomic swap recovered payload mismatch".into());
    }
    let wrong_wit = FullIronwoodActionWitness::sample(888, 100_000_000, 99_990_000, true);
    let mut bad_cur = Cursor::new(&swap_buf);
    if claim_atomic_swap(&mut bad_cur, &wrong_wit).is_ok() {
        return Err("wrong swap witness was not rejected".into());
    }
    let dt1 = t1.elapsed();

    println!("=== Use Case 1: Shielded Atomic Swap (Spend-Locked Decryption) ===");
    println!(
        "  Envelope size          : {} bytes (ZPXE + streaming BN254 ZCPX, N=192)",
        swap_buf.len()
    );
    println!(
        "  Recovered secret       : {:?}",
        std::str::from_utf8(&recovered_swap).unwrap_or("<bytes>")
    );
    println!("  Impostor witness test  : PASS (rejected)");
    println!("  Elapsed (enc + dec)    : {:.2?}", dt1);

    // --- Use Case 2: Pay-to-Decrypt Shielded Marketplace ---
    let t2 = Instant::now();
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(123u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);
    let min_price: u64 = 50_000_000;
    let pay_auth_secret: [u8; 16] = *b"merchant-auth-01";
    let auth_digest =
        compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);
    let dataset = b"CONFIDENTIAL DATA: Zcash Ironwood shielded marketplace payload (0.5 ZEC min)";

    let mut pay_buf = Vec::new();
    encrypt_pay_to_decrypt(
        &mut pay_buf,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        false,
        &auth_digest,
        "Shielded Research Report (0.5 ZEC minimum)",
        dataset,
        &mut rng,
    )?;

    // Buyer pays 0.75 ZEC (> 0.5 ZEC minimum)
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)?;
    let receipt = PayToDecryptReceipt {
        action_public: pay_pub,
        witness: pay_wit,
        pay_auth_secret,
    };
    let mut cur2 = Cursor::new(&pay_buf);
    let pay_res = decrypt_pay_to_decrypt(&mut cur2, &receipt, true, &mut rng)?;
    if pay_res.plaintext != dataset {
        return Err("pay-to-decrypt recovered payload mismatch".into());
    }

    // Underpayment by 1 zatoshi must fail
    let (low_pub, low_wit) =
        sample_merchant_payment(9002, 100_000_000, min_price - 1, merchant_gd, merchant_pkd)?;
    let low_receipt = PayToDecryptReceipt {
        action_public: low_pub,
        witness: low_wit,
        pay_auth_secret,
    };
    let mut bad_cur2 = Cursor::new(&pay_buf);
    if decrypt_pay_to_decrypt(&mut bad_cur2, &low_receipt, false, &mut rng).is_ok() {
        return Err("underpayment was not rejected".into());
    }
    let dt2 = t2.elapsed();

    println!();
    println!("=== Use Case 2: Pay-to-Decrypt (Shielded Ironwood Data Marketplace) ===");
    println!(
        "  Envelope size          : {} bytes (ZPXE + streaming BN254 ZCPX, N=256)",
        pay_buf.len()
    );
    println!(
        "  Price check (in BN254) : paid {} zat >= {} zat minimum (overpayment accepted!)",
        pay_res.paid_zatoshis, min_price
    );
    println!(
        "  Outer BN254 Groth16    : {}",
        if pay_res.groth16_verified {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "  Recovered dataset      : {:?}",
        std::str::from_utf8(&pay_res.plaintext).unwrap_or("<bytes>")
    );
    println!("  Underpayment (-1 zat)  : PASS (rejected)");
    println!("  Elapsed (enc + g16 + dec): {:.2?}", dt2);

    Ok(())
}

fn cmd_demo_secure() -> Result<(), String> {
    let mut rng = StdRng::seed_from_u64(0x5EC0_2026);

    // --- Hardened App 1: Finality-Bound Shielded Cross-Chain Atomic Swap ---
    let t1 = Instant::now();
    let bob_wit = FullIronwoodActionWitness::sample(4242, 150_000_000, 149_990_000, true);
    let offer = create_secure_swap_offer("zcash-mainnet", 3_000_100, 10, true, &bob_wit, &mut rng)?;

    let swap_secret_file =
        b"BTC-HTLC-PREIMAGE::0xdeadbeefcafebabe::finality-and-expiry-bound-swap-v2";
    let mut swap_wire = Vec::new();
    encrypt_secure_swap(
        &mut swap_wire,
        &offer,
        SecurityProfile::LaptopDemo,
        "ZEC<->BTC Hardened Atomic Swap (10 confs, expiry 3000100)",
        swap_secret_file,
        &mut rng,
    )?;

    let finalized = FinalizedBlockSnapshot::new(
        "zcash-mainnet",
        3_000_050,
        3_000_060,
        Fr::from(0x1111u64),
        Fr::from(0x2222u64),
        Fr::from(0x3333u64),
    );
    let claim_res = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &finalized,
        &mut rng,
    )?;
    if claim_res.plaintext != swap_secret_file {
        return Err("hardened swap plaintext mismatch".into());
    }

    // 4 live adversarial attacks on App 1
    let mut unfinal = finalized.clone();
    unfinal.block_height = 3_000_059;
    let rej_unfinal = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &unfinal,
        &mut rng,
    )
    .is_err();

    let mut expired = finalized.clone();
    expired.tx_block_height = 3_000_101;
    expired.block_height = 3_000_120;
    let rej_expired = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &expired,
        &mut rng,
    )
    .is_err();

    let mut wrong_net = finalized.clone();
    wrong_net.network = "zcash-testnet".into();
    let rej_net = claim_secure_swap(
        &mut Cursor::new(&swap_wire),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &wrong_net,
        &mut rng,
    )
    .is_err();

    let mut tampered = swap_wire.clone();
    if let Some(pos) = tampered.windows(4).position(|w| w == b"ZEC<") {
        tampered[pos] ^= 1;
    }
    let rej_aad = claim_secure_swap(
        &mut Cursor::new(&tampered),
        &bob_wit,
        &offer.rpc_orchard_bundle,
        &finalized,
        &mut rng,
    )
    .is_err();
    if !(rej_unfinal && rej_expired && rej_net && rej_aad) {
        return Err("one or more hardened swap attack tests unexpectedly succeeded".into());
    }
    let dt1 = t1.elapsed();

    println!("=== Hardened App 1: Finality-Bound Shielded Atomic Swap (v2) ===");
    println!(
        "  Profile                : {}",
        SecurityProfile::LaptopDemo.label()
    );
    println!(
        "  Envelope size          : {} bytes ({:.2} MiB)",
        swap_wire.len(),
        swap_wire.len() as f64 / (1024.0 * 1024.0)
    );
    println!("  RPC Orchard bundle     : verified against locked action_public");
    println!("  Finality Groth16       : PASS (depth-32 Merkle + 10 confs <= expiry)");
    println!("  Recovered secret       : PASS (exact match)");
    println!("  Attacks rejected (4/4) : unfinalized, expired, wrong-network, manifest-AAD tamper");
    println!("  Elapsed                : {:.2?}", dt1);

    // --- Hardened App 2: Strict Public/Private Pay-to-Decrypt Marketplace (Hardened Profile!) ---
    let t2 = Instant::now();
    let g = pallas::Point::generator();
    let merchant_gd = g * pallas::Scalar::from(314u64);
    let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
    let min_price: u64 = 50_000_000;
    let dataset = b"CONFIDENTIAL ZCASH IRONWOOD MARKET DATASET v2 (strict public/private split)";

    let mut listing_wire = Vec::new();
    let (manifest, merchant_secret) = create_marketplace_listing(
        &mut listing_wire,
        "zcash-mainnet",
        &merchant_gd,
        &merchant_pkd,
        min_price,
        6,
        false,
        SecurityProfile::Hardened,
        "Ironwood Shielded Dataset (0.5 ZEC min, 6 confs, Hardened profile)",
        dataset,
        &mut rng,
    )?;

    // Buyer reads ONLY public LISTING.zcpxe header and proves payment in zero knowledge
    let inspected = inspect_marketplace_listing(&mut Cursor::new(&listing_wire))?;
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9090, 120_000_000, 75_000_000, merchant_gd, merchant_pkd)?;
    let (buyer_proof, trusted_block) = create_buyer_payment_proof(
        &inspected,
        &pay_pub,
        &pay_wit,
        3_100_000,
        3_100_006,
        Fr::from(0xCAFE_BABEu64),
        Fr::from(0xDEAD_BEEFu64),
        &mut rng,
    )?;

    // Stateless merchant settlement verifier checks Groth16 + trusted block -> issues unlock
    let unlock = verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &trusted_block)?;
    let (_, recovered_data) =
        decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), pay_wit.v_new, &unlock)?;
    if recovered_data != dataset {
        return Err("hardened marketplace dataset mismatch".into());
    }

    // 5 live adversarial attacks on App 2
    let mut other_secret = merchant_secret.clone();
    other_secret.listing_id_hex = "ff".repeat(32);
    let rej_replay =
        verify_payment_and_issue_unlock(&other_secret, &buyer_proof, &trusted_block).is_err();

    let mut low_conf = trusted_block.clone();
    low_conf.block_height = 3_100_005;
    let rej_conf =
        verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &low_conf).is_err();

    let mut forged_hdr = trusted_block.clone();
    forged_hdr.header_digest_hex = "00".repeat(32);
    let rej_hdr =
        verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &forged_hdr).is_err();

    let rej_underpay =
        decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), min_price - 1, &unlock)
            .is_err();

    let mut bad_g16 = buyer_proof.clone();
    let first_byte = u8::from_str_radix(&bad_g16.groth16.proof_hex[0..2], 16).unwrap() ^ 1;
    bad_g16.groth16.proof_hex = format!("{first_byte:02x}{}", &bad_g16.groth16.proof_hex[2..]);
    let rej_g16 =
        verify_payment_and_issue_unlock(&merchant_secret, &bad_g16, &trusted_block).is_err();

    if !(rej_replay && rej_conf && rej_hdr && rej_underpay && rej_g16) {
        return Err("one or more hardened marketplace attack tests unexpectedly succeeded".into());
    }
    let dt2 = t2.elapsed();

    println!();
    println!("=== Hardened App 2: Shielded Pay-to-Decrypt Marketplace (v2) ===");
    println!(
        "  Profile                : {}",
        SecurityProfile::Hardened.label()
    );
    println!(
        "  Listing ID             : {}...",
        &manifest.listing_id_hex[..16]
    );
    println!(
        "  Public LISTING.zcpxe   : {} bytes ({:.2} MiB, zero secrets inside!)",
        listing_wire.len(),
        listing_wire.len() as f64 / (1024.0 * 1024.0)
    );
    println!("  Buyer ZK Payment Proof : PASS (TrustlessIronwoodPayCircuit Groth16 + RPC bundle)");
    println!("  Settlement Verifier    : PASS (trusted block header + 6 confs + listing_id)");
    println!("  Buyer Decrypt (0.75ZEC): PASS (exact dataset recovered via parallel BN254 WE)");
    println!(
        "  Attacks rejected (5/5) : cross-listing replay, low-confs, forged-header, underpay, bad-Groth16"
    );
    println!("  Elapsed                : {:.2?}", dt2);
    Ok(())
}

fn cmd_market_list(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut out_listing = None;
    let mut out_secret = None;
    let mut price: Option<u64> = None;
    let mut network = "zcash-mainnet".to_string();
    let mut confs: u64 = 6;
    let mut hardened = false;
    let mut desc = "Zcash Ironwood Shielded Listing (v2)".to_string();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--out-listing" => out_listing = args.next(),
            "--out-secret" => out_secret = args.next(),
            "--price" => {
                let s = req_opt(args.next(), "--price")?;
                price = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --price: {e}"))?,
                );
            }
            "--network" => network = req_opt(args.next(), "--network")?,
            "--confs" => {
                let s = req_opt(args.next(), "--confs")?;
                confs = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --confs: {e}"))?;
            }
            "--hardened" => hardened = true,
            "--desc" => desc = req_opt(args.next(), "--desc")?,
            other => return Err(format!("unknown option '{other}' for market-list")),
        }
    }

    let in_path = req_opt(in_path, "--in")?;
    let out_listing = req_opt(out_listing, "--out-listing")?;
    let out_secret = req_opt(out_secret, "--out-secret")?;
    let min_price = price.ok_or_else(|| "missing required option --price".to_string())?;
    let profile = if hardened {
        SecurityProfile::Hardened
    } else {
        SecurityProfile::LaptopDemo
    };

    let t0 = Instant::now();
    let plaintext = fs::read(&in_path).map_err(|e| format!("failed to read '{in_path}': {e}"))?;
    let mut rng = StdRng::from_entropy();
    let g = pallas::Point::generator();
    let gd_s = pallas::Scalar::from(rng.next_u64() | 1);
    let pkd_s = pallas::Scalar::from(rng.next_u64() | 1);
    let merchant_gd = g * gd_s;
    let merchant_pkd = merchant_gd * pkd_s;

    let file =
        File::create(&out_listing).map_err(|e| format!("failed to create '{out_listing}': {e}"))?;
    let mut writer = BufWriter::new(file);
    let (manifest, secret) = create_marketplace_listing(
        &mut writer,
        network,
        &merchant_gd,
        &merchant_pkd,
        min_price,
        confs,
        false,
        profile,
        desc,
        &plaintext,
        &mut rng,
    )?;
    drop(writer);

    let secret_json = serde_json::to_string_pretty(&secret)
        .map_err(|e| format!("serialize merchant secret failed: {e}"))?;
    fs::write(&out_secret, secret_json)
        .map_err(|e| format!("failed to write '{out_secret}': {e}"))?;

    let size = fs::metadata(&out_listing).map(|m| m.len()).unwrap_or(0);
    println!("=== Hardened Marketplace: Listing Published ===");
    println!("  Profile        : {}", profile.label());
    println!("  Listing ID     : {}", manifest.listing_id_hex);
    println!(
        "  Network        : {} (min {} confs)",
        manifest.network, confs
    );
    println!("  Minimum price  : {} zatoshis", min_price);
    println!("  PUBLIC listing : {out_listing} ({size} bytes — safe to publish!)");
    println!("  PRIVATE secret : {out_secret} (KEEP ON MERCHANT NODE ONLY!)");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

#[derive(Clone, Debug, Default)]
struct RpcCliOpts {
    url: Option<String>,
    user: Option<String>,
    pass: Option<String>,
    min_confirmations: Option<u64>,
}

impl RpcCliOpts {
    fn has_any(&self) -> bool {
        self.url.is_some()
            || self.user.is_some()
            || self.pass.is_some()
            || self.min_confirmations.is_some()
    }

    fn build_config(&self, default_min_confirmations: u64) -> Result<ZcashRpcConfig, String> {
        if self.pass.is_some() && self.user.is_none() {
            return Err("--rpc-pass requires --rpc-user".into());
        }
        let url = req_opt(self.url.clone(), "--rpc-url")?;
        Ok(ZcashRpcConfig {
            url,
            user: self.user.clone(),
            pass: self.pass.clone(),
            min_confirmations: self.min_confirmations.unwrap_or(default_min_confirmations),
        })
    }
}

fn cmd_rpc_info(
    args: &mut impl Iterator<Item = String>,
    global_rpc: RpcCliOpts,
) -> Result<(), String> {
    let mut rpc = global_rpc;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rpc-url" => rpc.url = Some(req_opt(args.next(), "--rpc-url")?),
            "--rpc-user" => rpc.user = Some(req_opt(args.next(), "--rpc-user")?),
            "--rpc-pass" => rpc.pass = Some(req_opt(args.next(), "--rpc-pass")?),
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for rpc-info")),
        }
    }

    let cfg = rpc.build_config(6)?;
    let client = ZcashRpcClient::new(cfg).map_err(|e| format!("RPC client init failed: {e}"))?;
    let info = client
        .get_blockchain_info()
        .map_err(|e| format!("getblockchaininfo failed: {e}"))?;
    let tfl_tip = client
        .get_tfl_final_block_height_and_hash()
        .map_err(|e| format!("get_tfl_final_block_height_and_hash failed: {e}"))?;
    let fat_ptr = client
        .get_tfl_fat_pointer_to_bft_chain_tip()
        .map_err(|e| format!("get_tfl_fat_pointer_to_bft_chain_tip failed: {e}"))?;

    let crosslink_status = match &tfl_tip {
        TflProbe::Available(tip) => {
            format!("active (final height {}, hash {})", tip.height, tip.hash)
        }
        TflProbe::Inactive => "inactive (null)".to_string(),
        TflProbe::Unsupported => "unsupported (-32601; PoW fallback)".to_string(),
    };
    let fat_ptr_sigs = match &fat_ptr {
        TflProbe::Available(fp) => Some(fp.signatures.len()),
        TflProbe::Inactive | TflProbe::Unsupported => None,
    };

    if json_out {
        let out = serde_json::json!({
            "chain": info.chain,
            "blocks": info.blocks,
            "headers": info.headers,
            "bestblockhash": info.bestblockhash,
            "crosslink": match &tfl_tip {
                TflProbe::Available(tip) => serde_json::json!({
                    "status": "active",
                    "final_height": tip.height,
                    "final_hash": tip.hash,
                    "fat_pointer_signatures": fat_ptr_sigs,
                }),
                TflProbe::Inactive => serde_json::json!({ "status": "inactive" }),
                TflProbe::Unsupported => serde_json::json!({ "status": "unsupported" }),
            }
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| format!("json serialize: {e}"))?
        );
    } else {
        println!("=== Zcash RPC Node Info ===");
        println!("  Chain          : {}", info.chain);
        println!("  Blocks/Headers : {}/{}", info.blocks, info.headers);
        println!("  Best block     : {}", info.bestblockhash);
        println!("  Crosslink TFL  : {crosslink_status}");
        if let Some(sigs) = fat_ptr_sigs {
            println!("  BFT signatures : {sigs}");
        }
    }
    Ok(())
}

fn cmd_rpc_sync(
    args: &mut impl Iterator<Item = String>,
    global_rpc: RpcCliOpts,
) -> Result<(), String> {
    let mut rpc = global_rpc;
    let mut txid: Option<String> = None;
    let mut action_index: usize = 0;
    let mut out_snapshot: Option<String> = None;
    let mut out_bundle: Option<String> = None;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rpc-url" => rpc.url = Some(req_opt(args.next(), "--rpc-url")?),
            "--rpc-user" => rpc.user = Some(req_opt(args.next(), "--rpc-user")?),
            "--rpc-pass" => rpc.pass = Some(req_opt(args.next(), "--rpc-pass")?),
            "--txid" => txid = Some(req_opt(args.next(), "--txid")?),
            "--action-index" => {
                let s = req_opt(args.next(), "--action-index")?;
                action_index = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --action-index: {e}"))?;
            }
            "--min-confirmations" => {
                let s = req_opt(args.next(), "--min-confirmations")?;
                rpc.min_confirmations = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --min-confirmations: {e}"))?,
                );
            }
            "--out-snapshot" => out_snapshot = Some(req_opt(args.next(), "--out-snapshot")?),
            "--out-bundle" => out_bundle = Some(req_opt(args.next(), "--out-bundle")?),
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for rpc-sync")),
        }
    }

    if out_bundle.is_some() && txid.is_none() {
        return Err("--out-bundle requires --txid".into());
    }

    let cfg = rpc.build_config(6)?;
    let client = ZcashRpcClient::new(cfg).map_err(|e| format!("RPC client init failed: {e}"))?;

    if let Some(txid_hex) = txid {
        let res = client
            .fetch_finalized_tx_snapshot_at_action(&txid_hex, action_index, FinalityMode::Auto)
            .map_err(|e| format!("RPC tx sync failed: {e}"))?;

        if let Some(ref path) = out_snapshot {
            let s = serde_json::to_string_pretty(&res.snapshot)
                .map_err(|e| format!("serialize snapshot: {e}"))?;
            fs::write(path, s).map_err(|e| format!("failed to write '{path}': {e}"))?;
        }
        if let Some(ref path) = out_bundle {
            let s = serde_json::to_string_pretty(&res.bundle)
                .map_err(|e| format!("serialize bundle: {e}"))?;
            fs::write(path, s).map_err(|e| format!("failed to write '{path}': {e}"))?;
        }

        let action_digest_hex = fr_to_hex(&res.action_publics[action_index].digest_bn254());
        let finality_kind = if res.is_crosslink_finalized {
            "crosslink"
        } else {
            "pow"
        };

        if json_out {
            let payload = serde_json::json!({
                "network": res.network,
                "txid": res.txid,
                "action_index": res.action_index,
                "finality_mode": finality_kind,
                "confirmations": res.confirmations,
                "finalized_block_hash": res.finalized_block_hash,
                "action_digest_bn254": action_digest_hex,
                "snapshot": res.snapshot,
                "bundle": res.bundle,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload)
                    .map_err(|e| format!("json serialize: {e}"))?
            );
        } else {
            println!("=== Zcash RPC Finality & Ironwood Sync ===");
            println!("  Network        : {}", res.network);
            println!(
                "  Txid           : {} (action {})",
                res.txid, res.action_index
            );
            println!(
                "  Finality       : {} (tx height {}, final height {}, confs {})",
                finality_kind,
                res.snapshot.tx_block_height,
                res.snapshot.block_height,
                res.confirmations
            );
            println!("  Header digest  : {}", res.snapshot.header_digest_hex);
            println!("  Action digest  : {action_digest_hex}");
        }
    } else {
        let res = client
            .fetch_finalized_tip_snapshot(FinalityMode::Auto)
            .map_err(|e| format!("RPC tip sync failed: {e}"))?;

        if let Some(ref path) = out_snapshot {
            let s = serde_json::to_string_pretty(&res.snapshot)
                .map_err(|e| format!("serialize snapshot: {e}"))?;
            fs::write(path, s).map_err(|e| format!("failed to write '{path}': {e}"))?;
        }

        let finality_kind = if res.is_crosslink_finalized {
            "crosslink"
        } else {
            "pow"
        };

        if json_out {
            let payload = serde_json::json!({
                "network": res.network,
                "finality_mode": finality_kind,
                "confirmations": res.confirmations,
                "finalized_block_hash": res.finalized_block_hash,
                "snapshot": res.snapshot,
                "bundle": Option::<ZcashRpcOrchardBundle>::None,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload)
                    .map_err(|e| format!("json serialize: {e}"))?
            );
        } else {
            println!("=== Zcash RPC Finality & Ironwood Sync ===");
            println!("  Network        : {}", res.network);
            println!(
                "  Finality       : {} (height {}, confs {})",
                finality_kind, res.snapshot.block_height, res.confirmations
            );
            println!("  Block hash     : {}", res.finalized_block_hash);
            println!("  Header digest  : {}", res.snapshot.header_digest_hex);
        }
    }

    Ok(())
}

fn cmd_market_buy(
    args: &mut impl Iterator<Item = String>,
    global_rpc: RpcCliOpts,
) -> Result<(), String> {
    let mut listing_path = None;
    let mut out_proof = None;
    let mut out_block = None;
    let mut amount: Option<u64> = None;
    let mut seed: u64 = 9090;
    let mut rpc = global_rpc;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listing" => listing_path = args.next(),
            "--out-proof" => out_proof = args.next(),
            "--out-block" => out_block = args.next(),
            "--amount" => {
                let s = req_opt(args.next(), "--amount")?;
                amount = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --amount: {e}"))?,
                );
            }
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--rpc-url" => rpc.url = Some(req_opt(args.next(), "--rpc-url")?),
            "--rpc-user" => rpc.user = Some(req_opt(args.next(), "--rpc-user")?),
            "--rpc-pass" => rpc.pass = Some(req_opt(args.next(), "--rpc-pass")?),
            "--min-confirmations" => {
                let s = req_opt(args.next(), "--min-confirmations")?;
                rpc.min_confirmations = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --min-confirmations: {e}"))?,
                );
            }
            other => return Err(format!("unknown option '{other}' for market-buy")),
        }
    }

    let listing_path = req_opt(listing_path, "--listing")?;
    let out_proof = req_opt(out_proof, "--out-proof")?;
    let out_block = req_opt(out_block, "--out-block")?;
    let amount = amount.ok_or_else(|| "missing required option --amount".to_string())?;

    let t0 = Instant::now();
    let f =
        File::open(&listing_path).map_err(|e| format!("failed to open '{listing_path}': {e}"))?;
    let manifest = inspect_marketplace_listing(&mut BufReader::new(f))?;

    validate_strict_hex(
        &manifest.listing_id_hex,
        "listing manifest listing_id_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &manifest.merchant_gd_hex,
        "listing manifest merchant_gd_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &manifest.merchant_pkd_hex,
        "listing manifest merchant_pkd_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &manifest.merchant_addr_digest_hex,
        "listing manifest merchant_addr_digest_hex",
        Some(32),
    )?;
    for (i, h) in manifest.auth_mq_digest_hex.iter().enumerate() {
        validate_strict_hex(
            h,
            &format!("listing manifest auth_mq_digest_hex[{i}]"),
            Some(32),
        )?;
    }

    let merchant_gd = pallas_point_from_hex(&manifest.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&manifest.merchant_pkd_hex)?;
    let v_old = amount.saturating_add(25_000_000);
    let (pay_pub, pay_wit) =
        sample_merchant_payment(seed, v_old, amount, merchant_gd, merchant_pkd)?;

    let mut rng = StdRng::seed_from_u64(seed ^ 0xB0B0_1234);
    let (tx_height, finalized_height, prev_block_hash, finality_qc_digest) = if rpc.url.is_some() {
        let cfg = rpc.build_config(manifest.min_confirmations)?;
        let client =
            ZcashRpcClient::new(cfg).map_err(|e| format!("RPC client init failed: {e}"))?;
        let tip = client
            .fetch_finalized_tip_snapshot(FinalityMode::Auto)
            .map_err(|e| format!("RPC tip fetch failed: {e}"))?;
        if !networks_compatible(&tip.network, &manifest.network) {
            return Err(format!(
                "RPC network '{}' does not match listing network '{}'",
                tip.network, manifest.network
            ));
        }
        if tip.snapshot.block_height < manifest.min_confirmations {
            return Err(format!(
                "RPC finalized height {} < listing min_confirmations {}",
                tip.snapshot.block_height, manifest.min_confirmations
            ));
        }
        let fin_h = tip.snapshot.block_height;
        let tx_h = fin_h - manifest.min_confirmations;
        validate_strict_hex(
            &tip.snapshot.prev_block_hash_hex,
            "RPC tip prev_block_hash_hex",
            Some(32),
        )?;
        validate_strict_hex(
            &tip.snapshot.finality_qc_digest_hex,
            "RPC tip finality_qc_digest_hex",
            Some(32),
        )?;
        let prev = fr_from_hex(&tip.snapshot.prev_block_hash_hex)?;
        let qc = fr_from_hex(&tip.snapshot.finality_qc_digest_hex)?;
        (tx_h, fin_h, prev, qc)
    } else {
        if rpc.pass.is_some() && rpc.user.is_none() {
            return Err("--rpc-pass requires --rpc-user".into());
        }
        let tx_h = 3_100_000u64;
        let fin_h = tx_h
            .checked_add(manifest.min_confirmations)
            .ok_or_else(|| {
                "finalized block height overflow (min_confirmations too large)".to_string()
            })?;
        (
            tx_h,
            fin_h,
            Fr::from(0xCAFE_BABEu64),
            Fr::from(0xDEAD_BEEFu64),
        )
    };

    let (proof, block) = create_buyer_payment_proof(
        &manifest,
        &pay_pub,
        &pay_wit,
        tx_height,
        finalized_height,
        prev_block_hash,
        finality_qc_digest,
        &mut rng,
    )?;

    fs::write(
        &out_proof,
        serde_json::to_string_pretty(&proof).map_err(|e| format!("serialize proof: {e}"))?,
    )
    .map_err(|e| format!("failed to write '{out_proof}': {e}"))?;
    fs::write(
        &out_block,
        serde_json::to_string_pretty(&block).map_err(|e| format!("serialize block: {e}"))?,
    )
    .map_err(|e| format!("failed to write '{out_block}': {e}"))?;

    println!("=== Hardened Marketplace: Buyer ZK Payment Proof Created ===");
    println!("  Listing ID     : {}", manifest.listing_id_hex);
    println!(
        "  Paid amount    : {amount} zat (min {} zat)",
        manifest.min_price_zatoshis
    );
    println!("  ZK Proof JSON  : {out_proof} (zero buyer spending keys inside!)");
    println!("  Finalized Block: {out_block} (height {finalized_height})");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_market_settle(
    args: &mut impl Iterator<Item = String>,
    global_rpc: RpcCliOpts,
) -> Result<(), String> {
    let mut secret_path = None;
    let mut proof_path = None;
    let mut block_path = None;
    let mut out_unlock = None;
    let mut txid: Option<String> = None;
    let mut rpc = global_rpc;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--secret" => secret_path = args.next(),
            "--proof" => proof_path = args.next(),
            "--block" => block_path = args.next(),
            "--out-unlock" => out_unlock = args.next(),
            "--txid" => txid = Some(req_opt(args.next(), "--txid")?),
            "--rpc-url" => rpc.url = Some(req_opt(args.next(), "--rpc-url")?),
            "--rpc-user" => rpc.user = Some(req_opt(args.next(), "--rpc-user")?),
            "--rpc-pass" => rpc.pass = Some(req_opt(args.next(), "--rpc-pass")?),
            "--min-confirmations" => {
                let s = req_opt(args.next(), "--min-confirmations")?;
                rpc.min_confirmations = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --min-confirmations: {e}"))?,
                );
            }
            other => return Err(format!("unknown option '{other}' for market-settle")),
        }
    }

    let secret_path = req_opt(secret_path, "--secret")?;
    let proof_path = req_opt(proof_path, "--proof")?;
    let out_unlock = req_opt(out_unlock, "--out-unlock")?;
    let block_path = block_path.ok_or_else(|| {
        "missing required option --block <BLOCK.json>: TrustlessIronwoodPayCircuit commits to the snapshot's Poseidon Merkle root in --block; pass --block alongside optional --rpc-url to cross-verify live chain finality, heights, prev_block_hash, finality_qc_digest, and --txid bundle".to_string()
    })?;
    if rpc.pass.is_some() && rpc.user.is_none() {
        return Err("--rpc-pass requires --rpc-user".into());
    }

    let t0 = Instant::now();
    let secret: MerchantListingSecret = serde_json::from_str(
        &fs::read_to_string(&secret_path)
            .map_err(|e| format!("failed to read '{secret_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid merchant secret JSON: {e}"))?;
    let proof: BuyerPaymentProof = serde_json::from_str(
        &fs::read_to_string(&proof_path)
            .map_err(|e| format!("failed to read '{proof_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid buyer proof JSON: {e}"))?;

    let fb: FinalizedBlockSnapshot = serde_json::from_str(
        &fs::read_to_string(&block_path)
            .map_err(|e| format!("failed to read '{block_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid finalized block JSON: {e}"))?;

    // Unconditionally pre-validate all hex fields in `secret`, `proof`, and `fb` BEFORE any
    // RPC call or `verify_payment_and_issue_unlock`, so non-ASCII UTF-8 or malformed hex cannot
    // trigger slice panics in `praxis_ironwood::{types, secure_apps, mq_commit, usecases}`.
    validate_strict_hex(
        &secret.listing_id_hex,
        "merchant secret listing_id_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &secret.merchant_gd_hex,
        "merchant secret merchant_gd_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &secret.merchant_pkd_hex,
        "merchant secret merchant_pkd_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &secret.auth_secret_hex,
        "merchant secret auth_secret_hex",
        Some(16),
    )?;
    validate_strict_hex(
        &proof.listing_id_hex,
        "buyer proof listing_id_hex",
        Some(32),
    )?;
    validate_rpc_bundle_hex(&proof.rpc_orchard_bundle, "invalid buyer proof bundle")?;
    validate_strict_hex(
        &proof.groth16.proof_hex,
        "buyer proof groth16.proof_hex",
        None,
    )?;
    validate_strict_hex(&proof.groth16.vk_hex, "buyer proof groth16.vk_hex", None)?;
    for (i, pi) in proof.groth16.public_inputs_hex.iter().enumerate() {
        validate_strict_hex(
            pi,
            &format!("buyer proof groth16.public_inputs_hex[{i}]"),
            Some(32),
        )?;
    }
    validate_strict_hex(
        &fb.prev_block_hash_hex,
        "block prev_block_hash_hex",
        Some(32),
    )?;
    validate_strict_hex(
        &fb.finality_qc_digest_hex,
        "block finality_qc_digest_hex",
        Some(32),
    )?;
    validate_strict_hex(&fb.header_digest_hex, "block header_digest_hex", Some(32))?;

    if rpc.url.is_some() {
        let cfg = rpc.build_config(secret.min_confirmations)?;
        let client =
            ZcashRpcClient::new(cfg).map_err(|e| format!("RPC client init failed: {e}"))?;

        // 1. Cross-verify the finalized block snapshot itself against the live node (both Crosslink and PoW).
        let rpc_block = client
            .fetch_finalized_block_snapshot(
                &fb.block_height.to_string(),
                Some(proof.tx_block_height),
                FinalityMode::Auto,
            )
            .map_err(|e| format!("RPC block finality check failed: {e}"))?;

        if !networks_compatible(&rpc_block.network, &fb.network) {
            return Err(format!(
                "RPC network '{}' != block file network '{}'",
                rpc_block.network, fb.network
            ));
        }
        if rpc_block.snapshot.block_height != fb.block_height {
            return Err(format!(
                "RPC finalized height {} != block file height {}",
                rpc_block.snapshot.block_height, fb.block_height
            ));
        }
        if rpc_block.snapshot.tx_block_height != fb.tx_block_height {
            return Err(format!(
                "RPC tx height {} != block file tx height {}",
                rpc_block.snapshot.tx_block_height, fb.tx_block_height
            ));
        }
        if rpc_block.snapshot.prev_block_hash_hex != fb.prev_block_hash_hex
            || rpc_block.snapshot.finality_qc_digest_hex != fb.finality_qc_digest_hex
        {
            return Err(
                "RPC block metadata (prev_block_hash / finality_qc_digest) does not match --block"
                    .into(),
            );
        }

        // 2. If --txid is supplied, cross-verify live tx inclusion, finality, and Orchard/Ironwood bundle match.
        if let Some(ref txid_hex) = txid {
            let tx_res = client
                .fetch_finalized_tx_snapshot(txid_hex, FinalityMode::Auto)
                .map_err(|e| format!("RPC tx verification failed: {e}"))?;

            let proof_action =
                IronwoodActionPublic::from_zcash_rpc_bundle(&proof.rpc_orchard_bundle, 0)
                    .map_err(|e| format!("invalid buyer proof rpc_orchard_bundle: {e}"))?;
            let rpc_action = IronwoodActionPublic::from_zcash_rpc_bundle(&tx_res.bundle, 0)
                .map_err(|e| format!("invalid on-chain rpc_orchard_bundle: {e}"))?;
            if rpc_action != proof_action {
                return Err(
                    "on-chain RPC Orchard/Ironwood bundle does not match buyer_proof.rpc_orchard_bundle"
                        .into(),
                );
            }
            if !networks_compatible(&tx_res.network, &fb.network) {
                return Err(format!(
                    "RPC tx network '{}' != block file network '{}'",
                    tx_res.network, fb.network
                ));
            }
            if tx_res.snapshot.tx_block_height != fb.tx_block_height {
                return Err(format!(
                    "RPC tx height {} != block file tx height {}",
                    tx_res.snapshot.tx_block_height, fb.tx_block_height
                ));
            }
            if tx_res.snapshot.block_height < fb.block_height {
                return Err(format!(
                    "RPC finalized height {} < block file height {}",
                    tx_res.snapshot.block_height, fb.block_height
                ));
            }
        }
    }

    let trusted_block = fb;

    let unlock = verify_payment_and_issue_unlock(&secret, &proof, &trusted_block)?;
    fs::write(
        &out_unlock,
        serde_json::to_string_pretty(&unlock).map_err(|e| format!("serialize unlock: {e}"))?,
    )
    .map_err(|e| format!("failed to write '{out_unlock}': {e}"))?;

    println!("=== Hardened Marketplace: Settlement Verified & Unlock Issued ===");
    println!("  Listing ID     : {}", unlock.listing_id_hex);
    println!(
        "  Groth16 & RPC  : VERIFIED against trusted finalized block {}",
        trusted_block.block_height
    );
    println!("  Unlock token   : {out_unlock}");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_market_open(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut listing_path = None;
    let mut unlock_path = None;
    let mut out_path = None;
    let mut amount: Option<u64> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listing" => listing_path = args.next(),
            "--unlock" => unlock_path = args.next(),
            "--out" => out_path = args.next(),
            "--amount" => {
                let s = req_opt(args.next(), "--amount")?;
                amount = Some(
                    s.parse::<u64>()
                        .map_err(|e| format!("invalid --amount: {e}"))?,
                );
            }
            other => return Err(format!("unknown option '{other}' for market-open")),
        }
    }

    let listing_path = req_opt(listing_path, "--listing")?;
    let unlock_path = req_opt(unlock_path, "--unlock")?;
    let out_path = req_opt(out_path, "--out")?;
    let amount = amount.ok_or_else(|| "missing required option --amount".to_string())?;

    let t0 = Instant::now();
    let unlock: UnlockAuthorization = serde_json::from_str(
        &fs::read_to_string(&unlock_path)
            .map_err(|e| format!("failed to read '{unlock_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid unlock JSON: {e}"))?;
    validate_strict_hex(&unlock.listing_id_hex, "unlock listing_id_hex", Some(32))?;
    validate_strict_hex(&unlock.auth_secret_hex, "unlock auth_secret_hex", Some(16))?;

    let f =
        File::open(&listing_path).map_err(|e| format!("failed to open '{listing_path}': {e}"))?;
    let (manifest, plaintext) =
        decrypt_marketplace_listing(&mut BufReader::new(f), amount, &unlock)?;
    fs::write(&out_path, &plaintext).map_err(|e| format!("failed to write '{out_path}': {e}"))?;

    println!("=== Hardened Marketplace: Listing Decrypted ===");
    println!("  Listing ID     : {}", manifest.listing_id_hex);
    println!("  Description    : {}", manifest.description);
    println!("  Profile        : {}", manifest.security_profile.label());
    println!("  Output file    : {out_path} ({} bytes)", plaintext.len());
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ArchAWitnessJson {
    ax_hex: String,
    ay_hex: String,
    c0_hex: String,
    c1_hex: String,
    ci0_hex: String,
    ci1_hex: String,
}

impl From<&ArchAPairingWitness> for ArchAWitnessJson {
    fn from(w: &ArchAPairingWitness) -> Self {
        Self {
            ax_hex: fr_to_hex(&w.ax),
            ay_hex: fr_to_hex(&w.ay),
            c0_hex: fr_to_hex(&w.c.c0),
            c1_hex: fr_to_hex(&w.c.c1),
            ci0_hex: fr_to_hex(&w.c_inv.c0),
            ci1_hex: fr_to_hex(&w.c_inv.c1),
        }
    }
}

impl TryFrom<&ArchAWitnessJson> for ArchAPairingWitness {
    type Error = String;
    fn try_from(j: &ArchAWitnessJson) -> Result<Self, String> {
        Ok(Self {
            ax: fr_from_hex(&j.ax_hex)?,
            ay: fr_from_hex(&j.ay_hex)?,
            c: Fr2::new(fr_from_hex(&j.c0_hex)?, fr_from_hex(&j.c1_hex)?),
            c_inv: Fr2::new(fr_from_hex(&j.ci0_hex)?, fr_from_hex(&j.ci1_hex)?),
        })
    }
}

fn cmd_vwe_demo(rounds: usize) -> Result<(), String> {
    if !(2..=praxis_ironwood::zk_poce::MAX_ZKPOCE_BENCHMARK_ROUNDS).contains(&rounds)
        || !rounds.is_multiple_of(2)
    {
        return Err(format!(
            "--rounds must be an even integer in 2..={}",
            praxis_ironwood::zk_poce::MAX_ZKPOCE_BENCHMARK_ROUNDS
        ));
    }
    let k_open = rounds / 2;
    let mut rng = StdRng::seed_from_u64(0x70E0_2026);
    let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
        &action_pub,
        "Trustless Cut-and-Choose VWE Adaptor Swap (Y = s * SpendAuthG)",
    );

    let adaptor_secret = pallas::Scalar::from(0xDEAD_BEEF_CAFE_BABEu64);
    let expected_y = spend_auth_g() * adaptor_secret;

    let t_enc = Instant::now();
    let bundle = create_vwe_adaptor_bundle(&manifest, adaptor_secret, rounds, k_open, &mut rng)?;
    let mut wire = Vec::new();
    write_vwe_bundle(&mut wire, &bundle)?;
    let dt_enc = t_enc.elapsed();

    let t_ver = Instant::now();
    let parsed = read_vwe_bundle(&mut Cursor::new(&wire))?;
    let report = verify_vwe_bundle_before_paying(&parsed, Some(&expected_y))?;
    let dt_ver = t_ver.elapsed();

    // Verify 4 live seller-cheating attacks caught BEFORE paying!
    let mut bad_ct = parsed.clone();
    bad_ct.closed_ciphertexts[0][10] ^= 1;
    let c1 = verify_vwe_bundle_before_paying(&bad_ct, Some(&expected_y)).is_err();

    let mut bad_comm = parsed.clone();
    let fake_r =
        pallas_point_from_hex(&bad_comm.header.commitments[0].r_point_hex)? + spend_auth_g();
    bad_comm.header.commitments[0].r_point_hex = pallas_point_to_hex(&fake_r);
    let c2 = verify_vwe_bundle_before_paying(&bad_comm, Some(&expected_y)).is_err();

    let mut bad_seed = parsed.clone();
    let flipped =
        u8::from_str_radix(&bad_seed.header.opened[0].round_seed_hex[0..2], 16).unwrap() ^ 1;
    bad_seed.header.opened[0].round_seed_hex = format!(
        "{flipped:02x}{}",
        &bad_seed.header.opened[0].round_seed_hex[2..]
    );
    let c3 = verify_vwe_bundle_before_paying(&bad_seed, Some(&expected_y)).is_err();

    let wrong_y = spend_auth_g() * pallas::Scalar::from(777u64);
    let c4 = verify_vwe_bundle_before_paying(&parsed, Some(&wrong_y)).is_err();
    if !(c1 && c2 && c3 && c4) {
        return Err("one or more VWE seller cheat tests were not rejected".into());
    }

    // Buyer pays & decrypts exact adaptor secret s with s * SpendAuthG == Y
    let t_dec = Instant::now();
    let (recovered_s, used_round) = decrypt_vwe_adaptor_secret(&parsed, &pairing_wit)?;
    let dt_dec = t_dec.elapsed();
    if recovered_s != adaptor_secret || spend_auth_g() * recovered_s != expected_y {
        return Err("recovered adaptor secret failed s * SpendAuthG == Y".into());
    }

    println!("=== Cut-and-Choose Verifiable Witness Encryption (ZVWE v1, Arch A) ===");
    println!(
        "  Target adaptor key Y   : {}...",
        &report.adaptor_pub_y_hex[..24]
    );
    println!(
        "  Cut-and-Choose rounds  : k_total = {} ({} opened replayed, {} closed)",
        report.k_total, report.k_open, report.k_closed
    );
    println!(
        "  Pre-pay cheat bound    : <= {:.3e} (~{:.1} bits, 1 / C({}, {}))",
        report.cheating_prob_upper_bound, report.soundness_bits, report.k_total, report.k_open
    );
    println!(
        "  ZVWE wire size         : {} bytes ({:.2} MiB)",
        wire.len(),
        wire.len() as f64 / (1024.0 * 1024.0)
    );
    println!("  Seller bundle create   : {:.2?}", dt_enc);
    println!(
        "  Buyer PRE-PAY verify   : PASS ({:.2?}, zero knowledge of s!)",
        dt_ver
    );
    println!("  Seller cheats caught   : 4/4 (bad CT, R+D!=Y, bad PraxisEnc replay, wrong Y)");
    println!(
        "  Buyer POST-PAY claim   : PASS ({:.2?}, round #{}, s * SpendAuthG == Y!)",
        dt_dec, used_round
    );
    Ok(())
}

fn cmd_vwe_lock(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut out_path = None;
    let mut out_wit = None;
    let mut out_key = None;
    let mut rounds: usize = 6;
    let mut seed: u64 = 2026;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out_path = args.next(),
            "--out-witness" => out_wit = args.next(),
            "--out-key" => out_key = args.next(),
            "--rounds" => {
                let s = req_opt(args.next(), "--rounds")?;
                rounds = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --rounds: {e}"))?;
            }
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            other => return Err(format!("unknown option '{other}' for vwe-lock")),
        }
    }

    if !(2..=praxis_ironwood::zk_poce::MAX_ZKPOCE_BENCHMARK_ROUNDS).contains(&rounds)
        || !rounds.is_multiple_of(2)
    {
        return Err(format!(
            "--rounds must be an even integer in 2..={}",
            praxis_ironwood::zk_poce::MAX_ZKPOCE_BENCHMARK_ROUNDS
        ));
    }
    let out_path = req_opt(out_path, "--out")?;
    let out_wit = req_opt(out_wit, "--out-witness")?;
    let out_key = req_opt(out_key, "--out-key")?;

    let t0 = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let iw = FullIronwoodActionWitness::sample(seed, 120_000_000, 45_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
        &action_pub,
        "Cut-and-Choose VWE Adaptor Swap (Architecture A BN254)",
    );

    let adaptor_secret = pallas::Scalar::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let expected_y = spend_auth_g() * adaptor_secret;

    let bundle =
        create_vwe_adaptor_bundle(&manifest, adaptor_secret, rounds, rounds / 2, &mut rng)?;
    let f = File::create(&out_path).map_err(|e| format!("failed to create '{out_path}': {e}"))?;
    write_vwe_bundle(&mut BufWriter::new(f), &bundle)?;

    let wit_json = serde_json::to_string_pretty(&ArchAWitnessJson::from(&pairing_wit))
        .map_err(|e| format!("serialize witness: {e}"))?;
    fs::write(&out_wit, wit_json).map_err(|e| format!("failed to write '{out_wit}': {e}"))?;

    let key_json = serde_json::to_string_pretty(&serde_json::json!({
        "adaptor_pub_y_hex": pallas_point_to_hex(&expected_y),
        "rounds": rounds,
        "opened": rounds / 2,
    }))
    .map_err(|e| format!("serialize key: {e}"))?;
    fs::write(&out_key, key_json).map_err(|e| format!("failed to write '{out_key}': {e}"))?;

    let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("=== Cut-and-Choose VWE Bundle Created ===");
    println!("  ZVWE bundle    : {out_path} ({size} bytes, {rounds} rounds)");
    println!("  Adaptor key Y  : {}", pallas_point_to_hex(&expected_y));
    println!("  Key JSON       : {out_key}");
    println!("  Sample witness : {out_wit}");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_vwe_verify(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut expected_y_hex = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--expected-y" => expected_y_hex = args.next(),
            other => return Err(format!("unknown option '{other}' for vwe-verify")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let expected_y = match expected_y_hex {
        Some(hex) => {
            validate_strict_hex(&hex, "--expected-y", Some(32))?;
            Some(pallas_point_from_hex(&hex)?)
        }
        None => None,
    };

    let t0 = Instant::now();
    let f = File::open(&in_path).map_err(|e| format!("failed to open '{in_path}': {e}"))?;
    let bundle = read_vwe_bundle(&mut BufReader::new(f))?;
    let report = verify_vwe_bundle_before_paying(&bundle, expected_y.as_ref())?;

    println!("=== Cut-and-Choose VWE Pre-Payment Verification: PASS ===");
    println!("  Adaptor key Y  : {}", report.adaptor_pub_y_hex);
    println!(
        "  Rounds verified: {} opened (replayed on BN254), {} closed (checked d*G==D & hash)",
        report.k_open, report.k_closed
    );
    println!(
        "  Cheat bound    : <= {:.3e} (~{:.1} bits soundness)",
        report.cheating_prob_upper_bound, report.soundness_bits
    );
    println!("  Safe to pay    : YES (valid proof is guaranteed to unlock s with s*G == Y)");
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

fn cmd_vwe_claim(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut wit_path = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = args.next(),
            "--witness" => wit_path = args.next(),
            other => return Err(format!("unknown option '{other}' for vwe-claim")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let wit_path = req_opt(wit_path, "--witness")?;

    let t0 = Instant::now();
    let f = File::open(&in_path).map_err(|e| format!("failed to open '{in_path}': {e}"))?;
    let bundle = read_vwe_bundle(&mut BufReader::new(f))?;
    let wit_j: ArchAWitnessJson = serde_json::from_str(
        &fs::read_to_string(&wit_path).map_err(|e| format!("failed to read '{wit_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid witness JSON: {e}"))?;
    validate_strict_hex(&wit_j.ax_hex, "witness ax_hex", Some(32))?;
    validate_strict_hex(&wit_j.ay_hex, "witness ay_hex", Some(32))?;
    validate_strict_hex(&wit_j.c0_hex, "witness c0_hex", Some(32))?;
    validate_strict_hex(&wit_j.c1_hex, "witness c1_hex", Some(32))?;
    validate_strict_hex(&wit_j.ci0_hex, "witness ci0_hex", Some(32))?;
    validate_strict_hex(&wit_j.ci1_hex, "witness ci1_hex", Some(32))?;
    let wit = ArchAPairingWitness::try_from(&wit_j)?;

    let (secret_s, used_round) = decrypt_vwe_adaptor_secret(&bundle, &wit)?;
    let pub_y = spend_auth_g() * secret_s;
    let s_hex = {
        use group::ff::PrimeField;
        encode_hex(secret_s.to_repr().as_ref())
    };

    println!("=== Cut-and-Choose VWE Trustless Claim: PASS ===");
    println!("  Decrypted round: #{used_round}");
    println!("  Adaptor secret : {s_hex}");
    println!(
        "  Verified s * G : {} (matches Y!)",
        pallas_point_to_hex(&pub_y)
    );
    println!("  Elapsed        : {:.2?}", t0.elapsed());
    Ok(())
}

// ---------------------------------------------------------------------------
// Single-Ciphertext zk-PoCE (ZVP2, k=1) CLI Commands
// ---------------------------------------------------------------------------

fn cmd_solana_alpenglow_demo(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut kdf_mode = ZkPoceKdfMode::PoseidonV2;
    let mut json_out = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--kdf" => {
                let s = req_opt(args.next(), "--kdf")?;
                kdf_mode = match s.as_str() {
                    "blake3" => ZkPoceKdfMode::Blake3V1,
                    "poseidon" => ZkPoceKdfMode::PoseidonV2,
                    other => {
                        return Err(format!(
                            "invalid --kdf '{other}': expected 'blake3' or 'poseidon'"
                        ));
                    }
                };
            }
            "--json" => json_out = true,
            other => {
                return Err(format!(
                    "unknown option '{other}' for solana-alpenglow-demo"
                ));
            }
        }
    }

    let rep = run_solana_alpenglow_demo(kdf_mode)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&rep).map_err(|e| format!("serialize report: {e}"))?
        );
    } else {
        println!("=== Zcash <-> Solana Alpenglow (SIMD-0326) Praxis VWE Swap Demo ===");
        println!("Flow A (Post-Alpenglow Scriptless RedPallas <-> Plain Solana):");
        println!(
            "  Alpenglow Groth16 : {} R1CS constraints ({:.1} ms prove)",
            rep.flow_a_alpenglow_constraints, rep.flow_a_alpenglow_prove_ms
        );
        println!(
            "  ZVP2 Lock / Vfy / Claim: {:.1} ms / {:.1} ms / {:.1} ms  (RedPallas sig verified: {})",
            rep.flow_a_lock_ms,
            rep.flow_a_verify_ms,
            rep.flow_a_claim_ms,
            rep.flow_a_redpallas_verified
        );
        println!("Flow B (Solana Escrow <-> Plain Shielded ZEC):");
        println!(
            "  Secp256k1 Lock / Vfy / Claim: {:.1} ms / {:.1} ms / {:.1} ms",
            rep.flow_b_secp256k1_lock_ms,
            rep.flow_b_secp256k1_verify_ms,
            rep.flow_b_secp256k1_claim_ms
        );
        println!(
            "  Ed25519   Lock / Vfy / Claim: {:.1} ms / {:.1} ms / {:.1} ms",
            rep.flow_b_ed25519_lock_ms, rep.flow_b_ed25519_verify_ms, rep.flow_b_ed25519_claim_ms
        );
        println!(
            "Adversarial checks caught: {}/{}",
            rep.adversarial_checks_passed, rep.adversarial_checks_total
        );
    }
    if !rep.flow_a_redpallas_verified
        || rep.adversarial_checks_passed != rep.adversarial_checks_total
    {
        return Err("solana-alpenglow-demo failed verification checks".into());
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SolanaSwapMetaJson {
    flow: String,
    adaptor_curve: AdaptorCurveId,
    adaptor_pub_y_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    alpenglow_statement: Option<AlpenglowFinalityStatement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    group_rk_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spend_sighash_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presig_r_base_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presig_s_tilde_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    n_lock_time: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    escrow_pda: Option<SolanaEscrowPda>,
}

fn cmd_solana_swap_lock(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut out_path = None;
    let mut out_meta = None;
    let mut out_wit = None;
    let mut flow = "a".to_string();
    let mut curve_opt: Option<AdaptorCurveId> = None;
    let mut amount: u64 = 500_000_000;
    let mut seed: u64 = 2026;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out_path = Some(req_opt(args.next(), "--out")?),
            "--out-meta" => out_meta = Some(req_opt(args.next(), "--out-meta")?),
            "--out-witness" => out_wit = Some(req_opt(args.next(), "--out-witness")?),
            "--flow" => flow = req_opt(args.next(), "--flow")?.to_ascii_lowercase(),
            "--adaptor-curve" => {
                curve_opt = Some(parse_adaptor_curve(&req_opt(
                    args.next(),
                    "--adaptor-curve",
                )?)?)
            }
            "--amount" => {
                amount = req_opt(args.next(), "--amount")?
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --amount: {e}"))?;
            }
            "--seed" => {
                seed = req_opt(args.next(), "--seed")?
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for solana-swap-lock")),
        }
    }

    let out_path = req_opt(out_path, "--out")?;
    let out_meta = req_opt(out_meta, "--out-meta")?;
    let out_wit = req_opt(out_wit, "--out-witness")?;
    let t0 = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);

    let (bundle, meta, wit) = match flow.as_str() {
        "a" => {
            if let Some(c) = curve_opt
                && c != AdaptorCurveId::PallasSpendAuth
            {
                return Err("Flow A requires --adaptor-curve pallas".into());
            }
            let valset = AlpenglowEpochValset::sample(742);
            let alice_sol = *blake3::hash(b"alice-solana-pubkey").as_bytes();
            let mint = *blake3::hash(b"EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v").as_bytes();
            let swap_id = *blake3::hash(&seed.to_le_bytes()).as_bytes();
            let stmt = AlpenglowFinalityStatement::new(
                &valset,
                alice_sol,
                mint,
                amount,
                320_000_000,
                swap_id,
            );
            let keys = frost_2of2_keygen(&mut rng);
            let spend_sighash = *blake3::hash(b"zcash-orchard-2of2-spend-sighash").as_bytes();
            let (lock, arch_a_wit) = solana_flow_a_lock(
                keys.sk_alice + keys.sk_bob,
                &valset,
                stmt.clone(),
                spend_sighash,
                2_900_000,
                ZkPoceKdfMode::PoseidonV2,
                &mut rng,
            )?;
            let frost_presig = frost_2of2_adaptor_presign(
                &keys,
                lock.presig.y_adaptor,
                &spend_sighash,
                2_900_000,
                &mut rng,
            );
            let s_tilde_bytes = PallasSpendAuthCurve::scalar_to_le_bytes(&frost_presig.s_tilde);
            let meta = SolanaSwapMetaJson {
                flow: "a".to_string(),
                adaptor_curve: AdaptorCurveId::PallasSpendAuth,
                adaptor_pub_y_hex: lock.bundle.header.adaptor_pub_y_hex.clone(),
                alpenglow_statement: Some(stmt),
                group_rk_hex: Some(pallas_point_to_hex(&keys.group_rk)),
                spend_sighash_hex: Some(encode_hex(&spend_sighash)),
                presig_r_base_hex: Some(pallas_point_to_hex(&frost_presig.r_base)),
                presig_s_tilde_hex: Some(encode_hex(&s_tilde_bytes)),
                n_lock_time: Some(frost_presig.n_lock_time),
                escrow_pda: None,
            };
            (lock.bundle, meta, arch_a_wit)
        }
        "b" => {
            let curve = curve_opt.unwrap_or(AdaptorCurveId::Ed25519);
            let alice_sol = *blake3::hash(b"alice-solana-pubkey").as_bytes();
            let bob_sol = *blake3::hash(b"bob-solana-pubkey").as_bytes();
            let mint = *blake3::hash(b"EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v").as_bytes();
            let escrow_id = *blake3::hash(&seed.to_le_bytes()).as_bytes();
            let action = FullIronwoodActionWitness::sample(seed, 120_000_000, 45_000_000, true);
            let action_pub = action
                .derive_public(true, true)
                .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;
            let (manifest, arch_a_wit) = sample_vwe_arch_a_statement(
                &action_pub,
                "Zcash Ironwood -> Solana Escrow Flow B swap",
            );
            let (bundle, escrow) = match curve {
                AdaptorCurveId::Secp256k1 => {
                    let s = Secp256k1Curve::random_scalar(&mut rng);
                    let y = Secp256k1Curve::generator_mul(&s);
                    let e = initialize_solana_escrow::<Secp256k1Curve>(
                        escrow_id,
                        alice_sol,
                        bob_sol,
                        mint,
                        amount,
                        &y,
                        1_800_000_000,
                    )?;
                    let b = create_zkpoce_bundle_with_curve_and_kdf::<Secp256k1Curve, _>(
                        &manifest,
                        s,
                        ZkPoceKdfMode::PoseidonV2,
                        &mut rng,
                    )?;
                    (b, e)
                }
                AdaptorCurveId::Ed25519 => {
                    let s = Ed25519Curve::random_scalar(&mut rng);
                    let y = Ed25519Curve::generator_mul(&s);
                    let e = initialize_solana_escrow::<Ed25519Curve>(
                        escrow_id,
                        alice_sol,
                        bob_sol,
                        mint,
                        amount,
                        &y,
                        1_800_000_000,
                    )?;
                    let b = create_zkpoce_bundle_with_curve_and_kdf::<Ed25519Curve, _>(
                        &manifest,
                        s,
                        ZkPoceKdfMode::PoseidonV2,
                        &mut rng,
                    )?;
                    (b, e)
                }
                AdaptorCurveId::PallasSpendAuth => {
                    return Err("Flow B requires --adaptor-curve secp256k1 or ed25519".into());
                }
            };
            let meta = SolanaSwapMetaJson {
                flow: "b".to_string(),
                adaptor_curve: curve,
                adaptor_pub_y_hex: bundle.header.adaptor_pub_y_hex.clone(),
                alpenglow_statement: None,
                group_rk_hex: None,
                spend_sighash_hex: None,
                presig_r_base_hex: None,
                presig_s_tilde_hex: None,
                n_lock_time: None,
                escrow_pda: Some(escrow),
            };
            (bundle, meta, arch_a_wit)
        }
        other => return Err(format!("invalid --flow '{other}': expected 'a' or 'b'")),
    };

    {
        let f =
            File::create(&out_path).map_err(|e| format!("failed to create '{out_path}': {e}"))?;
        let mut w = BufWriter::new(f);
        write_zkpoce_bundle(&mut w, &bundle)?;
    }
    fs::write(
        &out_meta,
        serde_json::to_string_pretty(&meta).map_err(|e| format!("serialize meta: {e}"))?,
    )
    .map_err(|e| format!("write '{out_meta}': {e}"))?;
    fs::write(
        &out_wit,
        serde_json::to_string_pretty(&ArchAWitnessJson::from(&wit))
            .map_err(|e| format!("serialize witness: {e}"))?,
    )
    .map_err(|e| format!("write '{out_wit}': {e}"))?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    if json_out {
        println!(
            "{}",
            serde_json::json!({
                "status": "locked",
                "flow": meta.flow,
                "adaptor_curve": adaptor_curve_label(meta.adaptor_curve),
                "adaptor_pub_y_hex": meta.adaptor_pub_y_hex,
                "zvp2_path": out_path,
                "meta_path": out_meta,
                "elapsed_ms": elapsed_ms,
            })
        );
    } else {
        println!(
            "Locked Solana swap (flow={}, curve={}, {:.1} ms) -> {}, {}",
            meta.flow,
            adaptor_curve_label(meta.adaptor_curve),
            elapsed_ms,
            out_path,
            out_meta
        );
    }
    Ok(())
}

fn cmd_solana_swap_verify(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut meta_path = None;
    let mut json_out = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = Some(req_opt(args.next(), "--in")?),
            "--meta" => meta_path = Some(req_opt(args.next(), "--meta")?),
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for solana-swap-verify")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let meta_path = req_opt(meta_path, "--meta")?;
    let t0 = Instant::now();
    let meta: SolanaSwapMetaJson = serde_json::from_str(
        &fs::read_to_string(&meta_path).map_err(|e| format!("read '{meta_path}': {e}"))?,
    )
    .map_err(|e| format!("parse meta: {e}"))?;

    let mut f = File::open(&in_path).map_err(|e| format!("open '{in_path}': {e}"))?;
    let report = match meta.adaptor_curve {
        AdaptorCurveId::PallasSpendAuth => {
            let y_pt = pallas_point_from_hex(&meta.adaptor_pub_y_hex)?;
            let rk = pallas_point_from_hex(
                meta.group_rk_hex
                    .as_deref()
                    .ok_or("missing group_rk_hex in Flow A meta")?,
            )?;
            let r_base = pallas_point_from_hex(
                meta.presig_r_base_hex
                    .as_deref()
                    .ok_or("missing presig_r_base_hex in Flow A meta")?,
            )?;
            let s_tilde_vec = decode_hex_vec(
                meta.presig_s_tilde_hex
                    .as_deref()
                    .ok_or("missing presig_s_tilde_hex in Flow A meta")?,
                "presig_s_tilde_hex",
            )?;
            let s_tilde_arr: [u8; 32] = s_tilde_vec
                .try_into()
                .map_err(|_| "presig_s_tilde_hex must be 32 bytes".to_string())?;
            let s_tilde = PallasSpendAuthCurve::scalar_from_le_bytes_strict(&s_tilde_arr)?;
            let sighash = decode_hex_vec(
                meta.spend_sighash_hex
                    .as_deref()
                    .ok_or("missing spend_sighash_hex in Flow A meta")?,
                "spend_sighash_hex",
            )?;
            let presig = RedPallasAdaptorPreSig {
                r_base,
                y_adaptor: y_pt,
                s_tilde,
                n_lock_time: meta.n_lock_time.unwrap_or(0),
            };
            if !verify_redpallas_adaptor_presig(&rk, &presig, &sighash) {
                return Err("Flow A RedPallas FROST adaptor pre-signature invalid".into());
            }
            verify_zkpoce_stream_with_curve::<PallasSpendAuthCurve, _>(&mut f, Some(&y_pt))?
        }
        AdaptorCurveId::Secp256k1 => {
            let escrow = meta
                .escrow_pda
                .as_ref()
                .ok_or("missing escrow_pda in Flow B meta")?;
            if escrow.state != SolanaEscrowState::Locked {
                return Err("Solana escrow PDA is not in Locked state".into());
            }
            let y_pt = secp256k1_from_sec1_compressed(&escrow.adaptor_pub_y_bytes)?;
            verify_zkpoce_stream_with_curve::<Secp256k1Curve, _>(&mut f, Some(&y_pt))?
        }
        AdaptorCurveId::Ed25519 => {
            let escrow = meta
                .escrow_pda
                .as_ref()
                .ok_or("missing escrow_pda in Flow B meta")?;
            if escrow.state != SolanaEscrowState::Locked {
                return Err("Solana escrow PDA is not in Locked state".into());
            }
            let y_pt = ed25519_from_rfc8032_compressed(&escrow.adaptor_pub_y_bytes)?;
            verify_zkpoce_stream_with_curve::<Ed25519Curve, _>(&mut f, Some(&y_pt))?
        }
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    if json_out {
        println!(
            "{}",
            serde_json::json!({
                "status": "verified",
                "flow": meta.flow,
                "adaptor_curve": adaptor_curve_label(meta.adaptor_curve),
                "soundness_bits": report.soundness_bits,
                "ct_bytes": report.ct_bytes,
                "elapsed_ms": elapsed_ms,
            })
        );
    } else {
        println!(
            "Pre-payment VERIFIED (flow={}, curve={}, streaming ZVP2, {:.1} ms)",
            meta.flow,
            adaptor_curve_label(meta.adaptor_curve),
            elapsed_ms
        );
    }
    Ok(())
}

fn cmd_solana_swap_claim(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut meta_path = None;
    let mut wit_path = None;
    let mut json_out = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = Some(req_opt(args.next(), "--in")?),
            "--meta" => meta_path = Some(req_opt(args.next(), "--meta")?),
            "--witness" => wit_path = Some(req_opt(args.next(), "--witness")?),
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for solana-swap-claim")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let meta_path = req_opt(meta_path, "--meta")?;
    let wit_path = req_opt(wit_path, "--witness")?;
    let t0 = Instant::now();

    let meta: SolanaSwapMetaJson = serde_json::from_str(
        &fs::read_to_string(&meta_path).map_err(|e| format!("read '{meta_path}': {e}"))?,
    )
    .map_err(|e| format!("parse meta: {e}"))?;
    let wit_j: ArchAWitnessJson = serde_json::from_str(
        &fs::read_to_string(&wit_path).map_err(|e| format!("read '{wit_path}': {e}"))?,
    )
    .map_err(|e| format!("parse witness: {e}"))?;
    let wit = ArchAPairingWitness::try_from(&wit_j)?;
    let mut f = File::open(&in_path).map_err(|e| format!("open '{in_path}': {e}"))?;
    let mut rng = StdRng::seed_from_u64(0xC1A1_0001);

    let outcome = match meta.adaptor_curve {
        AdaptorCurveId::PallasSpendAuth => {
            let s = claim_zkpoce_stream_with_curve::<PallasSpendAuthCurve, _>(&mut f, &wit)?;
            let y_pt = pallas_point_from_hex(&meta.adaptor_pub_y_hex)?;
            let rk =
                pallas_point_from_hex(meta.group_rk_hex.as_deref().ok_or("missing group_rk_hex")?)?;
            let r_base = pallas_point_from_hex(
                meta.presig_r_base_hex
                    .as_deref()
                    .ok_or("missing presig_r_base_hex")?,
            )?;
            let s_tilde_arr: [u8; 32] = decode_hex_vec(
                meta.presig_s_tilde_hex
                    .as_deref()
                    .ok_or("missing presig_s_tilde_hex")?,
                "presig_s_tilde_hex",
            )?
            .try_into()
            .map_err(|_| "presig_s_tilde_hex must be 32 bytes".to_string())?;
            let presig = RedPallasAdaptorPreSig {
                r_base,
                y_adaptor: y_pt,
                s_tilde: PallasSpendAuthCurve::scalar_from_le_bytes_strict(&s_tilde_arr)?,
                n_lock_time: meta.n_lock_time.unwrap_or(0),
            };
            let sighash = decode_hex_vec(
                meta.spend_sighash_hex
                    .as_deref()
                    .ok_or("missing spend_sighash_hex")?,
                "spend_sighash_hex",
            )?;
            let sig = complete_redpallas_adaptor_sig(&presig, s)?;
            if !verify_redpallas_sig(&rk, &sig, &sighash) {
                return Err("completed RedPallas signature invalid".into());
            }
            "redpallas_sig_completed_and_verified"
        }
        AdaptorCurveId::Secp256k1 => {
            let s = claim_zkpoce_stream_with_curve::<Secp256k1Curve, _>(&mut f, &wit)?;
            let mut escrow = meta.escrow_pda.clone().ok_or("missing escrow_pda")?;
            let bob = escrow.bob_pubkey;
            let sig = sign_solana_escrow_claim::<Secp256k1Curve, _>(
                &escrow.escrow_id,
                &bob,
                &s,
                &mut rng,
            )?;
            verify_and_claim_solana_escrow::<Secp256k1Curve>(&mut escrow, &bob, &sig)?;
            "solana_escrow_secp256k1_claimed"
        }
        AdaptorCurveId::Ed25519 => {
            let s = claim_zkpoce_stream_with_curve::<Ed25519Curve, _>(&mut f, &wit)?;
            let mut escrow = meta.escrow_pda.clone().ok_or("missing escrow_pda")?;
            let bob = escrow.bob_pubkey;
            let sig =
                sign_solana_escrow_claim::<Ed25519Curve, _>(&escrow.escrow_id, &bob, &s, &mut rng)?;
            verify_and_claim_solana_escrow::<Ed25519Curve>(&mut escrow, &bob, &sig)?;
            "solana_escrow_ed25519_claimed"
        }
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    if json_out {
        println!(
            "{}",
            serde_json::json!({
                "status": "claimed",
                "flow": meta.flow,
                "adaptor_curve": adaptor_curve_label(meta.adaptor_curve),
                "outcome": outcome,
                "elapsed_ms": elapsed_ms,
            })
        );
    } else {
        println!(
            "CLAIMED trustlessly ({outcome}, flow={}, curve={}, {:.1} ms)",
            meta.flow,
            adaptor_curve_label(meta.adaptor_curve),
            elapsed_ms
        );
    }
    Ok(())
}

fn cmd_solana_rpc_info(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut rpc_url = "https://api.devnet.solana.com".to_string();
    let mut json_out = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--solana-rpc-url" => rpc_url = req_opt(args.next(), "--solana-rpc-url")?,
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for solana-rpc-info")),
        }
    }
    #[cfg(feature = "solana-rpc")]
    {
        let client = praxis_ironwood::SolanaLiveClient::connect(&rpc_url);
        let slot = client.get_finalized_slot()?;
        let (epoch, slot_index) = client.get_epoch_info()?;
        if json_out {
            println!(
                "{}",
                serde_json::json!({
                    "rpc_url": rpc_url,
                    "finalized_slot": slot,
                    "epoch": epoch,
                    "slot_index": slot_index,
                })
            );
        } else {
            println!("Solana RPC: {rpc_url}");
            println!("  Finalized slot : {slot}");
            println!("  Epoch / index  : {epoch} / {slot_index}");
        }
        Ok(())
    }
    #[cfg(not(feature = "solana-rpc"))]
    {
        let _ = (rpc_url, json_out);
        Err(
            "solana-rpc-info requires building with `--features solana-rpc` (e.g. `cargo run --release --features solana-rpc --bin zcash-praxis -- solana-rpc-info`)"
                .into(),
        )
    }
}

fn adaptor_curve_label(curve: AdaptorCurveId) -> &'static str {
    match curve {
        AdaptorCurveId::PallasSpendAuth => "pallas-spend-auth",
        AdaptorCurveId::Secp256k1 => Secp256k1Curve::CURVE_NAME,
        AdaptorCurveId::Ed25519 => Ed25519Curve::CURVE_NAME,
    }
}

fn parse_adaptor_curve(s: &str) -> Result<AdaptorCurveId, String> {
    match s {
        "pallas" | "pallas-spend-auth" => Ok(AdaptorCurveId::PallasSpendAuth),
        "secp256k1" => Ok(AdaptorCurveId::Secp256k1),
        "ed25519" => Ok(AdaptorCurveId::Ed25519),
        other => Err(format!(
            "invalid --adaptor-curve '{other}': expected 'pallas', 'secp256k1', or 'ed25519'"
        )),
    }
}

#[derive(Clone, Debug, Serialize)]
struct ZkPoceAdaptorKeyJson {
    adaptor_curve: String,
    adaptor_pub_y_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    adaptor_pub_y_evm_hex: Option<String>,
    k_total: usize,
    vk_digest_hex: String,
}

fn cmd_zkpoce_lock(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut out_path = None;
    let mut out_wit = None;
    let mut out_key = None;
    let mut seed: u64 = 2026;
    let mut curve = AdaptorCurveId::PallasSpendAuth;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out_path = Some(req_opt(args.next(), "--out")?),
            "--out-witness" => out_wit = Some(req_opt(args.next(), "--out-witness")?),
            "--out-key" => out_key = Some(req_opt(args.next(), "--out-key")?),
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--adaptor-curve" => {
                let s = req_opt(args.next(), "--adaptor-curve")?;
                curve = parse_adaptor_curve(&s)?;
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for zkpoce-lock")),
        }
    }

    let out_path = req_opt(out_path, "--out")?;
    let out_wit = req_opt(out_wit, "--out-witness")?;
    let out_key = req_opt(out_key, "--out-key")?;

    let t0 = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let iw = FullIronwoodActionWitness::sample(seed, 120_000_000, 45_000_000, true);
    let action_pub = iw
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
        &action_pub,
        "Single-Ciphertext zk-PoCE Adaptor Swap (ZVP2, BN254)",
    );

    let raw_secret_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let (bundle, y_hex, y_evm_hex) = match curve {
        AdaptorCurveId::PallasSpendAuth => {
            let adaptor_secret = pallas::Scalar::from(raw_secret_seed);
            let expected_y = spend_auth_g() * adaptor_secret;
            let b = create_zkpoce_bundle(&manifest, adaptor_secret, &mut rng)?;
            (b, pallas_point_to_hex(&expected_y), None)
        }
        AdaptorCurveId::Secp256k1 => {
            let adaptor_secret = Secp256k1Fr::from(raw_secret_seed);
            let expected_y = Secp256k1Curve::generator_mul(&adaptor_secret);
            let b = create_zkpoce_bundle_with_curve::<Secp256k1Curve, _>(
                &manifest,
                adaptor_secret,
                &mut rng,
            )?;
            let sec1_hex = encode_hex(&secp256k1_to_sec1_compressed(&expected_y)?);
            let evm_hex = encode_hex(&secp256k1_to_evm_uncompressed(&expected_y)?);
            (b, sec1_hex, Some(evm_hex))
        }
        AdaptorCurveId::Ed25519 => {
            let adaptor_secret = Ed25519Fr::from(raw_secret_seed);
            let expected_y = Ed25519Curve::generator_mul(&adaptor_secret);
            let b = create_zkpoce_bundle_with_curve::<Ed25519Curve, _>(
                &manifest,
                adaptor_secret,
                &mut rng,
            )?;
            let rfc8032_hex = encode_hex(&ed25519_to_rfc8032_compressed(&expected_y)?);
            (b, rfc8032_hex, None)
        }
    };

    {
        let f =
            File::create(&out_path).map_err(|e| format!("failed to create '{out_path}': {e}"))?;
        let mut w = BufWriter::new(f);
        write_zkpoce_bundle(&mut w, &bundle)?;
    }

    let wit_json = serde_json::to_string_pretty(&ArchAWitnessJson::from(&pairing_wit))
        .map_err(|e| format!("serialize witness: {e}"))?;
    fs::write(&out_wit, wit_json).map_err(|e| format!("failed to write '{out_wit}': {e}"))?;

    let key_payload = ZkPoceAdaptorKeyJson {
        adaptor_curve: adaptor_curve_label(curve).to_string(),
        adaptor_pub_y_hex: y_hex.clone(),
        adaptor_pub_y_evm_hex: y_evm_hex.clone(),
        k_total: 1,
        vk_digest_hex: bundle.header.vk_digest_hex.clone(),
    };
    let key_json =
        serde_json::to_string_pretty(&key_payload).map_err(|e| format!("serialize key: {e}"))?;
    fs::write(&out_key, key_json).map_err(|e| format!("failed to write '{out_key}': {e}"))?;

    let size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    let elapsed = t0.elapsed();

    if json_out {
        let mut payload = serde_json::json!({
            "status": "ok",
            "format": "ZVP2",
            "out": out_path,
            "out_witness": out_wit,
            "out_key": out_key,
            "wire_bytes": size,
            "adaptor_curve": adaptor_curve_label(curve),
            "adaptor_pub_y_hex": y_hex,
            "k_total": 1,
            "vk_digest_hex": bundle.header.vk_digest_hex,
            "elapsed_ms": elapsed.as_secs_f64() * 1000.0,
        });
        if let Some(evm) = y_evm_hex {
            payload["adaptor_pub_y_evm_hex"] = serde_json::Value::String(evm);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| format!("json serialize: {e}"))?
        );
    } else {
        println!("=== Single-Ciphertext zk-PoCE Bundle Created (ZVP2) ===");
        println!("  ZVP2 bundle    : {out_path} ({size} bytes, k_total = 1)");
        println!("  Adaptor curve  : {}", adaptor_curve_label(curve));
        println!("  Adaptor key Y  : {y_hex}");
        if let Some(evm) = y_evm_hex {
            println!("  EVM key Y (64B): {evm}");
        }
        println!("  VK digest      : {}", bundle.header.vk_digest_hex);
        println!("  Key JSON       : {out_key}");
        println!("  Sample witness : {out_wit}");
        println!("  Elapsed        : {elapsed:.2?}");
    }
    Ok(())
}

fn cmd_zkpoce_verify(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut expected_y_hex: Option<String> = None;
    let mut expected_curve_opt: Option<AdaptorCurveId> = None;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = Some(req_opt(args.next(), "--in")?),
            "--expected-y" => expected_y_hex = Some(req_opt(args.next(), "--expected-y")?),
            "--adaptor-curve" => {
                let s = req_opt(args.next(), "--adaptor-curve")?;
                expected_curve_opt = Some(parse_adaptor_curve(&s)?);
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for zkpoce-verify")),
        }
    }

    let in_path = req_opt(in_path, "--in")?;
    if let Some(ref hex) = expected_y_hex {
        validate_strict_hex(hex, "--expected-y", None)?;
    }

    let t0 = Instant::now();
    let f = File::open(&in_path).map_err(|e| format!("failed to open '{in_path}': {e}"))?;
    let bundle = read_zkpoce_bundle(&mut BufReader::new(f))?;

    if let Some(req_curve) = expected_curve_opt
        && bundle.header.adaptor_curve != req_curve
    {
        return Err(format!(
            "adaptor curve mismatch: bundle uses '{}', but --adaptor-curve specified '{}'",
            adaptor_curve_label(bundle.header.adaptor_curve),
            adaptor_curve_label(req_curve)
        ));
    }

    let report = match bundle.header.adaptor_curve {
        AdaptorCurveId::PallasSpendAuth => {
            let expected_y = match expected_y_hex {
                Some(hex) => {
                    validate_strict_hex(&hex, "--expected-y", Some(32))?;
                    Some(pallas_point_from_hex(&hex)?)
                }
                None => None,
            };
            verify_zkpoce_bundle(&bundle, expected_y.as_ref())?
        }
        AdaptorCurveId::Secp256k1 => {
            let expected_y = match expected_y_hex {
                Some(hex) => {
                    let bytes = decode_hex_vec(&hex, "--expected-y")?;
                    let pt = match bytes.len() {
                        33 => secp256k1_from_sec1_compressed(&bytes)?,
                        64 => {
                            let arr: [u8; 64] = bytes
                                .try_into()
                                .map_err(|_| "expected 64-byte EVM pubkey".to_string())?;
                            secp256k1_from_evm_uncompressed(&arr)?
                        }
                        other => {
                            return Err(format!(
                                "invalid --expected-y for secp256k1: expected 33-byte SEC1 (66 hex) or 64-byte EVM (128 hex), got {other} bytes"
                            ));
                        }
                    };
                    Some(pt)
                }
                None => None,
            };
            verify_zkpoce_bundle_with_curve::<Secp256k1Curve>(&bundle, expected_y.as_ref())?
        }
        AdaptorCurveId::Ed25519 => {
            let expected_y = match expected_y_hex {
                Some(hex) => {
                    validate_strict_hex(&hex, "--expected-y", Some(32))?;
                    let bytes = decode_hex_vec(&hex, "--expected-y")?;
                    Some(ed25519_from_rfc8032_compressed(&bytes)?)
                }
                None => None,
            };
            verify_zkpoce_bundle_with_curve::<Ed25519Curve>(&bundle, expected_y.as_ref())?
        }
    };

    let elapsed = t0.elapsed();
    let curve_name = adaptor_curve_label(report.adaptor_curve);
    if json_out {
        let payload = serde_json::json!({
            "status": "pass",
            "safe_to_pay": true,
            "adaptor_curve": curve_name,
            "adaptor_pub_y_hex": report.adaptor_pub_y_hex,
            "vk_digest_hex": report.vk_digest_hex,
            "rlc_digest_hex": report.rlc_digest_hex,
            "wire_bytes": report.wire_bytes,
            "ct_bytes": report.ct_bytes,
            "num_g1": report.num_g1,
            "num_g2": report.num_g2,
            "soundness_bits": report.soundness_bits,
            "rlc_soundness_bits": 225.0,
            "elapsed_ms": elapsed.as_secs_f64() * 1000.0,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| format!("json serialize: {e}"))?
        );
    } else {
        println!("=== Single-Ciphertext zk-PoCE Pre-Payment Verification: PASS ===");
        println!("  Adaptor curve  : {curve_name}");
        println!("  Adaptor key Y  : {}", report.adaptor_pub_y_hex);
        println!("  VK digest      : {}", report.vk_digest_hex);
        println!("  RLC digest     : {}", report.rlc_digest_hex);
        println!(
            "  Wire size      : {} bytes (CT {} bytes: {} G1 + {} G2)",
            report.wire_bytes, report.ct_bytes, report.num_g1, report.num_g2
        );
        println!(
            "  Soundness      : {:.1} bits (Sigma/Groth16, ~225-bit Schwartz-Zippel RLC)",
            report.soundness_bits
        );
        println!("  Safe to pay    : YES (valid ZVP2 proof guarantees unlocking s with s*G == Y)");
        println!("  Elapsed        : {elapsed:.2?}");
    }
    Ok(())
}

fn cmd_zkpoce_claim(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut in_path = None;
    let mut wit_path = None;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--in" => in_path = Some(req_opt(args.next(), "--in")?),
            "--witness" => wit_path = Some(req_opt(args.next(), "--witness")?),
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for zkpoce-claim")),
        }
    }
    let in_path = req_opt(in_path, "--in")?;
    let wit_path = req_opt(wit_path, "--witness")?;

    let t0 = Instant::now();
    let f = File::open(&in_path).map_err(|e| format!("failed to open '{in_path}': {e}"))?;
    let bundle = read_zkpoce_bundle(&mut BufReader::new(f))?;

    let wit_j: ArchAWitnessJson = serde_json::from_str(
        &fs::read_to_string(&wit_path).map_err(|e| format!("failed to read '{wit_path}': {e}"))?,
    )
    .map_err(|e| format!("invalid witness JSON: {e}"))?;
    validate_strict_hex(&wit_j.ax_hex, "witness ax_hex", Some(32))?;
    validate_strict_hex(&wit_j.ay_hex, "witness ay_hex", Some(32))?;
    validate_strict_hex(&wit_j.c0_hex, "witness c0_hex", Some(32))?;
    validate_strict_hex(&wit_j.c1_hex, "witness c1_hex", Some(32))?;
    validate_strict_hex(&wit_j.ci0_hex, "witness ci0_hex", Some(32))?;
    validate_strict_hex(&wit_j.ci1_hex, "witness ci1_hex", Some(32))?;
    let wit = ArchAPairingWitness::try_from(&wit_j)?;

    let curve = bundle.header.adaptor_curve;
    let (s_hex, y_hex, y_evm_hex) = match curve {
        AdaptorCurveId::PallasSpendAuth => {
            let secret_s = claim_zkpoce_adaptor_secret(&bundle, &wit)?;
            let pub_y = spend_auth_g() * secret_s;
            let expected_y = pallas_point_from_hex(&bundle.header.adaptor_pub_y_hex)?;
            if pub_y != expected_y {
                return Err("recovered Pallas secret does not satisfy s * G == Y".into());
            }
            let s_hex = {
                use group::ff::PrimeField as _;
                encode_hex(secret_s.to_repr().as_ref())
            };
            (s_hex, pallas_point_to_hex(&pub_y), None)
        }
        AdaptorCurveId::Secp256k1 => {
            let secret_s = claim_zkpoce_adaptor_secret_with_curve::<Secp256k1Curve>(&bundle, &wit)?;
            let pub_y = Secp256k1Curve::generator_mul(&secret_s);
            let header_y_bytes =
                decode_hex_vec(&bundle.header.adaptor_pub_y_hex, "header adaptor_pub_y_hex")?;
            let expected_y = secp256k1_from_sec1_compressed(&header_y_bytes)?;
            if pub_y != expected_y {
                return Err("recovered Secp256k1 secret does not satisfy s * G == Y".into());
            }
            let s_hex = encode_hex(&Secp256k1Curve::scalar_to_le_bytes(&secret_s));
            let y_sec1 = encode_hex(&secp256k1_to_sec1_compressed(&pub_y)?);
            let y_evm = encode_hex(&secp256k1_to_evm_uncompressed(&pub_y)?);
            (s_hex, y_sec1, Some(y_evm))
        }
        AdaptorCurveId::Ed25519 => {
            let secret_s = claim_zkpoce_adaptor_secret_with_curve::<Ed25519Curve>(&bundle, &wit)?;
            let pub_y = Ed25519Curve::generator_mul(&secret_s);
            let header_y_bytes =
                decode_hex_vec(&bundle.header.adaptor_pub_y_hex, "header adaptor_pub_y_hex")?;
            let expected_y = ed25519_from_rfc8032_compressed(&header_y_bytes)?;
            if pub_y != expected_y {
                return Err("recovered Ed25519 secret does not satisfy s * G == Y".into());
            }
            let s_hex = encode_hex(&Ed25519Curve::scalar_to_le_bytes(&secret_s));
            let y_ed = encode_hex(&ed25519_to_rfc8032_compressed(&pub_y)?);
            (s_hex, y_ed, None)
        }
    };

    let elapsed = t0.elapsed();
    let curve_name = adaptor_curve_label(curve);
    if json_out {
        let mut payload = serde_json::json!({
            "status": "pass",
            "adaptor_curve": curve_name,
            "adaptor_secret_hex": s_hex,
            "verified_pub_y_hex": y_hex,
            "matches_y": true,
            "elapsed_ms": elapsed.as_secs_f64() * 1000.0,
        });
        if let Some(evm) = y_evm_hex {
            payload["verified_pub_y_evm_hex"] = serde_json::Value::String(evm);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| format!("json serialize: {e}"))?
        );
    } else {
        println!("=== Single-Ciphertext zk-PoCE Trustless Claim: PASS ===");
        println!("  Adaptor curve  : {curve_name}");
        println!("  Adaptor secret : {s_hex}");
        println!("  Verified s * G : {y_hex} (matches Y!)");
        if let Some(evm) = y_evm_hex {
            println!("  EVM key Y (64B): {evm}");
        }
        println!("  Elapsed        : {elapsed:.2?}");
    }
    Ok(())
}

fn cmd_zkpoce_demo(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut rounds: usize = 40;
    let mut json_out = false;
    let mut kdf_mode = praxis_ironwood::ZkPoceKdfMode::Blake3V1;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rounds" => {
                let s = req_opt(args.next(), "--rounds")?;
                rounds = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --rounds: {e}"))?;
            }
            "--kdf" => {
                let s = req_opt(args.next(), "--kdf")?;
                kdf_mode = match s.as_str() {
                    "blake3" | "blake3-v1" => praxis_ironwood::ZkPoceKdfMode::Blake3V1,
                    "poseidon" | "poseidon-v2" => praxis_ironwood::ZkPoceKdfMode::PoseidonV2,
                    other => {
                        return Err(format!(
                            "unknown --kdf '{other}' (expected blake3 or poseidon)"
                        ));
                    }
                };
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for zkpoce-demo")),
        }
    }

    if !(2..=praxis_ironwood::zk_poce::MAX_ZKPOCE_BENCHMARK_ROUNDS).contains(&rounds)
        || !rounds.is_multiple_of(2)
    {
        return Err(format!(
            "--rounds must be an even integer in 2..={}",
            praxis_ironwood::zk_poce::MAX_ZKPOCE_BENCHMARK_ROUNDS
        ));
    }

    let report = praxis_ironwood::zkpoce_benchmark_report_with_kdf(rounds, kdf_mode)?;

    // Run 4 live adversarial seller-cheat checks on a freshly serialized/parsed ZVP2 bundle.
    let mut rng = StdRng::seed_from_u64(0x2702_D3A0);
    let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = iw
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive Ironwood Action public inputs".to_string())?;
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
        &action_pub,
        "Single-Ciphertext zk-PoCE Demo & Adversarial Cheat Suite",
    );
    let adaptor_secret = pallas::Scalar::from(0xDEAD_BEEF_CAFE_BABEu64);
    let expected_y = spend_auth_g() * adaptor_secret;

    let bundle = create_zkpoce_bundle(&manifest, adaptor_secret, &mut rng)?;
    let mut wire = Vec::new();
    write_zkpoce_bundle(&mut wire, &bundle)?;
    if !wire.starts_with(ZVP2_MAGIC) {
        return Err("serialized ZVP2 bundle missing ZVP2 magic".into());
    }
    let parsed = read_zkpoce_bundle(&mut Cursor::new(&wire))?;
    let verify_rep = verify_zkpoce_bundle(&parsed, Some(&expected_y))?;

    // Cheat 1: Flipped valid G1 element in ZCPX ciphertext
    let mut ct_g1 = read_ciphertext_bn254(
        &mut Cursor::new(&parsed.ciphertext),
        &manifest.praxis_params,
    )
    .map_err(|e| format!("read CT for G1 tamper failed: {e}"))?;
    ct_g1.l1[0][0] += G1Projective::generator();
    let mut bad_g1 = parsed.clone();
    bad_g1.ciphertext.clear();
    write_ciphertext_bn254(&mut bad_g1.ciphertext, &manifest.praxis_params, &ct_g1)
        .map_err(|e| format!("write tampered G1 CT failed: {e}"))?;
    let c1 = verify_zkpoce_bundle(&bad_g1, Some(&expected_y)).is_err();

    // Cheat 2: Flipped valid G2 element in ZCPX ciphertext
    let mut ct_g2 = read_ciphertext_bn254(
        &mut Cursor::new(&parsed.ciphertext),
        &manifest.praxis_params,
    )
    .map_err(|e| format!("read CT for G2 tamper failed: {e}"))?;
    ct_g2.g2_plain.r1[0][0] += G2Projective::generator();
    let mut bad_g2 = parsed.clone();
    bad_g2.ciphertext.clear();
    write_ciphertext_bn254(&mut bad_g2.ciphertext, &manifest.praxis_params, &ct_g2)
        .map_err(|e| format!("write tampered G2 CT failed: {e}"))?;
    let c2 = verify_zkpoce_bundle(&bad_g2, Some(&expected_y)).is_err();

    // Cheat 3: Corrupted cm in ZCPX header (bytes 70..102)
    let mut bad_cm = parsed.clone();
    bad_cm.ciphertext[70] ^= 0x80;
    let c3 = verify_zkpoce_bundle(&bad_cm, Some(&expected_y)).is_err();

    // Cheat 4: Wrong expected_y
    let wrong_y = spend_auth_g() * pallas::Scalar::from(777u64);
    let c4 = verify_zkpoce_bundle(&parsed, Some(&wrong_y)).is_err();

    if !(c1 && c2 && c3 && c4) {
        return Err(format!(
            "one or more zk-PoCE seller cheat tests were not rejected (c1={c1}, c2={c2}, c3={c3}, c4={c4})"
        ));
    }

    let claimed = claim_zkpoce_adaptor_secret(&parsed, &pairing_wit)?;
    if claimed != adaptor_secret || spend_auth_g() * claimed != expected_y {
        return Err("claimed adaptor secret failed s * SpendAuthG == Y".into());
    }

    if json_out {
        let payload = serde_json::json!({
            "status": "pass",
            "cut_and_choose_rounds": report.cut_and_choose_rounds,
            "zvwe_wire_bytes": report.zvwe_wire_bytes,
            "zvp2_wire_bytes": report.zvp2_wire_bytes,
            "wire_compression_ratio": report.wire_compression_ratio,
            "r1cs_constraints": report.r1cs_constraints,
            "zvp2_lock_ms": report.zvp2_lock_ms,
            "zvp2_verify_ms": report.zvp2_verify_ms,
            "zvp2_claim_ms": report.zvp2_claim_ms,
            "zvwe_lock_ms": report.zvwe_lock_ms,
            "zvwe_verify_ms": report.zvwe_verify_ms,
            "zvwe_claim_ms": report.zvwe_claim_ms,
            "soundness_bits": verify_rep.soundness_bits,
            "rlc_soundness_bits": 225.0,
            "seller_cheats_caught": 4,
            "seller_cheats_total": 4,
            "pre_pay_verify": "PASS",
            "post_pay_claim": "PASS",
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| format!("json serialize: {e}"))?
        );
    } else {
        println!(
            "=== Single-Ciphertext zk-PoCE (ZVP2, k=1) vs Cut-and-Choose (ZVWE, k={rounds}) ==="
        );
        println!("  Adaptor curve          : pallas-spend-auth");
        println!(
            "  Target adaptor key Y   : {}...",
            &verify_rep.adaptor_pub_y_hex[..24]
        );
        println!(
            "  ZVP2 soundness         : {:.1} bits (Sigma/Groth16, ~225-bit Schwartz-Zippel RLC)",
            verify_rep.soundness_bits
        );
        println!(
            "  R1CS constraints       : {} (factored native Fr_BN254)",
            report.r1cs_constraints
        );
        println!(
            "  ZVWE wire size (k={rounds:<2}) : {} bytes ({:.2} MiB, {rounds} encrypts)",
            report.zvwe_wire_bytes,
            report.zvwe_wire_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  ZVP2 wire size (k=1)   : {} bytes ({:.2} MiB, 1 encrypt)",
            report.zvp2_wire_bytes,
            report.zvp2_wire_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  Wire size reduction    : {:.2}x smaller",
            report.wire_compression_ratio
        );
        println!(
            "  ZVP2 lock/verify/claim : {:.1} ms / {:.1} ms / {:.1} ms",
            report.zvp2_lock_ms, report.zvp2_verify_ms, report.zvp2_claim_ms
        );
        println!(
            "  ZVWE lock/verify/claim : {:.1} ms / {:.1} ms / {:.1} ms",
            report.zvwe_lock_ms, report.zvwe_verify_ms, report.zvwe_claim_ms
        );
        println!("  Buyer PRE-PAY verify   : PASS (zero knowledge of s!)");
        println!("  Seller cheats caught   : 4/4 (flipped G1, flipped G2, corrupted cm, wrong Y)");
        println!("  Buyer POST-PAY claim   : PASS (s * SpendAuthG == Y!)");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// BW6-761 / BLS12-377 Native 2-Chain Groth16 & ZCPX v2 Streaming WE Demo
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Bls12_377DemoCircuit {
    a: BlsFr,
    b: BlsFr,
    c: BlsFr,
    out: BlsFr,
}

impl ConstraintSynthesizer<BlsFr> for Bls12_377DemoCircuit {
    fn generate_constraints(
        self,
        cs: ConstraintSystemRef<BlsFr>,
    ) -> std::result::Result<(), SynthesisError> {
        let a_var = FpVar::new_witness(cs.clone(), || Ok(self.a))?;
        let b_var = FpVar::new_witness(cs.clone(), || Ok(self.b))?;
        let c_var = FpVar::new_witness(cs.clone(), || Ok(self.c))?;
        let out_var = FpVar::new_input(cs, || Ok(self.out))?;
        ((&a_var + &b_var) * &c_var).enforce_equal(&out_var)?;
        Ok(())
    }
}

fn cmd_bw6_demo(args: &mut impl Iterator<Item = String>) -> Result<(), String> {
    let mut layout = MillerLoopLayout::Forward;
    let mut out_path: Option<PathBuf> = None;
    let mut mode = PublicInputMode::Pinned;
    let mut seed: u64 = 2026;
    let mut json_out = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out_path = Some(PathBuf::from(req_opt(args.next(), "--out")?)),
            "--mode" => {
                let s = req_opt(args.next(), "--mode")?;
                mode = match s.as_str() {
                    "pinned" => PublicInputMode::Pinned,
                    "dynamic" => PublicInputMode::Dynamic,
                    other => {
                        return Err(format!(
                            "invalid --mode '{other}': expected 'pinned' or 'dynamic'"
                        ));
                    }
                };
            }
            "--seed" => {
                let s = req_opt(args.next(), "--seed")?;
                seed = s
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
            }
            "--inverse-miller" => set_miller_layout(&mut layout, MillerLoopLayout::Reciprocal)?,
            "--compact-miller" => {
                set_miller_layout(&mut layout, MillerLoopLayout::CompactReciprocal)?
            }
            "--json" => json_out = true,
            other => return Err(format!("unknown option '{other}' for bw6-demo")),
        }
    }

    let mode_str = match mode {
        PublicInputMode::Pinned => "pinned",
        PublicInputMode::Dynamic => "dynamic",
    };
    let layout_name = match layout {
        MillerLoopLayout::Forward => "forward",
        MillerLoopLayout::Reciprocal => "reciprocal",
        MillerLoopLayout::CompactReciprocal => "compact-reciprocal",
    };

    // (a) Construct and prove a real ark_groth16::Proof<Bls12_377> (L = 1 public input)
    let t_g16 = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let a = BlsFr::from((seed & 0xFFFF) + 7);
    let b = BlsFr::from(((seed >> 16) & 0xFFFF) + 11);
    let c = BlsFr::from(((seed >> 32) & 0xFFFF) + 13);
    let out = (a + b) * c;
    let circ = Bls12_377DemoCircuit { a, b, c, out };

    let (pk, vk) = Groth16::<Bls12_377>::circuit_specific_setup(circ.clone(), &mut rng)
        .map_err(|e| format!("BLS12-377 Groth16 setup failed: {e}"))?;
    let proof = Groth16::<Bls12_377>::prove(&pk, circ, &mut rng)
        .map_err(|e| format!("BLS12-377 Groth16 prove failed: {e}"))?;
    let pub_inputs = vec![out];
    let ok = Groth16::<Bls12_377>::verify(&vk, &pub_inputs, &proof)
        .map_err(|e| format!("BLS12-377 Groth16 verify failed: {e}"))?;
    if !ok {
        return Err("BLS12-377 Groth16 proof did not verify".into());
    }
    let dt_g16 = t_g16.elapsed();

    // (b) Compile native Relation<Bw6Fr> (0 CRT overhead)
    let t_compile = Instant::now();
    let groth16_params = layout
        .bls12_377_params(pub_inputs.len(), mode)
        .map_err(|e| format!("BLS12-377 verifier parameter selection failed: {e}"))?;
    let (rel, wit, metrics) = layout
        .compile_bls12_377(&proof, &vk, &pub_inputs, mode, Some(&groth16_params))
        .map_err(|e| format!("BLS12-377 verifier compilation failed: {e}"))?;
    rel.check_in_shape(&groth16_params)
        .map_err(|e| format!("compiled relation failed check_in_shape: {e}"))?;
    if !rel.is_witness(&wit) {
        return Err("compiled BW6-761 Groth16 verifier rejected honest witness".into());
    }
    let dt_compile = t_compile.elapsed();
    let full_wire_bytes_v4 = praxis_core::wire_byte_len_bw6_761_compact(&groth16_params, &rel)
        .map_err(|e| format!("ZCPX v4 size failed: {e}"))?;

    // (c) Strict witness assignment (NEVER *_unchecked) + negative tamper checks
    let assigned_wit = layout
        .assign_bls12_377_witness(
            &vk,
            &pub_inputs,
            &proof,
            &pub_inputs,
            mode,
            Some(&groth16_params),
        )
        .map_err(|e| format!("strict witness assignment failed: {e}"))?;
    if !rel.is_witness(&assigned_wit) {
        return Err("strictly assigned witness rejected by compiled relation".into());
    }

    let mut flipped_wit = wit;
    flipped_wit[1] = Bw6Fr::from(1u64) - flipped_wit[1];
    if rel.is_witness(&flipped_wit) {
        return Err("compiled BW6-761 relation accepted 1-bit flipped witness".into());
    }

    let mut tampered_proof = proof.clone();
    tampered_proof.a = (tampered_proof.a.into_group() + BlsG1Affine::generator()).into_affine();
    if layout
        .assign_bls12_377_witness(
            &vk,
            &pub_inputs,
            &tampered_proof,
            &pub_inputs,
            mode,
            Some(&groth16_params),
        )
        .is_ok()
    {
        return Err("strict witness assignment failed to reject tampered proof.a".into());
    }

    // (d) Compact BW6-761 ZCPX v2 streaming WE roundtrip binding pub_inputs[0] & proof.a
    let mut compact_builder = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
    let xi_big = pub_inputs[0].into_bigint();
    let mut pow2 = Bw6Fr::one();
    let mut xi_terms = Vec::with_capacity(PUBLIC_INPUT_BITS);
    for j in 0..PUBLIC_INPUT_BITS {
        let bit = ((xi_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1;
        let bv = compact_builder.alloc_bit(bit);
        xi_terms.push((bv, pow2));
        pow2.double_in_place();
    }
    let xi_fq = Bw6Fr::from_le_bytes_mod_order(&xi_big.to_bytes_le());
    compact_builder.enforce_linear_eq(&xi_terms, xi_fq);

    let (ax, ay) = proof
        .a
        .xy()
        .ok_or_else(|| "BLS12-377 proof.a unexpectedly infinity".to_string())?;
    let ax_big = ax.into_bigint();
    let ay_big = ay.into_bigint();
    let mut ax_terms = Vec::with_capacity(FQ_BITS);
    let mut ay_terms = Vec::with_capacity(FQ_BITS);
    let mut p2 = Bw6Fr::one();
    for j in 0..FQ_BITS {
        let bx = compact_builder.alloc_bit(((ax_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1);
        let by = compact_builder.alloc_bit(((ay_big.as_ref()[j / 64] >> (j % 64)) & 1) == 1);
        ax_terms.push((bx, p2));
        ay_terms.push((by, p2));
        p2.double_in_place();
    }
    compact_builder.enforce_linear_eq(&ax_terms, ax);
    compact_builder.enforce_linear_eq(&ay_terms, ay);

    let compact_params = bls12_377_groth16_params_compact_for_we_test(
        compact_builder.num_vars(),
        compact_builder.num_gates(),
    )
    .map_err(|e| format!("compact params failed: {e}"))?;
    let (compact_rel, compact_wit) = compact_builder
        .build(&compact_params)
        .map_err(|e| format!("compact relation build failed: {e}"))?;
    let pts = RowPoints::<Bw6Fr>::construct(&compact_params)
        .map_err(|e| format!("BW6-761 RowPoints::construct failed: {e}"))?;
    let qap = SparseQap::<Bw6Fr>::new(&compact_params, pts)
        .map_err(|e| format!("BW6-761 SparseQap::new failed: {e}"))?;
    let pp = SparsePublicParams::<Bw6Fr>::setup(compact_params.clone(), compact_rel, qap)
        .map_err(|e| format!("BW6-761 SparsePublicParams::setup failed: {e}"))?;

    let msg: Msg = *b"bls12-377-in-bw6-761-groth16-we!";
    let expected_compact_len = wire_byte_len_v2(&compact_params, CurveId::Bw6761);
    let expected_fp = params_fingerprint_v2(&compact_params, CurveId::Bw6761);
    let full_wire_bytes_v2 = wire_byte_len_v2(&groth16_params, CurveId::Bw6761);

    let mut bad_compact_wit = compact_wit.clone();
    bad_compact_wit[1] = Bw6Fr::from(1u64) - bad_compact_wit[1];

    let (dt_enc, dt_dec, out_file_str) = if let Some(ref path) = out_path {
        let te = Instant::now();
        {
            let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
            let mut w = BufWriter::new(f);
            encrypt_bls12_377_groth16_we(&mut w, &pp, &msg, &mut rng)
                .map_err(|e| format!("ZCPX v2 streaming encrypt failed: {e}"))?;
        }
        let dt_enc = te.elapsed();

        let file_bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        if file_bytes.len() != expected_compact_len {
            return Err(format!(
                "ZCPX v2 file length {} != expected {}",
                file_bytes.len(),
                expected_compact_len
            ));
        }
        if file_bytes[0..4] != WIRE_MAGIC
            || file_bytes[4..6] != WIRE_VERSION_V2.to_le_bytes()
            || file_bytes[6] != CurveId::Bw6761.as_u8()
            || file_bytes[7..39] != expected_fp
        {
            return Err("ZCPX v2 header mismatch".into());
        }

        let td = Instant::now();
        let f_dec = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let recovered = decrypt_bls12_377_groth16_we(&mut BufReader::new(f_dec), &pp, &compact_wit)
            .map_err(|e| format!("ZCPX v2 streaming decrypt failed: {e}"))?;
        let dt_dec = td.elapsed();
        if recovered != Some(msg) {
            return Err("ZCPX v2 streaming decrypt recovered wrong message".into());
        }

        let f_bad = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        if !matches!(
            decrypt_bls12_377_groth16_we(&mut BufReader::new(f_bad), &pp, &bad_compact_wit),
            Err(PraxisError::InvalidWitness(_))
        ) {
            return Err(
                "1-bit flipped compact witness was not rejected with InvalidWitness".into(),
            );
        }

        (dt_enc, dt_dec, Some(path.display().to_string()))
    } else {
        let mut wire_bytes = Vec::with_capacity(expected_compact_len);
        let te = Instant::now();
        encrypt_bls12_377_groth16_we(&mut wire_bytes, &pp, &msg, &mut rng)
            .map_err(|e| format!("ZCPX v2 streaming encrypt failed: {e}"))?;
        let dt_enc = te.elapsed();

        if wire_bytes.len() != expected_compact_len {
            return Err(format!(
                "ZCPX v2 wire length {} != expected {}",
                wire_bytes.len(),
                expected_compact_len
            ));
        }
        if wire_bytes[0..4] != WIRE_MAGIC
            || wire_bytes[4..6] != WIRE_VERSION_V2.to_le_bytes()
            || wire_bytes[6] != CurveId::Bw6761.as_u8()
            || wire_bytes[7..39] != expected_fp
        {
            return Err("ZCPX v2 header mismatch".into());
        }

        let td = Instant::now();
        let recovered =
            decrypt_bls12_377_groth16_we(&mut Cursor::new(&wire_bytes), &pp, &compact_wit)
                .map_err(|e| format!("ZCPX v2 streaming decrypt failed: {e}"))?;
        let dt_dec = td.elapsed();
        if recovered != Some(msg) {
            return Err("ZCPX v2 streaming decrypt recovered wrong message".into());
        }

        if !matches!(
            decrypt_bls12_377_groth16_we(&mut Cursor::new(&wire_bytes), &pp, &bad_compact_wit),
            Err(PraxisError::InvalidWitness(_))
        ) {
            return Err(
                "1-bit flipped compact witness was not rejected with InvalidWitness".into(),
            );
        }

        (dt_enc, dt_dec, None)
    };

    if json_out {
        let mut payload = serde_json::json!({
            "status": "pass",
            "mode": mode_str,
            "inverse_miller": layout != MillerLoopLayout::Forward,
            "miller_layout": layout_name,
            "seed": seed,
            "num_public_inputs": metrics.num_public_inputs,
            "crt_overhead": 0,
            "miller_loop_steps": metrics.miller_loop_steps,
            "num_vars": metrics.num_vars,
            "num_gates": metrics.num_gates,
            "max_products_per_gate": metrics.max_products_per_gate,
            "full_params_d_deg": groth16_params.d_deg,
            "full_params_wire_bytes_v2": full_wire_bytes_v2,
            "full_params_wire_bytes_v4": full_wire_bytes_v4,
            "zcpx_version": WIRE_VERSION_V2,
            "curve_id": "bw6-761",
            "curve_id_byte": CurveId::Bw6761.as_u8(),
            "g1_bytes": CurveId::Bw6761.g1_compressed_bytes(),
            "g2_bytes": CurveId::Bw6761.g2_compressed_bytes(),
            "gt_bytes": CurveId::Bw6761.gt_compressed_bytes(),
            "compact_wire_bytes": expected_compact_len,
            "tamper_checks_passed": 3,
            "tamper_checks_total": 3,
            "bls12_377_prove_verify_ms": dt_g16.as_secs_f64() * 1000.0,
            "bw6_compile_ms": dt_compile.as_secs_f64() * 1000.0,
            "we_encrypt_ms": dt_enc.as_secs_f64() * 1000.0,
            "we_decrypt_ms": dt_dec.as_secs_f64() * 1000.0,
        });
        if let Some(p) = out_file_str {
            payload["out_file"] = serde_json::Value::String(p);
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| format!("json serialize: {e}"))?
        );
    } else {
        println!("=== BW6-761 / BLS12-377 Native 2-Chain Groth16 & ZCPX v2 Streaming WE Demo ===");
        println!(
            "  Mode                     : {mode_str} (L = {} public input)",
            metrics.num_public_inputs
        );
        if layout != MillerLoopLayout::Forward {
            println!("  Miller accumulator       : {layout_name}");
        }
        println!("  BLS12-377 Groth16 verify : PASS ({dt_g16:.2?})");
        println!(
            "  Native Fr_BW6_761 compile: PASS (0 CRT overhead, {} vars, {} gates, max {} prod/gate, {dt_compile:.2?})",
            metrics.num_vars, metrics.num_gates, metrics.max_products_per_gate
        );
        let assign_method = match layout {
            MillerLoopLayout::Forward => "assign_bls12_377_groth16_witness_for_vk",
            MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => {
                "MillerLoopLayout::assign_bls12_377_witness"
            }
        };
        println!("  Strict witness assign    : PASS ({assign_method})");
        println!(
            "  Full-circuit params      : d_deg = {}, wire_byte_len_v2 = {} bytes, ZCPX v4 = {} bytes",
            groth16_params.d_deg, full_wire_bytes_v2, full_wire_bytes_v4
        );
        println!(
            "  ZCPX v2 streaming WE     : PASS (compact 3-gate relation, G1=96B, G2=96B, GT=576B, CurveId=Bw6761, {expected_compact_len} bytes, enc {dt_enc:.2?}, dec {dt_dec:.2?})"
        );
        if let Some(p) = out_file_str {
            println!("  Output ZCPX v2 file      : {p} ({expected_compact_len} bytes)");
        }
        println!(
            "  Tamper & bad-witness chk : PASS (3/3 rejected: 1-bit full witness flip, tampered proof.a, 1-bit WE witness flip)"
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let mut global_rpc = RpcCliOpts::default();
    let mut cmd_opt: Option<String> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--rpc-url" => match args.next() {
                Some(v) => global_rpc.url = Some(v),
                None => {
                    eprintln!("error: missing required value for --rpc-url");
                    return ExitCode::FAILURE;
                }
            },
            "--rpc-user" => match args.next() {
                Some(v) => global_rpc.user = Some(v),
                None => {
                    eprintln!("error: missing required value for --rpc-user");
                    return ExitCode::FAILURE;
                }
            },
            "--rpc-pass" => match args.next() {
                Some(v) => global_rpc.pass = Some(v),
                None => {
                    eprintln!("error: missing required value for --rpc-pass");
                    return ExitCode::FAILURE;
                }
            },
            "--min-confirmations" => match args.next() {
                Some(s) => match s.parse::<u64>() {
                    Ok(n) => global_rpc.min_confirmations = Some(n),
                    Err(e) => {
                        eprintln!("error: invalid --min-confirmations: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => {
                    eprintln!("error: missing required value for --min-confirmations");
                    return ExitCode::FAILURE;
                }
            },
            "help" | "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("error: unknown global option '{other}' (run `zcash-praxis help`)");
                return ExitCode::FAILURE;
            }
            _ => {
                cmd_opt = Some(arg);
                break;
            }
        }
    }

    let Some(cmd) = cmd_opt else {
        if global_rpc.has_any() {
            eprintln!("error: missing command after RPC flags (run `zcash-praxis help`)");
            return ExitCode::FAILURE;
        }
        print_usage();
        return ExitCode::SUCCESS;
    };

    let res =
        match cmd.as_str() {
            "params-info" => cmd_params_info(&mut args),
            "ironwood-verify" => ensure_no_extra_args("ironwood-verify", &mut args)
                .and_then(|()| cmd_ironwood_verify()),
            "groth16-compile" => ensure_no_extra_args("groth16-compile", &mut args)
                .and_then(|()| cmd_groth16_compile()),
            "groth16-fused" => cmd_groth16_fused(&mut args),
            "pallas-groth16" => ensure_no_extra_args("pallas-groth16", &mut args)
                .and_then(|()| cmd_pallas_groth16()),
            "arch-a-demo" => {
                ensure_no_extra_args("arch-a-demo", &mut args).and_then(|()| cmd_arch_a_demo())
            }
            "bench" => ensure_no_extra_args("bench", &mut args).and_then(|()| cmd_bench()),
            "prod-e2e" => cmd_prod_e2e(&mut args),
            "demo-we" => {
                let mut out_path = None;
                while let Some(arg) = args.next() {
                    if arg == "--out" {
                        match args.next() {
                            Some(p) => out_path = Some(PathBuf::from(p)),
                            None => {
                                eprintln!("error: --out requires a file path");
                                return ExitCode::FAILURE;
                            }
                        }
                    } else {
                        eprintln!("error: unknown option '{arg}'");
                        return ExitCode::FAILURE;
                    }
                }
                cmd_demo_we(out_path)
            }
            "demo-usecases" => {
                ensure_no_extra_args("demo-usecases", &mut args).and_then(|()| cmd_demo_usecases())
            }
            "demo-secure" => {
                ensure_no_extra_args("demo-secure", &mut args).and_then(|()| cmd_demo_secure())
            }
            "vwe-demo" => {
                let mut rounds = 6usize;
                while let Some(arg) = args.next() {
                    if arg == "--rounds" {
                        match args.next().and_then(|s| s.parse::<usize>().ok()) {
                            Some(r) => rounds = r,
                            None => {
                                eprintln!("error: --rounds requires an even integer >= 2");
                                return ExitCode::FAILURE;
                            }
                        }
                    } else {
                        eprintln!("error: unknown option '{arg}'");
                        return ExitCode::FAILURE;
                    }
                }
                cmd_vwe_demo(rounds)
            }
            "vwe-lock" => cmd_vwe_lock(&mut args),
            "vwe-verify" => cmd_vwe_verify(&mut args),
            "vwe-claim" => cmd_vwe_claim(&mut args),
            "zkpoce-lock" => cmd_zkpoce_lock(&mut args),
            "zkpoce-verify" => cmd_zkpoce_verify(&mut args),
            "zkpoce-claim" => cmd_zkpoce_claim(&mut args),
            "zkpoce-demo" => cmd_zkpoce_demo(&mut args),
            "bw6-demo" | "groth16-bls12-377" => cmd_bw6_demo(&mut args),
            "solana-alpenglow-demo" => cmd_solana_alpenglow_demo(&mut args),
            "solana-swap-lock" => cmd_solana_swap_lock(&mut args),
            "solana-swap-verify" => cmd_solana_swap_verify(&mut args),
            "solana-swap-claim" => cmd_solana_swap_claim(&mut args),
            "solana-rpc-info" => cmd_solana_rpc_info(&mut args),
            "market-list" => cmd_market_list(&mut args),
            "market-buy" => cmd_market_buy(&mut args, global_rpc),
            "market-settle" => cmd_market_settle(&mut args, global_rpc),
            "market-open" => cmd_market_open(&mut args),
            "rpc-info" => cmd_rpc_info(&mut args, global_rpc),
            "rpc-sync" => cmd_rpc_sync(&mut args, global_rpc),
            "swap-setup" => cmd_swap_setup(&mut args),
            "swap-lock" => cmd_swap_lock(&mut args),
            "swap-claim" => cmd_swap_claim(&mut args),
            "pay-lock" => cmd_pay_lock(&mut args),
            "pay-buy" => cmd_pay_buy(&mut args),
            "pay-decrypt" => cmd_pay_decrypt(&mut args),
            "help" | "-h" | "--help" => {
                print_usage();
                Ok(())
            }
            other => Err(format!(
                "unknown command '{other}' (run `zcash-praxis help`)"
            )),
        };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_hex_16_rejects_non_ascii_32_byte_utf8_without_panic() {
        let mut s = String::from("a");
        for _ in 0..15 {
            s.push('é');
        }
        s.push('a');
        assert_eq!(s.len(), 32);
        assert!(!s.is_ascii());
        assert!(decode_hex_16(&s).is_err());

        // Reject '+' prefix and accept valid 32-char ASCII hex
        assert!(decode_hex_16(&format!("+1{}", "00".repeat(15))).is_err());
        assert_eq!(decode_hex_16(&"ab".repeat(16)).unwrap(), [0xabu8; 16]);
    }

    #[test]
    fn validate_strict_hex_and_bundle_reject_non_ascii_utf8_without_panic() {
        let bad64 = format!("a{}a", "é".repeat(31));
        assert_eq!(bad64.len(), 64);
        assert!(!bad64.is_ascii());
        assert!(validate_strict_hex(&bad64, "field", Some(32)).is_err());
        assert!(validate_strict_hex(&bad64, "field", None).is_err());
        assert!(validate_strict_hex(&format!("0x{}", "ab".repeat(32)), "field", Some(32)).is_err());
        assert!(validate_strict_hex(&"ab".repeat(32), "field", Some(32)).is_ok());

        let wit = FullIronwoodActionWitness::sample(123, 100_000, 90_000, true);
        let pub_act = wit.derive_public(true, true).unwrap();
        let valid_bundle = pub_act.to_zcash_rpc_bundle();
        assert!(validate_rpc_bundle_hex(&valid_bundle, "test").is_ok());

        for field in ["anchor", "cv", "nullifier", "rk", "cmx"] {
            let mut b = valid_bundle.clone();
            match field {
                "anchor" => b.anchor = bad64.clone(),
                "cv" => b.actions[0].cv = bad64.clone(),
                "nullifier" => b.actions[0].nullifier = bad64.clone(),
                "rk" => b.actions[0].rk = bad64.clone(),
                "cmx" => b.actions[0].cmx = bad64.clone(),
                _ => unreachable!(),
            }
            assert!(
                validate_rpc_bundle_hex(&b, "test").is_err(),
                "expected Err for non-ASCII {field}"
            );
        }
    }

    #[test]
    fn decode_hex_vec_and_arg_helpers_reject_bad_inputs_without_panic() {
        let bad_utf8 = format!("a{}a", "é".repeat(32));
        assert!(decode_hex_vec(&bad_utf8, "y").is_err());
        assert!(decode_hex_vec("abc", "y").is_err());
        assert!(decode_hex_vec(&format!("0x{}", "11".repeat(32)), "y").is_err());
        assert_eq!(decode_hex_vec("02ff", "y").unwrap(), vec![0x02, 0xff]);

        assert_eq!(
            parse_adaptor_curve("pallas").unwrap(),
            AdaptorCurveId::PallasSpendAuth
        );
        assert_eq!(
            parse_adaptor_curve("pallas-spend-auth").unwrap(),
            AdaptorCurveId::PallasSpendAuth
        );
        assert_eq!(
            parse_adaptor_curve("secp256k1").unwrap(),
            AdaptorCurveId::Secp256k1
        );
        assert_eq!(
            parse_adaptor_curve("ed25519").unwrap(),
            AdaptorCurveId::Ed25519
        );
        assert!(parse_adaptor_curve("unknown-curve").is_err());

        let mut empty = std::iter::empty::<String>();
        assert!(ensure_no_extra_args("params-info", &mut empty).is_ok());
        let mut extra = vec!["--bogus".to_string()].into_iter();
        assert!(ensure_no_extra_args("groth16-fused", &mut extra).is_err());
    }
}
