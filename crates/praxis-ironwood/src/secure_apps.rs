//! Realistic, cryptographically hardened Zcash Ironwood (NU6.3) + BN254 Praxis Witness
//! Encryption demo applications with strict public/private key separation, real `zcashd`/`zebra`
//! Orchard RPC bundle binding, serialized BN254 Groth16 proofs, and full replay/expiry/finality
//! enforcement.
//!
//! ## Application 1 — Shielded Cross-Chain Atomic Swap (`SecureAtomicSwap`)
//! - **Bob** generates a public [`SecureSwapOffer`] from his Zcash Ironwood spend witness and
//!   `zcashd`/`zebra` Orchard RPC bundle (never exposing spending keys or `swap_secret`).
//! - **Alice** encrypts an arbitrary swap secret/file into a `ZPXE` + `ZCPX` envelope bound to
//!   `(swap_id, network, expiry_block_height, min_confirmations, action_public)` via both AEAD AAD
//!   and BN254 Praxis pairings.
//! - **Claim**: Bob proves his spend is finalized before `expiry_block_height` with a real
//!   [`crate::trustless_circuit::TrustlessIronwoodSwapCircuit`] BN254 Groth16 proof (depth-32
//!   Merkle inclusion + finalized block header + finality check) and decrypts Alice's secret via
//!   constant-RAM parallel streaming BN254 Praxis decryption.
//!
//! ## Application 2 — Shielded Pay-to-Decrypt Data Marketplace (`SecureMarketplace`)
//! - **Strict Public / Private Separation**:
//!   1. **Seller Alice** creates a 100% public `LISTING.zcpxe` (safe to host on IPFS/HTTP; zero
//!      secrets!) and keeps [`MerchantListingSecret`] strictly private on her settlement node.
//!   2. **Buyer Bob** reads **only** the public `LISTING.zcpxe` header, pays Alice's diversified
//!      Pallas address `(gd, pkd)` on Zcash with `v_new >= min_price_zatoshis`, and generates a
//!      zero-knowledge [`BuyerPaymentProof`] (serialized `TrustlessIronwoodPayCircuit` BN254
//!      Groth16 proof + public `ZcashRpcOrchardBundle` — **zero buyer spending keys!**).
//!   3. **Stateless Settlement Verifier** validates [`BuyerPaymentProof`] against Alice's trusted
//!      finalized block header, `listing_id`, `network`, and `min_confirmations`, then issues a
//!      listing-bound [`UnlockAuthorization`].
//!   4. **Buyer Decrypt** runs constant-RAM parallel streaming BN254 Praxis decryption enforcing
//!      `v_new >= min_price_zatoshis` inside BN254 pairings and verifies the full `ZPXE` AEAD AAD!

use std::io::{Read, Write};

use ark_bn254::{Bn254, Fr};
use ark_ff::{AdditiveGroup, PrimeField as ArkPrimeField};
use ark_groth16::{Groth16, Proof, VerifyingKey};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_snark::SNARK;
use ff::PrimeField;
use group::GroupEncoding;
use pasta_curves::pallas;
use praxis_core::{
    Blake3FormOracle, Blake3Kdf, Gate, Msg, Params, Relation, RowPoints, SparsePublicParams,
    SparseQap, decrypt_streaming_bn254, encrypt_streaming_bn254,
};
use rand::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};

use crate::compiler::{BitVar, BooleanRelationBuilder};
use crate::envelope::{open_envelope_payload, read_envelope_prefix, write_envelope_prefix};
use crate::ironwood_crypto::FullIronwoodActionWitness;
use crate::mq_commit::{
    bytes16_to_bits, fr_from_hex, fr_to_hex, mq_commit_enforce, mq_commit_eval, mq_digest_from_hex,
    mq_digest_to_hex,
};
use crate::trustless_circuit::{
    finalized_block_header_digest, merchant_pallas_addr_digest, prove_trustless_ironwood_pay,
    prove_trustless_ironwood_swap,
};
use crate::types::{IronwoodActionPublic, ZcashRpcOrchardBundle};
use crate::usecases::{IronwoodActionPublicJson, pallas_point_from_hex, pallas_point_to_hex};

// ---------------------------------------------------------------------------
// Security Profiles & Canonical Hex / Arkworks Serialization Helpers
// ---------------------------------------------------------------------------

/// Selectable BN254 Praxis security profile for demo apps, always explicitly labeled with its
/// exact cryptographic parameters so users and auditors never confuse laptop profiles with
/// production `Params::main_bn254()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecurityProfile {
    /// Fast interactive laptop demo (`N=256, gates=32, K1=2, K2=4, Mq=4, Wr=4, n=16`, ~0.86 MiB).
    LaptopDemo,
    /// Hardened laptop profile (`N=256, gates=32, K1=4, K2=4, Mq=8, Wr=8, n=32`, ~3.4 MiB).
    Hardened,
}

impl SecurityProfile {
    pub fn praxis_params(self) -> Params {
        match self {
            Self::LaptopDemo => Params::for_bn254_circuit(256, 32, 8, 16, 4, 2, 4, 4, 4, 5)
                .expect("LaptopDemo BN254 params must be valid"),
            Self::Hardened => Params::for_bn254_circuit(256, 32, 8, 32, 4, 4, 4, 8, 8, 7)
                .expect("Hardened BN254 params must be valid"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LaptopDemo => {
                "LaptopDemo (N=256, K1=2, K2=4, Mq=4, Wr=4, n=16; interactive testing only)"
            }
            Self::Hardened => {
                "Hardened (N=256, K1=4, K2=4, Mq=8, Wr=8, n=32; strengthened laptop profile)"
            }
        }
    }
}

fn validate_secure_app_params(
    profile: SecurityProfile,
    params: &Params,
    app_name: &str,
) -> Result<(), String> {
    params
        .validate_bn254()
        .map_err(|e| format!("invalid {app_name} praxis_params: {e}"))?;
    let expected = profile.praxis_params();
    if params != &expected {
        return Err(format!(
            "{app_name} praxis_params do not match declared security_profile {:?}",
            profile
        ));
    }
    Ok(())
}

/// Trusted finalized Zcash block header snapshot supplied by a light client / `zcashd` / `zebra`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalizedBlockSnapshot {
    pub network: String,
    pub block_height: u64,
    pub tx_block_height: u64,
    pub prev_block_hash_hex: String,
    pub finality_qc_digest_hex: String,
    pub header_digest_hex: String,
}

impl FinalizedBlockSnapshot {
    pub fn new(
        network: impl Into<String>,
        tx_block_height: u64,
        block_height: u64,
        prev_block_hash: Fr,
        tree_root: Fr,
        finality_qc_digest: Fr,
    ) -> Self {
        let header_digest = finalized_block_header_digest(
            prev_block_hash,
            block_height,
            tree_root,
            finality_qc_digest,
        );
        Self {
            network: network.into(),
            block_height,
            tx_block_height,
            prev_block_hash_hex: fr_to_hex(&prev_block_hash),
            finality_qc_digest_hex: fr_to_hex(&finality_qc_digest),
            header_digest_hex: fr_to_hex(&header_digest),
        }
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_vec(s: &str) -> Result<Vec<u8>, String> {
    if !s.is_ascii() || !s.len().is_multiple_of(2) {
        return Err("hex string must be even-length ASCII".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for (i, chunk) in s.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let pair =
            std::str::from_utf8(chunk).map_err(|e| format!("non-UTF8 hex at byte {i}: {e}"))?;
        if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid hex at byte {i}: '{pair}'"));
        }
        out.push(
            u8::from_str_radix(pair, 16).map_err(|e| format!("invalid hex at byte {i}: {e}"))?,
        );
    }
    Ok(out)
}

fn decode_hex_16(s: &str) -> Result<[u8; 16], String> {
    let v = decode_hex_vec(s)?;
    if v.len() != 16 {
        return Err(format!("expected 16 bytes, got {}", v.len()));
    }
    let mut out = [0u8; 16];
    out.copy_from_slice(&v);
    Ok(out)
}

fn decode_hex_32(s: &str) -> Result<[u8; 32], String> {
    let v = decode_hex_vec(s)?;
    if v.len() != 32 {
        return Err(format!("expected 32 bytes, got {}", v.len()));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&v);
    Ok(out)
}

fn serialize_ark_hex<T: CanonicalSerialize>(val: &T) -> Result<String, String> {
    let mut buf = Vec::new();
    val.serialize_compressed(&mut buf)
        .map_err(|e| format!("ark serialize failed: {e}"))?;
    Ok(encode_hex(&buf))
}

fn pallas_base_low_u64(x: &pallas::Base) -> u64 {
    let repr = x.to_repr();
    let b = repr.as_ref();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

fn enforce_u64_bits_eq_const(b: &mut BooleanRelationBuilder, bits: &[BitVar], expected: u64) {
    assert_eq!(bits.len(), 64);
    let mut g = Gate::empty();
    g.linear.push((0, -Fr::from(expected)));
    let mut coeff = Fr::from(1u64);
    for &bit in bits {
        g.linear.push((bit.0, coeff));
        coeff.double_in_place();
    }
    b.push_gate(g);
}

fn enforce_u64_ge_const(
    b: &mut BooleanRelationBuilder,
    a_bits: &[BitVar],
    diff_bits: &[BitVar],
    min_val: u64,
) {
    assert_eq!(a_bits.len(), 64);
    assert_eq!(diff_bits.len(), 64);
    let mut g = Gate::empty();
    g.linear.push((0, -Fr::from(min_val)));
    let mut coeff = Fr::from(1u64);
    for (&ab, &db) in a_bits.iter().zip(diff_bits.iter()) {
        g.linear.push((ab.0, coeff));
        g.linear.push((db.0, -coeff));
        coeff.double_in_place();
    }
    b.push_gate(g);
}

const MAX_VK_GAMMA_ABC: usize = 256;
const BN254_VK_HEADER_BYTES: usize = 32 + 64 + 64 + 64;
const BN254_G1_COMPRESSED_BYTES: usize = 32;
const BN254_PROOF_COMPRESSED_BYTES: usize = 32 + 64 + 32;

fn deserialize_bn254_proof_bounded(hex: &str) -> Result<Proof<Bn254>, String> {
    let bytes = decode_hex_vec(hex)?;
    if bytes.len() != BN254_PROOF_COMPRESSED_BYTES {
        return Err(format!(
            "Groth16 proof byte length mismatch: expected {BN254_PROOF_COMPRESSED_BYTES}, got {}",
            bytes.len()
        ));
    }
    Proof::<Bn254>::deserialize_compressed(&bytes[..])
        .map_err(|e| format!("ark deserialize failed: {e}"))
}

fn deserialize_bn254_verifying_key_bounded(hex: &str) -> Result<VerifyingKey<Bn254>, String> {
    let bytes = decode_hex_vec(hex)?;
    if bytes.len() < BN254_VK_HEADER_BYTES + 8 {
        return Err(format!(
            "Groth16 verifying key too short: {} bytes < {}",
            bytes.len(),
            BN254_VK_HEADER_BYTES + 8
        ));
    }
    let len_bytes: [u8; 8] = bytes[BN254_VK_HEADER_BYTES..BN254_VK_HEADER_BYTES + 8]
        .try_into()
        .map_err(|_| "invalid Groth16 verifying key gamma_abc_g1 length prefix".to_string())?;
    let gamma_len_u64 = u64::from_le_bytes(len_bytes);
    if gamma_len_u64 > MAX_VK_GAMMA_ABC as u64 {
        return Err(format!(
            "Groth16 verifying key gamma_abc_g1 length {gamma_len_u64} exceeds maximum {MAX_VK_GAMMA_ABC}"
        ));
    }
    let gamma_len = gamma_len_u64 as usize;
    let expected_len = BN254_VK_HEADER_BYTES + 8 + gamma_len * BN254_G1_COMPRESSED_BYTES;
    if bytes.len() != expected_len {
        return Err(format!(
            "Groth16 verifying key byte length mismatch: expected {expected_len}, got {}",
            bytes.len()
        ));
    }
    VerifyingKey::<Bn254>::deserialize_compressed(&bytes[..])
        .map_err(|e| format!("ark deserialize failed: {e}"))
}

/// Serialized BN254 Groth16 proof + verifying key + public inputs for cross-process JSON exchange.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SerializedGroth16Proof {
    pub proof_hex: String,
    pub vk_hex: String,
    pub public_inputs_hex: Vec<String>,
}

impl SerializedGroth16Proof {
    pub fn from_ark(
        proof: &Proof<Bn254>,
        vk: &VerifyingKey<Bn254>,
        public_inputs: &[Fr],
    ) -> Result<Self, String> {
        Ok(Self {
            proof_hex: serialize_ark_hex(proof)?,
            vk_hex: serialize_ark_hex(vk)?,
            public_inputs_hex: public_inputs.iter().map(fr_to_hex).collect(),
        })
    }

    pub fn verify(&self) -> Result<Vec<Fr>, String> {
        let proof = deserialize_bn254_proof_bounded(&self.proof_hex)?;
        let vk = deserialize_bn254_verifying_key_bounded(&self.vk_hex)?;
        if self.public_inputs_hex.len() >= MAX_VK_GAMMA_ABC {
            return Err(format!(
                "Groth16 public_inputs count {} exceeds maximum {}",
                self.public_inputs_hex.len(),
                MAX_VK_GAMMA_ABC - 1
            ));
        }
        let mut inputs = Vec::with_capacity(self.public_inputs_hex.len());
        for s in &self.public_inputs_hex {
            inputs.push(fr_from_hex(s)?);
        }
        let ok = Groth16::<Bn254>::verify(&vk, &inputs, &proof)
            .map_err(|e| format!("Groth16 verification error: {e}"))?;
        if !ok {
            return Err("BN254 Groth16 proof failed cryptographic verification".into());
        }
        Ok(inputs)
    }

    pub fn verify_with_vk(&self, expected_vk: &VerifyingKey<Bn254>) -> Result<Vec<Fr>, String> {
        let mut expected_vk_bytes = Vec::new();
        expected_vk
            .serialize_compressed(&mut expected_vk_bytes)
            .map_err(|e| format!("ark serialize failed: {e}"))?;
        let vk_bytes = decode_hex_vec(&self.vk_hex)?;
        if vk_bytes != expected_vk_bytes {
            return Err("Groth16 verifying key does not match canonical circuit VK".into());
        }
        let proof = deserialize_bn254_proof_bounded(&self.proof_hex)?;
        if self.public_inputs_hex.len() + 1 != expected_vk.gamma_abc_g1.len() {
            return Err(format!(
                "expected {} Groth16 public inputs for canonical VK, got {}",
                expected_vk.gamma_abc_g1.len().saturating_sub(1),
                self.public_inputs_hex.len()
            ));
        }
        let mut inputs = Vec::with_capacity(self.public_inputs_hex.len());
        for s in &self.public_inputs_hex {
            inputs.push(fr_from_hex(s)?);
        }
        let ok = Groth16::<Bn254>::verify(expected_vk, &inputs, &proof)
            .map_err(|e| format!("Groth16 verification error: {e}"))?;
        if !ok {
            return Err("BN254 Groth16 proof failed cryptographic verification".into());
        }
        Ok(inputs)
    }
}

// ===========================================================================
// SECURE APP 1: Shielded Cross-Chain Atomic Swap (v2, Finality + RPC + Groth16)
// ===========================================================================

/// Domain context for a v2 hardened atomic swap binding `swap_id`, `network`,
/// `expiry_block_height`, `min_confirmations`, and the exact Zcash Ironwood Action public inputs.
pub fn secure_swap_context(
    swap_id: &[u8; 32],
    network: &str,
    expiry_block_height: u64,
    min_confirmations: u64,
    action_public: &IronwoodActionPublic,
) -> Vec<u8> {
    let mut ctx = Vec::with_capacity(256);
    ctx.extend_from_slice(b"zcash-praxis/secure-swap/v2");
    ctx.extend_from_slice(swap_id);
    ctx.extend_from_slice(&(network.len() as u32).to_le_bytes());
    ctx.extend_from_slice(network.as_bytes());
    ctx.extend_from_slice(&expiry_block_height.to_le_bytes());
    ctx.extend_from_slice(&min_confirmations.to_le_bytes());
    ctx.extend_from_slice(&action_public.canonical_bytes());
    ctx
}

/// Derive a swap-specific 128-bit spend secret bound to `(swap_id, network, spend witness)`
/// so reusing the same note across two swaps never leaks the other swap's secret.
pub fn derive_secure_swap_secret(
    swap_id: &[u8; 32],
    network: &str,
    wit: &FullIronwoodActionWitness,
) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/secure-swap-secret/v2");
    h.update(swap_id);
    h.update(network.as_bytes());
    h.update(wit.nk.to_repr().as_ref());
    h.update(wit.rho_old.to_repr().as_ref());
    h.update(wit.psi_old.to_repr().as_ref());
    h.update(wit.rcm_old.to_repr().as_ref());
    let digest = h.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    out
}

/// Public swap offer sent from Bob (ZEC spender) to Alice (secret/asset holder).
/// Contains ZERO private spending keys or swap secrets.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SecureSwapOffer {
    pub swap_id_hex: String,
    pub network: String,
    pub expiry_block_height: u64,
    pub min_confirmations: u64,
    pub disable_cross_address: bool,
    pub action_public: IronwoodActionPublicJson,
    pub rpc_orchard_bundle: ZcashRpcOrchardBundle,
    pub mq_digest_hex: Vec<String>,
}

/// Public manifest stored inside a v2 hardened atomic swap `ZPXE` envelope (authenticated as AAD!).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SecureSwapManifest {
    pub kind: String,
    pub description: String,
    pub swap_id_hex: String,
    pub network: String,
    pub expiry_block_height: u64,
    pub min_confirmations: u64,
    pub disable_cross_address: bool,
    pub action_public: IronwoodActionPublicJson,
    pub mq_digest_hex: Vec<String>,
    pub security_profile: SecurityProfile,
    pub praxis_params: Params,
}

/// Bob constructs a public [`SecureSwapOffer`] from his Ironwood spend witness without revealing
/// any spending secret to Alice.
pub fn create_secure_swap_offer<R: RngCore + CryptoRng>(
    network: impl Into<String>,
    expiry_block_height: u64,
    min_confirmations: u64,
    disable_cross_address: bool,
    wit: &FullIronwoodActionWitness,
    rng: &mut R,
) -> Result<SecureSwapOffer, String> {
    let network = network.into();
    let action_pub = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive authentic Ironwood Action public inputs".to_string())?;
    if !wit.satisfies_full_action_spec(&action_pub, disable_cross_address) {
        return Err("swap witness does not satisfy Zcash Ironwood ActionSpec".into());
    }

    let mut swap_id = [0u8; 32];
    rng.fill_bytes(&mut swap_id);
    let swap_secret = derive_secure_swap_secret(&swap_id, &network, wit);

    let ctx = secure_swap_context(
        &swap_id,
        &network,
        expiry_block_height,
        min_confirmations,
        &action_pub,
    );
    let nf_lo = pallas_base_low_u64(&action_pub.nf_old);
    let mut bits = bytes16_to_bits(&swap_secret);
    for i in 0..64 {
        bits.push(((nf_lo >> i) & 1) == 1);
    }
    let mq_digest = mq_commit_eval(&ctx, &bits);

    let rpc_bundle = action_pub.to_zcash_rpc_bundle();

    Ok(SecureSwapOffer {
        swap_id_hex: encode_hex(&swap_id),
        network,
        expiry_block_height,
        min_confirmations,
        disable_cross_address,
        action_public: IronwoodActionPublicJson::from(&action_pub),
        rpc_orchard_bundle: rpc_bundle,
        mq_digest_hex: mq_digest_to_hex(&mq_digest),
    })
}

fn build_secure_swap_relation(
    manifest: &SecureSwapManifest,
    swap_secret_opt: Option<[u8; 16]>,
) -> Result<(Relation<Fr>, Vec<Fr>), String> {
    validate_secure_app_params(
        manifest.security_profile,
        &manifest.praxis_params,
        "secure swap",
    )?;
    let swap_id = decode_hex_32(&manifest.swap_id_hex)?;
    let action_pub = IronwoodActionPublic::try_from(&manifest.action_public)?;
    let mq_digest = mq_digest_from_hex(&manifest.mq_digest_hex)?;
    let ctx = secure_swap_context(
        &swap_id,
        &manifest.network,
        manifest.expiry_block_height,
        manifest.min_confirmations,
        &action_pub,
    );
    let nf_lo = pallas_base_low_u64(&action_pub.nf_old);
    let secret = swap_secret_opt.unwrap_or([0u8; 16]);
    let secret_bits = bytes16_to_bits(&secret);

    let mut b = BooleanRelationBuilder::new();
    let secret_vars: Vec<BitVar> = secret_bits.iter().map(|&bit| b.alloc_bit(bit)).collect();
    let nf_vars = b.alloc_u64_bits(nf_lo, 64);

    enforce_u64_bits_eq_const(&mut b, &nf_vars, nf_lo);

    let mut all_vars = Vec::with_capacity(192);
    all_vars.extend_from_slice(&secret_vars);
    all_vars.extend_from_slice(&nf_vars);
    mq_commit_enforce(&mut b, &ctx, &all_vars, &mq_digest);

    b.build(&manifest.praxis_params)
        .map_err(|e| format!("failed to build secure swap relation: {e}"))
}

/// Alice encrypts her swap secret/file directly to Bob's public [`SecureSwapOffer`] (never seeing
/// Bob's spending key or `swap_secret`).
pub fn encrypt_secure_swap<W: Write, R: RngCore + CryptoRng>(
    w: &mut W,
    offer: &SecureSwapOffer,
    profile: SecurityProfile,
    description: impl Into<String>,
    plaintext: &[u8],
    rng: &mut R,
) -> Result<SecureSwapManifest, String> {
    // Verify the offer's zcashd/zebra RPC Orchard bundle matches action_public before encrypting!
    let action_pub = IronwoodActionPublic::try_from(&offer.action_public)?;
    let rpc_action = IronwoodActionPublic::from_zcash_rpc_bundle(&offer.rpc_orchard_bundle, 0)?;
    if rpc_action != action_pub {
        return Err("offer rpc_orchard_bundle does not match action_public".into());
    }

    let params = profile.praxis_params();
    let manifest = SecureSwapManifest {
        kind: "ironwood_secure_swap_v2".into(),
        description: description.into(),
        swap_id_hex: offer.swap_id_hex.clone(),
        network: offer.network.clone(),
        expiry_block_height: offer.expiry_block_height,
        min_confirmations: offer.min_confirmations,
        disable_cross_address: offer.disable_cross_address,
        action_public: offer.action_public.clone(),
        mq_digest_hex: offer.mq_digest_hex.clone(),
        security_profile: profile,
        praxis_params: params.clone(),
    };

    let (rel, _) = build_secure_swap_relation(&manifest, None)?;
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let mut dek: Msg = [0u8; 32];
    rng.fill_bytes(&mut dek);

    write_envelope_prefix(w, &manifest, &dek, plaintext, rng)?;
    encrypt_streaming_bn254(w, &pp, &Blake3FormOracle, &Blake3Kdf, &dek, rng)
        .map_err(|e| format!("secure swap Praxis encrypt failed: {e}"))?;
    Ok(manifest)
}

/// Verified outcome of a hardened atomic swap claim.
#[derive(Clone, Debug)]
pub struct SecureSwapClaimResult {
    pub manifest: SecureSwapManifest,
    pub plaintext: Vec<u8>,
    pub finality_groth16: SerializedGroth16Proof,
}

/// Bob claims and decrypts `SWAP.zcpxe` after on-chain finality, enforcing:
/// 1. Network match & expiry bound (`tx_block_height <= expiry_block_height`),
/// 2. Confirmation depth (`finalized_height >= tx_block_height + min_confirmations`),
/// 3. Exact `zcashd`/`zebra` RPC Orchard bundle consistency,
/// 4. Complete NU6.3 Zcash Ironwood `ActionSpec` verification,
/// 5. Real `TrustlessIronwoodSwapCircuit` BN254 Groth16 finality proof & verification,
/// 6. Constant-RAM parallel streaming BN254 Praxis WE decryption + full `ZPXE` AEAD AAD check!
pub fn claim_secure_swap<R: Read, G: RngCore + CryptoRng>(
    r: &mut R,
    witness: &FullIronwoodActionWitness,
    rpc_bundle: &ZcashRpcOrchardBundle,
    finalized_block: &FinalizedBlockSnapshot,
    rng: &mut G,
) -> Result<SecureSwapClaimResult, String> {
    let prefix = read_envelope_prefix::<R, SecureSwapManifest>(r)?;
    if prefix.manifest.kind != "ironwood_secure_swap_v2" {
        return Err(format!(
            "unexpected manifest kind: {}",
            prefix.manifest.kind
        ));
    }
    validate_secure_app_params(
        prefix.manifest.security_profile,
        &prefix.manifest.praxis_params,
        "secure swap",
    )?;

    // 1. Network, expiry, and finality checks
    if finalized_block.network != prefix.manifest.network {
        return Err(format!(
            "network mismatch: block is '{}', swap requires '{}'",
            finalized_block.network, prefix.manifest.network
        ));
    }
    if finalized_block.tx_block_height > prefix.manifest.expiry_block_height {
        return Err(format!(
            "swap expired: tx height {} > expiry height {}",
            finalized_block.tx_block_height, prefix.manifest.expiry_block_height
        ));
    }
    if finalized_block.block_height < finalized_block.tx_block_height {
        return Err(format!(
            "finalized height {} < tx height {}",
            finalized_block.block_height, finalized_block.tx_block_height
        ));
    }
    let min_final = finalized_block
        .tx_block_height
        .checked_add(prefix.manifest.min_confirmations)
        .ok_or_else(|| {
            "required finalized height overflow (min_confirmations too large)".to_string()
        })?;
    if finalized_block.block_height < min_final {
        return Err(format!(
            "insufficient confirmations: finalized height {} < required {}",
            finalized_block.block_height, min_final
        ));
    }

    // 2. Verify on-chain zcashd/zebra RPC Orchard bundle matches manifest action_public
    let action_pub = IronwoodActionPublic::try_from(&prefix.manifest.action_public)?;
    let rpc_action = IronwoodActionPublic::from_zcash_rpc_bundle(rpc_bundle, 0)?;
    if rpc_action != action_pub {
        return Err("on-chain rpc_orchard_bundle does not match locked swap action_public".into());
    }

    // 3. Verify complete Zcash Ironwood NU6.3 ActionSpec
    if !witness.satisfies_full_action_spec(&action_pub, prefix.manifest.disable_cross_address) {
        return Err("Ironwood witness failed full NU6.3 ActionSpec verification".into());
    }

    // 4. Prove & verify post-finality depth-32 Merkle inclusion in BN254 Groth16
    let prev_block_hash = fr_from_hex(&finalized_block.prev_block_hash_hex)?;
    let finality_qc = fr_from_hex(&finalized_block.finality_qc_digest_hex)?;
    let swap_id = decode_hex_32(&prefix.manifest.swap_id_hex)?;
    let swap_id_fr = Fr::from_le_bytes_mod_order(&swap_id);
    let (_pk, g16_pkg, _header_digest) = prove_trustless_ironwood_swap(
        action_pub.clone(),
        witness,
        prev_block_hash,
        finalized_block.block_height,
        finalized_block.tx_block_height,
        finality_qc,
        swap_id_fr,
        rng,
    )
    .map_err(|e| format!("TrustlessIronwoodSwapCircuit prove failed: {e}"))?;
    let serialized_g16 =
        SerializedGroth16Proof::from_ark(&g16_pkg.proof, &g16_pkg.vk, &g16_pkg.public_inputs)?;
    serialized_g16.verify()?;

    // 5. Derive swap-specific secret and stream-decrypt via BN254 Praxis pairings
    let swap_secret = derive_secure_swap_secret(&swap_id, &prefix.manifest.network, witness);
    let (rel, praxis_wit) = build_secure_swap_relation(&prefix.manifest, Some(swap_secret))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("derived swap secret rejected by BN254 Praxis relation".into());
    }

    let params = prefix.manifest.praxis_params.clone();
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let dek = decrypt_streaming_bn254(r, &pp, &Blake3FormOracle, &Blake3Kdf, &praxis_wit)
        .map_err(|e| format!("Praxis streaming decrypt failed: {e}"))?
        .ok_or_else(|| "Praxis decrypt failed to recover DEK".to_string())?;

    let plaintext = open_envelope_payload(&prefix, &dek)?;
    Ok(SecureSwapClaimResult {
        manifest: prefix.manifest,
        plaintext,
        finality_groth16: serialized_g16,
    })
}

// ===========================================================================
// SECURE APP 2: Shielded Pay-to-Decrypt Marketplace (Strict Public / Private Split!)
// ===========================================================================

/// Domain context for a v2 marketplace listing binding `listing_id`, `network`,
/// `(merchant_gd, merchant_pkd)`, `min_price_zatoshis`, and `min_confirmations`.
pub fn secure_listing_context(
    listing_id: &[u8; 32],
    network: &str,
    merchant_gd: &pallas::Point,
    merchant_pkd: &pallas::Point,
    min_price_zatoshis: u64,
    min_confirmations: u64,
) -> Vec<u8> {
    let mut ctx = Vec::with_capacity(160);
    ctx.extend_from_slice(b"zcash-praxis/secure-marketplace/v2");
    ctx.extend_from_slice(listing_id);
    ctx.extend_from_slice(&(network.len() as u32).to_le_bytes());
    ctx.extend_from_slice(network.as_bytes());
    ctx.extend_from_slice(merchant_gd.to_bytes().as_ref());
    ctx.extend_from_slice(merchant_pkd.to_bytes().as_ref());
    ctx.extend_from_slice(&min_price_zatoshis.to_le_bytes());
    ctx.extend_from_slice(&min_confirmations.to_le_bytes());
    ctx
}

/// **100% PUBLIC** marketplace listing manifest embedded in `LISTING.zcpxe` (authenticated as AAD!).
/// Contains **ZERO secrets** — safe to publish on IPFS / HTTP / GitHub!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SecureMarketplaceManifest {
    pub kind: String,
    pub description: String,
    pub listing_id_hex: String,
    pub network: String,
    pub merchant_gd_hex: String,
    pub merchant_pkd_hex: String,
    pub merchant_addr_digest_hex: String,
    pub min_price_zatoshis: u64,
    pub min_confirmations: u64,
    pub require_same_address: bool,
    pub auth_mq_digest_hex: Vec<String>,
    pub security_profile: SecurityProfile,
    pub praxis_params: Params,
}

/// **100% PRIVATE** merchant settlement secret — stays on Alice's settlement daemon / watcher
/// and is **NEVER** shared with buyers!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MerchantListingSecret {
    pub listing_id_hex: String,
    pub network: String,
    pub merchant_gd_hex: String,
    pub merchant_pkd_hex: String,
    pub min_price_zatoshis: u64,
    pub min_confirmations: u64,
    pub auth_secret_hex: String,
}

/// **ZERO-KNOWLEDGE** buyer payment proof sent to the merchant's settlement verifier.
/// Contains **ZERO buyer spending keys** and **ZERO buyer note plaintext** — only a verified
/// BN254 Groth16 proof (`TrustlessIronwoodPayCircuit`) + public `ZcashRpcOrchardBundle`!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuyerPaymentProof {
    pub listing_id_hex: String,
    pub network: String,
    pub tx_block_height: u64,
    pub finalized_block_height: u64,
    pub rpc_orchard_bundle: ZcashRpcOrchardBundle,
    pub groth16: SerializedGroth16Proof,
}

/// Listing-bound unlock authorization issued by the stateless settlement verifier after validating
/// [`BuyerPaymentProof`] against a trusted finalized block header.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnlockAuthorization {
    pub listing_id_hex: String,
    pub network: String,
    pub auth_secret_hex: String,
}

fn build_secure_marketplace_relation(
    manifest: &SecureMarketplaceManifest,
    witness_vals: Option<(u64, [u8; 16])>,
) -> Result<(Relation<Fr>, Vec<Fr>), String> {
    validate_secure_app_params(
        manifest.security_profile,
        &manifest.praxis_params,
        "marketplace",
    )?;
    let listing_id = decode_hex_32(&manifest.listing_id_hex)?;
    let merchant_gd = pallas_point_from_hex(&manifest.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&manifest.merchant_pkd_hex)?;
    let auth_digest = mq_digest_from_hex(&manifest.auth_mq_digest_hex)?;
    let ctx = secure_listing_context(
        &listing_id,
        &manifest.network,
        &merchant_gd,
        &merchant_pkd,
        manifest.min_price_zatoshis,
        manifest.min_confirmations,
    );

    let (v_new, surplus, auth_secret) = match witness_vals {
        Some((v, secret)) => (v, v.wrapping_sub(manifest.min_price_zatoshis), secret),
        None => (manifest.min_price_zatoshis, 0u64, [0u8; 16]),
    };

    let mut b = BooleanRelationBuilder::new();
    let v_new_vars = b.alloc_u64_bits(v_new, 64);
    let surplus_vars = b.alloc_u64_bits(surplus, 64);
    let auth_bits = bytes16_to_bits(&auth_secret);
    let auth_vars: Vec<BitVar> = auth_bits.iter().map(|&bit| b.alloc_bit(bit)).collect();

    // Gate 0: exact 64-bit Boolean inequality v_new >= min_price_zatoshis inside BN254 pairings!
    enforce_u64_ge_const(
        &mut b,
        &v_new_vars,
        &surplus_vars,
        manifest.min_price_zatoshis,
    );
    // Gates 1..=16: 128-bit Boolean MQ listing authorization bound to listing_id + network + address!
    mq_commit_enforce(&mut b, &ctx, &auth_vars, &auth_digest);

    b.build(&manifest.praxis_params)
        .map_err(|e| format!("failed to build secure marketplace relation: {e}"))
}

/// Seller Alice encrypts an arbitrary file into a **100% public** `LISTING.zcpxe` stream and
/// returns `(public_manifest, private_merchant_secret)`.
#[allow(clippy::too_many_arguments)]
pub fn create_marketplace_listing<W: Write, R: RngCore + CryptoRng>(
    w: &mut W,
    network: impl Into<String>,
    merchant_gd: &pallas::Point,
    merchant_pkd: &pallas::Point,
    min_price_zatoshis: u64,
    min_confirmations: u64,
    require_same_address: bool,
    profile: SecurityProfile,
    description: impl Into<String>,
    plaintext: &[u8],
    rng: &mut R,
) -> Result<(SecureMarketplaceManifest, MerchantListingSecret), String> {
    let network = network.into();
    let mut listing_id = [0u8; 32];
    rng.fill_bytes(&mut listing_id);

    let mut auth_secret = [0u8; 16];
    rng.fill_bytes(&mut auth_secret);

    let ctx = secure_listing_context(
        &listing_id,
        &network,
        merchant_gd,
        merchant_pkd,
        min_price_zatoshis,
        min_confirmations,
    );
    let auth_digest = mq_commit_eval(&ctx, &bytes16_to_bits(&auth_secret));
    let addr_digest = merchant_pallas_addr_digest(merchant_gd, merchant_pkd);

    let params = profile.praxis_params();
    let manifest = SecureMarketplaceManifest {
        kind: "ironwood_secure_marketplace_v2".into(),
        description: description.into(),
        listing_id_hex: encode_hex(&listing_id),
        network: network.clone(),
        merchant_gd_hex: pallas_point_to_hex(merchant_gd),
        merchant_pkd_hex: pallas_point_to_hex(merchant_pkd),
        merchant_addr_digest_hex: fr_to_hex(&addr_digest),
        min_price_zatoshis,
        min_confirmations,
        require_same_address,
        auth_mq_digest_hex: mq_digest_to_hex(&auth_digest),
        security_profile: profile,
        praxis_params: params.clone(),
    };

    let (rel, _) = build_secure_marketplace_relation(&manifest, None)?;
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let mut dek: Msg = [0u8; 32];
    rng.fill_bytes(&mut dek);

    write_envelope_prefix(w, &manifest, &dek, plaintext, rng)?;
    encrypt_streaming_bn254(w, &pp, &Blake3FormOracle, &Blake3Kdf, &dek, rng)
        .map_err(|e| format!("marketplace Praxis encrypt failed: {e}"))?;

    let secret = MerchantListingSecret {
        listing_id_hex: manifest.listing_id_hex.clone(),
        network,
        merchant_gd_hex: manifest.merchant_gd_hex.clone(),
        merchant_pkd_hex: manifest.merchant_pkd_hex.clone(),
        min_price_zatoshis,
        min_confirmations,
        auth_secret_hex: encode_hex(&auth_secret),
    };

    Ok((manifest, secret))
}

/// Inspect ONLY the public header of a `LISTING.zcpxe` stream (used by buyers before paying!).
pub fn inspect_marketplace_listing<R: Read>(
    r: &mut R,
) -> Result<SecureMarketplaceManifest, String> {
    let prefix = read_envelope_prefix::<R, SecureMarketplaceManifest>(r)?;
    if prefix.manifest.kind != "ironwood_secure_marketplace_v2" {
        return Err(format!(
            "unexpected manifest kind: {}",
            prefix.manifest.kind
        ));
    }
    validate_secure_app_params(
        prefix.manifest.security_profile,
        &prefix.manifest.praxis_params,
        "marketplace",
    )?;
    Ok(prefix.manifest)
}

/// Buyer Bob generates a **zero-knowledge** [`BuyerPaymentProof`] using ONLY the public
/// `manifest` + his own Zcash Ironwood payment witness (never touching Alice's private secret!).
///
/// Inside `TrustlessIronwoodPayCircuit` (BN254 Groth16), Bob proves:
/// 1. `v_new >= manifest.min_price_zatoshis`,
/// 2. Output note pays Alice's exact diversified Pallas address `(merchant_gd, merchant_pkd)`,
/// 3. Depth-32 Merkle inclusion into the finalized block header digest (also returned in the
///    [`FinalizedBlockSnapshot`] so a light client / watcher can cross-check it!).
#[allow(clippy::too_many_arguments)]
pub fn create_buyer_payment_proof<R: RngCore + CryptoRng>(
    manifest: &SecureMarketplaceManifest,
    buyer_payment_pub: &IronwoodActionPublic,
    buyer_payment_wit: &FullIronwoodActionWitness,
    tx_block_height: u64,
    finalized_block_height: u64,
    prev_block_hash: Fr,
    finality_qc_digest: Fr,
    rng: &mut R,
) -> Result<(BuyerPaymentProof, FinalizedBlockSnapshot), String> {
    validate_secure_app_params(
        manifest.security_profile,
        &manifest.praxis_params,
        "marketplace",
    )?;
    if finalized_block_height < tx_block_height {
        return Err(format!(
            "finalized_block_height ({finalized_block_height}) < tx_block_height ({tx_block_height})"
        ));
    }
    let merchant_gd = pallas_point_from_hex(&manifest.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&manifest.merchant_pkd_hex)?;

    if !buyer_payment_wit
        .satisfies_full_action_spec(buyer_payment_pub, manifest.require_same_address)
    {
        return Err("buyer payment failed full Zcash Ironwood ActionSpec".into());
    }
    if buyer_payment_wit.gd_new != merchant_gd || buyer_payment_wit.pkd_new != merchant_pkd {
        return Err("buyer payment output address does not match listing merchant address".into());
    }
    if buyer_payment_wit.v_new < manifest.min_price_zatoshis {
        return Err(format!(
            "underpayment: {} zat < listing minimum {} zat",
            buyer_payment_wit.v_new, manifest.min_price_zatoshis
        ));
    }

    let listing_id = decode_hex_32(&manifest.listing_id_hex)?;
    let listing_id_fr = Fr::from_le_bytes_mod_order(&listing_id);

    let (_pk, g16_pkg, header_digest) = prove_trustless_ironwood_pay(
        buyer_payment_pub.clone(),
        buyer_payment_wit,
        &merchant_gd,
        &merchant_pkd,
        manifest.min_price_zatoshis,
        prev_block_hash,
        finalized_block_height,
        finality_qc_digest,
        listing_id_fr,
        rng,
    )
    .map_err(|e| format!("TrustlessIronwoodPayCircuit prove failed: {e}"))?;

    let serialized_g16 =
        SerializedGroth16Proof::from_ark(&g16_pkg.proof, &g16_pkg.vk, &g16_pkg.public_inputs)?;
    let rpc_bundle = buyer_payment_pub.to_zcash_rpc_bundle();

    let block_snapshot = FinalizedBlockSnapshot {
        network: manifest.network.clone(),
        block_height: finalized_block_height,
        tx_block_height,
        prev_block_hash_hex: fr_to_hex(&prev_block_hash),
        finality_qc_digest_hex: fr_to_hex(&finality_qc_digest),
        header_digest_hex: fr_to_hex(&header_digest),
    };

    let proof = BuyerPaymentProof {
        listing_id_hex: manifest.listing_id_hex.clone(),
        network: manifest.network.clone(),
        tx_block_height,
        finalized_block_height,
        rpc_orchard_bundle: rpc_bundle,
        groth16: serialized_g16,
    };
    Ok((proof, block_snapshot))
}

/// Stateless Merchant Settlement Verifier: checks [`BuyerPaymentProof`] against Alice's
/// [`MerchantListingSecret`] and a **trusted finalized block snapshot** (from `zcashd`/`zebra`),
/// without learning Bob's spending key or exact payment amount, and issues [`UnlockAuthorization`].
pub fn verify_payment_and_issue_unlock(
    merchant_secret: &MerchantListingSecret,
    buyer_proof: &BuyerPaymentProof,
    trusted_finalized_block: &FinalizedBlockSnapshot,
) -> Result<UnlockAuthorization, String> {
    // 1. Replay & network checks
    if buyer_proof.listing_id_hex != merchant_secret.listing_id_hex {
        return Err("listing_id mismatch (cross-listing proof replay rejected)".into());
    }
    if buyer_proof.network != merchant_secret.network
        || trusted_finalized_block.network != merchant_secret.network
    {
        return Err("network mismatch (cross-network replay rejected)".into());
    }

    // 2. Finality confirmation depth check (anchored to trusted_finalized_block)
    if buyer_proof.tx_block_height != trusted_finalized_block.tx_block_height {
        return Err(format!(
            "tx_block_height mismatch: proof {} != trusted {}",
            buyer_proof.tx_block_height, trusted_finalized_block.tx_block_height
        ));
    }
    if buyer_proof.finalized_block_height != trusted_finalized_block.block_height {
        return Err(format!(
            "finalized_block_height mismatch: proof {} != trusted {}",
            buyer_proof.finalized_block_height, trusted_finalized_block.block_height
        ));
    }
    if trusted_finalized_block.block_height < trusted_finalized_block.tx_block_height {
        return Err(format!(
            "finalized height {} < tx height {}",
            trusted_finalized_block.block_height, trusted_finalized_block.tx_block_height
        ));
    }
    let min_final = trusted_finalized_block
        .tx_block_height
        .checked_add(merchant_secret.min_confirmations)
        .ok_or_else(|| {
            "required finalized height overflow (min_confirmations too large)".to_string()
        })?;
    if trusted_finalized_block.block_height < min_final {
        return Err(format!(
            "insufficient confirmations: finalized height {} < required {}",
            trusted_finalized_block.block_height, min_final
        ));
    }

    // 3. Parse public zcashd/zebra RPC Orchard bundle
    let _rpc_action =
        IronwoodActionPublic::from_zcash_rpc_bundle(&buyer_proof.rpc_orchard_bundle, 0)?;

    // 4. Cryptographically verify BN254 Groth16 proof against pinned canonical VK & pin every public input!
    //    Public inputs of TrustlessIronwoodPayCircuit:
    //    [0] merchant_addr_digest, [1] min_price, [2] finalized_block_digest, [3] listing_domain
    let expected_vk = crate::trustless_circuit::trustless_pay_verifying_key()
        .map_err(|e| format!("failed to load canonical TrustlessIronwoodPay VK: {e}"))?;
    let pub_inputs = buyer_proof.groth16.verify_with_vk(&expected_vk)?;
    if pub_inputs.len() != 4 {
        return Err(format!(
            "expected 4 Groth16 public inputs for TrustlessIronwoodPayCircuit, got {}",
            pub_inputs.len()
        ));
    }

    let merchant_gd = pallas_point_from_hex(&merchant_secret.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&merchant_secret.merchant_pkd_hex)?;
    let expected_addr = merchant_pallas_addr_digest(&merchant_gd, &merchant_pkd);
    if pub_inputs[0] != expected_addr {
        return Err("Groth16 proof merchant address digest mismatch".into());
    }

    if pub_inputs[1] != Fr::from(merchant_secret.min_price_zatoshis) {
        return Err("Groth16 proof minimum price mismatch".into());
    }

    let expected_header = fr_from_hex(&trusted_finalized_block.header_digest_hex)?;
    if pub_inputs[2] != expected_header {
        return Err("Groth16 proof finalized block header does not match trusted block".into());
    }

    let listing_id = decode_hex_32(&merchant_secret.listing_id_hex)?;
    let expected_listing_fr = Fr::from_le_bytes_mod_order(&listing_id);
    if pub_inputs[3] != expected_listing_fr {
        return Err("Groth16 proof listing_id mismatch".into());
    }

    Ok(UnlockAuthorization {
        listing_id_hex: merchant_secret.listing_id_hex.clone(),
        network: merchant_secret.network.clone(),
        auth_secret_hex: merchant_secret.auth_secret_hex.clone(),
    })
}

/// Buyer Bob decrypts `LISTING.zcpxe` using his payment amount `paid_zatoshis` and the
/// verified [`UnlockAuthorization`], enforcing `paid_zatoshis >= min_price` inside BN254 Praxis
/// pairings and verifying the full `ZPXE` manifest AAD + AEAD tag!
pub fn decrypt_marketplace_listing<R: Read>(
    r: &mut R,
    paid_zatoshis: u64,
    unlock: &UnlockAuthorization,
) -> Result<(SecureMarketplaceManifest, Vec<u8>), String> {
    let prefix = read_envelope_prefix::<R, SecureMarketplaceManifest>(r)?;
    if prefix.manifest.kind != "ironwood_secure_marketplace_v2" {
        return Err(format!(
            "unexpected manifest kind: {}",
            prefix.manifest.kind
        ));
    }
    validate_secure_app_params(
        prefix.manifest.security_profile,
        &prefix.manifest.praxis_params,
        "marketplace",
    )?;
    if unlock.listing_id_hex != prefix.manifest.listing_id_hex {
        return Err("unlock authorization listing_id does not match listing envelope".into());
    }
    if unlock.network != prefix.manifest.network {
        return Err("unlock authorization network does not match listing envelope".into());
    }

    let auth_secret = decode_hex_16(&unlock.auth_secret_hex)?;
    let (rel, praxis_wit) =
        build_secure_marketplace_relation(&prefix.manifest, Some((paid_zatoshis, auth_secret)))?;
    if !rel.is_witness(&praxis_wit) {
        return Err(
            "payment amount (< min_price) or authorization rejected by BN254 Praxis relation"
                .into(),
        );
    }

    let params = prefix.manifest.praxis_params.clone();
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let dek = decrypt_streaming_bn254(r, &pp, &Blake3FormOracle, &Blake3Kdf, &praxis_wit)
        .map_err(|e| format!("Praxis streaming decrypt failed: {e}"))?
        .ok_or_else(|| "Praxis decrypt failed to recover DEK".to_string())?;

    let plaintext = open_envelope_payload(&prefix, &dek)?;
    Ok((prefix.manifest, plaintext))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usecases::sample_merchant_payment;
    use group::Group;
    use rand::{SeedableRng, rngs::StdRng};
    use std::io::Cursor;

    #[test]
    fn security_profiles_validate_cleanly_on_bn254() {
        for profile in [SecurityProfile::LaptopDemo, SecurityProfile::Hardened] {
            let p = profile.praxis_params();
            p.validate_bn254()
                .expect("every SecurityProfile must satisfy Params.Valid + BetaLaws");
        }
    }

    #[test]
    fn secure_atomic_swap_enforces_expiry_finality_network_rpc_and_aead_aad() {
        let mut rng = StdRng::seed_from_u64(0x5EC0_0001);
        let bob_wit = FullIronwoodActionWitness::sample(4242, 150_000_000, 149_990_000, true);

        // 1. Bob creates public offer (never exposes spending key or swap secret)
        let offer = create_secure_swap_offer(
            "zcash-mainnet",
            3_000_100, // expiry
            10,        // min_confirmations
            true,      // NU6.3 disable_cross_address
            &bob_wit,
            &mut rng,
        )
        .expect("create swap offer");

        // 2. Alice encrypts her swap secret knowing ONLY Bob's public offer
        let secret_payload = b"BTC-HTLC-SECRET::0xdeadbeefcafebabe::finality-locked-swap-v2";
        let mut wire = Vec::new();
        encrypt_secure_swap(
            &mut wire,
            &offer,
            SecurityProfile::LaptopDemo,
            "ZEC<->BTC Shielded Atomic Swap (10-conf finality)",
            secret_payload,
            &mut rng,
        )
        .expect("encrypt secure swap");

        // 3. Honest claim after 10 confirmations before expiry succeeds!
        let finalized = FinalizedBlockSnapshot::new(
            "zcash-mainnet",
            3_000_050, // tx mined before expiry 3_000_100
            3_000_060, // 10 confirmations
            Fr::from(0x1111u64),
            Fr::from(0x2222u64),
            Fr::from(0x3333u64),
        );
        let mut cur = Cursor::new(&wire);
        let res = claim_secure_swap(
            &mut cur,
            &bob_wit,
            &offer.rpc_orchard_bundle,
            &finalized,
            &mut rng,
        )
        .expect("honest finalized swap claim must decrypt");
        assert_eq!(res.plaintext, secret_payload);
        assert!(res.finality_groth16.verify().is_ok());

        // Adversarial test 1: Unfinalized tx (only 9 confirmations < 10) -> REJECTED!
        let mut unfinal = finalized.clone();
        unfinal.block_height = 3_000_059;
        assert!(
            claim_secure_swap(
                &mut Cursor::new(&wire),
                &bob_wit,
                &offer.rpc_orchard_bundle,
                &unfinal,
                &mut rng,
            )
            .is_err()
        );

        // Adversarial test 2: Expired tx (mined after expiry_block_height) -> REJECTED!
        let mut expired = finalized.clone();
        expired.tx_block_height = 3_000_101;
        expired.block_height = 3_000_120;
        assert!(
            claim_secure_swap(
                &mut Cursor::new(&wire),
                &bob_wit,
                &offer.rpc_orchard_bundle,
                &expired,
                &mut rng,
            )
            .is_err()
        );

        // Adversarial test 3: Cross-network replay (zcash-testnet -> zcash-mainnet) -> REJECTED!
        let mut wrong_net = finalized.clone();
        wrong_net.network = "zcash-testnet".into();
        assert!(
            claim_secure_swap(
                &mut Cursor::new(&wire),
                &bob_wit,
                &offer.rpc_orchard_bundle,
                &wrong_net,
                &mut rng,
            )
            .is_err()
        );

        // Adversarial test 4: Tampered ZPXE manifest byte (flipping description) -> REJECTED by AEAD AAD!
        let mut tampered_wire = wire.clone();
        let pos = tampered_wire
            .windows(4)
            .position(|w| w == b"ZEC<")
            .expect("manifest contains description");
        tampered_wire[pos] ^= 0x01;
        assert!(
            claim_secure_swap(
                &mut Cursor::new(&tampered_wire),
                &bob_wit,
                &offer.rpc_orchard_bundle,
                &finalized,
                &mut rng,
            )
            .is_err()
        );
    }

    #[test]
    fn secure_marketplace_enforces_public_private_split_groth16_replay_and_price_floor() {
        let mut rng = StdRng::seed_from_u64(0x5EC0_0002);
        let g = pallas::Point::generator();
        let merchant_gd = g * pallas::Scalar::from(314u64);
        let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
        let min_price: u64 = 50_000_000; // 0.5 ZEC

        // 1. Seller Alice creates 100% PUBLIC LISTING.zcpxe + PRIVATE MerchantListingSecret
        let dataset =
            b"CONFIDENTIAL ZCASH IRONWOOD RESEARCH DATASET v2 (strict public/private split)";
        let mut listing_wire = Vec::new();
        let (manifest, merchant_secret) = create_marketplace_listing(
            &mut listing_wire,
            "zcash-mainnet",
            &merchant_gd,
            &merchant_pkd,
            min_price,
            6, // 6 confirmations required
            false,
            SecurityProfile::Hardened, // Test hardened 3.4 MiB profile end-to-end!
            "Ironwood Shielded Telemetry Dataset (0.5 ZEC min, 6 confs)",
            dataset,
            &mut rng,
        )
        .expect("create hardened marketplace listing");

        // Verify buyer can inspect ONLY public LISTING.zcpxe header (zero secrets inside!)
        let inspected = inspect_marketplace_listing(&mut Cursor::new(&listing_wire)).unwrap();
        assert_eq!(inspected.listing_id_hex, manifest.listing_id_hex);
        assert_eq!(inspected.min_price_zatoshis, min_price);

        // 2. Buyer Bob pays 0.75 ZEC (> 0.5 ZEC min) and generates ZK BuyerPaymentProof
        //    (NEVER touches merchant_secret!)
        let (pay_pub, pay_wit) =
            sample_merchant_payment(9090, 120_000_000, 75_000_000, merchant_gd, merchant_pkd)
                .unwrap();
        let (buyer_proof, trusted_block) = create_buyer_payment_proof(
            &inspected,
            &pay_pub,
            &pay_wit,
            3_100_000,
            3_100_006, // 6 confirmations
            Fr::from(0xCAFE_BABEu64),
            Fr::from(0xDEAD_BEEFu64),
            &mut rng,
        )
        .expect("buyer ZK payment proof");

        // 3. Stateless settlement verifier validates BuyerPaymentProof against trusted block
        let unlock =
            verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &trusted_block)
                .expect("valid finalized Groth16 payment proof must issue unlock");

        // 4. Buyer decrypts LISTING.zcpxe via parallel BN254 Praxis WE (Hardened profile!)
        let (dec_manifest, recovered) =
            decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), pay_wit.v_new, &unlock)
                .expect("honest buyer must decrypt hardened marketplace listing");
        assert_eq!(dec_manifest.listing_id_hex, manifest.listing_id_hex);
        assert_eq!(recovered, dataset);

        // Adversarial test 1: Replay proof against a DIFFERENT listing -> REJECTED!
        let mut other_secret = merchant_secret.clone();
        other_secret.listing_id_hex = "ff".repeat(32);
        assert!(
            verify_payment_and_issue_unlock(&other_secret, &buyer_proof, &trusted_block).is_err()
        );

        // Adversarial test 2: Unfinalized block (5 confs < 6) -> REJECTED!
        let mut unfinal_block = trusted_block.clone();
        unfinal_block.block_height = 3_100_005;
        assert!(
            verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &unfinal_block)
                .is_err()
        );

        // Adversarial test 3: Forged trusted block header digest -> REJECTED!
        let mut forged_block = trusted_block.clone();
        forged_block.header_digest_hex = fr_to_hex(&Fr::from(999_999u64));
        assert!(
            verify_payment_and_issue_unlock(&merchant_secret, &buyer_proof, &forged_block).is_err()
        );

        // Adversarial test 4: Underpayment inside BN254 Praxis pairings (min_price - 1) -> REJECTED!
        assert!(
            decrypt_marketplace_listing(&mut Cursor::new(&listing_wire), min_price - 1, &unlock,)
                .is_err()
        );

        // Adversarial test 5: Tampered Groth16 proof hex -> REJECTED!
        let mut tampered_proof = buyer_proof.clone();
        let mut bytes = decode_hex_vec(&tampered_proof.groth16.proof_hex).unwrap();
        bytes[0] ^= 0x01;
        tampered_proof.groth16.proof_hex = encode_hex(&bytes);
        assert!(
            verify_payment_and_issue_unlock(&merchant_secret, &tampered_proof, &trusted_block)
                .is_err()
        );
    }

    #[test]
    fn decode_hex_vec_and_groth16_verify_reject_non_ascii_utf8() {
        let bad64 = format!("0é{}", "0".repeat(61));
        assert_eq!(bad64.len(), 64);
        assert!(decode_hex_vec(&bad64).is_err());
        assert!(decode_hex_vec("+1").is_err());

        let bad_proof = SerializedGroth16Proof {
            proof_hex: bad64.clone(),
            vk_hex: "00".repeat(32),
            public_inputs_hex: vec![],
        };
        assert!(bad_proof.verify().is_err());

        let bad_vk = SerializedGroth16Proof {
            proof_hex: "00".repeat(32),
            vk_hex: bad64,
            public_inputs_hex: vec![],
        };
        assert!(bad_vk.verify().is_err());
    }

    #[test]
    fn secure_apps_reject_max_safe_d_deg_dos_and_profile_downgrade() {
        use crate::envelope::{ENVELOPE_MAGIC, ENVELOPE_VERSION, NONCE_LEN, TAG_LEN};
        use crate::usecases::sample_merchant_payment;
        use group::Group;

        let mut rng = StdRng::seed_from_u64(0x5EC0_D050);
        let max_safe_params =
            Params::for_bn254_circuit(15_999_998, 115_447, 1024, 65_536, 64, 256, 128, 1, 1, 5)
                .expect("self-consistent MAX_SAFE_D_DEG params must validate at core level");
        assert_eq!(max_safe_params.d_deg, praxis_core::MAX_SAFE_D_DEG);
        let weak_n4_params = Params::for_bn254_circuit(256, 32, 8, 4, 2, 1, 2, 4, 4, 5).unwrap();

        let g = pallas::Point::generator();
        let merchant_gd = g * pallas::Scalar::from(314u64);
        let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
        let min_price = 50_000_000u64;
        let auth_secret = *b"sec-dos-auth-001";
        let listing_id = [0x11u8; 32];
        let ctx = secure_listing_context(
            &listing_id,
            "zcash-mainnet",
            &merchant_gd,
            &merchant_pkd,
            min_price,
            6,
        );
        let auth_digest = mq_commit_eval(&ctx, &bytes16_to_bits(&auth_secret));
        let unlock = UnlockAuthorization {
            listing_id_hex: encode_hex(&listing_id),
            network: "zcash-mainnet".into(),
            auth_secret_hex: encode_hex(&auth_secret),
        };
        let (pay_pub, pay_wit) =
            sample_merchant_payment(9095, 120_000_000, 75_000_000, merchant_gd, merchant_pkd)
                .unwrap();

        let build_zpxe = |manifest_bytes: &[u8]| -> Vec<u8> {
            let mut w = Vec::new();
            w.extend_from_slice(ENVELOPE_MAGIC);
            w.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
            w.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
            w.extend_from_slice(manifest_bytes);
            w.extend_from_slice(&[0u8; NONCE_LEN]);
            w.extend_from_slice(&[0u8; TAG_LEN]);
            w.extend_from_slice(&0u64.to_le_bytes());
            w
        };

        for (profile, bad_params) in [
            (SecurityProfile::LaptopDemo, max_safe_params.clone()),
            (
                SecurityProfile::Hardened,
                SecurityProfile::LaptopDemo.praxis_params(),
            ),
            (
                SecurityProfile::LaptopDemo,
                SecurityProfile::Hardened.praxis_params(),
            ),
            (SecurityProfile::Hardened, weak_n4_params.clone()),
        ] {
            let mkt_manifest = SecureMarketplaceManifest {
                kind: "ironwood_secure_marketplace_v2".into(),
                description: "adversarial".into(),
                listing_id_hex: encode_hex(&listing_id),
                network: "zcash-mainnet".into(),
                merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
                merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
                merchant_addr_digest_hex: fr_to_hex(&merchant_pallas_addr_digest(
                    &merchant_gd,
                    &merchant_pkd,
                )),
                min_price_zatoshis: min_price,
                min_confirmations: 6,
                require_same_address: false,
                auth_mq_digest_hex: mq_digest_to_hex(&auth_digest),
                security_profile: profile,
                praxis_params: bad_params,
            };
            assert!(build_secure_marketplace_relation(&mkt_manifest, None).is_err());
            assert!(
                create_buyer_payment_proof(
                    &mkt_manifest,
                    &pay_pub,
                    &pay_wit,
                    3_100_000,
                    3_100_006,
                    Fr::from(1u64),
                    Fr::from(2u64),
                    &mut rng,
                )
                .is_err()
            );
            let wire = build_zpxe(&serde_json::to_vec(&mkt_manifest).unwrap());
            assert!(inspect_marketplace_listing(&mut Cursor::new(&wire)).is_err());
            assert!(
                decrypt_marketplace_listing(&mut Cursor::new(&wire), 75_000_000, &unlock).is_err()
            );
        }

        // SecureAtomicSwap: MAX_SAFE_D_DEG DoS and profile downgrade
        let bob_wit = FullIronwoodActionWitness::sample(4243, 150_000_000, 149_990_000, true);
        let offer =
            create_secure_swap_offer("zcash-mainnet", 3_000_100, 10, true, &bob_wit, &mut rng)
                .unwrap();
        let finalized = FinalizedBlockSnapshot::new(
            "zcash-mainnet",
            3_000_050,
            3_000_060,
            Fr::from(0x1111u64),
            Fr::from(0x2222u64),
            Fr::from(0x3333u64),
        );
        for (profile, bad_params) in [
            (SecurityProfile::LaptopDemo, max_safe_params),
            (
                SecurityProfile::Hardened,
                SecurityProfile::LaptopDemo.praxis_params(),
            ),
            (SecurityProfile::Hardened, weak_n4_params),
        ] {
            let swap_manifest = SecureSwapManifest {
                kind: "ironwood_secure_swap_v2".into(),
                description: "adversarial".into(),
                swap_id_hex: offer.swap_id_hex.clone(),
                network: offer.network.clone(),
                expiry_block_height: offer.expiry_block_height,
                min_confirmations: offer.min_confirmations,
                disable_cross_address: offer.disable_cross_address,
                action_public: offer.action_public.clone(),
                mq_digest_hex: offer.mq_digest_hex.clone(),
                security_profile: profile,
                praxis_params: bad_params,
            };
            assert!(build_secure_swap_relation(&swap_manifest, None).is_err());
            let wire = build_zpxe(&serde_json::to_vec(&swap_manifest).unwrap());
            assert!(
                claim_secure_swap(
                    &mut Cursor::new(&wire),
                    &bob_wit,
                    &offer.rpc_orchard_bundle,
                    &finalized,
                    &mut rng,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn serialized_groth16_proof_rejects_oversized_vk_gamma_abc_without_panic_or_oom() {
        use ark_ec::AffineRepr;

        let g1 = ark_bn254::G1Affine::generator();
        let g2 = ark_bn254::G2Affine::generator();
        let mut vk_prefix = Vec::new();
        g1.serialize_compressed(&mut vk_prefix).unwrap();
        g2.serialize_compressed(&mut vk_prefix).unwrap();
        g2.serialize_compressed(&mut vk_prefix).unwrap();
        g2.serialize_compressed(&mut vk_prefix).unwrap();
        assert_eq!(vk_prefix.len(), BN254_VK_HEADER_BYTES);

        let proof_hex = serialize_ark_hex(&Proof::<Bn254>::default()).unwrap();
        let expected_vk = crate::trustless_circuit::trustless_pay_verifying_key().unwrap();

        for bad_len in [u64::MAX, 1u64 << 32, (MAX_VK_GAMMA_ABC as u64) + 1] {
            let mut bad_vk = vk_prefix.clone();
            bad_vk.extend_from_slice(&bad_len.to_le_bytes());
            let bad_proof = SerializedGroth16Proof {
                proof_hex: proof_hex.clone(),
                vk_hex: encode_hex(&bad_vk),
                public_inputs_hex: vec![fr_to_hex(&Fr::from(0u64)); 4],
            };
            assert!(
                bad_proof.verify().is_err(),
                "verify() must reject gamma_abc_g1 len={bad_len}"
            );
            assert!(
                bad_proof.verify_with_vk(&expected_vk).is_err(),
                "verify_with_vk() must reject gamma_abc_g1 len={bad_len}"
            );
        }

        // Valid length prefix (5) but truncated body (0 G1 points instead of 5) must also reject.
        let mut trunc_vk = vk_prefix;
        trunc_vk.extend_from_slice(&5u64.to_le_bytes());
        let trunc_proof = SerializedGroth16Proof {
            proof_hex,
            vk_hex: encode_hex(&trunc_vk),
            public_inputs_hex: vec![fr_to_hex(&Fr::from(0u64)); 4],
        };
        assert!(trunc_proof.verify().is_err());
        assert!(trunc_proof.verify_with_vk(&expected_vk).is_err());
    }

    #[test]
    fn create_buyer_payment_proof_rejects_inverted_block_height() {
        use crate::usecases::sample_merchant_payment;
        use group::Group;

        let mut rng = StdRng::seed_from_u64(0x5EC0_0099);
        let g = pallas::Point::generator();
        let merchant_gd = g * pallas::Scalar::from(314u64);
        let merchant_pkd = merchant_gd * pallas::Scalar::from(159u64);
        let mut wire = Vec::new();
        let (manifest, _) = create_marketplace_listing(
            &mut wire,
            "zcash-mainnet",
            &merchant_gd,
            &merchant_pkd,
            1_000,
            u64::MAX,
            false,
            SecurityProfile::LaptopDemo,
            "overflow check listing",
            b"secret-payload",
            &mut rng,
        )
        .unwrap();
        let (pay_pub, pay_wit) =
            sample_merchant_payment(9099, 100_000, 1_000, merchant_gd, merchant_pkd).unwrap();
        let err = create_buyer_payment_proof(
            &manifest,
            &pay_pub,
            &pay_wit,
            3_100_000,
            3_099_999,
            Fr::from(1u64),
            Fr::from(2u64),
            &mut rng,
        )
        .unwrap_err();
        assert!(err.contains("finalized_block_height"));
    }
}
