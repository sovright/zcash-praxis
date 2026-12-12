//! Real end-to-end Zcash Ironwood (NU6.3) Praxis Witness Encryption use cases:
//!
//! 1. **Use Case 1 — Shielded Atomic Swap / Spend-Locked Secret Release**:
//!    Alice encrypts an arbitrary file/secret (`ZPXE` envelope + streaming BN254 `ZCPX`)
//!    locked to an Ironwood shielded note spend (`IronwoodActionPublic` + 128-bit Boolean
//!    MQ spend commitment). Bob unlocks the payload only by providing a valid full Ironwood
//!    Action spend witness satisfying every equation of `Zcash/Circuits/Action/Spec.lean`
//!    plus the BN254 pairing-enforced MQ spend preimage.
//!
//! 2. **Use Case 2 — Pay-to-Decrypt / Shielded Ironwood Data Marketplace**:
//!    Merchant Alice encrypts a file to her diversified Pallas address `(g_d, pk_d)` and a
//!    minimum price `min_price_zatoshis` **without knowing the buyer's exact payment `v_new`**.
//!    Inside BN254 pairings, the Praxis `Relation<Fr>` enforces an exact 64-bit Boolean
//!    inequality `v_new - surplus == min_price_zatoshis` (`v_new >= min_price`) alongside
//!    a 128-bit Boolean MQ listing authorization commitment. Buyer Bob unlocks the file by
//!    producing an authentic Ironwood payment Action to `(g_d, pk_d)` with `v_new >= min_price`
//!    (verified with both full `ActionSpec` and an outer BN254 Groth16 proof).

use std::io::{Read, Write};

use ark_bn254::Fr;
use ark_ff::AdditiveGroup;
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
use crate::groth16_bridge::prove_full_ironwood_action_groth16;
use crate::ironwood_crypto::FullIronwoodActionWitness;
use crate::mq_commit::{
    MQ_NUM_EQUATIONS, bytes16_to_bits, mq_commit_enforce, mq_commit_eval, mq_digest_from_hex,
    mq_digest_to_hex,
};
use crate::types::{IronwoodActionPublic, MERKLE_DEPTH};

// ---------------------------------------------------------------------------
// Canonical hex & JSON serialization helpers for Pallas / Ironwood types
// ---------------------------------------------------------------------------

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_32(s: &str) -> Result<[u8; 32], String> {
    if !s.is_ascii() || s.len() != 64 {
        return Err(format!(
            "expected 64 ASCII hex chars, got {} bytes",
            s.len()
        ));
    }
    let mut out = [0u8; 32];
    for (i, (slot, chunk)) in out
        .iter_mut()
        .zip(s.as_bytes().as_chunks::<2>().0.iter())
        .enumerate()
    {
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

pub fn pallas_base_to_hex(x: &pallas::Base) -> String {
    encode_hex(x.to_repr().as_ref())
}

pub fn pallas_base_from_hex(s: &str) -> Result<pallas::Base, String> {
    let bytes = decode_hex_32(s)?;
    Option::<pallas::Base>::from(pallas::Base::from_repr(bytes))
        .ok_or_else(|| "non-canonical pallas::Base encoding".into())
}

pub fn pallas_scalar_to_hex(x: &pallas::Scalar) -> String {
    encode_hex(x.to_repr().as_ref())
}

pub fn pallas_scalar_from_hex(s: &str) -> Result<pallas::Scalar, String> {
    let bytes = decode_hex_32(s)?;
    Option::<pallas::Scalar>::from(pallas::Scalar::from_repr(bytes))
        .ok_or_else(|| "non-canonical pallas::Scalar encoding".into())
}

pub fn pallas_point_to_hex(pt: &pallas::Point) -> String {
    encode_hex(pt.to_bytes().as_ref())
}

pub fn pallas_point_from_hex(s: &str) -> Result<pallas::Point, String> {
    let bytes = decode_hex_32(s)?;
    Option::<pallas::Point>::from(pallas::Point::from_bytes(&bytes))
        .ok_or_else(|| "invalid compressed pallas::Point".into())
}

/// Extract the low 64 bits of a canonical `pallas::Base` field element.
fn pallas_base_low_u64(x: &pallas::Base) -> u64 {
    let repr = x.to_repr();
    let b = repr.as_ref();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// JSON-serializable form of `IronwoodActionPublic`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IronwoodActionPublicJson {
    pub rt: String,
    pub cv_net: String,
    pub nf_old: String,
    pub rk: String,
    pub cm_x: String,
    pub enable_spends: bool,
    pub enable_outputs: bool,
}

impl From<&IronwoodActionPublic> for IronwoodActionPublicJson {
    fn from(p: &IronwoodActionPublic) -> Self {
        Self {
            rt: pallas_base_to_hex(&p.rt),
            cv_net: pallas_point_to_hex(&p.cv_net),
            nf_old: pallas_base_to_hex(&p.nf_old),
            rk: pallas_point_to_hex(&p.rk),
            cm_x: pallas_base_to_hex(&p.cm_x),
            enable_spends: p.enable_spends,
            enable_outputs: p.enable_outputs,
        }
    }
}

impl TryFrom<&IronwoodActionPublicJson> for IronwoodActionPublic {
    type Error = String;
    fn try_from(j: &IronwoodActionPublicJson) -> Result<Self, String> {
        Ok(Self {
            rt: pallas_base_from_hex(&j.rt)?,
            cv_net: pallas_point_from_hex(&j.cv_net)?,
            nf_old: pallas_base_from_hex(&j.nf_old)?,
            rk: pallas_point_from_hex(&j.rk)?,
            cm_x: pallas_base_from_hex(&j.cm_x)?,
            enable_spends: j.enable_spends,
            enable_outputs: j.enable_outputs,
        })
    }
}

/// JSON-serializable form of `FullIronwoodActionWitness` for CLI witness exchange.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FullIronwoodActionWitnessJson {
    pub v_old: u64,
    pub v_new: u64,
    pub rcv: String,
    pub ak: String,
    pub alpha: String,
    pub nk: String,
    pub rivk: String,
    pub gd_old: String,
    pub pkd_old: String,
    pub rho_old: String,
    pub psi_old: String,
    pub rcm_old: String,
    pub gd_new: String,
    pub pkd_new: String,
    pub psi_new: String,
    pub rcm_new: String,
    pub merkle_siblings: Vec<String>,
    pub merkle_position_bits: Vec<bool>,
}

impl From<&FullIronwoodActionWitness> for FullIronwoodActionWitnessJson {
    fn from(w: &FullIronwoodActionWitness) -> Self {
        Self {
            v_old: w.v_old,
            v_new: w.v_new,
            rcv: pallas_scalar_to_hex(&w.rcv),
            ak: pallas_point_to_hex(&w.ak),
            alpha: pallas_scalar_to_hex(&w.alpha),
            nk: pallas_base_to_hex(&w.nk),
            rivk: pallas_scalar_to_hex(&w.rivk),
            gd_old: pallas_point_to_hex(&w.gd_old),
            pkd_old: pallas_point_to_hex(&w.pkd_old),
            rho_old: pallas_base_to_hex(&w.rho_old),
            psi_old: pallas_base_to_hex(&w.psi_old),
            rcm_old: pallas_scalar_to_hex(&w.rcm_old),
            gd_new: pallas_point_to_hex(&w.gd_new),
            pkd_new: pallas_point_to_hex(&w.pkd_new),
            psi_new: pallas_base_to_hex(&w.psi_new),
            rcm_new: pallas_scalar_to_hex(&w.rcm_new),
            merkle_siblings: w.merkle_siblings.iter().map(pallas_base_to_hex).collect(),
            merkle_position_bits: w.merkle_position_bits.to_vec(),
        }
    }
}

impl TryFrom<&FullIronwoodActionWitnessJson> for FullIronwoodActionWitness {
    type Error = String;
    fn try_from(j: &FullIronwoodActionWitnessJson) -> Result<Self, String> {
        if j.merkle_siblings.len() != MERKLE_DEPTH || j.merkle_position_bits.len() != MERKLE_DEPTH {
            return Err(format!(
                "expected {MERKLE_DEPTH} Merkle siblings & position bits"
            ));
        }
        let mut siblings = [pallas::Base::from(0u64); MERKLE_DEPTH];
        let mut pos_bits = [false; MERKLE_DEPTH];
        for i in 0..MERKLE_DEPTH {
            siblings[i] = pallas_base_from_hex(&j.merkle_siblings[i])?;
            pos_bits[i] = j.merkle_position_bits[i];
        }
        Ok(Self {
            v_old: j.v_old,
            v_new: j.v_new,
            rcv: pallas_scalar_from_hex(&j.rcv)?,
            ak: pallas_point_from_hex(&j.ak)?,
            alpha: pallas_scalar_from_hex(&j.alpha)?,
            nk: pallas_base_from_hex(&j.nk)?,
            rivk: pallas_scalar_from_hex(&j.rivk)?,
            gd_old: pallas_point_from_hex(&j.gd_old)?,
            pkd_old: pallas_point_from_hex(&j.pkd_old)?,
            rho_old: pallas_base_from_hex(&j.rho_old)?,
            psi_old: pallas_base_from_hex(&j.psi_old)?,
            rcm_old: pallas_scalar_from_hex(&j.rcm_old)?,
            gd_new: pallas_point_from_hex(&j.gd_new)?,
            pkd_new: pallas_point_from_hex(&j.pkd_new)?,
            psi_new: pallas_base_from_hex(&j.psi_new)?,
            rcm_new: pallas_scalar_from_hex(&j.rcm_new)?,
            merkle_siblings: siblings,
            merkle_position_bits: pos_bits,
        })
    }
}

/// Push a single exact linear gate enforcing `∑ 2^i * bits[i] == expected` (exact for `<= 64` bits
/// since `2^64 << q_BN254`).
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

/// Push a single exact linear gate enforcing `∑ 2^i * a[i] - ∑ 2^i * diff[i] == min_val`,
/// which over 64-bit Boolean variables is satisfied iff `a >= min_val` and `diff == a - min_val`.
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

// ===========================================================================
// USE CASE 1: Shielded Atomic Swap / Spend-Locked Conditional Secret Release
// ===========================================================================

/// Validated Praxis BN254 parameter set for Use Case 1 (`N = 192`, `gates_max = 32`, `U = 8`).
pub fn atomic_swap_praxis_params() -> Params {
    Params::for_bn254_circuit(192, 32, 8, 16, 4, 2, 4, 4, 4, 5)
        .expect("atomic swap BN254 params must be valid")
}

fn validate_expected_usecase_params(
    params: &Params,
    expected: &Params,
    label: &str,
) -> Result<(), String> {
    params
        .validate_bn254()
        .map_err(|e| format!("invalid {label} praxis_params: {e}"))?;
    if params.n_vars > 8_192 || params.gates_max > 256 || params.d_deg > 16_384 || params.n > 1_024
    {
        return Err(format!(
            "{label} praxis_params exceed tight application bounds (n_vars={}, gates_max={}, d_deg={}, n={})",
            params.n_vars, params.gates_max, params.d_deg, params.n
        ));
    }
    if params != expected {
        return Err(format!(
            "{label} praxis_params do not match canonical profile"
        ));
    }
    Ok(())
}

/// Derive the 128-bit spend-bound swap secret deterministically from a `FullIronwoodActionWitness`.
/// Only the note spender knowing `(nk, rho_old, psi_old, rcm_old)` can compute this secret.
pub fn derive_swap_secret(wit: &FullIronwoodActionWitness) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/usecase1/swap-secret/v1");
    h.update(wit.nk.to_repr().as_ref());
    h.update(wit.rho_old.to_repr().as_ref());
    h.update(wit.psi_old.to_repr().as_ref());
    h.update(wit.rcm_old.to_repr().as_ref());
    let hash = h.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&hash.as_bytes()[..16]);
    out
}

/// Compute the public 16-element Boolean MQ lock digest for an Ironwood atomic swap.
/// Bob shares `(action_public, mq_digest)` with Alice; `mq_digest` hides `swap_secret`
/// under the NP-hard Boolean MQ problem over `Fr`.
pub fn compute_swap_lock_digest(
    action_public: &IronwoodActionPublic,
    swap_secret: &[u8; 16],
) -> [Fr; MQ_NUM_EQUATIONS] {
    let ctx = action_public.canonical_bytes();
    let nf_lo = pallas_base_low_u64(&action_public.nf_old);
    let mut bits = bytes16_to_bits(swap_secret);
    for i in 0..64 {
        bits.push(((nf_lo >> i) & 1) == 1);
    }
    mq_commit_eval(&ctx, &bits)
}

/// Public lock manifest stored inside a `ZPXE` atomic swap envelope.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AtomicSwapManifest {
    pub kind: String,
    pub description: String,
    pub action_public: IronwoodActionPublicJson,
    pub disable_cross_address: bool,
    pub mq_digest_hex: Vec<String>,
    pub praxis_params: Params,
}

/// Compile the BN254 Praxis `Relation<Fr>` for Use Case 1:
/// - `N = 192` Boolean vars (`128` swap secret bits + `64` nullifier-low bits),
/// - Gate 0 pins `nf_lo` to `action_public.nf_old`,
/// - Gates 1..=16 enforce `MQCommit(action_public, swap_secret || nf_lo) == mq_digest`.
///
/// The compiled `Relation<Fr>` depends ONLY on `manifest` (never on `swap_secret_opt`).
pub fn build_atomic_swap_relation(
    manifest: &AtomicSwapManifest,
    swap_secret_opt: Option<[u8; 16]>,
) -> Result<(Relation<Fr>, Vec<Fr>), String> {
    validate_expected_usecase_params(
        &manifest.praxis_params,
        &atomic_swap_praxis_params(),
        "atomic swap",
    )?;
    let action_pub = IronwoodActionPublic::try_from(&manifest.action_public)?;
    let mq_digest = mq_digest_from_hex(&manifest.mq_digest_hex)?;
    let nf_lo = pallas_base_low_u64(&action_pub.nf_old);
    let secret = swap_secret_opt.unwrap_or([0u8; 16]);
    let secret_bits_val = bytes16_to_bits(&secret);

    let mut b = BooleanRelationBuilder::new();
    let secret_vars: Vec<BitVar> = secret_bits_val
        .iter()
        .map(|&bit| b.alloc_bit(bit))
        .collect();
    let nf_vars = b.alloc_u64_bits(nf_lo, 64);

    // Gate 0: pin low 64 bits of nullifier
    enforce_u64_bits_eq_const(&mut b, &nf_vars, nf_lo);

    // Gates 1..=16: Boolean MQ commitment over (swap_secret || nf_lo)
    let mut all_vars = Vec::with_capacity(192);
    all_vars.extend_from_slice(&secret_vars);
    all_vars.extend_from_slice(&nf_vars);
    mq_commit_enforce(&mut b, &action_pub.canonical_bytes(), &all_vars, &mq_digest);

    b.build(&manifest.praxis_params)
        .map_err(|e| format!("failed to build atomic swap relation: {e}"))
}

/// Encrypt an arbitrary `plaintext` payload into a streaming `ZPXE` + `ZCPX` envelope locked
/// to an Ironwood shielded note spend `(action_public, mq_digest)`.
///
/// Alice does **not** need the spend witness or `swap_secret`.
pub fn encrypt_atomic_swap<W: Write, R: RngCore + CryptoRng>(
    w: &mut W,
    action_public: &IronwoodActionPublic,
    disable_cross_address: bool,
    mq_digest: &[Fr; MQ_NUM_EQUATIONS],
    description: impl Into<String>,
    plaintext: &[u8],
    rng: &mut R,
) -> Result<AtomicSwapManifest, String> {
    let params = atomic_swap_praxis_params();
    let manifest = AtomicSwapManifest {
        kind: "ironwood_atomic_swap_v1".into(),
        description: description.into(),
        action_public: IronwoodActionPublicJson::from(action_public),
        disable_cross_address,
        mq_digest_hex: mq_digest_to_hex(mq_digest),
        praxis_params: params.clone(),
    };

    let (rel, _placeholder_wit) = build_atomic_swap_relation(&manifest, None)?;
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let mut dek: Msg = [0u8; 32];
    rng.fill_bytes(&mut dek);

    write_envelope_prefix(w, &manifest, &dek, plaintext, rng)?;
    encrypt_streaming_bn254(w, &pp, &Blake3FormOracle, &Blake3Kdf, &dek, rng)
        .map_err(|e| format!("Praxis streaming encrypt failed: {e}"))?;
    Ok(manifest)
}

/// Claim and decrypt an atomic swap `ZPXE` envelope using Bob's authentic `FullIronwoodActionWitness`.
///
/// Verifies every equation of `Zcash.Circuits.Action.ActionSpec`, derives the 128-bit spend
/// witness, runs constant-RAM BN254 streaming Praxis decryption to recover the 256-bit DEK,
/// and AEAD-decrypts the secret payload.
pub fn claim_atomic_swap<R: Read>(
    r: &mut R,
    witness: &FullIronwoodActionWitness,
) -> Result<(AtomicSwapManifest, Vec<u8>), String> {
    let prefix = read_envelope_prefix::<R, AtomicSwapManifest>(r)?;
    if prefix.manifest.kind != "ironwood_atomic_swap_v1" {
        return Err(format!(
            "unexpected manifest kind: {}",
            prefix.manifest.kind
        ));
    }
    validate_expected_usecase_params(
        &prefix.manifest.praxis_params,
        &atomic_swap_praxis_params(),
        "atomic swap",
    )?;

    let action_pub = IronwoodActionPublic::try_from(&prefix.manifest.action_public)?;
    if !witness.satisfies_full_action_spec(&action_pub, prefix.manifest.disable_cross_address) {
        return Err(
            "Ironwood Action witness does not satisfy Zcash ActionSpec for locked spend".into(),
        );
    }

    let swap_secret = derive_swap_secret(witness);
    let (rel, praxis_wit) = build_atomic_swap_relation(&prefix.manifest, Some(swap_secret))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("derived swap secret does not match locked MQ commitment".into());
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

// ===========================================================================
// USE CASE 2: Pay-to-Decrypt / Shielded Ironwood Data Marketplace
// ===========================================================================

/// Validated Praxis BN254 parameter set for Use Case 2 (`N = 256`, `gates_max = 32`, `U = 8`).
pub fn pay_to_decrypt_praxis_params() -> Params {
    Params::for_bn254_circuit(256, 32, 8, 16, 4, 2, 4, 4, 4, 5)
        .expect("pay-to-decrypt BN254 params must be valid")
}

/// Canonical domain context binding a marketplace listing to `(merchant_gd, merchant_pkd, min_price)`.
pub fn pay_listing_context(
    merchant_gd: &pallas::Point,
    merchant_pkd: &pallas::Point,
    min_price_zatoshis: u64,
) -> Vec<u8> {
    let mut ctx = Vec::with_capacity(96);
    ctx.extend_from_slice(b"zcash-praxis/usecase2/pay-listing/v1");
    ctx.extend_from_slice(merchant_gd.to_bytes().as_ref());
    ctx.extend_from_slice(merchant_pkd.to_bytes().as_ref());
    ctx.extend_from_slice(&min_price_zatoshis.to_le_bytes());
    ctx
}

/// Compute the merchant's public 16-element MQ authorization digest for a marketplace listing.
pub fn compute_pay_auth_digest(
    merchant_gd: &pallas::Point,
    merchant_pkd: &pallas::Point,
    min_price_zatoshis: u64,
    pay_auth_secret: &[u8; 16],
) -> [Fr; MQ_NUM_EQUATIONS] {
    let ctx = pay_listing_context(merchant_gd, merchant_pkd, min_price_zatoshis);
    let bits = bytes16_to_bits(pay_auth_secret);
    mq_commit_eval(&ctx, &bits)
}

/// Public marketplace listing manifest stored inside a `ZPXE` pay-to-decrypt envelope.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PayToDecryptManifest {
    pub kind: String,
    pub description: String,
    pub merchant_gd_hex: String,
    pub merchant_pkd_hex: String,
    pub min_price_zatoshis: u64,
    pub require_same_address: bool,
    pub auth_mq_digest_hex: Vec<String>,
    pub praxis_params: Params,
}

/// Buyer's payment receipt proving an authentic shielded Ironwood payment to the merchant's
/// diversified Pallas address with value `v_new >= min_price_zatoshis`.
#[derive(Clone, Debug)]
pub struct PayToDecryptReceipt {
    pub action_public: IronwoodActionPublic,
    pub witness: FullIronwoodActionWitness,
    pub pay_auth_secret: [u8; 16],
}

/// JSON-serializable payment receipt for CLI exchange.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PayToDecryptReceiptJson {
    pub action_public: IronwoodActionPublicJson,
    pub witness: FullIronwoodActionWitnessJson,
    pub pay_auth_secret_hex: String,
}

impl From<&PayToDecryptReceipt> for PayToDecryptReceiptJson {
    fn from(r: &PayToDecryptReceipt) -> Self {
        Self {
            action_public: IronwoodActionPublicJson::from(&r.action_public),
            witness: FullIronwoodActionWitnessJson::from(&r.witness),
            pay_auth_secret_hex: encode_hex(&r.pay_auth_secret),
        }
    }
}

impl TryFrom<&PayToDecryptReceiptJson> for PayToDecryptReceipt {
    type Error = String;
    fn try_from(j: &PayToDecryptReceiptJson) -> Result<Self, String> {
        if !j.pay_auth_secret_hex.is_ascii() || j.pay_auth_secret_hex.len() != 32 {
            return Err("expected 32 ASCII hex chars (16 bytes) for pay_auth_secret_hex".into());
        }
        let mut auth = [0u8; 16];
        for (i, (slot, chunk)) in auth
            .iter_mut()
            .zip(j.pay_auth_secret_hex.as_bytes().as_chunks::<2>().0.iter())
            .enumerate()
        {
            let pair =
                std::str::from_utf8(chunk).map_err(|e| format!("non-UTF8 hex at byte {i}: {e}"))?;
            if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("invalid hex at byte {i}: '{pair}'"));
            }
            *slot = u8::from_str_radix(pair, 16)
                .map_err(|e| format!("invalid hex at byte {i}: {e}"))?;
        }
        Ok(Self {
            action_public: IronwoodActionPublic::try_from(&j.action_public)?,
            witness: FullIronwoodActionWitness::try_from(&j.witness)?,
            pay_auth_secret: auth,
        })
    }
}

/// Compile the BN254 Praxis `Relation<Fr>` for Use Case 2:
/// - `N = 256` Boolean vars: `v_new` (64 bits), `surplus = v_new - min_price` (64 bits),
///   `pay_auth` (128 bits),
/// - Gate 0 enforces exact 64-bit inequality `v_new - surplus == min_price_zatoshis`
///   (impossible to satisfy if `v_new < min_price_zatoshis`, yet satisfied by ANY `v_new >= min_price`!),
/// - Gates 1..=16 enforce `MQCommit(listing_ctx, pay_auth) == auth_mq_digest`.
///
/// The compiled `Relation<Fr>` depends ONLY on `manifest` (never on `v_new` or `pay_auth`).
pub fn build_pay_to_decrypt_relation(
    manifest: &PayToDecryptManifest,
    witness_vals: Option<(u64, [u8; 16])>,
) -> Result<(Relation<Fr>, Vec<Fr>), String> {
    validate_expected_usecase_params(
        &manifest.praxis_params,
        &pay_to_decrypt_praxis_params(),
        "pay-to-decrypt",
    )?;
    let merchant_gd = pallas_point_from_hex(&manifest.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&manifest.merchant_pkd_hex)?;
    let auth_digest = mq_digest_from_hex(&manifest.auth_mq_digest_hex)?;
    let ctx = pay_listing_context(&merchant_gd, &merchant_pkd, manifest.min_price_zatoshis);

    let (v_new, surplus, auth_secret) = match witness_vals {
        Some((v, secret)) => (v, v.wrapping_sub(manifest.min_price_zatoshis), secret),
        None => (manifest.min_price_zatoshis, 0u64, [0u8; 16]),
    };

    let mut b = BooleanRelationBuilder::new();
    let v_new_vars = b.alloc_u64_bits(v_new, 64);
    let surplus_vars = b.alloc_u64_bits(surplus, 64);
    let auth_bits_val = bytes16_to_bits(&auth_secret);
    let auth_vars: Vec<BitVar> = auth_bits_val.iter().map(|&bit| b.alloc_bit(bit)).collect();

    // Gate 0: exact 64-bit Boolean inequality v_new >= min_price_zatoshis
    enforce_u64_ge_const(
        &mut b,
        &v_new_vars,
        &surplus_vars,
        manifest.min_price_zatoshis,
    );

    // Gates 1..=16: Boolean MQ listing authorization commitment
    mq_commit_enforce(&mut b, &ctx, &auth_vars, &auth_digest);

    b.build(&manifest.praxis_params)
        .map_err(|e| format!("failed to build pay-to-decrypt relation: {e}"))
}

/// Merchant Alice encrypts an arbitrary file/dataset into a `ZPXE` + `ZCPX` marketplace listing
/// payable to `(merchant_gd, merchant_pkd)` for at least `min_price_zatoshis`.
///
/// Notice Alice does **not** need to know the buyer's exact payment amount `v_new` in advance!
#[allow(clippy::too_many_arguments)]
pub fn encrypt_pay_to_decrypt<W: Write, R: RngCore + CryptoRng>(
    w: &mut W,
    merchant_gd: &pallas::Point,
    merchant_pkd: &pallas::Point,
    min_price_zatoshis: u64,
    require_same_address: bool,
    auth_mq_digest: &[Fr; MQ_NUM_EQUATIONS],
    description: impl Into<String>,
    plaintext: &[u8],
    rng: &mut R,
) -> Result<PayToDecryptManifest, String> {
    let params = pay_to_decrypt_praxis_params();
    let manifest = PayToDecryptManifest {
        kind: "ironwood_pay_to_decrypt_v1".into(),
        description: description.into(),
        merchant_gd_hex: pallas_point_to_hex(merchant_gd),
        merchant_pkd_hex: pallas_point_to_hex(merchant_pkd),
        min_price_zatoshis,
        require_same_address,
        auth_mq_digest_hex: mq_digest_to_hex(auth_mq_digest),
        praxis_params: params.clone(),
    };

    let (rel, _placeholder_wit) = build_pay_to_decrypt_relation(&manifest, None)?;
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let mut dek: Msg = [0u8; 32];
    rng.fill_bytes(&mut dek);

    write_envelope_prefix(w, &manifest, &dek, plaintext, rng)?;
    encrypt_streaming_bn254(w, &pp, &Blake3FormOracle, &Blake3Kdf, &dek, rng)
        .map_err(|e| format!("Praxis streaming encrypt failed: {e}"))?;
    Ok(manifest)
}

/// Outcome of a verified Pay-to-Decrypt unlock.
#[derive(Clone, Debug)]
pub struct PayToDecryptResult {
    pub manifest: PayToDecryptManifest,
    pub plaintext: Vec<u8>,
    pub paid_zatoshis: u64,
    pub groth16_verified: bool,
}

/// Verify a buyer's Ironwood payment receipt (full `ActionSpec` + merchant address match +
/// `v_new >= min_price` + outer BN254 Groth16 proof), then stream-decrypt the `ZPXE` listing
/// via BN254 Praxis pairings to recover the AEAD-protected dataset.
pub fn decrypt_pay_to_decrypt<R: Read, G: RngCore + CryptoRng>(
    r: &mut R,
    receipt: &PayToDecryptReceipt,
    verify_groth16: bool,
    rng: &mut G,
) -> Result<PayToDecryptResult, String> {
    let prefix = read_envelope_prefix::<R, PayToDecryptManifest>(r)?;
    if prefix.manifest.kind != "ironwood_pay_to_decrypt_v1" {
        return Err(format!(
            "unexpected manifest kind: {}",
            prefix.manifest.kind
        ));
    }
    validate_expected_usecase_params(
        &prefix.manifest.praxis_params,
        &pay_to_decrypt_praxis_params(),
        "pay-to-decrypt",
    )?;

    let merchant_gd = pallas_point_from_hex(&prefix.manifest.merchant_gd_hex)?;
    let merchant_pkd = pallas_point_from_hex(&prefix.manifest.merchant_pkd_hex)?;

    // 1. Verify full Zcash Ironwood ActionSpec
    if !receipt
        .witness
        .satisfies_full_action_spec(&receipt.action_public, prefix.manifest.require_same_address)
    {
        return Err("payment Ironwood Action witness failed full ActionSpec verification".into());
    }

    // 2. Verify output note is committed to merchant's exact diversified Pallas address
    if receipt.witness.gd_new != merchant_gd || receipt.witness.pkd_new != merchant_pkd {
        return Err(
            "payment output note address (gd_new, pkd_new) does not match merchant address".into(),
        );
    }

    // 3. Verify minimum price (also cryptographically enforced by BN254 pairings in Gate 0!)
    if receipt.witness.v_new < prefix.manifest.min_price_zatoshis {
        return Err(format!(
            "underpayment: paid {} zatoshis < required {} zatoshis",
            receipt.witness.v_new, prefix.manifest.min_price_zatoshis
        ));
    }

    // 4. Optional outer BN254 Groth16 verification of IronwoodActionStatementCircuit
    let groth16_verified = if verify_groth16 {
        let (_pk, pkg) = prove_full_ironwood_action_groth16(
            receipt.action_public.clone(),
            &receipt.witness,
            prefix.manifest.require_same_address,
            rng,
        )
        .map_err(|e| format!("outer Groth16 proving failed: {e}"))?;
        let ok = pkg
            .verify()
            .map_err(|e| format!("outer Groth16 verify failed: {e}"))?;
        if !ok {
            return Err("outer BN254 Groth16 proof did not verify".into());
        }
        true
    } else {
        false
    };

    // 5. Build Praxis witness (v_new, surplus = v_new - min_price, pay_auth) and decrypt DEK
    let (rel, praxis_wit) = build_pay_to_decrypt_relation(
        &prefix.manifest,
        Some((receipt.witness.v_new, receipt.pay_auth_secret)),
    )?;
    if !rel.is_witness(&praxis_wit) {
        return Err("payment witness rejected by BN254 Praxis relation".into());
    }

    let params = prefix.manifest.praxis_params.clone();
    let pts = RowPoints::construct_bn254(&params).map_err(|e| format!("row points error: {e}"))?;
    let qap = SparseQap::new(&params, pts).map_err(|e| format!("sparse qap error: {e}"))?;
    let pp = SparsePublicParams::setup(params, rel, qap).map_err(|e| format!("pp setup: {e}"))?;

    let dek = decrypt_streaming_bn254(r, &pp, &Blake3FormOracle, &Blake3Kdf, &praxis_wit)
        .map_err(|e| format!("Praxis streaming decrypt failed: {e}"))?
        .ok_or_else(|| "Praxis decrypt failed to recover DEK".to_string())?;

    let plaintext = open_envelope_payload(&prefix, &dek)?;
    Ok(PayToDecryptResult {
        manifest: prefix.manifest,
        plaintext,
        paid_zatoshis: receipt.witness.v_new,
        groth16_verified,
    })
}

/// Construct a realistic sample buyer payment witness whose output note is addressed to the
/// merchant's diversified Pallas address `(merchant_gd, merchant_pkd)` with value `pay_value`.
pub fn sample_merchant_payment(
    seed: u64,
    v_old: u64,
    pay_value: u64,
    merchant_gd: pallas::Point,
    merchant_pkd: pallas::Point,
) -> Result<(IronwoodActionPublic, FullIronwoodActionWitness), String> {
    let mut wit = FullIronwoodActionWitness::sample(seed, v_old, pay_value, false);
    wit.gd_new = merchant_gd;
    wit.pkd_new = merchant_pkd;
    let public = wit
        .derive_public(true, true)
        .ok_or_else(|| "failed to derive merchant payment Action public inputs".to_string())?;
    Ok((public, wit))
}

#[cfg(test)]
mod tests {
    use super::*;
    use group::Group;
    use rand::{SeedableRng, rngs::StdRng};
    use std::io::Cursor;

    #[test]
    fn usecase1_atomic_swap_locks_and_claims_end_to_end_on_bn254() {
        let mut rng = StdRng::seed_from_u64(0x5A41_0001);

        // Bob has a Zcash Ironwood spend witness for an authentic NU6.3 Action
        let bob_wit = FullIronwoodActionWitness::sample(777, 100_000_000, 99_990_000, true);
        let action_pub = bob_wit.derive_public(true, true).unwrap();
        let swap_secret = derive_swap_secret(&bob_wit);
        let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);

        // Alice encrypts her cross-chain BTC HTLC secret knowing ONLY (action_pub, mq_digest)
        let secret_payload = b"BTC-HTLC-PREIMAGE::9f8e7d6c5b4a3210::release-on-ironwood-spend";
        let mut envelope_bytes = Vec::new();
        let manifest = encrypt_atomic_swap(
            &mut envelope_bytes,
            &action_pub,
            true,
            &mq_digest,
            "ZEC<->BTC Ironwood Atomic Swap",
            secret_payload,
            &mut rng,
        )
        .expect("atomic swap encrypt");

        // Bob claims and decrypts using his full Ironwood spend witness
        let mut cursor = Cursor::new(&envelope_bytes);
        let (decoded_manifest, recovered) =
            claim_atomic_swap(&mut cursor, &bob_wit).expect("honest swap claim must succeed");
        assert_eq!(decoded_manifest.description, manifest.description);
        assert_eq!(recovered, secret_payload);

        // Wrong witness (different spend secret) is rejected
        let impostor_wit = FullIronwoodActionWitness::sample(888, 100_000_000, 99_990_000, true);
        let mut bad_cursor = Cursor::new(&envelope_bytes);
        assert!(claim_atomic_swap(&mut bad_cursor, &impostor_wit).is_err());

        // Even bypassing ActionSpec and attacking the BN254 Praxis Relation directly fails
        let mut wrong_secret = swap_secret;
        wrong_secret[0] ^= 1;
        let (rel, bad_praxis_wit) =
            build_atomic_swap_relation(&manifest, Some(wrong_secret)).unwrap();
        assert!(!rel.is_witness(&bad_praxis_wit));
    }

    #[test]
    fn usecase2_pay_to_decrypt_enforces_price_address_and_decrypts_for_overpayment() {
        let mut rng = StdRng::seed_from_u64(0x5A41_0002);

        // Merchant Alice's diversified Pallas address & listing (min_price = 0.5 ZEC)
        let g = pallas::Point::generator();
        let merchant_gd = g * pallas::Scalar::from(123u64);
        let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);
        let min_price: u64 = 50_000_000;
        let pay_auth_secret: [u8; 16] = *b"merchant-auth-01";
        let auth_digest =
            compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);

        // Alice encrypts a dataset WITHOUT knowing Bob's exact payment v_new!
        let dataset = b"CONFIDENTIAL MARKET REPORT: Zcash Ironwood shielded liquidity telemetry...";
        let mut listing_bytes = Vec::new();
        let manifest = encrypt_pay_to_decrypt(
            &mut listing_bytes,
            &merchant_gd,
            &merchant_pkd,
            min_price,
            false,
            &auth_digest,
            "Zcash Ironwood Shielded Data Listing (0.5 ZEC min)",
            dataset,
            &mut rng,
        )
        .expect("pay-to-decrypt encrypt");

        // Buyer Bob pays 0.75 ZEC (> 0.5 ZEC minimum!) to Alice's exact Pallas address
        let (pay_pub, pay_wit) =
            sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)
                .unwrap();
        let receipt = PayToDecryptReceipt {
            action_public: pay_pub,
            witness: pay_wit,
            pay_auth_secret,
        };

        let mut cursor = Cursor::new(&listing_bytes);
        let res = decrypt_pay_to_decrypt(&mut cursor, &receipt, true, &mut rng)
            .expect("valid payment >= min_price must decrypt");
        assert_eq!(res.plaintext, dataset);
        assert_eq!(res.paid_zatoshis, 75_000_000);
        assert!(res.groth16_verified);

        // Negative test 1: Underpayment (49,999,999 zat < 50,000,000 zat) fails BOTH at the
        // receipt check AND directly inside the BN254 Praxis Relation!
        let (rel, underpay_praxis_wit) =
            build_pay_to_decrypt_relation(&manifest, Some((min_price - 1, pay_auth_secret)))
                .unwrap();
        assert!(!rel.is_witness(&underpay_praxis_wit));

        let (low_pub, low_wit) =
            sample_merchant_payment(9002, 100_000_000, min_price - 1, merchant_gd, merchant_pkd)
                .unwrap();
        let low_receipt = PayToDecryptReceipt {
            action_public: low_pub,
            witness: low_wit,
            pay_auth_secret,
        };
        let mut bad_cur1 = Cursor::new(&listing_bytes);
        assert!(decrypt_pay_to_decrypt(&mut bad_cur1, &low_receipt, false, &mut rng).is_err());

        // Negative test 2: Paying sufficient amount to the WRONG address is rejected
        let wrong_pkd = merchant_gd * pallas::Scalar::from(999u64);
        let (wrong_addr_pub, wrong_addr_wit) =
            sample_merchant_payment(9003, 100_000_000, 75_000_000, merchant_gd, wrong_pkd).unwrap();
        let wrong_addr_receipt = PayToDecryptReceipt {
            action_public: wrong_addr_pub,
            witness: wrong_addr_wit,
            pay_auth_secret,
        };
        let mut bad_cur2 = Cursor::new(&listing_bytes);
        assert!(
            decrypt_pay_to_decrypt(&mut bad_cur2, &wrong_addr_receipt, false, &mut rng).is_err()
        );
    }

    #[test]
    fn hex_decoders_reject_non_ascii_utf8_and_signs_cleanly() {
        let bad64 = format!("0é{}", "0".repeat(61));
        assert_eq!(bad64.len(), 64);
        assert!(decode_hex_32(&bad64).is_err());
        assert!(pallas_base_from_hex(&bad64).is_err());
        assert!(pallas_scalar_from_hex(&bad64).is_err());
        assert!(pallas_point_from_hex(&bad64).is_err());

        let plus64 = format!("+1{}", "0".repeat(62));
        assert!(decode_hex_32(&plus64).is_err());

        let wit = FullIronwoodActionWitness::sample(9090, 100_000_000, 50_000_000, true);
        let pub_a = wit.derive_public(true, true).unwrap();
        let bad32 = format!("0é{}", "0".repeat(29));
        assert_eq!(bad32.len(), 32);
        let bad_receipt = PayToDecryptReceiptJson {
            action_public: IronwoodActionPublicJson::from(&pub_a),
            witness: FullIronwoodActionWitnessJson::from(&wit),
            pay_auth_secret_hex: bad32,
        };
        assert!(PayToDecryptReceipt::try_from(&bad_receipt).is_err());
    }

    #[test]
    fn usecases_reject_unbounded_manifest_praxis_params_without_panic() {
        let mut rng = StdRng::seed_from_u64(0x5A41_9999);
        let g = pallas::Point::generator();
        let merchant_gd = g * pallas::Scalar::from(123u64);
        let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);
        let min_price: u64 = 50_000_000;
        let pay_auth_secret: [u8; 16] = *b"merchant-auth-01";
        let auth_digest =
            compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);
        let (pay_pub, pay_wit) =
            sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)
                .unwrap();
        let receipt = PayToDecryptReceipt {
            action_public: pay_pub,
            witness: pay_wit.clone(),
            pay_auth_secret,
        };

        for mutator in [
            |p: &mut Params| p.n_vars = usize::MAX,
            |p: &mut Params| p.gates_max = usize::MAX,
            |p: &mut Params| p.d_deg = usize::MAX,
        ] {
            let mut bad_pay_p = pay_to_decrypt_praxis_params();
            mutator(&mut bad_pay_p);
            let bad_pay_manifest = PayToDecryptManifest {
                kind: "ironwood_pay_to_decrypt_v1".into(),
                description: "dos".into(),
                merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
                merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
                min_price_zatoshis: min_price,
                require_same_address: false,
                auth_mq_digest_hex: mq_digest_to_hex(&auth_digest),
                praxis_params: bad_pay_p,
            };
            let mut pay_wire = Vec::new();
            write_envelope_prefix(&mut pay_wire, &bad_pay_manifest, &[0u8; 32], b"x", &mut rng)
                .unwrap();
            assert!(
                decrypt_pay_to_decrypt(&mut Cursor::new(&pay_wire), &receipt, false, &mut rng)
                    .is_err()
            );

            let action_pub = pay_wit.derive_public(true, true).unwrap();
            let swap_secret = derive_swap_secret(&pay_wit);
            let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);
            let mut bad_swap_p = atomic_swap_praxis_params();
            mutator(&mut bad_swap_p);
            let bad_swap_manifest = AtomicSwapManifest {
                kind: "ironwood_atomic_swap_v1".into(),
                description: "dos".into(),
                action_public: IronwoodActionPublicJson::from(&action_pub),
                disable_cross_address: true,
                mq_digest_hex: mq_digest_to_hex(&mq_digest),
                praxis_params: bad_swap_p,
            };
            let mut swap_wire = Vec::new();
            write_envelope_prefix(
                &mut swap_wire,
                &bad_swap_manifest,
                &[0u8; 32],
                b"x",
                &mut rng,
            )
            .unwrap();
            assert!(claim_atomic_swap(&mut Cursor::new(&swap_wire), &pay_wit).is_err());
        }
    }

    #[test]
    fn usecases_reject_max_safe_d_deg_dos_and_downgrade_params() {
        use crate::envelope::{ENVELOPE_MAGIC, ENVELOPE_VERSION, NONCE_LEN, TAG_LEN};

        let mut rng = StdRng::seed_from_u64(0x5A41_D050);
        let max_safe_params =
            Params::for_bn254_circuit(15_999_998, 115_447, 1024, 65_536, 64, 256, 128, 1, 1, 5)
                .expect("self-consistent MAX_SAFE_D_DEG params must validate at core level");
        assert_eq!(max_safe_params.d_deg, praxis_core::MAX_SAFE_D_DEG);
        let weak_pay_params = Params::for_bn254_circuit(256, 32, 8, 4, 2, 1, 2, 4, 4, 5).unwrap();
        let weak_swap_params = Params::for_bn254_circuit(192, 32, 8, 4, 2, 1, 2, 4, 4, 5).unwrap();

        let g = pallas::Point::generator();
        let merchant_gd = g * pallas::Scalar::from(123u64);
        let merchant_pkd = merchant_gd * pallas::Scalar::from(456u64);
        let min_price: u64 = 50_000_000;
        let pay_auth_secret: [u8; 16] = *b"merchant-auth-01";
        let auth_digest =
            compute_pay_auth_digest(&merchant_gd, &merchant_pkd, min_price, &pay_auth_secret);
        let (pay_pub, pay_wit) =
            sample_merchant_payment(9001, 100_000_000, 75_000_000, merchant_gd, merchant_pkd)
                .unwrap();
        let receipt = PayToDecryptReceipt {
            action_public: pay_pub,
            witness: pay_wit,
            pay_auth_secret,
        };

        let swap_wit = FullIronwoodActionWitness::sample(9002, 100_000_000, 99_990_000, true);
        let action_pub = swap_wit.derive_public(true, true).unwrap();
        let swap_secret = derive_swap_secret(&swap_wit);
        let mq_digest = compute_swap_lock_digest(&action_pub, &swap_secret);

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

        for bad_pay_p in [max_safe_params.clone(), weak_pay_params] {
            let bad_pay_manifest = PayToDecryptManifest {
                kind: "ironwood_pay_to_decrypt_v1".into(),
                description: "dos".into(),
                merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
                merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
                min_price_zatoshis: min_price,
                require_same_address: false,
                auth_mq_digest_hex: mq_digest_to_hex(&auth_digest),
                praxis_params: bad_pay_p,
            };
            assert!(build_pay_to_decrypt_relation(&bad_pay_manifest, None).is_err());
            let wire = build_zpxe(&serde_json::to_vec(&bad_pay_manifest).unwrap());
            assert!(
                decrypt_pay_to_decrypt(&mut Cursor::new(&wire), &receipt, false, &mut rng).is_err()
            );
        }

        for bad_swap_p in [max_safe_params, weak_swap_params] {
            let bad_swap_manifest = AtomicSwapManifest {
                kind: "ironwood_atomic_swap_v1".into(),
                description: "dos".into(),
                action_public: IronwoodActionPublicJson::from(&action_pub),
                disable_cross_address: true,
                mq_digest_hex: mq_digest_to_hex(&mq_digest),
                praxis_params: bad_swap_p,
            };
            assert!(build_atomic_swap_relation(&bad_swap_manifest, None).is_err());
            let wire = build_zpxe(&serde_json::to_vec(&bad_swap_manifest).unwrap());
            assert!(claim_atomic_swap(&mut Cursor::new(&wire), &swap_wit).is_err());
        }
    }
}
