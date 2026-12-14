//! Single-Ciphertext Zero-Knowledge Proof of Correct Encryption (`zk-PoCE`, `ZVP2` v1)
//! on BN254 (`k = 1`, replacing `k = 40` Cut-and-Choose `ZVWE`).
//!
//! ## Cryptographic Architecture
//!
//! 1. **Streaming BLAKE3 Fiat-Shamir RLC & Parallel Pippenger MSM (`F1.1`)**:
//!    - Encrypts a 254-bit adaptor share `r_sample ∈ [1, 2^254)` using canonical streaming BN254
//!      Praxis encryption (`ZCPX` v1, `&Blake3FormOracle`, `&Blake3Kdf`).
//!    - Streams the entire `ZCPX` v1 ciphertext together with domain tag, `params_fingerprint`,
//!      `manifest`, `adaptor_curve`, `adaptor_pub_y`, and `d_offset` through BLAKE3 to derive
//!      non-zero Schwartz-Zippel challenges `(rho_1, rho_2) ∈ Fr_BN254*`.
//!    - Deterministically validates EVERY `G1` (`Validate::Yes`) and `G2` (`Validate::Yes`,
//!      including prime-order `r` subgroup membership) point in parallel chunks and folds them
//!      into `(C_1, C_2)` via `VariableBaseMSM::msm_unchecked`.
//!    - Validates `CT.gt != 0` and `CT.gt^r == 1` (`μ_r ⊂ Fq12*`).
//!
//! 2. **Factored Native-`Fr` R1CS + In-Circuit `G_T^kappa` & `BLAKE3` (`F1.2`)**:
//!    - Reusable per-`Params` `LegoGroth16` CRS (`OnceLock`, pinned `expected_vk`), with only
//!      `16` public inputs for `vwe_arch_a_praxis_params()` (`rho_1, rho_2, z_1[d..n], z_rho2[d..n],
//!      cm_lo, cm_hi, b_g1, delta_const, m_c0, m_c1`).
//!    - Proves `ValidCoins` (`w0, w[0..N) < g`, exact `sum_tail / 2` integer floor division,
//!      `14` nonzero unit scalars, `!is_forbidden_eps`, `W_all(tau) != 0`), shared
//!      Paterson-Stockmeyer `W_all(tau)` / `Z0(tau)` + active Lagrange `L_k(tau)`, `FormOracle`
//!      collapse via `eval_z` duality, exact factored `(e_1, e_2, kappa, alpha_kappa)`,
//!      4-limb `2^68`-CRT `G_T^kappa` (`10`-bit `16×64` comb) + canonical `< p` reduction,
//!      7-block `BLAKE3` KDF (`b"zcash-praxis/H_key/v1" || key_gt`), and `cm == pad XOR r_sample`
//!      with `r_sample = sum_{i=0}^{15} s_i * 2^{16i} < 2^254`.
//!
//! 3. **Zero-Gap `LegoGroth16` `Comm_slot` + 16-Limb Cross-Group Sigma (`F1.3`)**:
//!    - Single `LegoGroth16` committed-witness slot `(Comm_slot, r_slot_pt)` holding the `19`
//!      witness scalars `(e_1, e_2, alpha_kappa, s_0..s_15)`, verified via 6-pairing check.
//!    - Simultaneous 16-limb (`s_i < 2^16`, `s_15 < 2^14`, `z_si ∈ [2^144, 2^251)`, 128-bit `c`)
//!      Sigma protocol linking `(Comm_slot, r_slot_pt, C_1, C_2, CT.gt, R = r_sample * G_adaptor)`
//!      where `Y = R + d_offset * G_adaptor`, extensible across [`PallasSpendAuthCurve`] and
//!      pure-`ark-ff` [`Secp256k1Curve`] (EVM-compatible).

use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use ark_bn254::{Bn254, Fq, Fq12, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{
    AffineRepr, CurveConfig, CurveGroup, VariableBaseMSM,
    pairing::{Pairing, PairingOutput},
    short_weierstrass::{self, SWCurveConfig},
    twisted_edwards::{self, MontCurveConfig, TECurveConfig},
};
use ark_ff::{
    AdditiveGroup, BigInt, BigInteger, Field, Fp256, MontBackend, MontConfig, MontFp, One,
    PrimeField, UniformRand, Zero,
};
use ark_groth16::{Groth16, Proof, ProvingKey};
use ark_r1cs_std::{
    R1CSVar,
    alloc::AllocVar,
    boolean::Boolean,
    convert::ToBitsGadget,
    eq::EqGadget,
    fields::{FieldVar, fp::FpVar},
};
use ark_relations::r1cs::{
    ConstraintSynthesizer, ConstraintSystem, ConstraintSystemRef, OptimizationGoal, SynthesisError,
};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Compress, Valid, Validate};
use ark_snark::SNARK;
use ff::{Field as FfField, PrimeField as FfPrimeField};
use group::{Group, GroupEncoding};
use pasta_curves::pallas;
use praxis_core::{
    BilinearGroups, Blake3FormOracle, Blake3Kdf, Bn254Groups, Coins, FormOracle, Kdf, Msg, Params,
    RowPoints, Seed, SparsePublicParams, SparseQap, WIRE_HEADER_BYTES, WIRE_VERSION,
    decrypt_streaming_bn254,
    enc::ScalarCoins,
    encrypt_streaming_bn254_with_coins, msm_g2_small_bn254, params_fingerprint,
    published::{count_g1, count_g2},
    search::SearchSample,
    wire::{BN254_G2_COEFF_MAX, BN254_G2_COFACTOR_MIN_PRIME, BN254_G2_SUBGROUP_TRIALS, WIRE_MAGIC},
    wire_byte_len,
};
use rand::{CryptoRng, RngCore, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::arch_a_we::{
    ArchAPairingManifest, ArchAPairingWitness, build_arch_a_pairing_relation,
    validate_arch_a_praxis_params,
};
use crate::ironwood_crypto::{FullIronwoodActionWitness, spend_auth_g};
use crate::ironwood_in_groth16::one_hot_bits_var;
use crate::merkle_folding::poseidon_bn254_hash_4_var;
use crate::mq_commit::fr_from_hex;
use crate::trustless_circuit::poseidon_bn254_hash_4;
use crate::vwe_swap::{
    create_vwe_adaptor_bundle, decrypt_vwe_adaptor_secret, sample_vwe_arch_a_statement,
    verify_vwe_bundle_before_paying, write_vwe_bundle,
};

pub const ZVP2_MAGIC: &[u8; 4] = b"ZVP2";
pub const ZVP2_VERSION: u32 = 1;
pub const MAX_ZVP2_HEADER_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ZVP2_PROOF_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_ZVP2_CT_BYTES: u64 = 256 * 1024 * 1024;
pub const ZK_POCE_BUNDLE_KIND: &str = "ironwood_zk_poce_v1";

const RLC_DOMAIN: &[u8] = b"zcash-praxis/zk-poce/rlc/v1";
const SIGMA_DOMAIN: &[u8] = b"zcash-praxis/zk-poce/sigma/v1";
const CRS_DOMAIN: &[u8] = b"zcash-praxis/zk-poce/legogroth16-setup/v1";
const H_KEY_DOMAIN: &[u8; 21] = b"zcash-praxis/H_key/v1";

const SLOT_LEN: usize = 19; // e_1, e_2, alpha_kappa, s_0..s_15
const G1_CHUNK_PTS: usize = 32_768;
const G2_CHUNK_PTS: usize = 16_384;
const BN254_G1_COMPRESSED_BYTES: usize = 32;
const BN254_G2_COMPRESSED_BYTES: usize = 64;
const BN254_GT_COMPRESSED_BYTES: usize = 384;

const CRS_CACHE_MAGIC: &[u8; 8] = b"ZVP2CRS1";
const CRS_CACHE_VERSION: u32 = 1;

/// Selects the in-circuit KDF used by `zk-PoCE` (`ZVP2`):
/// - `Blake3V1`: 7-block `BLAKE3` (`b"zcash-praxis/H_key/v1"`, `434,073` R1CS constraints, v1 default).
/// - `PoseidonV2`: native BN254 Poseidon-4 tree (`~2,300` KDF constraints vs. `~220,000` for BLAKE3,
///   shrinking total R1CS by `~2x` for faster `LegoGroth16` lock and smaller CRS).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ZkPoceKdfMode {
    #[default]
    Blake3V1,
    PoseidonV2,
}

impl ZkPoceKdfMode {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Blake3V1 => 1,
            Self::PoseidonV2 => 2,
        }
    }

    pub const fn tag(self) -> &'static str {
        match self {
            Self::Blake3V1 => "blake3-v1",
            Self::PoseidonV2 => "poseidon-v2",
        }
    }
}

/// Native-`Fr` BN254 Poseidon KDF (`ZVP2` v2 profile) hashing canonical `[kappa]_T` bytes
/// (`384 B = 24 x 16B LE` chunks) with a 9-call `poseidon_bn254_hash_4` tree (~2.3k R1CS).
#[derive(Clone, Debug, Default)]
pub struct PoseidonKdf;

fn poseidon_kdf_domain_fr(tag: &[u8]) -> Fr {
    let h = blake3::hash(tag);
    Fr::from_le_bytes_mod_order(h.as_bytes())
}

impl Kdf for PoseidonKdf {
    fn derive_mask<B: BilinearGroups>(&self, key_elem: &B::GT) -> Msg {
        let bytes = B::serialize_gt(key_elem);
        assert_eq!(
            bytes.len(),
            BN254_GT_COMPRESSED_BYTES,
            "PoseidonKdf requires 384-byte BN254 GT serialization"
        );
        let mut chunks = [Fr::zero(); 24];
        for (i, dst) in chunks.iter_mut().enumerate() {
            let v = u128::from_le_bytes(bytes[16 * i..16 * (i + 1)].try_into().unwrap());
            *dst = Fr::from(v);
        }
        let h0 = poseidon_bn254_hash_4(chunks[0], chunks[1], chunks[2], chunks[3]);
        let h1 = poseidon_bn254_hash_4(chunks[4], chunks[5], chunks[6], chunks[7]);
        let h2 = poseidon_bn254_hash_4(chunks[8], chunks[9], chunks[10], chunks[11]);
        let h3 = poseidon_bn254_hash_4(chunks[12], chunks[13], chunks[14], chunks[15]);
        let h4 = poseidon_bn254_hash_4(chunks[16], chunks[17], chunks[18], chunks[19]);
        let h5 = poseidon_bn254_hash_4(chunks[20], chunks[21], chunks[22], chunks[23]);

        let dom_lo = poseidon_kdf_domain_fr(b"zcash-praxis/H_key/poseidon-v2/lo");
        let dom_hi = poseidon_kdf_domain_fr(b"zcash-praxis/H_key/poseidon-v2/hi");
        let dom_out = poseidon_kdf_domain_fr(b"zcash-praxis/H_key/poseidon-v2/out");
        let root_lo = poseidon_bn254_hash_4(dom_lo, h0, h1, h2);
        let root_hi = poseidon_bn254_hash_4(dom_hi, h3, h4, h5);
        let pad_fr = poseidon_bn254_hash_4(dom_out, root_lo, root_hi, Fr::from(bytes.len() as u64));

        let mut out = [0u8; 32];
        let raw = pad_fr.into_bigint().to_bytes_le();
        out[..raw.len().min(32)].copy_from_slice(&raw[..raw.len().min(32)]);
        out
    }
}

fn poseidon_h_key_var(
    key_gt_bytes: &[Vec<Boolean<Fr>>],
) -> Result<Vec<Boolean<Fr>>, SynthesisError> {
    assert_eq!(key_gt_bytes.len(), BN254_GT_COMPRESSED_BYTES);
    let mut chunks = Vec::with_capacity(24);
    for i in 0..24 {
        let mut acc = FpVar::zero();
        let mut pow = Fr::one();
        for b_idx in 0..16 {
            for bit in &key_gt_bytes[16 * i + b_idx] {
                let b_fp: FpVar<Fr> = bit.clone().into();
                acc += b_fp * pow;
                pow.double_in_place();
            }
        }
        chunks.push(acc);
    }
    let h0 = poseidon_bn254_hash_4_var(&chunks[0], &chunks[1], &chunks[2], &chunks[3])?;
    let h1 = poseidon_bn254_hash_4_var(&chunks[4], &chunks[5], &chunks[6], &chunks[7])?;
    let h2 = poseidon_bn254_hash_4_var(&chunks[8], &chunks[9], &chunks[10], &chunks[11])?;
    let h3 = poseidon_bn254_hash_4_var(&chunks[12], &chunks[13], &chunks[14], &chunks[15])?;
    let h4 = poseidon_bn254_hash_4_var(&chunks[16], &chunks[17], &chunks[18], &chunks[19])?;
    let h5 = poseidon_bn254_hash_4_var(&chunks[20], &chunks[21], &chunks[22], &chunks[23])?;

    let dom_lo = FpVar::Constant(poseidon_kdf_domain_fr(b"zcash-praxis/H_key/poseidon-v2/lo"));
    let dom_hi = FpVar::Constant(poseidon_kdf_domain_fr(b"zcash-praxis/H_key/poseidon-v2/hi"));
    let dom_out = FpVar::Constant(poseidon_kdf_domain_fr(
        b"zcash-praxis/H_key/poseidon-v2/out",
    ));
    let root_lo = poseidon_bn254_hash_4_var(&dom_lo, &h0, &h1, &h2)?;
    let root_hi = poseidon_bn254_hash_4_var(&dom_hi, &h3, &h4, &h5)?;
    let len_var = FpVar::Constant(Fr::from(BN254_GT_COMPRESSED_BYTES as u64));
    let pad_fr = poseidon_bn254_hash_4_var(&dom_out, &root_lo, &root_hi, &len_var)?;

    let mut bits = pad_fr.to_bits_le()?;
    bits.truncate(254);
    bits.push(Boolean::FALSE);
    bits.push(Boolean::FALSE);
    Ok(bits)
}

// ---------------------------------------------------------------------------
// Hex & Bounded Deserialization Helpers
// ---------------------------------------------------------------------------

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex_bytes(s: &str, expected_bytes: Option<usize>) -> Result<Vec<u8>, String> {
    if !s.is_ascii() || !s.len().is_multiple_of(2) {
        return Err(format!("invalid hex string length {}", s.len()));
    }
    let byte_len = s.len() / 2;
    if let Some(exp) = expected_bytes
        && byte_len != exp
    {
        return Err(format!(
            "expected {exp} bytes ({} hex chars), got {byte_len} bytes",
            exp * 2
        ));
    }
    let mut out = Vec::with_capacity(byte_len);
    for (i, chunk) in s.as_bytes().chunks_exact(2).enumerate() {
        let pair =
            std::str::from_utf8(chunk).map_err(|e| format!("non-UTF8 hex at byte {i}: {e}"))?;
        if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid hex at byte {i}: '{pair}'"));
        }
        let val =
            u8::from_str_radix(pair, 16).map_err(|e| format!("invalid hex at byte {i}: {e}"))?;
        out.push(val);
    }
    Ok(out)
}

fn decode_hex_32(s: &str) -> Result<[u8; 32], String> {
    let bytes = decode_hex_bytes(s, Some(32))?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

fn read_bounded_exact<R: Read>(
    r: &mut R,
    len: u64,
    max_len: u64,
    label: &str,
) -> Result<Vec<u8>, String> {
    if len > max_len {
        return Err(format!(
            "ZVP2 {label} length {len} exceeds maximum allowed {max_len} bytes"
        ));
    }
    let len_usize =
        usize::try_from(len).map_err(|_| format!("ZVP2 {label} length {len} overflows usize"))?;
    let mut buf = Vec::new();
    r.by_ref()
        .take(len)
        .read_to_end(&mut buf)
        .map_err(|e| format!("ZVP2 read failed ({label}): {e}"))?;
    if buf.len() != len_usize {
        return Err(format!(
            "ZVP2 read failed ({label}): unexpected EOF after {} of {len_usize} bytes",
            buf.len()
        ));
    }
    Ok(buf)
}

// ---------------------------------------------------------------------------
// Pure-ark-ff Secp256k1 Curve (EVM & SEC1 Compatible, Zero New Crate Deps)
// ---------------------------------------------------------------------------

#[allow(unexpected_cfgs)]
mod secp256k1_impl {
    use super::*;

    /// `secp256k1` base field `Fp`:
    /// `p = 2^256 - 2^32 - 977 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F`.
    #[derive(MontConfig)]
    #[modulus = "115792089237316195423570985008687907853269984665640564039457584007908834671663"]
    #[generator = "3"]
    pub struct Secp256k1FqConfig;

    /// `secp256k1` scalar field `Fr`:
    /// `n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141`.
    #[derive(MontConfig)]
    #[modulus = "115792089237316195423570985008687907852837564279074904382605163141518161494337"]
    #[generator = "7"]
    pub struct Secp256k1FrConfig;

    pub type Secp256k1Fq = Fp256<MontBackend<Secp256k1FqConfig, 4>>;
    pub type Secp256k1Fr = Fp256<MontBackend<Secp256k1FrConfig, 4>>;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Secp256k1Config;

    impl CurveConfig for Secp256k1Config {
        type BaseField = Secp256k1Fq;
        type ScalarField = Secp256k1Fr;

        const COFACTOR: &'static [u64] = &[1];
        const COFACTOR_INV: Secp256k1Fr = Secp256k1Fr::ONE;
    }

    impl SWCurveConfig for Secp256k1Config {
        const COEFF_A: Secp256k1Fq = Secp256k1Fq::ZERO;
        const COEFF_B: Secp256k1Fq = MontFp!("7");
        const GENERATOR: Secp256k1Affine = Secp256k1Affine::new_unchecked(
            MontFp!(
                "55066263022277343669578718895168534326250603453777594175500187360389116729240"
            ),
            MontFp!(
                "32670510020758816978083085130507043184471273380659243275938904335757337482424"
            ),
        );

        #[inline(always)]
        fn mul_by_a(_elem: Self::BaseField) -> Self::BaseField {
            Secp256k1Fq::ZERO
        }

        #[inline(always)]
        fn add_b(elem: Self::BaseField) -> Self::BaseField {
            elem + Self::COEFF_B
        }
    }

    pub type Secp256k1Affine = short_weierstrass::Affine<Secp256k1Config>;
    pub type Secp256k1Projective = short_weierstrass::Projective<Secp256k1Config>;
}

pub use secp256k1_impl::{
    Secp256k1Affine, Secp256k1Config, Secp256k1Fq, Secp256k1Fr, Secp256k1Projective,
};

fn secp256k1_fq_from_be_strict(bytes: &[u8]) -> Result<Secp256k1Fq, String> {
    if bytes.len() != 32 {
        return Err(format!(
            "expected 32 bytes for Secp256k1 Fq, got {}",
            bytes.len()
        ));
    }
    let mut le = [0u8; 32];
    for (i, &b) in bytes.iter().enumerate() {
        le[31 - i] = b;
    }
    let bigint = BigInt::<4>::deserialize_uncompressed(&le[..])
        .map_err(|e| format!("Secp256k1 Fq bigint decode failed: {e}"))?;
    Secp256k1Fq::from_bigint(bigint)
        .ok_or_else(|| "Secp256k1 Fq coordinate >= field modulus p".into())
}

fn secp256k1_fq_to_be(x: Secp256k1Fq) -> [u8; 32] {
    let le = x.into_bigint().to_bytes_le();
    let mut be = [0u8; 32];
    for (i, &b) in le.iter().enumerate().take(32) {
        be[31 - i] = b;
    }
    be
}

/// Encode a non-identity `Secp256k1Projective` point as standard 33-byte SEC1 compressed pubkey.
pub fn secp256k1_to_sec1_compressed(pt: &Secp256k1Projective) -> Result<[u8; 33], String> {
    let aff = pt.into_affine();
    if aff.is_zero() {
        return Err("Secp256k1 identity point has no SEC1 compressed encoding".into());
    }
    let y_is_odd = aff.y.into_bigint().is_odd();
    let mut out = [0u8; 33];
    out[0] = if y_is_odd { 0x03 } else { 0x02 };
    out[1..33].copy_from_slice(&secp256k1_fq_to_be(aff.x));
    Ok(out)
}

/// Decode and validate a 33-byte SEC1 compressed `Secp256k1` pubkey (on-curve, non-identity).
pub fn secp256k1_from_sec1_compressed(bytes: &[u8]) -> Result<Secp256k1Projective, String> {
    if bytes.len() != 33 {
        return Err(format!(
            "expected 33-byte SEC1 compressed Secp256k1 key, got {} bytes",
            bytes.len()
        ));
    }
    let want_odd = match bytes[0] {
        0x02 => false,
        0x03 => true,
        other => return Err(format!("invalid SEC1 compressed prefix 0x{other:02x}")),
    };
    let x = secp256k1_fq_from_be_strict(&bytes[1..33])?;
    let rhs = x.square() * x + Secp256k1Config::COEFF_B;
    // Since p ≡ 3 (mod 4), sqrt(rhs) = rhs^((p + 1) / 4) mod p.
    // (p + 1) / 4 = 0x3FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFBFFFFF0C
    const P_PLUS_1_DIV_4: [u64; 4] = [
        0xffff_ffff_bfff_ff0c,
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        0x3fff_ffff_ffff_ffff,
    ];
    let mut y = rhs.pow(P_PLUS_1_DIV_4);
    if y.square() != rhs {
        return Err("SEC1 compressed point x is not on secp256k1".into());
    }
    if y.into_bigint().is_odd() != want_odd {
        y = -y;
    }
    let aff = Secp256k1Affine::new_unchecked(x, y);
    if !aff.is_on_curve() || !aff.is_in_correct_subgroup_assuming_on_curve() || aff.is_zero() {
        return Err("decoded SEC1 point failed secp256k1 validation".into());
    }
    Ok(aff.into_group())
}

/// Encode a non-identity `Secp256k1Projective` point as EVM 64-byte `(x_be || y_be)` pubkey.
pub fn secp256k1_to_evm_uncompressed(pt: &Secp256k1Projective) -> Result<[u8; 64], String> {
    let aff = pt.into_affine();
    if aff.is_zero() {
        return Err("Secp256k1 identity point has no EVM uncompressed encoding".into());
    }
    let mut out = [0u8; 64];
    out[..32].copy_from_slice(&secp256k1_fq_to_be(aff.x));
    out[32..64].copy_from_slice(&secp256k1_fq_to_be(aff.y));
    Ok(out)
}

/// Decode and validate an EVM 64-byte `(x_be || y_be)` `Secp256k1` pubkey.
pub fn secp256k1_from_evm_uncompressed(bytes: &[u8; 64]) -> Result<Secp256k1Projective, String> {
    let x = secp256k1_fq_from_be_strict(&bytes[..32])?;
    let y = secp256k1_fq_from_be_strict(&bytes[32..64])?;
    let aff = Secp256k1Affine::new_unchecked(x, y);
    if !aff.is_on_curve() || !aff.is_in_correct_subgroup_assuming_on_curve() || aff.is_zero() {
        return Err("EVM (x, y) point is not on secp256k1".into());
    }
    Ok(aff.into_group())
}

// ---------------------------------------------------------------------------
// Pure-ark-ff Ed25519 Curve (Solana / RFC 8032 Compatible, Zero New Crate Deps)
// ---------------------------------------------------------------------------

#[allow(unexpected_cfgs)]
mod ed25519_impl {
    use super::*;

    /// `Ed25519` base field `Fp`: `p = 2^255 - 19`.
    #[derive(MontConfig)]
    #[modulus = "57896044618658097711785492504343953926634992332820282019728792003956564819949"]
    #[generator = "2"]
    pub struct Ed25519FqConfig;

    /// `Ed25519` prime-order subgroup scalar field `Fr`:
    /// `L = 2^252 + 27742317777372353535851937790883648493`.
    #[derive(MontConfig)]
    #[modulus = "7237005577332262213973186563042994240857116359379907606001950938285454250989"]
    #[generator = "2"]
    pub struct Ed25519FrConfig;

    pub type Ed25519Fq = Fp256<MontBackend<Ed25519FqConfig, 4>>;
    pub type Ed25519Fr = Fp256<MontBackend<Ed25519FrConfig, 4>>;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Ed25519Config;

    impl CurveConfig for Ed25519Config {
        type BaseField = Ed25519Fq;
        type ScalarField = Ed25519Fr;

        const COFACTOR: &'static [u64] = &[8];
        const COFACTOR_INV: Ed25519Fr =
            MontFp!("2713877091499598330239944961141122840321418634767465352250731601857045344121");
    }

    impl MontCurveConfig for Ed25519Config {
        const COEFF_A: Ed25519Fq = MontFp!("486662");
        const COEFF_B: Ed25519Fq = Ed25519Fq::ONE;
        type TECurveConfig = Ed25519Config;
    }

    impl TECurveConfig for Ed25519Config {
        const COEFF_A: Ed25519Fq = MontFp!(
            "57896044618658097711785492504343953926634992332820282019728792003956564819948"
        );
        const COEFF_D: Ed25519Fq = MontFp!(
            "37095705934669439343138083508754565189542113879843219016388785533085940283555"
        );
        const GENERATOR: Ed25519Affine = Ed25519Affine::new_unchecked(
            MontFp!(
                "15112221349535400772501151409588531511454012693041857206046113283949847762202"
            ),
            MontFp!(
                "46316835694926478169428394003475163141307993866256225615783033603165251855960"
            ),
        );
        type MontCurveConfig = Ed25519Config;

        #[inline(always)]
        fn mul_by_a(elem: Self::BaseField) -> Self::BaseField {
            -elem
        }
    }

    pub type Ed25519Affine = twisted_edwards::Affine<Ed25519Config>;
    pub type Ed25519Projective = twisted_edwards::Projective<Ed25519Config>;
}

pub use ed25519_impl::{Ed25519Affine, Ed25519Config, Ed25519Fq, Ed25519Fr, Ed25519Projective};

/// Encode a non-identity prime-order `Ed25519Projective` point in canonical RFC 8032 32-byte format.
pub fn ed25519_to_rfc8032_compressed(pt: &Ed25519Projective) -> Result<[u8; 32], String> {
    let aff = pt.into_affine();
    if aff.is_zero() {
        return Err("Ed25519 identity point rejected for adaptor key".into());
    }
    let y_le = aff.y.into_bigint().to_bytes_le();
    let mut out = [0u8; 32];
    out[..y_le.len().min(32)].copy_from_slice(&y_le[..y_le.len().min(32)]);
    if aff.x.into_bigint().is_odd() {
        out[31] |= 0x80;
    }
    Ok(out)
}

/// Decode and strictly validate a 32-byte RFC 8032 `Ed25519` point (canonical `< p`, on-curve,
/// prime-order subgroup `L`, non-identity — rejecting all low-order torsion points).
pub fn ed25519_from_rfc8032_compressed(bytes: &[u8]) -> Result<Ed25519Projective, String> {
    if bytes.len() != 32 {
        return Err(format!(
            "expected 32-byte RFC 8032 Ed25519 point, got {} bytes",
            bytes.len()
        ));
    }
    let want_x_odd = (bytes[31] & 0x80) != 0;
    let mut y_le = [0u8; 32];
    y_le.copy_from_slice(bytes);
    y_le[31] &= 0x7F;
    let y_bigint = BigInt::<4>::deserialize_uncompressed(&y_le[..])
        .map_err(|e| format!("Ed25519 y bigint decode failed: {e}"))?;
    let y = Ed25519Fq::from_bigint(y_bigint)
        .ok_or_else(|| "non-canonical Ed25519 y coordinate >= p".to_string())?;
    let y2 = y.square();
    let num = y2 - Ed25519Fq::ONE;
    let den = Ed25519Config::COEFF_D * y2 + Ed25519Fq::ONE;
    let den_inv = den
        .inverse()
        .ok_or_else(|| "degenerate Ed25519 denominator".to_string())?;
    let x2 = num * den_inv;
    let mut x = x2
        .sqrt()
        .ok_or_else(|| "Ed25519 compressed y is not on curve".to_string())?;
    if x.is_zero() && want_x_odd {
        return Err("non-canonical Ed25519 negative zero x".into());
    }
    if x.into_bigint().is_odd() != want_x_odd {
        x = -x;
    }
    let aff = Ed25519Affine::new_unchecked(x, y);
    if !aff.is_on_curve() || !aff.is_in_correct_subgroup_assuming_on_curve() || aff.is_zero() {
        return Err("decoded Ed25519 point failed prime-order subgroup validation".into());
    }
    Ok(aff.into_group())
}

// ---------------------------------------------------------------------------
// AdaptorCurve Trait & Implementations
// ---------------------------------------------------------------------------

/// Supported adaptor-signature curve backends for `zk-PoCE` (`ZVP2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AdaptorCurveId {
    PallasSpendAuth = 1,
    Secp256k1 = 2,
    Ed25519 = 3,
}

impl AdaptorCurveId {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::PallasSpendAuth),
            2 => Ok(Self::Secp256k1),
            3 => Ok(Self::Ed25519),
            _ => Err(format!("unsupported AdaptorCurveId {v}")),
        }
    }
}

/// Extensible adaptor-curve interface enabling `zk-PoCE` across Pallas (`SpendAuthG`) and
/// `Secp256k1`/EVM without modifying the BN254 Praxis circuit.
pub trait AdaptorCurve: Sized + Send + Sync + 'static {
    const CURVE_ID: AdaptorCurveId;
    const CURVE_NAME: &'static str;

    type Scalar: Clone + Eq + std::fmt::Debug + Send + Sync;
    type Point: Clone + Eq + std::fmt::Debug + Send + Sync;

    fn generator() -> Self::Point;
    fn is_identity(pt: &Self::Point) -> bool;
    fn scalar_is_zero(s: &Self::Scalar) -> bool;
    fn scalar_add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;
    fn scalar_sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;
    fn generator_mul(s: &Self::Scalar) -> Self::Point;
    fn point_add(a: &Self::Point, b: &Self::Point) -> Self::Point;
    fn point_sub(a: &Self::Point, b: &Self::Point) -> Self::Point;
    fn scalar_from_u128(v: u128) -> Self::Scalar;
    fn scalar_from_le_bytes_254(bytes: &[u8; 32]) -> Result<Self::Scalar, String>;
    fn scalar_from_le_bytes_strict(bytes: &[u8; 32]) -> Result<Self::Scalar, String>;
    fn scalar_to_le_bytes(s: &Self::Scalar) -> [u8; 32];
    fn serialize_point(pt: &Self::Point) -> Result<Vec<u8>, String>;
    fn deserialize_point(bytes: &[u8]) -> Result<Self::Point, String>;
    fn random_scalar<R: RngCore + CryptoRng>(rng: &mut R) -> Self::Scalar;

    /// Compute `(sum_{i=0}^{15} z_i * 2^{16*i}) * G_adaptor` for 252-bit non-negative `z_i`.
    fn limbs_16bit_to_point(limbs_z: &[[u8; 32]; 16]) -> Result<Self::Point, String>;
}

/// Zcash Orchard / Ironwood `Pallas` adaptor curve using canonical `SpendAuthG`.
pub struct PallasSpendAuthCurve;

impl AdaptorCurve for PallasSpendAuthCurve {
    const CURVE_ID: AdaptorCurveId = AdaptorCurveId::PallasSpendAuth;
    const CURVE_NAME: &'static str = "pallas-spend-auth";

    type Scalar = pallas::Scalar;
    type Point = pallas::Point;

    fn generator() -> Self::Point {
        spend_auth_g()
    }

    fn is_identity(pt: &Self::Point) -> bool {
        bool::from(pt.is_identity())
    }

    fn scalar_is_zero(s: &Self::Scalar) -> bool {
        *s == pallas::Scalar::ZERO
    }

    fn scalar_add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a + *b
    }

    fn scalar_sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a - *b
    }

    fn generator_mul(s: &Self::Scalar) -> Self::Point {
        spend_auth_g() * *s
    }

    fn point_add(a: &Self::Point, b: &Self::Point) -> Self::Point {
        *a + *b
    }

    fn point_sub(a: &Self::Point, b: &Self::Point) -> Self::Point {
        *a - *b
    }

    fn scalar_from_u128(v: u128) -> Self::Scalar {
        pallas::Scalar::from_u128(v)
    }

    fn scalar_from_le_bytes_254(bytes: &[u8; 32]) -> Result<Self::Scalar, String> {
        if (bytes[31] & 0xC0) != 0 {
            return Err("r_sample exceeds 2^254".into());
        }
        Self::scalar_from_le_bytes_strict(bytes)
    }

    fn scalar_from_le_bytes_strict(bytes: &[u8; 32]) -> Result<Self::Scalar, String> {
        Option::<pallas::Scalar>::from(pallas::Scalar::from_repr(*bytes))
            .ok_or_else(|| "non-canonical Pallas scalar encoding".into())
    }

    fn scalar_to_le_bytes(s: &Self::Scalar) -> [u8; 32] {
        s.to_repr()
    }

    fn serialize_point(pt: &Self::Point) -> Result<Vec<u8>, String> {
        if bool::from(pt.is_identity()) {
            return Err("Pallas adaptor point cannot be identity".into());
        }
        Ok(pt.to_bytes().as_ref().to_vec())
    }

    fn deserialize_point(bytes: &[u8]) -> Result<Self::Point, String> {
        if bytes.len() != 32 {
            return Err(format!(
                "expected 32-byte Pallas point, got {}",
                bytes.len()
            ));
        }
        let mut arr = [0u8; 32];
        arr.copy_from_slice(bytes);
        let pt = Option::<pallas::Point>::from(pallas::Point::from_bytes(&arr))
            .ok_or_else(|| "invalid Pallas point encoding".to_string())?;
        if bool::from(pt.is_identity()) {
            return Err("Pallas adaptor point cannot be identity".into());
        }
        Ok(pt)
    }

    fn random_scalar<R: RngCore + CryptoRng>(rng: &mut R) -> Self::Scalar {
        <pallas::Scalar as ff::Field>::random(rng)
    }

    fn limbs_16bit_to_point(limbs_z: &[[u8; 32]; 16]) -> Result<Self::Point, String> {
        let mut shift = pallas::Scalar::ONE;
        let two16 = pallas::Scalar::from(1u64 << 16);
        let mut acc = pallas::Scalar::ZERO;
        for z_bytes in limbs_z {
            let zi = Self::scalar_from_le_bytes_strict(z_bytes)?;
            acc += zi * shift;
            shift *= two16;
        }
        Ok(spend_auth_g() * acc)
    }
}

/// Pure-`ark-ff` `Secp256k1` adaptor curve (SEC1 33-byte compressed & EVM 64-byte `(x, y)`).
pub struct Secp256k1Curve;

impl AdaptorCurve for Secp256k1Curve {
    const CURVE_ID: AdaptorCurveId = AdaptorCurveId::Secp256k1;
    const CURVE_NAME: &'static str = "secp256k1";

    type Scalar = Secp256k1Fr;
    type Point = Secp256k1Projective;

    fn generator() -> Self::Point {
        Secp256k1Affine::generator().into_group()
    }

    fn is_identity(pt: &Self::Point) -> bool {
        pt.is_zero()
    }

    fn scalar_is_zero(s: &Self::Scalar) -> bool {
        s.is_zero()
    }

    fn scalar_add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a + *b
    }

    fn scalar_sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a - *b
    }

    fn generator_mul(s: &Self::Scalar) -> Self::Point {
        Secp256k1Affine::generator().into_group() * *s
    }

    fn point_add(a: &Self::Point, b: &Self::Point) -> Self::Point {
        *a + *b
    }

    fn point_sub(a: &Self::Point, b: &Self::Point) -> Self::Point {
        *a - *b
    }

    fn scalar_from_u128(v: u128) -> Self::Scalar {
        Secp256k1Fr::from(v)
    }

    fn scalar_from_le_bytes_254(bytes: &[u8; 32]) -> Result<Self::Scalar, String> {
        if (bytes[31] & 0xC0) != 0 {
            return Err("r_sample exceeds 2^254".into());
        }
        Self::scalar_from_le_bytes_strict(bytes)
    }

    fn scalar_from_le_bytes_strict(bytes: &[u8; 32]) -> Result<Self::Scalar, String> {
        let bigint = BigInt::<4>::deserialize_uncompressed(&bytes[..])
            .map_err(|e| format!("Secp256k1 scalar bigint decode failed: {e}"))?;
        Secp256k1Fr::from_bigint(bigint).ok_or_else(|| "non-canonical Secp256k1 scalar >= n".into())
    }

    fn scalar_to_le_bytes(s: &Self::Scalar) -> [u8; 32] {
        let vec = s.into_bigint().to_bytes_le();
        let mut out = [0u8; 32];
        out[..vec.len().min(32)].copy_from_slice(&vec[..vec.len().min(32)]);
        out
    }

    fn serialize_point(pt: &Self::Point) -> Result<Vec<u8>, String> {
        secp256k1_to_sec1_compressed(pt).map(|b| b.to_vec())
    }

    fn deserialize_point(bytes: &[u8]) -> Result<Self::Point, String> {
        secp256k1_from_sec1_compressed(bytes)
    }

    fn random_scalar<R: RngCore + CryptoRng>(rng: &mut R) -> Self::Scalar {
        Secp256k1Fr::rand(rng)
    }

    fn limbs_16bit_to_point(limbs_z: &[[u8; 32]; 16]) -> Result<Self::Point, String> {
        let mut shift = Secp256k1Fr::ONE;
        let two16 = Secp256k1Fr::from(1u64 << 16);
        let mut acc = Secp256k1Fr::ZERO;
        for z_bytes in limbs_z {
            let zi = Self::scalar_from_le_bytes_strict(z_bytes)?;
            acc += zi * shift;
            shift *= two16;
        }
        Ok(Self::generator_mul(&acc))
    }
}

/// Pure-`ark-ff` `Ed25519` adaptor curve (RFC 8032 32-byte compressed points, Solana native).
pub struct Ed25519Curve;

impl AdaptorCurve for Ed25519Curve {
    const CURVE_ID: AdaptorCurveId = AdaptorCurveId::Ed25519;
    const CURVE_NAME: &'static str = "ed25519";

    type Scalar = Ed25519Fr;
    type Point = Ed25519Projective;

    fn generator() -> Self::Point {
        Ed25519Affine::generator().into_group()
    }

    fn is_identity(pt: &Self::Point) -> bool {
        pt.is_zero()
    }

    fn scalar_is_zero(s: &Self::Scalar) -> bool {
        s.is_zero()
    }

    fn scalar_add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a + *b
    }

    fn scalar_sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a - *b
    }

    fn generator_mul(s: &Self::Scalar) -> Self::Point {
        Ed25519Affine::generator().into_group() * *s
    }

    fn point_add(a: &Self::Point, b: &Self::Point) -> Self::Point {
        *a + *b
    }

    fn point_sub(a: &Self::Point, b: &Self::Point) -> Self::Point {
        *a - *b
    }

    fn scalar_from_u128(v: u128) -> Self::Scalar {
        Ed25519Fr::from(v)
    }

    fn scalar_from_le_bytes_254(bytes: &[u8; 32]) -> Result<Self::Scalar, String> {
        if (bytes[31] & 0xC0) != 0 {
            return Err("r_sample exceeds 2^254".into());
        }
        // Ed25519 prime subgroup order L ≈ 2^252 < 2^254; reducing the 254-bit integer mod L
        // matches `sum(s_i * 2^{16i}) * G` in the 16-limb Sigma protocol with zero wrap error.
        Ok(Ed25519Fr::from_le_bytes_mod_order(bytes))
    }

    fn scalar_from_le_bytes_strict(bytes: &[u8; 32]) -> Result<Self::Scalar, String> {
        let bigint = BigInt::<4>::deserialize_uncompressed(&bytes[..])
            .map_err(|e| format!("Ed25519 scalar bigint decode failed: {e}"))?;
        Ed25519Fr::from_bigint(bigint).ok_or_else(|| "non-canonical Ed25519 scalar >= L".into())
    }

    fn scalar_to_le_bytes(s: &Self::Scalar) -> [u8; 32] {
        let vec = s.into_bigint().to_bytes_le();
        let mut out = [0u8; 32];
        out[..vec.len().min(32)].copy_from_slice(&vec[..vec.len().min(32)]);
        out
    }

    fn serialize_point(pt: &Self::Point) -> Result<Vec<u8>, String> {
        ed25519_to_rfc8032_compressed(pt).map(|b| b.to_vec())
    }

    fn deserialize_point(bytes: &[u8]) -> Result<Self::Point, String> {
        ed25519_from_rfc8032_compressed(bytes)
    }

    fn random_scalar<R: RngCore + CryptoRng>(rng: &mut R) -> Self::Scalar {
        Ed25519Fr::rand(rng)
    }

    fn limbs_16bit_to_point(limbs_z: &[[u8; 32]; 16]) -> Result<Self::Point, String> {
        let mut shift = Ed25519Fr::ONE;
        let two16 = Ed25519Fr::from(1u64 << 16);
        let mut acc = Ed25519Fr::ZERO;
        for z_bytes in limbs_z {
            let zi = Self::scalar_from_le_bytes_strict(z_bytes)?;
            acc += zi * shift;
            shift *= two16;
        }
        Ok(Self::generator_mul(&acc))
    }
}

// ---------------------------------------------------------------------------
// Streaming BLAKE3 RLC + Deterministic Validation + Parallel Pippenger MSM
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RlcFoldResult {
    rho_1: Fr,
    rho_2: Fr,
    c_1: G1Affine,
    c_2: G2Affine,
    ct_gt: PairingOutput<Bn254>,
    seed: Seed,
    cm: Msg,
    rlc_digest: [u8; 32],
    num_g1: usize,
    num_g2: usize,
}

#[derive(Clone, Debug)]
struct RlcHeaderAndChallenges {
    rho_1: Fr,
    rho_2: Fr,
    ct_gt: PairingOutput<Bn254>,
    seed: Seed,
    cm: Msg,
    rlc_digest: [u8; 32],
    num_g1: usize,
    num_g2: usize,
    g1_start: usize,
    g2_start: usize,
    gt_start: usize,
}

/// Batched prime-order subgroup check for ciphertext `G2` points. Each chunk adds
/// `sum c_i P_i` to every trial accumulator, with `c_i = (u % 10069) - 5034` for a fresh
/// `u16` `u` from a BLAKE3 XOF keyed on the RLC digest. As `65536 = 6 * 10069 + 5122`, each
/// value of `c_i` has probability at most `7 / 65536`, so a point outside the subgroup passes
/// one trial with probability at most `2^-13.19` and all `10` with at most `2^-131.9`. The
/// modulo bias is kept so each chunk reads a fixed number of XOF bytes.
struct G2SubgroupTrials {
    accs: [G2Projective; BN254_G2_SUBGROUP_TRIALS],
    xof: blake3::OutputReader,
}

impl G2SubgroupTrials {
    fn new(rlc_digest: &[u8; 32]) -> Self {
        Self {
            accs: [G2Projective::zero(); BN254_G2_SUBGROUP_TRIALS],
            xof: blake3::Hasher::new()
                .update(b"zcash-praxis/zk-poce/g2-subgroup-rlc/v1")
                .update(rlc_digest)
                .finalize_xof(),
        }
    }

    fn add_chunk(&mut self, pts: &[G2Affine]) {
        let mut trial_bytes = vec![0u8; BN254_G2_SUBGROUP_TRIALS * pts.len() * 2];
        self.xof.fill(&mut trial_bytes);
        let sums: Vec<G2Projective> = trial_bytes
            .par_chunks_exact(pts.len() * 2)
            .map(|bytes| {
                let (pairs, _) = bytes.as_chunks();
                let coeffs: Vec<i16> = pairs.iter().map(|&b| g2_trial_coeff(b)).collect();
                msm_g2_small_bn254(pts, &coeffs)
            })
            .collect();
        for (acc, sum) in self.accs.iter_mut().zip(sums) {
            *acc += sum;
        }
    }

    fn verify(&self) -> Result<(), String> {
        if G2Projective::normalize_batch(&self.accs)
            .par_iter()
            .all(|acc| acc.is_in_correct_subgroup_assuming_on_curve())
        {
            Ok(())
        } else {
            Err("G2 ciphertext contains wrong-subgroup element".into())
        }
    }
}

/// Maps two XOF bytes to a trial coefficient in `[-5034, 5034]`.
fn g2_trial_coeff(bytes: [u8; 2]) -> i16 {
    let u = u64::from(u16::from_le_bytes(bytes));
    (u % BN254_G2_COFACTOR_MIN_PRIME) as i16 - BN254_G2_COEFF_MAX
}

fn parse_and_hash_zcpx_v1_rlc(
    params: &Params,
    manifest_bytes: &[u8],
    adaptor_curve: AdaptorCurveId,
    adaptor_pub_y_bytes: &[u8],
    d_offset_bytes: &[u8; 32],
    ct_bytes: &[u8],
) -> Result<RlcHeaderAndChallenges, String> {
    params
        .validate_bn254()
        .map_err(|e| format!("invalid BN254 params: {e}"))?;
    let expected_len = wire_byte_len(params);
    if ct_bytes.len() != expected_len {
        return Err(format!(
            "ZCPX ciphertext byte length {} != expected {expected_len}",
            ct_bytes.len()
        ));
    }

    // 1. Parse and validate 102-byte ZCPX v1 header
    let hdr = &ct_bytes[..WIRE_HEADER_BYTES];
    if hdr[0..4] != WIRE_MAGIC {
        return Err("invalid ZCPX magic in ciphertext".into());
    }
    let ver = u16::from_le_bytes([hdr[4], hdr[5]]);
    if ver != WIRE_VERSION {
        return Err(format!(
            "unsupported ZCPX version {ver}, expected {WIRE_VERSION}"
        ));
    }
    let expected_fp = params_fingerprint(params);
    if hdr[6..38] != expected_fp {
        return Err("ZCPX ciphertext Params fingerprint mismatch".into());
    }
    let mut seed = [0u8; 32];
    seed.copy_from_slice(&hdr[38..70]);
    let mut cm = [0u8; 32];
    cm.copy_from_slice(&hdr[70..102]);

    let num_g1 = count_g1(params);
    let num_g2 = count_g2(params);
    let g1_start = WIRE_HEADER_BYTES;
    let g1_bytes_len = num_g1 * BN254_G1_COMPRESSED_BYTES;
    let g2_start = g1_start + g1_bytes_len;
    let g2_bytes_len = num_g2 * BN254_G2_COMPRESSED_BYTES;
    let gt_start = g2_start + g2_bytes_len;

    // 2. Validate CT.gt: canonical Fq12, non-zero, and order-r subgroup (gt^r == 1)
    let gt_slice = &ct_bytes[gt_start..gt_start + BN254_GT_COMPRESSED_BYTES];
    let gt_fq12 = Fq12::deserialize_compressed(gt_slice)
        .map_err(|e| format!("CT.gt deserialize failed: {e}"))?;
    if gt_fq12.is_zero() {
        return Err("CT.gt cannot be zero".into());
    }
    if gt_fq12.pow(Fr::MODULUS) != Fq12::one() {
        return Err("CT.gt is not in prime-order r subgroup".into());
    }
    let ct_gt = PairingOutput::<Bn254>(gt_fq12);

    // 3. Stream statement + entire ZCPX v1 stream through BLAKE3 for (rho_1, rho_2)
    let mut hasher = blake3::Hasher::new();
    hasher.update(RLC_DOMAIN);
    hasher.update(&expected_fp);
    hasher.update(&(manifest_bytes.len() as u64).to_le_bytes());
    hasher.update(manifest_bytes);
    hasher.update(&[adaptor_curve.as_u8()]);
    hasher.update(&(adaptor_pub_y_bytes.len() as u64).to_le_bytes());
    hasher.update(adaptor_pub_y_bytes);
    hasher.update(&(d_offset_bytes.len() as u64).to_le_bytes());
    hasher.update(d_offset_bytes);
    hasher.update(ct_bytes);

    let mut xof = [0u8; 128];
    hasher.finalize_xof().fill(&mut xof);
    let rlc_digest = *hasher.finalize().as_bytes();
    let rho_1 = Fr::from_le_bytes_mod_order(&xof[0..64]);
    let rho_2 = Fr::from_le_bytes_mod_order(&xof[64..128]);
    if rho_1.is_zero() || rho_2.is_zero() {
        return Err("degenerate zero Fiat-Shamir RLC challenge".into());
    }

    Ok(RlcHeaderAndChallenges {
        rho_1,
        rho_2,
        ct_gt,
        seed,
        cm,
        rlc_digest,
        num_g1,
        num_g2,
        g1_start,
        g2_start,
        gt_start,
    })
}

fn validate_and_fold_zcpx_v1(
    params: &Params,
    manifest_bytes: &[u8],
    adaptor_curve: AdaptorCurveId,
    adaptor_pub_y_bytes: &[u8],
    d_offset_bytes: &[u8; 32],
    ct_bytes: &[u8],
) -> Result<RlcFoldResult, String> {
    let hdr = parse_and_hash_zcpx_v1_rlc(
        params,
        manifest_bytes,
        adaptor_curve,
        adaptor_pub_y_bytes,
        d_offset_bytes,
        ct_bytes,
    )?;

    // 4 & 5. Run G1 fold and G2 fold + batched G2 subgroup trials concurrently via rayon::join
    let g1_slice = &ct_bytes[hdr.g1_start..hdr.g2_start];
    let g2_slice = &ct_bytes[hdr.g2_start..hdr.gt_start];
    let (c1_res, c2_res) = rayon::join(
        || -> Result<G1Affine, String> {
            let mut c_1_proj = G1Projective::zero();
            let mut rho1_base = Fr::one();
            for chunk in g1_slice.chunks(G1_CHUNK_PTS * BN254_G1_COMPRESSED_BYTES) {
                let count = chunk.len() / BN254_G1_COMPRESSED_BYTES;
                let pts: Vec<G1Affine> = chunk
                    .par_chunks_exact(BN254_G1_COMPRESSED_BYTES)
                    .enumerate()
                    .map(|(idx, slot)| {
                        G1Affine::deserialize_compressed(slot)
                            .map_err(|e| format!("invalid G1 point at chunk offset {idx}: {e}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;

                let mut pows = Vec::with_capacity(count);
                let mut cur = rho1_base;
                for _ in 0..count {
                    pows.push(cur);
                    cur *= hdr.rho_1;
                }
                rho1_base = cur;
                c_1_proj += G1Projective::msm_unchecked(&pts, &pows);
            }
            Ok(c_1_proj.into_affine())
        },
        || -> Result<G2Affine, String> {
            let mut c_2_proj = G2Projective::zero();
            let mut g2_sg = G2SubgroupTrials::new(&hdr.rlc_digest);
            let mut rho2_base = Fr::one();
            for chunk in g2_slice.chunks(G2_CHUNK_PTS * BN254_G2_COMPRESSED_BYTES) {
                let count = chunk.len() / BN254_G2_COMPRESSED_BYTES;
                let pts: Vec<G2Affine> = chunk
                    .par_chunks_exact(BN254_G2_COMPRESSED_BYTES)
                    .enumerate()
                    .map(|(idx, slot)| {
                        let pt = G2Affine::deserialize_with_mode(slot, Compress::Yes, Validate::No)
                            .map_err(|e| format!("invalid G2 point at offset {idx}: {e}"))?;
                        if !pt.is_on_curve() {
                            return Err(format!("off-curve G2 point at offset {idx}"));
                        }
                        Ok(pt)
                    })
                    .collect::<Result<Vec<_>, String>>()?;

                let mut pows = Vec::with_capacity(count);
                let mut cur = rho2_base;
                for _ in 0..count {
                    pows.push(cur);
                    cur *= hdr.rho_2;
                }
                rho2_base = cur;

                let (c2_chunk, ()) = rayon::join(
                    || G2Projective::msm_unchecked(&pts, &pows),
                    || g2_sg.add_chunk(&pts),
                );
                c_2_proj += c2_chunk;
            }

            let c_2_aff = c_2_proj.into_affine();
            if !c_2_aff.is_in_correct_subgroup_assuming_on_curve() {
                return Err("G2 folded point C_2 failed prime-order subgroup check".into());
            }
            g2_sg.verify()?;
            Ok(c_2_aff)
        },
    );
    let c_1_aff = c1_res?;
    let c_2_aff = c2_res?;

    Ok(RlcFoldResult {
        rho_1: hdr.rho_1,
        rho_2: hdr.rho_2,
        c_1: c_1_aff,
        c_2: c_2_aff,
        ct_gt: hdr.ct_gt,
        seed: hdr.seed,
        cm: hdr.cm,
        rlc_digest: hdr.rlc_digest,
        num_g1: hdr.num_g1,
        num_g2: hdr.num_g2,
    })
}

// ---------------------------------------------------------------------------
// Factored Native-Fr Evaluation (Verified Against wire.rs in Tests)
// ---------------------------------------------------------------------------

/// Outputs of the factored native-`Fr` `e_1`, `e_2`, `kappa`, `alpha * kappa` computation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredExponents {
    pub e_1: Fr,
    pub e_2: Fr,
    pub kappa: Fr,
    pub alpha_kappa: Fr,
}

/// Evaluate factored `(e_1, e_2, kappa, alpha * kappa)` directly from `SparsePublicParams`,
/// `Coins`, `seed`, and `(rho_1, rho_2)` using `eval_z` duality and factored grid algebra.
pub fn compute_factored_exponents_native(
    pp: &SparsePublicParams,
    coins: &Coins,
    seed: &Seed,
    rho_1: Fr,
    rho_2: Fr,
) -> Result<FactoredExponents, String> {
    let p = &pp.params;
    coins
        .check_valid_sparse(pp)
        .map_err(|e| format!("invalid coins: {e}"))?;
    let qap_ev = pp
        .qap
        .eval_at_tau(p, &pp.relation, coins.s.tau)
        .map_err(|e| format!("QAP eval_at_tau failed: {e}"))?;

    let m_cols = p.n_vars + 1;
    let legs = 3 * p.k2;
    let r_field: Vec<Fr> = coins.search.r_field(p);
    let y = &coins.y[..m_cols];

    // Precompute powers of u: u^0..=u^n
    let mut u_pows = Vec::with_capacity(p.n + 1);
    u_pows.push(Fr::one());
    for i in 1..=p.n {
        u_pows.push(u_pows[i - 1] * coins.s.u);
    }

    // FormOracle eval_z duality for w = [1; M] and w = [1, rho_2, ..., rho_2^N]
    let ones_vec = vec![Fr::one(); m_cols];
    let mut rho2_vec = Vec::with_capacity(m_cols);
    let mut r2_cur = Fr::one();
    for _ in 0..m_cols {
        rho2_vec.push(r2_cur);
        r2_cur *= rho_2;
    }
    let z_1 = Blake3FormOracle.eval_z(p, seed, &ones_vec);
    let z_rho2 = Blake3FormOracle.eval_z(p, seed, &rho2_vec);

    let eval_lam_from_z = |z_poly: &[Fr], s_mult: Fr| -> Fr {
        let mut acc = Fr::one();
        let mut s_pow = s_mult.pow([p.ring_d as u64]);
        for e in p.ring_d..p.n {
            acc += z_poly[e] * u_pows[e] * s_pow;
            s_pow *= s_mult;
        }
        acc
    };

    let b_prime = -pp.beta;
    let betam1 = pp.beta.pow([(p.m - 1) as u64]);

    let lam_1_neg_u = eval_lam_from_z(&z_1, -Fr::one());
    let lam_1_bp_u = eval_lam_from_z(&z_1, b_prime);
    let lam_1_bm1_u = eval_lam_from_z(&z_1, betam1);

    let lam_r2_neg_u = eval_lam_from_z(&z_rho2, -Fr::one());
    let lam_r2_bp_u = eval_lam_from_z(&z_rho2, b_prime);
    let lam_r2_bm1_u = eval_lam_from_z(&z_rho2, betam1);

    let beta2 = pp.beta.square();
    let pi_at = |k1: usize| -> Fr {
        coins.s.pi * u_pows[2 * k1] * (Fr::one() + coins.s.eps * beta2.pow([k1 as u64]))
    };
    let big_pi = |q: Fr| -> Fr {
        let mut acc = Fr::zero();
        let mut q_pow = Fr::one();
        for k1 in 0..p.k1 {
            acc += q_pow * pi_at(k1);
            q_pow *= q;
        }
        acc
    };

    let u_e = |q: Fr| -> Fr {
        let mut acc = Fr::zero();
        let mut q_pow = Fr::one();
        for k2 in 0..p.k2 {
            acc += q_pow * u_pows[2 * p.k1 * k2];
            q_pow *= q;
        }
        acc
    };
    let s_lscale = |q: Fr| -> Fr {
        let q_k2 = q.pow([p.k2 as u64]);
        let q_2k2 = q_k2.square();
        u_e(q) * (coins.s.b_e + coins.s.b_o * q_k2 * coins.s.u + coins.s.b_v * q_2k2)
    };
    let s_m1_eo = |q: Fr| -> Fr {
        let q_k2 = q.pow([p.k2 as u64]);
        u_e(q) * (Fr::one() + q_k2 * coins.s.u)
    };
    let s_m1_v = |q: Fr| -> Fr {
        let q_2k2 = q.pow([(2 * p.k2) as u64]);
        q_2k2 * u_e(q)
    };
    let eps_inv = coins.s.eps.inverse().ok_or("eps is zero")?;
    let s_m2_eo = |q: Fr| -> Fr {
        let q_k2 = q.pow([p.k2 as u64]);
        let base = q * (pp.beta * coins.s.u).pow([(2 * p.k1) as u64]);
        let mut acc = Fr::zero();
        let mut cur = Fr::one();
        for _ in 0..p.k2 {
            acc += cur;
            cur *= base;
        }
        -eps_inv * (Fr::one() - pp.beta * q_k2 * coins.s.u) * acc
    };

    // Horner helper: sum_{i=0}^N v[i] * q^i
    let horner = |v: &[Fr], q: Fr| -> Fr {
        let mut acc = Fr::zero();
        for &vi in v.iter().rev() {
            acc = acc * q + vi;
        }
        acc
    };

    // e_1
    let y_r1 = horner(y, rho_1);
    let y_1: Fr = y.iter().copied().sum();
    let a_r1 = horner(&qap_ev.a_tau, rho_1);
    let a_1: Fr = qap_ev.a_tau.iter().copied().sum();

    let mut p_qp = Fr::zero();
    let rho1_tau = rho_1 * coins.s.tau;
    let mut rt_pow = Fr::one();
    for _ in 0..p.e1 {
        p_qp += rt_pow;
        rt_pow *= rho1_tau;
    }

    let mut p_rp = Fr::zero();
    let mut rp_rho_pow = Fr::one();
    let mut tau_pow = Fr::one();
    for s in 0..(p.u * p.e1p) {
        if s % p.u != 0 {
            p_rp += rp_rho_pow * tau_pow;
            rp_rho_pow *= rho_1;
        }
        tau_pow *= coins.s.tau;
    }

    let o_l2 = p.k1 * m_cols;
    let o_tot_l1 = 2 * o_l2;
    let o_tot_l2 = o_tot_l1 + p.k1;
    let o_qp = o_tot_l2 + p.k1;
    let o_rp = o_qp + p.e1;
    let o_gy = o_rp + (p.u - 1) * p.e1p;

    let rho1_m = rho_1.pow([m_cols as u64]);
    let e_1 = big_pi(rho1_m)
        * (y_r1 + rho_1.pow([o_l2 as u64]) * (coins.s.om12 * y_r1 + coins.s.om22 * a_r1))
        + big_pi(rho_1)
            * (rho_1.pow([o_tot_l1 as u64]) * y_1
                + rho_1.pow([o_tot_l2 as u64]) * (coins.s.om12 * y_1 + coins.s.om22 * a_1))
        + rho_1.pow([o_qp as u64]) * coins.s.zeta * p_qp
        + rho_1.pow([o_rp as u64]) * coins.s.zeta_p * p_rp
        + rho_1.pow([o_gy as u64]) * coins.s.zeta4 * y_r1;

    // e_2
    let r_plus_a: Vec<Fr> = r_field
        .iter()
        .zip(qap_ev.a_tau.iter())
        .map(|(&r, &a)| r + a)
        .collect();
    let b_minus_y: Vec<Fr> = qap_ev
        .b_tau
        .iter()
        .zip(y.iter())
        .map(|(&b, &yi)| b - yi)
        .collect();

    let rpa_r2 = horner(&r_plus_a, rho_2);
    let rpa_1: Fr = r_plus_a.iter().copied().sum();
    let bmy_r2 = horner(&b_minus_y, rho_2);
    let bmy_1: Fr = b_minus_y.iter().copied().sum();

    let mv_r2 = coins.s.c3 * lam_r2_bp_u - coins.s.c1 * lam_r2_bm1_u;
    let meo1_r2 = coins.s.c1 * lam_r2_neg_u + coins.s.c2 * lam_r2_bp_u;
    let meo2_r2 = coins.s.c2 * lam_r2_bm1_u + coins.s.c3 * lam_r2_neg_u;

    let mv_1 = coins.s.c3 * lam_1_bp_u - coins.s.c1 * lam_1_bm1_u;
    let meo1_1 = coins.s.c1 * lam_1_neg_u + coins.s.c2 * lam_1_bp_u;
    let meo2_1 = coins.s.c2 * lam_1_bm1_u + coins.s.c3 * lam_1_neg_u;

    let om22_inv = coins.s.om22.inverse().ok_or("om22 is zero")?;
    let zeta_inv = coins.s.zeta.inverse().ok_or("zeta is zero")?;
    let zeta_p_inv = coins.s.zeta_p.inverse().ok_or("zeta_p is zero")?;
    let zeta4_inv = coins.s.zeta4.inverse().ok_or("zeta4 is zero")?;

    let tau_e1 = coins.s.tau.pow([p.e1 as u64]);
    let tau_u_e1p = coins.s.tau.pow([(p.u * p.e1p) as u64]);

    let mut p_qb = Fr::zero();
    let mut qb_pow = Fr::one();
    let r2_te1 = rho_2 * tau_e1;
    for _ in 0..p.mq {
        p_qb += qb_pow;
        qb_pow *= r2_te1;
    }

    let mut p_rb = Fr::zero();
    let mut rb_pow = Fr::one();
    let r2_tue1p = rho_2 * tau_u_e1p;
    for _ in 0..p.wr {
        p_rb += rb_pow;
        rb_pow *= r2_tue1p;
    }

    let r2_u = rho_2 * coins.s.u;
    let mut p_gm = Fr::zero();
    let mut r2u_pow = Fr::one();
    for _ in 0..(p.n - 1) {
        p_gm += r2u_pow;
        r2u_pow *= r2_u;
    }
    let r2u_nm1 = r2u_pow;
    let r2u_n = r2u_nm1 * r2_u;
    let p_gb = p_gm + r2u_nm1 + r2u_n * p_gm;

    let o_r2 = legs * m_cols;
    let o_tot_r1 = 2 * o_r2;
    let o_qb = o_tot_r1 + 2 * legs;
    let c_cells = p.k1 * legs;
    let o_rb = o_qb + c_cells * p.mq;
    let o_sc = o_rb + c_cells * p.wr;
    let o_gb = o_sc + legs;
    let o_gm = o_gb + 5 * (2 * p.n - 1);
    let s2 = o_gm + 3 * (p.n - 1);

    let rho2_m = rho_2.pow([m_cols as u64]);
    let rho2_l = rho_2.pow([legs as u64]);
    let rho2_lmq = rho_2.pow([(legs * p.mq) as u64]);
    let rho2_mq = rho_2.pow([p.mq as u64]);
    let rho2_lwr = rho_2.pow([(legs * p.wr) as u64]);
    let rho2_wr = rho_2.pow([p.wr as u64]);
    let rho2_2nm1 = rho_2.pow([(2 * p.n - 1) as u64]);
    let rho2_nm1 = rho_2.pow([(p.n - 1) as u64]);

    let gamma_key = coins.s.pi * (Fr::one() + coins.s.eps) * coins.s.b_e;
    let rho = pp.qap.points.rho;

    let e2_plain = s_lscale(rho2_m)
        * (rpa_r2 + (rho_2.pow([o_r2 as u64]) - coins.s.om12) * om22_inv * bmy_r2)
        + s_m1_v(rho2_m) * mv_r2
        + s_m1_eo(rho2_m) * meo1_r2
        + s_m2_eo(rho2_m) * meo2_r2
        + rho_2.pow([o_tot_r1 as u64])
            * (s_lscale(rho_2) * (rpa_1 + (rho2_l - coins.s.om12) * om22_inv * bmy_1)
                + s_m1_v(rho_2) * mv_1
                + s_m1_eo(rho_2) * meo1_1
                + s_m2_eo(rho_2) * meo2_1)
        + rho_2.pow([o_qb as u64])
            * zeta_inv
            * p_qb
            * qap_ev.z_tau
            * (big_pi(rho2_lmq) * s_lscale(rho2_mq) + (coins.s.tau - rho - Fr::one()) * gamma_key)
        + rho_2.pow([o_rb as u64])
            * zeta_p_inv
            * p_rb
            * qap_ev.z0_tau
            * big_pi(rho2_lwr)
            * s_lscale(rho2_wr)
        + rho_2.pow([o_sc as u64]) * s_lscale(rho_2)
        + rho_2.pow([o_gb as u64])
            * coins.s.pi
            * zeta4_inv
            * p_gb
            * ((coins.s.c1 + rho2_2nm1 * coins.s.c2 + rho2_2nm1.square() * coins.s.c3)
                * coins.s.eps
                + (rho2_2nm1.pow([3u64]) * coins.s.c2 + rho2_2nm1.pow([4u64]) * coins.s.c3)
                    * eps_inv)
        + rho_2.pow([o_gm as u64])
            * coins.s.pi
            * zeta4_inv
            * (u_pows[p.n] - p.c0_fr())
            * p_gm
            * (coins.s.c1 + rho2_nm1 * coins.s.c2 + rho2_nm1.square() * coins.s.c3);

    let e_2 = (Fr::one() + coins.s.alpha * rho_2.pow([s2 as u64])) * e2_plain;
    let kappa = gamma_key * qap_ev.l_rho_tau;
    let alpha_kappa = coins.s.alpha * kappa;

    Ok(FactoredExponents {
        e_1,
        e_2,
        kappa,
        alpha_kappa,
    })
}

// ---------------------------------------------------------------------------
// 4-Limb 2^68 CRT Fq12 Arithmetic & 10-bit Fixed-Base Comb for G_T^kappa
// ---------------------------------------------------------------------------

// Base B = 2^68. BN254 Fq modulus p in base 2^68:
// p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
// Let's compute [P_0, P_1, P_2, P_3] deterministically from Fq::MODULUS in a const-free helper.
const LIMB_BITS: usize = 68;
const LIMB3_C_BITS: usize = 52; // 3 * 68 + 52 = 256 bits
const LIMB3_Q_BITS: usize = 62; // 3 * 68 + 62 = 266 bits
const CARRY_BITS: usize = 78;

fn fq_to_4limbs(x: Fq) -> [u128; 4] {
    let le = x.into_bigint().to_bytes_le();
    let mut bytes = [0u8; 32];
    bytes[..le.len().min(32)].copy_from_slice(&le[..le.len().min(32)]);
    let lo = u128::from_le_bytes(bytes[0..16].try_into().unwrap());
    let hi = u128::from_le_bytes(bytes[16..32].try_into().unwrap());
    let mask68: u128 = (1u128 << 68) - 1;
    let l0 = lo & mask68;
    let l1 = (lo >> 68) | ((hi & ((1u128 << 8) - 1)) << 60);
    let l2 = (hi >> 8) & mask68;
    let l3 = hi >> 76;
    [l0, l1, l2, l3]
}

fn fq_modulus_4limbs() -> [u128; 4] {
    let bytes = Fq::MODULUS.to_bytes_le();
    let lo = u128::from_le_bytes(bytes[0..16].try_into().unwrap());
    let hi = u128::from_le_bytes(bytes[16..32].try_into().unwrap());
    let mask68: u128 = (1u128 << 68) - 1;
    let l0 = lo & mask68;
    let l1 = (lo >> 68) | ((hi & ((1u128 << 8) - 1)) << 60);
    let l2 = (hi >> 8) & mask68;
    let l3 = hi >> 76;
    [l0, l1, l2, l3]
}

fn fq_modulus_fr() -> Fr {
    let bytes = Fq::MODULUS.to_bytes_le();
    Fr::from_le_bytes_mod_order(&bytes)
}

fn fq12_coords(x: &Fq12) -> [Fq; 12] {
    [
        x.c0.c0.c0, x.c0.c0.c1, x.c0.c1.c0, x.c0.c1.c1, x.c0.c2.c0, x.c0.c2.c1, x.c1.c0.c0,
        x.c1.c0.c1, x.c1.c1.c0, x.c1.c1.c1, x.c1.c2.c0, x.c1.c2.c1,
    ]
}

type FqLimb4 = [u128; 4];
type Fq12TableEntry = [FqLimb4; 12];

struct GtCombTables {
    /// 25 chunks of 10 bits (1024 entries each: 16 rows × 64 cols).
    chunks_10: Vec<Vec<Fq12TableEntry>>,
    /// Top chunk of 4 bits (bits 250..254, 16 entries).
    top_4: Vec<Fq12TableEntry>,
}

fn gt_comb_tables() -> &'static GtCombTables {
    static TABLES: OnceLock<GtCombTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let gt_gen = Bn254::pairing(G1Affine::generator(), G2Affine::generator()).0;
        let encode_entry = |elem: &Fq12| -> Fq12TableEntry {
            let cs = fq12_coords(elem);
            let mut out = [[0u128; 4]; 12];
            for (dst, &c) in out.iter_mut().zip(cs.iter()) {
                *dst = fq_to_4limbs(c);
            }
            out
        };

        let mut chunks_10 = Vec::with_capacity(25);
        let mut base = gt_gen;
        for _ in 0..25 {
            let mut table = Vec::with_capacity(1024);
            let mut cur = Fq12::one();
            for _ in 0..1024 {
                table.push(encode_entry(&cur));
                cur *= base;
            }
            chunks_10.push(table);
            // base = base^1024
            for _ in 0..10 {
                base.square_in_place();
            }
        }
        let mut top_4 = Vec::with_capacity(16);
        let mut cur = Fq12::one();
        for _ in 0..16 {
            top_4.push(encode_entry(&cur));
            cur *= base;
        }
        GtCombTables { chunks_10, top_4 }
    })
}

fn alloc_range_bits(
    cs: &ConstraintSystemRef<Fr>,
    val_opt: Option<u128>,
    num_bits: usize,
) -> Result<(FpVar<Fr>, Vec<Boolean<Fr>>), SynthesisError> {
    let mut bits = Vec::with_capacity(num_bits);
    let mut acc = FpVar::zero();
    let mut pow = Fr::one();
    for i in 0..num_bits {
        let b = Boolean::new_witness(cs.clone(), || {
            val_opt
                .map(|v| ((v >> i) & 1) == 1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let b_fp: FpVar<Fr> = b.clone().into();
        acc += b_fp * pow;
        pow.double_in_place();
        bits.push(b);
    }
    Ok((acc, bits))
}

fn alloc_fq4_with_ranges(
    cs: &ConstraintSystemRef<Fr>,
    limbs_opt: Option<[u128; 4]>,
    top_bits: usize,
) -> Result<[FpVar<Fr>; 4], SynthesisError> {
    let (l0, _) = alloc_range_bits(cs, limbs_opt.map(|l| l[0]), LIMB_BITS)?;
    let (l1, _) = alloc_range_bits(cs, limbs_opt.map(|l| l[1]), LIMB_BITS)?;
    let (l2, _) = alloc_range_bits(cs, limbs_opt.map(|l| l[2]), LIMB_BITS)?;
    let (l3, _) = alloc_range_bits(cs, limbs_opt.map(|l| l[3]), top_bits)?;
    Ok([l0, l1, l2, l3])
}

#[derive(Clone)]
struct FqVar4 {
    limbs: [FpVar<Fr>; 4],
    eval: FpVar<Fr>,
}

impl FqVar4 {
    fn from_limbs(limbs: [FpVar<Fr>; 4]) -> Self {
        let b1 = Fr::from(1u128 << 68);
        let b2 = b1.square();
        let b3 = b2 * b1;
        let eval = &limbs[0] + &limbs[1] * b1 + &limbs[2] * b2 + &limbs[3] * b3;
        Self { limbs, eval }
    }

    fn val_bigint(&self) -> Option<num_bigint_proxy::BigUint512> {
        let l0 = self.limbs[0].value().ok()?;
        let l1 = self.limbs[1].value().ok()?;
        let l2 = self.limbs[2].value().ok()?;
        let l3 = self.limbs[3].value().ok()?;
        let to_u128 = |f: Fr| -> u128 {
            let bytes = f.into_bigint().to_bytes_le();
            u128::from_le_bytes(bytes[0..16].try_into().unwrap())
        };
        let mut acc = num_bigint_proxy::BigUint512::from_u128(to_u128(l3));
        acc = acc.shl68().add_u128(to_u128(l2));
        acc = acc.shl68().add_u128(to_u128(l1));
        acc = acc.shl68().add_u128(to_u128(l0));
        Some(acc)
    }
}

/// Minimal exact 576-bit unsigned integer arithmetic for witness generation of `Fq12` quotients
/// and carries (`|E| < 2^{520}`), avoiding any external `num-bigint` dependency.
mod num_bigint_proxy {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BigUint512 {
        pub w: [u64; 9], // 576 bits LE
    }

    impl BigUint512 {
        pub const ZERO: Self = Self { w: [0; 9] };

        pub fn from_u128(v: u128) -> Self {
            let mut w = [0u64; 9];
            w[0] = v as u64;
            w[1] = (v >> 64) as u64;
            Self { w }
        }

        pub fn from_fq_modulus() -> Self {
            let bytes = Fq::MODULUS.to_bytes_le();
            let mut w = [0u64; 9];
            for i in 0..4 {
                w[i] = u64::from_le_bytes(bytes[8 * i..8 * (i + 1)].try_into().unwrap());
            }
            Self { w }
        }

        pub fn is_zero(&self) -> bool {
            self.w.iter().all(|&x| x == 0)
        }

        pub fn cmp_u(&self, rhs: &Self) -> std::cmp::Ordering {
            for i in (0..9).rev() {
                match self.w[i].cmp(&rhs.w[i]) {
                    std::cmp::Ordering::Equal => continue,
                    ord => return ord,
                }
            }
            std::cmp::Ordering::Equal
        }

        pub fn add(&self, rhs: &Self) -> Self {
            let mut out = [0u64; 9];
            let mut carry = 0u128;
            for (i, slot) in out.iter_mut().enumerate() {
                let s = (self.w[i] as u128) + (rhs.w[i] as u128) + carry;
                *slot = s as u64;
                carry = s >> 64;
            }
            Self { w: out }
        }

        pub fn sub(&self, rhs: &Self) -> Self {
            let mut out = [0u64; 9];
            let mut borrow = 0i128;
            for (i, slot) in out.iter_mut().enumerate() {
                let d = (self.w[i] as i128) - (rhs.w[i] as i128) - borrow;
                if d < 0 {
                    *slot = (d + (1i128 << 64)) as u64;
                    borrow = 1;
                } else {
                    *slot = d as u64;
                    borrow = 0;
                }
            }
            debug_assert_eq!(borrow, 0);
            Self { w: out }
        }

        pub fn mul(&self, rhs: &Self) -> Self {
            let mut out = [0u64; 9];
            for i in 0..9 {
                if self.w[i] == 0 {
                    continue;
                }
                let mut carry = 0u128;
                for j in 0..(9 - i) {
                    let prod =
                        (self.w[i] as u128) * (rhs.w[j] as u128) + (out[i + j] as u128) + carry;
                    out[i + j] = prod as u64;
                    carry = prod >> 64;
                }
            }
            Self { w: out }
        }

        pub fn mul_u64(&self, k: u64) -> Self {
            let mut out = [0u64; 9];
            let mut carry = 0u128;
            for (i, slot) in out.iter_mut().enumerate() {
                let prod = (self.w[i] as u128) * (k as u128) + carry;
                *slot = prod as u64;
                carry = prod >> 64;
            }
            Self { w: out }
        }

        pub fn shl1(&self) -> Self {
            let mut out = [0u64; 9];
            let mut carry = 0u64;
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = (self.w[i] << 1) | carry;
                carry = self.w[i] >> 63;
            }
            Self { w: out }
        }

        pub fn shl68(&self) -> Self {
            let mut out = [0u64; 9];
            for (i, dst) in out.iter_mut().enumerate().skip(1) {
                *dst |= self.w[i - 1] << 4;
                if i >= 2 {
                    *dst |= self.w[i - 2] >> 60;
                }
            }
            Self { w: out }
        }

        pub fn add_u128(&self, v: u128) -> Self {
            self.add(&Self::from_u128(v))
        }

        pub fn bit(&self, idx: usize) -> bool {
            ((self.w[idx / 64] >> (idx % 64)) & 1) == 1
        }

        pub fn set_bit(&mut self, idx: usize) {
            self.w[idx / 64] |= 1u64 << (idx % 64);
        }

        pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
            let mut q = Self::ZERO;
            let mut r = Self::ZERO;
            for i in (0..576).rev() {
                r = r.shl1();
                if self.bit(i) {
                    r.w[0] |= 1;
                }
                if r.cmp_u(divisor) != std::cmp::Ordering::Less {
                    r = r.sub(divisor);
                    q.set_bit(i);
                }
            }
            (q, r)
        }

        pub fn to_4limbs_68(self) -> [u128; 4] {
            let bit_slice = |start: usize, len: usize| -> u128 {
                let mut v = 0u128;
                for i in 0..len {
                    if self.bit(start + i) {
                        v |= 1u128 << i;
                    }
                }
                v
            };
            [
                bit_slice(0, 68),
                bit_slice(68, 68),
                bit_slice(136, 68),
                bit_slice(204, 68),
            ]
        }

        pub fn to_fq(self) -> Fq {
            let mut bytes = [0u8; 32];
            for i in 0..4 {
                bytes[8 * i..8 * (i + 1)].copy_from_slice(&self.w[i].to_le_bytes());
            }
            Fq::from_le_bytes_mod_order(&bytes)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Signed512 {
        pub neg: bool,
        pub mag: BigUint512,
    }

    impl Signed512 {
        pub fn from_pos(mag: BigUint512) -> Self {
            Self { neg: false, mag }
        }

        pub fn add(&self, rhs: &Self) -> Self {
            if self.neg == rhs.neg {
                Self {
                    neg: self.neg,
                    mag: self.mag.add(&rhs.mag),
                }
            } else {
                match self.mag.cmp_u(&rhs.mag) {
                    std::cmp::Ordering::Greater | std::cmp::Ordering::Equal => Self {
                        neg: self.neg && self.mag != rhs.mag,
                        mag: self.mag.sub(&rhs.mag),
                    },
                    std::cmp::Ordering::Less => Self {
                        neg: rhs.neg,
                        mag: rhs.mag.sub(&self.mag),
                    },
                }
            }
        }

        pub fn sub(&self, rhs: &Self) -> Self {
            self.add(&Self {
                neg: !rhs.neg && !rhs.mag.is_zero(),
                mag: rhs.mag,
            })
        }

        pub fn mul_u64(&self, k: u64) -> Self {
            if k == 0 || self.mag.is_zero() {
                return Self::from_pos(BigUint512::ZERO);
            }
            Self {
                neg: self.neg,
                mag: self.mag.mul_u64(k),
            }
        }
    }
}

type Poly4 = [FpVar<Fr>; 4];

fn poly4_add(a: &Poly4, b: &Poly4) -> Poly4 {
    [&a[0] + &b[0], &a[1] + &b[1], &a[2] + &b[2], &a[3] + &b[3]]
}

fn poly4_sub(a: &Poly4, b: &Poly4) -> Poly4 {
    [&a[0] - &b[0], &a[1] - &b[1], &a[2] - &b[2], &a[3] - &b[3]]
}

fn poly4_scale_9(a: &Poly4) -> Poly4 {
    let nine = Fr::from(9u64);
    [&a[0] * nine, &a[1] * nine, &a[2] * nine, &a[3] * nine]
}

fn poly4_mul_trunc4(a: &Poly4, b: &Poly4) -> Result<Poly4, SynthesisError> {
    let t00 = &a[0] * &b[0];
    let t11 = &a[1] * &b[1];
    let a01 = &a[0] + &a[1];
    let b01 = &b[0] + &b[1];
    let t01 = a01 * b01;
    let c0 = t00.clone();
    let c1 = t01 - &t00 - &t11;
    let c2 = &a[0] * &b[2] + t11 + &a[2] * &b[0];
    let c3 = &a[0] * &b[3] + &a[1] * &b[2] + &a[2] * &b[1] + &a[3] * &b[0];
    Ok([c0, c1, c2, c3])
}

type Fq2Poly4 = [Poly4; 2];
type Fq6Poly4 = [Fq2Poly4; 3];
type Fq12Poly4 = [Fq6Poly4; 2];

fn fq2_p4_add(a: &Fq2Poly4, b: &Fq2Poly4) -> Fq2Poly4 {
    [poly4_add(&a[0], &b[0]), poly4_add(&a[1], &b[1])]
}

fn fq2_p4_sub(a: &Fq2Poly4, b: &Fq2Poly4) -> Fq2Poly4 {
    [poly4_sub(&a[0], &b[0]), poly4_sub(&a[1], &b[1])]
}

fn fq2_p4_mul_xi(a: &Fq2Poly4) -> Fq2Poly4 {
    // xi = 9 + u -> (9*a0 - a1, a0 + 9*a1)
    [
        poly4_sub(&poly4_scale_9(&a[0]), &a[1]),
        poly4_add(&a[0], &poly4_scale_9(&a[1])),
    ]
}

fn fq2_p4_mul(a: &Fq2Poly4, b: &Fq2Poly4) -> Result<Fq2Poly4, SynthesisError> {
    let v0 = poly4_mul_trunc4(&a[0], &b[0])?;
    let v1 = poly4_mul_trunc4(&a[1], &b[1])?;
    let a01 = poly4_add(&a[0], &a[1]);
    let b01 = poly4_add(&b[0], &b[1]);
    let v01 = poly4_mul_trunc4(&a01, &b01)?;
    Ok([poly4_sub(&v0, &v1), poly4_sub(&poly4_sub(&v01, &v0), &v1)])
}

fn fq6_p4_add(a: &Fq6Poly4, b: &Fq6Poly4) -> Fq6Poly4 {
    [
        fq2_p4_add(&a[0], &b[0]),
        fq2_p4_add(&a[1], &b[1]),
        fq2_p4_add(&a[2], &b[2]),
    ]
}

fn fq6_p4_sub(a: &Fq6Poly4, b: &Fq6Poly4) -> Fq6Poly4 {
    [
        fq2_p4_sub(&a[0], &b[0]),
        fq2_p4_sub(&a[1], &b[1]),
        fq2_p4_sub(&a[2], &b[2]),
    ]
}

fn fq6_p4_mul_v(a: &Fq6Poly4) -> Fq6Poly4 {
    [fq2_p4_mul_xi(&a[2]), a[0].clone(), a[1].clone()]
}

fn fq6_p4_mul(a: &Fq6Poly4, b: &Fq6Poly4) -> Result<Fq6Poly4, SynthesisError> {
    let v0 = fq2_p4_mul(&a[0], &b[0])?;
    let v1 = fq2_p4_mul(&a[1], &b[1])?;
    let v2 = fq2_p4_mul(&a[2], &b[2])?;
    let t12 = fq2_p4_mul(&fq2_p4_add(&a[1], &a[2]), &fq2_p4_add(&b[1], &b[2]))?;
    let t01 = fq2_p4_mul(&fq2_p4_add(&a[0], &a[1]), &fq2_p4_add(&b[0], &b[1]))?;
    let t02 = fq2_p4_mul(&fq2_p4_add(&a[0], &a[2]), &fq2_p4_add(&b[0], &b[2]))?;

    let c0 = fq2_p4_add(
        &v0,
        &fq2_p4_mul_xi(&fq2_p4_sub(&fq2_p4_sub(&t12, &v1), &v2)),
    );
    let c1 = fq2_p4_add(
        &fq2_p4_sub(&fq2_p4_sub(&t01, &v0), &v1),
        &fq2_p4_mul_xi(&v2),
    );
    let c2 = fq2_p4_sub(&fq2_p4_add(&fq2_p4_sub(&t02, &v0), &v1), &v2);
    Ok([c0, c1, c2])
}

fn fq12_p4_mul(a: &Fq12Poly4, b: &Fq12Poly4) -> Result<Fq12Poly4, SynthesisError> {
    let v0 = fq6_p4_mul(&a[0], &b[0])?;
    let v1 = fq6_p4_mul(&a[1], &b[1])?;
    let t01 = fq6_p4_mul(&fq6_p4_add(&a[0], &a[1]), &fq6_p4_add(&b[0], &b[1]))?;
    let c0 = fq6_p4_add(&v0, &fq6_p4_mul_v(&v1));
    let c1 = fq6_p4_sub(&fq6_p4_sub(&t01, &v0), &v1);
    Ok([c0, c1])
}

fn mul_fq12_fr(
    a: &[FpVar<Fr>; 12],
    b: &[FpVar<Fr>; 12],
) -> Result<[FpVar<Fr>; 12], SynthesisError> {
    let fq2_mul = |x0: &FpVar<Fr>,
                   x1: &FpVar<Fr>,
                   y0: &FpVar<Fr>,
                   y1: &FpVar<Fr>|
     -> Result<[FpVar<Fr>; 2], SynthesisError> {
        let v0 = x0 * y0;
        let v1 = x1 * y1;
        let v01 = (x0 + x1) * (y0 + y1);
        Ok([&v0 - &v1, v01 - v0 - v1])
    };
    let fq2_xi = |x: &[FpVar<Fr>; 2]| -> [FpVar<Fr>; 2] {
        let nine = Fr::from(9u64);
        [&x[0] * nine - &x[1], &x[0] + &x[1] * nine]
    };
    let fq6_mul = |x: &[[FpVar<Fr>; 2]; 3],
                   y: &[[FpVar<Fr>; 2]; 3]|
     -> Result<[[FpVar<Fr>; 2]; 3], SynthesisError> {
        let v0 = fq2_mul(&x[0][0], &x[0][1], &y[0][0], &y[0][1])?;
        let v1 = fq2_mul(&x[1][0], &x[1][1], &y[1][0], &y[1][1])?;
        let v2 = fq2_mul(&x[2][0], &x[2][1], &y[2][0], &y[2][1])?;
        let t12 = fq2_mul(
            &(&x[1][0] + &x[2][0]),
            &(&x[1][1] + &x[2][1]),
            &(&y[1][0] + &y[2][0]),
            &(&y[1][1] + &y[2][1]),
        )?;
        let t01 = fq2_mul(
            &(&x[0][0] + &x[1][0]),
            &(&x[0][1] + &x[1][1]),
            &(&y[0][0] + &y[1][0]),
            &(&y[0][1] + &y[1][1]),
        )?;
        let t02 = fq2_mul(
            &(&x[0][0] + &x[2][0]),
            &(&x[0][1] + &x[2][1]),
            &(&y[0][0] + &y[2][0]),
            &(&y[0][1] + &y[2][1]),
        )?;
        let xi_12 = fq2_xi(&[&t12[0] - &v1[0] - &v2[0], &t12[1] - &v1[1] - &v2[1]]);
        let xi_v2 = fq2_xi(&v2);
        let c0 = [&v0[0] + &xi_12[0], &v0[1] + &xi_12[1]];
        let c1 = [
            &t01[0] - &v0[0] - &v1[0] + &xi_v2[0],
            &t01[1] - &v0[1] - &v1[1] + &xi_v2[1],
        ];
        let c2 = [
            &t02[0] - &v0[0] + &v1[0] - &v2[0],
            &t02[1] - &v0[1] + &v1[1] - &v2[1],
        ];
        Ok([c0, c1, c2])
    };
    let a0 = [
        [a[0].clone(), a[1].clone()],
        [a[2].clone(), a[3].clone()],
        [a[4].clone(), a[5].clone()],
    ];
    let a1 = [
        [a[6].clone(), a[7].clone()],
        [a[8].clone(), a[9].clone()],
        [a[10].clone(), a[11].clone()],
    ];
    let b0 = [
        [b[0].clone(), b[1].clone()],
        [b[2].clone(), b[3].clone()],
        [b[4].clone(), b[5].clone()],
    ];
    let b1 = [
        [b[6].clone(), b[7].clone()],
        [b[8].clone(), b[9].clone()],
        [b[10].clone(), b[11].clone()],
    ];

    let v0 = fq6_mul(&a0, &b0)?;
    let v1 = fq6_mul(&a1, &b1)?;
    let sum_a: [[FpVar<Fr>; 2]; 3] =
        std::array::from_fn(|i| [&a0[i][0] + &a1[i][0], &a0[i][1] + &a1[i][1]]);
    let sum_b: [[FpVar<Fr>; 2]; 3] =
        std::array::from_fn(|i| [&b0[i][0] + &b1[i][0], &b0[i][1] + &b1[i][1]]);
    let t01 = fq6_mul(&sum_a, &sum_b)?;

    let v1_xi = fq2_xi(&v1[2]);
    let c0 = [
        [&v0[0][0] + &v1_xi[0], &v0[0][1] + &v1_xi[1]],
        [&v0[1][0] + &v1[0][0], &v0[1][1] + &v1[0][1]],
        [&v0[2][0] + &v1[1][0], &v0[2][1] + &v1[1][1]],
    ];
    let c1: [[FpVar<Fr>; 2]; 3] = std::array::from_fn(|i| {
        [
            &t01[i][0] - &v0[i][0] - &v1[i][0],
            &t01[i][1] - &v0[i][1] - &v1[i][1],
        ]
    });
    Ok([
        c0[0][0].clone(),
        c0[0][1].clone(),
        c0[1][0].clone(),
        c0[1][1].clone(),
        c0[2][0].clone(),
        c0[2][1].clone(),
        c1[0][0].clone(),
        c1[0][1].clone(),
        c1[1][0].clone(),
        c1[1][1].clone(),
        c1[2][0].clone(),
        c1[2][1].clone(),
    ])
}

fn exact_fq12_mul_bigint(
    a_vals: &[num_bigint_proxy::BigUint512; 12],
    b_vals: &[num_bigint_proxy::BigUint512; 12],
) -> [num_bigint_proxy::Signed512; 12] {
    use num_bigint_proxy::{BigUint512, Signed512};
    let s_mul = |x: &Signed512, y: &Signed512| -> Signed512 {
        if x.mag.is_zero() || y.mag.is_zero() {
            return Signed512::from_pos(BigUint512::ZERO);
        }
        Signed512 {
            neg: x.neg ^ y.neg,
            mag: x.mag.mul(&y.mag),
        }
    };
    let fq2_mul = |x: &[Signed512; 2], y: &[Signed512; 2]| -> [Signed512; 2] {
        [
            s_mul(&x[0], &y[0]).sub(&s_mul(&x[1], &y[1])),
            s_mul(&x[0], &y[1]).add(&s_mul(&x[1], &y[0])),
        ]
    };
    let fq2_xi = |x: &[Signed512; 2]| -> [Signed512; 2] {
        [x[0].mul_u64(9).sub(&x[1]), x[0].add(&x[1].mul_u64(9))]
    };
    let fq6_mul = |x: &[[Signed512; 2]; 3], y: &[[Signed512; 2]; 3]| -> [[Signed512; 2]; 3] {
        let mut out = [[Signed512::from_pos(BigUint512::ZERO); 2]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let p = fq2_mul(&x[i], &y[j]);
                if i + j < 3 {
                    out[i + j][0] = out[i + j][0].add(&p[0]);
                    out[i + j][1] = out[i + j][1].add(&p[1]);
                } else {
                    let px = fq2_xi(&p);
                    out[i + j - 3][0] = out[i + j - 3][0].add(&px[0]);
                    out[i + j - 3][1] = out[i + j - 3][1].add(&px[1]);
                }
            }
        }
        out
    };
    let a0 = [
        [
            Signed512::from_pos(a_vals[0]),
            Signed512::from_pos(a_vals[1]),
        ],
        [
            Signed512::from_pos(a_vals[2]),
            Signed512::from_pos(a_vals[3]),
        ],
        [
            Signed512::from_pos(a_vals[4]),
            Signed512::from_pos(a_vals[5]),
        ],
    ];
    let a1 = [
        [
            Signed512::from_pos(a_vals[6]),
            Signed512::from_pos(a_vals[7]),
        ],
        [
            Signed512::from_pos(a_vals[8]),
            Signed512::from_pos(a_vals[9]),
        ],
        [
            Signed512::from_pos(a_vals[10]),
            Signed512::from_pos(a_vals[11]),
        ],
    ];
    let b0 = [
        [
            Signed512::from_pos(b_vals[0]),
            Signed512::from_pos(b_vals[1]),
        ],
        [
            Signed512::from_pos(b_vals[2]),
            Signed512::from_pos(b_vals[3]),
        ],
        [
            Signed512::from_pos(b_vals[4]),
            Signed512::from_pos(b_vals[5]),
        ],
    ];
    let b1 = [
        [
            Signed512::from_pos(b_vals[6]),
            Signed512::from_pos(b_vals[7]),
        ],
        [
            Signed512::from_pos(b_vals[8]),
            Signed512::from_pos(b_vals[9]),
        ],
        [
            Signed512::from_pos(b_vals[10]),
            Signed512::from_pos(b_vals[11]),
        ],
    ];
    let a0b0 = fq6_mul(&a0, &b0);
    let a1b1 = fq6_mul(&a1, &b1);
    let a0b1 = fq6_mul(&a0, &b1);
    let a1b0 = fq6_mul(&a1, &b0);
    let a1b1_xi = fq2_xi(&a1b1[2]);
    let c0 = [
        [a0b0[0][0].add(&a1b1_xi[0]), a0b0[0][1].add(&a1b1_xi[1])],
        [a0b0[1][0].add(&a1b1[0][0]), a0b0[1][1].add(&a1b1[0][1])],
        [a0b0[2][0].add(&a1b1[1][0]), a0b0[2][1].add(&a1b1[1][1])],
    ];
    let c1: [[Signed512; 2]; 3] =
        std::array::from_fn(|i| [a0b1[i][0].add(&a1b0[i][0]), a0b1[i][1].add(&a1b0[i][1])]);
    [
        c0[0][0], c0[0][1], c0[1][0], c0[1][1], c0[2][0], c0[2][1], c1[0][0], c1[0][1], c1[1][0],
        c1[1][1], c1[2][0], c1[2][1],
    ]
}

fn mul_fq12_var4(
    cs: &ConstraintSystemRef<Fr>,
    a: &[FqVar4; 12],
    b: &[FqVar4; 12],
) -> Result<[FqVar4; 12], SynthesisError> {
    let to_fq12_p4 = |arr: &[FqVar4; 12]| -> Fq12Poly4 {
        [
            [
                [arr[0].limbs.clone(), arr[1].limbs.clone()],
                [arr[2].limbs.clone(), arr[3].limbs.clone()],
                [arr[4].limbs.clone(), arr[5].limbs.clone()],
            ],
            [
                [arr[6].limbs.clone(), arr[7].limbs.clone()],
                [arr[8].limbs.clone(), arr[9].limbs.clone()],
                [arr[10].limbs.clone(), arr[11].limbs.clone()],
            ],
        ]
    };
    let a_p4 = to_fq12_p4(a);
    let b_p4 = to_fq12_p4(b);
    let prod_p4 = fq12_p4_mul(&a_p4, &b_p4)?;

    let a_eval: [FpVar<Fr>; 12] = std::array::from_fn(|i| a[i].eval.clone());
    let b_eval: [FpVar<Fr>; 12] = std::array::from_fn(|i| b[i].eval.clone());
    let prod_eval = mul_fq12_fr(&a_eval, &b_eval)?;

    let prod_polys: [Poly4; 12] = [
        prod_p4[0][0][0].clone(),
        prod_p4[0][0][1].clone(),
        prod_p4[0][1][0].clone(),
        prod_p4[0][1][1].clone(),
        prod_p4[0][2][0].clone(),
        prod_p4[0][2][1].clone(),
        prod_p4[1][0][0].clone(),
        prod_p4[1][0][1].clone(),
        prod_p4[1][1][0].clone(),
        prod_p4[1][1][1].clone(),
        prod_p4[1][2][0].clone(),
        prod_p4[1][2][1].clone(),
    ];

    // Witness computation if assignment is present
    let witness_opt: Option<[num_bigint_proxy::Signed512; 12]> = (|| {
        let mut av = [num_bigint_proxy::BigUint512::ZERO; 12];
        let mut bv = [num_bigint_proxy::BigUint512::ZERO; 12];
        for i in 0..12 {
            av[i] = a[i].val_bigint()?;
            bv[i] = b[i].val_bigint()?;
        }
        Some(exact_fq12_mul_bigint(&av, &bv))
    })();

    let p_limbs = fq_modulus_4limbs();
    let p_mod_r = fq_modulus_fr();
    let p_big = num_bigint_proxy::BigUint512::from_fq_modulus();
    // K = 2^265 -> K_limbs = [0, 0, 0, 2^61]
    let k_limb3: u128 = 1u128 << 61;
    let mut k_big = num_bigint_proxy::BigUint512::ZERO;
    k_big.set_bit(265);
    let k_p_big = k_big.mul(&p_big);
    let k_mod_r = Fr::from(k_limb3) * Fr::from(1u128 << 68).pow([3u64]);

    let p_fr: [Fr; 4] = p_limbs.map(Fr::from);
    let two68_fr = Fr::from(1u128 << 68);
    let shift145 = Fr::from(2u64).pow([145u64]);
    let shift77 = Fr::from(2u64).pow([77u64]);

    let mut out_coords = Vec::with_capacity(12);
    for m in 0..12 {
        let (c_limbs_opt, q_limbs_opt) = match witness_opt {
            Some(ref ex) => {
                let num = num_bigint_proxy::Signed512::from_pos(k_p_big).add(&ex[m]);
                debug_assert!(!num.neg);
                let (q_big, c_big) = num.mag.div_rem(&p_big);
                (Some(c_big.to_4limbs_68()), Some(q_big.to_4limbs_68()))
            }
            None => (None, None),
        };

        let c_limbs = alloc_fq4_with_ranges(cs, c_limbs_opt, LIMB3_C_BITS)?;
        let q_limbs = alloc_fq4_with_ranges(cs, q_limbs_opt, LIMB3_Q_BITS)?;

        let c_var = FqVar4::from_limbs(c_limbs);
        let q_var = FqVar4::from_limbs(q_limbs);

        // Enforce mod r: prod_eval[m] - c_var.eval + (K - q_var.eval) * p_mod_r == 0
        let k_minus_q_eval = FpVar::constant(k_mod_r) - &q_var.eval;
        (&prod_eval[m] - &c_var.eval + k_minus_q_eval * p_mod_r).enforce_equal(&FpVar::zero())?;

        // Enforce mod 2^272 using 4 carries of 78 bits:
        // E_poly = prod_polys[m] - c_var.limbs + (K_poly - q_var.limbs) * P_poly
        let d_q = [
            FpVar::zero() - &q_var.limbs[0],
            FpVar::zero() - &q_var.limbs[1],
            FpVar::zero() - &q_var.limbs[2],
            FpVar::constant(Fr::from(k_limb3)) - &q_var.limbs[3],
        ];
        let mut e_poly = [FpVar::zero(), FpVar::zero(), FpVar::zero(), FpVar::zero()];
        for i in 0..4 {
            let mut kp_i = FpVar::zero();
            for j in 0..=i {
                kp_i += &d_q[j] * p_fr[i - j];
            }
            e_poly[i] = &prod_polys[m][i] - &c_var.limbs[i] + kp_i;
        }

        let mut prev_t: Option<FpVar<Fr>> = None;
        for e_i in &e_poly {
            let lhs = if let Some(ref pt) = prev_t {
                e_i - FpVar::constant(shift77) + pt + FpVar::constant(shift145)
            } else {
                e_i + FpVar::constant(shift145)
            };
            let t_opt = lhs.value().ok().map(|f| {
                let bytes = f.into_bigint().to_bytes_le();
                let lo = u128::from_le_bytes(bytes[0..16].try_into().unwrap());
                let hi = u128::from_le_bytes(bytes[16..32].try_into().unwrap());
                (lo >> 68) | ((hi & ((1u128 << 18) - 1)) << 60)
            });
            let (t_var, _) = alloc_range_bits(cs, t_opt, CARRY_BITS)?;
            lhs.enforce_equal(&(&t_var * two68_fr))?;
            prev_t = Some(t_var);
        }

        out_coords.push(c_var);
    }

    Ok(out_coords.try_into().ok().unwrap())
}

fn fq12_lookup_chunk_10(
    table: &[Fq12TableEntry],
    bits_10: &[Boolean<Fr>],
) -> Result<[FqVar4; 12], SynthesisError> {
    let col_oh = one_hot_bits_var(&bits_10[0..6])?; // 64
    let row_oh = one_hot_bits_var(&bits_10[6..10])?; // 16

    let mut out_limbs: [[FpVar<Fr>; 4]; 12] =
        std::array::from_fn(|_| [FpVar::zero(), FpVar::zero(), FpVar::zero(), FpVar::zero()]);
    for (coord, limbs) in out_limbs.iter_mut().enumerate() {
        for (limb_idx, dst) in limbs.iter_mut().enumerate() {
            let mut acc = FpVar::zero();
            for (r, row_bit) in row_oh.iter().enumerate() {
                let mut row_lc = FpVar::zero();
                let row_base = r * 64;
                for (c, col_bit) in col_oh.iter().enumerate() {
                    let val = Fr::from(table[row_base + c][coord][limb_idx]);
                    if !val.is_zero() {
                        row_lc += col_bit * val;
                    }
                }
                acc += row_bit * row_lc;
            }
            *dst = acc;
        }
    }
    Ok(out_limbs.map(FqVar4::from_limbs))
}

fn fq12_lookup_top_4(
    table: &[Fq12TableEntry],
    bits_4: &[Boolean<Fr>],
) -> Result<[FqVar4; 12], SynthesisError> {
    let oh = one_hot_bits_var(bits_4)?;
    let mut out_limbs: [[FpVar<Fr>; 4]; 12] =
        std::array::from_fn(|_| [FpVar::zero(), FpVar::zero(), FpVar::zero(), FpVar::zero()]);
    for (coord, limbs) in out_limbs.iter_mut().enumerate() {
        for (limb_idx, dst) in limbs.iter_mut().enumerate() {
            let mut acc = FpVar::zero();
            for (i, oh_bit) in oh.iter().enumerate() {
                let val = Fr::from(table[i][coord][limb_idx]);
                if !val.is_zero() {
                    acc += oh_bit * val;
                }
            }
            *dst = acc;
        }
    }
    Ok(out_limbs.map(FqVar4::from_limbs))
}

/// Canonicalize a single 4-limb `FqVar4` coordinate `coord < 2^256` into 256 little-endian bits
/// (254 canonical `< p` bits + 2 zero padding bits), enforcing BOTH `mod r_BN254` AND `mod 2^272`
/// (`out + m * p == coord` over `Z`) so that `p - r` mod-`r` aliasing is impossible.
fn canonicalize_fqvar4_coord(
    cs: &ConstraintSystemRef<Fr>,
    coord: &FqVar4,
    m_opt: Option<u128>,
    out_opt: Option<Fq>,
) -> Result<Vec<Boolean<Fr>>, SynthesisError> {
    let p_limbs = fq_modulus_4limbs();
    let p_limb_fr: [Fr; 4] = p_limbs.map(Fr::from);
    let p_fr = fq_modulus_fr();
    let two68_fr = Fr::from(1u128 << 68);
    let mut pm1 = Fq::MODULUS;
    pm1.0[0] -= 1;

    // 4-bit quotient m in [0, 15] covers any coord < 2^256 (and up to 15*p + rem < 2^258).
    let (m_var, _) = alloc_range_bits(cs, m_opt, 4)?;
    let out_bits_opt: Option<[bool; 254]> = out_opt.map(|fq| {
        let bytes = fq.into_bigint().to_bytes_le();
        std::array::from_fn(|i| ((bytes[i / 8] >> (i % 8)) & 1) == 1)
    });
    let mut out_bits = Vec::with_capacity(256);
    let mut out_fp = FpVar::zero();
    let mut pow = Fr::one();
    let mut out_limbs = [FpVar::zero(), FpVar::zero(), FpVar::zero(), FpVar::zero()];
    let mut limb_pows = [Fr::one(), Fr::one(), Fr::one(), Fr::one()];
    for i in 0..254 {
        let b = Boolean::new_witness(cs.clone(), || {
            out_bits_opt
                .map(|arr| arr[i])
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let b_fp: FpVar<Fr> = b.clone().into();
        out_fp += &b_fp * pow;
        pow.double_in_place();

        let limb_idx = i / LIMB_BITS;
        out_limbs[limb_idx] += &b_fp * limb_pows[limb_idx];
        limb_pows[limb_idx].double_in_place();

        out_bits.push(b);
    }

    // 1. Enforce out < p (i.e. out <= p - 1)
    Boolean::enforce_smaller_or_equal_than_le(&out_bits, pm1.0)?;

    // 2. Enforce coord.eval == out_fp + m_var * p_fr (mod r_BN254)
    coord.eval.enforce_equal(&(&out_fp + &m_var * p_fr))?;

    // 3. Enforce out + m * p == coord (mod 2^272) via 4-bit carries in [0, 15] over Z.
    //    For each limb i in 0..3:
    //      out_limbs[i] + m_var * p_limbs[i] - coord.limbs[i] + k_{i-1} == k_i * 2^68
    //    Since out_limbs[i] < 2^68, m_var <= 15, p_limbs[i] < 2^68, coord.limbs[i] < 2^68,
    //    and k_i in [0, 15], every difference has magnitude < 2^72 << r_BN254 / 2, so equality
    //    mod r_BN254 is exact over Z, and the final carry k_3 must be 0.
    let mut prev_k = FpVar::zero();
    for i in 0..3 {
        let lhs = &out_limbs[i] + &m_var * p_limb_fr[i] - &coord.limbs[i] + &prev_k;
        let k_opt = lhs.value().ok().map(|f| {
            let bytes = f.into_bigint().to_bytes_le();
            let lo = u128::from_le_bytes(bytes[0..16].try_into().unwrap());
            (lo >> 68) & 0xF
        });
        let (k_var, _) = alloc_range_bits(cs, k_opt, 4)?;
        lhs.enforce_equal(&(&k_var * two68_fr))?;
        prev_k = k_var;
    }
    let lhs_top = &out_limbs[3] + &m_var * p_limb_fr[3] - &coord.limbs[3] + &prev_k;
    lhs_top.enforce_equal(&FpVar::zero())?;

    // Pad to 256 bits (32 bytes LE) with 2 constant false bits
    out_bits.push(Boolean::FALSE);
    out_bits.push(Boolean::FALSE);
    Ok(out_bits)
}

/// Compute `GT_GEN^kappa` in-circuit as 12 canonical `< p` `Fq` bit-vectors (`254` bits each -> `384` bytes LE).
fn gt_pow_kappa_to_bytes_var(
    cs: &ConstraintSystemRef<Fr>,
    kappa_bits_le: &[Boolean<Fr>],
) -> Result<Vec<Vec<Boolean<Fr>>>, SynthesisError> {
    assert_eq!(kappa_bits_le.len(), 254);
    let tables = gt_comb_tables();

    let mut acc = fq12_lookup_chunk_10(&tables.chunks_10[0], &kappa_bits_le[0..10])?;
    for (idx, tbl) in tables.chunks_10.iter().enumerate().skip(1) {
        let start = idx * 10;
        let term = fq12_lookup_chunk_10(tbl, &kappa_bits_le[start..start + 10])?;
        acc = mul_fq12_var4(cs, &acc, &term)?;
    }
    let top_term = fq12_lookup_top_4(&tables.top_4, &kappa_bits_le[250..254])?;
    acc = mul_fq12_var4(cs, &acc, &top_term)?;

    // Canonicalize each of the 12 coordinates from [0, 2^256) to [0, p) and serialize to 32 bytes LE.
    let p_big = num_bigint_proxy::BigUint512::from_fq_modulus();

    let mut byte_bits: Vec<Vec<Boolean<Fr>>> = Vec::with_capacity(384);
    for coord in &acc {
        let (m_opt, out_opt) = match coord.val_bigint() {
            Some(v) => {
                let (m_b, r_b) = v.div_rem(&p_big);
                (Some(m_b.w[0] as u128), Some(r_b.to_fq()))
            }
            None => (None, None),
        };
        let out_bits = canonicalize_fqvar4_coord(cs, coord, m_opt, out_opt)?;
        for chunk in out_bits.chunks_exact(8) {
            byte_bits.push(chunk.to_vec());
        }
    }
    Ok(byte_bits)
}

// ---------------------------------------------------------------------------
// In-Circuit BLAKE3 (Single-Chunk 405-byte KDF: 7 Compression Blocks)
// ---------------------------------------------------------------------------

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];
const BLAKE3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const BLAKE3_CHUNK_START: u32 = 1 << 0;
const BLAKE3_CHUNK_END: u32 = 1 << 1;
const BLAKE3_ROOT: u32 = 1 << 3;

#[derive(Clone)]
struct U32Bits {
    bits: [Boolean<Fr>; 32], // LSB first
}

impl U32Bits {
    fn constant(val: u32) -> Self {
        Self {
            bits: std::array::from_fn(|i| Boolean::constant(((val >> i) & 1) == 1)),
        }
    }

    fn from_bytes_le(
        b0: &[Boolean<Fr>],
        b1: &[Boolean<Fr>],
        b2: &[Boolean<Fr>],
        b3: &[Boolean<Fr>],
    ) -> Self {
        let mut all = Vec::with_capacity(32);
        all.extend_from_slice(b0);
        all.extend_from_slice(b1);
        all.extend_from_slice(b2);
        all.extend_from_slice(b3);
        Self {
            bits: all.try_into().ok().unwrap(),
        }
    }

    fn to_fp(&self) -> FpVar<Fr> {
        let mut acc = FpVar::zero();
        let mut pow = Fr::one();
        for b in &self.bits {
            let b_fp: FpVar<Fr> = b.clone().into();
            acc += b_fp * pow;
            pow.double_in_place();
        }
        acc
    }

    fn val_u32(&self) -> Option<u32> {
        let mut v = 0u32;
        for (i, b) in self.bits.iter().enumerate() {
            if b.value().ok()? {
                v |= 1u32 << i;
            }
        }
        Some(v)
    }

    fn xor(&self, rhs: &Self) -> Result<Self, SynthesisError> {
        let mut out = Vec::with_capacity(32);
        for i in 0..32 {
            out.push(&self.bits[i] ^ &rhs.bits[i]);
        }
        Ok(Self {
            bits: out.try_into().ok().unwrap(),
        })
    }

    fn rotate_right(&self, r: usize) -> Self {
        Self {
            bits: std::array::from_fn(|i| self.bits[(i + r) % 32].clone()),
        }
    }

    fn add2(cs: &ConstraintSystemRef<Fr>, a: &Self, b: &Self) -> Result<Self, SynthesisError> {
        if let (Some(av), Some(bv)) = (a.val_u32(), b.val_u32())
            && a.bits.iter().all(|x| matches!(x, Boolean::Constant(_)))
            && b.bits.iter().all(|x| matches!(x, Boolean::Constant(_)))
        {
            return Ok(Self::constant(av.wrapping_add(bv)));
        }
        let sum_opt = match (a.val_u32(), b.val_u32()) {
            (Some(av), Some(bv)) => Some(av as u64 + bv as u64),
            _ => None,
        };
        let mut out_bits = Vec::with_capacity(32);
        let mut sum_fp = FpVar::zero();
        let mut pow = Fr::one();
        for i in 0..32 {
            let bit = Boolean::new_witness(cs.clone(), || {
                sum_opt
                    .map(|s| ((s >> i) & 1) == 1)
                    .ok_or(SynthesisError::AssignmentMissing)
            })?;
            let bit_fp: FpVar<Fr> = bit.clone().into();
            sum_fp += bit_fp * pow;
            pow.double_in_place();
            out_bits.push(bit);
        }
        let carry = Boolean::new_witness(cs.clone(), || {
            sum_opt
                .map(|s| ((s >> 32) & 1) == 1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let carry_fp: FpVar<Fr> = carry.into();
        let rhs = sum_fp + carry_fp * Fr::from(1u64 << 32);
        (a.to_fp() + b.to_fp()).enforce_equal(&rhs)?;
        Ok(Self {
            bits: out_bits.try_into().ok().unwrap(),
        })
    }

    fn add3(
        cs: &ConstraintSystemRef<Fr>,
        a: &Self,
        b: &Self,
        c: &Self,
    ) -> Result<Self, SynthesisError> {
        let sum_opt = match (a.val_u32(), b.val_u32(), c.val_u32()) {
            (Some(av), Some(bv), Some(cv)) => Some(av as u64 + bv as u64 + cv as u64),
            _ => None,
        };
        let mut out_bits = Vec::with_capacity(32);
        let mut sum_fp = FpVar::zero();
        let mut pow = Fr::one();
        for i in 0..32 {
            let bit = Boolean::new_witness(cs.clone(), || {
                sum_opt
                    .map(|s| ((s >> i) & 1) == 1)
                    .ok_or(SynthesisError::AssignmentMissing)
            })?;
            let bit_fp: FpVar<Fr> = bit.clone().into();
            sum_fp += bit_fp * pow;
            pow.double_in_place();
            out_bits.push(bit);
        }
        let c0 = Boolean::new_witness(cs.clone(), || {
            sum_opt
                .map(|s| ((s >> 32) & 1) == 1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let c1 = Boolean::new_witness(cs.clone(), || {
            sum_opt
                .map(|s| ((s >> 33) & 1) == 1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let c0_fp: FpVar<Fr> = c0.into();
        let c1_fp: FpVar<Fr> = c1.into();
        let rhs = sum_fp + c0_fp * Fr::from(1u64 << 32) + c1_fp * Fr::from(1u64 << 33);
        (a.to_fp() + b.to_fp() + c.to_fp()).enforce_equal(&rhs)?;
        Ok(Self {
            bits: out_bits.try_into().ok().unwrap(),
        })
    }
}

fn blake3_g_var(
    cs: &ConstraintSystemRef<Fr>,
    state: &mut [U32Bits; 16],
    [a, b, c, d]: [usize; 4],
    mx: &U32Bits,
    my: &U32Bits,
) -> Result<(), SynthesisError> {
    state[a] = U32Bits::add3(cs, &state[a], &state[b], mx)?;
    state[d] = state[d].xor(&state[a])?.rotate_right(16);
    state[c] = U32Bits::add2(cs, &state[c], &state[d])?;
    state[b] = state[b].xor(&state[c])?.rotate_right(12);
    state[a] = U32Bits::add3(cs, &state[a], &state[b], my)?;
    state[d] = state[d].xor(&state[a])?.rotate_right(8);
    state[c] = U32Bits::add2(cs, &state[c], &state[d])?;
    state[b] = state[b].xor(&state[c])?.rotate_right(7);
    Ok(())
}

fn blake3_round_var(
    cs: &ConstraintSystemRef<Fr>,
    state: &mut [U32Bits; 16],
    m: &[U32Bits; 16],
) -> Result<(), SynthesisError> {
    blake3_g_var(cs, state, [0, 4, 8, 12], &m[0], &m[1])?;
    blake3_g_var(cs, state, [1, 5, 9, 13], &m[2], &m[3])?;
    blake3_g_var(cs, state, [2, 6, 10, 14], &m[4], &m[5])?;
    blake3_g_var(cs, state, [3, 7, 11, 15], &m[6], &m[7])?;
    blake3_g_var(cs, state, [0, 5, 10, 15], &m[8], &m[9])?;
    blake3_g_var(cs, state, [1, 6, 11, 12], &m[10], &m[11])?;
    blake3_g_var(cs, state, [2, 7, 8, 13], &m[12], &m[13])?;
    blake3_g_var(cs, state, [3, 4, 9, 14], &m[14], &m[15])?;
    Ok(())
}

fn blake3_compress_var(
    cs: &ConstraintSystemRef<Fr>,
    cv: &[U32Bits; 8],
    block_words: &[U32Bits; 16],
    block_len: u32,
    flags: u32,
) -> Result<[U32Bits; 8], SynthesisError> {
    let mut state: [U32Bits; 16] = [
        cv[0].clone(),
        cv[1].clone(),
        cv[2].clone(),
        cv[3].clone(),
        cv[4].clone(),
        cv[5].clone(),
        cv[6].clone(),
        cv[7].clone(),
        U32Bits::constant(BLAKE3_IV[0]),
        U32Bits::constant(BLAKE3_IV[1]),
        U32Bits::constant(BLAKE3_IV[2]),
        U32Bits::constant(BLAKE3_IV[3]),
        U32Bits::constant(0), // counter low = 0 (single chunk)
        U32Bits::constant(0), // counter high = 0
        U32Bits::constant(block_len),
        U32Bits::constant(flags),
    ];
    let mut m = block_words.clone();
    for r in 0..7 {
        blake3_round_var(cs, &mut state, &m)?;
        if r < 6 {
            let prev = m;
            m = std::array::from_fn(|i| prev[BLAKE3_MSG_PERM[i]].clone());
        }
    }
    let mut out = Vec::with_capacity(8);
    for i in 0..8 {
        out.push(state[i].xor(&state[i + 8])?);
    }
    Ok(out.try_into().ok().unwrap())
}

/// Compute `BLAKE3(b"zcash-praxis/H_key/v1" || key_gt_bytes[384])` (405 bytes -> 256 LE bits).
fn blake3_h_key_var(
    cs: &ConstraintSystemRef<Fr>,
    key_gt_bytes: &[Vec<Boolean<Fr>>],
) -> Result<Vec<Boolean<Fr>>, SynthesisError> {
    assert_eq!(key_gt_bytes.len(), 384);
    let zero_byte = vec![Boolean::FALSE; 8];

    let mut all_bytes: Vec<Vec<Boolean<Fr>>> = Vec::with_capacity(448); // 7 * 64 bytes
    for &b in H_KEY_DOMAIN.iter() {
        let bits: Vec<Boolean<Fr>> = (0..8)
            .map(|i| Boolean::constant(((b >> i) & 1) == 1))
            .collect();
        all_bytes.push(bits);
    }
    all_bytes.extend(key_gt_bytes.iter().cloned());
    while all_bytes.len() < 448 {
        all_bytes.push(zero_byte.clone());
    }

    let mut cv: [U32Bits; 8] = std::array::from_fn(|i| U32Bits::constant(BLAKE3_IV[i]));
    for blk in 0..7 {
        let base = blk * 64;
        let words: [U32Bits; 16] = std::array::from_fn(|w| {
            U32Bits::from_bytes_le(
                &all_bytes[base + 4 * w],
                &all_bytes[base + 4 * w + 1],
                &all_bytes[base + 4 * w + 2],
                &all_bytes[base + 4 * w + 3],
            )
        });
        let (blen, flags) = match blk {
            0 => (64, BLAKE3_CHUNK_START),
            6 => (21, BLAKE3_CHUNK_END | BLAKE3_ROOT),
            _ => (64, 0),
        };
        cv = blake3_compress_var(cs, &cv, &words, blen, flags)?;
    }

    let mut pad_bits = Vec::with_capacity(256);
    for word in &cv {
        pad_bits.extend_from_slice(&word.bits);
    }
    Ok(pad_bits)
}

// ---------------------------------------------------------------------------
// Factored Native-Fr R1CS Circuit (LegoGroth16 with Committed Slot)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ZkPoceCircuitWitness {
    rho_1: Fr,
    rho_2: Fr,
    z_1_tail: Vec<Fr>,
    z_rho2_tail: Vec<Fr>,
    cm_lo: Fr,
    cm_hi: Fr,
    b_g1: Fr,
    delta_const: Fr,
    m_c0: Fr,
    m_c1: Fr,
    slot_vals: [Fr; SLOT_LEN], // e_1, e_2, alpha_kappa, s_0..s_15
    coins: Coins,
}

#[derive(Clone)]
struct ZkPoceCircuit {
    params: Params,
    qap: Arc<SparseQap>,
    beta: Fr,
    kdf_mode: ZkPoceKdfMode,
    witness: Option<ZkPoceCircuitWitness>,
}

impl ZkPoceCircuit {
    fn empty_for_setup(
        params: &Params,
        qap: Arc<SparseQap>,
        beta: Fr,
        kdf_mode: ZkPoceKdfMode,
    ) -> Self {
        Self {
            params: params.clone(),
            qap,
            beta,
            kdf_mode,
            witness: None,
        }
    }
}

fn fp_pow_u64_var(base: &FpVar<Fr>, exp: usize) -> Result<FpVar<Fr>, SynthesisError> {
    if exp == 0 {
        return Ok(FpVar::one());
    }
    if exp == 1 {
        return Ok(base.clone());
    }
    let mut res: Option<FpVar<Fr>> = None;
    let mut cur = base.clone();
    let mut e = exp;
    while e > 0 {
        if e & 1 == 1 {
            res = Some(match res {
                Some(r) => r * &cur,
                None => cur.clone(),
            });
        }
        e >>= 1;
        if e > 0 {
            cur = cur.square()?;
        }
    }
    Ok(res.unwrap())
}

fn horner_var(coeffs: &[FpVar<Fr>], x: &FpVar<Fr>) -> Result<FpVar<Fr>, SynthesisError> {
    let mut acc = FpVar::zero();
    for (idx, c) in coeffs.iter().rev().enumerate() {
        if idx == 0 {
            acc = c.clone();
        } else {
            acc = acc * x + c;
        }
    }
    Ok(acc)
}

impl ConstraintSynthesizer<Fr> for ZkPoceCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let p = &self.params;
        let m_cols = p.n_vars + 1;
        let d_tail = p.n.saturating_sub(p.ring_d);

        // -------------------------------------------------------------------
        // 1. Public Inputs (all small & O(n - ring_d))
        // -------------------------------------------------------------------
        let rho_1 = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.rho_1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let rho_2 = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.rho_2)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;

        let mut z_1_tail = Vec::with_capacity(d_tail);
        for i in 0..d_tail {
            z_1_tail.push(FpVar::new_input(cs.clone(), || {
                self.witness
                    .as_ref()
                    .and_then(|w| w.z_1_tail.get(i).copied())
                    .ok_or(SynthesisError::AssignmentMissing)
            })?);
        }
        let mut z_rho2_tail = Vec::with_capacity(d_tail);
        for i in 0..d_tail {
            z_rho2_tail.push(FpVar::new_input(cs.clone(), || {
                self.witness
                    .as_ref()
                    .and_then(|w| w.z_rho2_tail.get(i).copied())
                    .ok_or(SynthesisError::AssignmentMissing)
            })?);
        }

        let cm_lo = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.cm_lo)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let cm_hi = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.cm_hi)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;

        // Arch-A manifest public inputs so ONE CRS works for ALL ArchAPairingManifests
        let b_g1_var = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.b_g1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let delta_const_var = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.delta_const)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let m_c0_var = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.m_c0)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let m_c1_var = FpVar::new_input(cs.clone(), || {
            self.witness
                .as_ref()
                .map(|w| w.m_c1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;

        // -------------------------------------------------------------------
        // 2. Committed-Witness Slot (`cs.new_input_variable` right after pub!)
        // -------------------------------------------------------------------
        let mut slot_vars_raw = Vec::with_capacity(SLOT_LEN);
        for j in 0..SLOT_LEN {
            let v = cs.new_input_variable(|| {
                self.witness
                    .as_ref()
                    .map(|w| w.slot_vals[j])
                    .ok_or(SynthesisError::AssignmentMissing)
            })?;
            slot_vars_raw.push(FpVar::Var(ark_r1cs_std::fields::fp::AllocatedFp::new(
                None,
                v,
                cs.clone(),
            )));
        }
        let e1_slot = &slot_vars_raw[0];
        let e2_slot = &slot_vars_raw[1];
        let ak_slot = &slot_vars_raw[2];
        let s_slots = &slot_vars_raw[3..SLOT_LEN];

        // -------------------------------------------------------------------
        // 3. Allocate Coins & Enforce ValidCoins
        // -------------------------------------------------------------------
        let coins_opt = self.witness.as_ref().map(|w| &w.coins);

        let mut y_vars = Vec::with_capacity(m_cols);
        for i in 0..m_cols {
            y_vars.push(FpVar::new_witness(cs.clone(), || {
                coins_opt
                    .map(|c| c.y[i])
                    .ok_or(SynthesisError::AssignmentMissing)
            })?);
        }

        // w0, w[0..N) in [0, g)
        let alloc_w_in_g = |val_opt: Option<u64>| -> Result<FpVar<Fr>, SynthesisError> {
            if p.g == 5 {
                let (w_var, bits) = alloc_range_bits(&cs, val_opt.map(u128::from), 3)?;
                let b0_plus_b1: FpVar<Fr> =
                    FpVar::from(bits[0].clone()) + FpVar::from(bits[1].clone());
                let b2: FpVar<Fr> = bits[2].clone().into();
                (b2 * b0_plus_b1).enforce_equal(&FpVar::zero())?;
                Ok(w_var)
            } else {
                let bg = (u64::BITS - (p.g - 1).leading_zeros()).max(1) as usize;
                let (w_var, _) = alloc_range_bits(&cs, val_opt.map(u128::from), bg)?;
                let rem_opt = val_opt.map(|w| u128::from((p.g - 1).saturating_sub(w)));
                let (rem_var, _) = alloc_range_bits(&cs, rem_opt, bg)?;
                (w_var.clone() + rem_var).enforce_equal(&FpVar::constant(Fr::from(p.g - 1)))?;
                Ok(w_var)
            }
        };

        let w0_var = alloc_w_in_g(coins_opt.map(|c| c.search.w0))?;
        let mut w_vars = Vec::with_capacity(p.n_vars);
        let mut sum_tail = FpVar::constant(Fr::from((2 * p.n_vars) as u64));
        for i in 0..p.n_vars {
            let wi = alloc_w_in_g(coins_opt.map(|c| c.search.w[i]))?;
            sum_tail += &wi;
            w_vars.push(wi);
        }

        // Exact integer floor division: sum_tail = 2 * q_half + b_par
        let max_q = (p.n_vars * (p.g as usize + 1)) / 2;
        let l_q = (usize::BITS - max_q.leading_zeros()).max(1) as usize;
        let sum_tail_int_opt: Option<u128> = coins_opt.map(|c| {
            c.search
                .w
                .iter()
                .map(|&wi| 2u128 + wi as u128)
                .sum::<u128>()
        });
        let (q_half_var, _) = alloc_range_bits(&cs, sum_tail_int_opt.map(|s| s / 2), l_q)?;
        let b_par = Boolean::new_witness(cs.clone(), || {
            sum_tail_int_opt
                .map(|s| (s & 1) == 1)
                .ok_or(SynthesisError::AssignmentMissing)
        })?;
        let two_q_plus_b = &q_half_var + &q_half_var + FpVar::from(b_par);
        sum_tail.enforce_equal(&two_q_plus_b)?;

        let center_a_fr = Fr::from(SearchSample::center_a(p) as u128);
        let mut r_vars = Vec::with_capacity(m_cols);
        r_vars.push(FpVar::constant(center_a_fr + Fr::from(2u64)) + w0_var - q_half_var);
        for wi in &w_vars {
            r_vars.push(wi + Fr::from(2u64));
        }

        // 16 scalar coins
        let alloc_sc = |f: fn(&ScalarCoins) -> Fr| -> Result<FpVar<Fr>, SynthesisError> {
            FpVar::new_witness(cs.clone(), || {
                coins_opt
                    .map(|c| f(&c.s))
                    .ok_or(SynthesisError::AssignmentMissing)
            })
        };
        let tau = alloc_sc(|s| s.tau)?;
        let om12 = alloc_sc(|s| s.om12)?;
        let om22 = alloc_sc(|s| s.om22)?;
        let zeta = alloc_sc(|s| s.zeta)?;
        let zeta_p = alloc_sc(|s| s.zeta_p)?;
        let zeta4 = alloc_sc(|s| s.zeta4)?;
        let pi = alloc_sc(|s| s.pi)?;
        let b_e = alloc_sc(|s| s.b_e)?;
        let b_o = alloc_sc(|s| s.b_o)?;
        let b_v = alloc_sc(|s| s.b_v)?;
        let c1 = alloc_sc(|s| s.c1)?;
        let c2 = alloc_sc(|s| s.c2)?;
        let c3 = alloc_sc(|s| s.c3)?;
        let u = alloc_sc(|s| s.u)?;
        let alpha = alloc_sc(|s| s.alpha)?;
        let eps = alloc_sc(|s| s.eps)?;

        // 14 nonzero unit scalars (reusing inverses for om22, zeta, zeta_p, zeta4, eps)
        let enforce_inv = |x: &FpVar<Fr>| -> Result<FpVar<Fr>, SynthesisError> {
            let x_inv = FpVar::new_witness(cs.clone(), || {
                x.value()
                    .ok()
                    .and_then(|v| v.inverse())
                    .ok_or(SynthesisError::AssignmentMissing)
            })?;
            (x * &x_inv).enforce_equal(&FpVar::one())?;
            Ok(x_inv)
        };
        let om22_inv = enforce_inv(&om22)?;
        let zeta_inv = enforce_inv(&zeta)?;
        let zeta_p_inv = enforce_inv(&zeta_p)?;
        let zeta4_inv = enforce_inv(&zeta4)?;
        let eps_inv = enforce_inv(&eps)?;
        for x in [&pi, &b_e, &b_o, &b_v, &c1, &c2, &c3, &u, &alpha] {
            let _ = enforce_inv(x)?;
        }

        // !is_forbidden_eps: prod_{j=0}^{K1-1} (1 + eps * beta^(2j)) != 0
        let beta2 = self.beta.square();
        let mut forb_prod = FpVar::one();
        let mut b2_pow = Fr::one();
        for _ in 0..p.k1 {
            forb_prod *= FpVar::one() + &eps * b2_pow;
            b2_pow *= beta2;
        }
        let _ = enforce_inv(&forb_prod)?;

        // -------------------------------------------------------------------
        // 4. QAP Evaluation at tau (Paterson-Stockmeyer + Active Lagrange)
        // -------------------------------------------------------------------
        let d_deg = self.qap.all_pts.len();
        let bs = (d_deg as f64).sqrt().ceil() as usize;
        let mut tau_baby = Vec::with_capacity(bs + 1);
        tau_baby.push(FpVar::one());
        if bs >= 1 {
            tau_baby.push(tau.clone());
            for i in 2..=bs {
                tau_baby.push(&tau_baby[i - 1] * &tau);
            }
        }
        let j_w = d_deg / bs;
        let mut tau_giant = Vec::with_capacity(j_w + 1);
        tau_giant.push(FpVar::one());
        if j_w >= 1 {
            tau_giant.push(tau_baby[bs].clone());
            for j in 2..=j_w {
                tau_giant.push(&tau_giant[j - 1] * &tau_baby[bs]);
            }
        }

        let eval_poly_bsgs = |coeffs: &[Fr]| -> Result<FpVar<Fr>, SynthesisError> {
            let mut acc = FpVar::zero();
            for (j, chunk) in coeffs.chunks(bs).enumerate() {
                let mut chunk_lc = FpVar::zero();
                for (i, &c) in chunk.iter().enumerate() {
                    if !c.is_zero() {
                        chunk_lc += &tau_baby[i] * c;
                    }
                }
                if j == 0 {
                    acc += chunk_lc;
                } else {
                    acc += chunk_lc * &tau_giant[j];
                }
            }
            Ok(acc)
        };

        let w_all_tau = eval_poly_bsgs(&self.qap.w_all.coeffs)?;
        let z0_tau = eval_poly_bsgs(&self.qap.z0.coeffs)?;
        // Enforce tau not in RowPoints: W_all(tau) != 0
        let _ = enforce_inv(&w_all_tau)?;

        // Active Lagrange points for Arch A relation (10 real gates, 16 max gates)
        // S0 = 0..=N+1 (cols + rho); Gate j=0 always active; Gate j=1..=products active.
        // In Arch A (arch_a_we.rs:285-336):
        //   gate 0: 1 prod  (ax^2 = ax2)
        //   gate 1: 2 prods (ay^2 - ax2*ax = b_g1)
        //   gate 2: 2 prods (c*c_inv = 1 in Fr2)
        //   gate 3: 2 prods
        //   gate 4: 2 prods (f2 = c_inv^2 in Fr2)
        //   gate 5: 2 prods
        //   gate 6: 2 prods (f_next = f2 * line)
        //   gate 7: 2 prods
        //   gate 8: 2 prods (f_next * m_const = 1)
        //   gate 9: 2 prods
        //   gates 10..gates_max: 0 prods (only j=0 active)
        let arch_a_prods: [usize; 10] = [1, 2, 2, 2, 2, 2, 2, 2, 2, 2];
        let rho_idx = m_cols;

        let alloc_lagrange = |k: usize| -> Result<FpVar<Fr>, SynthesisError> {
            let pt = self.qap.all_pts[k];
            let bw = self.qap.bary_weights[k];
            let l_k = FpVar::new_witness(cs.clone(), || {
                let tv = tau.value()?;
                let wv = w_all_tau.value()?;
                let diff_inv = (tv - pt).inverse().ok_or(SynthesisError::Unsatisfiable)?;
                Ok(wv * bw * diff_inv)
            })?;
            ((&tau - pt) * &l_k).enforce_equal(&(&w_all_tau * bw))?;
            Ok(l_k)
        };

        let mut l_s0 = Vec::with_capacity(m_cols + 1);
        for k in 0..=rho_idx {
            l_s0.push(alloc_lagrange(k)?);
        }
        let l_rho_tau = l_s0[rho_idx].clone();
        let z_rho_const = self
            .qap
            .z
            .coeffs
            .iter()
            .rev()
            .fold(Fr::zero(), |acc, &c| acc * self.qap.points.rho + c);
        let z_tau = &l_rho_tau * z_rho_const;

        let mut a_tau = vec![FpVar::zero(); m_cols];
        let mut b_tau = vec![FpVar::zero(); m_cols];
        for j in 0..m_cols {
            let lj = &l_s0[j];
            if j > 0 {
                a_tau[j] += lj;
                a_tau[0] -= lj;
            }
            b_tau[j] += lj;
        }
        a_tau[0] += &l_rho_tau;
        b_tau[0] += &l_rho_tau;

        // Reconstruct exact Arch A variable indices matching SymFr::alloc (11 * 254 = 2794):
        // ax = 0..254, ay = 254..508, ax2 = 508..762,
        // c0 = 762..1016, c1 = 1016..1270, ci0 = 1270..1524, ci1 = 1524..1778,
        // f2_0 = 1778..2032, f2_1 = 2032..2286, fn_0 = 2286..2540, fn_1 = 2540..2794.
        // Variable indices in Witness x[0..=N] are 1-indexed (0 is constant 1, var k is 1 + k).
        let var_form = |base_bit: usize| -> Vec<(usize, Fr)> {
            let mut v = Vec::with_capacity(254);
            let mut c = Fr::one();
            for b in 0..254 {
                v.push((1 + base_bit + b, c));
                c.double_in_place();
            }
            v
        };
        let ax_f = var_form(0);
        let ay_f = var_form(254);
        let ax2_f = var_form(508);
        let c0_f = var_form(762);
        let c1_f = var_form(1016);
        let ci0_f = var_form(1270);
        let ci1_f = var_form(1524);
        let f2_0_f = var_form(1778);
        let f2_1_f = var_form(2032);
        let fn_0_f = var_form(2286);
        let fn_1_f = var_form(2540);

        let five = Fr::from(5u64);
        let add_left =
            |a_tau: &mut [FpVar<Fr>], scale: &FpVar<Fr>, terms: &[(usize, Fr)], coeff: Fr| {
                for &(idx, c) in terms {
                    a_tau[idx] += scale * (c * coeff);
                }
            };
        let add_right = |b_tau: &mut [FpVar<Fr>], lk: &FpVar<Fr>, terms: &[(usize, Fr)]| {
            for &(idx, c) in terms {
                b_tau[idx] += lk * c;
            }
        };

        for t in 0..p.gates_max {
            let n_prods = if t < arch_a_prods.len() {
                arch_a_prods[t]
            } else {
                0
            };
            // j = 0 always active
            let k0 = rho_idx + 1 + t * p.u;
            let lk0 = alloc_lagrange(k0)?;
            let z0d0 = self.qap.z0_gate[t][0];
            a_tau[0] += &lk0 * z0d0;
            // Gate linear RHS:
            match t {
                0 => {
                    for &(idx, c) in &ax2_f {
                        b_tau[idx] -= &lk0 * c;
                    }
                }
                1 => {
                    b_tau[0] -= &b_g1_var * &lk0;
                }
                2 => {
                    b_tau[0] -= &lk0;
                }
                4 => {
                    for &(idx, c) in &f2_0_f {
                        b_tau[idx] -= &lk0 * c;
                    }
                }
                5 => {
                    for &(idx, c) in &f2_1_f {
                        b_tau[idx] -= &lk0 * c;
                    }
                }
                6 => {
                    for &(idx, c) in &fn_0_f {
                        b_tau[idx] -= &lk0 * c;
                    }
                }
                7 => {
                    for &(idx, c) in &fn_1_f {
                        b_tau[idx] -= &lk0 * c;
                    }
                }
                8 => {
                    b_tau[0] -= &lk0;
                }
                _ => {} // gates 3, 9, 10.. have linear = 0
            }

            // j = 1..=n_prods
            for f in 0..n_prods {
                let k = k0 + 1 + f;
                let lk = alloc_lagrange(k)?;
                let z0d = self.qap.z0_gate[t][1 + f];
                let scale_a = &lk * z0d;
                match (t, f) {
                    (0, 0) => {
                        add_left(&mut a_tau, &scale_a, &ax_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ax_f);
                    }
                    (1, 0) => {
                        add_left(&mut a_tau, &scale_a, &ay_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ay_f);
                    }
                    (1, 1) => {
                        add_left(&mut a_tau, &scale_a, &ax2_f, -Fr::one());
                        add_right(&mut b_tau, &lk, &ax_f);
                    }
                    (2, 0) => {
                        add_left(&mut a_tau, &scale_a, &c0_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ci0_f);
                    }
                    (2, 1) => {
                        add_left(&mut a_tau, &scale_a, &c1_f, five);
                        add_right(&mut b_tau, &lk, &ci1_f);
                    }
                    (3, 0) => {
                        add_left(&mut a_tau, &scale_a, &c0_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ci1_f);
                    }
                    (3, 1) => {
                        add_left(&mut a_tau, &scale_a, &c1_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ci0_f);
                    }
                    (4, 0) => {
                        add_left(&mut a_tau, &scale_a, &ci0_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ci0_f);
                    }
                    (4, 1) => {
                        add_left(&mut a_tau, &scale_a, &ci1_f, five);
                        add_right(&mut b_tau, &lk, &ci1_f);
                    }
                    (5, 0) => {
                        add_left(&mut a_tau, &scale_a, &ci0_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ci1_f);
                    }
                    (5, 1) => {
                        add_left(&mut a_tau, &scale_a, &ci1_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ci0_f);
                    }
                    (6, 0) => {
                        add_left(&mut a_tau, &scale_a, &f2_0_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ay_f);
                    }
                    (6, 1) => {
                        add_left(&mut a_tau, &scale_a, &f2_1_f, five);
                        add_right(&mut b_tau, &lk, &ax_f);
                        b_tau[0] += &delta_const_var * &lk;
                    }
                    (7, 0) => {
                        add_left(&mut a_tau, &scale_a, &f2_0_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ax_f);
                        b_tau[0] += &delta_const_var * &lk;
                    }
                    (7, 1) => {
                        add_left(&mut a_tau, &scale_a, &f2_1_f, Fr::one());
                        add_right(&mut b_tau, &lk, &ay_f);
                    }
                    (8, 0) => {
                        add_left(&mut a_tau, &scale_a, &fn_0_f, Fr::one());
                        b_tau[0] += &m_c0_var * &lk;
                    }
                    (8, 1) => {
                        add_left(&mut a_tau, &scale_a, &fn_1_f, five);
                        b_tau[0] += &m_c1_var * &lk;
                    }
                    (9, 0) => {
                        add_left(&mut a_tau, &scale_a, &fn_0_f, Fr::one());
                        b_tau[0] += &m_c1_var * &lk;
                    }
                    (9, 1) => {
                        add_left(&mut a_tau, &scale_a, &fn_1_f, Fr::one());
                        b_tau[0] += &m_c0_var * &lk;
                    }
                    _ => {}
                }
            }
        }

        // -------------------------------------------------------------------
        // 5. Forms & Kummer Powers u^0..u^n
        // -------------------------------------------------------------------
        let mut u_pows = Vec::with_capacity(p.n + 1);
        u_pows.push(FpVar::one());
        if p.n >= 1 {
            u_pows.push(u.clone());
            for i in 2..=p.n {
                u_pows.push(&u_pows[i - 1] * &u);
            }
        }

        let eval_lam_var =
            |z_tail: &[FpVar<Fr>], s_mult: Fr| -> Result<FpVar<Fr>, SynthesisError> {
                let mut acc = FpVar::one();
                let mut s_pow = s_mult.pow([p.ring_d as u64]);
                for (idx, z_val) in z_tail.iter().enumerate().take(d_tail) {
                    let e = p.ring_d + idx;
                    acc += (z_val * s_pow) * &u_pows[e];
                    s_pow *= s_mult;
                }
                Ok(acc)
            };

        let b_prime = -self.beta;
        let betam1 = self.beta.pow([(p.m - 1) as u64]);

        let lam_1_neg_u = eval_lam_var(&z_1_tail, -Fr::one())?;
        let lam_1_bp_u = eval_lam_var(&z_1_tail, b_prime)?;
        let lam_1_bm1_u = eval_lam_var(&z_1_tail, betam1)?;

        let lam_r2_neg_u = eval_lam_var(&z_rho2_tail, -Fr::one())?;
        let lam_r2_bp_u = eval_lam_var(&z_rho2_tail, b_prime)?;
        let lam_r2_bm1_u = eval_lam_var(&z_rho2_tail, betam1)?;

        // -------------------------------------------------------------------
        // 6. Factored e_1, e_2, kappa, alpha_kappa
        // -------------------------------------------------------------------
        let mut pi_at_vars = Vec::with_capacity(p.k1);
        let mut b2_pow = Fr::one();
        let pi_eps = &pi * &eps;
        for k1 in 0..p.k1 {
            pi_at_vars.push((&pi + &pi_eps * b2_pow) * &u_pows[2 * k1]);
            b2_pow *= beta2;
        }
        let big_pi_var =
            |q: &FpVar<Fr>| -> Result<FpVar<Fr>, SynthesisError> { horner_var(&pi_at_vars, q) };

        let u_e_coeffs: Vec<FpVar<Fr>> =
            (0..p.k2).map(|k2| u_pows[2 * p.k1 * k2].clone()).collect();
        let s_lscale_var = |q: &FpVar<Fr>| -> Result<FpVar<Fr>, SynthesisError> {
            let ue = horner_var(&u_e_coeffs, q)?;
            let q_k2 = fp_pow_u64_var(q, p.k2)?;
            let q_2k2 = q_k2.square()?;
            Ok(ue * (&b_e + &b_o * &q_k2 * &u + &b_v * q_2k2))
        };
        let s_m1_eo_var = |q: &FpVar<Fr>| -> Result<FpVar<Fr>, SynthesisError> {
            let ue = horner_var(&u_e_coeffs, q)?;
            let q_k2 = fp_pow_u64_var(q, p.k2)?;
            Ok(ue * (FpVar::one() + q_k2 * &u))
        };
        let s_m1_v_var = |q: &FpVar<Fr>| -> Result<FpVar<Fr>, SynthesisError> {
            let ue = horner_var(&u_e_coeffs, q)?;
            let q_2k2 = fp_pow_u64_var(q, 2 * p.k2)?;
            Ok(q_2k2 * ue)
        };
        let beta_2k1 = self.beta.pow([(2 * p.k1) as u64]);
        let s_m2_eo_var = |q: &FpVar<Fr>| -> Result<FpVar<Fr>, SynthesisError> {
            let q_k2 = fp_pow_u64_var(q, p.k2)?;
            let base = (q * &u_pows[2 * p.k1]) * beta_2k1;
            let mut acc = FpVar::one();
            let mut cur = base.clone();
            for k2 in 1..p.k2 {
                acc += &cur;
                if k2 + 1 < p.k2 {
                    cur *= &base;
                }
            }
            Ok((FpVar::zero() - &eps_inv) * (FpVar::one() - &q_k2 * &u * self.beta) * acc)
        };

        // e_1
        let y_r1 = horner_var(&y_vars, &rho_1)?;
        let y_1 = y_vars.iter().fold(FpVar::zero(), |acc, v| acc + v);
        let a_r1 = horner_var(&a_tau, &rho_1)?;
        let a_1 = a_tau.iter().fold(FpVar::zero(), |acc, v| acc + v);

        // P_QP(tau) = sum_{s=0}^{E1-1} (rho_1 * tau)^s via BSGS all-1s
        let x_qp = &rho_1 * &tau;
        let b_qp = (p.e1 as f64).sqrt().ceil() as usize;
        let mut qp_baby = Vec::with_capacity(b_qp + 1);
        qp_baby.push(FpVar::one());
        if b_qp >= 1 {
            qp_baby.push(x_qp.clone());
            for i in 2..=b_qp {
                qp_baby.push(&qp_baby[i - 1] * &x_qp);
            }
        }
        let q_full = p.e1 / b_qp;
        let q_rem = p.e1 % b_qp;
        let chunk_full: FpVar<Fr> = qp_baby[0..b_qp]
            .iter()
            .fold(FpVar::zero(), |acc, v| acc + v);
        let mut giant_sum = FpVar::zero();
        let mut g_cur = FpVar::one();
        let g_step = &qp_baby[b_qp];
        for _ in 0..q_full {
            giant_sum += &g_cur;
            g_cur = &g_cur * g_step;
        }
        let mut p_qp = chunk_full * giant_sum;
        if q_rem > 0 {
            let rem_sum: FpVar<Fr> = qp_baby[0..q_rem]
                .iter()
                .fold(FpVar::zero(), |acc, v| acc + v);
            p_qp += g_cur * rem_sum;
        }

        // P_RP(tau) = (sum_{e=0}^{E1p-1} (rho_1^{U-1} tau^U)^e) * (tau * sum_{j=0}^{U-2} (rho_1 tau)^j)
        let tau_u = fp_pow_u64_var(&tau, p.u)?;
        let rho1_um1 = fp_pow_u64_var(&rho_1, p.u - 1)?;
        let x_rp_outer = rho1_um1 * tau_u;
        let mut rp_outer = FpVar::one();
        let mut rpo_cur = x_rp_outer.clone();
        for e in 1..p.e1p {
            rp_outer += &rpo_cur;
            if e + 1 < p.e1p {
                rpo_cur = &rpo_cur * &x_rp_outer;
            }
        }
        let mut rp_inner = FpVar::one();
        let mut rpi_cur = x_qp.clone();
        for j in 1..(p.u - 1) {
            rp_inner += &rpi_cur;
            if j + 1 < p.u - 1 {
                rpi_cur = &rpi_cur * &x_qp;
            }
        }
        let p_rp = rp_outer * (&tau * rp_inner);

        let o_l2 = p.k1 * m_cols;
        let o_tot_l1 = 2 * o_l2;
        let o_tot_l2 = o_tot_l1 + p.k1;
        let o_qp = o_tot_l2 + p.k1;
        let o_rp = o_qp + p.e1;
        let o_gy = o_rp + (p.u - 1) * p.e1p;

        let rho1_m = fp_pow_u64_var(&rho_1, m_cols)?;
        let rho1_ol2 = fp_pow_u64_var(&rho_1, o_l2)?;
        let rho1_tot1 = fp_pow_u64_var(&rho_1, o_tot_l1)?;
        let rho1_tot2 = fp_pow_u64_var(&rho_1, o_tot_l2)?;
        let rho1_oqp = fp_pow_u64_var(&rho_1, o_qp)?;
        let rho1_orp = fp_pow_u64_var(&rho_1, o_rp)?;
        let rho1_ogy = fp_pow_u64_var(&rho_1, o_gy)?;

        let e_1 = big_pi_var(&rho1_m)? * (&y_r1 + rho1_ol2 * (&om12 * &y_r1 + &om22 * a_r1))
            + big_pi_var(&rho_1)? * (rho1_tot1 * &y_1 + rho1_tot2 * (&om12 * &y_1 + &om22 * a_1))
            + rho1_oqp * &zeta * p_qp
            + rho1_orp * &zeta_p * p_rp
            + rho1_ogy * &zeta4 * y_r1;

        e1_slot.enforce_equal(&e_1)?;

        // e_2
        let r_plus_a: Vec<FpVar<Fr>> = r_vars
            .iter()
            .zip(a_tau.iter())
            .map(|(r, a)| r + a)
            .collect();
        let b_minus_y: Vec<FpVar<Fr>> = b_tau
            .iter()
            .zip(y_vars.iter())
            .map(|(b, y)| b - y)
            .collect();
        let rpa_r2 = horner_var(&r_plus_a, &rho_2)?;
        let rpa_1 = r_plus_a.iter().fold(FpVar::zero(), |acc, v| acc + v);
        let bmy_r2 = horner_var(&b_minus_y, &rho_2)?;
        let bmy_1 = b_minus_y.iter().fold(FpVar::zero(), |acc, v| acc + v);

        let mv_r2 = &c3 * &lam_r2_bp_u - &c1 * &lam_r2_bm1_u;
        let meo1_r2 = &c1 * &lam_r2_neg_u + &c2 * &lam_r2_bp_u;
        let meo2_r2 = &c2 * &lam_r2_bm1_u + &c3 * &lam_r2_neg_u;

        let mv_1 = &c3 * &lam_1_bp_u - &c1 * &lam_1_bm1_u;
        let meo1_1 = &c1 * &lam_1_neg_u + &c2 * &lam_1_bp_u;
        let meo2_1 = &c2 * &lam_1_bm1_u + &c3 * &lam_1_neg_u;

        let tau_e1 = fp_pow_u64_var(&tau, p.e1)?;
        let tau_u_e1p = fp_pow_u64_var(&tau, p.u * p.e1p)?;

        let r2_te1 = &rho_2 * tau_e1;
        let mut p_qb = FpVar::one();
        let mut qb_cur = r2_te1.clone();
        for j in 1..p.mq {
            p_qb += &qb_cur;
            if j + 1 < p.mq {
                qb_cur = &qb_cur * &r2_te1;
            }
        }

        let r2_tue1p = &rho_2 * tau_u_e1p;
        let mut p_rb = FpVar::one();
        let mut rb_cur = r2_tue1p.clone();
        for j in 1..p.wr {
            p_rb += &rb_cur;
            if j + 1 < p.wr {
                rb_cur = &rb_cur * &r2_tue1p;
            }
        }

        let r2_u = &rho_2 * &u;
        let mut p_gm = FpVar::one();
        let mut r2u_cur = r2_u.clone();
        for _ in 1..(p.n - 1) {
            p_gm += &r2u_cur;
            r2u_cur = &r2u_cur * &r2_u;
        }
        let r2u_nm1 = r2u_cur;
        let r2u_n = &r2u_nm1 * &r2_u;
        let p_gb = &p_gm + &r2u_nm1 + r2u_n * &p_gm;

        let legs = 3 * p.k2;
        let o_r2 = legs * m_cols;
        let o_tot_r1 = 2 * o_r2;
        let o_qb = o_tot_r1 + 2 * legs;
        let c_cells = p.k1 * legs;
        let o_rb = o_qb + c_cells * p.mq;
        let o_sc = o_rb + c_cells * p.wr;
        let o_gb = o_sc + legs;
        let o_gm = o_gb + 5 * (2 * p.n - 1);
        let s2 = o_gm + 3 * (p.n - 1);

        let rho2_m = fp_pow_u64_var(&rho_2, m_cols)?;
        let rho2_or2 = fp_pow_u64_var(&rho_2, o_r2)?;
        let rho2_totr1 = fp_pow_u64_var(&rho_2, o_tot_r1)?;
        let rho2_l = fp_pow_u64_var(&rho_2, legs)?;
        let rho2_oqb = fp_pow_u64_var(&rho_2, o_qb)?;
        let rho2_lmq = fp_pow_u64_var(&rho_2, legs * p.mq)?;
        let rho2_mq = fp_pow_u64_var(&rho_2, p.mq)?;
        let rho2_orb = fp_pow_u64_var(&rho_2, o_rb)?;
        let rho2_lwr = fp_pow_u64_var(&rho_2, legs * p.wr)?;
        let rho2_wr = fp_pow_u64_var(&rho_2, p.wr)?;
        let rho2_osc = fp_pow_u64_var(&rho_2, o_sc)?;
        let rho2_ogb = fp_pow_u64_var(&rho_2, o_gb)?;
        let rho2_ogm = fp_pow_u64_var(&rho_2, o_gm)?;
        let rho2_2nm1 = fp_pow_u64_var(&rho_2, 2 * p.n - 1)?;
        let rho2_2nm1_sq = rho2_2nm1.square()?;
        let rho2_2nm1_cu = &rho2_2nm1_sq * &rho2_2nm1;
        let rho2_2nm1_4 = rho2_2nm1_sq.square()?;
        let rho2_nm1 = fp_pow_u64_var(&rho_2, p.n - 1)?;
        let rho2_nm1_sq = rho2_nm1.square()?;
        let rho2_s2 = fp_pow_u64_var(&rho_2, s2)?;

        let gamma_key = (&pi + &pi_eps) * &b_e;
        let rho = self.qap.points.rho;

        let e2_plain = s_lscale_var(&rho2_m)? * (rpa_r2 + (rho2_or2 - &om12) * &om22_inv * bmy_r2)
            + s_m1_v_var(&rho2_m)? * mv_r2
            + s_m1_eo_var(&rho2_m)? * meo1_r2
            + s_m2_eo_var(&rho2_m)? * meo2_r2
            + rho2_totr1
                * (s_lscale_var(&rho_2)? * (rpa_1 + (rho2_l - &om12) * &om22_inv * bmy_1)
                    + s_m1_v_var(&rho_2)? * mv_1
                    + s_m1_eo_var(&rho_2)? * meo1_1
                    + s_m2_eo_var(&rho_2)? * meo2_1)
            + rho2_oqb
                * zeta_inv
                * p_qb
                * z_tau
                * (big_pi_var(&rho2_lmq)? * s_lscale_var(&rho2_mq)?
                    + (&tau - (rho + Fr::one())) * &gamma_key)
            + rho2_orb
                * zeta_p_inv
                * p_rb
                * z0_tau
                * big_pi_var(&rho2_lwr)?
                * s_lscale_var(&rho2_wr)?
            + rho2_osc * s_lscale_var(&rho_2)?
            + rho2_ogb
                * &pi
                * &zeta4_inv
                * p_gb
                * ((&c1 + &rho2_2nm1 * &c2 + &rho2_2nm1_sq * &c3) * &eps
                    + (rho2_2nm1_cu * &c2 + rho2_2nm1_4 * &c3) * &eps_inv)
            + rho2_ogm
                * &pi
                * &zeta4_inv
                * (&u_pows[p.n] - p.c0_fr())
                * p_gm
                * (&c1 + &rho2_nm1 * &c2 + &rho2_nm1_sq * &c3);

        let e_2 = (FpVar::one() + &alpha * rho2_s2) * e2_plain;
        e2_slot.enforce_equal(&e_2)?;

        let kappa = gamma_key * l_rho_tau;
        let alpha_kappa = &alpha * &kappa;
        ak_slot.enforce_equal(&alpha_kappa)?;

        // -------------------------------------------------------------------
        // 7. In-Circuit G_T^kappa -> BLAKE3 KDF -> cm XOR r_sample & 16-limb s_i
        // -------------------------------------------------------------------
        let kappa_bits_raw = kappa.to_bits_le()?; // 254 bits
        let kappa_bits = &kappa_bits_raw[..254];
        let key_gt_bytes = gt_pow_kappa_to_bytes_var(&cs, kappa_bits)?;
        let pad_bits = match self.kdf_mode {
            ZkPoceKdfMode::Blake3V1 => blake3_h_key_var(&cs, &key_gt_bytes)?,
            ZkPoceKdfMode::PoseidonV2 => poseidon_h_key_var(&key_gt_bytes)?,
        };

        // Unpack cm_lo, cm_hi into 256 bits
        let cm_lo_bits_raw = cm_lo.to_bits_le()?;
        let cm_hi_bits_raw = cm_hi.to_bits_le()?;
        for b in &cm_lo_bits_raw[128..] {
            b.enforce_equal(&Boolean::FALSE)?;
        }
        for b in &cm_hi_bits_raw[128..] {
            b.enforce_equal(&Boolean::FALSE)?;
        }
        let mut cm_bits = Vec::with_capacity(256);
        cm_bits.extend_from_slice(&cm_lo_bits_raw[..128]);
        cm_bits.extend_from_slice(&cm_hi_bits_raw[..128]);

        // Unpack s_0..s_14 (16 bits each) and s_15 (14 bits) -> 254 bits of r_sample!
        // Top 2 bits of 256-bit r_sample are 0 (enforcing r_sample < 2^254).
        let mut r_sample_bits = Vec::with_capacity(256);
        for (i, s_var) in s_slots.iter().enumerate() {
            let n_bits = if i == 15 { 14 } else { 16 };
            let s_val_opt = s_var.value().ok().map(|f| {
                let bytes = f.into_bigint().to_bytes_le();
                u128::from_le_bytes(bytes[0..16].try_into().unwrap())
            });
            let (packed, bits) = alloc_range_bits(&cs, s_val_opt, n_bits)?;
            s_var.enforce_equal(&packed)?;
            r_sample_bits.extend(bits);
        }
        r_sample_bits.push(Boolean::FALSE);
        r_sample_bits.push(Boolean::FALSE);

        // Enforce cm_bits == pad_bits XOR r_sample_bits
        for i in 0..256 {
            let xored = &pad_bits[i] ^ &r_sample_bits[i];
            xored.enforce_equal(&cm_bits[i])?;
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Per-Params Deterministic LegoGroth16 CRS Cache & Pinned VK
// ---------------------------------------------------------------------------

struct ZkPoceCrs {
    params_fp: [u8; 32],
    kdf_mode: ZkPoceKdfMode,
    pk: ProvingKey<Bn254>,
    vk: ZkPoceVerifyingKey,
    vk_digest: [u8; 32],
    g_slot: Vec<G1Affine>,
    h_slot_g1: G1Affine,
    qap: Arc<SparseQap>,
    beta: Fr,
    num_constraints: usize,
    num_public_inputs: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ZkPoceVerifyingKey {
    alpha_g1: G1Affine,
    beta_g2: G2Affine,
    gamma_g2: G2Affine,
    delta_g2: G2Affine,
    gamma_abc_pub: Vec<G1Affine>,
    gamma_slot_g2: G2Affine,
    eta_gamma_slot_g2: G2Affine,
}

impl ZkPoceVerifyingKey {
    fn digest(&self, h_slot_g1: &G1Affine, g_slot: &[G1Affine]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"zcash-praxis/zk-poce/vk/v1");
        let mut buf = Vec::new();
        self.alpha_g1.serialize_compressed(&mut buf).unwrap();
        self.beta_g2.serialize_compressed(&mut buf).unwrap();
        self.gamma_g2.serialize_compressed(&mut buf).unwrap();
        self.delta_g2.serialize_compressed(&mut buf).unwrap();
        self.gamma_slot_g2.serialize_compressed(&mut buf).unwrap();
        self.eta_gamma_slot_g2
            .serialize_compressed(&mut buf)
            .unwrap();
        buf.extend_from_slice(&(self.gamma_abc_pub.len() as u64).to_le_bytes());
        for pt in &self.gamma_abc_pub {
            pt.serialize_compressed(&mut buf).unwrap();
        }
        h_slot_g1.serialize_compressed(&mut buf).unwrap();
        buf.extend_from_slice(&(g_slot.len() as u64).to_le_bytes());
        for pt in g_slot {
            pt.serialize_compressed(&mut buf).unwrap();
        }
        h.update(&buf);
        *h.finalize().as_bytes()
    }
}

fn sample_nonzero_fr<R: RngCore + CryptoRng>(rng: &mut R) -> Fr {
    loop {
        let x = Fr::rand(rng);
        if !x.is_zero() {
            return x;
        }
    }
}

fn crs_cache_path(params_fp: &[u8; 32], kdf_mode: ZkPoceKdfMode) -> Option<PathBuf> {
    let dir = std::env::var_os("PRAXIS_CRS_CACHE_DIR")?;
    if dir.is_empty() {
        return None;
    }
    let mut path = PathBuf::from(dir);
    path.push(format!(
        "zkpoce_crs_{}_{}.bin",
        kdf_mode.tag(),
        encode_hex(params_fp)
    ));
    Some(path)
}

fn save_crs_to_disk(path: &std::path::Path, crs: &ZkPoceCrs) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("CRS cache mkdir failed: {e}"))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let mut f =
        std::fs::File::create(&tmp).map_err(|e| format!("CRS cache file create failed: {e}"))?;
    let io_err = |e: std::io::Error| format!("CRS cache write failed: {e}");
    let ser_err = |e: ark_serialize::SerializationError| format!("CRS cache serialize failed: {e}");
    f.write_all(CRS_CACHE_MAGIC).map_err(io_err)?;
    f.write_all(&CRS_CACHE_VERSION.to_le_bytes())
        .map_err(io_err)?;
    f.write_all(&crs.params_fp).map_err(io_err)?;
    f.write_all(&[crs.kdf_mode.as_u8()]).map_err(io_err)?;
    f.write_all(&(crs.num_constraints as u64).to_le_bytes())
        .map_err(io_err)?;
    f.write_all(&(crs.num_public_inputs as u64).to_le_bytes())
        .map_err(io_err)?;
    f.write_all(&crs.vk_digest).map_err(io_err)?;
    crs.pk.serialize_uncompressed(&mut f).map_err(ser_err)?;
    crs.vk
        .gamma_slot_g2
        .serialize_uncompressed(&mut f)
        .map_err(ser_err)?;
    crs.vk
        .eta_gamma_slot_g2
        .serialize_uncompressed(&mut f)
        .map_err(ser_err)?;
    crs.h_slot_g1
        .serialize_uncompressed(&mut f)
        .map_err(ser_err)?;
    f.write_all(&(crs.g_slot.len() as u32).to_le_bytes())
        .map_err(io_err)?;
    for pt in &crs.g_slot {
        pt.serialize_uncompressed(&mut f).map_err(ser_err)?;
    }
    f.flush().map_err(io_err)?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(|e| format!("CRS cache rename failed: {e}"))?;
    Ok(())
}

fn try_load_crs_from_disk(
    path: &std::path::Path,
    params: &Params,
    expected_fp: &[u8; 32],
    kdf_mode: ZkPoceKdfMode,
) -> Option<Arc<ZkPoceCrs>> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).ok()?;
    if &magic != CRS_CACHE_MAGIC {
        return None;
    }
    let mut u32_buf = [0u8; 4];
    f.read_exact(&mut u32_buf).ok()?;
    if u32::from_le_bytes(u32_buf) != CRS_CACHE_VERSION {
        return None;
    }
    let mut fp = [0u8; 32];
    f.read_exact(&mut fp).ok()?;
    if &fp != expected_fp {
        return None;
    }
    let mut mode_byte = [0u8; 1];
    f.read_exact(&mut mode_byte).ok()?;
    if mode_byte[0] != kdf_mode.as_u8() {
        return None;
    }
    let mut u64_buf = [0u8; 8];
    f.read_exact(&mut u64_buf).ok()?;
    let num_constraints = u64::from_le_bytes(u64_buf) as usize;
    f.read_exact(&mut u64_buf).ok()?;
    let num_public_inputs = u64::from_le_bytes(u64_buf) as usize;
    let mut vk_digest = [0u8; 32];
    f.read_exact(&mut vk_digest).ok()?;

    let pk = ProvingKey::<Bn254>::deserialize_uncompressed_unchecked(&mut f).ok()?;
    let gamma_slot_g2 = G2Affine::deserialize_uncompressed(&mut f).ok()?;
    let eta_gamma_slot_g2 = G2Affine::deserialize_uncompressed(&mut f).ok()?;
    let h_slot_g1 = G1Affine::deserialize_uncompressed(&mut f).ok()?;
    f.read_exact(&mut u32_buf).ok()?;
    let g_slot_len = u32::from_le_bytes(u32_buf) as usize;
    if g_slot_len != SLOT_LEN {
        return None;
    }
    let mut g_slot = Vec::with_capacity(g_slot_len);
    for _ in 0..g_slot_len {
        g_slot.push(G1Affine::deserialize_uncompressed(&mut f).ok()?);
    }

    let lego_vk = ZkPoceVerifyingKey {
        alpha_g1: pk.vk.alpha_g1,
        beta_g2: pk.vk.beta_g2,
        gamma_g2: pk.vk.gamma_g2,
        delta_g2: pk.vk.delta_g2,
        gamma_abc_pub: pk.vk.gamma_abc_g1.clone(),
        gamma_slot_g2,
        eta_gamma_slot_g2,
    };
    if lego_vk.digest(&h_slot_g1, &g_slot) != vk_digest {
        return None;
    }

    let pts = RowPoints::construct_bn254(params).ok()?;
    let qap = Arc::new(SparseQap::new(params, pts).ok()?);
    let beta = params.beta_fr().ok()?;
    Some(Arc::new(ZkPoceCrs {
        params_fp: fp,
        kdf_mode,
        pk,
        vk: lego_vk,
        vk_digest,
        g_slot,
        h_slot_g1,
        qap,
        beta,
        num_constraints,
        num_public_inputs,
    }))
}

fn build_zkpoce_crs_for_mode(
    params: &Params,
    kdf_mode: ZkPoceKdfMode,
) -> Result<Arc<ZkPoceCrs>, String> {
    validate_arch_a_praxis_params(params)?;
    let params_fp = params_fingerprint(params);
    if let Some(cache_path) = crs_cache_path(&params_fp, kdf_mode)
        && let Some(loaded) = try_load_crs_from_disk(&cache_path, params, &params_fp, kdf_mode)
    {
        return Ok(loaded);
    }

    let pts = RowPoints::construct_bn254(params).map_err(|e| format!("RowPoints failed: {e}"))?;
    let qap = Arc::new(SparseQap::new(params, pts).map_err(|e| format!("SparseQap failed: {e}"))?);
    let beta = params.beta_fr().map_err(|e| format!("invalid beta: {e}"))?;

    let d_tail = params.n.saturating_sub(params.ring_d);
    let num_public_inputs = 8 + 2 * d_tail; // rho_1, rho_2, 2*d_tail, cm_lo, cm_hi, b_g1, delta_const, m_c0, m_c1
    let pub_len = 1 + num_public_inputs;

    let setup_circuit = ZkPoceCircuit::empty_for_setup(params, Arc::clone(&qap), beta, kdf_mode);

    // Measure constraint count once
    let cs = ConstraintSystem::<Fr>::new_ref();
    cs.set_mode(ark_relations::r1cs::SynthesisMode::Setup);
    cs.set_optimization_goal(OptimizationGoal::Constraints);
    setup_circuit
        .clone()
        .generate_constraints(cs.clone())
        .map_err(|e| format!("setup constraint synthesis failed: {e:?}"))?;
    cs.finalize();
    let num_constraints = cs.num_constraints();
    drop(cs);

    let mut h = blake3::Hasher::new();
    h.update(CRS_DOMAIN);
    h.update(&params_fp);
    if kdf_mode != ZkPoceKdfMode::Blake3V1 {
        h.update(&[kdf_mode.as_u8()]);
    }
    let mut rng = StdRng::from_seed(*h.finalize().as_bytes());

    let (mut pk, vk) = Groth16::<Bn254>::circuit_specific_setup(setup_circuit, &mut rng)
        .map_err(|e| format!("Groth16 circuit_specific_setup failed: {e:?}"))?;

    if vk.gamma_abc_g1.len() != pub_len + SLOT_LEN {
        return Err(format!(
            "unexpected gamma_abc_g1 len {} != {}",
            vk.gamma_abc_g1.len(),
            pub_len + SLOT_LEN
        ));
    }

    let gamma_slot_ratio = sample_nonzero_fr(&mut rng);
    let eta_slot = sample_nonzero_fr(&mut rng);

    let gamma_abc_pub = vk.gamma_abc_g1[..pub_len].to_vec();
    let g_slot_proj: Vec<G1Projective> = vk.gamma_abc_g1[pub_len..pub_len + SLOT_LEN]
        .par_iter()
        .map(|pt| pt.into_group() * gamma_slot_ratio)
        .collect();
    let g_slot = G1Projective::normalize_batch(&g_slot_proj);
    let h_slot_g1 = (G1Projective::from(G1Affine::generator()) * eta_slot).into_affine();

    let gamma_slot_inv = gamma_slot_ratio
        .inverse()
        .ok_or("gamma_slot_ratio inverse failed")?;
    let gamma_slot_g2 = (vk.gamma_g2.into_group() * gamma_slot_inv).into_affine();
    let eta_gamma_slot_g2 = (gamma_slot_g2.into_group() * eta_slot).into_affine();

    pk.vk.gamma_abc_g1 = gamma_abc_pub.clone();
    let lego_vk = ZkPoceVerifyingKey {
        alpha_g1: vk.alpha_g1,
        beta_g2: vk.beta_g2,
        gamma_g2: vk.gamma_g2,
        delta_g2: vk.delta_g2,
        gamma_abc_pub,
        gamma_slot_g2,
        eta_gamma_slot_g2,
    };
    let vk_digest = lego_vk.digest(&h_slot_g1, &g_slot);

    let built = Arc::new(ZkPoceCrs {
        params_fp,
        kdf_mode,
        pk,
        vk: lego_vk,
        vk_digest,
        g_slot,
        h_slot_g1,
        qap,
        beta,
        num_constraints,
        num_public_inputs,
    });
    if let Some(cache_path) = crs_cache_path(&params_fp, kdf_mode) {
        let _ = save_crs_to_disk(&cache_path, &built);
    }
    Ok(built)
}

fn get_or_init_crs_for_mode(
    params: &Params,
    kdf_mode: ZkPoceKdfMode,
) -> Result<Arc<ZkPoceCrs>, String> {
    static CRS_CACHE: OnceLock<Mutex<Vec<Arc<ZkPoceCrs>>>> = OnceLock::new();
    let fp = params_fingerprint(params);
    let cache = CRS_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let guard = cache.lock().map_err(|_| "CRS cache lock poisoned")?;
        if let Some(found) = guard
            .iter()
            .find(|c| c.params_fp == fp && c.kdf_mode == kdf_mode)
        {
            return Ok(Arc::clone(found));
        }
    }
    let built = build_zkpoce_crs_for_mode(params, kdf_mode)?;
    let mut guard = cache.lock().map_err(|_| "CRS cache lock poisoned")?;
    if let Some(found) = guard
        .iter()
        .find(|c| c.params_fp == fp && c.kdf_mode == kdf_mode)
    {
        return Ok(Arc::clone(found));
    }
    guard.push(Arc::clone(&built));
    Ok(built)
}

fn get_or_init_crs(params: &Params) -> Result<Arc<ZkPoceCrs>, String> {
    get_or_init_crs_for_mode(params, ZkPoceKdfMode::Blake3V1)
}

/// Summary of the deterministic per-`Params` `LegoGroth16` CRS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZkPoceCrsSummary {
    pub params_fingerprint_hex: String,
    pub vk_digest_hex: String,
    pub num_constraints: usize,
    pub num_public_inputs: usize,
    pub num_slot_vars: usize,
}

/// Initialize (or retrieve from cache) the canonical `LegoGroth16` CRS for `params` (`Blake3V1`).
pub fn setup_zkpoce_params(params: &Params) -> Result<ZkPoceCrsSummary, String> {
    setup_zkpoce_params_with_kdf(params, ZkPoceKdfMode::Blake3V1)
}

/// Initialize (or retrieve from cache) the canonical `LegoGroth16` CRS for `params` and `kdf_mode`.
pub fn setup_zkpoce_params_with_kdf(
    params: &Params,
    kdf_mode: ZkPoceKdfMode,
) -> Result<ZkPoceCrsSummary, String> {
    let crs = get_or_init_crs_for_mode(params, kdf_mode)?;
    Ok(ZkPoceCrsSummary {
        params_fingerprint_hex: encode_hex(&crs.params_fp),
        vk_digest_hex: encode_hex(&crs.vk_digest),
        num_constraints: crs.num_constraints,
        num_public_inputs: crs.num_public_inputs,
        num_slot_vars: SLOT_LEN,
    })
}

// ---------------------------------------------------------------------------
// Proof, Sigma & ZVP2 Bundle Data Structures & Wire Format
// ---------------------------------------------------------------------------

/// Simultaneous 16-limb cross-group Sigma proof linking `Comm_slot`, `r_slot_pt`,
/// `C_1`, `C_2`, `CT.gt`, and `R = r_sample * G_adaptor`.
#[derive(Clone, Debug)]
pub struct ZkPoceSigmaProof {
    pub a_slot: G1Affine,
    pub a_rslot: G1Affine,
    pub a_1: G1Affine,
    pub a_2: G2Affine,
    pub a_t: PairingOutput<Bn254>,
    pub a_y_bytes: Vec<u8>,
    pub z_e1: Fr,
    pub z_e2: Fr,
    pub z_ak: Fr,
    pub z_rslot: Fr,
    pub z_si: [[u8; 32]; 16],
}

/// Full zero-gap `zk-PoCE` proof (`LegoGroth16` + `Comm_slot` + cross-group Sigma).
#[derive(Clone, Debug)]
pub struct ZkPoceProof {
    pub groth16_proof: Proof<Bn254>,
    pub comm_slot: G1Affine,
    pub r_slot_pt: G1Affine,
    pub sigma: ZkPoceSigmaProof,
}

impl ZkPoceProof {
    fn write_bytes<W: Write>(&self, w: &mut W) -> Result<(), String> {
        let ser_err = |e: ark_serialize::SerializationError| format!("proof serialize failed: {e}");
        let io_err = |e: std::io::Error| format!("proof write failed: {e}");
        self.groth16_proof
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.comm_slot
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.r_slot_pt
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .a_slot
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .a_rslot
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .a_1
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .a_2
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .a_t
            .0
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        w.write_all(&(self.sigma.a_y_bytes.len() as u32).to_le_bytes())
            .map_err(io_err)?;
        w.write_all(&self.sigma.a_y_bytes).map_err(io_err)?;
        self.sigma
            .z_e1
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .z_e2
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .z_ak
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        self.sigma
            .z_rslot
            .serialize_compressed(&mut *w)
            .map_err(ser_err)?;
        for z in &self.sigma.z_si {
            w.write_all(z).map_err(io_err)?;
        }
        Ok(())
    }

    fn read_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cur = Cursor::new(bytes);
        let de_err =
            |e: ark_serialize::SerializationError| format!("proof deserialize failed: {e}");
        let io_err = |e: std::io::Error| format!("proof read failed: {e}");

        let groth16_proof = Proof::<Bn254>::deserialize_compressed(&mut cur).map_err(de_err)?;
        let comm_slot = G1Affine::deserialize_compressed(&mut cur).map_err(de_err)?;
        let r_slot_pt = G1Affine::deserialize_compressed(&mut cur).map_err(de_err)?;
        let a_slot = G1Affine::deserialize_compressed(&mut cur).map_err(de_err)?;
        let a_rslot = G1Affine::deserialize_compressed(&mut cur).map_err(de_err)?;
        let a_1 = G1Affine::deserialize_compressed(&mut cur).map_err(de_err)?;
        let a_2 = G2Affine::deserialize_compressed(&mut cur).map_err(de_err)?;
        let a_t_fq12 = Fq12::deserialize_compressed(&mut cur).map_err(de_err)?;
        if a_t_fq12.is_zero() || a_t_fq12.pow(Fr::MODULUS) != Fq12::one() {
            return Err("Sigma A_T is not in prime-order r subgroup".into());
        }
        let a_t = PairingOutput::<Bn254>(a_t_fq12);

        let mut ay_len_b = [0u8; 4];
        cur.read_exact(&mut ay_len_b).map_err(io_err)?;
        let ay_len = u32::from_le_bytes(ay_len_b) as usize;
        if ay_len == 0 || ay_len > 128 {
            return Err(format!("invalid Sigma A_Y byte len {ay_len}"));
        }
        let mut a_y_bytes = vec![0u8; ay_len];
        cur.read_exact(&mut a_y_bytes).map_err(io_err)?;

        let z_e1 = Fr::deserialize_compressed(&mut cur).map_err(de_err)?;
        let z_e2 = Fr::deserialize_compressed(&mut cur).map_err(de_err)?;
        let z_ak = Fr::deserialize_compressed(&mut cur).map_err(de_err)?;
        let z_rslot = Fr::deserialize_compressed(&mut cur).map_err(de_err)?;
        let mut z_si = [[0u8; 32]; 16];
        for slot in &mut z_si {
            cur.read_exact(slot).map_err(io_err)?;
        }
        if cur.position() as usize != bytes.len() {
            return Err("trailing bytes in ZkPoceProof".into());
        }

        Ok(Self {
            groth16_proof,
            comm_slot,
            r_slot_pt,
            sigma: ZkPoceSigmaProof {
                a_slot,
                a_rslot,
                a_1,
                a_2,
                a_t,
                a_y_bytes,
                z_e1,
                z_e2,
                z_ak,
                z_rslot,
                z_si,
            },
        })
    }
}

/// JSON header of a `ZVP2` v1 single-ciphertext `zk-PoCE` bundle.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkPoceBundleHeader {
    pub kind: String,
    pub manifest: ArchAPairingManifest,
    pub adaptor_curve: AdaptorCurveId,
    #[serde(default)]
    pub kdf_mode: ZkPoceKdfMode,
    pub adaptor_pub_y_hex: String,
    pub d_offset_hex: String,
    pub vk_digest_hex: String,
    pub proof_len: u64,
    pub ct_len: u64,
}

/// In-memory or parsed single-ciphertext `zk-PoCE` bundle (`ZVP2` v1).
#[derive(Clone, Debug)]
pub struct ZkPoceBundle {
    pub header: ZkPoceBundleHeader,
    pub proof: ZkPoceProof,
    pub ciphertext: Vec<u8>,
}

/// Verification report returned to the buyer before paying.
#[derive(Clone, Debug)]
pub struct ZkPoceVerificationReport {
    pub adaptor_curve: AdaptorCurveId,
    pub adaptor_pub_y_hex: String,
    pub vk_digest_hex: String,
    pub rlc_digest_hex: String,
    pub wire_bytes: usize,
    pub ct_bytes: usize,
    pub num_g1: usize,
    pub num_g2: usize,
    pub soundness_bits: f64,
}

/// Benchmark comparison report (`k`-round Cut-and-Choose `ZVWE` vs `k = 1` `ZVP2`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkPoceBenchmarkReport {
    pub cut_and_choose_rounds: usize,
    pub zvwe_wire_bytes: usize,
    pub zvp2_wire_bytes: usize,
    pub wire_compression_ratio: f64,
    pub zvp2_lock_ms: f64,
    pub zvp2_verify_ms: f64,
    pub zvp2_claim_ms: f64,
    pub zvwe_lock_ms: f64,
    pub zvwe_verify_ms: f64,
    pub zvwe_claim_ms: f64,
    pub r1cs_constraints: usize,
}

fn manifest_public_scalars(manifest: &ArchAPairingManifest) -> Result<(Fr, Fr, Fr, Fr), String> {
    let b_g1 = fr_from_hex(&manifest.b_g1_hex)?;
    let delta_const = fr_from_hex(&manifest.delta_const_hex)?;
    if manifest.m_const_hex.len() != 2 {
        return Err(format!(
            "expected 2 m_const coords, got {}",
            manifest.m_const_hex.len()
        ));
    }
    let m_c0 = fr_from_hex(&manifest.m_const_hex[0])?;
    let m_c1 = fr_from_hex(&manifest.m_const_hex[1])?;
    if delta_const.is_zero() || m_c0.is_zero() || m_c1.is_zero() {
        return Err("Arch A manifest constants (delta_const, m_c0, m_c1) must be non-zero".into());
    }
    Ok((b_g1, delta_const, m_c0, m_c1))
}

fn cm_bytes_to_halves(cm: &[u8; 32]) -> (Fr, Fr) {
    let lo = u128::from_le_bytes(cm[0..16].try_into().unwrap());
    let hi = u128::from_le_bytes(cm[16..32].try_into().unwrap());
    (Fr::from(lo), Fr::from(hi))
}

struct SigmaChallengeInput<'a> {
    rlc_digest: &'a [u8; 32],
    vk_digest: &'a [u8; 32],
    comm_slot: &'a G1Affine,
    r_slot_pt: &'a G1Affine,
    c_1: &'a G1Affine,
    c_2: &'a G2Affine,
    a_slot: &'a G1Affine,
    a_rslot: &'a G1Affine,
    a_1: &'a G1Affine,
    a_2: &'a G2Affine,
    a_t: &'a PairingOutput<Bn254>,
    a_y_bytes: &'a [u8],
}

fn sigma_challenge(inp: SigmaChallengeInput<'_>) -> u128 {
    let mut h = blake3::Hasher::new();
    h.update(SIGMA_DOMAIN);
    h.update(inp.rlc_digest);
    h.update(inp.vk_digest);
    let mut buf = Vec::new();
    inp.comm_slot.serialize_compressed(&mut buf).unwrap();
    inp.r_slot_pt.serialize_compressed(&mut buf).unwrap();
    inp.c_1.serialize_compressed(&mut buf).unwrap();
    inp.c_2.serialize_compressed(&mut buf).unwrap();
    inp.a_slot.serialize_compressed(&mut buf).unwrap();
    inp.a_rslot.serialize_compressed(&mut buf).unwrap();
    inp.a_1.serialize_compressed(&mut buf).unwrap();
    inp.a_2.serialize_compressed(&mut buf).unwrap();
    inp.a_t.0.serialize_compressed(&mut buf).unwrap();
    h.update(&buf);
    h.update(&(inp.a_y_bytes.len() as u32).to_le_bytes());
    h.update(inp.a_y_bytes);
    let digest = *h.finalize().as_bytes();
    u128::from_le_bytes(digest[0..16].try_into().unwrap())
}

fn sample_u251_uniform<R: RngCore + CryptoRng>(rng: &mut R) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    rng.fill_bytes(&mut bytes);
    bytes[31] &= 0x07; // 251 bits: 8*31 + 3 = 251
    bytes
}

fn bytes_le_to_limbs_u256(b: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
        u64::from_le_bytes(b[16..24].try_into().unwrap()),
        u64::from_le_bytes(b[24..32].try_into().unwrap()),
    ]
}

fn add_u256_prod_le(a: &[u8; 32], c: u128, s: u16) -> Option<[u8; 32]> {
    let al = bytes_le_to_limbs_u256(a);
    let s128 = u128::from(s);
    let c_lo = c & 0xFFFF_FFFF_FFFF_FFFF;
    let c_hi = c >> 64;
    let prod_lo = c_lo * s128;
    let prod_hi = c_hi * s128 + (prod_lo >> 64);
    let bl = [prod_lo as u64, prod_hi as u64, (prod_hi >> 64) as u64, 0u64];
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let sum = (al[i] as u128) + (bl[i] as u128) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    if carry != 0 {
        return None;
    }
    let mut res = [0u8; 32];
    for i in 0..4 {
        res[8 * i..8 * (i + 1)].copy_from_slice(&out[i].to_le_bytes());
    }
    Some(res)
}

fn check_z_si_range(z_bytes: &[u8; 32]) -> bool {
    // Require 2^144 <= z_si < 2^251 (bytes[31] < 0x08 and at least one bit >= 144 set)
    check_z_si_in_u251_window(z_bytes)
}

fn check_z_si_in_u251_window(z_bytes: &[u8; 32]) -> bool {
    z_bytes[31] < 0x08 && z_bytes[18..32].iter().any(|&b| b != 0)
}

// ---------------------------------------------------------------------------
// Public Prover, Verifier, Claim, and Wire Serialization APIs
// ---------------------------------------------------------------------------

/// Create a `ZVP2` single-ciphertext `zk-PoCE` bundle for the default Zcash Pallas
/// (`SpendAuthG`) adaptor curve.
pub fn create_zkpoce_bundle<R: RngCore + CryptoRng>(
    manifest: &ArchAPairingManifest,
    adaptor_secret: pallas::Scalar,
    rng: &mut R,
) -> Result<ZkPoceBundle, String> {
    create_zkpoce_bundle_with_curve::<PallasSpendAuthCurve, R>(manifest, adaptor_secret, rng)
}

/// Create a `ZVP2` single-ciphertext `zk-PoCE` bundle for any [`AdaptorCurve`] backend
/// using the default `Blake3V1` KDF.
pub fn create_zkpoce_bundle_with_curve<C: AdaptorCurve, R: RngCore + CryptoRng>(
    manifest: &ArchAPairingManifest,
    adaptor_secret: C::Scalar,
    rng: &mut R,
) -> Result<ZkPoceBundle, String> {
    create_zkpoce_bundle_with_curve_and_kdf::<C, R>(
        manifest,
        adaptor_secret,
        ZkPoceKdfMode::Blake3V1,
        rng,
    )
}

/// Create a `ZVP2` single-ciphertext `zk-PoCE` bundle for any [`AdaptorCurve`] backend
/// and selectable [`ZkPoceKdfMode`] (`Blake3V1` or ~2x faster `PoseidonV2`).
pub fn create_zkpoce_bundle_with_curve_and_kdf<C: AdaptorCurve, R: RngCore + CryptoRng>(
    manifest: &ArchAPairingManifest,
    adaptor_secret: C::Scalar,
    kdf_mode: ZkPoceKdfMode,
    rng: &mut R,
) -> Result<ZkPoceBundle, String> {
    validate_arch_a_praxis_params(&manifest.praxis_params)?;
    let (b_g1, delta_const, m_c0, m_c1) = manifest_public_scalars(manifest)?;
    let adaptor_pub_y = C::generator_mul(&adaptor_secret);
    if C::is_identity(&adaptor_pub_y) {
        return Err("adaptor secret must produce non-identity adaptor key Y".into());
    }
    let adaptor_pub_y_bytes = C::serialize_point(&adaptor_pub_y)?;

    // Build public relation & sparse PP
    let (rel, _) = build_arch_a_pairing_relation(manifest, None)?;
    let crs = get_or_init_crs_for_mode(&manifest.praxis_params, kdf_mode)?;
    let pp = SparsePublicParams {
        params: manifest.praxis_params.clone(),
        relation: rel,
        qap: (*crs.qap).clone(),
        beta: crs.beta,
    };

    // Sample r_sample in [1, 2^254) such that R != O
    let (r_bytes, r_sample) = loop {
        let mut bytes = [0u8; 32];
        rng.fill_bytes(&mut bytes);
        bytes[31] &= 0x3f;
        if bytes.iter().all(|&b| b == 0) {
            continue;
        }
        if let Ok(rs) = C::scalar_from_le_bytes_254(&bytes) {
            let r_pt = C::generator_mul(&rs);
            if !C::is_identity(&r_pt) {
                break (bytes, rs);
            }
        }
    };
    let d_offset = C::scalar_sub(&adaptor_secret, &r_sample);
    let d_offset_bytes = C::scalar_to_le_bytes(&d_offset);

    let mut form_seed: Seed = [0u8; 32];
    rng.fill_bytes(&mut form_seed);
    let coins = Coins::sample_valid_sparse(&pp, rng);

    // 1. Stream canonical ZCPX v1 ciphertext using selected KDF
    let mut ct_bytes = Vec::with_capacity(wire_byte_len(&pp.params));
    match kdf_mode {
        ZkPoceKdfMode::Blake3V1 => encrypt_streaming_bn254_with_coins(
            &mut ct_bytes,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &r_bytes,
            form_seed,
            &coins,
        ),
        ZkPoceKdfMode::PoseidonV2 => encrypt_streaming_bn254_with_coins(
            &mut ct_bytes,
            &pp,
            &Blake3FormOracle,
            &PoseidonKdf,
            &r_bytes,
            form_seed,
            &coins,
        ),
    }
    .map_err(|e| format!("ZCPX streaming encrypt failed: {e}"))?;

    // 2. Derive RLC challenges via streaming BLAKE3 (prover fast-path: skips redundant
    //    G1/G2 deserialization and Pippenger MSMs since C_1 = enc1(e_1) and C_2 = enc2(e_2))
    let manifest_bytes =
        serde_json::to_vec(manifest).map_err(|e| format!("manifest serialize failed: {e}"))?;
    let rlc_hdr = parse_and_hash_zcpx_v1_rlc(
        &pp.params,
        &manifest_bytes,
        C::CURVE_ID,
        &adaptor_pub_y_bytes,
        &d_offset_bytes,
        &ct_bytes,
    )?;

    // 3. Compute exact factored exponents & committed-slot values
    let exp =
        compute_factored_exponents_native(&pp, &coins, &form_seed, rlc_hdr.rho_1, rlc_hdr.rho_2)?;
    let rlc = RlcFoldResult {
        rho_1: rlc_hdr.rho_1,
        rho_2: rlc_hdr.rho_2,
        c_1: Bn254Groups::enc1(exp.e_1).into_affine(),
        c_2: Bn254Groups::enc2(exp.e_2).into_affine(),
        ct_gt: rlc_hdr.ct_gt,
        seed: rlc_hdr.seed,
        cm: rlc_hdr.cm,
        rlc_digest: rlc_hdr.rlc_digest,
        num_g1: rlc_hdr.num_g1,
        num_g2: rlc_hdr.num_g2,
    };

    let m_cols = pp.params.n_vars + 1;
    let ones_vec = vec![Fr::one(); m_cols];
    let mut rho2_vec = Vec::with_capacity(m_cols);
    let mut r2_cur = Fr::one();
    for _ in 0..m_cols {
        rho2_vec.push(r2_cur);
        r2_cur *= rlc.rho_2;
    }
    let (z_1_all, z_rho2_all) = rayon::join(
        || Blake3FormOracle.eval_z(&pp.params, &form_seed, &ones_vec),
        || Blake3FormOracle.eval_z(&pp.params, &form_seed, &rho2_vec),
    );
    let z_1_tail = z_1_all[pp.params.ring_d..].to_vec();
    let z_rho2_tail = z_rho2_all[pp.params.ring_d..].to_vec();
    let (cm_lo, cm_hi) = cm_bytes_to_halves(&rlc.cm);

    let mut s_u16 = [0u16; 16];
    for (i, slot) in s_u16.iter_mut().enumerate() {
        *slot = u16::from_le_bytes([r_bytes[2 * i], r_bytes[2 * i + 1]]);
    }
    let mut slot_vals = [Fr::zero(); SLOT_LEN];
    slot_vals[0] = exp.e_1;
    slot_vals[1] = exp.e_2;
    slot_vals[2] = exp.alpha_kappa;
    for i in 0..16 {
        slot_vals[3 + i] = Fr::from(u64::from(s_u16[i]));
    }

    // 4. Commit to slot & generate LegoGroth16 proof
    let r_slot = sample_nonzero_fr(rng);
    let mut comm_slot_proj = crs.h_slot_g1.into_group() * r_slot;
    for (val, base) in slot_vals.iter().zip(crs.g_slot.iter()) {
        comm_slot_proj += base.mul_bigint(val.into_bigint());
    }
    let comm_slot = comm_slot_proj.into_affine();
    let r_slot_pt = (G1Affine::generator().into_group() * r_slot).into_affine();

    let circuit = ZkPoceCircuit {
        params: pp.params.clone(),
        qap: Arc::clone(&crs.qap),
        beta: crs.beta,
        kdf_mode,
        witness: Some(ZkPoceCircuitWitness {
            rho_1: rlc.rho_1,
            rho_2: rlc.rho_2,
            z_1_tail,
            z_rho2_tail,
            cm_lo,
            cm_hi,
            b_g1,
            delta_const,
            m_c0,
            m_c1,
            slot_vals,
            coins,
        }),
    };
    let cs = ConstraintSystem::<Fr>::new_ref();
    cs.set_optimization_goal(OptimizationGoal::Constraints);
    circuit
        .generate_constraints(cs.clone())
        .map_err(|e| format!("prover synthesis failed: {e:?}"))?;
    cs.finalize();
    if !cs
        .is_satisfied()
        .map_err(|e| format!("satisfaction check failed: {e:?}"))?
    {
        return Err("zk-PoCE R1CS circuit unsatisfied for honest witness".into());
    }
    let matrices = cs.to_matrices().ok_or("cs.to_matrices() returned None")?;
    let full_assignment = {
        let borrowed = cs.borrow().unwrap();
        let mut full = Vec::with_capacity(
            borrowed.instance_assignment.len() + borrowed.witness_assignment.len(),
        );
        full.extend_from_slice(&borrowed.instance_assignment);
        full.extend_from_slice(&borrowed.witness_assignment);
        full
    };
    drop(cs);

    let g16_r = Fr::rand(rng);
    let g16_s = Fr::rand(rng);
    let groth16_proof = Groth16::<Bn254>::create_proof_with_reduction_and_matrices(
        &crs.pk,
        g16_r,
        g16_s,
        &matrices,
        matrices.num_instance_variables,
        matrices.num_constraints,
        &full_assignment,
    )
    .map_err(|e| format!("LegoGroth16 prove failed: {e:?}"))?;

    // 5. Simultaneous 16-limb Cross-Group Sigma Proof (with statistical ZK rejection sampling)
    let sigma = loop {
        let k_e1 = Fr::rand(rng);
        let k_e2 = Fr::rand(rng);
        let k_ak = Fr::rand(rng);
        let k_rslot = Fr::rand(rng);
        let mut k_si_bytes = [[0u8; 32]; 16];
        for slot in &mut k_si_bytes {
            *slot = sample_u251_uniform(rng);
        }

        let mut a_slot_proj = crs.h_slot_g1.into_group() * k_rslot
            + crs.g_slot[0].mul_bigint(k_e1.into_bigint())
            + crs.g_slot[1].mul_bigint(k_e2.into_bigint())
            + crs.g_slot[2].mul_bigint(k_ak.into_bigint());
        for (i, k_bytes) in k_si_bytes.iter().enumerate() {
            let k_fr = Fr::from_le_bytes_mod_order(k_bytes);
            a_slot_proj += crs.g_slot[3 + i].mul_bigint(k_fr.into_bigint());
        }
        let a_slot = a_slot_proj.into_affine();
        let a_rslot = (G1Affine::generator().into_group() * k_rslot).into_affine();
        let a_1 = (G1Affine::generator().into_group() * k_e1).into_affine();
        let a_2 = (G2Affine::generator().into_group() * k_e2).into_affine();
        let a_t = praxis_core::Bn254Groups::enc_t(k_ak);
        let a_y = C::limbs_16bit_to_point(&k_si_bytes)?;
        if C::is_identity(&a_y) {
            continue;
        }
        let a_y_bytes = C::serialize_point(&a_y)?;

        let c = sigma_challenge(SigmaChallengeInput {
            rlc_digest: &rlc.rlc_digest,
            vk_digest: &crs.vk_digest,
            comm_slot: &comm_slot,
            r_slot_pt: &r_slot_pt,
            c_1: &rlc.c_1,
            c_2: &rlc.c_2,
            a_slot: &a_slot,
            a_rslot: &a_rslot,
            a_1: &a_1,
            a_2: &a_2,
            a_t: &a_t,
            a_y_bytes: &a_y_bytes,
        });
        if c == 0 {
            continue;
        }
        let c_fr = Fr::from(c);

        let mut z_si = [[0u8; 32]; 16];
        let mut reject = false;
        for i in 0..16 {
            let Some(sum) = add_u256_prod_le(&k_si_bytes[i], c, s_u16[i]) else {
                reject = true;
                break;
            };
            if !check_z_si_in_u251_window(&sum) {
                reject = true;
                break;
            }
            z_si[i] = sum;
        }
        if reject {
            continue;
        }

        break ZkPoceSigmaProof {
            a_slot,
            a_rslot,
            a_1,
            a_2,
            a_t,
            a_y_bytes,
            z_e1: k_e1 + c_fr * exp.e_1,
            z_e2: k_e2 + c_fr * exp.e_2,
            z_ak: k_ak + c_fr * exp.alpha_kappa,
            z_rslot: k_rslot + c_fr * r_slot,
            z_si,
        };
    };

    let proof = ZkPoceProof {
        groth16_proof,
        comm_slot,
        r_slot_pt,
        sigma,
    };
    let mut proof_buf = Vec::new();
    proof.write_bytes(&mut proof_buf)?;

    Ok(ZkPoceBundle {
        header: ZkPoceBundleHeader {
            kind: ZK_POCE_BUNDLE_KIND.into(),
            manifest: manifest.clone(),
            adaptor_curve: C::CURVE_ID,
            kdf_mode,
            adaptor_pub_y_hex: encode_hex(&adaptor_pub_y_bytes),
            d_offset_hex: encode_hex(&d_offset_bytes),
            vk_digest_hex: encode_hex(&crs.vk_digest),
            proof_len: proof_buf.len() as u64,
            ct_len: ct_bytes.len() as u64,
        },
        proof,
        ciphertext: ct_bytes,
    })
}

/// Serialize a [`ZkPoceBundle`] into the binary `ZVP2` v1 wire format.
pub fn write_zkpoce_bundle<W: Write>(w: &mut W, bundle: &ZkPoceBundle) -> Result<(), String> {
    let mut proof_bytes = Vec::new();
    bundle.proof.write_bytes(&mut proof_bytes)?;
    if proof_bytes.len() as u64 != bundle.header.proof_len {
        return Err("ZkPoceBundle proof_len header mismatch".into());
    }
    if bundle.ciphertext.len() as u64 != bundle.header.ct_len {
        return Err("ZkPoceBundle ct_len header mismatch".into());
    }
    let header_bytes = serde_json::to_vec(&bundle.header)
        .map_err(|e| format!("ZVP2 header serialize failed: {e}"))?;
    let io_err = |e: std::io::Error| format!("ZVP2 write failed: {e}");
    w.write_all(ZVP2_MAGIC).map_err(io_err)?;
    w.write_all(&ZVP2_VERSION.to_le_bytes()).map_err(io_err)?;
    w.write_all(&(header_bytes.len() as u32).to_le_bytes())
        .map_err(io_err)?;
    w.write_all(&header_bytes).map_err(io_err)?;
    w.write_all(&(proof_bytes.len() as u32).to_le_bytes())
        .map_err(io_err)?;
    w.write_all(&proof_bytes).map_err(io_err)?;
    w.write_all(&(bundle.ciphertext.len() as u64).to_le_bytes())
        .map_err(io_err)?;
    w.write_all(&bundle.ciphertext).map_err(io_err)?;
    Ok(())
}

/// Deserialize a [`ZkPoceBundle`] from the binary `ZVP2` v1 wire format with bounded reads.
pub fn read_zkpoce_bundle<R: Read>(r: &mut R) -> Result<ZkPoceBundle, String> {
    let io_err = |e: std::io::Error| format!("ZVP2 read failed: {e}");
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if &magic != ZVP2_MAGIC {
        return Err(format!("invalid ZVP2 magic: {magic:?}"));
    }
    let mut ver_bytes = [0u8; 4];
    r.read_exact(&mut ver_bytes).map_err(io_err)?;
    let ver = u32::from_le_bytes(ver_bytes);
    if ver != ZVP2_VERSION {
        return Err(format!("unsupported ZVP2 version {ver}"));
    }

    let mut hlen_bytes = [0u8; 4];
    r.read_exact(&mut hlen_bytes).map_err(io_err)?;
    let hlen = u64::from(u32::from_le_bytes(hlen_bytes));
    let header_bytes = read_bounded_exact(r, hlen, MAX_ZVP2_HEADER_BYTES, "header")?;
    let header: ZkPoceBundleHeader = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("ZVP2 header deserialize failed: {e}"))?;
    validate_arch_a_praxis_params(&header.manifest.praxis_params)?;

    let mut plen_bytes = [0u8; 4];
    r.read_exact(&mut plen_bytes).map_err(io_err)?;
    let plen = u64::from(u32::from_le_bytes(plen_bytes));
    if plen != header.proof_len {
        return Err(format!(
            "ZVP2 proof length mismatch: header {} vs stream {plen}",
            header.proof_len
        ));
    }
    let proof_bytes = read_bounded_exact(r, plen, MAX_ZVP2_PROOF_BYTES, "proof")?;
    let proof = ZkPoceProof::read_bytes(&proof_bytes)?;

    let mut clen_bytes = [0u8; 8];
    r.read_exact(&mut clen_bytes).map_err(io_err)?;
    let clen = u64::from_le_bytes(clen_bytes);
    if clen != header.ct_len {
        return Err(format!(
            "ZVP2 ciphertext length mismatch: header {} vs stream {clen}",
            header.ct_len
        ));
    }
    let expected_ct_len = wire_byte_len(&header.manifest.praxis_params) as u64;
    if clen != expected_ct_len {
        return Err(format!(
            "ZVP2 ciphertext length {clen} != wire_byte_len {expected_ct_len}"
        ));
    }
    let ciphertext = read_bounded_exact(r, clen, MAX_ZVP2_CT_BYTES, "ciphertext")?;

    Ok(ZkPoceBundle {
        header,
        proof,
        ciphertext,
    })
}

/// Verify a `ZVP2` bundle on the default Pallas (`SpendAuthG`) adaptor curve before paying.
pub fn verify_zkpoce_bundle(
    bundle: &ZkPoceBundle,
    expected_y_opt: Option<&pallas::Point>,
) -> Result<ZkPoceVerificationReport, String> {
    verify_zkpoce_bundle_with_curve::<PallasSpendAuthCurve>(bundle, expected_y_opt)
}

/// Verify a `ZVP2` bundle on any [`AdaptorCurve`] backend before paying.
pub fn verify_zkpoce_bundle_with_curve<C: AdaptorCurve>(
    bundle: &ZkPoceBundle,
    expected_y_opt: Option<&C::Point>,
) -> Result<ZkPoceVerificationReport, String> {
    let h = &bundle.header;
    if h.kind != ZK_POCE_BUNDLE_KIND {
        return Err(format!("unexpected ZVP2 bundle kind '{}'", h.kind));
    }
    if h.adaptor_curve != C::CURVE_ID {
        return Err(format!(
            "bundle adaptor curve {:?} != expected {:?}",
            h.adaptor_curve,
            C::CURVE_ID
        ));
    }
    validate_arch_a_praxis_params(&h.manifest.praxis_params)?;
    let (b_g1, delta_const, m_c0, m_c1) = manifest_public_scalars(&h.manifest)?;

    // Check Adaptor key Y and offset d
    let y_bytes = decode_hex_bytes(&h.adaptor_pub_y_hex, None)?;
    let y_pt = C::deserialize_point(&y_bytes)?;
    if let Some(exp_y) = expected_y_opt
        && &y_pt != exp_y
    {
        return Err("bundle adaptor key Y does not match expected counterparty key".into());
    }
    let d_offset_bytes = decode_hex_32(&h.d_offset_hex)?;
    let d_offset = C::scalar_from_le_bytes_strict(&d_offset_bytes)?;
    let r_pt = C::point_sub(&y_pt, &C::generator_mul(&d_offset));
    if C::is_identity(&r_pt) {
        return Err("implied R = Y - d * G_adaptor cannot be identity".into());
    }

    // Retrieve canonical pinned CRS for params & kdf_mode, rejecting foreign/tampered VK!
    let crs = get_or_init_crs_for_mode(&h.manifest.praxis_params, h.kdf_mode)?;
    let vk_digest_claimed = decode_hex_32(&h.vk_digest_hex)?;
    if vk_digest_claimed != crs.vk_digest {
        return Err("ZVP2 verifying key digest mismatch (untrusted or tampered VK)".into());
    }

    // Stream ZCPX v1 ciphertext through BLAKE3 RLC + Validate::Yes + Pippenger MSM
    let manifest_bytes =
        serde_json::to_vec(&h.manifest).map_err(|e| format!("manifest serialize failed: {e}"))?;
    let rlc = validate_and_fold_zcpx_v1(
        &h.manifest.praxis_params,
        &manifest_bytes,
        C::CURVE_ID,
        &y_bytes,
        &d_offset_bytes,
        &bundle.ciphertext,
    )?;

    // Validate proof points & Sigma range/equations
    let p = &bundle.proof;
    let sig = &p.sigma;
    if p.groth16_proof.a.check().is_err()
        || p.groth16_proof.b.check().is_err()
        || p.groth16_proof.c.check().is_err()
    {
        return Err("Groth16 proof point failed on-curve or subgroup check".into());
    }
    if p.comm_slot.is_zero() || p.r_slot_pt.is_zero() {
        return Err("LegoGroth16 slot commitment cannot be zero".into());
    }
    if p.comm_slot.check().is_err()
        || p.r_slot_pt.check().is_err()
        || sig.a_slot.check().is_err()
        || sig.a_rslot.check().is_err()
        || sig.a_1.check().is_err()
        || sig.a_2.check().is_err()
    {
        return Err("zk-PoCE proof point failed on-curve or subgroup check".into());
    }
    let a_y = C::deserialize_point(&sig.a_y_bytes)?;
    if sig.a_t.0.is_zero() || sig.a_t.0.pow(Fr::MODULUS) != Fq12::one() {
        return Err("Sigma A_T is not in prime-order r subgroup".into());
    }
    for (i, z_bytes) in sig.z_si.iter().enumerate() {
        if !check_z_si_range(z_bytes) {
            return Err(format!("Sigma z_si[{i}] outside [2^144, 2^252)"));
        }
    }

    let c = sigma_challenge(SigmaChallengeInput {
        rlc_digest: &rlc.rlc_digest,
        vk_digest: &crs.vk_digest,
        comm_slot: &p.comm_slot,
        r_slot_pt: &p.r_slot_pt,
        c_1: &rlc.c_1,
        c_2: &rlc.c_2,
        a_slot: &sig.a_slot,
        a_rslot: &sig.a_rslot,
        a_1: &sig.a_1,
        a_2: &sig.a_2,
        a_t: &sig.a_t,
        a_y_bytes: &sig.a_y_bytes,
    });
    if c == 0 {
        return Err("degenerate Sigma challenge c == 0".into());
    }
    let c_fr = Fr::from(c);

    // 1. Comm_slot Sigma opening
    let mut lhs_slot = crs.h_slot_g1.into_group() * sig.z_rslot
        + crs.g_slot[0].mul_bigint(sig.z_e1.into_bigint())
        + crs.g_slot[1].mul_bigint(sig.z_e2.into_bigint())
        + crs.g_slot[2].mul_bigint(sig.z_ak.into_bigint());
    for i in 0..16 {
        let z_fr = Fr::from_le_bytes_mod_order(&sig.z_si[i]);
        lhs_slot += crs.g_slot[3 + i].mul_bigint(z_fr.into_bigint());
    }
    let rhs_slot = sig.a_slot.into_group() + p.comm_slot.mul_bigint(c_fr.into_bigint());
    if lhs_slot.into_affine() != rhs_slot.into_affine() {
        return Err("Sigma Comm_slot opening check failed".into());
    }

    // 2. r_slot_pt = r_slot * G1
    let lhs_rslot = (G1Affine::generator().into_group() * sig.z_rslot).into_affine();
    let rhs_rslot =
        (sig.a_rslot.into_group() + p.r_slot_pt.mul_bigint(c_fr.into_bigint())).into_affine();
    if lhs_rslot != rhs_rslot {
        return Err("Sigma r_slot_pt check failed".into());
    }

    // 3. C_1 = e_1 * G1
    let lhs_1 = (G1Affine::generator().into_group() * sig.z_e1).into_affine();
    let rhs_1 = (sig.a_1.into_group() + rlc.c_1.mul_bigint(c_fr.into_bigint())).into_affine();
    if lhs_1 != rhs_1 {
        return Err("Sigma C_1 = e_1 * G1 check failed".into());
    }

    // 4. C_2 = e_2 * G2
    let lhs_2 = (G2Affine::generator().into_group() * sig.z_e2).into_affine();
    let rhs_2 = (sig.a_2.into_group() + rlc.c_2.mul_bigint(c_fr.into_bigint())).into_affine();
    if lhs_2 != rhs_2 {
        return Err("Sigma C_2 = e_2 * G2 check failed".into());
    }

    // 5. CT.gt = alpha_kappa * G_T
    let lhs_t = praxis_core::Bn254Groups::enc_t(sig.z_ak);
    let rhs_t = sig.a_t + rlc.ct_gt * c_fr;
    if lhs_t != rhs_t {
        return Err("Sigma CT.gt = alpha_kappa * G_T check failed".into());
    }

    // 6. R = r_sample * G_adaptor
    let lhs_y = C::limbs_16bit_to_point(&sig.z_si)?;
    let c_adaptor = C::scalar_from_u128(c);
    // Compute c * R by doubling/adding? Wait: C::generator_mul works on G, for arbitrary point R we only have point_add/sub;
    // Wait: let's add a point_mul helper or compute c * R via binary double-and-add on C::point_add!
    let mut c_r = None;
    let mut cur_r = r_pt;
    let mut rem = c;
    while rem > 0 {
        if rem & 1 == 1 {
            c_r = Some(match c_r {
                Some(acc) => C::point_add(&acc, &cur_r),
                None => cur_r.clone(),
            });
        }
        rem >>= 1;
        if rem > 0 {
            cur_r = C::point_add(&cur_r, &cur_r);
        }
    }
    let _ = c_adaptor;
    let rhs_y = C::point_add(&a_y, &c_r.expect("c != 0"));
    if lhs_y != rhs_y {
        return Err("Sigma R = r_sample * G_adaptor check failed".into());
    }

    // 7. Reconstruct public inputs & verify 6-pairing LegoGroth16 equation
    let m_cols = h.manifest.praxis_params.n_vars + 1;
    let ones_vec = vec![Fr::one(); m_cols];
    let mut rho2_vec = Vec::with_capacity(m_cols);
    let mut r2_cur = Fr::one();
    for _ in 0..m_cols {
        rho2_vec.push(r2_cur);
        r2_cur *= rlc.rho_2;
    }
    let (z_1_all, z_rho2_all) = rayon::join(
        || Blake3FormOracle.eval_z(&h.manifest.praxis_params, &rlc.seed, &ones_vec),
        || Blake3FormOracle.eval_z(&h.manifest.praxis_params, &rlc.seed, &rho2_vec),
    );
    let z_1_tail = &z_1_all[h.manifest.praxis_params.ring_d..];
    let z_rho2_tail = &z_rho2_all[h.manifest.praxis_params.ring_d..];
    let (cm_lo, cm_hi) = cm_bytes_to_halves(&rlc.cm);

    let mut public_inputs = Vec::with_capacity(crs.num_public_inputs);
    public_inputs.push(rlc.rho_1);
    public_inputs.push(rlc.rho_2);
    public_inputs.extend_from_slice(z_1_tail);
    public_inputs.extend_from_slice(z_rho2_tail);
    public_inputs.push(cm_lo);
    public_inputs.push(cm_hi);
    public_inputs.push(b_g1);
    public_inputs.push(delta_const);
    public_inputs.push(m_c0);
    public_inputs.push(m_c1);

    let mut ic_pub = crs.vk.gamma_abc_pub[0].into_group();
    for (val, base) in public_inputs
        .iter()
        .zip(crs.vk.gamma_abc_pub.iter().skip(1))
    {
        ic_pub += base.mul_bigint(val.into_bigint());
    }

    let neg_alpha = (-crs.vk.alpha_g1.into_group()).into_affine();
    let neg_ic_pub = (-ic_pub.into_affine().into_group()).into_affine();
    let neg_comm_slot = (-p.comm_slot.into_group()).into_affine();
    let neg_c = (-p.groth16_proof.c.into_group()).into_affine();

    let pairing_out = Bn254::multi_pairing(
        [
            p.groth16_proof.a,
            neg_alpha,
            neg_ic_pub,
            neg_comm_slot,
            p.r_slot_pt,
            neg_c,
        ],
        [
            p.groth16_proof.b,
            crs.vk.beta_g2,
            crs.vk.gamma_g2,
            crs.vk.gamma_slot_g2,
            crs.vk.eta_gamma_slot_g2,
            crs.vk.delta_g2,
        ],
    );
    if !pairing_out.is_zero() {
        return Err("LegoGroth16 6-pairing verification failed".into());
    }

    // Soundness: min(Sigma 128-bit, Groth16 BN254 ~100-128-bit, Schwartz-Zippel ~225-bit)
    Ok(ZkPoceVerificationReport {
        adaptor_curve: C::CURVE_ID,
        adaptor_pub_y_hex: h.adaptor_pub_y_hex.clone(),
        vk_digest_hex: h.vk_digest_hex.clone(),
        rlc_digest_hex: encode_hex(&rlc.rlc_digest),
        wire_bytes: h.proof_len as usize + h.ct_len as usize,
        ct_bytes: bundle.ciphertext.len(),
        num_g1: rlc.num_g1,
        num_g2: rlc.num_g2,
        soundness_bits: 128.0,
    })
}

/// Claim the Pallas (`SpendAuthG`) adaptor secret `s` from a verified `ZVP2` bundle using
/// a valid Architecture A pairing witness.
pub fn claim_zkpoce_adaptor_secret(
    bundle: &ZkPoceBundle,
    witness: &ArchAPairingWitness,
) -> Result<pallas::Scalar, String> {
    claim_zkpoce_adaptor_secret_with_curve::<PallasSpendAuthCurve>(bundle, witness)
}

/// Claim the [`AdaptorCurve`] adaptor secret `s` from a `ZVP2` bundle using a valid
/// Architecture A pairing witness, verifying `s * G_adaptor == Y`.
pub fn claim_zkpoce_adaptor_secret_with_curve<C: AdaptorCurve>(
    bundle: &ZkPoceBundle,
    witness: &ArchAPairingWitness,
) -> Result<C::Scalar, String> {
    let h = &bundle.header;
    if h.adaptor_curve != C::CURVE_ID {
        return Err(format!(
            "bundle adaptor curve {:?} != expected {:?}",
            h.adaptor_curve,
            C::CURVE_ID
        ));
    }
    validate_arch_a_praxis_params(&h.manifest.praxis_params)?;
    let y_bytes = decode_hex_bytes(&h.adaptor_pub_y_hex, None)?;
    let y_pt = C::deserialize_point(&y_bytes)?;
    let d_offset_bytes = decode_hex_32(&h.d_offset_hex)?;
    let d_offset = C::scalar_from_le_bytes_strict(&d_offset_bytes)?;

    let (rel, praxis_wit) = build_arch_a_pairing_relation(&h.manifest, Some(witness))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("pairing witness rejected by Architecture A Praxis relation".into());
    }

    let crs = get_or_init_crs_for_mode(&h.manifest.praxis_params, h.kdf_mode)?;
    let pp = SparsePublicParams {
        params: h.manifest.praxis_params.clone(),
        relation: rel,
        qap: (*crs.qap).clone(),
        beta: crs.beta,
    };

    let mut cur = Cursor::new(&bundle.ciphertext);
    let r_bytes = match h.kdf_mode {
        ZkPoceKdfMode::Blake3V1 => {
            decrypt_streaming_bn254(&mut cur, &pp, &Blake3FormOracle, &Blake3Kdf, &praxis_wit)
        }
        ZkPoceKdfMode::PoseidonV2 => {
            decrypt_streaming_bn254(&mut cur, &pp, &Blake3FormOracle, &PoseidonKdf, &praxis_wit)
        }
    }
    .map_err(|e| format!("ZCPX streaming decrypt failed: {e}"))?
    .ok_or_else(|| "ZCPX decrypt did not recover r_sample".to_string())?;

    let r_sample = C::scalar_from_le_bytes_254(&r_bytes)?;
    let s = C::scalar_add(&r_sample, &d_offset);
    if C::generator_mul(&s) != y_pt {
        return Err("recovered scalar s failed s * G_adaptor == Y".into());
    }
    Ok(s)
}
/// Maximum `k_total_cut_and_choose` rounds allowed in `zkpoce_benchmark_report` to prevent OOM.
pub const MAX_ZKPOCE_BENCHMARK_ROUNDS: usize = 256;

/// Constant-RAM streaming `ZVP2` verifier (`Read + Seek`) lifting `MAX_ZVP2_CT_BYTES`,
/// enabling `zk-PoCE` verification on multi-GiB `Params::main_bn254()` ciphertexts.
pub fn verify_zkpoce_stream_with_curve<C: AdaptorCurve, R: Read + Seek>(
    r: &mut R,
    expected_y_opt: Option<&C::Point>,
) -> Result<ZkPoceVerificationReport, String> {
    let io_err = |e: std::io::Error| format!("ZVP2 stream read failed: {e}");
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if &magic != ZVP2_MAGIC {
        return Err(format!("invalid ZVP2 magic: {magic:?}"));
    }
    let mut ver_bytes = [0u8; 4];
    r.read_exact(&mut ver_bytes).map_err(io_err)?;
    let ver = u32::from_le_bytes(ver_bytes);
    if ver != ZVP2_VERSION {
        return Err(format!("unsupported ZVP2 version {ver}"));
    }
    let mut hlen_bytes = [0u8; 4];
    r.read_exact(&mut hlen_bytes).map_err(io_err)?;
    let hlen = u64::from(u32::from_le_bytes(hlen_bytes));
    let header_bytes = read_bounded_exact(r, hlen, MAX_ZVP2_HEADER_BYTES, "header")?;
    let h: ZkPoceBundleHeader = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("ZVP2 header deserialize failed: {e}"))?;
    validate_arch_a_praxis_params(&h.manifest.praxis_params)?;

    let mut plen_bytes = [0u8; 4];
    r.read_exact(&mut plen_bytes).map_err(io_err)?;
    let plen = u64::from(u32::from_le_bytes(plen_bytes));
    if plen != h.proof_len {
        return Err(format!(
            "ZVP2 proof length mismatch: header {} vs stream {plen}",
            h.proof_len
        ));
    }
    let proof_bytes = read_bounded_exact(r, plen, MAX_ZVP2_PROOF_BYTES, "proof")?;
    let proof = ZkPoceProof::read_bytes(&proof_bytes)?;

    let mut clen_bytes = [0u8; 8];
    r.read_exact(&mut clen_bytes).map_err(io_err)?;
    let clen = u64::from_le_bytes(clen_bytes);
    let expected_ct_len = wire_byte_len(&h.manifest.praxis_params) as u64;
    if clen != h.ct_len || clen != expected_ct_len {
        return Err(format!(
            "ZVP2 ciphertext length mismatch: header {}, stream {clen}, expected {expected_ct_len}",
            h.ct_len
        ));
    }

    if h.kind != ZK_POCE_BUNDLE_KIND {
        return Err(format!("unexpected ZVP2 bundle kind '{}'", h.kind));
    }
    if h.adaptor_curve != C::CURVE_ID {
        return Err(format!(
            "bundle adaptor curve {:?} != expected {:?}",
            h.adaptor_curve,
            C::CURVE_ID
        ));
    }
    let (b_g1, delta_const, m_c0, m_c1) = manifest_public_scalars(&h.manifest)?;
    let y_bytes = decode_hex_bytes(&h.adaptor_pub_y_hex, None)?;
    let y_pt = C::deserialize_point(&y_bytes)?;
    if let Some(exp_y) = expected_y_opt
        && &y_pt != exp_y
    {
        return Err("bundle adaptor key Y does not match expected counterparty key".into());
    }
    let d_offset_bytes = decode_hex_32(&h.d_offset_hex)?;
    let d_offset = C::scalar_from_le_bytes_strict(&d_offset_bytes)?;
    let r_pt = C::point_sub(&y_pt, &C::generator_mul(&d_offset));
    if C::is_identity(&r_pt) {
        return Err("implied R = Y - d * G_adaptor cannot be identity".into());
    }

    let crs = get_or_init_crs_for_mode(&h.manifest.praxis_params, h.kdf_mode)?;
    let vk_digest_claimed = decode_hex_32(&h.vk_digest_hex)?;
    if vk_digest_claimed != crs.vk_digest {
        return Err("ZVP2 verifying key digest mismatch (untrusted or tampered VK)".into());
    }

    // Pass 1: stream ZCPX header + full body through BLAKE3 in 1 MiB chunks
    let ct_start = r.stream_position().map_err(io_err)?;
    let params = &h.manifest.praxis_params;
    let expected_fp = params_fingerprint(params);
    let manifest_bytes =
        serde_json::to_vec(&h.manifest).map_err(|e| format!("manifest serialize failed: {e}"))?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(RLC_DOMAIN);
    hasher.update(&expected_fp);
    hasher.update(&(manifest_bytes.len() as u64).to_le_bytes());
    hasher.update(&manifest_bytes);
    hasher.update(&[C::CURVE_ID.as_u8()]);
    hasher.update(&(y_bytes.len() as u64).to_le_bytes());
    hasher.update(&y_bytes);
    hasher.update(&(d_offset_bytes.len() as u64).to_le_bytes());
    hasher.update(&d_offset_bytes);

    let mut hdr_buf = [0u8; WIRE_HEADER_BYTES];
    r.read_exact(&mut hdr_buf).map_err(io_err)?;
    if hdr_buf[0..4] != WIRE_MAGIC {
        return Err("invalid ZCPX magic in ciphertext".into());
    }
    if u16::from_le_bytes([hdr_buf[4], hdr_buf[5]]) != WIRE_VERSION {
        return Err("unsupported ZCPX version in stream".into());
    }
    if hdr_buf[6..38] != expected_fp {
        return Err("ZCPX ciphertext Params fingerprint mismatch".into());
    }
    let mut seed = [0u8; 32];
    seed.copy_from_slice(&hdr_buf[38..70]);
    let mut cm = [0u8; 32];
    cm.copy_from_slice(&hdr_buf[70..102]);
    hasher.update(&hdr_buf);

    let mut remaining = clen - WIRE_HEADER_BYTES as u64;
    let mut io_buf = vec![0u8; 1024 * 1024];
    while remaining > 0 {
        let take = (remaining as usize).min(io_buf.len());
        r.read_exact(&mut io_buf[..take]).map_err(io_err)?;
        hasher.update(&io_buf[..take]);
        remaining -= take as u64;
    }
    let mut xof = [0u8; 128];
    hasher.finalize_xof().fill(&mut xof);
    let rlc_digest = *hasher.finalize().as_bytes();
    let rho_1 = Fr::from_le_bytes_mod_order(&xof[0..64]);
    let rho_2 = Fr::from_le_bytes_mod_order(&xof[64..128]);
    if rho_1.is_zero() || rho_2.is_zero() {
        return Err("degenerate zero Fiat-Shamir RLC challenge".into());
    }

    // Pass 2: seek back to G1 start and stream G1, G2, and GT in constant-RAM chunks
    r.seek(SeekFrom::Start(ct_start + WIRE_HEADER_BYTES as u64))
        .map_err(io_err)?;
    let num_g1 = count_g1(params);
    let num_g2 = count_g2(params);

    let mut c_1_proj = G1Projective::zero();
    let mut rho1_base = Fr::one();
    let mut g1_rem = num_g1;
    let mut g1_buf = vec![0u8; G1_CHUNK_PTS * BN254_G1_COMPRESSED_BYTES];
    while g1_rem > 0 {
        let count = g1_rem.min(G1_CHUNK_PTS);
        let byte_len = count * BN254_G1_COMPRESSED_BYTES;
        r.read_exact(&mut g1_buf[..byte_len]).map_err(io_err)?;
        let pts: Vec<G1Affine> = g1_buf[..byte_len]
            .par_chunks_exact(BN254_G1_COMPRESSED_BYTES)
            .enumerate()
            .map(|(idx, slot)| {
                G1Affine::deserialize_compressed(slot)
                    .map_err(|e| format!("invalid G1 point at chunk offset {idx}: {e}"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut pows = Vec::with_capacity(count);
        let mut cur = rho1_base;
        for _ in 0..count {
            pows.push(cur);
            cur *= rho_1;
        }
        rho1_base = cur;
        c_1_proj += G1Projective::msm_unchecked(&pts, &pows);
        g1_rem -= count;
    }
    drop(g1_buf);

    let mut c_2_proj = G2Projective::zero();
    let mut g2_sg = G2SubgroupTrials::new(&rlc_digest);
    let mut rho2_base = Fr::one();
    let mut g2_rem = num_g2;
    let mut g2_buf = vec![0u8; G2_CHUNK_PTS * BN254_G2_COMPRESSED_BYTES];
    while g2_rem > 0 {
        let count = g2_rem.min(G2_CHUNK_PTS);
        let byte_len = count * BN254_G2_COMPRESSED_BYTES;
        r.read_exact(&mut g2_buf[..byte_len]).map_err(io_err)?;
        let pts: Vec<G2Affine> = g2_buf[..byte_len]
            .par_chunks_exact(BN254_G2_COMPRESSED_BYTES)
            .enumerate()
            .map(|(idx, slot)| {
                let pt = G2Affine::deserialize_with_mode(slot, Compress::Yes, Validate::No)
                    .map_err(|e| format!("invalid G2 point at offset {idx}: {e}"))?;
                if !pt.is_on_curve() {
                    return Err(format!("off-curve G2 point at offset {idx}"));
                }
                Ok(pt)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut pows = Vec::with_capacity(count);
        let mut cur = rho2_base;
        for _ in 0..count {
            pows.push(cur);
            cur *= rho_2;
        }
        rho2_base = cur;
        let (c2_chunk, ()) = rayon::join(
            || G2Projective::msm_unchecked(&pts, &pows),
            || g2_sg.add_chunk(&pts),
        );
        c_2_proj += c2_chunk;
        g2_rem -= count;
    }
    drop(g2_buf);

    let c_2_aff = c_2_proj.into_affine();
    if !c_2_aff.is_in_correct_subgroup_assuming_on_curve() {
        return Err("G2 folded point C_2 failed prime-order subgroup check".into());
    }
    g2_sg.verify()?;

    let mut gt_buf = [0u8; BN254_GT_COMPRESSED_BYTES];
    r.read_exact(&mut gt_buf).map_err(io_err)?;
    let gt_fq12 = Fq12::deserialize_compressed(&gt_buf[..])
        .map_err(|e| format!("CT.gt deserialize failed: {e}"))?;
    if gt_fq12.is_zero() || gt_fq12.pow(Fr::MODULUS) != Fq12::one() {
        return Err("CT.gt is not in prime-order r subgroup".into());
    }

    let rlc = RlcFoldResult {
        rho_1,
        rho_2,
        c_1: c_1_proj.into_affine(),
        c_2: c_2_aff,
        ct_gt: PairingOutput::<Bn254>(gt_fq12),
        seed,
        cm,
        rlc_digest,
        num_g1,
        num_g2,
    };

    verify_zkpoce_proof_against_rlc::<C>(
        &h,
        &proof,
        &crs,
        &rlc,
        &r_pt,
        (b_g1, delta_const, m_c0, m_c1),
        clen as usize,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_zkpoce_proof_against_rlc<C: AdaptorCurve>(
    h: &ZkPoceBundleHeader,
    p: &ZkPoceProof,
    crs: &ZkPoceCrs,
    rlc: &RlcFoldResult,
    r_pt: &C::Point,
    manifest_consts: (Fr, Fr, Fr, Fr),
    ct_bytes_len: usize,
) -> Result<ZkPoceVerificationReport, String> {
    let (b_g1, delta_const, m_c0, m_c1) = manifest_consts;
    let sig = &p.sigma;
    if p.groth16_proof.a.check().is_err()
        || p.groth16_proof.b.check().is_err()
        || p.groth16_proof.c.check().is_err()
    {
        return Err("Groth16 proof point failed on-curve or subgroup check".into());
    }
    if p.comm_slot.is_zero() || p.r_slot_pt.is_zero() {
        return Err("LegoGroth16 slot commitment cannot be zero".into());
    }
    if p.comm_slot.check().is_err()
        || p.r_slot_pt.check().is_err()
        || sig.a_slot.check().is_err()
        || sig.a_rslot.check().is_err()
        || sig.a_1.check().is_err()
        || sig.a_2.check().is_err()
    {
        return Err("zk-PoCE proof point failed on-curve or subgroup check".into());
    }
    let a_y = C::deserialize_point(&sig.a_y_bytes)?;
    if sig.a_t.0.is_zero() || sig.a_t.0.pow(Fr::MODULUS) != Fq12::one() {
        return Err("Sigma A_T is not in prime-order r subgroup".into());
    }
    for (i, z_bytes) in sig.z_si.iter().enumerate() {
        if !check_z_si_range(z_bytes) {
            return Err(format!("Sigma z_s[{i}] outside [2^144, 2^251) range"));
        }
    }

    let c_u128 = sigma_challenge(SigmaChallengeInput {
        rlc_digest: &rlc.rlc_digest,
        vk_digest: &crs.vk_digest,
        comm_slot: &p.comm_slot,
        r_slot_pt: &p.r_slot_pt,
        c_1: &rlc.c_1,
        c_2: &rlc.c_2,
        a_slot: &sig.a_slot,
        a_rslot: &sig.a_rslot,
        a_1: &sig.a_1,
        a_2: &sig.a_2,
        a_t: &sig.a_t,
        a_y_bytes: &sig.a_y_bytes,
    });
    if c_u128 == 0 {
        return Err("degenerate zero Sigma Fiat-Shamir challenge".into());
    }
    let c_fr = Fr::from(c_u128);

    let mut lhs_slot = crs.h_slot_g1.into_group() * sig.z_rslot;
    lhs_slot += crs.g_slot[0].mul_bigint(sig.z_e1.into_bigint());
    lhs_slot += crs.g_slot[1].mul_bigint(sig.z_e2.into_bigint());
    lhs_slot += crs.g_slot[2].mul_bigint(sig.z_ak.into_bigint());
    for i in 0..16 {
        let z_fr = Fr::from_le_bytes_mod_order(&sig.z_si[i]);
        lhs_slot += crs.g_slot[3 + i].mul_bigint(z_fr.into_bigint());
    }
    let rhs_slot = sig.a_slot.into_group() + p.comm_slot.into_group() * c_fr;
    if lhs_slot != rhs_slot {
        return Err("Sigma Comm_slot equation failed".into());
    }
    let lhs_rslot = G1Affine::generator().into_group() * sig.z_rslot;
    let rhs_rslot = sig.a_rslot.into_group() + p.r_slot_pt.into_group() * c_fr;
    if lhs_rslot != rhs_rslot {
        return Err("Sigma r_slot_pt equation failed".into());
    }
    let lhs_1 = G1Affine::generator().into_group() * sig.z_e1;
    let rhs_1 = sig.a_1.into_group() + rlc.c_1.into_group() * c_fr;
    if lhs_1 != rhs_1 {
        return Err("Sigma C_1 = e_1 * G_1 equation failed".into());
    }
    let lhs_2 = G2Affine::generator().into_group() * sig.z_e2;
    let rhs_2 = sig.a_2.into_group() + rlc.c_2.into_group() * c_fr;
    if lhs_2 != rhs_2 {
        return Err("Sigma C_2 = e_2 * G_2 equation failed".into());
    }
    let lhs_t = Bn254Groups::enc_t(sig.z_ak);
    let rhs_t = sig.a_t + rlc.ct_gt * c_fr;
    if lhs_t != rhs_t {
        return Err("Sigma CT.gt = G_T^(alpha*kappa) equation failed".into());
    }
    let lhs_y = C::limbs_16bit_to_point(&sig.z_si)?;
    let mut c_r = None;
    let mut cur_r = r_pt.clone();
    let mut rem = c_u128;
    while rem > 0 {
        if rem & 1 == 1 {
            c_r = Some(match c_r {
                Some(acc) => C::point_add(&acc, &cur_r),
                None => cur_r.clone(),
            });
        }
        rem >>= 1;
        if rem > 0 {
            cur_r = C::point_add(&cur_r, &cur_r);
        }
    }
    let rhs_y = C::point_add(&a_y, &c_r.expect("c != 0"));
    if lhs_y != rhs_y {
        return Err("Sigma R = r_sample * G_adaptor check failed".into());
    }

    let m_cols = h.manifest.praxis_params.n_vars + 1;
    let ones_vec = vec![Fr::one(); m_cols];
    let mut rho2_vec = Vec::with_capacity(m_cols);
    let mut r2_cur = Fr::one();
    for _ in 0..m_cols {
        rho2_vec.push(r2_cur);
        r2_cur *= rlc.rho_2;
    }
    let (z_1_all, z_rho2_all) = rayon::join(
        || Blake3FormOracle.eval_z(&h.manifest.praxis_params, &rlc.seed, &ones_vec),
        || Blake3FormOracle.eval_z(&h.manifest.praxis_params, &rlc.seed, &rho2_vec),
    );
    let z_1_tail = &z_1_all[h.manifest.praxis_params.ring_d..];
    let z_rho2_tail = &z_rho2_all[h.manifest.praxis_params.ring_d..];
    let (cm_lo, cm_hi) = cm_bytes_to_halves(&rlc.cm);

    let mut public_inputs = Vec::with_capacity(crs.num_public_inputs);
    public_inputs.push(rlc.rho_1);
    public_inputs.push(rlc.rho_2);
    public_inputs.extend_from_slice(z_1_tail);
    public_inputs.extend_from_slice(z_rho2_tail);
    public_inputs.push(cm_lo);
    public_inputs.push(cm_hi);
    public_inputs.push(b_g1);
    public_inputs.push(delta_const);
    public_inputs.push(m_c0);
    public_inputs.push(m_c1);

    let mut ic_pub = crs.vk.gamma_abc_pub[0].into_group();
    for (val, base) in public_inputs
        .iter()
        .zip(crs.vk.gamma_abc_pub.iter().skip(1))
    {
        ic_pub += base.mul_bigint(val.into_bigint());
    }

    let neg_alpha = (-crs.vk.alpha_g1.into_group()).into_affine();
    let neg_ic_pub = (-ic_pub.into_affine().into_group()).into_affine();
    let neg_comm_slot = (-p.comm_slot.into_group()).into_affine();
    let neg_c = (-p.groth16_proof.c.into_group()).into_affine();

    let pairing_out = Bn254::multi_pairing(
        [
            p.groth16_proof.a,
            neg_alpha,
            neg_ic_pub,
            neg_comm_slot,
            p.r_slot_pt,
            neg_c,
        ],
        [
            p.groth16_proof.b,
            crs.vk.beta_g2,
            crs.vk.gamma_g2,
            crs.vk.gamma_slot_g2,
            crs.vk.eta_gamma_slot_g2,
            crs.vk.delta_g2,
        ],
    );
    if !pairing_out.is_zero() {
        return Err("LegoGroth16 6-pairing verification failed".into());
    }

    Ok(ZkPoceVerificationReport {
        adaptor_curve: C::CURVE_ID,
        adaptor_pub_y_hex: h.adaptor_pub_y_hex.clone(),
        vk_digest_hex: h.vk_digest_hex.clone(),
        rlc_digest_hex: encode_hex(&rlc.rlc_digest),
        wire_bytes: h.proof_len as usize + h.ct_len as usize,
        ct_bytes: ct_bytes_len,
        num_g1: rlc.num_g1,
        num_g2: rlc.num_g2,
        soundness_bits: 128.0,
    })
}

/// Bounded `Read + Seek` window into an underlying `ZVP2` stream for constant-RAM decryption.
struct Zvp2CtSubStream<'a, R: Read + Seek> {
    inner: &'a mut R,
    start: u64,
    len: u64,
    pos: u64,
}

impl<'a, R: Read + Seek> Read for Zvp2CtSubStream<'a, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.len {
            return Ok(0);
        }
        let rem = (self.len - self.pos) as usize;
        let to_read = buf.len().min(rem);
        let n = self.inner.read(&mut buf[..to_read])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl<'a, R: Read + Seek> Seek for Zvp2CtSubStream<'a, R> {
    fn seek(&mut self, style: SeekFrom) -> std::io::Result<u64> {
        let new_pos: i128 = match style {
            SeekFrom::Start(o) => i128::from(o),
            SeekFrom::Current(d) => i128::from(self.pos) + i128::from(d),
            SeekFrom::End(d) => i128::from(self.len) + i128::from(d),
        };
        if new_pos < 0 || new_pos > i128::from(self.len) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "seek outside ZVP2 ciphertext substream",
            ));
        }
        self.pos = new_pos as u64;
        self.inner.seek(SeekFrom::Start(self.start + self.pos))?;
        Ok(self.pos)
    }
}

/// Constant-RAM streaming `ZVP2` claimer (`Read + Seek`) lifting `MAX_ZVP2_CT_BYTES`,
/// decrypting the trailing `ZCPX` stream directly from disk without buffering it in RAM.
pub fn claim_zkpoce_stream_with_curve<C: AdaptorCurve, R: Read + Seek>(
    r: &mut R,
    witness: &ArchAPairingWitness,
) -> Result<C::Scalar, String> {
    let io_err = |e: std::io::Error| format!("ZVP2 stream read failed: {e}");
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if &magic != ZVP2_MAGIC {
        return Err(format!("invalid ZVP2 magic: {magic:?}"));
    }
    let mut ver_bytes = [0u8; 4];
    r.read_exact(&mut ver_bytes).map_err(io_err)?;
    let ver = u32::from_le_bytes(ver_bytes);
    if ver != ZVP2_VERSION {
        return Err(format!("unsupported ZVP2 version {ver}"));
    }
    let mut hlen_bytes = [0u8; 4];
    r.read_exact(&mut hlen_bytes).map_err(io_err)?;
    let hlen = u64::from(u32::from_le_bytes(hlen_bytes));
    let header_bytes = read_bounded_exact(r, hlen, MAX_ZVP2_HEADER_BYTES, "header")?;
    let h: ZkPoceBundleHeader = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("ZVP2 header deserialize failed: {e}"))?;
    if h.adaptor_curve != C::CURVE_ID {
        return Err(format!(
            "bundle adaptor curve {:?} != expected {:?}",
            h.adaptor_curve,
            C::CURVE_ID
        ));
    }
    validate_arch_a_praxis_params(&h.manifest.praxis_params)?;

    let mut plen_bytes = [0u8; 4];
    r.read_exact(&mut plen_bytes).map_err(io_err)?;
    let plen = u64::from(u32::from_le_bytes(plen_bytes));
    if plen != h.proof_len || plen > MAX_ZVP2_PROOF_BYTES {
        return Err(format!("invalid ZVP2 proof length {plen}"));
    }
    r.seek(SeekFrom::Current(plen as i64)).map_err(io_err)?;

    let mut clen_bytes = [0u8; 8];
    r.read_exact(&mut clen_bytes).map_err(io_err)?;
    let clen = u64::from_le_bytes(clen_bytes);
    let expected_ct_len = wire_byte_len(&h.manifest.praxis_params) as u64;
    if clen != h.ct_len || clen != expected_ct_len {
        return Err(format!(
            "ZVP2 ciphertext length mismatch: header {}, stream {clen}, expected {expected_ct_len}",
            h.ct_len
        ));
    }
    let ct_start = r.stream_position().map_err(io_err)?;

    let y_bytes = decode_hex_bytes(&h.adaptor_pub_y_hex, None)?;
    let y_pt = C::deserialize_point(&y_bytes)?;
    let d_offset_bytes = decode_hex_32(&h.d_offset_hex)?;
    let d_offset = C::scalar_from_le_bytes_strict(&d_offset_bytes)?;

    let (rel, praxis_wit) = build_arch_a_pairing_relation(&h.manifest, Some(witness))?;
    if !rel.is_witness(&praxis_wit) {
        return Err("pairing witness rejected by Architecture A Praxis relation".into());
    }
    let crs = get_or_init_crs_for_mode(&h.manifest.praxis_params, h.kdf_mode)?;
    let pp = SparsePublicParams {
        params: h.manifest.praxis_params.clone(),
        relation: rel,
        qap: (*crs.qap).clone(),
        beta: crs.beta,
    };

    let mut sub = Zvp2CtSubStream {
        inner: r,
        start: ct_start,
        len: clen,
        pos: 0,
    };
    let r_bytes = match h.kdf_mode {
        ZkPoceKdfMode::Blake3V1 => {
            decrypt_streaming_bn254(&mut sub, &pp, &Blake3FormOracle, &Blake3Kdf, &praxis_wit)
        }
        ZkPoceKdfMode::PoseidonV2 => {
            decrypt_streaming_bn254(&mut sub, &pp, &Blake3FormOracle, &PoseidonKdf, &praxis_wit)
        }
    }
    .map_err(|e| format!("ZCPX streaming decrypt failed: {e}"))?
    .ok_or_else(|| "ZCPX decrypt did not recover r_sample".to_string())?;

    let r_sample = C::scalar_from_le_bytes_254(&r_bytes)?;
    let s = C::scalar_add(&r_sample, &d_offset);
    if C::generator_mul(&s) != y_pt {
        return Err("recovered scalar s failed s * G_adaptor == Y".into());
    }
    Ok(s)
}

/// Streaming writer that tees `ZCPX` ciphertext bytes into `inner` while hashing them through
/// `blake3::Hasher` and capturing the 102-byte header and trailing 384-byte `CT.gt` in O(1) RAM.
struct RlcHashingWriter<'a, W: Write> {
    inner: &'a mut W,
    hasher: blake3::Hasher,
    written: usize,
    gt_start: usize,
    header_buf: [u8; WIRE_HEADER_BYTES],
    gt_buf: [u8; BN254_GT_COMPRESSED_BYTES],
}

impl<'a, W: Write> Write for RlcHashingWriter<'a, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        let slice = &buf[..n];
        self.hasher.update(slice);
        let start = self.written;
        let end = start + n;
        if start < WIRE_HEADER_BYTES {
            let copy_end = end.min(WIRE_HEADER_BYTES);
            self.header_buf[start..copy_end].copy_from_slice(&slice[..(copy_end - start)]);
        }
        let gt_end = self.gt_start + BN254_GT_COMPRESSED_BYTES;
        if end > self.gt_start && start < gt_end {
            let lo = start.max(self.gt_start);
            let hi = end.min(gt_end);
            self.gt_buf[(lo - self.gt_start)..(hi - self.gt_start)]
                .copy_from_slice(&slice[(lo - start)..(hi - start)]);
        }
        self.written = end;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Out-of-core streaming `ZVP2` creator (`O(1)` ciphertext RAM, lifting `MAX_ZVP2_CT_BYTES`).
///
/// Streams the `ZCPX` ciphertext directly into `ct_scratch` while hashing it on the fly for the
/// BLAKE3 Fiat-Shamir RLC challenges, generates the `LegoGroth16` + 16-limb Sigma proof, writes
/// the `ZVP2` header + proof to `out`, and copies `ct_scratch` into `out` without buffering the
/// ciphertext in RAM. Returns the written [`ZkPoceBundleHeader`].
pub fn create_zkpoce_stream_with_curve_and_kdf<
    C: AdaptorCurve,
    S: Read + Write + Seek,
    W: Write,
    R: RngCore + CryptoRng,
>(
    manifest: &ArchAPairingManifest,
    adaptor_secret: C::Scalar,
    kdf_mode: ZkPoceKdfMode,
    ct_scratch: &mut S,
    out: &mut W,
    rng: &mut R,
) -> Result<ZkPoceBundleHeader, String> {
    validate_arch_a_praxis_params(&manifest.praxis_params)?;
    let (b_g1, delta_const, m_c0, m_c1) = manifest_public_scalars(manifest)?;
    let adaptor_pub_y = C::generator_mul(&adaptor_secret);
    if C::is_identity(&adaptor_pub_y) {
        return Err("adaptor secret must produce non-identity adaptor key Y".into());
    }
    let adaptor_pub_y_bytes = C::serialize_point(&adaptor_pub_y)?;

    let (rel, _) = build_arch_a_pairing_relation(manifest, None)?;
    let crs = get_or_init_crs_for_mode(&manifest.praxis_params, kdf_mode)?;
    let pp = SparsePublicParams {
        params: manifest.praxis_params.clone(),
        relation: rel,
        qap: (*crs.qap).clone(),
        beta: crs.beta,
    };

    let (r_bytes, r_sample) = loop {
        let mut bytes = [0u8; 32];
        rng.fill_bytes(&mut bytes);
        bytes[31] &= 0x3f;
        if bytes.iter().all(|&b| b == 0) {
            continue;
        }
        if let Ok(rs) = C::scalar_from_le_bytes_254(&bytes) {
            let r_pt = C::generator_mul(&rs);
            if !C::is_identity(&r_pt) {
                break (bytes, rs);
            }
        }
    };
    let d_offset = C::scalar_sub(&adaptor_secret, &r_sample);
    let d_offset_bytes = C::scalar_to_le_bytes(&d_offset);

    let mut form_seed: Seed = [0u8; 32];
    rng.fill_bytes(&mut form_seed);
    let coins = Coins::sample_valid_sparse(&pp, rng);

    let manifest_bytes =
        serde_json::to_vec(manifest).map_err(|e| format!("manifest serialize failed: {e}"))?;
    let expected_fp = params_fingerprint(&pp.params);
    let expected_ct_len = wire_byte_len(&pp.params);
    let num_g1 = count_g1(&pp.params);
    let num_g2 = count_g2(&pp.params);
    let gt_start =
        WIRE_HEADER_BYTES + num_g1 * BN254_G1_COMPRESSED_BYTES + num_g2 * BN254_G2_COMPRESSED_BYTES;

    let mut hasher = blake3::Hasher::new();
    hasher.update(RLC_DOMAIN);
    hasher.update(&expected_fp);
    hasher.update(&(manifest_bytes.len() as u64).to_le_bytes());
    hasher.update(&manifest_bytes);
    hasher.update(&[C::CURVE_ID.as_u8()]);
    hasher.update(&(adaptor_pub_y_bytes.len() as u64).to_le_bytes());
    hasher.update(&adaptor_pub_y_bytes);
    hasher.update(&(d_offset_bytes.len() as u64).to_le_bytes());
    hasher.update(&d_offset_bytes);

    ct_scratch
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("ct_scratch seek failed: {e}"))?;
    let (written, header_buf, gt_buf, hasher) = {
        let mut tee = RlcHashingWriter {
            inner: ct_scratch,
            hasher,
            written: 0,
            gt_start,
            header_buf: [0u8; WIRE_HEADER_BYTES],
            gt_buf: [0u8; BN254_GT_COMPRESSED_BYTES],
        };
        match kdf_mode {
            ZkPoceKdfMode::Blake3V1 => encrypt_streaming_bn254_with_coins(
                &mut tee,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &r_bytes,
                form_seed,
                &coins,
            ),
            ZkPoceKdfMode::PoseidonV2 => encrypt_streaming_bn254_with_coins(
                &mut tee,
                &pp,
                &Blake3FormOracle,
                &PoseidonKdf,
                &r_bytes,
                form_seed,
                &coins,
            ),
        }
        .map_err(|e| format!("ZCPX streaming encrypt failed: {e}"))?;
        tee.flush()
            .map_err(|e| format!("ct_scratch flush failed: {e}"))?;
        (tee.written, tee.header_buf, tee.gt_buf, tee.hasher)
    };
    if written != expected_ct_len {
        return Err(format!(
            "streamed ZCPX length {written} != expected {expected_ct_len}"
        ));
    }

    let mut cm = [0u8; 32];
    cm.copy_from_slice(&header_buf[70..102]);
    let gt_fq12 = Fq12::deserialize_compressed(&gt_buf[..])
        .map_err(|e| format!("CT.gt deserialize failed: {e}"))?;
    let ct_gt = PairingOutput::<Bn254>(gt_fq12);

    let mut xof = [0u8; 128];
    hasher.finalize_xof().fill(&mut xof);
    let rlc_digest = *hasher.finalize().as_bytes();
    let rho_1 = Fr::from_le_bytes_mod_order(&xof[0..64]);
    let rho_2 = Fr::from_le_bytes_mod_order(&xof[64..128]);
    if rho_1.is_zero() || rho_2.is_zero() {
        return Err("degenerate zero Fiat-Shamir RLC challenge".into());
    }

    let exp = compute_factored_exponents_native(&pp, &coins, &form_seed, rho_1, rho_2)?;
    let rlc = RlcFoldResult {
        rho_1,
        rho_2,
        c_1: Bn254Groups::enc1(exp.e_1).into_affine(),
        c_2: Bn254Groups::enc2(exp.e_2).into_affine(),
        ct_gt,
        seed: form_seed,
        cm,
        rlc_digest,
        num_g1,
        num_g2,
    };

    let m_cols = pp.params.n_vars + 1;
    let ones_vec = vec![Fr::one(); m_cols];
    let mut rho2_vec = Vec::with_capacity(m_cols);
    let mut r2_cur = Fr::one();
    for _ in 0..m_cols {
        rho2_vec.push(r2_cur);
        r2_cur *= rlc.rho_2;
    }
    let (z_1_all, z_rho2_all) = rayon::join(
        || Blake3FormOracle.eval_z(&pp.params, &form_seed, &ones_vec),
        || Blake3FormOracle.eval_z(&pp.params, &form_seed, &rho2_vec),
    );
    let z_1_tail = z_1_all[pp.params.ring_d..].to_vec();
    let z_rho2_tail = z_rho2_all[pp.params.ring_d..].to_vec();
    let (cm_lo, cm_hi) = cm_bytes_to_halves(&rlc.cm);

    let mut s_u16 = [0u16; 16];
    for (i, slot) in s_u16.iter_mut().enumerate() {
        *slot = u16::from_le_bytes([r_bytes[2 * i], r_bytes[2 * i + 1]]);
    }
    let mut slot_vals = [Fr::zero(); SLOT_LEN];
    slot_vals[0] = exp.e_1;
    slot_vals[1] = exp.e_2;
    slot_vals[2] = exp.alpha_kappa;
    for i in 0..16 {
        slot_vals[3 + i] = Fr::from(u64::from(s_u16[i]));
    }

    let r_slot = sample_nonzero_fr(rng);
    let mut comm_slot_proj = crs.h_slot_g1.into_group() * r_slot;
    for (val, base) in slot_vals.iter().zip(crs.g_slot.iter()) {
        comm_slot_proj += base.mul_bigint(val.into_bigint());
    }
    let comm_slot = comm_slot_proj.into_affine();
    let r_slot_pt = (G1Affine::generator().into_group() * r_slot).into_affine();

    let circuit = ZkPoceCircuit {
        params: pp.params.clone(),
        qap: Arc::clone(&crs.qap),
        beta: crs.beta,
        kdf_mode,
        witness: Some(ZkPoceCircuitWitness {
            rho_1: rlc.rho_1,
            rho_2: rlc.rho_2,
            z_1_tail,
            z_rho2_tail,
            cm_lo,
            cm_hi,
            b_g1,
            delta_const,
            m_c0,
            m_c1,
            slot_vals,
            coins,
        }),
    };
    let cs = ConstraintSystem::<Fr>::new_ref();
    cs.set_optimization_goal(OptimizationGoal::Constraints);
    circuit
        .generate_constraints(cs.clone())
        .map_err(|e| format!("prover synthesis failed: {e:?}"))?;
    cs.finalize();
    if !cs
        .is_satisfied()
        .map_err(|e| format!("satisfaction check failed: {e:?}"))?
    {
        return Err("zk-PoCE R1CS circuit unsatisfied for honest witness".into());
    }
    let matrices = cs.to_matrices().ok_or("cs.to_matrices() returned None")?;
    let full_assignment = {
        let borrowed = cs.borrow().unwrap();
        let mut full = Vec::with_capacity(
            borrowed.instance_assignment.len() + borrowed.witness_assignment.len(),
        );
        full.extend_from_slice(&borrowed.instance_assignment);
        full.extend_from_slice(&borrowed.witness_assignment);
        full
    };
    drop(cs);

    let g16_r = Fr::rand(rng);
    let g16_s = Fr::rand(rng);
    let groth16_proof = Groth16::<Bn254>::create_proof_with_reduction_and_matrices(
        &crs.pk,
        g16_r,
        g16_s,
        &matrices,
        matrices.num_instance_variables,
        matrices.num_constraints,
        &full_assignment,
    )
    .map_err(|e| format!("LegoGroth16 proof generation failed: {e:?}"))?;

    let sigma = loop {
        let k_e1 = sample_nonzero_fr(rng);
        let k_e2 = sample_nonzero_fr(rng);
        let k_ak = sample_nonzero_fr(rng);
        let k_rslot = sample_nonzero_fr(rng);
        let mut k_si_bytes = [[0u8; 32]; 16];
        for slot in &mut k_si_bytes {
            *slot = sample_u251_uniform(rng);
        }
        let mut a_slot_proj = crs.h_slot_g1.into_group() * k_rslot;
        a_slot_proj += crs.g_slot[0].mul_bigint(k_e1.into_bigint());
        a_slot_proj += crs.g_slot[1].mul_bigint(k_e2.into_bigint());
        a_slot_proj += crs.g_slot[2].mul_bigint(k_ak.into_bigint());
        for (i, k_bytes) in k_si_bytes.iter().enumerate() {
            let k_fr = Fr::from_le_bytes_mod_order(k_bytes);
            a_slot_proj += crs.g_slot[3 + i].mul_bigint(k_fr.into_bigint());
        }
        let a_slot = a_slot_proj.into_affine();
        let a_rslot = (G1Affine::generator().into_group() * k_rslot).into_affine();
        let a_1 = Bn254Groups::enc1(k_e1).into_affine();
        let a_2 = Bn254Groups::enc2(k_e2).into_affine();
        let a_t = Bn254Groups::enc_t(k_ak);
        let a_y_pt = C::limbs_16bit_to_point(&k_si_bytes)?;
        if C::is_identity(&a_y_pt) {
            continue;
        }
        let a_y_bytes = C::serialize_point(&a_y_pt)?;

        let c = sigma_challenge(SigmaChallengeInput {
            rlc_digest: &rlc.rlc_digest,
            vk_digest: &crs.vk_digest,
            comm_slot: &comm_slot,
            r_slot_pt: &r_slot_pt,
            c_1: &rlc.c_1,
            c_2: &rlc.c_2,
            a_slot: &a_slot,
            a_rslot: &a_rslot,
            a_1: &a_1,
            a_2: &a_2,
            a_t: &a_t,
            a_y_bytes: &a_y_bytes,
        });
        if c == 0 {
            continue;
        }
        let c_fr = Fr::from(c);

        let mut z_si = [[0u8; 32]; 16];
        let mut reject = false;
        for i in 0..16 {
            let Some(sum) = add_u256_prod_le(&k_si_bytes[i], c, s_u16[i]) else {
                reject = true;
                break;
            };
            if !check_z_si_in_u251_window(&sum) {
                reject = true;
                break;
            }
            z_si[i] = sum;
        }
        if reject {
            continue;
        }

        break ZkPoceSigmaProof {
            a_slot,
            a_rslot,
            a_1,
            a_2,
            a_t,
            a_y_bytes,
            z_e1: k_e1 + c_fr * exp.e_1,
            z_e2: k_e2 + c_fr * exp.e_2,
            z_ak: k_ak + c_fr * exp.alpha_kappa,
            z_rslot: k_rslot + c_fr * r_slot,
            z_si,
        };
    };

    let proof = ZkPoceProof {
        groth16_proof,
        comm_slot,
        r_slot_pt,
        sigma,
    };
    let mut proof_buf = Vec::new();
    proof.write_bytes(&mut proof_buf)?;

    let header = ZkPoceBundleHeader {
        kind: ZK_POCE_BUNDLE_KIND.into(),
        manifest: manifest.clone(),
        adaptor_curve: C::CURVE_ID,
        kdf_mode,
        adaptor_pub_y_hex: encode_hex(&adaptor_pub_y_bytes),
        d_offset_hex: encode_hex(&d_offset_bytes),
        vk_digest_hex: encode_hex(&crs.vk_digest),
        proof_len: proof_buf.len() as u64,
        ct_len: written as u64,
    };
    let header_bytes =
        serde_json::to_vec(&header).map_err(|e| format!("ZVP2 header serialize failed: {e}"))?;
    let io_err = |e: std::io::Error| format!("ZVP2 stream write failed: {e}");
    out.write_all(ZVP2_MAGIC).map_err(io_err)?;
    out.write_all(&ZVP2_VERSION.to_le_bytes()).map_err(io_err)?;
    out.write_all(&(header_bytes.len() as u32).to_le_bytes())
        .map_err(io_err)?;
    out.write_all(&header_bytes).map_err(io_err)?;
    out.write_all(&(proof_buf.len() as u32).to_le_bytes())
        .map_err(io_err)?;
    out.write_all(&proof_buf).map_err(io_err)?;
    out.write_all(&(written as u64).to_le_bytes())
        .map_err(io_err)?;

    ct_scratch
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("ct_scratch rewind failed: {e}"))?;
    let copied = std::io::copy(&mut ct_scratch.take(written as u64), out).map_err(io_err)?;
    if copied != written as u64 {
        return Err(format!(
            "short copy of ZCPX stream into ZVP2: copied {copied} != {written}"
        ));
    }
    Ok(header)
}

/// Run a live head-to-head benchmark comparing `k_total_cut_and_choose`-round `ZVWE`
/// (with `k_open = k_total / 2`) against `k = 1` `ZVP2` single-ciphertext `zk-PoCE` (`Blake3V1`).
pub fn zkpoce_benchmark_report(
    k_total_cut_and_choose: usize,
) -> Result<ZkPoceBenchmarkReport, String> {
    zkpoce_benchmark_report_with_kdf(k_total_cut_and_choose, ZkPoceKdfMode::Blake3V1)
}

/// Run a live head-to-head benchmark comparing `k_total_cut_and_choose`-round `ZVWE`
/// against `k = 1` `ZVP2` with selectable [`ZkPoceKdfMode`] (`Blake3V1` or `PoseidonV2`).
pub fn zkpoce_benchmark_report_with_kdf(
    k_total_cut_and_choose: usize,
    kdf_mode: ZkPoceKdfMode,
) -> Result<ZkPoceBenchmarkReport, String> {
    if !(2..=MAX_ZKPOCE_BENCHMARK_ROUNDS).contains(&k_total_cut_and_choose)
        || !k_total_cut_and_choose.is_multiple_of(2)
    {
        return Err(format!(
            "k_total_cut_and_choose must be an even integer in 2..={MAX_ZKPOCE_BENCHMARK_ROUNDS}"
        ));
    }
    let mut rng = StdRng::seed_from_u64(0x2702_2026);
    let iw = FullIronwoodActionWitness::sample(2026, 120_000_000, 45_000_000, true);
    let action_pub = iw.derive_public(true, true).unwrap();
    let (manifest, pairing_wit) = sample_vwe_arch_a_statement(
        &action_pub,
        "Cut-and-Choose ZVWE vs Single-Ciphertext zk-PoCE (ZVP2) Benchmark",
    );
    let adaptor_secret = pallas::Scalar::from(0xDEAD_BEEF_CAFE_BABEu64);
    let expected_y = spend_auth_g() * adaptor_secret;

    // Warm up CRS cache before measuring lock/verify/claim
    let crs_summary = setup_zkpoce_params_with_kdf(&manifest.praxis_params, kdf_mode)?;

    let t0 = Instant::now();
    let zvp2_bundle = create_zkpoce_bundle_with_curve_and_kdf::<PallasSpendAuthCurve, _>(
        &manifest,
        adaptor_secret,
        kdf_mode,
        &mut rng,
    )?;
    let mut zvp2_wire = Vec::new();
    write_zkpoce_bundle(&mut zvp2_wire, &zvp2_bundle)?;
    let zvp2_lock_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let zvp2_parsed = read_zkpoce_bundle(&mut Cursor::new(&zvp2_wire))?;
    let _report = verify_zkpoce_bundle(&zvp2_parsed, Some(&expected_y))?;
    let zvp2_verify_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let claimed = claim_zkpoce_adaptor_secret(&zvp2_parsed, &pairing_wit)?;
    if claimed != adaptor_secret {
        return Err("benchmark claim mismatch".into());
    }
    let zvp2_claim_ms = t2.elapsed().as_secs_f64() * 1000.0;

    // Measure ZVWE (either full k_total or scaled if huge, here run exact k_total!)
    let k_open = k_total_cut_and_choose / 2;
    let t3 = Instant::now();
    let zvwe_bundle = create_vwe_adaptor_bundle(
        &manifest,
        adaptor_secret,
        k_total_cut_and_choose,
        k_open,
        &mut rng,
    )?;
    let mut zvwe_wire = Vec::new();
    write_vwe_bundle(&mut zvwe_wire, &zvwe_bundle)?;
    let zvwe_lock_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let t4 = Instant::now();
    let _zvwe_rep = verify_vwe_bundle_before_paying(&zvwe_bundle, Some(&expected_y))?;
    let zvwe_verify_ms = t4.elapsed().as_secs_f64() * 1000.0;

    let t5 = Instant::now();
    let (zvwe_s, _) = decrypt_vwe_adaptor_secret(&zvwe_bundle, &pairing_wit)?;
    if zvwe_s != adaptor_secret {
        return Err("ZVWE benchmark claim mismatch".into());
    }
    let zvwe_claim_ms = t5.elapsed().as_secs_f64() * 1000.0;

    let zvwe_wire_bytes = zvwe_wire.len();
    let zvp2_wire_bytes = zvp2_wire.len();
    let wire_compression_ratio = zvwe_wire_bytes as f64 / zvp2_wire_bytes as f64;

    Ok(ZkPoceBenchmarkReport {
        cut_and_choose_rounds: k_total_cut_and_choose,
        zvwe_wire_bytes,
        zvp2_wire_bytes,
        wire_compression_ratio,
        zvp2_lock_ms,
        zvp2_verify_ms,
        zvp2_claim_ms,
        zvwe_lock_ms,
        zvwe_verify_ms,
        zvwe_claim_ms,
        r1cs_constraints: crs_summary.num_constraints,
    })
}

/// Adversarial test helper: synthesize [`ZkPoceCircuit`] with explicit `Coins` and return
/// whether the R1CS constraint system is satisfied.
#[doc(hidden)]
pub fn check_zkpoce_coins_r1cs_satisfied_for_test(
    manifest: &ArchAPairingManifest,
    coins: &Coins,
) -> Result<bool, String> {
    validate_arch_a_praxis_params(&manifest.praxis_params)?;
    let (b_g1, delta_const, m_c0, m_c1) = manifest_public_scalars(manifest)?;
    let crs = get_or_init_crs(&manifest.praxis_params)?;
    let (rel, _) = build_arch_a_pairing_relation(manifest, None)?;
    let pp = SparsePublicParams {
        params: manifest.praxis_params.clone(),
        relation: rel,
        qap: (*crs.qap).clone(),
        beta: crs.beta,
    };
    let seed = [0x55u8; 32];
    let rho_1 = Fr::from(3u64);
    let rho_2 = Fr::from(5u64);
    let r_bytes = [7u8; 32];
    let mut r_fixed = r_bytes;
    r_fixed[31] &= 0x3f;

    let exp = compute_factored_exponents_native(&pp, coins, &seed, rho_1, rho_2).unwrap_or(
        FactoredExponents {
            e_1: Fr::zero(),
            e_2: Fr::zero(),
            kappa: Fr::zero(),
            alpha_kappa: Fr::zero(),
        },
    );
    let key_gt = praxis_core::Bn254Groups::enc_t(exp.kappa);
    let cm = Blake3Kdf.mask_msg::<praxis_core::Bn254Groups>(&key_gt, &r_fixed);
    let (cm_lo, cm_hi) = cm_bytes_to_halves(&cm);

    let m_cols = pp.params.n_vars + 1;
    let ones_vec = vec![Fr::one(); m_cols];
    let mut rho2_vec = Vec::with_capacity(m_cols);
    let mut r2_cur = Fr::one();
    for _ in 0..m_cols {
        rho2_vec.push(r2_cur);
        r2_cur *= rho_2;
    }
    let z_1_tail =
        Blake3FormOracle.eval_z(&pp.params, &seed, &ones_vec)[pp.params.ring_d..].to_vec();
    let z_rho2_tail =
        Blake3FormOracle.eval_z(&pp.params, &seed, &rho2_vec)[pp.params.ring_d..].to_vec();

    let mut slot_vals = [Fr::zero(); SLOT_LEN];
    slot_vals[0] = exp.e_1;
    slot_vals[1] = exp.e_2;
    slot_vals[2] = exp.alpha_kappa;
    for i in 0..16 {
        slot_vals[3 + i] = Fr::from(u64::from(u16::from_le_bytes([
            r_fixed[2 * i],
            r_fixed[2 * i + 1],
        ])));
    }

    let circuit = ZkPoceCircuit {
        params: pp.params,
        qap: Arc::clone(&crs.qap),
        beta: crs.beta,
        kdf_mode: ZkPoceKdfMode::Blake3V1,
        witness: Some(ZkPoceCircuitWitness {
            rho_1,
            rho_2,
            z_1_tail,
            z_rho2_tail,
            cm_lo,
            cm_hi,
            b_g1,
            delta_const,
            m_c0,
            m_c1,
            slot_vals,
            coins: coins.clone(),
        }),
    };
    let cs = ConstraintSystem::<Fr>::new_ref();
    cs.set_optimization_goal(OptimizationGoal::Constraints);
    if circuit.generate_constraints(cs.clone()).is_err() {
        return Ok(false);
    }
    cs.finalize();
    Ok(cs.is_satisfied().unwrap_or(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use praxis_core::{encrypt_streaming_bn254_with_coins, read_ciphertext_bn254};

    #[test]
    fn secp256k1_curve_matches_standard_test_vectors() {
        // 1G, 2G, (n - 1)G + G == O, SEC1 33-byte & EVM 64-byte roundtrip
        let g = Secp256k1Curve::generator();
        let evm_g = secp256k1_to_evm_uncompressed(&g).unwrap();
        let sec1_g = secp256k1_to_sec1_compressed(&g).unwrap();
        assert_eq!(sec1_g[0], 0x02);
        assert_eq!(
            encode_hex(&sec1_g),
            "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
        );
        assert_eq!(
            encode_hex(&evm_g),
            "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8"
        );
        // 2G standard vector
        let two_g = Secp256k1Curve::generator_mul(&Secp256k1Fr::from(2u64));
        let sec1_2g = secp256k1_to_sec1_compressed(&two_g).unwrap();
        assert_eq!(
            encode_hex(&sec1_2g),
            "02c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5"
        );
        assert_eq!(secp256k1_from_sec1_compressed(&sec1_2g).unwrap(), two_g);
        assert_eq!(secp256k1_from_evm_uncompressed(&evm_g).unwrap(), g);

        // Scalar order check: (-1) * G + G == O
        let neg_g = Secp256k1Curve::generator_mul(&(-Secp256k1Fr::ONE));
        assert!(Secp256k1Curve::is_identity(&Secp256k1Curve::point_add(
            &neg_g, &g
        )));

        // Reject off-curve point
        let mut x5 = [0u8; 33];
        x5[0] = 0x02;
        x5[32] = 5;
        assert!(secp256k1_from_sec1_compressed(&x5).is_err());
    }

    #[test]
    fn four_limb_fq12_mul_and_blake3_kdf_gadgets_match_native() {
        let cs = ConstraintSystem::<Fr>::new_ref();
        cs.set_optimization_goal(OptimizationGoal::Constraints);

        let kappa = Fr::from(0x1234_5678_9ABC_DEF0u64) * Fr::from(0xDEAD_BEEFu64) + Fr::from(7u64);
        let kappa_var = FpVar::new_witness(cs.clone(), || Ok(kappa)).unwrap();
        let kappa_bits = kappa_var.to_bits_le().unwrap();

        let key_gt_bytes = gt_pow_kappa_to_bytes_var(&cs, &kappa_bits[..254]).unwrap();
        let pad_bits = blake3_h_key_var(&cs, &key_gt_bytes).unwrap();
        cs.finalize();
        assert!(
            cs.is_satisfied().unwrap(),
            "Fq12 + BLAKE3 gadget unsatisfied"
        );

        // Compare bit-for-bit against Bn254Groups::enc_t + Blake3Kdf
        let expected_gt = praxis_core::Bn254Groups::enc_t(kappa);
        let expected_gt_bytes = praxis_core::Bn254Groups::serialize_gt(&expected_gt);
        let expected_pad = Blake3Kdf.derive_mask::<praxis_core::Bn254Groups>(&expected_gt);

        let got_gt_bytes: Vec<u8> = key_gt_bytes
            .iter()
            .map(|bits| {
                let mut byte = 0u8;
                for (i, b) in bits.iter().enumerate() {
                    if b.value().unwrap() {
                        byte |= 1u8 << i;
                    }
                }
                byte
            })
            .collect();
        assert_eq!(got_gt_bytes, expected_gt_bytes);

        let mut got_pad = [0u8; 32];
        for (i, b) in pad_bits.iter().enumerate() {
            if b.value().unwrap() {
                got_pad[i / 8] |= 1u8 << (i % 8);
            }
        }
        assert_eq!(got_pad, expected_pad);
        println!(
            "G_T^kappa + BLAKE3 gadget constraints = {}",
            cs.num_constraints()
        );
    }

    #[test]
    fn factored_exponents_match_wire_element_sums_on_toy_and_vwe_arch_a() {
        use praxis_core::BilinearGroups;

        let mut rng = StdRng::seed_from_u64(0xFAC7_0001);

        // 1. Toy BN254 params
        {
            let params = Params::toy_bn254();
            let mut rel = praxis_core::Relation::<Fr>::new(params.n_vars, params.gates_max);
            rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
            rel.gates[0].linear = vec![(3, Fr::one())];

            let pts = RowPoints::construct_bn254(&params).unwrap();
            let qap = SparseQap::new(&params, pts).unwrap();
            let pp = SparsePublicParams::setup(params.clone(), rel, qap).unwrap();
            let coins = Coins::sample_valid_sparse(&pp, &mut rng);
            let mut seed = [0u8; 32];
            rng.fill_bytes(&mut seed);
            let msg: Msg = [0x42u8; 32];

            let mut ct_bytes = Vec::new();
            encrypt_streaming_bn254_with_coins(
                &mut ct_bytes,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &msg,
                seed,
                &coins,
            )
            .unwrap();

            let rlc = validate_and_fold_zcpx_v1(
                &params,
                b"toy",
                AdaptorCurveId::PallasSpendAuth,
                &[1u8; 32],
                &[2u8; 32],
                &ct_bytes,
            )
            .unwrap();

            let exp = compute_factored_exponents_native(&pp, &coins, &seed, rlc.rho_1, rlc.rho_2)
                .unwrap();

            assert_eq!(
                praxis_core::Bn254Groups::enc1(exp.e_1).into_affine(),
                rlc.c_1,
                "toy_bn254 factored e_1 must match C_1"
            );
            assert_eq!(
                praxis_core::Bn254Groups::enc2(exp.e_2).into_affine(),
                rlc.c_2,
                "toy_bn254 factored e_2 must match C_2"
            );
            assert_eq!(
                praxis_core::Bn254Groups::enc_t(exp.alpha_kappa),
                rlc.ct_gt,
                "toy_bn254 factored alpha_kappa must match CT.gt"
            );
            let _parsed_ct = read_ciphertext_bn254(&mut Cursor::new(&ct_bytes), &params).unwrap();
        }

        // 2. vwe_arch_a_praxis_params()
        {
            let iw = FullIronwoodActionWitness::sample(42, 120_000_000, 45_000_000, true);
            let action_pub = iw.derive_public(true, true).unwrap();
            let (manifest, _) = sample_vwe_arch_a_statement(&action_pub, "factored check");
            let params = manifest.praxis_params.clone();
            let (rel, _) = build_arch_a_pairing_relation(&manifest, None).unwrap();
            let pts = RowPoints::construct_bn254(&params).unwrap();
            let qap = SparseQap::new(&params, pts).unwrap();
            let pp = SparsePublicParams::setup(params.clone(), rel, qap).unwrap();
            let coins = Coins::sample_valid_sparse(&pp, &mut rng);
            let mut seed = [0u8; 32];
            rng.fill_bytes(&mut seed);
            let msg: Msg = [0x11u8; 32];

            let mut ct_bytes = Vec::new();
            encrypt_streaming_bn254_with_coins(
                &mut ct_bytes,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &msg,
                seed,
                &coins,
            )
            .unwrap();

            let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
            let rlc = validate_and_fold_zcpx_v1(
                &params,
                &manifest_bytes,
                AdaptorCurveId::PallasSpendAuth,
                &[1u8; 32],
                &[2u8; 32],
                &ct_bytes,
            )
            .unwrap();

            let exp = compute_factored_exponents_native(&pp, &coins, &seed, rlc.rho_1, rlc.rho_2)
                .unwrap();

            assert_eq!(
                praxis_core::Bn254Groups::enc1(exp.e_1).into_affine(),
                rlc.c_1,
                "vwe_arch_a factored e_1 must match C_1"
            );
            assert_eq!(
                praxis_core::Bn254Groups::enc2(exp.e_2).into_affine(),
                rlc.c_2,
                "vwe_arch_a factored e_2 must match C_2"
            );
            assert_eq!(
                praxis_core::Bn254Groups::enc_t(exp.alpha_kappa),
                rlc.ct_gt,
                "vwe_arch_a factored alpha_kappa must match CT.gt"
            );
        }
    }

    #[test]
    fn canonicalize_fqvar4_rejects_p_minus_r_mod_r_aliasing() {
        // Compute Delta = p_BN254 - r_BN254 > 0
        let p_big = num_bigint_proxy::BigUint512::from_fq_modulus();
        let r_bytes = Fr::MODULUS.to_bytes_le();
        let mut r_big = num_bigint_proxy::BigUint512::ZERO;
        for i in 0..4 {
            r_big.w[i] = u64::from_le_bytes(r_bytes[8 * i..8 * (i + 1)].try_into().unwrap());
        }
        let delta_big = p_big.sub(&r_big);

        // Pick a real GT^kappa coordinate c_0 >= p - r
        let kappa = Fr::from(0x1234_5678_9ABC_DEF0u64) * Fr::from(0xDEAD_BEEFu64) + Fr::from(7u64);
        let gt = praxis_core::Bn254Groups::enc_t(kappa);
        let c0_fq = fq12_coords(&gt.0)[0];
        let c0_bytes = c0_fq.into_bigint().to_bytes_le();
        let mut c0_big = num_bigint_proxy::BigUint512::ZERO;
        for i in 0..4 {
            c0_big.w[i] = u64::from_le_bytes(c0_bytes[8 * i..8 * (i + 1)].try_into().unwrap());
        }
        assert_ne!(c0_big.cmp_u(&delta_big), std::cmp::Ordering::Less);
        let forged_out_big = c0_big.sub(&delta_big);
        let forged_out_fq = forged_out_big.to_fq();
        assert_ne!(forged_out_fq, c0_fq);

        // Confirm the mod-r aliasing precondition holds:
        // forged_out + 1 * p == c0 (mod r_BN254) while forged_out < p
        let c0_fr = Fr::from_le_bytes_mod_order(&c0_fq.into_bigint().to_bytes_le());
        let forged_fr = Fr::from_le_bytes_mod_order(&forged_out_fq.into_bigint().to_bytes_le());
        assert_eq!(forged_fr + fq_modulus_fr(), c0_fr);

        // 1. Negative test: forged witness (m = 1, out = c0 - (p - r)) MUST be UNSATISFIABLE
        {
            let cs = ConstraintSystem::<Fr>::new_ref();
            cs.set_optimization_goal(OptimizationGoal::Constraints);
            let limbs =
                alloc_fq4_with_ranges(&cs, Some(fq_to_4limbs(c0_fq)), LIMB3_C_BITS).unwrap();
            let coord = FqVar4::from_limbs(limbs);
            let _ = canonicalize_fqvar4_coord(&cs, &coord, Some(1), Some(forged_out_fq)).unwrap();
            cs.finalize();
            assert!(
                !cs.is_satisfied().unwrap(),
                "p - r mod-r aliasing witness (m=1, out=c0-(p-r)) must be unsatisfiable"
            );
        }

        // 2. Positive test (m = 0): honest witness (m = 0, out = c0) MUST be satisfied
        {
            let cs = ConstraintSystem::<Fr>::new_ref();
            cs.set_optimization_goal(OptimizationGoal::Constraints);
            let limbs =
                alloc_fq4_with_ranges(&cs, Some(fq_to_4limbs(c0_fq)), LIMB3_C_BITS).unwrap();
            let coord = FqVar4::from_limbs(limbs);
            let _ = canonicalize_fqvar4_coord(&cs, &coord, Some(0), Some(c0_fq)).unwrap();
            cs.finalize();
            assert!(cs.is_satisfied().unwrap());
        }

        // 3. Positive test (m = 5 < 2^256 and m = 13 < 2^258): 4-bit m_var accepts up to 15
        {
            let rem_fq = Fq::from(42u64);
            let rem_big = num_bigint_proxy::BigUint512::from_u128(42);

            let coord_5p = p_big.mul_u64(5).add(&rem_big);
            let cs5 = ConstraintSystem::<Fr>::new_ref();
            let limbs5 =
                alloc_fq4_with_ranges(&cs5, Some(coord_5p.to_4limbs_68()), LIMB3_C_BITS).unwrap();
            let _ =
                canonicalize_fqvar4_coord(&cs5, &FqVar4::from_limbs(limbs5), Some(5), Some(rem_fq))
                    .unwrap();
            cs5.finalize();
            assert!(cs5.is_satisfied().unwrap());

            let coord_13p = p_big.mul_u64(13).add(&rem_big);
            let cs13 = ConstraintSystem::<Fr>::new_ref();
            let limbs13 =
                alloc_fq4_with_ranges(&cs13, Some(coord_13p.to_4limbs_68()), LIMB3_C_BITS + 2)
                    .unwrap();
            let _ = canonicalize_fqvar4_coord(
                &cs13,
                &FqVar4::from_limbs(limbs13),
                Some(13),
                Some(rem_fq),
            )
            .unwrap();
            cs13.finalize();
            assert!(cs13.is_satisfied().unwrap());
        }
    }

    #[test]
    fn setup_zkpoce_params_rejects_toy_and_non_arch_a_params() {
        let err_toy = setup_zkpoce_params(&Params::toy_bn254()).unwrap_err();
        assert!(!err_toy.is_empty());
        let err_main = setup_zkpoce_params(&Params::main_bn254()).unwrap_err();
        assert!(!err_main.is_empty());
    }

    /// Returns a nonzero `G2` point of order `10069`.
    fn order_10069_g2_torsion() -> G2Affine {
        let mut q = <ark_bn254::g2::Config as CurveConfig>::COFACTOR.to_vec();
        let mut rem = 0u128;
        for limb in q.iter_mut().rev() {
            let cur = (rem << 64) | u128::from(*limb);
            *limb = (cur / 10_069) as u64;
            rem = cur % 10_069;
        }
        assert_eq!(rem, 0);
        let mut rng = StdRng::seed_from_u64(0x7031);
        loop {
            let x = ark_bn254::Fq2::rand(&mut rng);
            let Some(pt) = G2Affine::get_point_from_x_unchecked(x, false) else {
                continue;
            };
            let t = pt.mul_bigint(Fr::MODULUS).into_affine().mul_bigint(&q);
            if !t.is_zero() {
                let t = t.into_affine();
                assert!(t.mul_bigint([10_069u64]).is_zero());
                return t;
            }
        }
    }

    #[test]
    fn g2_trial_coeffs_cover_min_prime_range_with_bounded_bias() {
        let mut counts = vec![0u32; BN254_G2_COFACTOR_MIN_PRIME as usize];
        for u in 0..=u16::MAX {
            let c = g2_trial_coeff(u.to_le_bytes());
            counts[usize::try_from(c + BN254_G2_COEFF_MAX).unwrap()] += 1;
        }
        assert_eq!(g2_trial_coeff([0, 0]), -BN254_G2_COEFF_MAX);
        assert_eq!(g2_trial_coeff(10_068u16.to_le_bytes()), BN254_G2_COEFF_MAX);
        assert!(counts.iter().all(|&n| n == 6 || n == 7));
        assert_eq!(counts.iter().filter(|&&n| n == 7).count(), 5122);
    }

    #[test]
    fn g2_subgroup_trials_reject_order_10069_components() {
        let t = order_10069_g2_torsion();
        let honest: Vec<G2Affine> = (1..=40u64)
            .map(|k| (G2Affine::generator() * Fr::from(k)).into_affine())
            .collect();
        let accepts = |pts: &[G2Affine], digest: u8| {
            let mut trials = G2SubgroupTrials::new(&[digest; 32]);
            for chunk in pts.chunks(16) {
                trials.add_chunk(chunk);
            }
            trials.verify().is_ok()
        };
        let last = honest.len() - 1;
        for digest in 0..16 {
            assert!(accepts(&honest, digest));
            for (shifts, what) in [
                (vec![(0, t)], "first point + T"),
                (vec![(last, t)], "last point + T"),
                (vec![(0, t), (last, -t)], "(Q0 + T, Q1 - T)"),
            ] {
                let mut bad = honest.clone();
                for (idx, t) in shifts {
                    bad[idx] = (bad[idx] + t).into_affine();
                }
                assert!(!accepts(&bad, digest), "{what}, digest {digest}");
            }
        }
    }
}
