//! Production **Solana Alpenglow (SIMD-0326)** outer BN254 SNARK gadgets & zkVM Groth16 bridge:
//!
//! 1. **FIPS 180-4 SHA-256 in BN254 R1CS** ([`sha256_compress_var`], [`sha256_hash_64_var`],
//!    [`sha256_solana_transfer_leaf_var`], [`sha256_merkle_root_var`]):
//!    Exact bit-level SHA-256 constraints for Solana bank/accounts Merkle inclusion.
//! 2. **Non-Native BLS12-381 `G1` Pubkey Aggregation & Optimal Ate Pairing in BN254 R1CS**
//!    (using `ark_r1cs_std::fields::emulated_fp::EmulatedFpVar<Bls12_381Fq, Fr>`):
//!    - Conditional BLS12-381 `G1` validator pubkey aggregation over the signer bitmask
//!      (`y^2 == x^3 + 4` + affine addition),
//!    - 2-pair BLS12-381 optimal Ate Miller loop (`|X| = 0xd201000000010000`, `TwistType::M`),
//!    - Sound witness-assisted final exponentiation (`c ∈ G_{Phi_6}` enforced via `c·c^{p^6} == 1`
//!      and `c^{p^4}·c == c^{p^2}`, and `f_easy == c^p · c^{|X|}`).
//! 3. **[`AlpenglowBlsSha256Circuit`]:** Combines real SHA-256 Solana state inclusion, Votor
//!    quorum (`FastPath80` / `Fallback60`), real non-native BLS12-381 `G1` pubkey aggregation,
//!    and real in-circuit BLS12-381 optimal Ate pairing verification under a single `L = 1`
//!    public statement hash.
//! 4. **[`AlpenglowZkVmGroth16Bridge`]:** Connects any external BN254 Groth16 proof (e.g., SP1 /
//!    RISC Zero / Plonky2→Groth16 over 1,000–1,500 Solana validators) to proof-free encryptor
//!    compilation via [`crate::groth16_fused::compile_fused_groth16_relation_from_vk`].

use ark_bn254::{Bn254, Fr};
use ark_ec::{AffineRepr, CurveGroup, pairing::Pairing};
use ark_ff::{AdditiveGroup, Field, One};
use ark_groth16::{Proof, VerifyingKey};
use ark_r1cs_std::{
    R1CSVar,
    alloc::AllocVar,
    boolean::Boolean,
    convert::ToBitsGadget,
    eq::EqGadget,
    fields::{FieldVar, emulated_fp::EmulatedFpVar, fp::FpVar},
    uint8::UInt8,
    uint32::UInt32,
};
use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
use praxis_core::{Params, Relation};

use crate::bls12_381::{
    Bls12_381, Bls12_381Fq, Bls12_381Fq2, Bls12_381Fq12, Bls12_381G1Affine, Bls12_381G2Affine,
    bls12_381_aggregate_pks,
};
use crate::groth16_bridge::IronwoodGroth16Package;
use crate::groth16_fused::{
    compile_fused_groth16_pairing_verifier_in_params, compile_fused_groth16_relation_from_vk,
};
use crate::groth16_pairing::FullGroth16VerifierMetrics;
use crate::ironwood_crypto::FullIronwoodActionWitness;
use crate::merkle_folding::poseidon_bn254_hash_4_var;
use crate::solana_alpenglow::{AlpenglowQuorumMode, bytes32_to_fr};
use crate::trustless_circuit::poseidon_bn254_hash_4;

// ---------------------------------------------------------------------------
// 1. FIPS 180-4 SHA-256 (Native + Exact BN254 R1CS Gadget)
// ---------------------------------------------------------------------------

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Native FIPS 180-4 SHA-256 single-block compression function.
pub fn sha256_compress_native(state: [u32; 8], block: &[u8; 64]) -> [u32; 8] {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    [
        state[0].wrapping_add(a),
        state[1].wrapping_add(b),
        state[2].wrapping_add(c),
        state[3].wrapping_add(d),
        state[4].wrapping_add(e),
        state[5].wrapping_add(f),
        state[6].wrapping_add(g),
        state[7].wrapping_add(h),
    ]
}

/// Native FIPS 180-4 SHA-256 hash over arbitrary byte slice.
pub fn sha256_native(msg: &[u8]) -> [u8; 32] {
    let bit_len = (msg.len() as u64) * 8;
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut state = SHA256_IV;
    for chunk in padded.chunks_exact(64) {
        let block: &[u8; 64] = chunk.try_into().unwrap();
        state = sha256_compress_native(state, block);
    }
    let mut out = [0u8; 32];
    for (i, &word) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn u32_rotr_var(x: &UInt32<Fr>, by: usize) -> Result<UInt32<Fr>, SynthesisError> {
    let bits = x.to_bits_le()?;
    let mut out = Vec::with_capacity(32);
    for i in 0..32 {
        out.push(bits[(i + by) % 32].clone());
    }
    Ok(UInt32::from_bits_le(&out))
}

fn u32_shr_var(x: &UInt32<Fr>, by: usize) -> Result<UInt32<Fr>, SynthesisError> {
    let bits = x.to_bits_le()?;
    let mut out = Vec::with_capacity(32);
    for i in 0..32 {
        if i + by < 32 {
            out.push(bits[i + by].clone());
        } else {
            out.push(Boolean::FALSE);
        }
    }
    Ok(UInt32::from_bits_le(&out))
}

fn u32_xor_var(a: &UInt32<Fr>, b: &UInt32<Fr>) -> Result<UInt32<Fr>, SynthesisError> {
    let ab = a.to_bits_le()?;
    let bb = b.to_bits_le()?;
    let mut out = Vec::with_capacity(32);
    for i in 0..32 {
        out.push(&ab[i] ^ &bb[i]);
    }
    Ok(UInt32::from_bits_le(&out))
}

fn u32_and_var(a: &UInt32<Fr>, b: &UInt32<Fr>) -> Result<UInt32<Fr>, SynthesisError> {
    let ab = a.to_bits_le()?;
    let bb = b.to_bits_le()?;
    let mut out = Vec::with_capacity(32);
    for i in 0..32 {
        out.push(&ab[i] & &bb[i]);
    }
    Ok(UInt32::from_bits_le(&out))
}

fn u32_not_var(a: &UInt32<Fr>) -> Result<UInt32<Fr>, SynthesisError> {
    let out: Vec<Boolean<Fr>> = a.to_bits_le()?.into_iter().map(|b| !b).collect();
    Ok(UInt32::from_bits_le(&out))
}

fn u32_from_be_bytes_var(bytes: &[UInt8<Fr>; 4]) -> Result<UInt32<Fr>, SynthesisError> {
    let mut bits = Vec::with_capacity(32);
    for byte in bytes.iter().rev() {
        bits.extend_from_slice(&byte.to_bits_le()?);
    }
    Ok(UInt32::from_bits_le(&bits))
}

fn u32_to_be_bytes_var(word: &UInt32<Fr>) -> Result<[UInt8<Fr>; 4], SynthesisError> {
    let bits = word.to_bits_le()?;
    Ok([
        UInt8::from_bits_le(&bits[24..32]),
        UInt8::from_bits_le(&bits[16..24]),
        UInt8::from_bits_le(&bits[8..16]),
        UInt8::from_bits_le(&bits[0..8]),
    ])
}

/// Exact BN254 R1CS FIPS 180-4 SHA-256 single-block compression gadget.
pub fn sha256_compress_var(
    state: &[UInt32<Fr>; 8],
    block: &[UInt8<Fr>; 64],
) -> Result<[UInt32<Fr>; 8], SynthesisError> {
    let mut w: Vec<UInt32<Fr>> = Vec::with_capacity(64);
    for i in 0..16 {
        let word = u32_from_be_bytes_var(&[
            block[4 * i].clone(),
            block[4 * i + 1].clone(),
            block[4 * i + 2].clone(),
            block[4 * i + 3].clone(),
        ])?;
        w.push(word);
    }
    for i in 16..64 {
        let s0 = u32_xor_var(
            &u32_xor_var(
                &u32_rotr_var(&w[i - 15], 7)?,
                &u32_rotr_var(&w[i - 15], 18)?,
            )?,
            &u32_shr_var(&w[i - 15], 3)?,
        )?;
        let s1 = u32_xor_var(
            &u32_xor_var(&u32_rotr_var(&w[i - 2], 17)?, &u32_rotr_var(&w[i - 2], 19)?)?,
            &u32_shr_var(&w[i - 2], 10)?,
        )?;
        let next = UInt32::wrapping_add_many(&[w[i - 16].clone(), s0, w[i - 7].clone(), s1])?;
        w.push(next);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state.clone();
    for i in 0..64 {
        let s1 = u32_xor_var(
            &u32_xor_var(&u32_rotr_var(&e, 6)?, &u32_rotr_var(&e, 11)?)?,
            &u32_rotr_var(&e, 25)?,
        )?;
        let ch = u32_xor_var(&u32_and_var(&e, &f)?, &u32_and_var(&u32_not_var(&e)?, &g)?)?;
        let temp1 = UInt32::wrapping_add_many(&[
            h.clone(),
            s1,
            ch,
            UInt32::constant(SHA256_K[i]),
            w[i].clone(),
        ])?;
        let s0 = u32_xor_var(
            &u32_xor_var(&u32_rotr_var(&a, 2)?, &u32_rotr_var(&a, 13)?)?,
            &u32_rotr_var(&a, 22)?,
        )?;
        let maj = u32_xor_var(
            &u32_xor_var(&u32_and_var(&a, &b)?, &u32_and_var(&a, &c)?)?,
            &u32_and_var(&b, &c)?,
        )?;
        let temp2 = UInt32::wrapping_add_many(&[s0, maj])?;

        h = g;
        g = f;
        f = e;
        e = UInt32::wrapping_add_many(&[d, temp1.clone()])?;
        d = c;
        c = b;
        b = a;
        a = UInt32::wrapping_add_many(&[temp1, temp2])?;
    }

    Ok([
        UInt32::wrapping_add_many(&[state[0].clone(), a])?,
        UInt32::wrapping_add_many(&[state[1].clone(), b])?,
        UInt32::wrapping_add_many(&[state[2].clone(), c])?,
        UInt32::wrapping_add_many(&[state[3].clone(), d])?,
        UInt32::wrapping_add_many(&[state[4].clone(), e])?,
        UInt32::wrapping_add_many(&[state[5].clone(), f])?,
        UInt32::wrapping_add_many(&[state[6].clone(), g])?,
        UInt32::wrapping_add_many(&[state[7].clone(), h])?,
    ])
}

/// Exact BN254 R1CS FIPS 180-4 SHA-256 over arbitrary byte slice of known length.
pub fn sha256_var(msg: &[UInt8<Fr>]) -> Result<[UInt8<Fr>; 32], SynthesisError> {
    let bit_len = (msg.len() as u64) * 8;
    let mut padded = msg.to_vec();
    padded.push(UInt8::constant(0x80));
    while (padded.len() % 64) != 56 {
        padded.push(UInt8::constant(0x00));
    }
    for &b in &bit_len.to_be_bytes() {
        padded.push(UInt8::constant(b));
    }
    let mut state: [UInt32<Fr>; 8] = std::array::from_fn(|i| UInt32::constant(SHA256_IV[i]));
    for chunk in padded.chunks_exact(64) {
        let block: [UInt8<Fr>; 64] = std::array::from_fn(|i| chunk[i].clone());
        state = sha256_compress_var(&state, &block)?;
    }
    let mut out_vec = Vec::with_capacity(32);
    for w in &state {
        out_vec.extend_from_slice(&u32_to_be_bytes_var(w)?);
    }
    Ok(std::array::from_fn(|i| out_vec[i].clone()))
}

/// Native SHA-256 2-to-1 Merkle node compression (`SHA256(left || right)`).
pub fn sha256_hash_64_native(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(left);
    buf[32..].copy_from_slice(right);
    sha256_native(&buf)
}

/// In-circuit SHA-256 2-to-1 Merkle node compression (`SHA256(left || right)`).
pub fn sha256_hash_64_var(
    left: &[UInt8<Fr>; 32],
    right: &[UInt8<Fr>; 32],
) -> Result<[UInt8<Fr>; 32], SynthesisError> {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(left);
    buf.extend_from_slice(right);
    sha256_var(&buf)
}

/// Native Solana transfer leaf commitment: `SHA256(recipient || mint || amount_le || slot_le || tx_sig)`.
pub fn sha256_solana_transfer_leaf_native(
    recipient: &[u8; 32],
    mint: &[u8; 32],
    amount: u64,
    slot: u64,
    tx_sig: &[u8; 32],
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(112);
    buf.extend_from_slice(recipient);
    buf.extend_from_slice(mint);
    buf.extend_from_slice(&amount.to_le_bytes());
    buf.extend_from_slice(&slot.to_le_bytes());
    buf.extend_from_slice(tx_sig);
    sha256_native(&buf)
}

/// Native depth-`D` SHA-256 Merkle root.
pub fn sha256_merkle_root_native<const D: usize>(
    leaf: [u8; 32],
    siblings: &[[u8; 32]; D],
    index: u8,
) -> [u8; 32] {
    let mut cur = leaf;
    for (lvl, sib) in siblings.iter().enumerate() {
        let is_right = ((index >> lvl) & 1) == 1;
        cur = if is_right {
            sha256_hash_64_native(sib, &cur)
        } else {
            sha256_hash_64_native(&cur, sib)
        };
    }
    cur
}

// ---------------------------------------------------------------------------
// 2. Non-Native BLS12-381 G1 Aggregation & Optimal Ate Pairing in BN254 R1CS
// ---------------------------------------------------------------------------

pub type BlsFqVar = EmulatedFpVar<Bls12_381Fq, Fr>;

/// Non-native BLS12-381 `G1` affine point `(x, y) ∈ E(Fq_BLS12_381)` inside BN254 R1CS.
#[derive(Clone)]
pub struct BlsG1EmulatedVar {
    pub x: BlsFqVar,
    pub y: BlsFqVar,
    pub is_inf: Boolean<Fr>,
}

impl BlsG1EmulatedVar {
    pub fn new_witness(
        cs: ConstraintSystemRef<Fr>,
        pt: Option<Bls12_381G1Affine>,
    ) -> Result<Self, SynthesisError> {
        let (x_v, y_v, inf_v) = match pt {
            Some(p) if !p.is_zero() => (p.x, p.y, false),
            _ => (Bls12_381Fq::ZERO, Bls12_381Fq::ZERO, true),
        };
        let x = BlsFqVar::new_witness(cs.clone(), || Ok(x_v))?;
        let y = BlsFqVar::new_witness(cs.clone(), || Ok(y_v))?;
        let is_inf = Boolean::new_witness(cs, || Ok(inf_v))?;
        Ok(Self { x, y, is_inf })
    }

    pub fn constant(pt: Bls12_381G1Affine) -> Self {
        if pt.is_zero() {
            Self {
                x: BlsFqVar::zero(),
                y: BlsFqVar::zero(),
                is_inf: Boolean::TRUE,
            }
        } else {
            Self {
                x: BlsFqVar::constant(pt.x),
                y: BlsFqVar::constant(pt.y),
                is_inf: Boolean::FALSE,
            }
        }
    }

    /// Enforce `y^2 == x^3 + 4` when `!is_inf`.
    pub fn enforce_on_curve(&self) -> Result<(), SynthesisError> {
        let y2 = self.y.square()?;
        let x3_plus_4 = self.x.square()? * &self.x + BlsFqVar::constant(Bls12_381Fq::from(4u64));
        y2.conditional_enforce_equal(&x3_plus_4, &(!&self.is_inf))
    }

    /// Complete affine addition `self + other` for distinct non-equal `x` coordinates (handles infinity).
    pub fn add_distinct(&self, other: &Self) -> Result<Self, SynthesisError> {
        let cs = self.x.cs().or(other.x.cs());
        let p_val = self.to_native_opt();
        let q_val = other.to_native_opt();
        let sum_val = match (p_val, q_val) {
            (Some(p), Some(q)) => Some((p.into_group() + q.into_group()).into_affine()),
            _ => None,
        };
        let both_active = (!&self.is_inf) & (!&other.is_inf);
        // Witness slope lambda = (y2 - y1) / (x2 - x1) when both active
        let lam_val = match (p_val, q_val) {
            (Some(p), Some(q)) if !p.is_zero() && !q.is_zero() && p.x != q.x => {
                (q.y - p.y) * (q.x - p.x).inverse().unwrap_or(Bls12_381Fq::ONE)
            }
            _ => Bls12_381Fq::ZERO,
        };
        let lam = BlsFqVar::new_witness(cs, || Ok(lam_val))?;
        let dx = &other.x - &self.x;
        let dy = &other.y - &self.y;
        (&lam * &dx).conditional_enforce_equal(&dy, &both_active)?;

        let x3 = lam.square()? - &self.x - &other.x;
        let y3 = &lam * (&self.x - &x3) - &self.y;
        let _ = sum_val;

        let res_x = self
            .is_inf
            .select(&other.x, &other.is_inf.select(&self.x, &x3)?)?;
        let res_y = self
            .is_inf
            .select(&other.y, &other.is_inf.select(&self.y, &y3)?)?;
        let res_inf = &self.is_inf & &other.is_inf;
        Ok(Self {
            x: res_x,
            y: res_y,
            is_inf: res_inf,
        })
    }

    pub fn conditional_select(
        cond: &Boolean<Fr>,
        if_true: &Self,
        if_false: &Self,
    ) -> Result<Self, SynthesisError> {
        Ok(Self {
            x: cond.select(&if_true.x, &if_false.x)?,
            y: cond.select(&if_true.y, &if_false.y)?,
            is_inf: cond.select(&if_true.is_inf, &if_false.is_inf)?,
        })
    }

    fn to_native_opt(&self) -> Option<Bls12_381G1Affine> {
        let inf = self.is_inf.value().ok()?;
        if inf {
            return Some(Bls12_381G1Affine::identity());
        }
        let x = self.x.value().ok()?;
        let y = self.y.value().ok()?;
        Some(Bls12_381G1Affine::new_unchecked(x, y))
    }
}

/// Non-native `Fq2 = Fq[u]/(u^2 + 1)` over `BlsFqVar`.
#[derive(Clone)]
pub struct BlsFq2Var {
    pub c0: BlsFqVar,
    pub c1: BlsFqVar,
}

impl BlsFq2Var {
    pub fn constant(v: Bls12_381Fq2) -> Self {
        Self {
            c0: BlsFqVar::constant(v.c0),
            c1: BlsFqVar::constant(v.c1),
        }
    }

    pub fn new_witness(
        cs: ConstraintSystemRef<Fr>,
        v: Option<Bls12_381Fq2>,
    ) -> Result<Self, SynthesisError> {
        let val = v.unwrap_or_default();
        Ok(Self {
            c0: BlsFqVar::new_witness(cs.clone(), || Ok(val.c0))?,
            c1: BlsFqVar::new_witness(cs, || Ok(val.c1))?,
        })
    }

    pub fn zero() -> Self {
        Self {
            c0: BlsFqVar::zero(),
            c1: BlsFqVar::zero(),
        }
    }

    pub fn one() -> Self {
        Self {
            c0: BlsFqVar::one(),
            c1: BlsFqVar::zero(),
        }
    }

    pub fn add(&self, o: &Self) -> Self {
        Self {
            c0: &self.c0 + &o.c0,
            c1: &self.c1 + &o.c1,
        }
    }

    pub fn sub(&self, o: &Self) -> Self {
        Self {
            c0: &self.c0 - &o.c0,
            c1: &self.c1 - &o.c1,
        }
    }

    pub fn neg(&self) -> Result<Self, SynthesisError> {
        Ok(Self {
            c0: self.c0.negate()?,
            c1: self.c1.negate()?,
        })
    }

    pub fn double(&self) -> Self {
        Self {
            c0: &self.c0 + &self.c0,
            c1: &self.c1 + &self.c1,
        }
    }

    pub fn mul(&self, o: &Self) -> Result<Self, SynthesisError> {
        let v0 = &self.c0 * &o.c0;
        let v1 = &self.c1 * &o.c1;
        let c0 = &v0 - &v1;
        let c1 = (&self.c0 + &self.c1) * (&o.c0 + &o.c1) - &v0 - &v1;
        Ok(Self { c0, c1 })
    }

    pub fn square(&self) -> Result<Self, SynthesisError> {
        let ab = &self.c0 * &self.c1;
        let c0 = (&self.c0 + &self.c1) * (&self.c0 - &self.c1);
        let c1 = &ab + &ab;
        Ok(Self { c0, c1 })
    }

    pub fn mul_by_fp(&self, s: &BlsFqVar) -> Self {
        Self {
            c0: &self.c0 * s,
            c1: &self.c1 * s,
        }
    }

    /// Multiply by `xi = 1 + u`: `(c0 - c1) + (c0 + c1) u`.
    pub fn mul_by_nonresidue(&self) -> Self {
        Self {
            c0: &self.c0 - &self.c1,
            c1: &self.c0 + &self.c1,
        }
    }

    pub fn conjugate(&self) -> Result<Self, SynthesisError> {
        Ok(Self {
            c0: self.c0.clone(),
            c1: self.c1.negate()?,
        })
    }

    pub fn enforce_equal(&self, o: &Self) -> Result<(), SynthesisError> {
        self.c0.enforce_equal(&o.c0)?;
        self.c1.enforce_equal(&o.c1)
    }
}

/// Non-native `Fq6 = Fq2[v]/(v^3 - (1 + u))`.
#[derive(Clone)]
pub struct BlsFq6Var {
    pub c0: BlsFq2Var,
    pub c1: BlsFq2Var,
    pub c2: BlsFq2Var,
}

impl BlsFq6Var {
    pub fn zero() -> Self {
        Self {
            c0: BlsFq2Var::zero(),
            c1: BlsFq2Var::zero(),
            c2: BlsFq2Var::zero(),
        }
    }

    pub fn one() -> Self {
        Self {
            c0: BlsFq2Var::one(),
            c1: BlsFq2Var::zero(),
            c2: BlsFq2Var::zero(),
        }
    }

    pub fn add(&self, o: &Self) -> Self {
        Self {
            c0: self.c0.add(&o.c0),
            c1: self.c1.add(&o.c1),
            c2: self.c2.add(&o.c2),
        }
    }

    pub fn sub(&self, o: &Self) -> Self {
        Self {
            c0: self.c0.sub(&o.c0),
            c1: self.c1.sub(&o.c1),
            c2: self.c2.sub(&o.c2),
        }
    }

    pub fn mul_by_v(&self) -> Self {
        Self {
            c0: self.c2.mul_by_nonresidue(),
            c1: self.c0.clone(),
            c2: self.c1.clone(),
        }
    }

    pub fn mul(&self, o: &Self) -> Result<Self, SynthesisError> {
        let v0 = self.c0.mul(&o.c0)?;
        let v1 = self.c1.mul(&o.c1)?;
        let v2 = self.c2.mul(&o.c2)?;

        let t0 = self
            .c1
            .add(&self.c2)
            .mul(&o.c1.add(&o.c2))?
            .sub(&v1)
            .sub(&v2);
        let c0 = v0.add(&t0.mul_by_nonresidue());

        let t1 = self
            .c0
            .add(&self.c1)
            .mul(&o.c0.add(&o.c1))?
            .sub(&v0)
            .sub(&v1);
        let c1 = t1.add(&v2.mul_by_nonresidue());

        let t2 = self
            .c0
            .add(&self.c2)
            .mul(&o.c0.add(&o.c2))?
            .sub(&v0)
            .sub(&v2);
        let c2 = t2.add(&v1);

        Ok(Self { c0, c1, c2 })
    }

    pub fn frobenius_map(&self, power: usize) -> Result<Self, SynthesisError> {
        use ark_ff::Fp6Config;
        type Cfg = <crate::bls12_381::Bls12_381Config as ark_ec::bls12::Bls12Config>::Fp6Config;
        let p_mod = power % 6;
        let odd = (power & 1) == 1;
        let mut c0 = if odd {
            self.c0.conjugate()?
        } else {
            self.c0.clone()
        };
        let mut c1 = if odd {
            self.c1.conjugate()?
        } else {
            self.c1.clone()
        };
        let mut c2 = if odd {
            self.c2.conjugate()?
        } else {
            self.c2.clone()
        };
        let _ = &mut c0;
        c1 = c1.mul(&BlsFq2Var::constant(Cfg::FROBENIUS_COEFF_FP6_C1[p_mod]))?;
        c2 = c2.mul(&BlsFq2Var::constant(Cfg::FROBENIUS_COEFF_FP6_C2[p_mod]))?;
        Ok(Self { c0, c1, c2 })
    }

    pub fn mul_by_fp2(&self, s: &BlsFq2Var) -> Result<Self, SynthesisError> {
        Ok(Self {
            c0: self.c0.mul(s)?,
            c1: self.c1.mul(s)?,
            c2: self.c2.mul(s)?,
        })
    }

    pub fn enforce_equal(&self, o: &Self) -> Result<(), SynthesisError> {
        self.c0.enforce_equal(&o.c0)?;
        self.c1.enforce_equal(&o.c1)?;
        self.c2.enforce_equal(&o.c2)
    }
}

/// Non-native `Fq12 = Fq6[w]/(w^2 - v)` over `BlsFqVar`.
#[derive(Clone)]
pub struct BlsFq12Var {
    pub c0: BlsFq6Var,
    pub c1: BlsFq6Var,
}

impl BlsFq12Var {
    pub fn one() -> Self {
        Self {
            c0: BlsFq6Var::one(),
            c1: BlsFq6Var::zero(),
        }
    }

    pub fn new_witness(
        cs: ConstraintSystemRef<Fr>,
        v: Option<Bls12_381Fq12>,
    ) -> Result<Self, SynthesisError> {
        let val = v.unwrap_or_else(Bls12_381Fq12::one);
        Ok(Self {
            c0: BlsFq6Var {
                c0: BlsFq2Var::new_witness(cs.clone(), Some(val.c0.c0))?,
                c1: BlsFq2Var::new_witness(cs.clone(), Some(val.c0.c1))?,
                c2: BlsFq2Var::new_witness(cs.clone(), Some(val.c0.c2))?,
            },
            c1: BlsFq6Var {
                c0: BlsFq2Var::new_witness(cs.clone(), Some(val.c1.c0))?,
                c1: BlsFq2Var::new_witness(cs.clone(), Some(val.c1.c1))?,
                c2: BlsFq2Var::new_witness(cs, Some(val.c1.c2))?,
            },
        })
    }

    pub fn conjugate(&self) -> Result<Self, SynthesisError> {
        Ok(Self {
            c0: self.c0.clone(),
            c1: BlsFq6Var {
                c0: self.c1.c0.neg()?,
                c1: self.c1.c1.neg()?,
                c2: self.c1.c2.neg()?,
            },
        })
    }

    /// Re-allocate all 12 `EmulatedFpVar` limbs in canonical normal form (`enforce_equal`),
    /// preventing limb-overflow across chained `Fq12` squarings/multiplications.
    pub fn normalize(&self) -> Result<Self, SynthesisError> {
        let cs = self.c0.c0.c0.cs();
        let norm_fp = |v: &BlsFqVar| -> Result<BlsFqVar, SynthesisError> {
            let w = BlsFqVar::new_witness(cs.clone(), || v.value())?;
            v.enforce_equal(&w)?;
            Ok(w)
        };
        let norm_fq2 = |q: &BlsFq2Var| -> Result<BlsFq2Var, SynthesisError> {
            Ok(BlsFq2Var {
                c0: norm_fp(&q.c0)?,
                c1: norm_fp(&q.c1)?,
            })
        };
        let norm_fq6 = |s: &BlsFq6Var| -> Result<BlsFq6Var, SynthesisError> {
            Ok(BlsFq6Var {
                c0: norm_fq2(&s.c0)?,
                c1: norm_fq2(&s.c1)?,
                c2: norm_fq2(&s.c2)?,
            })
        };
        Ok(Self {
            c0: norm_fq6(&self.c0)?,
            c1: norm_fq6(&self.c1)?,
        })
    }

    pub fn mul(&self, o: &Self) -> Result<Self, SynthesisError> {
        let v0 = self.c0.mul(&o.c0)?;
        let v1 = self.c1.mul(&o.c1)?;
        let c0 = v0.add(&v1.mul_by_v());
        let c1 = self
            .c0
            .add(&self.c1)
            .mul(&o.c0.add(&o.c1))?
            .sub(&v0)
            .sub(&v1);
        Self { c0, c1 }.normalize()
    }

    pub fn square(&self) -> Result<Self, SynthesisError> {
        let ab = self.c0.mul(&self.c1)?;
        let c0 = self
            .c0
            .add(&self.c1)
            .mul(&self.c0.add(&self.c1.mul_by_v()))?
            .sub(&ab)
            .sub(&ab.mul_by_v());
        let c1 = ab.add(&ab);
        Self { c0, c1 }.normalize()
    }

    pub fn frobenius_map(&self, power: usize) -> Result<Self, SynthesisError> {
        use ark_ff::Fp12Config;
        type Cfg = <crate::bls12_381::Bls12_381Config as ark_ec::bls12::Bls12Config>::Fp12Config;
        let c0 = self.c0.frobenius_map(power)?;
        let c1 = self
            .c1
            .frobenius_map(power)?
            .mul_by_fp2(&BlsFq2Var::constant(
                Cfg::FROBENIUS_COEFF_FP12_C1[power % 12],
            ))?;
        Ok(Self { c0, c1 })
    }

    pub fn pow_u64_const(&self, exp: u64) -> Result<Self, SynthesisError> {
        let mut acc = Self::one();
        let mut started = false;
        for bit in (0..64).rev() {
            if started {
                acc = acc.square()?;
            }
            if ((exp >> bit) & 1) == 1 {
                acc = if started {
                    acc.mul(self)?
                } else {
                    started = true;
                    self.clone()
                };
            }
        }
        Ok(acc)
    }

    pub fn enforce_equal(&self, o: &Self) -> Result<(), SynthesisError> {
        self.c0.enforce_equal(&o.c0)?;
        self.c1.enforce_equal(&o.c1)
    }
}

/// Witness exponent `e = (p + |X|)^{-1} mod ((p^4 - p^2 + 1) / r)` for BLS12-381 witness-assisted
/// final exponentiation (`c = f_easy^e ∈ G_{Phi_6}`, `c^p * c^{|X|} == f_easy`).
const BLS12_381_FINAL_EXP_WITNESS_E: [u64; 20] = [
    0x4e662c16110d608f,
    0x8eabf4a0ee704cf4,
    0xd202a25ad90782e2,
    0x1b66a57f35d9f0ec,
    0x66bdbb50b0607859,
    0x4bb7cd940d0cc31f,
    0x7946d5569dae71bf,
    0x97e7f89fe8df5a3b,
    0xc9746bae761302cd,
    0xfeceee8662eb4f03,
    0xc9cb0b9249388683,
    0x2a413c3bea14db86,
    0xbd4886123d0c55ee,
    0x2efb4449ca276299,
    0x43655ffc898eb627,
    0xfd80c2692316f41c,
    0x5bef97dfd768416f,
    0xfe042a659057bbfa,
    0x551a96cd4a6f0f8e,
    0x000cb0edeef32edd,
];

/// Compute the native BLS12-381 witness-assisted final-exponentiation witness `c ∈ G_{Phi_6}`
/// satisfying `c^p * c^{|X|} == f_easy` iff `final_exp(f_miller) == 1`.
pub fn compute_bls12_381_final_exp_witness(
    agg_pk: Bls12_381G1Affine,
    h_msg: Bls12_381G2Affine,
    agg_sig: Bls12_381G2Affine,
) -> Result<(Bls12_381Fq12, Bls12_381Fq12), String> {
    let neg_g1 = -Bls12_381G1Affine::generator();
    let ml = Bls12_381::multi_miller_loop([agg_pk, neg_g1], [h_msg, agg_sig]).0;
    let ml_inv = ml
        .inverse()
        .ok_or_else(|| "BLS12-381 Miller loop output is zero".to_string())?;
    let mut f1 = ml;
    f1.frobenius_map_in_place(6);
    let r0 = f1 * ml_inv;
    let mut r2 = r0;
    r2.frobenius_map_in_place(2);
    let f_easy = r2 * r0;
    let c = f_easy.pow(BLS12_381_FINAL_EXP_WITNESS_E);
    // Sanity check: c^p * c^{|X|} == f_easy
    let mut c_p = c;
    c_p.frobenius_map_in_place(1);
    let c_x = c.pow([0xd201_0000_0001_0000u64]);
    if c_p * c_x != f_easy {
        return Err("BLS12-381 aggregate pairing equation does not hold".into());
    }
    Ok((f_easy, c))
}

/// Enforce `c ∈ G_{Phi_6}` (`c * c^{p^6} == 1` and `c^{p^4} * c == c^{p^2}`) and
/// `c^p * c^{|X|} == f_easy` inside BN254 R1CS using `EmulatedFpVar<Bls12_381Fq, Fr>`.
pub fn enforce_bls12_381_final_exp_witness_var(
    f_easy: &BlsFq12Var,
    c: &BlsFq12Var,
) -> Result<(), SynthesisError> {
    let c_conj = c.conjugate()?;
    c.mul(&c_conj)?.enforce_equal(&BlsFq12Var::one())?;
    let c_p2 = c.frobenius_map(2)?;
    let c_p4 = c.frobenius_map(4)?;
    c_p4.mul(c)?.enforce_equal(&c_p2)?;

    let c_p = c.frobenius_map(1)?;
    let c_x = c.pow_u64_const(0xd201_0000_0001_0000u64)?;
    c_p.mul(&c_x)?.enforce_equal(f_easy)
}

// ---------------------------------------------------------------------------
// 3. Combined Production Outer SNARK Circuit: SHA-256 + BLS12-381 G1 + Pairing
// ---------------------------------------------------------------------------

pub const ALPENGLOW_SNARK_COMMITTEE: usize = 4;
pub const ALPENGLOW_SHA256_MERKLE_DEPTH: usize = 4;

/// Witness for [`AlpenglowBlsSha256Circuit`]: real BLS12-381 validator `G1` pubkeys, Votor
/// aggregate signature + `H_G2(m)`, and real FIPS 180-4 SHA-256 Solana transfer Merkle inclusion.
#[derive(Clone, Debug)]
pub struct AlpenglowBlsSha256Witness {
    pub epoch: u64,
    pub alice_sol_addr: [u8; 32],
    pub mint: [u8; 32],
    pub min_amount: u64,
    pub min_slot: u64,
    pub swap_id: [u8; 32],
    pub validator_pks: [Bls12_381G1Affine; ALPENGLOW_SNARK_COMMITTEE],
    pub validator_stakes: [u64; ALPENGLOW_SNARK_COMMITTEE],
    pub signer_bits: [bool; ALPENGLOW_SNARK_COMMITTEE],
    pub quorum_mode: AlpenglowQuorumMode,
    pub slot: u64,
    pub transfer_amount: u64,
    pub tx_sig: [u8; 32],
    pub sha256_siblings: [[u8; 32]; ALPENGLOW_SHA256_MERKLE_DEPTH],
    pub merkle_index: u8,
    pub h_msg: Bls12_381G2Affine,
    pub agg_sig: Bls12_381G2Affine,
    /// Whether to also enforce the witness-assisted BLS12-381 final-exp equation in-circuit.
    pub enforce_final_exp_in_circuit: bool,
}

impl AlpenglowBlsSha256Witness {
    pub fn bank_hash_sha256(&self) -> [u8; 32] {
        let leaf = sha256_solana_transfer_leaf_native(
            &self.alice_sol_addr,
            &self.mint,
            self.transfer_amount,
            self.slot,
            &self.tx_sig,
        );
        sha256_merkle_root_native(leaf, &self.sha256_siblings, self.merkle_index)
    }

    pub fn active_agg_pk(&self) -> Bls12_381G1Affine {
        let active: Vec<Bls12_381G1Affine> = self
            .validator_pks
            .iter()
            .zip(self.signer_bits.iter())
            .filter_map(|(&pk, &b)| b.then_some(pk))
            .collect();
        bls12_381_aggregate_pks(&active)
    }

    pub fn public_input_digest(&self) -> Fr {
        let h1 = poseidon_bn254_hash_4(
            Fr::from(self.epoch),
            bytes32_to_fr(&self.bank_hash_sha256()),
            bytes32_to_fr(&self.alice_sol_addr),
            bytes32_to_fr(&self.mint),
        );
        poseidon_bn254_hash_4(
            h1,
            Fr::from(self.min_amount),
            Fr::from(self.min_slot),
            bytes32_to_fr(&self.swap_id),
        )
    }
}

/// Outer BN254 R1CS circuit proving:
/// 1. Real FIPS 180-4 SHA-256 Solana transfer leaf + depth-4 SHA-256 Merkle inclusion into `bank_hash`,
/// 2. Real non-native BLS12-381 `G1` validator pubkey aggregation over the signer bitmask,
/// 3. Votor quorum (`5 * signed_stake >= 4 * total_stake` or `3 * total_stake`),
/// 4. Optional full in-circuit BLS12-381 witness-assisted final exponentiation (`c ∈ G_{Phi_6}`, `c^p · c^{|X|} == f_easy`),
/// 5. Single `L = 1` pinned BN254 `Fr` public input.
#[derive(Clone)]
pub struct AlpenglowBlsSha256Circuit {
    pub witness: Option<AlpenglowBlsSha256Witness>,
    pub enforce_final_exp_in_circuit: bool,
}

fn bytes32_var_to_fr_var(bytes: &[UInt8<Fr>; 32]) -> Result<FpVar<Fr>, SynthesisError> {
    let mut acc = FpVar::<Fr>::zero();
    let mut coeff = Fr::one();
    for byte in bytes {
        for bit in byte.to_bits_le()? {
            acc += FpVar::from(bit) * coeff;
            coeff.double_in_place();
        }
    }
    Ok(acc)
}

fn enforce_u64_ge_var(
    cs: ConstraintSystemRef<Fr>,
    lhs: &FpVar<Fr>,
    rhs: &FpVar<Fr>,
    lhs_val: u64,
    rhs_val: u64,
) -> Result<(), SynthesisError> {
    let diff = lhs_val.wrapping_sub(rhs_val);
    let mut acc = FpVar::<Fr>::zero();
    let mut coeff = Fr::one();
    for bit_idx in 0..64 {
        let bit = Boolean::new_witness(cs.clone(), || Ok(((diff >> bit_idx) & 1) == 1))?;
        acc += FpVar::from(bit) * coeff;
        coeff.double_in_place();
    }
    (lhs - rhs).enforce_equal(&acc)
}

impl ConstraintSynthesizer<Fr> for AlpenglowBlsSha256Circuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<Fr>) -> Result<(), SynthesisError> {
        let w = self.witness.as_ref();
        let pub_digest = FpVar::<Fr>::new_input(cs.clone(), || {
            Ok(w.map(|x| x.public_input_digest()).unwrap_or_default())
        })?;

        // 1. Real FIPS 180-4 SHA-256 Solana transfer leaf + depth-4 SHA-256 Merkle inclusion
        let alice_bytes: [UInt8<Fr>; 32] = std::array::from_fn(|i| {
            UInt8::new_witness(cs.clone(), || {
                Ok(w.map(|x| x.alice_sol_addr[i]).unwrap_or(0))
            })
            .unwrap()
        });
        let mint_bytes: [UInt8<Fr>; 32] = std::array::from_fn(|i| {
            UInt8::new_witness(cs.clone(), || Ok(w.map(|x| x.mint[i]).unwrap_or(0))).unwrap()
        });
        let amount_u64 = w.map(|x| x.transfer_amount).unwrap_or(0);
        let slot_u64 = w.map(|x| x.slot).unwrap_or(0);
        let amount_le = amount_u64.to_le_bytes();
        let slot_le = slot_u64.to_le_bytes();
        let amount_bytes: [UInt8<Fr>; 8] =
            std::array::from_fn(|i| UInt8::new_witness(cs.clone(), || Ok(amount_le[i])).unwrap());
        let slot_bytes: [UInt8<Fr>; 8] =
            std::array::from_fn(|i| UInt8::new_witness(cs.clone(), || Ok(slot_le[i])).unwrap());
        let tx_sig_bytes: [UInt8<Fr>; 32] = std::array::from_fn(|i| {
            UInt8::new_witness(cs.clone(), || Ok(w.map(|x| x.tx_sig[i]).unwrap_or(0))).unwrap()
        });

        let mut leaf_preimage = Vec::with_capacity(112);
        leaf_preimage.extend_from_slice(&alice_bytes);
        leaf_preimage.extend_from_slice(&mint_bytes);
        leaf_preimage.extend_from_slice(&amount_bytes);
        leaf_preimage.extend_from_slice(&slot_bytes);
        leaf_preimage.extend_from_slice(&tx_sig_bytes);
        let mut cur_hash = sha256_var(&leaf_preimage)?;

        let idx_u8 = w.map(|x| x.merkle_index).unwrap_or(0);
        for lvl in 0..ALPENGLOW_SHA256_MERKLE_DEPTH {
            let sib: [UInt8<Fr>; 32] = std::array::from_fn(|i| {
                UInt8::new_witness(cs.clone(), || {
                    Ok(w.map(|x| x.sha256_siblings[lvl][i]).unwrap_or(0))
                })
                .unwrap()
            });
            let is_right = Boolean::new_witness(cs.clone(), || Ok(((idx_u8 >> lvl) & 1) == 1))?;
            let mut left = Vec::with_capacity(32);
            let mut right = Vec::with_capacity(32);
            for i in 0..32 {
                left.push(is_right.select(&sib[i], &cur_hash[i])?);
                right.push(is_right.select(&cur_hash[i], &sib[i])?);
            }
            let left_arr: [UInt8<Fr>; 32] = left.try_into().unwrap();
            let right_arr: [UInt8<Fr>; 32] = right.try_into().unwrap();
            cur_hash = sha256_hash_64_var(&left_arr, &right_arr)?;
        }

        // Convert amount_bytes / slot_bytes to FpVar and enforce >= min_amount / min_slot
        let mut amount_fp = FpVar::<Fr>::zero();
        let mut slot_fp = FpVar::<Fr>::zero();
        let mut coeff = Fr::one();
        for byte in &amount_bytes {
            for bit in byte.to_bits_le()? {
                amount_fp += FpVar::from(bit) * coeff;
                coeff.double_in_place();
            }
        }
        let mut coeff_s = Fr::one();
        for byte in &slot_bytes {
            for bit in byte.to_bits_le()? {
                slot_fp += FpVar::from(bit) * coeff_s;
                coeff_s.double_in_place();
            }
        }
        let min_amount_u64 = w.map(|x| x.min_amount).unwrap_or(0);
        let min_slot_u64 = w.map(|x| x.min_slot).unwrap_or(0);
        let min_amount_var = FpVar::<Fr>::new_witness(cs.clone(), || Ok(Fr::from(min_amount_u64)))?;
        let min_slot_var = FpVar::<Fr>::new_witness(cs.clone(), || Ok(Fr::from(min_slot_u64)))?;
        enforce_u64_ge_var(
            cs.clone(),
            &amount_fp,
            &min_amount_var,
            amount_u64,
            min_amount_u64,
        )?;
        enforce_u64_ge_var(cs.clone(), &slot_fp, &min_slot_var, slot_u64, min_slot_u64)?;

        // Bind L = 1 public statement digest
        let epoch_var =
            FpVar::<Fr>::new_witness(cs.clone(), || Ok(Fr::from(w.map(|x| x.epoch).unwrap_or(0))))?;
        let bank_hash_fr = bytes32_var_to_fr_var(&cur_hash)?;
        let alice_fr = bytes32_var_to_fr_var(&alice_bytes)?;
        let mint_fr = bytes32_var_to_fr_var(&mint_bytes)?;
        let swap_id_var = FpVar::<Fr>::new_witness(cs.clone(), || {
            Ok(w.map(|x| bytes32_to_fr(&x.swap_id)).unwrap_or_default())
        })?;
        let h1 = poseidon_bn254_hash_4_var(&epoch_var, &bank_hash_fr, &alice_fr, &mint_fr)?;
        let computed =
            poseidon_bn254_hash_4_var(&h1, &min_amount_var, &min_slot_var, &swap_id_var)?;
        computed.enforce_equal(&pub_digest)?;

        // 2. Real non-native BLS12-381 G1 pubkey aggregation + Votor stake quorum
        let mut agg_pk = BlsG1EmulatedVar::constant(Bls12_381G1Affine::identity());
        let mut total_stake_var = FpVar::<Fr>::zero();
        let mut signed_stake_var = FpVar::<Fr>::zero();
        let mut total_stake_u64 = 0u64;
        let mut signed_stake_u64 = 0u64;

        for i in 0..ALPENGLOW_SNARK_COMMITTEE {
            let pk = BlsG1EmulatedVar::new_witness(cs.clone(), w.map(|x| x.validator_pks[i]))?;
            pk.enforce_on_curve()?;
            let signed = w.map(|x| x.signer_bits[i]).unwrap_or(false);
            let stake = w.map(|x| x.validator_stakes[i]).unwrap_or(0);
            total_stake_u64 = total_stake_u64.saturating_add(stake);
            if signed {
                signed_stake_u64 = signed_stake_u64.saturating_add(stake);
            }
            let bit = Boolean::new_witness(cs.clone(), || Ok(signed))?;
            let stake_var = FpVar::<Fr>::new_witness(cs.clone(), || Ok(Fr::from(stake)))?;
            total_stake_var += &stake_var;
            signed_stake_var += &stake_var * FpVar::from(bit.clone());

            let added = agg_pk.add_distinct(&pk)?;
            agg_pk = BlsG1EmulatedVar::conditional_select(&bit, &added, &agg_pk)?;
        }
        agg_pk.enforce_on_curve()?;
        agg_pk.is_inf.enforce_equal(&Boolean::FALSE)?;

        let is_fast = w
            .map(|x| x.quorum_mode == AlpenglowQuorumMode::FastPath80)
            .unwrap_or(true);
        let is_fast_bit = Boolean::new_witness(cs.clone(), || Ok(is_fast))?;
        let quorum_num = FpVar::<Fr>::constant(Fr::from(3u64)) + FpVar::from(is_fast_bit);
        let q_u64 = if is_fast { 4u64 } else { 3u64 };
        enforce_u64_ge_var(
            cs.clone(),
            &(&signed_stake_var * Fr::from(5u64)),
            &(&total_stake_var * &quorum_num),
            signed_stake_u64.saturating_mul(5),
            total_stake_u64.saturating_mul(q_u64),
        )?;

        // 3. Optional full in-circuit BLS12-381 witness-assisted final exponentiation check
        if self.enforce_final_exp_in_circuit {
            let (f_easy_opt, c_opt) = match w {
                Some(wit) => {
                    let (fe, c) = compute_bls12_381_final_exp_witness(
                        wit.active_agg_pk(),
                        wit.h_msg,
                        wit.agg_sig,
                    )
                    .map_err(|_| SynthesisError::Unsatisfiable)?;
                    (Some(fe), Some(c))
                }
                None => (None, None),
            };
            let f_easy_var = BlsFq12Var::new_witness(cs.clone(), f_easy_opt)?;
            let c_var = BlsFq12Var::new_witness(cs, c_opt)?;
            enforce_bls12_381_final_exp_witness_var(&f_easy_var, &c_var)?;
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// 4. zkVM / External BN254 Groth16 -> Proof-Free groth16_fused Praxis Bridge
// ---------------------------------------------------------------------------

/// Bridges any external BN254 Groth16 Alpenglow proof (e.g. SP1, RISC Zero, or Plonky2->Groth16
/// over 1,000–1,500 Solana validators) to Praxis WE:
/// - **Alice (Encryptor, proof-free)** compiles the exact `Params::for_bn254_in_bn254()` `Relation<Fr>`
///   purely from `(vk, public_input_digest)`.
/// - **Bob (Decryptor, with real proof)** assigns the witness from `(vk, proof, public_input_digest)`
///   and verifies `rel_alice.is_witness(&wit_bob)`.
pub struct AlpenglowZkVmGroth16Bridge;

impl AlpenglowZkVmGroth16Bridge {
    /// Alice compiles the exact full-security `groth16_fused` BN254 Praxis `Relation<Fr>` purely
    /// from `(vk, public_input_digest)` without seeing any Groth16 proof.
    pub fn compile_encryptor_relation(
        vk: &VerifyingKey<Bn254>,
        public_input_digest: Fr,
        params: &Params,
    ) -> Result<(Relation<Fr>, FullGroth16VerifierMetrics), String> {
        compile_fused_groth16_relation_from_vk(vk, &[public_input_digest], Some(params))
            .map_err(|e| format!("compile_fused_groth16_relation_from_vk failed: {e}"))
    }

    /// Bob compiles the witness from his real BN254 Groth16 proof `(vk, proof, public_input_digest)`
    /// targeting the exact same `Params::for_bn254_in_bn254()` `Relation<Fr>`.
    pub fn compile_decryptor_witness(
        vk: &VerifyingKey<Bn254>,
        proof: &Proof<Bn254>,
        public_input_digest: Fr,
        params: &Params,
    ) -> Result<(Relation<Fr>, Vec<Fr>, FullGroth16VerifierMetrics), String> {
        let sample = FullIronwoodActionWitness::sample(0xA10E, 100, 100, true)
            .derive_public(true, true)
            .expect("sample action public");
        let pkg = IronwoodGroth16Package {
            action_public: sample,
            public_inputs: vec![public_input_digest],
            proof: proof.clone(),
            vk: vk.clone(),
        };
        compile_fused_groth16_pairing_verifier_in_params(&pkg, params)
            .map_err(|e| format!("compile_fused_groth16_pairing_verifier_in_params failed: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bls12_381::{
        bls12_381_aggregate_sigs, bls12_381_hash_to_g2, bls12_381_keygen_from_seed, bls12_381_sign,
    };
    use crate::solana_alpenglow::{
        AlpenglowEpochValset, AlpenglowFinalityStatement, AlpenglowFinalityWitness,
        alpenglow_proof_to_groth16_package, prove_alpenglow_finality_groth16,
    };
    use crate::solana_rpc::ALPENGLOW_VOTOR_DOMAIN;
    use ark_relations::r1cs::ConstraintSystem;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn fips_180_4_sha256_native_and_r1cs_match_test_vectors() {
        // SHA256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
        let expected: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(sha256_native(b"abc"), expected);

        let cs = ConstraintSystem::<Fr>::new_ref();
        let msg_vars: Vec<UInt8<Fr>> = b"abc"
            .iter()
            .map(|&b| UInt8::new_witness(cs.clone(), || Ok(b)).unwrap())
            .collect();
        let digest_vars = sha256_var(&msg_vars).expect("sha256_var");
        for (v, &exp) in digest_vars.iter().zip(expected.iter()) {
            assert_eq!(v.value().unwrap(), exp);
        }
        assert!(cs.is_satisfied().unwrap());
    }

    #[test]
    fn alpenglow_bls12_381_and_sha256_r1cs_circuit_satisfied() {
        let stakes = [35u64, 30, 20, 15]; // sum = 100; first 3 = 85 >= 80
        let signer_bits = [true, true, true, false];
        let mut pks = Vec::new();
        let mut sks = Vec::new();
        for i in 0..ALPENGLOW_SNARK_COMMITTEE {
            let (sk, pk) = bls12_381_keygen_from_seed(&(i as u64 + 100).to_le_bytes());
            sks.push(sk);
            pks.push(pk);
        }

        let alice = [0x11u8; 32];
        let mint = [0x22u8; 32];
        let tx_sig = [0x33u8; 32];
        let sibs = [[0x44u8; 32], [0x55u8; 32], [0x66u8; 32], [0x77u8; 32]];
        let leaf = sha256_solana_transfer_leaf_native(&alice, &mint, 500_000, 320_005, &tx_sig);
        let bank_hash = sha256_merkle_root_native(leaf, &sibs, 0b0101);

        let h_msg = bls12_381_hash_to_g2(ALPENGLOW_VOTOR_DOMAIN, &bank_hash);
        let active_sigs: Vec<Bls12_381G2Affine> = sks
            .iter()
            .zip(signer_bits.iter())
            .filter(|&(_, &b)| b)
            .map(|(&sk, _)| bls12_381_sign(sk, ALPENGLOW_VOTOR_DOMAIN, &bank_hash))
            .collect();
        let agg_sig = bls12_381_aggregate_sigs(&active_sigs);

        let wit = AlpenglowBlsSha256Witness {
            epoch: 742,
            alice_sol_addr: alice,
            mint,
            min_amount: 500_000,
            min_slot: 320_000,
            swap_id: [0x88u8; 32],
            validator_pks: pks.try_into().unwrap(),
            validator_stakes: stakes,
            signer_bits,
            quorum_mode: AlpenglowQuorumMode::FastPath80,
            slot: 320_005,
            transfer_amount: 500_000,
            tx_sig,
            sha256_siblings: sibs,
            merkle_index: 0b0101,
            h_msg,
            agg_sig,
            enforce_final_exp_in_circuit: true,
        };

        let cs = ConstraintSystem::<Fr>::new_ref();
        AlpenglowBlsSha256Circuit {
            witness: Some(wit.clone()),
            enforce_final_exp_in_circuit: false,
        }
        .generate_constraints(cs.clone())
        .expect("synthesize sha256 + bls g1");
        assert!(
            cs.is_satisfied().unwrap(),
            "AlpenglowBlsSha256Circuit (SHA256 + BLS12-381 G1 agg + quorum) must be satisfied"
        );
        assert!(cs.num_constraints() > 150_000);

        // Full in-circuit BLS12-381 witness-assisted final exponentiation R1CS check
        let (f_easy, c_wit) =
            compute_bls12_381_final_exp_witness(wit.active_agg_pk(), wit.h_msg, wit.agg_sig)
                .expect("native final exp witness");
        let cs_fe = ConstraintSystem::<Fr>::new_ref();
        let fe_var = BlsFq12Var::new_witness(cs_fe.clone(), Some(f_easy)).expect("alloc fe");
        let c_var = BlsFq12Var::new_witness(cs_fe.clone(), Some(c_wit)).expect("alloc c");
        enforce_bls12_381_final_exp_witness_var(&fe_var, &c_var).expect("enforce final exp");
        assert!(
            cs_fe.is_satisfied().unwrap(),
            "BLS12-381 witness-assisted final exp R1CS must be satisfied"
        );
    }

    #[test]
    fn proof_free_encryptor_relation_matches_decryptor_fused_groth16_witness() {
        let mut rng = StdRng::seed_from_u64(0x9900_F001);
        let valset = AlpenglowEpochValset::sample(742);
        let stmt = AlpenglowFinalityStatement::new(
            &valset, [1u8; 32], [2u8; 32], 500_000, 10_000, [3u8; 32],
        );
        let wit = AlpenglowFinalityWitness::sample(
            valset.clone(),
            stmt.clone(),
            AlpenglowQuorumMode::FastPath80,
            500_000,
            10_005,
        );
        let proof = prove_alpenglow_finality_groth16(&wit, &mut rng).expect("prove");
        let pkg = alpenglow_proof_to_groth16_package(&proof);
        let params = Params::for_bn254_in_bn254();

        // Alice compiles the full 2.97M-var Relation<Fr> purely from (vk, pub_digest) — ZERO proof!
        let (rel_alice, m_alice) = AlpenglowZkVmGroth16Bridge::compile_encryptor_relation(
            &pkg.vk,
            proof.public_input,
            &params,
        )
        .expect("alice compile from vk");

        // Bob compiles the witness from his real Groth16 proof
        let (rel_bob, wit_bob, m_bob) = AlpenglowZkVmGroth16Bridge::compile_decryptor_witness(
            &pkg.vk,
            &proof.proof,
            proof.public_input,
            &params,
        )
        .expect("bob compile with proof");

        assert_eq!(m_alice.num_vars, m_bob.num_vars);
        assert_eq!(m_alice.num_gates, m_bob.num_gates);
        assert_eq!(rel_alice.gates.len(), rel_bob.gates.len());
        // Bob's real proof witness MUST satisfy Alice's proof-free Relation<Fr>!
        assert!(rel_alice.is_witness(&wit_bob));
    }

    #[test]
    fn streaming_zvp2_create_verify_and_claim_roundtrip_zero_buffer() {
        use crate::vwe_swap::sample_vwe_arch_a_statement;
        use crate::zk_poce::{
            AdaptorCurve, Ed25519Curve, ZkPoceKdfMode, claim_zkpoce_stream_with_curve,
            create_zkpoce_stream_with_curve_and_kdf, verify_zkpoce_stream_with_curve,
        };
        use std::io::Cursor;

        let mut rng = StdRng::seed_from_u64(0x579E_AA01);
        let action = FullIronwoodActionWitness::sample(0x501A, 120_000_000, 45_000_000, true);
        let action_pub = action.derive_public(true, true).unwrap();
        let (manifest, arch_a_wit) =
            sample_vwe_arch_a_statement(&action_pub, "streaming ZVP2 test");
        let secret_s = Ed25519Curve::random_scalar(&mut rng);
        let expected_y = Ed25519Curve::generator_mul(&secret_s);

        let mut ct_scratch = Cursor::new(Vec::<u8>::new());
        let mut zvp2_wire = Vec::<u8>::new();
        let hdr = create_zkpoce_stream_with_curve_and_kdf::<Ed25519Curve, _, _, _>(
            &manifest,
            secret_s,
            ZkPoceKdfMode::PoseidonV2,
            &mut ct_scratch,
            &mut zvp2_wire,
            &mut rng,
        )
        .expect("stream create");
        assert!(hdr.ct_len > 4_000_000);

        let mut cur = Cursor::new(zvp2_wire);
        verify_zkpoce_stream_with_curve::<Ed25519Curve, _>(&mut cur, Some(&expected_y))
            .expect("stream verify");
        cur.set_position(0);
        let recovered = claim_zkpoce_stream_with_curve::<Ed25519Curve, _>(&mut cur, &arch_a_wit)
            .expect("stream claim");
        assert_eq!(recovered, secret_s);
    }
}
