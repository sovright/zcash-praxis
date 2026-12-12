use ark_bn254::Fr as Bn254Fr;
use ark_ff::PrimeField;
use ff::PrimeField as FfPrimeField;
use group::GroupEncoding;
use pasta_curves::pallas;
use serde::{Deserialize, Serialize};

/// Ironwood / Orchard Merkle tree depth (`Zcash.Circuits.Specs.merkleDepth`).
pub const MERKLE_DEPTH: usize = 32;

/// Ironwood Action public inputs, mirroring `Zcash.Circuits.Specs.ActionPublic`
/// in `zcash/ironwood` (`Zcash/Circuits/Specs/Types.lean`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IronwoodActionPublic {
    /// Merkle tree anchor `rt` in Pallas base field `F_p`.
    pub rt: pallas::Base,
    /// Net value commitment `cv_net` on Pallas.
    pub cv_net: pallas::Point,
    /// Revealed nullifier `nf_old` in `F_p`.
    pub nf_old: pallas::Base,
    /// Randomized spend validating key `rk` on Pallas.
    pub rk: pallas::Point,
    /// Extracted note commitment x-coordinate `cm_x` in `F_p`.
    pub cm_x: pallas::Base,
    /// Whether spends are enabled for this bundle.
    pub enable_spends: bool,
    /// Whether outputs are enabled for this bundle.
    pub enable_outputs: bool,
}

/// Ironwood note fields, mirroring `Zcash.Circuits.Specs.Note`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IronwoodNote {
    pub d: pallas::Base,
    pub pk_d: pallas::Point,
    pub value: u64,
    pub rho: pallas::Base,
    pub rseed: pallas::Base,
}

/// Depth-32 Ironwood Merkle path, mirroring `Zcash.Circuits.Specs.MerklePath`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IronwoodMerklePath {
    pub siblings: [pallas::Base; MERKLE_DEPTH],
    pub pos: [bool; MERKLE_DEPTH],
}

impl IronwoodActionPublic {
    /// Canonical 256-bit BLAKE3 commitment to all public fields of an Ironwood Action.
    pub fn canonical_bytes(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"zcash-praxis/ironwood/action-public/v1");
        h.update(self.rt.to_repr().as_ref());
        h.update(self.cv_net.to_bytes().as_ref());
        h.update(self.nf_old.to_repr().as_ref());
        h.update(self.rk.to_bytes().as_ref());
        h.update(self.cm_x.to_repr().as_ref());
        h.update(&[self.enable_spends as u8, self.enable_outputs as u8]);
        *h.finalize().as_bytes()
    }

    /// Map the Ironwood Action public inputs into a BN254 `Fr` public-input digest
    /// for outer BN254 Groth16 / Praxis statements.
    pub fn digest_bn254(&self) -> Bn254Fr {
        Bn254Fr::from_le_bytes_mod_order(&self.canonical_bytes())
    }
}

/// Convert a Pallas base field element into a BN254 scalar via canonical little-endian reduction
/// (for domain-separated outer-circuit commitments; non-native arithmetic gadgets should instead
/// represent Pallas limbs directly).
pub fn pallas_base_to_bn254_digest(x: &pallas::Base) -> Bn254Fr {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/ironwood/pallas-fp/v1");
    h.update(x.to_repr().as_ref());
    Bn254Fr::from_le_bytes_mod_order(h.finalize().as_bytes())
}

// ---------------------------------------------------------------------------
// Zcash RPC (`zcashd` / `zebra` `getrawtransaction`) Orchard/Ironwood JSON import
// ---------------------------------------------------------------------------

/// `orchard.flags` object from `zcashd` / `zebra` `getrawtransaction` verbose JSON.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZcashRpcOrchardFlags {
    #[serde(rename = "enableSpends")]
    pub enable_spends: bool,
    #[serde(rename = "enableOutputs")]
    pub enable_outputs: bool,
}

/// Single action entry in `orchard.actions[]` from `zcashd` / `zebra` `getrawtransaction` JSON.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZcashRpcOrchardAction {
    /// Net value commitment `cv` (32-byte compressed Pallas point, hex).
    pub cv: String,
    /// Revealed nullifier `nf` (32-byte little-endian Pallas `Fp`, hex).
    pub nullifier: String,
    /// Randomized spend validating key `rk` (32-byte compressed Pallas point, hex).
    pub rk: String,
    /// Extracted note commitment `cm_x` (32-byte little-endian Pallas `Fp`, hex).
    pub cmx: String,
}

/// `orchard` bundle object from `zcashd` / `zebra` `getrawtransaction` JSON.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZcashRpcOrchardBundle {
    pub anchor: String,
    pub flags: ZcashRpcOrchardFlags,
    pub actions: Vec<ZcashRpcOrchardAction>,
}

fn hex_decode_32(s: &str) -> Result<[u8; 32], String> {
    let trimmed = s.strip_prefix("0x").unwrap_or(s);
    if !trimmed.is_ascii() || trimmed.len() != 64 {
        return Err(format!(
            "expected 64 ASCII hex chars, got {} bytes",
            trimmed.len()
        ));
    }
    let mut out = [0u8; 32];
    for (i, (slot, chunk)) in out
        .iter_mut()
        .zip(trimmed.as_bytes().as_chunks::<2>().0.iter())
        .enumerate()
    {
        let pair =
            std::str::from_utf8(chunk).map_err(|e| format!("non-UTF8 hex at byte {i}: {e}"))?;
        if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid hex byte at {i}: '{pair}'"));
        }
        *slot =
            u8::from_str_radix(pair, 16).map_err(|e| format!("invalid hex byte at {i}: {e}"))?;
    }
    Ok(out)
}

fn hex_encode_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

impl IronwoodActionPublic {
    /// Parse an [`IronwoodActionPublic`] directly from a `zcashd` / `zebra` `orchard` RPC
    /// bundle JSON object at `action_index`.
    pub fn from_zcash_rpc_bundle(
        bundle: &ZcashRpcOrchardBundle,
        action_index: usize,
    ) -> Result<Self, String> {
        let act = bundle
            .actions
            .get(action_index)
            .ok_or_else(|| format!("action_index {action_index} out of bounds"))?;
        let rt_bytes = hex_decode_32(&bundle.anchor)?;
        let cv_bytes = hex_decode_32(&act.cv)?;
        let nf_bytes = hex_decode_32(&act.nullifier)?;
        let rk_bytes = hex_decode_32(&act.rk)?;
        let cmx_bytes = hex_decode_32(&act.cmx)?;

        let rt = Option::<pallas::Base>::from(pallas::Base::from_repr(rt_bytes))
            .ok_or_else(|| "non-canonical anchor Pallas Fp".to_string())?;
        let cv_net = Option::<pallas::Point>::from(pallas::Point::from_bytes(&cv_bytes))
            .ok_or_else(|| "invalid compressed Pallas point for cv".to_string())?;
        let nf_old = Option::<pallas::Base>::from(pallas::Base::from_repr(nf_bytes))
            .ok_or_else(|| "non-canonical nullifier Pallas Fp".to_string())?;
        let rk = Option::<pallas::Point>::from(pallas::Point::from_bytes(&rk_bytes))
            .ok_or_else(|| "invalid compressed Pallas point for rk".to_string())?;
        let cm_x = Option::<pallas::Base>::from(pallas::Base::from_repr(cmx_bytes))
            .ok_or_else(|| "non-canonical cmx Pallas Fp".to_string())?;

        Ok(Self {
            rt,
            cv_net,
            nf_old,
            rk,
            cm_x,
            enable_spends: bundle.flags.enable_spends,
            enable_outputs: bundle.flags.enable_outputs,
        })
    }

    /// Export this [`IronwoodActionPublic`] as a single-action `zcashd` / `zebra` RPC bundle JSON.
    pub fn to_zcash_rpc_bundle(&self) -> ZcashRpcOrchardBundle {
        ZcashRpcOrchardBundle {
            anchor: hex_encode_bytes(self.rt.to_repr().as_ref()),
            flags: ZcashRpcOrchardFlags {
                enable_spends: self.enable_spends,
                enable_outputs: self.enable_outputs,
            },
            actions: vec![ZcashRpcOrchardAction {
                cv: hex_encode_bytes(self.cv_net.to_bytes().as_ref()),
                nullifier: hex_encode_bytes(self.nf_old.to_repr().as_ref()),
                rk: hex_encode_bytes(self.rk.to_bytes().as_ref()),
                cmx: hex_encode_bytes(self.cm_x.to_repr().as_ref()),
            }],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ironwood_crypto::FullIronwoodActionWitness;

    #[test]
    fn zcash_rpc_orchard_bundle_json_roundtrips_exactly() {
        let wit = FullIronwoodActionWitness::sample(4242, 120_000_000, 45_000_000, true);
        let orig = wit.derive_public(true, true).unwrap();
        let rpc_bundle = orig.to_zcash_rpc_bundle();
        let json = serde_json::to_string(&rpc_bundle).unwrap();
        let parsed_bundle: ZcashRpcOrchardBundle = serde_json::from_str(&json).unwrap();
        let decoded = IronwoodActionPublic::from_zcash_rpc_bundle(&parsed_bundle, 0).unwrap();
        assert_eq!(decoded, orig);
    }

    #[test]
    fn from_zcash_rpc_bundle_rejects_non_ascii_utf8_cleanly() {
        let wit = FullIronwoodActionWitness::sample(4243, 120_000_000, 45_000_000, true);
        let orig = wit.derive_public(true, true).unwrap();
        let base_bundle = orig.to_zcash_rpc_bundle();
        let bad64 = format!("0é{}", "0".repeat(61));
        assert_eq!(bad64.len(), 64);

        for field in ["anchor", "cv", "nullifier", "rk", "cmx"] {
            let mut b = base_bundle.clone();
            match field {
                "anchor" => b.anchor = bad64.clone(),
                "cv" => b.actions[0].cv = bad64.clone(),
                "nullifier" => b.actions[0].nullifier = bad64.clone(),
                "rk" => b.actions[0].rk = bad64.clone(),
                "cmx" => b.actions[0].cmx = bad64.clone(),
                _ => unreachable!(),
            }
            assert!(
                IronwoodActionPublic::from_zcash_rpc_bundle(&b, 0).is_err(),
                "expected Err for non-ASCII UTF-8 in {field}"
            );
        }
    }
}
