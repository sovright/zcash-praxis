//! Boolean Multivariate Quadratic (`MQ`) one-way commitment directly native to Praxis
//! quadratic gates over BN254 `Fr`.
//!
//! For an `n`-bit secret `x ∈ {0, 1}^n` and public domain context `ctx`, `mq_eval(ctx, x)`
//! evaluates `MQ_NUM_EQUATIONS = 16` pseudorandom rank-`MQ_PRODUCTS_PER_GATE = 7` quadratic
//! equations over `Fr`:
//!
//! ```text
//!   y_k = ∑_{p=0}^{6} ⟨L_{k,p}, x⟩ · ⟨R_{k,p}, x⟩ + ⟨C_k, x⟩   (mod q_BN254)
//! ```
//!
//! Every equation compiles into **exactly 1 Praxis `Gate`** (fitting `U = 8`, `products_max = 7`)
//! with **zero auxiliary variables**. Inverting `mq_eval` on `{0, 1}^128` is an instance of
//! the NP-hard Boolean MQ problem over `F_q`, while binding against collisions holds with
//! soundness `q^{-16} ≈ 2^{-4064}`.

use ark_bn254::Fr;
use ark_ff::{BigInteger, PrimeField, Zero};
use praxis_core::Gate;

use crate::compiler::{BitVar, BooleanRelationBuilder};

/// Number of independent quadratic equations over `Fr` in an MQ commitment.
pub const MQ_NUM_EQUATIONS: usize = 16;

/// Number of bilinear products per MQ gate (fits `U = 8`, `products_max = 7`).
pub const MQ_PRODUCTS_PER_GATE: usize = 7;

struct MqEquationCoeffs {
    left: Vec<Vec<Fr>>,
    right: Vec<Vec<Fr>>,
    linear: Vec<Fr>,
}

fn sample_fr(xof: &mut blake3::OutputReader) -> Fr {
    let mut wide = [0u8; 64];
    xof.fill(&mut wide);
    Fr::from_le_bytes_mod_order(&wide)
}

fn derive_mq_equations(domain_ctx: &[u8], num_bits: usize) -> Vec<MqEquationCoeffs> {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"zcash-praxis/boolean-mq-commit/v1");
    hasher.update(&(num_bits as u64).to_le_bytes());
    hasher.update(&(domain_ctx.len() as u64).to_le_bytes());
    hasher.update(domain_ctx);
    let mut xof = hasher.finalize_xof();

    let mut eqs = Vec::with_capacity(MQ_NUM_EQUATIONS);
    for _ in 0..MQ_NUM_EQUATIONS {
        let mut left = Vec::with_capacity(MQ_PRODUCTS_PER_GATE);
        let mut right = Vec::with_capacity(MQ_PRODUCTS_PER_GATE);
        for _ in 0..MQ_PRODUCTS_PER_GATE {
            let mut l = Vec::with_capacity(num_bits + 1);
            let mut r = Vec::with_capacity(num_bits + 1);
            for _ in 0..=num_bits {
                l.push(sample_fr(&mut xof));
            }
            for _ in 0..=num_bits {
                r.push(sample_fr(&mut xof));
            }
            left.push(l);
            right.push(r);
        }
        let mut linear = Vec::with_capacity(num_bits + 1);
        for _ in 0..=num_bits {
            linear.push(sample_fr(&mut xof));
        }
        eqs.push(MqEquationCoeffs {
            left,
            right,
            linear,
        });
    }
    eqs
}

/// Evaluate the 16 Boolean MQ commitment equations over `Fr` on `bits ∈ {0, 1}^n`.
pub fn mq_commit_eval(domain_ctx: &[u8], bits: &[bool]) -> [Fr; MQ_NUM_EQUATIONS] {
    let eqs = derive_mq_equations(domain_ctx, bits.len());
    let mut out = [Fr::zero(); MQ_NUM_EQUATIONS];
    for (k, eq) in eqs.iter().enumerate() {
        let mut sum = Fr::zero();
        for (l, r) in eq.left.iter().zip(eq.right.iter()) {
            let mut lv = l[0];
            let mut rv = r[0];
            for (i, &b) in bits.iter().enumerate() {
                if b {
                    lv += l[i + 1];
                    rv += r[i + 1];
                }
            }
            sum += lv * rv;
        }
        let mut cv = eq.linear[0];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                cv += eq.linear[i + 1];
            }
        }
        out[k] = sum + cv;
    }
    out
}

/// Enforce `mq_commit_eval(domain_ctx, vars) == target` inside `BooleanRelationBuilder`
/// using `MQ_NUM_EQUATIONS` (16) Praxis gates and **zero** auxiliary Boolean variables.
pub fn mq_commit_enforce(
    builder: &mut BooleanRelationBuilder,
    domain_ctx: &[u8],
    vars: &[BitVar],
    target: &[Fr; MQ_NUM_EQUATIONS],
) {
    let eqs = derive_mq_equations(domain_ctx, vars.len());
    for (k, eq) in eqs.iter().enumerate() {
        // Gate semantics: ∑_p L_p(x) * R_p(x) == linear(x)
        // We want: ∑_p L_p(x) * R_p(x) + C_k(x) == target[k]
        // i.e.:    ∑_p L_p(x) * R_p(x) == (target[k] - C_k[0]) + ∑_i (-C_k[i+1]) * vars[i]
        let mut g = Gate::empty();
        for (l, r) in eq.left.iter().zip(eq.right.iter()) {
            let mut lf = Vec::with_capacity(vars.len() + 1);
            let mut rf = Vec::with_capacity(vars.len() + 1);
            lf.push((0, l[0]));
            rf.push((0, r[0]));
            for (i, &v) in vars.iter().enumerate() {
                lf.push((v.0, l[i + 1]));
                rf.push((v.0, r[i + 1]));
            }
            g.add_product(lf, rf);
        }
        let mut lin = Vec::with_capacity(vars.len() + 1);
        lin.push((0, target[k] - eq.linear[0]));
        for (i, &v) in vars.iter().enumerate() {
            lin.push((v.0, -eq.linear[i + 1]));
        }
        g.linear = lin;
        builder.push_gate(g);
    }
}

/// Encode `Fr` as 64-char lowercase hex (32 little-endian bytes).
pub fn fr_to_hex(x: &Fr) -> String {
    let bytes = x.into_bigint().to_bytes_le();
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Decode `Fr` from a 64-char little-endian hex string.
pub fn fr_from_hex(s: &str) -> Result<Fr, String> {
    if !s.is_ascii() || s.len() != 64 {
        return Err(format!(
            "expected 64 ASCII hex chars for Fr, got {} bytes",
            s.len()
        ));
    }
    let mut bytes = [0u8; 32];
    for (i, (slot, chunk)) in bytes
        .iter_mut()
        .zip(s.as_bytes().as_chunks::<2>().0.iter())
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
    Ok(Fr::from_le_bytes_mod_order(&bytes))
}

/// Encode `[Fr; MQ_NUM_EQUATIONS]` as hex strings for JSON manifests.
pub fn mq_digest_to_hex(digest: &[Fr; MQ_NUM_EQUATIONS]) -> Vec<String> {
    digest.iter().map(fr_to_hex).collect()
}

/// Decode `[Fr; MQ_NUM_EQUATIONS]` from hex strings.
pub fn mq_digest_from_hex(hexes: &[String]) -> Result<[Fr; MQ_NUM_EQUATIONS], String> {
    if hexes.len() != MQ_NUM_EQUATIONS {
        return Err(format!(
            "expected {} MQ digest elements, got {}",
            MQ_NUM_EQUATIONS,
            hexes.len()
        ));
    }
    let mut out = [Fr::zero(); MQ_NUM_EQUATIONS];
    for (i, h) in hexes.iter().enumerate() {
        out[i] = fr_from_hex(h)?;
    }
    Ok(out)
}

/// Convert a 16-byte secret into 128 little-endian bits.
pub fn bytes16_to_bits(secret: &[u8; 16]) -> Vec<bool> {
    let mut bits = Vec::with_capacity(128);
    for &byte in secret {
        for b in 0..8 {
            bits.push(((byte >> b) & 1) == 1);
        }
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use praxis_core::Params;

    #[test]
    fn mq_commit_compiles_with_zero_aux_vars_and_rejects_single_bit_flip() {
        let secret = *b"swap-secret-128!";
        let bits = bytes16_to_bits(&secret);
        let ctx = b"zcash-ironwood-test-context";
        let digest = mq_commit_eval(ctx, &bits);

        let mut b = BooleanRelationBuilder::new();
        let vars: Vec<BitVar> = bits.iter().map(|&bit| b.alloc_bit(bit)).collect();
        mq_commit_enforce(&mut b, ctx, &vars, &digest);

        let params = Params::for_bn254_circuit(128, 16, 8, 16, 4, 2, 4, 4, 4, 5).unwrap();
        let (rel, wit) = b.build(&params).unwrap();
        assert!(rel.is_witness(&wit));

        // Flip any bit -> rejected
        let mut bad = wit;
        bad[1 + 73] = Fr::from(1u64) - bad[1 + 73];
        assert!(!rel.is_witness(&bad));

        // Hex roundtrip
        let hexes = mq_digest_to_hex(&digest);
        let decoded = mq_digest_from_hex(&hexes).unwrap();
        assert_eq!(decoded, digest);
    }

    #[test]
    fn fr_from_hex_rejects_non_ascii_utf8_and_signs_cleanly() {
        let bad64 = format!("0é{}", "0".repeat(61));
        assert_eq!(bad64.len(), 64);
        assert!(fr_from_hex(&bad64).is_err());

        let plus64 = format!("+1{}", "0".repeat(62));
        assert!(fr_from_hex(&plus64).is_err());
    }
}
