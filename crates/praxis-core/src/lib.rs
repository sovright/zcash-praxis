//! Core implementation of the Praxis practical witness encryption scheme,
//! aligned with the Lean 4 formalization `psivesely/praxis-lean`.

mod coop;
pub mod dec;
pub mod enc;
pub mod error;
pub mod forms;
#[cfg(feature = "gpu")]
pub use ark_bn254_metal as gpu;
mod decompress;
pub mod grid;
pub mod groups;
pub mod keys;
pub mod koshelev;
pub mod kummer;
mod memory;
pub mod params;
pub mod prof;
pub mod published;
pub mod qap;
pub mod relation;
pub mod search;
pub mod stack;
mod trace_bsgs;
pub mod wire;

pub use dec::decrypt;
pub use enc::{Ciphertext, Coins, PublicParams, SparsePublicParams, encrypt, encrypt_with_coins};
pub use error::{PraxisError, Result};
pub use forms::{Blake3FormOracle, FormOracle, Seed};
pub use groups::{
    BilinearGroups, Bn254Groups, Bw6761Groups, ExpGroups, ExpGroupsBw6761, ExpGroupsFor,
};
pub use keys::{Blake3Kdf, Header, Kdf, Msg};
pub use memory::MemoryPreset;
pub use params::{CurveId, MAX_SAFE_D_DEG, MAX_SAFE_GATES, MAX_SAFE_N, MAX_SAFE_VARS, Params};
pub use qap::{QapData, QapTauEval, RowPoints, SparseQap};
pub use relation::{Gate, Relation, SparseForm};
pub use search::{find_t_auto, find_t_bsgs, find_t_kangaroo, find_t_kangaroo_parallel};
pub use wire::{
    DecryptOptions, WIRE_HEADER_BYTES, WIRE_HEADER_BYTES_V2, WIRE_VERSION,
    WIRE_VERSION_BN254_COMPACT, WIRE_VERSION_BN254_KOSHELEV, WIRE_VERSION_BW6_761_COMPACT,
    WIRE_VERSION_V2, checked_wire_byte_len_v2, decrypt_streaming_bn254,
    decrypt_streaming_bn254_compact, decrypt_streaming_bn254_compact_with_options,
    decrypt_streaming_bn254_koshelev, decrypt_streaming_bn254_koshelev_with_options,
    decrypt_streaming_bn254_with_options, decrypt_streaming_bw6_761,
    decrypt_streaming_bw6_761_compact, encrypt_streaming_bn254, encrypt_streaming_bn254_compact,
    encrypt_streaming_bn254_compact_with_coins, encrypt_streaming_bn254_compact_with_memory,
    encrypt_streaming_bn254_koshelev, encrypt_streaming_bn254_koshelev_with_coins,
    encrypt_streaming_bn254_koshelev_with_memory, encrypt_streaming_bn254_with_coins,
    encrypt_streaming_bn254_with_memory, encrypt_streaming_bw6_761,
    encrypt_streaming_bw6_761_compact, encrypt_streaming_bw6_761_compact_with_coins,
    encrypt_streaming_bw6_761_with_coins, params_fingerprint, params_fingerprint_v2,
    read_ciphertext_bn254, read_ciphertext_bn254_v2, read_ciphertext_bw6_761,
    transcode_bn254_v1_to_compact, wire_byte_len, wire_byte_len_bn254_compact,
    wire_byte_len_bn254_koshelev, wire_byte_len_bw6_761_compact, wire_byte_len_v2,
    write_ciphertext_bn254, write_ciphertext_bn254_v2, write_ciphertext_bw6_761,
};

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::Fr;
    use ark_ff::One;
    use rand::{SeedableRng, rngs::StdRng};

    /// Build a toy relation over `N = 4` Boolean bits `(b1, b2, b3, b4)`:
    /// - Gate 0: `b1 * b2 = b3`
    /// - Gate 1: `b1 + b2 - b4 = 1` (linear constraint: `(0) = 1 * (b1 + b2 - b4 - 1)`)
    /// - Gate 2: `(b1 + b3) * b4 = b2`
    /// - Gate 3: empty
    ///
    /// Valid witness: `b = [1, 1, 1, 1]` ->
    /// - `1*1 = 1` ok
    /// - `1 + 1 - 1 - 1 = 0` ok
    /// - `(1 + 1)*1 = 2 != 1` oops! Let's check `b = [1, 0, 0, 0]`:
    ///   - Gate 0: `1 * 0 = 0` ok
    ///   - Gate 1: `1 + 0 - 0 - 1 = 0` ok
    ///   - Gate 2: `(1 + 0) * 0 = 0` ok!
    fn sample_toy_relation(params: &Params) -> (Relation<Fr>, Vec<Fr>) {
        let mut rel = Relation::new(params.n_vars, params.gates_max);

        // Gate 0: x1 * x2 = x3
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];

        // Gate 1: 0 = x0 * (x1 + x2 - x4 - x0)
        rel.gates[1].linear = vec![
            (0, -Fr::one()),
            (1, Fr::one()),
            (2, Fr::one()),
            (4, -Fr::one()),
        ];

        // Gate 2: (x1 + x3) * x4 = x2
        rel.gates[2].add_product(vec![(1, Fr::one()), (3, Fr::one())], vec![(4, Fr::one())]);
        rel.gates[2].linear = vec![(2, Fr::one())];

        let witness = Relation::<Fr>::witness_from_bits(&[true, false, false, false]);
        assert!(rel.is_witness(&witness));
        (rel, witness)
    }

    #[test]
    fn roundtrip_exp_groups_toy_bn254() {
        let params = Params::toy_bn254();
        let (rel, witness) = sample_toy_relation(&params);
        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = QapData::from_relation(&params, pts, &rel).unwrap();
        let pp = PublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x5A43_4153_4850_5258);
        let msg: Msg = *b"zcash-praxis-ironwood-secret-256";
        let ct = encrypt::<ExpGroups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
            .unwrap();
        assert!(ct.check_counts(&params));

        let recovered =
            decrypt::<ExpGroups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &witness)
                .unwrap()
                .expect("honest witness must decrypt");
        assert_eq!(recovered, msg);
    }

    #[test]
    fn roundtrip_real_bn254_pairings_toy() {
        let params = Params::toy_bn254();
        let (rel, witness) = sample_toy_relation(&params);
        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = QapData::from_relation(&params, pts, &rel).unwrap();
        let pp = PublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0xB254_1234_5678_9ABC);
        let msg: Msg = *b"real-bn254-pairing-praxis-test!!";
        let ct =
            encrypt::<Bn254Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
                .unwrap();
        assert!(ct.check_counts(&params));

        let recovered =
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &witness)
                .unwrap()
                .expect("honest witness must decrypt on real BN254 pairings");
        assert_eq!(recovered, msg);

        // Wrong witness must be rejected
        let bad_witness = Relation::<Fr>::witness_from_bits(&[true, true, true, true]);
        assert!(
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &ct, &bad_witness)
                .is_err()
        );
    }
}
