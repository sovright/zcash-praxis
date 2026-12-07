use ark_bn254::Fr;
use ark_bw6_761::Fr as Bw6Fr;
use ark_ff::{FftField, One, PrimeField};
use praxis_core::published::{G1Idx, G2Idx, g1_order, g2_order};
use praxis_core::wire::{BN254_G1_COMPRESSED_BYTES, WIRE_MAGIC};
use praxis_core::{
    Blake3FormOracle, Blake3Kdf, Coins, CurveId, Params, PraxisError, Relation, RowPoints,
    SparsePublicParams, SparseQap, WIRE_HEADER_BYTES, WIRE_HEADER_BYTES_V2,
    WIRE_VERSION_BN254_COMPACT, WIRE_VERSION_BW6_761_COMPACT, decrypt_streaming_bn254,
    decrypt_streaming_bn254_compact, decrypt_streaming_bw6_761, decrypt_streaming_bw6_761_compact,
    encrypt_streaming_bn254_compact, encrypt_streaming_bn254_compact_with_coins,
    encrypt_streaming_bn254_with_coins, encrypt_streaming_bw6_761_compact,
    encrypt_streaming_bw6_761_compact_with_coins, encrypt_streaming_bw6_761_with_coins,
    params_fingerprint, transcode_bn254_v1_to_compact, wire_byte_len, wire_byte_len_bn254_compact,
    wire_byte_len_bw6_761_compact, wire_byte_len_v2,
};
use rand::{SeedableRng, rngs::StdRng};
use std::io::{self, Read};

fn public_params_on<F: PrimeField + FftField>(p: Params, last: usize) -> SparsePublicParams<F> {
    let mut relation = Relation::new(p.n_vars, p.gates_max);
    if last != 0 {
        relation.gates[0].add_product(vec![(1, F::one())], vec![(2, F::one())]);
        relation.gates[0].linear.push((last, F::one()));
    }
    let qap = SparseQap::new(&p, RowPoints::construct(&p).unwrap()).unwrap();
    SparsePublicParams::setup(p, relation, qap).unwrap()
}

fn public_params(last: usize) -> SparsePublicParams {
    public_params_on(Params::toy_bn254(), last)
}

fn bw6_public_params(last: usize) -> SparsePublicParams<Bw6Fr> {
    public_params_on(Params::toy_bw6_761(), last)
}

// Reference projection using the published index order of the full layout.
fn project_body(mut body: &[u8], p: &Params, last: usize, curve: CurveId) -> Vec<u8> {
    let mut expected = Vec::new();
    for index in g1_order(p) {
        let (point, rest) = body.split_at(curve.g1_compressed_bytes());
        body = rest;
        if !matches!(index, G1Idx::L1 { i, .. } | G1Idx::L2 { i, .. } | G1Idx::Gy { i } if i > last)
        {
            expected.extend_from_slice(point);
        }
    }
    for index in g2_order(p) {
        let (point, rest) = body.split_at(curve.g2_compressed_bytes());
        body = rest;
        if !matches!(index, G2Idx::R1 { j, .. } | G2Idx::R2 { j, .. } if j > last) {
            expected.extend_from_slice(point);
        }
    }
    assert_eq!(body.len(), curve.gt_compressed_bytes());
    expected.extend_from_slice(body);
    expected
}

#[test]
fn compact_bytes_are_the_public_projection_of_v1_and_decrypt_for_any_valid_padding() {
    let msg = [0x57; 32];
    for last in [0, 3, 4] {
        let pp = public_params(last);
        let seed = [0x29; 32];
        let mut rng = StdRng::seed_from_u64(441);
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);
        let mut full = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut full,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut compact = Vec::new();
        let header = encrypt_streaming_bn254_compact_with_coins(
            &mut compact,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(
            compact.len(),
            wire_byte_len_bn254_compact(&pp.params, &pp.relation).unwrap()
        );
        assert_eq!(&compact[..4], &full[..4]);
        assert_eq!(&compact[4..6], &WIRE_VERSION_BN254_COMPACT.to_le_bytes());
        assert_ne!(&compact[6..38], &full[6..38]);
        if last == 3 {
            let fingerprint = blake3::Hash::from_hex(
                "bc48931f88f273a046edcb89473a05aca3d6906e6b6d1e69a2c9488c1742890e",
            )
            .unwrap();
            assert_eq!(&compact[6..38], fingerprint.as_bytes());
        }
        assert_eq!(
            &compact[38..WIRE_HEADER_BYTES],
            &full[38..WIRE_HEADER_BYTES]
        );
        assert_eq!(
            &compact[WIRE_HEADER_BYTES..],
            project_body(&full[WIRE_HEADER_BYTES..], &pp.params, last, CurveId::Bn254)
        );

        full.extend_from_slice(b"next frame");
        let mut stream = full.as_slice();
        let mut converted = Vec::new();
        assert_eq!(
            transcode_bn254_v1_to_compact(&mut stream, &mut converted, &pp.params, &pp.relation)
                .unwrap(),
            header
        );
        assert_eq!(converted, compact);
        assert_eq!(stream, b"next frame");

        for padding_bit in [false, true] {
            let mut bits = [true, false, false, false];
            bits[last..].fill(padding_bit);
            let witness = Relation::witness_from_bits(&bits);
            assert_eq!(
                decrypt_streaming_bn254_compact(
                    &mut compact.as_slice(),
                    &pp,
                    &Blake3FormOracle,
                    &Blake3Kdf,
                    &witness
                )
                .unwrap(),
                Some(msg)
            );
        }
        if last == pp.params.n_vars {
            assert_eq!(compact.len(), wire_byte_len(&pp.params));
        }
    }
}

#[test]
fn compact_rejects_mismatched_layout_invalid_witness_and_truncation() {
    let pp = public_params(3);
    let mut rng = StdRng::seed_from_u64(7);
    let mut bytes = Vec::new();
    encrypt_streaming_bn254_compact(
        &mut bytes,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &[4; 32],
        &mut rng,
    )
    .unwrap();

    let mut x = Relation::witness_from_bits(&[true; 4]);
    let open = |mut r: &[u8], public: &SparsePublicParams, x: &[Fr]| {
        decrypt_streaming_bn254_compact(&mut r, public, &Blake3FormOracle, &Blake3Kdf, x)
    };
    assert!(open(&bytes, &public_params(4), &x).is_err());
    assert!(open(&bytes[..bytes.len() - 1], &pp, &x).is_err());
    assert!(open(&bytes[..WIRE_HEADER_BYTES + 5], &pp, &x).is_err());
    assert!(
        decrypt_streaming_bn254(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &x
        )
        .is_err()
    );
    let old_version = bytes[4];
    bytes[4] = 1;
    assert!(open(&bytes, &pp, &x).is_err());
    bytes[4] = old_version;
    x[4] = Fr::from(2);
    assert!(matches!(
        open(&bytes, &pp, &x),
        Err(PraxisError::InvalidWitness(_))
    ));
    x[4] = Fr::one();
    x[1] = Fr::from(0);
    assert!(matches!(
        open(&bytes, &pp, &x),
        Err(PraxisError::InvalidWitness(_))
    ));
}

#[test]
fn bw6_compact_bytes_are_the_public_projection_of_v2_and_decrypt_for_any_valid_padding() {
    let msg = [0x61; 32];
    for last in [0, 3, 4] {
        let pp = bw6_public_params(last);
        let seed = [0x35; 32];
        let mut rng = StdRng::seed_from_u64(442);
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);
        let mut full = Vec::new();
        encrypt_streaming_bw6_761_with_coins(
            &mut full,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut compact = Vec::new();
        encrypt_streaming_bw6_761_compact_with_coins(
            &mut compact,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(
            compact.len(),
            wire_byte_len_bw6_761_compact(&pp.params, &pp.relation).unwrap()
        );
        assert_eq!(&compact[..4], &full[..4]);
        assert_eq!(&compact[4..6], &WIRE_VERSION_BW6_761_COMPACT.to_le_bytes());
        assert_eq!(compact[6], full[6]);
        assert_ne!(&compact[7..39], &full[7..39]);
        if last == 3 {
            let fingerprint = blake3::Hash::from_hex(
                "1749a259a1780b0d8348f85c23337a844d18c88d976731686c3d16a55c476637",
            )
            .unwrap();
            assert_eq!(&compact[7..39], fingerprint.as_bytes());
        }
        assert_eq!(
            &compact[39..WIRE_HEADER_BYTES_V2],
            &full[39..WIRE_HEADER_BYTES_V2]
        );
        assert_eq!(
            &compact[WIRE_HEADER_BYTES_V2..],
            project_body(
                &full[WIRE_HEADER_BYTES_V2..],
                &pp.params,
                last,
                CurveId::Bw6761
            )
        );

        for padding_bit in [false, true] {
            let mut bits = [true, false, false, false];
            bits[last..].fill(padding_bit);
            let witness = Relation::witness_from_bits(&bits);
            assert_eq!(
                decrypt_streaming_bw6_761_compact(
                    &mut compact.as_slice(),
                    &pp,
                    &Blake3FormOracle,
                    &Blake3Kdf,
                    &witness
                )
                .unwrap(),
                Some(msg)
            );
        }
        if last == pp.params.n_vars {
            assert_eq!(compact.len(), wire_byte_len_v2(&pp.params, CurveId::Bw6761));
        }
    }
}

#[test]
fn bw6_compact_rejects_mismatched_layout_invalid_witness_and_truncation() {
    let pp = bw6_public_params(3);
    let mut rng = StdRng::seed_from_u64(8);
    let mut bytes = Vec::new();
    encrypt_streaming_bw6_761_compact(
        &mut bytes,
        &pp,
        &Blake3FormOracle,
        &Blake3Kdf,
        &[5; 32],
        &mut rng,
    )
    .unwrap();

    let mut x = Relation::witness_from_bits(&[true; 4]);
    let open = |mut r: &[u8], public: &SparsePublicParams<Bw6Fr>, x: &[Bw6Fr]| {
        decrypt_streaming_bw6_761_compact(&mut r, public, &Blake3FormOracle, &Blake3Kdf, x)
    };
    assert!(open(&bytes, &bw6_public_params(4), &x).is_err());
    assert!(open(&bytes[..bytes.len() - 1], &pp, &x).is_err());
    assert!(open(&bytes[..WIRE_HEADER_BYTES_V2 + 5], &pp, &x).is_err());
    assert!(
        decrypt_streaming_bw6_761(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &x
        )
        .is_err()
    );
    let old_version = bytes[4];
    bytes[4] = 2;
    assert!(open(&bytes, &pp, &x).is_err());
    bytes[4] = old_version;
    x[4] = Bw6Fr::from(2u64);
    assert!(matches!(
        open(&bytes, &pp, &x),
        Err(PraxisError::InvalidWitness(_))
    ));
    x[4] = Bw6Fr::one();
    x[1] = Bw6Fr::from(0u64);
    assert!(matches!(
        open(&bytes, &pp, &x),
        Err(PraxisError::InvalidWitness(_))
    ));
}

#[test]
fn compact_requires_full_form_evaluations_even_for_omitted_columns() {
    use praxis_core::{FormOracle, Seed, forms::FormMatrix};

    struct IncompleteOracle {
        rows: usize,
        columns: usize,
    }

    impl FormOracle for IncompleteOracle {
        fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix {
            Blake3FormOracle.sample_forms(params, seed)
        }

        fn eval_lam_batch(&self, _: &Params, _: &Seed, _: &[Fr]) -> Vec<Vec<Fr>> {
            vec![vec![Fr::from(0); self.columns]; self.rows]
        }
    }

    let pp = public_params(3);
    let columns = pp.params.n_vars + 1;
    let mut rng = StdRng::seed_from_u64(87);
    for (rows, columns) in [(2, columns), (3, columns - 1)] {
        let oracle = IncompleteOracle { rows, columns };
        let result = encrypt_streaming_bn254_compact(
            &mut io::sink(),
            &pp,
            &oracle,
            &Blake3Kdf,
            &[4; 32],
            &mut rng,
        );
        assert!(matches!(result, Err(PraxisError::EncryptionError(_))));
    }
}

#[test]
fn transcode_checks_the_v1_framing_and_propagates_read_and_write_errors() {
    let pp = public_params(3);
    let mut bytes = vec![0xff; wire_byte_len(&pp.params)];
    bytes[..4].copy_from_slice(&WIRE_MAGIC);
    bytes[4..6].copy_from_slice(&1u16.to_le_bytes());
    bytes[6..38].copy_from_slice(&params_fingerprint(&pp.params));
    // The body contains deliberately invalid points; this operation checks framing only.
    let convert = |r: &mut &[u8], w: &mut Vec<u8>| {
        transcode_bn254_v1_to_compact(r, w, &pp.params, &pp.relation)
    };
    let mut converted = Vec::new();
    convert(&mut bytes.as_slice(), &mut converted).unwrap();
    assert_eq!(
        converted.len(),
        wire_byte_len_bn254_compact(&pp.params, &pp.relation).unwrap()
    );
    assert!(
        converted[WIRE_HEADER_BYTES..]
            .iter()
            .all(|&byte| byte == 0xff)
    );

    for (index, invalid) in [(0, b'?'), (4, 2), (4, 3), (6, !bytes[6])] {
        let original = std::mem::replace(&mut bytes[index], invalid);
        let mut out = Vec::new();
        assert!(convert(&mut bytes.as_slice(), &mut out).is_err());
        assert!(out.is_empty());
        bytes[index] = original;
    }
    for length in [
        0,
        5,
        37,
        WIRE_HEADER_BYTES - 1,
        WIRE_HEADER_BYTES + 4 * BN254_G1_COMPRESSED_BYTES,
        bytes.len() - 1,
    ] {
        assert!(convert(&mut &bytes[..length], &mut Vec::new()).is_err());
    }

    struct FailedReader;
    impl Read for FailedReader {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("injected read failure"))
        }
    }
    let mut input = (&bytes[..WIRE_HEADER_BYTES + 1]).chain(FailedReader);
    let result =
        transcode_bn254_v1_to_compact(&mut input, &mut Vec::new(), &pp.params, &pp.relation);
    assert!(
        matches!(result, Err(PraxisError::DecryptionError(s)) if s.contains("injected read failure"))
    );

    let mut short_sink = [0u8; WIRE_HEADER_BYTES + 1];
    let result = transcode_bn254_v1_to_compact(
        &mut bytes.as_slice(),
        &mut short_sink.as_mut_slice(),
        &pp.params,
        &pp.relation,
    );
    assert!(matches!(result, Err(PraxisError::EncryptionError(_))));
}

#[test]
fn compact_layout_counts_public_references_in_both_product_operands() {
    let p = Params::toy_bn254();
    let mut rel = Relation::new(p.n_vars, p.gates_max);
    let last = (p.n_vars, Fr::one());
    rel.gates[0].add_product(vec![last], vec![]);
    assert_eq!(
        wire_byte_len_bn254_compact(&p, &rel).unwrap(),
        wire_byte_len(&p)
    );
    rel.gates[0].left[0].clear();
    // A syntactically referenced column is retained even if its coefficient is zero.
    rel.gates[0].right[0].push((p.n_vars, Fr::from(0)));
    assert_eq!(
        wire_byte_len_bn254_compact(&p, &rel).unwrap(),
        wire_byte_len(&p)
    );
}

#[test]
#[cfg(target_pointer_width = "64")]
fn compact_length_at_full_params_depends_on_public_wires_only() {
    let p = Params::main_bn254();
    let mut rel = Relation::new(p.n_vars, p.gates_max);
    rel.gates[0].linear.push((2_794, Fr::one()));
    assert_eq!(wire_byte_len_bn254_compact(&p, &rel).unwrap(), 108_670_246);
    rel.gates[0].linear.push((279_654, Fr::one()));
    assert_eq!(
        wire_byte_len_bn254_compact(&p, &rel).unwrap(),
        6_071_127_206
    );
    rel.gates[0].linear.push((p.n_vars, Fr::one()));
    assert_eq!(
        wire_byte_len_bn254_compact(&p, &rel).unwrap(),
        wire_byte_len(&p)
    );
    rel.gates[0].linear.push((p.n_vars + 1, Fr::one()));
    assert!(wire_byte_len_bn254_compact(&p, &rel).is_err());
}

#[test]
fn zcpx_v5_koshelev_roundtrip_length_framing_and_tamper_rejection() {
    use praxis_core::{
        Msg, RowPoints, SparseQap, WIRE_VERSION_BN254_KOSHELEV, decrypt_streaming_bn254_koshelev,
        encrypt_streaming_bn254_koshelev_with_coins, wire_byte_len_bn254_koshelev,
    };

    let p = Params::toy_bn254();
    let pts = RowPoints::construct_bn254(&p).unwrap();
    let qap = SparseQap::new(&p, pts).unwrap();
    let mut rng = StdRng::seed_from_u64(0x5a5a_c0de);
    let msg: Msg = [0x42u8; 32];

    // Test column counts 3, 4, 5 (congruent to 0, 1, 2 mod 3) to cover Koshelev tail paths.
    for used_vars in [2usize, 3, 4] {
        let mut rel = Relation::new(p.n_vars, p.gates_max);
        let mut x = vec![Fr::from(0u64); p.n_vars + 1];
        x[0] = Fr::one();
        for (i, slot) in x.iter_mut().enumerate().take(used_vars + 1).skip(1) {
            *slot = if i % 2 == 1 {
                Fr::one()
            } else {
                Fr::from(0u64)
            };
        }
        // Simple satisfiable Boolean gate referencing column `used_vars`.
        let expected = x[used_vars];
        rel.gates[0].linear.push((used_vars, Fr::one()));
        rel.gates[0].linear.push((0, -expected));
        assert!(rel.is_witness(&x));

        let pp = SparsePublicParams::setup(p.clone(), rel.clone(), qap.clone()).unwrap();
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);
        let seed = [0x11u8; 32];

        let mut v5_bytes = Vec::new();
        encrypt_streaming_bn254_koshelev_with_coins(
            &mut v5_bytes,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();

        let expected_len = wire_byte_len_bn254_koshelev(&p, &rel).unwrap();
        assert_eq!(expected_len, wire_byte_len_bn254_compact(&p, &rel).unwrap());
        assert_eq!(v5_bytes.len(), expected_len);
        assert_eq!(
            u16::from_le_bytes([v5_bytes[4], v5_bytes[5]]),
            WIRE_VERSION_BN254_KOSHELEV
        );

        // Decrypt with original witness AND with arbitrary valid trailing padding bits set.
        let got = decrypt_streaming_bn254_koshelev(
            &mut std::io::Cursor::new(&v5_bytes),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &x,
        )
        .unwrap();
        assert_eq!(got, Some(msg));

        let mut x_padded = x.clone();
        if used_vars < p.n_vars {
            x_padded[used_vars + 1] = Fr::one();
        }
        let got_padded = decrypt_streaming_bn254_koshelev(
            &mut std::io::Cursor::new(&v5_bytes),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &x_padded,
        )
        .unwrap();
        assert_eq!(got_padded, Some(msg));

        // Cross-version rejection: v3 reader rejects v5 stream.
        assert!(
            decrypt_streaming_bn254_compact(
                &mut std::io::Cursor::new(&v5_bytes),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &x,
            )
            .is_err()
        );

        // Truncated stream rejected cleanly.
        assert!(
            decrypt_streaming_bn254_koshelev(
                &mut std::io::Cursor::new(&v5_bytes[..v5_bytes.len() - 1]),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &x,
            )
            .is_err()
        );
    }

    // Verify DecryptOptions::fast_honest() (complement-sum folding on an all-ones witness + skip G2 subgroup).
    let mut rel_full = Relation::new(p.n_vars, p.gates_max);
    let x_all_ones = vec![Fr::one(); p.n_vars + 1];
    rel_full.gates[0].linear.push((p.n_vars, Fr::one()));
    rel_full.gates[0].linear.push((0, -Fr::one()));
    assert!(rel_full.is_witness(&x_all_ones));
    let pp_full = SparsePublicParams::setup(p.clone(), rel_full, qap).unwrap();
    let coins_full = Coins::sample_valid_sparse(&pp_full, &mut rng);
    let mut v1_bytes = Vec::new();
    encrypt_streaming_bn254_with_coins(
        &mut v1_bytes,
        &pp_full,
        &Blake3FormOracle,
        &Blake3Kdf,
        &msg,
        [0x22u8; 32],
        &coins_full,
    )
    .unwrap();
    let got_fast = praxis_core::decrypt_streaming_bn254_with_options(
        &mut std::io::Cursor::new(&v1_bytes),
        &pp_full,
        &Blake3FormOracle,
        &Blake3Kdf,
        &x_all_ones,
        praxis_core::DecryptOptions::fast_honest(),
    )
    .unwrap();
    assert_eq!(got_fast, Some(msg));
}
