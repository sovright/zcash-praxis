use ark_ff::PrimeField;
use ark_serialize::CanonicalSerialize;
use praxis_core::{
    Params, dec::honest_cross_scalars, kummer::HonestWeights, stack::honest_tie_scalars,
};
use std::time::Instant;

// RAYON_NUM_THREADS=8 cargo test --release -p praxis-core --test decryption_coefficients -- --ignored --nocapture
#[test]
#[ignore = "times dense decryption coefficients at the main curve dimensions"]
fn main_decryption_coefficients() {
    fn run<F: PrimeField>(name: &str, p: Params, expected_hash: &str) {
        let beta = p.beta_field::<F>().unwrap();
        let mut input = blake3::Hasher::new()
            .update(b"zcash-praxis/bench/decryption-coefficients/v1")
            .finalize_xof();
        let z = (0..p.n)
            .map(|_| {
                let mut bytes = [0; 64];
                input.fill(&mut bytes);
                F::from_le_bytes_mod_order(&bytes)
            })
            .collect();
        let start = Instant::now();
        let weights = HonestWeights::compute_from_z(&p, beta, z);
        let (ties, quotients) = honest_tie_scalars(&p, beta, &weights);
        let cross = honest_cross_scalars(&p, beta, &weights);
        eprintln!("{name} (n={}): {:?}", p.n, start.elapsed());

        // These digests come from the original coefficient-by-coefficient implementation.
        let mut digest = blake3::Hasher::new();
        for poly in [&weights.z, &weights.u_poly, &weights.v_poly]
            .into_iter()
            .chain(&ties)
            .chain(&quotients)
            .chain(&cross)
        {
            poly.serialize_compressed(&mut digest).unwrap();
        }
        assert_eq!(digest.finalize().to_hex().as_str(), expected_hash);
    }

    run::<ark_bn254::Fr>(
        "BN254",
        Params::main_bn254(),
        "0de4f71e2563b4f02defbe2857a0066418380a7c61ccb1e7fd3787e16acb07ea",
    );
    run::<ark_bw6_761::Fr>(
        "BW6-761",
        Params::main_bw6_761(),
        "e03836ea21a437b152b1f0f656ad09977d40ae8c5ec1ff0559a1a60f532deba9",
    );
}
