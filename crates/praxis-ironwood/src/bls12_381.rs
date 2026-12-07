//! Pure-`ark-ff` / `ark-ec` **BLS12-381** pairing-friendly curve and **Solana Alpenglow (SIMD-0326)**
//! Votor BLS aggregate signature verification (zero external crate dependencies).
//!
//! Provides genuine `G1` (`y^2 = x^3 + 4`), `G2` (`y^2 = x^3 + 4(1 + u)`), `Fq12`, and optimal Ate
//! pairing via `ark_ec::bls12::Bls12`, plus multi-validator public-key aggregation, signature
//! aggregation, and `multi_pairing` verification for Alpenglow finality certificates.

use ark_ec::{
    AffineRepr, CurveConfig, CurveGroup, PrimeGroup,
    bls12::{Bls12, Bls12Config, G1Affine as Bls12G1Affine, G2Affine as Bls12G2Affine, TwistType},
    pairing::Pairing,
    short_weierstrass::{self, SWCurveConfig},
};
use ark_ff::{
    AdditiveGroup, Field, Fp2, Fp2Config, Fp6, Fp6Config, Fp12, Fp12Config, Fp256, Fp384,
    MontBackend, MontConfig, MontFp, PrimeField, Zero,
};

#[allow(unexpected_cfgs)]
mod bls12_381_impl {
    use super::*;

    /// BLS12-381 base field `Fq` (`381`-bit prime).
    #[derive(MontConfig)]
    #[modulus = "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559787"]
    #[generator = "2"]
    pub struct FqConfig;

    /// BLS12-381 scalar field `Fr` (`255`-bit prime).
    #[derive(MontConfig)]
    #[modulus = "52435875175126190479447740508185965837690552500527637822603658699938581184513"]
    #[generator = "7"]
    pub struct FrConfig;

    pub type Fq = Fp384<MontBackend<FqConfig, 6>>;
    pub type Fr = Fp256<MontBackend<FrConfig, 4>>;

    #[derive(Clone, Copy)]
    pub struct Fq2Config;
    impl Fp2Config for Fq2Config {
        type Fp = Fq;
        const NONRESIDUE: Fq = MontFp!(
            "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559786"
        ); // -1
        const FROBENIUS_COEFF_FP2_C1: &'static [Fq] = &[
            Fq::ONE,
            MontFp!(
                "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559786"
            ),
        ];

        #[inline(always)]
        fn mul_fp_by_nonresidue_in_place(fe: &mut Self::Fp) -> &mut Self::Fp {
            *fe = -*fe;
            fe
        }
    }
    pub type Fq2 = Fp2<Fq2Config>;

    #[derive(Clone, Copy)]
    pub struct Fq6Config;
    impl Fp6Config for Fq6Config {
        type Fp2Config = Fq2Config;
        const NONRESIDUE: Fq2 = Fq2::new(Fq::ONE, Fq::ONE);
        const FROBENIUS_COEFF_FP6_C1: &'static [Fq2] = &[
            Fq2::new(Fq::ONE, Fq::ZERO),
            Fq2::new(
                Fq::ZERO,
                MontFp!(
                    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939436"
                ),
            ),
            Fq2::new(
                MontFp!(
                    "793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620350"
                ),
                Fq::ZERO,
            ),
            Fq2::new(Fq::ZERO, Fq::ONE),
            Fq2::new(
                MontFp!(
                    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939436"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                Fq::ZERO,
                MontFp!(
                    "793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620350"
                ),
            ),
        ];
        const FROBENIUS_COEFF_FP6_C2: &'static [Fq2] = &[
            Fq2::new(Fq::ONE, Fq::ZERO),
            Fq2::new(
                MontFp!(
                    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939437"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939436"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559786"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620350"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620351"
                ),
                Fq::ZERO,
            ),
        ];
    }
    pub type Fq6 = Fp6<Fq6Config>;

    #[derive(Clone, Copy)]
    pub struct Fq12Config;
    impl Fp12Config for Fq12Config {
        type Fp6Config = Fq6Config;
        const NONRESIDUE: Fq6 = Fq6::new(Fq2::ZERO, Fq2::ONE, Fq2::ZERO);
        const FROBENIUS_COEFF_FP12_C1: &'static [Fq2] = &[
            Fq2::new(Fq::ONE, Fq::ZERO),
            Fq2::new(
                MontFp!(
                    "3850754370037169011952147076051364057158807420970682438676050522613628423219637725072182697113062777891589506424760"
                ),
                MontFp!(
                    "151655185184498381465642749684540099398075398968325446656007613510403227271200139370504932015952886146304766135027"
                ),
            ),
            Fq2::new(
                MontFp!(
                    "793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620351"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "2973677408986561043442465346520108879172042883009249989176415018091420807192182638567116318576472649347015917690530"
                ),
                MontFp!(
                    "1028732146235106349975324479215795277384839936929757896155643118032610843298655225875571310552543014690878354869257"
                ),
            ),
            Fq2::new(
                MontFp!(
                    "793479390729215512621379701633421447060886740281060493010456487427281649075476305620758731620350"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "3125332594171059424908108096204648978570118281977575435832422631601824034463382777937621250592425535493320683825557"
                ),
                MontFp!(
                    "877076961050607968509681729531255177986764537961432449499635504522207616027455086505066378536590128544573588734230"
                ),
            ),
            Fq2::new(
                MontFp!(
                    "4002409555221667393417789825735904156556882819939007885332058136124031650490837864442687629129015664037894272559786"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "151655185184498381465642749684540099398075398968325446656007613510403227271200139370504932015952886146304766135027"
                ),
                MontFp!(
                    "3850754370037169011952147076051364057158807420970682438676050522613628423219637725072182697113062777891589506424760"
                ),
            ),
            Fq2::new(
                MontFp!(
                    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939436"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "1028732146235106349975324479215795277384839936929757896155643118032610843298655225875571310552543014690878354869257"
                ),
                MontFp!(
                    "2973677408986561043442465346520108879172042883009249989176415018091420807192182638567116318576472649347015917690530"
                ),
            ),
            Fq2::new(
                MontFp!(
                    "4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939437"
                ),
                Fq::ZERO,
            ),
            Fq2::new(
                MontFp!(
                    "877076961050607968509681729531255177986764537961432449499635504522207616027455086505066378536590128544573588734230"
                ),
                MontFp!(
                    "3125332594171059424908108096204648978570118281977575435832422631601824034463382777937621250592425535493320683825557"
                ),
            ),
        ];
    }
    pub type Fq12 = Fp12<Fq12Config>;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct G1Config;
    impl CurveConfig for G1Config {
        type BaseField = Fq;
        type ScalarField = Fr;
        const COFACTOR: &'static [u64] = &[0x8c00_aaab_0000_aaab, 0x396c_8c00_5555_e156];
        const COFACTOR_INV: Fr = MontFp!(
            "52435875175126190458656871551744051925719901746859129887267498875565241663483"
        );
    }
    impl SWCurveConfig for G1Config {
        const COEFF_A: Fq = Fq::ZERO;
        const COEFF_B: Fq = MontFp!("4");
        const GENERATOR: short_weierstrass::Affine<G1Config> =
            short_weierstrass::Affine::new_unchecked(
                MontFp!(
                    "3685416753713387016781088315183077757961620795782546409894578378688607592378376318836054947676345821548104185464507"
                ),
                MontFp!(
                    "1339506544944476473020471379941921221584933875938349620426543736416511423956333506472724655353366534992391756441569"
                ),
            );

        #[inline(always)]
        fn mul_by_a(_elem: Self::BaseField) -> Self::BaseField {
            Fq::ZERO
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct G2Config;
    impl CurveConfig for G2Config {
        type BaseField = Fq2;
        type ScalarField = Fr;
        const COFACTOR: &'static [u64] = &[
            0xcf1c_38e3_1c72_38e5,
            0x1616_ec6e_786f_0c70,
            0x2153_7e29_3a66_91ae,
            0xa628_f1cb_4d9e_82ef,
            0xa68a_205b_2e5a_7ddf,
            0xcd91_de45_4708_5aba,
            0x091d_5079_2876_a202,
            0x05d5_43a9_5414_e7f1,
        ];
        const COFACTOR_INV: Fr = MontFp!(
            "26652489039290660355457965112010883481355318854675681319708643586776743290055"
        );
    }
    impl SWCurveConfig for G2Config {
        const COEFF_A: Fq2 = Fq2::ZERO;
        const COEFF_B: Fq2 = Fq2::new(MontFp!("4"), MontFp!("4"));
        const GENERATOR: short_weierstrass::Affine<G2Config> =
            short_weierstrass::Affine::new_unchecked(
                Fq2::new(
                    MontFp!(
                        "352701069587466618187139116011060144890029952792775240219908644239793785735715026873347600343865175952761926303160"
                    ),
                    MontFp!(
                        "3059144344244213709971259814753781636986470325476647558659373206291635324768958432433509563104347017837885763365758"
                    ),
                ),
                Fq2::new(
                    MontFp!(
                        "1985150602287291935568054521177171638300868978215655730859378665066344726373823718423869104263333984641494340347905"
                    ),
                    MontFp!(
                        "927553665492332455747201965776037880757740193453592970025027978793976877002675564980949289727957565575433344219582"
                    ),
                ),
            );

        #[inline(always)]
        fn mul_by_a(_elem: Self::BaseField) -> Self::BaseField {
            Fq2::ZERO
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Bls12_381Config;
    impl Bls12Config for Bls12_381Config {
        const X: &'static [u64] = &[0xd201_0000_0001_0000];
        const X_IS_NEGATIVE: bool = true;
        const TWIST_TYPE: TwistType = TwistType::M;
        type Fp = Fq;
        type Fp2Config = Fq2Config;
        type Fp6Config = Fq6Config;
        type Fp12Config = Fq12Config;
        type G1Config = G1Config;
        type G2Config = G2Config;
    }

    pub type Bls12_381 = Bls12<Bls12_381Config>;
    pub type G1Affine = Bls12G1Affine<Bls12_381Config>;
    pub type G1Projective = short_weierstrass::Projective<G1Config>;
    pub type G2Affine = Bls12G2Affine<Bls12_381Config>;
    pub type G2Projective = short_weierstrass::Projective<G2Config>;
}

pub use bls12_381_impl::{
    Bls12_381, Bls12_381Config, Fq as Bls12_381Fq, Fq2 as Bls12_381Fq2, Fq12 as Bls12_381Fq12,
    Fr as Bls12_381Fr, G1Affine as Bls12_381G1Affine, G1Projective as Bls12_381G1Projective,
    G2Affine as Bls12_381G2Affine, G2Projective as Bls12_381G2Projective,
};

/// Domain-separated hash-to-`G2` for Alpenglow Votor vote messages (`BLAKE3` -> try-and-increment
/// on `E'(Fq2)` -> cofactor clearing to prime-order subgroup `r`).
pub fn bls12_381_hash_to_g2(domain: &[u8], msg: &[u8]) -> Bls12_381G2Affine {
    for ctr in 0u64..1024 {
        let mut h = blake3::Hasher::new();
        h.update(b"zcash-praxis/bls12-381-hash-to-g2/v1");
        h.update(domain);
        h.update(msg);
        h.update(&ctr.to_le_bytes());
        let mut xof = h.finalize_xof();
        let mut b0 = [0u8; 64];
        let mut b1 = [0u8; 64];
        xof.fill(&mut b0);
        xof.fill(&mut b1);
        let x = Bls12_381Fq2::new(
            Bls12_381Fq::from_le_bytes_mod_order(&b0),
            Bls12_381Fq::from_le_bytes_mod_order(&b1),
        );
        let rhs =
            x.square() * x + Bls12_381Fq2::new(Bls12_381Fq::from(4u64), Bls12_381Fq::from(4u64));
        if let Some(y) = rhs.sqrt() {
            let pt = Bls12_381G2Affine::new_unchecked(x, y).clear_cofactor();
            if !pt.is_zero() {
                return pt;
            }
        }
    }
    unreachable!("try-and-increment hash-to-G2 succeeds with overwhelming probability")
}

/// Deterministically derive a validator's BLS12-381 `(sk, pk ∈ G1)` keypair from a seed.
pub fn bls12_381_keygen_from_seed(seed: &[u8]) -> (Bls12_381Fr, Bls12_381G1Affine) {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/bls12-381-keygen/v1");
    h.update(seed);
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    let mut sk = Bls12_381Fr::from_le_bytes_mod_order(&wide);
    if sk.is_zero() {
        sk = Bls12_381Fr::from(1u64);
    }
    let pk = (Bls12_381G1Projective::generator() * sk).into_affine();
    (sk, pk)
}

/// Sign a Votor message with a validator's BLS12-381 secret key (`sig = sk * H_G2(domain, msg)`).
pub fn bls12_381_sign(sk: Bls12_381Fr, domain: &[u8], msg: &[u8]) -> Bls12_381G2Affine {
    let h = bls12_381_hash_to_g2(domain, msg);
    (h.into_group() * sk).into_affine()
}

/// Aggregate BLS12-381 validator `G1` public keys (`sum pk_i`).
pub fn bls12_381_aggregate_pks(pks: &[Bls12_381G1Affine]) -> Bls12_381G1Affine {
    let mut acc = Bls12_381G1Projective::zero();
    for pk in pks {
        acc += *pk;
    }
    acc.into_affine()
}

/// Aggregate BLS12-381 validator `G2` signatures (`sum sig_i`).
pub fn bls12_381_aggregate_sigs(sigs: &[Bls12_381G2Affine]) -> Bls12_381G2Affine {
    let mut acc = Bls12_381G2Projective::zero();
    for s in sigs {
        acc += *s;
    }
    acc.into_affine()
}

/// Verify an aggregated BLS12-381 Votor finality signature via optimal Ate multi-pairing:
/// `e(agg_pk, H_G2(domain, msg)) == e(G1, agg_sig)`.
pub fn bls12_381_verify_aggregate(
    agg_pk: Bls12_381G1Affine,
    agg_sig: Bls12_381G2Affine,
    domain: &[u8],
    msg: &[u8],
) -> bool {
    if agg_pk.is_zero()
        || agg_sig.is_zero()
        || !agg_pk.is_on_curve()
        || !agg_pk.is_in_correct_subgroup_assuming_on_curve()
        || !agg_sig.is_on_curve()
        || !agg_sig.is_in_correct_subgroup_assuming_on_curve()
    {
        return false;
    }
    let h = bls12_381_hash_to_g2(domain, msg);
    let neg_g1 = -Bls12_381G1Affine::generator();
    Bls12_381::multi_pairing([agg_pk, neg_g1], [h, agg_sig]).is_zero()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bls12_381_pairing_bilinearity_and_votor_aggregate_sig() {
        let a = Bls12_381Fr::from(17u64);
        let b = Bls12_381Fr::from(29u64);
        let g1 = Bls12_381G1Projective::generator();
        let g2 = Bls12_381G2Projective::generator();
        assert!(Bls12_381G1Affine::generator().is_on_curve());
        assert!(Bls12_381G1Affine::generator().is_in_correct_subgroup_assuming_on_curve());
        assert!(Bls12_381G2Affine::generator().is_on_curve());
        assert!(Bls12_381G2Affine::generator().is_in_correct_subgroup_assuming_on_curve());
        let lhs = Bls12_381::pairing((g1 * a).into_affine(), (g2 * b).into_affine());
        let rhs = Bls12_381::pairing((g1 * (a * b)).into_affine(), g2.into_affine());
        assert_eq!(lhs, rhs);
        assert!(!lhs.is_zero());

        // 4-validator Votor aggregate BLS12-381 signature
        let domain = b"solana-alpenglow-votor-notarize-v1";
        let msg = b"slot=320000005|bank_hash=abc123";
        let mut pks = Vec::new();
        let mut sigs = Vec::new();
        for i in 0u64..4 {
            let (sk, pk) = bls12_381_keygen_from_seed(&i.to_le_bytes());
            pks.push(pk);
            sigs.push(bls12_381_sign(sk, domain, msg));
        }
        let agg_pk = bls12_381_aggregate_pks(&pks);
        let agg_sig = bls12_381_aggregate_sigs(&sigs);
        assert!(bls12_381_verify_aggregate(agg_pk, agg_sig, domain, msg));
        assert!(!bls12_381_verify_aggregate(
            agg_pk,
            agg_sig,
            domain,
            b"wrong-slot"
        ));
        // Dropping one pubkey must fail verification
        let bad_pk = bls12_381_aggregate_pks(&pks[..3]);
        assert!(!bls12_381_verify_aggregate(bad_pk, agg_sig, domain, msg));
    }
}
