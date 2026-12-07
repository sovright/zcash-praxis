//! `k = 6` 2-chain Groth16 pairing verifier compiler in `Relation<Fr_BN254>`.
//!
//! ## Mathematical Impossibility of `BaseField = Fr_BN254` and `Params::main_bn254()` Bounds
//!
//! Two rigorous constraints govern `k = 6` Groth16 verification inside BN254 Praxis:
//!
//! 1. **Non-existence over `BaseField = Fr_BN254`**:
//!    Over `q = Fr_BN254`, all 6 CM `D = -3` (`j = 0`) and all 4 CM `D = -4` (`j = 1728`) curve
//!    orders satisfy `gcd(#E(Fr_BN254), Phi_6(Fr_BN254)) = 1`; the supersingular trace `t = 0`
//!    gives `gcd(q + 1, q^2 - q + 1) = 1`; and an exhaustive Hasse-interval quadratic solver
//!    over all `j`-invariants with cofactor `1 <= h <= 2000` yields zero solutions. Thus **no**
//!    viable `k = 6` pairing-friendly curve exists with `BaseField = Fr_BN254`.
//!
//! 2. **CRT Lower Bound for `Cp6` (`BaseField = 511-bit q_CP`) vs `Params::main_bn254()`**:
//!    Reversing the chain gives the concrete Cocks–Pinch `k = 6` curve [`crate::k6_curve::Cp6`]
//!    with `ScalarField = ark_bn254::Fr` and a 511-bit prime `BaseField` `q_CP`.
//!    Inside `Gate<Fr_BN254>` (modulus `r_BN254 ≈ 2^253.6`), any non-native CRT reduction of
//!    511-bit `Fp_CP` products (`|E| < 2^1032`) requires limb width `L <= 122` bits (so
//!    `max|S_t| < r_BN254 / 2`) and CRT modulus `2^W * r_BN254 > |X|` (`W >= 778` bits),
//!    forcing at least `ceil(778 / 122) = 7` limb gates plus `1` `mod r` gate = **8 Praxis gates**
//!    per `Fp_CP` reduction (`> 5.44M` Boolean variables and `> 23.5k` gates overall), which
//!    exceeds `Params::main_bn254()` (`391,693` vars / `1,694` gates) by > 14×.
//!
//! ## Architecture
//! - [`compile_cp6_2chain_groth16_verifier`]: Compiles a **genuine** `ark_groth16::Proof<Cp6>`
//!   3-pairing verifier in `Relation<Fr_BN254>` using **`5 × 112`-bit CRT** (`W = 7 × 112 = 784`
//!   bits, `2^784 * r_BN254 ≈ 2^1037.6 >> |X|`, `8` gates per reduction, `1,902` vars with output /
//!   `1,391` vars per zero-check), shared `[2u]B` Vercauteren optimal Ate loop (`c0 = 6u^2 + 2u`,
//!   `c1 = 2u + 1`), `G2` subgroup consistency `[c0]B + pi_q([c1]B) == O`, and witness-assisted
//!   final exponentiation (`c * c_inv == 1`, `c^(c0 + c1*q_CP) == f_total`), calibrated against
//!   [`cp6_2chain_params`] (`Params::for_bn254_circuit(...)` passing `validate_bn254()`).
//! - [`compile_native_2chain_groth16_in_params_main`]: Preserved backwards-compatible synthetic
//!   native-`Fr` `Fr6` algebraic tower benchmark fitting inside `Params::main_bn254()`.

use std::sync::OnceLock;

use ark_bn254::Fr;
use ark_ec::{
    AffineRepr, CurveGroup,
    pairing::{MillerLoopOutput, Pairing, PairingOutput},
};
use ark_ff::{AdditiveGroup, BigInteger, Field, MontFp, One, PrimeField, Zero};
use ark_groth16::{Proof, VerifyingKey};
use praxis_core::{Gate, Params, PraxisError, Relation, Result};

use crate::compiler::{BitVar, BooleanRelationBuilder, MillerLoopLayout};
use crate::k6_curve::{
    CP6_ATE_C0, CP6_ATE_C1, CP6_TWIST_FROB_X, CP6_U_BN, Cp6, Fp, Fp3, Fp6, G1Affine, G1Projective,
    G2Affine,
};

// ---------------------------------------------------------------------------
// Backwards-compatible Fr2 / Fr6 algebraic tower over Fr_BN254
// ---------------------------------------------------------------------------

/// Element `c0 + c1 * u ∈ Fr2 = Fr[u]/(u^2 - 5)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fr2 {
    pub c0: Fr,
    pub c1: Fr,
}

impl Fr2 {
    pub const ZERO: Self = Self {
        c0: Fr::ZERO,
        c1: Fr::ZERO,
    };
    pub const ONE: Self = Self {
        c0: Fr::ONE,
        c1: Fr::ZERO,
    };

    pub fn new(c0: Fr, c1: Fr) -> Self {
        Self { c0, c1 }
    }
    pub fn add_el(self, o: Self) -> Self {
        Self::new(self.c0 + o.c0, self.c1 + o.c1)
    }
    pub fn sub_el(self, o: Self) -> Self {
        Self::new(self.c0 - o.c0, self.c1 - o.c1)
    }
    pub fn neg_el(self) -> Self {
        Self::new(-self.c0, -self.c1)
    }
    pub fn mul_el(self, o: Self) -> Self {
        let five = Fr::from(5u64);
        Self::new(
            self.c0 * o.c0 + five * self.c1 * o.c1,
            self.c0 * o.c1 + self.c1 * o.c0,
        )
    }
    pub fn square(self) -> Self {
        self.mul_el(self)
    }
    /// Multiply by the cubic non-residue `xi = 1 + u`.
    pub fn mul_by_xi(self) -> Self {
        let five = Fr::from(5u64);
        Self::new(self.c0 + five * self.c1, self.c0 + self.c1)
    }
    pub fn inv(self) -> Option<Self> {
        let five = Fr::from(5u64);
        let norm = self.c0.square() - five * self.c1.square();
        let inv_n = norm.inverse()?;
        Some(Self::new(self.c0 * inv_n, -self.c1 * inv_n))
    }
    pub fn conjugate(self) -> Self {
        Self::new(self.c0, -self.c1)
    }
}

/// Element `c0 + c1 * w + c2 * w^2 ∈ Fr6 = Fr2[w]/(w^3 - (1 + u))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fr6 {
    pub c0: Fr2,
    pub c1: Fr2,
    pub c2: Fr2,
}

impl Fr6 {
    pub const ONE: Self = Self {
        c0: Fr2::ONE,
        c1: Fr2::ZERO,
        c2: Fr2::ZERO,
    };

    pub fn new(c0: Fr2, c1: Fr2, c2: Fr2) -> Self {
        Self { c0, c1, c2 }
    }
    pub fn to_coords(self) -> [Fr; 6] {
        [
            self.c0.c0, self.c0.c1, self.c1.c0, self.c1.c1, self.c2.c0, self.c2.c1,
        ]
    }
    pub fn from_coords(c: [Fr; 6]) -> Self {
        Self::new(
            Fr2::new(c[0], c[1]),
            Fr2::new(c[2], c[3]),
            Fr2::new(c[4], c[5]),
        )
    }
    pub fn mul_el(self, o: Self) -> Self {
        let a0b0 = self.c0.mul_el(o.c0);
        let a1b1 = self.c1.mul_el(o.c1);
        let a2b2 = self.c2.mul_el(o.c2);
        let a1b2_a2b1 = self.c1.mul_el(o.c2).add_el(self.c2.mul_el(o.c1));
        let a0b1_a1b0 = self.c0.mul_el(o.c1).add_el(self.c1.mul_el(o.c0));
        let a0b2_a2b0 = self.c0.mul_el(o.c2).add_el(self.c2.mul_el(o.c0));
        Self::new(
            a0b0.add_el(a1b2_a2b1.mul_by_xi()),
            a0b1_a1b0.add_el(a2b2.mul_by_xi()),
            a0b2_a2b0.add_el(a1b1),
        )
    }
    pub fn square(self) -> Self {
        self.mul_el(self)
    }
    pub fn inv(self) -> Option<Self> {
        let t0 = self.c0.square().sub_el(self.c1.mul_el(self.c2).mul_by_xi());
        let t1 = self.c2.square().mul_by_xi().sub_el(self.c0.mul_el(self.c1));
        let t2 = self.c1.square().sub_el(self.c0.mul_el(self.c2));
        let norm = self
            .c0
            .mul_el(t0)
            .add_el(self.c2.mul_el(t1).mul_by_xi())
            .add_el(self.c1.mul_el(t2).mul_by_xi());
        let inv_n = norm.inv()?;
        Some(Self::new(
            t0.mul_el(inv_n),
            t1.mul_el(inv_n),
            t2.mul_el(inv_n),
        ))
    }
}

/// Metrics for 2-chain `k = 6` Groth16 pairing verifiers.
#[derive(Clone, Debug)]
pub struct TwoChainGroth16Metrics {
    pub num_vars: usize,
    pub num_gates: usize,
    pub max_products_per_gate: usize,
    pub miller_steps: usize,
    pub fits_params_main: bool,
}

// ---------------------------------------------------------------------------
// Preserved native-Fr algebraic benchmark in Params::main_bn254()
// ---------------------------------------------------------------------------

const NATIVE_FR6_CURVE_B: Fr = MontFp!("22");

// Public M pinned by the original Fr6 fixture, in Fr6::to_coords order.
const NATIVE_FR6_TERMINAL: [Fr; 6] = [
    MontFp!("7924709831219145843760691075401010527844963257974096610325995856733435153577"),
    MontFp!("3623804385932677290574852455943977034548703014139474428799107503916272034096"),
    MontFp!("382636755780016160799842430635930562574295890439406527399700163367938254068"),
    MontFp!("5779512254850662704927874122258593785899884317861953086372576925612626006533"),
    MontFp!("20760370670252086021563992220808685770794706286411627005624215442978232949489"),
    MontFp!("4458403323409071179414788773462295125564958026273213855720897785967718663989"),
];

#[derive(Clone, Debug)]
struct NativeSymFr {
    form: Vec<(usize, Fr)>,
    val: Fr,
}

impl NativeSymFr {
    fn from_const(c: Fr) -> Self {
        let form = if c.is_zero() {
            Vec::new()
        } else {
            vec![(0, c)]
        };
        Self { form, val: c }
    }

    fn alloc(b: &mut BooleanRelationBuilder, val: Fr) -> Self {
        let bytes = val.into_bigint().to_bytes_le();
        let mut form = Vec::with_capacity(254);
        let mut coeff = Fr::one();
        for bit_idx in 0..254 {
            let byte = bytes[bit_idx / 8];
            let bit = ((byte >> (bit_idx % 8)) & 1) == 1;
            let bv: BitVar = b.alloc_bit(bit);
            form.push((bv.0, coeff));
            coeff.double_in_place();
        }
        Self { form, val }
    }

    fn scale(&self, k: Fr) -> Self {
        if k.is_zero() {
            return Self::from_const(Fr::zero());
        }
        Self {
            form: self.form.iter().map(|&(w, c)| (w, c * k)).collect(),
            val: self.val * k,
        }
    }

    fn add(&self, o: &Self) -> Self {
        let mut form = self.form.clone();
        form.extend_from_slice(&o.form);
        Self {
            form: compact_form(form),
            val: self.val + o.val,
        }
    }

    fn sub(&self, o: &Self) -> Self {
        self.add(&o.scale(-Fr::one()))
    }
}

fn compact_form(mut terms: Vec<(usize, Fr)>) -> Vec<(usize, Fr)> {
    if terms.len() <= 1 {
        return terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
    }
    terms.sort_unstable_by_key(|&(w, _)| w);
    let mut out: Vec<(usize, Fr)> = Vec::with_capacity(terms.len());
    for (w, c) in terms {
        if let Some(last) = out.last_mut()
            && last.0 == w
        {
            last.1 += c;
            continue;
        }
        out.push((w, c));
    }
    out.retain(|(_, c)| !c.is_zero());
    out
}

fn native_enforce_bilinear(
    b: &mut BooleanRelationBuilder,
    prods: &[(Fr, NativeSymFr, NativeSymFr)],
    lin_offset: &NativeSymFr,
    alloc_out: bool,
    const_target: Fr,
) -> Option<NativeSymFr> {
    let mut sum = lin_offset.val;
    let mut g = Gate::empty();
    let mut rhs = lin_offset.scale(-Fr::one()).form;

    for (alpha, a, bb) in prods {
        sum += *alpha * a.val * bb.val;
        if alpha.is_zero() || a.form.is_empty() || bb.form.is_empty() {
            continue;
        }
        let lf: Vec<(usize, Fr)> = a.form.iter().map(|&(w, c)| (w, *alpha * c)).collect();
        g.add_product(lf, bb.form.clone());
    }

    let out_opt = if alloc_out {
        let out = NativeSymFr::alloc(b, sum);
        rhs.extend_from_slice(&out.form);
        Some(out)
    } else {
        debug_assert_eq!(sum, const_target, "native bilinear zero/const check failed");
        if !const_target.is_zero() {
            rhs.push((0, const_target));
        }
        None
    };

    g.linear = compact_form(rhs);
    b.push_gate(g);
    out_opt
}

#[derive(Clone, Debug)]
struct NativeSymFr6 {
    c: [NativeSymFr; 6],
    val: Fr6,
}

impl NativeSymFr6 {
    fn alloc(b: &mut BooleanRelationBuilder, val: Fr6) -> Self {
        let coords = val.to_coords();
        Self {
            c: std::array::from_fn(|i| NativeSymFr::alloc(b, coords[i])),
            val,
        }
    }

    fn from_const(val: Fr6) -> Self {
        let coords = val.to_coords();
        Self {
            c: std::array::from_fn(|i| NativeSymFr::from_const(coords[i])),
            val,
        }
    }

    // Coefficients of the product in the Fr6 tower basis used by Fr6::mul_el.
    const PRODUCTS: [&'static [(u64, usize, usize)]; 6] = [
        &[
            (1, 0, 0),
            (5, 1, 1),
            (1, 2, 4),
            (5, 3, 5),
            (1, 4, 2),
            (5, 5, 3),
            (5, 2, 5),
            (5, 3, 4),
            (5, 4, 3),
            (5, 5, 2),
        ],
        &[
            (1, 0, 1),
            (1, 1, 0),
            (1, 2, 4),
            (5, 3, 5),
            (1, 4, 2),
            (5, 5, 3),
            (1, 2, 5),
            (1, 3, 4),
            (1, 4, 3),
            (1, 5, 2),
        ],
        &[
            (1, 0, 2),
            (5, 1, 3),
            (1, 2, 0),
            (5, 3, 1),
            (1, 4, 4),
            (5, 5, 5),
            (5, 4, 5),
            (5, 5, 4),
        ],
        &[
            (1, 0, 3),
            (1, 1, 2),
            (1, 2, 1),
            (1, 3, 0),
            (1, 4, 4),
            (5, 5, 5),
            (1, 4, 5),
            (1, 5, 4),
        ],
        &[
            (1, 0, 4),
            (5, 1, 5),
            (1, 4, 0),
            (5, 5, 1),
            (1, 2, 2),
            (5, 3, 3),
        ],
        &[
            (1, 0, 5),
            (1, 1, 4),
            (1, 4, 1),
            (1, 5, 0),
            (1, 2, 3),
            (1, 3, 2),
        ],
    ];

    fn products(
        &self,
        rhs: &Self,
        coord: usize,
    ) -> impl Iterator<Item = (Fr, NativeSymFr, NativeSymFr)> {
        Self::PRODUCTS[coord]
            .iter()
            .map(move |&(coefficient, i, j)| {
                (Fr::from(coefficient), self.c[i].clone(), rhs.c[j].clone())
            })
    }

    fn mul(b: &mut BooleanRelationBuilder, a: &Self, y: &Self) -> Self {
        let val = a.val.mul_el(y.val);
        let zero = NativeSymFr::from_const(Fr::zero());
        let c = std::array::from_fn(|i| {
            let products: Vec<_> = a.products(y, i).collect();
            let out = native_enforce_bilinear(b, &products, &zero, true, Fr::zero()).unwrap();
            debug_assert_eq!(out.val, val.to_coords()[i]);
            out
        });
        Self { c, val }
    }

    fn enforce_mul_eq_const(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, target: Fr6) {
        let zero = NativeSymFr::from_const(Fr::zero());
        for (i, t) in target.to_coords().into_iter().enumerate() {
            let products: Vec<_> = a.products(y, i).collect();
            native_enforce_bilinear(b, &products, &zero, false, t);
        }
    }

    // h = 1/f, so h_next * line = h². Since h starts at the unit c, this
    // equality forces both factors on the left to remain units.
    fn square_div_line(b: &mut BooleanRelationBuilder, h: &Self, line: &Self) -> Result<Self> {
        let inv = line
            .val
            .inv()
            .ok_or_else(|| PraxisError::InvalidWitness("noninvertible Fr6 Miller line".into()))?;
        let next = Self::alloc(b, h.val.mul_el(h.val).mul_el(inv));
        Self::enforce_square_div_line(b, &next, h, line);
        Ok(next)
    }

    fn enforce_square_div_line(b: &mut BooleanRelationBuilder, next: &Self, h: &Self, line: &Self) {
        let zero = NativeSymFr::from_const(Fr::zero());
        for i in 0..6 {
            let minus_square = h.products(h, i).map(|(coeff, a, b)| (-coeff, a, b));
            let equality: Vec<_> = next.products(line, i).chain(minus_square).collect();
            native_enforce_bilinear(b, &equality, &zero, false, Fr::zero());
        }
    }
}

/// Preserved backwards-compatible native-`Fr` `Fr6` algebraic tower benchmark compiling strictly
/// inside `Params::main_bn254()` (`N = 391,693`, `gates_max = 1,694`, `U = 2,048`).
///
/// Note: Because no viable `k = 6` pairing-friendly curve has `BaseField = Fr_BN254` (see module
/// docs), this benchmark models a synthetic native-`Fr` Miller loop; use
/// [`compile_cp6_2chain_groth16_verifier`] for genuine `Cp6` `ark_groth16::Proof<Cp6>` verification.
pub fn compile_native_2chain_groth16_in_params_main()
-> Result<(Relation<Fr>, Vec<Fr>, TwoChainGroth16Metrics)> {
    MillerLoopLayout::Forward.compile_native_2chain_in_params_main()
}

impl MillerLoopLayout {
    /// Compile the native Fr6 benchmark with the original public parameter dimensions.
    pub fn compile_native_2chain_in_params_main(
        self,
    ) -> Result<(Relation<Fr>, Vec<Fr>, TwoChainGroth16Metrics)> {
        compile_native_2chain(self)
    }
}

fn compile_native_2chain(
    layout: MillerLoopLayout,
) -> Result<(Relation<Fr>, Vec<Fr>, TwoChainGroth16Metrics)> {
    let params = Params::main_bn254();
    let mut b = BooleanRelationBuilder::new();
    let zero = NativeSymFr::from_const(Fr::zero());

    let ax = NativeSymFr::alloc(&mut b, Fr::from(3u64));
    let ay = NativeSymFr::alloc(&mut b, Fr::from(7u64));
    let ax2 = native_enforce_bilinear(
        &mut b,
        &[(Fr::one(), ax.clone(), ax.clone())],
        &zero,
        true,
        Fr::zero(),
    )
    .unwrap();
    native_enforce_bilinear(
        &mut b,
        &[
            (Fr::one(), ay.clone(), ay.clone()),
            (-Fr::one(), ax2, ax.clone()),
        ],
        &zero,
        false,
        NATIVE_FR6_CURVE_B,
    );

    let c_val = Fr6::new(
        Fr2::new(Fr::from(11u64), Fr::from(13u64)),
        Fr2::new(Fr::from(17u64), Fr::from(19u64)),
        Fr2::new(Fr::from(23u64), Fr::from(29u64)),
    );
    let c_inv_val = c_val.inv().expect("Fr6 element invertible");
    let c_var = NativeSymFr6::alloc(&mut b, c_val);
    let c_inv_var = NativeSymFr6::alloc(&mut b, c_inv_val);
    NativeSymFr6::enforce_mul_eq_const(&mut b, &c_var, &c_inv_var, Fr6::ONE);

    let miller_steps = 64usize;
    let naf_ones: [usize; 10] = [2, 9, 15, 22, 28, 35, 41, 48, 55, 61];
    let addition = match layout {
        MillerLoopLayout::Forward => &c_inv_var,
        MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => &c_var,
    };
    let mut accumulator = addition.clone();
    let terminal = NativeSymFr6::from_const(Fr6::from_coords(NATIVE_FR6_TERMINAL));

    // A_y² − A_x³ = 22 and 22 is a nonsquare, so a = A_x is invertible.
    // (X, Y, L) = (a² x, a³ y, a λ) preserves doubling and makes the line term −L.
    let compact = layout == MillerLoopLayout::CompactReciprocal;
    let scale = if compact { ax.val } else { Fr::one() };
    let scale2 = scale.square();
    let mut tx = NativeSymFr::alloc(&mut b, Fr::from(31u64) * scale2);
    let mut ty = NativeSymFr::alloc(&mut b, Fr::from(37u64) * scale2 * scale);

    for step in 0..miller_steps {
        let last_compact_step = compact && step + 1 == miller_steps;
        let lam_val = (Fr::from(3u64) * tx.val.square()) * (ty.val.double()).inverse().unwrap();
        let lam = NativeSymFr::alloc(&mut b, lam_val);
        native_enforce_bilinear(
            &mut b,
            &[
                (Fr::from(2u64), ty.clone(), lam.clone()),
                (-Fr::from(3u64), tx.clone(), tx.clone()),
            ],
            &zero,
            false,
            Fr::zero(),
        );
        if !last_compact_step {
            let neg_2tx = tx.scale(-Fr::from(2u64));
            let x3 = native_enforce_bilinear(
                &mut b,
                &[(Fr::one(), lam.clone(), lam.clone())],
                &neg_2tx,
                true,
                Fr::zero(),
            )
            .unwrap();
            let dx = tx.sub(&x3);
            let neg_ty = ty.scale(-Fr::one());
            let y3 = native_enforce_bilinear(
                &mut b,
                &[(Fr::one(), lam.clone(), dx)],
                &neg_ty,
                true,
                Fr::zero(),
            )
            .unwrap();
            tx = x3;
            ty = y3;
        }

        let neg_lam_ax = if compact {
            lam.scale(-Fr::one())
        } else {
            native_enforce_bilinear(
                &mut b,
                &[(-Fr::one(), lam, ax.clone())],
                &zero,
                true,
                Fr::zero(),
            )
            .unwrap()
        };
        let d_const = Fr::from((step as u64) + 101);
        let line_val = Fr6::from_coords([
            ay.val,
            Fr::zero(),
            neg_lam_ax.val,
            d_const,
            Fr::one(),
            Fr::zero(),
        ]);
        let line_var = NativeSymFr6 {
            c: [
                ay.clone(),
                NativeSymFr::from_const(Fr::zero()),
                neg_lam_ax,
                NativeSymFr::from_const(d_const),
                NativeSymFr::from_const(Fr::one()),
                NativeSymFr::from_const(Fr::zero()),
            ],
            val: line_val,
        };

        if last_compact_step {
            // The last digit is a doubling. Substitute its public result into M · line = h².
            assert!(!naf_ones.contains(&step));
            NativeSymFr6::enforce_square_div_line(&mut b, &terminal, &accumulator, &line_var);
            break;
        }
        accumulator = match layout {
            MillerLoopLayout::Forward => {
                let square = NativeSymFr6::mul(&mut b, &accumulator, &accumulator);
                NativeSymFr6::mul(&mut b, &square, &line_var)
            }
            MillerLoopLayout::Reciprocal | MillerLoopLayout::CompactReciprocal => {
                NativeSymFr6::square_div_line(&mut b, &accumulator, &line_var)?
            }
        };
        if naf_ones.contains(&step) {
            accumulator = NativeSymFr6::mul(&mut b, &accumulator, addition);
        }
    }

    match layout {
        MillerLoopLayout::Forward => {
            NativeSymFr6::enforce_mul_eq_const(&mut b, &accumulator, &terminal, Fr6::ONE);
        }
        MillerLoopLayout::Reciprocal => {
            for (coord, value) in accumulator.c.iter().zip(&terminal.c) {
                let mut gate = Gate::empty();
                gate.linear = coord.sub(value).form;
                b.push_gate(gate);
            }
        }
        MillerLoopLayout::CompactReciprocal => {}
    }

    let num_vars = b.num_vars();
    let num_gates = b.num_gates();
    let max_products_per_gate = b.gates().iter().map(|g| g.products()).max().unwrap_or(0);
    let fits_params_main = num_vars <= params.n_vars
        && num_gates <= params.gates_max
        && max_products_per_gate <= params.products_max;

    let (rel, wit) = b.build(&params)?;
    let metrics = TwoChainGroth16Metrics {
        num_vars,
        num_gates,
        max_products_per_gate,
        miller_steps,
        fits_params_main,
    };
    Ok((rel, wit, metrics))
}

// ---------------------------------------------------------------------------
// Genuine CP6 Groth16 Verifier in Relation<Fr_BN254> via 5 x 112-bit CRT
// ---------------------------------------------------------------------------

const CP_BITS: usize = 511;
const LIMB_BITS: usize = 112;
const NUM_LIMBS: usize = 5;
const TOP_LIMB_BITS: usize = CP_BITS - 4 * LIMB_BITS; // 63 bits
const CARRY_LIMBS: usize = 7; // W = 7 * 112 = 784 bits; 2^784 * r_BN254 ≈ 2^1037.6
const K_BIAS_BITS: usize = 522;
const K_TOTAL_BITS: usize = 523; // 4 * 112 + 75
const K_TOP_BITS: usize = K_TOTAL_BITS - 4 * LIMB_BITS; // 75 bits
const CARRY_BIAS_BITS: usize = 123;
const CARRY_TOTAL_BITS: usize = 124;

/// Build a valid BN254 `Params` profile sized for the compiled `Cp6` 2-chain Groth16 verifier.
pub fn cp6_2chain_params(num_vars: usize, num_gates: usize, max_products: usize) -> Result<Params> {
    let n_vars = num_vars.max(1);
    let wr = 11usize;
    let gates_max = num_gates.max(wr).div_ceil(wr) * wr;
    let u = (max_products + 1).max(2048).next_power_of_two();
    Params::for_bn254_circuit(
        n_vars,
        gates_max,
        u,
        4_608,
        64,
        192,
        12,
        11,
        wr,
        1_736_375_024_658_487,
    )
}

// ---------------------------------------------------------------------------
// Exact arbitrary-precision signed integer helper (supports 3066-bit cofactors)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigU(Vec<u64>);

impl BigU {
    fn zero() -> Self {
        Self(Vec::new())
    }
    fn one() -> Self {
        Self(vec![1])
    }
    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }
    fn from_u128(v: u128) -> Self {
        let mut s = Self(vec![v as u64, (v >> 64) as u64]);
        s.trim();
        s
    }
    fn from_limbs(limbs: &[u64]) -> Self {
        let mut s = Self(limbs.to_vec());
        s.trim();
        s
    }
    fn cmp_mag(&self, other: &Self) -> std::cmp::Ordering {
        if self.0.len() != other.0.len() {
            return self.0.len().cmp(&other.0.len());
        }
        for i in (0..self.0.len()).rev() {
            if self.0[i] != other.0[i] {
                return self.0[i].cmp(&other.0[i]);
            }
        }
        std::cmp::Ordering::Equal
    }
    fn add(&self, other: &Self) -> Self {
        let n = self.0.len().max(other.0.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let a = *self.0.get(i).unwrap_or(&0) as u128;
            let b = *other.0.get(i).unwrap_or(&0) as u128;
            let s = a + b + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry > 0 {
            out.push(carry as u64);
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn sub(&self, other: &Self) -> Self {
        debug_assert!(self.cmp_mag(other) != std::cmp::Ordering::Less);
        let mut out = Vec::with_capacity(self.0.len());
        let mut borrow = 0i128;
        for i in 0..self.0.len() {
            let a = self.0[i] as i128;
            let b = *other.0.get(i).unwrap_or(&0) as i128;
            let mut d = a - b - borrow;
            if d < 0 {
                d += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(d as u64);
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.0.len() + other.0.len()];
        for (i, &ai) in self.0.iter().enumerate() {
            let mut c = 0u128;
            for (j, &bj) in other.0.iter().enumerate() {
                let p = (ai as u128) * (bj as u128) + (out[i + j] as u128) + c;
                out[i + j] = p as u64;
                c = p >> 64;
            }
            out[i + other.0.len()] = c as u64;
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn shl_bits(&self, shift: usize) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let word_shift = shift / 64;
        let bit_shift = shift % 64;
        let mut out = vec![0u64; word_shift + self.0.len() + 1];
        let mut carry = 0u64;
        for (i, &w) in self.0.iter().enumerate() {
            if bit_shift == 0 {
                out[i + word_shift] = w;
            } else {
                out[i + word_shift] = (w << bit_shift) | carry;
                carry = w >> (64 - bit_shift);
            }
        }
        if carry != 0 {
            out[word_shift + self.0.len()] = carry;
        }
        let mut r = Self(out);
        r.trim();
        r
    }
    fn bit_len(&self) -> usize {
        match self.0.last() {
            None => 0,
            Some(&top) => (self.0.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }
    fn get_bit(&self, bit: usize) -> bool {
        let w = bit / 64;
        let b = bit % 64;
        self.0.get(w).is_some_and(|&word| ((word >> b) & 1) == 1)
    }
    fn set_bit(&mut self, bit: usize) {
        let w = bit / 64;
        if w >= self.0.len() {
            self.0.resize(w + 1, 0);
        }
        self.0[w] |= 1u64 << (bit % 64);
    }
    fn shl1(&mut self) {
        let mut c = 0u64;
        for w in &mut self.0 {
            let nc = *w >> 63;
            *w = (*w << 1) | c;
            c = nc;
        }
        if c != 0 {
            self.0.push(c);
        }
    }
    fn div_rem(&self, den: &Self) -> (Self, Self) {
        debug_assert!(!den.is_zero());
        if self.cmp_mag(den) == std::cmp::Ordering::Less {
            return (Self::zero(), self.clone());
        }
        let mut q = Self::zero();
        let mut r = Self::zero();
        for bit in (0..self.bit_len()).rev() {
            r.shl1();
            if self.get_bit(bit) {
                if r.0.is_empty() {
                    r.0.push(1);
                } else {
                    r.0[0] |= 1;
                }
            }
            if r.cmp_mag(den) != std::cmp::Ordering::Less {
                r = r.sub(den);
                q.set_bit(bit);
            }
        }
        q.trim();
        r.trim();
        (q, r)
    }
    fn extract_bits_u128(&self, offset: usize, width: usize) -> u128 {
        debug_assert!(width <= 128);
        let mut out = 0u128;
        for b in 0..width {
            if self.get_bit(offset + b) {
                out |= 1u128 << b;
            }
        }
        out
    }
    fn shr_exact_bits(&self, shift: usize, strict: bool) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        if strict {
            for b in 0..shift {
                debug_assert!(
                    !self.get_bit(b),
                    "shr_exact_bits({shift}) failed: bit {b} is non-zero"
                );
            }
        }
        let total = self.bit_len();
        if total <= shift {
            return Self::zero();
        }
        let out_bits = total - shift;
        let mut out = Self(vec![0u64; out_bits.div_ceil(64)]);
        for b in 0..out_bits {
            if self.get_bit(shift + b) {
                out.set_bit(b);
            }
        }
        out.trim();
        out
    }
    fn to_u128(&self) -> u128 {
        debug_assert!(self.0.len() <= 2);
        let lo = *self.0.first().unwrap_or(&0) as u128;
        let hi = *self.0.get(1).unwrap_or(&0) as u128;
        lo | (hi << 64)
    }
    fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.0.len() * 8);
        for &w in &self.0 {
            out.extend_from_slice(&w.to_le_bytes());
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }
    fn pow_u32(&self, mut e: u32) -> Self {
        let mut acc = Self::one();
        let mut base = self.clone();
        while e > 0 {
            if e & 1 == 1 {
                acc = acc.mul(&base);
            }
            e >>= 1;
            if e > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }
    fn mod_inv(a: &Self, m: &Self) -> Self {
        let signed_sub = |an: bool, am: &BigU, bn: bool, bm: &BigU| -> (bool, BigU) {
            let bn2 = !bn;
            if an == bn2 {
                (an, am.add(bm))
            } else {
                match am.cmp_mag(bm) {
                    std::cmp::Ordering::Greater => (an, am.sub(bm)),
                    std::cmp::Ordering::Less => (bn2, bm.sub(am)),
                    std::cmp::Ordering::Equal => (false, BigU::zero()),
                }
            }
        };

        let (mut r0, mut r1) = (m.clone(), a.div_rem(m).1);
        let (mut t0n, mut t0m) = (false, BigU::zero());
        let (mut t1n, mut t1m) = (false, BigU::one());

        while !r1.is_zero() {
            let (q, r2) = r0.div_rem(&r1);
            let qt1m = q.mul(&t1m);
            let (t2n, t2m) = signed_sub(t0n, &t0m, t1n, &qt1m);
            r0 = r1;
            r1 = r2;
            t0n = t1n;
            t0m = t1m;
            t1n = t2n;
            t1m = t2m;
        }
        assert_eq!(r0, BigU::one(), "a and m must be coprime");
        let rem = t0m.div_rem(m).1;
        if t0n && !rem.is_zero() {
            m.sub(&rem)
        } else {
            rem
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigI {
    neg: bool,
    mag: BigU,
}

impl BigI {
    fn zero() -> Self {
        Self {
            neg: false,
            mag: BigU::zero(),
        }
    }
    fn from_i128(v: i128) -> Self {
        if v == 0 {
            Self::zero()
        } else if v < 0 {
            Self {
                neg: true,
                mag: BigU::from_u128(v.unsigned_abs()),
            }
        } else {
            Self {
                neg: false,
                mag: BigU::from_u128(v as u128),
            }
        }
    }
    fn from_u128_5_limbs_112(limbs: [u128; NUM_LIMBS]) -> Self {
        let mut acc = Self::zero();
        for (i, &v) in limbs.iter().enumerate() {
            if v != 0 {
                let mut mag = BigU::from_u128(v);
                mag = mag.shl_bits(LIMB_BITS * i);
                acc = acc.add(&Self { neg: false, mag });
            }
        }
        acc
    }
    fn from_signed_5_limbs_112(limbs: [i128; NUM_LIMBS]) -> Self {
        let mut acc = Self::zero();
        for (i, &v) in limbs.iter().enumerate() {
            if v != 0 {
                let mut term = Self::from_i128(v);
                term.mag = term.mag.shl_bits(LIMB_BITS * i);
                acc = acc.add(&term);
            }
        }
        acc
    }
    fn neg(&self) -> Self {
        if self.mag.is_zero() {
            Self::zero()
        } else {
            Self {
                neg: !self.neg,
                mag: self.mag.clone(),
            }
        }
    }
    fn add(&self, other: &Self) -> Self {
        if self.mag.is_zero() {
            return other.clone();
        }
        if other.mag.is_zero() {
            return self.clone();
        }
        if self.neg == other.neg {
            Self {
                neg: self.neg,
                mag: self.mag.add(&other.mag),
            }
        } else {
            match self.mag.cmp_mag(&other.mag) {
                std::cmp::Ordering::Greater => Self {
                    neg: self.neg,
                    mag: self.mag.sub(&other.mag),
                },
                std::cmp::Ordering::Less => Self {
                    neg: other.neg,
                    mag: other.mag.sub(&self.mag),
                },
                std::cmp::Ordering::Equal => Self::zero(),
            }
        }
    }
    fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }
    fn mul(&self, other: &Self) -> Self {
        if self.mag.is_zero() || other.mag.is_zero() {
            return Self::zero();
        }
        Self {
            neg: self.neg ^ other.neg,
            mag: self.mag.mul(&other.mag),
        }
    }
    fn div_pos(&self, den: &BigU, strict: bool) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let (q, r) = self.mag.div_rem(den);
        if strict {
            debug_assert!(r.is_zero(), "exact division failed with non-zero remainder");
        }
        Self {
            neg: self.neg && !q.is_zero(),
            mag: q,
        }
    }
    fn div_pow2_112(&self, strict: bool) -> Self {
        if self.mag.is_zero() {
            return Self::zero();
        }
        let mag = self.mag.shr_exact_bits(LIMB_BITS, strict);
        Self {
            neg: self.neg && !mag.is_zero(),
            mag,
        }
    }
}

fn fp_to_limbs_112(x: Fp) -> [u128; NUM_LIMBS] {
    let raw = BigU::from_limbs(&x.into_bigint().0);
    [
        raw.extract_bits_u128(0, LIMB_BITS),
        raw.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(2 * LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(3 * LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(4 * LIMB_BITS, TOP_LIMB_BITS),
    ]
}

fn cp6_q_limbs_112() -> [u128; NUM_LIMBS] {
    let raw = BigU::from_limbs(&<Fp as PrimeField>::MODULUS.0);
    [
        raw.extract_bits_u128(0, LIMB_BITS),
        raw.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(2 * LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(3 * LIMB_BITS, LIMB_BITS),
        raw.extract_bits_u128(4 * LIMB_BITS, TOP_LIMB_BITS),
    ]
}

fn cp6_q_mod_r() -> Fr {
    Fr::from_le_bytes_mod_order(&<Fp as PrimeField>::MODULUS.to_bytes_le())
}

fn cp6_bias_q_mod_w() -> [u128; CARRY_LIMBS] {
    let q_big = BigU::from_limbs(&<Fp as PrimeField>::MODULUS.0);
    let shifted = q_big.shl_bits(K_BIAS_BITS);
    std::array::from_fn(|t| shifted.extract_bits_u128(t * LIMB_BITS, LIMB_BITS))
}

fn i128_to_fr(v: i128) -> Fr {
    if v >= 0 {
        Fr::from(v as u128)
    } else {
        -Fr::from(v.unsigned_abs())
    }
}

fn limb_bits_form(bits: &[BitVar]) -> Vec<(usize, Fr)> {
    let mut out = Vec::with_capacity(bits.len());
    let mut coeff = Fr::one();
    for &bv in bits {
        out.push((bv.0, coeff));
        coeff.double_in_place();
    }
    out
}

// ---------------------------------------------------------------------------
// 5 x 112-bit allocated Fp_CP variable & zero-cost symbolic linear combo
// ---------------------------------------------------------------------------

/// Allocated 511-bit `Cp6::BaseField` (`Fp_CP`) witness as 5 contiguous Boolean limbs
/// (`112 + 112 + 112 + 112 + 63 = 511` bits).
#[derive(Clone, Copy, Debug)]
pub struct FpCpVar {
    pub base_bit: u32,
    pub value: Fp,
}

impl FpCpVar {
    pub fn alloc(b: &mut BooleanRelationBuilder, val: Fp) -> Self {
        let ls = fp_to_limbs_112(val);
        let widths = [LIMB_BITS, LIMB_BITS, LIMB_BITS, LIMB_BITS, TOP_LIMB_BITS];
        let base_bit_usize = b.num_vars() + 1;
        let base_bit = u32::try_from(base_bit_usize).expect("FpCpVar base_bit overflowed u32");
        for (i, &width) in widths.iter().enumerate() {
            let lv = ls[i];
            for bit in 0..width {
                let bv = b.alloc_bit(((lv >> bit) & 1) == 1);
                debug_assert_eq!(bv.0, base_bit_usize + i * LIMB_BITS + bit);
            }
        }
        Self {
            base_bit,
            value: val,
        }
    }

    #[inline]
    const fn limb_span(&self, idx: usize) -> (usize, usize) {
        match idx {
            0 => (self.base_bit as usize, LIMB_BITS),
            1 => (self.base_bit as usize + LIMB_BITS, LIMB_BITS),
            2 => (self.base_bit as usize + 2 * LIMB_BITS, LIMB_BITS),
            3 => (self.base_bit as usize + 3 * LIMB_BITS, LIMB_BITS),
            4 => (self.base_bit as usize + 4 * LIMB_BITS, TOP_LIMB_BITS),
            _ => panic!("FpCpVar limb index out of bounds"),
        }
    }

    #[inline]
    fn push_limb_form(&self, idx: usize, scale: Fr, out: &mut Vec<(usize, Fr)>) {
        let (start, len) = self.limb_span(idx);
        out.reserve(len);
        let mut coeff = Fr::one();
        for offset in 0..len {
            out.push((start + offset, scale * coeff));
            coeff.double_in_place();
        }
    }

    fn full_form(&self) -> Vec<(usize, Fr)> {
        let start = self.base_bit as usize;
        let mut out = Vec::with_capacity(CP_BITS);
        let mut pow = Fr::one();
        for offset in 0..CP_BITS {
            out.push((start + offset, pow));
            pow.double_in_place();
        }
        out
    }
}

/// Symbolic integer linear combination of allocated `FpCpVar`s plus a 5×112-bit constant.
#[derive(Clone, Debug)]
pub struct SymFpCp {
    pub terms: Vec<(i64, FpCpVar)>,
    pub const_limbs: [i128; NUM_LIMBS],
    pub fp_val: Fp,
}

impl SymFpCp {
    pub fn zero() -> Self {
        Self {
            terms: Vec::new(),
            const_limbs: [0; NUM_LIMBS],
            fp_val: Fp::zero(),
        }
    }

    pub fn from_const(c: Fp) -> Self {
        let l = fp_to_limbs_112(c);
        Self {
            terms: Vec::new(),
            const_limbs: std::array::from_fn(|i| l[i] as i128),
            fp_val: c,
        }
    }

    pub fn from_var(v: FpCpVar) -> Self {
        let val = v.value;
        Self {
            terms: vec![(1, v)],
            const_limbs: [0; NUM_LIMBS],
            fp_val: val,
        }
    }

    pub fn is_zero_symbolic(&self) -> bool {
        self.terms.is_empty() && self.const_limbs == [0; NUM_LIMBS]
    }

    pub fn is_const_symbolic(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn scale(&self, k: i64) -> Self {
        if k == 0 {
            return Self::zero();
        }
        let fp_k = if k >= 0 {
            Fp::from(k as u64)
        } else {
            -Fp::from(k.unsigned_abs())
        };
        let terms = self.terms.iter().map(|&(c, v)| (c * k, v)).collect();
        let k128 = k as i128;
        Self {
            terms,
            const_limbs: std::array::from_fn(|i| self.const_limbs[i] * k128),
            fp_val: self.fp_val * fp_k,
        }
    }

    pub fn neg(&self) -> Self {
        self.scale(-1)
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for &(c, v) in &other.terms {
            if let Some(slot) = terms.iter_mut().find(|(_, tv)| tv.base_bit == v.base_bit) {
                slot.0 += c;
            } else {
                terms.push((c, v));
            }
        }
        terms.retain(|(c, _)| *c != 0);
        Self {
            terms,
            const_limbs: std::array::from_fn(|i| self.const_limbs[i] + other.const_limbs[i]),
            fp_val: self.fp_val + other.fp_val,
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    fn limb_ints(&self) -> [i128; NUM_LIMBS] {
        let mut out = self.const_limbs;
        for (c, v) in &self.terms {
            let vl = fp_to_limbs_112(v.value);
            let c128 = *c as i128;
            for i in 0..NUM_LIMBS {
                out[i] += c128 * (vl[i] as i128);
            }
        }
        out
    }

    fn limb_form(&self, idx: usize) -> Vec<(usize, Fr)> {
        if idx >= NUM_LIMBS {
            return Vec::new();
        }
        let mut form = Vec::new();
        if self.const_limbs[idx] != 0 {
            form.push((0, i128_to_fr(self.const_limbs[idx])));
        }
        for &(c, v) in &self.terms {
            let c_fr = i128_to_fr(c as i128);
            v.push_limb_form(idx, c_fr, &mut form);
        }
        compact_form(form)
    }

    fn mod_r_form(&self) -> Vec<(usize, Fr)> {
        let mut form = Vec::new();
        let two_112 = Fr::from(1u128 << LIMB_BITS);
        let mut scale = Fr::one();
        for idx in 0..NUM_LIMBS {
            if self.const_limbs[idx] != 0 {
                form.push((0, i128_to_fr(self.const_limbs[idx]) * scale));
            }
            for &(c, v) in &self.terms {
                let c_fr = i128_to_fr(c as i128) * scale;
                v.push_limb_form(idx, c_fr, &mut form);
            }
            scale *= two_112;
        }
        compact_form(form)
    }
}

/// Fused 5×112-bit bilinear CRT check over 511-bit `Fp_CP` inside `Relation<Fr_BN254>`:
///
/// Enforces `sum alpha_m * A_m * B_m + sum beta_l * C_l == R (mod q_CP)` in **8 Praxis gates**
/// (`7` `mod 2^112` limb carry gates verifying `X ≡ 0 (mod 2^784)` + `1` `mod r_BN254` gate).
fn enforce_cp_bilinear_eq(
    b: &mut BooleanRelationBuilder,
    prods: &[(i64, SymFpCp, SymFpCp)],
    lins: &[(i64, SymFpCp)],
    const_rhs: Fp,
    alloc_result: bool,
    strict: bool,
) -> Option<FpCpVar> {
    let mut fp_sum = Fp::zero();
    for (alpha, a, bb) in prods {
        let af = if *alpha >= 0 {
            Fp::from(*alpha as u64)
        } else {
            -Fp::from(alpha.unsigned_abs())
        };
        fp_sum += af * a.fp_val * bb.fp_val;
    }
    for (beta, c) in lins {
        let bf = if *beta >= 0 {
            Fp::from(*beta as u64)
        } else {
            -Fp::from(beta.unsigned_abs())
        };
        fp_sum += bf * c.fp_val;
    }

    let (r_var_opt, r_limbs) = if alloc_result {
        let r_val = fp_sum;
        let r_var = FpCpVar::alloc(b, r_val);
        let rl = fp_to_limbs_112(r_val);
        (Some(r_var), rl)
    } else {
        if strict {
            debug_assert_eq!(
                fp_sum, const_rhs,
                "Cp6 fused zero/const residual mismatch mod q_CP"
            );
        }
        (None, fp_to_limbs_112(const_rhs))
    };

    let prod_limbs: Vec<(i64, [i128; NUM_LIMBS], [i128; NUM_LIMBS])> = prods
        .iter()
        .map(|(alpha, a, bb)| (*alpha, a.limb_ints(), bb.limb_ints()))
        .collect();
    let lin_limbs: Vec<(i64, [i128; NUM_LIMBS])> = lins
        .iter()
        .map(|(beta, c)| (*beta, c.limb_ints()))
        .collect();

    let mut e_z = BigI::zero();
    for &(alpha, al, bl) in &prod_limbs {
        let ai = BigI::from_signed_5_limbs_112(al);
        let bi = BigI::from_signed_5_limbs_112(bl);
        e_z = e_z.add(&BigI::from_i128(alpha as i128).mul(&ai.mul(&bi)));
    }
    for &(beta, cl) in &lin_limbs {
        let ci = BigI::from_signed_5_limbs_112(cl);
        e_z = e_z.add(&BigI::from_i128(beta as i128).mul(&ci));
    }
    e_z = e_z.sub(&BigI::from_u128_5_limbs_112(r_limbs));

    let q_limbs = cp6_q_limbs_112();
    let q_bigu = BigU::from_limbs(&<Fp as PrimeField>::MODULUS.0);
    let k_signed = e_z.div_pos(&q_bigu, strict);

    let k_bias_bigu = BigU::one().shl_bits(K_BIAS_BITS);
    let k_biased_bigi = k_signed.add(&BigI {
        neg: false,
        mag: k_bias_bigu,
    });
    debug_assert!(!k_biased_bigi.neg, "k_biased underflowed");
    debug_assert!(
        k_biased_bigi.mag.bit_len() <= K_TOTAL_BITS,
        "k_biased overflowed (> 2^523): {} bits",
        k_biased_bigi.mag.bit_len()
    );

    let kb_limbs: [u128; NUM_LIMBS] = [
        k_biased_bigi.mag.extract_bits_u128(0, LIMB_BITS),
        k_biased_bigi.mag.extract_bits_u128(LIMB_BITS, LIMB_BITS),
        k_biased_bigi
            .mag
            .extract_bits_u128(2 * LIMB_BITS, LIMB_BITS),
        k_biased_bigi
            .mag
            .extract_bits_u128(3 * LIMB_BITS, LIMB_BITS),
        k_biased_bigi
            .mag
            .extract_bits_u128(4 * LIMB_BITS, K_TOP_BITS),
    ];

    let kb_widths = [LIMB_BITS, LIMB_BITS, LIMB_BITS, LIMB_BITS, K_TOP_BITS];
    let kb_bits: [Vec<BitVar>; NUM_LIMBS] = std::array::from_fn(|idx| {
        let lv = kb_limbs[idx];
        (0..kb_widths[idx])
            .map(|bit| b.alloc_bit(((lv >> bit) & 1) == 1))
            .collect()
    });

    type LimbForms5 = [Vec<(usize, Fr)>; NUM_LIMBS];
    type ProdFormEntry = (i64, LimbForms5, LimbForms5, bool, bool);
    type LinFormEntry = (i64, LimbForms5);

    let prod_forms: Vec<ProdFormEntry> = prods
        .iter()
        .map(|(alpha, a, bb)| {
            (
                *alpha,
                std::array::from_fn(|i| a.limb_form(i)),
                std::array::from_fn(|i| bb.limb_form(i)),
                a.is_const_symbolic(),
                bb.is_const_symbolic(),
            )
        })
        .collect();
    let lin_forms: Vec<LinFormEntry> = lins
        .iter()
        .map(|(beta, c)| (*beta, std::array::from_fn(|i| c.limb_form(i))))
        .collect();

    let carry_bias_u128: u128 = 1u128 << CARRY_BIAS_BITS;
    let carry_bias_fr = Fr::from(carry_bias_u128);
    let two_112_fr = Fr::from(1u128 << LIMB_BITS);
    let bias_q_mod_w = cp6_bias_q_mod_w();

    let mut prev_carry = BigI::zero();
    let mut prev_carry_bits: Option<Vec<BitVar>> = None;

    for t in 0..CARRY_LIMBS {
        let mut s_t = prev_carry.clone();
        for &(alpha, al, bl) in &prod_limbs {
            let a_bi = BigI::from_i128(alpha as i128);
            let i_min = t.saturating_sub(NUM_LIMBS - 1);
            let i_max = t.min(NUM_LIMBS - 1);
            for (i, &ali) in al.iter().enumerate().take(i_max + 1).skip(i_min) {
                let j = t - i;
                let p_ij = BigI::from_i128(ali).mul(&BigI::from_i128(bl[j]));
                s_t = s_t.add(&a_bi.mul(&p_ij));
            }
        }
        if t < NUM_LIMBS {
            for &(beta, cl) in &lin_limbs {
                s_t = s_t.add(&BigI::from_i128(beta as i128).mul(&BigI::from_i128(cl[t])));
            }
            s_t = s_t.sub(&BigI::from_i128(r_limbs[t] as i128));
        }
        {
            let i_min = t.saturating_sub(NUM_LIMBS - 1);
            let i_max = t.min(NUM_LIMBS - 1);
            for (i, &kbi) in kb_limbs.iter().enumerate().take(i_max + 1).skip(i_min) {
                let j = t - i;
                let kp = BigI::from_i128(kbi as i128).mul(&BigI::from_i128(q_limbs[j] as i128));
                s_t = s_t.sub(&kp);
            }
        }
        if bias_q_mod_w[t] != 0 {
            s_t = s_t.add(&BigI::from_i128(bias_q_mod_w[t] as i128));
        }

        let carry_t = s_t.div_pow2_112(strict);
        let carry_biased = carry_t.add(&BigI::from_i128(carry_bias_u128 as i128));
        debug_assert!(!carry_biased.neg, "carry_t underflowed at limb {t}");
        let carry_biased_u128 = carry_biased.mag.to_u128();
        debug_assert!(
            carry_biased_u128 < (1u128 << CARRY_TOTAL_BITS),
            "carry_t overflowed 124 bits at limb {t}"
        );

        let carry_bits: Vec<BitVar> = (0..CARRY_TOTAL_BITS)
            .map(|bit| b.alloc_bit(((carry_biased_u128 >> bit) & 1) == 1))
            .collect();

        let mut g = Gate::empty();
        let mut rhs_lin: Vec<(usize, Fr)> = Vec::new();

        for (idx_p, (alpha, af, bf, a_const, b_const)) in prod_forms.iter().enumerate() {
            let alpha_fr = i128_to_fr(*alpha as i128);
            let (_, al_int, bl_int) = prod_limbs[idx_p];
            let i_min = t.saturating_sub(NUM_LIMBS - 1);
            let i_max = t.min(NUM_LIMBS - 1);
            for i in i_min..=i_max {
                let j = t - i;
                if af[i].is_empty() || bf[j].is_empty() {
                    continue;
                }
                if *a_const {
                    let s = alpha_fr * i128_to_fr(al_int[i]);
                    for &(w, c) in &bf[j] {
                        rhs_lin.push((w, -(s * c)));
                    }
                } else if *b_const {
                    let s = alpha_fr * i128_to_fr(bl_int[j]);
                    for &(w, c) in &af[i] {
                        rhs_lin.push((w, -(s * c)));
                    }
                } else {
                    let lf: Vec<(usize, Fr)> =
                        af[i].iter().map(|&(w, c)| (w, alpha_fr * c)).collect();
                    g.add_product(lf, bf[j].clone());
                }
            }
        }

        if t < NUM_LIMBS {
            for (beta, cf) in &lin_forms {
                let neg_beta = -i128_to_fr(*beta as i128);
                for &(w, c) in &cf[t] {
                    rhs_lin.push((w, neg_beta * c));
                }
            }
            if let Some(rv) = r_var_opt {
                rv.push_limb_form(t, Fr::one(), &mut rhs_lin);
            } else if r_limbs[t] != 0 {
                rhs_lin.push((0, Fr::from(r_limbs[t])));
            }
        }

        {
            let i_min = t.saturating_sub(NUM_LIMBS - 1);
            let i_max = t.min(NUM_LIMBS - 1);
            for (i, bits) in kb_bits.iter().enumerate().take(i_max + 1).skip(i_min) {
                let j = t - i;
                let qj = Fr::from(q_limbs[j]);
                for (w, c) in limb_bits_form(bits) {
                    rhs_lin.push((w, c * qj));
                }
            }
        }

        if bias_q_mod_w[t] != 0 {
            rhs_lin.push((0, -Fr::from(bias_q_mod_w[t])));
        }

        if let Some(ref prev_bits) = prev_carry_bits {
            rhs_lin.push((0, carry_bias_fr));
            for (w, c) in limb_bits_form(prev_bits) {
                rhs_lin.push((w, -c));
            }
        }

        rhs_lin.push((0, -(carry_bias_fr * two_112_fr)));
        for (w, c) in limb_bits_form(&carry_bits) {
            rhs_lin.push((w, c * two_112_fr));
        }

        g.linear = compact_form(rhs_lin);
        b.push_gate(g);

        prev_carry = carry_t;
        prev_carry_bits = Some(carry_bits);
    }

    // 8th gate: exact check mod r_BN254
    let mut g_r = Gate::empty();
    let mut rhs_r: Vec<(usize, Fr)> = Vec::new();

    for (alpha, a, bb) in prods {
        let alpha_fr = i128_to_fr(*alpha as i128);
        let af = a.mod_r_form();
        let bf = bb.mod_r_form();
        if af.is_empty() || bf.is_empty() {
            continue;
        }
        if a.is_const_symbolic() {
            let a_const_fr = af.iter().map(|&(_, c)| c).sum::<Fr>();
            let s = alpha_fr * a_const_fr;
            for (w, c) in bf {
                rhs_r.push((w, -(s * c)));
            }
        } else if bb.is_const_symbolic() {
            let b_const_fr = bf.iter().map(|&(_, c)| c).sum::<Fr>();
            let s = alpha_fr * b_const_fr;
            for (w, c) in af {
                rhs_r.push((w, -(s * c)));
            }
        } else {
            let lf: Vec<(usize, Fr)> = af.into_iter().map(|(w, c)| (w, alpha_fr * c)).collect();
            g_r.add_product(lf, bf);
        }
    }

    for (beta, c) in lins {
        let neg_beta = -i128_to_fr(*beta as i128);
        for (w, coeff) in c.mod_r_form() {
            rhs_r.push((w, neg_beta * coeff));
        }
    }

    if let Some(ref rv) = r_var_opt {
        rhs_r.extend(rv.full_form());
    } else {
        let r_mod_r = Fr::from_le_bytes_mod_order(&const_rhs.into_bigint().to_bytes_le());
        if !r_mod_r.is_zero() {
            rhs_r.push((0, r_mod_r));
        }
    }

    let q_mod_r = cp6_q_mod_r();
    let mut two_112_pow = Fr::one();
    for bits in &kb_bits {
        let scale = two_112_pow * q_mod_r;
        for (w, c) in limb_bits_form(bits) {
            rhs_r.push((w, c * scale));
        }
        two_112_pow *= two_112_fr;
    }

    let two_522_mod_r = Fr::from(2u64).pow([K_BIAS_BITS as u64]);
    rhs_r.push((0, -(two_522_mod_r * q_mod_r)));

    g_r.linear = compact_form(rhs_r);
    b.push_gate(g_r);

    r_var_opt
}

// ---------------------------------------------------------------------------
// Native Cp6 pairing & witness helpers (shared-[2u]B optimal Ate)
// ---------------------------------------------------------------------------

fn signed_naf_u128(mut k: u128) -> Vec<i8> {
    let mut naf = Vec::with_capacity(130);
    while k > 0 {
        if k & 1 == 1 {
            let digit = if (k & 3) == 3 { -1i8 } else { 1i8 };
            naf.push(digit);
            if digit == 1 {
                k -= 1;
            } else {
                k += 1;
            }
        } else {
            naf.push(0);
        }
        k >>= 1;
    }
    naf
}

#[derive(Clone, Copy, Debug)]
struct Cp6AffineLine {
    lambda: Fp,
    mu: Fp,
}

fn cp6_affine_double_g2(t: G2Affine) -> (G2Affine, Cp6AffineLine) {
    let lambda = (t.x.square() * Fp::from(3u64)) * (t.y.double()).inverse().unwrap();
    let mu = t.y - lambda * t.x;
    let x3 = lambda.square() - t.x.double();
    let y3 = lambda * (t.x - x3) - t.y;
    (
        G2Affine::new_unchecked(x3, y3),
        Cp6AffineLine { lambda, mu },
    )
}

fn cp6_affine_add_g2(t: G2Affine, q: G2Affine) -> (G2Affine, Cp6AffineLine) {
    let lambda = (q.y - t.y) * (q.x - t.x).inverse().unwrap();
    let mu = t.y - lambda * t.x;
    let x3 = lambda.square() - t.x - q.x;
    let y3 = lambda * (t.x - x3) - t.y;
    (
        G2Affine::new_unchecked(x3, y3),
        Cp6AffineLine { lambda, mu },
    )
}

/// Evaluate `M`-type sextic twist line `(lambda, mu)` at `P = (x_P, y_P) in G1` in sparse `014` form:
/// `c0 = lambda*x_T - y_T = -mu`, `c1 = -lambda * x_P`, `c4 = y_P`.
fn cp6_eval_line_at_g1(line: &Cp6AffineLine, p: G1Affine) -> Fp6 {
    let c0 = -line.mu;
    let c1 = -(line.lambda * p.x);
    let c4 = p.y;
    Fp6::new(
        Fp3::new(c0, c1, Fp::zero()),
        Fp3::new(Fp::zero(), c4, Fp::zero()),
    )
}

fn cp6_precompute_shared_g2_lines(
    q: G2Affine,
) -> (Vec<Cp6AffineLine>, Cp6AffineLine, Vec<Cp6AffineLine>) {
    let naf_2u = signed_naf_u128(2 * (CP6_U_BN as u128));
    let naf_3u1 = signed_naf_u128(3 * (CP6_U_BN as u128) + 1);
    let neg_q = -q;
    let mut t_2u = q;
    let mut lines_2u = Vec::with_capacity(naf_2u.len() + 30);

    for &digit in naf_2u.iter().rev().skip(1) {
        let (t2, dbl_line) = cp6_affine_double_g2(t_2u);
        t_2u = t2;
        lines_2u.push(dbl_line);
        if digit == 1 {
            let (t3, add_line) = cp6_affine_add_g2(t_2u, q);
            t_2u = t3;
            lines_2u.push(add_line);
        } else if digit == -1 {
            let (t3, sub_line) = cp6_affine_add_g2(t_2u, neg_q);
            t_2u = t3;
            lines_2u.push(sub_line);
        }
    }

    let (_t_c1, line_c1) = cp6_affine_add_g2(t_2u, q);

    let neg_t2u = -t_2u;
    let mut t_p = t_2u;
    let mut lines_3u1 = Vec::with_capacity(naf_3u1.len() + 30);
    for &digit in naf_3u1.iter().rev().skip(1) {
        let (t2, dbl_line) = cp6_affine_double_g2(t_p);
        t_p = t2;
        lines_3u1.push(dbl_line);
        if digit == 1 {
            let (t3, add_line) = cp6_affine_add_g2(t_p, t_2u);
            t_p = t3;
            lines_3u1.push(add_line);
        } else if digit == -1 {
            let (t3, sub_line) = cp6_affine_add_g2(t_p, neg_t2u);
            t_p = t3;
            lines_3u1.push(sub_line);
        }
    }

    (lines_2u, line_c1, lines_3u1)
}

fn cp6_affine_shared_ml(p: G1Affine, q: G2Affine) -> Fp6 {
    if p.is_zero() || q.is_zero() {
        return Fp6::one();
    }
    let naf_2u = signed_naf_u128(2 * (CP6_U_BN as u128));
    let naf_3u1 = signed_naf_u128(3 * (CP6_U_BN as u128) + 1);
    let (lines_2u, line_c1, lines_3u1) = cp6_precompute_shared_g2_lines(q);

    let mut f_2u = Fp6::one();
    let mut idx = 0usize;
    for &digit in naf_2u.iter().rev().skip(1) {
        f_2u = f_2u.square() * cp6_eval_line_at_g1(&lines_2u[idx], p);
        idx += 1;
        if digit != 0 {
            f_2u *= cp6_eval_line_at_g1(&lines_2u[idx], p);
            idx += 1;
        }
    }
    debug_assert_eq!(idx, lines_2u.len());

    let f_c1 = f_2u * cp6_eval_line_at_g1(&line_c1, p);
    let f_2u_inv = f_2u.inverse().expect("f_2u invertible");

    let mut f_p = f_2u;
    let mut idx3 = 0usize;
    for &digit in naf_3u1.iter().rev().skip(1) {
        f_p = f_p.square() * cp6_eval_line_at_g1(&lines_3u1[idx3], p);
        idx3 += 1;
        if digit == 1 {
            f_p *= f_2u * cp6_eval_line_at_g1(&lines_3u1[idx3], p);
            idx3 += 1;
        } else if digit == -1 {
            f_p *= f_2u_inv * cp6_eval_line_at_g1(&lines_3u1[idx3], p);
            idx3 += 1;
        }
    }
    debug_assert_eq!(idx3, lines_3u1.len());

    f_p * f_c1.frobenius_map(1)
}

fn fp6_pow_le_bytes(base: Fp6, exp_le: &[u8]) -> Fp6 {
    let mut acc = Fp6::one();
    for &byte in exp_le.iter().rev() {
        for bit in (0..8).rev() {
            acc.square_in_place();
            if (byte >> bit) & 1 == 1 {
                acc *= base;
            }
        }
    }
    acc
}

fn cp6_inv_lam_mod_cofac_le_bytes() -> &'static [u8] {
    static INV_BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    INV_BYTES
        .get_or_init(|| {
            let q = BigU::from_limbs(&<Fp as PrimeField>::MODULUS.0);
            let r = BigU::from_limbs(&<Fr as PrimeField>::MODULUS.0);
            let q6_m1 = q.pow_u32(6).sub(&BigU::one());
            let (cofac, rem) = q6_m1.div_rem(&r);
            debug_assert!(rem.is_zero());

            let c0 = BigU::from_u128(CP6_ATE_C0);
            let c1 = BigU::from_u128(CP6_ATE_C1 as u128);
            let lam = c0.add(&c1.mul(&q));
            debug_assert!(lam.div_rem(&r).1.is_zero());

            BigU::mod_inv(&lam, &cofac).to_le_bytes()
        })
        .as_slice()
}

/// Witness-assisted pairing data for a genuine `Cp6` Groth16 proof.
#[derive(Clone, Debug)]
pub struct Cp6Groth16PairingWitness {
    pub m_const: Fp6,
    delta_lines_2u: Vec<Cp6AffineLine>,
    delta_line_c1: Cp6AffineLine,
    delta_lines_3u1: Vec<Cp6AffineLine>,
    pub c: Fp6,
    pub c_inv: Fp6,
}

impl Cp6Groth16PairingWitness {
    /// Validate `(vk, public_inputs, proof)` on `Cp6` and compute the exact witness-assisted
    /// final exponentiation residue `c` with `c^(c0 + c1*q_CP) == f_total`.
    pub fn compute(
        vk: &VerifyingKey<Cp6>,
        public_inputs: &[Fr],
        proof: &Proof<Cp6>,
    ) -> Result<Self> {
        if public_inputs.len() + 1 != vk.gamma_abc_g1.len() {
            return Err(PraxisError::InvalidWitness(format!(
                "Cp6 Groth16 public_inputs len {} + 1 != vk.gamma_abc_g1 len {}",
                public_inputs.len(),
                vk.gamma_abc_g1.len()
            )));
        }
        if proof.a.infinity
            || !proof.a.is_on_curve()
            || !proof.a.is_in_correct_subgroup_assuming_on_curve()
        {
            return Err(PraxisError::InvalidWitness(
                "Cp6 proof.a is not a valid non-zero G1 subgroup point".into(),
            ));
        }
        if proof.c.infinity
            || !proof.c.is_on_curve()
            || !proof.c.is_in_correct_subgroup_assuming_on_curve()
        {
            return Err(PraxisError::InvalidWitness(
                "Cp6 proof.c is not a valid non-zero G1 subgroup point".into(),
            ));
        }
        if proof.b.infinity
            || !proof.b.is_on_curve()
            || !proof.b.is_in_correct_subgroup_assuming_on_curve()
        {
            return Err(PraxisError::InvalidWitness(
                "Cp6 proof.b is not a valid non-zero G2 subgroup point".into(),
            ));
        }
        if vk.alpha_g1.is_zero()
            || !vk.alpha_g1.is_on_curve()
            || !vk.alpha_g1.is_in_correct_subgroup_assuming_on_curve()
        {
            return Err(PraxisError::InvalidWitness(
                "Cp6 vk.alpha_g1 is not a valid non-zero G1 subgroup point".into(),
            ));
        }
        if vk.beta_g2.is_zero()
            || !vk.beta_g2.is_on_curve()
            || !vk.beta_g2.is_in_correct_subgroup_assuming_on_curve()
        {
            return Err(PraxisError::InvalidWitness(
                "Cp6 vk.beta_g2 is not a valid non-zero G2 subgroup point".into(),
            ));
        }
        if vk.gamma_g2.is_zero()
            || !vk.gamma_g2.is_on_curve()
            || !vk.gamma_g2.is_in_correct_subgroup_assuming_on_curve()
        {
            return Err(PraxisError::InvalidWitness(
                "Cp6 vk.gamma_g2 is not a valid non-zero G2 subgroup point".into(),
            ));
        }
        if vk.delta_g2.is_zero()
            || !vk.delta_g2.is_on_curve()
            || !vk.delta_g2.is_in_correct_subgroup_assuming_on_curve()
        {
            return Err(PraxisError::InvalidWitness(
                "Cp6 vk.delta_g2 is not a valid non-zero G2 subgroup point".into(),
            ));
        }
        for (i, &ic) in vk.gamma_abc_g1.iter().enumerate() {
            if !ic.is_on_curve() || !ic.is_in_correct_subgroup_assuming_on_curve() {
                return Err(PraxisError::InvalidWitness(format!(
                    "Cp6 vk.gamma_abc_g1[{i}] is not a valid G1 subgroup point"
                )));
            }
        }

        let mut l_proj = G1Projective::from(vk.gamma_abc_g1[0]);
        for (ic, &pub_i) in vk.gamma_abc_g1[1..].iter().zip(public_inputs.iter()) {
            l_proj += *ic * pub_i;
        }
        let l_aff = l_proj.into_affine();

        let m_const = cp6_affine_shared_ml(-l_aff, vk.gamma_g2)
            * cp6_affine_shared_ml(-vk.alpha_g1, vk.beta_g2);
        let ml_ab = cp6_affine_shared_ml(proof.a, proof.b);
        let ml_cd = cp6_affine_shared_ml(-proof.c, vk.delta_g2);
        let f_total = ml_ab * ml_cd * m_const;

        let fe = Cp6::final_exponentiation(MillerLoopOutput(f_total))
            .ok_or_else(|| PraxisError::InvalidWitness("Cp6 final_exponentiation failed".into()))?;
        if fe != PairingOutput(Fp6::one()) {
            return Err(PraxisError::InvalidWitness(
                "Cp6 Groth16 pairing equation e(A,B)*e(-C,delta)*e(-L,gamma)*e(-alpha,beta) != 1"
                    .into(),
            ));
        }

        // Since gcd(c0 + c1*q_CP, (q_CP^6 - 1)/r) == 1 and r^2 \nmid (c0 + c1*q_CP),
        // f_total^((q_CP^6 - 1)/r) == 1  <=>  exists c in Fp6* with c^(c0 + c1*q_CP) == f_total.
        let e_inv_bytes = cp6_inv_lam_mod_cofac_le_bytes();
        let c = fp6_pow_le_bytes(f_total, e_inv_bytes);
        let c_inv = c
            .inverse()
            .ok_or_else(|| PraxisError::InvalidWitness("Cp6 residue c is zero".into()))?;

        // Check c^(c0 + c1*q_CP) == f_total natively
        let c0_limbs = [CP6_ATE_C0 as u64, (CP6_ATE_C0 >> 64) as u64];
        let c1_limbs = [CP6_ATE_C1];
        let c_lam = c.pow(c0_limbs) * c.pow(c1_limbs).frobenius_map(1);
        if c_lam != f_total {
            return Err(PraxisError::InvalidWitness(
                "Cp6 witness-assisted c^(c0 + c1*q_CP) == f_total check failed".into(),
            ));
        }

        let (delta_lines_2u, delta_line_c1, delta_lines_3u1) =
            cp6_precompute_shared_g2_lines(vk.delta_g2);

        Ok(Self {
            m_const,
            delta_lines_2u,
            delta_line_c1,
            delta_lines_3u1,
            c,
            c_inv,
        })
    }
}

// ---------------------------------------------------------------------------
// Symbolic Cp6 Fp6 & G1/G2 circuit primitives
// ---------------------------------------------------------------------------

fn cp6_fp6_to_coords(x: Fp6) -> [Fp; 6] {
    [x.c0.c0, x.c0.c1, x.c0.c2, x.c1.c0, x.c1.c1, x.c1.c2]
}

fn cp6_fp6_from_coords(c: [Fp; 6]) -> Fp6 {
    Fp6::new(Fp3::new(c[0], c[1], c[2]), Fp3::new(c[3], c[4], c[5]))
}

fn fp_to_small_i64(x: Fp) -> i64 {
    if x.is_zero() {
        return 0;
    }
    for v in 1..=10i64 {
        if x == Fp::from(v as u64) {
            return v;
        }
        if x == -Fp::from(v as u64) {
            return -v;
        }
    }
    panic!("unexpected non-small basis product entry in Cp6 Fp6 multiplication table");
}

fn cp6_fp6_mul_table() -> &'static [Vec<(i64, usize, usize)>; 6] {
    static TABLE: OnceLock<[Vec<(i64, usize, usize)>; 6]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut basis = [Fp6::zero(); 6];
        for i in 0..6 {
            let mut c = [Fp::zero(); 6];
            c[i] = Fp::one();
            basis[i] = cp6_fp6_from_coords(c);
        }
        let mut out: [Vec<(i64, usize, usize)>; 6] = std::array::from_fn(|_| Vec::new());
        for (u, &bu) in basis.iter().enumerate() {
            for (v, &bv) in basis.iter().enumerate() {
                let prod = cp6_fp6_to_coords(bu * bv);
                for (k, &pk) in prod.iter().enumerate() {
                    let alpha = fp_to_small_i64(pk);
                    if alpha != 0 {
                        out[k].push((alpha, u, v));
                    }
                }
            }
        }
        out
    })
}

#[derive(Clone, Debug)]
struct SymFpCp6 {
    c: [SymFpCp; 6],
}

impl SymFpCp6 {
    fn alloc(b: &mut BooleanRelationBuilder, val: Fp6) -> Self {
        let coords = cp6_fp6_to_coords(val);
        Self {
            c: std::array::from_fn(|i| SymFpCp::from_var(FpCpVar::alloc(b, coords[i]))),
        }
    }

    fn from_const(val: Fp6) -> Self {
        let coords = cp6_fp6_to_coords(val);
        Self {
            c: std::array::from_fn(|i| SymFpCp::from_const(coords[i])),
        }
    }

    fn from_sparse_014(c0: SymFpCp, c1: SymFpCp, c4: SymFpCp) -> Self {
        Self {
            c: [
                c0,
                c1,
                SymFpCp::zero(),
                SymFpCp::zero(),
                c4,
                SymFpCp::zero(),
            ],
        }
    }

    fn mul_fused(b: &mut BooleanRelationBuilder, a: &Self, y: &Self, strict: bool) -> Self {
        let table = cp6_fp6_mul_table();
        let out = std::array::from_fn(|k| {
            let mut prods = Vec::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || y.c[v].is_zero_symbolic() {
                    continue;
                }
                prods.push((alpha, a.c[u].clone(), y.c[v].clone()));
            }
            if prods.is_empty() {
                return SymFpCp::zero();
            }
            let r = enforce_cp_bilinear_eq(b, &prods, &[], Fp::zero(), true, strict).unwrap();
            SymFpCp::from_var(r)
        });
        Self { c: out }
    }

    fn square_fused(b: &mut BooleanRelationBuilder, a: &Self, strict: bool) -> Self {
        let table = cp6_fp6_mul_table();
        let out = std::array::from_fn(|k| {
            let mut pairs: std::collections::BTreeMap<(usize, usize), i64> =
                std::collections::BTreeMap::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || a.c[v].is_zero_symbolic() {
                    continue;
                }
                let key = if u <= v { (u, v) } else { (v, u) };
                *pairs.entry(key).or_insert(0) += alpha;
            }
            let mut prods = Vec::new();
            for ((u, v), coeff) in pairs {
                if coeff != 0 {
                    prods.push((coeff, a.c[u].clone(), a.c[v].clone()));
                }
            }
            if prods.is_empty() {
                return SymFpCp::zero();
            }
            let r = enforce_cp_bilinear_eq(b, &prods, &[], Fp::zero(), true, strict).unwrap();
            SymFpCp::from_var(r)
        });
        Self { c: out }
    }

    fn enforce_mul_eq_const(
        b: &mut BooleanRelationBuilder,
        a: &Self,
        y: &Self,
        target: Fp6,
        strict: bool,
    ) {
        let table = cp6_fp6_mul_table();
        let target_c = cp6_fp6_to_coords(target);
        for (k, &tk) in target_c.iter().enumerate() {
            let mut prods = Vec::new();
            for &(alpha, u, v) in &table[k] {
                if a.c[u].is_zero_symbolic() || y.c[v].is_zero_symbolic() {
                    continue;
                }
                prods.push((alpha, a.c[u].clone(), y.c[v].clone()));
            }
            enforce_cp_bilinear_eq(b, &prods, &[], tk, false, strict);
        }
    }

    fn frobenius_q_fused(b: &mut BooleanRelationBuilder, a: &Self, strict: bool) -> Self {
        // Basis [1, v, v^2, w, w*v, w*v^2] = [1, w^2, w^4, w, w^3, w^5]
        // Under q-power Frobenius: w -> z6 * w, w^3 -> -w^3.
        let mut basis = [Fp6::zero(); 6];
        for i in 0..6 {
            let mut c = [Fp::zero(); 6];
            c[i] = Fp::one();
            basis[i] = cp6_fp6_from_coords(c).frobenius_map(1);
        }
        let out = std::array::from_fn(|k| {
            let coeff = cp6_fp6_to_coords(basis[k])[k];
            if a.c[k].is_zero_symbolic() {
                return SymFpCp::zero();
            }
            if coeff == Fp::one() {
                a.c[k].clone()
            } else if coeff == -Fp::one() {
                a.c[k].neg()
            } else {
                let r = enforce_cp_bilinear_eq(
                    b,
                    &[(1, a.c[k].clone(), SymFpCp::from_const(coeff))],
                    &[],
                    Fp::zero(),
                    true,
                    strict,
                )
                .unwrap();
                SymFpCp::from_var(r)
            }
        });
        Self { c: out }
    }
}

#[derive(Clone, Debug)]
struct SymCpG1 {
    x: SymFpCp,
    y: SymFpCp,
}

#[derive(Clone, Debug)]
struct SymCpG2 {
    x: SymFpCp,
    y: SymFpCp,
    value: G2Affine,
}

fn enforce_cp_g1_on_curve(b: &mut BooleanRelationBuilder, p: &SymCpG1, strict: bool) {
    let x2 = enforce_cp_bilinear_eq(
        b,
        &[(1, p.x.clone(), p.x.clone())],
        &[],
        Fp::zero(),
        true,
        strict,
    )
    .unwrap();
    let x2_sym = SymFpCp::from_var(x2);
    enforce_cp_bilinear_eq(
        b,
        &[(1, p.y.clone(), p.y.clone()), (-1, x2_sym, p.x.clone())],
        &[],
        Fp::one(),
        false,
        strict,
    );
}

fn enforce_cp_g2_on_curve(b: &mut BooleanRelationBuilder, q: &SymCpG2, strict: bool) {
    let x2 = enforce_cp_bilinear_eq(
        b,
        &[(1, q.x.clone(), q.x.clone())],
        &[],
        Fp::zero(),
        true,
        strict,
    )
    .unwrap();
    let x2_sym = SymFpCp::from_var(x2);
    enforce_cp_bilinear_eq(
        b,
        &[(1, q.y.clone(), q.y.clone()), (-1, x2_sym, q.x.clone())],
        &[],
        Fp::from(3u64),
        false,
        strict,
    );
}

fn fused_cp_g2_double_and_eval(
    b: &mut BooleanRelationBuilder,
    t: &SymCpG2,
    a: &SymCpG1,
    strict: bool,
) -> (SymCpG2, SymFpCp6) {
    let (t2_val, line_val) = cp6_affine_double_g2(t.value);
    let lam = SymFpCp::from_var(FpCpVar::alloc(b, line_val.lambda));
    let x3 = SymFpCp::from_var(FpCpVar::alloc(b, t2_val.x));
    let y3 = SymFpCp::from_var(FpCpVar::alloc(b, t2_val.y));

    // 2 * t.y * lam - 3 * t.x^2 == 0
    enforce_cp_bilinear_eq(
        b,
        &[
            (2, t.y.clone(), lam.clone()),
            (-3, t.x.clone(), t.x.clone()),
        ],
        &[],
        Fp::zero(),
        false,
        strict,
    );
    // lam^2 - 2 * t.x - x3 == 0
    enforce_cp_bilinear_eq(
        b,
        &[(1, lam.clone(), lam.clone())],
        &[(-2, t.x.clone()), (-1, x3.clone())],
        Fp::zero(),
        false,
        strict,
    );
    // lam * (t.x - x3) - t.y - y3 == 0
    let dx = t.x.sub(&x3);
    enforce_cp_bilinear_eq(
        b,
        &[(1, lam.clone(), dx)],
        &[(-1, t.y.clone()), (-1, y3.clone())],
        Fp::zero(),
        false,
        strict,
    );

    // c0 = lam * t.x - t.y (= -mu), c1 = -lam * a.x, c4 = a.y
    let c0 = enforce_cp_bilinear_eq(
        b,
        &[(1, lam.clone(), t.x.clone())],
        &[(-1, t.y.clone())],
        Fp::zero(),
        true,
        strict,
    )
    .unwrap();
    let c1 = enforce_cp_bilinear_eq(b, &[(-1, lam, a.x.clone())], &[], Fp::zero(), true, strict)
        .unwrap();

    let line = SymFpCp6::from_sparse_014(SymFpCp::from_var(c0), SymFpCp::from_var(c1), a.y.clone());

    (
        SymCpG2 {
            x: x3,
            y: y3,
            value: t2_val,
        },
        line,
    )
}

fn fused_cp_g2_add_and_eval(
    b: &mut BooleanRelationBuilder,
    t: &SymCpG2,
    q: &SymCpG2,
    a: &SymCpG1,
    strict: bool,
) -> (SymCpG2, SymFpCp6) {
    let (t3_val, line_val) = cp6_affine_add_g2(t.value, q.value);
    let lam = SymFpCp::from_var(FpCpVar::alloc(b, line_val.lambda));
    let x3 = SymFpCp::from_var(FpCpVar::alloc(b, t3_val.x));
    let y3 = SymFpCp::from_var(FpCpVar::alloc(b, t3_val.y));

    // lam * (q.x - t.x) - (q.y - t.y) == 0
    let dx_qt = q.x.sub(&t.x);
    enforce_cp_bilinear_eq(
        b,
        &[(1, lam.clone(), dx_qt)],
        &[(1, t.y.clone()), (-1, q.y.clone())],
        Fp::zero(),
        false,
        strict,
    );
    // lam^2 - t.x - q.x - x3 == 0
    enforce_cp_bilinear_eq(
        b,
        &[(1, lam.clone(), lam.clone())],
        &[(-1, t.x.clone()), (-1, q.x.clone()), (-1, x3.clone())],
        Fp::zero(),
        false,
        strict,
    );
    // lam * (t.x - x3) - t.y - y3 == 0
    let dx = t.x.sub(&x3);
    enforce_cp_bilinear_eq(
        b,
        &[(1, lam.clone(), dx)],
        &[(-1, t.y.clone()), (-1, y3.clone())],
        Fp::zero(),
        false,
        strict,
    );

    let c0 = enforce_cp_bilinear_eq(
        b,
        &[(1, lam.clone(), t.x.clone())],
        &[(-1, t.y.clone())],
        Fp::zero(),
        true,
        strict,
    )
    .unwrap();
    let c1 = enforce_cp_bilinear_eq(b, &[(-1, lam, a.x.clone())], &[], Fp::zero(), true, strict)
        .unwrap();

    let line = SymFpCp6::from_sparse_014(SymFpCp::from_var(c0), SymFpCp::from_var(c1), a.y.clone());

    (
        SymCpG2 {
            x: x3,
            y: y3,
            value: t3_val,
        },
        line,
    )
}

fn fused_cp_eval_const_line(
    b: &mut BooleanRelationBuilder,
    line: &Cp6AffineLine,
    p: &SymCpG1,
    strict: bool,
) -> SymFpCp6 {
    let neg_lam = -line.lambda;
    let neg_mu = -line.mu;
    let c1 = enforce_cp_bilinear_eq(
        b,
        &[(1, p.x.clone(), SymFpCp::from_const(neg_lam))],
        &[],
        Fp::zero(),
        true,
        strict,
    )
    .unwrap();
    SymFpCp6::from_sparse_014(
        SymFpCp::from_const(neg_mu),
        SymFpCp::from_var(c1),
        p.y.clone(),
    )
}

fn compile_cp6_core(
    vk: &VerifyingKey<Cp6>,
    public_inputs: &[Fr],
    proof: &Proof<Cp6>,
    pw: &Cp6Groth16PairingWitness,
    strict: bool,
) -> Result<(Relation<Fr>, Vec<Fr>, TwoChainGroth16Metrics)> {
    let naf_2u = signed_naf_u128(2 * (CP6_U_BN as u128));
    let naf_3u1 = signed_naf_u128(3 * (CP6_U_BN as u128) + 1);
    let mut b = BooleanRelationBuilder::new();

    // 1. Allocate proof (A, B, C) and enforce exact curve membership
    let a_sym = SymCpG1 {
        x: SymFpCp::from_var(FpCpVar::alloc(&mut b, proof.a.x)),
        y: SymFpCp::from_var(FpCpVar::alloc(&mut b, proof.a.y)),
    };
    let b_sym = SymCpG2 {
        x: SymFpCp::from_var(FpCpVar::alloc(&mut b, proof.b.x)),
        y: SymFpCp::from_var(FpCpVar::alloc(&mut b, proof.b.y)),
        value: proof.b,
    };
    let c_sym = SymCpG1 {
        x: SymFpCp::from_var(FpCpVar::alloc(&mut b, proof.c.x)),
        y: SymFpCp::from_var(FpCpVar::alloc(&mut b, proof.c.y)),
    };
    let c_fp6 = SymFpCp6::alloc(&mut b, pw.c);
    let c_inv_fp6 = SymFpCp6::alloc(&mut b, pw.c_inv);

    enforce_cp_g1_on_curve(&mut b, &a_sym, strict);
    enforce_cp_g2_on_curve(&mut b, &b_sym, strict);
    enforce_cp_g1_on_curve(&mut b, &c_sym, strict);
    SymFpCp6::enforce_mul_eq_const(&mut b, &c_fp6, &c_inv_fp6, Fp6::one(), strict);

    let neg_c_sym = SymCpG1 {
        x: c_sym.x.clone(),
        y: c_sym.y.neg(),
    };
    let neg_b_sym = SymCpG2 {
        x: b_sym.x.clone(),
        y: b_sym.y.neg(),
        value: -proof.b,
    };

    // 2. Shared 2u Miller loop with c_inv fused into MSB and NAF steps
    let mut t_2u = b_sym.clone();
    let mut f_2u = c_inv_fp6.clone();
    let mut d_idx = 0usize;

    for &digit in naf_2u.iter().rev().skip(1) {
        let (t2, l_b) = fused_cp_g2_double_and_eval(&mut b, &t_2u, &a_sym, strict);
        t_2u = t2;
        let l_d = fused_cp_eval_const_line(&mut b, &pw.delta_lines_2u[d_idx], &neg_c_sym, strict);
        d_idx += 1;

        let f2 = SymFpCp6::square_fused(&mut b, &f_2u, strict);
        let l_pair = SymFpCp6::mul_fused(&mut b, &l_b, &l_d, strict);
        f_2u = SymFpCp6::mul_fused(&mut b, &f2, &l_pair, strict);

        if digit == 1 {
            let (t3, l_b_add) = fused_cp_g2_add_and_eval(&mut b, &t_2u, &b_sym, &a_sym, strict);
            t_2u = t3;
            let l_d_add =
                fused_cp_eval_const_line(&mut b, &pw.delta_lines_2u[d_idx], &neg_c_sym, strict);
            d_idx += 1;
            let l_pair_add = SymFpCp6::mul_fused(&mut b, &l_b_add, &l_d_add, strict);
            let f_lp = SymFpCp6::mul_fused(&mut b, &f_2u, &l_pair_add, strict);
            f_2u = SymFpCp6::mul_fused(&mut b, &f_lp, &c_inv_fp6, strict);
        } else if digit == -1 {
            let (t3, l_b_sub) = fused_cp_g2_add_and_eval(&mut b, &t_2u, &neg_b_sym, &a_sym, strict);
            t_2u = t3;
            let l_d_sub =
                fused_cp_eval_const_line(&mut b, &pw.delta_lines_2u[d_idx], &neg_c_sym, strict);
            d_idx += 1;
            let l_pair_sub = SymFpCp6::mul_fused(&mut b, &l_b_sub, &l_d_sub, strict);
            let f_lp = SymFpCp6::mul_fused(&mut b, &f_2u, &l_pair_sub, strict);
            f_2u = SymFpCp6::mul_fused(&mut b, &f_lp, &c_fp6, strict);
        }
    }
    debug_assert_eq!(d_idx, pw.delta_lines_2u.len());

    let f_2u_val = cp6_fp6_from_coords(std::array::from_fn(|i| f_2u.c[i].fp_val));
    let f_2u_inv_val = f_2u_val
        .inverse()
        .ok_or_else(|| PraxisError::InvalidWitness("f_2u is zero".into()))?;
    let f_2u_inv = SymFpCp6::alloc(&mut b, f_2u_inv_val);
    SymFpCp6::enforce_mul_eq_const(&mut b, &f_2u, &f_2u_inv, Fp6::one(), strict);

    // 3. c1 = 2u + 1 step
    let (t_c1, l_b_c1) = fused_cp_g2_add_and_eval(&mut b, &t_2u, &b_sym, &a_sym, strict);
    let l_d_c1 = fused_cp_eval_const_line(&mut b, &pw.delta_line_c1, &neg_c_sym, strict);
    let l_pair_c1 = SymFpCp6::mul_fused(&mut b, &l_b_c1, &l_d_c1, strict);
    let f_c1_pre = SymFpCp6::mul_fused(&mut b, &f_2u, &l_pair_c1, strict);
    let f_c1 = SymFpCp6::mul_fused(&mut b, &f_c1_pre, &c_inv_fp6, strict);

    // 4. c0 = (3u + 1) * 2u loop starting from (t_2u, f_2u)
    let neg_t_2u = SymCpG2 {
        x: t_2u.x.clone(),
        y: t_2u.y.neg(),
        value: -t_2u.value,
    };
    let mut t_p = t_2u.clone();
    let mut f_p = f_2u.clone();
    let mut d3_idx = 0usize;

    for &digit in naf_3u1.iter().rev().skip(1) {
        let (t2, l_b) = fused_cp_g2_double_and_eval(&mut b, &t_p, &a_sym, strict);
        t_p = t2;
        let l_d = fused_cp_eval_const_line(&mut b, &pw.delta_lines_3u1[d3_idx], &neg_c_sym, strict);
        d3_idx += 1;

        let f2 = SymFpCp6::square_fused(&mut b, &f_p, strict);
        let l_pair = SymFpCp6::mul_fused(&mut b, &l_b, &l_d, strict);
        f_p = SymFpCp6::mul_fused(&mut b, &f2, &l_pair, strict);

        if digit == 1 {
            let (t3, l_b_add) = fused_cp_g2_add_and_eval(&mut b, &t_p, &t_2u, &a_sym, strict);
            t_p = t3;
            let l_d_add =
                fused_cp_eval_const_line(&mut b, &pw.delta_lines_3u1[d3_idx], &neg_c_sym, strict);
            d3_idx += 1;
            let l_pair_add = SymFpCp6::mul_fused(&mut b, &l_b_add, &l_d_add, strict);
            let f_lp = SymFpCp6::mul_fused(&mut b, &f_p, &l_pair_add, strict);
            f_p = SymFpCp6::mul_fused(&mut b, &f_lp, &f_2u, strict);
        } else if digit == -1 {
            let (t3, l_b_sub) = fused_cp_g2_add_and_eval(&mut b, &t_p, &neg_t_2u, &a_sym, strict);
            t_p = t3;
            let l_d_sub =
                fused_cp_eval_const_line(&mut b, &pw.delta_lines_3u1[d3_idx], &neg_c_sym, strict);
            d3_idx += 1;
            let l_pair_sub = SymFpCp6::mul_fused(&mut b, &l_b_sub, &l_d_sub, strict);
            let f_lp = SymFpCp6::mul_fused(&mut b, &f_p, &l_pair_sub, strict);
            f_p = SymFpCp6::mul_fused(&mut b, &f_lp, &f_2u_inv, strict);
        }
    }
    debug_assert_eq!(d3_idx, pw.delta_lines_3u1.len());

    // 5. G2 subgroup consistency: [c0]B + pi_q([c1]B) == O  <=>  t_p.x == z6^4 * t_c1.x and t_p.y == t_c1.y
    enforce_cp_bilinear_eq(
        &mut b,
        &[(-1, t_c1.x.clone(), SymFpCp::from_const(CP6_TWIST_FROB_X))],
        &[(1, t_p.x)],
        Fp::zero(),
        false,
        strict,
    );
    enforce_cp_bilinear_eq(
        &mut b,
        &[],
        &[(1, t_p.y), (-1, t_c1.y)],
        Fp::zero(),
        false,
        strict,
    );

    // 6. Final pairing equation: f_p * (f_c1)^q * M_const == 1
    let f_c1_q = SymFpCp6::frobenius_q_fused(&mut b, &f_c1, strict);
    let m_const_sym = SymFpCp6::from_const(pw.m_const);
    let f_p_m = SymFpCp6::mul_fused(&mut b, &f_p, &m_const_sym, strict);
    SymFpCp6::enforce_mul_eq_const(&mut b, &f_p_m, &f_c1_q, Fp6::one(), strict);

    let _ = (vk, public_inputs);
    let raw_vars = b.num_vars();
    let raw_gates = b.num_gates();
    let max_products_per_gate = b.gates().iter().map(|g| g.products()).max().unwrap_or(0);
    let params = cp6_2chain_params(raw_vars, raw_gates, max_products_per_gate)?;
    let (rel, wit) = b.build(&params)?;

    let p_main = Params::main_bn254();
    let fits_params_main = params.n_vars <= p_main.n_vars
        && params.gates_max <= p_main.gates_max
        && max_products_per_gate <= p_main.products_max;

    let metrics = TwoChainGroth16Metrics {
        num_vars: params.n_vars,
        num_gates: params.gates_max,
        max_products_per_gate,
        miller_steps: (naf_2u.len() - 1) + (naf_3u1.len() - 1) + 1,
        fits_params_main,
    };

    Ok((rel, wit, metrics))
}

/// Compile a **genuine `Cp6` Groth16 3-pairing verifier** into `Relation<Fr_BN254>` using
/// `5 × 112`-bit CRT arithmetic calibrated against [`cp6_2chain_params`].
pub fn compile_cp6_2chain_groth16_verifier(
    vk: &VerifyingKey<Cp6>,
    public_inputs: &[Fr],
    proof: &Proof<Cp6>,
) -> Result<(Relation<Fr>, Vec<Fr>, TwoChainGroth16Metrics)> {
    let pw = Cp6Groth16PairingWitness::compute(vk, public_inputs, proof)?;
    compile_cp6_core(vk, public_inputs, proof, &pw, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::k6_curve::{G1Config, G2Config, G2Projective};
    use ark_ec::models::short_weierstrass::SWCurveConfig;
    use ark_groth16::Groth16;
    use ark_r1cs_std::{alloc::AllocVar, eq::EqGadget, fields::fp::FpVar};
    use ark_relations::r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError};
    use ark_snark::SNARK;
    use rand::{SeedableRng, rngs::StdRng};

    #[derive(Clone)]
    struct TestCp6Circuit {
        a: Option<Fr>,
        b: Option<Fr>,
        c_pub: Option<Fr>,
        d_pub: Option<Fr>,
    }

    impl ConstraintSynthesizer<Fr> for TestCp6Circuit {
        fn generate_constraints(
            self,
            cs: ConstraintSystemRef<Fr>,
        ) -> std::result::Result<(), SynthesisError> {
            let a = FpVar::new_witness(cs.clone(), || {
                self.a.ok_or(SynthesisError::AssignmentMissing)
            })?;
            let b = FpVar::new_witness(cs.clone(), || {
                self.b.ok_or(SynthesisError::AssignmentMissing)
            })?;
            let c_pub = FpVar::new_input(cs.clone(), || {
                self.c_pub.ok_or(SynthesisError::AssignmentMissing)
            })?;
            let d_pub =
                FpVar::new_input(cs, || self.d_pub.ok_or(SynthesisError::AssignmentMissing))?;
            let a2 = &a * &a;
            let b2 = &b * &b;
            (&a2 + &b2).enforce_equal(&c_pub)?;
            (&a * &b + FpVar::Constant(Fr::from(9u64))).enforce_equal(&d_pub)?;
            Ok(())
        }
    }

    fn overwrite_fp_cp_bits(wit: &mut [Fr], start_1based: usize, val: Fp) {
        let ls = fp_to_limbs_112(val);
        let widths = [LIMB_BITS, LIMB_BITS, LIMB_BITS, LIMB_BITS, TOP_LIMB_BITS];
        let mut idx = start_1based;
        for (i, &w) in widths.iter().enumerate() {
            let lv = ls[i];
            for bit in 0..w {
                wit[idx] = if ((lv >> bit) & 1) == 1 {
                    Fr::one()
                } else {
                    Fr::zero()
                };
                idx += 1;
            }
        }
    }

    #[test]
    fn fr6_tower_over_bn254_fr_is_a_valid_field() {
        let five = Fr::from(5u64);
        let mut q_m1_div2 = <Fr as PrimeField>::MODULUS.0;
        q_m1_div2[0] -= 1;
        for i in 0..4 {
            let next_bit = if i < 3 { q_m1_div2[i + 1] & 1 } else { 0 };
            q_m1_div2[i] = (q_m1_div2[i] >> 1) | (next_bit << 63);
        }
        assert_eq!(five.pow(q_m1_div2), -Fr::one());

        let a = Fr6::new(
            Fr2::new(Fr::from(3u64), Fr::from(5u64)),
            Fr2::new(Fr::from(7u64), Fr::from(11u64)),
            Fr2::new(Fr::from(13u64), Fr::from(17u64)),
        );
        let a_inv = a.inv().expect("Fr6 invertible");
        assert_eq!(a.mul_el(a_inv), Fr6::ONE);
    }

    #[test]
    fn native_2chain_groth16_verifier_fits_strictly_inside_params_main_bn254() {
        let (rel, wit, metrics) =
            compile_native_2chain_groth16_in_params_main().expect("must build inside Params.main");

        assert!(metrics.fits_params_main);
        assert!(rel.check_in_shape(&Params::main_bn254()).is_ok());
        assert!(rel.is_witness(&wit));

        let mut bad = wit;
        bad[1] = Fr::one() - bad[1];
        assert!(!rel.is_witness(&bad));
    }

    #[test]
    fn reciprocal_fr6_step_is_the_inverse_of_the_forward_step() {
        let h = Fr6::from_coords([2u64, 3, 5, 7, 11, 13].map(Fr::from));
        let line = Fr6::from_coords([17u64, 19, 23, 29, 31, 37].map(Fr::from));
        let mut b = BooleanRelationBuilder::new();
        let h_var = NativeSymFr6::alloc(&mut b, h);
        let line_var = NativeSymFr6::alloc(&mut b, line);
        let next = NativeSymFr6::square_div_line(&mut b, &h_var, &line_var).unwrap();
        let forward = h.inv().unwrap().square().mul_el(line);
        assert_eq!(next.val.mul_el(forward), Fr6::ONE);
        let zero = NativeSymFr6::from_const(Fr6::from_coords([Fr::zero(); 6]));
        assert!(NativeSymFr6::square_div_line(&mut b, &h_var, &zero).is_err());
        let (rel, mut wit) = b.build_unpadded();
        assert!(rel.is_witness(&wit));
        let output_bit = next.c[0].form[0].0;
        wit[output_bit] = Fr::one() - wit[output_bit];
        assert!(!rel.is_witness(&wit));
    }

    #[test]
    fn reciprocal_fr6_fits_in_half_the_original_ciphertext_at_main_params() {
        // Both layouts allocate six little-endian field coordinates immediately
        // before checking the public terminal value, then pad the witness.
        fn terminal(witness: &[Fr], last: usize) -> Fr6 {
            let width = Fr::MODULUS_BIT_SIZE as usize;
            let start = last + 1 - 6 * width;
            Fr6::from_coords(std::array::from_fn(|i| {
                let bits = &witness[start + i * width..start + (i + 1) * width];
                bits.iter()
                    .rev()
                    .fold(Fr::zero(), |v, bit| v.double() + bit)
            }))
        }
        let p = Params::main_bn254();
        let (rel, wit, metrics) = MillerLoopLayout::Reciprocal
            .compile_native_2chain_in_params_main()
            .unwrap();
        assert!(rel.is_witness(&wit));
        assert!(metrics.fits_params_main);
        assert_eq!((metrics.num_vars, metrics.num_gates), (182_118, 714));
        assert_eq!(
            praxis_core::wire_byte_len_bn254_compact(&p, &rel).unwrap(),
            3_970_591_910
        );
        let public_m = Fr6::from_coords(NATIVE_FR6_TERMINAL);
        assert_eq!(terminal(&wit, metrics.num_vars), public_m);
        let (_, forward, original) = compile_native_2chain_groth16_in_params_main().unwrap();
        assert_eq!(
            public_m.mul_el(terminal(&forward, original.num_vars)),
            Fr6::ONE
        );
    }

    #[test]
    fn compact_fr6_uses_the_public_terminal_and_scaled_slope() {
        fn set_ax(witness: &mut [Fr], x: Fr) {
            let width = Fr::MODULUS_BIT_SIZE as usize;
            // A_x, A_y and A_x² occupy the first three field coordinates.
            for (start, value) in [(1, x), (1 + 2 * width, x.square())] {
                let bits = value.into_bigint();
                for (i, bit) in witness[start..start + width].iter_mut().enumerate() {
                    *bit = Fr::from(bits.get_bit(i));
                }
            }
        }

        let params = Params::main_bn254();
        let (rel, mut witness, metrics) = MillerLoopLayout::CompactReciprocal
            .compile_native_2chain_in_params_main()
            .unwrap();
        assert!(metrics.fits_params_main);
        assert_eq!((metrics.num_vars, metrics.num_gates), (163_830, 642));
        assert_eq!(metrics.max_products_per_gate, 17);
        assert_eq!(
            praxis_core::wire_byte_len_bn254_compact(&params, &rel).unwrap(),
            3_576_741_542
        );
        assert!(rel.is_witness(&witness));

        // A different cube root of A_x³ keeps the same A_y and scaled Miller trace.
        let omega = ((-Fr::from(3u64)).sqrt().unwrap() - Fr::one()) / Fr::from(2u64);
        assert_ne!(omega, Fr::one());
        assert_eq!(omega.square() * omega, Fr::one());
        set_ax(&mut witness, Fr::from(3u64) * omega);
        assert!(rel.is_witness(&witness));
        assert!(NATIVE_FR6_CURVE_B.legendre().is_qnr());
        set_ax(&mut witness, Fr::zero());
        assert!(!rel.is_witness(&witness));

        set_ax(&mut witness, Fr::from(3u64));
        // The last witness coordinate is the slope. The six terminal gates must detect a change.
        witness[metrics.num_vars] = Fr::one() - witness[metrics.num_vars];
        assert!(
            rel.gates[metrics.num_gates - 6..metrics.num_gates]
                .iter()
                .any(|gate| !gate.eval_residual(&witness).is_zero())
        );
    }

    #[test]
    fn cp6_2chain_groth16_verifier_compiles_verifies_and_rejects_all_tampers() {
        let mut rng = StdRng::seed_from_u64(0x2C60_0001);
        let empty = TestCp6Circuit {
            a: None,
            b: None,
            c_pub: None,
            d_pub: None,
        };
        let (pk, vk) = Groth16::<Cp6>::circuit_specific_setup(empty, &mut rng).expect("Cp6 setup");

        let a = Fr::from(13u64);
        let b_val = Fr::from(29u64);
        let c_pub = a * a + b_val * b_val;
        let d_pub = a * b_val + Fr::from(9u64);
        let pub_inputs = vec![c_pub, d_pub];

        let proof = Groth16::<Cp6>::prove(
            &pk,
            TestCp6Circuit {
                a: Some(a),
                b: Some(b_val),
                c_pub: Some(c_pub),
                d_pub: Some(d_pub),
            },
            &mut rng,
        )
        .expect("Cp6 prove");
        assert!(Groth16::<Cp6>::verify(&vk, &pub_inputs, &proof).unwrap());

        let t0 = std::time::Instant::now();
        let (rel, wit, metrics) = compile_cp6_2chain_groth16_verifier(&vk, &pub_inputs, &proof)
            .expect("CP6 2-chain verifier compile");
        let dt_compile = t0.elapsed();

        let params = cp6_2chain_params(
            metrics.num_vars,
            metrics.num_gates,
            metrics.max_products_per_gate,
        )
        .expect("cp6_2chain_params");
        assert!(params.validate_bn254().is_ok());
        assert!(rel.check_in_shape(&params).is_ok());
        assert!(!metrics.fits_params_main);
        assert!(rel.is_witness(&wit));

        println!(
            "CP6 2-chain Groth16 verifier (5x112-bit CRT): {} vars, {} gates, max {} prod/gate, {} Miller steps ({:.2?})",
            metrics.num_vars,
            metrics.num_gates,
            metrics.max_products_per_gate,
            metrics.miller_steps,
            dt_compile
        );

        // 1. Direct witness-vector tampering checks on compiled Relation<Fr>:
        // Layout at start of witness:
        // a.x [1..512], a.y [512..1023], b.x [1023..1534], b.y [1534..2045],
        // c.x [2045..2556], c.y [2556..3067], c_res [3067..6133], c_inv [6133..9199].
        let wrong_g1 =
            (G1Projective::from(proof.a) + G1Projective::from(G1Affine::generator())).into_affine();
        let wrong_g2 =
            (G2Projective::from(proof.b) + G2Projective::from(G2Affine::generator())).into_affine();

        // Tamper proof.a (wrong on-curve point + off-curve point)
        let mut bad = wit.clone();
        overwrite_fp_cp_bits(&mut bad, 1, wrong_g1.x);
        overwrite_fp_cp_bits(&mut bad, 1 + CP_BITS, wrong_g1.y);
        assert!(!rel.is_witness(&bad));

        let mut bad_off = wit.clone();
        overwrite_fp_cp_bits(&mut bad_off, 1 + CP_BITS, proof.a.y + Fp::one());
        assert!(!rel.is_witness(&bad_off));

        // Tamper proof.b (wrong on-curve + off-curve)
        let mut bad_b = wit.clone();
        overwrite_fp_cp_bits(&mut bad_b, 1 + 2 * CP_BITS, wrong_g2.x);
        overwrite_fp_cp_bits(&mut bad_b, 1 + 3 * CP_BITS, wrong_g2.y);
        assert!(!rel.is_witness(&bad_b));

        let mut bad_b_off = wit.clone();
        overwrite_fp_cp_bits(&mut bad_b_off, 1 + 3 * CP_BITS, proof.b.y + Fp::one());
        assert!(!rel.is_witness(&bad_b_off));

        // Tamper proof.c (wrong on-curve + off-curve)
        let mut bad_c = wit.clone();
        overwrite_fp_cp_bits(&mut bad_c, 1 + 4 * CP_BITS, wrong_g1.x);
        overwrite_fp_cp_bits(&mut bad_c, 1 + 5 * CP_BITS, wrong_g1.y);
        assert!(!rel.is_witness(&bad_c));

        let mut bad_c_off = wit.clone();
        overwrite_fp_cp_bits(&mut bad_c_off, 1 + 5 * CP_BITS, proof.c.y + Fp::one());
        assert!(!rel.is_witness(&bad_c_off));

        // Tamper residue witness c = 0 and c = wrong non-zero
        let mut bad_res_zero = wit.clone();
        for i in 0..6 {
            overwrite_fp_cp_bits(&mut bad_res_zero, 1 + (6 + i) * CP_BITS, Fp::zero());
        }
        assert!(!rel.is_witness(&bad_res_zero));

        let mut bad_res_wrong = wit.clone();
        overwrite_fp_cp_bits(&mut bad_res_wrong, 1 + 6 * CP_BITS, Fp::from(12345u64));
        assert!(!rel.is_witness(&bad_res_wrong));

        // 2. Full cheating-prover test: fix (vk, public_inputs) relation, substitute wrong on-curve A',
        // recompute ALL honest intermediate curve/Miller/CRT wires for (A', B, C), and check rejection!
        let mut cheated_proof = proof.clone();
        cheated_proof.a = wrong_g1;
        let pw_honest = Cp6Groth16PairingWitness::compute(&vk, &pub_inputs, &proof).unwrap();
        let (_rel_cheat, cheated_wit, _) =
            compile_cp6_core(&vk, &pub_inputs, &cheated_proof, &pw_honest, false).unwrap();
        assert!(!rel.is_witness(&cheated_wit));

        // 3. Compiler-level rejection tests: tampered proof.a/b/c, tampered public_inputs, wrong vk
        assert!(compile_cp6_2chain_groth16_verifier(&vk, &pub_inputs, &cheated_proof).is_err());

        let mut bad_proof_b = proof.clone();
        bad_proof_b.b = wrong_g2;
        assert!(compile_cp6_2chain_groth16_verifier(&vk, &pub_inputs, &bad_proof_b).is_err());

        let mut bad_proof_c = proof.clone();
        bad_proof_c.c =
            (G1Projective::from(proof.c) + G1Projective::from(G1Affine::generator())).into_affine();
        assert!(compile_cp6_2chain_groth16_verifier(&vk, &pub_inputs, &bad_proof_c).is_err());

        let mut bad_proof_off = proof.clone();
        bad_proof_off.a = G1Affine::new_unchecked(proof.a.x, proof.a.y + Fp::one());
        assert!(compile_cp6_2chain_groth16_verifier(&vk, &pub_inputs, &bad_proof_off).is_err());

        let bad_pub = vec![c_pub + Fr::one(), d_pub];
        assert!(compile_cp6_2chain_groth16_verifier(&vk, &bad_pub, &proof).is_err());

        let (_pk2, vk2) = Groth16::<Cp6>::circuit_specific_setup(
            TestCp6Circuit {
                a: None,
                b: None,
                c_pub: None,
                d_pub: None,
            },
            &mut rng,
        )
        .unwrap();
        assert!(compile_cp6_2chain_groth16_verifier(&vk2, &pub_inputs, &proof).is_err());

        // Check that G1/G2 generators actually differ from curve-torsion points
        assert_ne!(G1Config::COEFF_B, G2Config::COEFF_B);
    }
}
