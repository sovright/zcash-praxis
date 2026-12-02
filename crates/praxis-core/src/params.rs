use ark_bn254::Fr;
use ark_bw6_761::Fr as Bw6Fr;
use ark_ff::PrimeField;
use serde::{Deserialize, Serialize};

use crate::error::{PraxisError, Result};

/// Maximum safe witness variable count (`N`) for bounded resource allocation.
/// Accommodates all legitimate profiles including `cp6_2chain_params` (~7.6M vars).
pub const MAX_SAFE_VARS: usize = 16_000_000;

/// Maximum safe gate count (`gates_max`) for bounded resource allocation.
/// Accommodates all legitimate profiles including `cp6_2chain_params` (~32k gates).
pub const MAX_SAFE_GATES: usize = 131_072;

/// Maximum safe QAP domain size (`d_deg = N + 2 + U * gates_max`) for bounded allocation.
/// Accommodates all legitimate profiles including `cp6_2chain_params` (~73M).
pub const MAX_SAFE_D_DEG: usize = 134_217_728;

/// Maximum safe Kummer extension degree (`n`) for bounded allocation.
pub const MAX_SAFE_N: usize = 65_536;

/// BN254 scalar field order `q`, matching `Praxis.Constants.q` and `Praxis.Encryption.BN254.r`.
pub const BN254_Q_DEC: &str =
    "21888242871839275222246405745257275088548364400416034343698204186575808495617";

/// Primitive `n`-th root of unity `beta` for `Params.main`, matching `Praxis.Constants.beta`.
pub const MAIN_BETA_DEC: &str =
    "15455056031545522072329890326622223210121953105925913337013641664433101999706";

/// BW6-761 scalar field order `q` (= BLS12-377 base field `Fq`, 377-bit modulus).
/// `q - 1` is divisible by `2^46 * 3^1` (note: `9` does NOT divide `q - 1`).
pub const BW6_761_Q_DEC: &str = "258664426012969094010652733694893533536393512754914660539884262666720468348340822774968888139573360124440321458177";

/// Primitive `6144`-th root of unity `beta = 15^((q - 1) / 6144)` in BW6-761 `Fr`.
pub const BW6_761_MAIN_BETA_DEC: &str = "105556957356497647542513208164317312437564648307155605703925937724748277522714465949061664575533059661368416185056";

/// Bilinear curve backend identifier used by `ZCPX` v2 wire headers and dual-curve dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CurveId {
    Bn254 = 1,
    Bw6761 = 2,
}

impl CurveId {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Bn254),
            2 => Ok(Self::Bw6761),
            _ => Err(PraxisError::InvalidParams(format!(
                "unsupported curve id {v}"
            ))),
        }
    }

    pub const fn label_bits(self) -> usize {
        match self {
            Self::Bn254 => 254,
            Self::Bw6761 => 377,
        }
    }

    pub const fn g1_compressed_bytes(self) -> usize {
        match self {
            Self::Bn254 => 32,
            Self::Bw6761 => 96,
        }
    }

    pub const fn g2_compressed_bytes(self) -> usize {
        match self {
            Self::Bn254 => 64,
            Self::Bw6761 => 96,
        }
    }

    pub const fn gt_compressed_bytes(self) -> usize {
        match self {
            Self::Bn254 => 384,
            Self::Bw6761 => 576,
        }
    }
}

/// Concrete Praxis parameter set, mirroring `Praxis.Params` in `Praxis/Params.lean`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Params {
    /// Number of Boolean witness variables (`N`). Witness vectors have length `N + 1` with `x[0] = 1`.
    pub n_vars: usize,
    /// Maximum number of quadratic gates (`gatesMax`).
    pub gates_max: usize,
    /// Maximum number of bilinear products per gate (`productsMax`, with `productsMax + 1 = U`).
    pub products_max: usize,
    /// Coset size `U` (`U | q - 1`).
    pub u: usize,
    /// Total QAP domain size `D = N + 2 + U * gates_max`.
    pub d_deg: usize,
    /// Quotient chunk count `M_q` (`D <= E1 * M_q`).
    pub mq: usize,
    /// Remainder chunk count `W_r` (`E1p * W_r = gates_max`).
    pub wr: usize,
    /// Quotient chunk stride `E1`.
    pub e1: usize,
    /// Remainder chunk stride `E1p`.
    pub e1p: usize,
    /// Kummer extension degree `n = 2 * m` (`n | q - 1`).
    pub n: usize,
    /// Half Kummer degree `m = n / 2 = K1 * K2`.
    pub m: usize,
    /// Kummer non-residue `c0` (5 for BN254).
    pub c0: u64,
    /// Primitive `n`-th root of unity `beta = c0^((q - 1) / n)` in decimal.
    pub beta_dec: String,
    /// Module-SIS ring degree `d` (`Phi(Y) = Y^d + 1`).
    pub ring_d: usize,
    /// Reserved coefficients (`reserved = d`).
    pub reserved: usize,
    /// Module-SIS rows `k` (`n = d * (rows + 1)`).
    pub rows: usize,
    /// Module-SIS columns `ell` (`N <= cols * d < N + d`).
    pub cols: usize,
    /// Grid dimension `K1`.
    pub k1: usize,
    /// Grid dimension `K2`.
    pub k2: usize,
    /// Seed length in bits (`256` in `praxis-lean`).
    pub seed_bits: usize,
    /// Message length in bits (`256` in `praxis-lean`).
    pub message_bits: usize,
    /// Label bit length (`254` for BN254).
    pub label_bits: usize,
    /// Class name bit length (`2 * label_bits`).
    pub name_bits: usize,
    /// Odd search grid width `g`.
    pub g: u64,
    /// Decryption reference search bound `tBound = (N + 1) * (g + 1)`.
    pub t_bound: u128,
}

impl Params {
    /// The production 100-bit BN254 Groth16 parameter set, matching `Praxis.Params.main`
    /// (`Praxis/Params.lean` and `Praxis/Constants.lean`).
    pub fn main_bn254() -> Self {
        let n_vars = 391_693;
        let g = 1_736_375_024_658_487u64;
        Self {
            n_vars,
            gates_max: 1_694,
            products_max: 2_047,
            u: 2_048,
            d_deg: 3_861_007,
            mq: 11,
            wr: 11,
            e1: 351_001,
            e1p: 154,
            n: 4_608,
            m: 2_304,
            c0: 5,
            beta_dec: MAIN_BETA_DEC.to_string(),
            ring_d: 64,
            reserved: 64,
            rows: 71,
            cols: 6_121,
            k1: 192,
            k2: 12,
            seed_bits: 256,
            message_bits: 256,
            label_bits: 254,
            name_bits: 508,
            g,
            t_bound: (n_vars as u128 + 1) * (g as u128 + 1),
        }
    }

    /// Identify the target curve from `label_bits`.
    pub fn curve_id(&self) -> Result<CurveId> {
        match self.label_bits {
            254 => Ok(CurveId::Bn254),
            377 => Ok(CurveId::Bw6761),
            other => Err(PraxisError::InvalidParams(format!(
                "cannot infer CurveId from label_bits {other}"
            ))),
        }
    }

    /// Build a custom parameter set over an arbitrary prime field `F` that satisfies all
    /// structural invariants of `Praxis.Params.Valid` and `BetaLaws`.
    #[allow(clippy::too_many_arguments)]
    fn for_field_circuit<F: PrimeField>(
        n_vars: usize,
        gates_max: usize,
        u: usize,
        n: usize,
        ring_d: usize,
        k1: usize,
        k2: usize,
        mq: usize,
        wr: usize,
        g: u64,
        c0: u64,
        label_bits: usize,
    ) -> Result<Self> {
        if n_vars == 0 || n_vars > MAX_SAFE_VARS {
            return Err(PraxisError::InvalidParams(format!(
                "n_vars {n_vars} out of safe range 1..={MAX_SAFE_VARS}"
            )));
        }
        if gates_max == 0 || gates_max > MAX_SAFE_GATES {
            return Err(PraxisError::InvalidParams(format!(
                "gates_max {gates_max} out of safe range 1..={MAX_SAFE_GATES}"
            )));
        }
        if n == 0 || n > MAX_SAFE_N {
            return Err(PraxisError::InvalidParams(format!(
                "n {n} out of safe range 1..={MAX_SAFE_N}"
            )));
        }
        if !(2..=MAX_SAFE_D_DEG).contains(&u) || ring_d == 0 || mq == 0 || wr == 0 {
            return Err(PraxisError::InvalidParams(
                "all structural dimensions must be positive and within safe bounds (and u >= 2)"
                    .into(),
            ));
        }
        if !n.is_multiple_of(2) {
            return Err(PraxisError::InvalidParams("n must be even".into()));
        }
        let m = n / 2;
        if !n.is_multiple_of(ring_d) || n / ring_d < 2 {
            return Err(PraxisError::InvalidParams(
                "n must be a multiple of ring_d with rows = n/ring_d - 1 >= 1".into(),
            ));
        }
        let rows = n / ring_d - 1;
        let cols = n_vars.div_ceil(ring_d);
        let products_max = u - 1;
        let d_deg = u
            .checked_mul(gates_max)
            .and_then(|ug| n_vars.checked_add(2)?.checked_add(ug))
            .ok_or_else(|| PraxisError::InvalidParams("d_deg overflows usize".into()))?;
        if d_deg > MAX_SAFE_D_DEG {
            return Err(PraxisError::InvalidParams(format!(
                "d_deg {d_deg} exceeds MAX_SAFE_D_DEG {MAX_SAFE_D_DEG}"
            )));
        }
        let e1 = d_deg.div_ceil(mq);
        if !gates_max.is_multiple_of(wr) {
            return Err(PraxisError::InvalidParams(
                "wr must divide gates_max".into(),
            ));
        }
        let e1p = gates_max / wr;

        let beta = compute_field_beta::<F>(c0, n)?;
        let params = Self {
            n_vars,
            gates_max,
            products_max,
            u,
            d_deg,
            mq,
            wr,
            e1,
            e1p,
            n,
            m,
            c0,
            beta_dec: beta.into_bigint().to_string(),
            ring_d,
            reserved: ring_d,
            rows,
            cols,
            k1,
            k2,
            seed_bits: 256,
            message_bits: 256,
            label_bits,
            name_bits: label_bits * 2,
            g,
            t_bound: (n_vars as u128 + 1) * (g as u128 + 1),
        };
        params.validate_for_field::<F>()?;
        Ok(params)
    }

    /// Build a custom parameter set over BN254's scalar field `Fr` that satisfies all
    /// structural invariants of `Praxis.Params.Valid` and `BetaLaws`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_bn254_circuit(
        n_vars: usize,
        gates_max: usize,
        u: usize,
        n: usize,
        ring_d: usize,
        k1: usize,
        k2: usize,
        mq: usize,
        wr: usize,
        g: u64,
    ) -> Result<Self> {
        Self::for_field_circuit::<Fr>(n_vars, gates_max, u, n, ring_d, k1, k2, mq, wr, g, 5, 254)
    }

    /// Production ~128-bit BW6-761 parameter set calibrated for native BLS12-377 Groth16
    /// verification (`n_vars = 800_000`, `gates_max = 2_420`, `u = 512`, `n = 6_144`, `c0 = 15`).
    ///
    /// Note: `q_BW6_761 - 1` is divisible by `2^46 * 3^1` (not `9`), so `n = 6_144 = 2^11 * 3`
    /// is used instead of `4_608`.
    pub fn main_bw6_761() -> Self {
        let n_vars = 800_000;
        let g = 1_736_375_024_658_487u64;
        Self {
            n_vars,
            gates_max: 2_420,
            products_max: 511,
            u: 512,
            d_deg: 2_039_042,
            mq: 11,
            wr: 11,
            e1: 185_368,
            e1p: 220,
            n: 6_144,
            m: 3_072,
            c0: 15,
            beta_dec: BW6_761_MAIN_BETA_DEC.to_string(),
            ring_d: 64,
            reserved: 64,
            rows: 95,
            cols: 12_500,
            k1: 128,
            k2: 24,
            seed_bits: 256,
            message_bits: 256,
            label_bits: 377,
            name_bits: 754,
            g,
            t_bound: (n_vars as u128 + 1) * (g as u128 + 1),
        }
    }

    /// Build a custom parameter set over BW6-761's scalar field `Fr` (= BLS12-377 `Fq`)
    /// satisfying all structural invariants of `Praxis.Params.Valid` and `BetaLaws`.
    #[allow(clippy::too_many_arguments)]
    pub fn for_bw6_761_circuit(
        n_vars: usize,
        gates_max: usize,
        u: usize,
        n: usize,
        ring_d: usize,
        k1: usize,
        k2: usize,
        mq: usize,
        wr: usize,
        g: u64,
    ) -> Result<Self> {
        Self::for_field_circuit::<Bw6Fr>(
            n_vars, gates_max, u, n, ring_d, k1, k2, mq, wr, g, 15, 377,
        )
    }

    /// Tiny valid BW6-761 parameter set (`N = 4`, `gates_max = 4`, `U = 4`, `n = 8`, `g = 5`)
    /// for fast unit and integration tests.
    pub fn toy_bw6_761() -> Self {
        Self::for_bw6_761_circuit(4, 4, 4, 8, 2, 2, 2, 2, 2, 5)
            .expect("toy_bw6_761 parameters must be valid")
    }

    /// Tiny valid BN254 parameter set (`N = 4`, `gates_max = 4`, `U = 4`, `n = 8`, `g = 5`)
    /// for fast unit tests and KAT cross-checking against `praxis-lean`.
    pub fn toy_bn254() -> Self {
        Self::for_bn254_circuit(4, 4, 4, 8, 2, 2, 2, 2, 2, 5)
            .expect("toy_bn254 parameters must be valid")
    }

    /// Calibrated BN254-in-BN254 parameter set fitting the compressed fused Groth16
    /// optimal Ate pairing verifier (`n_vars = 2_966_182`, `gates_max = 15_149`,
    /// `u = 256` with `products_max = 255 >= 132`, `wr = 1 | 15_149`) and satisfying all
    /// `Params.Valid` + `BetaLaws` invariants.
    pub fn for_bn254_in_bn254() -> Self {
        Self::for_bn254_circuit(
            2_966_182,
            15_149,
            256,
            4_608,
            64,
            192,
            12,
            11,
            1,
            1_736_375_024_658_487,
        )
        .expect("for_bn254_in_bn254 parameters must be valid")
    }

    /// Validated 100-bit BN254 Praxis parameters calibrated for **Eagen divisor-witness
    /// compressed BN254 Groth16 pairing verification** (`N = 980,000`, `gates_max = 5,000`,
    /// `U = 256`, `~19.7 GiB` `ZCPX` v1 — **`~3.0×` smaller** than `for_bn254_in_bn254()`).
    pub fn for_bn254_eagen() -> Self {
        Self::for_bn254_circuit(
            980_000,
            5_000,
            256,
            4_608,
            64,
            192,
            12,
            11,
            1,
            1_736_375_024_658_487,
        )
        .expect("for_bn254_eagen parameters must be valid")
    }

    /// Field element `c0` in an arbitrary prime field `F`.
    pub fn c0_field<F: PrimeField>(&self) -> F {
        F::from(self.c0)
    }

    /// Field element `beta` in an arbitrary prime field `F`.
    pub fn beta_field<F: PrimeField>(&self) -> Result<F> {
        F::from_str(&self.beta_dec)
            .map_err(|_| PraxisError::InvalidParams(format!("invalid beta: {}", self.beta_dec)))
    }

    /// Field element `c0` in BN254 `Fr`.
    pub fn c0_fr(&self) -> Fr {
        self.c0_field::<Fr>()
    }

    /// Field element `beta` in BN254 `Fr`.
    pub fn beta_fr(&self) -> Result<Fr> {
        self.beta_field::<Fr>()
    }

    /// Fast structural resource upper-bound check before any allocation or arithmetic.
    pub fn validate_bounds(&self) -> Result<()> {
        if self.n_vars == 0 || self.n_vars > MAX_SAFE_VARS {
            return Err(PraxisError::InvalidParams(format!(
                "Params.n_vars {} out of safe range 1..={MAX_SAFE_VARS}",
                self.n_vars
            )));
        }
        if self.gates_max == 0 || self.gates_max > MAX_SAFE_GATES {
            return Err(PraxisError::InvalidParams(format!(
                "Params.gates_max {} out of safe range 1..={MAX_SAFE_GATES}",
                self.gates_max
            )));
        }
        if self.d_deg == 0 || self.d_deg > MAX_SAFE_D_DEG {
            return Err(PraxisError::InvalidParams(format!(
                "Params.d_deg {} out of safe range 1..={MAX_SAFE_D_DEG}",
                self.d_deg
            )));
        }
        if !(2..=MAX_SAFE_D_DEG).contains(&self.u) {
            return Err(PraxisError::InvalidParams(format!(
                "Params.u {} out of safe range 2..={MAX_SAFE_D_DEG}",
                self.u
            )));
        }
        if self.n == 0 || self.n > MAX_SAFE_N || self.m == 0 || self.m > MAX_SAFE_N {
            return Err(PraxisError::InvalidParams(format!(
                "Params.(n={}, m={}) out of safe range 1..={MAX_SAFE_N}",
                self.n, self.m
            )));
        }
        if self.ring_d == 0
            || self.ring_d > MAX_SAFE_N
            || self.rows == 0
            || self.rows > MAX_SAFE_N
            || self.k1 == 0
            || self.k1 > MAX_SAFE_N
            || self.k2 == 0
            || self.k2 > MAX_SAFE_N
        {
            return Err(PraxisError::InvalidParams(
                "Params ring/grid dimensions out of safe bounds".into(),
            ));
        }
        if self.cols == 0 || self.cols > MAX_SAFE_VARS + 1 {
            return Err(PraxisError::InvalidParams(format!(
                "Params.cols {} out of safe bounds",
                self.cols
            )));
        }
        if self.mq == 0
            || self.mq > MAX_SAFE_D_DEG
            || self.e1 == 0
            || self.e1 > MAX_SAFE_D_DEG
            || self.wr == 0
            || self.wr > MAX_SAFE_GATES
            || self.e1p == 0
            || self.e1p > MAX_SAFE_GATES
        {
            return Err(PraxisError::InvalidParams(
                "Params chunk dimensions out of safe bounds".into(),
            ));
        }
        if self.g == 0 {
            return Err(PraxisError::InvalidParams(
                "Params.g must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Validate all conditions of `Praxis.Params.Valid` (`Praxis/Params.lean`)
    /// plus `BetaLaws` and `KummerIrreducible` over any prime field `F`.
    pub fn validate_for_field<F: PrimeField>(&self) -> Result<()> {
        self.validate_bounds()?;
        if self.products_max.checked_add(1) != Some(self.u) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.products failed: products_max + 1 != u".into(),
            ));
        }
        if self.m.checked_mul(2) != Some(self.n) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.n_eq failed: n != 2 * m".into(),
            ));
        }
        if !divides_field_q_minus_1::<F>(self.n as u64) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.n_dvd failed: n does not divide q - 1".into(),
            ));
        }
        if self.reserved != self.ring_d {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.reserved_eq failed".into(),
            ));
        }
        if self
            .rows
            .checked_add(1)
            .and_then(|r| self.ring_d.checked_mul(r))
            != Some(self.n)
        {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.rows_eq failed".into(),
            ));
        }
        let cols_d = self
            .cols
            .checked_mul(self.ring_d)
            .ok_or_else(|| PraxisError::InvalidParams("Params cols * ring_d overflow".into()))?;
        let n_plus_d = self
            .n_vars
            .checked_add(self.ring_d)
            .ok_or_else(|| PraxisError::InvalidParams("Params n_vars + ring_d overflow".into()))?;
        if self.n_vars > cols_d || cols_d >= n_plus_d {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.cols_ge / cols_lt failed".into(),
            ));
        }
        if self.k1.checked_mul(self.k2) != Some(self.m) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.legs failed: k1 * k2 != m".into(),
            ));
        }
        let expected_d_deg = self
            .u
            .checked_mul(self.gates_max)
            .and_then(|ug| self.n_vars.checked_add(2)?.checked_add(ug));
        if expected_d_deg != Some(self.d_deg) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.D_eq failed".into(),
            ));
        }
        let quot_cov = self
            .e1
            .checked_mul(self.mq)
            .ok_or_else(|| PraxisError::InvalidParams("Params e1 * mq overflow".into()))?;
        if self.d_deg > quot_cov {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.quot_cover failed".into(),
            ));
        }
        if self.e1p.checked_mul(self.wr) != Some(self.gates_max) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.rem_cover failed".into(),
            ));
        }
        if !divides_field_q_minus_1::<F>(self.u as u64) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.U_dvd failed: u does not divide q - 1".into(),
            ));
        }
        if self.g % 2 != 1 {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.g_odd failed: g must be odd".into(),
            ));
        }
        let expected_t_bound = (self.n_vars as u128)
            .checked_add(1)
            .and_then(|a| a.checked_mul((self.g as u128).checked_add(1)?));
        if expected_t_bound != Some(self.t_bound) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.tBound_eq failed".into(),
            ));
        }
        if self.label_bits != F::MODULUS_BIT_SIZE as usize {
            return Err(PraxisError::InvalidParams(format!(
                "Params.Valid.label_fit failed for {}-bit field (got label_bits={})",
                F::MODULUS_BIT_SIZE,
                self.label_bits
            )));
        }
        if self.label_bits.checked_mul(2) != Some(self.name_bits) {
            return Err(PraxisError::InvalidParams(
                "Params.Valid.name_eq failed".into(),
            ));
        }

        // Verify BetaLaws: beta = c0^((q-1)/n), beta^m = -1, order(beta) = n
        let expected_beta = compute_field_beta::<F>(self.c0, self.n)?;
        let beta = self.beta_field::<F>()?;
        if beta != expected_beta {
            return Err(PraxisError::InvalidParams(
                "BetaLaws failed: beta != c0^((q-1)/n)".into(),
            ));
        }
        if beta.pow([self.m as u64]) != -F::one() {
            return Err(PraxisError::InvalidParams(
                "BetaLaws failed: beta^m != -1".into(),
            ));
        }
        if beta.pow([self.n as u64]) != F::one() {
            return Err(PraxisError::InvalidParams(
                "BetaLaws failed: beta^n != 1".into(),
            ));
        }
        // Exact order check: for every prime factor l of n, beta^(n/l) != 1.
        for l in prime_factors(self.n as u64) {
            if beta.pow([self.n as u64 / l]) == F::one() {
                return Err(PraxisError::InvalidParams(format!(
                    "BetaLaws failed: order(beta) < n (failed at prime factor {l})"
                )));
            }
            // KummerIrreducible criterion: c0^((q-1)/l) != 1 for every prime l | n.
            let exp = field_q_minus_1_div::<F>(l)?;
            if self.c0_field::<F>().pow(exp.as_ref()) == F::one() {
                return Err(PraxisError::InvalidParams(format!(
                    "KummerIrreducible failed: c0 is an {l}-th power in F_q"
                )));
            }
        }
        Ok(())
    }

    /// Validate all conditions of `Praxis.Params.Valid` (`Praxis/Params.lean`)
    /// plus `BetaLaws` (`Praxis/Kummer.lean`) over BN254's scalar field `Fr`.
    pub fn validate_bn254(&self) -> Result<()> {
        self.validate_for_field::<Fr>()
    }

    /// Validate all conditions of `Praxis.Params.Valid` plus `BetaLaws` and `KummerIrreducible`
    /// over BW6-761's scalar field `Fr` (= BLS12-377 `Fq`).
    pub fn validate_bw6_761(&self) -> Result<()> {
        self.validate_for_field::<Bw6Fr>()
    }
}

/// Compute `q - 1` as `F::BigInt` limbs (little-endian) for prime field `F`.
pub fn field_q_minus_1<F: PrimeField>() -> F::BigInt {
    let mut bi = F::MODULUS;
    bi.as_mut()[0] -= 1;
    bi
}

/// Divide a little-endian unsigned limb slice by `d`, returning the remainder.
fn div_rem_limbs(limbs: &mut [u64], d: u64) -> u64 {
    let mut rem: u128 = 0;
    let d128 = d as u128;
    for limb in limbs.iter_mut().rev() {
        let cur = (rem << 64) | (*limb as u128);
        *limb = (cur / d128) as u64;
        rem = cur % d128;
    }
    rem as u64
}

pub fn divides_field_q_minus_1<F: PrimeField>(d: u64) -> bool {
    if d == 0 {
        return false;
    }
    let mut bi = field_q_minus_1::<F>();
    div_rem_limbs(bi.as_mut(), d) == 0
}

pub fn field_q_minus_1_div<F: PrimeField>(d: u64) -> Result<F::BigInt> {
    if d == 0 {
        return Err(PraxisError::InvalidParams("division by zero".into()));
    }
    let mut bi = field_q_minus_1::<F>();
    let r = div_rem_limbs(bi.as_mut(), d);
    if r != 0 {
        return Err(PraxisError::InvalidParams(format!(
            "{d} does not divide q - 1"
        )));
    }
    Ok(bi)
}

pub fn compute_field_beta<F: PrimeField>(c0: u64, n: usize) -> Result<F> {
    let exp = field_q_minus_1_div::<F>(n as u64)?;
    Ok(F::from(c0).pow(exp.as_ref()))
}

pub fn compute_field_primitive_root<F: PrimeField>(c0: u64, order: usize) -> Result<F> {
    let root = compute_field_beta::<F>(c0, order)?;
    if root.is_zero() || root.pow([order as u64]) != F::one() {
        return Err(PraxisError::InvalidParams(format!(
            "failed to construct {order}-th root of unity"
        )));
    }
    for l in prime_factors(order as u64) {
        if root.pow([order as u64 / l]) == F::one() {
            return Err(PraxisError::InvalidParams(format!(
                "constructed root does not have exact order {order}"
            )));
        }
    }
    Ok(root)
}

/// Compute `q - 1` as `[u64; 4]` limbs (little-endian) for BN254 `Fr`.
pub fn bn254_q_minus_1() -> [u64; 4] {
    field_q_minus_1::<Fr>().0
}

pub fn divides_bn254_q_minus_1(d: u64) -> bool {
    divides_field_q_minus_1::<Fr>(d)
}

pub fn bn254_q_minus_1_div(d: u64) -> Result<[u64; 4]> {
    Ok(field_q_minus_1_div::<Fr>(d)?.0)
}

pub fn compute_bn254_beta(c0: u64, n: usize) -> Result<Fr> {
    compute_field_beta::<Fr>(c0, n)
}

pub fn compute_bn254_primitive_root(c0: u64, order: usize) -> Result<Fr> {
    compute_field_primitive_root::<Fr>(c0, order)
}

pub fn prime_factors(mut n: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut p = 2u64;
    while p * p <= n {
        if n.is_multiple_of(p) {
            out.push(p);
            while n.is_multiple_of(p) {
                n /= p;
            }
        }
        p += 1;
    }
    if n > 1 {
        out.push(n);
    }
    out
}

/// Helper to convert a `u128` into any `PrimeField`.
pub fn u128_to_field<F: PrimeField>(v: u128) -> F {
    F::from(v)
}

/// Helper to convert a signed `i128` into any `PrimeField`.
pub fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        u128_to_field::<F>(v as u128)
    } else {
        -u128_to_field::<F>(v.unsigned_abs())
    }
}

/// Helper to convert a `u128` into `Fr`.
pub fn u128_to_fr(v: u128) -> Fr {
    u128_to_field::<Fr>(v)
}

/// Helper to convert a signed `i128` into `Fr`.
pub fn i128_to_fr(v: i128) -> Fr {
    i128_to_field::<Fr>(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_bn254_params_pass_validation() {
        let p = Params::main_bn254();
        p.validate_bn254()
            .expect("Params.main must satisfy Params.Valid + BetaLaws");
    }

    #[test]
    fn toy_bn254_params_pass_validation() {
        let p = Params::toy_bn254();
        p.validate_bn254()
            .expect("toy_bn254 must satisfy Params.Valid + BetaLaws");
    }

    #[test]
    fn for_bn254_in_bn254_params_pass_validation() {
        let p = Params::for_bn254_in_bn254();
        p.validate_bn254()
            .expect("for_bn254_in_bn254 must satisfy Params.Valid + BetaLaws");
        assert_eq!(p.n_vars, 2_966_182);
        assert_eq!(p.gates_max, 15_149);
        assert_eq!(p.u, 256);
        assert_eq!(p.products_max, 255);
        assert!(p.products_max >= 132);
    }

    #[test]
    fn unbounded_params_rejected_cleanly_without_overflow_or_panic() {
        let base = Params::toy_bn254();

        let mut max_vars = base.clone();
        max_vars.n_vars = usize::MAX;
        assert!(matches!(
            max_vars.validate_bn254(),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut max_gates = base.clone();
        max_gates.gates_max = usize::MAX;
        assert!(matches!(
            max_gates.validate_bn254(),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut max_d = base.clone();
        max_d.d_deg = usize::MAX;
        assert!(matches!(
            max_d.validate_bn254(),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut max_n = base;
        max_n.n = usize::MAX;
        assert!(matches!(
            max_n.validate_bn254(),
            Err(PraxisError::InvalidParams(_))
        ));

        assert!(matches!(
            Params::for_bn254_circuit(usize::MAX, 4, 4, 8, 2, 2, 2, 2, 2, 5),
            Err(PraxisError::InvalidParams(_))
        ));
    }

    #[test]
    fn main_bw6_761_and_toy_bw6_761_pass_validation() {
        let main = Params::main_bw6_761();
        main.validate_bw6_761()
            .expect("Params.main_bw6_761 must satisfy Params.Valid + BetaLaws + KummerIrreducible");
        assert_eq!(main.curve_id().unwrap(), CurveId::Bw6761);
        assert!(main.n_vars >= 750_000);
        assert!(main.gates_max >= 2_200);
        assert_eq!(main.n, 6_144);
        assert_eq!(main.c0, 15);

        let toy = Params::toy_bw6_761();
        toy.validate_bw6_761()
            .expect("toy_bw6_761 must satisfy Params.Valid + BetaLaws + KummerIrreducible");
        assert_eq!(toy.curve_id().unwrap(), CurveId::Bw6761);
        assert_eq!(Params::main_bn254().curve_id().unwrap(), CurveId::Bn254);

        // 2^46 | (q - 1) and 3 | (q - 1), while 9 does NOT divide (q - 1).
        assert!(divides_field_q_minus_1::<Bw6Fr>(1u64 << 46));
        assert!(divides_field_q_minus_1::<Bw6Fr>(3));
        assert!(!divides_field_q_minus_1::<Bw6Fr>(9));
    }

    #[test]
    fn bw6_761_rejects_cross_curve_and_n_4608() {
        assert!(matches!(
            Params::main_bn254().validate_bw6_761(),
            Err(PraxisError::InvalidParams(_))
        ));
        assert!(matches!(
            Params::main_bw6_761().validate_bn254(),
            Err(PraxisError::InvalidParams(_))
        ));
        assert!(matches!(
            Params::toy_bw6_761().validate_bn254(),
            Err(PraxisError::InvalidParams(_))
        ));
        assert!(matches!(
            Params::toy_bn254().validate_bw6_761(),
            Err(PraxisError::InvalidParams(_))
        ));
        // n = 4_608 = 2^9 * 9 does not divide q_BW6 - 1
        assert!(matches!(
            Params::for_bw6_761_circuit(800_000, 2_420, 512, 4_608, 64, 192, 12, 11, 11, 5),
            Err(PraxisError::InvalidParams(_))
        ));
    }
}
