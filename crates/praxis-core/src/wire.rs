use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_bw6_761::{
    BW6_761, Fq as Bw6Fq, Fr as Bw6Fr, G1Affine as Bw6G1Affine, G1Projective as Bw6G1Projective,
    G2Affine as Bw6G2Affine, G2Projective as Bw6G2Projective,
};
use ark_ec::{
    AffineRepr, CurveGroup, VariableBaseMSM,
    pairing::PairingOutput,
    short_weierstrass::{Affine, Projective, SWCurveConfig},
};
use ark_ff::{Field, One, PrimeField, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use rand::Rng;
use rayon::prelude::*;
use std::borrow::Cow;
use std::io::{Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use crate::coop;
use crate::dec::honest_cross_scalars;
use crate::enc::{
    Ciphertext, Coins, SectorG2, SparsePublicParams, c_tie, cross_val, gamma_cell_raw,
    leg_scale_raw, pi_at_raw,
};
use crate::error::{PraxisError, Result};
use crate::forms::{FormOracle, Seed};
use crate::grid::{Cell, Leg, LegKind, TieIdx, cell_list, leg_list};
use crate::groups::{BilinearGroups, Bn254Groups, Bw6761Groups};
use crate::keys::{Header, Kdf, Msg};
use crate::kummer::HonestWeights;
use crate::memory::MemoryPreset;
use crate::params::{CurveId, Params, i128_to_field, i128_to_fr};
use crate::prof;
use crate::published::{CrossIdx, count_g1, count_g1_for_columns, count_g2, count_g2_for_columns};
use crate::qap::{QapTauEval, poly_coeff};
use crate::relation::Relation;
use crate::search::{c_x, find_t_auto_windowed, find_t_auto_windowed_with_table};
use crate::stack::honest_tie_scalars;

/// Magic header for canonical `zcash-praxis` ciphertext streams.
pub const WIRE_MAGIC: [u8; 4] = *b"ZCPX";
/// Wire format version 1.
pub const WIRE_VERSION: u16 = 1;
/// Wire format version 2 (dual-curve header with explicit `CurveId`).
pub const WIRE_VERSION_V2: u16 = 2;
/// ZCPX v3: BN254 streaming with unused trailing witness columns omitted.
pub const WIRE_VERSION_BN254_COMPACT: u16 = 3;
/// ZCPX v4: BW6-761 streaming in the v2 layout with unused trailing witness columns omitted.
pub const WIRE_VERSION_BW6_761_COMPACT: u16 = 4;
/// ZCPX v5: BN254 compact streaming with Koshelev 96-byte 3-point `G1` batch compression
/// (1 sixth root per 3 `G1` points, exact same byte length as v3).
pub const WIRE_VERSION_BN254_KOSHELEV: u16 = 5;

/// Compressed BN254 group element sizes in bytes (`ark-serialize` canonical compressed format).
pub const BN254_G1_COMPRESSED_BYTES: usize = 32;
pub const BN254_G2_COMPRESSED_BYTES: usize = 64;
pub const BN254_GT_COMPRESSED_BYTES: usize = 384;
/// Compressed BW6-761 group element sizes in bytes (`ark-serialize` canonical compressed format).
pub const BW6_761_G1_COMPRESSED_BYTES: usize = 96;
pub const BW6_761_G2_COMPRESSED_BYTES: usize = 96;
pub const BW6_761_GT_COMPRESSED_BYTES: usize = 576;
/// Fixed framing header (v1): magic (4) + version (2) + params_hash (32) + seed (32) + cm (32) = 102 bytes.
pub const WIRE_HEADER_BYTES: usize = 4 + 2 + 32 + 32 + 32;
/// Fixed framing header (v2): magic (4) + version (2) + curve_id (1) + params_hash_v2 (32) + seed (32) + cm (32) = 103 bytes.
pub const WIRE_HEADER_BYTES_V2: usize = 4 + 2 + 1 + 32 + 32 + 32;
/// Cap upfront Vec reservations on untrusted wire reads before reading elements from `r`.
const INITIAL_WIRE_VEC_CAP: usize = 4096;

/// Deterministic 256-bit fingerprint of a `Params` instance, embedded in every ciphertext header.
pub fn params_fingerprint(params: &Params) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/params/v1");
    for v in [
        params.n_vars as u64,
        params.gates_max as u64,
        params.products_max as u64,
        params.u as u64,
        params.d_deg as u64,
        params.mq as u64,
        params.wr as u64,
        params.e1 as u64,
        params.e1p as u64,
        params.n as u64,
        params.m as u64,
        params.c0,
        params.ring_d as u64,
        params.reserved as u64,
        params.rows as u64,
        params.cols as u64,
        params.k1 as u64,
        params.k2 as u64,
        params.g,
    ] {
        h.update(&v.to_le_bytes());
    }
    h.update(params.beta_dec.as_bytes());
    *h.finalize().as_bytes()
}

/// Deterministic 256-bit fingerprint for `ZCPX` v2 incorporating `CurveId`, `label_bits`,
/// `name_bits`, `seed_bits`, `message_bits`, and `t_bound`.
pub fn params_fingerprint_v2(params: &Params, curve_id: CurveId) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/params/v2");
    h.update(&[curve_id.as_u8()]);
    for v in [
        params.n_vars as u64,
        params.gates_max as u64,
        params.products_max as u64,
        params.u as u64,
        params.d_deg as u64,
        params.mq as u64,
        params.wr as u64,
        params.e1 as u64,
        params.e1p as u64,
        params.n as u64,
        params.m as u64,
        params.c0,
        params.ring_d as u64,
        params.reserved as u64,
        params.rows as u64,
        params.cols as u64,
        params.k1 as u64,
        params.k2 as u64,
        params.seed_bits as u64,
        params.message_bits as u64,
        params.label_bits as u64,
        params.name_bits as u64,
        params.g,
    ] {
        h.update(&v.to_le_bytes());
    }
    h.update(&params.t_bound.to_le_bytes());
    h.update(params.beta_dec.as_bytes());
    *h.finalize().as_bytes()
}

/// Exact serialized byte size of a compressed BN254 ciphertext for `params`,
/// following `Praxis.g1Order` and `Praxis.g2Order` (`Praxis/Published.lean`).
pub const fn wire_byte_len(params: &Params) -> usize {
    WIRE_HEADER_BYTES
        + count_g1(params) * BN254_G1_COMPRESSED_BYTES
        + count_g2(params) * BN254_G2_COMPRESSED_BYTES
        + BN254_GT_COMPRESSED_BYTES
}

#[derive(Clone, Copy)]
enum Bn254Rows {
    Full,
    Compact { columns: usize },
    Koshelev { columns: usize },
}

impl Bn254Rows {
    fn compact(params: &Params, relation: &Relation) -> Result<Self> {
        params.validate_bn254()?;
        relation.check_in_shape(params)?;
        Ok(Self::Compact {
            columns: public_columns(relation),
        })
    }

    fn koshelev(params: &Params, relation: &Relation) -> Result<Self> {
        params.validate_bn254()?;
        relation.check_in_shape(params)?;
        Ok(Self::Koshelev {
            columns: public_columns(relation),
        })
    }

    fn is_koshelev(self) -> bool {
        matches!(self, Self::Koshelev { .. })
    }

    fn columns(self, params: &Params) -> usize {
        match self {
            Self::Full => params.n_vars + 1,
            Self::Compact { columns } | Self::Koshelev { columns } => columns,
        }
    }

    fn framing(self, params: &Params) -> (u16, [u8; 32]) {
        match self {
            Self::Full => (WIRE_VERSION, params_fingerprint(params)),
            Self::Compact { columns } => {
                let mut h = blake3::Hasher::new();
                h.update(b"zcash-praxis/compact-rows/bn254/v3");
                h.update(&params_fingerprint_v2(params, CurveId::Bn254));
                h.update(&(columns as u64).to_le_bytes());
                (WIRE_VERSION_BN254_COMPACT, *h.finalize().as_bytes())
            }
            Self::Koshelev { columns } => {
                let mut h = blake3::Hasher::new();
                h.update(b"zcash-praxis/koshelev-rows/bn254/v5");
                h.update(&params_fingerprint_v2(params, CurveId::Bn254));
                h.update(&(columns as u64).to_le_bytes());
                (WIRE_VERSION_BN254_KOSHELEV, *h.finalize().as_bytes())
            }
        }
    }

    fn read_header(self, r: &mut impl Read, params: &Params) -> Result<Header> {
        let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));
        let mut magic = [0; 4];
        r.read_exact(&mut magic).map_err(io_err)?;
        if magic != WIRE_MAGIC {
            return Err(PraxisError::DecryptionError(
                "invalid ciphertext magic".into(),
            ));
        }
        let (expected_version, expected_fingerprint) = self.framing(params);
        let mut version = [0; 2];
        r.read_exact(&mut version).map_err(io_err)?;
        let version = u16::from_le_bytes(version);
        if version != expected_version {
            return Err(PraxisError::DecryptionError(format!(
                "unsupported wire version {version}"
            )));
        }
        let mut fingerprint = [0; 32];
        r.read_exact(&mut fingerprint).map_err(io_err)?;
        if fingerprint != expected_fingerprint {
            return Err(PraxisError::DecryptionError(
                "ciphertext Params fingerprint mismatch".into(),
            ));
        }
        let mut seed = [0; 32];
        let mut cm = [0; 32];
        r.read_exact(&mut seed).map_err(io_err)?;
        r.read_exact(&mut cm).map_err(io_err)?;
        Ok(Header { seed, cm })
    }

    fn write_header(self, w: &mut impl Write, params: &Params, header: &Header) -> Result<()> {
        let io_err = |e: std::io::Error| PraxisError::EncryptionError(format!("write failed: {e}"));
        let (version, fingerprint) = self.framing(params);
        w.write_all(&WIRE_MAGIC).map_err(io_err)?;
        w.write_all(&version.to_le_bytes()).map_err(io_err)?;
        w.write_all(&fingerprint).map_err(io_err)?;
        w.write_all(&header.seed).map_err(io_err)?;
        w.write_all(&header.cm).map_err(io_err)
    }
}

/// Exact ZCPX v3 length for this public BN254 relation and its original parameters.
///
/// Only the prefix through the last publicly referenced variable is serialized in
/// L1, L2, GY, R1 and R2. Every auxiliary group element and the full row totals retain
/// their v1 values. Dense relations use the same number of bytes as v1.
pub fn wire_byte_len_bn254_compact(params: &Params, relation: &Relation) -> Result<usize> {
    let columns = Bn254Rows::compact(params, relation)?.columns(params);
    rows_wire_len(params, columns, WIRE_HEADER_BYTES, CurveId::Bn254)
}

/// Exact ZCPX v5 length for this public BN254 relation and its original parameters.
///
/// Identical in byte length to ZCPX v3 (96 bytes per 3 `G1` points = 32 bytes/point),
/// while encoding `G1` sections as Koshelev sixth-root triples for faster decompression.
pub fn wire_byte_len_bn254_koshelev(params: &Params, relation: &Relation) -> Result<usize> {
    let columns = Bn254Rows::koshelev(params, relation)?.columns(params);
    rows_wire_len(params, columns, WIRE_HEADER_BYTES, CurveId::Bn254)
}

/// Exact ZCPX v4 length for this public BW6-761 relation and its parameters. As in v3,
/// only L1, L2, GY, R1 and R2 stop at the last publicly referenced variable.
pub fn wire_byte_len_bw6_761_compact(params: &Params, relation: &Relation<Bw6Fr>) -> Result<usize> {
    let columns = Bw6Rows::compact(params, relation)?.columns(params);
    rows_wire_len(params, columns, WIRE_HEADER_BYTES_V2, CurveId::Bw6761)
}

fn rows_wire_len(
    params: &Params,
    columns: usize,
    header_bytes: usize,
    curve: CurveId,
) -> Result<usize> {
    let columns = columns as u64;
    let size = header_bytes as u64
        + count_g1_for_columns(params, columns) * curve.g1_compressed_bytes() as u64
        + count_g2_for_columns(params, columns) * curve.g2_compressed_bytes() as u64
        + curve.gt_compressed_bytes() as u64;
    usize::try_from(size)
        .map_err(|_| PraxisError::InvalidParams("compact wire size exceeds usize".into()))
}

// Keep wire zero and every listed index, including zero-coefficient terms.
fn public_columns<F: Field>(relation: &Relation<F>) -> usize {
    relation
        .gates
        .iter()
        .flat_map(|gate| {
            gate.left
                .iter()
                .chain(&gate.right)
                .chain(std::iter::once(&gate.linear))
        })
        .flatten()
        .map(|&(index, _)| index)
        .max()
        .unwrap_or(0)
        + 1
}

#[derive(Clone, Copy)]
enum Bw6Rows {
    Full,
    Compact { columns: usize },
}

impl Bw6Rows {
    fn compact(params: &Params, relation: &Relation<Bw6Fr>) -> Result<Self> {
        params.validate_bw6_761()?;
        relation.check_in_shape(params)?;
        Ok(Self::Compact {
            columns: public_columns(relation),
        })
    }

    fn columns(self, params: &Params) -> usize {
        match self {
            Self::Full => params.n_vars + 1,
            Self::Compact { columns } => columns,
        }
    }

    fn framing(self, params: &Params) -> (u16, [u8; 32]) {
        let fingerprint = params_fingerprint_v2(params, CurveId::Bw6761);
        match self {
            Self::Full => (WIRE_VERSION_V2, fingerprint),
            Self::Compact { columns } => {
                let mut h = blake3::Hasher::new();
                h.update(b"zcash-praxis/compact-rows/bw6-761/v4");
                h.update(&fingerprint);
                h.update(&(columns as u64).to_le_bytes());
                (WIRE_VERSION_BW6_761_COMPACT, *h.finalize().as_bytes())
            }
        }
    }

    fn write_header(self, w: &mut impl Write, params: &Params, header: &Header) -> Result<()> {
        let (version, fingerprint) = self.framing(params);
        write_header_framed(w, version, CurveId::Bw6761, &fingerprint, header)
    }

    fn read_header(self, r: &mut impl Read, params: &Params) -> Result<Header> {
        let (version, fingerprint) = self.framing(params);
        read_header_framed(r, version, CurveId::Bw6761, &fingerprint)
    }
}

/// Convert one raw BN254 v1 frame using its original public relation. The v3 fingerprint
/// binds the parameters and retained column count. The converter checks framing and
/// length. The ciphertext reader validates points.
///
/// Stops after the GT element. An I/O error can leave a partial frame in `w`.
pub fn transcode_bn254_v1_to_compact<R: Read, W: Write>(
    r: &mut R,
    w: &mut W,
    params: &Params,
    relation: &Relation,
) -> Result<Header> {
    let compact = Bn254Rows::compact(params, relation)?;
    let header = Bn254Rows::Full.read_header(r, params)?;
    compact.write_header(w, params, &header)?;

    let kept = compact.columns(params) as u64;
    let dropped = params.n_vars as u64 + 1 - kept;
    let g1 = BN254_G1_COMPRESSED_BYTES as u64;
    let g2 = BN254_G2_COMPRESSED_BYTES as u64;
    // Each section has variable-width rows followed by a span of fixed auxiliary points.
    // G1 has L1/L2, auxiliaries, then GY. Each G2 sector has R1/R2 over its three leg kinds.
    let g2_sector = (2 * 3 * params.k2, g2, count_g2_for_columns(params, 0) / 2);
    let sections = [
        (2 * params.k1, g1, count_g1_for_columns(params, 0)),
        (1, g1, 0),
        g2_sector,
        g2_sector,
    ];
    let mut buffer = vec![0; 64 * 1024];
    for (rows, point_bytes, auxiliary_points) in sections {
        for _ in 0..rows {
            copy_exact_wire_bytes(r, w, kept * point_bytes, &mut buffer)?;
            copy_exact_wire_bytes(r, &mut std::io::sink(), dropped * point_bytes, &mut buffer)?;
        }
        copy_exact_wire_bytes(r, w, auxiliary_points * point_bytes, &mut buffer)?;
    }
    copy_exact_wire_bytes(r, w, BN254_GT_COMPRESSED_BYTES as u64, &mut buffer)?;
    Ok(header)
}

/// Exact serialized byte size of a compressed `ZCPX` v2 ciphertext for `params` and `curve_id`.
pub const fn wire_byte_len_v2(params: &Params, curve_id: CurveId) -> usize {
    WIRE_HEADER_BYTES_V2
        + count_g1(params) * curve_id.g1_compressed_bytes()
        + count_g2(params) * curve_id.g2_compressed_bytes()
        + curve_id.gt_compressed_bytes()
}

/// Checked serialized byte size of a compressed `ZCPX` v2 ciphertext for untrusted `Params`.
pub fn checked_wire_byte_len_v2(params: &Params, curve_id: CurveId) -> Option<usize> {
    let g1_bytes = count_g1(params).checked_mul(curve_id.g1_compressed_bytes())?;
    let g2_bytes = count_g2(params).checked_mul(curve_id.g2_compressed_bytes())?;
    WIRE_HEADER_BYTES_V2
        .checked_add(g1_bytes)?
        .checked_add(g2_bytes)?
        .checked_add(curve_id.gt_compressed_bytes())
}

fn read_gt_bn254<R: Read>(r: &mut R) -> Result<PairingOutput<Bn254>> {
    let gt_fq12 = <ark_bn254::Fq12 as CanonicalDeserialize>::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("GT deserialize failed: {e}")))?;
    if gt_fq12.is_zero() {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }
    if gt_fq12.pow(Fr::MODULUS) != ark_bn254::Fq12::one() {
        return Err(PraxisError::DecryptionError(
            "GT element is not in the prime-order r subgroup".into(),
        ));
    }
    Ok(PairingOutput::<Bn254>(gt_fq12))
}

fn read_gt_bw6_761<R: Read>(r: &mut R) -> Result<PairingOutput<BW6_761>> {
    let gt_fq6 = <ark_bw6_761::Fq6 as CanonicalDeserialize>::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("GT deserialize failed: {e}")))?;
    if gt_fq6.is_zero() {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }
    if gt_fq6.pow(Bw6Fr::MODULUS) != ark_bw6_761::Fq6::one() {
        return Err(PraxisError::DecryptionError(
            "GT element is not in the prime-order r subgroup".into(),
        ));
    }
    Ok(PairingOutput::<BW6_761>(gt_fq6))
}

fn write_g1<W: Write>(w: &mut W, pt: &G1Projective) -> Result<()> {
    pt.into_affine()
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("G1 serialize failed: {e}")))
}

fn read_g1<R: Read>(r: &mut R) -> Result<G1Projective> {
    let aff = G1Affine::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("G1 deserialize failed: {e}")))?;
    Ok(aff.into())
}

fn write_g2<W: Write>(w: &mut W, pt: &G2Projective) -> Result<()> {
    pt.into_affine()
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("G2 serialize failed: {e}")))
}

fn read_g2<R: Read>(r: &mut R) -> Result<G2Projective> {
    let aff = G2Affine::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("G2 deserialize failed: {e}")))?;
    Ok(aff.into())
}

fn write_sector_g2<W: Write>(w: &mut W, sec: &SectorG2<G2Projective>) -> Result<()> {
    // Exact order of Praxis.g2OrderSector (`Praxis/Published.lean`):
    // R1, R2, totR1, totR2, QB, RB, SC, GB, GM
    for row in &sec.r1 {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for row in &sec.r2 {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for pt in &sec.tot_r1 {
        write_g2(w, pt)?;
    }
    for pt in &sec.tot_r2 {
        write_g2(w, pt)?;
    }
    for row in &sec.qb {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for row in &sec.rb {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for pt in &sec.sc {
        write_g2(w, pt)?;
    }
    for row in &sec.gb {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    for row in &sec.gm {
        for pt in row {
            write_g2(w, pt)?;
        }
    }
    Ok(())
}

fn read_sector_g2<R: Read>(r: &mut R, params: &Params) -> Result<SectorG2<G2Projective>> {
    let n_legs = leg_list(params).len();
    let n_cells = cell_list(params).len();
    let n_cols = params.n_vars + 1;

    let mut read_vec = |len: usize| -> Result<Vec<G2Projective>> {
        let mut out = Vec::with_capacity(len.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..len {
            out.push(read_g2(r)?);
        }
        Ok(out)
    };

    let mut r1 = Vec::with_capacity(n_legs.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_legs {
        r1.push(read_vec(n_cols)?);
    }
    let mut r2 = Vec::with_capacity(n_legs.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_legs {
        r2.push(read_vec(n_cols)?);
    }
    let tot_r1 = read_vec(n_legs)?;
    let tot_r2 = read_vec(n_legs)?;

    let mut qb = Vec::with_capacity(n_cells.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cells {
        qb.push(read_vec(params.mq)?);
    }
    let mut rb = Vec::with_capacity(n_cells.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cells {
        rb.push(read_vec(params.wr)?);
    }
    let sc = read_vec(n_legs)?;

    let mut gb_vec = Vec::with_capacity(5);
    for _ in 0..5 {
        gb_vec.push(read_vec(2 * params.n - 1)?);
    }
    let gb: [Vec<G2Projective>; 5] = gb_vec.try_into().unwrap();

    let mut gm_vec = Vec::with_capacity(3);
    for _ in 0..3 {
        gm_vec.push(read_vec(params.n - 1)?);
    }
    let gm: [Vec<G2Projective>; 3] = gm_vec.try_into().unwrap();

    Ok(SectorG2 {
        r1,
        r2,
        tot_r1,
        tot_r2,
        qb,
        rb,
        sc,
        gb,
        gm,
    })
}

/// Stream a BN254 Praxis ciphertext to any `Write` sink in canonical `g1Order` / `g2Order` order.
pub fn write_ciphertext_bn254<W: Write>(
    w: &mut W,
    params: &Params,
    ct: &Ciphertext<Bn254Groups>,
) -> Result<()> {
    params.validate_bn254()?;
    if !ct.check_counts(params) {
        return Err(PraxisError::EncryptionError(
            "ciphertext element counts do not match Params".into(),
        ));
    }
    Bn254Rows::Full.write_header(w, params, &ct.header)?;

    // Exact order of Praxis.g1Order (`Praxis/Published.lean`):
    // L1, L2, totL1, totL2, QP, RP (non-multiples of U), GY
    for row in &ct.l1 {
        for pt in row {
            write_g1(w, pt)?;
        }
    }
    for row in &ct.l2 {
        for pt in row {
            write_g1(w, pt)?;
        }
    }
    for pt in &ct.tot_l1 {
        write_g1(w, pt)?;
    }
    for pt in &ct.tot_l2 {
        write_g1(w, pt)?;
    }
    for pt in &ct.qp {
        write_g1(w, pt)?;
    }
    for pt in ct.rp.iter().flatten() {
        write_g1(w, pt)?;
    }
    for pt in &ct.gy {
        write_g1(w, pt)?;
    }

    // Exact order of Praxis.g2Order: Plain sector then Alpha sector
    write_sector_g2(w, &ct.g2_plain)?;
    write_sector_g2(w, &ct.g2_alpha)?;

    // gT in compressed Fq12 form
    ct.gt
        .0
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(())
}

/// Read a BN254 Praxis ciphertext from any `Read` source, validating magic, version,
/// parameter fingerprint, and curve subgroup membership via `ark-serialize`.
pub fn read_ciphertext_bn254<R: Read>(
    r: &mut R,
    params: &Params,
) -> Result<Ciphertext<Bn254Groups>> {
    params.validate_bn254()?;
    let header = Bn254Rows::Full.read_header(r, params)?;

    let n_cols = params.n_vars + 1;
    let mut l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l1.push(row);
    }
    let mut l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l2.push(row);
    }
    let mut tot_l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l1.push(read_g1(r)?);
    }
    let mut tot_l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l2.push(read_g1(r)?);
    }
    let mut qp = Vec::with_capacity(params.e1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.e1 {
        qp.push(read_g1(r)?);
    }
    let rp_len = params.u.saturating_mul(params.e1p);
    let mut rp = Vec::with_capacity(rp_len.min(INITIAL_WIRE_VEC_CAP));
    for s in 0..rp_len {
        if s % params.u == 0 {
            rp.push(None);
        } else {
            rp.push(Some(read_g1(r)?));
        }
    }
    let mut gy = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cols {
        gy.push(read_g1(r)?);
    }

    let g2_plain = read_sector_g2(r, params)?;
    let g2_alpha = read_sector_g2(r, params)?;

    let gt = read_gt_bn254(r)?;

    Ok(Ciphertext {
        l1,
        l2,
        tot_l1,
        tot_l2,
        qp,
        rp,
        gy,
        g2_plain,
        g2_alpha,
        gt,
        header,
    })
}

const G1_ENC_CHUNK_ELEMS: usize = 65_536; // 2 MiB serialized G1 wire chunk
const G2_ENC_CHUNK_ELEMS: usize = 32_768; // 2 MiB serialized G2 wire chunk
/// Scalars per fixed-base batch on a CUDA device: a launch this size keeps the device busy,
/// where the CPU chunk sizes leave most of it idle.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const G1_ENC_DEVICE_CHUNK_ELEMS: usize = 1 << 18;
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const G2_ENC_DEVICE_CHUNK_ELEMS: usize = 1 << 17;
const DEC_G1_CHUNK_PTS: usize = 8_192;
/// Points per QP/RP Pippenger MSM chunk; wider buckets need fewer additions per point.
/// Unit tests use tiny chunks (a multiple of 3 for Koshelev triples) so toy parameters still
/// span several chunks.
const DEC_G1_MSM_CHUNK_PTS: usize = if cfg!(test) { 3 } else { 1 << 16 };
const _: () = assert!(DEC_G1_MSM_CHUNK_PTS >= 3);
/// Decompressed QP/RP chunks that may wait for the MSM thread. Together with the chunk being
/// read and the one being multiplied this bounds the points held in memory to four chunks:
/// 18 MiB of affine points at the production chunk size.
const DEC_G1_STREAM_DEPTH: usize = 2;
/// [`DEC_G1_STREAM_DEPTH`] for a stream of `chunks` QP/RP chunks. On the CPU the folds read
/// before QP outlast the quotient, so the MSM thread is waiting when the points arrive. A
/// CUDA device finishes those folds first: there the chunks may wait (64 bytes a point, up to
/// [`DEC_G1_DEVICE_STREAM_DEPTH`] chunks), or this thread would stall on the quotient with
/// the G2 sectors still unread.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEC_G1_DEVICE_STREAM_DEPTH: usize = 64; // 256 MiB of decompressed points
fn dec_g1_stream_depth(chunks: usize) -> usize {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if crate::gpu::GpuContext::global().is_some() {
        return chunks.clamp(DEC_G1_STREAM_DEPTH, DEC_G1_DEVICE_STREAM_DEPTH);
    }
    let _ = chunks;
    DEC_G1_STREAM_DEPTH
}
const DEC_G2_CHUNK_PTS: usize = 8_192;
/// Points per launch of the per-sector G2 MSMs when a device sums their buckets: one launch
/// this size keeps the device busy, and at the main tier holds a whole section.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEC_G2_DEVICE_CHUNK_PTS: usize = 1 << 17;
/// Points per subgroup MSM on a CUDA device. The host combines the same number of buckets
/// for every MSM, whatever its size, so with the bucket additions on the device a larger
/// batch is what keeps the host out of the way (about 45 MiB of points and coefficients).
fn bn254_g2_subgroup_chunk_pts() -> usize {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if crate::gpu::GpuContext::global().is_some() {
        return 1 << 18;
    }
    DEC_G2_CHUNK_PTS
}
/// Columns per decrypt row-fold chunk.
const DEC_ROW_FOLD_CHUNK_PTS: usize = 16_384;
const PAR_FILL_THRESHOLD: usize = 2048;
const PAR_FOLD_THRESHOLD: usize = 512;

struct G1BatchWriter<'a, W: Write> {
    w: &'a mut W,
    /// Scalars per batch.
    chunk: usize,
    exps: Vec<Fr>,
    proj: Vec<G1Projective>,
    z: Vec<ark_bn254::Fq>,
    out: Vec<u8>,
    /// Up to two standard points after the oldest queued v5 batch.
    tail: Vec<u8>,
    koshelev: bool,
    memory: MemoryPreset,
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    pipe: Option<crate::groups::CudaEncPipe>,
}

impl<'a, W: Write> G1BatchWriter<'a, W> {
    fn with_koshelev(w: &'a mut W, memory: MemoryPreset, koshelev: bool) -> Self {
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        let pipe = crate::groups::CudaEncPipe::new(false, koshelev);
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        let chunk = if pipe.is_some() {
            G1_ENC_DEVICE_CHUNK_ELEMS
        } else {
            G1_ENC_CHUNK_ELEMS
        };
        #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
        let chunk = G1_ENC_CHUNK_ELEMS;
        Self {
            w,
            chunk,
            memory,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
            tail: Vec::new(),
            koshelev,
            #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
            pipe,
        }
    }

    /// Finish the final section and drain the device queue before switching to G2.
    fn flush(&mut self) -> Result<()> {
        self.finish_section()?;
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        while self.collect_one()? {}
        Ok(())
    }

    /// Finish the oldest batch queued on the CUDA worker; `false` when none is queued.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn collect_one(&mut self) -> Result<bool> {
        let Some(pipe) = self.pipe.as_mut() else {
            return Ok(false);
        };
        if pipe.inflight() == 0 {
            return Ok(false);
        }
        let batch = pipe
            .collect()
            .ok_or_else(|| PraxisError::EncryptionError("G1 CUDA encode worker stopped".into()))?;
        {
            let _s = prof::span("enc.g1.fixed_base_encode");
            if self.koshelev {
                batch.koshelev_into(&mut self.out, |exps, out| {
                    crate::koshelev::batch_enc1_koshelev_into_with(exps, out, self.memory)
                })
            } else if batch.raw.is_empty() {
                Bn254Groups::batch_enc1_compressed_into_cpu(
                    &batch.exps,
                    &mut self.proj,
                    &mut self.z,
                    &mut self.out,
                    self.memory,
                )
            } else {
                Bn254Groups::enc1_from_raw(&batch.exps, &batch.raw, &mut self.out)
            }
            .map_err(|e| PraxisError::EncryptionError(format!("G1 serialize failed: {e}")))?;
        }
        pipe.recycle(batch);
        let _s = prof::span("enc.g1.write");
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("G1 write failed: {e}")))?;
        self.write_tail()?;
        Ok(true)
    }

    fn flush_chunk(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        if let Some(pipe) = self.pipe.as_mut() {
            // A v5 triple cannot straddle device jobs. Keep its first one or
            // two scalars in the writer until the next chunk or section end.
            let n = self.exps.len();
            let ready = if self.koshelev { n - n % 3 } else { n };
            if ready >= PAR_FOLD_THRESHOLD {
                let tail = self.exps.split_off(ready);
                let queued = pipe.submit(&mut self.exps);
                self.exps.extend_from_slice(&tail);
                if queued {
                    if pipe.inflight() >= 2 {
                        self.collect_one()?;
                    }
                    return Ok(());
                }
            }
            while self.collect_one()? {}
        }
        if self.koshelev {
            return self.flush_triples();
        }
        {
            let _s = prof::span("enc.g1.fixed_base_encode");
            Bn254Groups::batch_enc1_compressed_into_with(
                &self.exps,
                &mut self.proj,
                &mut self.z,
                &mut self.out,
                self.memory,
            )
            .map_err(|e| PraxisError::EncryptionError(format!("G1 serialize failed: {e}")))?;
        }
        let _s = prof::span("enc.g1.write");
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("G1 write failed: {e}")))?;
        self.exps.clear();
        Ok(())
    }

    /// Koshelev mode: writes the largest multiple of 3 buffered points as 96-byte triples and
    /// keeps the 0..2 remainder for `finish_section()`.
    fn flush_triples(&mut self) -> Result<()> {
        let triples_len = (self.exps.len() / 3) * 3;
        if triples_len > 0 {
            {
                let _s = prof::span("enc.g1.fixed_base_encode");
                crate::koshelev::batch_enc1_koshelev_into_with(
                    &self.exps[..triples_len],
                    &mut self.out,
                    self.memory,
                )
                .map_err(|e| PraxisError::EncryptionError(format!("G1 Koshelev failed: {e}")))?;
            }
            let _s = prof::span("enc.g1.write");
            self.w
                .write_all(&self.out)
                .map_err(|e| PraxisError::EncryptionError(format!("G1 write failed: {e}")))?;
            self.exps.drain(..triples_len);
        }
        Ok(())
    }

    /// End a v5 section without waiting for its last job. At most one job is
    /// outstanding after flush_chunk, so its standard tail stays with the
    /// writer until collect_one writes that job. Short CPU sections drain any
    /// preceding job before encoding their own points.
    fn finish_section(&mut self) -> Result<()> {
        self.flush_chunk()?;
        if self.exps.is_empty() {
            return Ok(());
        }
        debug_assert!(self.koshelev && self.exps.len() < 3 && self.tail.is_empty());
        Bn254Groups::batch_enc1_compressed_into_with(
            &self.exps,
            &mut self.proj,
            &mut self.z,
            &mut self.tail,
            self.memory,
        )
        .map_err(|e| PraxisError::EncryptionError(format!("G1 tail serialize failed: {e}")))?;
        self.exps.clear();
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        if self.pipe.as_ref().is_some_and(|p| p.inflight() != 0) {
            return Ok(());
        }
        self.write_tail()
    }

    fn write_tail(&mut self) -> Result<()> {
        if !self.tail.is_empty() {
            self.w
                .write_all(&self.tail)
                .map_err(|e| PraxisError::EncryptionError(format!("G1 tail write failed: {e}")))?;
            self.tail.clear();
        }
        Ok(())
    }

    fn push(&mut self, exp: Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == self.chunk {
            self.flush_chunk()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = self.chunk - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == self.chunk {
                self.flush_chunk()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Fr, mut base: &[Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = self.chunk - self.exps.len();
            let take = avail.min(base.len());
            let chunk = &base[..take];
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .zip(chunk.par_iter())
                    .for_each(|(dst, &b)| *dst = scale * b);
            } else {
                for (dst, &b) in self.exps[start..].iter_mut().zip(chunk.iter()) {
                    *dst = scale * b;
                }
            }
            base = &base[take..];
            if self.exps.len() == self.chunk {
                self.flush_chunk()?;
            }
        }
        Ok(())
    }
}

struct G2BatchWriter<'a, W: Write> {
    w: &'a mut W,
    /// Scalars per batch.
    chunk: usize,
    exps: Vec<Fr>,
    proj: Vec<G2Projective>,
    z: Vec<ark_bn254::Fq2>,
    out: Vec<u8>,
    koshelev: bool,
    memory: MemoryPreset,
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    pipe: Option<crate::groups::CudaEncPipe>,
}

impl<'a, W: Write> G2BatchWriter<'a, W> {
    fn with_koshelev(w: &'a mut W, memory: MemoryPreset, koshelev: bool) -> Self {
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        let pipe = crate::groups::CudaEncPipe::new(true, koshelev);
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        let chunk = if pipe.is_some() {
            G2_ENC_DEVICE_CHUNK_ELEMS
        } else {
            G2_ENC_CHUNK_ELEMS
        };
        #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
        let chunk = G2_ENC_CHUNK_ELEMS;
        Self {
            w,
            chunk,
            memory,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
            koshelev,
            #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
            pipe,
        }
    }

    /// Encode and write every buffered scalar, in order.
    fn flush(&mut self) -> Result<()> {
        self.flush_chunk()?;
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        while self.collect_one()? {}
        Ok(())
    }

    /// Finish the oldest batch queued on the CUDA worker; `false` when none is queued.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn collect_one(&mut self) -> Result<bool> {
        let Some(pipe) = self.pipe.as_mut() else {
            return Ok(false);
        };
        if pipe.inflight() == 0 {
            return Ok(false);
        }
        let batch = pipe
            .collect()
            .ok_or_else(|| PraxisError::EncryptionError("G2 CUDA encode worker stopped".into()))?;
        {
            let _s = prof::span("enc.g2.fixed_base_encode");
            if self.koshelev {
                batch.koshelev_into(&mut self.out, |exps, out| {
                    crate::koshelev::batch_enc2_koshelev_into_with(exps, out, self.memory)
                })
            } else if batch.raw.is_empty() {
                Bn254Groups::batch_enc2_compressed_into_cpu(
                    &batch.exps,
                    &mut self.proj,
                    &mut self.z,
                    &mut self.out,
                    self.memory,
                )
            } else {
                Bn254Groups::enc2_from_raw(&batch.exps, &batch.raw, &mut self.out)
            }
            .map_err(|e| PraxisError::EncryptionError(format!("G2 serialize failed: {e}")))?;
        }
        pipe.recycle(batch);
        let _s = prof::span("enc.g2.write");
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("G2 write failed: {e}")))?;
        Ok(true)
    }

    fn flush_chunk(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        if let Some(pipe) = self.pipe.as_mut() {
            if self.exps.len() >= PAR_FOLD_THRESHOLD && pipe.submit(&mut self.exps) {
                if pipe.inflight() >= 2 {
                    self.collect_one()?;
                }
                return Ok(());
            }
            while self.collect_one()? {}
        }
        {
            let _s = prof::span("enc.g2.fixed_base_encode");
            if self.koshelev {
                crate::koshelev::batch_enc2_koshelev_into_with(
                    &self.exps,
                    &mut self.out,
                    self.memory,
                )
                .map_err(|e| PraxisError::EncryptionError(format!("G2 Koshelev failed: {e}")))?;
            } else {
                Bn254Groups::batch_enc2_compressed_into_with(
                    &self.exps,
                    &mut self.proj,
                    &mut self.z,
                    &mut self.out,
                    self.memory,
                )
                .map_err(|e| PraxisError::EncryptionError(format!("G2 serialize failed: {e}")))?;
            }
        }
        let _s = prof::span("enc.g2.write");
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("G2 write failed: {e}")))?;
        self.exps.clear();
        Ok(())
    }

    fn push(&mut self, exp: Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == self.chunk {
            self.flush_chunk()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = self.chunk - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == self.chunk {
                self.flush_chunk()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Fr, mut base: &[Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = self.chunk - self.exps.len();
            let take = avail.min(base.len());
            let chunk = &base[..take];
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .zip(chunk.par_iter())
                    .for_each(|(dst, &b)| *dst = scale * b);
            } else {
                for (dst, &b) in self.exps[start..].iter_mut().zip(chunk.iter()) {
                    *dst = scale * b;
                }
            }
            base = &base[take..];
            if self.exps.len() == self.chunk {
                self.flush_chunk()?;
            }
        }
        Ok(())
    }

    fn push_r1_v_row(
        &mut self,
        s_a: Fr,
        s_b: Fr,
        s_m: Fr,
        r_plus_a: &[Fr],
        b_minus_y: &[Fr],
        mask_v: &[Fr],
    ) -> Result<()> {
        let len = r_plus_a.len();
        let mut offset = 0usize;
        while offset < len {
            let avail = self.chunk - self.exps.len();
            let take = avail.min(len - offset);
            let end = offset + take;
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(k, dst)| {
                        let j = offset + k;
                        *dst = s_a * r_plus_a[j] + s_b * b_minus_y[j] + s_m * mask_v[j];
                    });
            } else {
                for (dst, j) in self.exps[start..].iter_mut().zip(offset..end) {
                    *dst = s_a * r_plus_a[j] + s_b * b_minus_y[j] + s_m * mask_v[j];
                }
            }
            offset = end;
            if self.exps.len() == self.chunk {
                self.flush_chunk()?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_r1_eo_row(
        &mut self,
        s_a: Fr,
        s_b: Fr,
        s_m1: Fr,
        s_m2: Fr,
        r_plus_a: &[Fr],
        b_minus_y: &[Fr],
        mask_eo1: &[Fr],
        mask_eo2: &[Fr],
    ) -> Result<()> {
        let len = r_plus_a.len();
        let mut offset = 0usize;
        while offset < len {
            let avail = self.chunk - self.exps.len();
            let take = avail.min(len - offset);
            let end = offset + take;
            let start = self.exps.len();
            self.exps.resize(start + take, Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(k, dst)| {
                        let j = offset + k;
                        *dst = s_a * r_plus_a[j]
                            + s_b * b_minus_y[j]
                            + s_m1 * mask_eo1[j]
                            + s_m2 * mask_eo2[j];
                    });
            } else {
                for (dst, j) in self.exps[start..].iter_mut().zip(offset..end) {
                    *dst = s_a * r_plus_a[j]
                        + s_b * b_minus_y[j]
                        + s_m1 * mask_eo1[j]
                        + s_m2 * mask_eo2[j];
                }
            }
            offset = end;
            if self.exps.len() == self.chunk {
                self.flush_chunk()?;
            }
        }
        Ok(())
    }
}

fn copy_exact_wire_bytes<R: Read, W: Write>(
    r: &mut R,
    w: &mut W,
    mut n_bytes: u64,
    scratch: &mut [u8],
) -> Result<()> {
    debug_assert!(!scratch.is_empty());
    while n_bytes > 0 {
        let step = n_bytes.min(scratch.len() as u64) as usize;
        r.read_exact(&mut scratch[..step])
            .map_err(|e| PraxisError::DecryptionError(format!("read failed: {e}")))?;
        w.write_all(&scratch[..step])
            .map_err(|e| PraxisError::EncryptionError(format!("write failed: {e}")))?;
        n_bytes -= step as u64;
    }
    Ok(())
}

fn skip_exact<R: Read>(r: &mut R, n_bytes: usize, scratch: &mut [u8]) -> Result<()> {
    copy_exact_wire_bytes(r, &mut std::io::sink(), n_bytes as u64, scratch)
}

#[inline]
#[cfg(test)]
fn validate_g2_affine(aff: G2Affine) -> Result<G2Affine> {
    if !aff.is_on_curve() {
        return Err(PraxisError::DecryptionError(
            "G2 point is not on curve".into(),
        ));
    }
    Ok(aff)
}

fn decode_point_chunk<const POINT_BYTES: usize, T: Send>(
    raw: &[u8],
    decode: impl Fn(&[u8]) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let (slots, remainder) = raw.as_chunks::<POINT_BYTES>();
    debug_assert!(remainder.is_empty());
    if slots.len() < PAR_FOLD_THRESHOLD {
        slots.iter().map(|slot| decode(slot)).collect()
    } else {
        slots.par_iter().map(|slot| decode(slot)).collect()
    }
}

fn decode_g1(slot: &[u8]) -> Result<G1Affine> {
    crate::decompress::g1_decompress(slot)
}

fn deser_g1_chunk(raw: &[u8]) -> Result<Vec<G1Affine>> {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if let Some(pts) =
        decode_chunk_device(raw, BN254_G1_COMPRESSED_BYTES, decode_g1, |ctx, slots| {
            crate::gpu::cuda_decompress_g1(ctx, slots)
        })
    {
        return pts;
    }
    decode_point_chunk::<BN254_G1_COMPRESSED_BYTES, _>(raw, decode_g1)
}

/// Fewest points of a chunk that a CUDA device decompresses.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEVICE_DECODE_MIN_PTS: usize = 2048;

/// Decodes the compressed points of `raw` on a CUDA device with `device`; a slot the device
/// does not vouch for is decoded with `decode`, so results and errors are those of the CPU
/// path. `None` when there is no device, the chunk is small, or the device call fails.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn decode_chunk_device<T: Send>(
    raw: &[u8],
    point_bytes: usize,
    decode: impl Fn(&[u8]) -> Result<T> + Sync,
    device: impl FnOnce(&crate::gpu::GpuContext, &[u64]) -> Option<Vec<Option<T>>>,
) -> Option<Result<Vec<T>>> {
    if raw.len() < DEVICE_DECODE_MIN_PTS * point_bytes || !raw.len().is_multiple_of(point_bytes) {
        return None;
    }
    let ctx = crate::gpu::GpuContext::global()?;
    let slots: Vec<u64> = raw
        .as_chunks::<8>()
        .0
        .par_iter()
        .map(|word| u64::from_le_bytes(*word))
        .collect();
    let pts = {
        let _s = prof::span("dec.decode.device");
        device(ctx, &slots)?
    };
    if pts.len() != raw.len() / point_bytes {
        return None;
    }
    Some(
        pts.into_par_iter()
            .zip(raw.par_chunks(point_bytes))
            .map(|(pt, slot)| pt.map_or_else(|| decode(slot), Ok))
            .collect(),
    )
}

// On the curve, subgroup unchecked: callers record the point with a subgroup checker.
fn decode_g2(slot: &[u8]) -> Result<G2Affine> {
    crate::decompress::g2_decompress(slot)
}

fn deser_g2_chunk_unchecked(raw: &[u8]) -> Result<Vec<G2Affine>> {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if let Some(pts) =
        decode_chunk_device(raw, BN254_G2_COMPRESSED_BYTES, decode_g2, |ctx, slots| {
            crate::gpu::cuda_decompress_g2(ctx, slots)
        })
    {
        return pts;
    }
    decode_point_chunk::<BN254_G2_COMPRESSED_BYTES, _>(raw, decode_g2)
}

fn msm_g1(pts: &[G1Affine], scalars: &[Fr]) -> G1Projective {
    debug_assert_eq!(pts.len(), scalars.len());
    if pts.is_empty() {
        return G1Projective::zero();
    }
    if pts.len() <= 4 {
        let mut acc = G1Projective::zero();
        for (&pt, &s) in pts.iter().zip(scalars.iter()) {
            if !s.is_zero() {
                if s.is_one() {
                    acc += &pt;
                } else {
                    acc += G1Projective::from(pt) * s;
                }
            }
        }
        return acc;
    }
    G1Projective::msm_unchecked(pts, scalars)
}

fn msm_g2(pts: &[G2Affine], scalars: &[Fr]) -> G2Projective {
    debug_assert_eq!(pts.len(), scalars.len());
    if pts.is_empty() {
        return G2Projective::zero();
    }
    if pts.len() <= 4 {
        let mut acc = G2Projective::zero();
        for (&pt, &s) in pts.iter().zip(scalars.iter()) {
            if !s.is_zero() {
                if s.is_one() {
                    acc += &pt;
                } else {
                    acc += G2Projective::from(pt) * s;
                }
            }
        }
        return acc;
    }
    if MSM_DEVICE
        && pts.len() >= MSM_DEVICE_MIN
        && <ark_bn254::g2::Config as DeviceMsm>::device_ready()
    {
        let limbs: Vec<[u64; 4]> = scalars.par_iter().map(|s| s.into_bigint().0).collect();
        if let Some(sum) = msm_device(pts, &limbs, Fr::MODULUS_BIT_SIZE as usize) {
            return sum;
        }
    }
    G2Projective::msm_unchecked(pts, scalars)
}

/// `sum_i r_i * P_i` for 128-bit `r_i`: bucket sums on a device when one takes them,
/// arkworks otherwise.
fn msm_u128<P: DeviceMsm>(pts: &[Affine<P>], scalars: &[u128]) -> Projective<P> {
    let n = pts.len().min(scalars.len());
    let (pts, scalars) = (&pts[..n], &scalars[..n]);
    if MSM_DEVICE && n >= MSM_DEVICE_MIN && P::device_ready() {
        let limbs: Vec<[u64; 4]> = scalars
            .par_iter()
            .map(|&r| [r as u64, (r >> 64) as u64, 0, 0])
            .collect();
        if let Some(sum) = msm_device(pts, &limbs, 128) {
            return sum;
        }
    }
    let bigints: Vec<<P::ScalarField as PrimeField>::BigInt> = scalars
        .iter()
        .map(|&r| {
            let mut bi = <P::ScalarField as PrimeField>::BigInt::default();
            let limbs = bi.as_mut();
            limbs[0] = r as u64;
            limbs[1] = (r >> 64) as u64;
            bi
        })
        .collect();
    if n <= 4 {
        pts.iter()
            .zip(&bigints)
            .map(|(pt, bi)| pt.mul_bigint(*bi))
            .sum()
    } else {
        Projective::<P>::msm_bigint(pts, &bigints)
    }
}

/// Curves whose Pippenger bucket sums can run on a device.
trait DeviceMsm: SWCurveConfig {
    /// Whether a device is there to take bucket sums, asked before any work is prepared.
    fn device_ready() -> bool {
        false
    }

    /// Bucket `b` sums `pts[idx[k] & 0x7fff_ffff]` (negated when bit 31 is set) over
    /// `k in starts[b]..starts[b + 1]`. `None` when no device is available; a `None` entry
    /// is a bucket the caller must recompute.
    fn device_bucket_sums(
        _pts: &[Affine<Self>],
        _idx: &[u32],
        _starts: &[u32],
    ) -> Option<Vec<Option<Projective<Self>>>> {
        None
    }

    /// Signed-window MSMs the device buckets and sums (see `cuda_planned_msm_g1`): `shape` is
    /// the number of scalar vectors, the window width and the window count. `None` when no
    /// device is available.
    fn device_planned_msm(
        _pts: &[Affine<Self>],
        _scalars: &[[u64; 4]],
        _shape: (usize, u32, u32),
        _layout: impl FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)>,
    ) -> Option<PlannedMsm<Self>> {
        None
    }
}

/// What a device returns for the MSMs of [`DeviceMsm::device_planned_msm`].
#[cfg_attr(
    not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))),
    allow(dead_code)
)]
enum PlannedMsm<P: SWCurveConfig> {
    /// Each window's sum over its buckets, windows in order, set after set.
    Windows(Vec<Projective<P>>),
    /// A segment hit an exceptional addition: each segment's sum (`None` for one the host
    /// must sum itself) and the entries the device laid out.
    Segments(Vec<Option<Projective<P>>>, Vec<u32>),
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
impl<P: SWCurveConfig> From<crate::gpu::PlannedBuckets<Projective<P>>> for PlannedMsm<P> {
    fn from(out: crate::gpu::PlannedBuckets<Projective<P>>) -> Self {
        match out {
            crate::gpu::PlannedBuckets::Windows(w) => Self::Windows(w),
            crate::gpu::PlannedBuckets::Segments(sums, idx) => Self::Segments(sums, idx),
        }
    }
}

impl DeviceMsm for ark_bn254::g1::Config {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn device_ready() -> bool {
        crate::gpu::GpuContext::global().is_some()
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn device_bucket_sums(
        pts: &[G1Affine],
        idx: &[u32],
        starts: &[u32],
    ) -> Option<Vec<Option<G1Projective>>> {
        crate::gpu::cuda_bucket_sums_g1(crate::gpu::GpuContext::global()?, pts, idx, starts)
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn device_planned_msm(
        pts: &[G1Affine],
        scalars: &[[u64; 4]],
        shape: (usize, u32, u32),
        layout: impl FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)>,
    ) -> Option<PlannedMsm<Self>> {
        let ctx = crate::gpu::GpuContext::global()?;
        Some(crate::gpu::cuda_planned_msm_g1(ctx, pts, scalars, shape, layout)?.into())
    }
}

impl DeviceMsm for ark_bn254::g2::Config {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn device_ready() -> bool {
        crate::gpu::GpuContext::global().is_some()
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn device_bucket_sums(
        pts: &[G2Affine],
        idx: &[u32],
        starts: &[u32],
    ) -> Option<Vec<Option<G2Projective>>> {
        crate::gpu::cuda_bucket_sums_g2(crate::gpu::GpuContext::global()?, pts, idx, starts)
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn device_planned_msm(
        pts: &[G2Affine],
        scalars: &[[u64; 4]],
        shape: (usize, u32, u32),
        layout: impl FnOnce(&[u32]) -> Option<(Vec<u32>, Vec<u32>)>,
    ) -> Option<PlannedMsm<Self>> {
        let ctx = crate::gpu::GpuContext::global()?;
        Some(crate::gpu::cuda_planned_msm_g2(ctx, pts, scalars, shape, layout)?.into())
    }
}

/// Below this size the device round-trip does not pay off.
const MSM_DEVICE_MIN: usize = 1 << 14;

/// Whether this build has a device bucket-sum backend.
const MSM_DEVICE: bool = cfg!(all(
    any(feature = "cuda", feature = "hip"),
    not(target_os = "macos")
));
/// Longest run of bucket points one device thread adds.
const MSM_DEVICE_SEG_LEN: u32 = 192;

/// Bucket layout of a signed-window MSM whose bucket sums a device computes: the host sorts
/// point indices by bucket, the device adds each bucket's points, and the host combines the
/// buckets ([`DeviceMsmPlan::combine`]).
struct DeviceMsmPlan {
    /// Window width in bits.
    c: usize,
    n_win: usize,
    /// Point indices sorted by window and bucket; bit 31 negates the point. Empty when the
    /// device lays them out.
    idx: Vec<u32>,
    /// Segment `sg` is `idx[seg_starts[sg]..seg_starts[sg + 1]]`, a run of one bucket.
    seg_starts: Vec<u32>,
    /// Bucket `g` owns segments `bucket_segs[g]..bucket_segs[g + 1]`.
    bucket_segs: Vec<u32>,
}

impl DeviceMsmPlan {
    /// Layout for `scalars` below `2^bits`; point `i` is left out where `skip(i)` (the
    /// identity has no affine form to add). `None` if the layout does not fit 32-bit indices.
    fn new(scalars: &[[u64; 4]], bits: usize, skip: impl Fn(usize) -> bool + Sync) -> Option<Self> {
        let n = scalars.len();
        let (c, n_win) = Self::window(n, bits);
        if n > 1 << 31 || n_win * n > u32::MAX as usize {
            return None;
        }
        let half = 1usize << (c - 1);
        let mask = (1u64 << c) - 1;
        // d_j = window_j(r + K) - half with K = sum_j half * 2^(c j), so sum_j d_j 2^(c j) = r.
        let mut k = [0u64; 5];
        for j in 0..n_win {
            let bit = c * j + c - 1;
            k[bit / 64] |= 1u64 << (bit % 64);
        }
        // A point left out takes the bias alone, whose every digit is zero.
        let biased: Vec<[u64; 5]> = scalars
            .par_iter()
            .enumerate()
            .map(|(i, a)| {
                if skip(i) {
                    return k;
                }
                let mut out = [0u64; 5];
                let mut carry = 0u64;
                for i in 0..5 {
                    let (t, c1) = a.get(i).copied().unwrap_or(0).overflowing_add(k[i]);
                    let (t, c2) = t.overflowing_add(carry);
                    out[i] = t;
                    carry = (c1 | c2) as u64;
                }
                out
            })
            .collect();
        // Counting sort of the point indices by bucket, one window at a time; each window's
        // digits (at most `2^13` in size) are kept for the second pass.
        let (digits, counts): (Vec<Vec<i16>>, Vec<Vec<u32>>) = (0..n_win)
            .into_par_iter()
            .map(|j| {
                let (limb, sh) = (c * j / 64, c * j % 64);
                let mut cnt = vec![0u32; half];
                let row = biased
                    .iter()
                    .map(|b| {
                        let mut v = b[limb] >> sh;
                        if sh + c > 64 && limb + 1 < 5 {
                            v |= b[limb + 1] << (64 - sh);
                        }
                        let d = (v & mask) as i64 - half as i64;
                        if d != 0 {
                            cnt[d.unsigned_abs() as usize - 1] += 1;
                        }
                        d as i16
                    })
                    .collect();
                (row, cnt)
            })
            .unzip();
        let mut plan = Self::from_counts(c, n_win, &counts.concat())?;
        let mut idx = vec![0u32; *plan.seg_starts.last()? as usize];
        let mut parts: Vec<&mut [u32]> = Vec::with_capacity(n_win);
        let mut rest = idx.as_mut_slice();
        for cnt in &counts {
            let len: usize = cnt.iter().map(|&v| v as usize).sum();
            let (head, tail) = rest.split_at_mut(len);
            parts.push(head);
            rest = tail;
        }
        parts
            .into_par_iter()
            .zip(counts.par_iter().zip(&digits))
            .for_each(|(part, (cnt, row))| {
                let mut cursor = Vec::with_capacity(half);
                let mut at = 0u32;
                for &v in cnt {
                    cursor.push(at);
                    at += v;
                }
                for (i, &d) in row.iter().enumerate() {
                    if d != 0 {
                        let b = d.unsigned_abs() as usize - 1;
                        part[cursor[b] as usize] = i as u32 | ((d < 0) as u32) << 31;
                        cursor[b] += 1;
                    }
                }
            });
        plan.idx = idx;
        Some(plan)
    }

    /// Window width and count for `n` points with scalars below `2^bits`: a window adds `n`
    /// points into `2^(c-1)` buckets and then combines those, so about one bucket per 64
    /// points, within `2^4..=2^13` buckets. The top window has room for the carry of a signed
    /// digit below it.
    fn window(n: usize, bits: usize) -> (usize, usize) {
        let c = (n.max(1).ilog2() as usize).saturating_sub(6).clamp(5, 14);
        (c, (bits + 2).div_ceil(c))
    }

    /// The layout of buckets holding `counts` entries (`2^(c-1)` buckets per window), laid out
    /// bucket after bucket; `idx` is left empty. `None` past 32-bit positions.
    fn from_counts(c: usize, n_win: usize, counts: &[u32]) -> Option<Self> {
        if counts.len() != n_win << (c - 1) {
            return None;
        }
        // A device thread is slow on its own, so long buckets are cut into segments of bounded
        // length (one thread each); the host adds the segments of a bucket back together.
        let seg_len = MSM_DEVICE_SEG_LEN;
        let mut seg_starts = Vec::with_capacity(2 * counts.len());
        let mut bucket_segs = Vec::with_capacity(counts.len() + 1);
        let mut at = 0u32;
        for &k in counts {
            bucket_segs.push(seg_starts.len() as u32);
            let end = at.checked_add(k)?;
            while at < end {
                seg_starts.push(at);
                at = at.saturating_add(seg_len).min(end);
            }
        }
        bucket_segs.push(seg_starts.len() as u32);
        seg_starts.push(at);
        Some(Self {
            c,
            n_win,
            idx: Vec::new(),
            seg_starts,
            bucket_segs,
        })
    }

    fn segments(&self) -> usize {
        self.seg_starts.len() - 1
    }

    /// The MSM result from the sum of every segment.
    fn combine<P: SWCurveConfig>(
        &self,
        seg_sum: impl Fn(usize) -> Projective<P> + Sync,
    ) -> Projective<P> {
        let half = 1usize << (self.c - 1);
        let win_sums: Vec<Projective<P>> = (0..self.n_win)
            .into_par_iter()
            .map(|j| {
                let mut running = Projective::<P>::zero();
                let mut res = Projective::<P>::zero();
                for g in (j * half..(j + 1) * half).rev() {
                    for sg in self.bucket_segs[g] as usize..self.bucket_segs[g + 1] as usize {
                        running += seg_sum(sg);
                    }
                    res += running;
                }
                res
            })
            .collect();
        let mut acc = Projective::<P>::zero();
        for w in win_sums.iter().rev() {
            for _ in 0..self.c {
                ark_ff::AdditiveGroup::double_in_place(&mut acc);
            }
            acc += w;
        }
        acc
    }
}

/// `sum_j 2^(c j) * windows[j]`, by Horner from the top window.
fn horner_windows<P: SWCurveConfig>(c: usize, windows: &[Projective<P>]) -> Projective<P> {
    windows.iter().rev().fold(Projective::zero(), |mut acc, w| {
        for _ in 0..c {
            ark_ff::AdditiveGroup::double_in_place(&mut acc);
        }
        acc + w
    })
}

/// The sum of `pts[e & 0x7fff_ffff]`, negated where bit 31 of `e` is set, with complete
/// formulas.
fn sum_signed<P: SWCurveConfig>(pts: &[Affine<P>], entries: &[u32]) -> Projective<P> {
    entries
        .iter()
        .map(|&e| {
            let p = pts[(e & 0x7fff_ffff) as usize];
            if e >> 31 == 1 { -p } else { p }
        })
        .fold(Projective::<P>::zero(), |a, p| a + p)
}

/// Signed-window bucket MSM with the bucket sums on a device. `None` when no device took
/// the work.
fn msm_device<P: DeviceMsm>(
    pts: &[Affine<P>],
    scalars: &[[u64; 4]],
    bits: usize,
) -> Option<Projective<P>> {
    let n = pts.len().min(scalars.len());
    if !MSM_DEVICE || !(MSM_DEVICE_MIN..=1 << 31).contains(&n) || !P::device_ready() {
        return None;
    }
    Some(msm_device_planned(&pts[..n], &[&scalars[..n]], bits)?[0])
}

/// [`msm_device`] for several scalar vectors over the same points in one device launch:
/// the points are uploaded once and every vector's buckets are summed side by side.
fn msm_device_sets<P: DeviceMsm>(
    pts: &[Affine<P>],
    sets: &[Vec<[u64; 4]>],
    bits: usize,
) -> Option<Vec<Projective<P>>> {
    let n = pts.len();
    if !MSM_DEVICE
        || !(MSM_DEVICE_MIN..=1 << 31).contains(&n)
        || sets.iter().any(|set| set.len() != n)
        || !P::device_ready()
    {
        return None;
    }
    let sets: Vec<&[[u64; 4]]> = sets.iter().map(Vec::as_slice).collect();
    msm_device_planned(pts, &sets, bits)
}

/// Signed-window bucket MSMs of several scalar vectors over the same points, each below
/// `2^bits`, laid out and summed on the device: the host only turns the bucket counts into
/// segments and combines the segment sums. `None` when no device took the work.
fn msm_device_planned<P: DeviceMsm>(
    pts: &[Affine<P>],
    sets: &[&[[u64; 4]]],
    bits: usize,
) -> Option<Vec<Projective<P>>> {
    let (c, n_win) = DeviceMsmPlan::window(pts.len(), bits);
    // The identity has no affine form to add: it takes zero scalars.
    let scalars: Vec<[u64; 4]> = sets
        .par_iter()
        .flat_map_iter(|set| {
            set.iter()
                .zip(pts)
                .map(|(s, p)| if p.infinity { [0; 4] } else { *s })
        })
        .collect();
    let mut plans = Vec::with_capacity(sets.len());
    // Plan `k` owns the segments from `first[k]` on and the entries from `at[k]` on.
    let mut first = Vec::with_capacity(sets.len());
    let mut at = Vec::with_capacity(sets.len());
    let shape = (sets.len(), c as u32, n_win as u32);
    let out = P::device_planned_msm(pts, &scalars, shape, |counts| {
        let (mut seg_starts, mut bucket_segs) = (Vec::new(), Vec::new());
        let mut entries = 0u32;
        for set in counts.chunks_exact(n_win << (c - 1)) {
            let plan = DeviceMsmPlan::from_counts(c, n_win, set)?;
            let own = plan.segments();
            first.push(seg_starts.len());
            at.push(entries);
            let from = seg_starts.len() as u32;
            bucket_segs.extend(plan.bucket_segs[..set.len()].iter().map(|g| g + from));
            seg_starts.extend(plan.seg_starts[..own].iter().map(|s| s + entries));
            entries = entries.checked_add(*plan.seg_starts.last()?)?;
            plans.push(plan);
        }
        bucket_segs.push(seg_starts.len() as u32);
        seg_starts.push(entries);
        Some((seg_starts, bucket_segs))
    })?;
    if plans.len() != sets.len() {
        return None;
    }
    match out {
        PlannedMsm::Windows(windows) => (windows.len() == sets.len() * n_win).then(|| {
            windows
                .par_chunks_exact(n_win)
                .map(|w| horner_windows(c, w))
                .collect()
        }),
        PlannedMsm::Segments(segs, idx) => {
            let segments: usize = plans.iter().map(DeviceMsmPlan::segments).sum();
            let total_entries = plans
                .iter()
                .zip(&at)
                .map(|(plan, &base)| {
                    plan.seg_starts
                        .last()
                        .copied()
                        .unwrap_or(0)
                        .checked_add(base)
                        .map(|n| n as usize)
                })
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .max()
                .unwrap_or(0);
            if segs.len() != segments || idx.len() < total_entries {
                return None;
            }
            Some(
                plans
                    .par_iter()
                    .zip(first)
                    .zip(at)
                    .map(|((plan, first), at)| {
                        plan.combine(|sg| {
                            segs[first + sg].unwrap_or_else(|| {
                                let (lo, hi) = (plan.seg_starts[sg], plan.seg_starts[sg + 1]);
                                sum_signed(pts, &idx[(at + lo) as usize..(at + hi) as usize])
                            })
                        })
                    })
                    .collect(),
            )
        }
    }
}

/// `out[k][g] = sum_l weights[l][k] * bases[g * legs + l]` for the three groups of `legs`
/// bases of the G2 assembly, as MSMs over all of them on the device: one scalar vector per
/// `(k, g)`, zero off group `g`. `None` when no device took the work.
fn assemble_g2_device(
    bases: &[G2Affine],
    weights: &[Vec<Fr>],
    k1: usize,
) -> Option<Vec<[G2Projective; 3]>> {
    let legs = weights.len();
    if !MSM_DEVICE
        || legs == 0
        || k1 == 0
        || bases.len() != 3 * legs
        || weights.iter().any(|w| w.len() != k1)
        || !<ark_bn254::g2::Config as DeviceMsm>::device_ready()
    {
        return None;
    }
    let sets: Vec<Vec<[u64; 4]>> = (0..3 * k1)
        .into_par_iter()
        .map(|s| {
            let (k, g) = (s / 3, s % 3);
            let mut set = vec![[0u64; 4]; 3 * legs];
            for (slot, w) in set[g * legs..(g + 1) * legs].iter_mut().zip(weights) {
                *slot = w[k].into_bigint().0;
            }
            set
        })
        .collect();
    let sets: Vec<&[[u64; 4]]> = sets.iter().map(Vec::as_slice).collect();
    let sums = msm_device_planned(bases, &sets, Fr::MODULUS_BIT_SIZE as usize)?;
    Some(sums.chunks_exact(3).map(|s| [s[0], s[1], s[2]]).collect())
}

/// [`assemble_g2_device`] on the CPU: each base is multiplied by its `k1` weights from a
/// fixed-base table, one mixed addition per window, and the multiples added up.
fn assemble_g2_cpu(bases: &[G2Affine], weights: &[Vec<Fr>], k1: usize) -> Vec<[G2Projective; 3]> {
    let legs = weights.len();
    let multiples: Vec<Vec<G2Affine>> = bases
        .par_iter()
        .enumerate()
        .map(|(b, base)| ark_ec::ScalarMul::batch_mul(base.into_group(), &weights[b % legs]))
        .collect();
    (0..k1)
        .into_par_iter()
        .map(|k| {
            let mut acc = [G2Projective::zero(); 3];
            for (b, column) in multiples.iter().enumerate() {
                acc[b / legs] += &column[k];
            }
            acc
        })
        .collect()
}

/// [`msm_device`] for the columns of a row-major grid of points whose rows share a scalar:
/// `out[j] = sum_i scalars[i] * pts[i * cols + j]`. One bucket layout serves every column and
/// one device launch sums all of their buckets. `None` when no device took the work, or a
/// point is the identity.
fn msm_device_columns<P: DeviceMsm>(
    pts: &[Affine<P>],
    cols: usize,
    scalars: &[[u64; 4]],
    bits: usize,
) -> Option<Vec<Projective<P>>> {
    if !MSM_DEVICE
        || cols == 0
        || pts.len() != scalars.len() * cols
        || !(MSM_DEVICE_MIN..=1 << 31).contains(&pts.len())
        || !P::device_ready()
        || pts.iter().any(|pt| pt.infinity)
    {
        return None;
    }
    let plan = DeviceMsmPlan::new(scalars, bits, |_| false)?;
    let (per_col, segments) = (plan.idx.len(), plan.segments());
    if per_col * cols > u32::MAX as usize {
        return None;
    }
    let mut idx = Vec::with_capacity(per_col * cols);
    let mut seg_starts = Vec::with_capacity(segments * cols + 1);
    for j in 0..cols {
        let at = (j * per_col) as u32;
        seg_starts.extend(plan.seg_starts[..segments].iter().map(|s| s + at));
        idx.extend(
            plan.idx
                .iter()
                .map(|&e| (e & 0x8000_0000) | ((e & 0x7fff_ffff) * cols as u32 + j as u32)),
        );
    }
    seg_starts.push(idx.len() as u32);
    let segs = P::device_bucket_sums(pts, &idx, &seg_starts)?;
    if segs.len() + 1 != seg_starts.len() {
        return None;
    }
    Some(
        (0..cols)
            .into_par_iter()
            .map(|j| {
                plan.combine(|sg| {
                    let sg = j * segments + sg;
                    segs[sg].unwrap_or_else(|| {
                        sum_signed(
                            pts,
                            &idx[seg_starts[sg] as usize..seg_starts[sg + 1] as usize],
                        )
                    })
                })
            })
            .collect(),
    )
}

/// Points per device launch of the per-sector G2 MSMs; 0 without a device.
fn dec_g2_launch_pts() -> usize {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if crate::gpu::GpuContext::global().is_some() {
        return DEC_G2_DEVICE_CHUNK_PTS;
    }
    0
}

/// Adds `sum_i weights[i] * pts[i * cols + j]` to `acc[j]` for each of the `cols` columns of
/// a row-major grid of points.
fn msm_g2_columns(
    pts: &[G2Affine],
    cols: usize,
    weights: &[Fr],
    col_pts: &mut Vec<G2Affine>,
    acc: &mut [G2Projective],
) {
    if cols == 1 {
        acc[0] += msm_g2(pts, weights);
        return;
    }
    if MSM_DEVICE
        && pts.len() >= MSM_DEVICE_MIN
        && <ark_bn254::g2::Config as DeviceMsm>::device_ready()
    {
        let limbs: Vec<[u64; 4]> = weights.par_iter().map(|w| w.into_bigint().0).collect();
        if let Some(sums) = msm_device_columns(pts, cols, &limbs, Fr::MODULUS_BIT_SIZE as usize) {
            for (slot, sum) in acc.iter_mut().zip(sums) {
                *slot += sum;
            }
            return;
        }
    }
    for (j, slot) in acc.iter_mut().enumerate().take(cols) {
        col_pts.clear();
        col_pts.extend((0..weights.len()).map(|i| pts[i * cols + j]));
        *slot += msm_g2(col_pts, weights);
    }
}

/// The column MSMs of one block of a G2 sector, over chunks of points the reader has decoded
/// and checked. The CPU computes each chunk's sums as it arrives. A device is not kept busy
/// by a chunk that size, so there the chunks gather into launches of [`dec_g2_launch_pts`]
/// points, while the stream is still read and checked chunk by chunk as on the CPU.
struct G2ColumnMsm {
    cols: usize,
    launch_pts: usize,
    pts: Vec<G2Affine>,
    weights: Vec<Fr>,
    col_pts: Vec<G2Affine>,
}

impl G2ColumnMsm {
    fn new(cols: usize) -> Self {
        Self {
            cols,
            launch_pts: dec_g2_launch_pts(),
            pts: Vec::new(),
            weights: Vec::new(),
            col_pts: Vec::new(),
        }
    }

    /// Adds `sum_i weights[i] * pts[i * cols + j]` to `acc[j]`, now or by [`Self::finish`].
    fn add(&mut self, pts: &[G2Affine], weights: &[Fr], acc: &mut [G2Projective]) {
        if self.launch_pts == 0 {
            msm_g2_columns(pts, self.cols, weights, &mut self.col_pts, acc);
            return;
        }
        self.pts.extend_from_slice(pts);
        self.weights.extend_from_slice(weights);
        if self.pts.len() >= self.launch_pts {
            self.finish(acc);
        }
    }

    /// Adds the sums of the chunks still gathered to `acc`.
    fn finish(&mut self, acc: &mut [G2Projective]) {
        if !self.weights.is_empty() {
            msm_g2_columns(&self.pts, self.cols, &self.weights, &mut self.col_pts, acc);
            self.pts.clear();
            self.weights.clear();
        }
    }
}

/// Scalar vectors per device launch in [`msm_g1_accumulate`]: with the index lists of a
/// 2^16-point chunk about 60 MiB. These launches queue behind the row folds' long ones, so
/// a few large ones wait less than many small ones.
const DEC_G1_MSM_SETS: usize = 8;

/// Adds `sum_i coeff(k, i) * pts[i]` to `acc[k]` for every `k`. A device takes several of
/// these sums per launch; the CPU computes them one at a time, in the scratch vector `set`.
fn msm_g1_accumulate(
    pts: &[G1Affine],
    acc: &mut [G1Projective],
    set: &mut Vec<Fr>,
    coeff: impl Fn(usize, usize) -> Fr + Sync,
) {
    if !(MSM_DEVICE
        && pts.len() >= MSM_DEVICE_MIN
        && <ark_bn254::g1::Config as DeviceMsm>::device_ready())
    {
        for (k, acc) in acc.iter_mut().enumerate() {
            set.clear();
            set.extend((0..pts.len()).map(|i| coeff(k, i)));
            // A vector of zeros adds nothing.
            if set.iter().any(|c| !c.is_zero()) {
                *acc += msm_g1(pts, set);
            }
        }
        return;
    }
    for (group, accs) in acc.chunks_mut(DEC_G1_MSM_SETS).enumerate() {
        let sets: Vec<Vec<Fr>> = (0..accs.len())
            .into_par_iter()
            .map(|k| {
                let k = group * DEC_G1_MSM_SETS + k;
                (0..pts.len()).map(|i| coeff(k, i)).collect()
            })
            .collect();
        // A vector of zeros adds nothing.
        let live: Vec<usize> = (0..sets.len())
            .filter(|&k| sets[k].iter().any(|c| !c.is_zero()))
            .collect();
        if live.is_empty() {
            continue;
        }
        let limbs: Vec<Vec<[u64; 4]>> = live
            .par_iter()
            .map(|&k| sets[k].iter().map(|c| c.into_bigint().0).collect())
            .collect();
        match msm_device_sets(pts, &limbs, Fr::MODULUS_BIT_SIZE as usize) {
            Some(sums) => {
                for (&k, sum) in live.iter().zip(sums) {
                    accs[k] += sum;
                }
            }
            None => {
                for &k in &live {
                    accs[k] += msm_g1(pts, &sets[k]);
                }
            }
        }
    }
}

/// `n` non-zero 128-bit coefficients for a random linear combination.
fn random_coefficients(n: usize) -> impl Iterator<Item = u128> {
    let mut rng = rand::thread_rng();
    (0..n).map(move |_| {
        loop {
            let v = rng.r#gen::<u128>();
            if v != 0 {
                break v;
            }
        }
    })
}

struct SubgroupChecker<P: DeviceMsm> {
    acc: Projective<P>,
    pts_buf: Vec<Affine<P>>,
    bigints_buf: Vec<u128>,
    chunk_pts: usize,
    label: &'static str,
}

impl<P: DeviceMsm> SubgroupChecker<P> {
    fn with_chunk_and_label(chunk_pts: usize, label: &'static str) -> Self {
        Self {
            acc: Projective::<P>::zero(),
            pts_buf: Vec::with_capacity(chunk_pts),
            bigints_buf: Vec::with_capacity(chunk_pts),
            chunk_pts,
            label,
        }
    }

    fn flush(&mut self) {
        if self.pts_buf.is_empty() {
            return;
        }
        self.bigints_buf.clear();
        self.bigints_buf
            .extend(random_coefficients(self.pts_buf.len()));
        self.acc += msm_u128(&self.pts_buf, &self.bigints_buf);
        self.pts_buf.clear();
    }

    /// Counts points whose random linear combination, with coefficients drawn by
    /// [`random_coefficients`], was computed elsewhere.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn add_combination(&mut self, sum: Projective<P>) {
        self.acc += sum;
    }

    fn record_slice(&mut self, pts: &[Affine<P>]) {
        let mut slice = pts;
        while !slice.is_empty() {
            let avail = self.chunk_pts - self.pts_buf.len();
            let take = avail.min(slice.len());
            self.pts_buf.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.pts_buf.len() == self.chunk_pts {
                self.flush();
            }
        }
    }

    fn verify_and_reset(&mut self) -> Result<()> {
        self.flush();
        let aff = self.acc.into_affine();
        if !aff.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PraxisError::DecryptionError(format!(
                "{} subgroup check failed",
                self.label
            )));
        }
        self.acc = Projective::<P>::zero();
        Ok(())
    }
}

type G2SubgroupChecker = SubgroupChecker<ark_bn254::g2::Config>;

impl G2SubgroupChecker {
    fn new() -> Self {
        Self::with_chunk_and_label(bn254_g2_subgroup_chunk_pts(), "G2")
    }
}

const BW6_SUBGROUP_TRIALS: usize = 128;
const BW6_SUBGROUP_PAR_BLOCKS: usize = 16;

/// Batched streaming subgroup checker using 128 independent binary subset-sum
/// accumulators (`w = 5` Four-Russians batching) so that ANY active-slot wrong-subgroup
/// component of prime order `ell | h` (including `2`, `3`, `13`, `127`, and larger cofactor
/// primes, as well as cancelling pairs `(P0 + T, P1 - T)`) is caught with soundness error
/// `<= 2^{-128}`.
struct Bw6SubgroupChecker<P: SWCurveConfig> {
    accs: Vec<Projective<P>>,
    pts_buf: Vec<Affine<P>>,
    masks_buf: Vec<u128>,
    table_proj: Vec<Projective<P>>,
    chunk_pts: usize,
    label: &'static str,
}

impl<P: SWCurveConfig> Bw6SubgroupChecker<P>
where
    Projective<P>: Send + Sync,
    Affine<P>: Send + Sync,
{
    fn with_chunk_and_label(chunk_pts: usize, label: &'static str) -> Self {
        Self {
            accs: vec![Projective::<P>::zero(); BW6_SUBGROUP_TRIALS],
            pts_buf: Vec::with_capacity(chunk_pts),
            masks_buf: Vec::with_capacity(chunk_pts),
            table_proj: Vec::new(),
            chunk_pts,
            label,
        }
    }

    fn flush(&mut self) {
        let len = self.pts_buf.len();
        if len == 0 {
            return;
        }
        let mut rng = rand::thread_rng();
        self.masks_buf.clear();
        self.masks_buf.reserve(len);
        for _ in 0..len {
            self.masks_buf.push(rng.r#gen::<u128>());
        }

        let n_blocks = len / 5;
        if n_blocks > 0 {
            let table_len = n_blocks * 32;
            self.table_proj.resize(table_len, Projective::<P>::zero());
            let pts_buf = &self.pts_buf;
            let fill_block = |(b, tbl): (usize, &mut [Projective<P>])| {
                let p0 = pts_buf[5 * b];
                let p1 = pts_buf[5 * b + 1];
                let p2 = pts_buf[5 * b + 2];
                let p3 = pts_buf[5 * b + 3];
                let p4 = pts_buf[5 * b + 4];
                tbl[0] = Projective::<P>::zero();
                tbl[1] = p0.into();
                tbl[2] = p1.into();
                let mut t3 = tbl[1];
                t3 += &p1;
                tbl[3] = t3;
                tbl[4] = p2.into();
                for k in 1..4 {
                    let mut v = tbl[k];
                    v += &p2;
                    tbl[4 + k] = v;
                }
                tbl[8] = p3.into();
                for k in 1..8 {
                    let mut v = tbl[k];
                    v += &p3;
                    tbl[8 + k] = v;
                }
                tbl[16] = p4.into();
                for k in 1..16 {
                    let mut v = tbl[k];
                    v += &p4;
                    tbl[16 + k] = v;
                }
            };
            if n_blocks >= BW6_SUBGROUP_PAR_BLOCKS {
                self.table_proj
                    .par_chunks_exact_mut(32)
                    .enumerate()
                    .for_each(fill_block);
            } else {
                self.table_proj
                    .chunks_exact_mut(32)
                    .enumerate()
                    .for_each(fill_block);
            }

            let table_aff = if n_blocks >= BW6_SUBGROUP_PAR_BLOCKS {
                let mut aff = vec![Affine::<P>::zero(); table_len];
                aff.par_chunks_mut(256 * 32)
                    .zip(self.table_proj.par_chunks(256 * 32))
                    .for_each(|(dst, src)| {
                        let norm = Projective::<P>::normalize_batch(src);
                        dst.copy_from_slice(&norm);
                    });
                aff
            } else {
                Projective::<P>::normalize_batch(&self.table_proj)
            };

            let masks_blocks = &self.masks_buf[..n_blocks * 5];
            let update_acc = |(bit, acc): (usize, &mut Projective<P>)| {
                let mut local = *acc;
                for (b, m) in masks_blocks.chunks_exact(5).enumerate() {
                    let idx = (((m[0] >> bit) & 1)
                        | (((m[1] >> bit) & 1) << 1)
                        | (((m[2] >> bit) & 1) << 2)
                        | (((m[3] >> bit) & 1) << 3)
                        | (((m[4] >> bit) & 1) << 4)) as usize;
                    if idx != 0 {
                        local += &table_aff[b * 32 + idx];
                    }
                }
                *acc = local;
            };
            if n_blocks >= BW6_SUBGROUP_PAR_BLOCKS {
                self.accs.par_iter_mut().enumerate().for_each(update_acc);
            } else {
                self.accs.iter_mut().enumerate().for_each(update_acc);
            }
        }

        for (&pt, &mask) in self.pts_buf[n_blocks * 5..]
            .iter()
            .zip(self.masks_buf[n_blocks * 5..].iter())
        {
            for (bit, acc) in self.accs.iter_mut().enumerate() {
                if (mask >> bit) & 1 != 0 {
                    *acc += &pt;
                }
            }
        }

        self.pts_buf.clear();
    }

    fn record_slice(&mut self, pts: &[Affine<P>]) {
        let mut slice = pts;
        while !slice.is_empty() {
            let avail = self.chunk_pts - self.pts_buf.len();
            let take = avail.min(slice.len());
            self.pts_buf.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.pts_buf.len() == self.chunk_pts {
                self.flush();
            }
        }
    }

    fn verify_and_reset(&mut self) -> Result<()> {
        self.flush();
        let affs = Projective::<P>::normalize_batch(&self.accs);
        let ok = affs
            .par_iter()
            .all(|aff| aff.is_in_correct_subgroup_assuming_on_curve());
        for acc in &mut self.accs {
            *acc = Projective::<P>::zero();
        }
        if !ok {
            return Err(PraxisError::DecryptionError(format!(
                "{} subgroup check failed",
                self.label
            )));
        }
        Ok(())
    }
}

// `x` must be Boolean, as `Relation::is_witness` checks: a point whose entry is nonzero is
// added once, never scaled.
fn fold_g1_row<R: Read>(r: &mut R, x: &[Fr], chunk_buf: &mut [u8]) -> Result<G1Projective> {
    debug_assert!(x.iter().all(|bit| bit.is_zero() || bit.is_one()));
    let mut acc = G1Projective::zero();
    for bits in x.chunks(DEC_ROW_FOLD_CHUNK_PTS) {
        let raw = &mut chunk_buf[..bits.len() * BN254_G1_COMPRESSED_BYTES];
        r.read_exact(raw)
            .map_err(|e| PraxisError::DecryptionError(format!("read failed: {e}")))?;
        acc += fold_g1_slots(raw, bits)?;
    }
    Ok(acc)
}

/// Folds `rows` consecutive `G1` rows in the layout's point encoding. ZCPX v5 rows are
/// Koshelev triples, which are decoded on the host.
fn fold_g1_rows_as<R: Read>(
    r: &mut R,
    x: &[Fr],
    rows: usize,
    chunk_buf: &mut [u8],
    koshelev: bool,
) -> Result<Vec<G1Projective>> {
    if koshelev {
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        if x.len() <= DEVICE_FOLD_CHUNK_COLS
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            return fold_rows_device(
                r,
                x,
                rows,
                BN254_G1_COMPRESSED_BYTES,
                (DEC_ROW_FOLD_CHUNK_PTS / 3) * 3,
                gather_koshelev_g1_triples,
                |prepared, groups| fold_g1_koshelev_groups_device(ctx, prepared, groups),
                finish_g1_koshelev_fold,
                |raw, bits| {
                    let mut cur = raw;
                    let mut buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G1_COMPRESSED_BYTES];
                    fold_g1_row_koshelev(&mut cur, bits, &mut buf).map(drop)
                },
            );
        }
        return (0..rows)
            .map(|_| fold_g1_row_koshelev(r, x, chunk_buf))
            .collect();
    }
    fold_g1_rows(r, x, rows, chunk_buf)
}

/// Fold a `G1` row encoded as ZCPX v5 Koshelev 96-byte triples + 0..2 standard tail points.
fn fold_g1_row_koshelev<R: Read>(
    r: &mut R,
    x: &[Fr],
    chunk_buf: &mut [u8],
) -> Result<G1Projective> {
    debug_assert!(x.iter().all(|bit| bit.is_zero() || bit.is_one()));
    let mut acc = G1Projective::zero();
    let total_triples = x.len() / 3;
    let max_chunk_triples = (DEC_ROW_FOLD_CHUNK_PTS / 3).max(1);
    let mut triple_offset = 0usize;

    while triple_offset < total_triples {
        let take_triples = (total_triples - triple_offset).min(max_chunk_triples);
        let byte_len = take_triples * 96;
        let raw = &mut chunk_buf[..byte_len];
        r.read_exact(raw)
            .map_err(|e| PraxisError::DecryptionError(format!("read failed: {e}")))?;

        let mut selected_bytes = Vec::with_capacity(byte_len);
        let mut selected_masks = Vec::with_capacity(take_triples);
        for t in 0..take_triples {
            let base = (triple_offset + t) * 3;
            let m0 = !x[base].is_zero();
            let m1 = !x[base + 1].is_zero();
            let m2 = !x[base + 2].is_zero();
            if m0 || m1 || m2 {
                selected_bytes.extend_from_slice(&raw[t * 96..(t + 1) * 96]);
                selected_masks.push((u8::from(m0)) | (u8::from(m1) << 1) | (u8::from(m2) << 2));
            }
        }
        if !selected_masks.is_empty() {
            let pts = crate::koshelev::decompress_g1_triples(&selected_bytes)
                .map_err(|e| PraxisError::DecryptionError(format!("invalid Koshelev G1: {e}")))?;
            if selected_masks.len() < PAR_FOLD_THRESHOLD / 3 {
                for (i, &mask) in selected_masks.iter().enumerate() {
                    if (mask & 1) != 0 {
                        acc += pts[i * 3];
                    }
                    if (mask & 2) != 0 {
                        acc += pts[i * 3 + 1];
                    }
                    if (mask & 4) != 0 {
                        acc += pts[i * 3 + 2];
                    }
                }
            } else {
                acc += selected_masks
                    .par_iter()
                    .enumerate()
                    .fold(G1Projective::zero, |mut sum, (i, &mask)| {
                        if (mask & 1) != 0 {
                            sum += pts[i * 3];
                        }
                        if (mask & 2) != 0 {
                            sum += pts[i * 3 + 1];
                        }
                        if (mask & 4) != 0 {
                            sum += pts[i * 3 + 2];
                        }
                        sum
                    })
                    .reduce(G1Projective::zero, |a, b| a + b);
            }
        }
        triple_offset += take_triples;
    }

    // Read 0..2 standard compressed tail points.
    let tail_start = total_triples * 3;
    for bit in &x[tail_start..] {
        let mut slot = [0u8; BN254_G1_COMPRESSED_BYTES];
        r.read_exact(&mut slot)
            .map_err(|e| PraxisError::DecryptionError(format!("read failed: {e}")))?;
        if !bit.is_zero() {
            acc += decode_g1(&slot)?;
        }
    }
    Ok(acc)
}

/// Decompress a ZCPX v5 Koshelev `G1` chunk (`k` 96-byte triples + 0..2 standard tail points).
fn deser_g1_koshelev_chunk(raw: &[u8]) -> Result<Vec<G1Affine>> {
    debug_assert_eq!(raw.len() % BN254_G1_COMPRESSED_BYTES, 0);
    let n_pts = raw.len() / BN254_G1_COMPRESSED_BYTES;
    let n_triples = n_pts / 3;
    let triples_bytes = n_triples * 96;
    let mut pts = if n_triples > 0 {
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        let dev_pts = if n_triples >= 512
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            let _s = prof::span("dec.decode.device");
            let words: Vec<u64> = raw[..triples_bytes]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect();
            crate::gpu::cuda_decompress_koshelev_g1(ctx, &words)
        } else {
            None
        };
        #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
        let dev_pts: Option<Vec<Option<G1Affine>>> = None;

        if let Some(opts) = dev_pts
            && opts.len() == n_triples * 3
        {
            let mut out = Vec::with_capacity(n_pts);
            for (t, chunk) in opts.chunks_exact(3).enumerate() {
                if let (Some(a), Some(b), Some(c)) = (chunk[0], chunk[1], chunk[2]) {
                    out.push(a);
                    out.push(b);
                    out.push(c);
                } else {
                    let fb = crate::koshelev::decompress_g1_triples(&raw[t * 96..(t + 1) * 96])
                        .map_err(|e| {
                            PraxisError::DecryptionError(format!("invalid Koshelev G1: {e}"))
                        })?;
                    out.extend_from_slice(&fb);
                }
            }
            out
        } else {
            crate::koshelev::decompress_g1_triples(&raw[..triples_bytes])
                .map_err(|e| PraxisError::DecryptionError(format!("invalid Koshelev G1: {e}")))?
        }
    } else {
        Vec::with_capacity(n_pts)
    };
    for slot in raw[triples_bytes..].chunks_exact(BN254_G1_COMPRESSED_BYTES) {
        pts.push(decode_g1(slot)?);
    }
    Ok(pts)
}

/// Sum of the compressed G1 slots of `raw` that `bits` selects, decoded on the CPU.
fn fold_g1_slots(raw: &[u8], bits: &[Fr]) -> Result<G1Projective> {
    let (slots, _) = raw.as_chunks::<BN254_G1_COMPRESSED_BYTES>();
    if bits.len() < PAR_FOLD_THRESHOLD {
        let mut acc = G1Projective::zero();
        for (slot, bit) in slots.iter().zip(bits) {
            if !bit.is_zero() {
                acc += decode_g1(slot)?;
            }
        }
        return Ok(acc);
    }
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    if let Some(ctx) = crate::gpu::GpuContext::global() {
        let mut selected = Vec::with_capacity(bits.len() * BN254_G1_COMPRESSED_BYTES);
        for (slot, bit) in slots.iter().zip(bits) {
            if !bit.is_zero() {
                selected.extend_from_slice(slot);
            }
        }
        if selected.len() >= 512 * BN254_G1_COMPRESSED_BYTES {
            let backend = crate::gpu::GpuBackend::Device(ctx.clone());
            let pts = crate::gpu::batch_decompress_g1(&backend, &selected)
                .map_err(|e| PraxisError::DecryptionError(format!("invalid G1 point: {e}")))?;
            return Ok(pts
                .par_iter()
                .fold(G1Projective::zero, |mut sum, pt| {
                    sum += pt;
                    sum
                })
                .reduce(G1Projective::zero, |a, b| a + b));
        }
    }
    slots
        .par_iter()
        .zip(bits)
        .try_fold(G1Projective::zero, |mut sum, (slot, bit)| {
            if !bit.is_zero() {
                sum += decode_g1(slot)?;
            }
            Ok(sum)
        })
        .try_reduce(G1Projective::zero, |a, b| Ok(a + b))
}

/// Folds `rows` consecutive G1 rows of `x.len()` columns each; `x` must be Boolean.
fn fold_g1_rows<R: Read>(
    r: &mut R,
    x: &[Fr],
    rows: usize,
    chunk_buf: &mut [u8],
) -> Result<Vec<G1Projective>> {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if let Some(ctx) = crate::gpu::GpuContext::global() {
        return fold_rows_device(
            r,
            x,
            rows,
            BN254_G1_COMPRESSED_BYTES,
            DEC_ROW_FOLD_CHUNK_PTS,
            |raw, bits, groups| gather_slots(raw, bits, groups, BN254_G1_COMPRESSED_BYTES),
            |slots, groups| fold_g1_groups_device(ctx, slots, groups),
            finish_g1_fold,
            |raw, bits| fold_g1_slots(raw, bits).map(drop),
        );
    }
    (0..rows).map(|_| fold_g1_row(r, x, chunk_buf)).collect()
}

/// Folds `rows` consecutive G2 rows of `x.len()` columns each, recording every selected
/// point with `checker` unless `skip_subgroup_check` is set; `x` must be Boolean.
fn fold_g2_rows<R: Read>(
    r: &mut R,
    x: &[Fr],
    rows: usize,
    chunk_buf: &mut [u8],
    checker: &mut G2SubgroupChecker,
    skip_subgroup_check: bool,
    koshelev: bool,
) -> Result<Vec<G2Projective>> {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    if let Some(ctx) = crate::gpu::GpuContext::global() {
        return fold_rows_device(
            r,
            x,
            rows,
            BN254_G2_COMPRESSED_BYTES,
            DEC_ROW_FOLD_CHUNK_PTS,
            |raw, bits, groups| plan_g2_fold(raw, bits, groups, !skip_subgroup_check),
            |planned, groups| fold_g2_groups_device(ctx, planned, groups, koshelev),
            |folded, raw, bits, groups| {
                finish_g2_fold(
                    folded,
                    raw,
                    bits,
                    groups,
                    checker,
                    skip_subgroup_check,
                    koshelev,
                )
            },
            |raw, bits| {
                if koshelev {
                    let mut cur = raw;
                    let mut buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G2_COMPRESSED_BYTES];
                    let mut tmp = G2SubgroupChecker::new();
                    fold_g2_row(&mut cur, bits, &mut buf, &mut tmp, true, true).map(drop)
                } else {
                    fold_checked_slots(raw, bits, BN254_G2_COMPRESSED_BYTES, decode_g2, |_| {})
                        .map(drop)
                }
            },
        );
    }
    (0..rows)
        .map(|_| fold_g2_row(r, x, chunk_buf, checker, skip_subgroup_check, koshelev))
        .collect()
}

/// Selected points per device launch of a row fold: enough threads to keep a device busy.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEVICE_FOLD_PTS: usize = 1 << 18;
/// Below this many selected points a device round-trip does not pay off.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEVICE_FOLD_MIN_PTS: usize = 2048;
/// Columns per row-fold chunk on a CUDA device, for rows too long to fold whole.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEVICE_FOLD_CHUNK_COLS: usize = if cfg!(test) { 1 << 12 } else { 1 << 19 };
// A device chunk of a long row covers whole CPU chunks, so both paths check the same slots
// before they read on.
#[cfg(all(
    any(feature = "cuda", feature = "hip"),
    not(target_os = "macos"),
    not(test)
))]
const _: () = assert!(DEVICE_FOLD_CHUNK_COLS.is_multiple_of(DEC_ROW_FOLD_CHUNK_PTS));
/// Most bytes of whole rows read for one device launch of a row fold.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
const DEVICE_FOLD_BYTES: usize = 64 << 20;

/// Row folds on a CUDA device. Rows that fit a chunk go several at a time, so that a launch
/// has about [`DEVICE_FOLD_PTS`] points; longer rows are folded chunk by chunk.
///
/// This thread reads the rows of a launch and has `prepare(raw, bits, groups)` lay them out
/// for the device. A second thread hands each launch to the device with `device(prepared,
/// groups)`, and a third has `finish(folded, raw, bits, groups)` return the sum of each of
/// the `groups` rows (or row chunks) in `raw` under the selection `bits`. So the device folds
/// one launch while the next is read and the host finishes the one before.
///
/// The reads run ahead of the checks by up to three launches, where the CPU folds check a row
/// in chunks of [`DEC_ROW_FOLD_CHUNK_PTS`] slots as they read it. Errors still come in
/// stream order: one from an earlier launch goes before a failed read, and when the stream
/// ends inside a launch, `check_cpu(raw, bits)`, the CPU check for one such chunk, runs
/// over the chunks that did arrive, so that the error is the one the CPU folds report.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
#[allow(clippy::too_many_arguments)]
fn fold_rows_device<R: Read, P: SWCurveConfig, T: Send, D: Send>(
    r: &mut R,
    x: &[P::ScalarField],
    rows: usize,
    point_bytes: usize,
    cpu_chunk_pts: usize,
    prepare: impl Fn(&[u8], &[P::ScalarField], usize) -> T,
    mut device: impl FnMut(T, usize) -> D + Send,
    mut finish: impl FnMut(D, &[u8], &[P::ScalarField], usize) -> Result<Vec<Projective<P>>> + Send,
    check_cpu: impl Fn(&[u8], &[P::ScalarField]) -> Result<()>,
) -> Result<Vec<Projective<P>>> {
    debug_assert!(x.iter().all(|bit| bit.is_zero() || bit.is_one()));
    let read = |r: &mut R, raw: &mut [u8], bits: &[P::ScalarField]| -> Result<()> {
        let _s = prof::span("dec.fold.read");
        let (filled, err) = read_full(r, raw);
        let Some(err) = err else {
            return Ok(());
        };
        // `raw` holds rows of `bits`, and `bits` starts on a CPU chunk boundary of its row.
        let row_bytes = bits.len() * point_bytes;
        'rows: for (g, row) in raw.chunks(row_bytes).enumerate() {
            let mut at = 0;
            for chunk in bits.chunks(cpu_chunk_pts) {
                let end = at + chunk.len() * point_bytes;
                if g * row_bytes + end > filled {
                    break 'rows;
                }
                check_cpu(&row[at..end], chunk)?;
                at = end;
            }
        }
        Err(PraxisError::DecryptionError(format!("read failed: {err}")))
    };
    /// One launch: `groups` rows of `bits`, or one chunk of a long row. Its sums are added
    /// to the rows from `row` on. `work` is what the launch is at: prepared, then folded.
    struct Launch<'x, F, T> {
        raw: Vec<u8>,
        bits: &'x [F],
        groups: usize,
        row: usize,
        work: T,
    }
    // (first row, rows, columns) of every launch, in stream order.
    let launches: Vec<(usize, usize, &[P::ScalarField])> = if x.len() > DEVICE_FOLD_CHUNK_COLS {
        (0..rows)
            .flat_map(|row| {
                x.chunks(DEVICE_FOLD_CHUNK_COLS)
                    .map(move |bits| (row, 1, bits))
            })
            .collect()
    } else {
        let selected = x.iter().filter(|bit| !bit.is_zero()).count();
        let row_bytes = x.len() * point_bytes;
        // Whole rows are read, selected or not: a sparse selection must not buy a huge
        // buffer.
        let per_launch = (DEVICE_FOLD_PTS / selected.max(1))
            .min(DEVICE_FOLD_BYTES / row_bytes.max(1))
            .clamp(1, rows.max(1));
        (0..rows)
            .step_by(per_launch)
            .map(|row| (row, per_launch.min(rows - row), x))
            .collect()
    };
    std::thread::scope(|sc| {
        // A launch waits here, read and prepared, until the device is done with the one
        // before, and then, folded, until the host has finished that one; its buffer comes
        // back for the launch after.
        let (tx, rx) = std::sync::mpsc::sync_channel::<Launch<P::ScalarField, T>>(0);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<Launch<P::ScalarField, D>>(0);
        let (spare_tx, spare_rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let folder = sc.spawn(move || {
            for launch in rx {
                let Launch {
                    raw,
                    bits,
                    groups,
                    row,
                    work,
                } = launch;
                let work = device(work, groups);
                let launch = Launch {
                    raw,
                    bits,
                    groups,
                    row,
                    work,
                };
                // The finisher stopped on an error.
                if done_tx.send(launch).is_err() {
                    return;
                }
            }
        });
        let finisher = sc.spawn(move || -> Result<Vec<Projective<P>>> {
            let mut sums = vec![Projective::<P>::zero(); rows];
            for launch in done_rx {
                let folded = finish(launch.work, &launch.raw, launch.bits, launch.groups)?;
                for (sum, part) in sums[launch.row..].iter_mut().zip(folded) {
                    *sum += part;
                }
                let _ = spare_tx.send(launch.raw);
            }
            Ok(sums)
        });
        let read_all = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
            let mut fresh = 3;
            for (row, groups, bits) in launches {
                let mut raw = if fresh > 0 {
                    fresh -= 1;
                    Vec::new()
                } else {
                    match crate::coop::recv(&spare_rx) {
                        Some(raw) => raw,
                        // The folds stopped on an error, reported below.
                        None => return Ok(()),
                    }
                };
                raw.resize(groups * bits.len() * point_bytes, 0);
                read(r, &mut raw, bits)?;
                let prepared = prepare(&raw, bits, groups);
                let launch = Launch {
                    raw,
                    bits,
                    groups,
                    row,
                    work: prepared,
                };
                if crate::coop::send(&tx, launch).is_err() {
                    return Ok(());
                }
            }
            Ok(())
        }));
        drop(tx);
        let folder_res = crate::coop::join(folder);
        let finisher_res = crate::coop::join(finisher);
        let read_all = read_all.unwrap_or_else(|e| std::panic::resume_unwind(e));
        folder_res.unwrap_or_else(|e| std::panic::resume_unwind(e));
        let sums = finisher_res.unwrap_or_else(|e| std::panic::resume_unwind(e))?;
        read_all?;
        Ok(sums)
    })
}

/// Fills `buf` as `read_exact` does, but says how far it got when the stream fails or ends
/// first: the bytes read, and the error `read_exact` would return.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> (usize, Option<std::io::Error>) {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) => {
                let eof = std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                );
                return (filled, Some(eof));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return (filled, Some(e)),
        }
    }
    (filled, None)
}

/// The slots of `raw` (`groups` rows of `bits.len()` slots) that `bits` selects, as the
/// little-endian words a device takes, and the number selected per row. `None` when there
/// are too few for a device round-trip to pay off.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn gather_slots<F: Field>(
    raw: &[u8],
    bits: &[F],
    groups: usize,
    point_bytes: usize,
) -> Option<(Vec<u64>, usize)> {
    let cols: Vec<usize> = (0..bits.len()).filter(|&i| !bits[i].is_zero()).collect();
    if cols.is_empty() || groups * cols.len() < DEVICE_FOLD_MIN_PTS {
        return None;
    }
    let _s = prof::span("dec.fold.gather");
    let words = point_bytes / 8;
    let mut slots = vec![0u64; groups * cols.len() * words];
    slots
        .par_chunks_mut(cols.len() * words)
        .zip(raw.par_chunks(bits.len() * point_bytes))
        .for_each(|(dst, row)| {
            for (dst, &col) in dst.chunks_exact_mut(words).zip(&cols) {
                let slot = &row[col * point_bytes..(col + 1) * point_bytes];
                for (word, bytes) in dst.iter_mut().zip(slot.as_chunks::<8>().0) {
                    *word = u64::from_le_bytes(*bytes);
                }
            }
        });
    Some((slots, cols.len()))
}

/// Folds `groups` G1 rows: their selected slots (`slots`, from [`gather_slots`]) go to the
/// device as one batch, which decompresses, checks and sums them. `None` (or `None` for a
/// row) where the device does not vouch for the sums.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn fold_g1_groups_device(
    ctx: &crate::gpu::GpuContext,
    slots: Option<(Vec<u64>, usize)>,
    groups: usize,
) -> Option<Vec<Option<G1Projective>>> {
    slots.and_then(|(slots, selected)| {
        let _s = prof::span("dec.fold.device");
        crate::gpu::cuda_fold_g1(ctx, &slots, groups, selected)
    })
}

/// The sums of `groups` G1 rows held in `raw` from what [`fold_g1_groups_device`] returned
/// for them. A row the device does not vouch for is folded on the CPU, so results and
/// errors are those of the CPU path.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn finish_g1_fold(
    device: Option<Vec<Option<G1Projective>>>,
    raw: &[u8],
    bits: &[Fr],
    groups: usize,
) -> Result<Vec<G1Projective>> {
    let row_bytes = bits.len() * BN254_G1_COMPRESSED_BYTES;
    debug_assert_eq!(raw.len(), groups * row_bytes);
    let valid = device.as_ref().filter(|sums| sums.len() == groups);
    (0..groups)
        .map(|g| match valid.and_then(|sums| sums[g]) {
            Some(sum) => Ok(sum),
            None => fold_g1_slots(&raw[g * row_bytes..(g + 1) * row_bytes], bits),
        })
        .collect()
}

/// A G2 launch as the device takes it: the selected slots of its rows, their number per
/// row, and, when the subgroup is checked, the coefficients of the check's random linear
/// combination over them, a fresh 128-bit one for every point.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
type G2FoldPlan = (Vec<u64>, usize, Option<Vec<[u64; 4]>>);

/// Lays out `groups` G2 rows held in `raw` for [`fold_g2_groups_device`], with the subgroup
/// check's coefficients if `check` is set. `None` when the CPU is to fold them.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn plan_g2_fold(raw: &[u8], bits: &[Fr], groups: usize, check: bool) -> Option<G2FoldPlan> {
    let (slots, selected) = gather_slots(raw, bits, groups, BN254_G2_COMPRESSED_BYTES)?;
    if !check {
        return Some((slots, selected, None));
    }
    let _s = prof::span("dec.fold.plan");
    let coeffs: Vec<[u64; 4]> = random_coefficients(groups * selected)
        .map(|r| [r as u64, (r >> 64) as u64, 0, 0])
        .collect();
    Some((slots, selected, Some(coeffs)))
}

/// What the device returned for a G2 launch: the row sums and the subgroup check's random
/// linear combination (see [`crate::gpu::cuda_fold_g2`]), and the check's bucket layout.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
type G2Folded = (Option<G2DeviceSums>, Option<DeviceMsmPlan>);
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
type G2DeviceSums = (
    Vec<Option<G2Projective>>,
    Option<PlannedMsm<ark_bn254::g2::Config>>,
);

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn gather_koshelev_g1_triples(
    raw: &[u8],
    bits: &[Fr],
    groups: usize,
) -> Option<(Vec<u64>, Vec<u32>, usize)> {
    let total_triples = bits.len() / 3;
    let active: Vec<(usize, u32)> = (0..total_triples)
        .filter_map(|t| {
            let b = t * 3;
            let m = u32::from(!bits[b].is_zero())
                | (u32::from(!bits[b + 1].is_zero()) << 1)
                | (u32::from(!bits[b + 2].is_zero()) << 2);
            (m != 0).then_some((t, m))
        })
        .collect();
    if active.is_empty() || groups * active.len() * 3 < DEVICE_FOLD_MIN_PTS {
        return None;
    }
    let _s = prof::span("dec.fold.gather");
    let n_active = active.len();
    let row_bytes = bits.len() * BN254_G1_COMPRESSED_BYTES;
    let mut recs = vec![0u64; groups * n_active * 12];
    let mut masks = vec![0u32; groups * n_active];
    recs.par_chunks_mut(n_active * 12)
        .zip(masks.par_chunks_mut(n_active))
        .zip(raw.par_chunks(row_bytes))
        .for_each(|((dst_r, dst_m), row)| {
            for ((dst, m_out), &(t, m)) in dst_r
                .chunks_exact_mut(12)
                .zip(dst_m.iter_mut())
                .zip(&active)
            {
                let rec = &row[t * 96..(t + 1) * 96];
                for (w, bytes) in dst.iter_mut().zip(rec.as_chunks::<8>().0) {
                    *w = u64::from_le_bytes(*bytes);
                }
                *m_out = m;
            }
        });
    Some((recs, masks, n_active))
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn fold_g1_koshelev_groups_device(
    ctx: &crate::gpu::GpuContext,
    prepared: Option<(Vec<u64>, Vec<u32>, usize)>,
    groups: usize,
) -> Option<Vec<Option<G1Projective>>> {
    prepared.and_then(|(recs, masks, n_active)| {
        let _s = prof::span("dec.fold.device");
        crate::gpu::cuda_fold_g1_koshelev(ctx, &recs, &masks, groups, n_active)
    })
}

#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn finish_g1_koshelev_fold(
    device: Option<Vec<Option<G1Projective>>>,
    raw: &[u8],
    bits: &[Fr],
    groups: usize,
) -> Result<Vec<G1Projective>> {
    let row_bytes = bits.len() * BN254_G1_COMPRESSED_BYTES;
    let tail_start = (bits.len() / 3) * 3;
    let tail_byte_off = tail_start * BN254_G1_COMPRESSED_BYTES;
    debug_assert_eq!(raw.len(), groups * row_bytes);
    let valid = device.as_ref().filter(|sums| sums.len() == groups);
    (0..groups)
        .map(|g| {
            let row = &raw[g * row_bytes..(g + 1) * row_bytes];
            if let Some(mut sum) = valid.and_then(|sums| sums[g]) {
                for (j, bit) in bits[tail_start..].iter().enumerate() {
                    if !bit.is_zero() {
                        let off = tail_byte_off + j * BN254_G1_COMPRESSED_BYTES;
                        sum += decode_g1(&row[off..off + BN254_G1_COMPRESSED_BYTES])?;
                    }
                }
                Ok(sum)
            } else {
                let mut cur = row;
                let mut buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G1_COMPRESSED_BYTES];
                fold_g1_row_koshelev(&mut cur, bits, &mut buf)
            }
        })
        .collect()
}

/// Folds `groups` G2 rows on the device as [`fold_g1_groups_device`] does. With a subgroup
/// check planned, the device also runs its random linear combination over the points while
/// it holds them.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn fold_g2_groups_device(
    ctx: &crate::gpu::GpuContext,
    planned: Option<G2FoldPlan>,
    groups: usize,
    koshelev: bool,
) -> Option<G2Folded> {
    let (slots, selected, coeffs) = planned?;
    let _s = prof::span("dec.fold.device");
    let mut plan = None;
    let msm = coeffs.as_ref().map(|coeffs| {
        let (c, n_win) = DeviceMsmPlan::window(coeffs.len(), 128);
        let plan = &mut plan;
        let layout: crate::gpu::MsmLayout<'_> = Box::new(move |counts: &[u32]| {
            let p = DeviceMsmPlan::from_counts(c, n_win, counts)?;
            let out = (p.seg_starts.clone(), p.bucket_segs.clone());
            *plan = Some(p);
            Some(out)
        });
        (&coeffs[..], (1, c as u32, n_win as u32), layout)
    });
    let folded = crate::gpu::cuda_fold_g2_as(ctx, &slots, groups, selected, koshelev, msm)
        .map(|(sums, msm)| (sums, msm.map(PlannedMsm::from)));
    Some((folded, plan))
}

/// The sums of `groups` G2 rows held in `raw` from what [`fold_g2_groups_device`] returned
/// for them, with the device's bucket sums added to `checker`. Unless the device vouches for
/// the whole batch, the CPU folds it, and records it for the check unless
/// `skip_subgroup_check` is set.
#[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
fn finish_g2_fold(
    folded: Option<G2Folded>,
    raw: &[u8],
    bits: &[Fr],
    groups: usize,
    checker: &mut G2SubgroupChecker,
    skip_subgroup_check: bool,
    koshelev: bool,
) -> Result<Vec<G2Projective>> {
    let row_bytes = bits.len() * BN254_G2_COMPRESSED_BYTES;
    debug_assert_eq!(raw.len(), groups * row_bytes);
    if let Some((Some((sums, msm)), plan)) = folded
        && sums.len() == groups
        && let Some(sums) = sums.into_iter().collect::<Option<Vec<_>>>()
    {
        match (plan, msm) {
            (None, _) if skip_subgroup_check => return Ok(sums),
            (Some(plan), Some(PlannedMsm::Windows(w))) if w.len() == plan.n_win => {
                checker.add_combination(horner_windows(plan.c, &w));
                return Ok(sums);
            }
            (Some(plan), Some(PlannedMsm::Segments(segs, _))) if segs.len() == plan.segments() => {
                if let Some(segs) = segs.into_iter().collect::<Option<Vec<_>>>() {
                    let _s = prof::span("dec.fold.combine");
                    checker.add_combination(plan.combine(|sg| segs[sg]));
                    return Ok(sums);
                }
            }
            _ => {}
        }
    }
    if koshelev {
        let mut buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G2_COMPRESSED_BYTES];
        return (0..groups)
            .map(|g| {
                let mut cur = &raw[g * row_bytes..(g + 1) * row_bytes];
                fold_g2_row(&mut cur, bits, &mut buf, checker, skip_subgroup_check, true)
            })
            .collect();
    }
    (0..groups)
        .map(|g| {
            fold_checked_slots(
                &raw[g * row_bytes..(g + 1) * row_bytes],
                bits,
                BN254_G2_COMPRESSED_BYTES,
                decode_g2,
                |points| {
                    if !skip_subgroup_check {
                        checker.record_slice(points);
                    }
                },
            )
        })
        .collect()
}

// `x` must be Boolean, as for `fold_g1_row`. Record and sum each selected point in wire order.
fn fold_checked_row<P: SWCurveConfig>(
    r: &mut impl Read,
    x: &[P::ScalarField],
    chunk_buf: &mut [u8],
    point_bytes: usize,
    decode: impl Fn(&[u8]) -> Result<Affine<P>> + Sync,
    mut record: impl FnMut(&[Affine<P>]),
) -> Result<Projective<P>> {
    debug_assert!(x.iter().all(|bit| bit.is_zero() || bit.is_one()));
    let mut acc = Projective::<P>::zero();
    for bits in x.chunks(DEC_ROW_FOLD_CHUNK_PTS) {
        let raw = &mut chunk_buf[..bits.len() * point_bytes];
        r.read_exact(raw)
            .map_err(|e| PraxisError::DecryptionError(format!("read failed: {e}")))?;
        acc += fold_checked_slots(raw, bits, point_bytes, &decode, &mut record)?;
    }
    Ok(acc)
}

fn deser_g2_chunk_mode(raw: &[u8], koshelev: bool) -> Result<Vec<G2Affine>> {
    if koshelev {
        #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
        if raw.len() >= 1024 * BN254_G2_COMPRESSED_BYTES
            && let Some(ctx) = crate::gpu::GpuContext::global()
        {
            let _s = prof::span("dec.decode.device");
            let words: Vec<u64> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect();
            if let Some(opts) = crate::gpu::cuda_decompress_koshelev_g2(ctx, &words)
                && opts.len() == raw.len() / BN254_G2_COMPRESSED_BYTES
            {
                return opts
                    .into_iter()
                    .enumerate()
                    .map(|(i, opt)| match opt {
                        Some(pt) => Ok(pt),
                        None => crate::koshelev::decompress_g2(&raw[i * 64..(i + 1) * 64], true)
                            .map(|mut v| v.pop().expect("one point"))
                            .map_err(|e| {
                                PraxisError::DecryptionError(format!("invalid Koshelev G2: {e}"))
                            }),
                    })
                    .collect();
            }
        }
        crate::koshelev::decompress_g2(raw, true)
            .map_err(|e| PraxisError::DecryptionError(format!("invalid Koshelev G2: {e}")))
    } else {
        deser_g2_chunk_unchecked(raw)
    }
}

/// Sum of the slots of `raw` that `bits` selects, each decoded and recorded in wire order.
fn fold_checked_slots<P: SWCurveConfig>(
    raw: &[u8],
    bits: &[P::ScalarField],
    point_bytes: usize,
    decode: impl Fn(&[u8]) -> Result<Affine<P>> + Sync,
    mut record: impl FnMut(&[Affine<P>]),
) -> Result<Projective<P>> {
    if bits.len() < PAR_FOLD_THRESHOLD {
        let mut acc = Projective::<P>::zero();
        for (slot, bit) in raw.chunks_exact(point_bytes).zip(bits) {
            if !bit.is_zero() {
                let point = decode(slot)?;
                record(std::slice::from_ref(&point));
                acc += point;
            }
        }
        return Ok(acc);
    }
    let points: Vec<_> = raw
        .par_chunks_exact(point_bytes)
        .zip(bits)
        .filter_map(|(slot, bit)| (!bit.is_zero()).then(|| decode(slot)))
        .collect::<Result<_>>()?;
    record(&points);
    Ok(points.par_iter().sum())
}

fn fold_g2_row<R: Read>(
    r: &mut R,
    x: &[Fr],
    chunk_buf: &mut [u8],
    checker: &mut G2SubgroupChecker,
    skip_subgroup_check: bool,
    koshelev: bool,
) -> Result<G2Projective> {
    if koshelev {
        debug_assert!(x.iter().all(|bit| bit.is_zero() || bit.is_one()));
        let mut acc = G2Projective::zero();
        for bits in x.chunks(DEC_ROW_FOLD_CHUNK_PTS) {
            let raw = &mut chunk_buf[..bits.len() * BN254_G2_COMPRESSED_BYTES];
            r.read_exact(raw)
                .map_err(|e| PraxisError::DecryptionError(format!("read failed: {e}")))?;
            let mut selected = Vec::with_capacity(bits.len() * BN254_G2_COMPRESSED_BYTES);
            for (slot, bit) in raw.chunks_exact(BN254_G2_COMPRESSED_BYTES).zip(bits) {
                if !bit.is_zero() {
                    selected.extend_from_slice(slot);
                }
            }
            if !selected.is_empty() {
                let pts = crate::koshelev::decompress_g2(&selected, true).map_err(|e| {
                    PraxisError::DecryptionError(format!("invalid Koshelev G2: {e}"))
                })?;
                if !skip_subgroup_check {
                    checker.record_slice(&pts);
                }
                acc += pts.par_iter().sum::<G2Projective>();
            }
        }
        return Ok(acc);
    }

    // Metal decompresses a row's points; a CUDA device folds whole rows in `fold_g2_rows`.
    #[cfg(all(feature = "gpu", target_os = "macos"))]
    if x.len() >= PAR_FOLD_THRESHOLD
        && let Some(ctx) = crate::gpu::GpuContext::global()
    {
        debug_assert!(x.iter().all(|bit| bit.is_zero() || bit.is_one()));
        let backend = crate::gpu::GpuBackend::Device(ctx.clone());
        let mut acc = G2Projective::zero();
        for bits in x.chunks(DEC_ROW_FOLD_CHUNK_PTS) {
            let raw = &mut chunk_buf[..bits.len() * BN254_G2_COMPRESSED_BYTES];
            r.read_exact(raw)
                .map_err(|e| PraxisError::DecryptionError(format!("read failed: {e}")))?;
            let mut selected = Vec::with_capacity(bits.len() * BN254_G2_COMPRESSED_BYTES);
            for (slot, bit) in raw.chunks_exact(BN254_G2_COMPRESSED_BYTES).zip(bits) {
                if !bit.is_zero() {
                    selected.extend_from_slice(slot);
                }
            }
            if !selected.is_empty() {
                let pts = crate::gpu::batch_decompress_g2(&backend, &selected)
                    .map_err(|e| PraxisError::DecryptionError(format!("invalid G2 point: {e}")))?;
                if !skip_subgroup_check {
                    checker.record_slice(&pts);
                }
                acc += pts.par_iter().sum::<G2Projective>();
            }
        }
        return Ok(acc);
    }

    fold_checked_row(
        r,
        x,
        chunk_buf,
        BN254_G2_COMPRESSED_BYTES,
        decode_g2,
        |points| {
            if !skip_subgroup_check {
                checker.record_slice(points);
            }
        },
    )
}

struct RowBase<F> {
    values: Box<[F]>,
    total: F,
}

fn l2_row_base<F: PrimeField>(
    coins: &Coins<F>,
    a_tau: &[F],
    columns: usize,
    sum_y: F,
) -> RowBase<F> {
    let values: Vec<F> = coins.y[..columns]
        .par_iter()
        .zip(&a_tau[..columns])
        .with_min_len(PAR_FILL_THRESHOLD)
        .map(|(&y, &a)| coins.s.om12 * y + coins.s.om22 * a)
        .collect();
    let total = coins.s.om12 * sum_y + coins.s.om22 * a_tau.iter().copied().sum::<F>();
    RowBase {
        values: values.into_boxed_slice(),
        total,
    }
}

/// The three form evaluations the G2 row bases are built from. They depend on the seed and
/// on the coins `beta` and `u` only.
fn eval_g2_masks<F: PrimeField, H: FormOracle<F> + ?Sized>(
    p: &Params,
    form_oracle: &H,
    seed: &Seed,
    beta: F,
    u: F,
) -> Result<[Vec<F>; 3]> {
    let _s = prof::span("enc.g2_prep.eval_lam_batch");
    form_oracle
        .eval_lam_batch(p, seed, &[-u, -beta * u, beta.pow([(p.m - 1) as u64]) * u])
        .try_into()
        .map_err(|_| PraxisError::EncryptionError("expected three form evaluations".into()))
}

fn prepare_g2_row_bases<F: PrimeField>(
    pp: &SparsePublicParams<F>,
    qap: &mut QapTauEval<F>,
    mut masks: [Vec<F>; 3],
    coins: &Coins<F>,
    columns: usize,
) -> Result<[RowBase<F>; 5]> {
    let p = &pp.params;
    let s = &coins.s;
    let _s_prep = prof::span("enc.g2_prep.masks");
    for mask in &mut masks {
        if mask.len() < coins.y.len() {
            return Err(PraxisError::EncryptionError(
                "form evaluation is shorter than the witness domain".into(),
            ));
        }
        mask.truncate(coins.y.len());
    }

    // After G1, the two QAP vectors and three form vectors can hold the five G2 row bases.
    let mut r_plus_a = std::mem::take(&mut qap.a_tau);
    let mut b_minus_y = std::mem::take(&mut qap.b_tau);
    for (a, r) in r_plus_a.iter_mut().zip(coins.search.r_int_iter(p)) {
        *a += i128_to_field::<F>(r);
    }
    b_minus_y
        .par_iter_mut()
        .zip(&coins.y)
        .with_min_len(PAR_FILL_THRESHOLD)
        .for_each(|(b, &y)| *b -= y);

    let [mut mask_v, mut mask_eo1, mut mask_eo2] = masks;
    (&mut mask_v, &mut mask_eo1, &mut mask_eo2)
        .into_par_iter()
        .with_min_len(PAR_FILL_THRESHOLD)
        .for_each(|(v, e1, e2)| {
            let (neg_u, bprime_u, betam1_u) = (*v, *e1, *e2);
            *v = s.c3 * bprime_u - s.c1 * betam1_u;
            *e1 = s.c1 * neg_u + s.c2 * bprime_u;
            *e2 = s.c2 * betam1_u + s.c3 * neg_u;
        });

    Ok(
        [r_plus_a, b_minus_y, mask_v, mask_eo1, mask_eo2].map(|mut values| {
            // Compact row totals still cover all columns.
            let total = values.iter().copied().sum();
            values.truncate(columns);
            RowBase {
                values: values.into_boxed_slice(),
                total,
            }
        }),
    )
}

/// True streaming BN254 encryption directly to any `Write` sink using `SparsePublicParams`
/// and `rayon` row-level parallelism — produces the exact byte-for-byte canonical `ZCPX`
/// stream without holding the full ciphertext in RAM or materializing dense QAP polynomials.
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn encrypt_streaming_bn254_with_coins<W: Write, H: FormOracle, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins,
) -> Result<Header> {
    encrypt_bn254_rows(
        w,
        pp,
        form_oracle,
        kdf,
        msg,
        (seed, coins),
        Bn254Rows::Full,
        MemoryPreset::ENCRYPT_DEFAULT,
    )
}

/// Deterministic raw ZCPX v3 encryption with explicit randomness. For fixed coins, the
/// body is the corresponding v1 body with publicly unused column suffixes deleted.
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn encrypt_streaming_bn254_compact_with_coins<W: Write, H: FormOracle, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins,
) -> Result<Header> {
    let rows = Bn254Rows::compact(&pp.params, &pp.relation)?;
    encrypt_bn254_rows(
        w,
        pp,
        form_oracle,
        kdf,
        msg,
        (seed, coins),
        rows,
        MemoryPreset::ENCRYPT_DEFAULT,
    )
}

/// Deterministic raw ZCPX v5 encryption with explicit randomness: compact column projection
/// plus Koshelev 96-byte 3-point `G1` batch compression (exact same byte length as v3).
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn encrypt_streaming_bn254_koshelev_with_coins<W: Write, H: FormOracle, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins,
) -> Result<Header> {
    let rows = Bn254Rows::koshelev(&pp.params, &pp.relation)?;
    encrypt_bn254_rows(
        w,
        pp,
        form_oracle,
        kdf,
        msg,
        (seed, coins),
        rows,
        MemoryPreset::ENCRYPT_DEFAULT,
    )
}

// `memory` sizes the fixed-base tables; the bytes written do not depend on it.
#[allow(clippy::too_many_arguments)]
fn encrypt_bn254_rows<W: Write, H: FormOracle, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    randomness: (Seed, &Coins),
    rows: Bn254Rows,
    memory: MemoryPreset,
) -> Result<Header> {
    let (seed, coins) = randomness;
    let p = &pp.params;
    p.validate_bounds()?;
    coins.check_valid_sparse(pp)?;
    let wire_cols = rows.columns(p);

    // 1. Sparse QAP evaluation at tau in O(D + nnz(S))
    let mut qap_ev = prof::time("enc.qap_eval_at_tau", || {
        pp.qap.eval_at_tau(p, &pp.relation, coins.s.tau)
    })?;

    // 2. Compute kappa, gT, header, and write framing header first
    let s_hdr = prof::span("enc.header_kappa_gt");
    let key_cell = Cell {
        k1: 0,
        leg: Leg {
            kind: LegKind::E,
            k2: 0,
        },
    };
    let kappa = gamma_cell_raw(p, pp.beta, coins, key_cell) * qap_ev.l_rho_tau;
    let gt = Bn254Groups::enc_t(coins.s.alpha * kappa);
    let key_gt = Bn254Groups::enc_t(kappa);
    let cm = kdf.mask_msg::<Bn254Groups>(&key_gt, msg);
    let header = Header { seed, cm };

    rows.write_header(w, p, &header)?;
    drop(s_hdr);

    // 3. Stream G1. The form evaluations for G2 depend only on the seed and the coins; while
    // a device encodes G1 the host has cores to spare, so an oracle that threads can share
    // evaluates them meanwhile. It does so on a pool of its own: on the stream's pool, the
    // stream's short jobs would queue behind the evaluation.
    let koshelev = rows.is_koshelev();
    let (g1_done, early_masks) = std::thread::scope(|sc| {
        let early = can_overlap_device_work()
            .then(|| form_oracle.as_sync())
            .flatten()
            .map(|oracle| {
                let (beta, u) = (pp.beta, coins.s.u);
                sc.spawn(move || on_side_pool(|| eval_g2_masks(p, oracle, &seed, beta, u)))
            });
        let g1_done = stream_bn254_g1(w, pp, coins, &qap_ev.a_tau, wire_cols, memory, koshelev);
        let early = early.map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        (g1_done, early)
    });
    g1_done?;

    // 4. Precompute shared G2 scalar ingredients and stream Plain then Alpha sector
    let u = coins.s.u;
    let b_prime = -pp.beta;
    let masks = match early_masks {
        Some(masks) => masks?,
        None => eval_g2_masks(p, form_oracle, &seed, pp.beta, u)?,
    };
    let [r_plus_a, b_minus_y, mask_v, mask_eo1, mask_eo2] =
        prepare_g2_row_bases(pp, &mut qap_ev, masks, coins, wire_cols)?;
    let eps_inv = coins.s.eps.inverse().expect("eps != 0");

    let legs = leg_list(p);
    let cells = cell_list(p);
    let om22_inv = coins.s.om22.inverse().expect("om22 != 0");
    let om12_div_om22 = coins.s.om12 * om22_inv;
    let zeta_inv = coins.s.zeta.inverse().expect("zeta != 0");
    let zeta_p_inv = coins.s.zeta_p.inverse().expect("zeta' != 0");
    let zeta4_inv = coins.s.zeta4.inverse().expect("zeta4 != 0");
    let kummer_at_u = u.pow([p.n as u64]) - p.c0_fr();
    let tau_e1 = coins.s.tau.pow([p.e1 as u64]);
    let tau_u_e1p = coins.s.tau.pow([(p.u * p.e1p) as u64]);

    let s_g2 = prof::span("enc.g2");
    let mut g2_writer = G2BatchWriter::with_koshelev(w, memory, koshelev);
    for sector_scale in [Fr::one(), coins.s.alpha] {
        // R1 rows
        let s_ph = prof::span("enc.g2.R1");
        let mut tot_r1 = Vec::with_capacity(legs.len());
        let mut tot_r2 = Vec::with_capacity(legs.len());
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let x_exp = leg.exp(p) as u64;
            let ux = u.pow([x_exp]);
            let bp_ux = (b_prime * u).pow([x_exp]);
            let s_a = sector_scale * lscale;
            let s_b = -(s_a * om12_div_om22);
            let s_m1 = sector_scale * ux;
            match leg.kind {
                LegKind::V => {
                    tot_r1.push(s_a * r_plus_a.total + s_b * b_minus_y.total + s_m1 * mask_v.total);
                    g2_writer.push_r1_v_row(
                        s_a,
                        s_b,
                        s_m1,
                        &r_plus_a.values,
                        &b_minus_y.values,
                        &mask_v.values,
                    )?;
                }
                LegKind::E | LegKind::O => {
                    let s_m2 = -(sector_scale * eps_inv * bp_ux);
                    tot_r1.push(
                        s_a * r_plus_a.total
                            + s_b * b_minus_y.total
                            + s_m1 * mask_eo1.total
                            + s_m2 * mask_eo2.total,
                    );
                    g2_writer.push_r1_eo_row(
                        s_a,
                        s_b,
                        s_m1,
                        s_m2,
                        &r_plus_a.values,
                        &b_minus_y.values,
                        &mask_eo1.values,
                        &mask_eo2.values,
                    )?;
                }
            }
        }
        drop(s_ph);
        // R2 rows
        let s_ph = prof::span("enc.g2.R2");
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let s_r2 = sector_scale * lscale * om22_inv;
            tot_r2.push(s_r2 * b_minus_y.total);
            g2_writer.push_scaled(s_r2, &b_minus_y.values)?;
        }
        g2_writer.extend_from_slice(&tot_r1)?;
        g2_writer.extend_from_slice(&tot_r2)?;
        drop(s_ph);

        // QB
        let s_ph = prof::span("enc.g2.QB");
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z_cell(cell.is_key_cell()) * zeta_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.mq {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_e1;
            }
        }
        drop(s_ph);

        // RB
        let s_ph = prof::span("enc.g2.RB");
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z0_tau * zeta_p_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.wr {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_u_e1p;
            }
        }
        drop(s_ph);

        // SC
        for &leg in &legs {
            g2_writer.push(sector_scale * leg_scale_raw(p, coins, leg))?;
        }

        // GB
        let s_ph = prof::span("enc.g2.GB_GM");
        for cross in CrossIdx::ALL {
            let base = sector_scale * coins.s.pi * cross_val(coins, cross) * zeta4_inv;
            let mut u_pow = Fr::one();
            for _ in 0..(2 * p.n - 1) {
                g2_writer.push(base * u_pow)?;
                u_pow *= u;
            }
        }

        // GM
        for tie in TieIdx::ALL {
            let base = sector_scale * coins.s.pi * c_tie(coins, tie) * kummer_at_u * zeta4_inv;
            let mut u_pow = Fr::one();
            for _ in 0..(p.n - 1) {
                g2_writer.push(base * u_pow)?;
                u_pow *= u;
            }
        }
        drop(s_ph);
    }
    g2_writer.flush()?;
    drop(g2_writer);
    drop(s_g2);

    // 5. Write gT
    gt.0.serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(header)
}

/// A device leaves cores free for form evaluation. Inside a Rayon worker the
/// caller owns the thread budget, so keep that work inline on the same pool.
fn can_overlap_device_work() -> bool {
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    {
        rayon::current_thread_index().is_none() && crate::gpu::GpuContext::global().is_some()
    }
    #[cfg(not(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos"))))]
    {
        false
    }
}

/// Threads for work that runs beside a device-encoded stream: a quarter of the stream's, which
/// leaves the stream the cores it needs to keep the device fed, but no fewer than four, so
/// that on a host with few cores the side work is not what the stream ends up waiting for.
fn side_pool_threads() -> usize {
    let threads = rayon::current_num_threads();
    (threads / 4).max(4).min(threads)
}

/// Runs `f` on a pool of [`side_pool_threads`] of its own: on the stream's pool, the
/// stream's short jobs would queue behind it.
fn on_side_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    match rayon::ThreadPoolBuilder::new()
        .num_threads(side_pool_threads())
        .build()
    {
        Ok(pool) => pool.install(f),
        Err(_) => f(),
    }
}

/// The G1 part of a BN254 ciphertext in exact `g1Order`: L1, L2, totL1, totL2, QP, RP, GY.
/// `koshelev` writes each section as ZCPX v5 triples.
fn stream_bn254_g1<W: Write>(
    w: &mut W,
    pp: &SparsePublicParams,
    coins: &Coins,
    a_tau: &[Fr],
    wire_cols: usize,
    memory: MemoryPreset,
    koshelev: bool,
) -> Result<()> {
    let p = &pp.params;
    let n_cols = p.n_vars + 1;
    let s_g1 = prof::span("enc.g1");
    let s_ph = prof::span("enc.g1.L1");
    let mut g1_writer = G1BatchWriter::with_koshelev(w, memory, koshelev);
    let y_slice = &coins.y[..n_cols];
    let sum_y: Fr = y_slice.iter().copied().sum();
    let mut tot_l1_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l1_exps.push(pk1 * sum_y);
        g1_writer.push_scaled(pk1, &y_slice[..wire_cols])?;
        if koshelev {
            g1_writer.finish_section()?;
        }
    }
    drop(s_ph);

    let s_ph = prof::span("enc.g1.L2");
    let l2_base = l2_row_base(coins, a_tau, wire_cols, sum_y);
    let mut tot_l2_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l2_exps.push(pk1 * l2_base.total);
        g1_writer.push_scaled(pk1, &l2_base.values)?;
        if koshelev {
            g1_writer.finish_section()?;
        }
    }
    drop(l2_base);

    g1_writer.extend_from_slice(&tot_l1_exps)?;
    g1_writer.extend_from_slice(&tot_l2_exps)?;
    if koshelev {
        g1_writer.finish_section()?;
    }
    drop(s_ph);

    let s_ph = prof::span("enc.g1.QP");
    let mut tau_pow = Fr::one();
    for _ in 0..p.e1 {
        g1_writer.push(coins.s.zeta * tau_pow)?;
        tau_pow *= coins.s.tau;
    }
    if koshelev {
        g1_writer.finish_section()?;
    }
    drop(s_ph);

    let s_ph = prof::span("enc.g1.RP");
    tau_pow = Fr::one();
    for s in 0..(p.u * p.e1p) {
        if s % p.u != 0 {
            g1_writer.push(coins.s.zeta_p * tau_pow)?;
        }
        tau_pow *= coins.s.tau;
    }
    if koshelev {
        g1_writer.finish_section()?;
    }
    drop(s_ph);

    let s_ph = prof::span("enc.g1.GY");
    g1_writer.push_scaled(coins.s.zeta4, &y_slice[..wire_cols])?;
    g1_writer.flush()?;
    drop(g1_writer);
    drop(s_ph);
    drop(s_g1);
    Ok(())
}

/// Randomized streaming BN254 encryption directly to a `Write` sink.
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn encrypt_streaming_bn254<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    encrypt_streaming_bn254_with_memory(
        w,
        pp,
        form_oracle,
        kdf,
        msg,
        rng,
        MemoryPreset::ENCRYPT_DEFAULT,
    )
}

/// [`encrypt_streaming_bn254`] with an explicit [`MemoryPreset`] for the fixed-base tables.
/// The ciphertext bytes do not depend on the preset.
pub fn encrypt_streaming_bn254_with_memory<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
    memory: MemoryPreset,
) -> Result<Header> {
    encrypt_bn254_randomized(w, pp, form_oracle, kdf, msg, rng, Bn254Rows::Full, memory)
}

/// Randomized ZCPX v3 encryption for a BN254 relation, preserving full-size cryptographic
/// parameters while omitting unused trailing columns. This format requires the v3 reader.
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn encrypt_streaming_bn254_compact<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    encrypt_streaming_bn254_compact_with_memory(
        w,
        pp,
        form_oracle,
        kdf,
        msg,
        rng,
        MemoryPreset::ENCRYPT_DEFAULT,
    )
}

/// Randomized ZCPX v5 encryption for a BN254 relation: compact column projection plus
/// Koshelev 96-byte 3-point `G1` batch compression (exact same byte length as v3).
/// Large CPU batches retain [`MemoryPreset::ENCRYPT_DEFAULT`] tables until process exit.
pub fn encrypt_streaming_bn254_koshelev<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    encrypt_streaming_bn254_koshelev_with_memory(
        w,
        pp,
        form_oracle,
        kdf,
        msg,
        rng,
        MemoryPreset::ENCRYPT_DEFAULT,
    )
}

/// [`encrypt_streaming_bn254_koshelev`] with an explicit [`MemoryPreset`] for the fixed-base
/// tables. The ciphertext bytes do not depend on the preset.
pub fn encrypt_streaming_bn254_koshelev_with_memory<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
    memory: MemoryPreset,
) -> Result<Header> {
    let rows = Bn254Rows::koshelev(&pp.params, &pp.relation)?;
    encrypt_bn254_randomized(w, pp, form_oracle, kdf, msg, rng, rows, memory)
}

/// [`encrypt_streaming_bn254_compact`] with an explicit [`MemoryPreset`] for the fixed-base
/// tables. The ciphertext bytes do not depend on the preset.
pub fn encrypt_streaming_bn254_compact_with_memory<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
    memory: MemoryPreset,
) -> Result<Header> {
    let rows = Bn254Rows::compact(&pp.params, &pp.relation)?;
    encrypt_bn254_randomized(w, pp, form_oracle, kdf, msg, rng, rows, memory)
}

#[allow(clippy::too_many_arguments)]
fn encrypt_bn254_randomized<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
    rows: Bn254Rows,
    memory: MemoryPreset,
) -> Result<Header> {
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let coins = Coins::sample_valid_sparse(pp, rng);
    encrypt_bn254_rows(w, pp, form_oracle, kdf, msg, (seed, &coins), rows, memory)
}

/// Options controlling optional fast-paths during streaming BN254 decryption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecryptOptions {
    /// Skip batched `G2` prime-order subgroup validation. Only safe when the ciphertext is
    /// known to be honestly generated (e.g., verified via `zk-PoCE` / trusted benchmark).
    pub skip_g2_subgroup_check: bool,
    /// When the witness has more ones than zeros on a full-width stream, fold the `0`-bit
    /// positions and subtract from the published `totL1`/`totL2`/`totR1`/`totR2` totals,
    /// capping row decompression at <= 50% of columns.
    pub use_complement_sums: bool,
    /// Memory the final discrete-log search may use. `Medium` and `High` let it allocate a
    /// lookup table of up to [`MemoryPreset::decrypt_table_cap_bytes`];
    /// [`crate::search::dlog_table_max_bytes`] gives the most it will use, and the table is
    /// freed before decryption returns. Whichever search runs, the discrete logarithm it
    /// returns is verified, so presets never recover different messages; see
    /// [`crate::search::find_t_auto_windowed_with_table`] for how the searches differ.
    pub memory: MemoryPreset,
}

impl Default for DecryptOptions {
    fn default() -> Self {
        Self {
            skip_g2_subgroup_check: false,
            use_complement_sums: false,
            memory: MemoryPreset::DECRYPT_DEFAULT,
        }
    }
}

impl DecryptOptions {
    /// Fast-path profile for honestly generated / `zk-PoCE`-verified ciphertexts
    /// (matches Section 7.2 of the Praxis paper).
    pub const fn fast_honest() -> Self {
        Self {
            skip_g2_subgroup_check: true,
            use_complement_sums: true,
            memory: MemoryPreset::DECRYPT_DEFAULT,
        }
    }
}

/// True constant-memory streaming BN254 decryption directly from any `Read` source.
///
/// Folds every `G1` and `G2` ciphertext block on the fly into witness projections and
/// uses the `2*K1 + 2*Mq + Wr + 1` pairing factoring (418 pairings per sector at full
/// 100-bit `Params.main`, keeping RAM in the tens of megabytes even for 7.88 GiB streams).
pub fn decrypt_streaming_bn254<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
) -> Result<Option<Msg>> {
    decrypt_bn254_rows(
        r,
        pp,
        form_oracle,
        kdf,
        x,
        Bn254Rows::Full,
        DecryptOptions::default(),
    )
}

/// Streaming BN254 ZCPX v1 decryption with explicit `DecryptOptions`.
pub fn decrypt_streaming_bn254_with_options<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
    options: DecryptOptions,
) -> Result<Option<Msg>> {
    decrypt_bn254_rows(r, pp, form_oracle, kdf, x, Bn254Rows::Full, options)
}

/// Open a raw ZCPX v3 stream. Supply the full-length witness accepted by the original
/// relation. Unreferenced trailing Boolean bits are canonically set to zero for the QAP,
/// forms and search as well as the row dot products. All point checks used by v1 apply.
pub fn decrypt_streaming_bn254_compact<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
) -> Result<Option<Msg>> {
    let rows = Bn254Rows::compact(&pp.params, &pp.relation)?;
    decrypt_bn254_rows(r, pp, form_oracle, kdf, x, rows, DecryptOptions::default())
}

/// Streaming BN254 ZCPX v3 decryption with explicit `DecryptOptions`.
pub fn decrypt_streaming_bn254_compact_with_options<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
    options: DecryptOptions,
) -> Result<Option<Msg>> {
    let rows = Bn254Rows::compact(&pp.params, &pp.relation)?;
    decrypt_bn254_rows(r, pp, form_oracle, kdf, x, rows, options)
}

/// Open a raw ZCPX v5 stream (compact columns + Koshelev 3-point `G1` batch records).
pub fn decrypt_streaming_bn254_koshelev<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
) -> Result<Option<Msg>> {
    let rows = Bn254Rows::koshelev(&pp.params, &pp.relation)?;
    decrypt_bn254_rows(r, pp, form_oracle, kdf, x, rows, DecryptOptions::default())
}

/// Streaming BN254 ZCPX v5 decryption with explicit `DecryptOptions`.
pub fn decrypt_streaming_bn254_koshelev_with_options<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
    options: DecryptOptions,
) -> Result<Option<Msg>> {
    let rows = Bn254Rows::koshelev(&pp.params, &pp.relation)?;
    decrypt_bn254_rows(r, pp, form_oracle, kdf, x, rows, options)
}

fn decrypt_bn254_rows<R: Read, H: FormOracle, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    x: &[Fr],
    rows: Bn254Rows,
    options: DecryptOptions,
) -> Result<Option<Msg>> {
    let p = &pp.params;
    p.validate_bounds()?;
    if !prof::time("dec.is_witness", || pp.relation.is_witness(x)) {
        return Err(PraxisError::InvalidWitness(
            "x is not a valid witness for relation".into(),
        ));
    }

    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));
    let Header { seed, cm } = rows.read_header(r, p)?;

    let n_cols = rows.columns(p);
    let mut witness = Cow::Borrowed(x);
    if x[n_cols..].iter().any(|v| !v.is_zero()) {
        witness.to_mut()[n_cols..].fill(Fr::zero());
    }
    let x = witness.as_ref();

    let x_slice = &x[..n_cols];
    let legs = leg_list(p);
    let cells = cell_list(p);
    let mut skip_scratch = [0u8; 4096];
    let mut g1_chunk_buf =
        vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BN254_G1_COMPRESSED_BYTES];

    // ZCPX v5 stores each G1 section as Koshelev triples; chunks then hold whole triples.
    let koshelev = rows.is_koshelev();
    let g1_chunk_pts = if koshelev {
        (DEC_G1_MSM_CHUNK_PTS / 3).max(1) * 3
    } else {
        DEC_G1_MSM_CHUNK_PTS
    };
    let ones_count = x_slice.iter().filter(|v| !v.is_zero()).count();
    let use_complement =
        options.use_complement_sums && n_cols == p.n_vars + 1 && ones_count > n_cols / 2;
    let x_comp: Vec<Fr> = if use_complement {
        x_slice
            .iter()
            .map(|v| if v.is_zero() { Fr::one() } else { Fr::zero() })
            .collect()
    } else {
        Vec::new()
    };
    let fold_bits = if use_complement {
        x_comp.as_slice()
    } else {
        x_slice
    };

    // The quotient only feeds the QP/RP MSMs, whose results are first needed by the pairings.
    // A side thread computes it and then consumes the QP/RP points, which this thread
    // decompresses and hands over in bounded chunks between the L1/L2 folds and the G2 sectors.
    type G1Msms = (Vec<G1Projective>, Vec<G1Projective>, Vec<G1Projective>);
    let scoped = coop::pipeline_scope(|s, pool| -> Result<Option<_>> {
        let g1_chunks = p.e1.div_ceil(DEC_G1_MSM_CHUNK_PTS)
            + ((p.u - 1) * p.e1p).div_ceil(DEC_G1_MSM_CHUNK_PTS);
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<Vec<G1Affine>>(dec_g1_stream_depth(g1_chunks));
        // `Ok(None)` means the stream ended before every QP/RP point arrived.
        let g1_handle = s.spawn(move || -> Result<Option<G1Msms>> {
            let mut quot = coop::compute(pool, move || {
                prof::time("dec.quot", || pp.qap.honest_quot(p, &pp.relation, x))
            })?;
            // QP[a]: accumulate hk_qp[j] and ho_qp[j] (interleaved here), one chunk at a time.
            let mut g1_scalars = Vec::new();
            let mut qp = vec![G1Projective::zero(); 2 * p.mq];
            let mut start = 0usize;
            while start < p.e1 {
                let Ok(pts) = rx.recv() else {
                    return Ok(None);
                };
                let len = pts.len();
                (quot, g1_scalars, qp) = coop::compute(pool, move || {
                    let _s_ph = prof::span("dec.g1.QP_msm");
                    debug_assert!(len > 0 && start + len <= p.e1);
                    msm_g1_accumulate(&pts, &mut qp, &mut g1_scalars, |k, i| {
                        let poly = if k % 2 == 0 { &quot.hk } else { &quot.ho };
                        -poly_coeff(poly, start + i + p.e1 * (k / 2))
                    });
                    (quot, g1_scalars, qp)
                });
                start += len;
            }
            let hk_qp: Vec<G1Projective> = qp.iter().copied().step_by(2).collect();
            let ho_qp: Vec<G1Projective> = qp.iter().copied().skip(1).step_by(2).collect();

            // RP[s] (non-multiples of U): accumulate r_rp[j], one chunk at a time.
            let mut r_rp = vec![G1Projective::zero(); p.wr];
            let mut a_cursor = 0usize;
            let mut remaining_rp = (p.u - 1) * p.e1p;
            let mut a_indices = Vec::with_capacity(remaining_rp.min(DEC_G1_MSM_CHUNK_PTS));
            while remaining_rp > 0 {
                let Ok(pts) = rx.recv() else {
                    return Ok(None);
                };
                let len = pts.len();
                (quot, g1_scalars, r_rp, a_cursor, a_indices) = coop::compute(pool, move || {
                    let _s_ph = prof::span("dec.g1.RP_msm");
                    debug_assert!(len > 0 && len <= remaining_rp);
                    a_indices.clear();
                    for _ in 0..len {
                        while a_cursor.is_multiple_of(p.u) {
                            a_cursor += 1;
                        }
                        a_indices.push(a_cursor);
                        a_cursor += 1;
                    }
                    msm_g1_accumulate(&pts, &mut r_rp, &mut g1_scalars, |j, i| {
                        -poly_coeff(&quot.r, a_indices[i] + p.u * p.e1p * j)
                    });
                    (quot, g1_scalars, r_rp, a_cursor, a_indices)
                });
                remaining_rp -= len;
            }
            Ok(Some((hk_qp, ho_qp, r_rp)))
        });
        // Dropping the sender is what lets the side thread finish when this one stops early.
        let mut tx = Some(tx);
        let mut g1_handle = Some(g1_handle);

        let streamed = catch_unwind(AssertUnwindSafe(|| -> Result<Option<_>> {
            // The witness scalars, or `None` when the key weight is zero.
            let witness_scalars = |oracle: &dyn FormOracle| {
                let _s = prof::span("dec.witness_scalars");
                let weights = prof::time("dec.witness_scalars.honest_weights", || {
                    HonestWeights::compute_streaming(p, pp.beta, oracle, &seed, x)
                });
                if weights.w_key().is_zero() {
                    return None;
                }
                let (_tp, tie_quot) = prof::time("dec.witness_scalars.tie_scalars", || {
                    honest_tie_scalars(p, pp.beta, &weights)
                });
                let cross_scalars = prof::time("dec.witness_scalars.cross_scalars", || {
                    honest_cross_scalars(p, pp.beta, &weights)
                });
                Some((weights, tie_quot, cross_scalars))
            };

            // 1. Stream G1 block using bounded row-fold chunks
            let mut fold_l1_l2 = || -> Result<_> {
                let _s = prof::span("dec.g1.L1_L2_fold");
                // L1 and L2 rows follow each other with the same selection: one pass.
                let mut l1_x =
                    fold_g1_rows_as(r, fold_bits, 2 * p.k1, &mut g1_chunk_buf, koshelev)?;
                let mut l2_x = l1_x.split_off(p.k1);
                if use_complement {
                    let tot_bytes = 2 * p.k1 * BN254_G1_COMPRESSED_BYTES;
                    let mut tot_raw = vec![0u8; tot_bytes];
                    r.read_exact(&mut tot_raw).map_err(io_err)?;
                    let tot_pts = if koshelev {
                        deser_g1_koshelev_chunk(&tot_raw)?
                    } else {
                        deser_g1_chunk(&tot_raw)?
                    };
                    for k1 in 0..p.k1 {
                        l1_x[k1] = G1Projective::from(tot_pts[k1]) - l1_x[k1];
                        l2_x[k1] = G1Projective::from(tot_pts[p.k1 + k1]) - l2_x[k1];
                    }
                } else {
                    skip_exact(r, 2 * p.k1 * BN254_G1_COMPRESSED_BYTES, &mut skip_scratch)?;
                }
                Ok((l1_x, l2_x))
            };
            // While a device folds L1 and L2 the host has cores to spare: an oracle that
            // threads can share computes the witness scalars meanwhile, on a pool of its own.
            // A zero key weight still ends the decryption before any fold error is reported.
            let shared = (!koshelev && can_overlap_device_work())
                .then(|| form_oracle.as_sync())
                .flatten();
            let (scalars, folded) = match shared {
                Some(oracle) => std::thread::scope(|sc| {
                    let early = sc.spawn(|| on_side_pool(|| witness_scalars(oracle)));
                    let folded = fold_l1_l2();
                    let scalars = early
                        .join()
                        .unwrap_or_else(|e| std::panic::resume_unwind(e));
                    (scalars, Some(folded))
                }),
                None => (witness_scalars(form_oracle), None),
            };
            let Some((weights, tie_quot, cross_scalars)) = scalars else {
                return Ok(None);
            };
            let wk = weights.w_key();
            let (l1_x, l2_x) = match folded {
                Some(folded) => folded?,
                None => fold_l1_l2()?,
            };

            // QP then RP: decompress each chunk here, so a malformed point is rejected before
            // any later block is read, and hand it to the MSM thread.
            {
                let rp_pts = (p.u - 1) * p.e1p;
                let mut raw =
                    vec![0u8; p.e1.max(rp_pts).min(g1_chunk_pts) * BN254_G1_COMPRESSED_BYTES];
                for section_pts in [p.e1, rp_pts] {
                    let mut left = section_pts;
                    while left > 0 {
                        let len = left.min(g1_chunk_pts);
                        let raw = &mut raw[..len * BN254_G1_COMPRESSED_BYTES];
                        r.read_exact(raw).map_err(io_err)?;
                        let pts = if koshelev {
                            deser_g1_koshelev_chunk(raw)?
                        } else {
                            deser_g1_chunk(raw)?
                        };
                        if coop::send(tx.as_ref().expect("sender open"), pts).is_err() {
                            // The MSM thread only stops early when the quotient failed.
                            let stopped = coop::join(g1_handle.take().expect("joined once"))
                                .expect("QP/RP MSM thread panicked");
                            return Err(stopped.err().unwrap_or_else(|| {
                                PraxisError::DecryptionError("QP/RP MSM stopped early".into())
                            }));
                        }
                        left -= len;
                    }
                }
            }
            drop(tx.take());

            let gy_x = prof::time("dec.g1.GY_fold", || {
                fold_g1_rows_as(r, x_slice, 1, &mut g1_chunk_buf, koshelev)
            })?[0];
            drop(g1_chunk_buf);

            // 2. Stream Plain then Alpha G2 sectors and evaluate (lam0, psi0), (lam1, psi1)
            let mut g2_chunk_buf =
                vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BN254_G2_COMPRESSED_BYTES];
            let mut g2_checker = G2SubgroupChecker::new();
            let mut g2_raw_buf = Vec::new();
            let mut g2_scalars = Vec::new();

            let skip_g2_sg = options.skip_g2_subgroup_check;
            let mut stream_sector = |r: &mut R| -> Result<(Vec<G2Projective>, Vec<G2Projective>)> {
                let _s_sector = prof::span("dec.g2");
                let s_ph = prof::span("dec.g2.R1_R2_fold");
                // R1 and R2 rows follow each other with the same selection: one pass.
                let mut r1_x = fold_g2_rows(
                    r,
                    fold_bits,
                    2 * legs.len(),
                    &mut g2_chunk_buf,
                    &mut g2_checker,
                    skip_g2_sg,
                    koshelev,
                )?;
                let mut r2_x = r1_x.split_off(legs.len());
                if use_complement {
                    let tot_bytes = 2 * legs.len() * BN254_G2_COMPRESSED_BYTES;
                    g2_raw_buf.resize(tot_bytes, 0);
                    r.read_exact(&mut g2_raw_buf[..tot_bytes]).map_err(io_err)?;
                    let tot_pts = deser_g2_chunk_mode(&g2_raw_buf[..tot_bytes], koshelev)?;
                    if !skip_g2_sg {
                        g2_checker.record_slice(&tot_pts);
                    }
                    for l in 0..legs.len() {
                        r1_x[l] = G2Projective::from(tot_pts[l]) - r1_x[l];
                        r2_x[l] = G2Projective::from(tot_pts[legs.len() + l]) - r2_x[l];
                    }
                } else {
                    skip_exact(
                        r,
                        2 * legs.len() * BN254_G2_COMPRESSED_BYTES,
                        &mut skip_scratch,
                    )?;
                }
                drop(s_ph);

                // Fold QB directly into qb_key[j] and qb_other[j], skipping zero-weight cells
                let s_ph = prof::span("dec.g2.QB_msm");
                let mut qb_key = vec![G2Projective::zero(); p.mq];
                let mut qb_other = vec![G2Projective::zero(); p.mq];
                if !cells.is_empty() {
                    debug_assert!(cells[0].is_key_cell());
                    let key_bytes = p.mq * BN254_G2_COMPRESSED_BYTES;
                    g2_raw_buf.resize(key_bytes, 0);
                    r.read_exact(&mut g2_raw_buf[..key_bytes]).map_err(io_err)?;
                    let key_pts = deser_g2_chunk_mode(&g2_raw_buf[..key_bytes], koshelev)?;
                    if !skip_g2_sg {
                        g2_checker.record_slice(&key_pts);
                    }
                    for (j, &pt) in key_pts.iter().enumerate() {
                        if wk.is_one() {
                            qb_key[j] += &pt;
                        } else {
                            qb_key[j] += G2Projective::from(pt) * wk;
                        }
                    }

                    let cells_per_chunk = (DEC_G2_CHUNK_PTS / p.mq.max(1)).max(1);
                    let mut skip_bytes = 0usize;
                    g2_raw_buf.clear();
                    g2_scalars.clear();
                    let mut qb_msm = G2ColumnMsm::new(p.mq);
                    let flush_qb = |raw: &mut Vec<u8>,
                                    weights_buf: &mut Vec<Fr>,
                                    msm: &mut G2ColumnMsm,
                                    checker: &mut G2SubgroupChecker,
                                    qb_other: &mut [G2Projective]|
                     -> Result<()> {
                        if weights_buf.is_empty() {
                            return Ok(());
                        }
                        let pts = deser_g2_chunk_mode(raw, koshelev)?;
                        if !skip_g2_sg {
                            checker.record_slice(&pts);
                        }
                        msm.add(&pts, weights_buf, qb_other);
                        raw.clear();
                        weights_buf.clear();
                        Ok(())
                    };

                    for &cell in &cells[1..] {
                        let w = cell.weight(p, &weights);
                        if w.is_zero() {
                            skip_bytes += key_bytes;
                        } else {
                            if skip_bytes > 0 {
                                skip_exact(r, skip_bytes, &mut skip_scratch)?;
                                skip_bytes = 0;
                            }
                            let old_len = g2_raw_buf.len();
                            g2_raw_buf.resize(old_len + key_bytes, 0);
                            r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                            g2_scalars.push(w);
                            if g2_scalars.len() == cells_per_chunk {
                                flush_qb(
                                    &mut g2_raw_buf,
                                    &mut g2_scalars,
                                    &mut qb_msm,
                                    &mut g2_checker,
                                    &mut qb_other,
                                )?;
                            }
                        }
                    }
                    flush_qb(
                        &mut g2_raw_buf,
                        &mut g2_scalars,
                        &mut qb_msm,
                        &mut g2_checker,
                        &mut qb_other,
                    )?;
                    qb_msm.finish(&mut qb_other);
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                    }
                }

                drop(s_ph);
                // Fold RB directly into rb_sum[j], skipping zero-weight cells
                let s_ph = prof::span("dec.g2.RB_msm");
                let mut rb_sum = vec![G2Projective::zero(); p.wr];
                {
                    let cell_bytes = p.wr * BN254_G2_COMPRESSED_BYTES;
                    let cells_per_chunk = (DEC_G2_CHUNK_PTS / p.wr.max(1)).max(1);
                    let mut skip_bytes = 0usize;
                    g2_raw_buf.clear();
                    g2_scalars.clear();
                    let mut rb_msm = G2ColumnMsm::new(p.wr);
                    let flush_rb = |raw: &mut Vec<u8>,
                                    weights_buf: &mut Vec<Fr>,
                                    msm: &mut G2ColumnMsm,
                                    checker: &mut G2SubgroupChecker,
                                    rb_sum: &mut [G2Projective]|
                     -> Result<()> {
                        if weights_buf.is_empty() {
                            return Ok(());
                        }
                        let pts = deser_g2_chunk_mode(raw, koshelev)?;
                        if !skip_g2_sg {
                            checker.record_slice(&pts);
                        }
                        msm.add(&pts, weights_buf, rb_sum);
                        raw.clear();
                        weights_buf.clear();
                        Ok(())
                    };

                    for &cell in &cells {
                        let w = cell.weight(p, &weights);
                        if w.is_zero() {
                            skip_bytes += cell_bytes;
                        } else {
                            if skip_bytes > 0 {
                                skip_exact(r, skip_bytes, &mut skip_scratch)?;
                                skip_bytes = 0;
                            }
                            let old_len = g2_raw_buf.len();
                            g2_raw_buf.resize(old_len + cell_bytes, 0);
                            r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                            g2_scalars.push(w);
                            if g2_scalars.len() == cells_per_chunk {
                                flush_rb(
                                    &mut g2_raw_buf,
                                    &mut g2_scalars,
                                    &mut rb_msm,
                                    &mut g2_checker,
                                    &mut rb_sum,
                                )?;
                            }
                        }
                    }
                    flush_rb(
                        &mut g2_raw_buf,
                        &mut g2_scalars,
                        &mut rb_msm,
                        &mut g2_checker,
                        &mut rb_sum,
                    )?;
                    rb_msm.finish(&mut rb_sum);
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                    }
                }

                drop(s_ph);
                // Read SC
                let sc_bytes = legs.len() * BN254_G2_COMPRESSED_BYTES;
                g2_raw_buf.resize(sc_bytes, 0);
                r.read_exact(&mut g2_raw_buf[..sc_bytes]).map_err(io_err)?;
                let sc_aff = deser_g2_chunk_mode(&g2_raw_buf[..sc_bytes], koshelev)?;
                if !skip_g2_sg {
                    g2_checker.record_slice(&sc_aff);
                }

                // Fold GB and GM directly into acc_gy_g2 via bounded chunked MSM, skipping zero scalars
                let s_ph = prof::span("dec.g2.GB_GM_msm");
                let mut acc_gy_g2 = G2Projective::zero();
                {
                    let mut skip_bytes = 0usize;
                    g2_raw_buf.clear();
                    g2_scalars.clear();
                    let mut gb_gm_msm = G2ColumnMsm::new(1);
                    let gb_gm_scalars = cross_scalars
                        .iter()
                        .flat_map(|row| row.iter().take(2 * p.n - 1))
                        .chain(tie_quot.iter().flat_map(|row| row.iter().take(p.n - 1)));
                    for &c in gb_gm_scalars {
                        if c.is_zero() {
                            skip_bytes += BN254_G2_COMPRESSED_BYTES;
                        } else {
                            if skip_bytes > 0 {
                                skip_exact(r, skip_bytes, &mut skip_scratch)?;
                                skip_bytes = 0;
                            }
                            let old_len = g2_raw_buf.len();
                            g2_raw_buf.resize(old_len + BN254_G2_COMPRESSED_BYTES, 0);
                            r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                            g2_scalars.push(-c);
                            if g2_scalars.len() == DEC_G2_CHUNK_PTS {
                                let pts = deser_g2_chunk_mode(&g2_raw_buf, koshelev)?;
                                if !skip_g2_sg {
                                    g2_checker.record_slice(&pts);
                                }
                                gb_gm_msm.add(
                                    &pts,
                                    &g2_scalars,
                                    std::slice::from_mut(&mut acc_gy_g2),
                                );
                                g2_raw_buf.clear();
                                g2_scalars.clear();
                            }
                        }
                    }
                    if !g2_scalars.is_empty() {
                        let pts = deser_g2_chunk_mode(&g2_raw_buf, koshelev)?;
                        if !skip_g2_sg {
                            g2_checker.record_slice(&pts);
                        }
                        gb_gm_msm.add(&pts, &g2_scalars, std::slice::from_mut(&mut acc_gy_g2));
                        g2_raw_buf.clear();
                        g2_scalars.clear();
                    }
                    gb_gm_msm.finish(std::slice::from_mut(&mut acc_gy_g2));
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                    }
                }

                drop(s_ph);
                // Verify batched 128-bit RLC G2 subgroup check for the entire sector before multi_pairing
                if !skip_g2_sg {
                    prof::time("dec.g2.subgroup_verify", || g2_checker.verify_and_reset())?;
                }

                // Assemble G2 inputs for Lambda (2*K1 + 2*Mq + Wr + 1 pairings total) and Psi (K1 pairings)
                let s_ph = prof::span("dec.g2.assemble");
                let mut g2_lam = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
                let mut g2_psi = Vec::with_capacity(p.k1);

                // Each of the 3 * legs bases is weighted K1 times: K1 MSMs over each group of legs.
                let leg_weights: Vec<Vec<Fr>> = legs
                    .par_iter()
                    .map(|&leg| {
                        (0..p.k1)
                            .map(|k1| Cell { k1, leg }.weight(p, &weights))
                            .collect()
                    })
                    .collect();
                let mut bases = G2Projective::normalize_batch(&[&r1_x[..], &r2_x[..]].concat());
                bases.extend_from_slice(&sc_aff);
                let assembled = match assemble_g2_device(&bases, &leg_weights, p.k1) {
                    Some(assembled) => assembled,
                    None => assemble_g2_cpu(&bases, &leg_weights, p.k1),
                };
                for [acc_r1, acc_r2, acc_sc] in assembled {
                    g2_lam.push(acc_r1);
                    g2_lam.push(acc_r2);
                    g2_psi.push(acc_sc);
                }

                for j in 0..p.mq {
                    g2_lam.push(qb_key[j]);
                    g2_lam.push(qb_other[j]);
                }
                for slot in rb_sum.iter().take(p.wr) {
                    g2_lam.push(*slot);
                }
                g2_lam.push(acc_gy_g2);
                drop(s_ph);

                Ok((g2_lam, g2_psi))
            };

            let sector0 = stream_sector(r)?;
            let sector1 = stream_sector(r)?;
            let Some((hk_qp, ho_qp, r_rp)) = coop::join(g1_handle.take().expect("joined once"))
                .expect("QP/RP MSM thread panicked")?
            else {
                return Err(PraxisError::DecryptionError(
                    "QP/RP MSM stopped early".into(),
                ));
            };

            // Pre-normalize G1 points once and reuse across both Plain and Alpha multi-pairings
            let mut g1_lam_proj = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
            for k1 in 0..p.k1 {
                g1_lam_proj.push(l1_x[k1]);
                g1_lam_proj.push(l2_x[k1]);
            }
            for j in 0..p.mq {
                g1_lam_proj.push(hk_qp[j]);
                g1_lam_proj.push(ho_qp[j]);
            }
            g1_lam_proj.extend_from_slice(&r_rp);
            g1_lam_proj.push(gy_x);
            let g1_lam_aff = G1Projective::normalize_batch(&g1_lam_proj);
            let g1_psi_aff: Vec<G1Affine> = (0..p.k1).map(|k1| g1_lam_aff[2 * k1]).collect();
            drop(g1_lam_proj);
            let pair = |(g2_lam, g2_psi): &(Vec<G2Projective>, Vec<G2Projective>)| {
                let _s_pair = prof::span("dec.multi_pairing");
                (
                    Bn254Groups::multi_pairing_g1_affine(&g1_lam_aff, g2_lam),
                    Bn254Groups::multi_pairing_g1_affine(&g1_psi_aff, g2_psi),
                )
            };
            let (lam0, psi0) = pair(&sector0);
            let (lam1, psi1) = pair(&sector1);
            Ok(Some((wk, (lam0, psi0, lam1, psi1))))
        }));
        drop(tx.take());
        // Stopped early, or panicked: wait for the side thread here rather than at the end of
        // the scope, which would block without serving the pool.
        let side = g1_handle.take().map(coop::join);
        let streamed = streamed.unwrap_or_else(|payload| resume_unwind(payload));
        if let Some(side) = side {
            let side = side.expect("QP/RP MSM thread panicked");
            if streamed.is_err() {
                // A witness (quotient) error takes precedence over a stream error.
                side?;
            }
        }
        streamed
    })?;
    let Some((wk, (lam0, psi0, lam1, psi1))) = scoped else {
        return Ok(None);
    };

    let gt = read_gt_bn254(r)?;
    if Bn254Groups::gt_is_invalid(&lam0)
        || Bn254Groups::gt_is_invalid(&lam1)
        || Bn254Groups::gt_is_invalid(&psi0)
        || Bn254Groups::gt_is_invalid(&psi1)
    {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }

    // 3. Recover t via BSGS / Kangaroo and unmask message
    let cx = c_x(p, x);
    let h_prime = Bn254Groups::gt_sub(
        &Bn254Groups::gt_sub(&lam1, &Bn254Groups::gt_scalar_mul(&gt, wk)),
        &Bn254Groups::gt_scalar_mul(&psi1, i128_to_fr(cx)),
    );
    let Some(t) = prof::time("dec.dlog", || {
        find_t_auto_windowed_with_table::<Bn254Groups>(
            &h_prime,
            &psi1,
            p.n_vars,
            p.g,
            p.t_bound,
            options.memory.decrypt_table_cap_bytes(),
        )
    }) else {
        return Ok(None);
    };
    let key_gt = Bn254Groups::gt_scalar_mul(
        &Bn254Groups::gt_sub(
            &lam0,
            &Bn254Groups::gt_scalar_mul(&psi0, i128_to_fr(cx + t)),
        ),
        wk.inverse().expect("wk != 0"),
    );

    Ok(Some(kdf.mask_msg::<Bn254Groups>(&key_gt, &cm)))
}

fn write_header_v2<W: Write>(
    w: &mut W,
    params: &Params,
    curve_id: CurveId,
    header: &Header,
) -> Result<()> {
    let fingerprint = params_fingerprint_v2(params, curve_id);
    write_header_framed(w, WIRE_VERSION_V2, curve_id, &fingerprint, header)
}

fn write_header_framed<W: Write>(
    w: &mut W,
    version: u16,
    curve_id: CurveId,
    fingerprint: &[u8; 32],
    header: &Header,
) -> Result<()> {
    let io_err = |e: std::io::Error| PraxisError::EncryptionError(format!("write failed: {e}"));
    w.write_all(&WIRE_MAGIC).map_err(io_err)?;
    w.write_all(&version.to_le_bytes()).map_err(io_err)?;
    w.write_all(&[curve_id.as_u8()]).map_err(io_err)?;
    w.write_all(fingerprint).map_err(io_err)?;
    w.write_all(&header.seed).map_err(io_err)?;
    w.write_all(&header.cm).map_err(io_err)?;
    Ok(())
}

fn read_header_v2<R: Read>(r: &mut R, params: &Params, expected_curve: CurveId) -> Result<Header> {
    let fingerprint = params_fingerprint_v2(params, expected_curve);
    read_header_framed(r, WIRE_VERSION_V2, expected_curve, &fingerprint)
}

fn read_header_framed<R: Read>(
    r: &mut R,
    expected_version: u16,
    expected_curve: CurveId,
    expected_fingerprint: &[u8; 32],
) -> Result<Header> {
    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(io_err)?;
    if magic != WIRE_MAGIC {
        return Err(PraxisError::DecryptionError(
            "invalid ciphertext magic".into(),
        ));
    }

    let mut ver_bytes = [0u8; 2];
    r.read_exact(&mut ver_bytes).map_err(io_err)?;
    let ver = u16::from_le_bytes(ver_bytes);
    if ver != expected_version {
        return Err(PraxisError::DecryptionError(format!(
            "unsupported wire version {ver}"
        )));
    }

    let mut curve_byte = [0u8; 1];
    r.read_exact(&mut curve_byte).map_err(io_err)?;
    let curve_id = CurveId::from_u8(curve_byte[0]).map_err(|_| {
        PraxisError::DecryptionError(format!("unsupported curve id {}", curve_byte[0]))
    })?;
    if curve_id != expected_curve {
        return Err(PraxisError::DecryptionError(format!(
            "ciphertext curve id {:?} does not match expected {:?}",
            curve_id, expected_curve
        )));
    }

    let mut fp = [0u8; 32];
    r.read_exact(&mut fp).map_err(io_err)?;
    if fp != *expected_fingerprint {
        return Err(PraxisError::DecryptionError(
            "ciphertext Params fingerprint mismatch".into(),
        ));
    }

    let mut seed = [0u8; 32];
    let mut cm = [0u8; 32];
    r.read_exact(&mut seed).map_err(io_err)?;
    r.read_exact(&mut cm).map_err(io_err)?;
    Ok(Header { seed, cm })
}

/// Stream a BN254 Praxis ciphertext in `ZCPX` v2 format (`CurveId::Bn254`).
pub fn write_ciphertext_bn254_v2<W: Write>(
    w: &mut W,
    params: &Params,
    ct: &Ciphertext<Bn254Groups>,
) -> Result<()> {
    params.validate_bn254()?;
    if params.curve_id()? != CurveId::Bn254 {
        return Err(PraxisError::InvalidParams(
            "write_ciphertext_bn254_v2 requires CurveId::Bn254 params".into(),
        ));
    }
    if !ct.check_counts(params) {
        return Err(PraxisError::EncryptionError(
            "ciphertext element counts do not match Params".into(),
        ));
    }
    write_header_v2(w, params, CurveId::Bn254, &ct.header)?;

    for row in &ct.l1 {
        for pt in row {
            write_g1(w, pt)?;
        }
    }
    for row in &ct.l2 {
        for pt in row {
            write_g1(w, pt)?;
        }
    }
    for pt in &ct.tot_l1 {
        write_g1(w, pt)?;
    }
    for pt in &ct.tot_l2 {
        write_g1(w, pt)?;
    }
    for pt in &ct.qp {
        write_g1(w, pt)?;
    }
    for pt in ct.rp.iter().flatten() {
        write_g1(w, pt)?;
    }
    for pt in &ct.gy {
        write_g1(w, pt)?;
    }

    write_sector_g2(w, &ct.g2_plain)?;
    write_sector_g2(w, &ct.g2_alpha)?;

    ct.gt
        .0
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(())
}

/// Read a BN254 Praxis ciphertext in `ZCPX` v2 format (`CurveId::Bn254`).
pub fn read_ciphertext_bn254_v2<R: Read>(
    r: &mut R,
    params: &Params,
) -> Result<Ciphertext<Bn254Groups>> {
    params.validate_bn254()?;
    if params.curve_id()? != CurveId::Bn254 {
        return Err(PraxisError::InvalidParams(
            "read_ciphertext_bn254_v2 requires CurveId::Bn254 params".into(),
        ));
    }
    let header = read_header_v2(r, params, CurveId::Bn254)?;

    let n_cols = params.n_vars + 1;
    let mut l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l1.push(row);
    }
    let mut l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1(r)?);
        }
        l2.push(row);
    }
    let mut tot_l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l1.push(read_g1(r)?);
    }
    let mut tot_l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l2.push(read_g1(r)?);
    }
    let mut qp = Vec::with_capacity(params.e1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.e1 {
        qp.push(read_g1(r)?);
    }
    let rp_len = params.u.saturating_mul(params.e1p);
    let mut rp = Vec::with_capacity(rp_len.min(INITIAL_WIRE_VEC_CAP));
    for s in 0..rp_len {
        if s % params.u == 0 {
            rp.push(None);
        } else {
            rp.push(Some(read_g1(r)?));
        }
    }
    let mut gy = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cols {
        gy.push(read_g1(r)?);
    }

    let g2_plain = read_sector_g2(r, params)?;
    let g2_alpha = read_sector_g2(r, params)?;

    let gt = read_gt_bn254(r)?;

    Ok(Ciphertext {
        l1,
        l2,
        tot_l1,
        tot_l2,
        qp,
        rp,
        gy,
        g2_plain,
        g2_alpha,
        gt,
        header,
    })
}

const BW6_G1_ENC_CHUNK_ELEMS: usize = 32_768; // 3 MiB serialized G1 wire chunk
const BW6_G2_ENC_CHUNK_ELEMS: usize = 32_768; // 3 MiB serialized G2 wire chunk

#[inline]
fn validate_bw6_g1_affine(aff: Bw6G1Affine) -> Result<Bw6G1Affine> {
    if !aff.is_on_curve() {
        return Err(PraxisError::DecryptionError(
            "BW6-761 G1 point is not on curve".into(),
        ));
    }
    // Fast-path O(1) rejection for pure 2-torsion points `(x, 0)` (note: mixed 2-torsion
    // points `P + T2` have `y != 0` and are caught with `<= 2^{-128}` soundness error by
    // `Bw6SubgroupChecker`'s 128 independent binary subset-sum accumulators).
    if !aff.is_zero() && aff.y.is_zero() {
        return Err(PraxisError::DecryptionError(
            "BW6-761 G1 2-torsion point is not in subgroup".into(),
        ));
    }
    Ok(aff)
}

#[inline]
fn validate_bw6_g2_affine(aff: Bw6G2Affine) -> Result<Bw6G2Affine> {
    if !aff.is_on_curve() {
        return Err(PraxisError::DecryptionError(
            "BW6-761 G2 point is not on curve".into(),
        ));
    }
    if !aff.is_zero() && aff.y.is_zero() {
        return Err(PraxisError::DecryptionError(
            "BW6-761 G2 2-torsion point is not in subgroup".into(),
        ));
    }
    Ok(aff)
}

fn write_g1_bw6<W: Write>(w: &mut W, pt: &Bw6G1Projective) -> Result<()> {
    pt.into_affine()
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("BW6-761 G1 serialize failed: {e}")))
}

fn read_g1_bw6<R: Read>(r: &mut R) -> Result<Bw6G1Projective> {
    let aff = Bw6G1Affine::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("BW6-761 G1 deserialize failed: {e}")))?;
    Ok(aff.into())
}

fn write_g2_bw6<W: Write>(w: &mut W, pt: &Bw6G2Projective) -> Result<()> {
    pt.into_affine()
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("BW6-761 G2 serialize failed: {e}")))
}

fn read_g2_bw6<R: Read>(r: &mut R) -> Result<Bw6G2Projective> {
    let aff = Bw6G2Affine::deserialize_compressed(r)
        .map_err(|e| PraxisError::DecryptionError(format!("BW6-761 G2 deserialize failed: {e}")))?;
    Ok(aff.into())
}

fn write_sector_g2_bw6<W: Write>(w: &mut W, sec: &SectorG2<Bw6G2Projective>) -> Result<()> {
    for row in &sec.r1 {
        for pt in row {
            write_g2_bw6(w, pt)?;
        }
    }
    for row in &sec.r2 {
        for pt in row {
            write_g2_bw6(w, pt)?;
        }
    }
    for pt in &sec.tot_r1 {
        write_g2_bw6(w, pt)?;
    }
    for pt in &sec.tot_r2 {
        write_g2_bw6(w, pt)?;
    }
    for row in &sec.qb {
        for pt in row {
            write_g2_bw6(w, pt)?;
        }
    }
    for row in &sec.rb {
        for pt in row {
            write_g2_bw6(w, pt)?;
        }
    }
    for pt in &sec.sc {
        write_g2_bw6(w, pt)?;
    }
    for row in &sec.gb {
        for pt in row {
            write_g2_bw6(w, pt)?;
        }
    }
    for row in &sec.gm {
        for pt in row {
            write_g2_bw6(w, pt)?;
        }
    }
    Ok(())
}

fn read_sector_g2_bw6<R: Read>(r: &mut R, params: &Params) -> Result<SectorG2<Bw6G2Projective>> {
    let n_legs = leg_list(params).len();
    let n_cells = cell_list(params).len();
    let n_cols = params.n_vars + 1;

    let mut read_vec = |len: usize| -> Result<Vec<Bw6G2Projective>> {
        let mut out = Vec::with_capacity(len.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..len {
            out.push(read_g2_bw6(r)?);
        }
        Ok(out)
    };

    let mut r1 = Vec::with_capacity(n_legs.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_legs {
        r1.push(read_vec(n_cols)?);
    }
    let mut r2 = Vec::with_capacity(n_legs.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_legs {
        r2.push(read_vec(n_cols)?);
    }
    let tot_r1 = read_vec(n_legs)?;
    let tot_r2 = read_vec(n_legs)?;

    let mut qb = Vec::with_capacity(n_cells.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cells {
        qb.push(read_vec(params.mq)?);
    }
    let mut rb = Vec::with_capacity(n_cells.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cells {
        rb.push(read_vec(params.wr)?);
    }
    let sc = read_vec(n_legs)?;

    let mut gb_vec = Vec::with_capacity(5);
    for _ in 0..5 {
        gb_vec.push(read_vec(2 * params.n - 1)?);
    }
    let gb: [Vec<Bw6G2Projective>; 5] = gb_vec.try_into().unwrap();

    let mut gm_vec = Vec::with_capacity(3);
    for _ in 0..3 {
        gm_vec.push(read_vec(params.n - 1)?);
    }
    let gm: [Vec<Bw6G2Projective>; 3] = gm_vec.try_into().unwrap();

    Ok(SectorG2 {
        r1,
        r2,
        tot_r1,
        tot_r2,
        qb,
        rb,
        sc,
        gb,
        gm,
    })
}

/// Stream a BW6-761 Praxis ciphertext to any `Write` sink in canonical `ZCPX` v2 format.
pub fn write_ciphertext_bw6_761<W: Write>(
    w: &mut W,
    params: &Params,
    ct: &Ciphertext<Bw6761Groups>,
) -> Result<()> {
    params.validate_bw6_761()?;
    if params.curve_id()? != CurveId::Bw6761 {
        return Err(PraxisError::InvalidParams(
            "Params.curve_id must be Bw6761".into(),
        ));
    }
    if !ct.check_counts(params) {
        return Err(PraxisError::EncryptionError(
            "ciphertext element counts do not match Params".into(),
        ));
    }

    write_header_v2(w, params, CurveId::Bw6761, &ct.header)?;

    for row in &ct.l1 {
        for pt in row {
            write_g1_bw6(w, pt)?;
        }
    }
    for row in &ct.l2 {
        for pt in row {
            write_g1_bw6(w, pt)?;
        }
    }
    for pt in &ct.tot_l1 {
        write_g1_bw6(w, pt)?;
    }
    for pt in &ct.tot_l2 {
        write_g1_bw6(w, pt)?;
    }
    for pt in &ct.qp {
        write_g1_bw6(w, pt)?;
    }
    for pt in ct.rp.iter().flatten() {
        write_g1_bw6(w, pt)?;
    }
    for pt in &ct.gy {
        write_g1_bw6(w, pt)?;
    }

    write_sector_g2_bw6(w, &ct.g2_plain)?;
    write_sector_g2_bw6(w, &ct.g2_alpha)?;

    ct.gt
        .0
        .serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(())
}

/// Read a BW6-761 Praxis ciphertext from any `Read` source in `ZCPX` v2 format,
/// validating magic, version, `CurveId`, parameter fingerprint, and exact per-point
/// on-curve and prime-order subgroup membership on EVERY `G1` and `G2` element in
/// the stream (`Validate::Yes`), plus non-zero `GT`.
///
/// Unlike [`decrypt_streaming_bw6_761`], which skips unconsumed slots (`skip_exact`)
/// for constant-RAM streaming, this buffered reader validates every group element
/// in the ciphertext.
pub fn read_ciphertext_bw6_761<R: Read>(
    r: &mut R,
    params: &Params,
) -> Result<Ciphertext<Bw6761Groups>> {
    params.validate_bw6_761()?;
    if params.curve_id()? != CurveId::Bw6761 {
        return Err(PraxisError::InvalidParams(
            "Params.curve_id must be Bw6761".into(),
        ));
    }
    let header = read_header_v2(r, params, CurveId::Bw6761)?;

    let n_cols = params.n_vars + 1;
    let mut l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1_bw6(r)?);
        }
        l1.push(row);
    }
    let mut l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        let mut row = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
        for _ in 0..n_cols {
            row.push(read_g1_bw6(r)?);
        }
        l2.push(row);
    }
    let mut tot_l1 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l1.push(read_g1_bw6(r)?);
    }
    let mut tot_l2 = Vec::with_capacity(params.k1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.k1 {
        tot_l2.push(read_g1_bw6(r)?);
    }
    let mut qp = Vec::with_capacity(params.e1.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..params.e1 {
        qp.push(read_g1_bw6(r)?);
    }
    let rp_len = params.u.saturating_mul(params.e1p);
    let mut rp = Vec::with_capacity(rp_len.min(INITIAL_WIRE_VEC_CAP));
    for s in 0..rp_len {
        if s % params.u == 0 {
            rp.push(None);
        } else {
            rp.push(Some(read_g1_bw6(r)?));
        }
    }
    let mut gy = Vec::with_capacity(n_cols.min(INITIAL_WIRE_VEC_CAP));
    for _ in 0..n_cols {
        gy.push(read_g1_bw6(r)?);
    }

    let g2_plain = read_sector_g2_bw6(r, params)?;
    let g2_alpha = read_sector_g2_bw6(r, params)?;

    let gt = read_gt_bw6_761(r)?;

    Ok(Ciphertext {
        l1,
        l2,
        tot_l1,
        tot_l2,
        qp,
        rp,
        gy,
        g2_plain,
        g2_alpha,
        gt,
        header,
    })
}

struct Bw6G1BatchWriter<'a, W: Write> {
    w: &'a mut W,
    exps: Vec<Bw6Fr>,
    proj: Vec<Bw6G1Projective>,
    z: Vec<Bw6Fq>,
    out: Vec<u8>,
}

impl<'a, W: Write> Bw6G1BatchWriter<'a, W> {
    fn new(w: &'a mut W) -> Self {
        Self {
            w,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        Bw6761Groups::batch_enc1_compressed_into(
            &self.exps,
            &mut self.proj,
            &mut self.z,
            &mut self.out,
        )
        .map_err(|e| PraxisError::EncryptionError(format!("BW6-761 G1 serialize failed: {e}")))?;
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("BW6-761 G1 write failed: {e}")))?;
        self.exps.clear();
        Ok(())
    }

    fn push(&mut self, exp: Bw6Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == BW6_G1_ENC_CHUNK_ELEMS {
            self.flush()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Bw6Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = BW6_G1_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == BW6_G1_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Bw6Fr, mut base: &[Bw6Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = BW6_G1_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(base.len());
            let chunk = &base[..take];
            let start = self.exps.len();
            self.exps.resize(start + take, Bw6Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .zip(chunk.par_iter())
                    .for_each(|(dst, &b)| *dst = scale * b);
            } else {
                for (dst, &b) in self.exps[start..].iter_mut().zip(chunk.iter()) {
                    *dst = scale * b;
                }
            }
            base = &base[take..];
            if self.exps.len() == BW6_G1_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }
}

struct Bw6G2BatchWriter<'a, W: Write> {
    w: &'a mut W,
    exps: Vec<Bw6Fr>,
    proj: Vec<Bw6G2Projective>,
    z: Vec<Bw6Fq>,
    out: Vec<u8>,
}

impl<'a, W: Write> Bw6G2BatchWriter<'a, W> {
    fn new(w: &'a mut W) -> Self {
        Self {
            w,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        Bw6761Groups::batch_enc2_compressed_into(
            &self.exps,
            &mut self.proj,
            &mut self.z,
            &mut self.out,
        )
        .map_err(|e| PraxisError::EncryptionError(format!("BW6-761 G2 serialize failed: {e}")))?;
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("BW6-761 G2 write failed: {e}")))?;
        self.exps.clear();
        Ok(())
    }

    fn push(&mut self, exp: Bw6Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == BW6_G2_ENC_CHUNK_ELEMS {
            self.flush()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Bw6Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = BW6_G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == BW6_G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Bw6Fr, mut base: &[Bw6Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = BW6_G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(base.len());
            let chunk = &base[..take];
            let start = self.exps.len();
            self.exps.resize(start + take, Bw6Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .zip(chunk.par_iter())
                    .for_each(|(dst, &b)| *dst = scale * b);
            } else {
                for (dst, &b) in self.exps[start..].iter_mut().zip(chunk.iter()) {
                    *dst = scale * b;
                }
            }
            base = &base[take..];
            if self.exps.len() == BW6_G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_r1_v_row(
        &mut self,
        s_a: Bw6Fr,
        s_b: Bw6Fr,
        s_m: Bw6Fr,
        r_plus_a: &[Bw6Fr],
        b_minus_y: &[Bw6Fr],
        mask_v: &[Bw6Fr],
    ) -> Result<()> {
        let len = r_plus_a.len();
        let mut offset = 0usize;
        while offset < len {
            let avail = BW6_G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(len - offset);
            let end = offset + take;
            let start = self.exps.len();
            self.exps.resize(start + take, Bw6Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(k, dst)| {
                        let j = offset + k;
                        *dst = s_a * r_plus_a[j] + s_b * b_minus_y[j] + s_m * mask_v[j];
                    });
            } else {
                for (dst, j) in self.exps[start..].iter_mut().zip(offset..end) {
                    *dst = s_a * r_plus_a[j] + s_b * b_minus_y[j] + s_m * mask_v[j];
                }
            }
            offset = end;
            if self.exps.len() == BW6_G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_r1_eo_row(
        &mut self,
        s_a: Bw6Fr,
        s_b: Bw6Fr,
        s_m1: Bw6Fr,
        s_m2: Bw6Fr,
        r_plus_a: &[Bw6Fr],
        b_minus_y: &[Bw6Fr],
        mask_eo1: &[Bw6Fr],
        mask_eo2: &[Bw6Fr],
    ) -> Result<()> {
        let len = r_plus_a.len();
        let mut offset = 0usize;
        while offset < len {
            let avail = BW6_G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(len - offset);
            let end = offset + take;
            let start = self.exps.len();
            self.exps.resize(start + take, Bw6Fr::zero());
            if take >= PAR_FILL_THRESHOLD {
                self.exps[start..]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(k, dst)| {
                        let j = offset + k;
                        *dst = s_a * r_plus_a[j]
                            + s_b * b_minus_y[j]
                            + s_m1 * mask_eo1[j]
                            + s_m2 * mask_eo2[j];
                    });
            } else {
                for (dst, j) in self.exps[start..].iter_mut().zip(offset..end) {
                    *dst = s_a * r_plus_a[j]
                        + s_b * b_minus_y[j]
                        + s_m1 * mask_eo1[j]
                        + s_m2 * mask_eo2[j];
                }
            }
            offset = end;
            if self.exps.len() == BW6_G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }
}

fn decode_bw6_g1(slot: &[u8]) -> Result<Bw6G1Affine> {
    Bw6G1Affine::deserialize_compressed_unchecked(slot)
        .map_err(|e| PraxisError::DecryptionError(format!("BW6-761 G1 deserialize failed: {e}")))
        .and_then(validate_bw6_g1_affine)
}

fn deser_g1_chunk_unchecked_bw6(raw: &[u8]) -> Result<Vec<Bw6G1Affine>> {
    decode_point_chunk::<BW6_761_G1_COMPRESSED_BYTES, _>(raw, decode_bw6_g1)
}

fn decode_bw6_g2(slot: &[u8]) -> Result<Bw6G2Affine> {
    Bw6G2Affine::deserialize_compressed_unchecked(slot)
        .map_err(|e| PraxisError::DecryptionError(format!("BW6-761 G2 deserialize failed: {e}")))
        .and_then(validate_bw6_g2_affine)
}

fn deser_g2_chunk_unchecked_bw6(raw: &[u8]) -> Result<Vec<Bw6G2Affine>> {
    decode_point_chunk::<BW6_761_G2_COMPRESSED_BYTES, _>(raw, decode_bw6_g2)
}

fn msm_g1_bw6(pts: &[Bw6G1Affine], scalars: &[Bw6Fr]) -> Bw6G1Projective {
    debug_assert_eq!(pts.len(), scalars.len());
    if pts.is_empty() {
        return Bw6G1Projective::zero();
    }
    if pts.len() <= 4 {
        let mut acc = Bw6G1Projective::zero();
        for (&pt, &s) in pts.iter().zip(scalars.iter()) {
            if !s.is_zero() {
                if s.is_one() {
                    acc += &pt;
                } else {
                    acc += Bw6G1Projective::from(pt) * s;
                }
            }
        }
        return acc;
    }
    Bw6G1Projective::msm_unchecked(pts, scalars)
}

fn msm_g2_bw6(pts: &[Bw6G2Affine], scalars: &[Bw6Fr]) -> Bw6G2Projective {
    debug_assert_eq!(pts.len(), scalars.len());
    if pts.is_empty() {
        return Bw6G2Projective::zero();
    }
    if pts.len() <= 4 {
        let mut acc = Bw6G2Projective::zero();
        for (&pt, &s) in pts.iter().zip(scalars.iter()) {
            if !s.is_zero() {
                if s.is_one() {
                    acc += &pt;
                } else {
                    acc += Bw6G2Projective::from(pt) * s;
                }
            }
        }
        return acc;
    }
    Bw6G2Projective::msm_unchecked(pts, scalars)
}

fn fold_g1_row_bw6_761<R: Read>(
    r: &mut R,
    x: &[Bw6Fr],
    chunk_buf: &mut [u8],
    checker: &mut Bw6SubgroupChecker<ark_bw6_761::g1::Config>,
) -> Result<Bw6G1Projective> {
    fold_checked_row(
        r,
        x,
        chunk_buf,
        BW6_761_G1_COMPRESSED_BYTES,
        decode_bw6_g1,
        |points| checker.record_slice(points),
    )
}

fn fold_g2_row_bw6_761<R: Read>(
    r: &mut R,
    x: &[Bw6Fr],
    chunk_buf: &mut [u8],
    checker: &mut Bw6SubgroupChecker<ark_bw6_761::g2::Config>,
) -> Result<Bw6G2Projective> {
    fold_checked_row(
        r,
        x,
        chunk_buf,
        BW6_761_G2_COMPRESSED_BYTES,
        decode_bw6_g2,
        |points| checker.record_slice(points),
    )
}

/// True streaming BW6-761 encryption directly to any `Write` sink using `SparsePublicParams<Bw6Fr>`,
/// producing the exact byte-for-byte canonical `ZCPX` v2 stream without holding the full
/// ciphertext in RAM or materializing dense QAP polynomials.
pub fn encrypt_streaming_bw6_761_with_coins<W: Write, H: FormOracle<Bw6Fr>, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins<Bw6Fr>,
) -> Result<Header> {
    encrypt_bw6_rows(w, pp, form_oracle, kdf, msg, (seed, coins), Bw6Rows::Full)
}

/// Write the ZCPX v4 stream for this BW6-761 relation: the v2 stream with the same coins,
/// minus the columns after the last publicly referenced variable in L1, L2, GY, R1 and R2.
pub fn encrypt_streaming_bw6_761_compact_with_coins<W: Write, H: FormOracle<Bw6Fr>, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins<Bw6Fr>,
) -> Result<Header> {
    let rows = Bw6Rows::compact(&pp.params, &pp.relation)?;
    encrypt_bw6_rows(w, pp, form_oracle, kdf, msg, (seed, coins), rows)
}

fn encrypt_bw6_rows<W: Write, H: FormOracle<Bw6Fr>, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    randomness: (Seed, &Coins<Bw6Fr>),
    rows: Bw6Rows,
) -> Result<Header> {
    let (seed, coins) = randomness;
    let p = &pp.params;
    p.validate_bounds()?;
    if p.curve_id()? != CurveId::Bw6761 {
        return Err(PraxisError::InvalidParams(
            "Params.curve_id must be Bw6761".into(),
        ));
    }
    coins.check_valid_sparse(pp)?;
    let n_cols = p.n_vars + 1;
    let wire_cols = rows.columns(p);

    let mut qap_ev = pp.qap.eval_at_tau(p, &pp.relation, coins.s.tau)?;

    let key_cell = Cell {
        k1: 0,
        leg: Leg {
            kind: LegKind::E,
            k2: 0,
        },
    };
    let kappa = gamma_cell_raw(p, pp.beta, coins, key_cell) * qap_ev.l_rho_tau;
    let gt = Bw6761Groups::enc_t(coins.s.alpha * kappa);
    let key_gt = Bw6761Groups::enc_t(kappa);
    let cm = kdf.mask_msg::<Bw6761Groups>(&key_gt, msg);
    let header = Header { seed, cm };

    rows.write_header(w, p, &header)?;

    // Stream G1 in exact `g1Order`: L1, L2, totL1, totL2, QP, RP, GY
    let mut g1_writer = Bw6G1BatchWriter::new(w);
    let y_slice = &coins.y[..n_cols];
    let sum_y: Bw6Fr = y_slice.iter().copied().sum();
    let mut tot_l1_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l1_exps.push(pk1 * sum_y);
        g1_writer.push_scaled(pk1, &y_slice[..wire_cols])?;
    }

    let l2_base = l2_row_base(coins, &qap_ev.a_tau, wire_cols, sum_y);
    let mut tot_l2_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l2_exps.push(pk1 * l2_base.total);
        g1_writer.push_scaled(pk1, &l2_base.values)?;
    }
    drop(l2_base);

    g1_writer.extend_from_slice(&tot_l1_exps)?;
    g1_writer.extend_from_slice(&tot_l2_exps)?;

    let mut tau_pow = Bw6Fr::one();
    for _ in 0..p.e1 {
        g1_writer.push(coins.s.zeta * tau_pow)?;
        tau_pow *= coins.s.tau;
    }

    tau_pow = Bw6Fr::one();
    for s in 0..(p.u * p.e1p) {
        if s % p.u != 0 {
            g1_writer.push(coins.s.zeta_p * tau_pow)?;
        }
        tau_pow *= coins.s.tau;
    }

    g1_writer.push_scaled(coins.s.zeta4, &y_slice[..wire_cols])?;
    g1_writer.flush()?;
    drop(g1_writer);

    // Precompute shared G2 scalar ingredients and stream Plain then Alpha sector
    let u = coins.s.u;
    let b_prime = -pp.beta;
    let masks = eval_g2_masks(p, form_oracle, &seed, pp.beta, u)?;
    let [r_plus_a, b_minus_y, mask_v, mask_eo1, mask_eo2] =
        prepare_g2_row_bases(pp, &mut qap_ev, masks, coins, wire_cols)?;
    let eps_inv = coins.s.eps.inverse().expect("eps != 0");

    let legs = leg_list(p);
    let cells = cell_list(p);
    let om22_inv = coins.s.om22.inverse().expect("om22 != 0");
    let om12_div_om22 = coins.s.om12 * om22_inv;
    let zeta_inv = coins.s.zeta.inverse().expect("zeta != 0");
    let zeta_p_inv = coins.s.zeta_p.inverse().expect("zeta' != 0");
    let zeta4_inv = coins.s.zeta4.inverse().expect("zeta4 != 0");
    let kummer_at_u = u.pow([p.n as u64]) - p.c0_field::<Bw6Fr>();
    let tau_e1 = coins.s.tau.pow([p.e1 as u64]);
    let tau_u_e1p = coins.s.tau.pow([(p.u * p.e1p) as u64]);

    let mut g2_writer = Bw6G2BatchWriter::new(w);
    for sector_scale in [Bw6Fr::one(), coins.s.alpha] {
        let mut tot_r1 = Vec::with_capacity(legs.len());
        let mut tot_r2 = Vec::with_capacity(legs.len());
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let x_exp = leg.exp(p) as u64;
            let ux = u.pow([x_exp]);
            let bp_ux = (b_prime * u).pow([x_exp]);
            let s_a = sector_scale * lscale;
            let s_b = -(s_a * om12_div_om22);
            let s_m1 = sector_scale * ux;
            match leg.kind {
                LegKind::V => {
                    tot_r1.push(s_a * r_plus_a.total + s_b * b_minus_y.total + s_m1 * mask_v.total);
                    g2_writer.push_r1_v_row(
                        s_a,
                        s_b,
                        s_m1,
                        &r_plus_a.values,
                        &b_minus_y.values,
                        &mask_v.values,
                    )?;
                }
                LegKind::E | LegKind::O => {
                    let s_m2 = -(sector_scale * eps_inv * bp_ux);
                    tot_r1.push(
                        s_a * r_plus_a.total
                            + s_b * b_minus_y.total
                            + s_m1 * mask_eo1.total
                            + s_m2 * mask_eo2.total,
                    );
                    g2_writer.push_r1_eo_row(
                        s_a,
                        s_b,
                        s_m1,
                        s_m2,
                        &r_plus_a.values,
                        &b_minus_y.values,
                        &mask_eo1.values,
                        &mask_eo2.values,
                    )?;
                }
            }
        }
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let s_r2 = sector_scale * lscale * om22_inv;
            tot_r2.push(s_r2 * b_minus_y.total);
            g2_writer.push_scaled(s_r2, &b_minus_y.values)?;
        }
        g2_writer.extend_from_slice(&tot_r1)?;
        g2_writer.extend_from_slice(&tot_r2)?;

        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z_cell(cell.is_key_cell()) * zeta_inv;
            let mut t_pow = Bw6Fr::one();
            for _ in 0..p.mq {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_e1;
            }
        }

        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z0_tau * zeta_p_inv;
            let mut t_pow = Bw6Fr::one();
            for _ in 0..p.wr {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_u_e1p;
            }
        }

        for &leg in &legs {
            g2_writer.push(sector_scale * leg_scale_raw(p, coins, leg))?;
        }

        for cross in CrossIdx::ALL {
            let base = sector_scale * coins.s.pi * cross_val(coins, cross) * zeta4_inv;
            let mut u_pow = Bw6Fr::one();
            for _ in 0..(2 * p.n - 1) {
                g2_writer.push(base * u_pow)?;
                u_pow *= u;
            }
        }

        for tie in TieIdx::ALL {
            let base = sector_scale * coins.s.pi * c_tie(coins, tie) * kummer_at_u * zeta4_inv;
            let mut u_pow = Bw6Fr::one();
            for _ in 0..(p.n - 1) {
                g2_writer.push(base * u_pow)?;
                u_pow *= u;
            }
        }
    }
    g2_writer.flush()?;
    drop(g2_writer);

    gt.0.serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(header)
}

/// Randomized streaming BW6-761 encryption directly to a `Write` sink in `ZCPX` v2 format.
pub fn encrypt_streaming_bw6_761<W: Write, H: FormOracle<Bw6Fr>, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    encrypt_bw6_randomized(w, pp, form_oracle, kdf, msg, rng, Bw6Rows::Full)
}

/// Randomized ZCPX v4 encryption for a BW6-761 relation, keeping its parameters while
/// omitting unused trailing columns. This format requires the v4 reader.
pub fn encrypt_streaming_bw6_761_compact<W: Write, H: FormOracle<Bw6Fr>, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    let rows = Bw6Rows::compact(&pp.params, &pp.relation)?;
    encrypt_bw6_randomized(w, pp, form_oracle, kdf, msg, rng, rows)
}

fn encrypt_bw6_randomized<W: Write, H: FormOracle<Bw6Fr>, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
    rows: Bw6Rows,
) -> Result<Header> {
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let coins = Coins::sample_valid_sparse(pp, rng);
    encrypt_bw6_rows(w, pp, form_oracle, kdf, msg, (seed, &coins), rows)
}

/// True constant-memory streaming BW6-761 decryption directly from any `Read` source
/// in `ZCPX` v2 format, verifying on-curve membership and `<= 2^{-128}` soundness-error
/// batched subgroup membership on BOTH `G1` and `G2` via 128 independent binary
/// subset-sum accumulators (`Bw6SubgroupChecker`).
///
/// Note: To preserve constant-RAM streaming and witness-independent skipping, unconsumed
/// slots (`totL1`, `totL2`, `totR1`, `totR2`, `x_i == 0` columns in `L1`/`L2`/`GY`/`R1`/`R2`,
/// and zero-weight `QB`/`RB`/`GB`/`GM` entries) are skipped via `skip_exact` without point
/// validation. Use [`read_ciphertext_bw6_761`] when every group element in the stream must
/// be validated deterministically.
pub fn decrypt_streaming_bw6_761<R: Read, H: FormOracle<Bw6Fr>, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    x: &[Bw6Fr],
) -> Result<Option<Msg>> {
    decrypt_bw6_rows(r, pp, form_oracle, kdf, x, Bw6Rows::Full)
}

/// Open a raw ZCPX v4 stream with the full-length witness accepted by the relation. As in
/// v3, unreferenced trailing Boolean bits count as zero throughout, and every point check
/// of v2 applies.
pub fn decrypt_streaming_bw6_761_compact<R: Read, H: FormOracle<Bw6Fr>, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    x: &[Bw6Fr],
) -> Result<Option<Msg>> {
    let rows = Bw6Rows::compact(&pp.params, &pp.relation)?;
    decrypt_bw6_rows(r, pp, form_oracle, kdf, x, rows)
}

fn decrypt_bw6_rows<R: Read, H: FormOracle<Bw6Fr>, K: Kdf>(
    r: &mut R,
    pp: &SparsePublicParams<Bw6Fr>,
    form_oracle: &H,
    kdf: &K,
    x: &[Bw6Fr],
    rows: Bw6Rows,
) -> Result<Option<Msg>> {
    let p = &pp.params;
    p.validate_bounds()?;
    if p.curve_id()? != CurveId::Bw6761 {
        return Err(PraxisError::InvalidParams(
            "Params.curve_id must be Bw6761".into(),
        ));
    }
    if !pp.relation.is_witness(x) {
        return Err(PraxisError::InvalidWitness(
            "x is not a valid witness for relation".into(),
        ));
    }

    let io_err = |e: std::io::Error| PraxisError::DecryptionError(format!("read failed: {e}"));
    let header = rows.read_header(r, p)?;
    let seed = header.seed;
    let cm = header.cm;

    let n_cols = rows.columns(p);
    let mut witness = Cow::Borrowed(x);
    if x[n_cols..].iter().any(|v| !v.is_zero()) {
        witness.to_mut()[n_cols..].fill(Bw6Fr::zero());
    }
    let x = witness.as_ref();

    let (weights, quot_res) = std::thread::scope(|s| {
        let q_handle = s.spawn(|| pp.qap.honest_quot(p, &pp.relation, x));
        let (w, q) = coop::join_after(q_handle, || {
            HonestWeights::compute_streaming(p, pp.beta, form_oracle, &seed, x)
        });
        (w, q.expect("honest_quot thread panicked"))
    });
    let wk = weights.w_key();
    if wk.is_zero() {
        return Ok(None);
    }
    let quot = quot_res?;
    let (_tp, tie_quot) = honest_tie_scalars(p, pp.beta, &weights);
    let cross_scalars = honest_cross_scalars(p, pp.beta, &weights);

    let x_slice = &x[..n_cols];
    let legs = leg_list(p);
    let cells = cell_list(p);
    let mut skip_scratch = [0u8; 4096];

    // 1. Stream G1 block with on-curve + <= 2^{-128} batched 128-bit binary subset-sum subgroup verification
    let mut g1_chunk_buf =
        vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BW6_761_G1_COMPRESSED_BYTES];
    let mut g1_checker =
        Bw6SubgroupChecker::<ark_bw6_761::g1::Config>::with_chunk_and_label(DEC_G1_CHUNK_PTS, "G1");

    let mut l1_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        l1_x.push(fold_g1_row_bw6_761(
            r,
            x_slice,
            &mut g1_chunk_buf,
            &mut g1_checker,
        )?);
    }
    let mut l2_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        l2_x.push(fold_g1_row_bw6_761(
            r,
            x_slice,
            &mut g1_chunk_buf,
            &mut g1_checker,
        )?);
    }
    skip_exact(r, 2 * p.k1 * BW6_761_G1_COMPRESSED_BYTES, &mut skip_scratch)?;

    let mut hk_qp = vec![Bw6G1Projective::zero(); p.mq];
    let mut ho_qp = vec![Bw6G1Projective::zero(); p.mq];
    let mut g1_raw_buf = vec![0u8; p.e1.min(DEC_G1_CHUNK_PTS) * BW6_761_G1_COMPRESSED_BYTES];
    for start in (0..p.e1).step_by(DEC_G1_CHUNK_PTS) {
        let len = (p.e1 - start).min(DEC_G1_CHUNK_PTS);
        let byte_len = len * BW6_761_G1_COMPRESSED_BYTES;
        r.read_exact(&mut g1_raw_buf[..byte_len]).map_err(io_err)?;
        let pts = deser_g1_chunk_unchecked_bw6(&g1_raw_buf[..byte_len])?;
        let (_, deltas) = rayon::join(
            || g1_checker.record_slice(&pts),
            || {
                (0..p.mq)
                    .into_par_iter()
                    .map(|j| {
                        let mut hk_s = Vec::with_capacity(len);
                        let mut ho_s = Vec::with_capacity(len);
                        let mut any_hk = false;
                        let mut any_ho = false;
                        for a in start..start + len {
                            let ck = poly_coeff(&quot.hk, a + p.e1 * j);
                            if !ck.is_zero() {
                                any_hk = true;
                            }
                            hk_s.push(-ck);
                            let co = poly_coeff(&quot.ho, a + p.e1 * j);
                            if !co.is_zero() {
                                any_ho = true;
                            }
                            ho_s.push(-co);
                        }
                        let d_hk = if any_hk {
                            msm_g1_bw6(&pts, &hk_s)
                        } else {
                            Bw6G1Projective::zero()
                        };
                        let d_ho = if any_ho {
                            msm_g1_bw6(&pts, &ho_s)
                        } else {
                            Bw6G1Projective::zero()
                        };
                        (d_hk, d_ho)
                    })
                    .collect::<Vec<_>>()
            },
        );
        for (j, (d_hk, d_ho)) in deltas.into_iter().enumerate() {
            hk_qp[j] += d_hk;
            ho_qp[j] += d_ho;
        }
    }

    let mut r_rp = vec![Bw6G1Projective::zero(); p.wr];
    let mut g1_scalars = Vec::with_capacity(p.e1.min(DEC_G1_CHUNK_PTS));
    let mut a_cursor = 0usize;
    let mut remaining_rp = (p.u - 1) * p.e1p;
    let mut a_indices = Vec::with_capacity(remaining_rp.min(DEC_G1_CHUNK_PTS));
    while remaining_rp > 0 {
        let len = remaining_rp.min(DEC_G1_CHUNK_PTS);
        let byte_len = len * BW6_761_G1_COMPRESSED_BYTES;
        if g1_raw_buf.len() < byte_len {
            g1_raw_buf.resize(byte_len, 0);
        }
        r.read_exact(&mut g1_raw_buf[..byte_len]).map_err(io_err)?;
        let pts = deser_g1_chunk_unchecked_bw6(&g1_raw_buf[..byte_len])?;
        g1_checker.record_slice(&pts);
        a_indices.clear();
        for _ in 0..len {
            while a_cursor.is_multiple_of(p.u) {
                a_cursor += 1;
            }
            a_indices.push(a_cursor);
            a_cursor += 1;
        }
        for (j, acc) in r_rp.iter_mut().enumerate().take(p.wr) {
            g1_scalars.clear();
            let mut any_nz = false;
            for &a in &a_indices {
                let c = poly_coeff(&quot.r, a + p.u * p.e1p * j);
                if !c.is_zero() {
                    any_nz = true;
                }
                g1_scalars.push(-c);
            }
            if any_nz {
                *acc += msm_g1_bw6(&pts, &g1_scalars);
            }
        }
        remaining_rp -= len;
    }

    let gy_x = fold_g1_row_bw6_761(r, x_slice, &mut g1_chunk_buf, &mut g1_checker)?;
    g1_checker.verify_and_reset()?;
    drop(g1_chunk_buf);
    drop(g1_raw_buf);
    drop(g1_scalars);
    drop(a_indices);

    let mut g1_lam_proj = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
    for k1 in 0..p.k1 {
        g1_lam_proj.push(l1_x[k1]);
        g1_lam_proj.push(l2_x[k1]);
    }
    for j in 0..p.mq {
        g1_lam_proj.push(hk_qp[j]);
        g1_lam_proj.push(ho_qp[j]);
    }
    g1_lam_proj.extend_from_slice(&r_rp);
    g1_lam_proj.push(gy_x);
    let g1_lam_aff = Bw6G1Projective::normalize_batch(&g1_lam_proj);
    let g1_psi_aff: Vec<Bw6G1Affine> = (0..p.k1).map(|k1| g1_lam_aff[2 * k1]).collect();
    drop(g1_lam_proj);

    // 2. Stream Plain then Alpha G2 sectors with on-curve + <= 2^{-128} batched 128-bit binary subset-sum subgroup verification
    let mut g2_chunk_buf =
        vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BW6_761_G2_COMPRESSED_BYTES];
    let mut g2_checker =
        Bw6SubgroupChecker::<ark_bw6_761::g2::Config>::with_chunk_and_label(DEC_G2_CHUNK_PTS, "G2");
    let mut g2_raw_buf = Vec::new();
    let mut g2_col_pts = Vec::new();
    let mut g2_scalars = Vec::new();

    let mut eval_sector = |r: &mut R| -> Result<(PairingOutput<BW6_761>, PairingOutput<BW6_761>)> {
        let mut r1_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r1_x.push(fold_g2_row_bw6_761(
                r,
                x_slice,
                &mut g2_chunk_buf,
                &mut g2_checker,
            )?);
        }
        let mut r2_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r2_x.push(fold_g2_row_bw6_761(
                r,
                x_slice,
                &mut g2_chunk_buf,
                &mut g2_checker,
            )?);
        }
        skip_exact(
            r,
            2 * legs.len() * BW6_761_G2_COMPRESSED_BYTES,
            &mut skip_scratch,
        )?;

        let mut qb_key = vec![Bw6G2Projective::zero(); p.mq];
        let mut qb_other = vec![Bw6G2Projective::zero(); p.mq];
        if !cells.is_empty() {
            debug_assert!(cells[0].is_key_cell());
            let key_bytes = p.mq * BW6_761_G2_COMPRESSED_BYTES;
            g2_raw_buf.resize(key_bytes, 0);
            r.read_exact(&mut g2_raw_buf[..key_bytes]).map_err(io_err)?;
            let key_pts = deser_g2_chunk_unchecked_bw6(&g2_raw_buf[..key_bytes])?;
            g2_checker.record_slice(&key_pts);
            for (j, &pt) in key_pts.iter().enumerate() {
                if wk.is_one() {
                    qb_key[j] += &pt;
                } else {
                    qb_key[j] += Bw6G2Projective::from(pt) * wk;
                }
            }

            let cells_per_chunk = (DEC_G2_CHUNK_PTS / p.mq.max(1)).max(1);
            let mut skip_bytes = 0usize;
            g2_raw_buf.clear();
            g2_scalars.clear();
            let flush_qb = |raw: &mut Vec<u8>,
                            weights_buf: &mut Vec<Bw6Fr>,
                            col_pts: &mut Vec<Bw6G2Affine>,
                            checker: &mut Bw6SubgroupChecker<ark_bw6_761::g2::Config>,
                            qb_other: &mut [Bw6G2Projective]|
             -> Result<()> {
                if weights_buf.is_empty() {
                    return Ok(());
                }
                let pts = deser_g2_chunk_unchecked_bw6(raw)?;
                checker.record_slice(&pts);
                for (j, slot) in qb_other.iter_mut().enumerate().take(p.mq) {
                    col_pts.clear();
                    for c_idx in 0..weights_buf.len() {
                        col_pts.push(pts[c_idx * p.mq + j]);
                    }
                    *slot += msm_g2_bw6(col_pts, weights_buf);
                }
                raw.clear();
                weights_buf.clear();
                Ok(())
            };

            for &cell in &cells[1..] {
                let w = cell.weight(p, &weights);
                if w.is_zero() {
                    skip_bytes += key_bytes;
                } else {
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                        skip_bytes = 0;
                    }
                    let old_len = g2_raw_buf.len();
                    g2_raw_buf.resize(old_len + key_bytes, 0);
                    r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                    g2_scalars.push(w);
                    if g2_scalars.len() == cells_per_chunk {
                        flush_qb(
                            &mut g2_raw_buf,
                            &mut g2_scalars,
                            &mut g2_col_pts,
                            &mut g2_checker,
                            &mut qb_other,
                        )?;
                    }
                }
            }
            flush_qb(
                &mut g2_raw_buf,
                &mut g2_scalars,
                &mut g2_col_pts,
                &mut g2_checker,
                &mut qb_other,
            )?;
            if skip_bytes > 0 {
                skip_exact(r, skip_bytes, &mut skip_scratch)?;
            }
        }

        let mut rb_sum = vec![Bw6G2Projective::zero(); p.wr];
        {
            let cell_bytes = p.wr * BW6_761_G2_COMPRESSED_BYTES;
            let cells_per_chunk = (DEC_G2_CHUNK_PTS / p.wr.max(1)).max(1);
            let mut skip_bytes = 0usize;
            g2_raw_buf.clear();
            g2_scalars.clear();
            let flush_rb = |raw: &mut Vec<u8>,
                            weights_buf: &mut Vec<Bw6Fr>,
                            col_pts: &mut Vec<Bw6G2Affine>,
                            checker: &mut Bw6SubgroupChecker<ark_bw6_761::g2::Config>,
                            rb_sum: &mut [Bw6G2Projective]|
             -> Result<()> {
                if weights_buf.is_empty() {
                    return Ok(());
                }
                let pts = deser_g2_chunk_unchecked_bw6(raw)?;
                checker.record_slice(&pts);
                for (j, slot) in rb_sum.iter_mut().enumerate().take(p.wr) {
                    col_pts.clear();
                    for c_idx in 0..weights_buf.len() {
                        col_pts.push(pts[c_idx * p.wr + j]);
                    }
                    *slot += msm_g2_bw6(col_pts, weights_buf);
                }
                raw.clear();
                weights_buf.clear();
                Ok(())
            };

            for &cell in &cells {
                let w = cell.weight(p, &weights);
                if w.is_zero() {
                    skip_bytes += cell_bytes;
                } else {
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                        skip_bytes = 0;
                    }
                    let old_len = g2_raw_buf.len();
                    g2_raw_buf.resize(old_len + cell_bytes, 0);
                    r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                    g2_scalars.push(w);
                    if g2_scalars.len() == cells_per_chunk {
                        flush_rb(
                            &mut g2_raw_buf,
                            &mut g2_scalars,
                            &mut g2_col_pts,
                            &mut g2_checker,
                            &mut rb_sum,
                        )?;
                    }
                }
            }
            flush_rb(
                &mut g2_raw_buf,
                &mut g2_scalars,
                &mut g2_col_pts,
                &mut g2_checker,
                &mut rb_sum,
            )?;
            if skip_bytes > 0 {
                skip_exact(r, skip_bytes, &mut skip_scratch)?;
            }
        }

        let sc_bytes = legs.len() * BW6_761_G2_COMPRESSED_BYTES;
        g2_raw_buf.resize(sc_bytes, 0);
        r.read_exact(&mut g2_raw_buf[..sc_bytes]).map_err(io_err)?;
        let sc_aff = deser_g2_chunk_unchecked_bw6(&g2_raw_buf[..sc_bytes])?;
        g2_checker.record_slice(&sc_aff);

        let mut acc_gy_g2 = Bw6G2Projective::zero();
        {
            let mut skip_bytes = 0usize;
            g2_raw_buf.clear();
            g2_scalars.clear();
            let gb_gm_scalars = cross_scalars
                .iter()
                .flat_map(|row| row.iter().take(2 * p.n - 1))
                .chain(tie_quot.iter().flat_map(|row| row.iter().take(p.n - 1)));
            for &c in gb_gm_scalars {
                if c.is_zero() {
                    skip_bytes += BW6_761_G2_COMPRESSED_BYTES;
                } else {
                    if skip_bytes > 0 {
                        skip_exact(r, skip_bytes, &mut skip_scratch)?;
                        skip_bytes = 0;
                    }
                    let old_len = g2_raw_buf.len();
                    g2_raw_buf.resize(old_len + BW6_761_G2_COMPRESSED_BYTES, 0);
                    r.read_exact(&mut g2_raw_buf[old_len..]).map_err(io_err)?;
                    g2_scalars.push(-c);
                    if g2_scalars.len() == DEC_G2_CHUNK_PTS {
                        let pts = deser_g2_chunk_unchecked_bw6(&g2_raw_buf)?;
                        g2_checker.record_slice(&pts);
                        acc_gy_g2 += msm_g2_bw6(&pts, &g2_scalars);
                        g2_raw_buf.clear();
                        g2_scalars.clear();
                    }
                }
            }
            if !g2_scalars.is_empty() {
                let pts = deser_g2_chunk_unchecked_bw6(&g2_raw_buf)?;
                g2_checker.record_slice(&pts);
                acc_gy_g2 += msm_g2_bw6(&pts, &g2_scalars);
                g2_raw_buf.clear();
                g2_scalars.clear();
            }
            if skip_bytes > 0 {
                skip_exact(r, skip_bytes, &mut skip_scratch)?;
            }
        }

        g2_checker.verify_and_reset()?;

        let mut g2_lam = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
        let mut g2_psi = Vec::with_capacity(p.k1);

        for k1 in 0..p.k1 {
            let mut acc_r1 = Bw6G2Projective::zero();
            let mut acc_r2 = Bw6G2Projective::zero();
            let mut acc_sc = Bw6G2Projective::zero();
            for (l_idx, &leg) in legs.iter().enumerate() {
                let w = Cell { k1, leg }.weight(p, &weights);
                if !w.is_zero() {
                    if w.is_one() {
                        acc_r1 += r1_x[l_idx];
                        acc_r2 += r2_x[l_idx];
                        acc_sc += &sc_aff[l_idx];
                    } else {
                        acc_r1 += r1_x[l_idx] * w;
                        acc_r2 += r2_x[l_idx] * w;
                        acc_sc += Bw6G2Projective::from(sc_aff[l_idx]) * w;
                    }
                }
            }
            g2_lam.push(acc_r1);
            g2_lam.push(acc_r2);
            g2_psi.push(acc_sc);
        }

        for j in 0..p.mq {
            g2_lam.push(qb_key[j]);
            g2_lam.push(qb_other[j]);
        }
        for slot in rb_sum.iter().take(p.wr) {
            g2_lam.push(*slot);
        }
        g2_lam.push(acc_gy_g2);

        let lam_val = Bw6761Groups::multi_pairing_g1_affine(&g1_lam_aff, &g2_lam);
        let psi_val = Bw6761Groups::multi_pairing_g1_affine(&g1_psi_aff, &g2_psi);
        Ok((lam_val, psi_val))
    };

    let (lam0, psi0) = eval_sector(r)?;
    let (lam1, psi1) = eval_sector(r)?;

    let gt = read_gt_bw6_761(r)?;
    if Bw6761Groups::gt_is_invalid(&lam0)
        || Bw6761Groups::gt_is_invalid(&lam1)
        || Bw6761Groups::gt_is_invalid(&psi0)
        || Bw6761Groups::gt_is_invalid(&psi1)
    {
        return Err(PraxisError::DecryptionError(
            "GT element must be non-zero".into(),
        ));
    }

    let cx = c_x(p, x);
    let h_prime = Bw6761Groups::gt_sub(
        &Bw6761Groups::gt_sub(&lam1, &Bw6761Groups::gt_scalar_mul(&gt, wk)),
        &Bw6761Groups::gt_scalar_mul(&psi1, i128_to_field::<Bw6Fr>(cx)),
    );
    let Some(t) = find_t_auto_windowed::<Bw6761Groups>(&h_prime, &psi1, p.n_vars, p.g, p.t_bound)
    else {
        return Ok(None);
    };
    let key_gt = Bw6761Groups::gt_scalar_mul(
        &Bw6761Groups::gt_sub(
            &lam0,
            &Bw6761Groups::gt_scalar_mul(&psi0, i128_to_field::<Bw6Fr>(cx + t)),
        ),
        wk.inverse().expect("wk != 0"),
    );

    Ok(Some(kdf.mask_msg::<Bw6761Groups>(&key_gt, &cm)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Blake3FormOracle, Blake3Kdf, PublicParams, QapData, Relation, RowPoints, decrypt, encrypt,
    };
    use ark_bn254::Fr;
    use ark_ff::One;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn checked_row_records_selected_points_in_wire_order() {
        fn check<P: SWCurveConfig>(
            point_bytes: usize,
            decode: impl Fn(&[u8]) -> Result<Affine<P>> + Sync,
        ) {
            let points = [1, 2, 3].map(|k| Affine::<P>::generator().mul_bigint([k]).into_affine());
            let slots = points.map(|p| {
                let mut bytes = Vec::new();
                p.serialize_compressed(&mut bytes).unwrap();
                bytes
            });
            for (len, stride) in [
                (17, 2),
                (PAR_FOLD_THRESHOLD + 1, 1),
                (DEC_ROW_FOLD_CHUNK_PTS + 17, 19),
            ] {
                let mut wire = Vec::new();
                let mut bits = Vec::new();
                let mut expected = Vec::new();
                for i in 0..len {
                    let selected = i % stride == 0;
                    bits.push(P::ScalarField::from(u64::from(selected)));
                    wire.extend_from_slice(&slots[i % slots.len()]);
                    if selected {
                        expected.push(points[i % points.len()]);
                    }
                }
                let mut recorded = Vec::new();
                let mut input = wire.as_slice();
                let mut buf = vec![0; len.min(DEC_ROW_FOLD_CHUNK_PTS) * point_bytes];
                let sum =
                    fold_checked_row(&mut input, &bits, &mut buf, point_bytes, &decode, |p| {
                        recorded.extend_from_slice(p)
                    })
                    .unwrap();
                assert_eq!(recorded, expected);
                assert_eq!(sum, expected.iter().sum::<Projective<P>>());
                assert!(input.is_empty());
            }
        }

        check(BN254_G2_COMPRESSED_BYTES, decode_g2);
        check(BW6_761_G1_COMPRESSED_BYTES, decode_bw6_g1);
        check(BW6_761_G2_COMPRESSED_BYTES, decode_bw6_g2);
    }

    /// The device row folds return what the CPU folds return, row by row, and fail where
    /// they fail; for G2 the subgroup check sees the same points. Rows hold distinct points,
    /// so the device sums them itself; the special rows (an identity, a row that starts
    /// with the same point twice) are the ones it hands back.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_row_folds_match_the_cpu_folds() {
        if crate::gpu::GpuContext::global().is_none() {
            assert!(!crate::groups::test_device_required(), "no CUDA device");
            return;
        }
        // Rows folded whole, several per launch, and rows long enough to be cut into chunks.
        for cols in [3000, 2 * DEVICE_FOLD_CHUNK_COLS + 808] {
            device_row_folds(cols);
        }
    }

    /// Regression test: calling `fold_rows_device` from a 1-thread rayon pool must not deadlock
    /// when the reader waits on the folder/finisher threads.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_row_folds_do_not_deadlock_on_single_thread_rayon_pool() {
        if crate::gpu::GpuContext::global().is_none() {
            assert!(!crate::groups::test_device_required(), "no CUDA device");
            return;
        }
        let (rows, cols) = (4usize, 3000usize);
        let bits: Vec<Fr> = (0..cols)
            .map(|c| if c % 3 == 0 { Fr::zero() } else { Fr::one() })
            .collect();
        let mut g1 = Vec::new();
        let mut p1 = G1Projective::zero();
        for _ in 0..rows * cols {
            p1 += G1Affine::generator();
            p1.into_affine().serialize_compressed(&mut g1).unwrap();
        }
        let mut cpu_buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G1_COMPRESSED_BYTES];
        let want: Vec<G1Projective> = {
            let mut cur = g1.as_slice();
            (0..rows)
                .map(|_| fold_g1_row(&mut cur, &bits, &mut cpu_buf).unwrap())
                .collect()
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let got = pool.install(|| {
            assert!(!can_overlap_device_work());
            let mut cur = g1.as_slice();
            let mut buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G1_COMPRESSED_BYTES];
            fold_g1_rows(&mut cur, &bits, rows, &mut buf).unwrap()
        });
        assert_eq!(got, want);
    }

    /// Regression test: if the reader panics after submitting a launch inside `fold_rows_device`,
    /// both worker threads must still be joined cooperatively before resuming the unwind so a
    /// single-thread rayon pool does not deadlock when either worker needs the pool.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn fold_rows_device_reader_panic_joins_cooperatively_on_single_thread_rayon_pool() {
        struct PanicOnSecondRead {
            calls: usize,
        }
        impl Read for PanicOnSecondRead {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.calls += 1;
                if self.calls == 1 {
                    buf.fill(0);
                    Ok(buf.len())
                } else {
                    panic!("reader panicked after first submission");
                }
            }
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        // More than `DEVICE_FOLD_CHUNK_COLS` so `fold_rows_device` emits two launches.
        let bits = vec![Fr::one(); DEVICE_FOLD_CHUNK_COLS + 1];
        let mut reader = PanicOnSecondRead { calls: 0 };
        let outcome = pool.install(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fold_rows_device::<_, ark_bn254::g1::Config, _, _>(
                    &mut reader,
                    &bits,
                    1,
                    1,
                    1,
                    |_raw, _bits, _groups| (),
                    |(), _groups| {
                        let sum: u64 = pool.install(|| (0..10_000u64).into_par_iter().sum());
                        assert_eq!(sum, 49_995_000);
                    },
                    |(), _raw, _bits, groups| {
                        let sum: u64 = pool.install(|| (0..10_000u64).into_par_iter().sum());
                        assert_eq!(sum, 49_995_000);
                        Ok(vec![G1Projective::zero(); groups])
                    },
                    |_raw, _bits| Ok(()),
                );
            }))
        });
        let err = outcome.expect_err("reader panic must propagate");
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| err.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            msg.contains("reader panicked after first submission"),
            "unexpected panic payload: {msg:?}"
        );
    }

    /// Koshelev v5 G1 and G2 device row folds match CPU folds across valid rows, identity points,
    /// non-multiple-of-3 tails, and malformed records.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_koshelev_row_folds_match_cpu() {
        if crate::gpu::GpuContext::global().is_none() {
            assert!(!crate::groups::test_device_required(), "no CUDA device");
            return;
        }
        let (rows, cols) = (4usize, 3002usize); // 3002 % 3 == 2 tests the tail path
        let bits: Vec<Fr> = (0..cols)
            .map(|c| if c % 5 == 0 { Fr::zero() } else { Fr::one() })
            .collect();

        // Build valid Koshelev G1 rows, with an identity injected into row 1.
        let mut g1_pts = Vec::with_capacity(rows * cols);
        let mut p1 = G1Projective::zero();
        for _ in 0..rows * cols {
            p1 += G1Affine::generator();
            g1_pts.push(p1.into_affine());
        }
        g1_pts[cols + 7] = G1Affine::identity();

        let mut g1_wire = Vec::new();
        let mut row_wire = Vec::new();
        for row in g1_pts.chunks_exact(cols) {
            let n_triples = cols / 3;
            crate::koshelev::compress_g1_triples_into(&row[..n_triples * 3], &mut row_wire)
                .unwrap();
            g1_wire.extend_from_slice(&row_wire);
            for pt in &row[n_triples * 3..] {
                pt.serialize_compressed(&mut g1_wire).unwrap();
            }
        }
        let mut cpu_buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G1_COMPRESSED_BYTES];
        let want_g1: Vec<G1Projective> = {
            let mut cur = g1_wire.as_slice();
            (0..rows)
                .map(|_| fold_g1_row_koshelev(&mut cur, &bits, &mut cpu_buf).unwrap())
                .collect()
        };
        let got_g1 = {
            let mut cur = g1_wire.as_slice();
            fold_g1_rows_as(&mut cur, &bits, rows, &mut cpu_buf, true).unwrap()
        };
        assert_eq!(got_g1, want_g1);

        // Corrupt a selected Koshelev G1 record and ensure device path errors like CPU.
        let mut bad_g1 = g1_wire.clone();
        bad_g1[96..192].fill(0xff);
        assert!(fold_g1_rows_as(&mut bad_g1.as_slice(), &bits, rows, &mut cpu_buf, true).is_err());

        // Build valid Koshelev G2 rows, with an identity injected into row 2.
        let mut g2_pts = Vec::with_capacity(rows * cols);
        let mut p2 = G2Projective::zero();
        for _ in 0..rows * cols {
            p2 += G2Affine::generator();
            g2_pts.push(p2.into_affine());
        }
        g2_pts[2 * cols + 11] = G2Affine::identity();
        let mut g2_wire = Vec::new();
        crate::koshelev::compress_g2_into(&g2_pts, &mut g2_wire).unwrap();

        let mut cpu_g2_buf = vec![0u8; DEC_ROW_FOLD_CHUNK_PTS * BN254_G2_COMPRESSED_BYTES];
        let mut cpu_checker = G2SubgroupChecker::new();
        let want_g2: Vec<G2Projective> = {
            let mut cur = g2_wire.as_slice();
            (0..rows)
                .map(|_| {
                    fold_g2_row(
                        &mut cur,
                        &bits,
                        &mut cpu_g2_buf,
                        &mut cpu_checker,
                        false,
                        true,
                    )
                    .unwrap()
                })
                .collect()
        };
        cpu_checker.verify_and_reset().unwrap();

        let mut dev_checker = G2SubgroupChecker::new();
        let got_g2 = {
            let mut cur = g2_wire.as_slice();
            fold_g2_rows(
                &mut cur,
                &bits,
                rows,
                &mut cpu_g2_buf,
                &mut dev_checker,
                false,
                true,
            )
            .unwrap()
        };
        dev_checker.verify_and_reset().unwrap();
        assert_eq!(got_g2, want_g2);

        // Corrupt a selected Koshelev G2 slot and ensure device path errors like CPU.
        let mut bad_g2 = g2_wire.clone();
        bad_g2[64..128].fill(0xff);
        let mut bad_checker = G2SubgroupChecker::new();
        assert!(
            fold_g2_rows(
                &mut bad_g2.as_slice(),
                &bits,
                rows,
                &mut cpu_g2_buf,
                &mut bad_checker,
                false,
                true,
            )
            .is_err()
        );
    }

    /// Chunks decoded on a device give the points and errors of the CPU decoder, for the
    /// special and malformed slots of [`fold_variants`].
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn device_chunk_decoding_matches_the_cpu() {
        if crate::gpu::GpuContext::global().is_none() {
            assert!(!crate::groups::test_device_required(), "no CUDA device");
            return;
        }
        let (rows, cols) = (5usize, 3000usize);
        let mut g1 = Vec::new();
        let mut g2 = Vec::new();
        let mut p1 = G1Projective::zero();
        let mut p2 = G2Projective::zero();
        for _ in 0..rows * cols {
            p1 += G1Affine::generator();
            p2 += G2Affine::generator();
            p1.into_affine().serialize_compressed(&mut g1).unwrap();
            p2.into_affine().serialize_compressed(&mut g2).unwrap();
        }
        let valid = |slot: &[u8]| decode_g1(slot).is_ok();
        for (v, (wire, ..)) in fold_variants(&g1, cols, BN254_G1_COMPRESSED_BYTES, &valid)
            .iter()
            .enumerate()
        {
            let want = decode_point_chunk::<BN254_G1_COMPRESSED_BYTES, _>(wire, decode_g1);
            let got = decode_chunk_device(wire, BN254_G1_COMPRESSED_BYTES, decode_g1, |ctx, s| {
                crate::gpu::cuda_decompress_g1(ctx, s)
            })
            .expect("device decoding");
            assert_eq!(
                got.map_err(|e| format!("{e:?}")),
                want.map_err(|e| format!("{e:?}")),
                "G1 variant {v}"
            );
        }
        let valid = |slot: &[u8]| decode_g2(slot).is_ok();
        for (v, (wire, ..)) in fold_variants(&g2, cols, BN254_G2_COMPRESSED_BYTES, &valid)
            .iter()
            .enumerate()
        {
            let want = decode_point_chunk::<BN254_G2_COMPRESSED_BYTES, _>(wire, decode_g2);
            let got = decode_chunk_device(wire, BN254_G2_COMPRESSED_BYTES, decode_g2, |ctx, s| {
                crate::gpu::cuda_decompress_g2(ctx, s)
            })
            .expect("device decoding");
            assert_eq!(
                got.map_err(|e| format!("{e:?}")),
                want.map_err(|e| format!("{e:?}")),
                "G2 variant {v}"
            );
        }
    }

    /// Wire images of rows to fold, each with whether a selected slot is not a point and
    /// whether every point is in the subgroup: the rows as they are, rows with valid slots
    /// the device formulas do not cover, and rows with one selected slot that is malformed
    /// in a way the device must notice by itself. `valid` is the CPU decoder's verdict.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn fold_variants(
        wire: &[u8],
        cols: usize,
        slot: usize,
        valid: &dyn Fn(&[u8]) -> bool,
    ) -> Vec<(Vec<u8>, bool, bool)> {
        let at = |row: usize, col: usize| (row * cols + col) * slot;
        let mut special = wire.to_vec();
        special[at(1, 0)..at(1, 1)].fill(0);
        special[at(1, 1) - 1] = 0x40;
        special.copy_within(at(3, 0)..at(3, 1), at(3, 2));
        special[at(4, 1)..at(4, 2)].fill(0xff);
        let mut out = vec![(wire.to_vec(), false, true), (special, false, true)];
        // Not canonical, with both flags set.
        let mut corrupt = wire.to_vec();
        corrupt[at(2, 3)..at(2, 4)].fill(0xff);
        out.push((corrupt, true, true));
        // A canonical x with no y on the curve.
        let mut corrupt = wire.to_vec();
        let no_y = (0..=255u8)
            .find(|&b| {
                corrupt[at(2, 3)] = b;
                !valid(&corrupt[at(2, 3)..at(2, 4)])
            })
            .is_some();
        assert!(no_y);
        out.push((corrupt, true, true));
        // The first coordinate is the modulus: one past the largest canonical value.
        let modulus = ark_ff::BigInteger::to_bytes_le(&ark_bn254::Fq::MODULUS);
        let mut corrupt = wire.to_vec();
        let flags = corrupt[at(2, 3) + 31] & 0xc0;
        corrupt[at(2, 3)..at(2, 3) + 32].copy_from_slice(&modulus);
        if slot == BN254_G1_COMPRESSED_BYTES {
            corrupt[at(2, 3) + 31] |= flags;
        }
        out.push((corrupt, true, true));
        if slot == BN254_G2_COMPRESSED_BYTES {
            // A bit above the field in the coordinate that carries no flags.
            let mut corrupt = wire.to_vec();
            corrupt[at(2, 3) + 31] |= 0x80;
            out.push((corrupt, true, true));
            // A curve point whose right-hand side `x^3 + b` has no imaginary part, which the
            // device's square root leaves to the CPU: with `x = t + s u`, that part is
            // `3 t^2 s - s^3 + b.c1`.
            let b = <ark_bn254::g2::Config as SWCurveConfig>::COEFF_B;
            let x = (1u64..)
                .find_map(|s| {
                    let s = ark_bn254::Fq::from(s);
                    ((s.square() * s - b.c1) / (ark_bn254::Fq::from(3u64) * s))
                        .sqrt()
                        .map(|t| ark_bn254::Fq2::new(t, s))
                })
                .expect("some s gives a square");
            let point = G2Affine::get_point_from_x_unchecked(x, false)
                .expect("every element of Fq is a square in Fq2");
            let mut real_rhs = wire.to_vec();
            point
                .serialize_compressed(&mut real_rhs[at(2, 3)..at(2, 4)])
                .unwrap();
            out.push((
                real_rhs,
                false,
                point.is_in_correct_subgroup_assuming_on_curve(),
            ));
        }
        out
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    fn device_row_folds(cols: usize) {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(11);
        let rows = 5usize;
        let bits: Vec<Fr> = (0..cols).map(|i| Fr::from(u64::from(i % 3 != 1))).collect();

        let mut wire = Vec::new();
        let mut point = G1Affine::generator() * Fr::from(rng.r#gen::<u128>());
        for _ in 0..rows * cols {
            point += G1Affine::generator();
            point.into_affine().serialize_compressed(&mut wire).unwrap();
        }
        let valid = |slot: &[u8]| decode_g1(slot).is_ok();
        for (v, (wire, rejects, _)) in fold_variants(&wire, cols, BN254_G1_COMPRESSED_BYTES, &valid)
            .iter()
            .enumerate()
        {
            // The whole stream, and one that ends inside the last row: there the device has
            // read past the malformed slot and must still report it as the CPU does.
            for len in [wire.len(), wire.len() - 7] {
                let mut input = &wire[..len];
                let mut buf = vec![0; cols * BN254_G1_COMPRESSED_BYTES];
                let want: Result<Vec<G1Projective>> = (0..rows)
                    .map(|_| fold_g1_row(&mut input, &bits, &mut buf))
                    .collect();
                let mut input = &wire[..len];
                let got = fold_g1_rows(&mut input, &bits, rows, &mut buf);
                assert_eq!(
                    want.is_err(),
                    *rejects || len < wire.len(),
                    "G1 variant {v}, {cols} columns"
                );
                assert_eq!(
                    got.map_err(|e| format!("{e:?}")),
                    want.map_err(|e| format!("{e:?}")),
                    "G1 variant {v}, {cols} columns, {len} bytes"
                );
            }
        }

        let mut wire = Vec::new();
        let mut point = G2Affine::generator() * Fr::from(rng.r#gen::<u128>());
        for _ in 0..rows * cols {
            point += G2Affine::generator();
            point.into_affine().serialize_compressed(&mut wire).unwrap();
        }
        let valid = |slot: &[u8]| decode_g2(slot).is_ok();
        for (v, (wire, rejects, in_subgroup)) in
            fold_variants(&wire, cols, BN254_G2_COMPRESSED_BYTES, &valid)
                .iter()
                .enumerate()
        {
            for len in [wire.len(), wire.len() - 7] {
                let mut input = &wire[..len];
                let mut buf = vec![0; cols * BN254_G2_COMPRESSED_BYTES];
                let mut cpu_checker = G2SubgroupChecker::new();
                let want: Result<Vec<G2Projective>> = (0..rows)
                    .map(|_| {
                        fold_g2_row(&mut input, &bits, &mut buf, &mut cpu_checker, false, false)
                    })
                    .collect();
                let mut input = &wire[..len];
                let mut checker = G2SubgroupChecker::new();
                let got = fold_g2_rows(
                    &mut input,
                    &bits,
                    rows,
                    &mut buf,
                    &mut checker,
                    false,
                    false,
                );
                let mut input = &wire[..len];
                let mut unchecked = G2SubgroupChecker::new();
                let skipped = fold_g2_rows(
                    &mut input,
                    &bits,
                    rows,
                    &mut buf,
                    &mut unchecked,
                    true,
                    false,
                );
                let want = want.map_err(|e| format!("{e:?}"));
                assert_eq!(
                    skipped.map_err(|e| format!("{e:?}")),
                    want,
                    "G2 variant {v}, {cols} columns, {len} bytes, check skipped"
                );
                let rejected = want.is_err();
                assert_eq!(
                    rejected,
                    *rejects || len < wire.len(),
                    "G2 variant {v}, {cols} columns"
                );
                assert_eq!(
                    got.map_err(|e| format!("{e:?}")),
                    want,
                    "G2 variant {v}, {cols} columns, {len} bytes"
                );
                if !rejected && *in_subgroup {
                    // Every point is in the subgroup, so the check passes on both paths.
                    cpu_checker.verify_and_reset().unwrap();
                    checker.verify_and_reset().unwrap();
                }
            }
        }

        // A selected point outside the subgroup must fail the check that the device fed.
        let outside = (1u64..)
            .filter_map(|x| G2Affine::get_point_from_x_unchecked(ark_bn254::Fq2::from(x), false))
            .find(|p| !p.is_in_correct_subgroup_assuming_on_curve())
            .expect("a curve point outside G2");
        let at = 2 * cols * BN254_G2_COMPRESSED_BYTES;
        outside
            .serialize_compressed(&mut wire[at..at + BN254_G2_COMPRESSED_BYTES])
            .unwrap();
        let mut input = wire.as_slice();
        let mut buf = vec![0; cols * BN254_G2_COMPRESSED_BYTES];
        let mut checker = G2SubgroupChecker::new();
        fold_g2_rows(
            &mut input,
            &bits,
            rows,
            &mut buf,
            &mut checker,
            false,
            false,
        )
        .unwrap();
        assert!(checker.verify_and_reset().is_err());
        // With the check skipped nothing reaches the checker.
        let mut input = wire.as_slice();
        let mut unchecked = G2SubgroupChecker::new();
        fold_g2_rows(
            &mut input,
            &bits,
            rows,
            &mut buf,
            &mut unchecked,
            true,
            false,
        )
        .unwrap();
        unchecked.verify_and_reset().unwrap();
    }

    #[test]
    fn main_bn254_wire_size_is_about_7_88_gib() {
        let p = Params::main_bn254();
        let bytes = wire_byte_len(&p);
        let gib = (bytes as f64) / ((1u64 << 30) as f64);
        // Compressed BN254 G1=32B, G2=64B gives ~7.88 GiB matching Table 4 of the Praxis paper!
        assert!(
            (7.5..=8.2).contains(&gib),
            "expected ~7.88 GiB ciphertext at Params.main, got {gib:.3} GiB ({bytes} bytes)"
        );
    }

    #[test]
    fn wire_roundtrip_preserves_bn254_ciphertext_and_decrypts() {
        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = QapData::from_relation(&params, pts, &rel).unwrap();
        let pp = PublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x9999);
        let msg = *b"streaming-wire-roundtrip-bn254!!";
        let ct =
            encrypt::<Bn254Groups, _, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &msg, &mut rng)
                .unwrap();

        let mut buf = Vec::new();
        write_ciphertext_bn254(&mut buf, &params, &ct).unwrap();
        assert_eq!(buf.len(), wire_byte_len(&params));

        let decoded = read_ciphertext_bn254(&mut buf.as_slice(), &params).unwrap();
        let plain =
            decrypt::<Bn254Groups, _, _>(&pp, &Blake3FormOracle, &Blake3Kdf, &decoded, &witness)
                .unwrap()
                .expect("decoded ciphertext must decrypt");
        assert_eq!(plain, msg);
    }

    #[test]
    fn streaming_encrypt_matches_buffered_bytes_and_streaming_decrypt_recovers_msg() {
        use crate::encrypt_with_coins;
        use crate::qap::SparseQap;

        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let dense_qap = QapData::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp_dense = PublicParams::setup(params.clone(), rel.clone(), dense_qap).unwrap();
        let pp_sparse = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0xABCD_EF01);
        let seed = [0x55u8; 32];
        let coins = Coins::sample_valid(&pp_dense, &mut rng);
        let msg = *b"true-streaming-encrypt-decrypt!!";

        // Buffered path
        let ct = encrypt_with_coins::<Bn254Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut buffered_bytes = Vec::new();
        write_ciphertext_bn254(&mut buffered_bytes, &params, &ct).unwrap();

        // Streaming path
        let mut streamed_bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut streamed_bytes,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();

        assert_eq!(
            streamed_bytes, buffered_bytes,
            "streaming wire bytes must match buffered bytes bit-for-bit"
        );

        // Constant-RAM streaming decryption
        let recovered = decrypt_streaming_bn254(
            &mut streamed_bytes.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("streaming decrypt must recover exact message");
        assert_eq!(recovered, msg);

        // QP and RP must span several chunks here, and no memory preset changes the
        // ciphertext or the recovered message.
        assert!(params.e1 > DEC_G1_MSM_CHUNK_PTS + DEC_G1_STREAM_DEPTH * DEC_G1_MSM_CHUNK_PTS);
        assert!((params.u - 1) * params.e1p > DEC_G1_MSM_CHUNK_PTS);
        for memory in MemoryPreset::ALL {
            let mut bytes = Vec::new();
            encrypt_bn254_rows(
                &mut bytes,
                &pp_sparse,
                &Blake3FormOracle,
                &Blake3Kdf,
                &msg,
                (seed, &coins),
                Bn254Rows::Full,
                memory,
            )
            .unwrap();
            assert!(
                bytes == streamed_bytes,
                "ciphertext differs at memory={memory}"
            );
            let recovered = decrypt_streaming_bn254_with_options(
                &mut streamed_bytes.as_slice(),
                &pp_sparse,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness,
                DecryptOptions {
                    memory,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(recovered, Some(msg), "memory={memory}");
        }
    }

    /// `g` is large enough here for the `6 * sigma_t` window to exceed the small-range BSGS
    /// threshold, so `Medium` and `High` really search with the table while `Low` runs Kangaroo.
    #[test]
    fn decrypt_memory_presets_agree_when_the_table_search_runs() {
        use crate::qap::SparseQap;
        use crate::search::{TABLE_SEARCHES, dlog_table_max_bytes};
        use std::sync::atomic::Ordering;

        let params = Params::for_bn254_circuit(5, 4, 4, 16, 4, 4, 2, 2, 2, 500_001).unwrap();
        let table_bytes = |memory: MemoryPreset| {
            dlog_table_max_bytes(
                params.n_vars,
                params.g,
                params.t_bound,
                memory.decrypt_table_cap_bytes(),
            )
        };
        assert_eq!(table_bytes(MemoryPreset::Low), 0);
        assert!(table_bytes(MemoryPreset::Medium) > 0);
        assert!(table_bytes(MemoryPreset::High) > 0);

        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(5, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, false, false, true]);
        let pts = RowPoints::construct_bn254(&params).unwrap();
        let qap = SparseQap::new(&params, pts).unwrap();
        let pp = SparsePublicParams::setup(params.clone(), rel, qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x7ab1e);
        for round in 0u8..3 {
            let msg = [round.wrapping_mul(37) ^ 0x5a; 32];
            let mut bytes = Vec::new();
            encrypt_streaming_bn254(
                &mut bytes,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &msg,
                &mut rng,
            )
            .unwrap();
            for memory in MemoryPreset::ALL {
                let before = TABLE_SEARCHES.load(Ordering::Relaxed);
                let recovered = decrypt_streaming_bn254_with_options(
                    &mut bytes.as_slice(),
                    &pp,
                    &Blake3FormOracle,
                    &Blake3Kdf,
                    &witness,
                    DecryptOptions {
                        memory,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(recovered, Some(msg), "round={round} memory={memory}");
                if table_bytes(memory) > 0 {
                    assert!(
                        TABLE_SEARCHES.load(Ordering::Relaxed) > before,
                        "memory={memory} did not search with the table"
                    );
                }
            }
        }
    }

    #[test]
    fn unaligned_n_buffered_and_streaming_roundtrip_and_non_send_oracle() {
        use crate::forms::FormMatrix;
        use crate::qap::SparseQap;
        use crate::{decrypt, encrypt_with_coins};
        use std::rc::Rc;

        // n_vars = 5, ring_d = 4 -> cols = 2, cols * ring_d = 8 > 5 (unaligned N)
        let params = Params::for_bn254_circuit(5, 4, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(5, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, false, false, true]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let dense_qap = QapData::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp_dense = PublicParams::setup(params.clone(), rel.clone(), dense_qap).unwrap();
        let pp_sparse = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x1357_2468);
        let seed = [0x88u8; 32];
        let coins = Coins::sample_valid(&pp_dense, &mut rng);
        let msg = *b"unaligned-n-streaming-roundtrip!";

        // Deliberately non-Send/non-Sync custom FormOracle using default trait fallbacks
        struct CustomOracle {
            _not_send: Rc<()>,
        }
        impl FormOracle for CustomOracle {
            fn sample_forms(&self, params: &Params, seed: &Seed) -> FormMatrix {
                Blake3FormOracle.sample_forms(params, seed)
            }
        }
        let custom = CustomOracle {
            _not_send: Rc::new(()),
        };

        let ct = encrypt_with_coins::<Bn254Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut buffered_bytes = Vec::new();
        write_ciphertext_bn254(&mut buffered_bytes, &params, &ct).unwrap();

        let mut streamed_bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut streamed_bytes,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(streamed_bytes, buffered_bytes);

        let mut custom_bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut custom_bytes,
            &pp_sparse,
            &custom,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(custom_bytes, buffered_bytes);

        let dec_buf =
            decrypt::<Bn254Groups, _, _>(&pp_dense, &Blake3FormOracle, &Blake3Kdf, &ct, &witness)
                .unwrap()
                .expect("buffered decrypt must succeed");
        assert_eq!(dec_buf, msg);

        let dec_stream = decrypt_streaming_bn254(
            &mut streamed_bytes.as_slice(),
            &pp_sparse,
            &custom,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("streaming decrypt with custom oracle must succeed");
        assert_eq!(dec_stream, msg);
    }

    fn setup_toy_sparse_stream() -> (
        Params,
        SparsePublicParams,
        Vec<Fr>,
        Msg,
        Seed,
        Coins,
        Vec<u8>,
    ) {
        use crate::qap::SparseQap;

        let params = Params::toy_bn254();
        let mut rel = Relation::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        rel.gates[0].linear = vec![(3, Fr::one())];
        let witness = Relation::<Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::construct_bn254(&params).unwrap();
        let sparse_qap = SparseQap::new(&params, pts).unwrap();
        let pp = SparsePublicParams::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0xDECA_FBAD);
        let seed = [0x42u8; 32];
        let coins = Coins::sample_valid_sparse(&pp, &mut rng);
        let msg = *b"g2-subgroup-security-test-vector";
        let mut bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut bytes,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        (params, pp, witness, msg, seed, coins, bytes)
    }

    fn find_wrong_subgroup_g2_point() -> G2Affine {
        use ark_bn254::{Fq, Fq2};
        for k in 1u64..10_000 {
            let x = Fq2::new(Fq::from(k), Fq::one());
            if let Some(q) = G2Affine::get_point_from_x_unchecked(x, false)
                && q.is_on_curve()
                && !q.is_in_correct_subgroup_assuming_on_curve()
            {
                return q;
            }
        }
        panic!("failed to find wrong-subgroup G2 point");
    }

    #[test]
    fn decrypt_streaming_rejects_off_curve_g2_point() {
        use ark_bn254::{Fq, Fq2};
        use ark_ec::short_weierstrass::SWFlags;
        use ark_serialize::CanonicalSerializeWithFlags;

        let (params, pp, witness, _msg, _seed, _coins, mut bytes) = setup_toy_sparse_stream();
        let g2_plain_offset = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;

        // 1. Wire-level off-curve compressed x (no sqrt for x^3 + b in Fq2)
        let bad_x = (1u64..10_000)
            .map(|k| Fq2::new(Fq::from(k), Fq::zero()))
            .find(|&x| G2Affine::get_ys_from_x_unchecked(x).is_none())
            .expect("must find x with x^3 + b non-residue");
        let mut bad_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        bad_x
            .serialize_with_flags(&mut bad_bytes, SWFlags::YIsPositive)
            .unwrap();
        assert_eq!(bad_bytes.len(), BN254_G2_COMPRESSED_BYTES);

        bytes[g2_plain_offset..g2_plain_offset + BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&bad_bytes);
        let res = decrypt_streaming_bn254(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        );
        assert!(res.is_err(), "off-curve G2 x coordinate must be rejected");

        // 2. Direct validate_g2_affine defense-in-depth check on bad (x, y)
        let g2_gen = G2Affine::generator();
        let bad_pt = G2Affine::new_unchecked(g2_gen.x, g2_gen.y + Fq2::one());
        assert!(!bad_pt.is_on_curve());
        assert!(validate_g2_affine(bad_pt).is_err());
    }

    #[test]
    fn decrypt_streaming_rejects_single_wrong_subgroup_g2_point() {
        let (params, pp, witness, _msg, _seed, _coins, mut bytes) = setup_toy_sparse_stream();
        let g2_plain_offset = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;
        let q = find_wrong_subgroup_g2_point();

        let mut q_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        q.serialize_compressed(&mut q_bytes).unwrap();
        bytes[g2_plain_offset..g2_plain_offset + BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&q_bytes);

        let res = decrypt_streaming_bn254(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        );
        assert!(
            res.is_err(),
            "single on-curve wrong-subgroup G2 point must be rejected"
        );
    }

    #[test]
    fn decrypt_streaming_rejects_cancelling_wrong_subgroup_g2_pair() {
        let (params, pp, witness, _msg, _seed, _coins, mut bytes) = setup_toy_sparse_stream();
        let g2_plain_offset = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;
        // witness is [1, 1, 1, 1, 0], so R1[0][0] and R1[0][1] both have x[0] == x[1] == 1,
        // meaning Q + (-Q) = 0 in the folded R1 accumulator, defeated by random 128-bit RLC.
        assert!(witness[0].is_one() && witness[1].is_one());
        let q = find_wrong_subgroup_g2_point();
        let neg_q = -q;

        let mut q_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        let mut neg_q_bytes = Vec::with_capacity(BN254_G2_COMPRESSED_BYTES);
        q.serialize_compressed(&mut q_bytes).unwrap();
        neg_q.serialize_compressed(&mut neg_q_bytes).unwrap();

        bytes[g2_plain_offset..g2_plain_offset + BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&q_bytes);
        bytes[g2_plain_offset + BN254_G2_COMPRESSED_BYTES
            ..g2_plain_offset + 2 * BN254_G2_COMPRESSED_BYTES]
            .copy_from_slice(&neg_q_bytes);

        let res = decrypt_streaming_bn254(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        );
        assert!(
            res.is_err(),
            "cancelling (Q, -Q) wrong-subgroup G2 pair must be rejected"
        );
    }

    #[test]
    fn decrypt_streaming_rejects_truncated_skipped_stream() {
        use crate::forms::FormMatrix;

        let (params, pp, witness, msg, seed, coins, bytes) = setup_toy_sparse_stream();
        let n_cols = params.n_vars + 1;
        let n_legs = leg_list(&params).len();
        let n_cells = cell_list(&params).len();

        // 1. Truncate inside skipped totL1 / totL2 section
        let tot_l1_start = WIRE_HEADER_BYTES + (2 * params.k1 * n_cols) * BN254_G1_COMPRESSED_BYTES;
        let trunc_tot_l = &bytes[..tot_l1_start + BN254_G1_COMPRESSED_BYTES / 2];
        assert!(
            decrypt_streaming_bn254(
                &mut &*trunc_tot_l,
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err(),
            "truncated stream inside skipped totL1 must error"
        );

        // 2. Construct a sparse-weight FormOracle (only const_col[0][0] = 1, rest 0 => wk = 1,
        //    all cell.exp > 0 weights and tail GB/GM entries are 0) to hit skipped QB/RB/GB!
        struct SparseZeroWeightOracle;
        impl FormOracle for SparseZeroWeightOracle {
            fn sample_forms(&self, p: &Params, _seed: &Seed) -> FormMatrix {
                let mut const_col = vec![vec![Fr::zero(); p.ring_d]; p.rows];
                const_col[0][0] = Fr::one();
                let mat = vec![vec![vec![Fr::zero(); p.ring_d]; p.cols]; p.rows];
                FormMatrix { const_col, mat }
            }
        }
        let mut sparse_bytes = Vec::new();
        encrypt_streaming_bn254_with_coins(
            &mut sparse_bytes,
            &pp,
            &SparseZeroWeightOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        // Untruncated stream with trailing skipped entries must decrypt cleanly
        let recovered = decrypt_streaming_bn254(
            &mut sparse_bytes.as_slice(),
            &pp,
            &SparseZeroWeightOracle,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("full sparse-weight stream must decrypt");
        assert_eq!(recovered, msg);

        let g2_plain_start = WIRE_HEADER_BYTES + count_g1(&params) * BN254_G1_COMPRESSED_BYTES;
        let qb_start =
            g2_plain_start + (2 * n_legs * n_cols + 2 * n_legs) * BN254_G2_COMPRESSED_BYTES;
        let rb_start = qb_start + n_cells * params.mq * BN254_G2_COMPRESSED_BYTES;
        let gb_start = rb_start + (n_cells * params.wr + n_legs) * BN254_G2_COMPRESSED_BYTES;

        // Truncate inside skipped QB (cell 1+), skipped RB (cell 1+), and skipped GB (tail)
        for (name, cut) in [
            ("QB", qb_start + params.mq * BN254_G2_COMPRESSED_BYTES + 16),
            ("RB", rb_start + params.wr * BN254_G2_COMPRESSED_BYTES + 16),
            (
                "GB",
                gb_start + (5 * (2 * params.n - 1) - 1) * BN254_G2_COMPRESSED_BYTES + 16,
            ),
        ] {
            let res = decrypt_streaming_bn254(
                &mut &sparse_bytes[..cut],
                &pp,
                &SparseZeroWeightOracle,
                &Blake3Kdf,
                &witness,
            );
            assert!(
                res.is_err(),
                "truncated stream inside skipped {name} must error"
            );
        }
    }

    /// The stream ends after QP/RP chunks were handed to the MSM thread: the read failure is
    /// reported and the MSM thread, which is still waiting for points, is released.
    #[test]
    fn decrypt_streaming_reports_a_stream_that_ends_inside_qp_or_rp() {
        let (params, pp, witness, _msg, _seed, _coins, bytes) = setup_toy_sparse_stream();
        let n_cols = params.n_vars + 1;
        let rp_pts = (params.u - 1) * params.e1p;
        // More chunks than the hand-off queue holds, in both sections.
        assert!(params.e1 > (DEC_G1_STREAM_DEPTH + 1) * DEC_G1_MSM_CHUNK_PTS);
        assert!(rp_pts > DEC_G1_MSM_CHUNK_PTS);
        let qp_start = WIRE_HEADER_BYTES
            + (2 * params.k1 * n_cols + 2 * params.k1) * BN254_G1_COMPRESSED_BYTES;
        for (name, pts) in [
            ("QP", (DEC_G1_STREAM_DEPTH + 1) * DEC_G1_MSM_CHUNK_PTS),
            ("RP", params.e1 + DEC_G1_MSM_CHUNK_PTS),
        ] {
            let cut = qp_start + pts * BN254_G1_COMPRESSED_BYTES + 16;
            let res = decrypt_streaming_bn254(
                &mut &bytes[..cut],
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness,
            );
            assert!(
                matches!(&res, Err(PraxisError::DecryptionError(e)) if e.starts_with("read failed")),
                "stream ending inside {name}: {res:?}"
            );
        }
    }

    #[test]
    fn decrypt_streaming_koshelev_roundtrip_and_truncation_inside_qp_or_rp() {
        let (params, pp, witness, msg, seed, coins, _) = setup_toy_sparse_stream();
        let mut bytes = Vec::new();
        encrypt_streaming_bn254_koshelev_with_coins(
            &mut bytes,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let recovered = decrypt_streaming_bn254_koshelev(
            &mut bytes.as_slice(),
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("Koshelev v5 streaming decrypt must recover exact message");
        assert_eq!(recovered, msg);

        let g1_chunk = (DEC_G1_MSM_CHUNK_PTS / 3).max(1) * 3;
        assert!(params.e1 > (DEC_G1_STREAM_DEPTH + 1) * g1_chunk);
        let rp_pts = (params.u - 1) * params.e1p;
        assert!(rp_pts > g1_chunk);
        let g1_cols = Bn254Rows::koshelev(&params, &pp.relation)
            .unwrap()
            .columns(&params);
        let qp_start = WIRE_HEADER_BYTES
            + (2 * params.k1 * g1_cols + 2 * params.k1) * BN254_G1_COMPRESSED_BYTES;
        for (name, pts) in [
            ("QP", (DEC_G1_STREAM_DEPTH + 1) * g1_chunk),
            ("RP", params.e1 + g1_chunk),
        ] {
            let cut = qp_start + pts * BN254_G1_COMPRESSED_BYTES + 16;
            let res = decrypt_streaming_bn254_koshelev(
                &mut &bytes[..cut],
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness,
            );
            assert!(
                matches!(&res, Err(PraxisError::DecryptionError(e)) if e.starts_with("read failed")),
                "Koshelev stream ending inside {name}: {res:?}"
            );
        }
    }

    #[test]
    fn read_ciphertext_bn254_truncated_max_safe_params_fails_immediately_without_large_reserve() {
        let max_safe_params =
            Params::for_bn254_circuit(15_999_998, 115_447, 1024, 65_536, 64, 256, 128, 1, 1, 5)
                .unwrap();
        let mut header_only = Vec::with_capacity(WIRE_HEADER_BYTES);
        header_only.extend_from_slice(&WIRE_MAGIC);
        header_only.extend_from_slice(&WIRE_VERSION.to_le_bytes());
        header_only.extend_from_slice(&params_fingerprint(&max_safe_params));
        header_only.extend_from_slice(&[0u8; 32]); // seed
        header_only.extend_from_slice(&[0u8; 32]); // cm
        assert_eq!(header_only.len(), WIRE_HEADER_BYTES);

        let res = read_ciphertext_bn254(&mut header_only.as_slice(), &max_safe_params);
        assert!(matches!(res, Err(PraxisError::DecryptionError(_))));
    }

    type ToyBw6StreamSetup = (
        Params,
        SparsePublicParams<Bw6Fr>,
        Vec<Bw6Fr>,
        Msg,
        Seed,
        Coins<Bw6Fr>,
        Vec<u8>,
    );

    fn setup_toy_bw6_sparse_stream() -> ToyBw6StreamSetup {
        use crate::qap::SparseQap;

        let params = Params::toy_bw6_761();
        let mut rel = Relation::<Bw6Fr>::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Bw6Fr::one())], vec![(2, Bw6Fr::one())]);
        rel.gates[0].linear = vec![(3, Bw6Fr::one())];
        let witness = Relation::<Bw6Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::<Bw6Fr>::construct(&params).unwrap();
        let sparse_qap = SparseQap::<Bw6Fr>::new(&params, pts).unwrap();
        let pp = SparsePublicParams::<Bw6Fr>::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0xB761_DEAD);
        let seed = [0x42u8; 32];
        let coins = Coins::<Bw6Fr>::sample_valid_sparse(&pp, &mut rng);
        let msg = *b"bw6-761-zcpx-v2-subgroup-vector!";
        let mut bytes = Vec::new();
        encrypt_streaming_bw6_761_with_coins(
            &mut bytes,
            &pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(bytes.len(), wire_byte_len_v2(&params, CurveId::Bw6761));
        (params, pp, witness, msg, seed, coins, bytes)
    }

    fn find_wrong_subgroup_bw6_g1_point() -> Bw6G1Affine {
        // Clear small factors (4 * 127) and reject 2-torsion so the point lies in the large-prime
        // cofactor component and cannot trivially cancel in a 128-bit RLC; 2-torsion `(1, 0)` is
        // separately tested below.
        for k in 2u64..10_000 {
            let x = Bw6Fq::from(k);
            if let Some(q) = Bw6G1Affine::get_point_from_x_unchecked(x, false)
                && q.is_on_curve()
                && !q.y.is_zero()
                && !q.is_in_correct_subgroup_assuming_on_curve()
                && !(q.into_group() * Bw6Fr::from(4u64 * 127u64))
                    .into_affine()
                    .is_in_correct_subgroup_assuming_on_curve()
            {
                return q;
            }
        }
        panic!("failed to find wrong-subgroup BW6-761 G1 point");
    }

    fn find_wrong_subgroup_bw6_g2_point() -> Bw6G2Affine {
        for k in 1u64..10_000 {
            let x = Bw6Fq::from(k);
            if let Some(q) = Bw6G2Affine::get_point_from_x_unchecked(x, false)
                && q.is_on_curve()
                && !q.y.is_zero()
                && !q.is_in_correct_subgroup_assuming_on_curve()
                && !(q.into_group() * Bw6Fr::from(3u64 * 13u64))
                    .into_affine()
                    .is_in_correct_subgroup_assuming_on_curve()
            {
                return q;
            }
        }
        panic!("failed to find wrong-subgroup BW6-761 G2 point");
    }

    #[test]
    fn bw6_761_v2_streaming_matches_buffered_and_roundtrips() {
        use crate::{decrypt, encrypt_with_coins, qap::SparseQap};

        let params = Params::toy_bw6_761();
        let mut rel = Relation::<Bw6Fr>::new(params.n_vars, params.gates_max);
        rel.gates[0].add_product(vec![(1, Bw6Fr::one())], vec![(2, Bw6Fr::one())]);
        rel.gates[0].linear = vec![(3, Bw6Fr::one())];
        let witness = Relation::<Bw6Fr>::witness_from_bits(&[true, true, true, false]);

        let pts = RowPoints::<Bw6Fr>::construct(&params).unwrap();
        let dense_qap = QapData::<Bw6Fr>::from_relation(&params, pts.clone(), &rel).unwrap();
        let sparse_qap = SparseQap::<Bw6Fr>::new(&params, pts).unwrap();
        let pp_dense =
            PublicParams::<Bw6Fr>::setup(params.clone(), rel.clone(), dense_qap).unwrap();
        let pp_sparse =
            SparsePublicParams::<Bw6Fr>::setup(params.clone(), rel, sparse_qap).unwrap();

        let mut rng = StdRng::seed_from_u64(0x7610_ABCD);
        let seed = [0x91u8; 32];
        let coins = Coins::<Bw6Fr>::sample_valid(&pp_dense, &mut rng);
        let msg = *b"bw6-761-streaming-vs-buffered!!!";

        let ct = encrypt_with_coins::<Bw6761Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        let mut buffered_bytes = Vec::new();
        write_ciphertext_bw6_761(&mut buffered_bytes, &params, &ct).unwrap();
        assert_eq!(
            buffered_bytes.len(),
            wire_byte_len_v2(&params, CurveId::Bw6761)
        );

        let mut streamed_bytes = Vec::new();
        encrypt_streaming_bw6_761_with_coins(
            &mut streamed_bytes,
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            seed,
            &coins,
        )
        .unwrap();
        assert_eq!(streamed_bytes, buffered_bytes);

        let decoded = read_ciphertext_bw6_761(&mut streamed_bytes.as_slice(), &params).unwrap();
        let dec_buf = decrypt::<Bw6761Groups, _, _>(
            &pp_dense,
            &Blake3FormOracle,
            &Blake3Kdf,
            &decoded,
            &witness,
        )
        .unwrap()
        .expect("buffered BW6-761 decrypt must succeed");
        assert_eq!(dec_buf, msg);

        let dec_stream = decrypt_streaming_bw6_761(
            &mut streamed_bytes.as_slice(),
            &pp_sparse,
            &Blake3FormOracle,
            &Blake3Kdf,
            &witness,
        )
        .unwrap()
        .expect("streaming BW6-761 decrypt must succeed");
        assert_eq!(dec_stream, msg);
    }

    #[test]
    fn bw6_761_v2_rejects_off_curve_and_wrong_subgroup_g1_and_g2() {
        use ark_ec::short_weierstrass::SWFlags;
        use ark_serialize::CanonicalSerializeWithFlags;

        let (params, pp, witness, _msg, _seed, _coins, bytes) = setup_toy_bw6_sparse_stream();
        let g1_start = WIRE_HEADER_BYTES_V2;
        let g2_start = WIRE_HEADER_BYTES_V2 + count_g1(&params) * BW6_761_G1_COMPRESSED_BYTES;

        // 1. Off-curve G1
        let bad_x_g1 = (1u64..10_000)
            .map(Bw6Fq::from)
            .find(|&x| Bw6G1Affine::get_ys_from_x_unchecked(x).is_none())
            .expect("must find off-curve G1 x");
        let mut bad_g1_bytes = Vec::with_capacity(BW6_761_G1_COMPRESSED_BYTES);
        bad_x_g1
            .serialize_with_flags(&mut bad_g1_bytes, SWFlags::YIsPositive)
            .unwrap();
        let mut off_g1 = bytes.clone();
        off_g1[g1_start..g1_start + BW6_761_G1_COMPRESSED_BYTES].copy_from_slice(&bad_g1_bytes);
        assert!(
            decrypt_streaming_bw6_761(
                &mut off_g1.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        // 2. Off-curve G2
        let bad_x_g2 = (1u64..10_000)
            .map(Bw6Fq::from)
            .find(|&x| Bw6G2Affine::get_ys_from_x_unchecked(x).is_none())
            .expect("must find off-curve G2 x");
        let mut bad_g2_bytes = Vec::with_capacity(BW6_761_G2_COMPRESSED_BYTES);
        bad_x_g2
            .serialize_with_flags(&mut bad_g2_bytes, SWFlags::YIsPositive)
            .unwrap();
        let mut off_g2 = bytes.clone();
        off_g2[g2_start..g2_start + BW6_761_G2_COMPRESSED_BYTES].copy_from_slice(&bad_g2_bytes);
        assert!(
            decrypt_streaming_bw6_761(
                &mut off_g2.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        // 3. Exact 2-torsion `(1, 0)` G1 point and single & cancelling (Q, -Q) wrong-subgroup G1 points
        assert!(witness[0].is_one() && witness[1].is_one());
        let t2 = Bw6G1Affine::new_unchecked(Bw6Fq::from(1u64), Bw6Fq::from(0u64));
        assert!(t2.is_on_curve() && !t2.is_in_correct_subgroup_assuming_on_curve());
        let mut t2_bytes = Vec::with_capacity(BW6_761_G1_COMPRESSED_BYTES);
        t2.serialize_compressed(&mut t2_bytes).unwrap();
        let mut t2_g1 = bytes.clone();
        t2_g1[g1_start..g1_start + BW6_761_G1_COMPRESSED_BYTES].copy_from_slice(&t2_bytes);
        t2_g1[g1_start + BW6_761_G1_COMPRESSED_BYTES..g1_start + 2 * BW6_761_G1_COMPRESSED_BYTES]
            .copy_from_slice(&t2_bytes);
        assert!(
            decrypt_streaming_bw6_761(
                &mut t2_g1.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        let q1 = find_wrong_subgroup_bw6_g1_point();
        let mut q1_bytes = Vec::with_capacity(BW6_761_G1_COMPRESSED_BYTES);
        let mut neg_q1_bytes = Vec::with_capacity(BW6_761_G1_COMPRESSED_BYTES);
        q1.serialize_compressed(&mut q1_bytes).unwrap();
        (-q1).serialize_compressed(&mut neg_q1_bytes).unwrap();

        let mut single_g1 = bytes.clone();
        single_g1[g1_start..g1_start + BW6_761_G1_COMPRESSED_BYTES].copy_from_slice(&q1_bytes);
        assert!(
            decrypt_streaming_bw6_761(
                &mut single_g1.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        let mut cancel_g1 = single_g1;
        cancel_g1
            [g1_start + BW6_761_G1_COMPRESSED_BYTES..g1_start + 2 * BW6_761_G1_COMPRESSED_BYTES]
            .copy_from_slice(&neg_q1_bytes);
        assert!(
            decrypt_streaming_bw6_761(
                &mut cancel_g1.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        // 4. Single & cancelling (Q, -Q) wrong-subgroup G2 points
        let q2 = find_wrong_subgroup_bw6_g2_point();
        let mut q2_bytes = Vec::with_capacity(BW6_761_G2_COMPRESSED_BYTES);
        let mut neg_q2_bytes = Vec::with_capacity(BW6_761_G2_COMPRESSED_BYTES);
        q2.serialize_compressed(&mut q2_bytes).unwrap();
        (-q2).serialize_compressed(&mut neg_q2_bytes).unwrap();

        let mut single_g2 = bytes.clone();
        single_g2[g2_start..g2_start + BW6_761_G2_COMPRESSED_BYTES].copy_from_slice(&q2_bytes);
        assert!(
            decrypt_streaming_bw6_761(
                &mut single_g2.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        let mut cancel_g2 = single_g2;
        cancel_g2
            [g2_start + BW6_761_G2_COMPRESSED_BYTES..g2_start + 2 * BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&neg_q2_bytes);
        assert!(
            decrypt_streaming_bw6_761(
                &mut cancel_g2.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );
    }

    #[test]
    fn bw6_761_v2_rejects_cross_curve_v1_and_fingerprint_mismatch() {
        let (params, pp, witness, _msg, _seed, _coins, bytes) = setup_toy_bw6_sparse_stream();

        // Cross-curve CurveId byte mutation
        let mut wrong_curve = bytes.clone();
        wrong_curve[6] = CurveId::Bn254.as_u8();
        assert!(
            decrypt_streaming_bw6_761(
                &mut wrong_curve.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        // v1 stream rejected by v2 decryptor
        let mut v1_version = bytes.clone();
        v1_version[4..6].copy_from_slice(&WIRE_VERSION.to_le_bytes());
        assert!(
            decrypt_streaming_bw6_761(
                &mut v1_version.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        // Fingerprint mismatch
        let mut bad_fp = bytes.clone();
        bad_fp[7] ^= 0x01;
        assert!(
            decrypt_streaming_bw6_761(
                &mut bad_fp.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .is_err()
        );

        // BN254 v2 stream rejected by read_ciphertext_bw6_761
        let bn_params = Params::toy_bn254();
        let mut bn_rel = Relation::new(bn_params.n_vars, bn_params.gates_max);
        bn_rel.gates[0].add_product(vec![(1, Fr::one())], vec![(2, Fr::one())]);
        bn_rel.gates[0].linear = vec![(3, Fr::one())];
        let bn_pts = RowPoints::construct_bn254(&bn_params).unwrap();
        let bn_qap = QapData::from_relation(&bn_params, bn_pts, &bn_rel).unwrap();
        let bn_pp = PublicParams::setup(bn_params.clone(), bn_rel, bn_qap).unwrap();
        let mut rng = StdRng::seed_from_u64(0x1111);
        let bn_ct = encrypt::<Bn254Groups, _, _, _>(
            &bn_pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &[0xAAu8; 32],
            &mut rng,
        )
        .unwrap();
        let mut bn_v2_bytes = Vec::new();
        write_ciphertext_bn254_v2(&mut bn_v2_bytes, &bn_params, &bn_ct).unwrap();
        assert!(read_ciphertext_bw6_761(&mut bn_v2_bytes.as_slice(), &params).is_err());
        let bn_dec = read_ciphertext_bn254_v2(&mut bn_v2_bytes.as_slice(), &bn_params).unwrap();
        assert_eq!(bn_dec.header, bn_ct.header);
    }

    fn bw6_g1_two_torsion_points() -> [Bw6G1Affine; 3] {
        use ark_ec::scalar_mul::glv::GLVConfig;
        let omega = ark_bw6_761::g1::Config::ENDO_COEFFS[0];
        let omega2 = omega * omega;
        let pts = [
            Bw6G1Affine::new_unchecked(Bw6Fq::from(1u64), Bw6Fq::zero()),
            Bw6G1Affine::new_unchecked(omega, Bw6Fq::zero()),
            Bw6G1Affine::new_unchecked(omega2, Bw6Fq::zero()),
        ];
        for pt in &pts {
            assert!(pt.is_on_curve());
            assert!(!pt.is_zero());
            assert!((pt.into_group() + pt.into_group()).is_zero());
            assert!(!pt.is_in_correct_subgroup_assuming_on_curve());
        }
        assert_ne!(pts[0], pts[1]);
        assert_ne!(pts[1], pts[2]);
        assert_ne!(pts[0], pts[2]);
        pts
    }

    fn find_bw6_g1_order_127_point() -> Bw6G1Affine {
        const H1_DIV_127: [u64; 6] = [
            0xf2608c183060c184,
            0x59b9caddc7af5ebd,
            0xd12e95d63b24f420,
            0xcd2b034799ac949b,
            0xa7a8402bafc92876,
            0x015cecbde2e6605d,
        ];
        for k in 2u64..10_000 {
            if let Some(p) = Bw6G1Affine::get_point_from_x_unchecked(Bw6Fq::from(k), false) {
                let q = p
                    .mul_bigint(Bw6Fr::MODULUS)
                    .into_affine()
                    .mul_bigint(H1_DIV_127)
                    .into_affine();
                if !q.is_zero() {
                    assert!((q.into_group() * Bw6Fr::from(127u64)).is_zero());
                    assert!(!q.is_in_correct_subgroup_assuming_on_curve());
                    return q;
                }
            }
        }
        panic!("failed to find BW6-761 G1 order-127 torsion point");
    }

    fn find_bw6_g2_order_3_point() -> Bw6G2Affine {
        const H2_DIV_3: [u64; 6] = [
            0xbf4c800000000027,
            0x2bb936acb0000013,
            0x420971c27271b404,
            0xed723581bedf3dc4,
            0x6427f1e41199064f,
            0x39b3261130189a27,
        ];
        for k in 1u64..10_000 {
            if let Some(p) = Bw6G2Affine::get_point_from_x_unchecked(Bw6Fq::from(k), false) {
                let q = p
                    .mul_bigint(Bw6Fr::MODULUS)
                    .into_affine()
                    .mul_bigint(H2_DIV_3)
                    .into_affine();
                if !q.is_zero() {
                    assert!((q.into_group() * Bw6Fr::from(3u64)).is_zero());
                    assert!(!q.is_in_correct_subgroup_assuming_on_curve());
                    return q;
                }
            }
        }
        panic!("failed to find BW6-761 G2 order-3 torsion point");
    }

    fn find_bw6_g2_order_13_point() -> Bw6G2Affine {
        const H2_DIV_13: [u64; 6] = [
            0x8e9b800000000009,
            0xf665d18a50000004,
            0xd4299067f3068c00,
            0x5e2e0c5904a9abca,
            0xefba72e5dcad28d7,
            0x0d50ba03f7682392,
        ];
        for k in 1u64..10_000 {
            if let Some(p) = Bw6G2Affine::get_point_from_x_unchecked(Bw6Fq::from(k), false) {
                let q = p
                    .mul_bigint(Bw6Fr::MODULUS)
                    .into_affine()
                    .mul_bigint(H2_DIV_13)
                    .into_affine();
                if !q.is_zero() {
                    assert!((q.into_group() * Bw6Fr::from(13u64)).is_zero());
                    assert!(!q.is_in_correct_subgroup_assuming_on_curve());
                    return q;
                }
            }
        }
        panic!("failed to find BW6-761 G2 order-13 torsion point");
    }

    #[test]
    fn bw6_761_v2_rejects_mixed_2_torsion_and_small_cofactors_deterministically() {
        use crate::grid::{cell_list, leg_list};
        use crate::qap::SparseQap;

        let (params, pp, witness, msg, _seed, _coins, bytes) = setup_toy_bw6_sparse_stream();
        let n_cols = params.n_vars + 1;
        let n_legs = leg_list(&params).len();
        let n_cells = cell_list(&params).len();
        let g1_start = WIRE_HEADER_BYTES_V2;
        let g2_start = WIRE_HEADER_BYTES_V2 + count_g1(&params) * BW6_761_G1_COMPRESSED_BYTES;
        let sc_start = g2_start
            + (2 * n_legs * n_cols + 2 * n_legs + n_cells * params.mq + n_cells * params.wr)
                * BW6_761_G2_COMPRESSED_BYTES;

        assert!(witness[0].is_one() && witness[1].is_one());
        let l1_0 = Bw6G1Affine::deserialize_compressed(
            &bytes[g1_start..g1_start + BW6_761_G1_COMPRESSED_BYTES],
        )
        .unwrap();
        let l1_1 = Bw6G1Affine::deserialize_compressed(
            &bytes[g1_start + BW6_761_G1_COMPRESSED_BYTES
                ..g1_start + 2 * BW6_761_G1_COMPRESSED_BYTES],
        )
        .unwrap();
        let r1_0 = Bw6G2Affine::deserialize_compressed(
            &bytes[g2_start..g2_start + BW6_761_G2_COMPRESSED_BYTES],
        )
        .unwrap();
        let r1_1 = Bw6G2Affine::deserialize_compressed(
            &bytes[g2_start + BW6_761_G2_COMPRESSED_BYTES
                ..g2_start + 2 * BW6_761_G2_COMPRESSED_BYTES],
        )
        .unwrap();
        let sc_0 = Bw6G2Affine::deserialize_compressed(
            &bytes[sc_start..sc_start + BW6_761_G2_COMPRESSED_BYTES],
        )
        .unwrap();

        let serialize_g1 = |pt: Bw6G1Affine| -> Vec<u8> {
            let mut out = Vec::with_capacity(BW6_761_G1_COMPRESSED_BYTES);
            pt.serialize_compressed(&mut out).unwrap();
            out
        };
        let serialize_g2 = |pt: Bw6G2Affine| -> Vec<u8> {
            let mut out = Vec::with_capacity(BW6_761_G2_COMPRESSED_BYTES);
            pt.serialize_compressed(&mut out).unwrap();
            out
        };

        let assert_stream_and_read_rejected = |label: &str, mutated: &[u8], trials: usize| {
            assert!(
                read_ciphertext_bw6_761(&mut &*mutated, &params).is_err(),
                "{label}: read_ciphertext_bw6_761 must reject"
            );
            for t in 0..trials {
                assert!(
                    decrypt_streaming_bw6_761(
                        &mut &*mutated,
                        &pp,
                        &Blake3FormOracle,
                        &Blake3Kdf,
                        &witness
                    )
                    .is_err(),
                    "{label}: decrypt_streaming_bw6_761 unexpectedly passed at trial {t}"
                );
            }
        };

        // 1. All three G1 2-torsion points as mixed `P + T2` (`y != 0`) and cancelling `(P0 + T2, P1 - T2)`
        for (idx, t2) in bw6_g1_two_torsion_points().into_iter().enumerate() {
            let mixed = (l1_0.into_group() + t2).into_affine();
            assert!(!mixed.y.is_zero(), "mixed P + T2 must have y != 0");
            let mut single = bytes.clone();
            single[g1_start..g1_start + BW6_761_G1_COMPRESSED_BYTES]
                .copy_from_slice(&serialize_g1(mixed));
            assert_stream_and_read_rejected(&format!("G1 mixed P + T2[{idx}]"), &single, 64);

            let mut cancel = single;
            let mixed_neg = (l1_1.into_group() - t2).into_affine();
            cancel[g1_start + BW6_761_G1_COMPRESSED_BYTES
                ..g1_start + 2 * BW6_761_G1_COMPRESSED_BYTES]
                .copy_from_slice(&serialize_g1(mixed_neg));
            assert_stream_and_read_rejected(
                &format!("G1 cancelling (P0 + T2[{idx}], P1 - T2[{idx}])"),
                &cancel,
                64,
            );
        }

        // 2. G1 order-127 torsion: `P + Q127` and cancelling `(P0 + Q127, P1 - Q127)`
        let q127 = find_bw6_g1_order_127_point();
        let mut g1_127 = bytes.clone();
        g1_127[g1_start..g1_start + BW6_761_G1_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g1((l1_0.into_group() + q127).into_affine()));
        assert_stream_and_read_rejected("G1 P + Q127", &g1_127, 64);
        let mut g1_127_cancel = g1_127;
        g1_127_cancel
            [g1_start + BW6_761_G1_COMPRESSED_BYTES..g1_start + 2 * BW6_761_G1_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g1((l1_1.into_group() - q127).into_affine()));
        assert_stream_and_read_rejected("G1 cancelling (P0 + Q127, P1 - Q127)", &g1_127_cancel, 64);

        // 3. G2 order-3 torsion: `Sc[0] + Q3`, `R1[0][0] + Q3`, and cancelling `(R1[0][0] + Q3, R1[0][1] - Q3)`
        let q3 = find_bw6_g2_order_3_point();
        let mut sc_q3 = bytes.clone();
        sc_q3[sc_start..sc_start + BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g2((sc_0.into_group() + q3).into_affine()));
        assert_stream_and_read_rejected("G2 Sc + Q3", &sc_q3, 64);

        let mut r1_q3 = bytes.clone();
        r1_q3[g2_start..g2_start + BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g2((r1_0.into_group() + q3).into_affine()));
        assert_stream_and_read_rejected("G2 R1 + Q3", &r1_q3, 64);
        let mut r1_q3_cancel = r1_q3;
        r1_q3_cancel
            [g2_start + BW6_761_G2_COMPRESSED_BYTES..g2_start + 2 * BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g2((r1_1.into_group() - q3).into_affine()));
        assert_stream_and_read_rejected("G2 cancelling (Q0 + Q3, Q1 - Q3)", &r1_q3_cancel, 64);

        // 4. G2 order-13 torsion (pairing-corrupting!): `Sc[0] + Q13`, `R1[0][0] + Q13`, and cancelling pair
        let q13 = find_bw6_g2_order_13_point();
        let mut sc_q13 = bytes.clone();
        sc_q13[sc_start..sc_start + BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g2((sc_0.into_group() + q13).into_affine()));
        assert_stream_and_read_rejected("G2 Sc + Q13", &sc_q13, 64);

        let mut r1_q13 = bytes.clone();
        r1_q13[g2_start..g2_start + BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g2((r1_0.into_group() + q13).into_affine()));
        assert_stream_and_read_rejected("G2 R1 + Q13", &r1_q13, 64);
        let mut r1_q13_cancel = r1_q13;
        r1_q13_cancel
            [g2_start + BW6_761_G2_COMPRESSED_BYTES..g2_start + 2 * BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g2((r1_1.into_group() - q13).into_affine()));
        assert_stream_and_read_rejected("G2 cancelling (Q0 + Q13, Q1 - Q13)", &r1_q13_cancel, 64);

        // 5. Skipped-slot contrast (Challenge 2): unconsumed `x[4] == 0` slot with `[0xFF; 96]`
        //    is skipped by `decrypt_streaming_bw6_761` (`skip_exact` / zero-weight) but rejected by
        //    `read_ciphertext_bw6_761`.
        assert!(witness[4].is_zero());
        let mut skipped_mut = bytes;
        let l1_x0_off = g1_start + 4 * BW6_761_G1_COMPRESSED_BYTES;
        skipped_mut[l1_x0_off..l1_x0_off + BW6_761_G1_COMPRESSED_BYTES].fill(0xFF);
        assert!(read_ciphertext_bw6_761(&mut skipped_mut.as_slice(), &params).is_err());
        assert_eq!(
            decrypt_streaming_bw6_761(
                &mut skipped_mut.as_slice(),
                &pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &witness
            )
            .unwrap(),
            Some(msg)
        );

        // 6. Exercise parallel Four-Russians `Bw6SubgroupChecker` path (`n_blocks >= 16`, >= 80 active pts)
        let par_params = Params::for_bw6_761_circuit(24, 4, 4, 16, 4, 4, 2, 2, 2, 5).unwrap();
        let mut par_rel = Relation::<Bw6Fr>::new(par_params.n_vars, par_params.gates_max);
        par_rel.gates[0].add_product(vec![(1, Bw6Fr::one())], vec![(2, Bw6Fr::one())]);
        par_rel.gates[0].linear = vec![(3, Bw6Fr::one())];
        let mut par_bits = vec![true; par_params.n_vars];
        par_bits[1] = false; // w[2] == 0 so x[1]*x[2] + x[3] == 0 with x[3] == 0
        par_bits[2] = false;
        let par_witness = Relation::<Bw6Fr>::witness_from_bits(&par_bits);
        assert!(par_rel.is_witness(&par_witness));

        let par_pts = RowPoints::<Bw6Fr>::construct(&par_params).unwrap();
        let par_qap = SparseQap::<Bw6Fr>::new(&par_params, par_pts).unwrap();
        let par_pp =
            SparsePublicParams::<Bw6Fr>::setup(par_params.clone(), par_rel, par_qap).unwrap();
        let mut par_rng = StdRng::seed_from_u64(0x761A_BEEF);
        let par_coins = Coins::<Bw6Fr>::sample_valid_sparse(&par_pp, &mut par_rng);
        let mut par_bytes = Vec::new();
        encrypt_streaming_bw6_761_with_coins(
            &mut par_bytes,
            &par_pp,
            &Blake3FormOracle,
            &Blake3Kdf,
            &msg,
            [0x5Au8; 32],
            &par_coins,
        )
        .unwrap();
        assert_eq!(
            decrypt_streaming_bw6_761(
                &mut par_bytes.as_slice(),
                &par_pp,
                &Blake3FormOracle,
                &Blake3Kdf,
                &par_witness
            )
            .unwrap(),
            Some(msg)
        );
        let par_g1_start = WIRE_HEADER_BYTES_V2;
        let par_g2_start =
            WIRE_HEADER_BYTES_V2 + count_g1(&par_params) * BW6_761_G1_COMPRESSED_BYTES;
        let par_l1_0 = Bw6G1Affine::deserialize_compressed(
            &par_bytes[par_g1_start..par_g1_start + BW6_761_G1_COMPRESSED_BYTES],
        )
        .unwrap();
        let par_r1_0 = Bw6G2Affine::deserialize_compressed(
            &par_bytes[par_g2_start..par_g2_start + BW6_761_G2_COMPRESSED_BYTES],
        )
        .unwrap();
        let t2_0 = bw6_g1_two_torsion_points()[0];
        let mut par_bad_g1 = par_bytes.clone();
        par_bad_g1[par_g1_start..par_g1_start + BW6_761_G1_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g1((par_l1_0.into_group() + t2_0).into_affine()));
        for t in 0..16 {
            assert!(
                decrypt_streaming_bw6_761(
                    &mut par_bad_g1.as_slice(),
                    &par_pp,
                    &Blake3FormOracle,
                    &Blake3Kdf,
                    &par_witness
                )
                .is_err(),
                "parallel G1 mixed P+T2 escaped at trial {t}"
            );
        }
        let mut par_bad_g2 = par_bytes;
        par_bad_g2[par_g2_start..par_g2_start + BW6_761_G2_COMPRESSED_BYTES]
            .copy_from_slice(&serialize_g2((par_r1_0.into_group() + q13).into_affine()));
        for t in 0..16 {
            assert!(
                decrypt_streaming_bw6_761(
                    &mut par_bad_g2.as_slice(),
                    &par_pp,
                    &Blake3FormOracle,
                    &Blake3Kdf,
                    &par_witness
                )
                .is_err(),
                "parallel G2 Q+Q13 escaped at trial {t}"
            );
        }
    }
}

#[cfg(test)]
mod msm_u128_tests {
    use super::*;
    use ark_std::UniformRand;

    #[test]
    fn msm_u128_matches_naive() {
        let mut rng = rand::thread_rng();
        for n in [0usize, 1, 3, 37, 700] {
            let pts: Vec<G2Affine> = (0..n)
                .map(|_| G2Projective::rand(&mut rng).into_affine())
                .collect();
            let mut sc: Vec<u128> = (0..n).map(|_| rng.r#gen::<u128>()).collect();
            let mut pts = pts;
            if n > 30 {
                // Equal points, opposite points and infinity exercise double/cancel paths.
                for k in 3..20 {
                    pts[k] = pts[3];
                    sc[k] = sc[3];
                }
                pts[21] = -pts[20];
                sc[21] = sc[20];
                pts[22] = G2Affine::identity();
                for k in 23..30 {
                    pts[k] = if k % 2 == 0 { pts[23] } else { -pts[23] };
                }
            }
            if n > 2 {
                sc[0] = u128::MAX;
                sc[1] = 1;
                sc[2] = 0;
            }
            let want: G2Projective = pts
                .iter()
                .zip(&sc)
                .map(|(p, &r)| p.mul_bigint([r as u64, (r >> 64) as u64]))
                .sum();
            assert_eq!(msm_u128(&pts, &sc), want);
        }
    }

    /// With a device, the writers must really encode through it, in order, across several
    /// chunks and a partial last one, and write the bytes the CPU encoder writes.
    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn cuda_writers_match_cpu_bytes_across_chunks() {
        if crate::gpu::GpuContext::global().is_none() {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no CUDA device came up"
            );
            eprintln!("no device; skipping");
            return;
        }
        use rand::{SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(0xc0da);
        // Small batches: this shares a process with the tests that bound its memory.
        let chunk = 8192;
        let n = 2 * chunk + 1234;
        let exps: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
        assert!(
            crate::groups::cuda_comb(&exps[..4096], false).is_some(),
            "the G1 comb did not run on the device"
        );
        assert!(
            crate::groups::cuda_comb(&exps[..4096], true).is_some(),
            "the G2 comb did not run on the device"
        );

        let mut got = Vec::new();
        {
            let mut w = G1BatchWriter::with_koshelev(&mut got, MemoryPreset::Low, false);
            assert!(w.pipe.is_some());
            w.chunk = chunk;
            w.extend_from_slice(&exps).unwrap();
            w.flush().unwrap();
        }
        let mut want = Vec::new();
        Bn254Groups::batch_enc1_compressed_into_cpu(
            &exps,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut want,
            MemoryPreset::Low,
        )
        .unwrap();
        assert!(got == want, "G1 bytes differ from the CPU encoder");

        let exps = &exps[..chunk + 1234];
        let mut got = Vec::new();
        {
            let mut w = G2BatchWriter::with_koshelev(&mut got, MemoryPreset::Low, false);
            assert!(w.pipe.is_some());
            w.chunk = chunk / 2;
            w.extend_from_slice(exps).unwrap();
            w.flush().unwrap();
        }
        let mut want = Vec::new();
        Bn254Groups::batch_enc2_compressed_into_cpu(
            exps,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut want,
            MemoryPreset::Low,
        )
        .unwrap();
        assert!(got == want, "G2 bytes differ from the CPU encoder");
    }

    #[cfg(all(any(feature = "cuda", feature = "hip"), not(target_os = "macos")))]
    #[test]
    fn koshelev_writers_keep_triples_and_section_tails_in_order() {
        use rand::{SeedableRng, rngs::StdRng};
        if crate::gpu::GpuContext::global().is_none() {
            assert!(!crate::groups::test_device_required(), "no device");
            return;
        }
        let mut rng = StdRng::seed_from_u64(0x5c0da);
        let mut exps: Vec<Fr> = (0..3101).map(|_| Fr::rand(&mut rng)).collect();
        exps[0] = Fr::zero();
        exps[1024] = exps[1023];
        exps[2047] = Fr::zero();
        let mut got = Vec::new();
        let mut want = Vec::new();
        let mut buf = Vec::new();
        {
            let mut w = G1BatchWriter::with_koshelev(&mut got, MemoryPreset::Low, true);
            // Cover both possible chunk remainders and all three section
            // remainders. Follow long sections with adjacent queued rows,
            // interrupted by a row consisting of just one standard point.
            for (chunk, n) in [
                (1024, 3099),
                (1025, 3100),
                (1024, 3101),
                (1024, 997),
                (1024, 998),
                (1024, 1),
                (1024, 999),
                (1024, 998),
            ] {
                w.chunk = chunk;
                w.extend_from_slice(&exps[..n]).unwrap();
                if n >= chunk {
                    assert_eq!(w.pipe.as_ref().unwrap().inflight(), 1);
                }
                w.finish_section().unwrap();
                if n < chunk {
                    assert_eq!(w.pipe.as_ref().unwrap().inflight(), usize::from(n > 1));
                }
                let pts = Bn254Groups::batch_enc1_affine_cpu(&exps[..n]);
                let whole = n - n % 3;
                crate::koshelev::compress_g1_triples_into(&pts[..whole], &mut buf).unwrap();
                want.extend_from_slice(&buf);
                for pt in &pts[whole..] {
                    pt.serialize_compressed(&mut want).unwrap();
                }
            }
            w.flush().unwrap();
        }
        assert!(got == want, "v5 G1 sections differ");
        got.clear();
        {
            let mut w = G2BatchWriter::with_koshelev(&mut got, MemoryPreset::Low, true);
            w.chunk = 1024;
            w.extend_from_slice(&exps).unwrap();
            assert_eq!(w.pipe.as_ref().unwrap().inflight(), 1);
            w.flush().unwrap();
        }
        let pts = Bn254Groups::batch_enc2_affine_cpu(&exps);
        crate::koshelev::compress_g2_into(&pts, &mut want).unwrap();
        assert!(got == want, "v5 G2 records differ");
    }

    /// Several scalar vectors over the same points in one launch, with a repeated point and
    /// an identity among them, and an all-zero vector.
    #[test]
    fn msm_device_sets_match_arkworks() {
        let mut rng = rand::thread_rng();
        let n = MSM_DEVICE_MIN + 77;
        let base = G1Projective::rand(&mut rng);
        let mut pts: Vec<G1Affine> = (0..n)
            .map(|i| (base * Fr::from(i as u64 + 1)).into_affine())
            .collect();
        pts[9] = pts[8];
        pts[10] = G1Affine::identity();
        let mut sets: Vec<Vec<Fr>> = (0..3)
            .map(|_| (0..n).map(|_| Fr::rand(&mut rng)).collect())
            .collect();
        sets[1][9] = sets[1][8];
        sets.push(vec![Fr::zero(); n]);
        let limbs: Vec<Vec<[u64; 4]>> = sets
            .iter()
            .map(|set| set.iter().map(|s| s.into_bigint().0).collect())
            .collect();
        let Some(got) = msm_device_sets(&pts, &limbs[..3], 254) else {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no CUDA device came up"
            );
            eprintln!("no device; skipping");
            return;
        };
        for (got, set) in got.iter().zip(&sets) {
            assert_eq!(*got, G1Projective::msm_unchecked(&pts, set));
        }
        // The accumulating wrapper skips the zero vector and adds to what is there.
        let mut acc = vec![base; sets.len()];
        msm_g1_accumulate(&pts, &mut acc, &mut Vec::new(), |k, i| sets[k][i]);
        for (acc, set) in acc.iter().zip(&sets) {
            assert_eq!(*acc, base + G1Projective::msm_unchecked(&pts, set));
        }
    }

    /// One scalar per row of a grid of points, a sum per column: with a point repeated under
    /// the same scalar (an exceptional addition on the device), and, through the wrapper, with
    /// an identity among the points (which the CPU sums).
    #[test]
    fn msm_g2_columns_match_arkworks() {
        let mut rng = rand::thread_rng();
        let (cols, rows) = (5, MSM_DEVICE_MIN / 5 + 77);
        let base = G2Projective::rand(&mut rng);
        let mut at = base;
        let proj: Vec<G2Projective> = (0..rows * cols)
            .map(|_| {
                at += base;
                at
            })
            .collect();
        let mut pts = G2Projective::normalize_batch(&proj);
        pts[9 * cols + 2] = pts[8 * cols + 2];
        let mut weights: Vec<Fr> = (0..rows).map(|_| Fr::rand(&mut rng)).collect();
        weights[9] = weights[8];
        weights[11] = Fr::zero();
        let want = |pts: &[G2Affine]| -> Vec<G2Projective> {
            (0..cols)
                .map(|j| {
                    let col: Vec<G2Affine> = (0..rows).map(|i| pts[i * cols + j]).collect();
                    G2Projective::msm_unchecked(&col, &weights)
                })
                .collect()
        };
        let limbs: Vec<[u64; 4]> = weights.iter().map(|w| w.into_bigint().0).collect();
        match msm_device_columns(&pts, cols, &limbs, 254) {
            Some(got) => assert_eq!(got, want(&pts)),
            None => {
                assert!(
                    !crate::groups::test_device_required(),
                    "PRAXIS_REQUIRE_CUDA is set but no CUDA device came up"
                );
                eprintln!("no device; checking the CPU sums only");
            }
        }
        pts[3 * cols + 1] = G2Affine::identity();
        assert!(msm_device_columns(&pts, cols, &limbs, 254).is_none());
        let mut acc = vec![base; cols];
        msm_g2_columns(&pts, cols, &weights, &mut Vec::new(), &mut acc);
        for (acc, want) in acc.iter().zip(want(&pts)) {
            assert_eq!(*acc, base + want);
        }
    }

    /// Independent random points, so no exceptional addition in practice: the device sums
    /// each window itself. With an identity among the points, for G1 and G2.
    #[test]
    fn msm_device_window_sums_match_arkworks() {
        fn check<P: DeviceMsm>(base: Projective<P>) -> bool {
            let mut rng = rand::thread_rng();
            let n = MSM_DEVICE_MIN + 3;
            let r: Vec<P::ScalarField> = (0..n).map(|_| P::ScalarField::rand(&mut rng)).collect();
            let mut pts = ark_ec::ScalarMul::batch_mul(base, &r);
            pts[5] = Affine::<P>::identity();
            let sets: Vec<Vec<P::ScalarField>> = (0..3)
                .map(|_| (0..n).map(|_| P::ScalarField::rand(&mut rng)).collect())
                .collect();
            let limbs: Vec<Vec<[u64; 4]>> = sets
                .iter()
                .map(|set| {
                    set.iter()
                        .map(|s| {
                            let l = s.into_bigint();
                            [l.as_ref()[0], l.as_ref()[1], l.as_ref()[2], l.as_ref()[3]]
                        })
                        .collect()
                })
                .collect();
            let (c, n_win) = DeviceMsmPlan::window(n, 254);
            let shape = (1, c as u32, n_win as u32);
            let out = P::device_planned_msm(&pts, &limbs[0], shape, |counts| {
                let plan = DeviceMsmPlan::from_counts(c, n_win, counts)?;
                Some((plan.seg_starts, plan.bucket_segs))
            });
            match out {
                None => return false,
                Some(PlannedMsm::Windows(w)) => assert_eq!(w.len(), n_win),
                Some(PlannedMsm::Segments(..)) => {
                    panic!("an exceptional addition among random points")
                }
            }
            let got = msm_device_sets(&pts, &limbs, 254).expect("device MSMs");
            for (got, set) in got.iter().zip(&sets) {
                assert_eq!(*got, Projective::<P>::msm_unchecked(&pts, set));
            }
            true
        }
        let mut rng = rand::thread_rng();
        let g1 = check(G1Projective::rand(&mut rng));
        let g2 = check(G2Projective::rand(&mut rng));
        if !(g1 && g2) {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no CUDA device came up"
            );
            eprintln!("no device; skipping");
        }
    }

    #[test]
    fn g2_assembly_on_device_matches_cpu() {
        let mut rng = rand::thread_rng();
        let (legs, k1) = (36, 24);
        let mut bases: Vec<G2Affine> = (0..3 * legs)
            .map(|_| G2Projective::rand(&mut rng).into_affine())
            .collect();
        let mut weights: Vec<Vec<Fr>> = (0..legs)
            .map(|_| (0..k1).map(|_| Fr::rand(&mut rng)).collect())
            .collect();
        bases[5] = G2Affine::identity();
        // A base twice under the same weights: the device meets equal points in its buckets
        // and hands those back to the host.
        bases[8] = bases[7];
        weights[8] = weights[7].clone();
        let Some(got) = assemble_g2_device(&bases, &weights, k1) else {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no CUDA device came up"
            );
            eprintln!("no device; skipping");
            return;
        };
        assert_eq!(got, assemble_g2_cpu(&bases, &weights, k1));
    }

    #[test]
    fn msm_device_matches_arkworks() {
        let mut rng = rand::thread_rng();
        let n = MSM_DEVICE_MIN + 1234;
        let g1: Vec<G1Affine> = (0..64)
            .map(|_| G1Projective::rand(&mut rng).into_affine())
            .collect();
        let g2: Vec<G2Affine> = (0..64)
            .map(|_| G2Projective::rand(&mut rng).into_affine())
            .collect();
        let mut p1: Vec<G1Affine> = (0..n)
            .map(|i| (g1[i % 64] * Fr::from(i as u64 + 1)).into_affine())
            .collect();
        let mut p2: Vec<G2Affine> = (0..n)
            .map(|i| (g2[i % 64] * Fr::from(i as u64 + 1)).into_affine())
            .collect();
        let mut sc: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
        for k in 3..40 {
            p1[k] = p1[3];
            p2[k] = p2[3];
            sc[k] = sc[3];
        }
        p1[41] = -p1[40];
        p2[41] = -p2[40];
        sc[41] = sc[40];
        p1[42] = G1Affine::identity();
        p2[42] = G2Affine::identity();
        sc[43] = Fr::zero();
        sc[44] = -Fr::one();
        let limbs: Vec<[u64; 4]> = sc.iter().map(|s| s.into_bigint().0).collect();
        let Some(got1) = msm_device(&p1, &limbs, 254) else {
            assert!(
                !crate::groups::test_device_required(),
                "PRAXIS_REQUIRE_CUDA is set but no CUDA device came up"
            );
            eprintln!("no device; skipping");
            return;
        };
        assert_eq!(got1, G1Projective::msm_unchecked(&p1, &sc));
        let got2 = msm_device(&p2, &limbs, 254).expect("device G2");
        assert_eq!(got2, G2Projective::msm_unchecked(&p2, &sc));
        let small: Vec<[u64; 4]> = limbs.iter().map(|l| [l[0], l[1], 0, 0]).collect();
        let want: G2Projective = p2
            .par_iter()
            .zip(&small)
            .map(|(p, l)| p.mul_bigint([l[0], l[1]]))
            .sum();
        assert_eq!(msm_device(&p2, &small, 128).expect("device G2"), want);
    }
}
