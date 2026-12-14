use ark_bn254::{Bn254, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_bw6_761::{
    BW6_761, Fq as Bw6Fq, Fr as Bw6Fr, G1Affine as Bw6G1Affine, G1Projective as Bw6G1Projective,
    G2Affine as Bw6G2Affine, G2Projective as Bw6G2Projective,
};
use ark_ec::{
    AffineRepr, CurveGroup, VariableBaseMSM,
    pairing::PairingOutput,
    short_weierstrass::{Affine, Projective, SWCurveConfig},
};
use ark_ff::{AdditiveGroup, Field, One, PrimeField, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use rand::{Rng, distributions::Uniform};
use rayon::prelude::*;
use std::borrow::Cow;
use std::io::{Read, Write};

use crate::dec::honest_cross_scalars;
use crate::enc::{
    Ciphertext, Coins, SectorG2, SparsePublicParams, c_tie, cross_val, gamma_cell_raw,
    leg_scale_raw, pi_at_raw,
};
use crate::error::{PraxisError, Result};
use crate::forms::{FormOracle, Seed};
use crate::grid::{Cell, Leg, LegKind, TieIdx, cell_list, leg_list};
use crate::groups::{BilinearGroups, Bn254Groups, Bw6761Groups, batch_inversion_serial};
use crate::keys::{Header, Kdf, Msg};
use crate::kummer::HonestWeights;
use crate::params::{CurveId, Params, i128_to_field, i128_to_fr};
use crate::published::{CrossIdx, count_g1, count_g1_for_columns, count_g2, count_g2_for_columns};
use crate::qap::{QapTauEval, poly_coeff};
use crate::relation::Relation;
use crate::search::{c_x, find_t_auto_windowed};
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
const DEC_G1_CHUNK_PTS: usize = 8_192;
const DEC_G2_CHUNK_PTS: usize = 8_192;
const DEC_ROW_FOLD_CHUNK_PTS: usize = 16_384;
const PAR_FILL_THRESHOLD: usize = 2048;
const PAR_FOLD_THRESHOLD: usize = 512;

struct G1BatchWriter<'a, W: Write> {
    w: &'a mut W,
    exps: Vec<Fr>,
    proj: Vec<G1Projective>,
    z: Vec<ark_bn254::Fq>,
    out: Vec<u8>,
    koshelev: bool,
}

impl<'a, W: Write> G1BatchWriter<'a, W> {
    fn with_koshelev(w: &'a mut W, koshelev: bool) -> Self {
        Self {
            w,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
            koshelev,
        }
    }

    /// Flush buffered points mid-section: in Koshelev mode, flushes the largest multiple of 3
    /// as 96-byte Koshelev triples and retains the 0..2 remainder until `flush_section()`.
    fn flush(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        if !self.koshelev {
            Bn254Groups::batch_enc1_compressed_into(
                &self.exps,
                &mut self.proj,
                &mut self.z,
                &mut self.out,
            )
            .map_err(|e| PraxisError::EncryptionError(format!("G1 serialize failed: {e}")))?;
            self.w
                .write_all(&self.out)
                .map_err(|e| PraxisError::EncryptionError(format!("G1 write failed: {e}")))?;
            self.exps.clear();
            return Ok(());
        }
        let triples_len = (self.exps.len() / 3) * 3;
        if triples_len > 0 {
            crate::koshelev::batch_enc1_koshelev_into(&self.exps[..triples_len], &mut self.out)
                .map_err(|e| PraxisError::EncryptionError(format!("G1 Koshelev failed: {e}")))?;
            self.w
                .write_all(&self.out)
                .map_err(|e| PraxisError::EncryptionError(format!("G1 write failed: {e}")))?;
            self.exps.drain(..triples_len);
        }
        Ok(())
    }

    /// End of a logical `G1` section: flushes all remaining Koshelev triples plus any 0..2
    /// standard compressed tail points.
    fn flush_section(&mut self) -> Result<()> {
        self.flush()?;
        if !self.exps.is_empty() {
            Bn254Groups::batch_enc1_compressed_into(
                &self.exps,
                &mut self.proj,
                &mut self.z,
                &mut self.out,
            )
            .map_err(|e| PraxisError::EncryptionError(format!("G1 tail serialize failed: {e}")))?;
            self.w
                .write_all(&self.out)
                .map_err(|e| PraxisError::EncryptionError(format!("G1 tail write failed: {e}")))?;
            self.exps.clear();
        }
        Ok(())
    }

    fn push(&mut self, exp: Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == G1_ENC_CHUNK_ELEMS {
            self.flush()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = G1_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == G1_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Fr, mut base: &[Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = G1_ENC_CHUNK_ELEMS - self.exps.len();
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
            if self.exps.len() == G1_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }
}

struct G2BatchWriter<'a, W: Write> {
    w: &'a mut W,
    exps: Vec<Fr>,
    proj: Vec<G2Projective>,
    z: Vec<ark_bn254::Fq2>,
    out: Vec<u8>,
    koshelev: bool,
}

impl<'a, W: Write> G2BatchWriter<'a, W> {
    fn with_koshelev(w: &'a mut W, koshelev: bool) -> Self {
        Self {
            w,
            exps: Vec::new(),
            proj: Vec::new(),
            z: Vec::new(),
            out: Vec::new(),
            koshelev,
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.exps.is_empty() {
            return Ok(());
        }
        if self.koshelev {
            crate::koshelev::batch_enc2_koshelev_into(&self.exps, &mut self.out)
                .map_err(|e| PraxisError::EncryptionError(format!("G2 Koshelev failed: {e}")))?;
        } else {
            Bn254Groups::batch_enc2_compressed_into(
                &self.exps,
                &mut self.proj,
                &mut self.z,
                &mut self.out,
            )
            .map_err(|e| PraxisError::EncryptionError(format!("G2 serialize failed: {e}")))?;
        }
        self.w
            .write_all(&self.out)
            .map_err(|e| PraxisError::EncryptionError(format!("G2 write failed: {e}")))?;
        self.exps.clear();
        Ok(())
    }

    fn push(&mut self, exp: Fr) -> Result<()> {
        self.exps.push(exp);
        if self.exps.len() == G2_ENC_CHUNK_ELEMS {
            self.flush()?;
        }
        Ok(())
    }

    fn extend_from_slice(&mut self, mut slice: &[Fr]) -> Result<()> {
        while !slice.is_empty() {
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
            let take = avail.min(slice.len());
            self.exps.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn push_scaled(&mut self, scale: Fr, mut base: &[Fr]) -> Result<()> {
        while !base.is_empty() {
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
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
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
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
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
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
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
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
            let avail = G2_ENC_CHUNK_ELEMS - self.exps.len();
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
            if self.exps.len() == G2_ENC_CHUNK_ELEMS {
                self.flush()?;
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
    if slot.len() == BN254_G1_COMPRESSED_BYTES
        && (slot[31] & 0x40) != 0
        && (slot[31] != 0x40 || slot[..31].iter().any(|&b| b != 0))
    {
        return Err(PraxisError::DecryptionError(
            "G1 deserialize failed: non-canonical infinity encoding".into(),
        ));
    }
    G1Affine::deserialize_compressed(slot)
        .map_err(|e| PraxisError::DecryptionError(format!("G1 deserialize failed: {e}")))
}

fn deser_g1_chunk(raw: &[u8]) -> Result<Vec<G1Affine>> {
    decode_point_chunk::<BN254_G1_COMPRESSED_BYTES, _>(raw, decode_g1)
}

fn decode_g2(slot: &[u8]) -> Result<G2Affine> {
    if slot.len() == BN254_G2_COMPRESSED_BYTES
        && (slot[63] & 0x40) != 0
        && (slot[63] != 0x40 || slot[..63].iter().any(|&b| b != 0))
    {
        return Err(PraxisError::DecryptionError(
            "G2 deserialize failed: non-canonical infinity encoding".into(),
        ));
    }
    G2Affine::deserialize_compressed_unchecked(slot)
        .map_err(|e| PraxisError::DecryptionError(format!("G2 deserialize failed: {e}")))
        .and_then(validate_g2_affine)
}

fn deser_g2_chunk_unchecked(raw: &[u8]) -> Result<Vec<G2Affine>> {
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
    G2Projective::msm_unchecked(pts, scalars)
}

/// Independent trials in `G2SubgroupChecker`. A recorded point with a nonzero cofactor
/// component passes one trial with probability at most `1 / BN254_G2_COFACTOR_MIN_PRIME`,
/// so it passes all trials with probability at most `10069^-10 < 2^-132`.
pub const BN254_G2_SUBGROUP_TRIALS: usize = 10;
/// Smallest prime factor of the BN254 `G2` cofactor `h2 = 2p - r`. Trial coefficients come
/// from the `10069` consecutive integers `[-5034, 5034]`, so they are pairwise distinct
/// modulo every prime dividing `h2`.
pub const BN254_G2_COFACTOR_MIN_PRIME: u64 = 10_069;
/// Largest trial coefficient magnitude, `(10069 - 1) / 2`.
pub const BN254_G2_COEFF_MAX: i16 = (BN254_G2_COFACTOR_MIN_PRIME / 2) as i16;
/// Bits of `|c|` for a trial coefficient `c`; one window of this width covers all of them.
const BN254_G2_COEFF_BITS: u32 = BN254_G2_COEFF_MAX.ilog2() + 1;
/// Points buffered per `G2SubgroupChecker` flush (`32,768` affine points, 4.25 MiB).
const G2_CHECK_CHUNK_PTS: usize = 32_768;
/// Flushes up to this size test each point exactly instead of running the trials.
const G2_CHECK_EXACT_MAX_PTS: usize = 24;
/// `msm_g2_small_bn254` inputs from this size use one window of `5034` buckets, smaller
/// ones use a 7-bit and a 6-bit window (`166` buckets).
const G2_CHECK_ONE_WINDOW_MIN_PTS: usize = 12_288;
const G2_CHECK_SPLIT_LO_BITS: u32 = 7;
/// Points per bucket-filling pass in `msm_g2_small_bn254`, bounding its scratch memory.
const G2_MSM_PIECE_PTS: usize = 8_192;

/// Streaming prime-order subgroup check for BN254 `G2` points decoded with on-curve
/// validation only. Each flush adds `sum c_i P_i` to every trial accumulator, with fresh
/// `c_i` uniform on `[-5034, 5034]`, and `verify_and_reset` tests every accumulator.
struct G2SubgroupChecker {
    accs: [G2Projective; BN254_G2_SUBGROUP_TRIALS],
    pts_buf: Vec<G2Affine>,
    failed: bool,
}

impl G2SubgroupChecker {
    fn new() -> Self {
        Self {
            accs: [G2Projective::zero(); BN254_G2_SUBGROUP_TRIALS],
            pts_buf: Vec::with_capacity(G2_CHECK_CHUNK_PTS),
            failed: false,
        }
    }

    fn flush(&mut self) {
        let pts = &self.pts_buf;
        if pts.is_empty() {
            return;
        }
        if pts.len() <= G2_CHECK_EXACT_MAX_PTS {
            if !pts
                .par_iter()
                .all(|pt| pt.is_in_correct_subgroup_assuming_on_curve())
            {
                self.failed = true;
            }
        } else {
            let sums: Vec<G2Projective> = (0..BN254_G2_SUBGROUP_TRIALS)
                .into_par_iter()
                .map(|_| g2_subgroup_trial(pts))
                .collect();
            for (acc, sum) in self.accs.iter_mut().zip(sums) {
                *acc += sum;
            }
        }
        self.pts_buf.clear();
    }

    fn record_slice(&mut self, pts: &[G2Affine]) {
        let mut slice = pts;
        while !slice.is_empty() {
            let avail = G2_CHECK_CHUNK_PTS - self.pts_buf.len();
            let take = avail.min(slice.len());
            self.pts_buf.extend_from_slice(&slice[..take]);
            slice = &slice[take..];
            if self.pts_buf.len() == G2_CHECK_CHUNK_PTS {
                self.flush();
            }
        }
    }

    fn verify_and_reset(&mut self) -> Result<()> {
        self.flush();
        let ok = !self.failed
            && G2Projective::normalize_batch(&self.accs)
                .par_iter()
                .all(|acc| acc.is_in_correct_subgroup_assuming_on_curve());
        self.accs = [G2Projective::zero(); BN254_G2_SUBGROUP_TRIALS];
        self.failed = false;
        if !ok {
            return Err(PraxisError::DecryptionError(
                "G2 subgroup check failed".into(),
            ));
        }
        Ok(())
    }
}

/// One trial: `sum c_i P_i` with fresh `c_i` uniform on `[-5034, 5034]`.
fn g2_subgroup_trial(pts: &[G2Affine]) -> G2Projective {
    let coeff = Uniform::new_inclusive(-BN254_G2_COEFF_MAX, BN254_G2_COEFF_MAX);
    let coeffs: Vec<i16> = rand::thread_rng()
        .sample_iter(coeff)
        .take(pts.len())
        .collect();
    msm_g2_small_bn254(pts, &coeffs)
}

/// Returns `sum c_i P_i` for BN254 `G2` points and coefficients `c_i` in `[-5034, 5034]`,
/// using bucket sums over a low window of `|c_i|` and a high window for the rest. Buckets
/// are filled with affine additions that share one inversion per round. Runs on the calling
/// thread.
///
/// # Panics
///
/// If `pts` and `coeffs` differ in length or a coefficient is out of range.
pub fn msm_g2_small_bn254(pts: &[G2Affine], coeffs: &[i16]) -> G2Projective {
    assert_eq!(pts.len(), coeffs.len());
    let lo_bits = if pts.len() >= G2_CHECK_ONE_WINDOW_MIN_PTS {
        BN254_G2_COEFF_BITS
    } else {
        G2_CHECK_SPLIT_LO_BITS
    };
    let max = BN254_G2_COEFF_MAX as usize;
    let mask = (1usize << lo_bits) - 1;
    let n_lo = mask.min(max);
    // Bucket ids of `c`: the low digit in `[0, n_lo)`, the high digit after it.
    let ids = |c: i16| {
        let m = usize::from(c.unsigned_abs());
        assert!(m <= max, "coefficient {c} outside [-5034, 5034]");
        let lo = (m & mask).checked_sub(1);
        let hi = (m >> lo_bits).checked_sub(1).map(|h| n_lo + h);
        [lo, hi].into_iter().flatten()
    };
    let mut buckets = vec![G2Affine::zero(); n_lo + (max >> lo_bits)];
    let mut counts = vec![0usize; buckets.len()];
    let mut ends = vec![0usize; buckets.len()];
    let mut scratch = Vec::new();
    let mut segs = Vec::new();
    let mut den = Vec::new();
    for (pts, coeffs) in pts
        .chunks(G2_MSM_PIECE_PTS)
        .zip(coeffs.chunks(G2_MSM_PIECE_PTS))
    {
        // Lay out one segment per bucket: its current value, then its points in input order.
        for (count, b) in counts.iter_mut().zip(&buckets) {
            *count = usize::from(!b.infinity);
        }
        for &c in coeffs {
            for id in ids(c) {
                counts[id] += 1;
            }
        }
        let mut total = 0;
        for (end, &count) in ends.iter_mut().zip(&counts) {
            *end = total;
            total += count;
        }
        scratch.clear();
        scratch.resize(total, G2Affine::zero());
        for (end, b) in ends.iter_mut().zip(&buckets) {
            if !b.infinity {
                scratch[*end] = *b;
                *end += 1;
            }
        }
        for (pt, &c) in pts.iter().zip(coeffs) {
            let pt = if c < 0 { -*pt } else { *pt };
            for id in ids(c) {
                scratch[ends[id]] = pt;
                ends[id] += 1;
            }
        }
        segs.clear();
        segs.extend(
            ends.iter()
                .zip(&counts)
                .filter(|&(_, &count)| count > 1)
                .map(|(&end, &count)| (end - count, count)),
        );
        reduce_segments_affine(&mut scratch, &mut segs, &mut den);
        for ((b, &end), &count) in buckets.iter_mut().zip(&ends).zip(&counts) {
            *b = if count == 0 {
                G2Affine::zero()
            } else {
                scratch[end - count]
            };
        }
    }
    let (lo, hi) = buckets.split_at(n_lo);
    let mut sum = bucket_sum(hi);
    for _ in 0..lo_bits {
        sum.double_in_place();
    }
    sum + bucket_sum(lo)
}

/// Replaces each segment `pts[start..start + len]` by its sum at `pts[start]`, halving every
/// segment per round with affine additions that share one batched inversion.
fn reduce_segments_affine(
    pts: &mut [G2Affine],
    segs: &mut Vec<(usize, usize)>,
    den: &mut Vec<Fq2>,
) {
    while !segs.is_empty() {
        den.clear();
        for &(start, len) in segs.iter() {
            for k in 0..len / 2 {
                den.push(affine_add_den(&pts[start + 2 * k], &pts[start + 2 * k + 1]));
            }
        }
        batch_inversion_serial(den);
        let mut inv = den.iter();
        for (start, len) in segs.iter_mut() {
            for k in 0..*len / 2 {
                let (a, b) = (pts[*start + 2 * k], pts[*start + 2 * k + 1]);
                pts[*start + k] = affine_add_with_inv(&a, &b, inv.next().unwrap());
            }
            if *len % 2 == 1 {
                pts[*start + *len / 2] = pts[*start + *len - 1];
            }
            *len = len.div_ceil(2);
        }
        segs.retain(|&(_, len)| len > 1);
    }
}

/// Denominator inverted for `a + b`: `x_b - x_a` for distinct `x`, `2y` for doubling, and
/// zero when the sum needs no inversion (an identity input, or `b = -a`).
fn affine_add_den(a: &G2Affine, b: &G2Affine) -> Fq2 {
    if a.infinity || b.infinity {
        Fq2::zero()
    } else if a.x != b.x {
        b.x - a.x
    } else if a.y == b.y && !a.y.is_zero() {
        a.y.double()
    } else {
        Fq2::zero()
    }
}

/// Returns `a + b` given `inv`, the inverse of `affine_add_den(a, b)`. Uses `a = 0` in the
/// BN254 `G2` curve equation.
fn affine_add_with_inv(a: &G2Affine, b: &G2Affine, inv: &Fq2) -> G2Affine {
    if a.infinity {
        return *b;
    }
    if b.infinity {
        return *a;
    }
    let (lambda, x3) = if a.x != b.x {
        let lambda = (b.y - a.y) * inv;
        (lambda, lambda.square() - a.x - b.x)
    } else if a.y == b.y && !a.y.is_zero() {
        let x2 = a.x.square();
        let lambda = (x2.double() + x2) * inv;
        (lambda, lambda.square() - a.x.double())
    } else {
        return G2Affine::zero();
    };
    let y3 = lambda * (a.x - x3) - a.y;
    G2Affine::new_unchecked(x3, y3)
}

/// Returns `sum_k (k + 1) * buckets[k]` in about `2 * buckets.len()` affine additions. With
/// `A_0 = 0` and `A_k = buckets[k - 1]`, each level uses
/// `sum_k k A_k = 2 sum_j j (A_2j + A_2j+1) + sum_j A_2j+1`.
fn bucket_sum(buckets: &[G2Affine]) -> G2Projective {
    let mut level = Vec::with_capacity(buckets.len() + 1);
    level.push(G2Affine::zero());
    level.extend_from_slice(buckets);
    let mut odds = Vec::with_capacity(buckets.len());
    let mut odd_segs = Vec::new();
    let mut segs = Vec::new();
    let mut den = Vec::new();
    while level.len() > 1 {
        let start = odds.len();
        odds.extend(level.iter().skip(1).step_by(2));
        odd_segs.push((start, odds.len() - start));
        segs.clear();
        segs.extend((0..level.len() / 2).map(|j| (2 * j, 2)));
        reduce_segments_affine(&mut level, &mut segs, &mut den);
        for j in 1..level.len().div_ceil(2) {
            level[j] = level[2 * j];
        }
        level.truncate(level.len().div_ceil(2));
    }
    segs.clear();
    segs.extend(odd_segs.iter().filter(|&&(_, len)| len > 1));
    reduce_segments_affine(&mut odds, &mut segs, &mut den);
    let mut sum = G2Projective::zero();
    for &(start, _) in odd_segs.iter().rev() {
        sum.double_in_place();
        sum += &odds[start];
    }
    sum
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
        let (slots, _) = raw.as_chunks::<BN254_G1_COMPRESSED_BYTES>();
        if bits.len() < PAR_FOLD_THRESHOLD {
            for (slot, bit) in slots.iter().zip(bits) {
                if !bit.is_zero() {
                    acc += decode_g1(slot)?;
                }
            }
        } else {
            #[cfg(feature = "gpu")]
            if let Some(ctx) = crate::gpu::GpuContext::global() {
                let mut selected = Vec::with_capacity(bits.len() * BN254_G1_COMPRESSED_BYTES);
                for (slot, bit) in slots.iter().zip(bits) {
                    if !bit.is_zero() {
                        selected.extend_from_slice(slot);
                    }
                }
                if selected.len() >= 512 * BN254_G1_COMPRESSED_BYTES {
                    let backend = crate::gpu::GpuBackend::Device(ctx.clone());
                    let pts =
                        crate::gpu::batch_decompress_g1(&backend, &selected).map_err(|e| {
                            PraxisError::DecryptionError(format!("invalid G1 point: {e}"))
                        })?;
                    acc += pts
                        .par_iter()
                        .fold(G1Projective::zero, |mut sum, pt| {
                            sum += pt;
                            sum
                        })
                        .reduce(G1Projective::zero, |a, b| a + b);
                    continue;
                }
            }
            acc += slots
                .par_iter()
                .zip(bits)
                .try_fold(G1Projective::zero, |mut sum, (slot, bit)| {
                    if !bit.is_zero() {
                        sum += decode_g1(slot)?;
                    }
                    Ok(sum)
                })
                .try_reduce(G1Projective::zero, |a, b| Ok(a + b))?;
        }
    }
    Ok(acc)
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
        crate::koshelev::decompress_g1_triples(&raw[..triples_bytes])
            .map_err(|e| PraxisError::DecryptionError(format!("invalid Koshelev G1: {e}")))?
    } else {
        Vec::with_capacity(n_pts)
    };
    for slot in raw[triples_bytes..].chunks_exact(BN254_G1_COMPRESSED_BYTES) {
        pts.push(decode_g1(slot)?);
    }
    Ok(pts)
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
        if bits.len() < PAR_FOLD_THRESHOLD {
            for (slot, bit) in raw.chunks_exact(point_bytes).zip(bits) {
                if !bit.is_zero() {
                    let point = decode(slot)?;
                    record(std::slice::from_ref(&point));
                    acc += point;
                }
            }
        } else {
            let points: Vec<_> = raw
                .par_chunks_exact(point_bytes)
                .zip(bits)
                .filter_map(|(slot, bit)| (!bit.is_zero()).then(|| decode(slot)))
                .collect::<Result<_>>()?;
            record(&points);
            acc += points.par_iter().sum::<Projective<P>>();
        }
    }
    Ok(acc)
}

fn deser_g2_chunk_mode(raw: &[u8], koshelev: bool) -> Result<Vec<G2Affine>> {
    if koshelev {
        crate::koshelev::decompress_g2(raw, true)
            .map_err(|e| PraxisError::DecryptionError(format!("invalid Koshelev G2: {e}")))
    } else {
        deser_g2_chunk_unchecked(raw)
    }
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

    #[cfg(feature = "gpu")]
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

fn prepare_g2_row_bases<F: PrimeField, H: FormOracle<F>>(
    pp: &SparsePublicParams<F>,
    qap: &mut QapTauEval<F>,
    form_oracle: &H,
    seed: &Seed,
    coins: &Coins<F>,
    columns: usize,
) -> Result<[RowBase<F>; 5]> {
    let p = &pp.params;
    let s = &coins.s;
    let mut masks: [Vec<F>; 3] = form_oracle
        .eval_lam_batch(
            p,
            seed,
            &[-s.u, -pp.beta * s.u, pp.beta.pow([(p.m - 1) as u64]) * s.u],
        )
        .try_into()
        .map_err(|_| PraxisError::EncryptionError("expected three form evaluations".into()))?;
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
pub fn encrypt_streaming_bn254_with_coins<W: Write, H: FormOracle, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    seed: Seed,
    coins: &Coins,
) -> Result<Header> {
    encrypt_bn254_rows(w, pp, form_oracle, kdf, msg, (seed, coins), Bn254Rows::Full)
}

/// Deterministic raw ZCPX v3 encryption with explicit randomness. For fixed coins, the
/// body is the corresponding v1 body with publicly unused column suffixes deleted.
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
    encrypt_bn254_rows(w, pp, form_oracle, kdf, msg, (seed, coins), rows)
}

/// Deterministic raw ZCPX v5 encryption with explicit randomness: compact column projection
/// plus Koshelev 96-byte 3-point `G1` batch compression (exact same byte length as v3).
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
    encrypt_bn254_rows(w, pp, form_oracle, kdf, msg, (seed, coins), rows)
}

fn encrypt_bn254_rows<W: Write, H: FormOracle, K: Kdf>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    randomness: (Seed, &Coins),
    rows: Bn254Rows,
) -> Result<Header> {
    let (seed, coins) = randomness;
    let p = &pp.params;
    p.validate_bounds()?;
    coins.check_valid_sparse(pp)?;
    let n_cols = p.n_vars + 1;
    let wire_cols = rows.columns(p);

    // 1. Sparse QAP evaluation at tau in O(D + nnz(S))
    let mut qap_ev = pp.qap.eval_at_tau(p, &pp.relation, coins.s.tau)?;

    // 2. Compute kappa, gT, header, and write framing header first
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

    // 3. Stream G1 in exact `g1Order`: L1, L2, totL1, totL2, QP, RP, GY
    let koshelev = rows.is_koshelev();
    let mut g1_writer = G1BatchWriter::with_koshelev(w, koshelev);
    let y_slice = &coins.y[..n_cols];
    let sum_y: Fr = y_slice.iter().copied().sum();
    let mut tot_l1_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l1_exps.push(pk1 * sum_y);
        g1_writer.push_scaled(pk1, &y_slice[..wire_cols])?;
        if koshelev {
            g1_writer.flush_section()?;
        }
    }

    let l2_base = l2_row_base(coins, &qap_ev.a_tau, wire_cols, sum_y);
    let mut tot_l2_exps = Vec::with_capacity(p.k1);
    for k1 in 0..p.k1 {
        let pk1 = pi_at_raw(pp.beta, coins, k1);
        tot_l2_exps.push(pk1 * l2_base.total);
        g1_writer.push_scaled(pk1, &l2_base.values)?;
        if koshelev {
            g1_writer.flush_section()?;
        }
    }
    drop(l2_base);

    g1_writer.extend_from_slice(&tot_l1_exps)?;
    g1_writer.extend_from_slice(&tot_l2_exps)?;
    if koshelev {
        g1_writer.flush_section()?;
    }

    let mut tau_pow = Fr::one();
    for _ in 0..p.e1 {
        g1_writer.push(coins.s.zeta * tau_pow)?;
        tau_pow *= coins.s.tau;
    }
    if koshelev {
        g1_writer.flush_section()?;
    }

    tau_pow = Fr::one();
    for s in 0..(p.u * p.e1p) {
        if s % p.u != 0 {
            g1_writer.push(coins.s.zeta_p * tau_pow)?;
        }
        tau_pow *= coins.s.tau;
    }
    if koshelev {
        g1_writer.flush_section()?;
    }

    g1_writer.push_scaled(coins.s.zeta4, &y_slice[..wire_cols])?;
    g1_writer.flush_section()?;
    drop(g1_writer);

    // 4. Precompute shared G2 scalar ingredients and stream Plain then Alpha sector
    let u = coins.s.u;
    let b_prime = -pp.beta;
    let [r_plus_a, b_minus_y, mask_v, mask_eo1, mask_eo2] =
        prepare_g2_row_bases(pp, &mut qap_ev, form_oracle, &seed, coins, wire_cols)?;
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

    let mut g2_writer = G2BatchWriter::with_koshelev(w, koshelev);
    for sector_scale in [Fr::one(), coins.s.alpha] {
        // R1 rows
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
        // R2 rows
        for &leg in &legs {
            let lscale = leg_scale_raw(p, coins, leg);
            let s_r2 = sector_scale * lscale * om22_inv;
            tot_r2.push(s_r2 * b_minus_y.total);
            g2_writer.push_scaled(s_r2, &b_minus_y.values)?;
        }
        g2_writer.extend_from_slice(&tot_r1)?;
        g2_writer.extend_from_slice(&tot_r2)?;

        // QB
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z_cell(cell.is_key_cell()) * zeta_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.mq {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_e1;
            }
        }

        // RB
        for &cell in &cells {
            let g_cl = gamma_cell_raw(p, pp.beta, coins, cell);
            let base = sector_scale * g_cl * qap_ev.z0_tau * zeta_p_inv;
            let mut t_pow = Fr::one();
            for _ in 0..p.wr {
                g2_writer.push(base * t_pow)?;
                t_pow *= tau_u_e1p;
            }
        }

        // SC
        for &leg in &legs {
            g2_writer.push(sector_scale * leg_scale_raw(p, coins, leg))?;
        }

        // GB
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
    }
    g2_writer.flush()?;
    drop(g2_writer);

    // 5. Write gT
    gt.0.serialize_compressed(w)
        .map_err(|e| PraxisError::EncryptionError(format!("GT serialize failed: {e}")))?;

    Ok(header)
}

/// Randomized streaming BN254 encryption directly to a `Write` sink.
pub fn encrypt_streaming_bn254<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    encrypt_bn254_randomized(w, pp, form_oracle, kdf, msg, rng, Bn254Rows::Full)
}

/// Randomized ZCPX v3 encryption for a BN254 relation, preserving full-size cryptographic
/// parameters while omitting unused trailing columns. This format requires the v3 reader.
pub fn encrypt_streaming_bn254_compact<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    let rows = Bn254Rows::compact(&pp.params, &pp.relation)?;
    encrypt_bn254_randomized(w, pp, form_oracle, kdf, msg, rng, rows)
}

/// Randomized ZCPX v5 encryption for a BN254 relation: compact column projection plus
/// Koshelev 96-byte 3-point `G1` batch compression (exact same byte length as v3).
pub fn encrypt_streaming_bn254_koshelev<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
) -> Result<Header> {
    let rows = Bn254Rows::koshelev(&pp.params, &pp.relation)?;
    encrypt_bn254_randomized(w, pp, form_oracle, kdf, msg, rng, rows)
}

fn encrypt_bn254_randomized<W: Write, H: FormOracle, K: Kdf, R: Rng>(
    w: &mut W,
    pp: &SparsePublicParams,
    form_oracle: &H,
    kdf: &K,
    msg: &Msg,
    rng: &mut R,
    rows: Bn254Rows,
) -> Result<Header> {
    let mut seed = [0u8; 32];
    rng.fill_bytes(&mut seed);
    let coins = Coins::sample_valid_sparse(pp, rng);
    encrypt_bn254_rows(w, pp, form_oracle, kdf, msg, (seed, &coins), rows)
}

/// Options controlling optional fast-paths during streaming BN254 decryption.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecryptOptions {
    /// Skip batched `G2` prime-order subgroup validation. Only safe when the ciphertext is
    /// known to be honestly generated (e.g., verified via `zk-PoCE` / trusted benchmark).
    pub skip_g2_subgroup_check: bool,
    /// When the witness has more ones than zeros on a full-width stream, fold the `0`-bit
    /// positions and subtract from the published `totL1`/`totL2`/`totR1`/`totR2` totals,
    /// capping row decompression at <= 50% of columns.
    pub use_complement_sums: bool,
}

impl DecryptOptions {
    /// Fast-path profile for honestly generated / `zk-PoCE`-verified ciphertexts
    /// (matches Section 7.2 of the Praxis paper).
    pub const fn fast_honest() -> Self {
        Self {
            skip_g2_subgroup_check: true,
            use_complement_sums: true,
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
    if !pp.relation.is_witness(x) {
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

    // Compute witness-side scalars up front before streaming group elements without materializing v
    let (weights, quot_res) = std::thread::scope(|s| {
        let q_handle = s.spawn(|| pp.qap.honest_quot(p, &pp.relation, x));
        let w = HonestWeights::compute_streaming(p, pp.beta, form_oracle, &seed, x);
        let q = q_handle.join().expect("honest_quot thread panicked");
        (w, q)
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

    // 1. Stream G1 block using bounded <= 512 KiB row-fold and <= 1.1 MiB MSM chunks
    let koshelev = rows.is_koshelev();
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

    let mut g1_chunk_buf =
        vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BN254_G1_COMPRESSED_BYTES];
    let mut l1_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        let row = if koshelev {
            fold_g1_row_koshelev(r, fold_bits, &mut g1_chunk_buf)?
        } else {
            fold_g1_row(r, fold_bits, &mut g1_chunk_buf)?
        };
        l1_x.push(row);
    }
    let mut l2_x = Vec::with_capacity(p.k1);
    for _ in 0..p.k1 {
        let row = if koshelev {
            fold_g1_row_koshelev(r, fold_bits, &mut g1_chunk_buf)?
        } else {
            fold_g1_row(r, fold_bits, &mut g1_chunk_buf)?
        };
        l2_x.push(row);
    }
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

    // Stream QP[a] in bounded chunks and accumulate hk_qp[j], ho_qp[j] via VariableBaseMSM
    let msm_chunk_pts = if koshelev {
        (DEC_G1_CHUNK_PTS / 3) * 3
    } else {
        DEC_G1_CHUNK_PTS
    };
    let mut hk_qp = vec![G1Projective::zero(); p.mq];
    let mut ho_qp = vec![G1Projective::zero(); p.mq];
    let mut g1_raw_buf = vec![0u8; p.e1.min(msm_chunk_pts) * BN254_G1_COMPRESSED_BYTES];
    let mut g1_scalars = Vec::with_capacity(p.e1.min(msm_chunk_pts));
    for start in (0..p.e1).step_by(msm_chunk_pts) {
        let len = (p.e1 - start).min(msm_chunk_pts);
        let byte_len = len * BN254_G1_COMPRESSED_BYTES;
        r.read_exact(&mut g1_raw_buf[..byte_len]).map_err(io_err)?;
        let pts = if koshelev {
            deser_g1_koshelev_chunk(&g1_raw_buf[..byte_len])?
        } else {
            deser_g1_chunk(&g1_raw_buf[..byte_len])?
        };
        for j in 0..p.mq {
            g1_scalars.clear();
            let mut any_nz = false;
            for a in start..start + len {
                let ck = poly_coeff(&quot.hk, a + p.e1 * j);
                if !ck.is_zero() {
                    any_nz = true;
                }
                g1_scalars.push(-ck);
            }
            if any_nz {
                hk_qp[j] += msm_g1(&pts, &g1_scalars);
            }

            g1_scalars.clear();
            let mut any_nz_ho = false;
            for a in start..start + len {
                let co = poly_coeff(&quot.ho, a + p.e1 * j);
                if !co.is_zero() {
                    any_nz_ho = true;
                }
                g1_scalars.push(-co);
            }
            if any_nz_ho {
                ho_qp[j] += msm_g1(&pts, &g1_scalars);
            }
        }
    }

    // Stream RP[s] (non-multiples of U) in bounded chunks and accumulate r_rp[j] via VariableBaseMSM
    let mut r_rp = vec![G1Projective::zero(); p.wr];
    let mut a_cursor = 0usize;
    let mut remaining_rp = (p.u - 1) * p.e1p;
    let mut a_indices = Vec::with_capacity(remaining_rp.min(msm_chunk_pts));
    while remaining_rp > 0 {
        let len = remaining_rp.min(msm_chunk_pts);
        let byte_len = len * BN254_G1_COMPRESSED_BYTES;
        if g1_raw_buf.len() < byte_len {
            g1_raw_buf.resize(byte_len, 0);
        }
        r.read_exact(&mut g1_raw_buf[..byte_len]).map_err(io_err)?;
        let pts = if koshelev {
            deser_g1_koshelev_chunk(&g1_raw_buf[..byte_len])?
        } else {
            deser_g1_chunk(&g1_raw_buf[..byte_len])?
        };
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
                *acc += msm_g1(&pts, &g1_scalars);
            }
        }
        remaining_rp -= len;
    }

    let gy_x = if koshelev {
        fold_g1_row_koshelev(r, x_slice, &mut g1_chunk_buf)?
    } else {
        fold_g1_row(r, x_slice, &mut g1_chunk_buf)?
    };
    drop(g1_chunk_buf);
    drop(g1_raw_buf);
    drop(g1_scalars);
    drop(a_indices);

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

    // 2. Stream Plain then Alpha G2 sectors and evaluate (lam0, psi0), (lam1, psi1)
    let mut g2_chunk_buf =
        vec![0u8; n_cols.min(DEC_ROW_FOLD_CHUNK_PTS) * BN254_G2_COMPRESSED_BYTES];
    let mut g2_checker = G2SubgroupChecker::new();
    let mut g2_raw_buf = Vec::new();
    let mut g2_col_pts = Vec::new();
    let mut g2_scalars = Vec::new();

    let skip_g2_sg = options.skip_g2_subgroup_check;
    let mut eval_sector = |r: &mut R| -> Result<(PairingOutput<Bn254>, PairingOutput<Bn254>)> {
        let mut r1_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r1_x.push(fold_g2_row(
                r,
                fold_bits,
                &mut g2_chunk_buf,
                &mut g2_checker,
                skip_g2_sg,
                koshelev,
            )?);
        }
        let mut r2_x = Vec::with_capacity(legs.len());
        for _ in 0..legs.len() {
            r2_x.push(fold_g2_row(
                r,
                fold_bits,
                &mut g2_chunk_buf,
                &mut g2_checker,
                skip_g2_sg,
                koshelev,
            )?);
        }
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

        // Fold QB directly into qb_key[j] and qb_other[j], skipping zero-weight cells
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
            let flush_qb = |raw: &mut Vec<u8>,
                            weights_buf: &mut Vec<Fr>,
                            col_pts: &mut Vec<G2Affine>,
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
                for (j, slot) in qb_other.iter_mut().enumerate().take(p.mq) {
                    col_pts.clear();
                    for c_idx in 0..weights_buf.len() {
                        col_pts.push(pts[c_idx * p.mq + j]);
                    }
                    *slot += msm_g2(col_pts, weights_buf);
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

        // Fold RB directly into rb_sum[j], skipping zero-weight cells
        let mut rb_sum = vec![G2Projective::zero(); p.wr];
        {
            let cell_bytes = p.wr * BN254_G2_COMPRESSED_BYTES;
            let cells_per_chunk = (DEC_G2_CHUNK_PTS / p.wr.max(1)).max(1);
            let mut skip_bytes = 0usize;
            g2_raw_buf.clear();
            g2_scalars.clear();
            let flush_rb = |raw: &mut Vec<u8>,
                            weights_buf: &mut Vec<Fr>,
                            col_pts: &mut Vec<G2Affine>,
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
                for (j, slot) in rb_sum.iter_mut().enumerate().take(p.wr) {
                    col_pts.clear();
                    for c_idx in 0..weights_buf.len() {
                        col_pts.push(pts[c_idx * p.wr + j]);
                    }
                    *slot += msm_g2(col_pts, weights_buf);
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

        // Read SC
        let sc_bytes = legs.len() * BN254_G2_COMPRESSED_BYTES;
        g2_raw_buf.resize(sc_bytes, 0);
        r.read_exact(&mut g2_raw_buf[..sc_bytes]).map_err(io_err)?;
        let sc_aff = deser_g2_chunk_mode(&g2_raw_buf[..sc_bytes], koshelev)?;
        if !skip_g2_sg {
            g2_checker.record_slice(&sc_aff);
        }

        // Fold GB and GM directly into acc_gy_g2 via bounded chunked MSM, skipping zero scalars
        let mut acc_gy_g2 = G2Projective::zero();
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
                        acc_gy_g2 += msm_g2(&pts, &g2_scalars);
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
                acc_gy_g2 += msm_g2(&pts, &g2_scalars);
                g2_raw_buf.clear();
                g2_scalars.clear();
            }
            if skip_bytes > 0 {
                skip_exact(r, skip_bytes, &mut skip_scratch)?;
            }
        }

        // Check G2 subgroup membership for the entire sector before multi_pairing: 10 random
        // combination trials with coefficients in [-5034, 5034], error <= 10069^-10 < 2^-132
        if !skip_g2_sg {
            g2_checker.verify_and_reset()?;
        }

        // Assemble G2 inputs for Lambda (2*K1 + 2*Mq + Wr + 1 pairings total) and Psi (K1 pairings)
        let mut g2_lam = Vec::with_capacity(2 * p.k1 + 2 * p.mq + p.wr + 1);
        let mut g2_psi = Vec::with_capacity(p.k1);

        for k1 in 0..p.k1 {
            let mut acc_r1 = G2Projective::zero();
            let mut acc_r2 = G2Projective::zero();
            let mut acc_sc = G2Projective::zero();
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
                        acc_sc += G2Projective::from(sc_aff[l_idx]) * w;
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

        let lam_val = Bn254Groups::multi_pairing_g1_affine(&g1_lam_aff, &g2_lam);
        let psi_val = Bn254Groups::multi_pairing_g1_affine(&g1_psi_aff, &g2_psi);
        Ok((lam_val, psi_val))
    };

    let (lam0, psi0) = eval_sector(r)?;
    let (lam1, psi1) = eval_sector(r)?;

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
    let Some(t) = find_t_auto_windowed::<Bn254Groups>(&h_prime, &psi1, p.n_vars, p.g, p.t_bound)
    else {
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
    let [r_plus_a, b_minus_y, mask_v, mask_eo1, mask_eo2] =
        prepare_g2_row_bases(pp, &mut qap_ev, form_oracle, &seed, coins, wire_cols)?;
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
        let w = HonestWeights::compute_streaming(p, pp.beta, form_oracle, &seed, x);
        let q = q_handle.join().expect("honest_quot thread panicked");
        (w, q)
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
        // meaning Q + (-Q) = 0 in the folded R1 accumulator; independent per-point trial
        // coefficients in the subgroup check must still catch it.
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

    /// Prime factors of the BN254 `G2` cofactor `h2 = 2p - r` as little-endian limbs.
    const BN254_H2_FACTORS: [&[u64]; 4] = [
        &[10_069],
        &[5_864_401],
        &[1_875_725_156_269],
        &[
            0x9b6e_0b35_8e0d_894d,
            0xe9da_b924_0f0c_6ab8,
            0x0002_1031_5729_f570,
        ],
    ];

    /// Returns a nonzero `G2` cofactor point of order `BN254_H2_FACTORS[factor]`.
    fn bn254_g2_cofactor_torsion(factor: usize) -> G2Affine {
        use ark_ff::UniformRand;
        let mut rng = StdRng::seed_from_u64(0x7031 + factor as u64);
        loop {
            let x = ark_bn254::Fq2::rand(&mut rng);
            let Some(pt) = G2Affine::get_point_from_x_unchecked(x, false) else {
                continue;
            };
            let mut t = pt.mul_bigint(Fr::MODULUS).into_affine();
            for (i, f) in BN254_H2_FACTORS.iter().enumerate() {
                if i != factor {
                    t = t.mul_bigint(f).into_affine();
                }
            }
            if !t.is_zero() {
                assert!(t.mul_bigint(BN254_H2_FACTORS[factor]).is_zero());
                return t;
            }
        }
    }

    fn honest_g2_points(n: usize, seed: u64) -> Vec<G2Affine> {
        use ark_ff::UniformRand;
        let mut rng = StdRng::seed_from_u64(seed);
        let step = G2Affine::generator() * Fr::rand(&mut rng);
        let mut cur = G2Affine::generator() * Fr::rand(&mut rng);
        let pts: Vec<G2Projective> = (0..n)
            .map(|_| {
                let pt = cur;
                cur += step;
                pt
            })
            .collect();
        G2Projective::normalize_batch(&pts)
    }

    fn g2_checker_accepts(pts: &[G2Affine]) -> bool {
        let mut checker = G2SubgroupChecker::new();
        for slice in pts.chunks(DEC_ROW_FOLD_CHUNK_PTS / 3) {
            checker.record_slice(slice);
        }
        checker.verify_and_reset().is_ok()
    }

    fn assert_g2_checker_rejects(pts: &[G2Affine], runs: usize, what: &str) {
        let accepted = (0..runs)
            .into_par_iter()
            .filter(|_| g2_checker_accepts(pts))
            .count();
        assert_eq!(accepted, 0, "{what} accepted in {accepted} of {runs} runs");
    }

    #[test]
    fn g2_subgroup_checker_rejects_order_10069_component() {
        let t = bn254_g2_cofactor_torsion(0);
        let bad = (G2Affine::generator() + t).into_affine();
        assert!(bad.is_on_curve() && !bad.is_in_correct_subgroup_assuming_on_curve());
        // The single-combination check this replaced accepted `bad` in about one of
        // `10069` runs, so about `13` of these.
        assert_g2_checker_rejects(&[bad], 1 << 17, "G + T10069 alone");

        // Pad past the exact-check threshold so the random trials run.
        let mut pts = honest_g2_points(G2_CHECK_EXACT_MAX_PTS + 16, 1);
        pts[17] = bad;
        assert_g2_checker_rejects(&pts, 4096, "G + T10069 in a small flush");

        let mut pts = honest_g2_points(G2_CHECK_CHUNK_PTS, 2);
        pts[G2_CHECK_CHUNK_PTS / 2] = (pts[G2_CHECK_CHUNK_PTS / 2] + t).into_affine();
        assert_g2_checker_rejects(&pts, 8, "Q + T10069 in a full chunk");

        // A rejection resets the checker for the next sector.
        let mut checker = G2SubgroupChecker::new();
        checker.record_slice(&[bad]);
        assert_eq!(
            checker.verify_and_reset().unwrap_err().to_string(),
            PraxisError::DecryptionError("G2 subgroup check failed".into()).to_string()
        );
        checker.record_slice(&honest_g2_points(4, 3));
        checker.verify_and_reset().unwrap();
    }

    #[test]
    fn g2_subgroup_checker_rejects_other_cofactor_components_and_cancelling_pairs() {
        let honest = honest_g2_points(G2_CHECK_EXACT_MAX_PTS + 16, 4);
        let full = honest_g2_points(G2_CHECK_CHUNK_PTS, 5);
        for factor in 1..BN254_H2_FACTORS.len() {
            let t = bn254_g2_cofactor_torsion(factor);
            let mut pts = honest.clone();
            pts[3] = (pts[3] + t).into_affine();
            assert_g2_checker_rejects(&pts, 512, &format!("factor {factor} in a small flush"));
            let mut pts = full.clone();
            pts[7] = (pts[7] + t).into_affine();
            assert_g2_checker_rejects(&pts, 2, &format!("factor {factor} in a full chunk"));
        }

        let t = bn254_g2_cofactor_torsion(0);
        let mut pts = honest.clone();
        pts[5] = (pts[5] + t).into_affine();
        pts[29] = (pts[29] - t).into_affine();
        assert_g2_checker_rejects(&pts, 1024, "(Q0 + T, Q1 - T) in a small flush");
        let mut pts = full;
        pts[100] = (pts[100] + t).into_affine();
        pts[30_000] = (pts[30_000] - t).into_affine();
        assert_g2_checker_rejects(&pts, 4, "(Q0 + T, Q1 - T) in a full chunk");
    }

    #[test]
    fn g2_subgroup_checker_accepts_honest_points_on_every_path() {
        let pts = honest_g2_points(2 * G2_CHECK_CHUNK_PTS + 1000, 6);
        let mut checker = G2SubgroupChecker::new();
        for n in [
            5,
            1000,
            G2_CHECK_ONE_WINDOW_MIN_PTS + 1000,
            G2_CHECK_CHUNK_PTS,
            pts.len(),
        ] {
            for slice in pts[..n].chunks(DEC_ROW_FOLD_CHUNK_PTS / 3) {
                checker.record_slice(slice);
            }
            checker
                .verify_and_reset()
                .unwrap_or_else(|e| panic!("{n} honest points rejected: {e}"));
        }
    }

    #[test]
    fn g2_subgroup_trial_passes_order_10069_component_for_one_coefficient_only() {
        let bad = [(G2Affine::generator() + bn254_g2_cofactor_torsion(0)).into_affine()];
        let passing: Vec<i16> = (-BN254_G2_COEFF_MAX..=BN254_G2_COEFF_MAX)
            .into_par_iter()
            .filter(|&c| {
                msm_g2_small_bn254(&bad, &[c])
                    .into_affine()
                    .is_in_correct_subgroup_assuming_on_curve()
            })
            .collect();
        assert_eq!(passing, [0]);
    }

    #[test]
    fn g2_subgroup_checker_rejects_unless_every_trial_passes() {
        // 10069^10 >= 2^128
        assert!(
            u128::from(BN254_G2_COFACTOR_MIN_PRIME)
                .checked_pow(BN254_G2_SUBGROUP_TRIALS as u32)
                .is_none()
        );
        let passing = G2Projective::from(G2Affine::generator());
        let failing = passing + bn254_g2_cofactor_torsion(0);
        let mut checker = G2SubgroupChecker::new();
        for trial in 0..BN254_G2_SUBGROUP_TRIALS {
            checker.accs = [passing; BN254_G2_SUBGROUP_TRIALS];
            checker.accs[trial] = failing;
            assert!(
                checker.verify_and_reset().is_err(),
                "trial {trial} is not checked"
            );
        }
        checker.accs = [passing; BN254_G2_SUBGROUP_TRIALS];
        checker.verify_and_reset().unwrap();
    }

    #[test]
    fn msm_g2_small_matches_naive_sum_for_every_coefficient_on_both_window_paths() {
        let range = BN254_G2_COFACTOR_MIN_PRIME as usize;
        let t = bn254_g2_cofactor_torsion(0);
        for n in [range, G2_CHECK_ONE_WINDOW_MIN_PTS] {
            let mut pts = honest_g2_points(n, n as u64);
            pts[3] = (pts[3] + t).into_affine();
            let coeffs: Vec<i16> = (0..n)
                .map(|i| (i * 7919 % range) as i16 - BN254_G2_COEFF_MAX)
                .collect();
            let naive: G2Projective = pts
                .par_iter()
                .zip(&coeffs)
                .map(|(pt, &c)| {
                    let m = pt.mul_bigint([u64::from(c.unsigned_abs())]);
                    if c < 0 { -m } else { m }
                })
                .sum();
            assert_eq!(msm_g2_small_bn254(&pts, &coeffs), naive, "n = {n}");
        }
        assert!(msm_g2_small_bn254(&[], &[]).is_zero());
    }

    #[test]
    #[should_panic(expected = "outside [-5034, 5034]")]
    fn msm_g2_small_rejects_out_of_range_coefficient() {
        let _ = msm_g2_small_bn254(&honest_g2_points(1, 7), &[BN254_G2_COEFF_MAX + 1]);
    }

    fn naive_small_msm(pts: &[G2Affine], coeffs: &[i16]) -> G2Projective {
        pts.par_iter()
            .zip(coeffs)
            .map(|(pt, &c)| {
                let m = pt.mul_bigint([u64::from(c.unsigned_abs())]);
                if c < 0 { -m } else { m }
            })
            .sum()
    }

    #[test]
    fn msm_g2_small_affine_add_matches_projective_on_every_case() {
        assert!(<ark_bn254::g2::Config as SWCurveConfig>::COEFF_A.is_zero());
        let h = honest_g2_points(2, 12);
        let (p, q, zero) = (h[0], h[1], G2Affine::zero());
        let t = bn254_g2_cofactor_torsion(0);
        let pt = (p + t).into_affine();
        let cases = [
            (p, q),
            (p, p),
            (p, -p),
            (zero, p),
            (p, zero),
            (zero, zero),
            (t, t),
            (t, -t),
            (pt, t),
            (pt, pt),
        ];
        let mut den: Vec<Fq2> = cases.iter().map(|(a, b)| affine_add_den(a, b)).collect();
        batch_inversion_serial(&mut den);
        for (i, ((a, b), inv)) in cases.iter().zip(&den).enumerate() {
            let sum = affine_add_with_inv(a, b, inv);
            assert_eq!(sum, (*a + *b).into_affine(), "case {i}");
            assert!(sum.is_on_curve(), "case {i}");
        }
    }

    #[test]
    fn msm_g2_small_matches_naive_sum_on_repeated_cancelling_and_identity_points() {
        let h = honest_g2_points(2, 13);
        let (p, q, zero) = (h[0], h[1], G2Affine::zero());
        let t = bn254_g2_cofactor_torsion(0);
        let qt = (q + t).into_affine();
        // On the one-window path each run fills one bucket: doubling chains, `P` with `-P`,
        // the identity and cofactor torsion.
        let runs: [(&[G2Affine], i16); 10] = [
            (&[p; 9], 1000),
            (&[p, -p], 1001),
            (&[p, -p, p], 1002),
            (&[zero, q, zero, zero], 1003),
            (&[qt, q, t, -t, t], 1004),
            (&[t; 6], -1005),
            (&[zero; 3], BN254_G2_COEFF_MAX),
            (&[p, p, -p, -p], -BN254_G2_COEFF_MAX),
            (&[q, q], 777),
            (&[q, -q], -778),
        ];
        let filler = honest_g2_points(G2_CHECK_ONE_WINDOW_MIN_PTS, 14);
        for n in [64, G2_MSM_PIECE_PTS + 64, G2_CHECK_ONE_WINDOW_MIN_PTS] {
            let mut pts = Vec::with_capacity(n);
            let mut coeffs = Vec::with_capacity(n);
            for &(run, c) in &runs {
                pts.extend_from_slice(run);
                coeffs.extend(std::iter::repeat_n(c, run.len()));
            }
            // `c` and `-c` on one point cancel in the same bucket.
            pts.extend([q, q]);
            coeffs.extend([779, -779]);
            while pts.len() < n {
                let i = pts.len();
                pts.push(filler[i]);
                coeffs.push((i * 7919 % 900) as i16 - 450);
            }
            if n > G2_MSM_PIECE_PTS {
                // Later pieces add to a cancelled bucket, a `9P` bucket and a `P` bucket.
                pts[n - 3..].copy_from_slice(&[p, p, p]);
                coeffs[n - 3..].copy_from_slice(&[1001, 1000, -1002]);
            }
            assert_eq!(
                msm_g2_small_bn254(&pts, &coeffs),
                naive_small_msm(&pts, &coeffs),
                "n = {n}"
            );
        }
        let same = vec![qt; 3000];
        let coeffs = vec![-4321; same.len()];
        assert_eq!(
            msm_g2_small_bn254(&same, &coeffs),
            naive_small_msm(&same, &coeffs)
        );
    }

    #[test]
    fn msm_g2_small_bucket_sum_matches_naive_weights() {
        let h = honest_g2_points(200, 15);
        let t = bn254_g2_cofactor_torsion(0);
        let mut cases: Vec<Vec<G2Affine>> = [0, 1, 2, 3, 4, 5, 166, 200]
            .iter()
            .map(|&len| h[..len].to_vec())
            .collect();
        for b in &mut cases[6..] {
            b[3] = G2Affine::zero();
            b[2] = b[0];
            b[6] = -b[4];
            b[8] = -b[7];
            b[10] = b[9];
            b[20..24].copy_from_slice(&[t, t, -t, t]);
            *b.last_mut().unwrap() = G2Affine::zero();
        }
        cases.push(vec![h[0]; 37]);
        cases.push(vec![G2Affine::zero(); 9]);
        for b in &cases {
            let naive: G2Projective = b
                .iter()
                .enumerate()
                .map(|(k, bk)| bk.mul_bigint([k as u64 + 1]))
                .sum();
            assert_eq!(bucket_sum(b), naive, "{} buckets", b.len());
        }
    }

    #[test]
    fn bn254_g2_cofactor_has_no_prime_factor_below_min_prime() {
        use ark_ec::CurveConfig;
        let h2 = <ark_bn254::g2::Config as CurveConfig>::COFACTOR;
        let rem = |d: u64| {
            h2.iter().rev().fold(0u128, |r, &limb| {
                ((r << 64) | u128::from(limb)) % u128::from(d)
            })
        };
        assert_eq!(rem(BN254_G2_COFACTOR_MIN_PRIME), 0);
        for d in 2..BN254_G2_COFACTOR_MIN_PRIME {
            assert_ne!(rem(d), 0, "{d} divides h2");
        }
        assert_eq!(
            2 * u64::from(BN254_G2_COEFF_MAX.unsigned_abs()) + 1,
            BN254_G2_COFACTOR_MIN_PRIME
        );

        let mut prod = BN254_H2_FACTORS[3].to_vec();
        for f in &BN254_H2_FACTORS[..3] {
            let mut carry = 0u128;
            for limb in prod.iter_mut() {
                let v = u128::from(*limb) * u128::from(f[0]) + carry;
                *limb = v as u64;
                carry = v >> 64;
            }
            if carry != 0 {
                prod.push(carry as u64);
            }
        }
        assert_eq!(prod, h2);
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
