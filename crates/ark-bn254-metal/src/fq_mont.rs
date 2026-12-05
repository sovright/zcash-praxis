use std::marker::PhantomData;

use ark_bn254::{Fq, Fq2, Fq6, Fq12, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::AffineRepr;
use ark_ff::{BigInt, Fp, PrimeField};
use bytemuck::{Pod, Zeroable};

/// BN254 base field modulus `p` in little-endian `[u64; 4]`.
pub const FQ_MODULUS: [u64; 4] = [
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// Montgomery `R = 2^256 mod p` in little-endian `[u64; 4]`.
pub const FQ_R: [u64; 4] = [
    0xd35d_438d_c58f_0d9d,
    0x0a78_eb28_f5c7_0b3d,
    0x666e_a36f_7879_462c,
    0x0e0a_77c1_9a07_df2f,
];

/// Montgomery `R^2 mod p` in little-endian `[u64; 4]`.
pub const FQ_R2: [u64; 4] = [
    0xf32c_fc5b_538a_fa89,
    0xb5e7_1911_d445_01fb,
    0x47ab_1eff_0a41_7ff6,
    0x06d8_9f71_cab8_351f,
];

/// Montgomery inverse `-p^{-1} mod 2^64`.
pub const FQ_INV: u64 = 0x87d2_0782_e486_6389;

/// 256-bit little-endian limb container (stores BN254 `Fq` in Montgomery form,
/// or canonical `Fr` scalar limbs for Booth encoding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuU256 {
    pub limbs: [u64; 4],
}

impl GpuU256 {
    #[inline]
    pub fn from_fq(x: Fq) -> Self {
        Self { limbs: x.0.0 }
    }

    #[inline]
    pub fn to_fq(self) -> Fq {
        let out: Fq = Fp(BigInt(self.limbs), PhantomData);
        debug_assert!(!out.is_geq_modulus());
        out
    }

    #[inline]
    pub fn from_fr_canonical(s: Fr) -> Self {
        Self {
            limbs: s.into_bigint().0,
        }
    }
}

/// `Fq2 = Fq[u] / (u^2 + 1)` in Montgomery form.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuFq2 {
    pub c0: GpuU256,
    pub c1: GpuU256,
}

impl GpuFq2 {
    #[inline]
    pub fn from_fq2(x: Fq2) -> Self {
        Self {
            c0: GpuU256::from_fq(x.c0),
            c1: GpuU256::from_fq(x.c1),
        }
    }

    #[inline]
    pub fn to_fq2(self) -> Fq2 {
        Fq2::new(self.c0.to_fq(), self.c1.to_fq())
    }
}

/// `Fq6 = Fq2[v] / (v^3 - (9 + u))` in Montgomery form.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuFq6 {
    pub c0: GpuFq2,
    pub c1: GpuFq2,
    pub c2: GpuFq2,
}

impl GpuFq6 {
    #[inline]
    pub fn from_fq6(x: Fq6) -> Self {
        Self {
            c0: GpuFq2::from_fq2(x.c0),
            c1: GpuFq2::from_fq2(x.c1),
            c2: GpuFq2::from_fq2(x.c2),
        }
    }

    #[inline]
    pub fn to_fq6(self) -> Fq6 {
        Fq6::new(self.c0.to_fq2(), self.c1.to_fq2(), self.c2.to_fq2())
    }
}

/// `Fq12 = Fq6[w] / (w^2 - v)` in Montgomery form.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuFq12 {
    pub c0: GpuFq6,
    pub c1: GpuFq6,
}

impl GpuFq12 {
    #[inline]
    pub fn from_fq12(x: Fq12) -> Self {
        Self {
            c0: GpuFq6::from_fq6(x.c0),
            c1: GpuFq6::from_fq6(x.c1),
        }
    }

    #[inline]
    pub fn to_fq12(self) -> Fq12 {
        Fq12::new(self.c0.to_fq6(), self.c1.to_fq6())
    }
}

/// Affine `G1` point in Montgomery form with explicit 8-byte alignment.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuG1Affine {
    pub x: GpuU256,
    pub y: GpuU256,
    pub infinity: u32,
    pub _pad: u32,
}

impl GpuG1Affine {
    #[inline]
    pub fn from_affine(pt: G1Affine) -> Self {
        match pt.xy() {
            Some((x, y)) => Self {
                x: GpuU256::from_fq(x),
                y: GpuU256::from_fq(y),
                infinity: 0,
                _pad: 0,
            },
            None => Self {
                x: GpuU256::default(),
                y: GpuU256::default(),
                infinity: 1,
                _pad: 0,
            },
        }
    }

    /// Convert a GPU-decompressed `G1` point into `G1Affine`, returning `None` if the
    /// GPU flagged the input as invalid (`infinity > 1`).
    #[inline]
    pub fn to_affine_checked(self) -> Option<G1Affine> {
        match self.infinity {
            0 => Some(G1Affine::new_unchecked(self.x.to_fq(), self.y.to_fq())),
            1 => Some(G1Affine::identity()),
            _ => None,
        }
    }
}

/// Jacobian projective `G1` point in Montgomery form.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuG1Proj {
    pub x: GpuU256,
    pub y: GpuU256,
    pub z: GpuU256,
}

impl GpuG1Proj {
    #[inline]
    pub fn to_projective(self) -> G1Projective {
        G1Projective::new_unchecked(self.x.to_fq(), self.y.to_fq(), self.z.to_fq())
    }
}

/// Affine `G2` point in Montgomery form with explicit 8-byte alignment.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuG2Affine {
    pub x: GpuFq2,
    pub y: GpuFq2,
    pub infinity: u32,
    pub _pad: u32,
}

impl GpuG2Affine {
    #[inline]
    pub fn from_affine(pt: G2Affine) -> Self {
        match pt.xy() {
            Some((x, y)) => Self {
                x: GpuFq2::from_fq2(x),
                y: GpuFq2::from_fq2(y),
                infinity: 0,
                _pad: 0,
            },
            None => Self {
                x: GpuFq2::default(),
                y: GpuFq2::default(),
                infinity: 1,
                _pad: 0,
            },
        }
    }

    /// Convert a GPU-decompressed `G2` point into `G2Affine`, returning `None` if the
    /// GPU flagged the input as invalid (`infinity > 1`).
    #[inline]
    pub fn to_affine_checked(self) -> Option<G2Affine> {
        match self.infinity {
            0 => Some(G2Affine::new_unchecked(self.x.to_fq2(), self.y.to_fq2())),
            1 => Some(G2Affine::identity()),
            _ => None,
        }
    }
}

/// Jacobian projective `G2` point in Montgomery form.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuG2Proj {
    pub x: GpuFq2,
    pub y: GpuFq2,
    pub z: GpuFq2,
}

impl GpuG2Proj {
    #[inline]
    pub fn to_projective(self) -> G2Projective {
        G2Projective::new_unchecked(self.x.to_fq2(), self.y.to_fq2(), self.z.to_fq2())
    }
}

/// Kernel parameters for GPU Kangaroo dispatch.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuKangarooParams {
    pub dp_mask: u64,
    pub n_walkers: u32,
    pub steps_per_dispatch: u32,
    pub max_dps: u32,
    pub _pad: u32,
}

/// Per-walker state stored in shared GPU memory across dispatches.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuKangarooWalker {
    pub pt: GpuFq12,
    pub dist_lo: u64,
    pub dist_hi: u64,
    pub is_tame: u32,
    pub walker_id: u32,
}

/// Jump base entry `(pt, step_dist)` for Kangaroo walks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuKangarooJump {
    pub pt: GpuFq12,
    pub dist_lo: u64,
    pub dist_hi: u64,
}

/// Distinguished point emitted by GPU Kangaroo walkers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuKangarooDp {
    pub pt: GpuFq12,
    pub tag: u64,
    pub dist_lo: u64,
    pub dist_hi: u64,
    pub is_tame: u32,
    pub walker_id: u32,
}

/// Negated palindromic degree-12 characteristic polynomial coefficients `(-c_1, ..., -c_6) ∈ Fq^6`
/// for the XTR-style linear recurrence in BN254 `GT`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuXtrCoeffs {
    pub k: [GpuU256; 6],
}

/// Per-lane 12-element ring buffer for XTR trace recurrence stepping on GPU.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuXtrSeed {
    pub w: [GpuU256; 12],
    pub pos: u32,
    pub _pad: u32,
}

/// Dispatch parameters for XTR trace baby-step and giant-step GPU kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuXtrParams {
    pub bitmap_mask: u64,
    pub n_lanes: u32,
    pub steps_per_lane: u32,
    pub max_hits: u32,
    pub emit_initial: u32,
}

/// Candidate hit emitted by GPU giant-step bitmap filtering.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuXtrHit {
    pub fp: u64,
    pub lane_id: u32,
    pub step_in_lane: u32,
}

const _: () = assert!(std::mem::size_of::<GpuU256>() == 32);
const _: () = assert!(std::mem::size_of::<GpuFq2>() == 64);
const _: () = assert!(std::mem::size_of::<GpuFq6>() == 192);
const _: () = assert!(std::mem::size_of::<GpuFq12>() == 384);
const _: () = assert!(std::mem::size_of::<GpuG1Affine>() == 72);
const _: () = assert!(std::mem::size_of::<GpuG1Proj>() == 96);
const _: () = assert!(std::mem::size_of::<GpuG2Affine>() == 136);
const _: () = assert!(std::mem::size_of::<GpuG2Proj>() == 192);
const _: () = assert!(std::mem::size_of::<GpuKangarooParams>() == 24);
const _: () = assert!(std::mem::size_of::<GpuKangarooWalker>() == 408);
const _: () = assert!(std::mem::size_of::<GpuKangarooJump>() == 400);
const _: () = assert!(std::mem::size_of::<GpuKangarooDp>() == 416);
const _: () = assert!(std::mem::size_of::<GpuXtrCoeffs>() == 192);
const _: () = assert!(std::mem::size_of::<GpuXtrSeed>() == 392);
const _: () = assert!(std::mem::size_of::<GpuXtrParams>() == 24);
const _: () = assert!(std::mem::size_of::<GpuXtrHit>() == 16);
