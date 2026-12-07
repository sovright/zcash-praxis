use crate::grid::{Cell, Leg, TieIdx, cell_list, leg_list};
use crate::params::Params;

/// Plain vs. alpha sector, mirroring `Praxis.Sector` (`Praxis/Published.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sector {
    Plain,
    Alpha,
}

impl Sector {
    pub const ALL: [Sector; 2] = [Sector::Plain, Sector::Alpha];
}

/// Cross-polynomial index, mirroring `Praxis.CrossIdx` (`Praxis/Published.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CrossIdx {
    C1Eps,
    C2Eps,
    C3Eps,
    C2Div,
    C3Div,
}

impl CrossIdx {
    pub const ALL: [CrossIdx; 5] = [
        CrossIdx::C1Eps,
        CrossIdx::C2Eps,
        CrossIdx::C3Eps,
        CrossIdx::C2Div,
        CrossIdx::C3Div,
    ];

    pub const fn index(self) -> usize {
        match self {
            CrossIdx::C1Eps => 0,
            CrossIdx::C2Eps => 1,
            CrossIdx::C3Eps => 2,
            CrossIdx::C2Div => 3,
            CrossIdx::C3Div => 4,
        }
    }
}

/// All `G1` ciphertext indices, mirroring `Praxis.G1Idx` (`Praxis/Published.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum G1Idx {
    L1 { k1: usize, i: usize },
    L2 { k1: usize, i: usize },
    TotL1 { k1: usize },
    TotL2 { k1: usize },
    Qp { s: usize },
    Rp { s: usize },
    Gy { i: usize },
}

/// All `G2` ciphertext indices, mirroring `Praxis.G2Idx` (`Praxis/Published.lean`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum G2Idx {
    R1 {
        sector: Sector,
        leg: Leg,
        j: usize,
    },
    R2 {
        sector: Sector,
        leg: Leg,
        j: usize,
    },
    TotR1 {
        sector: Sector,
        leg: Leg,
    },
    TotR2 {
        sector: Sector,
        leg: Leg,
    },
    Qb {
        sector: Sector,
        cell: Cell,
        j: usize,
    },
    Rb {
        sector: Sector,
        cell: Cell,
        j: usize,
    },
    Sc {
        sector: Sector,
        leg: Leg,
    },
    Gb {
        sector: Sector,
        cross: CrossIdx,
        e: usize,
    },
    Gm {
        sector: Sector,
        tie: TieIdx,
        e: usize,
    },
}

/// Exact number of `G1` elements in a ciphertext, matching `Praxis.countG1`.
pub const fn count_g1(params: &Params) -> usize {
    let count = count_g1_for_columns(params, params.n_vars as u64 + 1);
    debug_assert!(count <= usize::MAX as u64);
    count as usize
}

pub(crate) const fn count_g1_for_columns(params: &Params, columns: u64) -> u64 {
    2 * params.k1 as u64 * columns
        + 2 * params.k1 as u64
        + params.e1 as u64
        + (params.u as u64 - 1) * params.e1p as u64
        + columns
}

/// Exact number of `G2` elements in a ciphertext, matching `Praxis.countG2`.
pub const fn count_g2(params: &Params) -> usize {
    let count = count_g2_for_columns(params, params.n_vars as u64 + 1);
    debug_assert!(count <= usize::MAX as u64);
    count as usize
}

pub(crate) const fn count_g2_for_columns(params: &Params, columns: u64) -> u64 {
    let legs = 3 * params.k2 as u64;
    let cells = params.k1 as u64 * legs;
    2 * 2 * legs * columns
        + 2 * 2 * legs
        + 2 * cells * params.mq as u64
        + 2 * cells * params.wr as u64
        + 2 * legs
        + 2 * 5 * (2 * params.n as u64 - 1)
        + 2 * 3 * (params.n as u64 - 1)
}

/// Canonical deterministic order of `G1Idx`, matching `Praxis.g1Order` (`Praxis/Published.lean`).
pub fn g1_order(params: &Params) -> Vec<G1Idx> {
    let mut out = Vec::with_capacity(count_g1(params));
    for k1 in 0..params.k1 {
        for i in 0..=params.n_vars {
            out.push(G1Idx::L1 { k1, i });
        }
    }
    for k1 in 0..params.k1 {
        for i in 0..=params.n_vars {
            out.push(G1Idx::L2 { k1, i });
        }
    }
    for k1 in 0..params.k1 {
        out.push(G1Idx::TotL1 { k1 });
    }
    for k1 in 0..params.k1 {
        out.push(G1Idx::TotL2 { k1 });
    }
    for s in 0..params.e1 {
        out.push(G1Idx::Qp { s });
    }
    for s in 0..(params.u * params.e1p) {
        if s % params.u != 0 {
            out.push(G1Idx::Rp { s });
        }
    }
    for i in 0..=params.n_vars {
        out.push(G1Idx::Gy { i });
    }
    debug_assert_eq!(out.len(), count_g1(params));
    out
}

/// Canonical deterministic order of `G2Idx` for a given sector, matching `Praxis.g2OrderSector`.
pub fn g2_order_sector(params: &Params, sector: Sector) -> Vec<G2Idx> {
    let legs = leg_list(params);
    let cells = cell_list(params);
    let mut out = Vec::with_capacity(count_g2(params) / 2);

    for &leg in &legs {
        for j in 0..=params.n_vars {
            out.push(G2Idx::R1 { sector, leg, j });
        }
    }
    for &leg in &legs {
        for j in 0..=params.n_vars {
            out.push(G2Idx::R2 { sector, leg, j });
        }
    }
    for &leg in &legs {
        out.push(G2Idx::TotR1 { sector, leg });
    }
    for &leg in &legs {
        out.push(G2Idx::TotR2 { sector, leg });
    }
    for &cell in &cells {
        for j in 0..params.mq {
            out.push(G2Idx::Qb { sector, cell, j });
        }
    }
    for &cell in &cells {
        for j in 0..params.wr {
            out.push(G2Idx::Rb { sector, cell, j });
        }
    }
    for &leg in &legs {
        out.push(G2Idx::Sc { sector, leg });
    }
    for cross in CrossIdx::ALL {
        for e in 0..(2 * params.n - 1) {
            out.push(G2Idx::Gb { sector, cross, e });
        }
    }
    for tie in TieIdx::ALL {
        for e in 0..(params.n - 1) {
            out.push(G2Idx::Gm { sector, tie, e });
        }
    }
    out
}

/// Canonical deterministic order of all `G2Idx`, matching `Praxis.g2Order`.
pub fn g2_order(params: &Params) -> Vec<G2Idx> {
    let mut out = g2_order_sector(params, Sector::Plain);
    out.extend(g2_order_sector(params, Sector::Alpha));
    debug_assert_eq!(out.len(), count_g2(params));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_counts_match_order_lengths() {
        let p = Params::toy_bn254();
        assert_eq!(g1_order(&p).len(), count_g1(&p));
        assert_eq!(g2_order(&p).len(), count_g2(&p));
    }
}
