//! Memory presets for streaming BN254 encryption and decryption.
//!
//! Both operations can trade memory for speed, each through one precomputed table:
//!
//! | Preset   | Encryption: fixed-base tables | Decryption: discrete-log table |
//! |----------|-------------------------------|--------------------------------|
//! | `Low`    | 12-bit windows, about 10 MiB  | none (Pollard's Kangaroo)      |
//! | `Medium` | 14-bit windows, about 30 MiB  | up to 1 GiB                    |
//! | `High`   | 16-bit windows, about 100 MiB | up to 4 GiB                    |
//!
//! The encryption tables are built once per process and width. The decryption table lives
//! only for the final discrete-log search and is sized from the parameters, never above the
//! preset's cap. Each operation takes its own preset.
//!
//! The ciphertext is byte-identical at every encryption preset. A decryption preset only
//! selects how the final discrete logarithm is searched, and every search returns a value
//! checked against the full target, so two presets never recover different messages. The
//! searches are not equally thorough, though: the table covers its window exhaustively,
//! while Kangaroo walks a bounded number of steps.

use std::fmt;
use std::str::FromStr;

/// How much memory an operation may spend on precomputed tables in order to run faster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryPreset {
    /// Smallest footprint.
    Low,
    /// A middle ground.
    Medium,
    /// Fastest.
    High,
}

impl MemoryPreset {
    /// Every preset, smallest first.
    pub const ALL: [Self; 3] = [Self::Low, Self::Medium, Self::High];

    /// Default for streaming BN254 encryption and compressed batch encoding.
    ///
    /// Large CPU batches lazily build G1 and G2 comb tables (~104 MiB combined).
    /// They stay allocated until process exit. Each additional preset used has its
    /// own cache (~145 MiB combined for all three). To limit this cost, use e.g.
    /// [`crate::encrypt_streaming_bn254_with_memory`] with [`Self::Low`] from the start.
    pub const ENCRYPT_DEFAULT: Self = Self::High;

    /// Preset used by [`crate::decrypt_streaming_bn254`]: no table, so decryption needs no
    /// more memory than its streaming working set.
    pub const DECRYPT_DEFAULT: Self = Self::Low;

    /// The preset's lowercase name, as accepted by [`FromStr`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Window width, in bits, of the fixed-base tables used by encryption.
    pub const fn encrypt_window_bits(self) -> usize {
        match self {
            Self::Low => 12,
            Self::Medium => 14,
            Self::High => 16,
        }
    }

    /// Size, in bytes, of the `G1` and `G2` fixed-base tables encryption builds.
    pub const fn encrypt_table_bytes(self) -> u64 {
        let w = self.encrypt_window_bits();
        let entry =
            std::mem::size_of::<ark_bn254::G1Affine>() + std::mem::size_of::<ark_bn254::G2Affine>();
        (255usize.div_ceil(w) as u64) * (1u64 << (w - 1)) * entry as u64
    }

    /// Largest discrete-log table, in bytes, decryption may allocate. `0` means no table.
    pub const fn decrypt_table_cap_bytes(self) -> u64 {
        match self {
            Self::Low => 0,
            Self::Medium => 1 << 30,
            Self::High => 4 << 30,
        }
    }
}

impl fmt::Display for MemoryPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for MemoryPreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|p| p.name() == s)
            .ok_or_else(|| format!("unknown memory preset '{s}' (expected low, medium, or high)"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_parse_by_name_and_grow_monotonically() {
        for p in MemoryPreset::ALL {
            assert_eq!(p.name().parse::<MemoryPreset>(), Ok(p));
            assert_eq!(p.to_string(), p.name());
        }
        assert!("HIGH".parse::<MemoryPreset>().is_err());
        assert!("2G".parse::<MemoryPreset>().is_err());
        for pair in MemoryPreset::ALL.windows(2) {
            assert!(pair[0].encrypt_table_bytes() < pair[1].encrypt_table_bytes());
            assert!(pair[0].decrypt_table_cap_bytes() < pair[1].decrypt_table_cap_bytes());
        }
        assert_eq!(MemoryPreset::Low.decrypt_table_cap_bytes(), 0);
    }
}
