//! Memory presets for streaming BN254 encryption.
//!
//! Encryption can trade memory for speed through its precomputed fixed-base tables:
//!
//! | Preset   | Fixed-base tables             |
//! |----------|-------------------------------|
//! | `Low`    | 12-bit windows, about 10 MiB  |
//! | `Medium` | 14-bit windows, about 30 MiB  |
//! | `High`   | 16-bit windows, about 100 MiB |
//!
//! The tables are built once per process and width. The ciphertext does not depend on the
//! preset.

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

    /// Preset used by [`crate::encrypt_streaming_bn254`].
    pub const ENCRYPT_DEFAULT: Self = Self::High;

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
        }
    }
}
