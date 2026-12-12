//! Live `zcashd` / `zebra` / Crosslink PoS JSON-RPC 2.0 client and deterministic local mock server.
//!
//! Connects Zcash RPC endpoints (`getblockchaininfo`, `getblock`, `getrawtransaction` supporting
//! both v5 `"orchard"` and v6 NU6.3 `"ironwood"` bundles, and Crosslink `get_tfl_*` finality
//! endpoints) to [`FinalizedBlockSnapshot`] and [`ZcashRpcOrchardBundle`].
//!
//! Transport uses pure `std::net::TcpStream` HTTP/1.1 so `Cargo.toml` and `Cargo.lock` require
//! zero external HTTP/TLS dependencies. Plaintext TCP never connects to `https://` URLs; `https://`
//! returns an explicit [`RpcError::UnsupportedScheme`].

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ark_bn254::Fr;
use ark_ff::{PrimeField, Zero};
use ff::PrimeField as FfPrimeField;
use pasta_curves::pallas;
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ironwood_crypto::FullIronwoodActionWitness;
use crate::mq_commit::fr_from_hex;
use crate::secure_apps::FinalizedBlockSnapshot;
use crate::trustless_circuit::finalized_block_header_digest;
use crate::types::{
    IronwoodActionPublic, ZcashRpcOrchardAction, ZcashRpcOrchardBundle, ZcashRpcOrchardFlags,
    pallas_base_to_bn254_digest,
};

/// Maximum HTTP response payload accepted from a JSON-RPC server (64 MiB).
pub const MAX_RPC_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum HTTP header block accepted from a JSON-RPC server (64 KiB).
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
/// Maximum HTTP chunk-size line accepted from a JSON-RPC server (8 KiB).
const MAX_HTTP_CHUNK_LINE_BYTES: usize = 8 * 1024;
/// Maximum cumulative HTTP chunked trailer bytes accepted from a JSON-RPC server (64 KiB).
const MAX_HTTP_TRAILER_BYTES: usize = 64 * 1024;
/// Default RPC socket timeout.
const DEFAULT_RPC_TIMEOUT: Duration = Duration::from_secs(15);

/// Errors returned by [`ZcashRpcClient`] and [`MockZcashRpcServer`].
#[derive(Debug, Error)]
pub enum RpcError {
    #[error("invalid RPC URL or credentials: {0}")]
    InvalidUrl(String),
    #[error("unsupported URL scheme: {0}")]
    UnsupportedScheme(String),
    #[error("I/O error communicating with RPC node: {0}")]
    Io(#[from] std::io::Error),
    #[error("HTTP protocol error: {0}")]
    HttpProtocol(String),
    #[error("RPC authentication failed (HTTP {0})")]
    AuthFailed(u16),
    #[error("RPC server returned HTTP {status}: {body}")]
    HttpStatus { status: u16, body: String },
    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("JSON-RPC error {code}: {message}")]
    JsonRpc {
        code: i64,
        message: String,
        data: Option<serde_json::Value>,
    },
    #[error("malformed RPC response: {0}")]
    MalformedResponse(String),
    #[error("block or transaction is not finalized: {0}")]
    NotFinalized(String),
    #[error("cryptographic or consensus validation failed: {0}")]
    Validation(String),
}

/// Finality policy governing Crosslink TFL vs PoW confirmation checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FinalityMode {
    /// Use Crosslink `get_tfl_*` when supported/active; fall back to PoW confirmations ONLY when
    /// Crosslink TFL is unsupported (`-32601`) or inactive (`get_tfl_final_block_height_and_hash`
    /// returns `null`). Never downgrades active `NotYetFinalized` / `CantBeFinalized` to PoW.
    #[default]
    Auto,
    /// Require active Crosslink finality (`Finalized`); never fall back to PoW.
    RequireCrosslink,
    /// Skip Crosslink TFL probes and enforce PoW `confirmations >= min_confirmations`.
    PowOnly,
}

/// Configuration for [`ZcashRpcClient`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZcashRpcConfig {
    pub url: String,
    pub user: Option<String>,
    pub pass: Option<String>,
    pub min_confirmations: u64,
}

impl ZcashRpcConfig {
    /// Construct a new config targeting `url` with default `min_confirmations = 6`.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            user: None,
            pass: None,
            min_confirmations: 6,
        }
    }

    /// Attach HTTP Basic Auth credentials.
    pub fn with_auth(mut self, user: impl Into<String>, pass: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self.pass = Some(pass.into());
        self
    }

    /// Override the minimum confirmation depth for PoW fallback and snapshot finality checks.
    pub fn with_min_confirmations(mut self, min_confirmations: u64) -> Self {
        self.min_confirmations = min_confirmations;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedHttpUrl {
    host: String,
    port: u16,
    host_header: String,
    path: String,
    user: Option<String>,
    pass: Option<String>,
}

fn contains_crlf_or_nul(s: &str) -> bool {
    s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

fn contains_ascii_ws_or_ctrl(s: &str) -> bool {
    s.bytes()
        .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
}

fn parse_rpc_url(url: &str) -> Result<ParsedHttpUrl, RpcError> {
    if contains_crlf_or_nul(url) {
        return Err(RpcError::InvalidUrl(
            "URL contains forbidden control characters".into(),
        ));
    }
    let trimmed = url.trim();
    let Some(scheme_sep) = trimmed.find("://") else {
        return Err(RpcError::InvalidUrl(format!(
            "missing scheme in '{trimmed}' (expected http://...)"
        )));
    };
    let scheme = &trimmed[..scheme_sep];
    if scheme.eq_ignore_ascii_case("https") {
        return Err(RpcError::UnsupportedScheme(
            "https:// is not supported by the zero-dependency plaintext TCP client; use http:// or a local TLS-terminating proxy".into(),
        ));
    }
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(RpcError::UnsupportedScheme(format!(
            "scheme '{scheme}://' is not supported (only http:// is supported)"
        )));
    }

    let rest = &trimmed[scheme_sep + 3..];
    if rest.is_empty() {
        return Err(RpcError::InvalidUrl("missing host".into()));
    }
    if let Some((before_frag, _)) = rest.split_once('#')
        && before_frag.is_empty()
    {
        return Err(RpcError::InvalidUrl("missing host".into()));
    }
    let rest_no_frag = rest.split('#').next().unwrap_or(rest);

    let (authority, path) = match rest_no_frag.find('/') {
        Some(idx) => {
            let (auth, p) = rest_no_frag.split_at(idx);
            (auth, if p.is_empty() { "/" } else { p })
        }
        None => match rest_no_frag.find('?') {
            Some(_) => {
                return Err(RpcError::InvalidUrl(
                    "query string without '/' path separator is invalid".into(),
                ));
            }
            None => (rest_no_frag, "/"),
        },
    };

    if authority.is_empty() {
        return Err(RpcError::InvalidUrl("empty authority in URL".into()));
    }
    if contains_ascii_ws_or_ctrl(path) {
        return Err(RpcError::InvalidUrl(
            "URL path contains forbidden whitespace or control characters".into(),
        ));
    }

    let (userinfo, hostport) = match authority.rsplit_once('@') {
        Some((ui, hp)) => (Some(ui), hp),
        None => (None, authority),
    };

    if let Some(ui) = userinfo
        && contains_ascii_ws_or_ctrl(ui)
    {
        return Err(RpcError::InvalidUrl(
            "URL userinfo contains forbidden whitespace or control characters".into(),
        ));
    }

    let (user, pass) = match userinfo {
        Some(ui) => match ui.split_once(':') {
            Some((u, p)) => (Some(u.to_string()), Some(p.to_string())),
            None => (Some(ui.to_string()), None),
        },
        None => (None, None),
    };

    let (host, port) = if let Some(after_open) = hostport.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(RpcError::InvalidUrl("unclosed IPv6 literal".into()));
        };
        let ipv6 = &after_open[..close_idx];
        if ipv6.is_empty() {
            return Err(RpcError::InvalidUrl("empty IPv6 host".into()));
        }
        let trailing = &after_open[close_idx + 1..];
        let port = if trailing.is_empty() {
            80u16
        } else if let Some(port_str) = trailing.strip_prefix(':') {
            parse_port(port_str)?
        } else {
            return Err(RpcError::InvalidUrl(format!(
                "invalid host/port '{hostport}'"
            )));
        };
        (ipv6.to_string(), port)
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        if h.is_empty() {
            return Err(RpcError::InvalidUrl("empty host before ':'".into()));
        }
        if h.contains(':') {
            return Err(RpcError::InvalidUrl(
                "unbracketed IPv6 address must be wrapped in [...]".into(),
            ));
        }
        (h.to_string(), parse_port(p)?)
    } else {
        (hostport.to_string(), 80u16)
    };

    if host.is_empty() || contains_ascii_ws_or_ctrl(&host) || host.chars().any(char::is_whitespace)
    {
        return Err(RpcError::InvalidUrl(format!("invalid host '{host}'")));
    }

    let host_header = if host.contains(':') {
        if port == 80 {
            format!("[{host}]")
        } else {
            format!("[{host}]:{port}")
        }
    } else if port == 80 {
        host.clone()
    } else {
        format!("{host}:{port}")
    };

    Ok(ParsedHttpUrl {
        host,
        port,
        host_header,
        path: path.to_string(),
        user,
        pass,
    })
}

fn parse_port(s: &str) -> Result<u16, RpcError> {
    if s.is_empty() {
        return Err(RpcError::InvalidUrl("empty port".into()));
    }
    let port: u16 = s
        .parse()
        .map_err(|e| RpcError::InvalidUrl(format!("invalid port '{s}': {e}")))?;
    if port == 0 {
        return Err(RpcError::InvalidUrl("port 0 is invalid".into()));
    }
    Ok(port)
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };

        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if i + 1 < input.len() {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Decode a 64-char **canonical little-endian** hex string (e.g. `finalorchardroot`,
/// Orchard/Ironwood `anchor`, `cv`, `nullifier`, `rk`, `cmx`) WITHOUT reversing bytes.
pub fn canonical_le_hex_to_bytes(hex: &str) -> Result<[u8; 32], RpcError> {
    let trimmed = hex.strip_prefix("0x").unwrap_or(hex);
    if !trimmed.is_ascii() || trimmed.len() != 64 {
        return Err(RpcError::Validation(format!(
            "expected 64 ASCII hex chars, got {} bytes",
            trimmed.len()
        )));
    }
    let mut out = [0u8; 32];
    for (i, (slot, chunk)) in out
        .iter_mut()
        .zip(trimmed.as_bytes().as_chunks::<2>().0.iter())
        .enumerate()
    {
        let pair = std::str::from_utf8(chunk)
            .map_err(|e| RpcError::Validation(format!("non-UTF8 hex at byte {i}: {e}")))?;
        if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(RpcError::Validation(format!(
                "invalid hex byte at {i}: '{pair}'"
            )));
        }
        *slot = u8::from_str_radix(pair, 16)
            .map_err(|e| RpcError::Validation(format!("invalid hex byte at {i}: {e}")))?;
    }
    Ok(out)
}

/// Decode a 64-char **display-order big-endian** Zcash hash hex string (`bestblockhash`,
/// `hash`, `previousblockhash`, `txid`, `get_tfl_*` hash) and reverse it into 32-byte
/// internal little-endian byte order.
pub fn display_hash_hex_to_internal_bytes(hex: &str) -> Result<[u8; 32], RpcError> {
    let mut bytes = canonical_le_hex_to_bytes(hex)?;
    bytes.reverse();
    Ok(bytes)
}

/// Encode 32-byte internal little-endian hash bytes as 64-char display-order big-endian hex.
pub fn internal_bytes_to_display_hash_hex(internal_le: &[u8; 32]) -> String {
    let mut rev = *internal_le;
    rev.reverse();
    hex_encode(&rev)
}

/// Deterministically map a display-order big-endian Zcash block hash hex string into BN254 `Fr`
/// via domain-separated BLAKE3-XOF after reversing to 32-byte internal little-endian order.
pub fn rpc_block_hash_to_fr(display_hex: &str) -> Result<Fr, RpcError> {
    let internal_le = display_hash_hex_to_internal_bytes(display_hex)?;
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/rpc/block-hash-fr/v1");
    h.update(&internal_le);
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    Ok(Fr::from_le_bytes_mod_order(&wide))
}

/// Normalize `zcashd`/`zebra` `getblockchaininfo.chain` (`"main"`, `"test"`, `"regtest"`) into
/// Praxis canonical network names (`"zcash-mainnet"`, `"zcash-testnet"`, `"zcash-regtest"`).
pub fn canonical_network_name(chain: &str) -> String {
    match chain.trim().to_ascii_lowercase().as_str() {
        "main" | "mainnet" | "zcash-mainnet" => "zcash-mainnet".to_string(),
        "test" | "testnet" | "zcash-testnet" => "zcash-testnet".to_string(),
        "regtest" | "zcash-regtest" => "zcash-regtest".to_string(),
        other => other.to_string(),
    }
}

/// Check whether two network identifiers refer to the same Zcash network.
pub fn networks_compatible(a: &str, b: &str) -> bool {
    canonical_network_name(a) == canonical_network_name(b)
}

/// Independently verify that [`FinalizedBlockSnapshot::header_digest_hex`] equals
/// `Poseidon4(prev_block_hash, block_height, tree_root, finality_qc_digest)`.
pub fn verify_finalized_snapshot_header_digest(
    snapshot: &FinalizedBlockSnapshot,
    tree_root: Fr,
) -> Result<bool, RpcError> {
    let prev = fr_from_hex(&snapshot.prev_block_hash_hex)
        .map_err(|e| RpcError::Validation(format!("invalid prev_block_hash_hex: {e}")))?;
    let qc = fr_from_hex(&snapshot.finality_qc_digest_hex)
        .map_err(|e| RpcError::Validation(format!("invalid finality_qc_digest_hex: {e}")))?;
    let hdr = fr_from_hex(&snapshot.header_digest_hex)
        .map_err(|e| RpcError::Validation(format!("invalid header_digest_hex: {e}")))?;
    Ok(finalized_block_header_digest(prev, snapshot.block_height, tree_root, qc) == hdr)
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 & Zebra / zcashd / Crosslink DTOs
// ---------------------------------------------------------------------------

/// Result of probing an optional Crosslink TFL RPC endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TflProbe<T> {
    /// Crosslink TFL returned a non-null result.
    Available(T),
    /// Method exists on the node, but returned JSON `null` (inactive or unknown hash).
    Inactive,
    /// Node returned JSON-RPC `-32601` (Method not found — standard `zcashd`/`zebra`).
    Unsupported,
}

/// Response from `getblockchaininfo`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GetBlockchainInfoResponse {
    pub chain: String,
    pub blocks: u64,
    #[serde(default)]
    pub headers: u64,
    pub bestblockhash: String,
    #[serde(default)]
    pub estimatedheight: Option<u64>,
    #[serde(default)]
    pub verificationprogress: Option<f64>,
    #[serde(default)]
    pub value_pools: Option<serde_json::Value>,
    #[serde(default)]
    pub upgrades: Option<serde_json::Value>,
    #[serde(default)]
    pub consensus: Option<serde_json::Value>,
}

/// Response from `getblock <hash_or_height> <verbosity>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GetBlockResponse {
    pub hash: String,
    pub confirmations: i64,
    #[serde(default)]
    pub height: Option<u64>,
    #[serde(default)]
    pub version: Option<u32>,
    #[serde(default)]
    pub merkleroot: Option<String>,
    #[serde(default)]
    pub finalorchardroot: Option<String>,
    #[serde(default)]
    pub previousblockhash: Option<String>,
    #[serde(default)]
    pub nextblockhash: Option<String>,
    #[serde(default)]
    pub n_tx: Option<usize>,
    #[serde(default)]
    pub tx: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub time: Option<i64>,
    #[serde(default)]
    pub trees: Option<serde_json::Value>,
}

/// Zebra / `zcashd` verbose `orchard` (v5) or `ironwood` (v6 NU6.3) bundle JSON object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RpcOrchardBundle {
    #[serde(default)]
    pub anchor: Option<String>,
    #[serde(default)]
    pub flags: Option<ZcashRpcOrchardFlags>,
    #[serde(default)]
    pub actions: Vec<ZcashRpcOrchardAction>,
    #[serde(default, rename = "valueBalanceZat")]
    pub value_balance_zat: Option<i64>,
}

/// Response from `getrawtransaction <txid> 1`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GetRawTransactionResponse {
    pub txid: String,
    #[serde(default)]
    pub hex: Option<String>,
    #[serde(default)]
    pub height: Option<i64>,
    #[serde(default)]
    pub confirmations: Option<i64>,
    #[serde(default)]
    pub blockhash: Option<String>,
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub orchard: Option<RpcOrchardBundle>,
    #[serde(default)]
    pub ironwood: Option<RpcOrchardBundle>,
}

/// Response from Crosslink `get_tfl_final_block_height_and_hash`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TflBlockHeightAndHash {
    pub height: u64,
    pub hash: String,
}

/// Response from Crosslink `get_tfl_block_finality_from_hash`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TflBlockFinality {
    Finalized,
    NotYetFinalized,
    CantBeFinalized,
}

/// Deserialize fixed-length bytes from either a JSON byte array `[u8; N]` or a hex string.
fn deserialize_bytes_array_or_hex<'de, D, const N: usize>(
    deserializer: D,
) -> Result<Vec<u8>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BytesOrHexVisitor<const N: usize>;

    impl<'de, const N: usize> Visitor<'de> for BytesOrHexVisitor<N> {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "a {N}-byte array or {}-char hex string", N * 2)
        }

        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            let trimmed = v.strip_prefix("0x").unwrap_or(v);
            if !trimmed.is_ascii() || trimmed.len() != N * 2 {
                return Err(E::custom(format!(
                    "expected {} ASCII hex chars, got {} bytes",
                    N * 2,
                    trimmed.len()
                )));
            }
            let mut out = Vec::with_capacity(N);
            for (i, chunk) in trimmed.as_bytes().as_chunks::<2>().0.iter().enumerate() {
                let pair = std::str::from_utf8(chunk)
                    .map_err(|e| E::custom(format!("non-UTF8 hex at byte {i}: {e}")))?;
                if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(E::custom(format!("invalid hex at byte {i}: '{pair}'")));
                }
                let b = u8::from_str_radix(pair, 16)
                    .map_err(|e| E::custom(format!("invalid hex at byte {i}: {e}")))?;
                out.push(b);
            }
            Ok(out)
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::with_capacity(N);
            while let Some(b) = seq.next_element::<u8>()? {
                out.push(b);
            }
            if out.len() != N {
                return Err(de::Error::custom(format!(
                    "expected {N} bytes, got {}",
                    out.len()
                )));
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(BytesOrHexVisitor::<N>)
}

fn deserialize_32_bytes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    deserialize_bytes_array_or_hex::<D, 32>(d)
}

fn deserialize_44_bytes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    deserialize_bytes_array_or_hex::<D, 44>(d)
}

fn deserialize_64_bytes<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
    deserialize_bytes_array_or_hex::<D, 64>(d)
}

/// Signature entry inside Crosslink [`FatPointerToBftBlock`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FatPointerSignature {
    #[serde(deserialize_with = "deserialize_32_bytes")]
    pub public_key: Vec<u8>,
    #[serde(deserialize_with = "deserialize_64_bytes")]
    pub vote_signature: Vec<u8>,
}

/// Crosslink BFT finality fat pointer returned by `get_tfl_fat_pointer_to_bft_chain_tip`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FatPointerToBftBlock {
    #[serde(deserialize_with = "deserialize_44_bytes")]
    pub vote_for_block_without_finalizer_public_key: Vec<u8>,
    #[serde(default)]
    pub signatures: Vec<FatPointerSignature>,
}

/// Validated finalized transaction snapshot + Orchard/Ironwood bundle returned by
/// [`ZcashRpcClient::fetch_finalized_tx_snapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RpcFinalizedTxResult {
    pub network: String,
    pub txid: String,
    pub action_index: usize,
    pub snapshot: FinalizedBlockSnapshot,
    pub bundle: ZcashRpcOrchardBundle,
    pub action_publics: Vec<IronwoodActionPublic>,
    pub tree_root: Fr,
    pub finalized_block_hash: String,
    pub is_crosslink_finalized: bool,
    pub confirmations: u64,
    pub fat_pointer: Option<FatPointerToBftBlock>,
}

/// Validated finalized block snapshot returned by [`ZcashRpcClient::fetch_finalized_tip_snapshot`]
/// and [`ZcashRpcClient::fetch_finalized_block_snapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RpcFinalizedBlockResult {
    pub network: String,
    pub snapshot: FinalizedBlockSnapshot,
    pub tree_root: Fr,
    pub finalized_block_hash: String,
    pub is_crosslink_finalized: bool,
    pub confirmations: u64,
    pub fat_pointer: Option<FatPointerToBftBlock>,
}

#[derive(Debug, Deserialize)]
struct JsonRpcErrorObj {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<serde_json::Value>,
}

/// Synchronous, zero-dependency HTTP/1.1 JSON-RPC 2.0 client for `zcashd` / `zebra` / Crosslink.
pub struct ZcashRpcClient {
    config: ZcashRpcConfig,
    parsed_url: ParsedHttpUrl,
    timeout: Duration,
    next_id: AtomicU64,
}

impl ZcashRpcClient {
    /// Validate URL and credentials and create a new [`ZcashRpcClient`].
    pub fn new(config: ZcashRpcConfig) -> Result<Self, RpcError> {
        let parsed_url = parse_rpc_url(&config.url)?;
        if let Some(ref u) = config.user {
            if contains_crlf_or_nul(u) {
                return Err(RpcError::InvalidUrl(
                    "RPC username contains forbidden control characters".into(),
                ));
            }
            if u.contains(':') {
                return Err(RpcError::InvalidUrl(
                    "RPC username must not contain ':'".into(),
                ));
            }
        }
        if let Some(ref p) = config.pass {
            if contains_crlf_or_nul(p) {
                return Err(RpcError::InvalidUrl(
                    "RPC password contains forbidden control characters".into(),
                ));
            }
            if config.user.is_none() && parsed_url.user.is_none() {
                return Err(RpcError::InvalidUrl(
                    "RPC password provided without RPC username".into(),
                ));
            }
        }
        Ok(Self {
            config,
            parsed_url,
            timeout: DEFAULT_RPC_TIMEOUT,
            next_id: AtomicU64::new(1),
        })
    }

    /// Set read/write/connect timeout for RPC requests.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Borrow the underlying [`ZcashRpcConfig`].
    pub fn config(&self) -> &ZcashRpcConfig {
        &self.config
    }

    fn effective_auth_header(&self) -> Option<String> {
        let user = self
            .config
            .user
            .as_deref()
            .or(self.parsed_url.user.as_deref())?;
        let pass = self
            .config
            .pass
            .as_deref()
            .or(self.parsed_url.pass.as_deref())
            .unwrap_or("");
        let creds = format!("{user}:{pass}");
        Some(format!("Basic {}", base64_encode(creds.as_bytes())))
    }

    fn send_http_post(&self, body_bytes: &[u8]) -> Result<(u16, Vec<u8>), RpcError> {
        let target = (self.parsed_url.host.as_str(), self.parsed_url.port);
        let addrs: Vec<SocketAddr> = target.to_socket_addrs()?.collect();
        if addrs.is_empty() {
            return Err(RpcError::InvalidUrl(format!(
                "DNS resolution returned no addresses for {}:{}",
                self.parsed_url.host, self.parsed_url.port
            )));
        }

        let mut last_err = None;
        let mut connected = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, self.timeout) {
                Ok(stream) => {
                    connected = Some(stream);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let mut stream = connected.ok_or_else(|| {
            last_err.unwrap_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::ConnectionRefused, "connect failed")
            })
        })?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;

        let mut req = String::with_capacity(256 + body_bytes.len());
        let _ = write!(
            &mut req,
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json\r\nConnection: close\r\nContent-Length: {}\r\n",
            self.parsed_url.path,
            self.parsed_url.host_header,
            body_bytes.len()
        );
        if let Some(auth) = self.effective_auth_header() {
            let _ = write!(&mut req, "Authorization: {auth}\r\n");
        }
        req.push_str("\r\n");

        stream.write_all(req.as_bytes())?;
        stream.write_all(body_bytes)?;
        stream.flush()?;

        read_http_response(stream)
    }

    /// Execute a raw JSON-RPC 2.0 call and return the `"result"` [`serde_json::Value`].
    pub fn call_value(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, RpcError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let req_bytes = serde_json::to_vec(&payload)?;
        let (status, resp_bytes) = self.send_http_post(&req_bytes)?;

        if status == 401 || status == 403 {
            return Err(RpcError::AuthFailed(status));
        }

        if !resp_bytes.is_empty()
            && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&resp_bytes)
            && let Some(obj) = val.as_object()
        {
            let jsonrpc_ver = obj.get("jsonrpc").and_then(|v| v.as_str());
            if jsonrpc_ver != Some("2.0") {
                if !(200..300).contains(&status) {
                    return Err(RpcError::HttpStatus {
                        status,
                        body: String::from_utf8_lossy(&resp_bytes).into_owned(),
                    });
                }
                return Err(RpcError::MalformedResponse(format!(
                    "JSON-RPC response missing or invalid 'jsonrpc' version: {:?}",
                    obj.get("jsonrpc")
                )));
            }
            let expected_id = serde_json::Value::from(id);
            if let Some(err_val) = obj.get("error").filter(|v| !v.is_null()) {
                let err_obj: JsonRpcErrorObj =
                    serde_json::from_value(err_val.clone()).map_err(|e| {
                        RpcError::MalformedResponse(format!("malformed JSON-RPC error object: {e}"))
                    })?;
                if err_obj.code != -32700 && obj.get("id") != Some(&expected_id) {
                    return Err(RpcError::MalformedResponse(format!(
                        "JSON-RPC error id mismatch: expected {id}, got {:?}",
                        obj.get("id")
                    )));
                }
                return Err(RpcError::JsonRpc {
                    code: err_obj.code,
                    message: err_obj.message,
                    data: err_obj.data,
                });
            }
            if !(200..300).contains(&status) {
                return Err(RpcError::HttpStatus {
                    status,
                    body: String::from_utf8_lossy(&resp_bytes).into_owned(),
                });
            }
            match obj.get("id") {
                Some(resp_id) if resp_id == &expected_id => {}
                Some(resp_id) => {
                    return Err(RpcError::MalformedResponse(format!(
                        "JSON-RPC id mismatch: expected {id}, got {resp_id}"
                    )));
                }
                None => {
                    return Err(RpcError::MalformedResponse(
                        "JSON-RPC response missing 'id' field".into(),
                    ));
                }
            }
            let result = obj.get("result").cloned().ok_or_else(|| {
                RpcError::MalformedResponse(
                    "JSON-RPC response missing both 'result' and 'error'".into(),
                )
            })?;
            return Ok(result);
        }

        if !(200..300).contains(&status) {
            return Err(RpcError::HttpStatus {
                status,
                body: String::from_utf8_lossy(&resp_bytes).into_owned(),
            });
        }

        let val: serde_json::Value = serde_json::from_slice(&resp_bytes)?;
        Err(RpcError::MalformedResponse(format!(
            "expected JSON-RPC object, got {val}"
        )))
    }

    /// Execute a typed JSON-RPC 2.0 call.
    pub fn call<P: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        method: &str,
        params: P,
    ) -> Result<R, RpcError> {
        let params_val = serde_json::to_value(params)?;
        let result_val = self.call_value(method, params_val)?;
        serde_json::from_value(result_val).map_err(RpcError::Json)
    }

    /// Query `getblockchaininfo`.
    pub fn get_blockchain_info(&self) -> Result<GetBlockchainInfoResponse, RpcError> {
        let info: GetBlockchainInfoResponse =
            self.call("getblockchaininfo", serde_json::json!([]))?;
        let _ = display_hash_hex_to_internal_bytes(&info.bestblockhash)?;
        Ok(info)
    }

    /// Query `getblock <hash_or_height> <verbosity>`.
    pub fn get_block(
        &self,
        hash_or_height: &str,
        verbosity: u8,
    ) -> Result<GetBlockResponse, RpcError> {
        let block: GetBlockResponse =
            self.call("getblock", serde_json::json!([hash_or_height, verbosity]))?;
        let _ = display_hash_hex_to_internal_bytes(&block.hash)?;
        if let Some(ref prev) = block.previousblockhash {
            let _ = display_hash_hex_to_internal_bytes(prev)?;
        }
        Ok(block)
    }

    /// Query `getrawtransaction <txid_hex> 1` (verbose).
    pub fn get_raw_transaction(
        &self,
        txid_hex: &str,
    ) -> Result<GetRawTransactionResponse, RpcError> {
        let _ = display_hash_hex_to_internal_bytes(txid_hex)?;
        let tx: GetRawTransactionResponse =
            self.call("getrawtransaction", serde_json::json!([txid_hex, 1]))?;
        let _ = display_hash_hex_to_internal_bytes(&tx.txid)?;
        if !tx
            .txid
            .eq_ignore_ascii_case(txid_hex.strip_prefix("0x").unwrap_or(txid_hex))
        {
            return Err(RpcError::MalformedResponse(format!(
                "getrawtransaction returned mismatched txid '{}' for requested '{txid_hex}'",
                tx.txid
            )));
        }
        Ok(tx)
    }

    fn probe_tfl<R: for<'de> Deserialize<'de>>(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<TflProbe<R>, RpcError> {
        match self.call_value(method, params) {
            Ok(serde_json::Value::Null) => Ok(TflProbe::Inactive),
            Ok(val) => {
                let parsed: R = serde_json::from_value(val)?;
                Ok(TflProbe::Available(parsed))
            }
            Err(RpcError::JsonRpc { code: -32601, .. }) => Ok(TflProbe::Unsupported),
            Err(e) => Err(e),
        }
    }

    /// Query Crosslink `get_tfl_final_block_height_and_hash`.
    pub fn get_tfl_final_block_height_and_hash(
        &self,
    ) -> Result<TflProbe<TflBlockHeightAndHash>, RpcError> {
        let probe: TflProbe<TflBlockHeightAndHash> =
            self.probe_tfl("get_tfl_final_block_height_and_hash", serde_json::json!([]))?;
        if let TflProbe::Available(ref tip) = probe {
            let _ = display_hash_hex_to_internal_bytes(&tip.hash)?;
        }
        Ok(probe)
    }

    /// Query Crosslink `get_tfl_block_finality_from_hash <block_hash_hex>`.
    pub fn get_tfl_block_finality_from_hash(
        &self,
        block_hash_hex: &str,
    ) -> Result<TflProbe<TflBlockFinality>, RpcError> {
        let _ = display_hash_hex_to_internal_bytes(block_hash_hex)?;
        self.probe_tfl(
            "get_tfl_block_finality_from_hash",
            serde_json::json!([block_hash_hex]),
        )
    }

    /// Query Crosslink `get_tfl_fat_pointer_to_bft_chain_tip`.
    pub fn get_tfl_fat_pointer_to_bft_chain_tip(
        &self,
    ) -> Result<TflProbe<FatPointerToBftBlock>, RpcError> {
        self.probe_tfl(
            "get_tfl_fat_pointer_to_bft_chain_tip",
            serde_json::json!([]),
        )
    }

    /// Fetch and validate a finalized transaction snapshot + Orchard/Ironwood bundle (action `0`).
    pub fn fetch_finalized_tx_snapshot(
        &self,
        txid_hex: &str,
        mode: FinalityMode,
    ) -> Result<RpcFinalizedTxResult, RpcError> {
        self.fetch_finalized_tx_snapshot_at_action(txid_hex, 0, mode)
    }

    /// Fetch and validate a finalized transaction snapshot + Orchard/Ironwood bundle at `action_index`.
    pub fn fetch_finalized_tx_snapshot_at_action(
        &self,
        txid_hex: &str,
        action_index: usize,
        mode: FinalityMode,
    ) -> Result<RpcFinalizedTxResult, RpcError> {
        let normalized_txid = txid_hex.strip_prefix("0x").unwrap_or(txid_hex);
        let _ = display_hash_hex_to_internal_bytes(normalized_txid)?;

        let chain_info = self.get_blockchain_info()?;
        let network = canonical_network_name(&chain_info.chain);

        let tx_resp = self.get_raw_transaction(normalized_txid)?;
        let (bundle, action_publics) = extract_validated_bundle(&tx_resp, action_index)?;

        // Reject mempool / unconfirmed transactions before querying block metadata.
        if let Some(c) = tx_resp.confirmations
            && c <= 0
        {
            return Err(RpcError::NotFinalized(format!(
                "transaction '{normalized_txid}' has confirmations={c}"
            )));
        }
        if let Some(h) = tx_resp.height
            && h < 0
        {
            return Err(RpcError::NotFinalized(format!(
                "transaction '{normalized_txid}' is unconfirmed (height={h})"
            )));
        }

        let tx_block_query = if let Some(ref bh) = tx_resp.blockhash {
            let _ = display_hash_hex_to_internal_bytes(bh)?;
            bh.clone()
        } else if let Some(h) = tx_resp.height.filter(|&h| h >= 0) {
            h.to_string()
        } else {
            return Err(RpcError::NotFinalized(format!(
                "transaction '{normalized_txid}' is in mempool (missing blockhash and height)"
            )));
        };

        let tx_block = self.get_block(&tx_block_query, 1)?;
        if tx_block.confirmations < 0 {
            return Err(RpcError::NotFinalized(format!(
                "block '{}' is orphaned/not on active chain (confirmations={})",
                tx_block.hash, tx_block.confirmations
            )));
        }
        if tx_block.confirmations == 0 {
            return Err(RpcError::NotFinalized(format!(
                "block '{}' has 0 confirmations",
                tx_block.hash
            )));
        }
        if let Some(ref tx_bh) = tx_resp.blockhash {
            let tx_bh_bytes = display_hash_hex_to_internal_bytes(tx_bh)?;
            let blk_hash_bytes = display_hash_hex_to_internal_bytes(&tx_block.hash)?;
            if tx_bh_bytes != blk_hash_bytes {
                return Err(RpcError::Validation(format!(
                    "transaction blockhash '{tx_bh}' does not match getblock hash '{}'",
                    tx_block.hash
                )));
            }
        }
        let tx_list = tx_block.tx.as_ref().ok_or_else(|| {
            RpcError::MalformedResponse(format!(
                "getblock '{}' (verbosity 1) missing 'tx' array",
                tx_block.hash
            ))
        })?;
        if !block_contains_txid(tx_list, normalized_txid) {
            return Err(RpcError::Validation(format!(
                "transaction '{normalized_txid}' not found in block '{}' tx array",
                tx_block.hash
            )));
        }

        let tx_block_height = tx_block
            .height
            .or_else(|| tx_resp.height.and_then(|h| u64::try_from(h).ok()))
            .ok_or_else(|| {
                RpcError::MalformedResponse("block response missing 'height' field".into())
            })?;
        if let (Some(tx_h), Some(blk_h)) = (tx_resp.height, tx_block.height)
            && (tx_h < 0 || (tx_h as u64) != blk_h)
        {
            return Err(RpcError::Validation(format!(
                "transaction height {tx_h} does not match block '{}' height {blk_h}",
                tx_block.hash
            )));
        }

        let finalized =
            self.resolve_finalized_block(&chain_info, &tx_block, tx_block_height, mode)?;

        Ok(RpcFinalizedTxResult {
            network,
            txid: tx_resp.txid,
            action_index,
            snapshot: finalized.snapshot,
            bundle,
            action_publics,
            tree_root: finalized.tree_root,
            finalized_block_hash: finalized.finalized_block_hash,
            is_crosslink_finalized: finalized.is_crosslink_finalized,
            confirmations: finalized.confirmations,
            fat_pointer: finalized.fat_pointer,
        })
    }

    /// Convenience wrapper fetching `(FinalizedBlockSnapshot, ZcashRpcOrchardBundle)` with
    /// [`FinalityMode::Auto`].
    pub fn fetch_finalized_bundle(
        &self,
        txid_hex: &str,
    ) -> Result<(FinalizedBlockSnapshot, ZcashRpcOrchardBundle), RpcError> {
        let res = self.fetch_finalized_tx_snapshot(txid_hex, FinalityMode::Auto)?;
        Ok((res.snapshot, res.bundle))
    }

    /// Fetch and validate the current finalized chain tip snapshot (Crosslink finalized tip when
    /// active, or PoW tip at `blocks - (min_confirmations - 1)` when Crosslink is unsupported/inactive).
    pub fn fetch_finalized_tip_snapshot(
        &self,
        mode: FinalityMode,
    ) -> Result<RpcFinalizedBlockResult, RpcError> {
        let chain_info = self.get_blockchain_info()?;
        let _network = canonical_network_name(&chain_info.chain);

        if mode != FinalityMode::PowOnly {
            match self.get_tfl_final_block_height_and_hash()? {
                TflProbe::Available(tfl_tip) => {
                    let final_block = self.get_block(&tfl_tip.hash, 1)?;
                    if final_block.confirmations <= 0 {
                        return Err(RpcError::NotFinalized(format!(
                            "Crosslink finalized tip '{}' has confirmations={}",
                            final_block.hash, final_block.confirmations
                        )));
                    }
                    match self.get_tfl_block_finality_from_hash(&tfl_tip.hash)? {
                        TflProbe::Available(TflBlockFinality::Finalized) => {}
                        TflProbe::Available(TflBlockFinality::NotYetFinalized) => {
                            return Err(RpcError::NotFinalized(
                                "Crosslink reports tip block NotYetFinalized".into(),
                            ));
                        }
                        TflProbe::Available(TflBlockFinality::CantBeFinalized) => {
                            return Err(RpcError::NotFinalized(
                                "Crosslink reports tip block CantBeFinalized".into(),
                            ));
                        }
                        TflProbe::Inactive => {
                            return Err(RpcError::NotFinalized(
                                "Crosslink TFL active but tip finality status returned null".into(),
                            ));
                        }
                        TflProbe::Unsupported => {
                            return Err(RpcError::MalformedResponse(
                                "Crosslink TFL inconsistent: finality check unsupported".into(),
                            ));
                        }
                    }

                    let tfl_hash_bytes = display_hash_hex_to_internal_bytes(&tfl_tip.hash)?;
                    let final_hash_bytes = display_hash_hex_to_internal_bytes(&final_block.hash)?;
                    if tfl_hash_bytes != final_hash_bytes {
                        return Err(RpcError::MalformedResponse(format!(
                            "Crosslink final block hash '{}' does not match getblock hash '{}'",
                            tfl_tip.hash, final_block.hash
                        )));
                    }
                    let block_height = final_block.height.unwrap_or(tfl_tip.height);
                    if block_height != tfl_tip.height {
                        return Err(RpcError::MalformedResponse(format!(
                            "Crosslink final block height {} does not match getblock height {block_height}",
                            tfl_tip.height
                        )));
                    }
                    let fat_ptr = match self.get_tfl_fat_pointer_to_bft_chain_tip()? {
                        TflProbe::Available(fp) => Some(fp),
                        TflProbe::Inactive | TflProbe::Unsupported => None,
                    };
                    let qc_digest = derive_crosslink_qc_digest(
                        &final_block.hash,
                        block_height,
                        fat_ptr.as_ref(),
                    )?;
                    return build_block_result(
                        &chain_info.chain,
                        &final_block,
                        block_height,
                        block_height,
                        qc_digest,
                        true,
                        fat_ptr,
                    );
                }
                TflProbe::Inactive => {
                    if mode == FinalityMode::RequireCrosslink {
                        return Err(RpcError::NotFinalized("Crosslink TFL is inactive".into()));
                    }
                }
                TflProbe::Unsupported => {
                    if mode == FinalityMode::RequireCrosslink {
                        return Err(RpcError::NotFinalized(
                            "Crosslink TFL is unsupported (-32601)".into(),
                        ));
                    }
                }
            }
        }

        // PoW tip fallback: find block at tip - (min_confirmations.saturating_sub(1))
        let offset = self.config.min_confirmations.saturating_sub(1);
        if chain_info.blocks < offset {
            return Err(RpcError::NotFinalized(format!(
                "chain height {} < required confirmation depth {}",
                chain_info.blocks, self.config.min_confirmations
            )));
        }
        let target_height = chain_info.blocks - offset;
        let query = if target_height == chain_info.blocks {
            chain_info.bestblockhash.clone()
        } else {
            target_height.to_string()
        };
        let final_block = self.get_block(&query, 1)?;
        let min_req = self.config.min_confirmations.max(1);
        if final_block.confirmations < 0 || (final_block.confirmations as u64) < min_req {
            return Err(RpcError::NotFinalized(format!(
                "PoW tip block confirmations {} < required {min_req}",
                final_block.confirmations
            )));
        }
        let block_height = final_block.height.unwrap_or(target_height);
        if block_height != target_height {
            return Err(RpcError::MalformedResponse(format!(
                "getblock({query}) returned mismatched height {block_height} (expected {target_height})"
            )));
        }
        let qc_digest = derive_pow_finality_digest(&final_block.hash, block_height)?;
        build_block_result(
            &chain_info.chain,
            &final_block,
            block_height,
            block_height,
            qc_digest,
            false,
            None,
        )
    }

    /// Fetch and validate finality for a specific `hash_or_height` (e.g., for `market-settle`).
    pub fn fetch_finalized_block_snapshot(
        &self,
        hash_or_height: &str,
        tx_block_height: Option<u64>,
        mode: FinalityMode,
    ) -> Result<RpcFinalizedBlockResult, RpcError> {
        let chain_info = self.get_blockchain_info()?;
        let target_block = self.get_block(hash_or_height, 1)?;
        if target_block.confirmations <= 0 {
            return Err(RpcError::NotFinalized(format!(
                "block '{}' has confirmations={}",
                target_block.hash, target_block.confirmations
            )));
        }
        let target_height = target_block.height.ok_or_else(|| {
            RpcError::MalformedResponse("getblock response missing 'height'".into())
        })?;
        let tx_h = tx_block_height.unwrap_or(target_height);
        if target_height < tx_h {
            return Err(RpcError::NotFinalized(format!(
                "target block height {target_height} < tx block height {tx_h}"
            )));
        }
        let tx_block = if tx_h == target_height {
            target_block.clone()
        } else {
            let blk = self.get_block(&tx_h.to_string(), 1)?;
            if blk.confirmations <= 0 {
                return Err(RpcError::NotFinalized(format!(
                    "tx block '{}' at height {tx_h} has confirmations={}",
                    blk.hash, blk.confirmations
                )));
            }
            if let Some(bh) = blk.height
                && bh != tx_h
            {
                return Err(RpcError::MalformedResponse(format!(
                    "getblock({tx_h}) returned mismatched height {bh}"
                )));
            }
            blk
        };

        if mode != FinalityMode::PowOnly {
            match self.get_tfl_final_block_height_and_hash()? {
                TflProbe::Available(tfl_tip) => {
                    if tfl_tip.height < target_height {
                        return Err(RpcError::NotFinalized(format!(
                            "Crosslink finalized height {} < target block height {target_height}",
                            tfl_tip.height
                        )));
                    }
                    check_tfl_block_finalized(self, &target_block.hash)?;
                    if tx_h != target_height {
                        check_tfl_block_finalized(self, &tx_block.hash)?;
                    }

                    let tfl_hash_bytes = display_hash_hex_to_internal_bytes(&tfl_tip.hash)?;
                    let target_hash_bytes = display_hash_hex_to_internal_bytes(&target_block.hash)?;
                    let fat_ptr = if tfl_hash_bytes == target_hash_bytes {
                        match self.get_tfl_fat_pointer_to_bft_chain_tip()? {
                            TflProbe::Available(fp) => Some(fp),
                            TflProbe::Inactive | TflProbe::Unsupported => None,
                        }
                    } else {
                        None
                    };
                    let qc_digest = derive_crosslink_qc_digest(
                        &target_block.hash,
                        target_height,
                        fat_ptr.as_ref(),
                    )?;
                    return build_block_result(
                        &chain_info.chain,
                        &target_block,
                        tx_h,
                        target_height,
                        qc_digest,
                        true,
                        fat_ptr,
                    );
                }
                TflProbe::Inactive => {
                    if mode == FinalityMode::RequireCrosslink {
                        return Err(RpcError::NotFinalized("Crosslink TFL is inactive".into()));
                    }
                }
                TflProbe::Unsupported => {
                    if mode == FinalityMode::RequireCrosslink {
                        return Err(RpcError::NotFinalized(
                            "Crosslink TFL is unsupported (-32601)".into(),
                        ));
                    }
                }
            }
        }

        // PoW fallback path: enforce min_confirmations on tx_block AND target_block
        if chain_info.blocks < target_height {
            return Err(RpcError::NotFinalized(format!(
                "chain tip height {} < target block height {target_height}",
                chain_info.blocks
            )));
        }
        let min_req = self.config.min_confirmations.max(1);
        let tx_confs = u64::try_from(tx_block.confirmations).map_err(|_| {
            RpcError::NotFinalized(format!(
                "tx block '{}' has negative confirmations ({})",
                tx_block.hash, tx_block.confirmations
            ))
        })?;
        if tx_confs < min_req {
            return Err(RpcError::NotFinalized(format!(
                "insufficient tx block PoW confirmations: {tx_confs} < required {min_req}"
            )));
        }
        let target_confs = u64::try_from(target_block.confirmations).map_err(|_| {
            RpcError::NotFinalized(format!(
                "target block '{}' has negative confirmations ({})",
                target_block.hash, target_block.confirmations
            ))
        })?;
        if target_confs < min_req {
            return Err(RpcError::NotFinalized(format!(
                "insufficient target block PoW confirmations: {target_confs} < required {min_req}"
            )));
        }

        let qc_digest = derive_pow_finality_digest(&target_block.hash, target_height)?;
        build_block_result(
            &chain_info.chain,
            &target_block,
            tx_h,
            target_height,
            qc_digest,
            false,
            None,
        )
    }

    fn resolve_finalized_block(
        &self,
        chain_info: &GetBlockchainInfoResponse,
        tx_block: &GetBlockResponse,
        tx_block_height: u64,
        mode: FinalityMode,
    ) -> Result<RpcFinalizedBlockResult, RpcError> {
        if mode != FinalityMode::PowOnly {
            match self.get_tfl_final_block_height_and_hash()? {
                TflProbe::Available(tfl_tip) => {
                    // Crosslink is active: check tx_block finality directly and NEVER downgrade.
                    check_tfl_block_finalized(self, &tx_block.hash)?;

                    if tfl_tip.height < tx_block_height {
                        return Err(RpcError::NotFinalized(format!(
                            "Crosslink finalized height {} < tx block height {tx_block_height}",
                            tfl_tip.height
                        )));
                    }

                    let tfl_hash_bytes = display_hash_hex_to_internal_bytes(&tfl_tip.hash)?;
                    let tx_blk_hash_bytes = display_hash_hex_to_internal_bytes(&tx_block.hash)?;
                    let final_block = if tfl_hash_bytes == tx_blk_hash_bytes {
                        tx_block.clone()
                    } else {
                        self.get_block(&tfl_tip.hash, 1)?
                    };
                    if final_block.confirmations <= 0 {
                        return Err(RpcError::NotFinalized(format!(
                            "Crosslink finalized block '{}' has confirmations={}",
                            final_block.hash, final_block.confirmations
                        )));
                    }
                    let final_hash_bytes = display_hash_hex_to_internal_bytes(&final_block.hash)?;
                    if final_hash_bytes != tfl_hash_bytes {
                        return Err(RpcError::MalformedResponse(format!(
                            "Crosslink final block hash '{}' does not match getblock hash '{}'",
                            tfl_tip.hash, final_block.hash
                        )));
                    }

                    let final_height = final_block.height.unwrap_or(tfl_tip.height);
                    if final_height != tfl_tip.height {
                        return Err(RpcError::MalformedResponse(format!(
                            "Crosslink final block height {} does not match getblock height {final_height}",
                            tfl_tip.height
                        )));
                    }
                    if final_height < tx_block_height {
                        return Err(RpcError::NotFinalized(format!(
                            "Crosslink finalized block height {final_height} < tx block height {tx_block_height}"
                        )));
                    }

                    let fat_ptr = match self.get_tfl_fat_pointer_to_bft_chain_tip()? {
                        TflProbe::Available(fp) => Some(fp),
                        TflProbe::Inactive | TflProbe::Unsupported => None,
                    };
                    let qc_digest = derive_crosslink_qc_digest(
                        &final_block.hash,
                        final_height,
                        fat_ptr.as_ref(),
                    )?;
                    return build_block_result(
                        &chain_info.chain,
                        &final_block,
                        tx_block_height,
                        final_height,
                        qc_digest,
                        true,
                        fat_ptr,
                    );
                }
                TflProbe::Inactive => {
                    if mode == FinalityMode::RequireCrosslink {
                        return Err(RpcError::NotFinalized("Crosslink TFL is inactive".into()));
                    }
                }
                TflProbe::Unsupported => {
                    if mode == FinalityMode::RequireCrosslink {
                        return Err(RpcError::NotFinalized(
                            "Crosslink TFL is unsupported (-32601)".into(),
                        ));
                    }
                }
            }
        }

        // PoW fallback path
        if tx_block.confirmations < 0 {
            return Err(RpcError::NotFinalized(format!(
                "block '{}' has negative confirmations ({})",
                tx_block.hash, tx_block.confirmations
            )));
        }
        let confs = tx_block.confirmations as u64;
        let min_req = self.config.min_confirmations.max(1);
        if confs < min_req {
            return Err(RpcError::NotFinalized(format!(
                "insufficient PoW confirmations: {confs} < required {min_req}"
            )));
        }
        if chain_info.blocks < tx_block_height {
            return Err(RpcError::NotFinalized(format!(
                "chain tip height {} regressed below tx block height {tx_block_height}",
                chain_info.blocks
            )));
        }

        let best_hash_bytes = display_hash_hex_to_internal_bytes(&chain_info.bestblockhash)?;
        let tx_blk_hash_bytes = display_hash_hex_to_internal_bytes(&tx_block.hash)?;
        let tip_block = if best_hash_bytes == tx_blk_hash_bytes {
            tx_block.clone()
        } else {
            self.get_block(&chain_info.bestblockhash, 1)?
        };
        if tip_block.confirmations <= 0 {
            return Err(RpcError::NotFinalized(format!(
                "tip block '{}' has confirmations={}",
                tip_block.hash, tip_block.confirmations
            )));
        }
        let tip_hash_bytes = display_hash_hex_to_internal_bytes(&tip_block.hash)?;
        if tip_hash_bytes != best_hash_bytes {
            return Err(RpcError::MalformedResponse(format!(
                "bestblockhash '{}' does not match getblock hash '{}'",
                chain_info.bestblockhash, tip_block.hash
            )));
        }
        let tip_height = tip_block.height.unwrap_or(chain_info.blocks);
        if tip_height != chain_info.blocks {
            return Err(RpcError::MalformedResponse(format!(
                "bestblock height {tip_height} does not match getblockchaininfo.blocks {}",
                chain_info.blocks
            )));
        }
        if tip_height < tx_block_height {
            return Err(RpcError::NotFinalized(format!(
                "tip height {tip_height} < tx block height {tx_block_height}"
            )));
        }

        let qc_digest = derive_pow_finality_digest(&tip_block.hash, tip_height)?;
        build_block_result(
            &chain_info.chain,
            &tip_block,
            tx_block_height,
            tip_height,
            qc_digest,
            false,
            None,
        )
    }
}

fn check_tfl_block_finalized(client: &ZcashRpcClient, block_hash: &str) -> Result<(), RpcError> {
    match client.get_tfl_block_finality_from_hash(block_hash)? {
        TflProbe::Available(TflBlockFinality::Finalized) => Ok(()),
        TflProbe::Available(TflBlockFinality::NotYetFinalized) => Err(RpcError::NotFinalized(
            format!("Crosslink reports block '{block_hash}' is NotYetFinalized"),
        )),
        TflProbe::Available(TflBlockFinality::CantBeFinalized) => Err(RpcError::NotFinalized(
            format!("Crosslink reports block '{block_hash}' is CantBeFinalized"),
        )),
        TflProbe::Inactive => Err(RpcError::NotFinalized(format!(
            "Crosslink TFL active, but finality status for '{block_hash}' is null"
        ))),
        TflProbe::Unsupported => Err(RpcError::MalformedResponse(
            "Crosslink TFL active, but get_tfl_block_finality_from_hash unsupported".into(),
        )),
    }
}

fn block_contains_txid(tx_list: &[serde_json::Value], txid_hex: &str) -> bool {
    let target = txid_hex.strip_prefix("0x").unwrap_or(txid_hex);
    for entry in tx_list {
        if let Some(s) = entry.as_str() {
            if s.strip_prefix("0x")
                .unwrap_or(s)
                .eq_ignore_ascii_case(target)
            {
                return true;
            }
        } else if let Some(obj) = entry.as_object()
            && let Some(s) = obj.get("txid").and_then(|v| v.as_str())
            && s.strip_prefix("0x")
                .unwrap_or(s)
                .eq_ignore_ascii_case(target)
        {
            return true;
        }
    }
    false
}

fn extract_final_orchard_root_hex(block: &GetBlockResponse) -> Result<&str, RpcError> {
    if let Some(ref root) = block.finalorchardroot {
        return Ok(root.as_str());
    }
    if let Some(ref trees) = block.trees
        && let Some(root) = trees
            .get("orchard")
            .and_then(|o| o.get("commitments"))
            .and_then(|c| c.get("finalState"))
            .and_then(|s| s.as_str())
    {
        return Ok(root);
    }
    Err(RpcError::MalformedResponse(format!(
        "block '{}' missing 'finalorchardroot'",
        block.hash
    )))
}

fn build_block_result(
    chain: &str,
    final_block: &GetBlockResponse,
    tx_block_height: u64,
    final_height: u64,
    qc_digest: Fr,
    is_crosslink_finalized: bool,
    fat_pointer: Option<FatPointerToBftBlock>,
) -> Result<RpcFinalizedBlockResult, RpcError> {
    let prev_block_hash = match final_block.previousblockhash {
        Some(ref prev_hex) => rpc_block_hash_to_fr(prev_hex)?,
        None if final_height == 0 => Fr::zero(),
        None => {
            return Err(RpcError::MalformedResponse(format!(
                "block '{}' at height {final_height} missing 'previousblockhash'",
                final_block.hash
            )));
        }
    };

    let root_hex = extract_final_orchard_root_hex(final_block)?;
    let root_bytes = canonical_le_hex_to_bytes(root_hex)?;
    let root_pallas = Option::<pallas::Base>::from(pallas::Base::from_repr(root_bytes))
        .ok_or_else(|| {
            RpcError::Validation(format!(
                "non-canonical finalorchardroot Pallas Fp in block '{}'",
                final_block.hash
            ))
        })?;
    let tree_root = pallas_base_to_bn254_digest(&root_pallas);

    let network = canonical_network_name(chain);
    let snapshot = FinalizedBlockSnapshot::new(
        network.clone(),
        tx_block_height,
        final_height,
        prev_block_hash,
        tree_root,
        qc_digest,
    );
    let confirmations = u64::try_from(final_block.confirmations)
        .map_err(|_| RpcError::NotFinalized("negative block confirmations".into()))?;

    Ok(RpcFinalizedBlockResult {
        network,
        snapshot,
        tree_root,
        finalized_block_hash: final_block.hash.clone(),
        is_crosslink_finalized,
        confirmations,
        fat_pointer,
    })
}

fn derive_crosslink_qc_digest(
    final_block_hash_hex: &str,
    final_height: u64,
    fat_ptr: Option<&FatPointerToBftBlock>,
) -> Result<Fr, RpcError> {
    let internal_hash = display_hash_hex_to_internal_bytes(final_block_hash_hex)?;
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/rpc/crosslink-qc/v1");
    h.update(&internal_hash);
    h.update(&final_height.to_le_bytes());
    if let Some(fp) = fat_ptr {
        h.update(&[1u8]);
        h.update(&fp.vote_for_block_without_finalizer_public_key);
        h.update(&(fp.signatures.len() as u64).to_le_bytes());
        for sig in &fp.signatures {
            h.update(&sig.public_key);
            h.update(&sig.vote_signature);
        }
    } else {
        h.update(&[0u8]);
    }
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    Ok(Fr::from_le_bytes_mod_order(&wide))
}

fn derive_pow_finality_digest(block_hash_hex: &str, height: u64) -> Result<Fr, RpcError> {
    let internal_hash = display_hash_hex_to_internal_bytes(block_hash_hex)?;
    let mut h = blake3::Hasher::new();
    h.update(b"zcash-praxis/rpc/pow-finality/v1");
    h.update(&internal_hash);
    h.update(&height.to_le_bytes());
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    Ok(Fr::from_le_bytes_mod_order(&wide))
}

/// Extract and validate either `"ironwood"` (v6 NU6.3) or `"orchard"` (v5) bundle from a
/// `getrawtransaction` response, validating every action against canonical Pallas field/curve rules.
pub fn extract_validated_bundle(
    tx: &GetRawTransactionResponse,
    action_index: usize,
) -> Result<(ZcashRpcOrchardBundle, Vec<IronwoodActionPublic>), RpcError> {
    let raw_bundle = if tx.version >= 6 {
        tx.ironwood.as_ref().or(tx.orchard.as_ref())
    } else {
        tx.orchard.as_ref().or(tx.ironwood.as_ref())
    }
    .ok_or_else(|| {
        RpcError::Validation(format!(
            "transaction '{}' contains neither 'ironwood' nor 'orchard' bundle",
            tx.txid
        ))
    })?;

    if raw_bundle.actions.is_empty() {
        return Err(RpcError::Validation(format!(
            "transaction '{}' bundle has zero actions",
            tx.txid
        )));
    }
    if action_index >= raw_bundle.actions.len() {
        return Err(RpcError::Validation(format!(
            "action_index {action_index} out of bounds for bundle with {} actions",
            raw_bundle.actions.len()
        )));
    }

    let anchor = raw_bundle.anchor.clone().ok_or_else(|| {
        RpcError::Validation(format!("transaction '{}' bundle missing 'anchor'", tx.txid))
    })?;
    let flags = raw_bundle.flags.clone().ok_or_else(|| {
        RpcError::Validation(format!("transaction '{}' bundle missing 'flags'", tx.txid))
    })?;

    let bundle = ZcashRpcOrchardBundle {
        anchor,
        flags,
        actions: raw_bundle.actions.clone(),
    };

    // Pre-validate all 64-char hex fields before calling IronwoodActionPublic::from_zcash_rpc_bundle
    // so non-ASCII UTF-8 strings or malformed hex never trigger unchecked slice panics in types.rs.
    let _ = canonical_le_hex_to_bytes(&bundle.anchor)
        .map_err(|e| RpcError::Validation(format!("bundle anchor: {e}")))?;
    for (idx, act) in bundle.actions.iter().enumerate() {
        let _ = canonical_le_hex_to_bytes(&act.cv)
            .map_err(|e| RpcError::Validation(format!("action {idx} cv: {e}")))?;
        let _ = canonical_le_hex_to_bytes(&act.nullifier)
            .map_err(|e| RpcError::Validation(format!("action {idx} nullifier: {e}")))?;
        let _ = canonical_le_hex_to_bytes(&act.rk)
            .map_err(|e| RpcError::Validation(format!("action {idx} rk: {e}")))?;
        let _ = canonical_le_hex_to_bytes(&act.cmx)
            .map_err(|e| RpcError::Validation(format!("action {idx} cmx: {e}")))?;
    }

    let mut action_publics = Vec::with_capacity(bundle.actions.len());
    for idx in 0..bundle.actions.len() {
        let action_pub = IronwoodActionPublic::from_zcash_rpc_bundle(&bundle, idx)
            .map_err(|e| RpcError::Validation(format!("action {idx}: {e}")))?;
        action_publics.push(action_pub);
    }

    Ok((bundle, action_publics))
}

// ---------------------------------------------------------------------------
// HTTP/1.1 Response Reader (Content-Length, chunked, Connection: close)
// ---------------------------------------------------------------------------

fn read_line_capped<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    what: &str,
) -> Result<Vec<u8>, RpcError> {
    if max_bytes == 0 {
        return Err(RpcError::HttpProtocol(format!(
            "{what} exceeds maximum allowed byte limit"
        )));
    }
    let mut line = Vec::new();
    let n = reader
        .by_ref()
        .take(max_bytes as u64)
        .read_until(b'\n', &mut line)?;
    if n == 0 {
        return Ok(line);
    }
    if !line.ends_with(b"\n") {
        if line.len() >= max_bytes {
            return Err(RpcError::HttpProtocol(format!(
                "{what} line exceeds {max_bytes} byte limit without newline"
            )));
        }
        return Err(RpcError::HttpProtocol(format!(
            "unexpected EOF while reading {what}"
        )));
    }
    Ok(line)
}

fn read_http_response(stream: TcpStream) -> Result<(u16, Vec<u8>), RpcError> {
    let mut reader = BufReader::new(stream);
    let mut header_bytes = Vec::with_capacity(512);

    loop {
        let remaining = MAX_HTTP_HEADER_BYTES.saturating_sub(header_bytes.len());
        if remaining == 0 {
            return Err(RpcError::HttpProtocol(
                "HTTP response headers exceed 64 KiB limit".into(),
            ));
        }
        let line = read_line_capped(&mut reader, remaining, "HTTP response headers")?;
        if line.is_empty() {
            return Err(RpcError::HttpProtocol(
                "unexpected EOF while reading HTTP response headers".into(),
            ));
        }
        header_bytes.extend_from_slice(&line);
        if line == b"\r\n" || line == b"\n" {
            break;
        }
    }

    let header_str = std::str::from_utf8(&header_bytes)
        .map_err(|_| RpcError::HttpProtocol("HTTP headers contain non-UTF8 bytes".into()))?;
    let mut lines = header_str.split('\n').map(|l| l.trim_end_matches('\r'));
    let status_line = lines
        .next()
        .ok_or_else(|| RpcError::HttpProtocol("missing HTTP status line".into()))?;

    let mut status_parts = status_line.split_whitespace();
    let version = status_parts
        .next()
        .ok_or_else(|| RpcError::HttpProtocol("empty HTTP status line".into()))?;
    if !version.starts_with("HTTP/1.") {
        return Err(RpcError::HttpProtocol(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    let status_code_str = status_parts
        .next()
        .ok_or_else(|| RpcError::HttpProtocol("missing HTTP status code".into()))?;
    let status_code: u16 = status_code_str.parse().map_err(|e| {
        RpcError::HttpProtocol(format!("invalid HTTP status '{status_code_str}': {e}"))
    })?;

    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(RpcError::HttpProtocol(format!(
                "malformed HTTP header line '{line}'"
            )));
        };
        let name_lower = name.trim().to_ascii_lowercase();
        let val_trim = value.trim();
        if name_lower == "transfer-encoding"
            && val_trim
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
        {
            is_chunked = true;
        } else if name_lower == "content-length" {
            let parsed_len: usize = val_trim.parse().map_err(|e| {
                RpcError::HttpProtocol(format!("invalid Content-Length '{val_trim}': {e}"))
            })?;
            if let Some(prev) = content_length
                && prev != parsed_len
            {
                return Err(RpcError::HttpProtocol(
                    "conflicting Content-Length headers".into(),
                ));
            }
            content_length = Some(parsed_len);
        }
    }

    let body = if is_chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(len) = content_length {
        if len > MAX_RPC_RESPONSE_BYTES {
            return Err(RpcError::HttpProtocol(format!(
                "Content-Length {len} exceeds {} byte limit",
                MAX_RPC_RESPONSE_BYTES
            )));
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).map_err(|e| {
            RpcError::HttpProtocol(format!("truncated HTTP body (expected {len} bytes): {e}"))
        })?;
        buf
    } else {
        read_until_eof_capped(&mut reader)?
    };

    Ok((status_code, body))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>, RpcError> {
    let mut out = Vec::new();
    loop {
        let size_bytes = read_line_capped(reader, MAX_HTTP_CHUNK_LINE_BYTES, "HTTP chunk size")?;
        if size_bytes.is_empty() {
            return Err(RpcError::HttpProtocol(
                "unexpected EOF reading chunked size".into(),
            ));
        }
        let size_line = std::str::from_utf8(&size_bytes).map_err(|_| {
            RpcError::HttpProtocol("HTTP chunk size line contains non-UTF8 bytes".into())
        })?;
        let size_hex = size_line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(RpcError::HttpProtocol(format!(
                "invalid HTTP chunk size '{size_hex}'"
            )));
        }
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|e| {
            RpcError::HttpProtocol(format!("invalid HTTP chunk size '{size_hex}': {e}"))
        })?;
        if chunk_size == 0 {
            // Read optional trailers until blank line, bounded by MAX_HTTP_TRAILER_BYTES.
            let mut trailer_bytes_total = 0usize;
            loop {
                let remaining = MAX_HTTP_TRAILER_BYTES.saturating_sub(trailer_bytes_total);
                let trailer = read_line_capped(reader, remaining, "HTTP chunked trailer")?;
                if trailer.is_empty() {
                    return Err(RpcError::HttpProtocol(
                        "unexpected EOF reading HTTP chunked terminator".into(),
                    ));
                }
                trailer_bytes_total += trailer.len();
                if trailer == b"\r\n" || trailer == b"\n" {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_size) > MAX_RPC_RESPONSE_BYTES {
            return Err(RpcError::HttpProtocol(format!(
                "chunked response exceeds {} byte limit",
                MAX_RPC_RESPONSE_BYTES
            )));
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader
            .read_exact(&mut out[start..])
            .map_err(|e| RpcError::HttpProtocol(format!("truncated chunk payload: {e}")))?;

        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|e| {
            RpcError::HttpProtocol(format!("missing CRLF after chunk payload: {e}"))
        })?;
        if &crlf != b"\r\n" {
            return Err(RpcError::HttpProtocol(
                "expected CRLF after chunk payload".into(),
            ));
        }
    }
    Ok(out)
}

fn read_until_eof_capped<R: Read>(reader: &mut R) -> Result<Vec<u8>, RpcError> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > MAX_RPC_RESPONSE_BYTES {
            return Err(RpcError::HttpProtocol(format!(
                "response body exceeds {} byte limit",
                MAX_RPC_RESPONSE_BYTES
            )));
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Deterministic Local Mock JSON-RPC 2.0 Server (for Offline & E2E Testing)
// ---------------------------------------------------------------------------

/// Fixture produced by [`MockZcashRpcServer::with_sample_ironwood_tx`].
#[derive(Clone, Debug)]
pub struct MockSampleFixture {
    pub txid: String,
    pub witness: FullIronwoodActionWitness,
    pub action_public: IronwoodActionPublic,
    pub bundle: ZcashRpcOrchardBundle,
    pub tx_height: u64,
    pub finalized_height: u64,
    pub tx_block_hash: String,
    pub finalized_block_hash: String,
    pub final_orchard_root_pallas: pallas::Base,
    pub tree_root_fr: Fr,
}

/// Mutable state backing [`MockZcashRpcServer`].
#[derive(Clone, Debug)]
pub struct MockRpcState {
    pub chain: String,
    pub required_auth: Option<(String, String)>,
    pub chunked_encoding: bool,
    pub crosslink_enabled: bool,
    pub crosslink_inactive: bool,
    pub crosslink_null_status: bool,
    pub crosslink_finality_override: Option<TflBlockFinality>,
    pub crosslink_final_height: u64,
    pub crosslink_final_hash: String,
    pub fat_pointer: Option<FatPointerToBftBlock>,
    pub blocks_by_hash: HashMap<String, GetBlockResponse>,
    pub hash_by_height: HashMap<u64, String>,
    pub txs_by_id: HashMap<String, GetRawTransactionResponse>,
    pub force_http_status: Option<(u16, String)>,
    pub force_malformed_json: bool,
    pub force_json_rpc_error: Option<(i64, String)>,
    pub request_log: Vec<String>,
}

impl Default for MockRpcState {
    fn default() -> Self {
        Self {
            chain: "main".to_string(),
            required_auth: None,
            chunked_encoding: false,
            crosslink_enabled: true,
            crosslink_inactive: false,
            crosslink_null_status: false,
            crosslink_finality_override: None,
            crosslink_final_height: 0,
            crosslink_final_hash: String::new(),
            fat_pointer: None,
            blocks_by_hash: HashMap::new(),
            hash_by_height: HashMap::new(),
            txs_by_id: HashMap::new(),
            force_http_status: None,
            force_malformed_json: false,
            force_json_rpc_error: None,
            request_log: Vec::new(),
        }
    }
}

/// Deterministic local HTTP/1.1 JSON-RPC 2.0 mock server bound to `127.0.0.1:0`.
pub struct MockZcashRpcServer {
    addr: SocketAddr,
    state: Arc<Mutex<MockRpcState>>,
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MockZcashRpcServer {
    /// Start a local mock server serving `initial_state` on `127.0.0.1:0`.
    pub fn start(initial_state: MockRpcState) -> Result<Self, RpcError> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let state = Arc::new(Mutex::new(initial_state));
        let shutdown = Arc::new(AtomicBool::new(false));

        let state_bg = Arc::clone(&state);
        let shutdown_bg = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if shutdown_bg.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = stream {
                    if shutdown_bg.load(Ordering::SeqCst) {
                        break;
                    }
                    let _ = handle_mock_connection(stream, &state_bg);
                }
            }
        });

        Ok(Self {
            addr,
            state,
            shutdown,
            handle: Some(handle),
        })
    }

    /// Return the base `http://127.0.0.1:<port>` URL.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Access shared mutable server state for fault injection / assertions.
    pub fn state(&self) -> Arc<Mutex<MockRpcState>> {
        Arc::clone(&self.state)
    }

    /// Build a matching [`ZcashRpcConfig`] (including configured auth credentials if any).
    pub fn config(&self) -> ZcashRpcConfig {
        let guard = self.state.lock().expect("mock state lock");
        let mut cfg = ZcashRpcConfig::new(self.url());
        if let Some((ref u, ref p)) = guard.required_auth {
            cfg = cfg.with_auth(u.clone(), p.clone());
        }
        cfg
    }

    /// Register an additional transaction bundle inside an existing or tip block on the mock server.
    pub fn add_tx_bundle(
        &self,
        txid: &str,
        bundle: &ZcashRpcOrchardBundle,
        height: u64,
        use_ironwood_field: bool,
    ) -> Result<(), RpcError> {
        let normalized_txid = txid.strip_prefix("0x").unwrap_or(txid).to_ascii_lowercase();
        let mut guard = self.state.lock().expect("mock state lock");
        let block_hash = guard
            .hash_by_height
            .get(&height)
            .cloned()
            .ok_or_else(|| RpcError::Validation(format!("no mock block at height {height}")))?;
        let confirmations = guard
            .blocks_by_hash
            .get(&block_hash)
            .map(|b| b.confirmations)
            .unwrap_or(1);

        if let Some(blk) = guard.blocks_by_hash.get_mut(&block_hash) {
            let txs = blk.tx.get_or_insert_with(Vec::new);
            txs.push(serde_json::Value::String(normalized_txid.clone()));
            blk.n_tx = Some(txs.len());
        }

        let rpc_bundle = RpcOrchardBundle {
            anchor: Some(bundle.anchor.clone()),
            flags: Some(bundle.flags.clone()),
            actions: bundle.actions.clone(),
            value_balance_zat: Some(0),
        };
        let tx = GetRawTransactionResponse {
            txid: normalized_txid.clone(),
            hex: Some("06000000".to_string()),
            height: Some(height as i64),
            confirmations: Some(confirmations),
            blockhash: Some(block_hash),
            version: if use_ironwood_field { 6 } else { 5 },
            orchard: if use_ironwood_field {
                None
            } else {
                Some(rpc_bundle.clone())
            },
            ironwood: if use_ironwood_field {
                Some(rpc_bundle)
            } else {
                None
            },
        };
        guard.txs_by_id.insert(normalized_txid, tx);
        Ok(())
    }

    /// Construct a deterministic [`MockZcashRpcServer`] populated with a valid Pallas
    /// [`FullIronwoodActionWitness`] transaction at `tx_height = 3_000_050` and finalized tip
    /// `finalized_height = 3_000_060` (`confirmations = 11`).
    pub fn with_sample_ironwood_tx(
        seed: u64,
        crosslink_enabled: bool,
        use_ironwood_field: bool,
    ) -> Result<(Self, MockSampleFixture), RpcError> {
        let witness = FullIronwoodActionWitness::sample(seed, 160_000_000, 159_990_000, true);
        let action_public = witness
            .derive_public(true, true)
            .ok_or_else(|| RpcError::Validation("failed to derive sample action public".into()))?;
        let bundle = action_public.to_zcash_rpc_bundle();

        let tx_height = 3_000_050u64;
        let finalized_height = 3_000_060u64;

        let txid_bytes: [u8; 32] =
            *blake3::hash(&[&seed.to_le_bytes()[..], b"txid"].concat()).as_bytes();
        let txid = internal_bytes_to_display_hash_hex(&txid_bytes);

        let tx_prev_hash = internal_bytes_to_display_hash_hex(
            blake3::hash(&[&seed.to_le_bytes()[..], b"tx-prev"].concat()).as_bytes(),
        );
        let tx_block_hash = internal_bytes_to_display_hash_hex(
            blake3::hash(&[&seed.to_le_bytes()[..], b"tx-blk"].concat()).as_bytes(),
        );
        let final_prev_hash = internal_bytes_to_display_hash_hex(
            blake3::hash(&[&seed.to_le_bytes()[..], b"final-prev"].concat()).as_bytes(),
        );
        let finalized_block_hash = internal_bytes_to_display_hash_hex(
            blake3::hash(&[&seed.to_le_bytes()[..], b"final-blk"].concat()).as_bytes(),
        );

        let root_pallas = action_public.rt;
        let root_hex = hex_encode(root_pallas.to_repr().as_ref());
        let tree_root_fr = pallas_base_to_bn254_digest(&root_pallas);

        let mut blocks_by_hash = HashMap::new();
        let mut hash_by_height = HashMap::new();
        let start_height = tx_height.saturating_sub(10);
        for h in start_height..finalized_height {
            if h == tx_height {
                continue;
            }
            let h_hash = internal_bytes_to_display_hash_hex(
                blake3::hash(&[&seed.to_le_bytes()[..], b"blk", &h.to_le_bytes()[..]].concat())
                    .as_bytes(),
            );
            let h_prev = internal_bytes_to_display_hash_hex(
                blake3::hash(
                    &[
                        &seed.to_le_bytes()[..],
                        b"prev",
                        &h.saturating_sub(1).to_le_bytes()[..],
                    ]
                    .concat(),
                )
                .as_bytes(),
            );
            let confs = (finalized_height - h + 1) as i64;
            let blk = GetBlockResponse {
                hash: h_hash.clone(),
                confirmations: confs,
                height: Some(h),
                version: Some(4),
                merkleroot: Some(internal_bytes_to_display_hash_hex(&[0x15u8; 32])),
                finalorchardroot: Some(root_hex.clone()),
                previousblockhash: Some(h_prev),
                nextblockhash: None,
                n_tx: Some(0),
                tx: Some(Vec::new()),
                time: Some(1_764_428_000 + (h as i64 - tx_height as i64) * 75),
                trees: None,
            };
            blocks_by_hash.insert(h_hash.to_ascii_lowercase(), blk);
            hash_by_height.insert(h, h_hash);
        }

        let tx_block = GetBlockResponse {
            hash: tx_block_hash.clone(),
            confirmations: 11,
            height: Some(tx_height),
            version: Some(4),
            merkleroot: Some(internal_bytes_to_display_hash_hex(&[0x11u8; 32])),
            finalorchardroot: Some(root_hex.clone()),
            previousblockhash: Some(tx_prev_hash),
            nextblockhash: Some(finalized_block_hash.clone()),
            n_tx: Some(1),
            tx: Some(vec![serde_json::Value::String(txid.clone())]),
            time: Some(1_764_428_000),
            trees: None,
        };

        let final_block = GetBlockResponse {
            hash: finalized_block_hash.clone(),
            confirmations: 1,
            height: Some(finalized_height),
            version: Some(4),
            merkleroot: Some(internal_bytes_to_display_hash_hex(&[0x22u8; 32])),
            finalorchardroot: Some(root_hex),
            previousblockhash: Some(final_prev_hash),
            nextblockhash: None,
            n_tx: Some(0),
            tx: Some(Vec::new()),
            time: Some(1_764_428_750),
            trees: None,
        };

        let rpc_bundle = RpcOrchardBundle {
            anchor: Some(bundle.anchor.clone()),
            flags: Some(bundle.flags.clone()),
            actions: bundle.actions.clone(),
            value_balance_zat: Some(0),
        };
        let tx = GetRawTransactionResponse {
            txid: txid.clone(),
            hex: Some("06000000deadbeef".to_string()),
            height: Some(tx_height as i64),
            confirmations: Some(11),
            blockhash: Some(tx_block_hash.clone()),
            version: if use_ironwood_field { 6 } else { 5 },
            orchard: if use_ironwood_field {
                None
            } else {
                Some(rpc_bundle.clone())
            },
            ironwood: if use_ironwood_field {
                Some(rpc_bundle)
            } else {
                None
            },
        };

        let fat_ptr = if crosslink_enabled {
            let mut vote = vec![0u8; 44];
            vote[..32].copy_from_slice(&display_hash_hex_to_internal_bytes(&finalized_block_hash)?);
            vote[32..40].copy_from_slice(&finalized_height.to_le_bytes());
            Some(FatPointerToBftBlock {
                vote_for_block_without_finalizer_public_key: vote,
                signatures: vec![FatPointerSignature {
                    public_key: vec![0xA5u8; 32],
                    vote_signature: vec![0x5Au8; 64],
                }],
            })
        } else {
            None
        };

        blocks_by_hash.insert(tx_block_hash.to_ascii_lowercase(), tx_block);
        blocks_by_hash.insert(finalized_block_hash.to_ascii_lowercase(), final_block);

        hash_by_height.insert(tx_height, tx_block_hash.clone());
        hash_by_height.insert(finalized_height, finalized_block_hash.clone());

        let mut txs_by_id = HashMap::new();
        txs_by_id.insert(txid.to_ascii_lowercase(), tx);

        let state = MockRpcState {
            chain: "main".to_string(),
            required_auth: None,
            chunked_encoding: false,
            crosslink_enabled,
            crosslink_inactive: false,
            crosslink_null_status: false,
            crosslink_finality_override: None,
            crosslink_final_height: finalized_height,
            crosslink_final_hash: finalized_block_hash.clone(),
            fat_pointer: fat_ptr,
            blocks_by_hash,
            hash_by_height,
            txs_by_id,
            force_http_status: None,
            force_malformed_json: false,
            force_json_rpc_error: None,
            request_log: Vec::new(),
        };

        let server = Self::start(state)?;
        let fixture = MockSampleFixture {
            txid,
            witness,
            action_public,
            bundle,
            tx_height,
            finalized_height,
            tx_block_hash,
            finalized_block_hash,
            final_orchard_root_pallas: root_pallas,
            tree_root_fr,
        };
        Ok((server, fixture))
    }
}

impl Drop for MockZcashRpcServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(150));
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn handle_mock_connection(
    mut stream: TcpStream,
    state: &Arc<Mutex<MockRpcState>>,
) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut auth_header: Option<String> = None;
    let mut content_length: usize = 0;

    let mut first_line = String::new();
    if reader.read_line(&mut first_line)? == 0 {
        return Ok(());
    }

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, val)) = line.trim_end_matches(['\r', '\n']).split_once(':') {
            let name_lower = name.trim().to_ascii_lowercase();
            let val_trim = val.trim();
            if name_lower == "authorization" {
                auth_header = Some(val_trim.to_string());
            } else if name_lower == "content-length" {
                content_length = val_trim.parse().unwrap_or(0);
            }
        }
    }

    let mut req_body = vec![0u8; content_length.min(1024 * 1024)];
    if !req_body.is_empty() {
        reader.read_exact(&mut req_body)?;
    }

    let (status, reason, body_bytes, use_chunked) = {
        let mut guard = state.lock().expect("mock state lock");

        if let Some((ref u, ref p)) = guard.required_auth {
            let expected = format!("Basic {}", base64_encode(format!("{u}:{p}").as_bytes()));
            if auth_header.as_deref() != Some(expected.as_str()) {
                return write_mock_http_response(
                    &mut stream,
                    401,
                    "Unauthorized",
                    b"{\"error\":\"unauthorized\"}",
                    false,
                );
            }
        }

        if let Some((status, ref body)) = guard.force_http_status {
            return write_mock_http_response(
                &mut stream,
                status,
                "Forced Error",
                body.as_bytes(),
                guard.chunked_encoding,
            );
        }
        if guard.force_malformed_json {
            return write_mock_http_response(
                &mut stream,
                200,
                "OK",
                b"{not-valid-json",
                guard.chunked_encoding,
            );
        }

        let req_val: serde_json::Value = match serde_json::from_slice(&req_body) {
            Ok(v) => v,
            Err(e) => {
                let err_body = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                return write_mock_http_response(
                    &mut stream,
                    400,
                    "Bad Request",
                    err_body.to_string().as_bytes(),
                    guard.chunked_encoding,
                );
            }
        };

        let id = req_val
            .get("id")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let method = req_val
            .get("method")
            .and_then(|m| m.as_str())
            .unwrap_or("")
            .to_string();
        let params = req_val
            .get("params")
            .and_then(|p| p.as_array())
            .cloned()
            .unwrap_or_default();

        guard.request_log.push(method.clone());

        if let Some((code, ref msg)) = guard.force_json_rpc_error {
            let resp = serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg }
            });
            return write_mock_http_response(
                &mut stream,
                200,
                "OK",
                resp.to_string().as_bytes(),
                guard.chunked_encoding,
            );
        }

        let rpc_result = dispatch_mock_rpc(&guard, &method, &params);
        let resp_json = match rpc_result {
            Ok(res) => serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": res,
            }),
            Err((code, msg)) => serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": code, "message": msg },
            }),
        };
        (
            200u16,
            "OK",
            resp_json.to_string().into_bytes(),
            guard.chunked_encoding,
        )
    };

    write_mock_http_response(&mut stream, status, reason, &body_bytes, use_chunked)
}

fn write_mock_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &[u8],
    chunked: bool,
) -> std::io::Result<()> {
    if chunked {
        let header = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(header.as_bytes())?;
        if !body.is_empty() {
            let mid = body.len() / 2;
            for part in [&body[..mid], &body[mid..]] {
                if part.is_empty() {
                    continue;
                }
                let chunk_hdr = format!("{:x}\r\n", part.len());
                stream.write_all(chunk_hdr.as_bytes())?;
                stream.write_all(part)?;
                stream.write_all(b"\r\n")?;
            }
        }
        stream.write_all(b"0\r\n\r\n")?;
    } else {
        let header = format!(
            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes())?;
        stream.write_all(body)?;
    }
    stream.flush()
}

fn dispatch_mock_rpc(
    state: &MockRpcState,
    method: &str,
    params: &[serde_json::Value],
) -> Result<serde_json::Value, (i64, String)> {
    match method {
        "getblockchaininfo" => {
            let tip_height = state.hash_by_height.keys().copied().max().unwrap_or(0);
            let best_hash = state
                .hash_by_height
                .get(&tip_height)
                .cloned()
                .unwrap_or_else(|| state.crosslink_final_hash.clone());
            Ok(serde_json::json!({
                "chain": state.chain,
                "blocks": tip_height,
                "headers": tip_height,
                "bestblockhash": best_hash,
                "estimatedheight": tip_height,
                "verificationprogress": 1.0
            }))
        }
        "getblock" => {
            let target = params
                .first()
                .and_then(|v| v.as_str())
                .ok_or((-32602, "missing block hash or height parameter".to_string()))?;
            let hash = if let Ok(h) = target.parse::<u64>() {
                state
                    .hash_by_height
                    .get(&h)
                    .cloned()
                    .ok_or((-5, format!("block height {h} not found")))?
            } else {
                target.to_string()
            };
            let blk = state
                .blocks_by_hash
                .get(&hash.to_ascii_lowercase())
                .ok_or((-5, format!("block '{hash}' not found")))?;
            serde_json::to_value(blk).map_err(|e| (-32603, e.to_string()))
        }
        "getrawtransaction" => {
            let txid = params
                .first()
                .and_then(|v| v.as_str())
                .ok_or((-32602, "missing txid parameter".to_string()))?;
            let tx = state.txs_by_id.get(&txid.to_ascii_lowercase()).ok_or((
                -5,
                format!("no such mempool or blockchain transaction '{txid}'"),
            ))?;
            serde_json::to_value(tx).map_err(|e| (-32603, e.to_string()))
        }
        "get_tfl_final_block_height_and_hash" => {
            if !state.crosslink_enabled {
                return Err((-32601, "Method not found".to_string()));
            }
            if state.crosslink_inactive {
                return Ok(serde_json::Value::Null);
            }
            Ok(serde_json::json!({
                "height": state.crosslink_final_height,
                "hash": state.crosslink_final_hash,
            }))
        }
        "get_tfl_block_finality_from_hash" => {
            if !state.crosslink_enabled {
                return Err((-32601, "Method not found".to_string()));
            }
            if state.crosslink_null_status {
                return Ok(serde_json::Value::Null);
            }
            let hash = params
                .first()
                .and_then(|v| v.as_str())
                .ok_or((-32602, "missing block hash parameter".to_string()))?;
            let status = if let Some(ov) = state.crosslink_finality_override {
                ov
            } else if let Some(blk) = state.blocks_by_hash.get(&hash.to_ascii_lowercase()) {
                let h = blk.height.unwrap_or(u64::MAX);
                if h <= state.crosslink_final_height && blk.confirmations > 0 {
                    TflBlockFinality::Finalized
                } else {
                    TflBlockFinality::NotYetFinalized
                }
            } else {
                return Ok(serde_json::Value::Null);
            };
            serde_json::to_value(status).map_err(|e| (-32603, e.to_string()))
        }
        "get_tfl_fat_pointer_to_bft_chain_tip" => {
            if !state.crosslink_enabled {
                return Err((-32601, "Method not found".to_string()));
            }
            match state.fat_pointer {
                Some(ref fp) => serde_json::to_value(fp).map_err(|e| (-32603, e.to_string())),
                None => Ok(serde_json::Value::Null),
            }
        }
        other => Err((-32601, format!("Method '{other}' not found"))),
    }
}

// ---------------------------------------------------------------------------
// Inline Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_parsing_and_security_validation() {
        let p = parse_rpc_url("http://127.0.0.1:8232").unwrap();
        assert_eq!(p.host, "127.0.0.1");
        assert_eq!(p.port, 8232);
        assert_eq!(p.path, "/");
        assert_eq!(p.host_header, "127.0.0.1:8232");

        let p2 = parse_rpc_url("http://alice:s3cr3t@localhost:18232/rpc/v1").unwrap();
        assert_eq!(p2.user.as_deref(), Some("alice"));
        assert_eq!(p2.pass.as_deref(), Some("s3cr3t"));
        assert_eq!(p2.host, "localhost");
        assert_eq!(p2.port, 18232);
        assert_eq!(p2.path, "/rpc/v1");

        let p3 = parse_rpc_url("http://[::1]:8232").unwrap();
        assert_eq!(p3.host, "::1");
        assert_eq!(p3.port, 8232);
        assert_eq!(p3.host_header, "[::1]:8232");

        // https:// must return explicit UnsupportedScheme without connecting plaintext TCP
        let err = parse_rpc_url("https://rpc.example.com:8232").unwrap_err();
        assert!(matches!(err, RpcError::UnsupportedScheme(_)));

        // CRLF injection rejected in URL and credentials
        assert!(matches!(
            parse_rpc_url("http://127.0.0.1:8232/\r\nX-Evil: 1"),
            Err(RpcError::InvalidUrl(_))
        ));
        let bad_cfg = ZcashRpcConfig::new("http://127.0.0.1:8232").with_auth("u\r\n", "p");
        assert!(matches!(
            ZcashRpcClient::new(bad_cfg),
            Err(RpcError::InvalidUrl(_))
        ));
        let pass_only = ZcashRpcConfig {
            url: "http://127.0.0.1:8232".into(),
            user: None,
            pass: Some("secret".into()),
            min_confirmations: 6,
        };
        assert!(matches!(
            ZcashRpcClient::new(pass_only),
            Err(RpcError::InvalidUrl(_))
        ));
    }

    #[test]
    fn base64_and_byte_order_helpers() {
        assert_eq!(base64_encode(b"zcashrpc:secret"), "emNhc2hycGM6c2VjcmV0");
        assert_eq!(base64_encode(b"a"), "YQ==");
        assert_eq!(base64_encode(b"ab"), "YWI=");
        assert_eq!(base64_encode(b"abc"), "YWJj");

        let display_hex = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        let internal = display_hash_hex_to_internal_bytes(display_hex).unwrap();
        assert_eq!(internal[0], 0x1f);
        assert_eq!(internal[31], 0x00);
        assert_eq!(internal_bytes_to_display_hash_hex(&internal), display_hex);

        let le_bytes = canonical_le_hex_to_bytes(display_hex).unwrap();
        assert_eq!(le_bytes[0], 0x00);
        assert_eq!(le_bytes[31], 0x1f);

        // Non-hex or wrong length rejected
        assert!(display_hash_hex_to_internal_bytes("abcd").is_err());
        assert!(canonical_le_hex_to_bytes(&"zz".repeat(32)).is_err());
    }

    #[test]
    fn fat_pointer_deserializes_both_byte_arrays_and_hex_strings() {
        let json_arrays = serde_json::json!({
            "vote_for_block_without_finalizer_public_key": vec![7u8; 44],
            "signatures": [{
                "public_key": vec![1u8; 32],
                "vote_signature": vec![2u8; 64]
            }]
        });
        let fp1: FatPointerToBftBlock = serde_json::from_value(json_arrays).unwrap();
        assert_eq!(
            fp1.vote_for_block_without_finalizer_public_key,
            vec![7u8; 44]
        );
        assert_eq!(fp1.signatures[0].public_key, vec![1u8; 32]);
        assert_eq!(fp1.signatures[0].vote_signature, vec![2u8; 64]);

        let json_hex = serde_json::json!({
            "vote_for_block_without_finalizer_public_key": "07".repeat(44),
            "signatures": [{
                "public_key": "01".repeat(32),
                "vote_signature": "02".repeat(64)
            }]
        });
        let fp2: FatPointerToBftBlock = serde_json::from_value(json_hex).unwrap();
        assert_eq!(fp1, fp2);

        // Wrong length rejected
        let bad_hex = serde_json::json!({
            "vote_for_block_without_finalizer_public_key": "07".repeat(43),
            "signatures": []
        });
        assert!(serde_json::from_value::<FatPointerToBftBlock>(bad_hex).is_err());
    }

    #[test]
    fn chunked_transfer_encoding_and_headers_parse_cleanly() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let h = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf);
            let body = br#"{"jsonrpc":"2.0","id":1,"result":{"chain":"main","blocks":10,"headers":10,"bestblockhash":"0000000000000000000000000000000000000000000000000000000000000001"}}"#;
            let p1 = &body[..25];
            let p2 = &body[25..];
            let resp = format!(
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                p1.len(),
                std::str::from_utf8(p1).unwrap(),
                p2.len(),
                std::str::from_utf8(p2).unwrap(),
            );
            s.write_all(resp.as_bytes()).unwrap();
        });

        let client = ZcashRpcClient::new(ZcashRpcConfig::new(format!("http://{addr}"))).unwrap();
        let info = client.get_blockchain_info().unwrap();
        assert_eq!(info.chain, "main");
        assert_eq!(info.blocks, 10);
        h.join().unwrap();
    }

    #[test]
    fn non_2xx_http_response_with_json_rpc_error_surfacing() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let h = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let _ = s.read(&mut buf);
            let body = r#"{"jsonrpc":"2.0","id":1,"error":{"code":-5,"message":"No such mempool or blockchain transaction"}}"#;
            let resp = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            s.write_all(resp.as_bytes()).unwrap();
        });

        let client = ZcashRpcClient::new(ZcashRpcConfig::new(format!("http://{addr}"))).unwrap();
        let err = client.get_raw_transaction(&"aa".repeat(32)).unwrap_err();
        assert!(matches!(err, RpcError::JsonRpc { code: -5, .. }));
        h.join().unwrap();
    }

    #[test]
    fn verify_snapshot_header_digest_checks_integrity() {
        let prev = Fr::from(0x1111u64);
        let root = Fr::from(0x2222u64);
        let qc = Fr::from(0x3333u64);
        let snap = FinalizedBlockSnapshot::new("zcash-mainnet", 100, 110, prev, root, qc);
        assert!(verify_finalized_snapshot_header_digest(&snap, root).unwrap());
        assert!(!verify_finalized_snapshot_header_digest(&snap, Fr::from(0x9999u64)).unwrap());
    }

    #[test]
    fn url_path_and_userinfo_whitespace_and_control_rejected() {
        for bad in [
            "http://127.0.0.1:8232/foo HTTP/1.1",
            "http://127.0.0.1:8232/foo\tbar",
            "http://127.0.0.1:8232/\x07bell",
            "http://user name:pass@127.0.0.1:8232/",
            "http://user:pa ss@127.0.0.1:8232/",
        ] {
            assert!(
                matches!(parse_rpc_url(bad), Err(RpcError::InvalidUrl(_))),
                "expected InvalidUrl for {bad:?}"
            );
        }
    }

    #[test]
    fn non_ascii_64_byte_utf8_rejected_without_panic() {
        let mut s = String::from("a");
        for _ in 0..31 {
            s.push('é');
        }
        s.push('a');
        assert_eq!(s.len(), 64);
        assert!(!s.is_ascii());

        assert!(matches!(
            canonical_le_hex_to_bytes(&s),
            Err(RpcError::Validation(_))
        ));
        assert!(matches!(
            display_hash_hex_to_internal_bytes(&s),
            Err(RpcError::Validation(_))
        ));

        // Leading '+' sign in hex byte must also be rejected
        let plus_hex = format!("+1{}", "00".repeat(31));
        assert!(matches!(
            canonical_le_hex_to_bytes(&plus_hex),
            Err(RpcError::Validation(_))
        ));

        // FatPointerToBftBlock hex deserialization must reject non-ASCII without panicking
        let bad_fp = serde_json::json!({
            "vote_for_block_without_finalizer_public_key": "07".repeat(44),
            "signatures": [{
                "public_key": s,
                "vote_signature": "02".repeat(64)
            }]
        });
        assert!(serde_json::from_value::<FatPointerToBftBlock>(bad_fp).is_err());

        // extract_validated_bundle must reject non-ASCII in anchor, cv, nullifier, rk, cmx before types.rs
        let wit = FullIronwoodActionWitness::sample(99, 100_000, 90_000, true);
        let pub_act = wit.derive_public(true, true).unwrap();
        let valid_bundle = pub_act.to_zcash_rpc_bundle();
        for field in ["anchor", "cv", "nullifier", "rk", "cmx"] {
            let mut b = valid_bundle.clone();
            match field {
                "anchor" => b.anchor = s.clone(),
                "cv" => b.actions[0].cv = s.clone(),
                "nullifier" => b.actions[0].nullifier = s.clone(),
                "rk" => b.actions[0].rk = s.clone(),
                "cmx" => b.actions[0].cmx = s.clone(),
                _ => unreachable!(),
            }
            let tx = GetRawTransactionResponse {
                txid: "aa".repeat(32),
                hex: None,
                height: Some(10),
                confirmations: Some(10),
                blockhash: Some("bb".repeat(32)),
                version: 6,
                orchard: None,
                ironwood: Some(RpcOrchardBundle {
                    anchor: Some(b.anchor),
                    flags: Some(b.flags),
                    actions: b.actions,
                    value_balance_zat: Some(0),
                }),
            };
            assert!(
                matches!(
                    extract_validated_bundle(&tx, 0),
                    Err(RpcError::Validation(_))
                ),
                "expected Validation error for non-ASCII {field}"
            );
        }
    }

    #[test]
    fn jsonrpc_envelope_strictness_rejects_bad_version_and_null_or_missing_id() {
        let valid_result = r#"{"chain":"main","blocks":10,"headers":10,"bestblockhash":"0000000000000000000000000000000000000000000000000000000000000001"}"#;
        let bad_envelopes = [
            format!(r#"{{"jsonrpc":"2.0","id":null,"result":{valid_result}}}"#),
            format!(r#"{{"jsonrpc":"2.0","result":{valid_result}}}"#),
            format!(r#"{{"jsonrpc":"1.0","id":1,"result":{valid_result}}}"#),
            format!(r#"{{"id":1,"result":{valid_result}}}"#),
        ];

        for payload in bad_envelopes {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let h = thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                s.write_all(resp.as_bytes()).unwrap();
            });
            let client =
                ZcashRpcClient::new(ZcashRpcConfig::new(format!("http://{addr}"))).unwrap();
            let err = client.get_blockchain_info().unwrap_err();
            assert!(
                matches!(err, RpcError::MalformedResponse(_)),
                "expected MalformedResponse, got {err:?}"
            );
            h.join().unwrap();
        }
    }

    #[test]
    fn http_header_line_without_newline_and_chunked_plus_hex_and_oversized_trailer_rejected() {
        // 1. Oversized single header line without newline
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let h = thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                let mut huge = b"HTTP/1.1 200 OK\r\nX-Huge: ".to_vec();
                huge.extend(std::iter::repeat_n(b'A', MAX_HTTP_HEADER_BYTES + 128));
                let _ = s.write_all(&huge);
            });
            let client =
                ZcashRpcClient::new(ZcashRpcConfig::new(format!("http://{addr}"))).unwrap();
            let err = client.get_blockchain_info().unwrap_err();
            assert!(matches!(err, RpcError::HttpProtocol(_)), "got {err:?}");
            h.join().unwrap();
        }

        // 2. Non-RFC-9112 '+hex' chunk size rejected
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let h = thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                let body = br#"{"jsonrpc":"2.0","id":1,"result":{"chain":"main","blocks":1,"headers":1,"bestblockhash":"0000000000000000000000000000000000000000000000000000000000000001"}}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+{:x}\r\n{}\r\n0\r\n\r\n",
                    body.len(),
                    std::str::from_utf8(body).unwrap()
                );
                let _ = s.write_all(resp.as_bytes());
            });
            let client =
                ZcashRpcClient::new(ZcashRpcConfig::new(format!("http://{addr}"))).unwrap();
            let err = client.get_blockchain_info().unwrap_err();
            assert!(matches!(err, RpcError::HttpProtocol(_)), "got {err:?}");
            h.join().unwrap();
        }

        // 3. Oversized chunked trailers rejected
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let h = thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf);
                let body = br#"{"jsonrpc":"2.0","id":1,"result":{"chain":"main","blocks":1,"headers":1,"bestblockhash":"0000000000000000000000000000000000000000000000000000000000000001"}}"#;
                let mut resp = format!(
                    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n",
                    body.len(),
                    std::str::from_utf8(body).unwrap()
                );
                let line = format!("X-Trailer: {}\r\n", "B".repeat(500));
                for _ in 0..200 {
                    resp.push_str(&line);
                }
                resp.push_str("\r\n");
                let _ = s.write_all(resp.as_bytes());
            });
            let client =
                ZcashRpcClient::new(ZcashRpcConfig::new(format!("http://{addr}"))).unwrap();
            let err = client.get_blockchain_info().unwrap_err();
            assert!(matches!(err, RpcError::HttpProtocol(_)), "got {err:?}");
            h.join().unwrap();
        }
    }
}
