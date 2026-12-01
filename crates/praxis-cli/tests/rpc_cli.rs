use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use praxis_ironwood::{
    BuyerPaymentProof, FinalizedBlockSnapshot, MockZcashRpcServer, TflBlockFinality,
    ZcashRpcOrchardBundle,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("test_tmp_{prefix}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_zcash-praxis")
}

#[test]
fn cli_help_documents_rpc_flags_and_subcommands() {
    let out = Command::new(bin_path()).arg("help").output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--rpc-url"));
    assert!(stderr.contains("--rpc-user"));
    assert!(stderr.contains("--rpc-pass"));
    assert!(stderr.contains("rpc-info"));
    assert!(stderr.contains("rpc-sync"));
}

#[test]
fn cli_rpc_info_and_rpc_sync_local_and_global_flags() {
    let tmp = TempDir::new("rpc_sync");
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(811, true, true).unwrap();
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.required_auth = Some(("rpcuser".into(), "rpcpass".into()));
    }

    // 1. rpc-info with per-command flags
    let info_out = Command::new(bin_path())
        .args([
            "rpc-info",
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "rpcuser",
            "--rpc-pass",
            "rpcpass",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        info_out.status.success(),
        "rpc-info failed: {}",
        String::from_utf8_lossy(&info_out.stderr)
    );
    let info_json: serde_json::Value = serde_json::from_slice(&info_out.stdout).unwrap();
    assert_eq!(info_json["chain"], "main");
    assert_eq!(info_json["crosslink"]["status"], "active");

    // 2. rpc-sync writing snapshot & bundle JSON files
    let snap_path = tmp.path().join("snapshot.json");
    let bundle_path = tmp.path().join("bundle.json");
    let sync_out = Command::new(bin_path())
        .args([
            "rpc-sync",
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "rpcuser",
            "--rpc-pass",
            "rpcpass",
            "--txid",
            &fixture.txid,
            "--out-snapshot",
            snap_path.to_str().unwrap(),
            "--out-bundle",
            bundle_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        sync_out.status.success(),
        "rpc-sync failed: {}",
        String::from_utf8_lossy(&sync_out.stderr)
    );
    let sync_json: serde_json::Value = serde_json::from_slice(&sync_out.stdout).unwrap();
    assert_eq!(sync_json["finality_mode"], "crosslink");
    assert_eq!(sync_json["network"], "zcash-mainnet");

    let snap_file: FinalizedBlockSnapshot =
        serde_json::from_str(&fs::read_to_string(&snap_path).unwrap()).unwrap();
    assert_eq!(snap_file.tx_block_height, fixture.tx_height);
    assert_eq!(snap_file.block_height, fixture.finalized_height);

    let bundle_file: ZcashRpcOrchardBundle =
        serde_json::from_str(&fs::read_to_string(&bundle_path).unwrap()).unwrap();
    assert_eq!(bundle_file, fixture.bundle);

    // 3. Global pre-subcommand flags with PoW fallback (v5 orchard)
    let (pow_server, pow_fix) =
        MockZcashRpcServer::with_sample_ironwood_tx(812, false, false).unwrap();
    let global_out = Command::new(bin_path())
        .args([
            "--rpc-url",
            &pow_server.url(),
            "rpc-sync",
            "--txid",
            &pow_fix.txid,
            "--min-confirmations",
            "6",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        global_out.status.success(),
        "global rpc-sync failed: {}",
        String::from_utf8_lossy(&global_out.stderr)
    );
    let global_json: serde_json::Value = serde_json::from_slice(&global_out.stdout).unwrap();
    assert_eq!(global_json["finality_mode"], "pow");
}

#[test]
fn cli_rpc_error_exit_codes() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(822, true, true).unwrap();
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.required_auth = Some(("u".into(), "p".into()));
    }

    // 1. --rpc-pass without --rpc-user
    let no_user = Command::new(bin_path())
        .args(["rpc-info", "--rpc-url", &server.url(), "--rpc-pass", "p"])
        .output()
        .unwrap();
    assert!(!no_user.status.success());

    // 2. HTTP 401
    let bad_auth = Command::new(bin_path())
        .args([
            "rpc-info",
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "u",
            "--rpc-pass",
            "wrong",
        ])
        .output()
        .unwrap();
    assert!(!bad_auth.status.success());

    // 3. https:// rejected cleanly
    let https_out = Command::new(bin_path())
        .args(["rpc-info", "--rpc-url", "https://127.0.0.1:8232"])
        .output()
        .unwrap();
    assert!(!https_out.status.success());

    // 4. JSON-RPC -5 unknown txid
    let unknown_tx = Command::new(bin_path())
        .args([
            "rpc-sync",
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "u",
            "--rpc-pass",
            "p",
            "--txid",
            &"00".repeat(32),
        ])
        .output()
        .unwrap();
    assert!(!unknown_tx.status.success());

    // 5. Crosslink NotYetFinalized
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = Some(TflBlockFinality::NotYetFinalized);
    }
    let unfinal_out = Command::new(bin_path())
        .args([
            "rpc-sync",
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "u",
            "--rpc-pass",
            "p",
            "--txid",
            &fixture.txid,
        ])
        .output()
        .unwrap();
    assert!(!unfinal_out.status.success());

    // 6. Non-canonical Pallas hex
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = None;
        let tx = st
            .txs_by_id
            .get_mut(&fixture.txid.to_ascii_lowercase())
            .unwrap();
        tx.ironwood.as_mut().unwrap().actions[0].cmx = "ff".repeat(32);
    }
    let bad_pallas = Command::new(bin_path())
        .args([
            "rpc-sync",
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "u",
            "--rpc-pass",
            "p",
            "--txid",
            &fixture.txid,
        ])
        .output()
        .unwrap();
    assert!(!bad_pallas.status.success());
}

#[test]
fn cli_marketplace_rpc_buy_settle_and_open_flow() {
    let tmp = TempDir::new("rpc_market");
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(833, true, true).unwrap();

    let secret_file = tmp.path().join("payload.txt");
    let listing_file = tmp.path().join("listing.zcpxe");
    let merch_secret = tmp.path().join("secret.json");
    let proof_file = tmp.path().join("proof.json");
    let block_file = tmp.path().join("block.json");
    let unlock_file = tmp.path().join("unlock.json");
    let opened_file = tmp.path().join("opened.txt");

    let original_bytes = b"confidential-rpc-marketplace-payload-2026";
    fs::write(&secret_file, original_bytes).unwrap();

    // 1. market-list (confs=10 matches fixture.finalized_height - fixture.tx_height)
    let list_out = Command::new(bin_path())
        .args([
            "market-list",
            "--in",
            secret_file.to_str().unwrap(),
            "--price",
            "50000000",
            "--out-listing",
            listing_file.to_str().unwrap(),
            "--out-secret",
            merch_secret.to_str().unwrap(),
            "--confs",
            "10",
        ])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "market-list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );

    // 2. market-buy --rpc-url
    let buy_out = Command::new(bin_path())
        .args([
            "market-buy",
            "--listing",
            listing_file.to_str().unwrap(),
            "--amount",
            "60000000",
            "--rpc-url",
            &server.url(),
            "--out-proof",
            proof_file.to_str().unwrap(),
            "--out-block",
            block_file.to_str().unwrap(),
            "--seed",
            "4242",
        ])
        .output()
        .unwrap();
    assert!(
        buy_out.status.success(),
        "market-buy failed: {}",
        String::from_utf8_lossy(&buy_out.stderr)
    );

    // Register buyer proof's bundle on mock RPC server at tx_block_height (3_000_050)
    let buyer_proof: BuyerPaymentProof =
        serde_json::from_str(&fs::read_to_string(&proof_file).unwrap()).unwrap();
    let payment_txid = "ab".repeat(32);
    server
        .add_tx_bundle(
            &payment_txid,
            &buyer_proof.rpc_orchard_bundle,
            buyer_proof.tx_block_height,
            true,
        )
        .unwrap();

    // 2b. market-settle --rpc-url --txid <payment_txid> (verifies live finality + bundle match)
    let settle_with_txid = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--txid",
            &payment_txid,
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        settle_with_txid.status.success(),
        "market-settle --rpc-url --txid failed: {}",
        String::from_utf8_lossy(&settle_with_txid.stderr)
    );

    // 2c. market-settle --rpc-url without --txid also succeeds
    let settle_no_txid = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        settle_no_txid.status.success(),
        "market-settle --rpc-url failed: {}",
        String::from_utf8_lossy(&settle_no_txid.stderr)
    );

    // 3. Negative: market-settle --rpc-url when block becomes NotYetFinalized must fail!
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = Some(TflBlockFinality::NotYetFinalized);
    }
    let settle_unfinal = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!settle_unfinal.status.success());

    // 4. Negative: market-settle --rpc-url --txid with mismatched bundle must fail!
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = None;
    }
    let settle_wrong_bundle = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--txid",
            &fixture.txid,
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!settle_wrong_bundle.status.success());

    // 5. market-open recovers original plaintext
    let open_out = Command::new(bin_path())
        .args([
            "market-open",
            "--listing",
            listing_file.to_str().unwrap(),
            "--amount",
            "60000000",
            "--unlock",
            unlock_file.to_str().unwrap(),
            "--out",
            opened_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        open_out.status.success(),
        "market-open failed: {}",
        String::from_utf8_lossy(&open_out.stderr)
    );
    assert_eq!(fs::read(&opened_file).unwrap(), original_bytes);

    // 6. Negative: market-settle --rpc-url without --block must fail with clear explanation
    let settle_no_block = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!settle_no_block.status.success());
    let no_block_err = String::from_utf8_lossy(&settle_no_block.stderr);
    assert!(
        no_block_err.contains("--block"),
        "expected error mentioning --block, got: {no_block_err}"
    );
}

#[test]
fn cli_marketplace_pow_fallback_buy_settle_open_flow() {
    let tmp = TempDir::new("rpc_market_pow");
    let (server, _fixture) = MockZcashRpcServer::with_sample_ironwood_tx(844, false, true).unwrap();

    let secret_file = tmp.path().join("payload.txt");
    let listing_file = tmp.path().join("listing.zcpxe");
    let merch_secret = tmp.path().join("secret.json");
    let proof_file = tmp.path().join("proof.json");
    let block_file = tmp.path().join("block.json");
    let unlock_file = tmp.path().join("unlock.json");
    let opened_file = tmp.path().join("opened.txt");

    let original_bytes = b"pow-fallback-marketplace-payload-2026";
    fs::write(&secret_file, original_bytes).unwrap();

    // 1. market-list (default confs=6)
    let list_out = Command::new(bin_path())
        .args([
            "market-list",
            "--in",
            secret_file.to_str().unwrap(),
            "--price",
            "50000000",
            "--out-listing",
            listing_file.to_str().unwrap(),
            "--out-secret",
            merch_secret.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "market-list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );

    // 2. market-buy --rpc-url in PoW mode (tips at 3_000_055 with 6 confs)
    let buy_out = Command::new(bin_path())
        .args([
            "market-buy",
            "--listing",
            listing_file.to_str().unwrap(),
            "--amount",
            "60000000",
            "--rpc-url",
            &server.url(),
            "--out-proof",
            proof_file.to_str().unwrap(),
            "--out-block",
            block_file.to_str().unwrap(),
            "--seed",
            "5252",
        ])
        .output()
        .unwrap();
    assert!(
        buy_out.status.success(),
        "PoW market-buy failed: {}",
        String::from_utf8_lossy(&buy_out.stderr)
    );

    let block_snap: FinalizedBlockSnapshot =
        serde_json::from_str(&fs::read_to_string(&block_file).unwrap()).unwrap();
    assert_eq!(block_snap.block_height, 3_000_055);
    assert_eq!(block_snap.tx_block_height, 3_000_049);

    let buyer_proof: BuyerPaymentProof =
        serde_json::from_str(&fs::read_to_string(&proof_file).unwrap()).unwrap();
    let payment_txid = "cd".repeat(32);
    server
        .add_tx_bundle(
            &payment_txid,
            &buyer_proof.rpc_orchard_bundle,
            buyer_proof.tx_block_height,
            true,
        )
        .unwrap();

    // 3. market-settle --block --rpc-url (without --txid) in PoW mode
    let settle_no_txid = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        settle_no_txid.status.success(),
        "PoW market-settle without --txid failed: {}",
        String::from_utf8_lossy(&settle_no_txid.stderr)
    );

    // 4. market-settle --block --rpc-url --txid in PoW mode
    let settle_with_txid = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--txid",
            &payment_txid,
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        settle_with_txid.status.success(),
        "PoW market-settle with --txid failed: {}",
        String::from_utf8_lossy(&settle_with_txid.stderr)
    );

    // 5. market-open recovers original plaintext
    let open_out = Command::new(bin_path())
        .args([
            "market-open",
            "--listing",
            listing_file.to_str().unwrap(),
            "--amount",
            "60000000",
            "--unlock",
            unlock_file.to_str().unwrap(),
            "--out",
            opened_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        open_out.status.success(),
        "PoW market-open failed: {}",
        String::from_utf8_lossy(&open_out.stderr)
    );
    assert_eq!(fs::read(&opened_file).unwrap(), original_bytes);
}

#[test]
fn cli_market_settle_rejects_non_ascii_utf8_bundle_without_txid_and_offline() {
    let tmp = TempDir::new("rpc_market_utf8");
    let (server, _fixture) = MockZcashRpcServer::with_sample_ironwood_tx(855, true, true).unwrap();

    let secret_file = tmp.path().join("payload.txt");
    let listing_file = tmp.path().join("listing.zcpxe");
    let merch_secret = tmp.path().join("secret.json");
    let proof_file = tmp.path().join("proof.json");
    let block_file = tmp.path().join("block.json");
    let unlock_file = tmp.path().join("unlock.json");

    fs::write(&secret_file, b"utf8-regression-payload").unwrap();

    let list_out = Command::new(bin_path())
        .args([
            "market-list",
            "--in",
            secret_file.to_str().unwrap(),
            "--price",
            "50000000",
            "--out-listing",
            listing_file.to_str().unwrap(),
            "--out-secret",
            merch_secret.to_str().unwrap(),
            "--confs",
            "10",
        ])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "market-list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );

    let buy_out = Command::new(bin_path())
        .args([
            "market-buy",
            "--listing",
            listing_file.to_str().unwrap(),
            "--amount",
            "60000000",
            "--rpc-url",
            &server.url(),
            "--out-proof",
            proof_file.to_str().unwrap(),
            "--out-block",
            block_file.to_str().unwrap(),
            "--seed",
            "6262",
        ])
        .output()
        .unwrap();
    assert!(
        buy_out.status.success(),
        "market-buy failed: {}",
        String::from_utf8_lossy(&buy_out.stderr)
    );

    let base_proof: BuyerPaymentProof =
        serde_json::from_str(&fs::read_to_string(&proof_file).unwrap()).unwrap();
    let bad_utf8 = format!("a{}a", "é".repeat(31));
    assert_eq!(bad_utf8.len(), 64);
    assert!(!bad_utf8.is_ascii());

    // 1. market-settle --rpc-url (WITHOUT --txid) across all 5 rpc_orchard_bundle hex fields
    for field in ["anchor", "cv", "nullifier", "rk", "cmx"] {
        let mut bad_proof = base_proof.clone();
        match field {
            "anchor" => bad_proof.rpc_orchard_bundle.anchor = bad_utf8.clone(),
            "cv" => bad_proof.rpc_orchard_bundle.actions[0].cv = bad_utf8.clone(),
            "nullifier" => bad_proof.rpc_orchard_bundle.actions[0].nullifier = bad_utf8.clone(),
            "rk" => bad_proof.rpc_orchard_bundle.actions[0].rk = bad_utf8.clone(),
            "cmx" => bad_proof.rpc_orchard_bundle.actions[0].cmx = bad_utf8.clone(),
            _ => unreachable!(),
        }
        let bad_proof_path = tmp.path().join(format!("bad_proof_{field}.json"));
        fs::write(&bad_proof_path, serde_json::to_string(&bad_proof).unwrap()).unwrap();

        let out = Command::new(bin_path())
            .args([
                "market-settle",
                "--secret",
                merch_secret.to_str().unwrap(),
                "--proof",
                bad_proof_path.to_str().unwrap(),
                "--block",
                block_file.to_str().unwrap(),
                "--rpc-url",
                &server.url(),
                "--out-unlock",
                unlock_file.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "online market-settle without --txid for {field} exited {:?} (stderr: {stderr})",
            out.status.code()
        );
        assert!(
            !stderr.contains("panicked at"),
            "unexpected panic for {field}: {stderr}"
        );
    }

    // 2. Offline market-settle (no --rpc-url, no --txid) with bad UTF-8 in anchor
    let mut offline_bad_proof = base_proof.clone();
    offline_bad_proof.rpc_orchard_bundle.anchor = bad_utf8.clone();
    let offline_bad_proof_path = tmp.path().join("offline_bad_proof_anchor.json");
    fs::write(
        &offline_bad_proof_path,
        serde_json::to_string(&offline_bad_proof).unwrap(),
    )
    .unwrap();
    let offline_out = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            offline_bad_proof_path.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let offline_stderr = String::from_utf8_lossy(&offline_out.stderr);
    assert_eq!(
        offline_out.status.code(),
        Some(1),
        "offline market-settle exited {:?} (stderr: {offline_stderr})",
        offline_out.status.code()
    );
    assert!(
        !offline_stderr.contains("panicked at"),
        "unexpected panic in offline market-settle: {offline_stderr}"
    );

    // 3. Offline market-settle with bad UTF-8 in block header_digest_hex and groth16.proof_hex
    let mut bad_block: FinalizedBlockSnapshot =
        serde_json::from_str(&fs::read_to_string(&block_file).unwrap()).unwrap();
    bad_block.header_digest_hex = bad_utf8.clone();
    let bad_block_path = tmp.path().join("bad_block_utf8.json");
    fs::write(&bad_block_path, serde_json::to_string(&bad_block).unwrap()).unwrap();
    let bad_block_out = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof_file.to_str().unwrap(),
            "--block",
            bad_block_path.to_str().unwrap(),
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(bad_block_out.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&bad_block_out.stderr).contains("panicked at"));

    let mut bad_g16_proof = base_proof;
    bad_g16_proof.groth16.proof_hex = bad_utf8;
    let bad_g16_path = tmp.path().join("bad_g16_utf8.json");
    fs::write(
        &bad_g16_path,
        serde_json::to_string(&bad_g16_proof).unwrap(),
    )
    .unwrap();
    let bad_g16_out = Command::new(bin_path())
        .args([
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            bad_g16_path.to_str().unwrap(),
            "--block",
            block_file.to_str().unwrap(),
            "--out-unlock",
            unlock_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(bad_g16_out.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&bad_g16_out.stderr).contains("panicked at"));
}

#[test]
fn cli_tier5_adversarial_non_ascii_and_oversized_wire_headers() {
    use praxis_ironwood::envelope::{ENVELOPE_MAGIC, ENVELOPE_VERSION, NONCE_LEN, TAG_LEN};
    use praxis_ironwood::ironwood_crypto::{FullIronwoodActionWitness, spend_auth_g};
    use praxis_ironwood::mq_commit::mq_digest_to_hex;
    use praxis_ironwood::secure_apps::{
        SecureMarketplaceManifest, SecurityProfile, UnlockAuthorization,
    };
    use praxis_ironwood::types::IronwoodActionPublic;
    use praxis_ironwood::usecases::{
        AtomicSwapManifest, FullIronwoodActionWitnessJson, IronwoodActionPublicJson,
        PayToDecryptManifest, PayToDecryptReceipt, PayToDecryptReceiptJson,
        atomic_swap_praxis_params, pallas_point_to_hex, pay_to_decrypt_praxis_params,
    };
    use praxis_ironwood::vwe_swap::{
        VweBundleHeader, VweClosedRoundMeta, VweOpenedRound, VweRoundCommitment, ZVWE_MAGIC,
        ZVWE_VERSION, sample_vwe_arch_a_statement,
    };

    let tmp = TempDir::new("tier5_cli");
    let bad64 = format!("0é{}", "0".repeat(61));
    assert_eq!(bad64.len(), 64);
    assert!(!bad64.is_ascii());

    let assert_clean_reject = |label: &str, out: std::process::Output| {
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "{label} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label} exited abnormally ({:?}): {stderr}",
            out.status.code()
        );
        assert!(
            !stderr.contains("panicked at") && !stderr.contains("capacity overflow"),
            "{label} panicked: {stderr}"
        );
    };

    let build_zpxe = |manifest_bytes: &[u8], ct_len: u64| -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(ENVELOPE_MAGIC);
        w.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
        w.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
        w.extend_from_slice(manifest_bytes);
        w.extend_from_slice(&[0u8; NONCE_LEN]);
        w.extend_from_slice(&[0u8; TAG_LEN]);
        w.extend_from_slice(&ct_len.to_le_bytes());
        w
    };
    let build_zpxe_max_mlen = || -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(ENVELOPE_MAGIC);
        w.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
        w.extend_from_slice(&u32::MAX.to_le_bytes());
        w
    };
    let build_zvwe = |hdr_bytes: &[u8], stream_clen: Option<u64>| -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(ZVWE_MAGIC);
        w.extend_from_slice(&ZVWE_VERSION.to_le_bytes());
        w.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        w.extend_from_slice(hdr_bytes);
        if let Some(clen) = stream_clen {
            w.extend_from_slice(&clen.to_le_bytes());
        }
        w
    };
    let build_zvwe_max_hlen = || -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(ZVWE_MAGIC);
        w.extend_from_slice(&ZVWE_VERSION.to_le_bytes());
        w.extend_from_slice(&u32::MAX.to_le_bytes());
        w
    };

    let wit = FullIronwoodActionWitness::sample(8181, 120_000_000, 45_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();
    let action_pub_json = IronwoodActionPublicJson::from(&action_pub);

    // 1. market-open --listing
    let unlock_path = tmp.path().join("unlock.json");
    let unlock = UnlockAuthorization {
        listing_id_hex: "00".repeat(32),
        network: "zcash-mainnet".into(),
        auth_secret_hex: "00".repeat(16),
    };
    fs::write(&unlock_path, serde_json::to_string(&unlock).unwrap()).unwrap();
    let bad_market_manifest = SecureMarketplaceManifest {
        kind: "ironwood_secure_marketplace_v2".into(),
        description: "bad".into(),
        listing_id_hex: "00".repeat(32),
        network: "zcash-mainnet".into(),
        merchant_gd_hex: bad64.clone(),
        merchant_pkd_hex: "00".repeat(32),
        merchant_addr_digest_hex: "00".repeat(32),
        min_price_zatoshis: 1000,
        min_confirmations: 10,
        require_same_address: true,
        auth_mq_digest_hex: mq_digest_to_hex(&[ark_bn254::Fr::from(0u64); 16]),
        security_profile: SecurityProfile::LaptopDemo,
        praxis_params: SecurityProfile::LaptopDemo.praxis_params(),
    };
    for (tag, bytes) in [
        (
            "market-open non-ASCII",
            build_zpxe(&serde_json::to_vec(&bad_market_manifest).unwrap(), 0),
        ),
        ("market-open ct_len u64::MAX", build_zpxe(b"{}", u64::MAX)),
        ("market-open mlen u32::MAX", build_zpxe_max_mlen()),
    ] {
        let listing = tmp.path().join(format!("{tag}.zcpxe"));
        let out_file = tmp.path().join(format!("{tag}.out"));
        fs::write(&listing, bytes).unwrap();
        let res = Command::new(bin_path())
            .args([
                "market-open",
                "--listing",
                listing.to_str().unwrap(),
                "--unlock",
                unlock_path.to_str().unwrap(),
                "--amount",
                "60000000",
                "--out",
                out_file.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_clean_reject(tag, res);
    }

    // 2. swap-claim --in
    let wit_path = tmp.path().join("wit.json");
    fs::write(
        &wit_path,
        serde_json::to_string(&FullIronwoodActionWitnessJson::from(&wit)).unwrap(),
    )
    .unwrap();
    let mut bad_swap_ap = action_pub_json.clone();
    bad_swap_ap.rt = bad64.clone();
    let bad_swap_manifest = AtomicSwapManifest {
        kind: "ironwood_atomic_swap_v1".into(),
        description: "bad".into(),
        action_public: bad_swap_ap,
        disable_cross_address: true,
        mq_digest_hex: mq_digest_to_hex(&[ark_bn254::Fr::from(0u64); 16]),
        praxis_params: atomic_swap_praxis_params(),
    };
    for (tag, bytes) in [
        (
            "swap-claim non-ASCII",
            build_zpxe(&serde_json::to_vec(&bad_swap_manifest).unwrap(), 0),
        ),
        ("swap-claim ct_len u64::MAX", build_zpxe(b"{}", u64::MAX)),
        ("swap-claim mlen u32::MAX", build_zpxe_max_mlen()),
    ] {
        let swap_in = tmp.path().join(format!("{tag}.zcpxe"));
        let out_file = tmp.path().join(format!("{tag}.out"));
        fs::write(&swap_in, bytes).unwrap();
        let res = Command::new(bin_path())
            .args([
                "swap-claim",
                "--in",
                swap_in.to_str().unwrap(),
                "--witness",
                wit_path.to_str().unwrap(),
                "--out",
                out_file.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_clean_reject(tag, res);
    }

    // 3. pay-decrypt --in
    let receipt_path = tmp.path().join("receipt.json");
    let receipt = PayToDecryptReceipt {
        action_public: action_pub.clone(),
        witness: wit,
        pay_auth_secret: [0u8; 16],
    };
    fs::write(
        &receipt_path,
        serde_json::to_string(&PayToDecryptReceiptJson::from(&receipt)).unwrap(),
    )
    .unwrap();
    let bad_pay_manifest = PayToDecryptManifest {
        kind: "ironwood_pay_to_decrypt_v1".into(),
        description: "bad".into(),
        merchant_gd_hex: bad64.clone(),
        merchant_pkd_hex: "00".repeat(32),
        min_price_zatoshis: 1000,
        require_same_address: true,
        auth_mq_digest_hex: mq_digest_to_hex(&[ark_bn254::Fr::from(0u64); 16]),
        praxis_params: pay_to_decrypt_praxis_params(),
    };
    for (tag, bytes) in [
        (
            "pay-decrypt non-ASCII",
            build_zpxe(&serde_json::to_vec(&bad_pay_manifest).unwrap(), 0),
        ),
        ("pay-decrypt ct_len u64::MAX", build_zpxe(b"{}", u64::MAX)),
        ("pay-decrypt mlen u32::MAX", build_zpxe_max_mlen()),
    ] {
        let pay_in = tmp.path().join(format!("{tag}.zcpxe"));
        let out_file = tmp.path().join(format!("{tag}.out"));
        fs::write(&pay_in, bytes).unwrap();
        let res = Command::new(bin_path())
            .args([
                "pay-decrypt",
                "--in",
                pay_in.to_str().unwrap(),
                "--receipt",
                receipt_path.to_str().unwrap(),
                "--out",
                out_file.to_str().unwrap(),
                "--no-groth16",
            ])
            .output()
            .unwrap();
        assert_clean_reject(tag, res);
    }

    // 4 & 5. vwe-verify --in and vwe-claim --in
    let (vwe_manifest, _) = sample_vwe_arch_a_statement(&action_pub, "bad vwe");
    let bad_vwe_hdr_y = VweBundleHeader {
        kind: "ironwood_vwe_adaptor_swap_v1".into(),
        manifest: vwe_manifest.clone(),
        adaptor_pub_y_hex: bad64.clone(),
        k_total: 2,
        k_open: 1,
        commitments: vec![
            VweRoundCommitment {
                r_point_hex: bad64.clone(),
                d_point_hex: "00".repeat(32),
                ct_blake3_hex: bad64.clone(),
            },
            VweRoundCommitment {
                r_point_hex: "00".repeat(32),
                d_point_hex: "00".repeat(32),
                ct_blake3_hex: bad64.clone(),
            },
        ],
        opened: vec![VweOpenedRound {
            index: 0,
            r_scalar_hex: bad64.clone(),
            round_seed_hex: bad64.clone(),
        }],
        closed: vec![VweClosedRoundMeta {
            index: 1,
            d_scalar_hex: "00".repeat(32),
            ct_len: 0,
        }],
    };
    let g_pallas = spend_auth_g();
    let y_hex = pallas_point_to_hex(&(g_pallas * pasta_curves::pallas::Scalar::from(3u64)));
    let r_hex = pallas_point_to_hex(&(g_pallas * pasta_curves::pallas::Scalar::from(2u64)));
    let d_hex = pallas_point_to_hex(&g_pallas);
    let bad_vwe_hdr_ct = VweBundleHeader {
        kind: "ironwood_vwe_adaptor_swap_v1".into(),
        manifest: vwe_manifest.clone(),
        adaptor_pub_y_hex: y_hex,
        k_total: 2,
        k_open: 1,
        commitments: vec![
            VweRoundCommitment {
                r_point_hex: r_hex.clone(),
                d_point_hex: d_hex.clone(),
                ct_blake3_hex: bad64.clone(),
            },
            VweRoundCommitment {
                r_point_hex: r_hex,
                d_point_hex: d_hex,
                ct_blake3_hex: bad64,
            },
        ],
        opened: vec![VweOpenedRound {
            index: 0,
            r_scalar_hex: "00".repeat(32),
            round_seed_hex: "00".repeat(32),
        }],
        closed: vec![VweClosedRoundMeta {
            index: 1,
            d_scalar_hex: "00".repeat(32),
            ct_len: 0,
        }],
    };
    let oversized_vwe_hdr = VweBundleHeader {
        kind: "ironwood_vwe_adaptor_swap_v1".into(),
        manifest: vwe_manifest,
        adaptor_pub_y_hex: "00".repeat(32),
        k_total: 2,
        k_open: 1,
        commitments: vec![],
        opened: vec![],
        closed: vec![VweClosedRoundMeta {
            index: 1,
            d_scalar_hex: "00".repeat(32),
            ct_len: u64::MAX,
        }],
    };

    let arch_a_wit_path = tmp.path().join("arch_a_wit.json");
    fs::write(
        &arch_a_wit_path,
        serde_json::json!({
            "ax_hex": "00".repeat(32),
            "ay_hex": "00".repeat(32),
            "c0_hex": "00".repeat(32),
            "c1_hex": "00".repeat(32),
            "ci0_hex": "00".repeat(32),
            "ci1_hex": "00".repeat(32),
        })
        .to_string(),
    )
    .unwrap();

    for (tag, bytes) in [
        (
            "vwe non-ASCII",
            build_zvwe(&serde_json::to_vec(&bad_vwe_hdr_y).unwrap(), Some(0)),
        ),
        (
            "vwe non-ASCII ct_blake3",
            build_zvwe(&serde_json::to_vec(&bad_vwe_hdr_ct).unwrap(), Some(0)),
        ),
        (
            "vwe clen u64::MAX",
            build_zvwe(
                &serde_json::to_vec(&oversized_vwe_hdr).unwrap(),
                Some(u64::MAX),
            ),
        ),
        ("vwe hlen u32::MAX", build_zvwe_max_hlen()),
    ] {
        let vwe_in = tmp.path().join(format!("{tag}.zvwe"));
        fs::write(&vwe_in, bytes).unwrap();

        let verify_res = Command::new(bin_path())
            .args(["vwe-verify", "--in", vwe_in.to_str().unwrap()])
            .output()
            .unwrap();
        assert_clean_reject(&format!("vwe-verify {tag}"), verify_res);

        let claim_res = Command::new(bin_path())
            .args([
                "vwe-claim",
                "--in",
                vwe_in.to_str().unwrap(),
                "--witness",
                arch_a_wit_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_clean_reject(&format!("vwe-claim {tag}"), claim_res);
    }

    let _ = IronwoodActionPublic::digest_bn254;
}

#[test]
fn cli_tier5_adversarial_unbounded_praxis_params() {
    use praxis_core::Params;
    use praxis_ironwood::envelope::{ENVELOPE_MAGIC, ENVELOPE_VERSION, NONCE_LEN, TAG_LEN};
    use praxis_ironwood::ironwood_crypto::{FullIronwoodActionWitness, spend_auth_g};
    use praxis_ironwood::mq_commit::mq_digest_to_hex;
    use praxis_ironwood::secure_apps::{
        SecureMarketplaceManifest, SecurityProfile, UnlockAuthorization,
    };
    use praxis_ironwood::usecases::{
        AtomicSwapManifest, FullIronwoodActionWitnessJson, IronwoodActionPublicJson,
        PayToDecryptManifest, PayToDecryptReceipt, PayToDecryptReceiptJson,
        atomic_swap_praxis_params, compute_pay_auth_digest, compute_swap_lock_digest,
        derive_swap_secret, pallas_point_to_hex, pay_to_decrypt_praxis_params,
        sample_merchant_payment,
    };
    use praxis_ironwood::vwe_swap::{
        create_vwe_adaptor_bundle, derive_fiat_shamir_open_set, sample_vwe_arch_a_statement,
        write_vwe_bundle,
    };
    use rand::{SeedableRng, rngs::StdRng};

    let tmp = TempDir::new("tier5_params_dos");
    let mut rng = StdRng::seed_from_u64(0x75E5_D050);

    let assert_clean_reject = |label: &str, out: std::process::Output| {
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "{label} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label} exited abnormally ({:?}): {stderr}",
            out.status.code()
        );
        assert!(
            !stderr.contains("panicked at")
                && !stderr.contains("capacity overflow")
                && !stderr.contains("Hash table capacity overflow"),
            "{label} panicked: {stderr}"
        );
    };

    let build_zpxe = |manifest_bytes: &[u8]| -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(ENVELOPE_MAGIC);
        w.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
        w.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
        w.extend_from_slice(manifest_bytes);
        w.extend_from_slice(&[0u8; NONCE_LEN]);
        w.extend_from_slice(&[0u8; TAG_LEN]);
        w.extend_from_slice(&0u64.to_le_bytes());
        w
    };

    // Valid unlock, witness, and receipt so every command reaches praxis_params validation
    let unlock_path = tmp.path().join("unlock.json");
    let auth_secret: [u8; 16] = *b"tier5-auth-00001";
    let unlock = UnlockAuthorization {
        listing_id_hex: "00".repeat(32),
        network: "zcash-mainnet".into(),
        auth_secret_hex: "74696572352d617574682d3030303031".into(),
    };
    fs::write(&unlock_path, serde_json::to_string(&unlock).unwrap()).unwrap();

    let wit = FullIronwoodActionWitness::sample(9090, 120_000_000, 45_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();
    let wit_path = tmp.path().join("wit.json");
    fs::write(
        &wit_path,
        serde_json::to_string(&FullIronwoodActionWitnessJson::from(&wit)).unwrap(),
    )
    .unwrap();

    let merchant_gd = wit.gd_new;
    let merchant_pkd = wit.pkd_new;
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9091, 120_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let receipt_path = tmp.path().join("receipt.json");
    let receipt = PayToDecryptReceipt {
        action_public: pay_pub,
        witness: pay_wit,
        pay_auth_secret: auth_secret,
    };
    fs::write(
        &receipt_path,
        serde_json::to_string(&PayToDecryptReceiptJson::from(&receipt)).unwrap(),
    )
    .unwrap();

    let swap_secret = derive_swap_secret(&wit);
    let swap_digest = compute_swap_lock_digest(&action_pub, &swap_secret);
    let pay_digest = compute_pay_auth_digest(&merchant_gd, &merchant_pkd, 50_000_000, &auth_secret);

    let (vwe_base_manifest, _) = sample_vwe_arch_a_statement(&action_pub, "tier5 vwe dos");
    let adaptor_secret = pasta_curves::pallas::Scalar::from(0x1234_5678u64);
    let adaptor_y = spend_auth_g() * adaptor_secret;
    let base_vwe_bundle =
        create_vwe_adaptor_bundle(&vwe_base_manifest, adaptor_secret, 2, 1, &mut rng).unwrap();
    let base_open_idx = base_vwe_bundle.header.opened[0].index;

    let arch_a_wit_path = tmp.path().join("arch_a_wit.json");
    fs::write(
        &arch_a_wit_path,
        serde_json::json!({
            "ax_hex": "00".repeat(32),
            "ay_hex": "00".repeat(32),
            "c0_hex": "00".repeat(32),
            "c1_hex": "00".repeat(32),
            "ci0_hex": "00".repeat(32),
            "ci1_hex": "00".repeat(32),
        })
        .to_string(),
    )
    .unwrap();

    type ParamMutator = fn(&mut Params);
    let cases: [(&str, ParamMutator); 3] = [
        ("n_vars_max", |p| p.n_vars = usize::MAX),
        ("gates_max", |p| p.gates_max = usize::MAX),
        ("d_deg_max", |p| p.d_deg = usize::MAX),
    ];

    for (case_name, mutate) in cases {
        // 1. market-open --listing
        let mut mkt_params = SecurityProfile::LaptopDemo.praxis_params();
        mutate(&mut mkt_params);
        let mkt_manifest = SecureMarketplaceManifest {
            kind: "ironwood_secure_marketplace_v2".into(),
            description: "dos".into(),
            listing_id_hex: "00".repeat(32),
            network: "zcash-mainnet".into(),
            merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
            merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
            merchant_addr_digest_hex: "00".repeat(32),
            min_price_zatoshis: 50_000_000,
            min_confirmations: 10,
            require_same_address: false,
            auth_mq_digest_hex: mq_digest_to_hex(&pay_digest),
            security_profile: SecurityProfile::LaptopDemo,
            praxis_params: mkt_params,
        };
        let mkt_in = tmp.path().join(format!("mkt_{case_name}.zcpxe"));
        let mkt_out = tmp.path().join(format!("mkt_{case_name}.out"));
        fs::write(
            &mkt_in,
            build_zpxe(&serde_json::to_vec(&mkt_manifest).unwrap()),
        )
        .unwrap();
        let res = Command::new(bin_path())
            .args([
                "market-open",
                "--listing",
                mkt_in.to_str().unwrap(),
                "--unlock",
                unlock_path.to_str().unwrap(),
                "--amount",
                "75000000",
                "--out",
                mkt_out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_clean_reject(&format!("market-open {case_name}"), res);

        // 2. swap-claim --in
        let mut swap_params = atomic_swap_praxis_params();
        mutate(&mut swap_params);
        let swap_manifest = AtomicSwapManifest {
            kind: "ironwood_atomic_swap_v1".into(),
            description: "dos".into(),
            action_public: IronwoodActionPublicJson::from(&action_pub),
            disable_cross_address: true,
            mq_digest_hex: mq_digest_to_hex(&swap_digest),
            praxis_params: swap_params,
        };
        let swap_in = tmp.path().join(format!("swap_{case_name}.zcpxe"));
        let swap_out = tmp.path().join(format!("swap_{case_name}.out"));
        fs::write(
            &swap_in,
            build_zpxe(&serde_json::to_vec(&swap_manifest).unwrap()),
        )
        .unwrap();
        let res = Command::new(bin_path())
            .args([
                "swap-claim",
                "--in",
                swap_in.to_str().unwrap(),
                "--witness",
                wit_path.to_str().unwrap(),
                "--out",
                swap_out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_clean_reject(&format!("swap-claim {case_name}"), res);

        // 3. pay-decrypt --in
        let mut pay_params = pay_to_decrypt_praxis_params();
        mutate(&mut pay_params);
        let pay_manifest = PayToDecryptManifest {
            kind: "ironwood_pay_to_decrypt_v1".into(),
            description: "dos".into(),
            merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
            merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
            min_price_zatoshis: 50_000_000,
            require_same_address: false,
            auth_mq_digest_hex: mq_digest_to_hex(&pay_digest),
            praxis_params: pay_params,
        };
        let pay_in = tmp.path().join(format!("pay_{case_name}.zcpxe"));
        let pay_out = tmp.path().join(format!("pay_{case_name}.out"));
        fs::write(
            &pay_in,
            build_zpxe(&serde_json::to_vec(&pay_manifest).unwrap()),
        )
        .unwrap();
        let res = Command::new(bin_path())
            .args([
                "pay-decrypt",
                "--in",
                pay_in.to_str().unwrap(),
                "--receipt",
                receipt_path.to_str().unwrap(),
                "--out",
                pay_out.to_str().unwrap(),
                "--no-groth16",
            ])
            .output()
            .unwrap();
        assert_clean_reject(&format!("pay-decrypt {case_name}"), res);

        // 4 & 5. vwe-verify --in and vwe-claim --in (with Fiat-Shamir-matched open_set)
        let mut bad_vwe = base_vwe_bundle.clone();
        mutate(&mut bad_vwe.header.manifest.praxis_params);
        for nonce in 0u64..100 {
            bad_vwe.header.manifest.description = format!("dos-{case_name}-{nonce}");
            let open_set = derive_fiat_shamir_open_set(
                &bad_vwe.header.manifest,
                &adaptor_y,
                bad_vwe.header.k_total,
                bad_vwe.header.k_open,
                &bad_vwe.header.commitments,
            )
            .unwrap();
            if open_set.contains(&base_open_idx) {
                break;
            }
        }
        let vwe_in = tmp.path().join(format!("vwe_{case_name}.zvwe"));
        let mut vwe_bytes = Vec::new();
        write_vwe_bundle(&mut vwe_bytes, &bad_vwe).unwrap();
        fs::write(&vwe_in, vwe_bytes).unwrap();

        let verify_res = Command::new(bin_path())
            .args(["vwe-verify", "--in", vwe_in.to_str().unwrap()])
            .output()
            .unwrap();
        assert_clean_reject(&format!("vwe-verify {case_name}"), verify_res);

        let claim_res = Command::new(bin_path())
            .args([
                "vwe-claim",
                "--in",
                vwe_in.to_str().unwrap(),
                "--witness",
                arch_a_wit_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_clean_reject(&format!("vwe-claim {case_name}"), claim_res);
    }
}

#[test]
fn cli_tier5_adversarial_max_safe_d_deg_and_profile_downgrade_dos() {
    use std::time::{Duration, Instant};

    use praxis_core::Params;
    use praxis_ironwood::envelope::{ENVELOPE_MAGIC, ENVELOPE_VERSION, NONCE_LEN, TAG_LEN};
    use praxis_ironwood::ironwood_crypto::{FullIronwoodActionWitness, spend_auth_g};
    use praxis_ironwood::mq_commit::mq_digest_to_hex;
    use praxis_ironwood::secure_apps::{
        SecureMarketplaceManifest, SecurityProfile, UnlockAuthorization,
    };
    use praxis_ironwood::usecases::{
        AtomicSwapManifest, FullIronwoodActionWitnessJson, IronwoodActionPublicJson,
        PayToDecryptManifest, PayToDecryptReceipt, PayToDecryptReceiptJson,
        compute_pay_auth_digest, compute_swap_lock_digest, derive_swap_secret, pallas_point_to_hex,
        pallas_scalar_to_hex, sample_merchant_payment,
    };
    use praxis_ironwood::vwe_swap::{
        VweAdaptorBundle, VweBundleHeader, VweClosedRoundMeta, VweOpenedRound, VweRoundCommitment,
        derive_fiat_shamir_open_set, sample_vwe_arch_a_statement, write_vwe_bundle,
    };

    let tmp = TempDir::new("tier5_max_safe_dos");
    let max_safe_params =
        Params::for_bn254_circuit(15_999_998, 115_447, 1024, 65_536, 64, 256, 128, 1, 1, 5)
            .expect("self-consistent MAX_SAFE_D_DEG params must pass validate_bn254()");
    assert_eq!(max_safe_params.d_deg, praxis_core::MAX_SAFE_D_DEG);
    assert!(max_safe_params.validate_bn254().is_ok());

    let run_and_assert_fast_reject = |label: &str, args: &[&str]| {
        let t0 = Instant::now();
        let out = Command::new(bin_path()).args(args).output().unwrap();
        let elapsed = t0.elapsed();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "{label} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label} exited abnormally ({:?}): {stderr}",
            out.status.code()
        );
        assert!(
            !stderr.contains("panicked at")
                && !stderr.contains("capacity overflow")
                && !stderr.contains("Hash table capacity overflow"),
            "{label} panicked: {stderr}"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "{label} took {elapsed:?} (>= 1s), potential DoS/allocation"
        );
    };

    let build_zpxe = |manifest_bytes: &[u8]| -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(ENVELOPE_MAGIC);
        w.extend_from_slice(&ENVELOPE_VERSION.to_le_bytes());
        w.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
        w.extend_from_slice(manifest_bytes);
        w.extend_from_slice(&[0u8; NONCE_LEN]);
        w.extend_from_slice(&[0u8; TAG_LEN]);
        w.extend_from_slice(&0u64.to_le_bytes());
        w
    };

    let unlock_path = tmp.path().join("unlock.json");
    let auth_secret: [u8; 16] = *b"tier5-max-d-0001";
    let unlock = UnlockAuthorization {
        listing_id_hex: "00".repeat(32),
        network: "zcash-mainnet".into(),
        auth_secret_hex: "74696572352d6d61782d642d30303031".into(),
    };
    fs::write(&unlock_path, serde_json::to_string(&unlock).unwrap()).unwrap();

    let wit = FullIronwoodActionWitness::sample(9191, 120_000_000, 45_000_000, true);
    let action_pub = wit.derive_public(true, true).unwrap();
    let wit_path = tmp.path().join("wit.json");
    fs::write(
        &wit_path,
        serde_json::to_string(&FullIronwoodActionWitnessJson::from(&wit)).unwrap(),
    )
    .unwrap();

    let merchant_gd = wit.gd_new;
    let merchant_pkd = wit.pkd_new;
    let (pay_pub, pay_wit) =
        sample_merchant_payment(9192, 120_000_000, 75_000_000, merchant_gd, merchant_pkd).unwrap();
    let receipt_path = tmp.path().join("receipt.json");
    let receipt = PayToDecryptReceipt {
        action_public: pay_pub,
        witness: pay_wit,
        pay_auth_secret: auth_secret,
    };
    fs::write(
        &receipt_path,
        serde_json::to_string(&PayToDecryptReceiptJson::from(&receipt)).unwrap(),
    )
    .unwrap();

    let swap_secret = derive_swap_secret(&wit);
    let swap_digest = compute_swap_lock_digest(&action_pub, &swap_secret);
    let pay_digest = compute_pay_auth_digest(&merchant_gd, &merchant_pkd, 50_000_000, &auth_secret);

    // 1. market-open --listing (MAX_SAFE_D_DEG DoS + Hardened->LaptopDemo downgrade)
    for (tag, profile, params) in [
        (
            "max_safe_d_deg",
            SecurityProfile::LaptopDemo,
            max_safe_params.clone(),
        ),
        (
            "profile_downgrade",
            SecurityProfile::Hardened,
            SecurityProfile::LaptopDemo.praxis_params(),
        ),
    ] {
        let mkt_manifest = SecureMarketplaceManifest {
            kind: "ironwood_secure_marketplace_v2".into(),
            description: "dos".into(),
            listing_id_hex: "00".repeat(32),
            network: "zcash-mainnet".into(),
            merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
            merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
            merchant_addr_digest_hex: "00".repeat(32),
            min_price_zatoshis: 50_000_000,
            min_confirmations: 10,
            require_same_address: false,
            auth_mq_digest_hex: mq_digest_to_hex(&pay_digest),
            security_profile: profile,
            praxis_params: params,
        };
        let mkt_in = tmp.path().join(format!("mkt_{tag}.zcpxe"));
        let mkt_out = tmp.path().join(format!("mkt_{tag}.out"));
        fs::write(
            &mkt_in,
            build_zpxe(&serde_json::to_vec(&mkt_manifest).unwrap()),
        )
        .unwrap();
        run_and_assert_fast_reject(
            &format!("market-open {tag}"),
            &[
                "market-open",
                "--listing",
                mkt_in.to_str().unwrap(),
                "--unlock",
                unlock_path.to_str().unwrap(),
                "--amount",
                "75000000",
                "--out",
                mkt_out.to_str().unwrap(),
            ],
        );
    }

    // 2. swap-claim --in (MAX_SAFE_D_DEG DoS)
    let swap_manifest = AtomicSwapManifest {
        kind: "ironwood_atomic_swap_v1".into(),
        description: "dos".into(),
        action_public: IronwoodActionPublicJson::from(&action_pub),
        disable_cross_address: true,
        mq_digest_hex: mq_digest_to_hex(&swap_digest),
        praxis_params: max_safe_params.clone(),
    };
    let swap_in = tmp.path().join("swap_max_safe.zcpxe");
    let swap_out = tmp.path().join("swap_max_safe.out");
    fs::write(
        &swap_in,
        build_zpxe(&serde_json::to_vec(&swap_manifest).unwrap()),
    )
    .unwrap();
    run_and_assert_fast_reject(
        "swap-claim MAX_SAFE_D_DEG",
        &[
            "swap-claim",
            "--in",
            swap_in.to_str().unwrap(),
            "--witness",
            wit_path.to_str().unwrap(),
            "--out",
            swap_out.to_str().unwrap(),
        ],
    );

    // 3. pay-decrypt --in (MAX_SAFE_D_DEG DoS)
    let pay_manifest = PayToDecryptManifest {
        kind: "ironwood_pay_to_decrypt_v1".into(),
        description: "dos".into(),
        merchant_gd_hex: pallas_point_to_hex(&merchant_gd),
        merchant_pkd_hex: pallas_point_to_hex(&merchant_pkd),
        min_price_zatoshis: 50_000_000,
        require_same_address: false,
        auth_mq_digest_hex: mq_digest_to_hex(&pay_digest),
        praxis_params: max_safe_params.clone(),
    };
    let pay_in = tmp.path().join("pay_max_safe.zcpxe");
    let pay_out = tmp.path().join("pay_max_safe.out");
    fs::write(
        &pay_in,
        build_zpxe(&serde_json::to_vec(&pay_manifest).unwrap()),
    )
    .unwrap();
    run_and_assert_fast_reject(
        "pay-decrypt MAX_SAFE_D_DEG",
        &[
            "pay-decrypt",
            "--in",
            pay_in.to_str().unwrap(),
            "--receipt",
            receipt_path.to_str().unwrap(),
            "--out",
            pay_out.to_str().unwrap(),
            "--no-groth16",
        ],
    );

    // 4 & 5. vwe-verify --in and vwe-claim --in (tiny ZVWE with FS-matched open_set + 1-byte closed ct)
    let (mut vwe_manifest, _) = sample_vwe_arch_a_statement(&action_pub, "max_safe_d_deg vwe");
    vwe_manifest.praxis_params = max_safe_params;
    let g_pallas = spend_auth_g();
    let r_s = pasta_curves::pallas::Scalar::from(2u64);
    let d_s = pasta_curves::pallas::Scalar::from(1u64);
    let y = g_pallas * (r_s + d_s);
    let r_pt = g_pallas * r_s;
    let d_pt = g_pallas * d_s;
    let closed_ct = vec![0u8; 1];
    // BLAKE3([0u8; 1])
    let closed_hash_hex =
        "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213".to_string();
    let commitments = vec![
        VweRoundCommitment {
            r_point_hex: pallas_point_to_hex(&r_pt),
            d_point_hex: pallas_point_to_hex(&d_pt),
            ct_blake3_hex: closed_hash_hex.clone(),
        },
        VweRoundCommitment {
            r_point_hex: pallas_point_to_hex(&r_pt),
            d_point_hex: pallas_point_to_hex(&d_pt),
            ct_blake3_hex: closed_hash_hex,
        },
    ];
    let open_set = derive_fiat_shamir_open_set(&vwe_manifest, &y, 2, 1, &commitments).unwrap();
    let open_idx = *open_set.iter().next().unwrap();
    let closed_idx = 1 - open_idx;
    let vwe_bundle = VweAdaptorBundle {
        header: VweBundleHeader {
            kind: "ironwood_vwe_adaptor_swap_v1".into(),
            manifest: vwe_manifest,
            adaptor_pub_y_hex: pallas_point_to_hex(&y),
            k_total: 2,
            k_open: 1,
            commitments,
            opened: vec![VweOpenedRound {
                index: open_idx,
                r_scalar_hex: pallas_scalar_to_hex(&r_s),
                round_seed_hex: "00".repeat(32),
            }],
            closed: vec![VweClosedRoundMeta {
                index: closed_idx,
                d_scalar_hex: pallas_scalar_to_hex(&d_s),
                ct_len: closed_ct.len() as u64,
            }],
        },
        closed_ciphertexts: vec![closed_ct],
    };
    let vwe_in = tmp.path().join("vwe_max_safe.zvwe");
    let mut vwe_bytes = Vec::new();
    write_vwe_bundle(&mut vwe_bytes, &vwe_bundle).unwrap();
    assert!(vwe_bytes.len() < 3072);
    fs::write(&vwe_in, vwe_bytes).unwrap();

    let arch_a_wit_path = tmp.path().join("arch_a_wit.json");
    fs::write(
        &arch_a_wit_path,
        serde_json::json!({
            "ax_hex": "00".repeat(32),
            "ay_hex": "00".repeat(32),
            "c0_hex": "00".repeat(32),
            "c1_hex": "00".repeat(32),
            "ci0_hex": "00".repeat(32),
            "ci1_hex": "00".repeat(32),
        })
        .to_string(),
    )
    .unwrap();

    run_and_assert_fast_reject(
        "vwe-verify MAX_SAFE_D_DEG",
        &["vwe-verify", "--in", vwe_in.to_str().unwrap()],
    );
    run_and_assert_fast_reject(
        "vwe-claim MAX_SAFE_D_DEG",
        &[
            "vwe-claim",
            "--in",
            vwe_in.to_str().unwrap(),
            "--witness",
            arch_a_wit_path.to_str().unwrap(),
        ],
    );
}

#[test]
fn cli_tier5_market_settle_rejects_oversized_vk_hex_and_market_buy_rejects_height_overflow() {
    use std::time::{Duration, Instant};

    use ark_bn254::Fr;
    use praxis_ironwood::ironwood_crypto::FullIronwoodActionWitness;
    use praxis_ironwood::mq_commit::fr_to_hex;
    use praxis_ironwood::secure_apps::{MerchantListingSecret, SerializedGroth16Proof};

    let tmp = TempDir::new("tier5_r4_hardening");
    let in_file = tmp.path().join("in.bin");
    fs::write(&in_file, b"secret-data").unwrap();

    // 1. market-list --confs u64::MAX followed by market-buy must reject cleanly (no height wrap/panic)
    let listing_max = tmp.path().join("listing_max.zcpxe");
    let secret_max = tmp.path().join("secret_max.json");
    let list_out = Command::new(bin_path())
        .args([
            "market-list",
            "--in",
            in_file.to_str().unwrap(),
            "--price",
            "1000",
            "--confs",
            "18446744073709551615",
            "--out-listing",
            listing_max.to_str().unwrap(),
            "--out-secret",
            secret_max.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "market-list failed: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );

    let buy_proof = tmp.path().join("buy_proof.json");
    let buy_block = tmp.path().join("buy_block.json");
    let buy_out = Command::new(bin_path())
        .args([
            "market-buy",
            "--listing",
            listing_max.to_str().unwrap(),
            "--amount",
            "1000",
            "--out-proof",
            buy_proof.to_str().unwrap(),
            "--out-block",
            buy_block.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let buy_stderr = String::from_utf8_lossy(&buy_out.stderr);
    assert_eq!(
        buy_out.status.code(),
        Some(1),
        "market-buy expected rc=1, got {:?}: {buy_stderr}",
        buy_out.status.code()
    );
    assert!(
        !buy_stderr.contains("panicked at") && buy_stderr.contains("overflow"),
        "market-buy stderr unexpected: {buy_stderr}"
    );
    assert!(!buy_proof.exists());
    assert!(!buy_block.exists());

    // 2. market-settle on a small BUYER_PROOF.json with vk_hex gamma_abc_g1 length u64::MAX / 1<<32
    let secret_str = fs::read_to_string(&secret_max).unwrap();
    let secret: MerchantListingSecret = serde_json::from_str(&secret_str).unwrap();

    let wit = FullIronwoodActionWitness::sample(1234, 100_000, 90_000, true);
    let act_pub = wit.derive_public(true, true).unwrap();
    let rpc_bundle = act_pub.to_zcash_rpc_bundle();

    let block = FinalizedBlockSnapshot::new(
        &secret.network,
        3_100_000,
        3_100_006,
        Fr::from(1u64),
        Fr::from(2u64),
        Fr::from(3u64),
    );
    // Use min_confirmations=6 in secret so finality depth check passes and we reach Groth16 VK check.
    let mut settle_secret = secret;
    settle_secret.min_confirmations = 6;
    let settle_secret_path = tmp.path().join("settle_secret.json");
    fs::write(
        &settle_secret_path,
        serde_json::to_string(&settle_secret).unwrap(),
    )
    .unwrap();
    let block_path = tmp.path().join("block.json");
    fs::write(&block_path, serde_json::to_string(&block).unwrap()).unwrap();

    // Compressed arkworks identity points: 32-byte G1 (0x40 in MSB), 64-byte G2 (0x40 in MSB).
    let mut g1_inf = [0u8; 32];
    g1_inf[31] = 0x40;
    let mut g2_inf = [0u8; 64];
    g2_inf[63] = 0x40;

    let mut proof_bytes = Vec::with_capacity(128);
    proof_bytes.extend_from_slice(&g1_inf);
    proof_bytes.extend_from_slice(&g2_inf);
    proof_bytes.extend_from_slice(&g1_inf);
    let mut proof_hex = String::with_capacity(proof_bytes.len() * 2);
    for b in proof_bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut proof_hex, "{b:02x}");
    }

    let mut vk_prefix = Vec::with_capacity(224);
    vk_prefix.extend_from_slice(&g1_inf); // alpha_g1 (32B)
    vk_prefix.extend_from_slice(&g2_inf); // beta_g2 (64B)
    vk_prefix.extend_from_slice(&g2_inf); // gamma_g2 (64B)
    vk_prefix.extend_from_slice(&g2_inf); // delta_g2 (64B)

    for (tag, bad_len) in [("u64_max", u64::MAX), ("4g_elems", 1u64 << 32)] {
        let mut vk_bytes = vk_prefix.clone();
        vk_bytes.extend_from_slice(&bad_len.to_le_bytes());
        let mut vk_hex = String::with_capacity(vk_bytes.len() * 2);
        for b in vk_bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut vk_hex, "{b:02x}");
        }
        let buyer_proof = BuyerPaymentProof {
            listing_id_hex: settle_secret.listing_id_hex.clone(),
            network: settle_secret.network.clone(),
            tx_block_height: 3_100_000,
            finalized_block_height: 3_100_006,
            rpc_orchard_bundle: rpc_bundle.clone(),
            groth16: SerializedGroth16Proof {
                proof_hex: proof_hex.clone(),
                vk_hex,
                public_inputs_hex: vec![fr_to_hex(&Fr::from(0u64)); 4],
            },
        };
        let proof_path = tmp.path().join(format!("buyer_proof_{tag}.json"));
        let unlock_path = tmp.path().join(format!("unlock_{tag}.json"));
        fs::write(&proof_path, serde_json::to_string(&buyer_proof).unwrap()).unwrap();

        let t0 = Instant::now();
        let settle_out = Command::new(bin_path())
            .args([
                "market-settle",
                "--secret",
                settle_secret_path.to_str().unwrap(),
                "--proof",
                proof_path.to_str().unwrap(),
                "--block",
                block_path.to_str().unwrap(),
                "--out-unlock",
                unlock_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let elapsed = t0.elapsed();
        let stderr = String::from_utf8_lossy(&settle_out.stderr);
        assert_eq!(
            settle_out.status.code(),
            Some(1),
            "market-settle {tag} expected rc=1, got {:?}: {stderr}",
            settle_out.status.code()
        );
        assert!(
            !stderr.contains("panicked at") && !stderr.contains("capacity overflow"),
            "market-settle {tag} panicked: {stderr}"
        );
        // market-settle loads verifier state before it rejects, which already takes ~1s on a
        // 4-core runner; 5s still catches an allocation blow-up without flaking under load.
        assert!(
            elapsed < Duration::from_secs(5),
            "market-settle {tag} took {elapsed:?} (>= 5s)"
        );
        assert!(!unlock_path.exists());
    }
}
