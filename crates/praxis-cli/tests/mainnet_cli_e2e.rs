use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use praxis_ironwood::rpc::{MockRpcState, MockZcashRpcServer, TflBlockFinality};
use praxis_ironwood::{BuyerPaymentProof, FinalizedBlockSnapshot, ZcashRpcOrchardBundle};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zcash_praxis_cli_e2e_{prefix}_{}_{id}",
            std::process::id()
        ));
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

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("spawn zcash-praxis")
}

fn assert_success(out: &Output, ctx: &str) {
    assert!(
        out.status.success(),
        "{ctx} failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_failure_no_panic(out: &Output, ctx: &str) {
    assert!(
        !out.status.success(),
        "{ctx} unexpectedly succeeded\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("panicked at"),
        "{ctx} panicked instead of returning clean error:\n{stderr}"
    );
}

#[test]
fn prod_e2e_hashes_reused_ciphertext_and_preserves_wrong_size_files() {
    let tmp = TempDir::new("prod_e2e");
    let dir = tmp.path().join("nested/ct");
    let args = [
        "prod-e2e",
        "--tier",
        "small",
        "--compact",
        "--encrypt-memory",
        "low",
        "--ct-dir",
        dir.to_str().unwrap(),
        "--reuse-ct",
        "--hash-ct",
        "--skip-decrypt",
    ];
    let first = run_cli(&args);
    assert_success(&first, "create ciphertext");
    let path = dir.join("small-100bit-compact.zcpx");
    let hash = blake3::hash(&fs::read(&path).unwrap()).to_hex().to_string();
    assert!(String::from_utf8_lossy(&first.stdout).contains(&hash));

    let reused = run_cli(&[&args[..], &["--json"]].concat());
    assert_success(&reused, "reuse ciphertext");
    let reports: serde_json::Value = serde_json::from_slice(&reused.stdout).unwrap();
    let report = &reports[0];
    assert_eq!(report["ct_blake3"], hash);
    assert_eq!(report["encrypt_ms"], 0.0);
    assert_eq!(report["decrypt_ms"], 0.0);
    assert!(report["encrypt_table_bytes"].is_null());
    assert!(report["recovered_exact_msg"].is_null());

    fs::write(&path, b"partial").unwrap();
    let bad = run_cli(&args);
    assert_failure_no_panic(&bad, "reuse incomplete ciphertext");
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--reuse-ct"));
    assert_eq!(fs::read(path).unwrap(), b"partial");
}

// ===========================================================================
// Tier 1: Feature Coverage (Feature 6 — 5 tests)
// ===========================================================================

#[test]
fn t1_f06_1_cli_help_and_core_subcommands_exit_zero() {
    for help_arg in ["help", "--help", "-h"] {
        let out = run_cli(&[help_arg]);
        assert_success(&out, help_arg);
        let stderr = String::from_utf8_lossy(&out.stderr);
        for marker in [
            "params-info",
            "ironwood-verify",
            "groth16-fused",
            "rpc-info",
            "rpc-sync",
            "--rpc-url",
            "--rpc-user",
            "--rpc-pass",
        ] {
            assert!(
                stderr.contains(marker),
                "help output missing '{marker}':\n{stderr}"
            );
        }
    }

    let p_info = run_cli(&["params-info"]);
    assert_success(&p_info, "params-info");
    let p_stdout = String::from_utf8_lossy(&p_info.stdout);
    assert!(p_stdout.contains("Params.main"));
    assert!(p_stdout.contains("ZCPX wire size"));

    let iw = run_cli(&["ironwood-verify"]);
    assert_success(&iw, "ironwood-verify");
    assert!(String::from_utf8_lossy(&iw.stdout).contains("Full ActionSpec: PASS"));

    let gf = run_cli(&["groth16-fused"]);
    assert_success(&gf, "groth16-fused");
    assert!(String::from_utf8_lossy(&gf.stdout).contains("Params.main fit: true"));
}

#[test]
fn t1_f06_2_cli_rpc_url_flag_against_mock_server() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(6102, true, false).unwrap();

    let info_out = run_cli(&["rpc-info", "--rpc-url", &server.url(), "--json"]);
    assert_success(&info_out, "rpc-info --json");
    let info_json: serde_json::Value = serde_json::from_slice(&info_out.stdout).unwrap();
    assert_eq!(info_json["chain"], "main");
    assert_eq!(info_json["crosslink"]["status"], "active");

    let sync_out = run_cli(&[
        "rpc-sync",
        "--rpc-url",
        &server.url(),
        "--txid",
        &fixture.txid,
        "--json",
    ]);
    assert_success(&sync_out, "rpc-sync --txid --json");
    let sync_json: serde_json::Value = serde_json::from_slice(&sync_out.stdout).unwrap();
    assert_eq!(sync_json["network"], "zcash-mainnet");
    assert_eq!(sync_json["finality_mode"], "crosslink");
    assert_eq!(sync_json["txid"], fixture.txid);

    // Global --rpc-url before tip-mode rpc-sync
    let tip_out = run_cli(&["--rpc-url", &server.url(), "rpc-sync", "--json"]);
    assert_success(&tip_out, "global --rpc-url rpc-sync");
    let tip_json: serde_json::Value = serde_json::from_slice(&tip_out.stdout).unwrap();
    assert_eq!(tip_json["finality_mode"], "crosslink");
    assert!(tip_json["bundle"].is_null());
}

#[test]
fn t1_f06_3_cli_rpc_user_and_pass_basic_auth() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(6103, true, true).unwrap();
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.required_auth = Some(("alice".to_string(), "s3cr3t-pass!".to_string()));
    }

    let info_out = run_cli(&[
        "rpc-info",
        "--rpc-url",
        &server.url(),
        "--rpc-user",
        "alice",
        "--rpc-pass",
        "s3cr3t-pass!",
        "--json",
    ]);
    assert_success(&info_out, "rpc-info basic auth");

    let sync_out = run_cli(&[
        "--rpc-url",
        &server.url(),
        "--rpc-user",
        "alice",
        "--rpc-pass",
        "s3cr3t-pass!",
        "rpc-sync",
        "--txid",
        &fixture.txid,
        "--json",
    ]);
    assert_success(&sync_out, "global basic auth rpc-sync");

    let st_arc = server.state();
    let st = st_arc.lock().unwrap();
    assert!(
        st.request_log
            .iter()
            .any(|m| m == "getblockchaininfo" || m == "getrawtransaction"),
        "expected RPC calls recorded in mock request_log"
    );
}

#[test]
fn t1_f06_4_cli_rpc_v6_ironwood_tx_handling() {
    let tmp = TempDir::new("v6_ironwood");
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(6104, true, true).unwrap();
    let snap_path = tmp.path().join("snapshot.json");
    let bundle_path = tmp.path().join("bundle.json");

    let out = run_cli(&[
        "rpc-sync",
        "--rpc-url",
        &server.url(),
        "--txid",
        &fixture.txid,
        "--out-snapshot",
        snap_path.to_str().unwrap(),
        "--out-bundle",
        bundle_path.to_str().unwrap(),
        "--json",
    ]);
    assert_success(&out, "rpc-sync v6 ironwood");

    let snap: FinalizedBlockSnapshot =
        serde_json::from_str(&fs::read_to_string(&snap_path).unwrap()).unwrap();
    assert_eq!(snap.tx_block_height, fixture.tx_height);
    assert_eq!(snap.block_height, fixture.finalized_height);

    let bundle: ZcashRpcOrchardBundle =
        serde_json::from_str(&fs::read_to_string(&bundle_path).unwrap()).unwrap();
    assert_eq!(bundle, fixture.bundle);
}

#[test]
fn t1_f06_5_cli_existing_offline_demos_remain_compatible() {
    for (args, marker) in [
        (&["arch-a-demo"][..], "Tampered proof rejected: PASS"),
        (&["pallas-groth16"][..], "Fused Praxis compile   : PASS"),
        (
            &["vwe-demo", "--rounds", "2"][..],
            "Buyer POST-PAY claim   : PASS",
        ),
        (&["demo-secure"][..], "Attacks rejected (5/5)"),
    ] {
        let out = run_cli(args);
        assert_success(&out, &args.join(" "));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(marker),
            "{:?} missing expected marker '{marker}':\n{stdout}",
            args
        );
    }
}

// ===========================================================================
// Tier 2: Boundary, Corner & Negative Cases (Feature 6 — 5 tests)
// ===========================================================================

#[test]
fn t2_f06_1_cli_unknown_command_and_flag_exit_nonzero() {
    let bad_cmd = run_cli(&["totally-unknown-command"]);
    assert_failure_no_panic(&bad_cmd, "unknown command");
    assert_eq!(bad_cmd.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad_cmd.stderr).contains("error:"));

    let bad_global = run_cli(&["--bogus-global-flag"]);
    assert_failure_no_panic(&bad_global, "unknown global flag");
    assert_eq!(bad_global.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad_global.stderr).contains("error:"));

    let bad_sub_flag = run_cli(&["rpc-info", "--bogus-flag"]);
    assert_failure_no_panic(&bad_sub_flag, "unknown rpc-info flag");
    assert_eq!(bad_sub_flag.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad_sub_flag.stderr).contains("error:"));

    let no_cmd = run_cli(&["--rpc-url", "http://127.0.0.1:8232"]);
    assert_failure_no_panic(&no_cmd, "rpc flags without command");
    assert_eq!(no_cmd.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&no_cmd.stderr).contains("error:"));
}

#[test]
fn t2_f06_2_cli_missing_rpc_flag_values_exit_nonzero() {
    for args in [
        &["--rpc-url"][..],
        &["--rpc-user"][..],
        &["--rpc-pass"][..],
        &["--min-confirmations"][..],
        &["rpc-info", "--rpc-url"][..],
        &[
            "rpc-sync",
            "--rpc-url",
            "http://127.0.0.1:8232",
            "--rpc-pass",
        ][..],
        &[
            "rpc-info",
            "--rpc-url",
            "http://127.0.0.1:8232",
            "--rpc-pass",
            "onlypass",
        ][..],
        &[
            "rpc-sync",
            "--rpc-url",
            "http://127.0.0.1:8232",
            "--out-bundle",
            "b.json",
        ][..],
    ] {
        let out = run_cli(args);
        assert_failure_no_panic(&out, &args.join(" "));
        assert_eq!(out.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));
    }
}

#[test]
fn t2_f06_3_cli_rpc_bad_credentials_http_401_fails() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(6203, true, true).unwrap();
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.required_auth = Some(("gooduser".to_string(), "goodpass".to_string()));
    }

    let out1 = run_cli(&[
        "rpc-info",
        "--rpc-url",
        &server.url(),
        "--rpc-user",
        "gooduser",
        "--rpc-pass",
        "wrongpass",
    ]);
    assert_failure_no_panic(&out1, "rpc-info bad pass");
    assert_eq!(out1.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out1.stderr).contains("error:"));

    let out2 = run_cli(&[
        "--rpc-url",
        &server.url(),
        "--rpc-user",
        "baduser",
        "--rpc-pass",
        "goodpass",
        "rpc-sync",
        "--txid",
        &fixture.txid,
    ]);
    assert_failure_no_panic(&out2, "rpc-sync bad user");
    assert_eq!(out2.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out2.stderr).contains("error:"));
}

#[test]
fn t2_f06_4_cli_rpc_unreachable_port_fails_cleanly() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let unused_addr = listener.local_addr().unwrap();
    drop(listener);
    let url = format!("http://{unused_addr}");

    let out_info = run_cli(&["rpc-info", "--rpc-url", &url]);
    assert_failure_no_panic(&out_info, "unreachable rpc-info");
    assert_eq!(out_info.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out_info.stderr).contains("error:"));

    let out_sync = run_cli(&["rpc-sync", "--rpc-url", &url]);
    assert_failure_no_panic(&out_sync, "unreachable rpc-sync");
    assert_eq!(out_sync.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out_sync.stderr).contains("error:"));
}

#[test]
fn t2_f06_5_cli_rpc_unfinalized_or_malformed_response_fails() {
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(6205, true, true).unwrap();

    // 1. Crosslink NotYetFinalized
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = Some(TflBlockFinality::NotYetFinalized);
    }
    let unfin = run_cli(&[
        "rpc-sync",
        "--rpc-url",
        &server.url(),
        "--txid",
        &fixture.txid,
    ]);
    assert_failure_no_panic(&unfin, "unfinalized block");
    assert_eq!(unfin.status.code(), Some(1));

    // 2. Malformed JSON
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.crosslink_finality_override = None;
        st.force_malformed_json = true;
    }
    let malformed = run_cli(&["rpc-info", "--rpc-url", &server.url()]);
    assert_failure_no_panic(&malformed, "malformed json");
    assert_eq!(malformed.status.code(), Some(1));

    // 3. HTTP 500
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.force_malformed_json = false;
        st.force_http_status = Some((500, "internal server error".to_string()));
    }
    let http500 = run_cli(&["rpc-info", "--rpc-url", &server.url()]);
    assert_failure_no_panic(&http500, "http 500");
    assert_eq!(http500.status.code(), Some(1));

    // 4. Empty MockRpcState (no blocks/txs) returns JSON-RPC error
    let empty_server = MockZcashRpcServer::start(MockRpcState::default()).unwrap();
    let empty_sync = run_cli(&["rpc-sync", "--rpc-url", &empty_server.url()]);
    assert_failure_no_panic(&empty_sync, "empty rpc state");
    assert_eq!(empty_sync.status.code(), Some(1));
}

// ===========================================================================
// Tier 3: Cross-Feature Pairwise Interactions (3 tests)
// ===========================================================================

#[test]
fn t3_12_cli_groth16_fused_reports_2chain_and_compressed_metrics() {
    let out = run_cli(&["groth16-fused"]);
    assert_success(&out, "groth16-fused");
    let stdout = String::from_utf8_lossy(&out.stdout);

    assert!(
        stdout.contains("Params.main fit: true"),
        "expected Params.main fit: true in:\n{stdout}"
    );
    assert!(
        stdout.contains("Honest + 1-bit tamper    : PASS"),
        "expected honest + tamper pass in:\n{stdout}"
    );

    let fused_line = stdout
        .lines()
        .find(|l| l.contains("Fused 3x88-bit BN254 CRT"))
        .expect("missing Fused 3x88-bit BN254 CRT line");
    let after_colon = fused_line.split(':').nth(1).unwrap();
    let nums: Vec<usize> = after_colon
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<usize>().ok())
        .collect();
    assert!(
        nums.len() >= 2,
        "failed to parse vars/gates from '{fused_line}'"
    );
    let fused_vars = nums[0];
    let fused_gates = nums[1];
    assert!(
        fused_vars < 3_398_946,
        "expected compressed vars < 3_398_946, got {fused_vars}"
    );
    assert!(
        fused_gates < 16_517,
        "expected compressed gates < 16_517, got {fused_gates}"
    );
}

#[test]
fn t3_13_cli_market_or_swap_workflow_with_tempdir_and_tamper_rejection() {
    let tmp = TempDir::new("vwe_and_market");

    // Part 1: VWE multi-step workflow (vwe-lock -> vwe-verify -> vwe-claim)
    let zvwe = tmp.path().join("swap.zvwe");
    let vwe_wit = tmp.path().join("wit.json");
    let vwe_key = tmp.path().join("key.json");

    let lock_out = run_cli(&[
        "vwe-lock",
        "--out",
        zvwe.to_str().unwrap(),
        "--out-witness",
        vwe_wit.to_str().unwrap(),
        "--out-key",
        vwe_key.to_str().unwrap(),
        "--rounds",
        "4",
        "--seed",
        "313",
    ]);
    assert_success(&lock_out, "vwe-lock");
    let key_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&vwe_key).unwrap()).unwrap();
    let y_hex = key_json["adaptor_pub_y_hex"].as_str().unwrap();

    let verify_out = run_cli(&[
        "vwe-verify",
        "--in",
        zvwe.to_str().unwrap(),
        "--expected-y",
        y_hex,
    ]);
    assert_success(&verify_out, "vwe-verify");
    assert!(String::from_utf8_lossy(&verify_out.stdout).contains("Safe to pay    : YES"));

    let claim_out = run_cli(&[
        "vwe-claim",
        "--in",
        zvwe.to_str().unwrap(),
        "--witness",
        vwe_wit.to_str().unwrap(),
    ]);
    assert_success(&claim_out, "vwe-claim");
    assert!(String::from_utf8_lossy(&claim_out.stdout).contains(y_hex));

    // Tampered VWE bundle must be rejected
    let mut bad_zvwe_bytes = fs::read(&zvwe).unwrap();
    let mid = bad_zvwe_bytes.len() / 2;
    bad_zvwe_bytes[mid] ^= 0xFF;
    let bad_zvwe = tmp.path().join("bad.zvwe");
    fs::write(&bad_zvwe, &bad_zvwe_bytes).unwrap();
    let bad_verify = run_cli(&["vwe-verify", "--in", bad_zvwe.to_str().unwrap()]);
    assert_failure_no_panic(&bad_verify, "tampered vwe-verify");

    // Part 2: Hardened Marketplace offline 4-step workflow + tamper/underpay rejection
    let secret_in = tmp.path().join("dataset.bin");
    let listing = tmp.path().join("listing.zcpxe");
    let merch_secret = tmp.path().join("merch_secret.json");
    let proof = tmp.path().join("buyer_proof.json");
    let block = tmp.path().join("block.json");
    let unlock = tmp.path().join("unlock.json");
    let opened = tmp.path().join("opened.bin");

    let payload = b"t3-13-confidential-marketplace-dataset-2026";
    fs::write(&secret_in, payload).unwrap();

    assert_success(
        &run_cli(&[
            "market-list",
            "--in",
            secret_in.to_str().unwrap(),
            "--price",
            "50000000",
            "--out-listing",
            listing.to_str().unwrap(),
            "--out-secret",
            merch_secret.to_str().unwrap(),
        ]),
        "market-list",
    );
    assert_success(
        &run_cli(&[
            "market-buy",
            "--listing",
            listing.to_str().unwrap(),
            "--amount",
            "60000000",
            "--out-proof",
            proof.to_str().unwrap(),
            "--out-block",
            block.to_str().unwrap(),
            "--seed",
            "3130",
        ]),
        "market-buy",
    );
    assert_success(
        &run_cli(&[
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof.to_str().unwrap(),
            "--block",
            block.to_str().unwrap(),
            "--out-unlock",
            unlock.to_str().unwrap(),
        ]),
        "market-settle",
    );
    assert_success(
        &run_cli(&[
            "market-open",
            "--listing",
            listing.to_str().unwrap(),
            "--amount",
            "60000000",
            "--unlock",
            unlock.to_str().unwrap(),
            "--out",
            opened.to_str().unwrap(),
        ]),
        "market-open",
    );
    assert_eq!(fs::read(&opened).unwrap(), payload);

    // Underpayment rejected
    let underpay = run_cli(&[
        "market-open",
        "--listing",
        listing.to_str().unwrap(),
        "--amount",
        "49999999",
        "--unlock",
        unlock.to_str().unwrap(),
        "--out",
        tmp.path().join("fail_open.bin").to_str().unwrap(),
    ]);
    assert_failure_no_panic(&underpay, "underpayment market-open");

    // Tampered proof rejected
    let mut bad_proof: BuyerPaymentProof =
        serde_json::from_str(&fs::read_to_string(&proof).unwrap()).unwrap();
    bad_proof.listing_id_hex = "00".repeat(32);
    let bad_proof_path = tmp.path().join("bad_proof.json");
    fs::write(&bad_proof_path, serde_json::to_string(&bad_proof).unwrap()).unwrap();
    let bad_settle = run_cli(&[
        "market-settle",
        "--secret",
        merch_secret.to_str().unwrap(),
        "--proof",
        bad_proof_path.to_str().unwrap(),
        "--block",
        block.to_str().unwrap(),
        "--out-unlock",
        tmp.path().join("bad_unlock.json").to_str().unwrap(),
    ]);
    assert_failure_no_panic(&bad_settle, "tampered proof market-settle");
}

#[test]
fn t3_14_cli_rpc_flags_combined_with_subcommand_workflow() {
    let tmp = TempDir::new("rpc_combined");
    let (server, _fixture) = MockZcashRpcServer::with_sample_ironwood_tx(6314, true, true).unwrap();
    {
        let st_arc = server.state();
        let mut st = st_arc.lock().unwrap();
        st.required_auth = Some(("mktuser".to_string(), "mktpass".to_string()));
    }

    let secret_in = tmp.path().join("secret.txt");
    let listing = tmp.path().join("listing.zcpxe");
    let merch_secret = tmp.path().join("secret.json");
    let proof = tmp.path().join("proof.json");
    let block = tmp.path().join("block.json");
    let unlock = tmp.path().join("unlock.json");
    let opened = tmp.path().join("opened.txt");

    let payload = b"t3-14-rpc-authenticated-marketplace-payload";
    fs::write(&secret_in, payload).unwrap();

    assert_success(
        &run_cli(&[
            "market-list",
            "--in",
            secret_in.to_str().unwrap(),
            "--price",
            "50000000",
            "--confs",
            "10",
            "--out-listing",
            listing.to_str().unwrap(),
            "--out-secret",
            merch_secret.to_str().unwrap(),
        ]),
        "market-list",
    );

    // Wrong credentials must fail market-buy --rpc-url
    let bad_buy = run_cli(&[
        "--rpc-url",
        &server.url(),
        "--rpc-user",
        "mktuser",
        "--rpc-pass",
        "wrong",
        "market-buy",
        "--listing",
        listing.to_str().unwrap(),
        "--amount",
        "60000000",
        "--out-proof",
        proof.to_str().unwrap(),
        "--out-block",
        block.to_str().unwrap(),
    ]);
    assert_failure_no_panic(&bad_buy, "market-buy bad rpc auth");

    // Valid global RPC flags + market-buy
    assert_success(
        &run_cli(&[
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "mktuser",
            "--rpc-pass",
            "mktpass",
            "market-buy",
            "--listing",
            listing.to_str().unwrap(),
            "--amount",
            "60000000",
            "--out-proof",
            proof.to_str().unwrap(),
            "--out-block",
            block.to_str().unwrap(),
            "--seed",
            "6314",
        ]),
        "market-buy with auth",
    );

    let buyer_proof: BuyerPaymentProof =
        serde_json::from_str(&fs::read_to_string(&proof).unwrap()).unwrap();
    let payment_txid = "ef".repeat(32);
    server
        .add_tx_bundle(
            &payment_txid,
            &buyer_proof.rpc_orchard_bundle,
            buyer_proof.tx_block_height,
            true,
        )
        .unwrap();

    assert_success(
        &run_cli(&[
            "--rpc-url",
            &server.url(),
            "--rpc-user",
            "mktuser",
            "--rpc-pass",
            "mktpass",
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof.to_str().unwrap(),
            "--block",
            block.to_str().unwrap(),
            "--txid",
            &payment_txid,
            "--out-unlock",
            unlock.to_str().unwrap(),
        ]),
        "market-settle with auth + txid",
    );

    assert_success(
        &run_cli(&[
            "market-open",
            "--listing",
            listing.to_str().unwrap(),
            "--amount",
            "60000000",
            "--unlock",
            unlock.to_str().unwrap(),
            "--out",
            opened.to_str().unwrap(),
        ]),
        "market-open",
    );
    assert_eq!(fs::read(&opened).unwrap(), payload);
}

// ===========================================================================
// Tier 4: Real-World Application Scenarios (2 tests)
// ===========================================================================

#[test]
fn t4_06_cli_full_mainnet_rpc_sync_and_verify_workflow() {
    let tmp = TempDir::new("mainnet_rpc_e2e");
    let (server, fixture) = MockZcashRpcServer::with_sample_ironwood_tx(6406, true, true).unwrap();

    // 1. Inspect node Crosslink status
    let info_out = run_cli(&["rpc-info", "--rpc-url", &server.url(), "--json"]);
    assert_success(&info_out, "rpc-info");
    let info_json: serde_json::Value = serde_json::from_slice(&info_out.stdout).unwrap();
    assert_eq!(info_json["crosslink"]["status"], "active");

    // 2. Sync finalized snapshot + NU6.3 Ironwood bundle
    let snap_path = tmp.path().join("synced_snapshot.json");
    let bundle_path = tmp.path().join("synced_bundle.json");
    let sync_out = run_cli(&[
        "rpc-sync",
        "--rpc-url",
        &server.url(),
        "--txid",
        &fixture.txid,
        "--out-snapshot",
        snap_path.to_str().unwrap(),
        "--out-bundle",
        bundle_path.to_str().unwrap(),
        "--json",
    ]);
    assert_success(&sync_out, "rpc-sync");
    let sync_json: serde_json::Value = serde_json::from_slice(&sync_out.stdout).unwrap();
    assert_eq!(sync_json["network"], "zcash-mainnet");
    assert_eq!(sync_json["finality_mode"], "crosslink");

    let snap: FinalizedBlockSnapshot =
        serde_json::from_str(&fs::read_to_string(&snap_path).unwrap()).unwrap();
    assert_eq!(snap.block_height, fixture.finalized_height);

    // 3. Full marketplace listing -> live RPC buy -> live RPC settle (--txid) -> open
    let secret_in = tmp.path().join("mainnet_secret.bin");
    let listing = tmp.path().join("mainnet_listing.zcpxe");
    let merch_secret = tmp.path().join("mainnet_merch_secret.json");
    let proof = tmp.path().join("mainnet_proof.json");
    let block = tmp.path().join("mainnet_block.json");
    let unlock = tmp.path().join("mainnet_unlock.json");
    let opened = tmp.path().join("mainnet_opened.bin");

    let payload = b"t4-06-mainnet-crosslink-settled-secret-artifact-payload";
    fs::write(&secret_in, payload).unwrap();

    assert_success(
        &run_cli(&[
            "market-list",
            "--in",
            secret_in.to_str().unwrap(),
            "--price",
            "50000000",
            "--confs",
            "10",
            "--out-listing",
            listing.to_str().unwrap(),
            "--out-secret",
            merch_secret.to_str().unwrap(),
        ]),
        "market-list",
    );
    assert_success(
        &run_cli(&[
            "market-buy",
            "--listing",
            listing.to_str().unwrap(),
            "--amount",
            "75000000",
            "--rpc-url",
            &server.url(),
            "--out-proof",
            proof.to_str().unwrap(),
            "--out-block",
            block.to_str().unwrap(),
            "--seed",
            "6406",
        ]),
        "market-buy",
    );

    let buyer_proof: BuyerPaymentProof =
        serde_json::from_str(&fs::read_to_string(&proof).unwrap()).unwrap();
    let pay_txid = "cd".repeat(32);
    server
        .add_tx_bundle(
            &pay_txid,
            &buyer_proof.rpc_orchard_bundle,
            buyer_proof.tx_block_height,
            true,
        )
        .unwrap();

    assert_success(
        &run_cli(&[
            "market-settle",
            "--secret",
            merch_secret.to_str().unwrap(),
            "--proof",
            proof.to_str().unwrap(),
            "--block",
            block.to_str().unwrap(),
            "--rpc-url",
            &server.url(),
            "--txid",
            &pay_txid,
            "--out-unlock",
            unlock.to_str().unwrap(),
        ]),
        "market-settle",
    );
    assert_success(
        &run_cli(&[
            "market-open",
            "--listing",
            listing.to_str().unwrap(),
            "--amount",
            "75000000",
            "--unlock",
            unlock.to_str().unwrap(),
            "--out",
            opened.to_str().unwrap(),
        ]),
        "market-open",
    );
    assert_eq!(fs::read(&opened).unwrap(), payload);
}

#[test]
fn t4_07_cli_full_ci_smoke_matrix_and_depth32_command() {
    let tmp = TempDir::new("ci_smoke");
    let demo_we_out = tmp.path().join("demo_we.zcpx");

    let matrix: &[(&[&str], &str)] = &[
        (&["params-info"], "Params.main"),
        (&["ironwood-verify"], "Full ActionSpec: PASS"),
        (&["groth16-compile"], "1-bit witness tamper check : PASS"),
        (&["groth16-fused"], "Params.main fit: true"),
        (&["pallas-groth16"], "Fused Praxis compile   : PASS"),
        (&["arch-a-demo"], "Tampered proof rejected: PASS"),
        (&["bench"], "Parallel Kangaroo test : found"),
        (&["demo-usecases"], "Underpayment (-1 zat)  : PASS"),
        (&["demo-secure"], "Attacks rejected (5/5)"),
        (
            &["vwe-demo", "--rounds", "2"],
            "Buyer POST-PAY claim   : PASS",
        ),
    ];

    for (args, expected) in matrix {
        let out = run_cli(args);
        assert_success(&out, &args.join(" "));
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(expected),
            "smoke command {:?} missing '{expected}':\n{stdout}",
            args
        );
    }

    let demo_we = run_cli(&["demo-we", "--out", demo_we_out.to_str().unwrap()]);
    assert_success(&demo_we, "demo-we --out");
    assert!(demo_we_out.exists());
    assert!(fs::metadata(&demo_we_out).unwrap().len() > 102);
}
