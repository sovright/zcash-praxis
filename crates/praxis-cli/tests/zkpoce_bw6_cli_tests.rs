use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "zcash_praxis_m5_cli_{prefix}_{}_{id}",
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

// Heavy subcommands (groth16-fused peaks near 11 GB RSS) OOM a 16 GB CI runner when
// several tests spawn them at once, so CLI runs in this binary go one at a time.
static CLI_RUN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn run_cli(args: &[&str]) -> Output {
    let _guard = CLI_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    assert_eq!(
        out.status.code(),
        Some(1),
        "{ctx} expected exit code 1, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("error:"),
        "{ctx} expected 'error:' on stderr, got:\n{stderr}"
    );
    assert!(
        !stderr.contains("panicked at"),
        "{ctx} panicked instead of returning clean error:\n{stderr}"
    );
}

#[test]
fn help_lists_new_subcommands_and_3x88_on_stderr() {
    for flag in ["help", "--help", "-h"] {
        let out = run_cli(&[flag]);
        assert_success(&out, flag);
        let stderr = String::from_utf8_lossy(&out.stderr);
        for marker in [
            "params-info",
            "groth16-fused",
            "3x88-bit",
            "zkpoce-lock",
            "zkpoce-verify",
            "zkpoce-claim",
            "zkpoce-demo",
            "bw6-demo",
            "groth16-bls12-377",
        ] {
            assert!(
                stderr.contains(marker),
                "help ({flag}) missing '{marker}' on stderr:\n{stderr}"
            );
        }
        assert!(
            !stderr.contains("3x90-bit"),
            "help ({flag}) should not still mention 3x90-bit:\n{stderr}"
        );
    }
}

#[test]
fn params_info_supports_all_bn254_bw6_and_json() {
    let out_all = run_cli(&["params-info"]);
    assert_success(&out_all, "params-info");
    let stdout_all = String::from_utf8_lossy(&out_all.stdout);
    for marker in [
        "=== Praxis Params.main (BN254, 100-bit target) ===",
        "ZCPX wire size",
        "Params.for_bn254_in_bn254",
        "Params.main_bw6_761",
        "2^46 * 3 | (q - 1)",
        "n = 6144",
        "c0 = 15",
        "ZCPX v2 size",
        "bls12_377_groth16_params",
        "1639362",
    ] {
        assert!(
            stdout_all.contains(marker),
            "params-info missing '{marker}':\n{stdout_all}"
        );
    }
    assert!(
        !stdout_all.contains("9 | (q - 1)"),
        "params-info must not claim 9 | (q - 1):\n{stdout_all}"
    );

    let out_bn = run_cli(&["params-info", "--curve", "bn254"]);
    assert_success(&out_bn, "params-info --curve bn254");
    let stdout_bn = String::from_utf8_lossy(&out_bn.stdout);
    assert!(stdout_bn.contains("Params.main (BN254"));
    assert!(!stdout_bn.contains("Params.main_bw6_761"));

    let out_bw6 = run_cli(&["params-info", "--curve", "bw6-761"]);
    assert_success(&out_bw6, "params-info --curve bw6-761");
    let stdout_bw6 = String::from_utf8_lossy(&out_bw6.stdout);
    assert!(stdout_bw6.contains("Params.main_bw6_761"));
    assert!(stdout_bw6.contains("2^46 * 3 | (q - 1)"));
    assert!(!stdout_bw6.contains("Params.main (BN254"));

    let out_json = run_cli(&["params-info", "--json"]);
    assert_success(&out_json, "params-info --json");
    let parsed: serde_json::Value = serde_json::from_slice(&out_json.stdout).expect("valid JSON");
    assert_eq!(parsed["curve"], "all");
    assert_eq!(parsed["bn254_main"]["zcpx_version"], 1);
    assert_eq!(parsed["bw6_761_main"]["zcpx_version"], 2);
    assert_eq!(parsed["bw6_761_main"]["n"], 6144);
    assert_eq!(parsed["bw6_761_main"]["c0"], 15);
    assert_eq!(
        parsed["bw6_761_main"]["two_adicity_and_radix"],
        "2^46 * 3 | (q - 1)"
    );
    assert_eq!(parsed["bls12_377_groth16_pinned_l1"]["d_deg"], 1_639_362);
}

#[test]
fn groth16_fused_reports_3x88_bit_crt() {
    let out = run_cli(&["groth16-fused"]);
    assert_success(&out, "groth16-fused");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Fused 3x88-bit BN254 CRT"),
        "expected 3x88-bit label:\n{stdout}"
    );
    assert!(
        !stdout.contains("3x90-bit"),
        "stale 3x90-bit label still present:\n{stdout}"
    );
}

#[test]
fn zkpoce_lock_verify_claim_e2e_pallas_and_secp256k1() {
    let tmp = TempDir::new("zkpoce_e2e");

    // 1. Pallas workflow (default curve + JSON)
    let p_zvp2 = tmp.path().join("pallas.zvp2");
    let p_wit = tmp.path().join("pallas_wit.json");
    let p_key = tmp.path().join("pallas_key.json");

    let p_lock = run_cli(&[
        "zkpoce-lock",
        "--out",
        p_zvp2.to_str().unwrap(),
        "--out-witness",
        p_wit.to_str().unwrap(),
        "--out-key",
        p_key.to_str().unwrap(),
        "--seed",
        "2026",
        "--json",
    ]);
    assert_success(&p_lock, "zkpoce-lock pallas --json");
    let p_lock_json: serde_json::Value = serde_json::from_slice(&p_lock.stdout).unwrap();
    assert_eq!(p_lock_json["format"], "ZVP2");
    assert_eq!(p_lock_json["adaptor_curve"], "pallas-spend-auth");
    assert_eq!(p_lock_json["k_total"], 1);
    assert!(p_lock_json.get("adaptor_pub_y_evm_hex").is_none());

    let p_bytes = fs::read(&p_zvp2).unwrap();
    assert!(p_bytes.starts_with(b"ZVP2"), "expected ZVP2 magic header");

    let p_key_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&p_key).unwrap()).unwrap();
    let p_y_hex = p_key_json["adaptor_pub_y_hex"].as_str().unwrap();
    assert_eq!(p_y_hex.len(), 64);
    assert_eq!(p_key_json["k_total"], 1);

    // Verify without --expected-y (text)
    let p_verify_text = run_cli(&["zkpoce-verify", "--in", p_zvp2.to_str().unwrap()]);
    assert_success(&p_verify_text, "zkpoce-verify pallas text");
    let p_verify_stdout = String::from_utf8_lossy(&p_verify_text.stdout);
    for marker in [
        "Adaptor curve  : pallas-spend-auth",
        "Adaptor key Y",
        "RLC digest",
        "Wire size",
        "128.0 bits",
        "~225-bit Schwartz-Zippel RLC",
        "Safe to pay    : YES",
    ] {
        assert!(
            p_verify_stdout.contains(marker),
            "zkpoce-verify missing '{marker}':\n{p_verify_stdout}"
        );
    }

    // Verify with --expected-y + --adaptor-curve + --json
    let p_verify_json_out = run_cli(&[
        "zkpoce-verify",
        "--in",
        p_zvp2.to_str().unwrap(),
        "--expected-y",
        p_y_hex,
        "--adaptor-curve",
        "pallas",
        "--json",
    ]);
    assert_success(&p_verify_json_out, "zkpoce-verify pallas --json");
    let p_verify_json: serde_json::Value =
        serde_json::from_slice(&p_verify_json_out.stdout).unwrap();
    assert_eq!(p_verify_json["safe_to_pay"], true);
    assert_eq!(p_verify_json["soundness_bits"], 128.0);
    assert_eq!(p_verify_json["rlc_soundness_bits"], 225.0);

    // Claim (text & json)
    let p_claim = run_cli(&[
        "zkpoce-claim",
        "--in",
        p_zvp2.to_str().unwrap(),
        "--witness",
        p_wit.to_str().unwrap(),
    ]);
    assert_success(&p_claim, "zkpoce-claim pallas text");
    let p_claim_stdout = String::from_utf8_lossy(&p_claim.stdout);
    assert!(p_claim_stdout.contains("Adaptor secret"));
    assert!(p_claim_stdout.contains(&format!("Verified s * G : {p_y_hex} (matches Y!)")));

    let p_claim_json_out = run_cli(&[
        "zkpoce-claim",
        "--in",
        p_zvp2.to_str().unwrap(),
        "--witness",
        p_wit.to_str().unwrap(),
        "--json",
    ]);
    assert_success(&p_claim_json_out, "zkpoce-claim pallas --json");
    let p_claim_json: serde_json::Value = serde_json::from_slice(&p_claim_json_out.stdout).unwrap();
    assert_eq!(p_claim_json["matches_y"], true);
    assert_eq!(p_claim_json["verified_pub_y_hex"], p_y_hex);

    // 2. Secp256k1 workflow (SEC1 33-byte + EVM 64-byte --expected-y)
    let s_zvp2 = tmp.path().join("secp.zvp2");
    let s_wit = tmp.path().join("secp_wit.json");
    let s_key = tmp.path().join("secp_key.json");

    let s_lock = run_cli(&[
        "zkpoce-lock",
        "--out",
        s_zvp2.to_str().unwrap(),
        "--out-witness",
        s_wit.to_str().unwrap(),
        "--out-key",
        s_key.to_str().unwrap(),
        "--seed",
        "7777",
        "--adaptor-curve",
        "secp256k1",
    ]);
    assert_success(&s_lock, "zkpoce-lock secp256k1");

    let s_key_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&s_key).unwrap()).unwrap();
    assert_eq!(s_key_json["adaptor_curve"], "secp256k1");
    let s_sec1_hex = s_key_json["adaptor_pub_y_hex"].as_str().unwrap();
    let s_evm_hex = s_key_json["adaptor_pub_y_evm_hex"].as_str().unwrap();
    assert_eq!(s_sec1_hex.len(), 66);
    assert_eq!(s_evm_hex.len(), 128);

    // Verify with SEC1 33-byte expected-y
    assert_success(
        &run_cli(&[
            "zkpoce-verify",
            "--in",
            s_zvp2.to_str().unwrap(),
            "--expected-y",
            s_sec1_hex,
        ]),
        "zkpoce-verify secp256k1 SEC1",
    );

    // Verify with EVM 64-byte expected-y
    let s_verify_evm = run_cli(&[
        "zkpoce-verify",
        "--in",
        s_zvp2.to_str().unwrap(),
        "--expected-y",
        s_evm_hex,
        "--adaptor-curve",
        "secp256k1",
        "--json",
    ]);
    assert_success(&s_verify_evm, "zkpoce-verify secp256k1 EVM");
    let s_verify_json: serde_json::Value = serde_json::from_slice(&s_verify_evm.stdout).unwrap();
    assert_eq!(s_verify_json["adaptor_curve"], "secp256k1");
    assert_eq!(s_verify_json["safe_to_pay"], true);

    // Claim secp256k1
    let s_claim = run_cli(&[
        "zkpoce-claim",
        "--in",
        s_zvp2.to_str().unwrap(),
        "--witness",
        s_wit.to_str().unwrap(),
        "--json",
    ]);
    assert_success(&s_claim, "zkpoce-claim secp256k1");
    let s_claim_json: serde_json::Value = serde_json::from_slice(&s_claim.stdout).unwrap();
    assert_eq!(s_claim_json["adaptor_curve"], "secp256k1");
    assert_eq!(s_claim_json["verified_pub_y_hex"], s_sec1_hex);
    assert_eq!(s_claim_json["verified_pub_y_evm_hex"], s_evm_hex);
    assert_eq!(s_claim_json["matches_y"], true);
}

#[test]
fn zkpoce_demo_rounds_2_text_and_json() {
    let out_text = run_cli(&["zkpoce-demo", "--rounds", "2"]);
    assert_success(&out_text, "zkpoce-demo --rounds 2");
    let stdout = String::from_utf8_lossy(&out_text.stdout);
    for marker in [
        "128.0 bits",
        "~225-bit Schwartz-Zippel RLC",
        "434073",
        "Buyer PRE-PAY verify   : PASS",
        "Seller cheats caught   : 4/4",
        "Buyer POST-PAY claim   : PASS",
    ] {
        assert!(
            stdout.contains(marker),
            "zkpoce-demo missing '{marker}':\n{stdout}"
        );
    }

    let out_json = run_cli(&["zkpoce-demo", "--rounds", "4", "--json"]);
    assert_success(&out_json, "zkpoce-demo --rounds 4 --json");
    let j: serde_json::Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(j["status"], "pass");
    assert_eq!(j["cut_and_choose_rounds"], 4);
    assert_eq!(j["r1cs_constraints"], 434_073);
    assert_eq!(j["seller_cheats_caught"], 4);
    assert_eq!(j["soundness_bits"], 128.0);
    assert_eq!(j["rlc_soundness_bits"], 225.0);
    assert!(j["zvwe_wire_bytes"].as_u64().unwrap() > j["zvp2_wire_bytes"].as_u64().unwrap());
    assert!(j["wire_compression_ratio"].as_f64().unwrap() > 1.9);
}

#[test]
fn bw6_demo_and_groth16_bls12_377_alias_pinned_dynamic_and_zcpx_v2() {
    let tmp = TempDir::new("bw6_demo");
    let zcpx_out = tmp.path().join("bw6_we.zcpx");

    let out_pinned = run_cli(&["bw6-demo", "--out", zcpx_out.to_str().unwrap()]);
    assert_success(&out_pinned, "bw6-demo --out");
    let stdout_p = String::from_utf8_lossy(&out_pinned.stdout);
    for marker in [
        "BLS12-377 Groth16 verify : PASS",
        "Native Fr_BW6_761 compile: PASS (0 CRT overhead, 1390882 vars, 3688 gates, max 12 prod/gate",
        "Strict witness assign    : PASS (assign_bls12_377_groth16_witness_for_vk)",
        "ZCPX v2 streaming WE     : PASS (compact 3-gate relation, G1=96B, G2=96B, GT=576B, CurveId=Bw6761",
        "Tamper & bad-witness chk : PASS (3/3 rejected",
    ] {
        assert!(
            stdout_p.contains(marker),
            "bw6-demo missing '{marker}':\n{stdout_p}"
        );
    }

    let zcpx_bytes = fs::read(&zcpx_out).unwrap();
    assert!(zcpx_bytes.len() > 103);
    assert_eq!(&zcpx_bytes[0..4], b"ZCPX");
    assert_eq!(u16::from_le_bytes([zcpx_bytes[4], zcpx_bytes[5]]), 2);
    assert_eq!(zcpx_bytes[6], 2); // CurveId::Bw6761

    for (flag, layout, vars, bytes) in [
        (
            "--inverse-miller",
            "reciprocal",
            1_078_726,
            56_983_104_295u64,
        ),
        (
            "--compact-miller",
            "compact-reciprocal",
            1_074_202,
            56_746_356_871,
        ),
    ] {
        let run = run_cli(&["bw6-demo", flag, "--json"]);
        assert_success(&run, flag);
        let report: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(report["inverse_miller"], true);
        assert_eq!(report["miller_layout"], layout);
        assert_eq!(report["num_vars"], vars);
        assert_eq!(report["full_params_wire_bytes_v2"], bytes);
        assert_eq!(report["tamper_checks_passed"], 3);
    }

    // Alias groth16-bls12-377 in dynamic mode with --json
    let out_dyn = run_cli(&[
        "groth16-bls12-377",
        "--mode",
        "dynamic",
        "--seed",
        "99",
        "--json",
    ]);
    assert_success(&out_dyn, "groth16-bls12-377 --mode dynamic --json");
    let j: serde_json::Value = serde_json::from_slice(&out_dyn.stdout).unwrap();
    assert_eq!(j["status"], "pass");
    assert_eq!(j["mode"], "dynamic");
    assert_eq!(j["crt_overhead"], 0);
    assert_eq!(j["zcpx_version"], 2);
    assert_eq!(j["curve_id"], "bw6-761");
    assert_eq!(j["curve_id_byte"], 2);
    assert_eq!(j["g1_bytes"], 96);
    assert_eq!(j["g2_bytes"], 96);
    assert_eq!(j["gt_bytes"], 576);
    assert_eq!(j["tamper_checks_passed"], 3);
    assert!(j["num_vars"].as_u64().unwrap() > 1_390_882);
}

#[test]
fn negative_tamper_and_arg_hygiene_reject_without_panic() {
    let tmp = TempDir::new("zkpoce_neg");

    // Prepare valid Pallas ZVP2 + Secp256k1 ZVP2 + ZVWE fixtures for cross/tamper checks
    let p_zvp2 = tmp.path().join("p.zvp2");
    let p_wit = tmp.path().join("p_wit.json");
    let p_key = tmp.path().join("p_key.json");
    assert_success(
        &run_cli(&[
            "zkpoce-lock",
            "--out",
            p_zvp2.to_str().unwrap(),
            "--out-witness",
            p_wit.to_str().unwrap(),
            "--out-key",
            p_key.to_str().unwrap(),
            "--seed",
            "42",
        ]),
        "setup pallas zvp2",
    );

    let s_zvp2 = tmp.path().join("s.zvp2");
    let s_wit = tmp.path().join("s_wit.json");
    let s_key = tmp.path().join("s_key.json");
    assert_success(
        &run_cli(&[
            "zkpoce-lock",
            "--out",
            s_zvp2.to_str().unwrap(),
            "--out-witness",
            s_wit.to_str().unwrap(),
            "--out-key",
            s_key.to_str().unwrap(),
            "--seed",
            "43",
            "--adaptor-curve",
            "secp256k1",
        ]),
        "setup secp256k1 zvp2",
    );

    let zvwe_file = tmp.path().join("swap.zvwe");
    let zvwe_wit = tmp.path().join("zvwe_wit.json");
    let zvwe_key = tmp.path().join("zvwe_key.json");
    assert_success(
        &run_cli(&[
            "vwe-lock",
            "--out",
            zvwe_file.to_str().unwrap(),
            "--out-witness",
            zvwe_wit.to_str().unwrap(),
            "--out-key",
            zvwe_key.to_str().unwrap(),
            "--rounds",
            "2",
            "--seed",
            "44",
        ]),
        "setup zvwe",
    );

    // 1. Missing flags / values / unknown flags / trailing args
    let bad_arg_cases: &[&[&str]] = &[
        &["zkpoce-lock"],
        &["zkpoce-lock", "--out"],
        &["zkpoce-lock", "--bogus"],
        &[
            "zkpoce-lock",
            "--out",
            "a",
            "--out-witness",
            "b",
            "--out-key",
            "c",
            "--seed",
            "abc",
        ],
        &[
            "zkpoce-lock",
            "--out",
            "a",
            "--out-witness",
            "b",
            "--out-key",
            "c",
            "--adaptor-curve",
            "ed25519",
        ],
        &["zkpoce-verify"],
        &["zkpoce-verify", "--in"],
        &[
            "zkpoce-verify",
            "--in",
            p_zvp2.to_str().unwrap(),
            "--expected-y",
        ],
        &["zkpoce-verify", "--in", p_zvp2.to_str().unwrap(), "--bogus"],
        &["zkpoce-claim"],
        &["zkpoce-claim", "--in", p_zvp2.to_str().unwrap()],
        &[
            "zkpoce-claim",
            "--in",
            p_zvp2.to_str().unwrap(),
            "--witness",
        ],
        &[
            "zkpoce-claim",
            "--in",
            p_zvp2.to_str().unwrap(),
            "--witness",
            p_wit.to_str().unwrap(),
            "--bogus",
        ],
        &["zkpoce-demo", "--rounds", "0"],
        &["zkpoce-demo", "--rounds", "1"],
        &["zkpoce-demo", "--rounds", "3"],
        &["zkpoce-demo", "--rounds", "-4"],
        &["zkpoce-demo", "--rounds", "abc"],
        &["zkpoce-demo", "--rounds", "18446744073709551615"],
        &["zkpoce-demo", "--bogus"],
        &["params-info", "--curve"],
        &["params-info", "--curve", "secp256k1"],
        &["params-info", "--bogus"],
        &["params-info", "extra-pos"],
        &["groth16-fused", "extra-pos"],
        &["ironwood-verify", "--bogus"],
        &["bw6-demo", "--out"],
        &["bw6-demo", "--mode"],
        &["bw6-demo", "--mode", "hybrid"],
        &["bw6-demo", "--seed", "not-a-u64"],
        &["bw6-demo", "--bogus"],
        &["groth16-bls12-377", "extra-pos"],
    ];
    for args in bad_arg_cases {
        let out = run_cli(args);
        assert_failure_no_panic(&out, &args.join(" "));
    }

    // 2. Non-ASCII UTF-8 & 0x-prefixed hex in --expected-y
    let bad_utf8_64 = format!("a{}a", "é".repeat(31));
    assert_eq!(bad_utf8_64.len(), 64);
    let ox_64 = format!("0x{}", "ab".repeat(32));
    for bad_hex in [
        bad_utf8_64.as_str(),
        ox_64.as_str(),
        "zz".repeat(32).as_str(),
    ] {
        let out = run_cli(&[
            "zkpoce-verify",
            "--in",
            p_zvp2.to_str().unwrap(),
            "--expected-y",
            bad_hex,
        ]);
        assert_failure_no_panic(&out, "bad hex --expected-y");
    }

    // 3. Tampered / non-ASCII / 0x witness JSON in zkpoce-claim
    let mut wit_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&p_wit).unwrap()).unwrap();
    for bad_ax in [bad_utf8_64.as_str(), ox_64.as_str()] {
        let mut w = wit_val.clone();
        w["ax_hex"] = serde_json::Value::String(bad_ax.to_string());
        let bad_wit_path = tmp.path().join("bad_hex_wit.json");
        fs::write(&bad_wit_path, serde_json::to_string(&w).unwrap()).unwrap();
        let out = run_cli(&[
            "zkpoce-claim",
            "--in",
            p_zvp2.to_str().unwrap(),
            "--witness",
            bad_wit_path.to_str().unwrap(),
        ]);
        assert_failure_no_panic(&out, "bad hex in witness JSON");
    }

    // 1-bit flipped valid hex in witness JSON -> rejected by relation
    let orig_ax = wit_val["ax_hex"].as_str().unwrap().to_string();
    let flipped_byte = u8::from_str_radix(&orig_ax[0..2], 16).unwrap() ^ 1;
    wit_val["ax_hex"] = serde_json::Value::String(format!("{flipped_byte:02x}{}", &orig_ax[2..]));
    let tampered_wit_path = tmp.path().join("tampered_wit.json");
    fs::write(&tampered_wit_path, serde_json::to_string(&wit_val).unwrap()).unwrap();
    let out_tampered_wit = run_cli(&[
        "zkpoce-claim",
        "--in",
        p_zvp2.to_str().unwrap(),
        "--witness",
        tampered_wit_path.to_str().unwrap(),
    ]);
    assert_failure_no_panic(&out_tampered_wit, "tampered witness JSON");

    // 4. Empty & truncated ZVP2 files
    let empty_file = tmp.path().join("empty.zvp2");
    fs::write(&empty_file, []).unwrap();
    assert_failure_no_panic(
        &run_cli(&["zkpoce-verify", "--in", empty_file.to_str().unwrap()]),
        "empty ZVP2",
    );
    let p_bytes = fs::read(&p_zvp2).unwrap();
    let trunc_file = tmp.path().join("trunc.zvp2");
    fs::write(&trunc_file, &p_bytes[..p_bytes.len() - 64]).unwrap();
    assert_failure_no_panic(
        &run_cli(&["zkpoce-verify", "--in", trunc_file.to_str().unwrap()]),
        "truncated ZVP2",
    );

    // 5. Cross-protocol rejection: ZVWE passed to zkpoce-verify, ZVP2 passed to vwe-verify
    assert_failure_no_panic(
        &run_cli(&["zkpoce-verify", "--in", zvwe_file.to_str().unwrap()]),
        "ZVWE to zkpoce-verify",
    );
    assert_failure_no_panic(
        &run_cli(&["vwe-verify", "--in", p_zvp2.to_str().unwrap()]),
        "ZVP2 to vwe-verify",
    );

    // 6. Cross-curve --adaptor-curve mismatch
    assert_failure_no_panic(
        &run_cli(&[
            "zkpoce-verify",
            "--in",
            p_zvp2.to_str().unwrap(),
            "--adaptor-curve",
            "secp256k1",
        ]),
        "pallas bundle with secp256k1 flag",
    );
    assert_failure_no_panic(
        &run_cli(&[
            "zkpoce-verify",
            "--in",
            s_zvp2.to_str().unwrap(),
            "--adaptor-curve",
            "pallas",
        ]),
        "secp256k1 bundle with pallas flag",
    );

    // 7. Wrong --expected-y (valid key from another seed)
    let wrong_p_key: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&zvwe_key).unwrap()).unwrap();
    let wrong_p_y = wrong_p_key["adaptor_pub_y_hex"].as_str().unwrap();
    assert_failure_no_panic(
        &run_cli(&[
            "zkpoce-verify",
            "--in",
            p_zvp2.to_str().unwrap(),
            "--expected-y",
            wrong_p_y,
        ]),
        "wrong pallas expected-y",
    );
    assert_failure_no_panic(
        &run_cli(&[
            "zkpoce-verify",
            "--in",
            s_zvp2.to_str().unwrap(),
            "--expected-y",
            "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
        ]),
        "wrong secp256k1 expected-y",
    );

    // 8. Tampered ZVP2 bundle bytes (mid-file flip)
    let mut bad_zvp2_bytes = p_bytes;
    let mid = bad_zvp2_bytes.len() / 2;
    bad_zvp2_bytes[mid] ^= 0xFF;
    let bad_zvp2 = tmp.path().join("bad.zvp2");
    fs::write(&bad_zvp2, &bad_zvp2_bytes).unwrap();
    assert_failure_no_panic(
        &run_cli(&["zkpoce-verify", "--in", bad_zvp2.to_str().unwrap()]),
        "tampered ZVP2 mid-file",
    );

    // 9. Unwritable --out paths
    let bad_out = "/nonexistent_dir_praxis_m5_test_99999/out.bin";
    assert_failure_no_panic(
        &run_cli(&[
            "zkpoce-lock",
            "--out",
            bad_out,
            "--out-witness",
            tmp.path().join("u_w.json").to_str().unwrap(),
            "--out-key",
            tmp.path().join("u_k.json").to_str().unwrap(),
        ]),
        "unwritable zkpoce-lock --out",
    );
    assert_failure_no_panic(
        &run_cli(&["bw6-demo", "--out", bad_out]),
        "unwritable bw6-demo --out",
    );
}
