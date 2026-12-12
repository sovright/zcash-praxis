# zcash-praxis

Practical Witness Encryption (**Praxis**) targeting **Zcash Ironwood (NU6.3)** cryptography, implemented in Rust and aligned directly with the Lean 4 formalizations:

- [`psivesely/praxis-lean`](https://github.com/psivesely/praxis-lean) (Lean `v4.33.1`) — formal correctness & extraction proofs for *Praxis: Practical Witness Encryption for NP* (Tse, Vanjani, Vesely).
- [`zcash/ironwood`](https://github.com/zcash/ironwood) (Lean `v4.30.0`) — formal soundness & balance-integrity verification for Zcash's Ironwood shielded pool (Halo 2 over Pasta/Pallas–Vesta, Sinsemilla, `P128Pow5T3` Poseidon, RedPallas).

---

## Architecture & Trust Model

Because Ironwood's Pasta curve cycle (**Pallas / Vesta**) is non-pairing-friendly while Praxis requires a Type-3 bilinear pairing (`BilinearGroups q`), `zcash-praxis` supports dual outer-curve backends — **BN254** (~100-bit target, inheriting `praxis-lean`'s `Params.main`, `Praxis.correctness`, `Praxis.extraction`, Metal GPU acceleration, and EVM interop) and **BW6-761** (~128-bit target for **zero-CRT native `BLS12-377` Groth16** verification) — across five complementary application architectures:

1. **Single-Ciphertext `zk-PoCE` (`zk_poce.rs`, `ZVP2` v1 — Constant-Round Pre-Payment VWE, `k = 1`):**
   - Replaces `k = 40` Cut-and-Choose with a single-ciphertext (`k = 1`, `~20×` smaller wire size) non-interactive **Zero-Knowledge Proof of Correct Encryption** locking a 254-bit adaptor secret `r_sample` (`Y = (r_sample + d_offset) · G_adaptor`) across both **Pallas (`SpendAuthG`)** and **Secp256k1** (33B SEC1 & 64B EVM).
   - Streams the `ZCPX` v1 ciphertext through BLAKE3 Fiat-Shamir RLC (`~225`-bit Schwartz–Zippel challenges `rho_1, rho_2`), validates every `G1`/`G2` point (including prime-order subgroup membership) and folds them via parallel Pippenger `VariableBaseMSM`, proves `ValidCoins` + factored `(e_1, e_2, kappa, alpha_kappa)` + `G_T^kappa` + BLAKE3 KDF in a reusable native-`Fr` `LegoGroth16` `Comm_slot` (`434,073` constraints, `19` slot vars, `16` public inputs), and binds `(Comm_slot, r_slot_pt, C_1, C_2, CT.gt, R)` via a 16-limb `128`-bit cross-group Sigma protocol.
2. **BW6-761 / Native `BLS12-377` 2-Chain WE (`groth16_bls12_377.rs`, `ZCPX` v2):**
   - Exploits the 2-chain identity `Fq_BLS12_377 == Fr_BW6_761` for **zero CRT overhead** (`377` contiguous Boolean wires/`FqVar`, `max_products_per_gate <= 12`, `0` carries) in `Relation<Bw6Fr>`.
   - Enforces full on-curve/non-identity checks (`y * inv_y == 1`), `G1` `[x^2]P + φ(P) == O` and `G2` `[x]B == ψ(B)` subgroup checks with `dx_inv` guards, `w0`-free witness-assisted final exponentiation, `1`-gate `< r_BLS12_377` canonical public input checks, and both `PublicInputMode::Pinned` and `PublicInputMode::Dynamic` over `ZCPX` v2 streaming WE.
3. **Cut-and-Choose Verifiable Witness Encryption (`vwe_swap.rs`, `ZVWE` v1 — Transparent Pre-Payment VWE):**
   - Transparent alternative to `zk-PoCE` (zero CRS setup) locking a 255-bit Pallas adaptor secret `s` (`Y = s · SpendAuthG`) to an Architecture A pairing-verifier `Relation<Fr>` using non-interactive **Fiat-Shamir cut-and-choose with additive blinding** (`R_i + D_i == Y`).
   - **Before paying**, the buyer checks `R_i + D_i == Y`, verifies the BLAKE3 Fiat-Shamir `OPEN`/`CLOSED` split, and deterministically replays BN254 `encrypt_streaming_bn254_with_coins` across all opened rounds (`Pr[seller cheat] <= 1 / C(k_total, k_open)`). **After paying**, the buyer decrypts the first honest closed ciphertext `CT_j → r_j` and recovers `s = r_j + d_j` (`s · SpendAuthG == Y`).
4. **Architecture A (Trustless Pairing-Verifier WE — `groth16_*`, `pallas_in_groth16`, `ironwood_in_groth16`, `arch_a_we`):**
   - Proves authentic Zcash Ironwood cryptography (`P128Pow5T3` Poseidon, 1,024-table private Sinsemilla lookup, `CommitIvk`, `NoteCommit`, `DeriveNullifier`, Orchard `MerkleCRH`, and depth-32 Merkle + block finality) inside BN254 Groth16 R1CS, and compiles optimal Ate Groth16 pairing verifiers into Praxis Boolean quadratic `Relation<Fr>` gates (with `groth16_fused` achieving **3×88-bit CRT + `w=4` NAF** in `2,966,182` vars / `15,149` gates).
   - `arch_a_we.rs` executes end-to-end streaming BN254 WE (`N = 2,816`, `8.76 MiB`) locked directly to a native-`Fr` `Fr2` pairing-verifier `Relation<Fr>` where the encryptor never sees the proof witness.
5. **Architecture B & Hardened v2 Demo Apps (`usecases.rs`, `secure_apps.rs`, `ZPXE` v1):**
   - Compiles Ironwood-bound Boolean predicates (exact 64-bit `v_new >= min_price` inequalities + zero-aux-var Boolean `MQCommit`) directly into BN254 Praxis `Relation<Fr>` without a Groth16 pairing circuit in Praxis.
   - `secure_apps.rs` hardens both demo apps with strict **public/private file separation** (zero merchant secrets in `LISTING.zcpxe`, zero buyer spending keys in `BUYER_PROOF.json`), `zcashd`/`zebra` `ZcashRpcOrchardBundle` binding, serialized `TrustlessIronwoodPayCircuit` / `TrustlessIronwoodSwapCircuit` BN254 Groth16 proofs, `network`/`expiry_block_height`/`min_confirmations`/`listing_id` replay protection, full `ZPXE` manifest AAD authentication, and selectable `SecurityProfile` (`LaptopDemo` / `Hardened`).

### Security & Trust Comparison

| Property | Hardened Marketplace (`secure_apps.rs`, Arch B) | Architecture A WE (`arch_a_we.rs`) | Cut-and-Choose VWE (`vwe_swap.rs`, `ZVWE` v1) | Single-Ciphertext `zk-PoCE` (`zk_poce.rs`, `ZVP2` v1) | BW6-761 / BLS12-377 2-Chain (`groth16_bls12_377.rs`, `ZCPX` v2) |
|---|---|---|---|---|---|
| Arbitrary file / secret encryption | Yes (`ZPXE` + manifest AAD) | Yes (`ZPXE` + manifest AAD) | Adaptor key `Y = s · SpendAuthG` (255-bit) | Adaptor key `Y = s · G` (Pallas or Secp256k1/EVM) | Yes (`ZCPX` v2 streaming WE, `0` CRT) |
| Zero online merchant/oracle needed after paying | No (`market-settle` verifies Groth16 & issues unlock) | **Yes** (encryptor never sees witness) | **Yes** (zero interaction after `ZVWE` publish) | **Yes** (zero interaction after `ZVP2` publish) | **Yes** (encryptor never sees BLS12-377 witness) |
| Buyer verifies ciphertext isn't junk **before** paying | No | No | **Yes** (`1 - 1 / C(k, k/2)` soundness via replay) | **Yes** (`~225`-bit RLC + `128`-bit `LegoGroth16` `Comm_slot`) | N/A (trustless WE layer; combinable with `zk-PoCE`) |
| Buyer verifies secret unlocks exact key `Y = s·G` **before** paying | N/A | No | **Yes** (`R_i + D_i == Y` for all rounds) | **Yes** (16-limb Sigma + `Y = R + d·G`, `k = 1`) | N/A |
| Profile / Outer Curve | BN254 interactive (`N=256`); explicitly labeled | BN254 (`N=2,816`) | BN254 (`N=2,816`, `--rounds`) | BN254 (`N=2,816`, `k = 1`, `<= 256 MiB` CT) | **BW6-761** (~128-bit target, `Pinned` / `Dynamic`) |

> **Honest security note:** Interactive CLI/demo profiles (`LaptopDemo`, `Hardened`, `arch-a-demo`, `vwe-demo`, `zkpoce-*`, compact `bw6-demo`) use laptop-sized Praxis `Params` (`N = 256..2,816`) for multi-second execution and explicitly print their parameter set. Full ~100-bit BN254 security requires `Params::main_bn254()` (`N = 391,693`, `gates_max = 1,694`, `U = 2,048`, `7.90 GiB` `ZCPX` v1) or `Params::for_bn254_in_bn254()` (`N = 2,966,182`, `gates_max = 15,149`, `U = 256`, `59.64 GiB` `ZCPX` v1); ~128-bit BW6-761 security uses `Params::main_bw6_761()` (`N = 800,000`, `gates_max = 2,420`, `U = 512`, `39.06 GiB` `ZCPX` v2) or `bls12_377_groth16_params(1, Pinned)` (`N = 1,400,000`, `gates_max = 3,740`, `U = 64`, `68.28 GiB` `ZCPX` v2).

---

## Binary Wire Formats

- **`ZCPX` v1 (`praxis-core::wire`)**: Canonical BN254 Praxis ciphertext stream (`102`-byte header, `8,483,999,110` bytes = **`7.90 GiB`** at `Params::main_bn254()`), produced by coalesced `1–2 MiB` `rayon`-parallel streaming encryption (`encrypt_streaming_bn254` / `encrypt_streaming_bn254_with_coins`) with batch-affine fixed-base comb tables (16-bit windows by default) and opened in constant RAM (`56.3 MiB` RSS for streaming forms at `Params.main`) by parallel streaming decryption (`decrypt_streaming_bn254`, using Pippenger `VariableBaseMSM`, mixed projective+affine folding, batched 128-bit RLC `G2` subgroup checks, and byte-skipping for unused or `x[i] == 0` entries).
- **`ZCPX` v2 (`praxis-core::wire`)**: Dual-curve streaming ciphertext format (`WIRE_VERSION_V2 = 2`, **`103`-byte header** `WIRE_HEADER_BYTES_V2` with explicit `CurveId` byte `1 = Bn254` / `2 = Bw6761` and `params_fingerprint_v2`). Supports both BN254 and **BW6-761** (`G1 = 96 B`, `G2 = 96 B`, `GT = 576 B`, `39.06 GiB` at `Params::main_bw6_761()`), with `encrypt_streaming_bw6_761[_with_coins]` and `decrypt_streaming_bw6_761` using a 128-trial Four-Russians (`w = 5`) batched `Bw6SubgroupChecker` for BW6-761 `G1`/`G2` cofactor rejection.
- **`ZCPX` v3** is an opt-in raw BN254 format. It stores witness columns through the last index used by any public gate. It keeps the original parameters, full row totals, and every auxiliary point. See [Compact ciphertexts](#compact-ciphertexts).
- **`ZCPX` v4** applies the same projection to raw BW6-761 streams and keeps the v2 header with its curve id.
- **`ZVP2` v1 (`praxis-ironwood::zk_poce`)**: Single-ciphertext `zk-PoCE` bundle (`ZVP2` 4B magic + version `1` u32 LE + bounded JSON `ZkPoceBundleHeader` + `ZkPoceProof` holding `LegoGroth16` proof, `Comm_slot`, `r_slot_pt`, and 16-limb cross-group Sigma transcript + single raw `ZCPX` v1 ciphertext, `k = 1`, `4.61 MiB` for `vwe_arch_a_praxis_params()`). Enforces `MAX_ZVP2_HEADER_BYTES = 16 MiB`, `MAX_ZVP2_PROOF_BYTES = 16 MiB`, and `MAX_ZVP2_CT_BYTES = 256 MiB`.
- **`ZPXE` v1 (`praxis-ironwood::envelope`)**: Hybrid authenticated envelope combining a UTF-8 JSON manifest (authenticated as AEAD AAD), BLAKE3 keyed XOF stream cipher + constant-time Encrypt-then-MAC for arbitrary-length files, and a trailing `ZCPX` stream encrypting the 256-bit DEK.
- **`ZVWE` v1 (`praxis-ironwood::vwe_swap`)**: Compact binary Cut-and-Choose VWE bundle storing the JSON header (manifest, `Y`, all `(R_i, D_i, ct_blake3_i)` commitments, 64-byte `(r_i, round_seed_i)` openings for `OPEN`, and `d_j` offsets for `CLOSED`) followed by raw `ZCPX` ciphertexts only for `CLOSED` rounds (`92.13 MiB` at `k = 40`).

---

## Workspace Layout & Spec Alignment

| Crate / Module | Responsibility | Formal Spec / Role |
|---|---|---|
| `praxis-core::params` | `CurveId::{Bn254, Bw6761}`, `Params::main_bn254()`, `Params::for_bn254_in_bn254()`, `Params::main_bw6_761()` (`2^46 * 3 \| (q - 1)`), `Params::for_{bn254,bw6_761}_circuit()`, `validate_for_field::<F>()`, `validate_{bn254,bw6_761}()` | `praxis-lean/Praxis/{Params,Constants}.lean` |
| `praxis-core::relation` | Generic Boolean quadratic-gate `Gate<F>`, `Relation<F>`, `pad_to_params_for_field`, `InShape`, `Sat` | `praxis-lean/Praxis/Relation.lean` |
| `praxis-core::qap` | Generic `RowPoints<F>::construct`, `QapData<F>`, `HonestQuotient<F>`, and `O(D log D)` `SparseQap<F>` (coset-factorized `Z_gates(X) = P_delta(X^U)`, `O(N)` factorial `Z0'`, coset & Mixed-Bluestein FFTs, 2-piece CRT, `O(D)` `hk` linear division) | `praxis-lean/Praxis/{Domain,QAP}.lean` |
| `praxis-core::forms` | Generic negacyclic ring `Rq<F> = F[Y]/(Y^d + 1)`, parallel zero-expansion `Blake3FormOracle::{eval_z, eval_lam_batch, sample_forms_for}` (`56.3 MiB` peak RSS at `Params.main`), `phi` | `praxis-lean/Praxis/Forms.lean` |
| `praxis-core::kummer` | Generic Kummer field `KPoly<F> = F[X]/(X^n - c0)`, `sigma`, `kmul`, `Uw`, `Vw`, `lam`, `HonestWeights<F>::compute_streaming` | `praxis-lean/Praxis/Kummer.lean` |
| `praxis-core::grid`, `stack` | Generic grid `Leg`/`Cell` indexing, honest rank-1 `weight<F>`, `w_key`, `honest_tie_scalars<F>` | `praxis-lean/Praxis/{Grid,Stack}.lean` |
| `praxis-core::search` | Generic centered grid sampler, `c_x<F>`, BSGS (`find_t_bsgs`), multi-threaded **Galbraith–Pollard–Ruprai 3-Kangaroo** (in-place `gt_add_assign`, zero-alloc `gt_u64_tag`, `Wild+↔Wild-` collision handling, progressive 3-stage sub-Gaussian `±2σ_t → ±6σ_t → t_bound` windowing via `find_t_auto_windowed`) | `praxis-lean/Praxis/Search.lean` |
| `ark-bn254-metal` | Standalone, zero-C++ pure-Rust (`objc2-metal`) Apple Silicon **Metal GPU** crate for `ark-bn254` (`Fq`/`Fq2` Montgomery batch ops, 10-bit signed Booth `G1`/`G2` fixed-base encode, parallel `Fq12` Pollard's Kangaroo, automatic CPU fallback); re-exported by `praxis-core::gpu` under `--features gpu` | Standalone crates.io-ready GPU backend |
| `praxis-core::groups` | `BilinearGroups`, `ExpGroupsFor<F>` (`ExpGroups`, `ExpGroupsBw6761`), `Bn254Groups` (10-bit Booth, in-place `gt_add_assign`, optional `ark-bn254-metal` GPU dispatch), `Bw6761Groups` (11-bit signed Booth `G1`/`G2` comb tables, `bw6_multi_pairing_affine`) | `praxis-lean/Praxis/Setting.lean` |
| `praxis-core::published`, `wire` | Canonical `ZCPX` v1 (`7.90 GiB` BN254) and `ZCPX` v2 (`103 B` header, `CurveId`, `39.06 GiB` `main_bw6_761`), streaming `encrypt_streaming_{bn254,bw6_761}[_with_coins]` & constant-RAM Pippenger-MSM `decrypt_streaming_{bn254,bw6_761}` (Four-Russians `Bw6SubgroupChecker`) | `praxis-lean/Praxis/Published.lean` |
| `praxis-core::keys`, `enc`, `dec` | `Blake3Kdf`, generic `encrypt_with_coins<B,H,K,R>`, `decrypt<B,H,K>`, and factored `2*K1 + 2*Mq + Wr + 1` `eval_lambda_comb` cross-checked against literal Lean `evalComb` | `praxis-lean/Praxis/{Keys,Enc,Dec}.lean` |
| `praxis-ironwood::types`, `ironwood_crypto`, `poseidon_constants` | Deployed Ironwood Pallas bases (`NullifierK`, `ValueCommitV/R`, `SpendAuthG`, `CommitIvkR`, `NoteCommitR`, Sinsemilla `Q`s), exact `P128Pow5T3` Poseidon, `FullIronwoodActionWitness::satisfies_full_action_spec`, and `zcashd`/`zebra` `ZcashRpcOrchardBundle` JSON roundtrip | `zcash/ironwood/Zcash/Circuits/Action/{Spec,DeriveNullifier,RealBases}.lean`, `Poseidon/Constants.lean` |
| `praxis-ironwood::sinsemilla`, `sinsemilla_generators` | All 1,024 deployed Pallas Sinsemilla generators `S[0..1024]` (`OnceLock` cached), Jacobian `incomplete_add` `⸭` (0 inversions), `CommitIvk`, `NoteCommit`, depth-32 `MerkleCRH` | `zcash/ironwood/Zcash/Circuits/Specs/{Sinsemilla,SinsemillaGenerators}.lean`, `Sinsemilla/Merkle.lean` |
| `praxis-ironwood::compiler`, `bn254_verifier` | Generic `BooleanRelationBuilder<F: PrimeField = Fr>` (`new_for_field()`) + CRT-sound 4×64-bit non-native BN254 `Fq`/`Fq2`/`G1`/`G2` gadgets | `praxis-lean/Praxis/Relation.lean` |
| `praxis-ironwood::k6_curve`, `groth16_pairing`, `groth16_fused`, `groth16_2chain` | Genuine Cocks–Pinch `k = 6` curve `Cp6` (`ScalarField = Fr_BN254`, 511-bit `Fp`, `ark-ec::Pairing` + `ark-groth16`) and BN254 Groth16 verifiers: baseline (`groth16_pairing`), compressed **3×88-bit CRT + `w=4` NAF** (`groth16_fused`, `2,966,182` vars / `15,149` gates), and `groth16_2chain` (`Cp6` `5×112`-bit CRT + native `Fr6` `Params.main` prototype) | Architecture A BN254 verifier |
| `praxis-ironwood::groth16_bls12_377` | Native zero-CRT `BLS12-377` Groth16 optimal Ate pairing verifier in `Relation<Bw6Fr>` (`Fq_BLS12_377 == Fr_BW6_761`), `PublicInputMode::{Pinned, Dynamic}`, `G1`/`G2` subgroup & torsion checks, `1`-gate `< r` canonical public inputs, strict witness assignment, & `ZCPX` v2 WE | Architecture A BW6-761 2-chain verifier |
| `praxis-ironwood::groth16_bridge`, `trustless_circuit` | Outer BN254 Groth16 circuits: `IronwoodActionStatementCircuit`, `TrustlessIronwoodPayCircuit`, and `TrustlessIronwoodSwapCircuit` (in-circuit depth-32 BN254 Poseidon Merkle inclusion + `v_new >= min_price` + block finality + `OnceLock` PK/VK caches) | Outer BN254 SNARK layer |
| `praxis-ironwood::pallas_in_groth16`, `ironwood_in_groth16`, `merkle_folding` | Non-native Pallas `Fp` gadgets in BN254 R1CS (Sparse-MDS `P128Pow5T3` Poseidon, 32×32 Sinsemilla lookup, `CommitIvk`, `NoteCommit`, `DeriveNullifier`, `MerkleCRH`) + **Nova-style blinded-chain NIFS + LegoGroth16 committed-witness slot Decider** (`L ∈ {1, 2, 4}` levels/step) proving full depth-32 Orchard Actions on Apple Silicon | Non-native Pallas-in-BN254 + IVC Folding |
| `praxis-ironwood::rpc`, `kat` | Live zero-dep `zcashd`/`zebra`/Crosslink PoS JSON-RPC 2.0 client (`ZcashRpcClient` + `MockZcashRpcServer`) + canonical Lean 4 differential KAT verifier (`kats/{praxis,ironwood}_lean_kats.json`, `scripts/lean-kats/*.lean`, `.github/workflows/lean-kats.yml`) | Light-client RPC & Formal KATs |
| `praxis-ironwood::arch_a_we` | End-to-end Architecture A streaming BN254 WE (`N = 2,816`, `8.76 MiB`) locked directly to a native-`Fr` `Fr2` pairing-verifier `Relation<Fr>` (zero `MQCommit`, zero shared secret) | Architecture A WE |
| `praxis-ironwood::envelope`, `mq_commit` | Hybrid `ZPXE` BLAKE3 Encrypt-then-MAC AEAD envelope (with manifest AAD) + zero-auxiliary-variable Boolean `MQ` one-way commitment | Hybrid WE layer |
| `praxis-ironwood::usecases`, `secure_apps` | File-based Atomic Swap & Pay-to-Decrypt POCs (`usecases`) plus hardened v2 apps (`secure_apps`) with strict public/private file separation, pinned VK, RPC bundles, serialized Groth16 proofs, and replay/expiry/finality enforcement | Realistic Demo Apps |
| `praxis-ironwood::zk_poce` | Single-ciphertext `zk-PoCE` (`ZVP2` v1 `Blake3V1` `434k` R1CS & `PoseidonV2` `333,957` R1CS, `k = 1`): streaming BLAKE3 RLC + concurrent `G1`/`G2` Pippenger MSM + `10×14`-bit `G2` subgroup RLC + `LegoGroth16` `Comm_slot` + `PRAXIS_CRS_CACHE_DIR` disk CRS cache + constant-RAM streaming `verify_zkpoce_stream_with_curve` + 16-limb Sigma across `PallasSpendAuthCurve` & pure-`ark-ff` `Secp256k1Curve` (33B SEC1 & 64B EVM) | Single-Ciphertext VWE (`ZVP2`) |
| `praxis-ironwood::vwe_swap` | Non-interactive Fiat-Shamir Cut-and-Choose VWE (`ZVWE` v1) with additive Pallas blinding (`R_i + D_i == Y`), fast-fail pre-payment checks, zero-alloc streaming BLAKE3 replay, and closed-round fallback resilience | Cut-and-Choose VWE (`ZVWE`) |
| `praxis-cli` (`zcash-praxis`) | Unified CLI for parameter inspection (`params-info`), benchmarks (`bench`), Ironwood verification, Groth16 compilation (`groth16-{compile,fused}`, `pallas-groth16`), `zkpoce-*`, `bw6-demo` (`groth16-bls12-377`), `vwe-*`, `market-*`, `rpc-{info,sync}`, `swap-*`, `pay-*`, `demo-secure`, and `arch-a-demo` | CLI binary |

---

## Performance & Circuit Evolution (`a7beb3f` → Present)

Tracking verified Apple Silicon (10-core, `--release`) throughput, end-to-end `Params.main` runtimes, and Groth16 verifier circuit size from the initial commit (`a7beb3f`) through the latest optimization, `zk-PoCE`, and `BW6-761` milestones:

```mermaid
xychart-beta
    title "ZCPX Streaming Throughput (arch-a-demo, 8.76 MiB) — MiB/s (Higher is Better)"
    x-axis ["Initial (a7beb3f)", "Parallel Dec (b826234)", "8-bit Comb+LTO (2779b0e)", "10-bit Booth+MSM (ed18978)"]
    y-axis "Throughput (MiB/s)" 0 --> 28
    bar [1.33, 1.33, 7.29, 24.56]
    line [1.06, 3.30, 3.15, 24.04]
```
*(Bars: Streaming Encrypt `MiB/s` — **18.5× faster** · Line: Streaming Decrypt `MiB/s` — **22.7× faster**)*

```mermaid
xychart-beta
    title "Full Params.main (7.90 GiB) Apple Silicon Runtime — Minutes (Lower is Better)"
    x-axis ["Initial (a7beb3f)", "Parallel Dec (cca8e58)", "8-bit Comb+LTO (2779b0e)", "Tier 1-3 CPU (ed18978)", "Live Metal GPU E2E (Latest)"]
    y-axis "Minutes" 0 --> 380
    bar [102, 102, 18.5, 5.5, 2.92]
    line [360, 282, 276, 14.5, 15.81]
```
*(Bars: Encrypt minutes — **34.8× faster**, `2.92 min` live measured @ `46.26 MiB/s` · Line: Total Decrypt incl. 100-bit Kangaroo — **22.8× faster**, `15.81 min` live measured end-to-end)*

```mermaid
xychart-beta
    title "BN254 Groth16 Pairing Verifier — Quadratic Gates (Lower is Better)"
    x-axis ["Baseline (49832fd)", "Fused 4x64 (7456c9f)", "Fused 3x90 (16109b9)", "Compressed 3x88 (Latest)"]
    y-axis "Gates (thousands)" 0 --> 400
    bar [384.5, 25.9, 16.5, 15.1]
```

| Milestone (Commit) | Key Upgrade | `arch-a-demo` Enc / Dec | VWE Verify / Claim | `Params.main` Enc / Dec | Groth16 Verifier |
|---|---|---|---|---|---|
| **1. Initial (`a7beb3f`–`49832fd`)** | Dense/Sparse QAP, baseline pairing verifier, 1-thread decrypt | `1.33` / `~1.06 MiB/s` | — | `~102 min` / `~360 min` | `43.74M` vars · `384,523` gates |
| **2. Fused 4×64 (`7456c9f`)** | Symbolic-limb CRT Groth16 verifier | — | — | — | `~4.03M` vars (`10.9×`) · `~25.9k` gates (`14.9×`) |
| **3. Fused 3×90 (`16109b9`)** | 3×90-bit CRT + native-`Fr` `k=6` prototype | — | — | — | `3.40M` vars (`12.9×`) · `16,517` gates (`23.3×`) |
| **4. Parallel Dec + VWE (`b826234`–`cca8e58`)** | Rayon streaming decrypt (`3.1×`), `ZVWE` v1 | `1.33` / `3.30 MiB/s` | `7.11s` / `1.77s` (`k=6`) | `~102 min` / `~282 min` | `3.40M` vars · `16,517` gates |
| **5. 8-bit Comb + LTO (`2779b0e`)** | 8-bit fixed-base `G1`/`G2` comb tables + thin LTO | `7.29` / `3.15 MiB/s` | `1.27s` / `1.96s` (`k=6`) | `~18.5 min` / `~276 min` | `3.40M` vars · `16,517` gates |
| **6. Tier 1–3 Opts (`ed18978`)** | 10-bit Booth, Pippenger MSM, `O(D log D)` QAP, 0-exp forms (`56.3 MiB`), 2-stage `6σ_t` Kangaroo, Sparse-MDS Poseidon (`-58.3%`) | **`24.56`** / **`24.04 MiB/s`** (**18.5× / 22.7×**) | `0.57s` / `0.23s` (`k=6`) | **`~5.5 min`** / **`~14.5 min`** (**18.5× / 24.8×**) | `3.40M` vars · `16,517` gates (`pallas`: `230k` R1CS, `3.3×`) |
| **7. Mainnet Phases 1–4 (`180cf44`)** | `Cp6` `k=6` curve, Apple Silicon Metal GPU (`--features gpu`), LegoGroth16 folded depth-32 Orchard Action (`7.6ms` vfy), live/mock RPC & Lean 4 KATs | `24.56` / `24.04 MiB/s` (+ Metal GPU backend) | `0.57s` / `0.23s` (`k=6`) | `~5.5 min` / `~14.5 min` | `3.11M` vars · `15,765` gates |
| **8. `3×88` CRT, `zk-PoCE`, `BW6-761` & Live 100-Bit E2E (Latest)** | **3×88-bit CRT + `w=4` NAF** (`groth16_fused`), **`zk-PoCE` (`ZVP2` `Blake3V1` + `PoseidonV2` `334k` R1CS, `10×14`-bit `G2` RLC, disk CRS cache, streaming verifier)**, **`BW6-761` (`ZCPX` v2, 11-bit Booth, `0` CRT `BLS12-377`)**, **GPR 3-Kangaroo**, & **live 7.90 GiB `Params.main` Metal GPU E2E (`prod-e2e`)** | **`29.32`–`46.26`** (GPU) / `24.56` (CPU) / **`24.18 MiB/s`** dec | **`ZVP2` `0.61s` / `0.22s`** (`4.61 MiB`, `k=1`, `6.26s` lock) | **`2.92 min`** (live GPU!) / **`15.81 min`** (live dec+Kangaroo!) | **BN254 `2.97M` vars · `15,149` gates** (`25.4×` fewer); **BW6-761 `1.39M` vars · `3,688` gates (`0` CRT)** |

---

## Verified Benchmarks & Circuit Metrics

The following table reports the original benchmarks on a 10-core Apple M1 Max with Metal, release builds (`lto = "thin"`, `codegen-units = 1`), parallel arkworks and BLAKE3, 10-bit signed Booth `G1`/`G2` comb tables, Pippenger MSM, streaming forms, and `SparseQap`.

| Component / Benchmark | Measured Metric |
|---|---|
| `Params::main_bn254()` (`params-info`) | `N = 391,693`, `gates_max = 1,694`, `U = 2,048`, `D = 3,861,007`, `418` pairings/sector, `7.90 GiB` `ZCPX` v1 (`8,483,999,110 B`) |
| `Params::for_bn254_in_bn254()` (`params-info`) | `N = 2,966,182`, `gates_max = 15,149`, `U = 256`, `D = 6,844,328`, `59.64 GiB` `ZCPX` v1 — validated & fits compressed `groth16_fused` |
| `Params::main_bw6_761()` (`params-info --curve bw6-761`) | `N = 800,000`, `gates_max = 2,420`, `U = 512`, `D = 2,039,042`, `n = 6,144`, `c0 = 15`, `2^46 * 3 \| (q - 1)`, `39.06 GiB` `ZCPX` v2 (`G1/G2 = 96 B`) |
| `bls12_377_groth16_params` (`BW6-761`, `Pinned L=1`) | `N = 1,400,000`, `gates_max = 3,740`, `U = 64`, `D = 1,639,362`, `68.28 GiB` `ZCPX` v2 (`73,318,744,807 B`) |
| `Params::main_bn254()` Forms & `SparseQap` | Streaming `eval_z` **`5.87s`**, `eval_lam_batch(3)` **`5.48s`** (**`56.3 MiB` peak RSS**, down from `57.8 GiB`); `SparseQap::new` **`4.89s`**, `honest_quot` **`12.13s`** |
| Groth16 Pairing Verifier — Baseline (`groth16_pairing`) | `43,737,432` Boolean vars, `384,523` gates (`4.25s` compile) |
| Groth16 Pairing Verifier — Compressed 3×88-bit Fused CRT (`groth16_fused`) | **`2,966,182` Boolean vars (`14.7×` fewer)**, **`15,149` gates (`25.4×` fewer**, `1.50s` compile, `max 132 prod/gate`, `w=4` NAF + `2T+Q` affine + `G2` subgroup check) |
| `BLS12-377` Groth16 on `BW6-761` (`bw6-demo --json`) | **Zero CRT overhead**: `Pinned` (`1,390,882` vars, `3,688` gates, `1.58s` compile, `12.0ms` prove+verify); `Dynamic` (`1,847,932` vars, `5,025` gates, `2.32s` compile, `88.2ms` prove+verify); compact `ZCPX` v2 `2.78 MiB` (11-bit Booth: **`243.8ms`** enc, **`565.3ms`** dec, `3/3` tampers caught) |
| `k = 6` 2-Chain Verifiers (`k6_curve`, `groth16_2chain`) | Genuine Cocks–Pinch `Cp6` (`ScalarField = Fr_BN254`, 511-bit `Fp`, `ark-groth16`): `7.59M` vars / `31,944` gates; native-`Fr` `Fr6` prototype: `279,654` vars / `1,098` gates (**`71.4%` vars / `64.8%` gates of `Params.main`**) |
| Non-Native Pallas `P128Pow5T3` + Sinsemilla in BN254 Groth16 (`pallas-groth16`) | **`230,081`** BN254 R1CS constraints (**-58.3%** via Sparse-MDS + fused row reduction), prove+verify **`5.15s`** (**3.3× faster**), bit-for-bit match with `pasta_curves::pallas` |
| Full Depth-32 Folded Orchard Action (`merkle_folding`, LegoGroth16) | `L = 1` (`32` steps): `fold 16.2s`, wrap `301.2s`, **`verify 7.60ms`**, `8,285 B` proof (`5.23M` wrap constraints); `L = 2`: `5,213 B` (`8.5ms` vfy); `L = 4`: `3,677 B` (`7.0ms` vfy) |
| Apple Silicon Metal GPU Backend (`--features gpu`) | Live Metal compute shaders (`Fq`/`Fq2` Montgomery, 10-bit Booth `G1`/`G2` encode, parallel `Fq12` Kangaroo) wired end-to-end into `zcash-praxis --features gpu` (`29.32 MiB/s` live `arch-a-demo` encrypt on Apple M1 Max, **22.0×** vs initial; `276/276` `praxis-core` GPU tests) |
| Single-Ciphertext `zk-PoCE` (`zkpoce-demo --rounds 40 [--kdf poseidon] --json`) | **`4.61 MiB` `ZVP2`** vs. `92.13 MiB` `ZVWE` (`k=40`) — **`19.99×` smaller wire**, `Blake3V1` (`434,073` R1CS, `6.53s` lock) / **`PoseidonV2` (`333,957` R1CS, `-100k` constraints, `6.26s` lock)**, pre-pay verify **`608.9ms` (`2.46×` faster!)**, claim **`219.7ms`**, `PRAXIS_CRS_CACHE_DIR` disk CRS cache + constant-RAM streaming verifier, **`4/4` seller cheats caught** (Pallas in demo; Pallas & Secp256k1/EVM in `zkpoce-{lock,verify,claim}`) |
| Architecture A Streaming BN254 WE (`arch-a-demo`, `N = 2,816`) | `8.76 MiB` (`ZPXE`+`ZCPX`), encrypt **`298.7ms` (`29.32 MiB/s` Metal GPU)** / `356.7ms` (`24.56 MiB/s` CPU), parallel MSM decrypt **`362.2ms` (`24.18 MiB/s`)** |
| Parallel Streaming `ZCPX` (`bench`, `N = 256`, `0.86 MiB`) | Encrypt **`94.3ms` (`9.08 MiB/s`)**, parallel decrypt **`274.6ms` (`3.12 MiB/s`)**; BN254 `GT` **`544k ops/s`/core** (`~5.44M ops/s` on 10 cores); GPR 3-Kangaroo `|t| <= 150k` in **`2.07ms`** |
| Hardened v2 Demo Apps (`demo-secure`) | App 1 Swap (`0.85 MiB`): **`1.36s`** (**4/4 attacks rejected**); App 2 Marketplace (`Hardened`, `0.98 MiB`): **`830ms`** (**5/5 attacks rejected**, pinned VK + finality enforcement) |
| Cut-and-Choose VWE (`vwe-demo --rounds 6`, `13.82 MiB` `ZVWE`) | Create **`1.67s`**, buyer **pre-pay verify** **`572ms`** (0-alloc streaming BLAKE3 replay, **4/4 seller cheats caught**), post-pay claim **`226ms` (8.0× faster!, `s · SpendAuthG == Y`)** |

### BN254 benchmark memory and profiling

`prod-e2e` accepts independent `--encrypt-memory` and `--decrypt-memory` presets. The CPU comb tables use about 9 MiB (`low`), 31 MiB (`medium`) or 104 MiB (`high`, the default). Large batches build these tables on demand. Each preset stays cached until process exit. Library callers can choose a smaller preset from the first call with the `_with_memory` encryption functions. The decryption search uses no table by default (`low`), up to 1 GiB (`medium`) or up to 4 GiB (`high`). These amounts cover the tables alone.

Use `--profile` for phase timings and `--hash-ct` to compare ciphertexts. The second command reuses the first ciphertext to measure decryption separately.

```sh
cargo run --release --bin zcash-praxis -- prod-e2e --tier medium --compact --ct-dir target/praxis-ct --hash-ct --profile
cargo run --release --bin zcash-praxis -- prod-e2e --tier medium --compact --ct-dir target/praxis-ct --reuse-ct --decrypt-memory medium --profile
```

### Optional BN254 GPU backends

On macOS use `--features gpu` for Metal. On other platforms use `--features cuda` for NVIDIA with the CUDA driver and NVRTC available at runtime. For example, run `cargo run --release -p praxis-cli --features cuda -- prod-e2e --tier small --compact --hash-ct`. The terminal report names the initialized backend. Individual operations can still fall back to CPU.

For AMD on Linux use `--features hip` with ROCm's `libamdhip64` and `libhiprtc`. HIP shares the kernels with CUDA. A HIP-only build omits the NVIDIA `cudarc` bindings. If both features are enabled, HIP takes precedence. The same test and debug variables apply. Use `PRAXIS_REQUIRE_CUDA=1 cargo test --release -p ark-bn254-metal --features hip` to require a working AMD device.

CUDA and HIP also encode large `--koshelev` (ZCPX v5) batches on the device. G1 triples stay within their row or section. The final one or two points use standard compression. If a device batch fails, the writer retries that batch on the CPU. To check a run, use `--profile --hash-ct`. Both backends report device work under `enc.cuda_comb_g1` and `enc.cuda_comb_g2`. Short rows can stay on the CPU.

During BN254 decryption, CUDA and HIP combine partial sums for long rows before transferring them to the CPU. The ZCPX v5 decoder also recovers sixth roots without a separate batch inversion. The CPU retries rejected rows. With `--profile`, `dec.fold.device` includes transfers and final host additions and can overlap other decryption work.

During large BN254 sparse QAP setup, CUDA and HIP can reduce the gate rows and evaluate the gate polynomial at the column and rho points. Each step falls back to the CPU independently. With `--profile`, `setup.qap.z0_gate` and `setup.qap.columns` include their device time. The nested `setup.qap.device_eval` count shows how many of the two batches ran on the GPU. For repeated operations with the same domain and relation, keep the resulting `SparsePublicParams` and pass it by reference.

Set `PRAXIS_DISABLE_GPU=1` to compare against the CPU path or `PRAXIS_CUDA_DEBUG=1` to diagnose initialization. On a GPU runner use `PRAXIS_REQUIRE_CUDA=1 cargo test --release -p ark-bn254-metal --features cuda` to fail device tests if the backend cannot initialize.

### Live Measured Production 100-Bit End-to-End Results (`prod-e2e --features gpu`)

Measured **end-to-end on disk** on an Apple M1 Max laptop (10 CPU cores + 32-core Metal GPU, `cargo run --release --features gpu --bin zcash-praxis -- prod-e2e --tier <small|medium|main>`) at full **100-bit Praxis security** (`n = 4608, K1 = 192, K2 = 12, g = 1,736,375,024,658,487`), streaming real `ZCPX` v1 ciphertexts to disk and recovering the exact 256-bit secret via constant-RAM streaming decrypt + live 100-bit Metal GPU Kangaroo:

#### Single Ciphertext at 100-Bit Praxis Security (Live Measured on M1 Max + Server/GPU Projections)

| Regime | Wire Size (`ZCPX` v1) | **Live Measured: Apple M1 Max (`--features gpu`)** | 64-Core Server (est.) | Single RTX 4090 / H100 (est.) |
|---|---|---|---|---|
| **Tier 1: Small Circuit (`N = 256`, `gates_max = 33`, `U = 32`)** | **`31.18 MiB`** | Setup: `0.01s` · Enc: **`0.93s` (`33.49 MiB/s`)** · Dec + 100-bit Kangaroo: **`89.87s` (`1.50 min`)** — **EXACT 256-BIT SECRET** | Enc: **< 0.2s** · Dec + Kangaroo: **~8s** | Enc: **< 0.2s** · Dec + Kangaroo: **~1–2s** |
| **Tier 2: Medium Circuit (`N = 2,816`, Arch A `Fr2` Pairing Verifier)** | **`83.76 MiB`** | Setup: `0.01s` · Enc: **`2.09s` (`40.17 MiB/s`)** · Dec + 100-bit Kangaroo: **`59.14s` (`0.99 min`, `2.89×` faster via `±2σ_t` Stage 0!)** — **EXACT 256-BIT SECRET** | Enc: **~0.5s** · Dec + Kangaroo: **~11s** | Enc: **< 0.5s** · Dec + Kangaroo: **~2–5s** |
| **Tier 3: Full `Params::main_bn254()` (`N = 391,693`, `gates_max = 1,694`, `U = 2,048`, Native `Fr6` Groth16 Verifier)** | **`7.90 GiB`** (`8,090.97 MiB`, `151.5M G1 + 56.8M G2`) | Setup: **`6.48s`** · Enc: **`174.91s` (`2.92 min`, `46.26 MiB/s`, `34.8×` vs initial!)** · Dec + 100-bit Kangaroo: **`948.74s` (`15.81 min`, `8.53 MiB/s`)** — **EXACT 256-BIT SECRET** | Enc: **~52s** · Dec + Kangaroo: **~1.9 min** | Enc: **~15–40s** · Dec + Kangaroo: **~30–60s** |

*(The 836 factored BN254 pairings themselves take `< 0.1s` on 10 cores, and `SparseQap::honest_quot` + streaming `HonestWeights` take `18s` total in `56.3 MiB` forms RSS; Stage-1 `[-6σ_t, +6σ_t]` Kangaroo succeeds with probability `> 1 - 10⁻⁵` and falls back to full `[-t_bound, +t_bound]` for 100% worst-case completeness.)*

#### Compact ciphertexts

The main benchmark's 391,693-variable parameter set assigns 21,536 ciphertext bytes to each witness column. Its native Fr6 fixture uses 279,654 variables. The reciprocal layout brings this to 182,118 by checking a square and a line multiplication together. The compact reciprocal layout reuses the slope in each of the 64 rounds and checks the public result directly in the last round. This removes another 18,288 variables and leaves 163,830 variables across 642 gates.

| Circuit and encoding | Original bytes | Compact bytes | How checked |
| --- | ---: | ---: | --- |
| Main Fr6 benchmark, original circuit, BN254 v3 | 8,483,999,110 | 6,071,127,206 | Converted on disk, whole-file digest matched direct v3 encryption |
| Main Fr6 benchmark, reciprocal circuit, BN254 v3 | 8,483,999,110 | 3,970,591,910 | Written to disk and decrypted |
| Main Fr6 benchmark, compact reciprocal circuit, BN254 v3 | 8,483,999,110 | 3,576,741,542 | Written to disk and decrypted |
| Fr2 fixture padded to the same full main parameters, BN254 v3 | 8,483,999,110 | 108,670,246 | Written to disk and decrypted |
| Genuine BN254 Groth16 verifier, reciprocal circuit at `Params::for_bn254_in_bn254()`, v3 | 64,041,553,830 | 50,736,720,710 | Exact wire length for the compiled circuit |
| Genuine BN254 Groth16 verifier, compact reciprocal circuit at `Params::for_bn254_in_bn254()`, v3 | 64,041,553,830 | 39,909,841,286 | Exact wire length for the compiled circuit |
| Genuine BLS12-377 Groth16 verifier, compact reciprocal circuit, one pinned input, circuit-sized BW6-761 v2 | 73,318,744,807 | 56,746,356,871 | Exact wire length for the compiled circuit |
| Same BLS12-377 verifier, one dynamic input | 97,188,584,071 | 80,616,196,135 | Exact wire length for the compiled circuit |
| Same BLS12-377 verifier, one pinned input, BW6-761 v4 | 73,318,744,807 | 56,269,303,111 | Exact wire length for the compiled circuit |
| Same BLS12-377 verifier, one dynamic input, BW6-761 v4 | 97,188,584,071 | 80,187,590,695 | Exact wire length for the compiled circuit |

Both reciprocal Fr6 layouts and the padded Fr2 fixture recovered the original 32-byte message. The 3.97 GB Fr6 run took 201 s to encrypt and 564 s to decrypt on an Apple M1 Pro. Converting the original Fr6 file took 14.9 s on the local SSD, including the destination sync. Its BLAKE3 digest matched direct v3 encryption with the same coins and seed. The Fr6 fixture exercises synthetic Miller-loop arithmetic. The Groth16 rows use real proofs and exact serialization counts. The BW6-761 rows use smaller circuit capacities and derived search bounds with the original curve, Kummer grid and Module-SIS ring. Security estimates for the resized BW6-761 profiles need independent review.

The v3 writer chooses the layout entirely from the public relation. With the same encryption coins, its body is the corresponding v1 body with unused suffixes removed from L1, L2, GY, R1 and R2. A ciphertext distinguisher for this projection would also distinguish the original ciphertexts. A relation using its last available column has the full v1 length. The v3 reader checks the entire witness and sets unused trailing bits to zero before computing the QAP and decryption scalars. The format applies to raw ciphertexts. Bundles with proofs or hashes over serialized v1 bytes require their own format support. The v4 writer projects the BW6-761 v2 body the same way. The circuit-sized BLS12-377 profiles keep 9,118 spare columns with one pinned input and 8,192 with one dynamic input, which v4 omits.

Use `wire_byte_len_bn254_compact` to calculate a size from the public relation. Use `encrypt_streaming_bn254_compact` and `decrypt_streaming_bn254_compact` for fresh streams. The BW6-761 equivalents are `wire_byte_len_bw6_761_compact`, `encrypt_streaming_bw6_761_compact` and `decrypt_streaming_bw6_761_compact`. `transcode_bn254_v1_to_compact` converts an existing raw v1 stream given its original public relation. Circuit changes require fresh encryption with the matching witness layout. Use `--inverse-miller` for the original reciprocal layout or `--compact-miller` for the smaller one. On BLS12-377, the smaller layout checks the final subfield condition directly on the reciprocal value, saving 4,524 witness bits. On BN254, it divides the proof's Miller-loop lines by `x_A` and the `delta` lines by `-λ·y_P`. These factors lie in `Fq2`, which the final exponentiation removes, so each pair of lines stores 6 coordinates instead of 10. The layout starts the loop from the precomputed `2B`, derives the NAF digit factors from that first step and stores no `c⁻¹`. It checks each of the 11 NAF additions and the last two line pairs against two products at once instead of storing one of them. Together this saves 502,734 witness bits and 2,368 gates.

```sh
cargo run --release --bin zcash-praxis -- prod-e2e --tier main --compact --compact-miller --json
cargo run --release --bin zcash-praxis -- prod-e2e --tier padded-fr2 --compact --json
cargo run --release --bin zcash-praxis -- groth16-fused --inverse-miller
cargo run --release --bin zcash-praxis -- bw6-demo --mode pinned --compact-miller --json
```

Setup checks gate cosets by comparing their `U`-th powers. During encryption, QAP evaluation batch-inverts only the denominators for columns and used gate entries. On the reciprocal Fr6 fixture, peak additional heap allocation fell from 413 MB to 42 MB during row construction and from 272 MB to 38 MB during evaluation. The complete precomputed QAP and all evaluations matched the original digests.

Decryption also uses FFTs for dense Kummer, tie and cross polynomials. Median times for that coefficient stage over three alternating release runs with eight Rayon threads on an M1 Pro were 10.33 s to 82 ms for BN254 and 31.49 s to 109 ms for BW6-761. The benchmark checks the full coefficient output against upstream digests. Complete decryption also includes witness evaluation, streaming point operations and the discrete-log search.

```sh
RAYON_NUM_THREADS=8 cargo test --release -p praxis-core --test decryption_coefficients -- --ignored --nocapture
```

#### Cut-and-Choose (`ZVWE`) vs. Implemented Single-Ciphertext `zk-PoCE` (`ZVP2`)

Cut-and-Choose scales encryption by `k_total`, pre-payment verification by `k_open = k_total / 2`, and wire size by `k_closed = k_total / 2`, while post-payment decryption remains **1×** (decrypting only the first honest closed ciphertext). By contrast, our implemented **single-ciphertext `zk-PoCE` (`ZVP2` v1, `k = 1`)** eliminates Cut-and-Choose wire/compute replication:

| VWE Configuration | Soundness | Small Circuit (`N = 256`, 100-bit Praxis) | Medium / Arch A (`N = 2,816`) | Full `Params::main_bn254()` (`N = 391,693`) |
|---|---|---|---|---|
| **`ZVWE` `k = 10`** (5 open / 5 closed, e.g. with slashing bond) | `1 / 252` (~8 bits) | Wire: **97 MiB** · 10-core: Enc **~8s**, Verify **~4s**, Dec **~1.4 min** | `23.0 MiB` (`vwe_arch_a_praxis_params`) | Wire: **39.5 GiB** · 10-core: **~55 min** enc · 64-core: **~8.7 min** enc |
| **`ZVWE` `k = 40`** (20 open / 20 closed, standalone) | `< 2⁻³⁷` (`7.3×10⁻¹²`) | Wire: **388 MiB** · 10-core: Enc **~32s**, Verify **~16s**, Dec **~1.4 min** | `92.13 MiB` (`12.56s` lock / `4.06s` vfy) | Wire: **158 GiB** · 10-core: **~3.7 hr** enc · 64-core: **~35 min** enc |
| **`ZVWE` `k = 80`** (40 open / 40 closed, high security) | `< 2⁻⁷⁶` | Wire: **776 MiB** · 10-core: Enc **~64s**, Verify **~32s** · 64-core: **~10s** | `184.3 MiB` | Wire: **316 GiB** (superseded by `zk-PoCE`) |
| **`ZVP2` `zk-PoCE` (`k = 1`, implemented for `N = 2,816`)** | **`225`-bit RLC + `128`-bit Sigma/Groth16** | *(Target: ~19.4 MiB + Groth16 proof)* | **`4.61 MiB`** (**`19.99×` smaller vs `k=40`**, `6.56s` lock / `0.61s` vfy) | Future scaling beyond `MAX_ZVP2_CT_BYTES = 256 MiB` (`~7.90 GiB` streaming `ZVP2`) |

**Key takeaway:** With 10-bit signed Booth comb tables, coalesced streaming I/O, Pippenger MSM decrypt, zero-expansion streaming forms (`56.3 MiB` RSS), `O(D log D)` `SparseQap`, and 2-stage sub-Gaussian **GPR 3-Kangaroo**, **100-bit small-circuit Praxis (`N = 256`, `19.4 MiB`) encrypts in ~0.8 seconds** on a laptop CPU, and our **single-ciphertext `zk-PoCE` (`ZVP2` v1, `k = 1`)** collapses `k = 40` Cut-and-Choose wire size by **`19.99×`** (`4.61 MiB` vs. `92.13 MiB`, verifying in **`611.8ms`** with `225`-bit RLC + `128`-bit Sigma/LegoGroth16 soundness on Pallas and Secp256k1/EVM). Full `Params::main_bn254()` (`7.90 GiB`) encrypts in **~5.5 min** and decrypts in **~12.0 min** on a 10-core laptop CPU (**~52s** enc / **~1.9 min** dec on 64 cores), while **`BW6-761` (`ZCPX` v2)** adds a ~128-bit outer curve with **zero-CRT** native `BLS12-377` Groth16 verification (`3,688` gates in `Pinned` mode).

---

## Quickstart & CLI Reference

### Run the test suite

```bash
# Default workspace release suite
cargo test --workspace --release

# Include the 7.90 GiB Params::main_bn254() smoke test and coefficient benchmark
cargo test --workspace --release -- --include-ignored

# Include the Apple Silicon Metal GPU tests
cargo test --workspace --features gpu --release
```

Global RPC options (accepted before `<COMMAND>`, and per-subcommand on `rpc-info`, `rpc-sync`, `market-buy`, `market-settle`):
`[--rpc-url <URL>] [--rpc-user <USER>] [--rpc-pass <PASS>] [--min-confirmations <N>]`

### 1. Single-Ciphertext `zk-PoCE` (`zkpoce-*`, `ZVP2` v1, `k = 1`)

Buyer verifies **before paying** (via `225`-bit BLAKE3 RLC + parallel Pippenger MSM + `LegoGroth16` `Comm_slot` + 16-limb cross-group Sigma) that decrypting a single `ZVP2` ciphertext unlocks `Y = s · G` on **Pallas (`SpendAuthG`)** or **Secp256k1** (33B SEC1 & 64B EVM):

```bash
# Benchmark ZVP2 (k=1) vs. ZVWE (k=40) + 4 live seller-cheat checks (supports --json)
cargo run --release --bin zcash-praxis -- zkpoce-demo --rounds 40 --json

# 3-step file-based single-ciphertext workflow (Pallas or Secp256k1/EVM):
zcash-praxis zkpoce-lock   --out swap.zvp2 --out-witness wit.json --out-key key.json \
  --adaptor-curve secp256k1 --json
zcash-praxis zkpoce-verify --in swap.zvp2 --adaptor-curve secp256k1 --json   # Buyer BEFORE paying!
zcash-praxis zkpoce-claim  --in swap.zvp2 --witness wit.json --json           # Buyer AFTER paying!
```

### 2. BW6-761 / `BLS12-377` Native 2-Chain (`bw6-demo`, `groth16-bls12-377`)

Proves real `BLS12-377` Groth16 (`L = 1`), compiles a **zero-CRT** native `Fr_BW6_761` `Relation`, strictly assigns the witness, checks 3/3 tampers, and runs a `ZCPX` v2 streaming WE roundtrip (`Pinned` or `Dynamic` public inputs):

```bash
cargo run --release --bin zcash-praxis -- bw6-demo --mode pinned --json
cargo run --release --bin zcash-praxis -- groth16-bls12-377 --mode dynamic --out bw6.zcpx --json
```

### 3. Cut-and-Choose Verifiable Witness Encryption (`vwe-*`, `ZVWE` v1)

Transparent CRS-free alternative where the buyer verifies **before paying** via deterministic cut-and-choose replay:

```bash
# End-to-end interactive demo (pre-payment verification + 4 live seller-cheat tests + trustless claim)
cargo run --release --bin zcash-praxis -- vwe-demo --rounds 6

# Or run the 3-step file-based VWE workflow (increase --rounds e.g. 40 for < 2^-37 cheat bound):
zcash-praxis vwe-lock   --out swap.zvwe --out-witness wit.json --out-key key.json --rounds 10
zcash-praxis vwe-verify --in swap.zvwe                               # Buyer runs BEFORE paying!
zcash-praxis vwe-claim  --in swap.zvwe --witness wit.json            # Buyer runs AFTER paying!
```

### 4. Hardened v2 Demo Apps & 4-File Marketplace (`demo-secure`, `market-*`)

Strict public/private file separation, `zcashd`/`zebra` RPC Orchard bundle validation, serialized BN254 Groth16 proofs, and replay/expiry/finality protection:

```bash
# End-to-end hardened demo of both apps + 9 live adversarial attack tests
cargo run --release --bin zcash-praxis -- demo-secure

# 4-file hardened marketplace workflow:
# 1. Seller publishes PUBLIC listing.zcpxe (zero secrets inside!) & keeps merchant_secret.json private
zcash-praxis market-list --in dataset.bin --price 50000000 --out-listing listing.zcpxe \
  --out-secret merchant_secret.json --hardened

# 2. Buyer inspects ONLY public listing.zcpxe, pays 0.75 ZEC, and emits ZK proof (zero spending keys!)
zcash-praxis market-buy --listing listing.zcpxe --amount 75000000 \
  --out-proof buyer_proof.json --out-block block.json

# 3. Stateless settlement verifier validates Groth16 + RPC bundle + finalized block -> issues unlock.json
zcash-praxis market-settle --secret merchant_secret.json --proof buyer_proof.json \
  --block block.json --out-unlock unlock.json

# 4. Buyer decrypts listing.zcpxe via parallel BN254 Praxis WE (v_new >= min_price + AEAD manifest AAD)
zcash-praxis market-open --listing listing.zcpxe --amount 75000000 \
  --unlock unlock.json --out unlocked.bin
```

### 5. RPC / Light-Client Integration (`rpc-info`, `rpc-sync`)

Query `zcashd` / `zebra` / Crosslink PoS JSON-RPC 2.0 endpoints and export finalized block snapshots or Orchard/Ironwood action bundles:

```bash
zcash-praxis rpc-info --rpc-url http://127.0.0.1:8232 --rpc-user user --rpc-pass pass --json
zcash-praxis rpc-sync --rpc-url http://127.0.0.1:8232 --min-confirmations 6 \
  --txid <64_HEX> --out-snapshot block.json --out-bundle bundle.json --json
```

### 6. Direct File-Based Swap & Pay-to-Decrypt POCs (`swap-*`, `pay-*`, `demo-usecases`)

```bash
cargo run --release --bin zcash-praxis -- demo-usecases

# Atomic Swap (lock any file to a Zcash Ironwood note spend):
zcash-praxis swap-setup --out-lock lock.json --out-witness witness.json
zcash-praxis swap-lock  --lock lock.json --in secret.txt --out swap.zcpxe
zcash-praxis swap-claim --in swap.zcpxe --witness witness.json --out recovered.txt

# Pay-to-Decrypt (encrypt to minimum price without knowing exact buyer payment):
zcash-praxis pay-lock    --in dataset.bin --price 50000000 --out listing.zcpxe --out-merchant merchant.json
zcash-praxis pay-buy     --merchant merchant.json --amount 75000000 --out-receipt receipt.json
zcash-praxis pay-decrypt --in listing.zcpxe --receipt receipt.json --out unlocked.bin
```

### 7. Core Verification, Compilation & Benchmark Commands

```bash
cargo run --release --bin zcash-praxis -- params-info [--curve <all|bn254|bw6-761>] [--json] # Validate BN254 (7.90 GiB) & BW6-761 (39.06 GiB)
cargo run --release --bin zcash-praxis -- ironwood-verify   # Verify full NU6.3 Ironwood ActionSpec & cross-addr rule
cargo run --release --bin zcash-praxis -- groth16-compile   # Full unfused BN254 Groth16 pairing verifier -> Relation
cargo run --release --bin zcash-praxis -- groth16-fused     # Trustless Pay/Swap Groth16 + unfused vs. 3x88-bit vs. 2-chain
cargo run --release --bin zcash-praxis -- pallas-groth16    # Non-native Pallas Poseidon + Sinsemilla in BN254 Groth16 + RPC JSON
cargo run --release --bin zcash-praxis -- arch-a-demo       # End-to-end Architecture A Fr2 pairing-verifier WE (8.76 MiB)
cargo run --release --bin zcash-praxis -- bench             # Streaming ZCPX throughput, GT ops/s & GPR 3-Kangaroo benchmark
cargo run --release --features gpu --bin zcash-praxis -- prod-e2e --tier all # Live 100-bit production E2E ladder (31 MiB, 84 MiB, 7.90 GiB Params.main)
cargo run --release --bin zcash-praxis -- demo-we           # Small streaming BN254 Praxis WE roundtrip
```

---

## Next Steps for Mainnet Deployment

1. **Scale `zk-PoCE` (`ZVP2`) Beyond 256 MiB to Full `Params::main_bn254()`:** Extend `zk_poce.rs` (currently bounded to `vwe_arch_a_praxis_params()` and `MAX_ZVP2_CT_BYTES = 256 MiB`) to stream `7.90 GiB` `Params::main_bn254()` ciphertexts (`N = 391,693`) with out-of-core `ZVP2` serialization and a production `LegoGroth16` `Comm_slot` setup.
2. **Eagen Divisor-Witness Compression, Ironwood-in-BLS12-377 Outer SNARK & BW6-761 GPU Acceleration:**
   - Further shrink BN254 `groth16_fused.rs` (`2.97M` vars / `15,149` gates) via Eagen's divisor-witness pairing check (`~800k–1.0M` vars) while keeping BN254's `praxis-lean` alignment, Metal GPU speed, and EVM EIP-196/197 precompile interop.
   - Implement full Ironwood/Orchard outer SNARK circuits in `BLS12-377` R1CS and add Apple Silicon Metal / CUDA GPU kernels for `BW6-761` (`ZCPX` v2 `G1`/`G2`/`GT` & Four-Russians subgroup checking) to pair end-to-end with `groth16_bls12_377.rs`.
3. **MPC Trusted Setup & External Security Audit:** Replace locally cached dev Groth16 / LegoGroth16 proving keys with an MPC ceremony (or transparent SRS) and perform an external cryptographic audit of the NIFS + LegoGroth16 Decider, `ZVP2` `zk-PoCE`, `groth16_bls12_377`, and Praxis `ZCPX` v1/v2 wire protocols.
4. **Live `zebrad`/`zcashd` Crosslink Testnet & CI `elan` Verification:** Run `zcash-praxis --rpc-url ...` against a synced Crosslink testnet node and trigger `.github/workflows/lean-kats.yml` on GitHub Actions to cross-check live `elan` KATs from `psivesely/praxis-lean` and `zcash/ironwood`.
