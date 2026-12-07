//! Zero-dependency **Solana Alpenglow (SIMD-0326)** JSON-RPC 2.0 client and deterministic
//! local mock server (`std::net::TcpStream` / `TcpListener` HTTP/1.1).
//!
//! Fetches epoch validator sets, Votor **BLS12-381 aggregate finality certificates**, and
//! finalized slot transfer inclusion proofs, verifying the genuine BLS12-381 optimal Ate
//! pairing `e(agg_pk, H_G2(msg)) == e(G1, agg_sig)` before producing an
//! [`AlpenglowFinalityWitness`].

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ark_bn254::Fr;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use serde::{Deserialize, Serialize};

use crate::bls12_381::{
    Bls12_381G1Affine, Bls12_381G2Affine, bls12_381_aggregate_pks, bls12_381_aggregate_sigs,
    bls12_381_keygen_from_seed, bls12_381_sign, bls12_381_verify_aggregate,
};
use crate::mq_commit::{fr_from_hex, fr_to_hex};
use crate::solana_alpenglow::{
    ALPENGLOW_COMMITTEE_SIZE, ALPENGLOW_MERKLE_DEPTH, AlpenglowEpochValset,
    AlpenglowFinalityStatement, AlpenglowFinalityWitness, AlpenglowQuorumMode, AlpenglowValidator,
    solana_merkle_root, solana_transfer_leaf,
};

pub const ALPENGLOW_VOTOR_DOMAIN: &[u8] = b"solana-alpenglow-votor-notarize/v1";

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let s = s.strip_prefix("0x").unwrap_or(s);
    if !s.len().is_multiple_of(2) {
        return Err("odd hex length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        let byte =
            u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| format!("invalid hex at {i}: {e}"))?;
        out.push(byte);
    }
    Ok(out)
}

/// Serialize a BLS12-381 `G1Affine` point to compressed hex (48 bytes).
pub fn bls_g1_to_hex(pt: &Bls12_381G1Affine) -> Result<String, String> {
    let mut buf = Vec::new();
    pt.serialize_compressed(&mut buf)
        .map_err(|e| format!("BLS12-381 G1 serialize failed: {e}"))?;
    Ok(encode_hex(&buf))
}

/// Deserialize a compressed BLS12-381 `G1Affine` point from hex (validating subgroup).
pub fn bls_g1_from_hex(s: &str) -> Result<Bls12_381G1Affine, String> {
    let bytes = decode_hex(s)?;
    Bls12_381G1Affine::deserialize_compressed(&bytes[..])
        .map_err(|e| format!("BLS12-381 G1 deserialize failed: {e}"))
}

/// Serialize a BLS12-381 `G2Affine` point to compressed hex (96 bytes).
pub fn bls_g2_to_hex(pt: &Bls12_381G2Affine) -> Result<String, String> {
    let mut buf = Vec::new();
    pt.serialize_compressed(&mut buf)
        .map_err(|e| format!("BLS12-381 G2 serialize failed: {e}"))?;
    Ok(encode_hex(&buf))
}

/// Deserialize a compressed BLS12-381 `G2Affine` point from hex (validating subgroup).
pub fn bls_g2_from_hex(s: &str) -> Result<Bls12_381G2Affine, String> {
    let bytes = decode_hex(s)?;
    Bls12_381G2Affine::deserialize_compressed(&bytes[..])
        .map_err(|e| format!("BLS12-381 G2 deserialize failed: {e}"))
}

/// Canonical Votor vote message signed by validators in BLS12-381 `G2`.
pub fn votor_vote_message(
    epoch: u64,
    slot: u64,
    bank_hash: Fr,
    mode: AlpenglowQuorumMode,
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(8 + 8 + 32 + 1);
    msg.extend_from_slice(&epoch.to_le_bytes());
    msg.extend_from_slice(&slot.to_le_bytes());
    let bh = bank_hash.into_bigint();
    let bh_bytes = ark_ff::BigInteger::to_bytes_le(&bh);
    msg.extend_from_slice(&bh_bytes);
    msg.push(mode as u8);
    msg
}

/// Wire JSON representation of an Alpenglow Votor BLS12-381 finality certificate + transfer proof.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AlpenglowRpcCertificateBundle {
    pub epoch: u64,
    pub slot: u64,
    pub quorum_mode: AlpenglowQuorumMode,
    pub validator_bls_pks_hex: Vec<String>,
    pub validator_stakes: Vec<u64>,
    pub signer_bits: Vec<bool>,
    pub agg_sig_g2_hex: String,
    pub bank_hash_hex: String,
    pub transfer_amount: u64,
    pub tx_sig_digest_hex: String,
    pub merkle_siblings_hex: Vec<String>,
    pub merkle_index: u8,
}

impl AlpenglowRpcCertificateBundle {
    /// Construct a genuine BLS12-381-signed Alpenglow Votor certificate bundle for `statement`.
    pub fn generate_signed_sample(
        epoch: u64,
        slot: u64,
        quorum_mode: AlpenglowQuorumMode,
        alice_sol_addr: [u8; 32],
        mint: [u8; 32],
        transfer_amount: u64,
    ) -> Result<(AlpenglowEpochValset, Self), String> {
        let stakes: [u64; ALPENGLOW_COMMITTEE_SIZE] = [20, 18, 15, 14, 12, 9, 7, 5];
        let signer_bits: [bool; ALPENGLOW_COMMITTEE_SIZE] = match quorum_mode {
            AlpenglowQuorumMode::FastPath80 => [true, true, true, true, true, true, false, false],
            AlpenglowQuorumMode::Fallback60 => [true, true, true, true, false, false, false, false],
        };

        let tx_sig_digest = *blake3::hash(b"zcash-praxis/alpenglow-rpc-tx-sig/v1").as_bytes();
        let merkle_siblings: [Fr; ALPENGLOW_MERKLE_DEPTH] = std::array::from_fn(|i| {
            let mut h = blake3::Hasher::new();
            h.update(b"zcash-praxis/alpenglow-rpc-sib/v1");
            h.update(&(i as u64).to_le_bytes());
            Fr::from_le_bytes_mod_order(h.finalize().as_bytes())
        });
        let merkle_index: u8 = 0b0101_0011;
        let leaf = solana_transfer_leaf(
            &alice_sol_addr,
            &mint,
            transfer_amount,
            slot,
            &tx_sig_digest,
        );
        let bank_hash = solana_merkle_root(leaf, &merkle_siblings, merkle_index);

        let vote_msg = votor_vote_message(epoch, slot, bank_hash, quorum_mode);
        let mut validator_bls_pks_hex = Vec::with_capacity(ALPENGLOW_COMMITTEE_SIZE);
        let mut active_sigs = Vec::new();
        let mut validators_vec = Vec::with_capacity(ALPENGLOW_COMMITTEE_SIZE);

        for i in 0..ALPENGLOW_COMMITTEE_SIZE {
            let mut seed = Vec::with_capacity(16);
            seed.extend_from_slice(&epoch.to_le_bytes());
            seed.extend_from_slice(&(i as u64).to_le_bytes());
            let (sk, pk) = bls12_381_keygen_from_seed(&seed);
            let pk_hex = bls_g1_to_hex(&pk)?;
            let pk_digest = *blake3::hash(pk_hex.as_bytes()).as_bytes();
            validator_bls_pks_hex.push(pk_hex);
            validators_vec.push(AlpenglowValidator {
                bls_pubkey_digest: pk_digest,
                stake: stakes[i],
            });
            if signer_bits[i] {
                active_sigs.push(bls12_381_sign(sk, ALPENGLOW_VOTOR_DOMAIN, &vote_msg));
            }
        }

        let agg_sig = bls12_381_aggregate_sigs(&active_sigs);
        let validators: [AlpenglowValidator; ALPENGLOW_COMMITTEE_SIZE] = validators_vec
            .try_into()
            .map_err(|_| "validator array size mismatch".to_string())?;
        let valset = AlpenglowEpochValset { epoch, validators };

        let bundle = Self {
            epoch,
            slot,
            quorum_mode,
            validator_bls_pks_hex,
            validator_stakes: stakes.to_vec(),
            signer_bits: signer_bits.to_vec(),
            agg_sig_g2_hex: bls_g2_to_hex(&agg_sig)?,
            bank_hash_hex: fr_to_hex(&bank_hash),
            transfer_amount,
            tx_sig_digest_hex: encode_hex(&tx_sig_digest),
            merkle_siblings_hex: merkle_siblings.iter().map(fr_to_hex).collect(),
            merkle_index,
        };
        Ok((valset, bundle))
    }

    /// Cryptographically verify the genuine **BLS12-381 optimal Ate pairing**, stake quorum,
    /// and Merkle root, returning a validated [`AlpenglowFinalityWitness`] ready for Groth16 proving.
    pub fn verify_bls12_381_and_build_witness(
        &self,
        statement: &AlpenglowFinalityStatement,
    ) -> Result<AlpenglowFinalityWitness, String> {
        if self.validator_bls_pks_hex.len() != ALPENGLOW_COMMITTEE_SIZE
            || self.validator_stakes.len() != ALPENGLOW_COMMITTEE_SIZE
            || self.signer_bits.len() != ALPENGLOW_COMMITTEE_SIZE
        {
            return Err("unexpected Alpenglow committee size in RPC bundle".into());
        }
        if self.merkle_siblings_hex.len() != ALPENGLOW_MERKLE_DEPTH {
            return Err("unexpected Merkle sibling depth in RPC bundle".into());
        }

        let bank_hash = fr_from_hex(&self.bank_hash_hex)?;
        let agg_sig = bls_g2_from_hex(&self.agg_sig_g2_hex)?;

        let mut active_pks = Vec::new();
        let mut validators_vec = Vec::with_capacity(ALPENGLOW_COMMITTEE_SIZE);
        let mut total_stake: u64 = 0;
        let mut signed_stake: u64 = 0;

        for i in 0..ALPENGLOW_COMMITTEE_SIZE {
            let pk = bls_g1_from_hex(&self.validator_bls_pks_hex[i])?;
            let stake = self.validator_stakes[i];
            total_stake = total_stake.saturating_add(stake);
            if self.signer_bits[i] {
                signed_stake = signed_stake.saturating_add(stake);
                active_pks.push(pk);
            }
            let pk_digest = *blake3::hash(self.validator_bls_pks_hex[i].as_bytes()).as_bytes();
            validators_vec.push(AlpenglowValidator {
                bls_pubkey_digest: pk_digest,
                stake,
            });
        }

        if signed_stake.saturating_mul(5)
            < total_stake.saturating_mul(self.quorum_mode.numerator_over_5())
        {
            return Err(format!(
                "Alpenglow RPC certificate failed Votor quorum ({signed_stake}/{total_stake})"
            ));
        }

        let agg_pk = bls12_381_aggregate_pks(&active_pks);
        let vote_msg = votor_vote_message(self.epoch, self.slot, bank_hash, self.quorum_mode);
        if !bls12_381_verify_aggregate(agg_pk, agg_sig, ALPENGLOW_VOTOR_DOMAIN, &vote_msg) {
            return Err("Alpenglow BLS12-381 aggregate pairing verification failed".into());
        }

        let tx_bytes = decode_hex(&self.tx_sig_digest_hex)?;
        let tx_sig_digest: [u8; 32] = tx_bytes
            .try_into()
            .map_err(|_| "tx_sig_digest must be 32 bytes".to_string())?;
        let mut siblings = [Fr::from(0u64); ALPENGLOW_MERKLE_DEPTH];
        for (i, h) in self.merkle_siblings_hex.iter().enumerate() {
            siblings[i] = fr_from_hex(h)?;
        }
        let recomputed_bh = solana_merkle_root(
            solana_transfer_leaf(
                &statement.alice_sol_addr,
                &statement.mint,
                self.transfer_amount,
                self.slot,
                &tx_sig_digest,
            ),
            &siblings,
            self.merkle_index,
        );
        if recomputed_bh != bank_hash {
            return Err("Solana transfer Merkle root does not match certified bank_hash".into());
        }

        let validators: [AlpenglowValidator; ALPENGLOW_COMMITTEE_SIZE] = validators_vec
            .try_into()
            .map_err(|_| "validator array size mismatch".to_string())?;
        let valset = AlpenglowEpochValset {
            epoch: self.epoch,
            validators,
        };
        if fr_to_hex(&valset.valset_root()) != statement.epoch_valset_root_hex {
            return Err("RPC validator set root does not match statement epoch_valset_root".into());
        }

        let signer_bits: [bool; ALPENGLOW_COMMITTEE_SIZE] = self
            .signer_bits
            .clone()
            .try_into()
            .map_err(|_| "signer_bits size mismatch".to_string())?;
        let agg_sig_digest = *blake3::hash(self.agg_sig_g2_hex.as_bytes()).as_bytes();

        Ok(AlpenglowFinalityWitness {
            statement: statement.clone(),
            valset,
            signer_bits,
            quorum_mode: self.quorum_mode,
            slot: self.slot,
            transfer_amount: self.transfer_amount,
            tx_sig_digest,
            merkle_siblings: siblings,
            merkle_index: self.merkle_index,
            agg_sig_digest,
        })
    }
}

/// Zero-dependency HTTP/1.1 JSON-RPC 2.0 client for Solana Alpenglow finality certificates.
#[derive(Clone, Debug)]
pub struct SolanaAlpenglowRpcClient {
    host_port: String,
    path: String,
    timeout: Duration,
}

impl SolanaAlpenglowRpcClient {
    pub fn new(url: &str) -> Result<Self, String> {
        let rest = url.strip_prefix("http://").ok_or_else(|| {
            format!("only plaintext http:// supported in zero-dep RPC client: {url}")
        })?;
        let (host_port, path) = match rest.find('/') {
            Some(idx) => (rest[..idx].to_string(), rest[idx..].to_string()),
            None => (rest.to_string(), "/".to_string()),
        };
        Ok(Self {
            host_port,
            path,
            timeout: Duration::from_secs(10),
        })
    }

    pub fn fetch_finality_certificate(
        &self,
        slot: u64,
    ) -> Result<AlpenglowRpcCertificateBundle, String> {
        let req_body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getAlpenglowFinalityCertificate",
            "params": [slot]
        })
        .to_string();

        let mut stream = TcpStream::connect(&self.host_port)
            .map_err(|e| format!("Alpenglow RPC connect failed: {e}"))?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let http_req = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.path,
            self.host_port,
            req_body.len(),
            req_body
        );
        stream
            .write_all(http_req.as_bytes())
            .map_err(|e| format!("Alpenglow RPC write failed: {e}"))?;

        let mut resp = String::new();
        stream
            .read_to_string(&mut resp)
            .map_err(|e| format!("Alpenglow RPC read failed: {e}"))?;
        let (_, body) = resp
            .split_once("\r\n\r\n")
            .ok_or_else(|| "malformed HTTP response from Alpenglow RPC".to_string())?;
        let v: serde_json::Value =
            serde_json::from_str(body).map_err(|e| format!("RPC JSON parse failed: {e}"))?;
        if let Some(err) = v.get("error") {
            return Err(format!("Alpenglow RPC error: {err}"));
        }
        let result = v
            .get("result")
            .ok_or_else(|| "missing result in Alpenglow RPC response".to_string())?;
        serde_json::from_value(result.clone())
            .map_err(|e| format!("failed to decode AlpenglowRpcCertificateBundle: {e}"))
    }
}

/// Deterministic local mock Solana Alpenglow JSON-RPC 2.0 server for offline CI & E2E tests.
pub struct MockSolanaAlpenglowRpcServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl MockSolanaAlpenglowRpcServer {
    pub fn spawn(cert: AlpenglowRpcCertificateBundle) -> Result<Self, String> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("bind mock Alpenglow RPC failed: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("local_addr failed: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("set_nonblocking failed: {e}"))?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let cert_arc = Arc::new(Mutex::new(cert));

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut reader = BufReader::new(stream.try_clone().unwrap());
                        let mut content_len: usize = 0;
                        let mut line = String::new();
                        while reader.read_line(&mut line).unwrap_or(0) > 0 {
                            if line == "\r\n" || line == "\n" {
                                break;
                            }
                            if let Some(v) =
                                line.to_ascii_lowercase().strip_prefix("content-length:")
                            {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                            line.clear();
                        }
                        let mut body_buf = vec![0u8; content_len];
                        let _ = reader.read_exact(&mut body_buf);
                        let resp_json = {
                            let guard = cert_arc.lock().unwrap();
                            serde_json::json!({
                                "jsonrpc": "2.0",
                                "id": 1,
                                "result": *guard
                            })
                            .to_string()
                        };
                        let http = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            resp_json.len(),
                            resp_json
                        );
                        let _ = stream.write_all(http.as_bytes());
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            stop,
            handle: Some(handle),
        })
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for MockSolanaAlpenglowRpcServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Optional live HTTPS/devnet/mainnet Solana RPC client and `praxis-solana-escrow` transaction
/// builder powered by Agave's modular `solana-rpc-client` 3.1 SDK (`--features solana-rpc`).
#[cfg(feature = "solana-rpc")]
pub mod live_client {
    use solana_commitment_config::CommitmentConfig;
    use solana_instruction::{AccountMeta, Instruction};
    use solana_keypair::Keypair;
    use solana_message::Message;
    use solana_pubkey::Pubkey;
    use solana_rpc_client::rpc_client::RpcClient;
    use solana_signer::Signer;
    use solana_transaction::Transaction;

    /// Seed prefix matching `programs/praxis-solana-escrow/src/lib.rs`.
    pub const ESCROW_SEED: &[u8] = b"praxis-escrow";
    /// Solana System Program ID (`11111111111111111111111111111111`).
    pub const SYSTEM_PROGRAM_ID: Pubkey = Pubkey::new_from_array([0u8; 32]);

    /// Live Solana RPC client targeting mainnet, devnet, or local `solana-test-validator`.
    pub struct SolanaLiveClient {
        rpc: RpcClient,
    }

    impl SolanaLiveClient {
        /// Connect to a Solana JSON-RPC endpoint (HTTP or HTTPS) with `finalized` commitment.
        pub fn connect(rpc_url: impl Into<String>) -> Self {
            Self {
                rpc: RpcClient::new_with_commitment(rpc_url.into(), CommitmentConfig::finalized()),
            }
        }

        /// Query the latest finalized slot.
        pub fn get_finalized_slot(&self) -> Result<u64, String> {
            self.rpc
                .get_slot()
                .map_err(|e| format!("Solana get_slot failed: {e}"))
        }

        /// Query `(epoch, slot_index)` from the cluster.
        pub fn get_epoch_info(&self) -> Result<(u64, u64), String> {
            let info = self
                .rpc
                .get_epoch_info()
                .map_err(|e| format!("Solana get_epoch_info failed: {e}"))?;
            Ok((info.epoch, info.slot_index))
        }

        /// Query an account's lamport balance.
        pub fn get_balance(&self, pubkey: &Pubkey) -> Result<u64, String> {
            self.rpc
                .get_balance(pubkey)
                .map_err(|e| format!("Solana get_balance failed: {e}"))
        }

        /// Fetch raw account data for a `praxis-solana-escrow` PDA.
        pub fn fetch_escrow_account_data(&self, escrow_pda: &Pubkey) -> Result<Vec<u8>, String> {
            self.rpc
                .get_account_data(escrow_pda)
                .map_err(|e| format!("Solana get_account_data failed: {e}"))
        }

        /// Sign, send, and confirm a transaction containing `ixs`, returning the base58 signature.
        pub fn send_and_confirm_instructions(
            &self,
            payer: &Keypair,
            ixs: &[Instruction],
        ) -> Result<String, String> {
            let blockhash = self
                .rpc
                .get_latest_blockhash()
                .map_err(|e| format!("Solana get_latest_blockhash failed: {e}"))?;
            let msg = Message::new(ixs, Some(&payer.pubkey()));
            let tx = Transaction::new(&[payer], msg, blockhash);
            let sig = self
                .rpc
                .send_and_confirm_transaction(&tx)
                .map_err(|e| format!("Solana send_and_confirm_transaction failed: {e}"))?;
            Ok(sig.to_string())
        }
    }

    /// Derive the `praxis-solana-escrow` PDA `(pda, bump)` for `escrow_id`.
    pub fn derive_escrow_pda(program_id: &Pubkey, escrow_id: &[u8; 32]) -> (Pubkey, u8) {
        Pubkey::find_program_address(&[ESCROW_SEED, escrow_id], program_id)
    }

    /// Build the `InitializeEscrow` (tag `0`, 69 bytes) instruction for `praxis-solana-escrow`.
    pub fn build_initialize_escrow_ix(
        program_id: Pubkey,
        alice: Pubkey,
        bob: Pubkey,
        escrow_id: [u8; 32],
        adaptor_eth_addr: [u8; 20],
        amount_lamports: u64,
        t_refund_unix: i64,
    ) -> Instruction {
        let (escrow_pda, _bump) = derive_escrow_pda(&program_id, &escrow_id);
        let mut data = Vec::with_capacity(69);
        data.push(0u8);
        data.extend_from_slice(&escrow_id);
        data.extend_from_slice(&adaptor_eth_addr);
        data.extend_from_slice(&amount_lamports.to_le_bytes());
        data.extend_from_slice(&t_refund_unix.to_le_bytes());
        Instruction {
            program_id,
            accounts: vec![
                AccountMeta::new(alice, true),
                AccountMeta::new_readonly(bob, false),
                AccountMeta::new(escrow_pda, false),
                AccountMeta::new_readonly(SYSTEM_PROGRAM_ID, false),
            ],
            data,
        }
    }

    /// Build the `Claim` (tag `1`, 66 bytes) instruction for `praxis-solana-escrow`.
    pub fn build_claim_escrow_ix(
        program_id: Pubkey,
        bob: Pubkey,
        escrow_id: [u8; 32],
        secp256k1_sig_64: [u8; 64],
        recovery_id: u8,
    ) -> Instruction {
        let (escrow_pda, _bump) = derive_escrow_pda(&program_id, &escrow_id);
        let mut data = Vec::with_capacity(66);
        data.push(1u8);
        data.extend_from_slice(&secp256k1_sig_64);
        data.push(recovery_id);
        Instruction {
            program_id,
            accounts: vec![
                AccountMeta::new(bob, true),
                AccountMeta::new(escrow_pda, false),
            ],
            data,
        }
    }

    /// Build the `Refund` (tag `2`, 1 byte) instruction for `praxis-solana-escrow`.
    pub fn build_refund_escrow_ix(
        program_id: Pubkey,
        alice: Pubkey,
        escrow_id: [u8; 32],
    ) -> Instruction {
        let (escrow_pda, _bump) = derive_escrow_pda(&program_id, &escrow_id);
        Instruction {
            program_id,
            accounts: vec![
                AccountMeta::new(alice, true),
                AccountMeta::new(escrow_pda, false),
            ],
            data: vec![2u8],
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn escrow_pda_and_instruction_layouts_match_bpf_program() {
            let program_id = Pubkey::new_from_array([0x99u8; 32]);
            let alice = Pubkey::new_from_array([0x11u8; 32]);
            let bob = Pubkey::new_from_array([0x22u8; 32]);
            let escrow_id = [0x33u8; 32];
            let eth_addr = [0x44u8; 20];

            let (pda, _bump) = derive_escrow_pda(&program_id, &escrow_id);
            let init_ix = build_initialize_escrow_ix(
                program_id,
                alice,
                bob,
                escrow_id,
                eth_addr,
                500_000_000,
                1_800_000_000,
            );
            assert_eq!(init_ix.data.len(), 69);
            assert_eq!(init_ix.data[0], 0);
            assert_eq!(init_ix.accounts[2].pubkey, pda);

            let claim_ix = build_claim_escrow_ix(program_id, bob, escrow_id, [0xABu8; 64], 1);
            assert_eq!(claim_ix.data.len(), 66);
            assert_eq!(claim_ix.data[0], 1);
            assert_eq!(claim_ix.accounts[1].pubkey, pda);

            let refund_ix = build_refund_escrow_ix(program_id, alice, escrow_id);
            assert_eq!(refund_ix.data, vec![2u8]);
            assert_eq!(refund_ix.accounts[1].pubkey, pda);

            let _client = SolanaLiveClient::connect("https://api.devnet.solana.com");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solana_alpenglow::{
        prove_alpenglow_finality_groth16, verify_alpenglow_finality_groth16,
    };
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn mock_alpenglow_rpc_bls12_381_cert_to_groth16_proof() {
        let alice_sol = [0xAAu8; 32];
        let mint = [0xBBu8; 32];
        let swap_id = [0xCCu8; 32];
        let (valset, cert) = AlpenglowRpcCertificateBundle::generate_signed_sample(
            742,
            320_000_005,
            AlpenglowQuorumMode::FastPath80,
            alice_sol,
            mint,
            500_000_000,
        )
        .expect("generate signed BLS12-381 cert");
        let stmt = AlpenglowFinalityStatement::new(
            &valset,
            alice_sol,
            mint,
            500_000_000,
            320_000_000,
            swap_id,
        );

        let server = MockSolanaAlpenglowRpcServer::spawn(cert.clone()).expect("spawn");
        let client = SolanaAlpenglowRpcClient::new(&server.url()).expect("client");
        let fetched = client
            .fetch_finality_certificate(320_000_005)
            .expect("fetch");

        let wit = fetched
            .verify_bls12_381_and_build_witness(&stmt)
            .expect("BLS12-381 pairing + Merkle verify");
        let mut rng = StdRng::seed_from_u64(0xB151_2381);
        let proof = prove_alpenglow_finality_groth16(&wit, &mut rng).expect("prove");
        assert!(
            verify_alpenglow_finality_groth16(
                &proof,
                stmt.public_input_digest(valset.valset_root())
            )
            .expect("verify")
        );

        // Tampering the BLS12-381 aggregate signature must fail pairing verification
        let mut bad_cert = cert;
        bad_cert.signer_bits[0] = false; // drops validator 0 without updating agg_sig
        assert!(bad_cert.verify_bls12_381_and_build_witness(&stmt).is_err());
    }
}
