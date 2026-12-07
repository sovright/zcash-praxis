//! Minimal native Solana BPF Escrow PDA program for **Zcash ↔ Solana Praxis VWE Swaps (Flow B)**.
//!
//! - **`InitializeEscrow`**: Locks lamports into a PDA derived from `["praxis-escrow", escrow_id]`
//!   binding `(alice, bob, adaptor_eth_addr, t_refund_unix)`.
//! - **`Claim`**: Requires `bob` as signer (preventing Jito/mempool front-running) and verifies a
//!   `Secp256k1` signature over `keccak("zcash-praxis/solana-escrow-claim/v1" || escrow_id || bob)`
//!   via Solana's native `secp256k1_recover` syscall against `adaptor_eth_addr` (derived from
//!   `Y = s · G`, where `s` is decrypted from the Praxis `ZVP2` ciphertext).
//! - **`Refund`**: Allows `alice` to reclaim funds once `Clock::get()?.unix_timestamp >= t_refund_unix`.

#![allow(unexpected_cfgs)]

use solana_program::{
    account_info::{next_account_info, AccountInfo},
    clock::Clock,
    entrypoint,
    entrypoint::ProgramResult,
    keccak,
    msg,
    program::invoke_signed,
    program_error::ProgramError,
    pubkey::Pubkey,
    rent::Rent,
    secp256k1_recover::secp256k1_recover,
    system_instruction,
    sysvar::Sysvar,
};

pub const ESCROW_SEED: &[u8] = b"praxis-escrow";
pub const CLAIM_DOMAIN: &[u8] = b"zcash-praxis/solana-escrow-claim/v1";

pub const STATE_LOCKED: u8 = 1;
pub const STATE_CLAIMED: u8 = 2;
pub const STATE_REFUNDED: u8 = 3;

/// Fixed 134-byte on-chain Escrow PDA layout.
///
/// `[0..32]`   `escrow_id`
/// `[32..64]`  `alice`
/// `[64..96]`  `bob`
/// `[96..116]` `adaptor_eth_addr` (`keccak256(Y_uncompressed_64)[12..32]`)
/// `[116..124]` `amount_lamports` (u64 LE)
/// `[124..132]` `t_refund_unix` (i64 LE)
/// `[132]`     `state` (`1 = Locked, 2 = Claimed, 3 = Refunded`)
/// `[133]`     `bump`
pub const ESCROW_ACCOUNT_LEN: usize = 134;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EscrowAccount {
    pub escrow_id: [u8; 32],
    pub alice: Pubkey,
    pub bob: Pubkey,
    pub adaptor_eth_addr: [u8; 20],
    pub amount_lamports: u64,
    pub t_refund_unix: i64,
    pub state: u8,
    pub bump: u8,
}

impl EscrowAccount {
    pub fn pack(&self, dst: &mut [u8]) -> Result<(), ProgramError> {
        if dst.len() < ESCROW_ACCOUNT_LEN {
            return Err(ProgramError::AccountDataTooSmall);
        }
        dst[0..32].copy_from_slice(&self.escrow_id);
        dst[32..64].copy_from_slice(self.alice.as_ref());
        dst[64..96].copy_from_slice(self.bob.as_ref());
        dst[96..116].copy_from_slice(&self.adaptor_eth_addr);
        dst[116..124].copy_from_slice(&self.amount_lamports.to_le_bytes());
        dst[124..132].copy_from_slice(&self.t_refund_unix.to_le_bytes());
        dst[132] = self.state;
        dst[133] = self.bump;
        Ok(())
    }

    pub fn unpack(src: &[u8]) -> Result<Self, ProgramError> {
        if src.len() < ESCROW_ACCOUNT_LEN {
            return Err(ProgramError::InvalidAccountData);
        }
        let mut escrow_id = [0u8; 32];
        escrow_id.copy_from_slice(&src[0..32]);
        let alice = Pubkey::new_from_array(src[32..64].try_into().unwrap());
        let bob = Pubkey::new_from_array(src[64..96].try_into().unwrap());
        let mut adaptor_eth_addr = [0u8; 20];
        adaptor_eth_addr.copy_from_slice(&src[96..116]);
        let amount_lamports = u64::from_le_bytes(src[116..124].try_into().unwrap());
        let t_refund_unix = i64::from_le_bytes(src[124..132].try_into().unwrap());
        Ok(Self {
            escrow_id,
            alice,
            bob,
            adaptor_eth_addr,
            amount_lamports,
            t_refund_unix,
            state: src[132],
            bump: src[133],
        })
    }
}

entrypoint!(process_instruction);

pub fn process_instruction(
    program_id: &Pubkey,
    accounts: &[AccountInfo],
    instruction_data: &[u8],
) -> ProgramResult {
    let (&tag, rest) = instruction_data
        .split_first()
        .ok_or(ProgramError::InvalidInstructionData)?;
    match tag {
        0 => process_initialize(program_id, accounts, rest),
        1 => process_claim(program_id, accounts, rest),
        2 => process_refund(program_id, accounts),
        _ => Err(ProgramError::InvalidInstructionData),
    }
}

fn process_initialize(
    program_id: &Pubkey,
    accounts: &[AccountInfo],
    data: &[u8],
) -> ProgramResult {
    // Layout: escrow_id(32) || adaptor_eth_addr(20) || amount(8) || t_refund_unix(8) = 68 bytes
    if data.len() != 68 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let mut escrow_id = [0u8; 32];
    escrow_id.copy_from_slice(&data[0..32]);
    let mut adaptor_eth_addr = [0u8; 20];
    adaptor_eth_addr.copy_from_slice(&data[32..52]);
    let amount_lamports = u64::from_le_bytes(data[52..60].try_into().unwrap());
    let t_refund_unix = i64::from_le_bytes(data[60..68].try_into().unwrap());
    if amount_lamports == 0 {
        return Err(ProgramError::InvalidArgument);
    }

    let acc_iter = &mut accounts.iter();
    let alice = next_account_info(acc_iter)?;
    let bob = next_account_info(acc_iter)?;
    let escrow_pda = next_account_info(acc_iter)?;
    let system_program = next_account_info(acc_iter)?;

    if !alice.is_signer {
        return Err(ProgramError::MissingRequiredSignature);
    }
    let (expected_pda, bump) =
        Pubkey::find_program_address(&[ESCROW_SEED, &escrow_id], program_id);
    if expected_pda != *escrow_pda.key {
        return Err(ProgramError::InvalidSeeds);
    }

    let rent = Rent::get()?.minimum_balance(ESCROW_ACCOUNT_LEN);
    let total_lamports = rent
        .checked_add(amount_lamports)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    invoke_signed(
        &system_instruction::create_account(
            alice.key,
            escrow_pda.key,
            total_lamports,
            ESCROW_ACCOUNT_LEN as u64,
            program_id,
        ),
        &[alice.clone(), escrow_pda.clone(), system_program.clone()],
        &[&[ESCROW_SEED, &escrow_id, &[bump]]],
    )?;

    let state = EscrowAccount {
        escrow_id,
        alice: *alice.key,
        bob: *bob.key,
        adaptor_eth_addr,
        amount_lamports,
        t_refund_unix,
        state: STATE_LOCKED,
        bump,
    };
    state.pack(&mut escrow_pda.try_borrow_mut_data()?)?;
    msg!("praxis-solana-escrow: initialized");
    Ok(())
}

fn process_claim(program_id: &Pubkey, accounts: &[AccountInfo], data: &[u8]) -> ProgramResult {
    // Layout: sig(64) || recovery_id(1) = 65 bytes
    if data.len() != 65 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let sig = &data[0..64];
    let recovery_id = data[64];

    let acc_iter = &mut accounts.iter();
    let bob = next_account_info(acc_iter)?;
    let escrow_pda = next_account_info(acc_iter)?;

    if !bob.is_signer || escrow_pda.owner != program_id {
        return Err(ProgramError::MissingRequiredSignature);
    }
    let mut state = EscrowAccount::unpack(&escrow_pda.try_borrow_data()?)?;
    if state.state != STATE_LOCKED {
        return Err(ProgramError::InvalidAccountData);
    }
    if state.bob != *bob.key {
        return Err(ProgramError::IllegalOwner);
    }

    let msg_hash = keccak::hashv(&[CLAIM_DOMAIN, &state.escrow_id, bob.key.as_ref()]);
    let recovered = secp256k1_recover(&msg_hash.0, recovery_id, sig)
        .map_err(|_| ProgramError::InvalidArgument)?;
    let recovered_addr = keccak::hash(&recovered.0);
    if recovered_addr.0[12..32] != state.adaptor_eth_addr {
        return Err(ProgramError::InvalidArgument);
    }

    state.state = STATE_CLAIMED;
    state.pack(&mut escrow_pda.try_borrow_mut_data()?)?;

    **escrow_pda.try_borrow_mut_lamports()? -= state.amount_lamports;
    **bob.try_borrow_mut_lamports()? += state.amount_lamports;
    msg!("praxis-solana-escrow: claimed via secp256k1_recover");
    Ok(())
}

fn process_refund(program_id: &Pubkey, accounts: &[AccountInfo]) -> ProgramResult {
    let acc_iter = &mut accounts.iter();
    let alice = next_account_info(acc_iter)?;
    let escrow_pda = next_account_info(acc_iter)?;

    if !alice.is_signer || escrow_pda.owner != program_id {
        return Err(ProgramError::MissingRequiredSignature);
    }
    let mut state = EscrowAccount::unpack(&escrow_pda.try_borrow_data()?)?;
    if state.state != STATE_LOCKED {
        return Err(ProgramError::InvalidAccountData);
    }
    if state.alice != *alice.key {
        return Err(ProgramError::IllegalOwner);
    }
    let now = Clock::get()?.unix_timestamp;
    if now < state.t_refund_unix {
        return Err(ProgramError::InvalidArgument);
    }

    state.state = STATE_REFUNDED;
    state.pack(&mut escrow_pda.try_borrow_mut_data()?)?;

    **escrow_pda.try_borrow_mut_lamports()? -= state.amount_lamports;
    **alice.try_borrow_mut_lamports()? += state.amount_lamports;
    msg!("praxis-solana-escrow: refunded after T_refund");
    Ok(())
}
