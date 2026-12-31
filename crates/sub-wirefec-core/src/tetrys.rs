//! Zero-allocation elastic sliding-window Tetrys encoder (`RFC 9407` style).

use crate::error::FecError;
use crate::gf256::{gf256_mul_add_slice, gf_mul};

/// Fixed-capacity zero-alloc Tetrys sliding-window encoder.
///
/// `W` is the maximum elastic coding window width (`1 <= W <= 256`).
/// `T` is the maximum payload symbol size in bytes.
pub struct TetrysEncoder<const W: usize, const T: usize> {
    seqs: [u32; W],
    active: [bool; W],
    symbols: [[u8; T]; W],
    symbol_len: usize,
    next_seq: u32,
    head: usize,
    count: usize,
    repair_counter: u64,
}

impl<const W: usize, const T: usize> TetrysEncoder<W, T> {
    /// Construct a new empty encoder for symbols of length `symbol_len <= T`.
    pub fn new(symbol_len: usize) -> Result<Self, FecError> {
        if W == 0 || W > 256 || symbol_len == 0 || symbol_len > T {
            return Err(FecError::InvalidArgument);
        }
        Ok(Self {
            seqs: [0; W],
            active: [false; W],
            symbols: [[0; T]; W],
            symbol_len,
            next_seq: 0,
            head: 0,
            count: 0,
            repair_counter: 1,
        })
    }

    /// Number of unacknowledged symbols currently in the elastic window.
    #[inline]
    pub const fn window_len(&self) -> usize {
        self.count
    }

    /// Next sequence number to be assigned on [`Self::push_source`].
    #[inline]
    pub const fn next_seq(&self) -> u32 {
        self.next_seq
    }

    /// Push a systematic source symbol into the elastic window and return its sequence number.
    pub fn push_source(&mut self, symbol: &[u8]) -> Result<u32, FecError> {
        if symbol.len() != self.symbol_len {
            return Err(FecError::InvalidArgument);
        }
        if self.count == W {
            return Err(FecError::WindowFull);
        }
        let slot = (self.head + self.count) % W;
        let seq = self.next_seq;
        self.seqs[slot] = seq;
        self.active[slot] = true;
        self.symbols[slot][..self.symbol_len].copy_from_slice(symbol);
        self.count += 1;
        self.next_seq = self.next_seq.wrapping_add(1);
        Ok(seq)
    }

    /// Emit one coded repair symbol over the current elastic window using a deterministic seed.
    ///
    /// Returns `(first_seq, active_window_len, seed, written_bytes)`.
    pub fn emit_repair_seeded(
        &mut self,
        seed: u64,
        out_symbol: &mut [u8],
    ) -> Result<(u32, usize, u64), FecError> {
        if self.count == 0 {
            return Err(FecError::WindowFull);
        }
        if out_symbol.len() < self.symbol_len {
            return Err(FecError::OutputTooSmall);
        }
        let use_seed = if seed == 0 {
            let s = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(self.repair_counter);
            self.repair_counter = self.repair_counter.wrapping_add(1);
            s
        } else {
            seed
        };
        let out = &mut out_symbol[..self.symbol_len];
        out.fill(0);

        let first_seq = self.seqs[self.head];
        let mut rng = use_seed;
        for i in 0..self.count {
            let slot = (self.head + i) % W;
            let coeff = nonzero_coeff(&mut rng);
            if self.active[slot] {
                gf256_mul_add_slice(out, coeff, &self.symbols[slot][..self.symbol_len]);
            }
        }
        Ok((first_seq, self.count, use_seed))
    }

    /// Apply a receiver `FEEDBACK_ACK` (`acked_seq` inclusive contiguous, plus LSB-first bitmap
    /// for `seq > acked_seq`) and evict acknowledged symbols from the elastic window.
    pub fn apply_feedback_ack(&mut self, acked_seq: u32, bitmap: &[u8]) {
        // First mark any symbols confirmed via the bitmap.
        for i in 0..self.count {
            let slot = (self.head + i) % W;
            let seq = self.seqs[slot];
            let delta = seq.wrapping_sub(acked_seq);
            if seq <= acked_seq || delta > (i32::MAX as u32) {
                self.active[slot] = false;
            } else {
                let bit_idx = (delta - 1) as usize;
                let byte_idx = bit_idx >> 3;
                if byte_idx < bitmap.len() && ((bitmap[byte_idx] >> (bit_idx & 7)) & 1) != 0 {
                    self.active[slot] = false;
                }
            }
        }
        // Slide head past all contiguous inactive (acknowledged) symbols.
        while self.count > 0 && !self.active[self.head] {
            self.head = (self.head + 1) % W;
            self.count -= 1;
        }
    }

    /// Generate explicit `GF(2^8)` coefficients matching a `seed` and `window_len`.
    pub fn expand_seed_coeffs(seed: u64, out_coeffs: &mut [u8]) {
        let mut rng = seed;
        for slot in out_coeffs.iter_mut() {
            *slot = nonzero_coeff(&mut rng);
        }
    }

    /// Helper combining explicit `coeffs` and `src_symbols` for verifying parity.
    pub fn combine_explicit(
        coeffs: &[u8],
        symbols: &[&[u8]],
        out: &mut [u8],
    ) -> Result<(), FecError> {
        if coeffs.len() != symbols.len() {
            return Err(FecError::InvalidArgument);
        }
        out.fill(0);
        for (&c, sym) in coeffs.iter().zip(symbols.iter()) {
            if sym.len() < out.len() {
                return Err(FecError::InvalidArgument);
            }
            if c != 0 {
                for (d, &s) in out.iter_mut().zip(sym.iter()) {
                    *d ^= gf_mul(c, s);
                }
            }
        }
        Ok(())
    }
}

/// Deterministic nonzero `GF(2^8)` coefficient generator from SplitMix64.
#[inline]
pub fn nonzero_coeff(state: &mut u64) -> u8 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let byte = (z & 0xFF) as u8;
    if byte == 0 {
        1
    } else {
        byte
    }
}
