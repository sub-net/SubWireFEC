//! Zero-allocation sliding-window RLNC decoder with early-eviction window management.
//!
//! Uses an upper-triangular banded pivot table `[W][W]` over `GF(2^8)` with immediate
//! back-substitution when a pivot row becomes purely diagonal, so completed packets are
//! emitted in order and evicted immediately without wasting elimination work.

use crate::error::FecError;
use crate::gf256::{gf256_mul_add_slice, gf256_mul_slice, gf_inv};
use crate::tetrys::nonzero_coeff;

/// Fixed-capacity zero-alloc SW-RLNC decoder.
pub struct SwRlncDecoder<const W: usize, const T: usize> {
    active: [bool; W],
    coeffs: [[u8; W]; W],
    data: [[u8; T]; W],
    symbol_len: usize,
    /// Lowest sequence number still inside the active decoding window.
    pub base_seq: u32,
    /// Number of symbols evicted before full recovery due to window advancement.
    pub evicted_unsolved: u64,
    /// Number of symbols delivered in order.
    pub delivered_count: u64,
    initialized: bool,
}

impl<const W: usize, const T: usize> SwRlncDecoder<W, T> {
    /// Construct a new empty decoder for symbols of length `symbol_len <= T`.
    pub fn new(symbol_len: usize) -> Result<Self, FecError> {
        if W == 0 || W > 256 || symbol_len == 0 || symbol_len > T {
            return Err(FecError::InvalidArgument);
        }
        Ok(Self {
            active: [false; W],
            coeffs: [[0; W]; W],
            data: [[0; T]; W],
            symbol_len,
            base_seq: 0,
            evicted_unsolved: 0,
            delivered_count: 0,
            initialized: false,
        })
    }

    /// Active pivot rank inside the current decoding window.
    pub fn active_rank(&self) -> usize {
        self.active.iter().filter(|&&a| a).count()
    }

    /// Push a systematic source symbol at sequence number `seq`.
    pub fn push_source(&mut self, seq: u32, symbol: &[u8]) -> Result<(), FecError> {
        if symbol.len() != self.symbol_len {
            return Err(FecError::InvalidArgument);
        }
        if !self.initialized {
            self.base_seq = seq;
            self.initialized = true;
        }
        if seq < self.base_seq {
            return Ok(());
        }
        self.ensure_fits(seq);
        let col = (seq - self.base_seq) as usize;
        let mut row_c = [0u8; W];
        row_c[col] = 1;
        let mut row_d = [0u8; T];
        row_d[..self.symbol_len].copy_from_slice(symbol);
        self.insert_equation(row_c, row_d);
        Ok(())
    }

    /// Push a seeded repair symbol covering `[first_seq .. first_seq + window_len)`.
    pub fn push_repair_seeded(
        &mut self,
        first_seq: u32,
        window_len: usize,
        seed: u64,
        symbol: &[u8],
    ) -> Result<(), FecError> {
        if window_len == 0 || window_len > W || symbol.len() != self.symbol_len {
            return Err(FecError::InvalidArgument);
        }
        if !self.initialized {
            self.base_seq = first_seq;
            self.initialized = true;
        }
        let max_seq = first_seq.wrapping_add((window_len - 1) as u32);
        if max_seq < self.base_seq {
            return Ok(());
        }
        self.ensure_fits(max_seq);
        // Packets that reference symbols evicted strictly before base_seq cannot safely enter.
        if first_seq < self.base_seq {
            return Ok(());
        }
        let mut row_c = [0u8; W];
        let mut rng = seed;
        for i in 0..window_len {
            let seq = first_seq.wrapping_add(i as u32);
            let coeff = nonzero_coeff(&mut rng);
            let col = (seq - self.base_seq) as usize;
            row_c[col] ^= coeff;
        }
        let mut row_d = [0u8; T];
        row_d[..self.symbol_len].copy_from_slice(symbol);
        self.insert_equation(row_c, row_d);
        Ok(())
    }

    /// Pop the next completely solved in-order symbol at `base_seq`, if ready,
    /// immediately evicting its row and sliding the window left.
    pub fn pop_in_order(&mut self, out_symbol: &mut [u8]) -> Option<u32> {
        if !self.initialized || !self.active[0] || out_symbol.len() < self.symbol_len {
            return None;
        }
        // Check that pivot row 0 has zero coupling to columns 1..W.
        if self.coeffs[0][1..W].iter().any(|&c| c != 0) {
            return None;
        }
        let seq = self.base_seq;
        out_symbol[..self.symbol_len].copy_from_slice(&self.data[0][..self.symbol_len]);
        self.slide_left();
        self.delivered_count += 1;
        Some(seq)
    }

    /// Build a `FEEDBACK_ACK` state (`acked_seq` = `base_seq.wrapping_sub(1)`, LSB-first bitmap
    /// marking already-solved symbols at `seq >= base_seq`).
    pub fn build_feedback_ack(&self, out_bitmap: &mut [u8]) -> (u32, usize) {
        let acked_seq = self.base_seq.wrapping_sub(1);
        let bytes = W.div_ceil(8).min(out_bitmap.len());
        out_bitmap[..bytes].fill(0);
        for r in 0..W {
            if self.active[r] && self.coeffs[r][r + 1..W].iter().all(|&c| c == 0) {
                let byte_idx = r >> 3;
                if byte_idx < bytes {
                    out_bitmap[byte_idx] |= 1u8 << (r & 7);
                }
            }
        }
        (acked_seq, bytes)
    }

    fn ensure_fits(&mut self, seq: u32) {
        while seq >= self.base_seq.wrapping_add(W as u32) {
            let solved = self.active[0] && self.coeffs[0][1..W].iter().all(|&c| c == 0);
            if !solved {
                self.evicted_unsolved += 1;
            }
            self.slide_left();
        }
    }

    fn slide_left(&mut self) {
        for r in 0..(W - 1) {
            self.active[r] = self.active[r + 1];
            for c in 0..(W - 1) {
                self.coeffs[r][c] = self.coeffs[r + 1][c + 1];
            }
            self.coeffs[r][W - 1] = 0;
            let (left, right) = self.data.split_at_mut(r + 1);
            left[r][..self.symbol_len].copy_from_slice(&right[0][..self.symbol_len]);
        }
        self.active[W - 1] = false;
        self.coeffs[W - 1].fill(0);
        self.data[W - 1][..self.symbol_len].fill(0);
        self.base_seq = self.base_seq.wrapping_add(1);
    }

    fn insert_equation(&mut self, mut eq_c: [u8; W], mut eq_d: [u8; T]) {
        for p in 0..W {
            let lead = eq_c[p];
            if lead == 0 {
                continue;
            }
            if self.active[p] {
                for c in p..W {
                    let pv = self.coeffs[p][c];
                    if pv != 0 {
                        eq_c[c] ^= crate::gf256::gf_mul(lead, pv);
                    }
                }
                gf256_mul_add_slice(
                    &mut eq_d[..self.symbol_len],
                    lead,
                    &self.data[p][..self.symbol_len],
                );
            } else {
                // Normalize row so pivot equals 1.
                let inv = gf_inv(lead);
                if inv != 1 {
                    for slot in &mut eq_c[p..W] {
                        *slot = crate::gf256::gf_mul(*slot, inv);
                    }
                    let mut tmp = [0u8; T];
                    gf256_mul_slice(&mut tmp[..self.symbol_len], inv, &eq_d[..self.symbol_len]);
                    eq_d[..self.symbol_len].copy_from_slice(&tmp[..self.symbol_len]);
                }
                self.active[p] = true;
                self.coeffs[p] = eq_c;
                self.data[p][..self.symbol_len].copy_from_slice(&eq_d[..self.symbol_len]);

                // Back-substitute into earlier rows so completed left-edge symbols unlock immediately.
                self.back_substitute_from(p);
                return;
            }
        }
    }

    fn back_substitute_from(&mut self, start_p: usize) {
        let mut p = start_p;
        loop {
            let mut eliminated_any = false;
            for q in (0..p).rev() {
                if !self.active[q] {
                    continue;
                }
                let factor = self.coeffs[q][p];
                if factor == 0 {
                    continue;
                }
                let mut pivot_row = [0u8; W];
                pivot_row.copy_from_slice(&self.coeffs[p]);
                let mut pivot_data = [0u8; T];
                pivot_data[..self.symbol_len].copy_from_slice(&self.data[p][..self.symbol_len]);

                for c in p..W {
                    if pivot_row[c] != 0 {
                        self.coeffs[q][c] ^= crate::gf256::gf_mul(factor, pivot_row[c]);
                    }
                }
                gf256_mul_add_slice(
                    &mut self.data[q][..self.symbol_len],
                    factor,
                    &pivot_data[..self.symbol_len],
                );
                if self.coeffs[q][q + 1..W].iter().all(|&v| v == 0) {
                    eliminated_any = true;
                    p = q;
                }
            }
            if !eliminated_any {
                break;
            }
        }
    }
}
