//! Zero-allocation sliding-window RLNC. Pivot rows and columns share a ring.
//! Each pivot is the first nonzero column in sequence order and is zero in
//! every other row. Evicting the oldest column therefore only drops its row.

use crate::error::FecError;
use crate::gf256::{gf256_mul_add_slice, gf_inv, scale};
use crate::{TetrysEncoder, MAX_SYMBOL_BYTES, MAX_WINDOW_SYMBOLS};

pub struct SwRlncDecoder<const W: usize, const T: usize> {
    active: [bool; W],
    coeffs: [[u8; W]; W],
    data: [[u8; T]; W],
    symbol_len: usize,
    head: usize,
    /// Lowest sequence number still inside the active decoding window.
    pub base_seq: u32,
    pub evicted_unsolved: u64,
    pub delivered_count: u64,
}

impl<const W: usize, const T: usize> SwRlncDecoder<W, T> {
    /// Expect sequence zero even if the first packet is lost.
    pub fn new(symbol_len: usize) -> Result<Self, FecError> {
        Self::with_base_seq(symbol_len, 0)
    }

    /// Start at an agreed sequence number. Serial distances must be below 2^31.
    pub fn with_base_seq(symbol_len: usize, base_seq: u32) -> Result<Self, FecError> {
        if W == 0
            || W > MAX_WINDOW_SYMBOLS
            || symbol_len == 0
            || symbol_len > T
            || symbol_len > MAX_SYMBOL_BYTES as usize
        {
            return Err(FecError::InvalidArgument);
        }
        Ok(Self {
            active: [false; W],
            coeffs: [[0; W]; W],
            data: [[0; T]; W],
            symbol_len,
            head: 0,
            base_seq,
            evicted_unsolved: 0,
            delivered_count: 0,
        })
    }

    pub fn active_rank(&self) -> usize {
        self.active.iter().filter(|&&a| a).count()
    }

    pub fn push_source(&mut self, seq: u32, symbol: &[u8]) -> Result<(), FecError> {
        if symbol.len() != self.symbol_len {
            return Err(FecError::InvalidArgument);
        }
        // In-order sources have no preceding dependencies to eliminate.
        if seq == self.base_seq && !self.active[self.head] {
            self.coeffs[self.head].fill(0);
            self.coeffs[self.head][self.head] = 1;
            self.data[self.head][..self.symbol_len].copy_from_slice(symbol);
            self.active[self.head] = true;
            return Ok(());
        }
        self.push_repair_explicit(seq, &[1], symbol)
    }

    /// Seeded repairs always cover a contiguous run without holes.
    pub fn push_repair_seeded(
        &mut self,
        first_seq: u32,
        window_len: usize,
        seed: u64,
        symbol: &[u8],
    ) -> Result<(), FecError> {
        let mut coeffs = [0; W];
        let run = coeffs
            .get_mut(..window_len)
            .ok_or(FecError::InvalidArgument)?;
        TetrysEncoder::<W, T>::expand_seed_coeffs(seed, run);
        self.push_repair_explicit(first_seq, run, symbol)
    }

    /// SWF1 coefficient mode 0. Zero coefficients identify selectively ACKed holes.
    pub fn push_repair_explicit(
        &mut self,
        first_seq: u32,
        coeffs: &[u8],
        symbol: &[u8],
    ) -> Result<(), FecError> {
        if coeffs.is_empty()
            || coeffs.len() > W
            || symbol.len() != self.symbol_len
            || coeffs.iter().all(|&v| v == 0)
        {
            return Err(FecError::InvalidArgument);
        }
        let offset = first_seq.wrapping_sub(self.base_seq);
        if offset > i32::MAX as u32 {
            return Ok(()); // A stale equation can depend on already discarded data.
        }
        let end = offset as usize + coeffs.len();
        if end - 1 > i32::MAX as usize {
            return Err(FecError::OutOfWindow);
        }
        let shift = end.saturating_sub(W);
        self.advance(shift);
        let mut row = [0; W];
        let start = offset as usize - shift;
        for (i, &v) in coeffs.iter().enumerate() {
            row[self.slot(start + i)] = v;
        }
        self.insert_equation(start, row, symbol);
        Ok(())
    }

    pub fn pop_in_order(&mut self, out_symbol: &mut [u8]) -> Option<u32> {
        if !self.solved(self.head) || out_symbol.len() < self.symbol_len {
            return None;
        }
        let seq = self.base_seq;
        out_symbol[..self.symbol_len].copy_from_slice(&self.data[self.head][..self.symbol_len]);
        self.advance(1);
        self.delivered_count += 1;
        Some(seq)
    }

    /// Inclusive cumulative ACK and LSB-first bitmap relative to the next sequence.
    pub fn build_feedback_ack(&self, out_bitmap: &mut [u8]) -> (u32, usize) {
        let bytes = W.div_ceil(8).min(out_bitmap.len());
        out_bitmap[..bytes].fill(0);
        for i in 0..W.min(bytes * 8) {
            if self.solved(self.slot(i)) {
                out_bitmap[i / 8] |= 1 << (i % 8);
            }
        }
        (self.base_seq.wrapping_sub(1), bytes)
    }

    fn slot(&self, offset: usize) -> usize {
        (self.head + offset) % W
    }

    fn solved(&self, p: usize) -> bool {
        self.active[p]
            && self.coeffs[p][..p]
                .iter()
                .chain(&self.coeffs[p][p + 1..])
                .all(|&v| v == 0)
    }

    fn advance(&mut self, count: usize) {
        // Even a jump across millions of missing packets visits at most W slots.
        let mut unsolved = count;
        for i in 0..count.min(W) {
            let p = self.slot(i);
            unsolved -= self.solved(p) as usize;
            self.active[p] = false;
        }
        self.evicted_unsolved += unsolved as u64;
        self.head = self.slot(count);
        self.base_seq = self.base_seq.wrapping_add(count as u32);
    }

    fn insert_equation(&mut self, start: usize, mut row: [u8; W], symbol: &[u8]) {
        let mut buf = [0; T];
        let rhs = &mut buf[..self.symbol_len];
        rhs.copy_from_slice(symbol);
        let mut pivot = None;
        // A free column does not end reduction. Later known pivots must also cancel.
        for i in start..W {
            let p = self.slot(i);
            let factor = row[p];
            if factor == 0 {
                continue;
            }
            if self.active[p] {
                gf256_mul_add_slice(&mut row, factor, &self.coeffs[p]);
                gf256_mul_add_slice(rhs, factor, &self.data[p]);
            } else if pivot.is_none() {
                pivot = Some((i, p));
            }
        }
        let Some((offset, p)) = pivot else { return };
        let inv = gf_inv(row[p]);
        scale(&mut row, inv);
        scale(rhs, inv);
        for i in 0..offset {
            let q = self.slot(i);
            let factor = self.coeffs[q][p];
            if self.active[q] && factor != 0 {
                gf256_mul_add_slice(&mut self.coeffs[q], factor, &row);
                gf256_mul_add_slice(&mut self.data[q][..self.symbol_len], factor, rhs);
            }
        }
        self.active[p] = true;
        self.coeffs[p] = row;
        self.data[p][..self.symbol_len].copy_from_slice(rhs);
    }
}
