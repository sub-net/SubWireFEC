//! Systematic dense GF(256) fountain code using seeded repair rows.
//! The SWF1 RaptorQ mode has no RFC 6330 precoding or interoperability.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::FecError;
use crate::format::{MAX_BLOCK_BYTES, MAX_BLOCK_SYMBOLS, MAX_SYMBOL_BYTES};
use crate::gf256::{gf256_mul_add_slice, gf256_mul_slice, gf_inv, gf_mul};

/// Systematic fountain encoder producing arbitrary repair symbols on demand.
pub struct RaptorQEncoder {
    source: Vec<Vec<u8>>,
    pub k: usize,
    pub symbol_len: usize,
}

impl RaptorQEncoder {
    /// Build a fountain encoder from a contiguous source block split into `symbol_len` symbols.
    pub fn new(block: &[u8], symbol_len: usize) -> Result<Self, FecError> {
        if block.is_empty()
            || symbol_len == 0
            || symbol_len > MAX_SYMBOL_BYTES as usize
            || block.len() > MAX_BLOCK_BYTES
        {
            return Err(FecError::InvalidArgument);
        }
        let k = block.len().div_ceil(symbol_len);
        if k > MAX_BLOCK_SYMBOLS as usize || k * symbol_len > MAX_BLOCK_BYTES {
            return Err(FecError::LimitExceeded);
        }
        let mut source = Vec::with_capacity(k);
        for i in 0..k {
            let start = i * symbol_len;
            let end = (start + symbol_len).min(block.len());
            let mut sym = vec![0u8; symbol_len];
            sym[..end - start].copy_from_slice(&block[start..end]);
            source.push(sym);
        }
        Ok(Self {
            source,
            k,
            symbol_len,
        })
    }

    /// Generate the encoding symbol with Encoding Symbol ID `esi` (`0..K` systematic, `>= K` repair).
    pub fn encode_symbol(&self, esi: u32, out: &mut [u8]) -> Result<(), FecError> {
        if out.len() < self.symbol_len {
            return Err(FecError::OutputTooSmall);
        }
        let dst = &mut out[..self.symbol_len];
        if (esi as usize) < self.k {
            dst.copy_from_slice(&self.source[esi as usize]);
            return Ok(());
        }
        dst.fill(0);
        let mut rng = seed_for_esi(self.k as u32, esi);
        for src in &self.source {
            let c = fountain_coeff(&mut rng);
            gf256_mul_add_slice(dst, c, src);
        }
        Ok(())
    }
}

/// Systematic fountain decoder recovering `K` source symbols from any `>= K` independent symbols.
pub struct RaptorQDecoder {
    pub k: usize,
    pub symbol_len: usize,
    known: Vec<Option<Vec<u8>>>,
    repairs: Vec<(u32, Vec<u8>)>,
    known_count: usize,
}

impl RaptorQDecoder {
    /// Construct a new empty fountain decoder for `k` source symbols of `symbol_len` bytes.
    pub fn new(k: usize, symbol_len: usize) -> Result<Self, FecError> {
        if k == 0
            || k > MAX_BLOCK_SYMBOLS as usize
            || symbol_len == 0
            || symbol_len > MAX_SYMBOL_BYTES as usize
        {
            return Err(FecError::InvalidArgument);
        }
        let total = k.checked_mul(symbol_len).ok_or(FecError::LimitExceeded)?;
        if total > MAX_BLOCK_BYTES {
            return Err(FecError::LimitExceeded);
        }
        Ok(Self {
            k,
            symbol_len,
            known: vec![None; k],
            repairs: Vec::new(),
            known_count: 0,
        })
    }

    /// Feed one received encoding symbol `(esi, payload)` into the decoder.
    pub fn push_symbol(&mut self, esi: u32, symbol: &[u8]) -> Result<(), FecError> {
        if symbol.len() != self.symbol_len {
            return Err(FecError::InvalidArgument);
        }
        if (esi as usize) < self.k {
            let idx = esi as usize;
            if self.known[idx].is_none() {
                self.known[idx] = Some(symbol.to_vec());
                self.known_count += 1;
            }
        } else if let Err(pos) = self.repairs.binary_search_by_key(&esi, |&(id, _)| id) {
            // Allow redundant rows for rank deficiency, with a separate 64 MiB payload budget.
            if self.repairs.len() >= (self.k + 32).min(MAX_BLOCK_BYTES / self.symbol_len) {
                return Err(FecError::LimitExceeded);
            }
            self.repairs.insert(pos, (esi, symbol.to_vec()));
        }
        Ok(())
    }

    /// Attempt to recover the full source block (`exact_len` bytes).
    ///
    /// Substitutes all known systematic symbols first and performs Gaussian elimination
    /// strictly on the `r = K - known_count` erased source columns.
    pub fn decode(&self, exact_len: usize) -> Result<Vec<u8>, FecError> {
        if exact_len.div_ceil(self.symbol_len) != self.k {
            return Err(FecError::InvalidArgument);
        }
        if self.known_count == self.k {
            return Ok(self.flatten(&self.known, exact_len));
        }
        let missing: Vec<usize> = (0..self.k).filter(|&i| self.known[i].is_none()).collect();
        let r = missing.len();
        if self.repairs.len() < r {
            return Err(FecError::NotEnoughSymbols);
        }

        // Build compact m x r matrix over missing columns only.
        let m = self.repairs.len();
        let mut mat = vec![vec![0u8; r]; m];
        let mut rhs: Vec<Vec<u8>> = Vec::with_capacity(m);
        for (row_idx, (esi, sym)) in self.repairs.iter().enumerate() {
            let mut b = sym.clone();
            let mut rng = seed_for_esi(self.k as u32, *esi);
            let mut miss_pos = 0usize;
            for slot in &self.known {
                let c = fountain_coeff(&mut rng);
                if let Some(ref known_sym) = slot {
                    gf256_mul_add_slice(&mut b, c, known_sym);
                } else {
                    mat[row_idx][miss_pos] = c;
                    miss_pos += 1;
                }
            }
            rhs.push(b);
        }

        // Forward + backward elimination over GF(2^8).
        let mut tmp = vec![0u8; self.symbol_len];
        let mut row_cursor = 0usize;
        for col in 0..r {
            let mut pivot = row_cursor;
            while pivot < m && mat[pivot][col] == 0 {
                pivot += 1;
            }
            if pivot == m {
                return Err(FecError::NotEnoughSymbols);
            }
            if pivot != row_cursor {
                mat.swap(pivot, row_cursor);
                rhs.swap(pivot, row_cursor);
            }
            let pv = mat[row_cursor][col];
            if pv != 1 {
                let inv = gf_inv(pv);
                for slot in &mut mat[row_cursor][col..r] {
                    *slot = gf_mul(*slot, inv);
                }
                gf256_mul_slice(&mut tmp, inv, &rhs[row_cursor]);
                rhs[row_cursor].copy_from_slice(&tmp);
            }
            for row in 0..m {
                if row == row_cursor {
                    continue;
                }
                let factor = mat[row][col];
                if factor == 0 {
                    continue;
                }
                let p_row = mat[row_cursor].clone();
                for c in col..r {
                    mat[row][c] ^= gf_mul(factor, p_row[c]);
                }
                let p_rhs = rhs[row_cursor].clone();
                gf256_mul_add_slice(&mut rhs[row], factor, &p_rhs);
            }
            row_cursor += 1;
        }

        let mut full = self.known.clone();
        for (miss_pos, &src_idx) in missing.iter().enumerate() {
            full[src_idx] = Some(rhs[miss_pos].clone());
        }
        Ok(self.flatten(&full, exact_len))
    }

    fn flatten(&self, syms: &[Option<Vec<u8>>], exact_len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.k * self.symbol_len);
        for v in syms.iter().flatten() {
            out.extend_from_slice(v);
        }
        out.truncate(exact_len);
        out
    }
}

#[inline]
fn seed_for_esi(k: u32, esi: u32) -> u64 {
    ((k as u64) << 32) ^ (esi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn fountain_coeff(state: &mut u64) -> u8 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let b = (z & 0xFF) as u8;
    if b == 0 {
        1
    } else {
        b
    }
}
