//! Systematic dense GF(256) fountain code using seeded repair rows.
//! The SWF1 RaptorQ mode has no RFC 6330 precoding or interoperability.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::FecError;
use crate::format::{MAX_BLOCK_BYTES, MAX_BLOCK_SYMBOLS, MAX_SYMBOL_BYTES};
use crate::gf256::{gf_inv, SliceKernel};
use crate::tetrys::nonzero_coeff;

/// Systematic fountain encoder producing arbitrary repair symbols on demand.
pub struct RaptorQEncoder<'a> {
    source: &'a [u8],
    pub k: usize,
    pub symbol_len: usize,
}

impl<'a> RaptorQEncoder<'a> {
    /// Build a fountain encoder from a contiguous source block split into `symbol_len` symbols.
    pub fn new(block: &'a [u8], symbol_len: usize) -> Result<Self, FecError> {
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
        Ok(Self {
            source: block,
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
            let start = esi as usize * self.symbol_len;
            let src = &self.source[start..(start + self.symbol_len).min(self.source.len())];
            dst[..src.len()].copy_from_slice(src);
            dst[src.len()..].fill(0);
            return Ok(());
        }
        dst.fill(0);
        let mut rng = seed_for_esi(self.k as u32, esi);
        let kernel = SliceKernel::detect();
        for src in self.source.chunks(self.symbol_len) {
            let c = nonzero_coeff(&mut rng);
            kernel.mul_add_slice(dst, c, src);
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
        let r = self.k - self.known_count;
        if self.repairs.len() < r {
            return Err(FecError::NotEnoughSymbols);
        }

        // Materialize only enough rows to reach rank r. A flood of redundant
        // repairs must not multiply the work when just one symbol is missing.
        let mut mat: Vec<(usize, Vec<u8>, Vec<u8>)> = Vec::with_capacity(r);
        let mut repairs = self.repairs.iter();
        let kernel = SliceKernel::detect();
        for _ in 0..r {
            loop {
                let (esi, sym) = repairs.next().ok_or(FecError::NotEnoughSymbols)?;
                let mut row = Vec::with_capacity(r);
                let mut b = sym.to_vec();
                let mut rng = seed_for_esi(self.k as u32, *esi);
                for slot in &self.known {
                    let c = nonzero_coeff(&mut rng);
                    if let Some(known) = slot {
                        kernel.mul_add_slice(&mut b, c, known);
                    } else {
                        row.push(c);
                    }
                }
                // Reduce against all existing pivots. A new leading nonzero
                // can be anywhere, so store its index as well as the row.
                for (p, prev, data) in &mat {
                    let factor = row[*p];
                    kernel.mul_add_slice(&mut row, factor, prev);
                    kernel.mul_add_slice(&mut b, factor, data);
                }
                let Some(p) = row.iter().position(|&x| x != 0) else {
                    continue;
                };
                let inv = gf_inv(row[p]);
                kernel.scale(&mut row, inv);
                kernel.scale(&mut b, inv);
                for (_, prev, data) in &mut mat {
                    let factor = prev[p];
                    kernel.mul_add_slice(prev, factor, &row);
                    kernel.mul_add_slice(data, factor, &b);
                }
                mat.push((p, row, b));
                break;
            }
        }
        mat.sort_unstable_by_key(|row| row.0);
        let mut missing = mat.into_iter();
        let mut out = Vec::with_capacity(self.k * self.symbol_len);
        for sym in &self.known {
            if let Some(data) = sym {
                out.extend_from_slice(data);
            } else {
                out.extend_from_slice(&missing.next().unwrap().2);
            }
        }
        out.truncate(exact_len);
        Ok(out)
    }
}

#[inline]
fn seed_for_esi(k: u32, esi: u32) -> u64 {
    ((k as u64) << 32) ^ (esi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}
