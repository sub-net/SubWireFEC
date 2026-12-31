//! Systematic dense GF(256) fountain code using seeded repair rows.
//! The SWF1 RaptorQ mode has no RFC 6330 precoding or interoperability.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::FecError;
use crate::format::{MAX_BLOCK_BYTES, MAX_BLOCK_SYMBOLS, MAX_SYMBOL_BYTES};
use crate::gf256::{gf_inv, GenericOps, RowOps};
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
        dispatch_encode_symbol(self, esi, dst);
        Ok(())
    }
}

fn dispatch_encode_symbol(enc: &RaptorQEncoder<'_>, esi: u32, dst: &mut [u8]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        match crate::simd::kernel_id() {
            crate::simd::KERNEL_GFNI512 => {
                // SAFETY: detection selected the GFNI 512-bit kernel.
                unsafe {
                    gfni512::encode_symbol_with(enc, esi, dst);
                }
                return;
            }
            crate::simd::KERNEL_AVX2 => {
                encode_symbol_with(enc, esi, dst, crate::gf256::Avx2Ops);
                return;
            }
            _ => {}
        }
    }
    encode_symbol_with(enc, esi, dst, GenericOps::detect());
}

#[inline(always)]
fn encode_symbol_rows<O: RowOps>(enc: &RaptorQEncoder<'_>, esi: u32, dst: &mut [u8], ops: O) {
    let mut rng = seed_for_esi(enc.k as u32, esi);
    for src in enc.source.chunks(enc.symbol_len) {
        let c = nonzero_coeff(&mut rng);
        ops.mul_add(dst, c, src);
    }
}

/// Specialized RaptorQ repair. AVX2 and generic hosts monomorphize this function.
#[inline(never)]
fn encode_symbol_with<O: RowOps>(enc: &RaptorQEncoder<'_>, esi: u32, dst: &mut [u8], ops: O) {
    encode_symbol_rows(enc, esi, dst, ops);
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
        dispatch_decode(self, exact_len, r)
    }
}

fn dispatch_decode(dec: &RaptorQDecoder, exact_len: usize, r: usize) -> Result<Vec<u8>, FecError> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        match crate::simd::kernel_id() {
            crate::simd::KERNEL_GFNI512 => {
                // SAFETY: detection selected the GFNI 512-bit kernel.
                return unsafe { gfni512::decode_with(dec, exact_len, r) };
            }
            crate::simd::KERNEL_AVX2 => {
                return decode_with(dec, exact_len, r, crate::gf256::Avx2Ops);
            }
            _ => {}
        }
    }
    decode_with(dec, exact_len, r, GenericOps::detect())
}

#[inline(always)]
fn decode_rows<O: RowOps>(
    dec: &RaptorQDecoder,
    exact_len: usize,
    r: usize,
    ops: O,
) -> Result<Vec<u8>, FecError> {
    let mut mat: Vec<(usize, Vec<u8>, Vec<u8>)> = Vec::with_capacity(r);
    let mut repairs = dec.repairs.iter();
    for _ in 0..r {
        loop {
            let (esi, sym) = repairs.next().ok_or(FecError::NotEnoughSymbols)?;
            let mut row = Vec::with_capacity(r);
            let mut b = sym.to_vec();
            let mut rng = seed_for_esi(dec.k as u32, *esi);
            for slot in &dec.known {
                let c = nonzero_coeff(&mut rng);
                if let Some(known) = slot {
                    ops.mul_add(&mut b, c, known);
                } else {
                    row.push(c);
                }
            }
            // Reduce against all existing pivots. A new leading nonzero
            // can be anywhere, so store its index as well as the row.
            for (p, prev, data) in &mat {
                let factor = row[*p];
                ops.mul_add(&mut row, factor, prev);
                ops.mul_add(&mut b, factor, data);
            }
            let Some(p) = row.iter().position(|&x| x != 0) else {
                continue;
            };
            let inv = gf_inv(row[p]);
            ops.scale(&mut row, inv);
            ops.scale(&mut b, inv);
            for (_, prev, data) in &mut mat {
                let factor = prev[p];
                ops.mul_add(prev, factor, &row);
                ops.mul_add(data, factor, &b);
            }
            mat.push((p, row, b));
            break;
        }
    }
    mat.sort_unstable_by_key(|row| row.0);
    let mut missing = mat.into_iter();
    let mut out = Vec::with_capacity(dec.k * dec.symbol_len);
    for sym in &dec.known {
        if let Some(data) = sym {
            out.extend_from_slice(data);
        } else {
            out.extend_from_slice(&missing.next().unwrap().2);
        }
    }
    out.truncate(exact_len);
    Ok(out)
}

/// Specialized RaptorQ decode. AVX2 and generic hosts monomorphize this function.
#[inline(never)]
fn decode_with<O: RowOps>(
    dec: &RaptorQDecoder,
    exact_len: usize,
    r: usize,
    ops: O,
) -> Result<Vec<u8>, FecError> {
    decode_rows(dec, exact_len, r, ops)
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod gfni512 {
    use super::{decode_rows, encode_symbol_rows, RaptorQDecoder, RaptorQEncoder};
    use crate::error::FecError;
    use crate::gf256::Gfni512Ops;
    use alloc::vec::Vec;

    /// Specialized RaptorQ repair for the GFNI 512-bit kernel.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F/BW/VL and GFNI.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
    pub(super) unsafe fn encode_symbol_with(enc: &RaptorQEncoder<'_>, esi: u32, dst: &mut [u8]) {
        encode_symbol_rows(enc, esi, dst, Gfni512Ops);
    }

    /// Specialized RaptorQ decode for the GFNI 512-bit kernel.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-512F/BW/VL and GFNI.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
    pub(super) unsafe fn decode_with(
        dec: &RaptorQDecoder,
        exact_len: usize,
        r: usize,
    ) -> Result<Vec<u8>, FecError> {
        decode_rows(dec, exact_len, r, Gfni512Ops)
    }
}

#[inline]
fn seed_for_esi(k: u32, esi: u32) -> u64 {
    ((k as u64) << 32) ^ (esi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}
