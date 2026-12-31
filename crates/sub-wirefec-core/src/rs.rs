//! Systematic MDS Reed-Solomon codec over `GF(2^8)`.
//!
//! Uses a Cauchy parity generator matrix (`1 / (x_r ^ y_c)`), guaranteeing every
//! `k x k` submatrix is invertible for all `k + r <= 255`. Zero-alloc for `k <= 64`.

use crate::error::FecError;
use crate::format::MAX_RS_SHARDS;
use crate::gf256::{gf_div, gf_inv, SliceKernel};

/// Maximum stack-only `k` for zero-alloc [`RsCodec::decode_small_into`].
pub const MAX_STACK_K: usize = 64;

/// Systematic `(n, k)` Reed-Solomon codec over `GF(2^8)` (`0x11D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RsCodec {
    pub data_shards: usize,
    pub parity_shards: usize,
}

impl RsCodec {
    /// Construct a validated `(data_shards + parity_shards, data_shards)` codec.
    pub fn new(data_shards: usize, parity_shards: usize) -> Result<Self, FecError> {
        if data_shards == 0
            || parity_shards == 0
            || data_shards
                .checked_add(parity_shards)
                .is_none_or(|n| n > MAX_RS_SHARDS)
        {
            return Err(FecError::InvalidArgument);
        }
        Ok(Self {
            data_shards,
            parity_shards,
        })
    }

    /// Total shard count `n = k + r`.
    #[inline]
    pub const fn total_shards(&self) -> usize {
        self.data_shards + self.parity_shards
    }

    /// Generator matrix coefficient for parity row `p` and source column `c`.
    #[inline]
    fn parity_coeff(&self, p: usize, c: usize) -> u8 {
        let x = (self.data_shards + p) as u8;
        let y = c as u8;
        gf_inv(x ^ y)
    }

    /// Zero-alloc encode: fill `parity[p]` from `data[0..k]` (equal symbol lengths).
    pub fn encode_into(&self, data: &[&[u8]], parity: &mut [&mut [u8]]) -> Result<(), FecError> {
        if data.len() != self.data_shards || parity.len() != self.parity_shards {
            return Err(FecError::InvalidArgument);
        }
        let sym_len = data[0].len();
        if data.iter().any(|s| s.len() != sym_len) || parity.iter().any(|s| s.len() != sym_len) {
            return Err(FecError::InvalidArgument);
        }
        let kernel = SliceKernel::detect();
        for (p, pbuf) in parity.iter_mut().enumerate() {
            kernel.mul_slice(pbuf, self.parity_coeff(p, 0), data[0]);
            for (c, dbuf) in data.iter().enumerate().skip(1) {
                kernel.mul_add_slice(pbuf, self.parity_coeff(p, c), dbuf);
            }
        }
        Ok(())
    }

    /// Zero-alloc stack decoder for `data_shards <= 64`.
    ///
    /// `shard_indices` must hold `k` distinct shard indices (`0..k` systematic, `k..n` parity).
    /// `received` holds the corresponding `k` shard payloads of equal length.
    pub fn decode_small_into(
        &self,
        shard_indices: &[u8],
        received: &[&[u8]],
        out_data: &mut [&mut [u8]],
    ) -> Result<(), FecError> {
        let k = self.data_shards;
        if k > MAX_STACK_K {
            return Err(FecError::LimitExceeded);
        }
        let mut mat = [[0u8; MAX_STACK_K]; MAX_STACK_K];
        self.validate_rows(shard_indices, received)?;
        self.decode_rows(shard_indices, received, out_data, &mut mat[..k])
    }

    /// Alloc-enabled decoder supporting full `k <= 254`.
    #[cfg(feature = "alloc")]
    pub fn decode_alloc(
        &self,
        shard_indices: &[u8],
        received: &[&[u8]],
    ) -> Result<alloc::vec::Vec<alloc::vec::Vec<u8>>, FecError> {
        use alloc::vec;
        let k = self.data_shards;
        self.validate_rows(shard_indices, received)?;
        let mut mat = vec![vec![0; k]; k];
        let mut out = vec![vec![0; received[0].len()]; k];
        self.decode_rows(shard_indices, received, &mut out, &mut mat)?;
        Ok(out)
    }

    fn validate_rows(&self, shard_indices: &[u8], received: &[&[u8]]) -> Result<(), FecError> {
        let k = self.data_shards;
        if shard_indices.len() < k || received.len() < k {
            return Err(FecError::NotEnoughSymbols);
        }
        let mut seen = [false; MAX_RS_SHARDS];
        for (&idx, sym) in shard_indices.iter().zip(received).take(k) {
            let i = idx as usize;
            if i >= self.total_shards() || sym.len() != received[0].len() {
                return Err(FecError::InvalidArgument);
            }
            if seen[i] {
                return Err(FecError::DuplicateShard);
            }
            seen[i] = true;
        }
        Ok(())
    }

    fn decode_rows<M: AsMut<[u8]>, D: AsMut<[u8]>>(
        &self,
        indices: &[u8],
        received: &[&[u8]],
        out: &mut [D],
        mat: &mut [M],
    ) -> Result<(), FecError> {
        let k = self.data_shards;

        if out.len() != k
            || out
                .iter_mut()
                .any(|d| d.as_mut().len() != received[0].len())
        {
            return Err(FecError::InvalidArgument);
        }
        for r in 0..k {
            let idx = indices[r] as usize;
            let row = mat[r].as_mut();
            if idx < k {
                row[idx] = 1;
            } else {
                for (c, cell) in row[..k].iter_mut().enumerate() {
                    *cell = self.parity_coeff(idx - k, c);
                }
            }
            out[r].as_mut().copy_from_slice(received[r]);
        }
        solve(mat, out, k)
    }

    /// Helper checking Cauchy determinant invertibility formula.
    #[inline]
    pub const fn cauchy_check_div(a: u8, b: u8) -> u8 {
        gf_div(a, b)
    }
}

/// Gauss-Jordan on stack or heap rows. The caller owns the payload buffers,
/// so pivot swaps must exchange bytes without permuting the output references.
fn solve<M: AsMut<[u8]>, D: AsMut<[u8]>>(
    mat: &mut [M],
    rhs: &mut [D],
    k: usize,
) -> Result<(), FecError> {
    let kernel = SliceKernel::detect();
    for col in 0..k {
        let pivot = (col..mat.len())
            .find(|&r| mat[r].as_mut()[col] != 0)
            .ok_or(FecError::NotEnoughSymbols)?;
        if pivot != col {
            mat.swap(pivot, col);
            let (top, bottom) = rhs.split_at_mut(pivot);
            top[col].as_mut().swap_with_slice(bottom[0].as_mut());
        }
        let (top, rest) = mat.split_at_mut(col);
        let (pivot, bottom) = rest.split_first_mut().unwrap();
        let pivot = &mut pivot.as_mut()[col..k];
        let (above, rest) = rhs.split_at_mut(col);
        let (data, below) = rest.split_first_mut().unwrap();
        let data = data.as_mut();
        let inv = gf_inv(pivot[0]);
        kernel.scale(pivot, inv);
        kernel.scale(data, inv);
        for (row, dst) in top
            .iter_mut()
            .chain(bottom)
            .zip(above.iter_mut().chain(below))
        {
            let row = &mut row.as_mut()[col..k];
            let factor = row[0];
            if factor != 0 {
                kernel.mul_add_slice(row, factor, pivot);
                kernel.mul_add_slice(dst.as_mut(), factor, data);
            }
        }
    }
    Ok(())
}
