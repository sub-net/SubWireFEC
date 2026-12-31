//! Systematic MDS Reed-Solomon codec over `GF(2^8)`.
//!
//! Uses a Cauchy parity generator matrix (`1 / (x_r ^ y_c)`), guaranteeing every
//! `k x k` submatrix is invertible for all `k + r <= 255`. Zero-alloc for `k <= 64`.

use crate::error::FecError;
use crate::format::MAX_RS_SHARDS;
use crate::gf256::{gf256_mul_add_slice, gf_div, gf_inv, gf_mul};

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
        for (p, pbuf) in parity.iter_mut().enumerate() {
            pbuf.fill(0);
            for (c, dbuf) in data.iter().enumerate() {
                gf256_mul_add_slice(pbuf, self.parity_coeff(p, c), dbuf);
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
        if shard_indices.len() < k || received.len() < k || out_data.len() != k {
            return Err(FecError::NotEnoughSymbols);
        }
        let sym_len = received[0].len();
        if received[..k].iter().any(|s| s.len() != sym_len)
            || out_data.iter().any(|s| s.len() != sym_len)
        {
            return Err(FecError::InvalidArgument);
        }
        let n = self.total_shards();
        let mut seen = [false; MAX_RS_SHARDS];
        for &idx in &shard_indices[..k] {
            let i = idx as usize;
            if i >= n {
                return Err(FecError::InvalidArgument);
            }
            if seen[i] {
                return Err(FecError::DuplicateShard);
            }
            seen[i] = true;
        }

        // Build k x k matrix and invert in place (row ops mirrored on out_data).
        let mut mat = [[0u8; MAX_STACK_K]; MAX_STACK_K];
        for r in 0..k {
            let idx = shard_indices[r] as usize;
            if idx < k {
                mat[r][idx] = 1;
            } else {
                let p = idx - k;
                for (c, cell) in mat[r].iter_mut().enumerate().take(k) {
                    *cell = self.parity_coeff(p, c);
                }
            }
            out_data[r].copy_from_slice(received[r]);
        }

        for col in 0..k {
            let mut pivot = col;
            while pivot < k && mat[pivot][col] == 0 {
                pivot += 1;
            }
            if pivot == k {
                return Err(FecError::NotEnoughSymbols);
            }
            if pivot != col {
                mat.swap(pivot, col);
                let (left, right) = out_data.split_at_mut(pivot);
                left[col].swap_with_slice(right[0]);
            }
            let pv = mat[col][col];
            if pv != 1 {
                let inv = gf_inv(pv);
                for slot in &mut mat[col][col..k] {
                    *slot = gf_mul(*slot, inv);
                }
                for b in out_data[col].iter_mut() {
                    *b = gf_mul(*b, inv);
                }
            }
            for r in 0..k {
                if r == col {
                    continue;
                }
                let factor = mat[r][col];
                if factor == 0 {
                    continue;
                }
                for c in col..k {
                    mat[r][c] ^= gf_mul(factor, mat[col][c]);
                }
                // Borrow both rows mutably safely via split.
                if r < col {
                    let (top, bot) = out_data.split_at_mut(col);
                    gf256_mul_add_slice(top[r], factor, bot[0]);
                } else {
                    let (top, bot) = out_data.split_at_mut(r);
                    gf256_mul_add_slice(bot[0], factor, top[col]);
                }
            }
        }
        Ok(())
    }

    /// Alloc-enabled decoder supporting full `k <= 254`.
    #[cfg(feature = "alloc")]
    pub fn decode_alloc(
        &self,
        shard_indices: &[u8],
        received: &[&[u8]],
    ) -> Result<alloc::vec::Vec<alloc::vec::Vec<u8>>, FecError> {
        use crate::gf256::gf256_mul_slice;
        use alloc::vec;
        use alloc::vec::Vec;
        let k = self.data_shards;
        if shard_indices.len() < k || received.len() < k {
            return Err(FecError::NotEnoughSymbols);
        }
        let sym_len = received[0].len();
        if received[..k].iter().any(|s| s.len() != sym_len) {
            return Err(FecError::InvalidArgument);
        }
        let n = self.total_shards();
        let mut seen = [false; MAX_RS_SHARDS];
        for &idx in &shard_indices[..k] {
            let i = idx as usize;
            if i >= n {
                return Err(FecError::InvalidArgument);
            }
            if seen[i] {
                return Err(FecError::DuplicateShard);
            }
            seen[i] = true;
        }
        let mut mat = vec![vec![0u8; k]; k];
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(k);
        for r in 0..k {
            let idx = shard_indices[r] as usize;
            if idx < k {
                mat[r][idx] = 1;
            } else {
                let p = idx - k;
                for (c, cell) in mat[r].iter_mut().enumerate().take(k) {
                    *cell = self.parity_coeff(p, c);
                }
            }
            out.push(received[r].to_vec());
        }
        let mut tmp = vec![0u8; sym_len];
        for col in 0..k {
            let mut pivot = col;
            while pivot < k && mat[pivot][col] == 0 {
                pivot += 1;
            }
            if pivot == k {
                return Err(FecError::NotEnoughSymbols);
            }
            if pivot != col {
                mat.swap(pivot, col);
                out.swap(pivot, col);
            }
            let pv = mat[col][col];
            if pv != 1 {
                let inv = gf_inv(pv);
                for slot in &mut mat[col][col..k] {
                    *slot = gf_mul(*slot, inv);
                }
                gf256_mul_slice(&mut tmp, inv, &out[col]);
                out[col].copy_from_slice(&tmp);
            }
            for r in 0..k {
                if r == col {
                    continue;
                }
                let factor = mat[r][col];
                if factor == 0 {
                    continue;
                }
                let pivot_row = mat[col].clone();
                for c in col..k {
                    mat[r][c] ^= gf_mul(factor, pivot_row[c]);
                }
                let src = out[col].clone();
                gf256_mul_add_slice(&mut out[r], factor, &src);
            }
        }
        Ok(out)
    }

    /// Helper checking Cauchy determinant invertibility formula.
    #[inline]
    pub const fn cauchy_check_div(a: u8, b: u8) -> u8 {
        gf_div(a, b)
    }
}
