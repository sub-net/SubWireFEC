//! `sub-wirefec-core`: strict `#![no_std]` zero-alloc forward error correction and
//! sliding-window network-coding library (`SWF1` format).

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]

#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "simd")]
mod simd;

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod crc32c;
pub mod error;
pub mod format;
pub mod gf256;
#[cfg(feature = "alloc")]
pub mod raptorq;
pub mod rs;
pub mod swrlnc;
pub mod tetrys;

pub use crc32c::{crc32c, crc32c_update};
pub use error::FecError;
pub use format::{
    append_frame_crc, decode_header, encode_header, parse_feedback_ack, parse_window_repair_meta,
    verify_frame_crc, FecMode, PacketKind, SwfHeader, FLAG_COMPACT_COEFF_SEED, FLAG_END_OF_BLOCK,
    FLAG_EVICT_HINT, FLAG_SYSTEMATIC, HEADER_BYTES, MAX_BLOCK_BYTES, MAX_BLOCK_SYMBOLS,
    MAX_FEEDBACK_BITMAP_BYTES, MAX_RS_SHARDS, MAX_SYMBOL_BYTES, MAX_WINDOW_SYMBOLS, SWF1_MAGIC,
    SWF1_VERSION,
};
pub use gf256::{
    apply_affine_matrix, build_nibble_luts, gf256_affine_matrix, gf256_mul_add_scalar,
    gf256_mul_add_slice, gf256_mul_slice, gf_div, gf_inv, gf_mul, gf_mul_poly, POLY_0X11D,
    POLY_0X187,
};
#[cfg(feature = "alloc")]
pub use raptorq::{RaptorQDecoder, RaptorQEncoder};
pub use rs::{RsCodec, MAX_STACK_K};
pub use swrlnc::SwRlncDecoder;
pub use tetrys::{nonzero_coeff, TetrysEncoder};
