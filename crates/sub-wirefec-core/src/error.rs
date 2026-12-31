//! Error types for `sub-wirefec-core`.

use core::fmt;

/// Errors returned by `SWF1` framing, finite-field, sliding-window, and block FEC operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FecError {
    /// Input buffer is shorter than required.
    Truncated,
    /// Header magic does not match `SWF1`.
    BadMagic,
    /// Unsupported header version.
    UnsupportedVersion(u8),
    /// Unknown coding mode byte.
    InvalidMode(u8),
    /// Unknown packet kind byte.
    InvalidPacketKind(u8),
    /// Reserved byte or unknown flag bit is nonzero.
    NonZeroReserved,
    /// Header CRC32C check failed.
    HeaderCrcMismatch,
    /// Frame trailer CRC32C check failed.
    FrameCrcMismatch,
    /// Invalid symbol size, window width, or shard parameters.
    InvalidArgument,
    /// Value exceeds configured allocation or ring bound.
    LimitExceeded,
    /// Output slice is too small.
    OutputTooSmall,
    /// Insufficient linearly independent symbols to recover the block.
    NotEnoughSymbols,
    /// Duplicate shard index supplied to decoder.
    DuplicateShard,
    /// Sliding window is full and cannot accept a new unacknowledged symbol.
    WindowFull,
    /// Sequence number is outside the active window.
    OutOfWindow,
}

impl fmt::Display for FecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "input buffer truncated"),
            Self::BadMagic => write!(f, "bad SWF1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SWF1 version {v}"),
            Self::InvalidMode(m) => write!(f, "invalid FEC mode {m}"),
            Self::InvalidPacketKind(k) => write!(f, "invalid packet kind {k}"),
            Self::NonZeroReserved => write!(f, "nonzero reserved field or unknown flag"),
            Self::HeaderCrcMismatch => write!(f, "header CRC32C mismatch"),
            Self::FrameCrcMismatch => write!(f, "frame CRC32C mismatch"),
            Self::InvalidArgument => write!(f, "invalid argument"),
            Self::LimitExceeded => write!(f, "limit exceeded"),
            Self::OutputTooSmall => write!(f, "output buffer too small"),
            Self::NotEnoughSymbols => write!(f, "not enough independent symbols to decode"),
            Self::DuplicateShard => write!(f, "duplicate shard index"),
            Self::WindowFull => write!(f, "coding window is full"),
            Self::OutOfWindow => write!(f, "sequence number outside coding window"),
        }
    }
}

impl core::error::Error for FecError {}
