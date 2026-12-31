//! `SWF1` packet header encoding, decoding, and allocation-bomb guards.

use crate::crc32c::crc32c;
use crate::error::FecError;

/// Packet header magic (`SWF1`).
pub const SWF1_MAGIC: [u8; 4] = *b"SWF1";
/// Packet format version.
pub const SWF1_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const HEADER_BYTES: usize = 24;

/// Default maximum symbol size in bytes (jumbo Ethernet L2 safe).
pub const MAX_SYMBOL_BYTES: u16 = 9_000;
/// Maximum sliding coding window width (zero-alloc bound).
pub const MAX_WINDOW_SYMBOLS: usize = 256;
/// Maximum Reed-Solomon total shards over `GF(2^8)`.
pub const MAX_RS_SHARDS: usize = 255;
/// Conservative default cap on fountain source symbols.
pub const MAX_BLOCK_SYMBOLS: u16 = 8_192;
/// Maximum feedback ACK bitmap length in bytes.
pub const MAX_FEEDBACK_BITMAP_BYTES: u32 = 256;
/// Default maximum block size (`64 MiB`).
pub const MAX_BLOCK_BYTES: usize = 64 * 1024 * 1024;

/// Header flag: packet carries an unmodified systematic source symbol.
pub const FLAG_SYSTEMATIC: u8 = 1 << 0;
/// Header flag: repair coefficients are regenerated from an 8-byte PRNG seed.
pub const FLAG_COMPACT_COEFF_SEED: u8 = 1 << 1;
/// Header flag: marks end of source block.
pub const FLAG_END_OF_BLOCK: u8 = 1 << 2;
/// Header flag: hints receiver to advance its early-eviction frontier.
pub const FLAG_EVICT_HINT: u8 = 1 << 3;

const KNOWN_FLAGS_MASK: u8 = 0x0F;

/// FEC coding mode stored in `SWF1`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FecMode {
    TetrysWindow = 0,
    SwRlnc = 1,
    RaptorQ = 2,
    RsGf256Rfc5510 = 3,
    RsGf256FecframeRfc6865 = 4,
}

impl FecMode {
    /// Parse a wire byte into [`FecMode`].
    pub const fn from_u8(v: u8) -> Result<Self, FecError> {
        match v {
            0 => Ok(Self::TetrysWindow),
            1 => Ok(Self::SwRlnc),
            2 => Ok(Self::RaptorQ),
            3 => Ok(Self::RsGf256Rfc5510),
            4 => Ok(Self::RsGf256FecframeRfc6865),
            _ => Err(FecError::InvalidMode(v)),
        }
    }

    /// Returns true for sliding-window streaming modes (`TetrysWindow`, `SwRlnc`).
    #[inline]
    pub const fn is_window_mode(self) -> bool {
        matches!(self, Self::TetrysWindow | Self::SwRlnc)
    }
}

/// Packet kind byte stored in `SWF1`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketKind {
    Source = 0,
    Repair = 1,
    FeedbackAck = 2,
    Flush = 3,
}

impl PacketKind {
    /// Parse a wire byte into [`PacketKind`].
    pub const fn from_u8(v: u8) -> Result<Self, FecError> {
        match v {
            0 => Ok(Self::Source),
            1 => Ok(Self::Repair),
            2 => Ok(Self::FeedbackAck),
            3 => Ok(Self::Flush),
            _ => Err(FecError::InvalidPacketKind(v)),
        }
    }
}

/// Decoded 24-byte `SWF1` packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwfHeader {
    pub version: u8,
    pub mode: FecMode,
    pub pkt_kind: PacketKind,
    pub flags: u8,
    pub stream_or_sbn: u32,
    pub first_seq_or_esi: u32,
    pub window_or_k: u16,
    pub symbol_len: u16,
}

impl SwfHeader {
    /// Validate header bounds before reading payload bytes.
    pub fn validate(&self) -> Result<(), FecError> {
        if self.version != SWF1_VERSION {
            return Err(FecError::UnsupportedVersion(self.version));
        }
        if (self.flags & !KNOWN_FLAGS_MASK) != 0 {
            return Err(FecError::NonZeroReserved);
        }
        if self.symbol_len == 0 || self.symbol_len > MAX_SYMBOL_BYTES {
            return Err(FecError::InvalidArgument);
        }
        if self.window_or_k == 0 {
            return Err(FecError::InvalidArgument);
        }
        if self.mode.is_window_mode() && (self.window_or_k as usize) > MAX_WINDOW_SYMBOLS {
            return Err(FecError::LimitExceeded);
        }
        if !self.mode.is_window_mode() && self.window_or_k > MAX_BLOCK_SYMBOLS {
            return Err(FecError::LimitExceeded);
        }
        if matches!(
            self.mode,
            FecMode::RsGf256Rfc5510 | FecMode::RsGf256FecframeRfc6865
        ) && (self.window_or_k as usize) >= MAX_RS_SHARDS
        {
            return Err(FecError::LimitExceeded);
        }
        Ok(())
    }
}

/// Encode a 24-byte little-endian `SWF1` header with CRC32C.
pub fn encode_header(hdr: &SwfHeader, out: &mut [u8; HEADER_BYTES]) {
    out[0..4].copy_from_slice(&SWF1_MAGIC);
    out[4] = hdr.version;
    out[5] = hdr.mode as u8;
    out[6] = hdr.pkt_kind as u8;
    out[7] = hdr.flags;
    out[8..12].copy_from_slice(&hdr.stream_or_sbn.to_le_bytes());
    out[12..16].copy_from_slice(&hdr.first_seq_or_esi.to_le_bytes());
    out[16..18].copy_from_slice(&hdr.window_or_k.to_le_bytes());
    out[18..20].copy_from_slice(&hdr.symbol_len.to_le_bytes());
    let crc = crc32c(&out[0..20]);
    out[20..24].copy_from_slice(&crc.to_le_bytes());
}

/// Decode and validate a 24-byte little-endian `SWF1` header.
pub fn decode_header(src: &[u8]) -> Result<SwfHeader, FecError> {
    if src.len() < HEADER_BYTES {
        return Err(FecError::Truncated);
    }
    if src[0..4] != SWF1_MAGIC {
        return Err(FecError::BadMagic);
    }
    let stored = u32::from_le_bytes([src[20], src[21], src[22], src[23]]);
    if crc32c(&src[0..20]) != stored {
        return Err(FecError::HeaderCrcMismatch);
    }
    let hdr = SwfHeader {
        version: src[4],
        mode: FecMode::from_u8(src[5])?,
        pkt_kind: PacketKind::from_u8(src[6])?,
        flags: src[7],
        stream_or_sbn: u32::from_le_bytes([src[8], src[9], src[10], src[11]]),
        first_seq_or_esi: u32::from_le_bytes([src[12], src[13], src[14], src[15]]),
        window_or_k: u16::from_le_bytes([src[16], src[17]]),
        symbol_len: u16::from_le_bytes([src[18], src[19]]),
    };
    hdr.validate()?;
    Ok(hdr)
}

/// Parsed window-mode repair packet metadata `(coeff_mode, window_len, coeff_bytes, symbol_bytes)`.
pub type WindowRepairMeta<'a> = (u8, usize, &'a [u8], &'a [u8]);

/// Validate window-mode repair packet metadata (`coeff_mode`, `window_len_minus_1`, `reserved`).
pub fn parse_window_repair_meta<'a>(
    hdr: &SwfHeader,
    body: &'a [u8],
) -> Result<WindowRepairMeta<'a>, FecError> {
    if !hdr.mode.is_window_mode() || hdr.pkt_kind != PacketKind::Repair {
        return Err(FecError::InvalidArgument);
    }
    if body.len() < 4 {
        return Err(FecError::Truncated);
    }
    let coeff_mode = body[0];
    let window_len = (body[1] as usize) + 1;
    let reserved = u16::from_le_bytes([body[2], body[3]]);
    if reserved != 0 {
        return Err(FecError::NonZeroReserved);
    }
    if window_len > (hdr.window_or_k as usize) || window_len > MAX_WINDOW_SYMBOLS {
        return Err(FecError::InvalidArgument);
    }
    let coeff_bytes = match coeff_mode {
        0 => window_len,
        1 => 8,
        _ => return Err(FecError::InvalidArgument),
    };
    let sym_start = 4usize
        .checked_add(coeff_bytes)
        .ok_or(FecError::LimitExceeded)?;
    let sym_end = sym_start
        .checked_add(hdr.symbol_len as usize)
        .ok_or(FecError::LimitExceeded)?;
    if body.len() < sym_end {
        return Err(FecError::Truncated);
    }
    Ok((
        coeff_mode,
        window_len,
        &body[4..sym_start],
        &body[sym_start..sym_end],
    ))
}

/// Parse a `FEEDBACK_ACK` payload body (`acked_seq: u32`, `bitmap_len: u32`, bitmap bytes).
pub fn parse_feedback_ack(body: &[u8]) -> Result<(u32, &[u8]), FecError> {
    if body.len() < 8 {
        return Err(FecError::Truncated);
    }
    let acked_seq = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
    let bitmap_len = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    if bitmap_len > MAX_FEEDBACK_BITMAP_BYTES {
        return Err(FecError::LimitExceeded);
    }
    let end = 8usize
        .checked_add(bitmap_len as usize)
        .ok_or(FecError::LimitExceeded)?;
    if body.len() < end {
        return Err(FecError::Truncated);
    }
    Ok((acked_seq, &body[8..end]))
}

/// Append a 4-byte little-endian `frame_crc32c` trailer and return total frame length.
pub fn append_frame_crc(buf: &mut [u8], frame_len: usize) -> Result<usize, FecError> {
    let total = frame_len.checked_add(4).ok_or(FecError::LimitExceeded)?;
    if buf.len() < total {
        return Err(FecError::OutputTooSmall);
    }
    let crc = crc32c(&buf[..frame_len]);
    buf[frame_len..total].copy_from_slice(&crc.to_le_bytes());
    Ok(total)
}

/// Verify and strip a trailing 4-byte little-endian `frame_crc32c`.
pub fn verify_frame_crc(frame: &[u8]) -> Result<&[u8], FecError> {
    if frame.len() < HEADER_BYTES + 4 {
        return Err(FecError::Truncated);
    }
    let body_end = frame.len() - 4;
    let stored = u32::from_le_bytes([
        frame[body_end],
        frame[body_end + 1],
        frame[body_end + 2],
        frame[body_end + 3],
    ]);
    if crc32c(&frame[..body_end]) != stored {
        return Err(FecError::FrameCrcMismatch);
    }
    Ok(&frame[..body_end])
}
