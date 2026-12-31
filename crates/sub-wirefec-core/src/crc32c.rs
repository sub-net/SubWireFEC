//! Pure-Rust Castagnoli CRC32C (`0x82F6_3B78` reflected polynomial).

const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn make_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = make_table();

/// Update a running CRC32C value with `bytes`.
#[inline]
pub fn crc32c_update(crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use crate::simd::x86::has;
        if has!("sse4.2") {
            // SAFETY: SSE4.2 verified. The optional folding path additionally
            // checks PCLMULQDQ. Only complete, read-only byte chunks are used.
            unsafe {
                if bytes.len() >= 3 * x86::LANE && has!("pclmulqdq") {
                    return !x86::fold(!crc, bytes);
                }
                return !x86::update(!crc, bytes);
            }
        }
    }
    scalar(crc, bytes)
}

fn scalar(mut crc: u32, bytes: &[u8]) -> u32 {
    crc = !crc;
    for &b in bytes {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Compute CRC32C over `bytes`.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc32c_update(0, bytes)
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use core::arch::x86_64::*;
    pub(super) const LANE: usize = 224;

    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn update(mut crc: u32, bytes: &[u8]) -> u32 {
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            crc = _mm_crc32_u64(crc as u64, u64::from_le_bytes(*word)) as u32;
        }
        for &b in tail {
            crc = _mm_crc32_u8(crc, b);
        }
        crc
    }

    // Reflected polynomial multiplier for advancing by n zero bytes. The
    // final 64-bit CRC32C instruction performs the last eight bytes of reduction.
    const fn shift_factor(n: usize) -> i64 {
        let mut v = 1u32;
        let mut i = 8;
        while i < n {
            v = (v >> 8) ^ super::CRC32C_TABLE[(v & 255) as usize];
            i += 1;
        }
        v as i64
    }

    #[target_feature(enable = "sse4.2,pclmulqdq")]
    pub(super) unsafe fn fold(mut crc: u32, bytes: &[u8]) -> u32 {
        // Three independent CRC chains hide the instruction latency. Fold
        // their raw states by advancing A two lanes and B one lane.
        const ONE: i64 = shift_factor(LANE);
        const TWO: i64 = shift_factor(2 * LANE);
        let factors = _mm_set_epi64x(ONE, TWO);
        let (groups, tail) = bytes.as_chunks::<{ 3 * LANE }>();
        for group in groups {
            let [a, b, c] = group.as_chunks::<LANE>().0 else {
                unreachable!()
            };
            let mut x = crc as u64;
            let mut y = 0;
            let mut z = 0;
            for i in (0..LANE).step_by(8) {
                let word = |row: &[u8; LANE]| u64::from_le_bytes(row[i..i + 8].try_into().unwrap());
                x = _mm_crc32_u64(x, word(a));
                y = _mm_crc32_u64(y, word(b));
                z = _mm_crc32_u64(z, word(c));
            }
            let xy = _mm_set_epi64x(y as i64, x as i64);
            let sum = _mm_xor_si128(
                _mm_clmulepi64_si128::<0>(xy, factors),
                _mm_clmulepi64_si128::<0x11>(xy, factors),
            );
            crc = (_mm_crc32_u64(0, _mm_cvtsi128_si64(sum) as u64) ^ z) as u32;
        }
        // SAFETY: SSE4.2 is a prerequisite of fold. The remaining slice is
        // read-only and update reads only complete words plus individual bytes.
        unsafe { update(crc, tail) }
    }
}
