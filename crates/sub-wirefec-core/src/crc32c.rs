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
            // SAFETY: SSE4.2 verified. Folding also checks PCLMULQDQ or
            // VPCLMULQDQ. Only complete, read-only byte chunks are used.
            unsafe {
                if bytes.len() >= 256 && has!("pclmulqdq") {
                    return fold_pclmul(crc, bytes);
                }
                return !x86::update(!crc, bytes);
            }
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        if aarch64_crc::available() {
            // SAFETY: CRC feature detected or compiled in. The kernel reads
            // only complete words and remaining bytes from `bytes`.
            unsafe {
                return !aarch64_crc::update(!crc, bytes);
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
unsafe fn fold_pclmul(crc: u32, bytes: &[u8]) -> u32 {
    use crate::simd::x86::has;
    let n16 = bytes.len() & !15;
    let (body, tail) = bytes.split_at(n16);
    // SAFETY: caller checked SSE4.2 and PCLMULQDQ. VPCLMUL paths also check
    // AVX2 or AVX-512F/BW/VL. Body length is a multiple of 16 and at least 256.
    let mid = unsafe {
        if has!("vpclmulqdq")
            && has!("avx512f")
            && has!("avx512bw")
            && has!("avx512vl")
            && body.len() >= 1024
        {
            x86::fold512(!crc, body)
        } else if has!("vpclmulqdq") && has!("avx2") && has!("avx") && body.len() >= 512 {
            x86::fold256(!crc, body)
        } else {
            x86::fold128(!crc, body)
        }
    };
    if tail.is_empty() {
        !mid
    } else {
        // SAFETY: SSE4.2 remains available for the short tail.
        unsafe { !x86::update(mid, tail) }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use core::arch::x86_64::*;

    // Reflected CRC32C fold constants: reflect33(x^E mod P) for the matching
    // bit distance. Pair order is (x^(D+32), x^(D-32)).
    const K128_LO: i64 = 0xf20c_0dfe;
    const K128_HI: i64 = 0x1_4cd0_0bd6;
    const K512_LO: i64 = 0x740e_ef02;
    const K512_HI: i64 = 0x9e4a_ddf8;
    const K1024_LO: i64 = 0x6992_cea2;
    const K1024_HI: i64 = 0x0d3b_6092;
    const K2048_LO: i64 = 0xdcb1_7aa4;
    const K2048_HI: i64 = 0xb9e0_2b86;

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

    #[target_feature(enable = "sse4.2,pclmulqdq")]
    pub(super) unsafe fn fold128(crc_inv: u32, bytes: &[u8]) -> u32 {
        assert!(bytes.len() >= 16 && bytes.len().is_multiple_of(16));
        // SAFETY: SSE4.2 and PCLMULQDQ enabled. Every load is a complete
        // 16-byte chunk inside `bytes`.
        unsafe {
            let k = _mm_set_epi64x(K128_HI, K128_LO);
            let mut x = _mm_xor_si128(
                _mm_loadu_si128(bytes.as_ptr().cast()),
                _mm_cvtsi32_si128(crc_inv as i32),
            );
            let mut i = 16;
            if bytes.len() >= 64 {
                let mut x0 = x;
                let mut x1 = _mm_loadu_si128(bytes.as_ptr().add(16).cast());
                let mut x2 = _mm_loadu_si128(bytes.as_ptr().add(32).cast());
                let mut x3 = _mm_loadu_si128(bytes.as_ptr().add(48).cast());
                let k4 = _mm_set_epi64x(K512_HI, K512_LO);
                i = 64;
                while i + 64 <= bytes.len() {
                    x0 = fold_one(x0, _mm_loadu_si128(bytes.as_ptr().add(i).cast()), k4);
                    x1 = fold_one(x1, _mm_loadu_si128(bytes.as_ptr().add(i + 16).cast()), k4);
                    x2 = fold_one(x2, _mm_loadu_si128(bytes.as_ptr().add(i + 32).cast()), k4);
                    x3 = fold_one(x3, _mm_loadu_si128(bytes.as_ptr().add(i + 48).cast()), k4);
                    i += 64;
                }
                x = fold_one(x0, x1, k);
                x = fold_one(x, x2, k);
                x = fold_one(x, x3, k);
            }
            while i + 16 <= bytes.len() {
                x = fold_one(x, _mm_loadu_si128(bytes.as_ptr().add(i).cast()), k);
                i += 16;
            }
            reduce16(x)
        }
    }

    #[target_feature(enable = "sse4.2,pclmulqdq,vpclmulqdq,avx,avx2")]
    pub(super) unsafe fn fold256(crc_inv: u32, bytes: &[u8]) -> u32 {
        assert!(bytes.len() >= 128 && bytes.len().is_multiple_of(16));
        // SAFETY: AVX2 and VPCLMULQDQ enabled. Loads are complete 32-byte chunks.
        unsafe {
            let mut v0 = _mm256_loadu_si256(bytes.as_ptr().cast());
            let mut v1 = _mm256_loadu_si256(bytes.as_ptr().add(32).cast());
            let mut v2 = _mm256_loadu_si256(bytes.as_ptr().add(64).cast());
            let mut v3 = _mm256_loadu_si256(bytes.as_ptr().add(96).cast());
            v0 = _mm256_xor_si256(
                v0,
                _mm256_zextsi128_si256(_mm_cvtsi32_si128(crc_inv as i32)),
            );
            let k = _mm256_set_epi64x(K1024_HI, K1024_LO, K1024_HI, K1024_LO);
            let mut i = 128;
            while i + 128 <= bytes.len() {
                v0 = fold_one256(v0, _mm256_loadu_si256(bytes.as_ptr().add(i).cast()), k);
                v1 = fold_one256(v1, _mm256_loadu_si256(bytes.as_ptr().add(i + 32).cast()), k);
                v2 = fold_one256(v2, _mm256_loadu_si256(bytes.as_ptr().add(i + 64).cast()), k);
                v3 = fold_one256(v3, _mm256_loadu_si256(bytes.as_ptr().add(i + 96).cast()), k);
                i += 128;
            }
            let k128 = _mm_set_epi64x(K128_HI, K128_LO);
            let mut x = _mm256_castsi256_si128(v0);
            x = fold_one(x, _mm256_extracti128_si256::<1>(v0), k128);
            x = fold_one(x, _mm256_castsi256_si128(v1), k128);
            x = fold_one(x, _mm256_extracti128_si256::<1>(v1), k128);
            x = fold_one(x, _mm256_castsi256_si128(v2), k128);
            x = fold_one(x, _mm256_extracti128_si256::<1>(v2), k128);
            x = fold_one(x, _mm256_castsi256_si128(v3), k128);
            x = fold_one(x, _mm256_extracti128_si256::<1>(v3), k128);
            while i + 16 <= bytes.len() {
                x = fold_one(x, _mm_loadu_si128(bytes.as_ptr().add(i).cast()), k128);
                i += 16;
            }
            reduce16(x)
        }
    }

    #[target_feature(enable = "sse4.2,pclmulqdq,vpclmulqdq,avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn fold512(crc_inv: u32, bytes: &[u8]) -> u32 {
        assert!(bytes.len() >= 256 && bytes.len().is_multiple_of(16));
        // SAFETY: AVX-512F/BW/VL and VPCLMULQDQ enabled. Loads are complete
        // 64-byte chunks.
        unsafe {
            let mut v0 = _mm512_loadu_si512(bytes.as_ptr().cast());
            let mut v1 = _mm512_loadu_si512(bytes.as_ptr().add(64).cast());
            let mut v2 = _mm512_loadu_si512(bytes.as_ptr().add(128).cast());
            let mut v3 = _mm512_loadu_si512(bytes.as_ptr().add(192).cast());
            v0 = _mm512_xor_si512(
                v0,
                _mm512_zextsi128_si512(_mm_cvtsi32_si128(crc_inv as i32)),
            );
            let k = _mm512_set_epi64(
                K2048_HI, K2048_LO, K2048_HI, K2048_LO, K2048_HI, K2048_LO, K2048_HI, K2048_LO,
            );
            let mut i = 256;
            while i + 256 <= bytes.len() {
                v0 = fold_one512(v0, _mm512_loadu_si512(bytes.as_ptr().add(i).cast()), k);
                v1 = fold_one512(v1, _mm512_loadu_si512(bytes.as_ptr().add(i + 64).cast()), k);
                v2 = fold_one512(
                    v2,
                    _mm512_loadu_si512(bytes.as_ptr().add(i + 128).cast()),
                    k,
                );
                v3 = fold_one512(
                    v3,
                    _mm512_loadu_si512(bytes.as_ptr().add(i + 192).cast()),
                    k,
                );
                i += 256;
            }
            let k128 = _mm_set_epi64x(K128_HI, K128_LO);
            let mut x = _mm512_castsi512_si128(v0);
            x = fold_one(x, _mm512_extracti32x4_epi32::<1>(v0), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<2>(v0), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<3>(v0), k128);
            x = fold_one(x, _mm512_castsi512_si128(v1), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<1>(v1), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<2>(v1), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<3>(v1), k128);
            x = fold_one(x, _mm512_castsi512_si128(v2), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<1>(v2), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<2>(v2), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<3>(v2), k128);
            x = fold_one(x, _mm512_castsi512_si128(v3), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<1>(v3), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<2>(v3), k128);
            x = fold_one(x, _mm512_extracti32x4_epi32::<3>(v3), k128);
            while i + 16 <= bytes.len() {
                x = fold_one(x, _mm_loadu_si128(bytes.as_ptr().add(i).cast()), k128);
                i += 16;
            }
            reduce16(x)
        }
    }

    #[target_feature(enable = "pclmulqdq")]
    unsafe fn fold_one(a: __m128i, b: __m128i, k: __m128i) -> __m128i {
        _mm_xor_si128(
            _mm_xor_si128(b, _mm_clmulepi64_si128::<0x00>(a, k)),
            _mm_clmulepi64_si128::<0x11>(a, k),
        )
    }

    #[target_feature(enable = "vpclmulqdq,avx2")]
    unsafe fn fold_one256(a: __m256i, b: __m256i, k: __m256i) -> __m256i {
        _mm256_xor_si256(
            _mm256_xor_si256(b, _mm256_clmulepi64_epi128::<0x00>(a, k)),
            _mm256_clmulepi64_epi128::<0x11>(a, k),
        )
    }

    #[target_feature(enable = "vpclmulqdq,avx512f")]
    unsafe fn fold_one512(a: __m512i, b: __m512i, k: __m512i) -> __m512i {
        _mm512_xor_si512(
            _mm512_xor_si512(b, _mm512_clmulepi64_epi128::<0x00>(a, k)),
            _mm512_clmulepi64_epi128::<0x11>(a, k),
        )
    }

    #[target_feature(enable = "sse4.2")]
    unsafe fn reduce16(x: __m128i) -> u32 {
        // The folded 16-byte state is an equivalent message. CRC32C of that
        // message with a zero initial register, then inverted, matches the
        // original checksum.
        let lo = _mm_cvtsi128_si64(x) as u64;
        let hi = _mm_extract_epi64::<1>(x) as u64;
        let crc = _mm_crc32_u64(0, lo);
        _mm_crc32_u64(crc, hi) as u32
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64_crc {
    pub(super) fn available() -> bool {
        #[cfg(feature = "std")]
        {
            std::arch::is_aarch64_feature_detected!("crc")
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(target_feature = "crc")
        }
    }

    #[target_feature(enable = "crc")]
    pub(super) unsafe fn update(mut crc: u32, bytes: &[u8]) -> u32 {
        use core::arch::aarch64::{__crc32cb, __crc32cd};
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            crc = __crc32cd(crc, u64::from_le_bytes(*word));
        }
        for &b in tail {
            crc = __crc32cb(crc, b);
        }
        crc
    }
}
