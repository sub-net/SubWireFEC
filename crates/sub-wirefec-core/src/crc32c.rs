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

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const MODE_SCALAR: u8 = 1;
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const MODE_SSE42: u8 = 2;
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const MODE_PCLMUL: u8 = 3;
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const MODE_VPCLMUL256: u8 = 4;
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const MODE_VPCLMUL512: u8 = 5;

#[cfg(all(
    feature = "simd",
    feature = "std",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
const MODE_INIT: u8 = 0;

#[cfg(all(
    feature = "simd",
    feature = "std",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
static CRC_MODE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(MODE_INIT);

#[cfg(all(
    feature = "simd",
    not(feature = "std"),
    target_arch = "x86_64",
    target_feature = "sse2"
))]
const CRC_MODE: u8 = detect_crc_mode_const();

// Keep the crate-private `has` re-export live on no_std, where detection is
// compile-time and the std initializer is absent.
#[cfg(all(
    feature = "simd",
    not(feature = "std"),
    target_arch = "x86_64",
    target_feature = "sse2"
))]
const _: bool = crate::simd::x86::has!("sse2");

#[cfg(all(
    feature = "simd",
    not(feature = "std"),
    target_arch = "x86_64",
    target_feature = "sse2"
))]
const fn detect_crc_mode_const() -> u8 {
    if !cfg!(target_feature = "sse4.2") {
        MODE_SCALAR
    } else if cfg!(target_feature = "vpclmulqdq")
        && cfg!(target_feature = "pclmulqdq")
        && cfg!(target_feature = "avx512f")
        && cfg!(target_feature = "avx512bw")
        && cfg!(target_feature = "avx512vl")
        && cfg!(target_feature = "avx2")
        && cfg!(target_feature = "avx")
    {
        MODE_VPCLMUL512
    } else if cfg!(target_feature = "vpclmulqdq")
        && cfg!(target_feature = "pclmulqdq")
        && cfg!(target_feature = "avx2")
        && cfg!(target_feature = "avx")
    {
        MODE_VPCLMUL256
    } else if cfg!(target_feature = "pclmulqdq") {
        MODE_PCLMUL
    } else {
        MODE_SSE42
    }
}

#[cfg(all(
    feature = "simd",
    feature = "std",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
#[cold]
#[inline(never)]
fn init_crc_mode() -> u8 {
    use crate::simd::x86::has;
    let mode = if !has!("sse4.2") {
        MODE_SCALAR
    } else if has!("vpclmulqdq")
        && has!("pclmulqdq")
        && has!("avx512f")
        && has!("avx512bw")
        && has!("avx512vl")
        && has!("avx2")
        && has!("avx")
    {
        MODE_VPCLMUL512
    } else if has!("vpclmulqdq") && has!("pclmulqdq") && has!("avx2") && has!("avx") {
        MODE_VPCLMUL256
    } else if has!("pclmulqdq") {
        MODE_PCLMUL
    } else {
        MODE_SSE42
    };
    CRC_MODE.store(mode, core::sync::atomic::Ordering::Relaxed);
    mode
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn crc_mode() -> u8 {
    #[cfg(feature = "std")]
    {
        CRC_MODE.load(core::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(feature = "std"))]
    {
        CRC_MODE
    }
}

/// Update a running CRC32C value with `bytes`.
#[inline]
pub fn crc32c_update(crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        let mode = crc_mode();
        match mode {
            MODE_PCLMUL => {
                // SAFETY: MODE_PCLMUL implies SSE4.2 and PCLMULQDQ. Only complete,
                // read-only byte chunks are used.
                unsafe {
                    if bytes.len() >= 3 * x86::LANE {
                        !x86::fold(!crc, bytes)
                    } else {
                        !x86::update(!crc, bytes)
                    }
                }
            }
            MODE_VPCLMUL512 => {
                // SAFETY: MODE_VPCLMUL512 implies SSE4.2, PCLMULQDQ, VPCLMULQDQ,
                // AVX-512F/BW/VL, AVX2 and AVX. Only complete, read-only chunks
                // are used.
                unsafe {
                    if bytes.len() >= 1024 {
                        fold_vpclmul512(crc, bytes)
                    } else if bytes.len() >= 512 {
                        fold_vpclmul256(crc, bytes)
                    } else {
                        !x86::update(!crc, bytes)
                    }
                }
            }
            _ => crc32c_update_x86_fallback(mode, crc, bytes),
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
    {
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
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline(never)]
fn crc32c_update_x86_fallback(mode: u8, crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(feature = "std")]
    let mode = if mode == MODE_INIT {
        init_crc_mode()
    } else {
        mode
    };
    if mode == MODE_PCLMUL {
        // SAFETY: MODE_PCLMUL implies SSE4.2 and PCLMULQDQ. Only complete,
        // read-only byte chunks are used.
        unsafe {
            if bytes.len() >= 3 * x86::LANE {
                return !x86::fold(!crc, bytes);
            }
            return !x86::update(!crc, bytes);
        }
    }
    if mode == MODE_VPCLMUL512 {
        // SAFETY: MODE_VPCLMUL512 implies SSE4.2, PCLMULQDQ, VPCLMULQDQ,
        // AVX-512F/BW/VL, AVX2 and AVX. Only complete, read-only chunks
        // are used.
        unsafe {
            if bytes.len() >= 1024 {
                return fold_vpclmul512(crc, bytes);
            }
            if bytes.len() >= 512 {
                return fold_vpclmul256(crc, bytes);
            }
            return !x86::update(!crc, bytes);
        }
    }
    if mode == MODE_VPCLMUL256 {
        // SAFETY: MODE_VPCLMUL256 implies SSE4.2, PCLMULQDQ, VPCLMULQDQ, AVX2
        // and AVX. Only complete, read-only byte chunks are used.
        unsafe {
            if bytes.len() >= 512 {
                return fold_vpclmul256(crc, bytes);
            }
            return !x86::update(!crc, bytes);
        }
    }
    if mode == MODE_SSE42 {
        // SAFETY: MODE_SSE42 implies SSE4.2. Only complete, read-only byte
        // chunks are used.
        unsafe {
            return !x86::update(!crc, bytes);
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
#[inline(never)]
unsafe fn fold_vpclmul512(crc: u32, bytes: &[u8]) -> u32 {
    let n16 = bytes.len() & !15;
    let (body, tail) = bytes.split_at(n16);
    // SAFETY: caller selected MODE_VPCLMUL512. Body length is a multiple of 16
    // and at least 1024.
    let mid = unsafe { x86::fold512(!crc, body) };
    if tail.is_empty() {
        !mid
    } else {
        // SAFETY: SSE4.2 remains available for the short tail.
        unsafe { !x86::update(mid, tail) }
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline(never)]
unsafe fn fold_vpclmul256(crc: u32, bytes: &[u8]) -> u32 {
    let n16 = bytes.len() & !15;
    let (body, tail) = bytes.split_at(n16);
    // SAFETY: caller selected MODE_VPCLMUL256 or MODE_VPCLMUL512. Body length
    // is a multiple of 16 and at least 512.
    let mid = unsafe { x86::fold256(!crc, body) };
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
    pub(super) const LANE: usize = 224;

    // Reflected CRC32C fold constants: reflect33(x^E mod P) for the matching
    // bit distance. Pair order is (x^(D+32), x^(D-32)).
    const K128_LO: i64 = 0xf20c_0dfe;
    const K128_HI: i64 = 0x1_4cd0_0bd6;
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

#[cfg(all(
    test,
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
mod fold_path_tests {
    use super::{crc32c_update, scalar};

    fn patterned(n: usize) -> [u8; 1408] {
        let mut bytes = [0u8; 1408];
        let mut i = 0;
        while i < n {
            bytes[i] = ((i * 179) ^ (i >> 3)) as u8;
            i += 1;
        }
        bytes
    }

    fn finish_tail(mid: u32, tail: &[u8]) -> u32 {
        if tail.is_empty() {
            !mid
        } else {
            // SAFETY: tests that call this already checked SSE4.2.
            unsafe { !super::x86::update(mid, tail) }
        }
    }

    #[test]
    fn three_chain_fold_matches_scalar() {
        use crate::simd::x86::has;
        if !(has!("sse4.2") && has!("pclmulqdq")) {
            return;
        }
        let seed = 0x9876_5432;
        for n in [672, 673, 896, 1400] {
            let bytes = patterned(n);
            let s = &bytes[..n];
            // SAFETY: SSE4.2 and PCLMULQDQ checked above. `fold` reads only
            // complete 8-byte words and remaining bytes from `s`.
            let got = unsafe { !super::x86::fold(!seed, s) };
            assert_eq!(got, scalar(seed, s), "3-chain n={n}");
            assert_eq!(crc32c_update(seed, s), scalar(seed, s), "dispatch n={n}");
        }
    }

    #[test]
    fn fold256_matches_scalar() {
        use crate::simd::x86::has;
        if !(has!("sse4.2")
            && has!("pclmulqdq")
            && has!("vpclmulqdq")
            && has!("avx2")
            && has!("avx"))
        {
            return;
        }
        let seed = 0x9876_5432;
        for n in [512, 513, 1023] {
            let bytes = patterned(n);
            let s = &bytes[..n];
            let n16 = n & !15;
            let (body, tail) = s.split_at(n16);
            // SAFETY: VPCLMULQDQ, AVX2 and AVX checked above. Body length is a
            // multiple of 16 and at least 512.
            let mid = unsafe { super::x86::fold256(!seed, body) };
            assert_eq!(finish_tail(mid, tail), scalar(seed, s), "fold256 n={n}");
        }
    }

    #[test]
    fn fold512_matches_scalar() {
        use crate::simd::x86::has;
        if !(has!("sse4.2")
            && has!("pclmulqdq")
            && has!("vpclmulqdq")
            && has!("avx512f")
            && has!("avx512bw")
            && has!("avx512vl"))
        {
            return;
        }
        let seed = 0x9876_5432;
        for n in [1024, 1025, 1400] {
            let bytes = patterned(n);
            let s = &bytes[..n];
            let n16 = n & !15;
            let (body, tail) = s.split_at(n16);
            // SAFETY: VPCLMULQDQ and AVX-512F/BW/VL checked above. Body length
            // is a multiple of 16 and at least 1024.
            let mid = unsafe { super::x86::fold512(!seed, body) };
            assert_eq!(finish_tail(mid, tail), scalar(seed, s), "fold512 n={n}");
        }
    }
}
