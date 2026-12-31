//! `GF(2^8)` arithmetic over irreducible polynomial `0x11D` (with `0x187` scalar helper)
//! and optional SIMD split-nibble LUT kernels (`vpshufb`, `vtbl1q`, `i8x16_swizzle`).

/// Primary irreducible polynomial (`x^8 + x^4 + x^3 + x^2 + 1`).
pub const POLY_0X11D: u16 = 0x11D;
/// Alternate irreducible polynomial (`x^8 + x^7 + x^2 + x + 1`).
pub const POLY_0X187: u16 = 0x187;

const fn build_tables(poly: u16) -> ([u8; 512], [u8; 256]) {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    let mut x: u16 = 1;
    let mut i = 0;
    while i < 255 {
        exp[i] = x as u8;
        exp[i + 255] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if (x & 0x100) != 0 {
            x ^= poly;
        }
        i += 1;
    }
    exp[510] = exp[0];
    exp[511] = exp[1];
    (exp, log)
}

const TABLES_11D: ([u8; 512], [u8; 256]) = build_tables(POLY_0X11D);

/// Multiply two elements in `GF(2^8)` with polynomial `0x11D`.
#[inline]
pub const fn gf_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    let la = TABLES_11D.1[a as usize] as usize;
    let lb = TABLES_11D.1[b as usize] as usize;
    TABLES_11D.0[la + lb]
}

/// Multiply two elements in `GF(2^8)` with an arbitrary degree-8 irreducible `poly`.
#[inline]
pub const fn gf_mul_poly(mut a: u8, mut b: u8, poly: u16) -> u8 {
    let mut p = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let carry = a & 0x80;
        a <<= 1;
        if carry != 0 {
            a ^= (poly & 0xFF) as u8;
        }
        b >>= 1;
        i += 1;
    }
    p
}

/// Multiplicative inverse in `GF(2^8)` (`0x11D`). Returns `0` for input `0`.
#[inline]
pub const fn gf_inv(a: u8) -> u8 {
    if a == 0 {
        return 0;
    }
    let la = TABLES_11D.1[a as usize] as usize;
    TABLES_11D.0[255 - la]
}

/// Divide `a / b` in `GF(2^8)` (`0x11D`). Returns zero for a zero divisor, like `gf_inv(0)`.
#[inline]
pub const fn gf_div(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    let la = TABLES_11D.1[a as usize] as usize;
    let lb = TABLES_11D.1[b as usize] as usize;
    TABLES_11D.0[la + 255 - lb]
}

/// Build split-nibble 16-byte lookup tables `(lo_lut, hi_lut)` for multiplying by `coeff`.
#[inline]
pub const fn build_nibble_luts(coeff: u8) -> ([u8; 16], [u8; 16]) {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut i = 0;
    while i < 16 {
        lo[i] = gf_mul(coeff, i as u8);
        hi[i] = gf_mul(coeff, (i as u8) << 4);
        i += 1;
    }
    (lo, hi)
}

/// Build an 8x8 bit-matrix representation for `GF(2^8)` multiplication by `coeff`
/// (compatible with affine byte-transform instructions such as GFNI).
#[inline]
pub const fn gf256_affine_matrix(coeff: u8) -> u64 {
    let mut m = 0u64;
    let mut out_bit = 0;
    while out_bit < 8 {
        let mut row = 0u8;
        let mut in_bit = 0;
        while in_bit < 8 {
            let prod = gf_mul(coeff, 1u8 << in_bit);
            if ((prod >> out_bit) & 1) != 0 {
                row |= 1u8 << in_bit;
            }
            in_bit += 1;
        }
        m |= (row as u64) << ((7 - out_bit) * 8);
        out_bit += 1;
    }
    m
}

/// Reference software evaluation of an affine bit-matrix (`out = M * x`).
#[inline]
pub const fn apply_affine_matrix(m: u64, x: u8) -> u8 {
    let mut out = 0u8;
    let mut out_bit = 0;
    while out_bit < 8 {
        let row = ((m >> ((7 - out_bit) * 8)) & 0xFF) as u8;
        let mut parity = 0u8;
        let mut in_bit = 0;
        while in_bit < 8 {
            if ((row >> in_bit) & 1) != 0 && ((x >> in_bit) & 1) != 0 {
                parity ^= 1;
            }
            in_bit += 1;
        }
        out |= parity << out_bit;
        out_bit += 1;
    }
    out
}

/// Compute `dst[i] ^= coeff * src[i]` over `GF(2^8)` (`0x11D`).
///
/// Uses split-nibble SIMD kernels when `--features simd` and target vector ISA are enabled,
/// producing bytes bit-for-bit identical to [`gf256_mul_add_scalar`].
#[inline]
pub fn gf256_mul_add_slice(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let n = dst.len().min(src.len());
    if coeff == 0 || n == 0 {
        return;
    }
    if coeff == 1 {
        for i in 0..n {
            dst[i] ^= src[i];
        }
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        // Safety: guarded by cfg(target_feature = "avx2") and min length `n`.
        unsafe { gf256_mul_add_avx2(&mut dst[..n], coeff, &src[..n]) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        unsafe { gf256_mul_add_neon(&mut dst[..n], coeff, &src[..n]) };
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        gf256_mul_add_wasm128(&mut dst[..n], coeff, &src[..n]);
        return;
    }
    #[allow(unreachable_code)]
    gf256_mul_add_scalar(&mut dst[..n], coeff, &src[..n]);
}

/// Scalar portable `dst[i] ^= coeff * src[i]` over `GF(2^8)` (`0x11D`).
#[inline]
pub fn gf256_mul_add_scalar(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let n = dst.len().min(src.len());
    if coeff == 0 {
        return;
    }
    let (lo, hi) = build_nibble_luts(coeff);
    for i in 0..n {
        let x = src[i];
        dst[i] ^= lo[(x & 0x0F) as usize] ^ hi[(x >> 4) as usize];
    }
}

/// Compute `dst[i] = coeff * src[i]` over `GF(2^8)` (`0x11D`).
#[inline]
pub fn gf256_mul_slice(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let n = dst.len().min(src.len());
    dst[..n].fill(0);
    gf256_mul_add_slice(&mut dst[..n], coeff, &src[..n]);
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn gf256_mul_add_avx2(dst: &mut [u8], coeff: u8, src: &[u8]) {
    use core::arch::x86_64::*;
    let (lo, hi) = build_nibble_luts(coeff);
    let lo128 = _mm_loadu_si128(lo.as_ptr() as *const __m128i);
    let hi128 = _mm_loadu_si128(hi.as_ptr() as *const __m128i);
    let lo_tbl = _mm256_broadcastsi128_si256(lo128);
    let hi_tbl = _mm256_broadcastsi128_si256(hi128);
    let mask = _mm256_set1_epi8(0x0F);

    let mut i = 0usize;
    while i + 32 <= dst.len() {
        let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
        let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
        let s_lo = _mm256_and_si256(s, mask);
        let s_hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask);
        let prod = _mm256_xor_si256(
            _mm256_shuffle_epi8(lo_tbl, s_lo),
            _mm256_shuffle_epi8(hi_tbl, s_hi),
        );
        _mm256_storeu_si256(
            dst.as_mut_ptr().add(i) as *mut __m256i,
            _mm256_xor_si256(d, prod),
        );
        i += 32;
    }
    if i < dst.len() {
        gf256_mul_add_scalar(&mut dst[i..], coeff, &src[i..]);
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
unsafe fn gf256_mul_add_neon(dst: &mut [u8], coeff: u8, src: &[u8]) {
    use core::arch::aarch64::*;
    let (lo, hi) = build_nibble_luts(coeff);
    let lo_tbl = vld1q_u8(lo.as_ptr());
    let hi_tbl = vld1q_u8(hi.as_ptr());
    let mask = vdupq_n_u8(0x0F);

    let mut i = 0usize;
    while i + 16 <= dst.len() {
        let s = vld1q_u8(src.as_ptr().add(i));
        let d = vld1q_u8(dst.as_ptr().add(i));
        let s_lo = vandq_u8(s, mask);
        let s_hi = vshrq_n_u8(s, 4);
        let prod = veorq_u8(vqtbl1q_u8(lo_tbl, s_lo), vqtbl1q_u8(hi_tbl, s_hi));
        vst1q_u8(dst.as_mut_ptr().add(i), veorq_u8(d, prod));
        i += 16;
    }
    if i < dst.len() {
        gf256_mul_add_scalar(&mut dst[i..], coeff, &src[i..]);
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
fn gf256_mul_add_wasm128(dst: &mut [u8], coeff: u8, src: &[u8]) {
    use core::arch::wasm32::*;
    let (lo, hi) = build_nibble_luts(coeff);
    // Safety: fixed 16-byte stack arrays.
    let lo_tbl = unsafe { v128_load(lo.as_ptr() as *const v128) };
    let hi_tbl = unsafe { v128_load(hi.as_ptr() as *const v128) };
    let mask = u8x16_splat(0x0F);

    let mut i = 0usize;
    while i + 16 <= dst.len() {
        let s = unsafe { v128_load(src.as_ptr().add(i) as *const v128) };
        let d = unsafe { v128_load(dst.as_ptr().add(i) as *const v128) };
        let s_lo = v128_and(s, mask);
        let s_hi = v128_and(u16x8_shr(s, 4), mask);
        let prod = v128_xor(u8x16_swizzle(lo_tbl, s_lo), u8x16_swizzle(hi_tbl, s_hi));
        unsafe { v128_store(dst.as_mut_ptr().add(i) as *mut v128, v128_xor(d, prod)) };
        i += 16;
    }
    if i < dst.len() {
        gf256_mul_add_scalar(&mut dst[i..], coeff, &src[i..]);
    }
}
