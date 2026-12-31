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

type Nibbles = ([u8; 16], [u8; 16]);
pub(crate) static LUTS: [Nibbles; 256] = {
    let mut tables = [([0; 16], [0; 16]); 256];
    let mut i = 0;
    while i < 256 {
        tables[i] = build_nibble_luts(i as u8);
        i += 1;
    }
    tables
};

/// Compute `dst[i] ^= coeff * src[i]` over the common prefix.
#[inline]
pub fn gf256_mul_add_slice(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let n = dst.len().min(src.len());
    transform::<true>(&mut dst[..n], coeff, Some(&src[..n]));
}

/// Compute `dst[i] = coeff * src[i]` over the common prefix.
#[inline]
pub fn gf256_mul_slice(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let n = dst.len().min(src.len());
    transform::<false>(&mut dst[..n], coeff, Some(&src[..n]));
}

/// Scale a pivot row without copying or aliasing a second slice.
#[inline]
pub(crate) fn scale(dst: &mut [u8], coeff: u8) {
    if coeff != 1 {
        transform::<false>(dst, coeff, None);
    }
}

// None means the input is the old destination, never an aliased reference.
#[inline]
fn transform<const ADD: bool>(dst: &mut [u8], coeff: u8, src: Option<&[u8]>) {
    if coeff == 0 {
        if !ADD {
            dst.fill(0);
        }
        return;
    }
    if coeff == 1 {
        if let Some(src) = src {
            if ADD {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d ^= s;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        return;
    }
    #[cfg(feature = "simd")]
    if dst.len() >= 16 && crate::simd::transform::<ADD>(dst, coeff, src) {
        return;
    }
    scalar::<ADD>(dst, coeff, src);
}

mod sealed {
    pub trait Sealed {}
}

/// Row kernels specialized once per codec call.
///
/// `Gfni512Ops` and `Avx2Ops` keep the other ISA out of the hot loop.
/// `GenericOps` covers every remaining host.
pub(crate) trait RowOps: Copy + sealed::Sealed {
    fn mul_add(&self, dst: &mut [u8], coeff: u8, src: &[u8]) {
        let n = dst.len().min(src.len());
        self.apply::<true>(&mut dst[..n], coeff, Some(&src[..n]));
    }

    fn mul(&self, dst: &mut [u8], coeff: u8, src: &[u8]) {
        let n = dst.len().min(src.len());
        self.apply::<false>(&mut dst[..n], coeff, Some(&src[..n]));
    }

    fn scale(&self, dst: &mut [u8], coeff: u8) {
        if coeff != 1 {
            self.apply::<false>(dst, coeff, None);
        }
    }

    fn apply<const ADD: bool>(&self, dst: &mut [u8], coeff: u8, src: Option<&[u8]>);
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn coeff_shortcut<const ADD: bool>(dst: &mut [u8], coeff: u8, src: Option<&[u8]>) -> bool {
    if coeff == 0 {
        if !ADD {
            dst.fill(0);
        }
        return true;
    }
    if coeff == 1 {
        if let Some(src) = src {
            if ADD {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d ^= s;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        return true;
    }
    false
}

/// GFNI 512-bit rows. Construct only when `kernel_id == KERNEL_GFNI512`.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[derive(Clone, Copy)]
pub(crate) struct Gfni512Ops;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
impl sealed::Sealed for Gfni512Ops {}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
impl RowOps for Gfni512Ops {
    #[inline(always)]
    fn apply<const ADD: bool>(&self, dst: &mut [u8], coeff: u8, src: Option<&[u8]>) {
        if coeff_shortcut::<ADD>(dst, coeff, src) {
            return;
        }
        if dst.len() >= 16 {
            // SAFETY: dispatch constructed `Gfni512Ops` only for the GFNI
            // 512-bit kernel. Slice lengths match the public mul helpers.
            unsafe {
                crate::simd::rows_gfni512::<ADD>(dst, coeff, src);
            }
            return;
        }
        scalar::<ADD>(dst, coeff, src);
    }
}

/// AVX2 shuffle rows. Construct only when `kernel_id == KERNEL_AVX2`.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2Ops;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
impl sealed::Sealed for Avx2Ops {}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
impl RowOps for Avx2Ops {
    #[inline(always)]
    fn apply<const ADD: bool>(&self, dst: &mut [u8], coeff: u8, src: Option<&[u8]>) {
        if coeff_shortcut::<ADD>(dst, coeff, src) {
            return;
        }
        if dst.len() >= 32 {
            // SAFETY: dispatch constructed `Avx2Ops` only for the AVX2 kernel.
            unsafe {
                crate::simd::rows_avx2::<ADD>(dst, coeff, src);
            }
            return;
        }
        if dst.len() >= 16 {
            // SAFETY: same AVX2 host. Short rows use the 128-bit kernel.
            unsafe {
                crate::simd::rows_avx2_short::<ADD>(dst, coeff, src);
            }
            return;
        }
        scalar::<ADD>(dst, coeff, src);
    }
}

/// Remaining hosts, including non-x86 SIMD and scalar builds.
#[derive(Clone, Copy)]
pub(crate) struct GenericOps(SliceKernel);

impl GenericOps {
    #[inline]
    pub(crate) fn detect() -> Self {
        Self(SliceKernel::detect())
    }
}

impl sealed::Sealed for GenericOps {}

impl RowOps for GenericOps {
    #[inline(always)]
    fn apply<const ADD: bool>(&self, dst: &mut [u8], coeff: u8, src: Option<&[u8]>) {
        self.0.apply::<ADD>(dst, coeff, src);
    }
}

/// Host kernel resolved once for a codec call, then reused by every row.
#[derive(Clone, Copy)]
pub(crate) struct SliceKernel {
    #[cfg(feature = "simd")]
    rows: crate::simd::ResolvedRows,
}

impl SliceKernel {
    #[inline]
    pub(crate) fn detect() -> Self {
        #[cfg(feature = "simd")]
        {
            Self {
                rows: crate::simd::ResolvedRows::detect(),
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            Self {}
        }
    }

    // None means the input is the old destination, never an aliased reference.
    #[inline]
    fn apply<const ADD: bool>(self, dst: &mut [u8], coeff: u8, src: Option<&[u8]>) {
        if coeff == 0 {
            if !ADD {
                dst.fill(0);
            }
            return;
        }
        if coeff == 1 {
            if let Some(src) = src {
                if ADD {
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d ^= s;
                    }
                } else {
                    dst.copy_from_slice(src);
                }
            }
            return;
        }
        #[cfg(feature = "simd")]
        if dst.len() >= 16 && self.rows.apply::<ADD>(dst, coeff, src) {
            return;
        }
        scalar::<ADD>(dst, coeff, src);
    }
}

/// Portable reference implementation.
pub fn gf256_mul_add_scalar(dst: &mut [u8], coeff: u8, src: &[u8]) {
    let n = dst.len().min(src.len());
    scalar::<true>(&mut dst[..n], coeff, Some(&src[..n]));
}

#[inline]
pub(crate) fn scalar<const ADD: bool>(dst: &mut [u8], coeff: u8, src: Option<&[u8]>) {
    let (lo, hi) = &LUTS[coeff as usize];
    for (i, d) in dst.iter_mut().enumerate() {
        let x = src.map_or(*d, |s| s[i]);
        let product = lo[(x & 15) as usize] ^ hi[(x >> 4) as usize];
        *d = if ADD { *d ^ product } else { product };
    }
}
