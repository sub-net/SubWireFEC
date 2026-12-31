//! GF(256) row transforms. Source and destination are disjoint, or the input
//! is loaded from the destination before the in-place store.

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) mod x86 {
    use crate::gf256::{gf256_affine_matrix, scalar, LUTS};
    use core::arch::x86_64::*;

    static MATRICES: [u64; 256] = {
        let mut a = [0; 256];
        let mut i = 0;
        while i < 256 {
            a[i] = gf256_affine_matrix(i as u8);
            i += 1;
        }
        a
    };

    // Compile-time constants on bare metal, cached CPUID results with std.
    macro_rules! has {
        ($isa:tt) => {{
            #[cfg(feature = "std")]
            {
                std::is_x86_feature_detected!($isa)
            }
            #[cfg(not(feature = "std"))]
            {
                cfg!(target_feature = $isa)
            }
        }};
    }
    pub(crate) use has;

    #[cfg(feature = "std")]
    const K_NONE: u8 = 0;
    pub(super) const K_GFNI512: u8 = 1;
    const K_GFNI256: u8 = 2;
    const K_GFNI128: u8 = 3;
    const K_AVX2: u8 = 4;
    const K_SHUFFLE128: u8 = 5;
    const K_SSE2: u8 = 6;

    #[cfg(feature = "std")]
    static KERNEL: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(K_NONE);

    #[inline(always)]
    fn detect_kernel() -> u8 {
        if has!("gfni") {
            if has!("avx512f") && has!("avx512bw") && has!("avx512vl") {
                K_GFNI512
            } else if has!("avx2") {
                K_GFNI256
            } else {
                K_GFNI128
            }
        } else if has!("avx2") {
            K_AVX2
        } else if has!("ssse3") && has!("sse4.1") {
            K_SHUFFLE128
        } else {
            K_SSE2
        }
    }

    #[inline(always)]
    pub(crate) fn kernel() -> u8 {
        #[cfg(feature = "std")]
        {
            use core::sync::atomic::Ordering;
            let cached = KERNEL.load(Ordering::Relaxed);
            if cached != K_NONE {
                return cached;
            }
            let selected = detect_kernel();
            KERNEL.store(selected, Ordering::Relaxed);
            selected
        }
        #[cfg(not(feature = "std"))]
        {
            detect_kernel()
        }
    }

    #[inline(always)]
    pub(super) fn transform<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) -> bool {
        transform_with::<ADD>(kernel(), dst, c, src)
    }

    #[inline(always)]
    pub(super) fn transform_with<const ADD: bool>(
        selected: u8,
        dst: &mut [u8],
        c: u8,
        src: Option<&[u8]>,
    ) -> bool {
        // SAFETY: `selected` is a detected kernel ID. The kernels operate on
        // complete unaligned chunks of disjoint slices or in place. Short GFNI
        // and AVX2 rows stay on a 128-bit kernel.
        unsafe {
            // Keep the AVX-512 host path to one cached compare. LLVM otherwise
            // turns the dense kernel IDs into an indirect jump table.
            if selected == K_GFNI512 {
                gfni512::<ADD>(dst, c, src);
            } else {
                dispatch_rest::<ADD>(selected, dst, c, src);
            }
        }
        true
    }

    #[inline(never)]
    unsafe fn dispatch_rest<const ADD: bool>(
        selected: u8,
        dst: &mut [u8],
        c: u8,
        src: Option<&[u8]>,
    ) {
        // SAFETY: `selected` is a detected kernel ID. Each callee requires
        // those CPU features and the same slice invariants as `transform`.
        unsafe {
            if selected == K_AVX2 {
                // AVX2 hosts skip the failed GFNI compares. Short rows stay
                // on a 128-bit kernel.
                if dst.len() >= 32 {
                    avx2::<ADD>(dst, c, src);
                } else if has!("ssse3") && has!("sse4.1") {
                    shuffle128::<ADD>(dst, c, src);
                } else {
                    sse2::<ADD>(dst, c, src);
                }
            } else if selected == K_GFNI256 && dst.len() >= 32 {
                gfni256::<ADD>(dst, c, src);
            } else if selected == K_GFNI256 || selected == K_GFNI128 {
                gfni128::<ADD>(dst, c, src);
            } else if selected == K_SHUFFLE128 && has!("ssse3") && has!("sse4.1") {
                shuffle128::<ADD>(dst, c, src);
            } else {
                sse2::<ADD>(dst, c, src);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
    unsafe fn gfni512<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        let matrix = _mm512_set1_epi64(MATRICES[c as usize] as i64);
        assert!(src.is_none_or(|s| s.len() >= dst.len()));
        // SAFETY: dispatch established AVX-512F/BW/VL and GFNI. For each
        // disjoint chunk, unaligned accesses cover only its valid bytes.
        // Partial loads/stores mask out the tail. None reuses d before writing.
        unsafe {
            let mut i = 0;
            while i + 64 <= dst.len() {
                let d = dst.as_mut_ptr().add(i);
                let s = src.map_or(d.cast_const(), |s| s.as_ptr().add(i));
                let x = _mm512_loadu_si512(s.cast());
                let mut y = _mm512_gf2p8affine_epi64_epi8::<0>(x, matrix);
                if ADD {
                    y = _mm512_xor_si512(y, _mm512_loadu_si512(d.cast()));
                }
                _mm512_storeu_si512(d.cast(), y);
                i += 64;
            }
            if i < dst.len() {
                let mask = (1u64 << (dst.len() - i)) - 1;
                let d = dst.as_mut_ptr().add(i);
                let s = src.map_or(d.cast_const(), |s| s.as_ptr().add(i));
                let x = _mm512_maskz_loadu_epi8(mask, s.cast());
                let mut y = _mm512_gf2p8affine_epi64_epi8::<0>(x, matrix);
                if ADD {
                    y = _mm512_xor_si512(y, _mm512_maskz_loadu_epi8(mask, d.cast()));
                }
                _mm512_mask_storeu_epi8(d.cast(), mask, y);
            }
        }
    }

    // Share unaligned access and tail handling between 128- and 256-bit paths.
    macro_rules! rows {
        ($dst:ident,$src:ident,$c:ident,$width:literal,$load:ident,$store:ident,$xor:ident, |$x:ident| $product:expr) => {{
            assert!($src.is_none_or(|s| s.len() >= $dst.len()));
            let mut i = 0;
            while i + $width <= $dst.len() {
                // SAFETY: each target_feature caller is dispatched above. The
                // loop bounds both unaligned vectors. The optional source is
                // disjoint, otherwise the load precedes the in-place store.
                unsafe {
                    let d = $dst.as_mut_ptr().add(i);
                    let s = $src.map_or(d.cast_const(), |s| s.as_ptr().add(i));
                    let $x = $load(s.cast());
                    let mut y = $product;
                    if ADD {
                        y = $xor(y, $load(d.cast()));
                    }
                    $store(d.cast(), y);
                }
                i += $width;
            }
            scalar::<ADD>(&mut $dst[i..], $c, $src.map(|s| &s[i..]));
        }};
    }

    #[target_feature(enable = "gfni,avx2")]
    unsafe fn gfni256<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        let m = _mm256_set1_epi64x(MATRICES[c as usize] as i64);
        rows!(
            dst,
            src,
            c,
            32,
            _mm256_loadu_si256,
            _mm256_storeu_si256,
            _mm256_xor_si256,
            |x| _mm256_gf2p8affine_epi64_epi8::<0>(x, m)
        );
    }

    #[target_feature(enable = "gfni")]
    unsafe fn gfni128<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        let m = _mm_set1_epi64x(MATRICES[c as usize] as i64);
        rows!(
            dst,
            src,
            c,
            16,
            _mm_loadu_si128,
            _mm_storeu_si128,
            _mm_xor_si128,
            |x| _mm_gf2p8affine_epi64_epi8::<0>(x, m)
        );
    }

    #[target_feature(enable = "avx2")]
    unsafe fn avx2<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        let (lo, hi) = &LUTS[c as usize];
        // SAFETY: AVX2 checked by dispatch. Read-only 16-byte tables are
        // separate from the destination and loadu has no alignment requirement.
        let (l, h) = unsafe {
            (
                _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr().cast())),
                _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr().cast())),
            )
        };
        let mask = _mm256_set1_epi8(15);
        rows!(
            dst,
            src,
            c,
            32,
            _mm256_loadu_si256,
            _mm256_storeu_si256,
            _mm256_xor_si256,
            |x| _mm256_xor_si256(
                _mm256_shuffle_epi8(l, _mm256_and_si256(x, mask)),
                _mm256_shuffle_epi8(h, _mm256_and_si256(_mm256_srli_epi16::<4>(x), mask))
            )
        );
    }

    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn shuffle128<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        let (lo, hi) = &LUTS[c as usize];
        // SAFETY: SSSE3/SSE4.1 checked by dispatch. Both read-only tables are
        // 16 bytes, disjoint from dst and loaded without alignment requirements.
        let (l, h) = unsafe {
            (
                _mm_loadu_si128(lo.as_ptr().cast()),
                _mm_loadu_si128(hi.as_ptr().cast()),
            )
        };
        let mask = _mm_set1_epi8(15);
        rows!(
            dst,
            src,
            c,
            16,
            _mm_loadu_si128,
            _mm_storeu_si128,
            _mm_xor_si128,
            |x| _mm_xor_si128(
                _mm_shuffle_epi8(l, _mm_and_si128(x, mask)),
                _mm_shuffle_epi8(h, _mm_and_si128(_mm_srli_epi16::<4>(x), mask))
            )
        );
    }

    #[target_feature(enable = "sse2")]
    unsafe fn sse2<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // Without PSHUFB, multiply 16 lanes by repeated doubling modulo 0x11d.
        let zero = _mm_setzero_si128();
        let poly = _mm_set1_epi8(0x1d);
        rows!(
            dst,
            src,
            c,
            16,
            _mm_loadu_si128,
            _mm_storeu_si128,
            _mm_xor_si128,
            |x| {
                let mut acc = zero;
                let mut v = x;
                let mut bits = c;
                while bits != 0 {
                    if bits & 1 != 0 {
                        acc = _mm_xor_si128(acc, v);
                    }
                    v = _mm_xor_si128(
                        _mm_add_epi8(v, v),
                        _mm_and_si128(_mm_cmpgt_epi8(zero, v), poly),
                    );
                    bits >>= 1;
                }
                acc
            }
        );
    }
    #[cfg(all(test, feature = "std"))]
    #[test]
    fn simd_parity_all_host_kernels_exhaustive() {
        let src: [u8; 331] = core::array::from_fn(|i| i as u8);
        let src = &src[1..];
        for c in 0..=255 {
            let mut expected = [0; 330];
            for (x, y) in src.iter().zip(&mut expected) {
                *y = crate::gf_mul_poly(c, *x, crate::POLY_0X11D);
            }
            macro_rules! check {
                ($kernel:ident, $enabled:expr) => {
                    if $enabled {
                        let mut out = [0x67; 332];
                        // SAFETY: each invocation checks its CPU features.
                        // Both unaligned ranges have 330 bytes. In-place scale
                        // reads before writing and add has disjoint buffers.
                        unsafe {
                            out[1..331].copy_from_slice(src);
                            $kernel::<false>(&mut out[1..331], c, None);
                            assert_eq!(&out[1..331], &expected, stringify!($kernel));
                            $kernel::<true>(&mut out[1..331], c, Some(src));
                        }
                        assert_eq!(&out[1..331], &[0; 330]);
                        assert_eq!((out[0], out[331]), (0x67, 0x67));
                    }
                };
            }
            check!(sse2, has!("sse2"));
            check!(shuffle128, has!("ssse3") && has!("sse4.1"));
            check!(avx2, has!("avx2"));
            check!(gfni128, has!("gfni"));
            check!(gfni256, has!("gfni") && has!("avx2"));
            check!(
                gfni512,
                has!("gfni") && has!("avx512f") && has!("avx512bw") && has!("avx512vl")
            );
        }
    }

    unsafe fn gfni512_add(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected GFNI512. Slice invariants match `transform`.
        unsafe { gfni512::<true>(dst, c, src) }
    }
    unsafe fn gfni512_mul(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected GFNI512. Slice invariants match `transform`.
        unsafe { gfni512::<false>(dst, c, src) }
    }
    unsafe fn gfni256_add(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected GFNI256. Slice invariants match `transform`.
        unsafe { gfni256::<true>(dst, c, src) }
    }
    unsafe fn gfni256_mul(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected GFNI256. Slice invariants match `transform`.
        unsafe { gfni256::<false>(dst, c, src) }
    }
    unsafe fn gfni128_add(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected GFNI. Slice invariants match `transform`.
        unsafe { gfni128::<true>(dst, c, src) }
    }
    unsafe fn gfni128_mul(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected GFNI. Slice invariants match `transform`.
        unsafe { gfni128::<false>(dst, c, src) }
    }
    unsafe fn avx2_add(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected AVX2. Slice invariants match `transform`.
        unsafe { avx2::<true>(dst, c, src) }
    }
    unsafe fn avx2_mul(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected AVX2. Slice invariants match `transform`.
        unsafe { avx2::<false>(dst, c, src) }
    }
    unsafe fn shuffle128_add(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected SSSE3/SSE4.1. Slice invariants match `transform`.
        unsafe { shuffle128::<true>(dst, c, src) }
    }
    unsafe fn shuffle128_mul(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: detect selected SSSE3/SSE4.1. Slice invariants match `transform`.
        unsafe { shuffle128::<false>(dst, c, src) }
    }
    unsafe fn sse2_add(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: x86_64 SSE2 is the baseline for this module.
        unsafe { sse2::<true>(dst, c, src) }
    }
    unsafe fn sse2_mul(dst: &mut [u8], c: u8, src: Option<&[u8]>) {
        // SAFETY: x86_64 SSE2 is the baseline for this module.
        unsafe { sse2::<false>(dst, c, src) }
    }

    pub(super) fn resolve_rows() -> super::ResolvedRows {
        let selected = super::kernel_id();
        let short_add: super::RowKernel = if selected == K_GFNI512 {
            gfni512_add
        } else if selected == K_GFNI256 || selected == K_GFNI128 {
            gfni128_add
        } else if (selected == K_AVX2 || selected == K_SHUFFLE128)
            && has!("ssse3")
            && has!("sse4.1")
        {
            shuffle128_add
        } else {
            sse2_add
        };
        let short_mul: super::RowKernel = if selected == K_GFNI512 {
            gfni512_mul
        } else if selected == K_GFNI256 || selected == K_GFNI128 {
            gfni128_mul
        } else if (selected == K_AVX2 || selected == K_SHUFFLE128)
            && has!("ssse3")
            && has!("sse4.1")
        {
            shuffle128_mul
        } else {
            sse2_mul
        };
        let (add_wide, mul_wide): (super::RowKernel, super::RowKernel) = if selected == K_GFNI512 {
            (gfni512_add, gfni512_mul)
        } else if selected == K_GFNI256 {
            (gfni256_add, gfni256_mul)
        } else if selected == K_AVX2 {
            (avx2_add, avx2_mul)
        } else {
            (short_add, short_mul)
        };
        super::ResolvedRows {
            id: selected,
            add_wide,
            mul_wide,
            add_narrow: short_add,
            mul_narrow: short_mul,
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) fn kernel_id() -> u8 {
    x86::kernel()
}

/// Direct `unsafe fn` row kernels resolved once per codec call.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) type RowKernel = unsafe fn(&mut [u8], u8, Option<&[u8]>);

#[derive(Clone, Copy)]
pub(crate) struct ResolvedRows {
    id: u8,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    add_wide: RowKernel,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    mul_wide: RowKernel,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    add_narrow: RowKernel,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    mul_narrow: RowKernel,
}

impl ResolvedRows {
    #[inline]
    pub(crate) fn detect() -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            x86::resolve_rows()
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            Self { id: kernel_id() }
        }
    }

    #[inline(always)]
    pub(crate) fn apply<const ADD: bool>(self, dst: &mut [u8], c: u8, src: Option<&[u8]>) -> bool {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            // Keep the AVX-512 host path on the same direct kernel call as
            // the cached ID dispatch. Other hosts use the pointers resolved
            // in `detect`, so AVX2 rows skip `dispatch_rest`.
            if self.id == x86::K_GFNI512 {
                return transform_with_id::<ADD>(self.id, dst, c, src);
            }
            let kernel = if dst.len() >= 32 {
                if ADD {
                    self.add_wide
                } else {
                    self.mul_wide
                }
            } else if ADD {
                self.add_narrow
            } else {
                self.mul_narrow
            };
            // SAFETY: `detect` stored kernels whose CPU features are present.
            // The kernels keep the same slice invariants as `transform`.
            unsafe { kernel(dst, c, src) };
            true
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            transform_with_id::<ADD>(self.id, dst, c, src)
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) fn transform<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) -> bool {
    x86::transform::<ADD>(dst, c, src)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) fn transform_with_id<const ADD: bool>(
    id: u8,
    dst: &mut [u8],
    c: u8,
    src: Option<&[u8]>,
) -> bool {
    x86::transform_with::<ADD>(id, dst, c, src)
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) fn kernel_id() -> u8 {
    0
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) fn transform<const ADD: bool>(dst: &mut [u8], c: u8, src: Option<&[u8]>) -> bool {
    #[cfg(target_arch = "aarch64")]
    use core::arch::aarch64::*;
    #[cfg(target_arch = "wasm32")]
    use core::arch::wasm32::*;
    let (lo, hi) = &crate::gf256::LUTS[c as usize];
    assert!(src.is_none_or(|s| s.len() >= dst.len()));
    let mut i = 0;
    // SAFETY: cfg guarantees NEON or simd128. Tables and each complete chunk
    // have 16 readable bytes. All loads/stores allow unaligned data. Only dst
    // is written, disjoint from src or loaded in place before the store.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        let (l, h) = (vld1q_u8(lo.as_ptr()), vld1q_u8(hi.as_ptr()));
        #[cfg(target_arch = "wasm32")]
        let (l, h) = (v128_load(lo.as_ptr().cast()), v128_load(hi.as_ptr().cast()));
        while i + 16 <= dst.len() {
            let d = dst.as_mut_ptr().add(i);
            let s = src.map_or(d.cast_const(), |s| s.as_ptr().add(i));
            #[cfg(target_arch = "aarch64")]
            {
                let x = vld1q_u8(s);
                let mut y = veorq_u8(
                    vqtbl1q_u8(l, vandq_u8(x, vdupq_n_u8(15))),
                    vqtbl1q_u8(h, vshrq_n_u8::<4>(x)),
                );
                if ADD {
                    y = veorq_u8(y, vld1q_u8(d));
                }
                vst1q_u8(d, y);
            }
            #[cfg(target_arch = "wasm32")]
            {
                let x = v128_load(s.cast());
                let mut y = v128_xor(
                    u8x16_swizzle(l, v128_and(x, u8x16_splat(15))),
                    u8x16_swizzle(h, u8x16_shr(x, 4)),
                );
                if ADD {
                    y = v128_xor(y, v128_load(d.cast()));
                }
                v128_store(d.cast(), y);
            }
            i += 16;
        }
    }
    crate::gf256::scalar::<ADD>(&mut dst[i..], c, src.map(|s| &s[i..]));
    true
}

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) fn transform_with_id<const ADD: bool>(
    _id: u8,
    dst: &mut [u8],
    c: u8,
    src: Option<&[u8]>,
) -> bool {
    transform::<ADD>(dst, c, src)
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) fn kernel_id() -> u8 {
    0
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) fn transform<const ADD: bool>(_: &mut [u8], _: u8, _: Option<&[u8]>) -> bool {
    false
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) fn transform_with_id<const ADD: bool>(
    _: u8,
    _: &mut [u8],
    _: u8,
    _: Option<&[u8]>,
) -> bool {
    false
}
