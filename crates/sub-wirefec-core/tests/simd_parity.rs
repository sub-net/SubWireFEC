use sub_wirefec_core::{
    crc32c, crc32c_update, gf256_mul_add_scalar, gf256_mul_add_slice, gf256_mul_slice, gf_inv,
    gf_mul_poly, RsCodec, POLY_0X11D,
};

#[test]
fn gf_products_and_accumulation_preserve_unaligned_guards() {
    let source: Vec<u8> = (0..4101).map(|i| (i * 131 + 17) as u8).collect();
    for n in [
        0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 1400, 4099,
    ] {
        let src = &source[1..1 + n];
        for c in 0..=255 {
            let mut actual = vec![0x79; n + 7];
            let mut reference = actual.clone();
            gf256_mul_add_scalar(&mut reference[3..], c, src);
            gf256_mul_add_slice(&mut actual[3..], c, src);
            assert_eq!(actual, reference, "add n={n}, c={c}");
            gf256_mul_slice(&mut actual[3..3 + n], c, &source[1..]);
            for i in 0..n {
                reference[3 + i] ^= 0x79;
            }
            assert_eq!(actual, reference, "mul n={n}, c={c}");
        }
    }
}

fn reference_crc(crc: u32, bytes: &[u8]) -> u32 {
    let mut x = !crc;
    for &byte in bytes {
        x ^= byte as u32;
        for _ in 0..8 {
            x = (x >> 1) ^ (0x82f63b78 & 0u32.wrapping_sub(x & 1));
        }
    }
    !x
}

#[test]
fn crc32c_partial_words_folds_and_continuations() {
    assert_eq!(crc32c(b"123456789"), 0xe3069283);
    let bytes: Vec<u8> = (0usize..10000)
        .map(|i| ((i * 179) ^ (i >> 3)) as u8)
        .collect();
    for n in (0..=65).chain([671, 672, 673, 767, 768, 769, 1400, 1536, 2345, 9000]) {
        let s = &bytes[3..3 + n];
        let seed = 0x98765432;
        let expected = reference_crc(seed, s);
        assert_eq!(crc32c_update(seed, s), expected, "n={n}");
        assert_eq!(
            crc32c_update(crc32c_update(seed, &s[..n / 2]), &s[n / 2..]),
            expected
        );
    }
}

#[test]
fn crc32c_dispatch_boundaries() {
    let bytes: Vec<u8> = (0usize..1100)
        .map(|i| ((i * 179) ^ (i >> 3)) as u8)
        .collect();
    for n in [
        255, 256, 257, 511, 512, 513, 671, 672, 673, 1023, 1024, 1025,
    ] {
        let s = &bytes[3..3 + n];
        let seed = 0x98765432;
        let expected = reference_crc(seed, s);
        assert_eq!(crc32c_update(seed, s), expected, "n={n}");
        assert_eq!(crc32c(s), reference_crc(0, s), "crc n={n}");
        assert_eq!(
            crc32c_update(crc32c_update(seed, &s[..n / 2]), &s[n / 2..]),
            expected
        );
    }
}

#[test]
fn cauchy_rows_match_polynomial_reference_and_decode() {
    for n in [1, 17, 63, 64, 65, 1401] {
        let data: Vec<Vec<u8>> = (0..5)
            .map(|r| (0..n).map(|i| (r * 53 + i * 7) as u8).collect())
            .collect();
        let refs: Vec<_> = data.iter().map(Vec::as_slice).collect();
        let mut parity = vec![vec![0; n]; 2];
        let rs = RsCodec::new(5, 2).unwrap();
        rs.encode_into(
            &refs,
            &mut parity.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        )
        .unwrap();
        for (p, row) in parity.iter().enumerate() {
            for (i, &byte) in row.iter().enumerate() {
                let expected = data.iter().enumerate().fold(0, |v, (j, s)| {
                    v ^ gf_mul_poly(s[i], gf_inv(((p + 5) ^ j) as u8), POLY_0X11D)
                });
                assert_eq!(byte, expected);
            }
        }
        let mut recovered = vec![vec![0; n]; 5];
        rs.decode_small_into(
            &[3, 5, 0, 6, 2],
            &[refs[3], &parity[0], refs[0], &parity[1], refs[2]],
            &mut recovered
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(recovered, data);
    }
}

#[cfg(feature = "alloc")]
#[test]
fn fountain_borrowed_partial_tail_matches_zero_padded_scalar_rows() {
    use sub_wirefec_core::{nonzero_coeff, RaptorQDecoder, RaptorQEncoder};
    let block: Vec<u8> = (0..256).map(|i| (i * 37) as u8).collect();
    let enc = RaptorQEncoder::new(&block, 65).unwrap();
    let mut dec = RaptorQDecoder::new(4, 65).unwrap();
    for esi in [3u32, 4, 5, 6, 7, u32::MAX] {
        let mut actual = [0xff; 65];
        enc.encode_symbol(esi, &mut actual).unwrap();
        let mut expected = [0; 65];
        if esi == 3 {
            expected[..61].copy_from_slice(&block[195..]);
        } else {
            let mut rng = (4u64 << 32) ^ (esi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for src in block.chunks(65) {
                gf256_mul_add_scalar(&mut expected, nonzero_coeff(&mut rng), src);
            }
        }
        assert_eq!(actual, expected);
        dec.push_symbol(esi, &actual).unwrap();
    }
    assert_eq!(dec.decode(block.len()).unwrap(), block);
}
