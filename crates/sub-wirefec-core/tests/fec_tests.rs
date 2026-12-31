use sub_wirefec_core::{
    append_frame_crc, apply_affine_matrix, decode_header, encode_header, gf256_affine_matrix,
    gf256_mul_add_scalar, gf256_mul_add_slice, gf_inv, gf_mul, gf_mul_poly, parse_feedback_ack,
    parse_window_repair_meta, verify_frame_crc, FecError, FecMode, PacketKind, RsCodec,
    SwRlncDecoder, SwfHeader, TetrysEncoder, FLAG_SYSTEMATIC, HEADER_BYTES,
    MAX_FEEDBACK_BITMAP_BYTES, MAX_SYMBOL_BYTES, POLY_0X11D, SWF1_VERSION,
};

#[test]
fn gf256_exhaustive_algebra_and_affine_matrix() {
    for a in 0u8..=255 {
        if a != 0 {
            let inv = gf_inv(a);
            assert_eq!(gf_mul(a, inv), 1, "bad inverse for {a}");
        }
        let m = gf256_affine_matrix(a);
        for b in 0u8..=255 {
            let prod = gf_mul(a, b);
            assert_eq!(
                prod,
                gf_mul_poly(a, b, POLY_0X11D),
                "poly mismatch ({a},{b})"
            );
            assert_eq!(prod, gf_mul(b, a), "non-commutative ({a},{b})");
            assert_eq!(
                prod,
                apply_affine_matrix(m, b),
                "affine matrix mismatch ({a},{b})"
            );
        }
    }
}

#[test]
fn gf256_simd_matches_scalar_unaligned_lengths() {
    let mut src = [0u8; 4099];
    let mut i = 0usize;
    while i < src.len() {
        src[i] = ((i.wrapping_mul(131)) ^ (i >> 3)) as u8;
        i += 1;
    }
    let mut dst_simd = [0u8; 4099];
    let mut dst_scalar = [0u8; 4099];
    for &len in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 257, 1400, 4099] {
        for &coeff in &[0u8, 1, 2, 17, 142, 255] {
            dst_simd[..len].fill(0x5A);
            dst_scalar[..len].fill(0x5A);
            gf256_mul_add_slice(&mut dst_simd[..len], coeff, &src[..len]);
            gf256_mul_add_scalar(&mut dst_scalar[..len], coeff, &src[..len]);
            assert_eq!(
                dst_simd[..len],
                dst_scalar[..len],
                "len={len} coeff={coeff}"
            );
        }
    }
}

#[test]
fn swf1_header_roundtrip_and_adversarial_guards() {
    let hdr = SwfHeader {
        version: SWF1_VERSION,
        mode: FecMode::TetrysWindow,
        pkt_kind: PacketKind::Source,
        flags: FLAG_SYSTEMATIC,
        stream_or_sbn: 42,
        first_seq_or_esi: 1001,
        window_or_k: 256,
        symbol_len: 1200,
    };
    let mut frame = [0u8; HEADER_BYTES + 8];
    encode_header(&hdr, (&mut frame[..HEADER_BYTES]).try_into().unwrap());
    let total = append_frame_crc(&mut frame, HEADER_BYTES).unwrap();
    let stripped = verify_frame_crc(&frame[..total]).unwrap();
    assert_eq!(decode_header(stripped).unwrap(), hdr);

    // Corrupt header CRC.
    let mut bad = frame;
    bad[5] ^= 0x01;
    assert_eq!(decode_header(&bad), Err(FecError::HeaderCrcMismatch));

    // Corrupt trailer CRC.
    let mut bad_t = frame;
    bad_t[total - 1] ^= 0x80;
    assert_eq!(
        verify_frame_crc(&bad_t[..total]),
        Err(FecError::FrameCrcMismatch)
    );

    // Symbol length 0 and > MAX_SYMBOL_BYTES rejected.
    let mut h2 = hdr;
    h2.symbol_len = 0;
    assert_eq!(h2.validate(), Err(FecError::InvalidArgument));
    h2.symbol_len = MAX_SYMBOL_BYTES + 1;
    assert_eq!(h2.validate(), Err(FecError::InvalidArgument));

    // Window mode repair metadata with window_len_minus_1 = 255 encodes 256.
    let rh = SwfHeader {
        pkt_kind: PacketKind::Repair,
        window_or_k: 256,
        symbol_len: 4,
        ..hdr
    };
    let mut body = [0u8; 4 + 8 + 4];
    body[0] = 1; // PRNG seed64
    body[1] = 255; // 256 symbols
    let (cm, wlen, _, _) = parse_window_repair_meta(&rh, &body).unwrap();
    assert_eq!((cm, wlen), (1, 256));

    // Reject window_len > window_or_k.
    let rh_small = SwfHeader {
        window_or_k: 16,
        ..rh
    };
    assert_eq!(
        parse_window_repair_meta(&rh_small, &body),
        Err(FecError::InvalidArgument)
    );

    // Reject feedback bitmap > MAX_FEEDBACK_BITMAP_BYTES.
    let mut fb = [0u8; 8];
    fb[4..8].copy_from_slice(&(MAX_FEEDBACK_BITMAP_BYTES + 1).to_le_bytes());
    assert_eq!(parse_feedback_ack(&fb), Err(FecError::LimitExceeded));
}

#[test]
fn rs_mds_zero_alloc_small_blocks() {
    for &(k, r) in &[(1usize, 1usize), (10, 4), (32, 8)] {
        let rs = RsCodec::new(k, r).unwrap();
        const SYM: usize = 64;
        let mut data_store = [[0u8; SYM]; 32];
        for (i, row) in data_store.iter_mut().enumerate().take(k) {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = ((i * 37 + j * 13 + 7) & 0xFF) as u8;
            }
        }
        let mut parity_store = [[0u8; SYM]; 8];
        let mut data_refs: [&[u8]; 32] = [&[]; 32];
        for i in 0..k {
            data_refs[i] = &data_store[i];
        }
        let mut parity_refs: [&mut [u8]; 8] = {
            let (p0, rest) = parity_store.split_at_mut(1);
            let (p1, rest) = rest.split_at_mut(1);
            let (p2, rest) = rest.split_at_mut(1);
            let (p3, rest) = rest.split_at_mut(1);
            let (p4, rest) = rest.split_at_mut(1);
            let (p5, rest) = rest.split_at_mut(1);
            let (p6, p7) = rest.split_at_mut(1);
            [
                &mut p0[0], &mut p1[0], &mut p2[0], &mut p3[0], &mut p4[0], &mut p5[0], &mut p6[0],
                &mut p7[0],
            ]
        };
        rs.encode_into(&data_refs[..k], &mut parity_refs[..r])
            .unwrap();

        // Drop the first `r` source shards and recover using all `r` parity shards.
        let mut idxs = [0u8; 32];
        let mut recv: [&[u8]; 32] = [&[]; 32];
        for i in 0..k {
            let use_idx = if i < r { k + i } else { i };
            idxs[i] = use_idx as u8;
            recv[i] = if use_idx < k {
                &data_store[use_idx]
            } else {
                &parity_store[use_idx - k]
            };
        }
        let mut out_store = [[0u8; SYM]; 32];
        let mut out_refs = split_32_mut(&mut out_store);
        rs.decode_small_into(&idxs[..k], &recv[..k], &mut out_refs[..k])
            .unwrap();
        for i in 0..k {
            assert_eq!(
                out_store[i], data_store[i],
                "RS({k},{r}) shard {i} mismatch"
            );
        }

        // Duplicate shard index must fail.
        if k >= 2 {
            let mut dup = idxs;
            dup[1] = dup[0];
            let mut out_refs2 = split_32_mut(&mut out_store);
            assert_eq!(
                rs.decode_small_into(&dup[..k], &recv[..k], &mut out_refs2[..k]),
                Err(FecError::DuplicateShard)
            );
        }
    }
}

fn split_32_mut<const N: usize>(rows: &mut [[u8; N]; 32]) -> [&mut [u8]; 32] {
    let mut ptr = rows.as_mut_ptr();
    // Safe helper avoided via pure-safe splitting below.
    let _ = &mut ptr;
    let mut iter = rows.iter_mut();
    core::array::from_fn(|_| iter.next().unwrap().as_mut_slice())
}

#[test]
fn tetrys_and_swrlnc_burst_recovery_zero_alloc() {
    const W: usize = 32;
    const T: usize = 32;
    let mut enc = TetrysEncoder::<W, T>::new(T).unwrap();
    let mut dec = SwRlncDecoder::<W, T>::new(T).unwrap();

    let mut expected = [[0u8; T]; 400];
    let mut delivered = [false; 400];
    let mut recv_buf = [0u8; T];
    let mut repair = [0u8; T];
    let mut ack_bm = [0u8; 8];

    // Send 400 packets with deterministic ~12% periodic loss + 1 repair every 3 packets.
    for seq in 0u32..400 {
        for (j, slot) in expected[seq as usize].iter_mut().enumerate() {
            *slot = ((seq as usize * 29 + j * 7 + 3) & 0xFF) as u8;
        }
        enc.push_source(&expected[seq as usize]).unwrap();
        let dropped = (seq % 9 == 2) || (seq % 17 == 5);
        if !dropped {
            dec.push_source(seq, &expected[seq as usize]).unwrap();
        }
        if seq % 3 == 2 || dropped {
            let (first, wlen, seed) = enc.emit_repair_seeded(0, &mut repair).unwrap();
            dec.push_repair_seeded(first, wlen, seed, &repair).unwrap();
        }
        while let Some(dseq) = dec.pop_in_order(&mut recv_buf) {
            assert_eq!(recv_buf, expected[dseq as usize], "mismatch at seq {dseq}");
            delivered[dseq as usize] = true;
        }
        let (acked, bm_len) = dec.build_feedback_ack(&mut ack_bm);
        if acked != u32::MAX {
            enc.apply_feedback_ack(acked, &ack_bm[..bm_len]);
        }
    }
    // Emit final tail repair and drain.
    for _ in 0..4 {
        if enc.window_len() > 0 {
            let (first, wlen, seed) = enc.emit_repair_seeded(0, &mut repair).unwrap();
            dec.push_repair_seeded(first, wlen, seed, &repair).unwrap();
        }
        while let Some(dseq) = dec.pop_in_order(&mut recv_buf) {
            assert_eq!(recv_buf, expected[dseq as usize]);
            delivered[dseq as usize] = true;
        }
    }
    let count = delivered.iter().filter(|&&d| d).count();
    assert_eq!(count, 400, "expected all 400 packets recovered in order");
    assert_eq!(dec.evicted_unsolved, 0);
}

#[cfg(feature = "alloc")]
#[test]
fn rs_223_32_and_raptorq_fountain_recovery() {
    extern crate alloc;
    use alloc::vec;
    use alloc::vec::Vec;
    use sub_wirefec_core::{RaptorQDecoder, RaptorQEncoder};

    // RS(255, 223) parity recovery.
    let rs = RsCodec::new(223, 32).unwrap();
    let sym_len = 64usize;
    let data: Vec<Vec<u8>> = (0..223)
        .map(|i| (0..sym_len).map(|j| ((i + j * 3) & 0xFF) as u8).collect())
        .collect();
    let data_refs: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();
    let mut parity: Vec<Vec<u8>> = (0..32).map(|_| vec![0u8; sym_len]).collect();
    {
        let mut p_refs: Vec<&mut [u8]> = parity.iter_mut().map(|v| v.as_mut_slice()).collect();
        rs.encode_into(&data_refs, &mut p_refs).unwrap();
    }
    let idxs: Vec<u8> = (32u8..255).collect();
    let recv: Vec<&[u8]> = (32..255)
        .map(|i| {
            if i < 223 {
                data[i].as_slice()
            } else {
                parity[i - 223].as_slice()
            }
        })
        .collect();
    let recovered = rs.decode_alloc(&idxs, &recv).unwrap();
    assert_eq!(recovered, data);

    // RaptorQ-style systematic fountain across K in {10, 64, 500, 1024} with erasures + K+2 symbols.
    for &(k, drop_cnt) in &[(10usize, 3usize), (64, 10), (500, 12), (1024, 12)] {
        let sym = 32usize;
        let block: Vec<u8> = (0..k * sym)
            .map(|i| ((i.wrapping_mul(53)) ^ (i >> 5)) as u8)
            .collect();
        let enc = RaptorQEncoder::new(&block, sym).unwrap();
        assert_eq!(enc.k, k);
        let mut dec = RaptorQDecoder::new(k, sym).unwrap();
        let mut buf = vec![0u8; sym];
        for i in drop_cnt..k {
            enc.encode_symbol(i as u32, &mut buf).unwrap();
            dec.push_symbol(i as u32, &buf).unwrap();
        }
        for esi in (k as u32)..(k as u32 + drop_cnt as u32 + 2) {
            enc.encode_symbol(esi, &mut buf).unwrap();
            dec.push_symbol(esi, &buf).unwrap();
        }
        let out = dec.decode(block.len()).unwrap();
        assert_eq!(out, block, "RaptorQ mismatch for K={k}");
    }
}

#[test]
fn rs_pivots_preserve_caller_storage_order() {
    let rs = RsCodec::new(2, 1).unwrap();
    let mut first = [0; 2];
    let mut second = [0; 2];
    rs.decode_small_into(&[1, 0], &[b"cd", b"ab"], &mut [&mut first, &mut second])
        .unwrap();
    assert_eq!((&first, &second), (b"ab", b"cd"));
}

#[test]
fn later_pivots_reduce_before_inserting_a_missing_initial_symbol() {
    let mut enc = TetrysEncoder::<5, 1>::new(1).unwrap();
    let mut dec = SwRlncDecoder::<5, 1>::new(1).unwrap();
    for x in [7, 42, 91] {
        enc.push_source(&[x]).unwrap();
    }
    dec.push_source(2, &[91]).unwrap();
    dec.push_source(1, &[42]).unwrap();
    let mut buf = [0];
    assert_eq!(dec.pop_in_order(&mut buf), None);
    let (first, n, seed) = enc.emit_repair_seeded(9, &mut buf).unwrap();
    dec.push_repair_seeded(first, n, seed, &buf).unwrap();
    for (seq, x) in [7, 42, 91].into_iter().enumerate() {
        assert_eq!(dec.pop_in_order(&mut buf), Some(seq as u32));
        assert_eq!(buf, [x]);
    }
}

#[test]
fn selective_ack_holes_have_exact_seeded_and_explicit_equations() {
    for base in [0, u32::MAX - 1] {
        let mut enc = TetrysEncoder::<5, 1>::with_base_seq(1, base).unwrap();
        let mut dec = SwRlncDecoder::<5, 1>::with_base_seq(1, base).unwrap();
        let mut buf = [0];
        let mut bm = [0];
        for i in 0..4 {
            let seq = enc.push_source(&[7 + i]).unwrap();
            if i % 2 == 1 {
                dec.push_source(seq, &[7 + i]).unwrap();
            }
        }
        let (ack, _) = dec.build_feedback_ack(&mut bm);
        assert_eq!((ack, bm), (base.wrapping_sub(1), [0b1010]));
        enc.apply_feedback_ack(ack, &bm);
        assert_eq!(enc.window_len(), 4);
        let mut coeffs = [0; 5];
        let (first, n) = enc.emit_repair_explicit(19, &mut coeffs, &mut buf).unwrap();
        assert_eq!(n, 4);
        assert_eq!((coeffs[1], coeffs[3]), (0, 0));
        dec.push_repair_explicit(first, &coeffs[..n], &buf).unwrap();
        let (first, n, seed) = enc.emit_repair_seeded(77, &mut buf).unwrap();
        assert_eq!((first, n), (base, 1));
        dec.push_repair_seeded(first, n, seed, &buf).unwrap();
        for i in 0..4 {
            assert_eq!(dec.pop_in_order(&mut buf), Some(base.wrapping_add(i)));
            assert_eq!(buf, [7 + i as u8]);
        }
        enc.apply_feedback_ack(dec.base_seq.wrapping_sub(1), &[]);
        assert_eq!(enc.window_len(), 0);
    }
}

#[test]
fn wrapped_repair_and_ack_survive_ring_reuse() {
    let mut enc = TetrysEncoder::<3, 1>::with_base_seq(1, u32::MAX).unwrap();
    let mut dec = SwRlncDecoder::<3, 1>::with_base_seq(1, u32::MAX).unwrap();
    let mut buf = [0];
    for x in 1..=16 {
        let seq = enc.push_source(&[x]).unwrap();
        if x == 1 {
            continue;
        }
        dec.push_source(seq, &[x]).unwrap();
        if x == 2 {
            let (f, n, s) = enc.emit_repair_seeded(42, &mut buf).unwrap();
            dec.push_repair_seeded(f, n, s, &buf).unwrap();
            assert_eq!(dec.pop_in_order(&mut buf), Some(u32::MAX));
            assert_eq!(buf, [1]);
            enc.apply_feedback_ack(u32::MAX, &[]);
            assert_eq!(enc.window_len(), 1);
        }
        assert_eq!(dec.pop_in_order(&mut buf), Some(seq));
        assert_eq!(buf, [x]);
        enc.apply_feedback_ack(seq, &[]);
    }
}

#[test]
fn hostile_serial_numbers_do_bounded_work() {
    let mut d = SwRlncDecoder::<8, 1>::new(1).unwrap();
    d.push_repair_seeded(u32::MAX - 1, 4, 0, &[7]).unwrap();
    assert_eq!(d.active_rank(), 0);
    assert_eq!(
        d.push_repair_seeded(i32::MAX as u32, 2, 0, &[0]),
        Err(FecError::OutOfWindow)
    );
    assert!(d.push_repair_seeded(1, usize::MAX, 0, &[0]).is_err());
    d.push_source(1, &[9]).unwrap();
    d.push_source(1_000_000_000, &[3]).unwrap();
    assert_eq!(d.base_seq, 999_999_993);
    assert_eq!(d.evicted_unsolved, 999_999_992);
    assert_eq!(d.active_rank(), 1);
}

#[cfg(feature = "alloc")]
#[test]
fn fountain_bounds_repair_floods_and_padding() {
    use sub_wirefec_core::{RaptorQDecoder, RaptorQEncoder};
    for len in [0, 9001, 70000, usize::MAX] {
        assert!(RaptorQEncoder::new(&[1], len).is_err());
        assert!(RaptorQDecoder::new(1, len).is_err());
    }
    assert!(RaptorQDecoder::new(8192, 9000).is_err());
    let mut dec = RaptorQDecoder::new(2, 2).unwrap();
    for i in 2..36 {
        dec.push_symbol(i, &[0; 2]).unwrap();
    }
    dec.push_symbol(2, &[0; 2]).unwrap();
    assert_eq!(
        dec.push_symbol(u32::MAX, &[0; 2]),
        Err(FecError::LimitExceeded)
    );
    dec.push_symbol(1, b"c\0").unwrap();
    dec.push_symbol(0, b"ab").unwrap();
    for len in [0, 2, 5, usize::MAX] {
        assert!(dec.decode(len).is_err());
    }
    assert_eq!(dec.decode(3).unwrap(), b"abc");
}
