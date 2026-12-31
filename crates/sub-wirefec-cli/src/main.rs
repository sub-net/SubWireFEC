//! Command-line tool for `SubWireFEC` (`encode`, `decode`, `simulate`, `info`, `bench`).

use std::env;
use std::fs;
use std::io::Read;
use std::process::ExitCode;
use std::time::Instant;

use sub_wirefec_core::{
    append_frame_crc, decode_header, encode_header, gf256_mul_add_slice, verify_frame_crc, FecMode,
    PacketKind, RsCodec, SwRlncDecoder, SwfHeader, TetrysEncoder, FLAG_SYSTEMATIC, HEADER_BYTES,
    MAX_BLOCK_BYTES, MAX_BLOCK_SYMBOLS, MAX_SYMBOL_BYTES, SWF1_VERSION,
};

fn usage() {
    eprintln!(
        "Usage:
  sub-wirefec encode --input FILE --output FILE [--symbol-len N]
  sub-wirefec decode --input FILE --output FILE
  sub-wirefec info --input FILE [--json]
  sub-wirefec simulate [--packets N] [--loss FLOAT] [--json]
  sub-wirefec bench [--json]"
    );
}

fn parse_flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == name {
            return Some(args[i + 1].as_str());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn read_bounded(path: &str, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(limit as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("read {path}: {e}"))?;
    if bytes.len() > limit {
        return Err("input too large".into());
    }
    Ok(bytes)
}

fn encode_frame(mut data: Vec<u8>, symbol_len: u16) -> Result<Vec<u8>, String> {
    if symbol_len == 0
        || symbol_len > MAX_SYMBOL_BYTES
        || data.is_empty()
        || data.len() > MAX_BLOCK_BYTES
    {
        return Err("invalid symbol or block size".into());
    }
    let k = data.len().div_ceil(symbol_len as usize);
    let padded = k * symbol_len as usize;
    if k > MAX_BLOCK_SYMBOLS as usize || padded > MAX_BLOCK_BYTES {
        return Err("block too large".into());
    }
    let hdr = SwfHeader {
        version: SWF1_VERSION,
        mode: FecMode::RaptorQ,
        pkt_kind: PacketKind::Source,
        flags: FLAG_SYSTEMATIC,
        stream_or_sbn: data.len() as u32,
        first_seq_or_esi: 0,
        window_or_k: k as u16,
        symbol_len,
    };
    hdr.validate().map_err(|e| e.to_string())?;
    let len = data.len();
    data.resize(HEADER_BYTES + padded + 4, 0);
    data.copy_within(..len, HEADER_BYTES);
    encode_header(&hdr, (&mut data[..HEADER_BYTES]).try_into().unwrap());
    append_frame_crc(&mut data, HEADER_BYTES + padded).map_err(|e| e.to_string())?;
    Ok(data)
}

fn decode_frame(raw: &[u8]) -> Result<&[u8], String> {
    let hdr = decode_header(raw).map_err(|e| e.to_string())?;
    let k = hdr.window_or_k as usize;
    let sym = hdr.symbol_len as usize;
    let exact = hdr.stream_or_sbn as usize;
    let padded = k * sym;
    if hdr.mode != FecMode::RaptorQ
        || hdr.pkt_kind != PacketKind::Source
        || hdr.flags != FLAG_SYSTEMATIC
        || hdr.first_seq_or_esi != 0
        || padded > MAX_BLOCK_BYTES
        || exact.div_ceil(sym) != k
        || raw.len() != HEADER_BYTES + padded + 4
    {
        return Err("invalid SWF1 systematic block".into());
    }
    let frame = verify_frame_crc(raw).map_err(|e| e.to_string())?;
    if frame[HEADER_BYTES + exact..].iter().any(|&v| v != 0) {
        return Err("nonzero block padding".into());
    }
    Ok(&frame[HEADER_BYTES..HEADER_BYTES + exact])
}

fn cmd_encode(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let out_path = parse_flag(args, "--output").ok_or("missing --output")?;
    let sym: u16 = parse_flag(args, "--symbol-len")
        .unwrap_or("256")
        .parse()
        .map_err(|_| "invalid --symbol-len")?;
    if !(1..=MAX_SYMBOL_BYTES).contains(&sym) {
        return Err("invalid --symbol-len".into());
    }
    let data = read_bounded(
        in_path,
        MAX_BLOCK_BYTES.min(MAX_BLOCK_SYMBOLS as usize * sym as usize),
    )?;
    let len = data.len();
    let out = encode_frame(data, sym)?;
    fs::write(out_path, &out).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "encoded {len} bytes into {} SWF1 bytes ({} symbols)",
        out.len(),
        len.div_ceil(sym as usize)
    );
    Ok(())
}

fn cmd_decode(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let out_path = parse_flag(args, "--output").ok_or("missing --output")?;
    let raw = read_bounded(in_path, HEADER_BYTES + MAX_BLOCK_BYTES + 4)?;
    let out = decode_frame(&raw)?;
    fs::write(out_path, out).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("decoded {} bytes -> {} bytes", raw.len(), out.len());
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let in_path = parse_flag(args, "--input").ok_or("missing --input")?;
    let mut raw = [0; HEADER_BYTES];
    fs::File::open(in_path)
        .and_then(|mut f| f.read_exact(&mut raw))
        .map_err(|e| e.to_string())?;
    let hdr = decode_header(&raw).map_err(|e| e.to_string())?;
    if has_flag(args, "--json") {
        println!(
            "{{\"magic\":\"SWF1\",\"version\":{},\"mode\":{},\"pkt_kind\":{},\"stream_or_sbn\":{},\"window_or_k\":{},\"symbol_len\":{}}}",
            hdr.version, hdr.mode as u8, hdr.pkt_kind as u8, hdr.stream_or_sbn, hdr.window_or_k, hdr.symbol_len
        );
    } else {
        println!(
            "SWF1 v{} mode={:?} kind={:?} id={} k={} symbol_len={}",
            hdr.version, hdr.mode, hdr.pkt_kind, hdr.stream_or_sbn, hdr.window_or_k, hdr.symbol_len
        );
    }
    Ok(())
}

fn cmd_simulate(args: &[String]) -> Result<(), String> {
    let n_pkts: u32 = parse_flag(args, "--packets")
        .unwrap_or("1000")
        .parse()
        .map_err(|_| "invalid --packets")?;
    let loss: f64 = parse_flag(args, "--loss")
        .unwrap_or("0.10")
        .parse()
        .map_err(|_| "invalid --loss")?;
    if !(0.0..=1.0).contains(&loss) {
        return Err("expected loss in [0, 1]".into());
    }
    const W: usize = 32;
    const T: usize = 256;
    let mut enc = TetrysEncoder::<W, T>::new(T).map_err(|e| e.to_string())?;
    let mut dec = SwRlncDecoder::<W, T>::new(T).map_err(|e| e.to_string())?;
    let mut sym = [0u8; T];
    let mut repair = [0u8; T];
    let mut out = [0u8; T];
    let mut ack_bm = [0u8; 8];
    let mut rng = 0x57F1_2026u64;
    let mut dropped = 0u64;

    for seq in 0..n_pkts {
        sym.fill((seq & 0xFF) as u8);
        enc.push_source(&sym).map_err(|e| e.to_string())?;
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let p = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
        if p >= loss {
            dec.push_source(seq, &sym).map_err(|e| e.to_string())?;
        } else {
            dropped += 1;
        }
        if seq % 3 == 2 || p < loss {
            let (first, wlen, seed) = enc
                .emit_repair_seeded(0, &mut repair)
                .map_err(|e| e.to_string())?;
            dec.push_repair_seeded(first, wlen, seed, &repair)
                .map_err(|e| e.to_string())?;
        }
        while dec.pop_in_order(&mut out).is_some() {}
        let (acked, bm_len) = dec.build_feedback_ack(&mut ack_bm);
        enc.apply_feedback_ack(acked, &ack_bm[..bm_len]);
    }
    if has_flag(args, "--json") {
        println!(
            "{{\"packets\":{n_pkts},\"dropped\":{dropped},\"delivered\":{},\"evicted_unsolved\":{}}}",
            dec.delivered_count, dec.evicted_unsolved
        );
    } else {
        println!(
            "simulate: sent={n_pkts} dropped={dropped} delivered={} evicted_unsolved={}",
            dec.delivered_count, dec.evicted_unsolved
        );
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut dst = vec![0x33u8; 1400];
    let src = vec![0xA5u8; 1400];
    let iters = 100_000usize;
    let t0 = Instant::now();
    for i in 0..iters {
        gf256_mul_add_slice(&mut dst, ((i & 0xFE) | 1) as u8, &src);
    }
    let dt = t0.elapsed().as_secs_f64();
    let gf_gb_s = ((src.len() * iters) as f64) / dt / 1e9;

    let rs = RsCodec::new(20, 4).map_err(|e| e.to_string())?;
    let data: Vec<Vec<u8>> = (0..20).map(|i| vec![i as u8; 1400]).collect();
    let drefs: Vec<&[u8]> = data.iter().map(|v| v.as_slice()).collect();
    let mut parity: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 1400]).collect();
    let rs_iters = 5_000usize;
    let t1 = Instant::now();
    for _ in 0..rs_iters {
        let mut prefs: Vec<&mut [u8]> = parity.iter_mut().map(|v| v.as_mut_slice()).collect();
        rs.encode_into(&drefs, &mut prefs)
            .map_err(|e| e.to_string())?;
    }
    let rs_dt = t1.elapsed().as_secs_f64();
    let rs_gb_s = ((20 * 1400 * rs_iters) as f64) / rs_dt / 1e9;

    if has_flag(args, "--json") {
        println!(
            "{{\"gf256_mul_add_gb_s\":{gf_gb_s:.3},\"rs_20_4_encode_gb_s\":{rs_gb_s:.3},\"guard\":{}}}",
            dst[0]
        );
    } else {
        println!("gf256 mul_add (1400 B): {gf_gb_s:.3} GB/s");
        println!("RS(20,4) encode (1400 B): {rs_gb_s:.3} GB/s");
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(|s| s.as_str()) else {
        usage();
        return ExitCode::from(2);
    };
    let rest = &args[1..];
    let res = match cmd {
        "encode" => cmd_encode(rest),
        "decode" => cmd_decode(rest),
        "info" => cmd_info(rest),
        "simulate" => cmd_simulate(rest),
        "bench" => cmd_bench(rest),
        "-h" | "--help" => {
            usage();
            return ExitCode::SUCCESS;
        }
        _ => {
            usage();
            return ExitCode::from(2);
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_numeric_inputs() {
        for loss in ["NaN", "inf", "-0.01", "1.01"] {
            assert!(cmd_simulate(&["--loss".into(), loss.into()]).is_err());
        }
        assert_eq!(
            cmd_encode(
                &[
                    "--input",
                    "missing",
                    "--output",
                    "unused",
                    "--symbol-len",
                    "70000"
                ]
                .map(String::from)
            )
            .unwrap_err(),
            "invalid --symbol-len"
        );
    }

    #[test]
    fn systematic_frame_requires_crc_and_exact_shape() {
        let raw = encode_frame(b"abcdefg".to_vec(), 4).unwrap();
        assert_eq!(decode_frame(&raw).unwrap(), b"abcdefg");
        assert!(decode_frame(&raw[..raw.len() - 4]).is_err());
        let mut bad = raw.clone();
        bad[HEADER_BYTES] ^= 1;
        assert!(decode_frame(&bad).is_err());
        bad = raw.clone();
        bad.push(0);
        assert!(decode_frame(&bad).is_err());
        let h = decode_header(&raw).unwrap();
        for hdr in [
            SwfHeader {
                mode: FecMode::SwRlnc,
                ..h
            },
            SwfHeader {
                pkt_kind: PacketKind::Repair,
                ..h
            },
            SwfHeader {
                first_seq_or_esi: 1,
                ..h
            },
            SwfHeader { flags: 0, ..h },
            SwfHeader {
                stream_or_sbn: 4,
                ..h
            },
            SwfHeader {
                stream_or_sbn: 9,
                ..h
            },
            SwfHeader {
                window_or_k: 3,
                ..h
            },
        ] {
            let mut bad = raw.clone();
            encode_header(&hdr, (&mut bad[..HEADER_BYTES]).try_into().unwrap());
            append_frame_crc(&mut bad, raw.len() - 4).unwrap();
            assert!(decode_frame(&bad).is_err());
        }
    }
}
