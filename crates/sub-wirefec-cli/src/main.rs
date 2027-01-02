//! Command-line tool for `SubWireFEC` (`encode`, `decode`, `simulate`, `info`, `bench`).

use std::env;
use std::ffi::OsString;
use std::fs;
use std::hint::black_box;
use std::io::{Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const MAX_SIMULATE_PACKETS: u32 = 1_000_000;

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    let dest = Path::new(path);
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = dest
        .file_name()
        .ok_or_else(|| format!("invalid output path: {path}"))?;
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp_path = None;
    let mut file = None;
    for attempt in 0..16u32 {
        let mut tmp_name = OsString::from(".");
        tmp_name.push(name);
        tmp_name.push(format!(".{pid}.{nanos}.{attempt}.tmp"));
        let candidate = parent.join(tmp_name);
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                tmp_path = Some(candidate);
                file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create temp file for {path}: {e}")),
        }
    }
    let tmp = tmp_path.ok_or_else(|| format!("could not create unique temp file for {path}"))?;
    let mut f = file.ok_or_else(|| format!("could not open temp file for {path}"))?;
    let io_res = f.write_all(bytes).and_then(|()| f.sync_all());
    drop(f);
    if let Err(e) = io_res.and_then(|()| fs::rename(&tmp, dest)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {path}: {e}"));
    }
    Ok(())
}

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
    write_atomic(out_path, &out)?;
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
    write_atomic(out_path, out)?;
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
    if n_pkts > MAX_SIMULATE_PACKETS {
        return Err(format!("--packets must be <= {MAX_SIMULATE_PACKETS}"));
    }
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

fn throughput(bytes: usize, iterations: usize, mut run: impl FnMut(usize)) -> f64 {
    let start = Instant::now();
    for i in 0..iterations {
        run(i);
    }
    (bytes * iterations) as f64 / start.elapsed().as_secs_f64().max(1e-9) / 1e9
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    use sub_wirefec_core::{crc32c, RaptorQDecoder, RaptorQEncoder};
    const T: usize = 1400;
    let mut dst = [0x33; T];
    let src = [0xA5; T];
    let gf = throughput(T, 100_000, |i| {
        gf256_mul_add_slice(&mut dst, ((i & 0xFE) | 1) as u8, black_box(&src));
        black_box(&dst);
    });
    let mut tail = [0; T + 4];
    let unaligned = throughput(T - 3, 30_000, |i| {
        gf256_mul_add_slice(&mut tail[1..], i as u8, black_box(&src[3..]));
        black_box(&tail);
    });
    let crc = throughput(T, 30_000, |_| {
        black_box(crc32c(black_box(&src)));
    });

    let rs = RsCodec::new(20, 4).map_err(|e| e.to_string())?;
    let data: Vec<_> = (0..20).map(|i| vec![i as u8; T]).collect();
    let refs: Vec<_> = data.iter().map(Vec::as_slice).collect();
    let mut parity = vec![vec![0; T]; 4];
    let mut prefs: Vec<_> = parity.iter_mut().map(Vec::as_mut_slice).collect();
    let encode = throughput(20 * T, 5_000, |_| {
        rs.encode_into(black_box(&refs), &mut prefs).unwrap();
        black_box(&prefs);
    });
    let indices: Vec<_> = (20..24).chain(4..20).collect();
    let received: Vec<_> = parity
        .iter()
        .map(Vec::as_slice)
        .chain(refs[4..].iter().copied())
        .collect();
    let mut out = vec![vec![0; T]; 20];
    let mut outputs: Vec<_> = out.iter_mut().map(Vec::as_mut_slice).collect();
    let decode = throughput(20 * T, 1_000, |_| {
        rs.decode_small_into(&indices, black_box(&received), &mut outputs)
            .unwrap();
        black_box(&outputs);
    });
    if out != data {
        return Err("RS benchmark recovery failed".into());
    }

    let mut window = SwRlncDecoder::<32, T>::new(T).map_err(|e| e.to_string())?;
    let mut symbol = [0; T];
    let stream = throughput(2 * T, 20_000, |i| {
        let seq = (2 * i) as u32;
        window.push_source(seq + 1, black_box(&src)).unwrap();
        window
            .push_repair_seeded(seq, 2, i as u64, black_box(&src))
            .unwrap();
        for j in 0..2 {
            assert_eq!(window.pop_in_order(&mut symbol), Some(seq + j));
            black_box(&symbol);
        }
    });

    let block = data.concat();
    let enc = RaptorQEncoder::new(&block, T).map_err(|e| e.to_string())?;
    let repair = throughput(block.len(), 4_000, |i| {
        enc.encode_symbol(20 + i as u32, &mut symbol).unwrap();
        black_box(&symbol);
    });
    let mut dec = RaptorQDecoder::new(20, T).map_err(|e| e.to_string())?;
    for esi in 4..26 {
        enc.encode_symbol(esi, &mut symbol).unwrap();
        dec.push_symbol(esi, &symbol).unwrap();
    }
    if dec.decode(block.len()).map_err(|e| e.to_string())? != block {
        return Err("fountain benchmark recovery failed".into());
    }
    let recover = throughput(block.len(), 500, |_| {
        black_box(dec.decode(block.len()).unwrap());
    });

    let metrics = [
        ("gf256_mul_add_gb_s", gf),
        ("rs_20_4_encode_gb_s", encode),
        ("gf256_unaligned_gb_s", unaligned),
        ("crc32c_gb_s", crc),
        ("rs_20_4_decode_gb_s", decode),
        ("swrlnc_insert_slide_gb_s", stream),
        ("raptorq_repair_gb_s", repair),
        ("raptorq_decode_gb_s", recover),
    ];
    if has_flag(args, "--json") {
        print!("{{");
        for (name, value) in metrics {
            print!("\"{name}\":{value:.3},");
        }
        println!("\"guard\":{}}}", dst[0]);
    } else {
        for (name, value) in metrics {
            println!("{} {value:.3} GB/s", name.trim_end_matches("_gb_s"));
        }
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
