//! WebAssembly (`wasm-bindgen`) bindings for `SubWireFEC`.

use sub_wirefec_core::{RsCodec, SwRlncDecoder, TetrysEncoder};
use wasm_bindgen::prelude::*;

/// Encode `k` systematic shards into `k + r` concatenated shards of `symbol_len` bytes.
#[wasm_bindgen]
pub fn rs_encode_block(k: u8, n: u8, symbol_len: u16, data: &[u8]) -> Result<Vec<u8>, JsValue> {
    if n <= k || symbol_len == 0 {
        return Err(JsValue::from_str("invalid RS (k, n, symbol_len)"));
    }
    let sym = symbol_len as usize;
    let r = n - k;
    let rs = RsCodec::new(k as usize, r as usize).map_err(|e| JsValue::from_str(&e.to_string()))?;
    if data.len() != (k as usize) * sym {
        return Err(JsValue::from_str("input length mismatch"));
    }
    let d_refs: Vec<&[u8]> = data.chunks_exact(sym).collect();
    let mut parity = vec![0u8; (r as usize) * sym];
    {
        let mut p_refs: Vec<&mut [u8]> = parity.chunks_exact_mut(sym).collect();
        rs.encode_into(&d_refs, &mut p_refs)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
    }
    let mut out = Vec::with_capacity((n as usize) * sym);
    out.extend_from_slice(data);
    out.extend_from_slice(&parity);
    Ok(out)
}

/// Decode `k` source shards from `n` concatenated shards filtered by `present_mask`.
#[wasm_bindgen]
pub fn rs_decode_block(
    k: u8,
    n: u8,
    symbol_len: u16,
    shards: &[u8],
    present_mask: &[u8],
) -> Result<Vec<u8>, JsValue> {
    if n <= k || symbol_len == 0 || present_mask.len() < n as usize {
        return Err(JsValue::from_str("invalid RS decode arguments"));
    }
    let sym = symbol_len as usize;
    let rs = RsCodec::new(k as usize, (n - k) as usize)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    if shards.len() < (n as usize) * sym {
        return Err(JsValue::from_str("shards buffer truncated"));
    }
    let mut idxs = Vec::new();
    let mut recv: Vec<&[u8]> = Vec::new();
    for i in 0..(n as usize) {
        if present_mask[i] != 0 {
            idxs.push(i as u8);
            recv.push(&shards[i * sym..(i + 1) * sym]);
            if idxs.len() == k as usize {
                break;
            }
        }
    }
    let decoded = rs
        .decode_alloc(&idxs, &recv)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = Vec::with_capacity((k as usize) * sym);
    for s in decoded {
        out.extend_from_slice(&s);
    }
    Ok(out)
}

fn validate_simulation(mode: u8, loss_rate: f64) -> Result<(), &'static str> {
    if mode > 1 || !(0.0..=1.0).contains(&loss_rate) {
        return Err("expected window mode 0 or 1 and loss rate in [0, 1]");
    }
    Ok(())
}

/// Simulate sliding-window packet loss recovery and return a JSON summary.
#[wasm_bindgen]
pub fn simulate_loss_json(mode: u8, loss_rate: f64, seed: u64) -> Result<String, JsValue> {
    validate_simulation(mode, loss_rate).map_err(JsValue::from_str)?;
    const W: usize = 32;
    const T: usize = 64;
    let mut enc = TetrysEncoder::<W, T>::new(T).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut dec = SwRlncDecoder::<W, T>::new(T).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut sym = [0u8; T];
    let mut repair = [0u8; T];
    let mut out = [0u8; T];
    let mut ack_bm = [0u8; 8];
    let mut rng = seed.wrapping_add(1);
    let mut dropped = 0u32;

    for seq in 0u32..256 {
        sym.fill((seq & 0xFF) as u8);
        enc.push_source(&sym)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let p = ((rng >> 11) as f64) / ((1u64 << 53) as f64);
        if p >= loss_rate {
            dec.push_source(seq, &sym)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
        } else {
            dropped += 1;
        }
        if seq % 3 == 2 || p < loss_rate {
            let (first, wlen, rseed) = enc
                .emit_repair_seeded(0, &mut repair)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            dec.push_repair_seeded(first, wlen, rseed, &repair)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
        }
        while dec.pop_in_order(&mut out).is_some() {}
        let (acked, bm_len) = dec.build_feedback_ack(&mut ack_bm);
        enc.apply_feedback_ack(acked, &ack_bm[..bm_len]);
    }
    Ok(format!(
        "{{\"mode\":{mode},\"packets\":256,\"dropped\":{dropped},\"delivered\":{},\"evicted_unsolved\":{}}}",
        dec.delivered_count, dec.evicted_unsolved
    ))
}

#[test]
fn reject_unsupported_modes_and_nonfinite_or_invalid_rates() {
    for rate in [f64::NAN, f64::INFINITY, -0.01, 1.1] {
        assert!(validate_simulation(0, rate).is_err());
    }
    assert!(validate_simulation(2, 0.5).is_err());
    assert!(validate_simulation(1, 1.0).is_ok());
}
