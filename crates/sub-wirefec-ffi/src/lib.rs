//! Panic-safe C99 FFI bindings for `SubWireFEC`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_wirefec_core::{RaptorQDecoder, RaptorQEncoder, RsCodec, TetrysEncoder};

pub const SUB_WIREFEC_OK: i32 = 0;
pub const SUB_WIREFEC_ERR_NULL: i32 = 1;
pub const SUB_WIREFEC_ERR_ARG: i32 = 2;
pub const SUB_WIREFEC_ERR_CODEC: i32 = 3;
pub const SUB_WIREFEC_ERR_PANIC: i32 = 4;

const TETRYS_W: usize = 64;
const TETRYS_T: usize = 1500;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").expect("empty"));
}

fn set_error(msg: &str) {
    let cs = CString::new(msg.replace('\0', " "))
        .unwrap_or_else(|_| CString::new("error").expect("valid"));
    LAST_ERROR.with(|slot| *slot.borrow_mut() = cs);
}

fn clear_error() {
    set_error("");
}

pub struct SubTetrysHandle(TetrysEncoder<TETRYS_W, TETRYS_T>);

#[no_mangle]
pub extern "C" fn sub_wirefec_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn sub_wirefec_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// # Safety
/// `data_flat` must hold `k * symbol_len` bytes; `parity_flat` must be writable for `r * symbol_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_rs_encode(
    k: u8,
    r: u8,
    symbol_len: usize,
    data_flat: *const u8,
    parity_flat: *mut u8,
) -> i32 {
    if data_flat.is_null() || parity_flat.is_null() {
        set_error("null pointer argument");
        return SUB_WIREFEC_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let rs = RsCodec::new(k as usize, r as usize)?;
        if symbol_len == 0 {
            return Err(sub_wirefec_core::FecError::InvalidArgument);
        }
        let d_all = unsafe { slice::from_raw_parts(data_flat, rs.data_shards * symbol_len) };
        let p_all =
            unsafe { slice::from_raw_parts_mut(parity_flat, rs.parity_shards * symbol_len) };
        let d_refs: Vec<&[u8]> = d_all.chunks_exact(symbol_len).collect();
        let mut p_refs: Vec<&mut [u8]> = p_all.chunks_exact_mut(symbol_len).collect();
        rs.encode_into(&d_refs, &mut p_refs)
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_WIREFEC_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_WIREFEC_ERR_CODEC
        }
        Err(_) => {
            set_error("panic caught in sub_wirefec_rs_encode");
            SUB_WIREFEC_ERR_PANIC
        }
    }
}

/// # Safety
/// `shard_indices` must hold `k` bytes, `received_flat` `k * symbol_len` bytes, and `out_data_flat` `k * symbol_len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_rs_decode(
    k: u8,
    r: u8,
    symbol_len: usize,
    shard_indices: *const u8,
    received_flat: *const u8,
    out_data_flat: *mut u8,
) -> i32 {
    if shard_indices.is_null() || received_flat.is_null() || out_data_flat.is_null() {
        set_error("null pointer argument");
        return SUB_WIREFEC_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let rs = RsCodec::new(k as usize, r as usize)?;
        if symbol_len == 0 {
            return Err(sub_wirefec_core::FecError::InvalidArgument);
        }
        let idxs = unsafe { slice::from_raw_parts(shard_indices, rs.data_shards) };
        let recv_all = unsafe { slice::from_raw_parts(received_flat, rs.data_shards * symbol_len) };
        let recv_refs: Vec<&[u8]> = recv_all.chunks_exact(symbol_len).collect();
        let decoded = rs.decode_alloc(idxs, &recv_refs)?;
        let out_all =
            unsafe { slice::from_raw_parts_mut(out_data_flat, rs.data_shards * symbol_len) };
        for (i, sym) in decoded.iter().enumerate() {
            out_all[i * symbol_len..(i + 1) * symbol_len].copy_from_slice(sym);
        }
        Ok::<(), sub_wirefec_core::FecError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_WIREFEC_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_WIREFEC_ERR_CODEC
        }
        Err(_) => {
            set_error("panic caught in sub_wirefec_rs_decode");
            SUB_WIREFEC_ERR_PANIC
        }
    }
}

#[no_mangle]
pub extern "C" fn sub_wirefec_tetrys_new(symbol_len: usize) -> *mut SubTetrysHandle {
    match TetrysEncoder::<TETRYS_W, TETRYS_T>::new(symbol_len) {
        Ok(enc) => Box::into_raw(Box::new(SubTetrysHandle(enc))),
        Err(e) => {
            set_error(&e.to_string());
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `h`, `symbol`, and `out_seq` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_tetrys_push_source(
    h: *mut SubTetrysHandle,
    symbol: *const u8,
    len: usize,
    out_seq: *mut u32,
) -> i32 {
    if h.is_null() || symbol.is_null() || out_seq.is_null() {
        set_error("null pointer argument");
        return SUB_WIREFEC_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &mut *h };
        let sym = unsafe { slice::from_raw_parts(symbol, len) };
        let seq = handle.0.push_source(sym)?;
        unsafe { *out_seq = seq };
        Ok::<(), sub_wirefec_core::FecError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_WIREFEC_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_WIREFEC_ERR_CODEC
        }
        Err(_) => SUB_WIREFEC_ERR_PANIC,
    }
}

/// # Safety
/// `h`, `out_sym`, `out_first`, `out_wlen`, and `out_seed` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_tetrys_emit_repair(
    h: *mut SubTetrysHandle,
    seed: u64,
    out_sym: *mut u8,
    len: usize,
    out_first: *mut u32,
    out_wlen: *mut u32,
    out_seed: *mut u64,
) -> i32 {
    if h.is_null()
        || out_sym.is_null()
        || out_first.is_null()
        || out_wlen.is_null()
        || out_seed.is_null()
    {
        set_error("null pointer argument");
        return SUB_WIREFEC_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &mut *h };
        let dst = unsafe { slice::from_raw_parts_mut(out_sym, len) };
        let (first, wlen, used_seed) = handle.0.emit_repair_seeded(seed, dst)?;
        unsafe {
            *out_first = first;
            *out_wlen = wlen as u32;
            *out_seed = used_seed;
        }
        Ok::<(), sub_wirefec_core::FecError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_WIREFEC_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_WIREFEC_ERR_CODEC
        }
        Err(_) => SUB_WIREFEC_ERR_PANIC,
    }
}

/// # Safety
/// `h` must be NULL or returned by [`sub_wirefec_tetrys_new`].
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_tetrys_free(h: *mut SubTetrysHandle) {
    if !h.is_null() {
        unsafe { drop(Box::from_raw(h)) };
    }
}

/// # Safety
/// `block` must hold `block_len` readable bytes; `out_sym` must hold `symbol_len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_raptorq_encode(
    block: *const u8,
    block_len: usize,
    symbol_len: usize,
    esi: u32,
    out_sym: *mut u8,
) -> i32 {
    if block.is_null() || out_sym.is_null() {
        set_error("null pointer argument");
        return SUB_WIREFEC_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let data = unsafe { slice::from_raw_parts(block, block_len) };
        let out = unsafe { slice::from_raw_parts_mut(out_sym, symbol_len) };
        let enc = RaptorQEncoder::new(data, symbol_len)?;
        enc.encode_symbol(esi, out)
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_WIREFEC_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_WIREFEC_ERR_CODEC
        }
        Err(_) => SUB_WIREFEC_ERR_PANIC,
    }
}

/// # Safety
/// `esis` must hold `count` entries, `syms_flat` `count * symbol_len` bytes, and `out_ptr`/`out_len` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_raptorq_decode(
    k: usize,
    symbol_len: usize,
    exact_len: usize,
    esis: *const u32,
    syms_flat: *const u8,
    count: usize,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if esis.is_null() || syms_flat.is_null() || out_ptr.is_null() || out_len.is_null() {
        set_error("null pointer argument");
        return SUB_WIREFEC_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut dec = RaptorQDecoder::new(k, symbol_len)?;
        let e_slice = unsafe { slice::from_raw_parts(esis, count) };
        let s_slice = unsafe { slice::from_raw_parts(syms_flat, count * symbol_len) };
        for i in 0..count {
            dec.push_symbol(e_slice[i], &s_slice[i * symbol_len..(i + 1) * symbol_len])?;
        }
        let boxed = dec.decode(exact_len)?.into_boxed_slice();
        let len = boxed.len();
        let ptr = Box::into_raw(boxed) as *mut u8;
        unsafe {
            *out_ptr = ptr;
            *out_len = len;
        }
        Ok::<(), sub_wirefec_core::FecError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_WIREFEC_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_WIREFEC_ERR_CODEC
        }
        Err(_) => SUB_WIREFEC_ERR_PANIC,
    }
}

/// # Safety
/// `ptr` and `len` must match a boxed slice previously returned by this library.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_bytes_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    unsafe {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}
