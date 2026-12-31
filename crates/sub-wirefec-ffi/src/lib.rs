//! Panic-safe C99 FFI bindings for `SubWireFEC`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_wirefec_core::{
    FecError, RaptorQDecoder, RaptorQEncoder, RsCodec, TetrysEncoder, MAX_BLOCK_BYTES,
    MAX_SYMBOL_BYTES,
};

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

fn payload_bytes(count: usize, symbol_len: usize) -> Result<usize, FecError> {
    if count == 0 || !(1..=MAX_SYMBOL_BYTES as usize).contains(&symbol_len) {
        return Err(FecError::InvalidArgument);
    }
    count
        .checked_mul(symbol_len)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(FecError::LimitExceeded)
}

// C output buffers may initially contain uninitialized bytes.
/// # Safety
/// Caller provides exclusive write access to one allocation of at least
/// `len` bytes for 'a. Length is at most isize::MAX.
unsafe fn output<'a>(ptr: *mut u8, len: usize) -> &'a mut [u8] {
    // SAFETY: caller guarantees the exclusive range, byte alignment suffices.
    // Initialize every byte before creating the Rust slice.
    unsafe {
        ptr.write_bytes(0, len);
        slice::from_raw_parts_mut(ptr, len)
    }
}

pub struct SubTetrysHandle(TetrysEncoder<TETRYS_W, TETRYS_T>);

#[no_mangle]
pub extern "C" fn sub_wirefec_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Thread-local, borrowed until the next error update or thread exit.
#[no_mangle]
pub extern "C" fn sub_wirefec_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// # Safety
/// Each buffer occupies one allocation. Inputs are initialized and readable.
/// Typed pointers are aligned. Outputs are exclusive and disjoint from all other arguments.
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
        let data_len = payload_bytes(rs.data_shards, symbol_len)?;
        let parity_len = payload_bytes(rs.parity_shards, symbol_len)?;
        // SAFETY: checked byte lengths, initialized input and exclusive disjoint
        // output per caller contract. Both pointers require only byte alignment.
        let (d_all, p_all) = unsafe {
            (
                slice::from_raw_parts(data_flat, data_len),
                output(parity_flat, parity_len),
            )
        };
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
/// Each buffer occupies one allocation. Inputs are initialized and readable.
/// Typed pointers are aligned. Outputs are exclusive and disjoint from all other arguments.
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
        let bytes = payload_bytes(rs.data_shards, symbol_len)?;
        // SAFETY: k is bounded by the codec. Both initialized byte ranges are
        // readable per caller contract, with checked payload length.
        let (idxs, recv_all) = unsafe {
            (
                slice::from_raw_parts(shard_indices, rs.data_shards),
                slice::from_raw_parts(received_flat, bytes),
            )
        };
        let recv_refs: Vec<&[u8]> = recv_all.chunks_exact(symbol_len).collect();
        let decoded = rs.decode_alloc(idxs, &recv_refs)?;
        for (i, sym) in decoded.iter().enumerate() {
            // SAFETY: i < k, checked k * symbol_len fits the caller's exclusive
            // byte buffer. Each decoded row is separate initialized storage.
            unsafe {
                out_data_flat
                    .add(i * symbol_len)
                    .copy_from_nonoverlapping(sym.as_ptr(), symbol_len)
            };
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
/// Buffers are individually contiguous, disjoint and aligned for their types.
/// Inputs are initialized, outputs exclusive.
/// Live exclusive handle, `len` readable symbol bytes and one writable u32.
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
        if !h.is_aligned() || !out_seq.is_aligned() || !(1..=TETRYS_T).contains(&len) {
            return Err(FecError::InvalidArgument);
        }
        // SAFETY: aligned exclusive live handle and disjoint initialized byte
        // input per contract. Length is bounded by TETRYS_T.
        let (handle, sym) = unsafe { (&mut *h, slice::from_raw_parts(symbol, len)) };
        let seq = handle.0.push_source(sym)?;
        // SAFETY: checked alignment and caller-provided distinct writable u32.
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
/// Buffers are individually contiguous, disjoint and aligned for their types.
/// Inputs are initialized, outputs exclusive.
/// Live exclusive handle, `len` writable symbol bytes and one writable value per output.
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
        if !h.is_aligned()
            || !out_first.is_aligned()
            || !out_wlen.is_aligned()
            || !out_seed.is_aligned()
            || !(1..=TETRYS_T).contains(&len)
        {
            return Err(FecError::InvalidArgument);
        }
        // SAFETY: aligned exclusive handle and separate writable byte range
        // per contract, bounded by TETRYS_T.
        let (handle, dst) = unsafe { (&mut *h, output(out_sym, len)) };
        let (first, wlen, used_seed) = handle.0.emit_repair_seeded(seed, dst)?;
        // SAFETY: checked alignments and distinct caller-owned writable values.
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
/// Each buffer occupies one allocation. Inputs are initialized and readable.
/// Typed pointers are aligned. Outputs are exclusive and disjoint from all other arguments.
/// `h` must be NULL or a unique live handle returned by [`sub_wirefec_tetrys_new`].
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_tetrys_free(h: *mut SubTetrysHandle) {
    if !h.is_null() {
        // SAFETY: caller transfers the live, unique Box from tetrys_new once.
        unsafe { drop(Box::from_raw(h)) };
    }
}

/// # Safety
/// Each buffer occupies one allocation. Inputs are initialized and readable.
/// Typed pointers are aligned. Outputs are exclusive and disjoint from all other arguments.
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
        payload_bytes(1, symbol_len)?;
        if !(1..=MAX_BLOCK_BYTES).contains(&block_len) {
            return Err(FecError::LimitExceeded);
        }
        // SAFETY: bounded byte sizes, initialized input and exclusive disjoint
        // output per caller contract. Byte pointers require no extra alignment.
        let (data, out) = unsafe {
            (
                slice::from_raw_parts(block, block_len),
                output(out_sym, symbol_len),
            )
        };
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
/// Each buffer occupies one allocation. Inputs are initialized and readable.
/// Typed pointers are aligned. Outputs are exclusive and disjoint from all other arguments.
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
        let bytes = payload_bytes(count, symbol_len)?;
        if count > 2 * k + 32
            || exact_len.div_ceil(symbol_len) != k
            || !esis.is_aligned()
            || !out_ptr.is_aligned()
            || !out_len.is_aligned()
        {
            return Err(FecError::InvalidArgument);
        }
        // SAFETY: count <= 2 * 8192 + 32 bounds the aligned u32 array.
        // Payload byte length checked above. Caller supplies initialized ranges.
        let (e_slice, s_slice) = unsafe {
            (
                slice::from_raw_parts(esis, count),
                slice::from_raw_parts(syms_flat, bytes),
            )
        };
        for i in 0..count {
            dec.push_symbol(e_slice[i], &s_slice[i * symbol_len..(i + 1) * symbol_len])?;
        }
        let boxed = dec.decode(exact_len)?.into_boxed_slice();
        let len = boxed.len();
        let ptr = Box::into_raw(boxed) as *mut u8;
        // SAFETY: alignment checked, both caller-owned outputs are distinct and writable.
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
/// Each buffer occupies one allocation. Inputs are initialized and readable.
/// Typed pointers are aligned. Outputs are exclusive and disjoint from all other arguments.
/// Return a unique live allocation from raptorq_decode with its exact length once.
#[no_mangle]
pub unsafe extern "C" fn sub_wirefec_bytes_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: caller returns the original unique Box allocation and exact byte length once.
    unsafe {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
    }
}

#[test]
fn reject_invalid_lengths_and_alignment_before_access() {
    let input = [1u8; 4];
    let ids = [0u32; 2];
    let mut out = [17; 4];
    let mut ptr = ptr::null_mut();
    let mut len = 0;
    // SAFETY: disjoint live buffers. Invalid sizes and misaligned ESI addresses
    // are rejected before creating any slice or dereferencing any pointer.
    unsafe {
        assert_eq!(
            sub_wirefec_rs_encode(2, 1, usize::MAX, input.as_ptr(), out.as_mut_ptr()),
            SUB_WIREFEC_ERR_CODEC
        );
        assert_eq!(
            sub_wirefec_rs_decode(
                2,
                1,
                usize::MAX,
                input.as_ptr(),
                input.as_ptr(),
                out.as_mut_ptr()
            ),
            SUB_WIREFEC_ERR_CODEC
        );
        assert_eq!(
            sub_wirefec_raptorq_encode(input.as_ptr(), usize::MAX, 2, 0, out.as_mut_ptr()),
            SUB_WIREFEC_ERR_CODEC
        );
        for (addr, count) in [
            (ids.as_ptr(), usize::MAX),
            (ids.as_ptr(), isize::MAX as usize),
            (ids.as_ptr().byte_add(1), 1),
        ] {
            assert_eq!(
                sub_wirefec_raptorq_decode(
                    1,
                    2,
                    2,
                    addr,
                    input.as_ptr(),
                    count,
                    &mut ptr,
                    &mut len
                ),
                SUB_WIREFEC_ERR_CODEC
            );
        }
    }
    assert_eq!(out, [17; 4]);
    assert!(ptr.is_null());
}
