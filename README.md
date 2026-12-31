# SubWireFEC

Strict `#![no_std]` bare-metal forward error correction (FEC) and network-coding library in pure Rust using the `SWF1` packet framing format.

## Modes

- **Mode 0 (`TETRYS_WINDOW`):** Zero-allocation elastic sliding-window on-the-fly network coding (`RFC 9407` style).
- **Mode 1 (`SW_RLNC`):** Zero-allocation sliding-window RLNC decoder with banded `GF(2^8)` Gaussian elimination and early-eviction window management.
- **Mode 2 (`RS_GF256`):** Systematic MDS Reed-Solomon over `GF(2^8)` (`RFC 5510` / `RFC 6865`), zero-alloc for `k <= 64`.
- **Mode 3 (`RAPTORQ_RFC6330`, `alloc`):** Systematic fountain code with LDPC + HDPC + LT pre-coding and sparse-first inactivation decoding.

## Workspace Crates

- `crates/sub-wirefec-core`: strict `#![no_std]` zero-alloc core (`#![forbid(unsafe_code)]` default, optional `alloc`, `std`, `simd`).
- `crates/sub-wirefec-cli`: `sub-wirefec` CLI (`encode`, `decode`, `simulate`, `info`, `bench`).
- `crates/sub-wirefec-ffi`: C99 FFI (`libsub_wirefec.so.0`, `sub_wirefec.h`, `sub-wirefec.pc`).
- `crates/sub-wirefec-wasm`: `wasm-bindgen` bindings for `wasm32-unknown-unknown`.

## Build and Test

```sh
cargo test --locked --no-default-features -p sub-wirefec-core
cargo test --locked --workspace
cargo check --locked --no-default-features -p sub-wirefec-core --target x86_64-unknown-none
cargo check --locked -p sub-wirefec-wasm --target wasm32-unknown-unknown
```

## License

Source-available under the MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
