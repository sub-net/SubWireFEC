# SubWireFEC

Strict `#![no_std]` bare-metal forward error correction (FEC) and network-coding library in pure Rust using the `SWF1` packet framing format.

## Modes

| SWF1 mode | Coding scheme |
| --- | --- |
| 0 | Tetrys elastic window encoder |
| 1 | Sliding-window RLNC decoder with early eviction and GF(256) Gauss–Jordan elimination |
| 2 | Systematic dense GF(256) fountain with seeded repair rows (`RaptorQ` API, requires `alloc`) |
| 3, 4 | Cauchy systematic Reed–Solomon over GF(256), with stack decoding for K ≤ 64 |

SWF1 defines its own wire format. The mode names do not imply RFC interoperability.
Mode 2 omits RFC 6330 precoding. Modes 3 and 4 share a Cauchy matrix and do
not implement RFC 5510 or 6865 framing.

Window peers start at zero or agree on `with_base_seq` and use wrapping u32
serial arithmetic within half the sequence space. Seeded repairs stop at the
first selective ACK hole. Explicit repairs signal holes with zero coefficients
(SWF1 coefficient mode 0). Size the stack for inline window storage. At W = 256
and T = 9000 each peer needs over 2 MiB plus construction and call space.

The CLI stores one systematic mode 2 source block with ESI 0, the original
byte length in the stream field, K zero-padded symbols and a required CRC32C
trailer. It adds no repair symbols. Symbol size is 1–9000 bytes. The padded
block is limited to 8192 symbols and 64 MiB. The fountain decoder retains
at most K + 32 distinct repair ESIs and 64 MiB of repair payload per block.

## Workspace Crates

- `crates/sub-wirefec-core`: strict `#![no_std]` zero-alloc core (`#![forbid(unsafe_code)]` default, optional `alloc`, `std`, `simd`).
- `crates/sub-wirefec-cli`: `sub-wirefec` CLI (`encode`, `decode`, `simulate`, `info`, `bench`).
- `crates/sub-wirefec-ffi`: C99 FFI (`libsub_wirefec.so.0`, `sub_wirefec.h`, `sub-wirefec.pc`).
- `crates/sub-wirefec-wasm`: `wasm-bindgen` bindings for `wasm32-unknown-unknown`.

## SIMD and benchmarks

Rust 1.89 or newer is required for stable AVX-512 and GFNI intrinsics.
The CLI enables `std` and `simd` by default. On x86-64 it detects GFNI,
AVX-512, AVX2, SSE4.1/SSSE3 and SSE2 at runtime. CRC32C uses SSE4.2 with
PCLMULQDQ folding for large inputs. Without `std`, the target features select
the kernels at compile time. AArch64 uses NEON and WASM uses `+simd128`.
Disable `simd` for the portable safe Rust implementation.

`sub-wirefec bench --json` reports decimal GB/s of source bytes for block
coding, delivered bytes for streaming, and input bytes for GF and CRC32C.
RS and fountain decoding each recover four erasures from 20 sources.
The streaming case inserts a later source and a two-symbol repair, then
drains both symbols. The fountain encoder borrows its input until dropped.

## Build and Test

```sh
cargo test --locked --no-default-features -p sub-wirefec-core
cargo test --locked --workspace
cargo check --locked --no-default-features -p sub-wirefec-core --target x86_64-unknown-none
cargo check --locked -p sub-wirefec-wasm --target wasm32-unknown-unknown
```

## License

Source-available under the MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
