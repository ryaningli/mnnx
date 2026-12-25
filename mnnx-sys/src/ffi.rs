//! Generated declarations for the `mnnx` C ABI shim.
//!
//! The bindings are produced by `build.rs` from `csrc/mnnx_shim.h` using
//! `bindgen` allowlists for `Mnnx*`, `mnnx_*`, and `MNNX_*`.

#![allow(
    clippy::all,
    dead_code,
    missing_docs,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals
)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
