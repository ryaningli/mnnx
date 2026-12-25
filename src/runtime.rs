//! Runtime version and capability probes.
//!
//! Values come directly from MNN. Capability probes report MNN errors instead
//! of substituting Rust-side defaults.

use std::ffi::CStr;
use std::sync::OnceLock;

use mnnx_sys::ffi;

use crate::error::{Error, Result};

/// MNN runtime capability bits reported by the current executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Capabilities {
    /// Whether the current runtime supports FP16 computation.
    pub fp16: bool,
    /// Whether the current runtime supports dot-product instructions.
    pub dot_product: bool,
    /// Whether the current runtime supports low-power execution.
    pub low_power: bool,
}

/// Returns the MNN version string.
///
/// The value is read once from MNN and cached for the lifetime of the process.
pub fn version() -> &'static str {
    static VERSION: OnceLock<&'static str> = OnceLock::new();
    VERSION.get_or_init(|| {
        // SAFETY: `mnnx_version` returns a pointer to a static NUL-terminated
        // string managed by MNN (it wraps `MNN::getVersion`), or an empty
        // string literal. It stays valid for the lifetime of the process.
        let pointer = unsafe { ffi::mnnx_version() };
        if pointer.is_null() {
            return "";
        }
        // SAFETY: the pointer is non-null and points to a NUL-terminated
        // static string valid for the entire process lifetime.
        let bytes = unsafe { CStr::from_ptr(pointer) }.to_bytes();
        std::str::from_utf8(bytes).unwrap_or("")
    })
}

/// Probes the current MNN runtime capabilities.
///
/// # Errors
///
/// Returns an error if MNN cannot report runtime capabilities, for example when
/// no current executor is available.
pub fn capabilities() -> Result<Capabilities> {
    let mut raw = ffi::MnnxCapabilities::default();
    // SAFETY: `raw` is a valid, writable output struct for the duration of the
    // call. The shim validates its arguments and contains C++ exceptions.
    let status = unsafe { ffi::mnnx_capabilities(&mut raw) };
    Error::from_status(status)?;
    Ok(Capabilities {
        fp16: raw.fp16 != 0,
        dot_product: raw.dot_product != 0,
        low_power: raw.low_power != 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty_and_cached() {
        let first = version();
        assert!(!first.is_empty());
        assert_eq!(first, version());
    }

    #[test]
    fn capabilities_match_the_mnn_probe() {
        let capabilities = capabilities().expect("MNN capability probe must succeed");
        let mut raw = ffi::MnnxCapabilities::default();
        // SAFETY: `raw` is writable and the probe requires no other state.
        let status = unsafe { ffi::mnnx_capabilities(&mut raw) };
        assert_eq!(status, ffi::MNNX_OK);
        assert_eq!(capabilities.fp16, raw.fp16 != 0);
        assert_eq!(capabilities.dot_product, raw.dot_product != 0);
        assert_eq!(capabilities.low_power, raw.low_power != 0);
    }
}
