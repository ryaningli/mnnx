//! Opaque MNN Express `VARP` handle for logits output.
//!
//! [`Var`] owns one handle to a shared MNN `Express::VARP`. Clones share the
//! underlying variable; each handle is released exactly once.

use std::fmt;
use std::ptr::NonNull;
use std::slice;

use mnnx_sys::ffi as sys;

use super::ffi;
use crate::error::Result;
use crate::tensor::{DType, DimensionType};

/// An opaque MNN Express `VARP` handle, for example logits returned by
/// `Llm::forward`.
///
/// `Var` is `Send` and not `Sync`. Clones share the same MNN variable, so
/// metadata and mapped data reflect the same `VARP`; each handle is destroyed
/// exactly once.
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<mnnx::llm::Var>();
/// ```
pub struct Var {
    raw: NonNull<sys::MnnxVar>,
}

// SAFETY: `Var` uniquely owns one shim handle to a shared MNN `VARP`; the
// underlying `VARP` has no thread-affine state. Mapped reads require `&mut
// self`, and no `Sync` implementation is provided because MNN variables are
// not synchronized for shared access.
unsafe impl Send for Var {}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Var").finish_non_exhaustive()
    }
}

impl Clone for Var {
    fn clone(&self) -> Self {
        // The shim clone shares the underlying `VARP`; allocation failure is
        // the only failure path and cannot be reported through `Clone`.
        let raw = ffi::var_clone(self.raw).expect("failed to clone MNN Var handle");
        Self { raw }
    }
}

impl Drop for Var {
    fn drop(&mut self) {
        ffi::var_destroy(self.raw);
    }
}

impl Var {
    /// Creates a `Var` from a shim handle returned by `mnnx_llm_forward`.
    pub(crate) fn from_raw(raw: NonNull<sys::MnnxVar>) -> Self {
        Self { raw }
    }

    /// Returns the underlying shim handle for crate-internal engine calls.
    pub(crate) fn raw(&self) -> NonNull<sys::MnnxVar> {
        self.raw
    }

    /// Returns the shape dimensions reported by MNN.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the variable metadata cannot be read.
    pub fn shape(&self) -> Result<Vec<i32>> {
        ffi::var_shape(self.raw)
    }

    /// Returns the element data type reported by MNN.
    ///
    /// # Errors
    ///
    /// Returns an unsupported error for vector types or Halide types without a
    /// [`DType`] variant, or an MNN or shim error when metadata cannot be read.
    pub fn dtype(&self) -> Result<DType> {
        let raw = ffi::var_dtype(self.raw)?;
        DType::from_halide(raw.code, raw.bits, raw.lanes).ok_or_else(ffi::unsupported)
    }

    /// Returns the tensor layout reported by MNN.
    ///
    /// # Errors
    ///
    /// Returns an unsupported error for layouts outside the MNN
    /// [`DimensionType`] mapping, or an MNN or shim error when metadata cannot
    /// be read.
    pub fn layout(&self) -> Result<DimensionType> {
        let raw = ffi::var_layout(self.raw)?;
        DimensionType::from_raw(raw).ok_or_else(ffi::unsupported)
    }

    /// Returns the number of elements in the variable.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when metadata cannot be read.
    pub fn element_count(&self) -> Result<usize> {
        ffi::var_element_count(self.raw)
    }

    /// Maps the variable as float32 data and returns a borrowed slice.
    ///
    /// The slice stays valid while the underlying MNN variable lives (through
    /// this handle or any clone). The mutable borrow prevents concurrent access
    /// through this handle.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the variable is not a float32
    /// scalar type, or an MNN or shim error when the mapping fails.
    pub fn read_f32(&mut self) -> Result<&[f32]> {
        let data = ffi::var_read_f32(self.raw)?;
        let count = self.element_count()?;
        if count == 0 {
            return Ok(&[]);
        }
        // SAFETY: the shim returned a non-null pointer to MNN's float32 mapping
        // for the live `VARP` behind `self.raw`; `count` is the element count
        // reported by MNN, and the returned slice is tied to `&mut self` so
        // this handle cannot be mutated or read again while the slice lives.
        Ok(unsafe { slice::from_raw_parts(data, count) })
    }

    /// Maps the variable as float32 data and copies it into a new `Vec`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Var::read_f32`].
    pub fn to_f32_vec(&mut self) -> Result<Vec<f32>> {
        self.read_f32().map(|values| values.to_vec())
    }
}
