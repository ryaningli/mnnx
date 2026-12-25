//! Session execution, metadata, resizing, and callbacks.
//!
//! A [`Session`] borrows its parent [`Interpreter`](crate::Interpreter) through
//! shared ownership and is created from [`SessionConfig`](crate::SessionConfig)
//! values. Input and output names are cached in MNN map order at creation.
//! Mutating operations take `&mut self`; [`Outputs`] borrows the session so
//! mapped output memory cannot outlive a resize or subsequent run.

mod callback;
mod inputs;
mod outputs;
mod run;

use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use mnnx_sys::ffi;

use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::interpreter::{InterpreterInner, read_string};
use crate::tensor::{DType, DimensionType, Shape, TensorInfo};

pub use callback::OperatorInfo;
pub use inputs::{InputRef, Inputs};
pub use outputs::Outputs;
pub use run::RunOptions;

/// MNN session resize status reported by `SessionInfoCode::RESIZE_STATUS`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResizeStatus {
    /// The session is ready to execute (`0`).
    Ready = 0,
    /// The session needs memory allocation (`1`).
    NeedMalloc = 1,
    /// The session needs resizing (`2`).
    NeedResize = 2,
}

impl ResizeStatus {
    fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            0 => Some(Self::Ready),
            1 => Some(Self::NeedMalloc),
            2 => Some(Self::NeedResize),
            _ => None,
        }
    }
}

/// Session statistics reported by MNN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionStats {
    /// Session memory usage in megabytes.
    pub memory_mb: f32,
    /// Session FLOP count in millions.
    pub flops_m: f32,
    /// Session thread count.
    pub threads: i32,
    /// Current session resize status.
    pub resize_status: ResizeStatus,
}

/// An MNN session handle.
///
/// `Session` is `Send` and `!Sync`. It keeps its interpreter alive through
/// shared ownership and releases the native session on drop. Input and output
/// names are cached in MNN map order; metadata queries read current tensor
/// state after resizes.
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<mnnx::Session>();
/// ```
pub struct Session {
    inner: Arc<InterpreterInner>,
    raw: NonNull<ffi::MnnxSession>,
    input_names: Vec<String>,
    output_names: Vec<String>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: A `Session` uniquely owns its native session handle and releases it
// once in `Drop`. `&Session` cannot be shared across threads because `Session`
// is `!Sync` (enforced by `PhantomData<Cell<()>>` and the non-`Sync` raw
// pointer), while all mutating operations require `&mut self`; the shim also
// serializes interpreter-wide access. Moving a session between threads is
// therefore sound.
unsafe impl Send for Session {}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("input_names", &self.input_names)
            .field("output_names", &self.output_names)
            .finish()
    }
}

impl Session {
    pub(crate) fn from_raw(
        inner: Arc<InterpreterInner>,
        raw: NonNull<ffi::MnnxSession>,
    ) -> Result<Self> {
        match query_names(&inner, raw) {
            Ok((input_names, output_names)) => Ok(Self {
                inner,
                raw,
                input_names,
                output_names,
                _not_sync: PhantomData,
            }),
            Err(error) => {
                // SAFETY: `raw` was freshly created for this session and has no
                // Rust wrapper yet; `inner` is alive.
                let _ = unsafe { ffi::mnnx_interpreter_release_session(inner.raw(), raw.as_ptr()) };
                Err(error)
            }
        }
    }

    pub(crate) fn raw(&self) -> *mut ffi::MnnxSession {
        self.raw.as_ptr()
    }

    pub(crate) fn inner(&self) -> &Arc<InterpreterInner> {
        &self.inner
    }

    /// Returns the cached input names in MNN map order.
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Returns the cached output names in MNN map order.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Returns metadata for every session input in MNN map order.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when tensor metadata cannot be read or has an
    /// unsupported element type or layout.
    pub fn input_infos(&self) -> Result<Vec<TensorInfo>> {
        let mut infos = Vec::with_capacity(self.input_names.len());
        for (index, name) in self.input_names.iter().enumerate() {
            let tensor = self.input_tensor_at(index)?;
            infos.push(tensor_info(tensor, name)?);
        }
        Ok(infos)
    }

    /// Returns metadata for every session output in MNN map order.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when tensor metadata cannot be read or has an
    /// unsupported element type or layout.
    pub fn output_infos(&self) -> Result<Vec<TensorInfo>> {
        let mut infos = Vec::with_capacity(self.output_names.len());
        for (index, name) in self.output_names.iter().enumerate() {
            let tensor = self.output_tensor_at(index)?;
            infos.push(tensor_info(tensor, name)?);
        }
        Ok(infos)
    }

    /// Returns metadata for the input named `name`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the input does not exist, or an
    /// MNN/shim error when metadata cannot be read.
    pub fn input_info(&self, name: &str) -> Result<TensorInfo> {
        let index = self
            .input_names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(Error::invalid_argument)?;
        self.input_info_at(index)
    }

    /// Returns metadata for the input at `index` in MNN map order.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `index` is out of range, or an
    /// MNN/shim error when metadata cannot be read.
    pub fn input_info_at(&self, index: usize) -> Result<TensorInfo> {
        let name = self
            .input_names
            .get(index)
            .ok_or_else(Error::invalid_argument)?;
        let tensor = self.input_tensor_at(index)?;
        tensor_info(tensor, name)
    }

    /// Returns metadata for the output named `name`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the output does not exist, or an
    /// MNN/shim error when metadata cannot be read.
    pub fn output_info(&self, name: &str) -> Result<TensorInfo> {
        let index = self
            .output_names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(Error::invalid_argument)?;
        self.output_info_at(index)
    }

    /// Returns metadata for the output at `index` in MNN map order.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `index` is out of range, or an
    /// MNN/shim error when metadata cannot be read.
    pub fn output_info_at(&self, index: usize) -> Result<TensorInfo> {
        let name = self
            .output_names
            .get(index)
            .ok_or_else(Error::invalid_argument)?;
        let tensor = self.output_tensor_at(index)?;
        tensor_info(tensor, name)
    }

    /// Resizes one input tensor by name and resizes the session once.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an unknown name or invalid shape,
    /// an invalid-state error after the model was released, or an MNN/shim
    /// error when the resize request fails.
    pub fn resize_input(&mut self, name: &str, shape: &[i32]) -> Result<()> {
        self.resize_inputs([(name, shape)])
    }

    /// Resizes one input tensor by index and resizes the session once.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an out-of-range index or invalid
    /// shape, an invalid-state error after the model was released, or an
    /// MNN/shim error when the resize request fails.
    pub fn resize_input_at(&mut self, index: usize, shape: &[i32]) -> Result<()> {
        if index >= self.input_names.len() {
            return Err(Error::invalid_argument());
        }
        validate_resize_shape(shape)?;
        let updates = vec![(index, shape.to_vec())];
        self.apply_resize_updates(&updates)
    }

    /// Resizes several inputs and resizes the session once after all updates.
    ///
    /// All names, duplicates, and shapes are validated before any tensor is
    /// resized. An empty update list is a no-op.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an unknown or duplicate name or
    /// an invalid shape, an invalid-state error after the model was released,
    /// or an MNN/shim error when the resize request fails.
    pub fn resize_inputs<'a>(
        &mut self,
        updates: impl IntoIterator<Item = (&'a str, &'a [i32])>,
    ) -> Result<()> {
        let updates = resolve_resize_updates(&self.input_names, updates)?;
        self.apply_resize_updates(&updates)
    }

    /// Resizes the session using MNN `Interpreter::resizeSession`.
    ///
    /// MNN's `resizeSession` returns `void`, so shape-computation and
    /// allocation failures inside MNN are not reported by this call; check
    /// [`Session::resize_status`] and the next run result.
    ///
    /// # Errors
    ///
    /// Returns an invalid-state error when the model has been released, or an
    /// MNN/shim error when the handles are invalid.
    pub fn resize(&mut self) -> Result<()> {
        // SAFETY: both handles are live and belong to this session.
        let status =
            unsafe { ffi::mnnx_interpreter_resize_session(self.inner.raw(), self.raw.as_ptr()) };
        Error::from_status(status)
    }

    /// Returns MNN's session statistics.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when statistics cannot be read or the resize
    /// status value is not recognized.
    pub fn stats(&self) -> Result<SessionStats> {
        let mut raw = ffi::MnnxSessionStats::default();
        // SAFETY: both handles are live and `raw` is a writable out struct.
        let status = unsafe {
            ffi::mnnx_interpreter_session_stats(self.inner.raw(), self.raw.as_ptr(), &mut raw)
        };
        Error::from_status(status)?;
        let resize_status = ResizeStatus::from_raw(raw.resize_status).ok_or_else(unsupported)?;
        Ok(SessionStats {
            memory_mb: raw.memory_mb,
            flops_m: raw.flops_m,
            threads: raw.threads,
            resize_status,
        })
    }

    /// Returns session memory usage in megabytes.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Session::stats`].
    pub fn memory_mb(&self) -> Result<f32> {
        Ok(self.stats()?.memory_mb)
    }

    /// Returns session FLOP count in millions.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Session::stats`].
    pub fn flops_m(&self) -> Result<f32> {
        Ok(self.stats()?.flops_m)
    }

    /// Returns the session thread count.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Session::stats`].
    pub fn threads(&self) -> Result<i32> {
        Ok(self.stats()?.threads)
    }

    /// Returns the session resize status.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Session::stats`].
    pub fn resize_status(&self) -> Result<ResizeStatus> {
        Ok(self.stats()?.resize_status)
    }

    /// Returns the backends MNN reports for this session's pipelines.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when the backend list cannot be queried or
    /// contains a value outside the [`Backend`] contract.
    pub fn backends(&self) -> Result<Vec<Backend>> {
        let mut count = 0usize;
        // SAFETY: both handles are live; a size query passes a null buffer with
        // zero capacity and a writable count pointer.
        let status = unsafe {
            ffi::mnnx_interpreter_session_backends(
                self.inner.raw(),
                self.raw.as_ptr(),
                ptr::null_mut(),
                0,
                &mut count,
            )
        };
        Error::from_status(status)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut raw_backends = vec![0i32; count];
        let mut written = 0usize;
        // SAFETY: `raw_backends` has `count` elements and is valid for the call.
        let status = unsafe {
            ffi::mnnx_interpreter_session_backends(
                self.inner.raw(),
                self.raw.as_ptr(),
                raw_backends.as_mut_ptr(),
                raw_backends.len(),
                &mut written,
            )
        };
        Error::from_status(status)?;
        if written > raw_backends.len() {
            return Err(Error::operation_failed());
        }
        raw_backends.truncate(written);
        raw_backends
            .into_iter()
            .map(|raw| Backend::from_raw(raw).ok_or_else(unsupported))
            .collect()
    }

    /// Waits for the session outputs to finish computing.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when waiting fails.
    pub fn wait(&mut self) -> Result<()> {
        // SAFETY: both handles are live and belong to this session; the shim
        // waits on every output tensor under the interpreter mutex.
        let status =
            unsafe { ffi::mnnx_interpreter_wait_session(self.inner.raw(), self.raw.as_ptr()) };
        Error::from_status(status)
    }

    fn input_tensor_at(&self, index: usize) -> Result<NonNull<ffi::MnnxTensor>> {
        if index >= self.input_names.len() {
            return Err(Error::invalid_argument());
        }
        let mut raw_tensor: *mut ffi::MnnxTensor = ptr::null_mut();
        // SAFETY: both handles are live and `raw_tensor` is a writable out
        // pointer; the shim borrows the tensor wrapper from the session.
        let status = unsafe {
            ffi::mnnx_interpreter_input_at(
                self.inner.raw(),
                self.raw.as_ptr(),
                index,
                &mut raw_tensor,
            )
        };
        Error::from_status(status)?;
        NonNull::new(raw_tensor).ok_or_else(Error::operation_failed)
    }

    fn output_tensor_at(&self, index: usize) -> Result<NonNull<ffi::MnnxTensor>> {
        if index >= self.output_names.len() {
            return Err(Error::invalid_argument());
        }
        let mut raw_tensor: *mut ffi::MnnxTensor = ptr::null_mut();
        // SAFETY: both handles are live and `raw_tensor` is a writable out
        // pointer; the shim borrows the tensor wrapper from the session.
        let status = unsafe {
            ffi::mnnx_interpreter_output_at(
                self.inner.raw(),
                self.raw.as_ptr(),
                index,
                &mut raw_tensor,
            )
        };
        Error::from_status(status)?;
        NonNull::new(raw_tensor).ok_or_else(Error::operation_failed)
    }

    fn apply_resize_updates(&mut self, updates: &[(usize, Vec<i32>)]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        for (index, dims) in updates {
            let tensor = self.input_tensor_at(*index)?;
            // SAFETY: the interpreter, session, and tensor handles are live;
            // `dims` is a validated positive shape slice.
            let status = unsafe {
                ffi::mnnx_interpreter_resize_tensor(
                    self.inner.raw(),
                    self.raw.as_ptr(),
                    tensor.as_ptr(),
                    dims.as_ptr(),
                    dims.len(),
                )
            };
            Error::from_status(status)?;
        }
        self.resize()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created for this session and is released
        // exactly once here. `self.inner` keeps the interpreter alive during
        // the call.
        let _ =
            unsafe { ffi::mnnx_interpreter_release_session(self.inner.raw(), self.raw.as_ptr()) };
    }
}

fn unsupported() -> Error {
    Error::from_code(ffi::MNNX_ERROR_UNSUPPORTED)
}

fn query_names(
    inner: &InterpreterInner,
    raw: NonNull<ffi::MnnxSession>,
) -> Result<(Vec<String>, Vec<String>)> {
    let input_names = query_names_for(inner, raw, true)?;
    let output_names = query_names_for(inner, raw, false)?;
    Ok((input_names, output_names))
}

fn query_names_for(
    inner: &InterpreterInner,
    raw: NonNull<ffi::MnnxSession>,
    inputs: bool,
) -> Result<Vec<String>> {
    let mut count = 0usize;
    // SAFETY: the interpreter and session handles are live and `count` is a
    // writable out pointer.
    let status = unsafe {
        if inputs {
            ffi::mnnx_interpreter_input_count(inner.raw(), raw.as_ptr(), &mut count)
        } else {
            ffi::mnnx_interpreter_output_count(inner.raw(), raw.as_ptr(), &mut count)
        }
    };
    Error::from_status(status)?;
    let mut names = Vec::new();
    for index in 0..count {
        let name = read_string(|buffer, capacity, out_len| {
            // SAFETY: handles are live and the buffer arguments follow the
            // shim copy convention.
            unsafe {
                if inputs {
                    ffi::mnnx_interpreter_input_name(
                        inner.raw(),
                        raw.as_ptr(),
                        index,
                        buffer,
                        capacity,
                        out_len,
                    )
                } else {
                    ffi::mnnx_interpreter_output_name(
                        inner.raw(),
                        raw.as_ptr(),
                        index,
                        buffer,
                        capacity,
                        out_len,
                    )
                }
            }
        })?;
        names.push(name);
    }
    Ok(names)
}

fn tensor_info(tensor: NonNull<ffi::MnnxTensor>, name: &str) -> Result<TensorInfo> {
    let mut layout_raw = 0i32;
    // SAFETY: the tensor wrapper is live and `layout_raw` is writable.
    let status = unsafe { ffi::mnnx_tensor_layout(tensor.as_ptr(), &mut layout_raw) };
    Error::from_status(status)?;
    let layout = DimensionType::from_raw(layout_raw).ok_or_else(unsupported)?;

    let mut halide = ffi::MnnxDType::default();
    // SAFETY: the tensor wrapper is live and `halide` is writable.
    let status = unsafe { ffi::mnnx_tensor_dtype(tensor.as_ptr(), &mut halide) };
    Error::from_status(status)?;
    let dtype =
        DType::from_halide(halide.code, halide.bits, halide.lanes).ok_or_else(unsupported)?;

    let mut rank = 0i32;
    // SAFETY: the tensor wrapper is live and `rank` is writable.
    let status = unsafe { ffi::mnnx_tensor_rank(tensor.as_ptr(), &mut rank) };
    Error::from_status(status)?;
    if rank < 0 || rank as usize > ffi::MNNX_MAX_TENSOR_DIMENSIONS as usize {
        return Err(unsupported());
    }
    let dims = if rank == 0 {
        Vec::new()
    } else {
        let mut dims = vec![0i32; rank as usize];
        let mut out_rank = 0i32;
        // SAFETY: `dims` has `rank` elements and `out_rank` is writable.
        let status = unsafe {
            ffi::mnnx_tensor_shape(
                tensor.as_ptr(),
                dims.as_mut_ptr(),
                dims.len(),
                &mut out_rank,
            )
        };
        Error::from_status(status)?;
        if out_rank < 0 || out_rank as usize > dims.len() {
            return Err(Error::operation_failed());
        }
        dims.truncate(out_rank as usize);
        dims
    };
    Ok(TensorInfo::new(name, Shape::from(dims), dtype, layout))
}

fn tensor_byte_size(tensor: NonNull<ffi::MnnxTensor>) -> Result<usize> {
    let mut bytes = 0usize;
    // SAFETY: the tensor wrapper is live and `bytes` is writable.
    let status = unsafe { ffi::mnnx_tensor_byte_size(tensor.as_ptr(), &mut bytes) };
    Error::from_status(status)?;
    Ok(bytes)
}

/// Metadata and mapping plan for one session tensor.
pub(super) struct PreparedTensor {
    pub(super) info: TensorInfo,
    pub(super) map_layout: DimensionType,
    pub(super) byte_len: usize,
}

/// Selects the linear layout used to map a tensor.
///
/// MNN's packed NC4HW4 tensors are materialized through linear NCHW mapping so
/// the mapped bytes match the logical NCHW shape and element count; packed
/// padding is handled by MNN's own map/convert path.
pub(super) fn mapping_layout(layout: DimensionType) -> DimensionType {
    match layout {
        DimensionType::Nhwc => DimensionType::Nhwc,
        DimensionType::Nchw | DimensionType::Nc4hw4 => DimensionType::Nchw,
    }
}

/// Computes the logical byte length of a tensor from its metadata.
pub(super) fn expected_mapped_bytes(info: &TensorInfo) -> Result<usize> {
    let elements = info
        .shape()
        .element_count()
        .ok_or_else(Error::invalid_argument)?;
    elements
        .checked_mul(info.dtype().size_in_bytes())
        .ok_or_else(Error::invalid_argument)
}

/// Validates that MNN's physical tensor byte size can hold the logical mapped
/// bytes.
///
/// MNN's public `Tensor::getDimensionType` reports packed NC4HW4 tensors as
/// CAFFE (NCHW), and `Tensor::usize()` includes NC4HW4 channel padding, so the
/// physical byte count may be larger than the logical mapped byte length.
/// Only a physical size smaller than the logical length is rejected.
pub(super) fn validate_mapped_length(physical: usize, expected: usize) -> Result<()> {
    if physical < expected {
        Err(Error::operation_failed())
    } else {
        Ok(())
    }
}

/// Reads tensor metadata and validates it for linear mapping.
pub(super) fn prepare_tensor_for_map(
    tensor: NonNull<ffi::MnnxTensor>,
    name: &str,
) -> Result<PreparedTensor> {
    let info = tensor_info(tensor, name)?;
    let byte_len = expected_mapped_bytes(&info)?;
    let physical = tensor_byte_size(tensor)?;
    validate_mapped_length(physical, byte_len)?;
    let map_layout = mapping_layout(info.layout());
    Ok(PreparedTensor {
        info,
        map_layout,
        byte_len,
    })
}

fn validate_resize_shape(dims: &[i32]) -> Result<()> {
    if dims.is_empty() || dims.len() > ffi::MNNX_MAX_TENSOR_DIMENSIONS as usize {
        return Err(Error::invalid_argument());
    }
    if dims.iter().any(|&dim| dim <= 0) {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

fn resolve_resize_updates<'a>(
    input_names: &[String],
    updates: impl IntoIterator<Item = (&'a str, &'a [i32])>,
) -> Result<Vec<(usize, Vec<i32>)>> {
    let mut resolved = Vec::new();
    let mut seen = vec![false; input_names.len()];
    for (name, shape) in updates {
        let index = input_names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(Error::invalid_argument)?;
        if seen[index] {
            return Err(Error::invalid_argument());
        }
        validate_resize_shape(shape)?;
        seen[index] = true;
        resolved.push((index, shape.to_vec()));
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn session_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Session>();
    }

    #[test]
    fn resize_status_maps_mnn_values() {
        assert_eq!(ResizeStatus::from_raw(0), Some(ResizeStatus::Ready));
        assert_eq!(ResizeStatus::from_raw(1), Some(ResizeStatus::NeedMalloc));
        assert_eq!(ResizeStatus::from_raw(2), Some(ResizeStatus::NeedResize));
        assert_eq!(ResizeStatus::from_raw(3), None);
        assert_eq!(ResizeStatus::from_raw(-1), None);
    }

    #[test]
    fn validate_resize_shape_checks_rank_and_positive_dims() {
        assert!(validate_resize_shape(&[1, 3, 48, 320]).is_ok());
        assert!(validate_resize_shape(&[7]).is_ok());
        assert!(validate_resize_shape(&[1; 9]).is_ok());

        for invalid in [
            &[][..],
            &[1; 10][..],
            &[1, 0, 3][..],
            &[1, -1, 3][..],
            &[i32::MIN][..],
        ] {
            let error = validate_resize_shape(invalid).expect_err("invalid resize shape");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert_eq!(error.raw_code(), ffi::MNNX_ERROR_INVALID_ARGUMENT);
        }
    }

    #[test]
    fn resolve_resize_updates_maps_names_and_validates_atomically() {
        let input_names = names(&["first", "second"]);
        let resolved = resolve_resize_updates(
            &input_names,
            [("second", &[1, 2][..]), ("first", &[3, 4, 5][..])],
        )
        .expect("known unique updates resolve");
        assert_eq!(resolved, vec![(1, vec![1, 2]), (0, vec![3, 4, 5])]);

        assert_eq!(
            resolve_resize_updates(&input_names, [("missing", &[1][..])])
                .expect_err("unknown name")
                .kind(),
            ErrorKind::InvalidArgument
        );

        assert_eq!(
            resolve_resize_updates(&input_names, [("first", &[1][..]), ("first", &[2][..])],)
                .expect_err("duplicate name")
                .kind(),
            ErrorKind::InvalidArgument
        );

        assert_eq!(
            resolve_resize_updates(&input_names, [("first", &[1, 0][..])])
                .expect_err("invalid shape")
                .kind(),
            ErrorKind::InvalidArgument
        );

        assert!(resolve_resize_updates(&input_names, []).unwrap().is_empty());
    }

    #[test]
    fn mapping_layout_linearizes_packed_tensors() {
        assert_eq!(mapping_layout(DimensionType::Nhwc), DimensionType::Nhwc);
        assert_eq!(mapping_layout(DimensionType::Nchw), DimensionType::Nchw);
        assert_eq!(mapping_layout(DimensionType::Nc4hw4), DimensionType::Nchw);
    }

    #[test]
    fn expected_mapped_bytes_uses_shape_and_dtype() {
        let info = TensorInfo::new(
            "tensor",
            Shape::from([2, 3, 4]),
            DType::Float32,
            DimensionType::Nchw,
        );
        assert_eq!(expected_mapped_bytes(&info).unwrap(), 2 * 3 * 4 * 4);

        let dynamic = TensorInfo::new(
            "dynamic",
            Shape::from([1, -1]),
            DType::Float32,
            DimensionType::Nchw,
        );
        assert_eq!(
            expected_mapped_bytes(&dynamic).expect_err("dynamic shape"),
            Error::invalid_argument()
        );

        let overflow = TensorInfo::new(
            "overflow",
            Shape::from([i32::MAX, i32::MAX]),
            DType::Float64,
            DimensionType::Nchw,
        );
        assert_eq!(
            expected_mapped_bytes(&overflow).expect_err("overflow"),
            Error::invalid_argument()
        );
    }

    #[test]
    fn validate_mapped_length_accepts_packed_padding_but_rejects_short_storage() {
        // A logical float32 tensor with C=3, H=W=2 needs 48 bytes; MNN's
        // NC4HW4 storage pads the channel dimension to 4 and reports 64 bytes.
        assert!(validate_mapped_length(48, 48).is_ok());
        assert!(validate_mapped_length(64, 48).is_ok());
        let error = validate_mapped_length(44, 48).expect_err("short storage");
        assert_eq!(error.kind(), ErrorKind::OperationFailed);
        assert_eq!(error.raw_code(), ffi::MNNX_ERROR_OPERATION_FAILED);
    }
}
