//! Internal RAII helper for MNN tensor mapping.
//!
//! A [`MappedRegion`] owns one successful `mnnx_tensor_map` call and unmaps it
//! on drop. Typed and byte views borrow the region, so mapped memory cannot
//! outlive the unmap call or be aliased mutably.

use std::ffi::c_void;
use std::ptr::NonNull;

use mnnx_sys::ffi;

use crate::error::{Error, Result};
use crate::tensor::{DType, DimensionType, TensorElement};

/// Direction of an MNN tensor mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapType {
    /// Map for reading tensor data (`MNNX_TENSOR_MAP_READ`).
    Read,
    /// Map for writing tensor data (`MNNX_TENSOR_MAP_WRITE`).
    Write,
}

impl MapType {
    fn as_raw(self) -> i32 {
        match self {
            Self::Read => ffi::MNNX_TENSOR_MAP_READ as i32,
            Self::Write => ffi::MNNX_TENSOR_MAP_WRITE as i32,
        }
    }
}

/// An active MNN tensor mapping that unmaps itself on drop.
pub(crate) struct MappedRegion {
    tensor: NonNull<ffi::MnnxTensor>,
    map_type: i32,
    layout: i32,
    data: NonNull<u8>,
    len: usize,
}

impl MappedRegion {
    /// Maps `tensor` for reading or writing in `layout`.
    ///
    /// The caller supplies `len`, the number of bytes available in the mapped
    /// view, and must keep `tensor` alive until the returned region is
    /// dropped.
    pub(crate) fn map(
        tensor: NonNull<ffi::MnnxTensor>,
        map_type: MapType,
        layout: DimensionType,
        len: usize,
    ) -> Result<Self> {
        let raw_map_type = map_type.as_raw();
        let raw_layout = layout.as_raw();
        let mut data: *mut c_void = std::ptr::null_mut();
        // SAFETY: `tensor` is a live MNN tensor handle owned by the caller for
        // the duration of this call. `data` is a valid writable out pointer.
        // The shim validates the map type and layout and contains C++
        // exceptions.
        let status =
            unsafe { ffi::mnnx_tensor_map(tensor.as_ptr(), raw_map_type, raw_layout, &mut data) };
        Error::from_status(status)?;
        let data = NonNull::new(data.cast::<u8>()).ok_or_else(Error::operation_failed)?;
        Ok(Self {
            tensor,
            map_type: raw_map_type,
            layout: raw_layout,
            data,
            len,
        })
    }

    /// Views the mapped bytes immutably.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `data` is the non-null pointer returned by
        // `mnnx_tensor_map` for `len` mapped bytes. MNN keeps the mapping
        // valid until the matching `mnnx_tensor_unmap` in `Drop`, which cannot
        // run while `self` is borrowed, and the returned slice is tied to
        // `&self`.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.len) }
    }

    /// Views the mapped bytes mutably.
    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.len == 0 {
            // SAFETY: a zero-length slice requires an aligned, non-null
            // pointer, which `NonNull::dangling` provides.
            return unsafe {
                std::slice::from_raw_parts_mut(NonNull::<u8>::dangling().as_ptr(), 0)
            };
        }
        // SAFETY: `self` is uniquely borrowed, the mapping was created with a
        // write map type, and MNN keeps the mapping valid until the unmap in
        // `Drop`. No other reference to the mapped bytes can exist while
        // `&mut self` is held.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), self.len) }
    }

    /// Views the mapped bytes as `element_count` elements of `T`.
    ///
    /// Checks the byte length against `T`'s size, the mapped pointer's
    /// alignment before constructing the slice, and that `bool` elements hold
    /// only `0` or `1` bytes.
    pub(crate) fn as_slice<T: TensorElement>(&self, element_count: usize) -> Result<&[T]> {
        check_slice_bounds::<T>(self.len, element_count)?;
        if self.len == 0 {
            return Ok(&[]);
        }
        self.check_alignment::<T>()?;
        check_element_encoding::<T>(self.as_bytes())?;
        // SAFETY: the length check above proved the mapped region holds
        // `element_count * size_of::<T>()` bytes, the pointer is aligned for
        // `T` and non-null, `bool` bytes were validated above, the mapping
        // remains live until the unmap in `Drop`, and the returned slice
        // borrows `self`.
        Ok(unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast::<T>(), element_count) })
    }

    /// Views the mapped bytes as `element_count` mutable elements of `T`.
    ///
    /// Checks the byte length against `T`'s size, the mapped pointer's
    /// alignment before constructing the slice, and that `bool` elements hold
    /// only `0` or `1` bytes.
    pub(crate) fn as_mut_slice<T: TensorElement>(
        &mut self,
        element_count: usize,
    ) -> Result<&mut [T]> {
        check_slice_bounds::<T>(self.len, element_count)?;
        if self.len == 0 {
            // SAFETY: a zero-length slice requires an aligned, non-null
            // pointer.
            return Ok(unsafe {
                std::slice::from_raw_parts_mut(NonNull::<T>::dangling().as_ptr(), 0)
            });
        }
        self.check_alignment::<T>()?;
        check_element_encoding::<T>(self.as_bytes())?;
        // SAFETY: the length check above proved the mapped region holds
        // `element_count * size_of::<T>()` bytes, the pointer is aligned for
        // `T` and non-null, `bool` bytes were validated above, the mapping was
        // created for write access, and the returned slice borrows `self`
        // mutably. MNN keeps the mapping valid until the unmap in `Drop`.
        Ok(
            unsafe {
                std::slice::from_raw_parts_mut(self.data.as_ptr().cast::<T>(), element_count)
            },
        )
    }

    fn check_alignment<T>(&self) -> Result<()> {
        if self.data.as_ptr().align_offset(std::mem::align_of::<T>()) == 0 {
            Ok(())
        } else {
            Err(Error::invalid_argument())
        }
    }
}

fn check_slice_bounds<T>(byte_len: usize, element_count: usize) -> Result<()> {
    let expected = element_count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(Error::invalid_argument)?;
    if expected == byte_len {
        Ok(())
    } else {
        Err(Error::invalid_argument())
    }
}

fn check_element_encoding<T: TensorElement>(bytes: &[u8]) -> Result<()> {
    if T::DTYPE == DType::Bool && bytes.iter().any(|&byte| byte > 1) {
        Err(Error::invalid_argument())
    } else {
        Ok(())
    }
}

impl Drop for MappedRegion {
    fn drop(&mut self) {
        // SAFETY: `self.tensor`, `self.map_type`, `self.layout`, and
        // `self.data` are exactly the handles and pointer from the successful
        // `mnnx_tensor_map` call, and the caller kept the tensor alive for the
        // region's lifetime. The shim validates arguments and contains C++
        // exceptions. Unmap failures cannot be reported from `Drop`; the
        // mapping must still be released.
        let _ = unsafe {
            ffi::mnnx_tensor_unmap(
                self.tensor.as_ptr(),
                self.map_type,
                self.layout,
                self.data.as_ptr().cast(),
            )
        };
    }
}
