//! Owned host tensors and typed mapped views.
//!
//! [`HostTensor`] allocates zero-initialized linear host memory through
//! MNN's `Tensor::create`. Only the linear NCHW and NHWC layouts are accepted;
//! packed NC4HW4 tensors are rejected. [`HostTensorView`] and
//! [`HostTensorViewMut`] map the tensor through MNN and check data type,
//! alignment, and byte lengths before exposing typed slices.

use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;

use mnnx_sys::ffi;

use crate::error::{Error, Result};
use crate::tensor::{DType, DimensionType, Shape, TensorElement};
use crate::tensor_map::{MapType, MappedRegion};

/// An owned zero-initialized host tensor allocated by MNN.
///
/// `HostTensor` is `Send` and not `Sync`. Owned host tensors are released via
/// MNN's `Tensor::destroy` when dropped.
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<mnnx::HostTensor>();
/// ```
pub struct HostTensor {
    raw: NonNull<ffi::MnnxTensor>,
    shape: Shape,
    dtype: DType,
    layout: DimensionType,
    element_count: usize,
    byte_len: usize,
}

// SAFETY: `HostTensor` uniquely owns one MNN host tensor. The tensor has no
// shared interior state, mapped views borrow `&self` or `&mut self` so they
// cannot outlive or cross threads with the tensor, and MNN host tensors are
// not tied to a thread. Ownership can therefore move between threads.
unsafe impl Send for HostTensor {}

impl HostTensor {
    /// Allocates a zero-initialized host tensor.
    ///
    /// `layout` must be [`DimensionType::Nchw`] or [`DimensionType::Nhwc`].
    /// `shape` must have 1 to 9 dimensions and every dimension must be
    /// positive; dynamic, zero, negative, and overflowing shapes are rejected.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for unsupported layouts or invalid
    /// shapes and byte sizes, or an MNN error if allocation fails.
    pub fn new(shape: impl Into<Shape>, dtype: DType, layout: DimensionType) -> Result<Self> {
        let shape = shape.into();
        let (element_count, byte_len) = validate_host_layout(&shape, dtype, layout)?;
        let dims = shape.dims();
        let (code, bits, lanes) = dtype.to_halide();
        let mut raw: *mut ffi::MnnxTensor = std::ptr::null_mut();
        // SAFETY: `dims` is a valid slice for the duration of the call,
        // `raw` is a writable out pointer, and the shim validates the
        // remaining arguments and contains C++ exceptions.
        let status = unsafe {
            ffi::mnnx_tensor_create_host(
                dims.as_ptr(),
                dims.len(),
                code,
                bits,
                lanes,
                layout.as_raw(),
                &mut raw,
            )
        };
        Error::from_status(status)?;
        let raw = NonNull::new(raw).ok_or_else(Error::operation_failed)?;
        Ok(Self {
            raw,
            shape,
            dtype,
            layout,
            element_count,
            byte_len,
        })
    }

    /// Allocates a host tensor and copies `data` into it.
    ///
    /// The element type of `data` determines the tensor [`DType`]. `data` must
    /// contain exactly as many elements as the shape.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an invalid shape or layout, a
    /// data length mismatch, or an unsupported element type.
    pub fn from_slice<T: TensorElement>(
        shape: impl Into<Shape>,
        layout: DimensionType,
        data: &[T],
    ) -> Result<Self> {
        let mut tensor = Self::new(shape, T::DTYPE, layout)?;
        tensor.copy_from_slice(data)?;
        Ok(tensor)
    }

    /// Returns the tensor shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the tensor element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the tensor layout.
    pub fn layout(&self) -> DimensionType {
        self.layout
    }

    /// Returns the number of elements in the tensor.
    pub fn element_count(&self) -> usize {
        self.element_count
    }

    /// Returns the size of the tensor data in bytes.
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Copies `data` into the tensor.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `T` does not match the tensor
    /// element type, `data` has the wrong length, or the mapping cannot be
    /// viewed as `T`.
    pub fn copy_from_slice<T: TensorElement>(&mut self, data: &[T]) -> Result<()> {
        if T::DTYPE != self.dtype || data.len() != self.element_count {
            return Err(Error::invalid_argument());
        }
        let mut view = self.map_write()?;
        view.copy_from_slice(data)
    }

    /// Reads the tensor contents into a new `Vec`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `T` does not match the tensor
    /// element type or the mapped data is not valid for `T`.
    pub fn copy_to_vec<T: TensorElement>(&self) -> Result<Vec<T>> {
        let view = self.map_read()?;
        view.to_vec::<T>()
    }

    /// Maps the tensor for immutable reading.
    ///
    /// # Errors
    ///
    /// Returns an MNN error when the mapping fails.
    pub fn map_read(&self) -> Result<HostTensorView<'_>> {
        let region = MappedRegion::map(self.raw, MapType::Read, self.layout, self.byte_len)?;
        Ok(HostTensorView {
            region,
            dtype: self.dtype,
            layout: self.layout,
            element_count: self.element_count,
            _borrow: PhantomData,
        })
    }

    /// Maps the tensor for exclusive mutation.
    ///
    /// # Errors
    ///
    /// Returns an MNN error when the mapping fails.
    pub fn map_write(&mut self) -> Result<HostTensorViewMut<'_>> {
        let region = MappedRegion::map(self.raw, MapType::Write, self.layout, self.byte_len)?;
        Ok(HostTensorViewMut {
            region,
            dtype: self.dtype,
            layout: self.layout,
            element_count: self.element_count,
            _borrow: PhantomData,
        })
    }
}

impl fmt::Debug for HostTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostTensor")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("layout", &self.layout)
            .finish()
    }
}

impl Drop for HostTensor {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by `mnnx_tensor_create_host` and is
        // owned exclusively by this value; no mapped view can outlive `self`.
        // MNN releases the host tensor and its memory.
        unsafe { ffi::mnnx_tensor_destroy(self.raw.as_ptr()) };
    }
}

/// An immutable mapped view over a [`HostTensor`].
pub struct HostTensorView<'a> {
    region: MappedRegion,
    dtype: DType,
    layout: DimensionType,
    element_count: usize,
    _borrow: PhantomData<&'a ffi::MnnxTensor>,
}

impl<'a> HostTensorView<'a> {
    /// Returns the tensor element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the tensor layout.
    pub fn layout(&self) -> DimensionType {
        self.layout
    }

    /// Returns the number of elements in the view.
    pub fn len(&self) -> usize {
        self.element_count
    }

    /// Returns `true` when the view has no elements.
    pub fn is_empty(&self) -> bool {
        self.element_count == 0
    }

    /// Returns the mapped bytes.
    pub fn as_bytes(&self) -> &[u8] {
        self.region.as_bytes()
    }

    /// Views the mapped data as a typed slice.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `T` does not match the tensor
    /// element type, the byte length does not match the element count, the
    /// mapping is not aligned for `T`, or a `bool` view contains a byte other
    /// than `0` or `1`.
    pub fn as_slice<T: TensorElement>(&self) -> Result<&[T]> {
        if T::DTYPE != self.dtype {
            return Err(Error::invalid_argument());
        }
        self.region.as_slice(self.element_count)
    }

    /// Copies the mapped data into a new `Vec`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `T` does not match the tensor
    /// element type or the mapped bytes are not valid for `T`.
    pub fn to_vec<T: TensorElement>(&self) -> Result<Vec<T>> {
        if T::DTYPE != self.dtype {
            return Err(Error::invalid_argument());
        }
        T::from_bytes(self.region.as_bytes())
    }
}

impl fmt::Debug for HostTensorView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostTensorView")
            .field("dtype", &self.dtype)
            .field("layout", &self.layout)
            .field("element_count", &self.element_count)
            .finish()
    }
}

/// An exclusive mutable mapped view over a [`HostTensor`].
pub struct HostTensorViewMut<'a> {
    region: MappedRegion,
    dtype: DType,
    layout: DimensionType,
    element_count: usize,
    _borrow: PhantomData<&'a mut ffi::MnnxTensor>,
}

impl<'a> HostTensorViewMut<'a> {
    /// Returns the tensor element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the tensor layout.
    pub fn layout(&self) -> DimensionType {
        self.layout
    }

    /// Returns the number of elements in the view.
    pub fn len(&self) -> usize {
        self.element_count
    }

    /// Returns `true` when the view has no elements.
    pub fn is_empty(&self) -> bool {
        self.element_count == 0
    }

    /// Returns the mapped bytes.
    pub fn as_bytes(&self) -> &[u8] {
        self.region.as_bytes()
    }

    /// Returns the mapped bytes mutably.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.region.as_bytes_mut()
    }

    /// Views the mapped data as an immutable typed slice.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `T` does not match the tensor
    /// element type, the byte length does not match the element count, the
    /// mapping is not aligned for `T`, or a `bool` view contains a byte other
    /// than `0` or `1`.
    pub fn as_slice<T: TensorElement>(&self) -> Result<&[T]> {
        if T::DTYPE != self.dtype {
            return Err(Error::invalid_argument());
        }
        self.region.as_slice(self.element_count)
    }

    /// Views the mapped data as a mutable typed slice.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `T` does not match the tensor
    /// element type, the byte length does not match the element count, the
    /// mapping is not aligned for `T`, or a `bool` view contains a byte other
    /// than `0` or `1`.
    pub fn as_mut_slice<T: TensorElement>(&mut self) -> Result<&mut [T]> {
        if T::DTYPE != self.dtype {
            return Err(Error::invalid_argument());
        }
        self.region.as_mut_slice(self.element_count)
    }

    /// Copies `data` into the mapped tensor.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `T` does not match the tensor
    /// element type, `data` has the wrong length, or the mapping cannot be
    /// viewed as `T`.
    pub fn copy_from_slice<T: TensorElement>(&mut self, data: &[T]) -> Result<()> {
        if T::DTYPE != self.dtype || data.len() != self.element_count {
            return Err(Error::invalid_argument());
        }
        let target = self.as_mut_slice::<T>()?;
        target.copy_from_slice(data);
        Ok(())
    }
}

impl fmt::Debug for HostTensorViewMut<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostTensorViewMut")
            .field("dtype", &self.dtype)
            .field("layout", &self.layout)
            .field("element_count", &self.element_count)
            .finish()
    }
}

fn validate_host_layout(
    shape: &Shape,
    dtype: DType,
    layout: DimensionType,
) -> Result<(usize, usize)> {
    if matches!(layout, DimensionType::Nc4hw4) {
        return Err(Error::invalid_argument());
    }
    let dims = shape.dims();
    if dims.is_empty() || dims.len() > ffi::MNNX_MAX_TENSOR_DIMENSIONS as usize {
        return Err(Error::invalid_argument());
    }
    let element_count = shape.element_count().ok_or_else(Error::invalid_argument)?;
    let byte_len = element_count
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(Error::invalid_argument)?;
    if byte_len > i32::MAX as usize {
        return Err(Error::invalid_argument());
    }
    Ok((element_count, byte_len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn creates_zero_initialized_tensor_and_maps_views() {
        let mut tensor = HostTensor::new([2, 3], DType::Float32, DimensionType::Nchw)
            .expect("valid host tensor");
        assert_eq!(tensor.shape().dims(), &[2, 3]);
        assert_eq!(tensor.dtype(), DType::Float32);
        assert_eq!(tensor.layout(), DimensionType::Nchw);
        assert_eq!(tensor.element_count(), 6);
        assert_eq!(tensor.byte_len(), 24);

        {
            let view = tensor.map_read().expect("read map succeeds");
            assert_eq!(view.dtype(), DType::Float32);
            assert_eq!(view.layout(), DimensionType::Nchw);
            assert_eq!(view.len(), 6);
            assert!(!view.is_empty());
            assert_eq!(view.as_bytes().len(), 24);
            assert!(view.as_bytes().iter().all(|&byte| byte == 0));
            assert_eq!(view.as_slice::<f32>().unwrap(), &[0.0_f32; 6]);
            assert_eq!(view.to_vec::<f32>().unwrap(), vec![0.0_f32; 6]);
            assert_eq!(
                view.as_slice::<u8>().unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
        }

        {
            let mut view = tensor.map_write().expect("write map succeeds");
            assert_eq!(view.len(), 6);
            assert_eq!(view.as_bytes_mut().len(), 24);
            view.as_mut_slice::<f32>()
                .unwrap()
                .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            assert_eq!(
                view.as_slice::<f32>().unwrap(),
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
            );
        }

        assert_eq!(
            tensor.copy_to_vec::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn from_slice_and_copy_round_trip() {
        let mut tensor =
            HostTensor::from_slice([2, 2], DimensionType::Nhwc, &[1.0_f32, 2.0, 3.0, 4.0])
                .expect("valid from_slice");
        assert_eq!(tensor.dtype(), DType::Float32);
        assert_eq!(tensor.layout(), DimensionType::Nhwc);
        assert_eq!(
            tensor.map_read().unwrap().as_slice::<f32>().unwrap(),
            &[1.0, 2.0, 3.0, 4.0]
        );

        tensor
            .copy_from_slice(&[5.0_f32, 6.0, 7.0, 8.0])
            .expect("copy_from_slice");
        assert_eq!(
            tensor.copy_to_vec::<f32>().unwrap(),
            vec![5.0, 6.0, 7.0, 8.0]
        );

        let mut view = tensor.map_write().unwrap();
        view.copy_from_slice(&[9.0_f32, 10.0, 11.0, 12.0])
            .expect("view copy_from_slice");
        assert_eq!(view.as_slice::<f32>().unwrap(), &[9.0, 10.0, 11.0, 12.0]);
    }

    #[test]
    fn bool_tensors_map_as_scalar_elements() {
        let tensor = HostTensor::from_slice([4], DimensionType::Nchw, &[true, false, true, true])
            .expect("bool tensor");
        assert_eq!(tensor.dtype(), DType::Bool);
        assert_eq!(tensor.byte_len(), 4);
        let view = tensor.map_read().unwrap();
        assert_eq!(view.as_bytes(), &[1, 0, 1, 1]);
        assert_eq!(view.as_slice::<bool>().unwrap(), &[true, false, true, true]);
    }

    #[test]
    fn bool_views_reject_invalid_byte_encodings() {
        let mut tensor = HostTensor::new([3], DType::Bool, DimensionType::Nchw).unwrap();
        {
            let mut view = tensor.map_write().unwrap();
            view.as_bytes_mut().copy_from_slice(&[0, 1, 2]);
            assert_eq!(
                view.as_slice::<bool>().unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
            assert_eq!(
                view.as_mut_slice::<bool>().unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
        }
        assert_eq!(
            tensor.copy_to_vec::<bool>().unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        {
            let mut view = tensor.map_write().unwrap();
            view.as_bytes_mut().copy_from_slice(&[0, 1, 1]);
            assert_eq!(view.as_slice::<bool>().unwrap(), &[false, true, true]);
            view.as_mut_slice::<bool>().unwrap()[0] = true;
        }
        assert_eq!(
            tensor.copy_to_vec::<bool>().unwrap(),
            vec![true, true, true]
        );
    }

    #[test]
    fn rejects_dynamic_zero_negative_and_unpacked_layouts() {
        let cases: [&[i32]; 4] = [&[-1, 3], &[0, 3], &[-2, 3], &[]];
        for dims in cases {
            let error = HostTensor::new(dims, DType::Float32, DimensionType::Nchw)
                .expect_err("invalid shape must be rejected");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert_eq!(error.raw_code(), ffi::MNNX_ERROR_INVALID_ARGUMENT);
        }

        let error = HostTensor::new([1, 1, 2, 2], DType::Float32, DimensionType::Nc4hw4)
            .expect_err("NC4HW4 is not a linear host layout");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);

        let rank_ten = [1_i32; 10];
        let error = HostTensor::new(rank_ten, DType::Float32, DimensionType::Nchw)
            .expect_err("ranking above the MNN limit must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn rejects_overflowing_dimensions_and_byte_sizes() {
        let error = HostTensor::new([i32::MAX, i32::MAX], DType::Float32, DimensionType::Nchw)
            .expect_err("element count overflow must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);

        let error = HostTensor::new([i32::MAX, 2], DType::Float32, DimensionType::Nchw)
            .expect_err("byte size overflow must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn rejects_mismatched_copy_inputs() {
        let mut tensor = HostTensor::new([3], DType::Float32, DimensionType::Nchw).unwrap();
        assert_eq!(
            tensor.copy_from_slice(&[1.0_f32, 2.0]).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            tensor.copy_from_slice(&[1_i32, 2, 3]).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            tensor.copy_to_vec::<i32>().unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );

        let error = HostTensor::from_slice([3], DimensionType::Nchw, &[1.0_f32, 2.0])
            .expect_err("length mismatch must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn host_tensor_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<HostTensor>();
    }
}
