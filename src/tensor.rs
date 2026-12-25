//! Tensor metadata and element type mapping.
//!
//! Halide types reported by MNN map to [`DType`], MNN tensor layouts map to
//! [`DimensionType`], and tensor shapes map to [`Shape`]. [`TensorElement`]
//! connects Rust primitive slices to [`DType`] and raw native-endian bytes.

use mnnx_sys::ffi;

use crate::error::{Error, Result};

const CODE_INT: u8 = ffi::MNNX_DTYPE_CODE_INT as u8;
const CODE_UINT: u8 = ffi::MNNX_DTYPE_CODE_UINT as u8;
const CODE_FLOAT: u8 = ffi::MNNX_DTYPE_CODE_FLOAT as u8;
const CODE_HANDLE: u8 = ffi::MNNX_DTYPE_CODE_HANDLE as u8;
const CODE_BFLOAT: u8 = ffi::MNNX_DTYPE_CODE_BFLOAT as u8;

/// Element data type mapped from MNN's `halide_type_t`.
///
/// Scalar Halide types with one lane map to a `DType` variant. Vector types
/// (`lanes != 1`) and bit widths without a variant are rejected during
/// conversion.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// One-bit boolean stored as a Halide `uint` with 1 bit.
    Bool,
    /// Signed 8-bit integer.
    Int8,
    /// Unsigned 8-bit integer.
    UInt8,
    /// Signed 16-bit integer.
    Int16,
    /// Unsigned 16-bit integer.
    UInt16,
    /// Signed 32-bit integer.
    Int32,
    /// Unsigned 32-bit integer.
    UInt32,
    /// Signed 64-bit integer.
    Int64,
    /// Unsigned 64-bit integer.
    UInt64,
    /// IEEE 754 binary16 floating point.
    Float16,
    /// IEEE 754 binary32 floating point.
    Float32,
    /// IEEE 754 binary64 floating point.
    Float64,
    /// Brain floating point 16-bit.
    BFloat16,
    /// Opaque handle (Halide `handle` with 64 bits).
    Handle,
}

impl DType {
    /// Returns the byte size of one scalar element as MNN sizes it.
    ///
    /// MNN rounds the bit width up to whole bytes (`(bits + 7) / 8`), so
    /// [`DType::Bool`] occupies one byte.
    pub fn size_in_bytes(self) -> usize {
        let (_, bits, lanes) = self.to_halide();
        let bytes = usize::from(bits).div_ceil(8);
        bytes * usize::from(lanes)
    }

    /// Converts this type into Halide `(code, bits, lanes)` values.
    pub(crate) fn to_halide(self) -> (u8, u8, u16) {
        match self {
            Self::Bool => (CODE_UINT, 1, 1),
            Self::Int8 => (CODE_INT, 8, 1),
            Self::UInt8 => (CODE_UINT, 8, 1),
            Self::Int16 => (CODE_INT, 16, 1),
            Self::UInt16 => (CODE_UINT, 16, 1),
            Self::Int32 => (CODE_INT, 32, 1),
            Self::UInt32 => (CODE_UINT, 32, 1),
            Self::Int64 => (CODE_INT, 64, 1),
            Self::UInt64 => (CODE_UINT, 64, 1),
            Self::Float16 => (CODE_FLOAT, 16, 1),
            Self::Float32 => (CODE_FLOAT, 32, 1),
            Self::Float64 => (CODE_FLOAT, 64, 1),
            Self::BFloat16 => (CODE_BFLOAT, 16, 1),
            Self::Handle => (CODE_HANDLE, 64, 1),
        }
    }

    /// Converts Halide `(code, bits, lanes)` values into a `DType`.
    ///
    /// Returns `None` for vector types or unsupported bit widths.
    pub(crate) fn from_halide(code: u8, bits: u8, lanes: u16) -> Option<Self> {
        if lanes != 1 {
            return None;
        }
        match (code, bits) {
            (CODE_UINT, 1) => Some(Self::Bool),
            (CODE_INT, 8) => Some(Self::Int8),
            (CODE_UINT, 8) => Some(Self::UInt8),
            (CODE_INT, 16) => Some(Self::Int16),
            (CODE_UINT, 16) => Some(Self::UInt16),
            (CODE_INT, 32) => Some(Self::Int32),
            (CODE_UINT, 32) => Some(Self::UInt32),
            (CODE_INT, 64) => Some(Self::Int64),
            (CODE_UINT, 64) => Some(Self::UInt64),
            (CODE_FLOAT, 16) => Some(Self::Float16),
            (CODE_FLOAT, 32) => Some(Self::Float32),
            (CODE_FLOAT, 64) => Some(Self::Float64),
            (CODE_BFLOAT, 16) => Some(Self::BFloat16),
            (CODE_HANDLE, 64) => Some(Self::Handle),
            _ => None,
        }
    }
}

/// Tensor memory layout mapped from MNN `Tensor::DimensionType`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DimensionType {
    /// NHWC layout (`MNN::Tensor::TENSORFLOW = 0`).
    Nhwc = 0,
    /// NCHW layout (`MNN::Tensor::CAFFE = 1`).
    Nchw = 1,
    /// Packed NC4HW4 layout (`MNN::Tensor::CAFFE_C4 = 2`).
    Nc4hw4 = 2,
}

impl DimensionType {
    /// Returns the raw MNN `Tensor::DimensionType` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }

    /// Converts a raw MNN `Tensor::DimensionType` value into a layout.
    pub(crate) fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            value if value == ffi::MNNX_DIMENSION_TENSORFLOW as i32 => Some(Self::Nhwc),
            value if value == ffi::MNNX_DIMENSION_CAFFE as i32 => Some(Self::Nchw),
            value if value == ffi::MNNX_DIMENSION_CAFFE_C4 as i32 => Some(Self::Nc4hw4),
            _ => None,
        }
    }
}

/// A tensor shape expressed in MNN dimensions.
///
/// Non-positive dimensions (`0` or negative values such as `-1`) mark a
/// dynamic shape. [`Shape::element_count`] returns `None` for dynamic shapes
/// and for products that overflow `usize`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<i32>,
}

impl Shape {
    /// Creates a shape from a sequence of dimensions.
    pub fn new(dims: impl IntoIterator<Item = i32>) -> Self {
        Self {
            dims: dims.into_iter().collect(),
        }
    }

    /// Returns the dimensions in MNN order.
    pub fn dims(&self) -> &[i32] {
        &self.dims
    }

    /// Returns the number of dimensions.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Returns `true` when the shape has no dimensions.
    pub fn is_empty(&self) -> bool {
        self.dims.is_empty()
    }

    /// Returns `true` when any dimension is non-positive.
    pub fn is_dynamic(&self) -> bool {
        self.dims.iter().any(|&dim| dim <= 0)
    }

    /// Returns the product of all dimensions.
    ///
    /// Returns `None` when the shape is dynamic or the product overflows
    /// `usize`.
    pub fn element_count(&self) -> Option<usize> {
        let mut elements: usize = 1;
        for &dim in &self.dims {
            if dim <= 0 {
                return None;
            }
            elements = elements.checked_mul(dim as usize)?;
        }
        Some(elements)
    }
}

impl AsRef<[i32]> for Shape {
    fn as_ref(&self) -> &[i32] {
        self.dims()
    }
}

impl From<Vec<i32>> for Shape {
    fn from(dims: Vec<i32>) -> Self {
        Self { dims }
    }
}

impl From<&[i32]> for Shape {
    fn from(dims: &[i32]) -> Self {
        Self {
            dims: dims.to_vec(),
        }
    }
}

impl<const N: usize> From<[i32; N]> for Shape {
    fn from(dims: [i32; N]) -> Self {
        Self {
            dims: dims.to_vec(),
        }
    }
}

impl<const N: usize> From<&[i32; N]> for Shape {
    fn from(dims: &[i32; N]) -> Self {
        Self {
            dims: dims.to_vec(),
        }
    }
}

impl FromIterator<i32> for Shape {
    fn from_iter<T: IntoIterator<Item = i32>>(iter: T) -> Self {
        Self::new(iter)
    }
}

/// Metadata for one session tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    name: String,
    shape: Shape,
    dtype: DType,
    layout: DimensionType,
}

impl TensorInfo {
    /// Creates tensor metadata from MNN tensor values.
    pub fn new(
        name: impl Into<String>,
        shape: impl Into<Shape>,
        dtype: DType,
        layout: DimensionType,
    ) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
            dtype,
            layout,
        }
    }

    /// Returns the tensor name.
    pub fn name(&self) -> &str {
        &self.name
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

    /// Returns the element count, or `None` for dynamic shapes.
    pub fn element_count(&self) -> Option<usize> {
        self.shape.element_count()
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Primitive element types that can be viewed as tensor data.
///
/// This trait is sealed and implemented for the primitive Rust numeric types
/// and `bool`. Implementations expose the matching [`DType`] and lossless
/// conversions between typed slices and native-endian bytes.
pub trait TensorElement: sealed::Sealed + Copy + 'static {
    /// The [`DType`] corresponding to this Rust type.
    const DTYPE: DType;

    /// Views `slice` as native-endian bytes.
    fn as_bytes(slice: &[Self]) -> &[u8];

    /// Converts native-endian bytes into a vector of elements.
    ///
    /// Returns an [`ErrorKind::InvalidArgument`](crate::ErrorKind::InvalidArgument)
    /// error when the byte length is not a multiple of the element size or
    /// contains an invalid `bool` encoding.
    fn from_bytes(bytes: &[u8]) -> Result<Vec<Self>>;
}

macro_rules! impl_tensor_element {
    ($type:ty, $dtype:expr) => {
        impl sealed::Sealed for $type {}

        impl TensorElement for $type {
            const DTYPE: DType = $dtype;

            fn as_bytes(slice: &[Self]) -> &[u8] {
                let byte_len = std::mem::size_of_val(slice);
                // SAFETY: `Self` is a primitive integer or float type with no
                // padding or invalid bit patterns; `u8` has alignment 1 and the
                // returned slice borrows `slice` for the same lifetime.
                unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) }
            }

            fn from_bytes(bytes: &[u8]) -> Result<Vec<Self>> {
                let element_size = std::mem::size_of::<Self>();
                if bytes.len() % element_size != 0 {
                    return Err(Error::invalid_argument());
                }
                let mut values = Vec::with_capacity(bytes.len() / element_size);
                for chunk in bytes.chunks_exact(element_size) {
                    let array = chunk.try_into().map_err(|_| Error::invalid_argument())?;
                    values.push(Self::from_ne_bytes(array));
                }
                Ok(values)
            }
        }
    };
}

impl_tensor_element!(i8, DType::Int8);
impl_tensor_element!(u8, DType::UInt8);
impl_tensor_element!(i16, DType::Int16);
impl_tensor_element!(u16, DType::UInt16);
impl_tensor_element!(i32, DType::Int32);
impl_tensor_element!(u32, DType::UInt32);
impl_tensor_element!(i64, DType::Int64);
impl_tensor_element!(u64, DType::UInt64);
impl_tensor_element!(f32, DType::Float32);
impl_tensor_element!(f64, DType::Float64);

impl sealed::Sealed for bool {}

impl TensorElement for bool {
    const DTYPE: DType = DType::Bool;

    fn as_bytes(slice: &[bool]) -> &[u8] {
        // SAFETY: Rust guarantees every `bool` is stored as exactly one byte
        // with value `0` or `1`; `u8` has alignment 1 and the slice borrows
        // `slice` for the same lifetime.
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), slice.len()) }
    }

    fn from_bytes(bytes: &[u8]) -> Result<Vec<bool>> {
        bytes
            .iter()
            .map(|&byte| match byte {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(Error::invalid_argument()),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_maps_to_exact_halide_values() {
        let expected = [
            (DType::Bool, (CODE_UINT, 1, 1)),
            (DType::Int8, (CODE_INT, 8, 1)),
            (DType::UInt8, (CODE_UINT, 8, 1)),
            (DType::Int16, (CODE_INT, 16, 1)),
            (DType::UInt16, (CODE_UINT, 16, 1)),
            (DType::Int32, (CODE_INT, 32, 1)),
            (DType::UInt32, (CODE_UINT, 32, 1)),
            (DType::Int64, (CODE_INT, 64, 1)),
            (DType::UInt64, (CODE_UINT, 64, 1)),
            (DType::Float16, (CODE_FLOAT, 16, 1)),
            (DType::Float32, (CODE_FLOAT, 32, 1)),
            (DType::Float64, (CODE_FLOAT, 64, 1)),
            (DType::BFloat16, (CODE_BFLOAT, 16, 1)),
            (DType::Handle, (CODE_HANDLE, 64, 1)),
        ];
        for (dtype, halide) in expected {
            assert_eq!(dtype.to_halide(), halide);
            assert_eq!(
                DType::from_halide(halide.0, halide.1, halide.2),
                Some(dtype)
            );
        }
    }

    #[test]
    fn dtype_rejects_unsupported_halide_types() {
        assert_eq!(DType::from_halide(CODE_FLOAT, 32, 4), None);
        assert_eq!(DType::from_halide(CODE_INT, 24, 1), None);
        assert_eq!(DType::from_halide(CODE_UINT, 4, 1), None);
        assert_eq!(DType::from_halide(99, 32, 1), None);
    }

    #[test]
    fn dtype_element_sizes_match_mnn_byte_sizing() {
        assert_eq!(DType::Bool.size_in_bytes(), 1);
        assert_eq!(DType::Int8.size_in_bytes(), 1);
        assert_eq!(DType::UInt16.size_in_bytes(), 2);
        assert_eq!(DType::Float32.size_in_bytes(), 4);
        assert_eq!(DType::Float64.size_in_bytes(), 8);
        assert_eq!(DType::BFloat16.size_in_bytes(), 2);
        assert_eq!(DType::Handle.size_in_bytes(), 8);
    }

    #[test]
    fn dimension_type_round_trips_mnn_values() {
        assert_eq!(DimensionType::Nhwc.as_raw(), 0);
        assert_eq!(DimensionType::Nchw.as_raw(), 1);
        assert_eq!(DimensionType::Nc4hw4.as_raw(), 2);
        for layout in [
            DimensionType::Nhwc,
            DimensionType::Nchw,
            DimensionType::Nc4hw4,
        ] {
            assert_eq!(DimensionType::from_raw(layout.as_raw()), Some(layout));
        }
        assert_eq!(DimensionType::from_raw(3), None);
        assert_eq!(DimensionType::from_raw(-1), None);
    }

    #[test]
    fn shape_counts_elements_and_detects_dynamic_dims() {
        let shape = Shape::new([2, 3, 4]);
        assert_eq!(shape.dims(), &[2, 3, 4]);
        assert_eq!(shape.rank(), 3);
        assert!(!shape.is_empty());
        assert!(!shape.is_dynamic());
        assert_eq!(shape.element_count(), Some(24));

        for dims in [&[-1, 3][..], &[0, 3][..], &[2, 0, 4][..]] {
            let dynamic = Shape::new(dims.iter().copied());
            assert!(dynamic.is_dynamic());
            assert_eq!(dynamic.element_count(), None);
        }
    }

    #[test]
    fn shape_reports_overflow_and_scalar_counts() {
        let overflow = Shape::new([i32::MAX, i32::MAX, i32::MAX]);
        assert!(!overflow.is_dynamic());
        assert_eq!(overflow.element_count(), None);

        let empty = Shape::default();
        assert!(empty.is_empty());
        assert_eq!(empty.rank(), 0);
        assert_eq!(empty.element_count(), Some(1));
    }

    #[test]
    fn shape_conversions_preserve_dimensions() {
        let from_array = Shape::from([1, 3, 224, 224]);
        let from_slice = Shape::from(&[1_i32, 3, 224, 224][..]);
        let from_vec = Shape::from(vec![1, 3, 224, 224]);
        let collected: Shape = [1, 3, 224, 224].into_iter().collect();
        assert_eq!(from_array, from_slice);
        assert_eq!(from_array, from_vec);
        assert_eq!(from_array, collected);
        assert_eq!(from_array.as_ref(), &[1, 3, 224, 224]);
    }

    #[test]
    fn tensor_info_exposes_metadata() {
        let info = TensorInfo::new("input", [1, 3, 4, 4], DType::Float32, DimensionType::Nchw);
        assert_eq!(info.name(), "input");
        assert_eq!(info.shape().dims(), &[1, 3, 4, 4]);
        assert_eq!(info.dtype(), DType::Float32);
        assert_eq!(info.layout(), DimensionType::Nchw);
        assert_eq!(info.element_count(), Some(48));
    }

    #[test]
    fn tensor_elements_map_to_dtypes_and_round_trip() {
        assert_eq!(<f32 as TensorElement>::DTYPE, DType::Float32);
        assert_eq!(<i64 as TensorElement>::DTYPE, DType::Int64);
        assert_eq!(<u8 as TensorElement>::DTYPE, DType::UInt8);
        assert_eq!(<bool as TensorElement>::DTYPE, DType::Bool);

        let values = [1.0_f32, -2.5, 3.25];
        let bytes = f32::as_bytes(&values);
        assert_eq!(bytes.len(), values.len() * 4);
        assert_eq!(f32::from_bytes(bytes).unwrap(), values);

        let flags = [true, false, true];
        let bytes = bool::as_bytes(&flags);
        assert_eq!(bytes, &[1, 0, 1]);
        assert_eq!(bool::from_bytes(bytes).unwrap(), flags);
        assert_eq!(
            bool::from_bytes(&[2]).unwrap_err().kind(),
            crate::ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn tensor_element_from_bytes_rejects_bad_lengths() {
        assert!(i32::from_bytes(&[0, 1, 2]).is_err());
        assert!(u16::from_bytes(&[0]).is_err());
        assert!(f64::from_bytes(&[0; 4]).is_err());
    }
}
