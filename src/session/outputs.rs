//! Selected session outputs and their mapped views.
//!
//! [`Outputs`] owns one read mapping per selected output and borrows the
//! [`Session`](super::Session) that produced it, so outputs cannot outlive or
//! alias a later session mutation. Mappings are released on drop. Output
//! tensors are mapped in a linear layout (`NHWC` for NHWC tensors, `NCHW` for
//! NCHW and packed NC4HW4 tensors), so typed and byte views always describe the
//! logical tensor shape and element count.

use std::fmt;
use std::marker::PhantomData;

use crate::error::{Error, Result};
use crate::tensor::{Shape, TensorElement, TensorInfo};
use crate::tensor_map::MappedRegion;

use super::Session;

/// Borrowed, mapped outputs of one session run.
///
/// `Outputs` is `!Send` and borrows the [`Session`] for its lifetime. Calling
/// another mutating session method (including [`Session::run`]) requires the
/// borrow to end first.
///
/// ```compile_fail
/// fn assert_send<T: Send>() {}
/// assert_send::<mnnx::Outputs<'static>>();
/// ```
pub struct Outputs<'s> {
    infos: Vec<TensorInfo>,
    regions: Vec<MappedRegion>,
    _session: PhantomData<&'s Session>,
}

impl fmt::Debug for Outputs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Outputs")
            .field("infos", &self.infos)
            .finish()
    }
}

impl<'s> Outputs<'s> {
    pub(super) fn new(infos: Vec<TensorInfo>, regions: Vec<MappedRegion>) -> Self {
        debug_assert_eq!(infos.len(), regions.len());
        Self {
            infos,
            regions,
            _session: PhantomData,
        }
    }

    /// Returns the number of selected outputs.
    pub fn len(&self) -> usize {
        self.infos.len()
    }

    /// Returns `true` when no outputs are selected.
    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }

    /// Iterates over the selected output names in selection order.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.infos.iter().map(TensorInfo::name)
    }

    /// Returns metadata for every selected output in selection order.
    pub fn infos(&self) -> &[TensorInfo] {
        &self.infos
    }

    /// Returns metadata for the output named `name`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when no selected output has that
    /// name.
    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        let index = self.index_of(name)?;
        self.info_at(index)
    }

    /// Returns metadata for the selected output at `index`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `index` is out of range.
    pub fn info_at(&self, index: usize) -> Result<&TensorInfo> {
        self.infos.get(index).ok_or_else(Error::invalid_argument)
    }

    /// Views the output named `name` as a typed slice.
    ///
    /// Returns the tensor shape and the mapped element slice. The output must
    /// have element type `T` and the mapped pointer must be aligned for `T`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the output is missing, has a
    /// different element type, or cannot be viewed as `T`.
    pub fn try_extract_tensor<T: TensorElement>(&self, name: &str) -> Result<(&Shape, &[T])> {
        let index = self.index_of(name)?;
        self.try_extract_tensor_at(index)
    }

    /// Views the selected output at `index` as a typed slice.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `index` is out of range, the
    /// output has a different element type, or the mapped data cannot be
    /// viewed as `T`.
    pub fn try_extract_tensor_at<T: TensorElement>(&self, index: usize) -> Result<(&Shape, &[T])> {
        let info = self.info_at(index)?;
        if T::DTYPE != info.dtype() {
            return Err(Error::invalid_argument());
        }
        let elements = info
            .shape()
            .element_count()
            .ok_or_else(Error::invalid_argument)?;
        let region = self
            .regions
            .get(index)
            .ok_or_else(Error::invalid_argument)?;
        let slice = region.as_slice::<T>(elements)?;
        Ok((info.shape(), slice))
    }

    /// Views the output named `name` as raw mapped bytes.
    ///
    /// Returns the logical tensor shape and the mapped byte slice in linear
    /// layout. Byte access does not require typed alignment.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the output is missing, or an
    /// operation-failed error when the mapped bytes do not match the metadata
    /// length.
    pub fn try_extract_bytes(&self, name: &str) -> Result<(&Shape, &[u8])> {
        let index = self.index_of(name)?;
        self.try_extract_bytes_at(index)
    }

    /// Views the selected output at `index` as raw mapped bytes.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `index` is out of range, or an
    /// operation-failed error when the mapped bytes do not match the metadata
    /// length.
    pub fn try_extract_bytes_at(&self, index: usize) -> Result<(&Shape, &[u8])> {
        let info = self.info_at(index)?;
        let region = self
            .regions
            .get(index)
            .ok_or_else(Error::invalid_argument)?;
        let expected = info
            .shape()
            .element_count()
            .and_then(|elements| elements.checked_mul(info.dtype().size_in_bytes()))
            .ok_or_else(Error::invalid_argument)?;
        let bytes = region.as_bytes();
        if bytes.len() != expected {
            return Err(Error::operation_failed());
        }
        Ok((info.shape(), bytes))
    }

    /// Copies the output named `name` into an owned shape and value vector.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Outputs::try_extract_tensor`].
    pub fn try_extract_tensor_owned<T: TensorElement>(
        &self,
        name: &str,
    ) -> Result<(Shape, Vec<T>)> {
        let index = self.index_of(name)?;
        self.try_extract_tensor_owned_at(index)
    }

    /// Copies the selected output at `index` into an owned shape and value
    /// vector.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Outputs::try_extract_tensor_at`].
    pub fn try_extract_tensor_owned_at<T: TensorElement>(
        &self,
        index: usize,
    ) -> Result<(Shape, Vec<T>)> {
        let (shape, slice) = self.try_extract_tensor_at::<T>(index)?;
        Ok((shape.clone(), slice.to_vec()))
    }

    fn index_of(&self, name: &str) -> Result<usize> {
        self.infos
            .iter()
            .position(|info| info.name() == name)
            .ok_or_else(Error::invalid_argument)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn empty_outputs_report_no_names_and_reject_lookups() {
        let outputs = Outputs::new(Vec::new(), Vec::new());
        assert_eq!(outputs.len(), 0);
        assert!(outputs.is_empty());
        assert_eq!(outputs.names().count(), 0);
        assert!(outputs.infos().is_empty());

        assert_eq!(
            outputs.info("missing").expect_err("missing name").kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            outputs.info_at(0).expect_err("out of range").kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            outputs
                .try_extract_bytes_at(0)
                .expect_err("out of range")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
}
