//! Error and status mapping for `mnnx`.
//!
//! The `mnnx-sys` core shim returns `MnnxStatus` codes. Negative values are
//! shim status codes and positive values are raw MNN `ErrorCode` values passed
//! through by the shim. [`Error::kind`] classifies the code and
//! [`Error::raw_code`] preserves the original value unchanged.
//!
//! Shim status mapping:
//!
//! | Raw code | [`ErrorKind`] |
//! |---|---|
//! | `-1` (`MNNX_ERROR_INVALID_ARGUMENT`) | [`ErrorKind::InvalidArgument`] |
//! | `-2` (`MNNX_ERROR_NULL_POINTER`) | [`ErrorKind::Internal`] |
//! | `-3` (`MNNX_ERROR_INTERNAL`) | [`ErrorKind::Internal`] |
//! | `-4` (`MNNX_ERROR_OPERATION_FAILED`) | [`ErrorKind::OperationFailed`] |
//! | `-5` (`MNNX_ERROR_UNSUPPORTED`) | [`ErrorKind::Unsupported`] |
//! | `-6` (`MNNX_ERROR_MEDIA_DECODE`) | [`ErrorKind::InvalidArgument`] |
//! | `-7` (`MNNX_ERROR_INVALID_STATE`) | [`ErrorKind::InvalidState`] |
//!
//! Positive MNN `ErrorCode` values keep their own classification and stay
//! available through [`Error::raw_code`].

use std::fmt;

use mnnx_sys::ffi;

/// Crate-wide result type using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

// Positive MNN `ErrorCode` values passed through by the shim. These mirror
// `MNN/ErrorCode.hpp`; MNN owns the numeric values.
const MNN_ERROR_OUT_OF_MEMORY: i32 = 1;
const MNN_ERROR_NOT_SUPPORT: i32 = 2;
const MNN_ERROR_COMPUTE_SIZE_ERROR: i32 = 3;
const MNN_ERROR_NO_EXECUTION: i32 = 4;
const MNN_ERROR_INVALID_VALUE: i32 = 5;
const MNN_ERROR_INPUT_DATA_ERROR: i32 = 10;
const MNN_ERROR_CALL_BACK_STOP: i32 = 11;
const MNN_ERROR_TENSOR_NOT_SUPPORT: i32 = 20;
const MNN_ERROR_TENSOR_NEED_DIVIDE: i32 = 21;
const MNN_ERROR_FILE_CREATE_FAILED: i32 = 30;
const MNN_ERROR_FILE_REMOVE_FAILED: i32 = 31;
const MNN_ERROR_FILE_OPEN_FAILED: i32 = 32;
const MNN_ERROR_FILE_CLOSE_FAILED: i32 = 33;
const MNN_ERROR_FILE_RESIZE_FAILED: i32 = 34;
const MNN_ERROR_FILE_SEEK_FAILED: i32 = 35;
const MNN_ERROR_FILE_NOT_EXIST: i32 = 36;
const MNN_ERROR_FILE_UNMAP_FAILED: i32 = 37;

/// Classification of an [`Error`].
///
/// Every error also exposes the unmodified native code through
/// [`Error::raw_code`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// The caller supplied an invalid argument (shim code `-1`, or the media
    /// decode code `-6`).
    InvalidArgument,
    /// An internal shim or MNN failure (shim codes `-2` and `-3`).
    Internal,
    /// The native operation failed without a more specific classification
    /// (shim code `-4`).
    OperationFailed,
    /// The operation or backend is not supported (shim code `-5` and MNN
    /// `NOT_SUPPORT`).
    Unsupported,
    /// The called object is not in a valid state for the operation (shim code
    /// `-7`).
    InvalidState,
    /// MNN reported `OUT_OF_MEMORY` (`1`).
    OutOfMemory,
    /// MNN reported `COMPUTE_SIZE_ERROR` (`3`).
    ComputeSizeError,
    /// MNN reported `NO_EXECUTION` (`4`).
    NoExecution,
    /// MNN reported `INVALID_VALUE` (`5`).
    InvalidValue,
    /// MNN reported `INPUT_DATA_ERROR` (`10`).
    InputDataError,
    /// MNN reported `CALL_BACK_STOP` (`11`).
    CallbackStop,
    /// MNN reported `TENSOR_NOT_SUPPORT` (`20`).
    TensorNotSupport,
    /// MNN reported `TENSOR_NEED_DIVIDE` (`21`).
    TensorNeedDivide,
    /// MNN reported `FILE_CREATE_FAILED` (`30`).
    FileCreateFailed,
    /// MNN reported `FILE_REMOVE_FAILED` (`31`).
    FileRemoveFailed,
    /// MNN reported `FILE_OPEN_FAILED` (`32`).
    FileOpenFailed,
    /// MNN reported `FILE_CLOSE_FAILED` (`33`).
    FileCloseFailed,
    /// MNN reported `FILE_RESIZE_FAILED` (`34`).
    FileResizeFailed,
    /// MNN reported `FILE_SEEK_FAILED` (`35`).
    FileSeekFailed,
    /// MNN reported `FILE_NOT_EXIST` (`36`).
    FileNotExist,
    /// MNN reported `FILE_UNMAP_FAILED` (`37`).
    FileUnmapFailed,
    /// The native code does not match any known shim status or MNN
    /// `ErrorCode`.
    Unknown,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let description = match self {
            Self::InvalidArgument => "invalid argument",
            Self::Internal => "internal error",
            Self::OperationFailed => "operation failed",
            Self::Unsupported => "unsupported operation",
            Self::InvalidState => "invalid state",
            Self::OutOfMemory => "out of memory",
            Self::ComputeSizeError => "compute size error",
            Self::NoExecution => "no execution",
            Self::InvalidValue => "invalid value",
            Self::InputDataError => "input data error",
            Self::CallbackStop => "callback stopped",
            Self::TensorNotSupport => "tensor not supported",
            Self::TensorNeedDivide => "tensor need divide",
            Self::FileCreateFailed => "file create failed",
            Self::FileRemoveFailed => "file remove failed",
            Self::FileOpenFailed => "file open failed",
            Self::FileCloseFailed => "file close failed",
            Self::FileResizeFailed => "file resize failed",
            Self::FileSeekFailed => "file seek failed",
            Self::FileNotExist => "file does not exist",
            Self::FileUnmapFailed => "file unmap failed",
            Self::Unknown => "unknown error",
        };
        f.write_str(description)
    }
}

/// An `mnnx` error with its classification and raw native code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Error {
    kind: ErrorKind,
    raw_code: i32,
}

impl Error {
    /// Returns the error classification.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Returns the raw native code.
    ///
    /// Negative values are shim status codes; positive values are MNN
    /// `ErrorCode` values.
    pub fn raw_code(&self) -> i32 {
        self.raw_code
    }

    /// Builds an error from a raw shim or MNN code without changing it.
    pub(crate) fn from_code(raw_code: i32) -> Self {
        Self {
            kind: classify(raw_code),
            raw_code,
        }
    }

    /// Converts a shim status code into a result.
    ///
    /// Returns `Ok(())` for `MNNX_OK` and an [`Error`] preserving `status`
    /// otherwise.
    pub(crate) fn from_status(status: i32) -> Result<()> {
        if status == ffi::MNNX_OK {
            Ok(())
        } else {
            Err(Self::from_code(status))
        }
    }

    /// Builds an invalid-argument error with the shim status code.
    pub(crate) fn invalid_argument() -> Self {
        Self::from_code(ffi::MNNX_ERROR_INVALID_ARGUMENT)
    }

    /// Builds an operation-failed error with the shim status code.
    pub(crate) fn operation_failed() -> Self {
        Self::from_code(ffi::MNNX_ERROR_OPERATION_FAILED)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (code {})", self.kind, self.raw_code)
    }
}

impl std::error::Error for Error {}

fn classify(raw_code: i32) -> ErrorKind {
    match raw_code {
        ffi::MNNX_ERROR_INVALID_ARGUMENT => ErrorKind::InvalidArgument,
        ffi::MNNX_ERROR_NULL_POINTER | ffi::MNNX_ERROR_INTERNAL => ErrorKind::Internal,
        ffi::MNNX_ERROR_OPERATION_FAILED => ErrorKind::OperationFailed,
        ffi::MNNX_ERROR_UNSUPPORTED => ErrorKind::Unsupported,
        ffi::MNNX_ERROR_MEDIA_DECODE => ErrorKind::InvalidArgument,
        ffi::MNNX_ERROR_INVALID_STATE => ErrorKind::InvalidState,
        MNN_ERROR_OUT_OF_MEMORY => ErrorKind::OutOfMemory,
        MNN_ERROR_NOT_SUPPORT => ErrorKind::Unsupported,
        MNN_ERROR_COMPUTE_SIZE_ERROR => ErrorKind::ComputeSizeError,
        MNN_ERROR_NO_EXECUTION => ErrorKind::NoExecution,
        MNN_ERROR_INVALID_VALUE => ErrorKind::InvalidValue,
        MNN_ERROR_INPUT_DATA_ERROR => ErrorKind::InputDataError,
        MNN_ERROR_CALL_BACK_STOP => ErrorKind::CallbackStop,
        MNN_ERROR_TENSOR_NOT_SUPPORT => ErrorKind::TensorNotSupport,
        MNN_ERROR_TENSOR_NEED_DIVIDE => ErrorKind::TensorNeedDivide,
        MNN_ERROR_FILE_CREATE_FAILED => ErrorKind::FileCreateFailed,
        MNN_ERROR_FILE_REMOVE_FAILED => ErrorKind::FileRemoveFailed,
        MNN_ERROR_FILE_OPEN_FAILED => ErrorKind::FileOpenFailed,
        MNN_ERROR_FILE_CLOSE_FAILED => ErrorKind::FileCloseFailed,
        MNN_ERROR_FILE_RESIZE_FAILED => ErrorKind::FileResizeFailed,
        MNN_ERROR_FILE_SEEK_FAILED => ErrorKind::FileSeekFailed,
        MNN_ERROR_FILE_NOT_EXIST => ErrorKind::FileNotExist,
        MNN_ERROR_FILE_UNMAP_FAILED => ErrorKind::FileUnmapFailed,
        _ => ErrorKind::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shim_status_codes_map_to_documented_kinds() {
        let cases = [
            (ffi::MNNX_ERROR_INVALID_ARGUMENT, ErrorKind::InvalidArgument),
            (ffi::MNNX_ERROR_NULL_POINTER, ErrorKind::Internal),
            (ffi::MNNX_ERROR_INTERNAL, ErrorKind::Internal),
            (ffi::MNNX_ERROR_OPERATION_FAILED, ErrorKind::OperationFailed),
            (ffi::MNNX_ERROR_UNSUPPORTED, ErrorKind::Unsupported),
            (ffi::MNNX_ERROR_MEDIA_DECODE, ErrorKind::InvalidArgument),
            (ffi::MNNX_ERROR_INVALID_STATE, ErrorKind::InvalidState),
        ];
        for (raw, expected) in cases {
            let error = Error::from_code(raw);
            assert_eq!(error.raw_code(), raw);
            assert_eq!(error.kind(), expected);
        }
    }

    #[test]
    fn negative_null_pointer_code_preserves_its_raw_value() {
        let error = Error::from_code(ffi::MNNX_ERROR_NULL_POINTER);
        assert_eq!(error.kind(), ErrorKind::Internal);
        assert_eq!(error.raw_code(), -2);
    }

    #[test]
    fn positive_mnn_codes_keep_their_classification_and_raw_code() {
        let cases = [
            (1, ErrorKind::OutOfMemory),
            (2, ErrorKind::Unsupported),
            (3, ErrorKind::ComputeSizeError),
            (4, ErrorKind::NoExecution),
            (5, ErrorKind::InvalidValue),
            (10, ErrorKind::InputDataError),
            (11, ErrorKind::CallbackStop),
            (20, ErrorKind::TensorNotSupport),
            (21, ErrorKind::TensorNeedDivide),
            (30, ErrorKind::FileCreateFailed),
            (31, ErrorKind::FileRemoveFailed),
            (32, ErrorKind::FileOpenFailed),
            (33, ErrorKind::FileCloseFailed),
            (34, ErrorKind::FileResizeFailed),
            (35, ErrorKind::FileSeekFailed),
            (36, ErrorKind::FileNotExist),
            (37, ErrorKind::FileUnmapFailed),
        ];
        for (raw, expected) in cases {
            let error = Error::from_code(raw);
            assert_eq!(error.raw_code(), raw);
            assert_eq!(error.kind(), expected);
        }
    }

    #[test]
    fn unknown_codes_preserve_their_raw_values() {
        let positive = Error::from_code(999);
        assert_eq!(positive.kind(), ErrorKind::Unknown);
        assert_eq!(positive.raw_code(), 999);

        let negative = Error::from_code(-99);
        assert_eq!(negative.kind(), ErrorKind::Unknown);
        assert_eq!(negative.raw_code(), -99);
    }

    #[test]
    fn success_status_maps_to_ok() {
        assert_eq!(Error::from_status(ffi::MNNX_OK), Ok(()));
    }

    #[test]
    fn error_status_preserves_the_raw_code() {
        let error = Error::from_status(ffi::MNNX_ERROR_INVALID_STATE).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidState);
        assert_eq!(error.raw_code(), -7);
        assert!(error.to_string().contains("-7"));
    }
}
