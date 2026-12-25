//! MNN interpreter ownership and model metadata.
//!
//! [`Interpreter`] owns an MNN `MNN::Interpreter` through the core shim. Clones
//! share the same underlying interpreter, keeping it alive until every clone
//! and every [`Session`] created from it is dropped. Options
//! are applied in MNN order (modes, hints, cache file, external file) before
//! sessions are created.

use std::ffi::{CString, c_char};
use std::fmt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use mnnx_sys::ffi;

use crate::config::InterpreterOptions;
use crate::error::{Error, Result};
use crate::session::Session;

/// Shared ownership of one MNN interpreter handle.
pub(crate) struct InterpreterInner {
    raw: NonNull<ffi::MnnxInterpreter>,
}

// SAFETY: The handle is created once and destroyed once in `Drop`; every shim
// entry serializes access to the MNN interpreter and its sessions with the
// shim's internal mutex. Every live `Session` holds an `Arc` clone of this
// value, so the interpreter outlives all sessions that reference it.
unsafe impl Send for InterpreterInner {}
// SAFETY: Shared references to `Interpreter` only reach the shim, which locks
// the interpreter-wide mutex around each native operation.
unsafe impl Sync for InterpreterInner {}

impl InterpreterInner {
    pub(crate) fn raw(&self) -> *mut ffi::MnnxInterpreter {
        self.raw.as_ptr()
    }
}

impl fmt::Debug for InterpreterInner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InterpreterInner")
            .field("raw", &self.raw)
            .finish()
    }
}

impl Drop for InterpreterInner {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was returned by one of the interpreter creation
        // functions and is owned exclusively by this value. No `Session` can
        // outlive it because each holds an `Arc` clone. The shim releases any
        // remaining sessions before destroying the interpreter.
        unsafe { ffi::mnnx_interpreter_destroy(self.raw.as_ptr()) };
    }
}

/// A shared MNN interpreter handle.
///
/// `Interpreter` is `Clone + Send + Sync`. Clones refer to the same native
/// interpreter; sessions created from any clone keep it alive until they are
/// dropped.
#[derive(Clone)]
pub struct Interpreter {
    inner: Arc<InterpreterInner>,
}

impl fmt::Debug for Interpreter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interpreter").finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct PreparedOptions {
    modes: Vec<i32>,
    hints: Vec<(i32, i32)>,
    cache_file: Option<CString>,
    external_file: Option<CString>,
}

impl PreparedOptions {
    fn new(options: &InterpreterOptions) -> Result<Self> {
        let modes = options.modes().iter().map(|mode| mode.as_raw()).collect();
        let hints = options
            .hints()
            .iter()
            .map(|&(hint, value)| (hint.as_raw(), value))
            .collect();
        let cache_file = match options.cache_file() {
            Some(path) => Some(path_to_cstring(path)?),
            None => None,
        };
        let external_file = match options.external_file() {
            Some(path) => Some(path_to_cstring(path)?),
            None => None,
        };
        Ok(Self {
            modes,
            hints,
            cache_file,
            external_file,
        })
    }
}

fn apply_options(
    interpreter: NonNull<ffi::MnnxInterpreter>,
    options: &PreparedOptions,
) -> Result<()> {
    let raw = interpreter.as_ptr();
    for &mode in &options.modes {
        // SAFETY: `raw` is a live interpreter handle for the duration of this
        // call; the mode value comes from `SessionMode::as_raw`.
        let status = unsafe { ffi::mnnx_interpreter_set_session_mode(raw, mode) };
        Error::from_status(status)?;
    }
    for &(hint, value) in &options.hints {
        // SAFETY: `raw` is a live interpreter handle; the hint value comes
        // from `SessionHint::as_raw` and the scalar value is forwarded as-is.
        let status = unsafe { ffi::mnnx_interpreter_set_session_hint(raw, hint, value) };
        Error::from_status(status)?;
    }
    if let Some(path) = &options.cache_file {
        // SAFETY: `raw` is live and `path` is a valid NUL-terminated string for
        // the duration of the call.
        let status = unsafe { ffi::mnnx_interpreter_set_cache_file(raw, path.as_ptr()) };
        Error::from_status(status)?;
    }
    if let Some(path) = &options.external_file {
        // SAFETY: `raw` is live and `path` is a valid NUL-terminated string for
        // the duration of the call.
        let status = unsafe { ffi::mnnx_interpreter_set_external_file(raw, path.as_ptr()) };
        Error::from_status(status)?;
    }
    Ok(())
}

fn finish_create(
    raw: NonNull<ffi::MnnxInterpreter>,
    options: &PreparedOptions,
) -> Result<Interpreter> {
    match apply_options(raw, options) {
        Ok(()) => Ok(Interpreter {
            inner: Arc::new(InterpreterInner { raw }),
        }),
        Err(error) => {
            // SAFETY: `raw` was freshly created and is not owned by any other
            // value; no sessions exist yet.
            unsafe { ffi::mnnx_interpreter_destroy(raw.as_ptr()) };
            Err(error)
        }
    }
}

fn path_to_cstring(path: &Path) -> Result<CString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        CString::new(path.as_os_str().as_bytes()).map_err(|_| Error::invalid_argument())
    }
    #[cfg(not(unix))]
    {
        let text = path.to_str().ok_or_else(Error::invalid_argument)?;
        CString::new(text).map_err(|_| Error::invalid_argument())
    }
}

/// Reads a string using the shim's two-call `(buffer, capacity, out_len)`
/// convention. `out_len` includes the terminating NUL byte on the native side.
pub(crate) fn read_string(
    mut write: impl FnMut(*mut c_char, usize, *mut usize) -> i32,
) -> Result<String> {
    let mut needed = 0usize;
    let status = write(ptr::null_mut(), 0, &mut needed);
    Error::from_status(status)?;
    if needed == 0 {
        return Ok(String::new());
    }
    let mut buffer = vec![0u8; needed];
    let mut written = 0usize;
    let status = write(
        buffer.as_mut_ptr().cast::<c_char>(),
        buffer.len(),
        &mut written,
    );
    Error::from_status(status)?;
    if written == 0 {
        return Ok(String::new());
    }
    if written > buffer.len() {
        return Err(Error::operation_failed());
    }
    let bytes = &buffer[..written];
    let bytes = if bytes.last() == Some(&0) {
        &bytes[..bytes.len() - 1]
    } else {
        bytes
    };
    String::from_utf8(bytes.to_vec()).map_err(|_| Error::operation_failed())
}

/// Reads a byte buffer using the shim's two-call `(buffer, capacity, out_size)`
/// convention.
pub(crate) fn read_bytes(
    mut write: impl FnMut(*mut u8, usize, *mut usize) -> i32,
) -> Result<Vec<u8>> {
    let mut needed = 0usize;
    let status = write(ptr::null_mut(), 0, &mut needed);
    Error::from_status(status)?;
    if needed == 0 {
        return Ok(Vec::new());
    }
    let mut buffer = vec![0u8; needed];
    let mut written = 0usize;
    let status = write(buffer.as_mut_ptr(), buffer.len(), &mut written);
    Error::from_status(status)?;
    if written > buffer.len() {
        return Err(Error::operation_failed());
    }
    buffer.truncate(written);
    Ok(buffer)
}

impl Interpreter {
    /// Loads an MNN model from a file path with MNN's default options.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`](crate::ErrorKind::InvalidArgument)
    /// for a path containing a NUL byte or non-UTF-8 text on non-Unix targets,
    /// or an MNN/shim error when the model cannot be loaded.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with_options(path, &InterpreterOptions::new())
    }

    /// Loads an MNN model from a file path and applies interpreter options.
    ///
    /// Options are applied after creation in MNN order: session modes, session
    /// hints, cache file, then external file.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for invalid paths or options, or an
    /// MNN/shim error when the model or an option cannot be applied.
    pub fn from_file_with_options(
        path: impl AsRef<Path>,
        options: &InterpreterOptions,
    ) -> Result<Self> {
        let path = path_to_cstring(path.as_ref())?;
        let options = PreparedOptions::new(options)?;
        let mut raw: *mut ffi::MnnxInterpreter = ptr::null_mut();
        // SAFETY: `path` is a valid NUL-terminated string and `raw` is a
        // writable out pointer. The shim validates arguments and contains C++
        // exceptions.
        let status = unsafe { ffi::mnnx_interpreter_create_from_file(path.as_ptr(), &mut raw) };
        Error::from_status(status)?;
        let raw = NonNull::new(raw).ok_or_else(Error::operation_failed)?;
        finish_create(raw, &options)
    }

    /// Loads an MNN model from an in-memory buffer with default options.
    ///
    /// MNN copies the buffer during creation, so the input bytes do not need
    /// to outlive this call.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty buffer, or an MNN/shim
    /// error when the model cannot be loaded.
    pub fn from_memory(bytes: impl AsRef<[u8]>) -> Result<Self> {
        Self::from_memory_with_options(bytes, &InterpreterOptions::new())
    }

    /// Loads an MNN model from an in-memory buffer and applies options.
    ///
    /// MNN copies the buffer during creation, so the input bytes do not need
    /// to outlive this call. Options are applied in the same order as
    /// [`Interpreter::from_file_with_options`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty buffer or invalid
    /// options, or an MNN/shim error when the model or an option cannot be
    /// applied.
    pub fn from_memory_with_options(
        bytes: impl AsRef<[u8]>,
        options: &InterpreterOptions,
    ) -> Result<Self> {
        let bytes = bytes.as_ref();
        if bytes.is_empty() {
            return Err(Error::invalid_argument());
        }
        let options = PreparedOptions::new(options)?;
        let mut raw: *mut ffi::MnnxInterpreter = ptr::null_mut();
        // SAFETY: `bytes` is non-empty and valid for the duration of the call;
        // `raw` is a writable out pointer. MNN copies the buffer internally.
        let status = unsafe {
            ffi::mnnx_interpreter_create_from_buffer(bytes.as_ptr(), bytes.len(), &mut raw)
        };
        Error::from_status(status)?;
        let raw = NonNull::new(raw).ok_or_else(Error::operation_failed)?;
        finish_create(raw, &options)
    }

    /// Creates a session from a session configuration.
    ///
    /// The prepared option buffers stay alive for the duration of the native
    /// call, and the returned session keeps this interpreter alive.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the configuration contains
    /// invalid values, or an MNN/shim error when session creation fails.
    pub fn create_session(&self, config: &crate::config::SessionConfig) -> Result<Session> {
        let prepared = config.prepare()?;
        let mut raw: *mut ffi::MnnxSession = ptr::null_mut();
        // SAFETY: `self.inner.raw()` is a live interpreter handle; `prepared`
        // keeps its string buffers alive across this call; `raw` is a writable
        // out pointer.
        let status = unsafe {
            ffi::mnnx_interpreter_create_session(self.inner.raw(), prepared.raw(), &mut raw)
        };
        Error::from_status(status)?;
        let raw = NonNull::new(raw).ok_or_else(Error::operation_failed)?;
        Session::from_raw(Arc::clone(&self.inner), raw)
    }

    /// Creates a multi-path session from a non-empty list of configurations.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty configuration list or an
    /// invalid entry, or an MNN/shim error when session creation fails.
    pub fn create_multipath_session(
        &self,
        configs: &[crate::config::SessionConfig],
    ) -> Result<Session> {
        if configs.is_empty() {
            return Err(Error::invalid_argument());
        }
        let prepared = configs
            .iter()
            .map(crate::config::SessionConfig::prepare)
            .collect::<Result<Vec<_>>>()?;
        let raw_options: Vec<ffi::MnnxSessionOptions> =
            prepared.iter().map(|entry| *entry.raw()).collect();
        let mut raw: *mut ffi::MnnxSession = ptr::null_mut();
        // SAFETY: `self.inner.raw()` is live; `prepared` keeps the backing
        // strings alive while `raw_options` is passed; `raw_options` is
        // non-empty and its pointer is valid for the call.
        let status = unsafe {
            ffi::mnnx_interpreter_create_multipath_session(
                self.inner.raw(),
                raw_options.as_ptr(),
                raw_options.len(),
                &mut raw,
            )
        };
        Error::from_status(status)?;
        let raw = NonNull::new(raw).ok_or_else(Error::operation_failed)?;
        Session::from_raw(Arc::clone(&self.inner), raw)
    }

    /// Returns MNN's model version string.
    ///
    /// The version is captured from MNN when the interpreter is created, so
    /// it remains readable after [`Interpreter::release_model`].
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when the query fails.
    pub fn model_version(&self) -> Result<String> {
        let raw = self.inner.raw();
        read_string(|buffer, capacity, out_len| {
            // SAFETY: `raw` is a live interpreter handle and the buffer
            // arguments follow the shim copy convention.
            unsafe { ffi::mnnx_interpreter_model_version(raw, buffer, capacity, out_len) }
        })
    }

    /// Returns MNN's business code string.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when the query fails.
    pub fn biz_code(&self) -> Result<String> {
        let raw = self.inner.raw();
        read_string(|buffer, capacity, out_len| {
            // SAFETY: `raw` is a live interpreter handle and the buffer
            // arguments follow the shim copy convention.
            unsafe { ffi::mnnx_interpreter_biz_code(raw, buffer, capacity, out_len) }
        })
    }

    /// Returns MNN's model UUID string.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when the query fails.
    pub fn uuid(&self) -> Result<String> {
        let raw = self.inner.raw();
        read_string(|buffer, capacity, out_len| {
            // SAFETY: `raw` is a live interpreter handle and the buffer
            // arguments follow the shim copy convention.
            unsafe { ffi::mnnx_interpreter_uuid(raw, buffer, capacity, out_len) }
        })
    }

    /// Returns a copy of MNN's model buffer.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when the query fails.
    pub fn model_buffer(&self) -> Result<Vec<u8>> {
        let raw = self.inner.raw();
        read_bytes(|buffer, capacity, out_size| {
            // SAFETY: `raw` is a live interpreter handle and the buffer
            // arguments follow the shim copy convention.
            unsafe { ffi::mnnx_interpreter_model_buffer(raw, buffer, capacity, out_size) }
        })
    }

    /// Asks MNN to update the cache file for `session`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-state error when `session` does not belong to this
    /// interpreter, or an MNN/shim error when the update fails.
    pub fn update_cache_file(&self, session: &mut Session) -> Result<()> {
        self.ensure_session_owned(session)?;
        // SAFETY: both handles are live and belong to this interpreter; the
        // shim validates session ownership again under the interpreter mutex.
        let status =
            unsafe { ffi::mnnx_interpreter_update_cache_file(self.inner.raw(), session.raw()) };
        Error::from_status(status)
    }

    /// Asks MNN to update the model in `session` after a model reload.
    ///
    /// # Errors
    ///
    /// Returns an invalid-state error when `session` does not belong to this
    /// interpreter, or an MNN/shim error when the update fails.
    pub fn update_session_to_model(&self, session: &mut Session) -> Result<()> {
        self.ensure_session_owned(session)?;
        // SAFETY: both handles are live and belong to this interpreter; the
        // shim validates session ownership again under the interpreter mutex.
        let status = unsafe {
            ffi::mnnx_interpreter_update_session_to_model(self.inner.raw(), session.raw())
        };
        Error::from_status(status)
    }

    /// Asks MNN to release the model buffer after sessions are created.
    ///
    /// # Errors
    ///
    /// Returns an MNN/shim error when the release fails.
    pub fn release_model(&self) -> Result<()> {
        // SAFETY: `self.inner.raw()` is a live interpreter handle; the shim
        // validates arguments and contains C++ exceptions.
        let status = unsafe { ffi::mnnx_interpreter_release_model(self.inner.raw()) };
        Error::from_status(status)
    }

    fn ensure_session_owned(&self, session: &Session) -> Result<()> {
        if Arc::ptr_eq(&self.inner, session.inner()) {
            Ok(())
        } else {
            Err(Error::from_code(ffi::MNNX_ERROR_INVALID_STATE))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use crate::config::{InterpreterOptions, SessionHint, SessionMode};
    use crate::error::ErrorKind;

    fn assert_clone_send_sync<T: Clone + Send + Sync>() {}

    #[test]
    fn interpreter_is_clone_send_and_sync() {
        assert_clone_send_sync::<Interpreter>();
    }

    #[test]
    fn from_file_missing_path_returns_operation_failed() {
        let missing = format!("mnnx-missing-model-{}.mnn", std::process::id());
        let error = Interpreter::from_file(&missing).expect_err("missing model must fail");
        assert_eq!(error.kind(), ErrorKind::OperationFailed);
        assert_eq!(error.raw_code(), ffi::MNNX_ERROR_OPERATION_FAILED);
    }

    #[test]
    fn from_memory_empty_buffer_returns_invalid_argument() {
        let error = Interpreter::from_memory([]).expect_err("empty buffer must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), ffi::MNNX_ERROR_INVALID_ARGUMENT);

        let error = Interpreter::from_memory_with_options([], &InterpreterOptions::new())
            .expect_err("empty buffer with options must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), ffi::MNNX_ERROR_INVALID_ARGUMENT);
    }

    #[test]
    fn from_memory_malformed_buffer_reports_error_without_panicking() {
        let error =
            Interpreter::from_memory(b"not an mnn model").expect_err("malformed model must fail");
        assert_eq!(error.kind(), ErrorKind::OperationFailed);
        assert_eq!(error.raw_code(), ffi::MNNX_ERROR_OPERATION_FAILED);
    }

    #[cfg(unix)]
    #[test]
    fn paths_with_interior_nul_are_rejected_before_ffi() {
        use std::os::unix::ffi::OsStringExt;

        let path = PathBuf::from(std::ffi::OsString::from_vec(b"model\0.mnn".to_vec()));
        let error = Interpreter::from_file(&path).expect_err("NUL path must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), ffi::MNNX_ERROR_INVALID_ARGUMENT);

        let bad_cache = PathBuf::from(std::ffi::OsString::from_vec(b"cache\0file".to_vec()));
        let options = InterpreterOptions::new().with_cache_file(bad_cache);
        let error = PreparedOptions::new(&options).expect_err("NUL cache path must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);

        let bad_external = PathBuf::from(std::ffi::OsString::from_vec(b"external\0file".to_vec()));
        let options = InterpreterOptions::new().with_external_file(bad_external);
        let error = PreparedOptions::new(&options).expect_err("NUL external path must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn prepared_options_preserve_mode_and_hint_order() {
        let options = InterpreterOptions::new()
            .with_mode(SessionMode::Debug)
            .with_hint(SessionHint::MaxTuningNumber, 4)
            .with_mode(SessionMode::Release)
            .with_hint(SessionHint::StrictCheckModel, 1)
            .with_cache_file("cache.mnncache")
            .with_external_file("weights.external");

        let prepared = PreparedOptions::new(&options).expect("valid options");
        assert_eq!(prepared.modes, vec![0, 1]);
        assert_eq!(prepared.hints, vec![(0, 4), (1, 1)]);
        assert_eq!(
            prepared.cache_file.as_ref().unwrap().to_str().unwrap(),
            "cache.mnncache"
        );
        assert_eq!(
            prepared.external_file.as_ref().unwrap().to_str().unwrap(),
            "weights.external"
        );
    }

    #[test]
    fn empty_interpreter_options_prepare_without_entries() {
        let prepared =
            PreparedOptions::new(&InterpreterOptions::new()).expect("empty options are valid");
        assert!(prepared.modes.is_empty());
        assert!(prepared.hints.is_empty());
        assert!(prepared.cache_file.is_none());
        assert!(prepared.external_file.is_none());
    }

    #[test]
    fn read_string_strips_the_terminating_nul() {
        let value = read_string(|buffer, capacity, out_len| {
            let source = b"hello\0";
            // SAFETY: `out_len` is a valid pointer supplied by `read_string`.
            unsafe { *out_len = source.len() };
            if buffer.is_null() {
                return ffi::MNNX_OK;
            }
            if capacity < source.len() {
                return ffi::MNNX_ERROR_INVALID_ARGUMENT;
            }
            // SAFETY: test writes `source` into a buffer with sufficient capacity.
            unsafe { ptr::copy_nonoverlapping(source.as_ptr(), buffer.cast::<u8>(), source.len()) };
            ffi::MNNX_OK
        })
        .expect("string copy succeeds");
        assert_eq!(value, "hello");
    }

    #[test]
    fn read_bytes_uses_the_reported_size() {
        let value = read_bytes(|buffer, capacity, out_len| {
            let source = [1u8, 2, 3, 4];
            // SAFETY: `out_len` is a valid pointer supplied by `read_bytes`.
            unsafe { *out_len = source.len() };
            if buffer.is_null() {
                return ffi::MNNX_OK;
            }
            if capacity < source.len() {
                return ffi::MNNX_ERROR_INVALID_ARGUMENT;
            }
            // SAFETY: test writes `source` into a buffer with sufficient capacity.
            unsafe { ptr::copy_nonoverlapping(source.as_ptr(), buffer, source.len()) };
            ffi::MNNX_OK
        })
        .expect("byte copy succeeds");
        assert_eq!(value, vec![1, 2, 3, 4]);
    }
}
