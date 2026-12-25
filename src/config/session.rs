//! Session creation configuration and its ABI preparation.
//!
//! [`SessionConfig`] is an `Option`-based builder. Every scalar field is
//! emitted only when set, and lists preserve the caller's order. The prepared
//! ABI struct is private to the crate and keeps its backing C strings alive for
//! the duration of session creation.

use std::ffi::{CString, c_char};
use std::ptr;

use mnnx_sys::ffi;

use crate::backend::Backend;
use crate::config::{Memory, Power, Precision};
use crate::error::{Error, Result};

/// Subpath selection mode mapped to MNN `ScheduleConfig::Path::Mode`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathMode {
    /// Start from source operators (`MNNX_PATH_OP = 0`).
    Op = 0,
    /// Find the pipeline computing output tensors from input tensors
    /// (`MNNX_PATH_TENSOR = 1`).
    Tensor = 1,
}

impl PathMode {
    /// Returns the raw `ScheduleConfig::Path::Mode` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }
}

/// A subpath passed to MNN session creation.
///
/// [`SchedulePath::new`] selects [`PathMode::Op`], matching MNN's
/// `ScheduleConfig::Path` default; [`SchedulePath::with_mode`] overrides it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulePath {
    inputs: Vec<String>,
    outputs: Vec<String>,
    mode: PathMode,
}

impl SchedulePath {
    /// Creates a schedule path from input and output names.
    pub fn new(
        inputs: impl IntoIterator<Item = impl Into<String>>,
        outputs: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            inputs: inputs.into_iter().map(Into::into).collect(),
            outputs: outputs.into_iter().map(Into::into).collect(),
            mode: PathMode::Op,
        }
    }

    /// Sets the path selection mode.
    pub fn with_mode(mut self, mode: PathMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns the configured input names.
    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    /// Returns the configured output names.
    pub fn outputs(&self) -> &[String] {
        &self.outputs
    }

    /// Returns the configured path mode.
    pub fn mode(&self) -> PathMode {
        self.mode
    }
}

/// Configuration for creating one MNN session.
///
/// Every scalar field is optional and emitted only when set, so unset fields
/// keep MNN's default `ScheduleConfig` and `BackendConfig` values.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionConfig {
    backend: Option<Backend>,
    threads: Option<usize>,
    precision: Option<Precision>,
    power: Option<Power>,
    memory: Option<Memory>,
    backup_backend: Option<Backend>,
    backend_flags: Option<u64>,
    save_tensors: Vec<String>,
    schedule_path: Option<SchedulePath>,
}

impl SessionConfig {
    /// Creates an empty session configuration with every field unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the primary backend.
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Sets the thread count.
    ///
    /// The value is validated during session creation: zero and values above
    /// `i32::MAX` are rejected.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Sets the backend precision mode.
    pub fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = Some(precision);
        self
    }

    /// Sets the backend power mode.
    pub fn with_power(mut self, power: Power) -> Self {
        self.power = Some(power);
        self
    }

    /// Sets the backend memory mode.
    pub fn with_memory(mut self, memory: Memory) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Sets the backup backend used when the primary backend cannot run an
    /// operator.
    pub fn with_backup_backend(mut self, backend: Backend) -> Self {
        self.backup_backend = Some(backend);
        self
    }

    /// Sets the raw backend configuration flags.
    pub fn with_backend_flags(mut self, flags: u64) -> Self {
        self.backend_flags = Some(flags);
        self
    }

    /// Replaces the list of tensors MNN should keep, preserving iterator
    /// order.
    pub fn with_save_tensors<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.save_tensors = names.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the subpath passed to MNN.
    pub fn with_schedule_path(mut self, path: SchedulePath) -> Self {
        self.schedule_path = Some(path);
        self
    }

    /// Returns the configured primary backend.
    pub fn backend(&self) -> Option<Backend> {
        self.backend
    }

    /// Returns the configured thread count.
    pub fn threads(&self) -> Option<usize> {
        self.threads
    }

    /// Returns the configured precision mode.
    pub fn precision(&self) -> Option<Precision> {
        self.precision
    }

    /// Returns the configured power mode.
    pub fn power(&self) -> Option<Power> {
        self.power
    }

    /// Returns the configured memory mode.
    pub fn memory(&self) -> Option<Memory> {
        self.memory
    }

    /// Returns the configured backup backend.
    pub fn backup_backend(&self) -> Option<Backend> {
        self.backup_backend
    }

    /// Returns the configured backend flags.
    pub fn backend_flags(&self) -> Option<u64> {
        self.backend_flags
    }

    /// Returns the configured save-tensor names in insertion order.
    pub fn save_tensors(&self) -> &[String] {
        &self.save_tensors
    }

    /// Returns the configured schedule path.
    pub fn schedule_path(&self) -> Option<&SchedulePath> {
        self.schedule_path.as_ref()
    }

    /// Validates and converts this configuration into the shim ABI struct.
    ///
    /// Only set fields populate the returned options, and all string buffers
    /// are owned by the returned value so its pointers stay valid while it
    /// lives.
    pub(crate) fn prepare(&self) -> Result<PreparedSessionOptions> {
        let mut raw = ffi::MnnxSessionOptions::default();

        if let Some(backend) = self.backend {
            raw.has_backend = 1;
            raw.backend = backend.as_raw();
        }
        if let Some(threads) = self.threads {
            let threads = i32::try_from(threads).map_err(|_| Error::invalid_argument())?;
            if threads == 0 {
                return Err(Error::invalid_argument());
            }
            raw.has_num_threads = 1;
            raw.num_threads = threads;
        }
        if let Some(precision) = self.precision {
            raw.has_precision = 1;
            raw.precision = precision.as_raw();
        }
        if let Some(power) = self.power {
            raw.has_power = 1;
            raw.power = power.as_raw();
        }
        if let Some(memory) = self.memory {
            raw.has_memory = 1;
            raw.memory = memory.as_raw();
        }
        if let Some(backend) = self.backup_backend {
            raw.has_backup_backend = 1;
            raw.backup_backend = backend.as_raw();
        }
        if let Some(flags) = self.backend_flags {
            raw.has_flags = 1;
            raw.flags = flags;
        }

        let save_tensors = CStringArray::from_strings(&self.save_tensors)?;
        if !save_tensors.is_empty() {
            raw.save_tensors = save_tensors.ffi_ptr();
            raw.save_tensor_count = save_tensors.len();
        }

        let (path_inputs, path_outputs) = match &self.schedule_path {
            Some(path) => (
                CStringArray::from_strings(path.inputs())?,
                CStringArray::from_strings(path.outputs())?,
            ),
            None => (CStringArray::empty(), CStringArray::empty()),
        };
        if let Some(path) = &self.schedule_path {
            raw.has_path = 1;
            raw.path = ffi::MnnxSchedulePath {
                inputs: path_inputs.ffi_ptr(),
                input_count: path_inputs.len(),
                outputs: path_outputs.ffi_ptr(),
                output_count: path_outputs.len(),
                mode: path.mode().as_raw(),
            };
        }

        Ok(PreparedSessionOptions {
            _save_tensors: save_tensors,
            _path_inputs: path_inputs,
            _path_outputs: path_outputs,
            raw,
        })
    }
}

/// Owns the C strings referenced by a prepared `MnnxSessionOptions`.
#[derive(Debug)]
pub(crate) struct PreparedSessionOptions {
    _save_tensors: CStringArray,
    _path_inputs: CStringArray,
    _path_outputs: CStringArray,
    raw: ffi::MnnxSessionOptions,
}

impl PreparedSessionOptions {
    /// Returns the ABI options whose pointers stay valid while `self` lives.
    pub(crate) fn raw(&self) -> &ffi::MnnxSessionOptions {
        &self.raw
    }
}

/// NUL-terminated strings plus a stable array of their pointers.
#[derive(Debug)]
struct CStringArray {
    _strings: Vec<CString>,
    pointers: Vec<*const c_char>,
}

impl CStringArray {
    fn empty() -> Self {
        Self {
            _strings: Vec::new(),
            pointers: Vec::new(),
        }
    }

    fn from_strings(values: &[String]) -> Result<Self> {
        let strings = values
            .iter()
            .map(|value| CString::new(value.as_str()).map_err(|_| Error::invalid_argument()))
            .collect::<Result<Vec<_>>>()?;
        let pointers = strings.iter().map(|value| value.as_ptr()).collect();
        Ok(Self {
            _strings: strings,
            pointers,
        })
    }

    fn is_empty(&self) -> bool {
        self.pointers.is_empty()
    }

    fn len(&self) -> usize {
        self.pointers.len()
    }

    fn ffi_ptr(&self) -> *const *const c_char {
        if self.is_empty() {
            ptr::null()
        } else {
            self.pointers.as_ptr()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;

    use super::*;
    use crate::error::ErrorKind;

    fn read_c_string(pointer: *const c_char) -> String {
        // SAFETY: test helpers pass non-null pointers that remain valid while
        // the owning `PreparedSessionOptions` is alive.
        let value = unsafe { CStr::from_ptr(pointer) };
        value.to_str().expect("C string is UTF-8").to_owned()
    }

    fn read_strings(pointer: *const *const c_char, count: usize) -> Vec<String> {
        if count == 0 {
            return Vec::new();
        }
        assert!(!pointer.is_null(), "non-empty arrays must have a pointer");
        // SAFETY: `pointer` references an array of `count` string pointers
        // owned by a live `PreparedSessionOptions`.
        let pointers = unsafe { std::slice::from_raw_parts(pointer, count) };
        pointers.iter().map(|&entry| read_c_string(entry)).collect()
    }

    #[test]
    fn unset_fields_leave_abi_options_zeroed() {
        let prepared = SessionConfig::new()
            .prepare()
            .expect("empty config is valid");
        let raw = prepared.raw();

        assert_eq!(raw.has_backend, 0);
        assert_eq!(raw.backend, 0);
        assert_eq!(raw.has_num_threads, 0);
        assert_eq!(raw.num_threads, 0);
        assert_eq!(raw.has_precision, 0);
        assert_eq!(raw.precision, 0);
        assert_eq!(raw.has_power, 0);
        assert_eq!(raw.power, 0);
        assert_eq!(raw.has_memory, 0);
        assert_eq!(raw.memory, 0);
        assert_eq!(raw.has_flags, 0);
        assert_eq!(raw.flags, 0);
        assert_eq!(raw.has_backup_backend, 0);
        assert_eq!(raw.backup_backend, 0);
        assert!(raw.save_tensors.is_null());
        assert_eq!(raw.save_tensor_count, 0);
        assert_eq!(raw.has_path, 0);
    }

    #[test]
    fn set_scalar_fields_emit_flags_and_values() {
        let config = SessionConfig::new()
            .with_backend(Backend::OpenCl)
            .with_threads(6)
            .with_precision(Precision::LowBf16)
            .with_power(Power::High)
            .with_memory(Memory::Low)
            .with_backup_backend(Backend::Qnn)
            .with_backend_flags(0x1234_5678_9abc_def0);
        let prepared = config.prepare().expect("valid config prepares");
        let raw = prepared.raw();

        assert_eq!(raw.has_backend, 1);
        assert_eq!(raw.backend, 3);
        assert_eq!(raw.has_num_threads, 1);
        assert_eq!(raw.num_threads, 6);
        assert_eq!(raw.has_precision, 1);
        assert_eq!(raw.precision, 3);
        assert_eq!(raw.has_power, 1);
        assert_eq!(raw.power, 1);
        assert_eq!(raw.has_memory, 1);
        assert_eq!(raw.memory, 2);
        assert_eq!(raw.has_backup_backend, 1);
        assert_eq!(raw.backup_backend, 16);
        assert_eq!(raw.has_flags, 1);
        assert_eq!(raw.flags, 0x1234_5678_9abc_def0);
    }

    #[test]
    fn save_tensors_preserve_order_and_remain_valid_after_move() {
        let config = SessionConfig::new().with_save_tensors(["first", "second", "third"]);
        let moved = [config.prepare().expect("valid config prepares")];
        let raw = moved[0].raw();

        assert_eq!(raw.save_tensor_count, 3);
        assert!(!raw.save_tensors.is_null());
        assert_eq!(
            read_strings(raw.save_tensors, raw.save_tensor_count),
            vec!["first", "second", "third"]
        );
    }

    #[test]
    fn empty_save_tensors_are_not_emitted() {
        let config = SessionConfig::new().with_save_tensors(Vec::<String>::new());
        let prepared = config.prepare().expect("empty list is valid");
        assert!(prepared.raw().save_tensors.is_null());
        assert_eq!(prepared.raw().save_tensor_count, 0);
    }

    #[test]
    fn schedule_path_emits_inputs_outputs_and_mode() {
        let config = SessionConfig::new().with_schedule_path(
            SchedulePath::new(["input_a", "input_b"], ["output_a"]).with_mode(PathMode::Tensor),
        );
        let prepared = config.prepare().expect("valid path prepares");
        let raw = prepared.raw();

        assert_eq!(raw.has_path, 1);
        assert_eq!(raw.path.mode, 1);
        assert_eq!(raw.path.input_count, 2);
        assert_eq!(raw.path.output_count, 1);
        assert_eq!(
            read_strings(raw.path.inputs, raw.path.input_count),
            vec!["input_a", "input_b"]
        );
        assert_eq!(
            read_strings(raw.path.outputs, raw.path.output_count),
            vec!["output_a"]
        );
    }

    #[test]
    fn schedule_path_defaults_to_mnn_op_mode() {
        let path = SchedulePath::new(["in"], ["out"]);
        assert_eq!(path.mode(), PathMode::Op);
        let config = SessionConfig::new().with_schedule_path(path);
        let prepared = config.prepare().expect("valid path prepares");
        assert_eq!(prepared.raw().path.mode, 0);
    }

    #[test]
    fn schedule_path_with_empty_lists_still_emits_path() {
        let config = SessionConfig::new().with_schedule_path(SchedulePath::new(
            Vec::<String>::new(),
            Vec::<String>::new(),
        ));
        let prepared = config.prepare().expect("valid path prepares");
        let raw = prepared.raw();

        assert_eq!(raw.has_path, 1);
        assert_eq!(raw.path.input_count, 0);
        assert_eq!(raw.path.output_count, 0);
        assert!(raw.path.inputs.is_null());
        assert!(raw.path.outputs.is_null());
    }

    #[test]
    fn zero_and_overflowing_threads_are_rejected_before_ffi() {
        let zero = SessionConfig::new()
            .with_threads(0)
            .prepare()
            .expect_err("zero threads must be rejected");
        assert_eq!(zero.kind(), ErrorKind::InvalidArgument);
        assert_eq!(zero.raw_code(), ffi::MNNX_ERROR_INVALID_ARGUMENT);

        let overflow = SessionConfig::new()
            .with_threads(i32::MAX as usize + 1)
            .prepare()
            .expect_err("threads above i32::MAX must be rejected");
        assert_eq!(overflow.kind(), ErrorKind::InvalidArgument);
        assert_eq!(overflow.raw_code(), ffi::MNNX_ERROR_INVALID_ARGUMENT);

        let prepared = SessionConfig::new()
            .with_threads(i32::MAX as usize)
            .prepare()
            .expect("i32::MAX threads is representable");
        assert_eq!(prepared.raw().num_threads, i32::MAX);
    }

    #[test]
    fn nul_bytes_in_names_are_rejected() {
        let save = SessionConfig::new()
            .with_save_tensors(["bad\0name"])
            .prepare()
            .expect_err("NUL in save tensor name must be rejected");
        assert_eq!(save.kind(), ErrorKind::InvalidArgument);

        let path = SessionConfig::new()
            .with_schedule_path(SchedulePath::new(["bad\0input"], ["out"]))
            .prepare()
            .expect_err("NUL in path input must be rejected");
        assert_eq!(path.kind(), ErrorKind::InvalidArgument);

        let path = SessionConfig::new()
            .with_schedule_path(SchedulePath::new(["in"], ["bad\0output"]))
            .prepare()
            .expect_err("NUL in path output must be rejected");
        assert_eq!(path.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn session_config_getters_return_set_values() {
        let path = SchedulePath::new(["in"], ["out"]);
        let config = SessionConfig::new()
            .with_backend(Backend::Cpu)
            .with_threads(2)
            .with_precision(Precision::High)
            .with_power(Power::Low)
            .with_memory(Memory::High)
            .with_backup_backend(Backend::Auto)
            .with_backend_flags(7)
            .with_save_tensors(["keep"])
            .with_schedule_path(path.clone());

        assert_eq!(config.backend(), Some(Backend::Cpu));
        assert_eq!(config.threads(), Some(2));
        assert_eq!(config.precision(), Some(Precision::High));
        assert_eq!(config.power(), Some(Power::Low));
        assert_eq!(config.memory(), Some(Memory::High));
        assert_eq!(config.backup_backend(), Some(Backend::Auto));
        assert_eq!(config.backend_flags(), Some(7));
        assert_eq!(config.save_tensors(), &["keep".to_string()]);
        assert_eq!(config.schedule_path(), Some(&path));
    }
}
