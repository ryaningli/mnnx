//! Session execution options and run entry points.

use std::ffi::c_void;
use std::ptr::NonNull;

use mnnx_sys::ffi;

use crate::error::{Error, Result};
use crate::tensor::DimensionType;
use crate::tensor_map::{MapType, MappedRegion};

use super::callback::{AFTER_CALLBACK, BEFORE_CALLBACK, CallbackState, OperatorInfo};
use super::inputs::{InputRef, Inputs, ResolvedInput, resolve_inputs, validate_input_data};
use super::outputs::Outputs;
use super::{Session, prepare_tensor_for_map};

/// Output selection options for [`Session::run_with_options`].
///
/// The default selects every session output in MNN map order. An explicit
/// empty output list runs the session without mapping any output. Otherwise
/// the listed output names are validated and used in the given order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunOptions {
    outputs: Option<Vec<String>>,
}

impl RunOptions {
    /// Creates options that select every session output in MNN map order.
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the selected output names, preserving iterator order.
    ///
    /// An explicit empty list selects no outputs; use [`RunOptions::new`] to
    /// select every output.
    pub fn with_outputs<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.outputs = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// Returns the configured output names in selection order.
    ///
    /// `None` means no explicit selection was made and every output is
    /// mapped; `Some(&[])` means no output is mapped.
    pub fn outputs(&self) -> Option<&[String]> {
        self.outputs.as_deref()
    }
}

fn resolve_outputs(output_names: &[String], options: &RunOptions) -> Result<Vec<usize>> {
    let Some(selected_names) = options.outputs() else {
        return Ok((0..output_names.len()).collect());
    };
    if selected_names.is_empty() {
        return Ok(Vec::new());
    }
    let mut seen = vec![false; output_names.len()];
    let mut indices = Vec::with_capacity(selected_names.len());
    for name in selected_names {
        let index = output_names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(Error::invalid_argument)?;
        if seen[index] {
            return Err(Error::invalid_argument());
        }
        seen[index] = true;
        indices.push(index);
    }
    Ok(indices)
}

struct PreparedInput<'i, 'a> {
    tensor: NonNull<ffi::MnnxTensor>,
    map_layout: DimensionType,
    byte_len: usize,
    data: &'i InputRef<'a>,
}

impl Session {
    /// Runs the session with the supplied inputs and returns all outputs.
    ///
    /// Inputs are resolved and validated before any input tensor is written:
    /// positional inputs must match the session input count, named inputs must
    /// cover every session input exactly once, and every value must match the
    /// tensor element type and element count. Inputs are mapped for writing,
    /// written, and unmapped before MNN runs the session. Outputs are mapped
    /// eagerly for reading and borrow the session.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for missing, extra, duplicate, or
    /// mixed inputs, mismatched data types or element counts, dynamic shapes,
    /// or non-matching output selection; returns MNN/shim errors with their raw
    /// codes when mapping or execution fails.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use mnnx::{inputs, Interpreter, SessionConfig};
    ///
    /// # fn demo(model: &str, pixels: &[f32]) -> mnnx::Result<()> {
    /// let interpreter = Interpreter::from_file(model)?;
    /// let mut session = interpreter.create_session(&SessionConfig::new())?;
    /// let outputs = session.run(inputs![pixels])?;
    /// let (_shape, data) = outputs.try_extract_tensor_at::<f32>(0)?;
    /// println!("{} values", data.len());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Outputs borrow the session, so another run cannot start while mapped
    /// outputs are still in use:
    ///
    /// ```compile_fail
    /// use mnnx::{inputs, Interpreter, SessionConfig};
    ///
    /// # fn demo(model: &str, pixels: &[f32]) -> mnnx::Result<()> {
    /// let interpreter = Interpreter::from_file(model)?;
    /// let mut session = interpreter.create_session(&SessionConfig::new())?;
    /// let first = session.run(inputs![pixels])?;
    /// let second = session.run(inputs![pixels])?;
    /// println!("{} {}", first.len(), second.len());
    /// # Ok(())
    /// # }
    /// ```
    pub fn run<'s>(&'s mut self, inputs: Inputs<'_>) -> Result<Outputs<'s>> {
        self.run_with_options(inputs, RunOptions::new())
    }

    /// Runs the session with the supplied inputs and output selection options.
    ///
    /// Output names in [`RunOptions::with_outputs`] are validated before any
    /// input tensor is written and are returned in the requested order.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Session::run`], plus an invalid-argument
    /// error for unknown or duplicate output names.
    pub fn run_with_options<'s>(
        &'s mut self,
        inputs: Inputs<'_>,
        options: RunOptions,
    ) -> Result<Outputs<'s>> {
        let selected = resolve_outputs(&self.output_names, &options)?;
        let resolved = resolve_inputs(&self.input_names, &inputs)?;
        let prepared = self.prepare_inputs(&resolved)?;
        self.write_prepared_inputs(&prepared)?;
        self.execute_plain()?;
        self.collect_outputs(&selected)
    }

    /// Runs the session with operator callbacks around each operator.
    ///
    /// `before` is invoked before each operator; returning `false` asks MNN to
    /// skip that operator. `after` is invoked after each operator; returning
    /// `false` asks MNN to stop execution. MNN's `CALL_BACK_STOP` status is
    /// preserved as an error with raw code `11`.
    ///
    /// Panics raised by either closure are caught inside the FFI trampoline,
    /// never unwind through C++, stop further callbacks, and the first caught
    /// panic is resumed after the native call returns.
    ///
    /// # Errors
    ///
    /// Returns the same input, output, and native errors as [`Session::run`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use mnnx::{inputs, Interpreter, OperatorInfo, SessionConfig};
    ///
    /// # fn demo(model: &str, pixels: &[f32]) -> mnnx::Result<()> {
    /// let interpreter = Interpreter::from_file(model)?;
    /// let mut session = interpreter.create_session(&SessionConfig::new())?;
    /// let outputs = session.run_with_callback(
    ///     inputs![pixels],
    ///     |info: &OperatorInfo| {
    ///         println!("before {}", info.name());
    ///         true
    ///     },
    ///     |info: &OperatorInfo| {
    ///         println!("after {} ({})", info.name(), info.type_name());
    ///         true
    ///     },
    /// )?;
    /// let _ = outputs.len();
    /// # Ok(())
    /// # }
    /// ```
    pub fn run_with_callback<'s, B, A>(
        &'s mut self,
        inputs: Inputs<'_>,
        before: B,
        after: A,
    ) -> Result<Outputs<'s>>
    where
        B: FnMut(&OperatorInfo) -> bool,
        A: FnMut(&OperatorInfo) -> bool,
    {
        let selected: Vec<usize> = (0..self.output_names.len()).collect();
        let resolved = resolve_inputs(&self.input_names, &inputs)?;
        let prepared = self.prepare_inputs(&resolved)?;
        self.write_prepared_inputs(&prepared)?;

        let mut before = before;
        let mut after = after;
        let mut state = CallbackState::new(&mut before, &mut after);
        let user_data = (&mut state as *mut CallbackState).cast::<c_void>();
        // SAFETY: both handles are live and belong to this session; the shim
        // invokes the trampolines synchronously while `state` and the closures
        // remain alive on this stack frame, and every trampoline contains Rust
        // panic unwinding.
        let status = unsafe {
            ffi::mnnx_interpreter_run_session_with_callback(
                self.inner.raw(),
                self.raw.as_ptr(),
                BEFORE_CALLBACK,
                AFTER_CALLBACK,
                user_data,
            )
        };
        state.resolve_status(status)?;
        self.collect_outputs(&selected)
    }

    fn prepare_inputs<'i, 'a>(
        &self,
        resolved: &[ResolvedInput<'i, 'a>],
    ) -> Result<Vec<PreparedInput<'i, 'a>>> {
        let mut prepared = Vec::with_capacity(resolved.len());
        for entry in resolved {
            let tensor = self.input_tensor_at(entry.index)?;
            let name = self
                .input_names
                .get(entry.index)
                .ok_or_else(Error::invalid_argument)?;
            let metadata = prepare_tensor_for_map(tensor, name)?;
            let byte_len = validate_input_data(&metadata.info, entry.data)?;
            if byte_len != metadata.byte_len {
                return Err(Error::invalid_argument());
            }
            prepared.push(PreparedInput {
                tensor,
                map_layout: metadata.map_layout,
                byte_len: metadata.byte_len,
                data: entry.data,
            });
        }
        Ok(prepared)
    }

    fn write_prepared_inputs(&mut self, prepared: &[PreparedInput<'_, '_>]) -> Result<()> {
        for entry in prepared {
            let mut region = MappedRegion::map(
                entry.tensor,
                MapType::Write,
                entry.map_layout,
                entry.byte_len,
            )?;
            let bytes = entry.data.as_bytes();
            if bytes.len() != entry.byte_len {
                return Err(Error::invalid_argument());
            }
            region.as_bytes_mut().copy_from_slice(bytes);
            // `region` drops here so the input tensor is unmapped before the
            // next mapping or the native run.
        }
        Ok(())
    }

    fn execute_plain(&mut self) -> Result<()> {
        // SAFETY: both handles are live and belong to this session; the shim
        // validates arguments and serializes execution.
        let status =
            unsafe { ffi::mnnx_interpreter_run_session(self.inner.raw(), self.raw.as_ptr()) };
        Error::from_status(status)
    }

    fn collect_outputs<'s>(&'s self, selected: &[usize]) -> Result<Outputs<'s>> {
        let mut infos = Vec::with_capacity(selected.len());
        let mut regions = Vec::with_capacity(selected.len());
        for &index in selected {
            let name = self
                .output_names
                .get(index)
                .ok_or_else(Error::invalid_argument)?;
            let tensor = self.output_tensor_at(index)?;
            let metadata = prepare_tensor_for_map(tensor, name)?;
            let region = MappedRegion::map(
                tensor,
                MapType::Read,
                metadata.map_layout,
                metadata.byte_len,
            )?;
            infos.push(metadata.info);
            regions.push(region);
        }
        Ok(Outputs::new(infos, regions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn run_options_default_and_builder() {
        let default = RunOptions::new();
        assert_eq!(default.outputs(), None);

        let options = RunOptions::new().with_outputs(["second", "first"]);
        assert_eq!(
            options.outputs(),
            Some(&["second".to_string(), "first".to_string()][..])
        );

        let replaced = options.clone().with_outputs(Vec::<String>::new());
        assert_eq!(replaced.outputs(), Some(&[][..]));
    }

    #[test]
    fn resolve_outputs_defaults_to_every_output_in_mnn_order() {
        let output_names = names(&["first", "second", "third"]);
        let indices =
            resolve_outputs(&output_names, &RunOptions::new()).expect("default output set");
        assert_eq!(indices, vec![0, 1, 2]);
    }

    #[test]
    fn resolve_outputs_explicit_empty_maps_no_outputs() {
        let output_names = names(&["first", "second", "third"]);
        let options = RunOptions::new().with_outputs(Vec::<String>::new());
        let indices = resolve_outputs(&output_names, &options).expect("empty selection");
        assert!(indices.is_empty());
    }

    #[test]
    fn resolve_outputs_preserves_requested_order() {
        let output_names = names(&["first", "second", "third"]);
        let options = RunOptions::new().with_outputs(["third", "first"]);
        let indices = resolve_outputs(&output_names, &options).expect("selected outputs resolve");
        assert_eq!(indices, vec![2, 0]);
    }

    #[test]
    fn resolve_outputs_rejects_unknown_and_duplicate_names() {
        let output_names = names(&["first", "second"]);

        let unknown = RunOptions::new().with_outputs(["missing"]);
        assert_eq!(
            resolve_outputs(&output_names, &unknown)
                .expect_err("unknown output")
                .kind(),
            ErrorKind::InvalidArgument
        );

        let duplicate = RunOptions::new().with_outputs(["first", "first"]);
        assert_eq!(
            resolve_outputs(&output_names, &duplicate)
                .expect_err("duplicate output")
                .kind(),
            ErrorKind::InvalidArgument
        );

        let nonempty = RunOptions::new().with_outputs(["first"]);
        assert_eq!(
            resolve_outputs(&[], &nonempty)
                .expect_err("output selection on empty model")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
}
