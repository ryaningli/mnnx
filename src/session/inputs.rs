//! Named and positional session inputs.
//!
//! [`InputRef`] is a borrowed, typed view over input data. [`Inputs`] collects
//! input entries either positionally or by tensor name; mixing the two forms in
//! one [`Inputs`] is rejected when a session runs. The [`inputs!`] macro builds
//! the common cases without manual calls.

use std::borrow::Cow;
use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::error::{Error, Result};
use crate::tensor::{DType, TensorElement, TensorInfo};

/// A borrowed typed view of tensor input data.
///
/// The element type of the source slice determines [`InputRef::dtype`];
/// [`InputRef::len`] is the number of elements, not bytes. The borrow is kept
/// alive by the lifetime parameter so the pointer cannot outlive its slice.
pub struct InputRef<'a> {
    ptr: NonNull<u8>,
    len: usize,
    dtype: DType,
    _marker: PhantomData<&'a [u8]>,
}

impl fmt::Debug for InputRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InputRef")
            .field("dtype", &self.dtype)
            .field("len", &self.len)
            .finish()
    }
}

impl InputRef<'_> {
    /// Returns the element type of the borrowed data.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns the number of elements in the borrowed data.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the borrowed slice has no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        let byte_len = self.len * self.dtype.size_in_bytes();
        // SAFETY: `self.ptr` was derived from a borrowed slice of `len`
        // elements whose element size matches `self.dtype`, and
        // `PhantomData<&'a [u8]>` keeps that slice alive for at least `'a`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), byte_len) }
    }
}

impl<'a, T: TensorElement> From<&'a [T]> for InputRef<'a> {
    fn from(slice: &'a [T]) -> Self {
        let ptr =
            NonNull::new(slice.as_ptr().cast_mut().cast::<u8>()).unwrap_or_else(NonNull::dangling);
        Self {
            ptr,
            len: slice.len(),
            dtype: T::DTYPE,
            _marker: PhantomData,
        }
    }
}

impl<'a, T: TensorElement> From<&'a Vec<T>> for InputRef<'a> {
    fn from(values: &'a Vec<T>) -> Self {
        values.as_slice().into()
    }
}

impl<'a, T: TensorElement, const N: usize> From<&'a [T; N]> for InputRef<'a> {
    fn from(values: &'a [T; N]) -> Self {
        values.as_slice().into()
    }
}

#[derive(Debug)]
pub(super) struct InputEntry<'a> {
    pub(super) name: Option<Cow<'a, str>>,
    pub(super) data: InputRef<'a>,
}

/// A collection of session input tensors.
///
/// Use [`Inputs::push_positional`] to supply inputs in the session's input
/// order, or [`Inputs::push_named`] to bind each input by tensor name. All
/// entries in one `Inputs` value must use the same form.
#[derive(Debug, Default)]
pub struct Inputs<'a> {
    entries: Vec<InputEntry<'a>>,
}

impl<'a> Inputs<'a> {
    /// Creates an empty input collection.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Appends an input that will be matched by position.
    ///
    /// Positional inputs are matched to session inputs in MNN map order and
    /// must supply every session input exactly once.
    pub fn push_positional(&mut self, data: impl Into<InputRef<'a>>) -> &mut Self {
        self.entries.push(InputEntry {
            name: None,
            data: data.into(),
        });
        self
    }

    /// Appends an input bound to `name`.
    ///
    /// `name` may be a borrowed `&str` or an owned `String`; every session
    /// input must be named exactly once. Unknown and duplicate names are
    /// rejected when the session runs.
    pub fn push_named(
        &mut self,
        name: impl Into<Cow<'a, str>>,
        data: impl Into<InputRef<'a>>,
    ) -> &mut Self {
        self.entries.push(InputEntry {
            name: Some(name.into()),
            data: data.into(),
        });
        self
    }

    /// Returns the number of entries in this collection.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when this collection has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn entries(&self) -> &[InputEntry<'a>] {
        &self.entries
    }
}

/// An input resolved to its session input index.
#[derive(Debug)]
pub(super) struct ResolvedInput<'i, 'a> {
    pub(super) index: usize,
    pub(super) data: &'i InputRef<'a>,
}

/// Resolves positional or named inputs against the session's cached input
/// names, preserving entry order in the result.
pub(super) fn resolve_inputs<'i, 'a>(
    input_names: &[String],
    inputs: &'i Inputs<'a>,
) -> Result<Vec<ResolvedInput<'i, 'a>>> {
    let entries = inputs.entries();
    if entries.is_empty() {
        if input_names.is_empty() {
            return Ok(Vec::new());
        }
        return Err(Error::invalid_argument());
    }

    let all_positional = entries.iter().all(|entry| entry.name.is_none());
    let all_named = entries.iter().all(|entry| entry.name.is_some());
    if all_positional == all_named {
        // Either a mix of named and positional entries or an impossible state.
        return Err(Error::invalid_argument());
    }

    if all_positional {
        if entries.len() != input_names.len() {
            return Err(Error::invalid_argument());
        }
        return Ok(entries
            .iter()
            .enumerate()
            .map(|(index, entry)| ResolvedInput {
                index,
                data: &entry.data,
            })
            .collect());
    }

    if entries.len() != input_names.len() {
        return Err(Error::invalid_argument());
    }
    let mut seen = vec![false; input_names.len()];
    let mut resolved = Vec::with_capacity(entries.len());
    for entry in entries {
        let name = entry.name.as_deref().ok_or_else(Error::invalid_argument)?;
        let index = input_names
            .iter()
            .position(|candidate| candidate == name)
            .ok_or_else(Error::invalid_argument)?;
        if seen[index] {
            return Err(Error::invalid_argument());
        }
        seen[index] = true;
        resolved.push(ResolvedInput {
            index,
            data: &entry.data,
        });
    }
    if seen.iter().any(|&found| !found) {
        return Err(Error::invalid_argument());
    }
    Ok(resolved)
}

/// Validates input data against the session tensor metadata.
///
/// Returns the expected byte length of the input data.
pub(super) fn validate_input_data(info: &TensorInfo, data: &InputRef<'_>) -> Result<usize> {
    if data.dtype() != info.dtype() {
        return Err(Error::invalid_argument());
    }
    let elements = info
        .shape()
        .element_count()
        .ok_or_else(Error::invalid_argument)?;
    if elements != data.len() {
        return Err(Error::invalid_argument());
    }
    elements
        .checked_mul(info.dtype().size_in_bytes())
        .ok_or_else(Error::invalid_argument)
}

/// Builds session inputs from positional or named entries.
///
/// All entries in one invocation must use the same form:
///
/// ```
/// let pixels = [0.0_f32; 4];
/// let positional = mnnx::inputs![&pixels];
/// assert_eq!(positional.len(), 1);
///
/// let named = mnnx::inputs!["pixels" => &pixels];
/// assert_eq!(named.len(), 1);
/// ```
#[macro_export]
macro_rules! inputs {
    () => {
        $crate::Inputs::new()
    };
    ($($name:expr => $data:expr),+ $(,)?) => {{
        let mut inputs = $crate::Inputs::new();
        $( inputs.push_named($name, $data); )+
        inputs
    }};
    ($($data:expr),+ $(,)?) => {{
        let mut inputs = $crate::Inputs::new();
        $( inputs.push_positional($data); )+
        inputs
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;
    use crate::tensor::{DimensionType, Shape};

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn input_ref_conversions_preserve_dtype_and_len() {
        let slice: &[f32] = &[1.0, 2.0, 3.0];
        let array = [1_i32, 2];
        let vector = vec![true, false];

        let from_slice = InputRef::from(slice);
        assert_eq!(from_slice.dtype(), DType::Float32);
        assert_eq!(from_slice.len(), 3);
        assert!(!from_slice.is_empty());
        assert_eq!(from_slice.as_bytes().len(), 12);

        let from_array = InputRef::from(&array);
        assert_eq!(from_array.dtype(), DType::Int32);
        assert_eq!(from_array.len(), 2);

        let from_vec = InputRef::from(&vector);
        assert_eq!(from_vec.dtype(), DType::Bool);
        assert_eq!(from_vec.len(), 2);

        let empty: &[f32] = &[];
        let from_empty = InputRef::from(empty);
        assert!(from_empty.is_empty());
        assert_eq!(from_empty.len(), 0);
        assert!(from_empty.as_bytes().is_empty());
    }

    #[test]
    fn inputs_macro_collects_positional_entries() {
        let first = [1.0_f32, 2.0];
        let second = vec![3_i32, 4, 5];
        let inputs = crate::inputs![&first, &second];
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs.entries()[0].name, None);
        assert_eq!(inputs.entries()[0].data.dtype(), DType::Float32);
        assert_eq!(inputs.entries()[0].data.len(), 2);
        assert_eq!(inputs.entries()[1].name, None);
        assert_eq!(inputs.entries()[1].data.dtype(), DType::Int32);
        assert_eq!(inputs.entries()[1].data.len(), 3);

        let trailing = crate::inputs![&first,];
        assert_eq!(trailing.len(), 1);
    }

    #[test]
    fn inputs_macro_collects_named_entries_with_runtime_names() {
        let data = [1.0_f32; 3];
        let name = String::from("input");
        let inputs = crate::inputs![name => &data, "other" => data.as_slice(),];
        assert_eq!(inputs.len(), 2);
        assert_eq!(inputs.entries()[0].name.as_deref(), Some("input"));
        assert_eq!(inputs.entries()[1].name.as_deref(), Some("other"));
        assert_eq!(inputs.entries()[0].data.len(), 3);
    }

    #[test]
    fn inputs_macro_accepts_empty_and_manual_push_forms() {
        let empty = crate::inputs![];
        assert!(empty.is_empty());

        let mut manual = Inputs::new();
        manual.push_positional([1.0_f32, 2.0].as_slice());
        manual.push_positional([3.0_f32, 4.0].as_slice());
        assert_eq!(manual.len(), 2);

        let mut named = Inputs::new();
        let data = [1_u8, 2, 3];
        named.push_named("first", &data).push_named("second", &data);
        assert_eq!(named.len(), 2);
    }

    #[test]
    fn resolve_inputs_accepts_positional_exact_count_in_order() {
        let session_names = names(&["first", "second"]);
        let a = [1.0_f32];
        let b = [2.0_f32];
        let inputs = crate::inputs![&a, &b];
        let resolved = resolve_inputs(&session_names, &inputs).expect("positional inputs resolve");
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].index, 0);
        assert_eq!(resolved[0].data.dtype(), DType::Float32);
        assert_eq!(resolved[1].index, 1);
    }

    #[test]
    fn resolve_inputs_accepts_named_complete_set_in_entry_order() {
        let session_names = names(&["first", "second"]);
        let first = [1.0_f32];
        let second = [2_i32];
        let inputs = crate::inputs!["second" => &second, "first" => &first];
        let resolved = resolve_inputs(&session_names, &inputs).expect("named inputs resolve");
        assert_eq!(resolved.len(), 2);
        assert_eq!(resolved[0].index, 1);
        assert_eq!(resolved[1].index, 0);
    }

    #[test]
    fn resolve_inputs_accepts_empty_for_inputless_sessions() {
        let inputs = crate::inputs![];
        assert!(resolve_inputs(&[], &inputs).unwrap().is_empty());
    }

    #[test]
    fn resolve_inputs_rejects_mixed_named_and_positional() {
        let session_names = names(&["first", "second"]);
        let data = [1.0_f32];
        let mut inputs = Inputs::new();
        inputs.push_positional(&data);
        inputs.push_named("second", &data);
        let error = resolve_inputs(&session_names, &inputs).expect_err("mixed inputs must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn resolve_inputs_rejects_duplicate_unknown_and_missing_names() {
        let session_names = names(&["first", "second"]);
        let data = [1.0_f32];

        let duplicate = crate::inputs!["first" => &data, "first" => &data];
        assert_eq!(
            resolve_inputs(&session_names, &duplicate)
                .expect_err("duplicate name")
                .kind(),
            ErrorKind::InvalidArgument
        );

        let unknown = crate::inputs!["first" => &data, "missing" => &data];
        assert_eq!(
            resolve_inputs(&session_names, &unknown)
                .expect_err("unknown name")
                .kind(),
            ErrorKind::InvalidArgument
        );

        let missing = crate::inputs!["first" => &data];
        assert_eq!(
            resolve_inputs(&session_names, &missing)
                .expect_err("missing input")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn resolve_inputs_rejects_wrong_positional_counts_and_empty_for_nonempty() {
        let session_names = names(&["first", "second"]);
        let data = [1.0_f32];

        let too_few = crate::inputs![&data];
        assert_eq!(
            resolve_inputs(&session_names, &too_few)
                .expect_err("too few positional inputs")
                .kind(),
            ErrorKind::InvalidArgument
        );

        let too_many = crate::inputs![&data, &data, &data];
        assert_eq!(
            resolve_inputs(&names(&["first"]), &too_many)
                .expect_err("too many positional inputs")
                .kind(),
            ErrorKind::InvalidArgument
        );

        let empty = crate::inputs![];
        assert_eq!(
            resolve_inputs(&session_names, &empty)
                .expect_err("empty inputs for non-empty model")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn validate_input_data_matches_dtype_and_element_count() {
        let info = TensorInfo::new(
            "pixels",
            Shape::from([2, 2]),
            DType::Float32,
            DimensionType::Nchw,
        );
        let good = [1.0_f32, 2.0, 3.0, 4.0];
        assert_eq!(
            validate_input_data(&info, &InputRef::from(&good)).expect("matching input"),
            16
        );

        let wrong_dtype = [1_i32, 2, 3, 4];
        assert_eq!(
            validate_input_data(&info, &InputRef::from(&wrong_dtype))
                .expect_err("dtype mismatch")
                .kind(),
            ErrorKind::InvalidArgument
        );

        let wrong_len = [1.0_f32, 2.0, 3.0];
        assert_eq!(
            validate_input_data(&info, &InputRef::from(&wrong_len))
                .expect_err("length mismatch")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn validate_input_data_rejects_dynamic_shapes() {
        let info = TensorInfo::new(
            "dynamic",
            Shape::from([1, 3, -1]),
            DType::Float32,
            DimensionType::Nchw,
        );
        let data = [0.0_f32; 3];
        assert_eq!(
            validate_input_data(&info, &InputRef::from(&data))
                .expect_err("dynamic shape")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
}
