//! Output extraction and numerical comparison for `mnnx-bench`.

use std::fs;
use std::path::{Path, PathBuf};

use mnnx::{DType, Outputs, Shape, TensorInfo};

use crate::textio::safe_output_name;
use crate::{AppResult, CliError};

/// Output values kept for dumping and reference comparison.
#[derive(Debug)]
pub(crate) enum OutputValues {
    Float32(Vec<f32>),
    Float64(Vec<f64>),
    Signed(Vec<i64>),
    Unsigned(Vec<u64>),
    Bool(Vec<bool>),
}

impl OutputValues {
    fn len(&self) -> usize {
        match self {
            Self::Float32(values) => values.len(),
            Self::Float64(values) => values.len(),
            Self::Signed(values) => values.len(),
            Self::Unsigned(values) => values.len(),
            Self::Bool(values) => values.len(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct OutputData {
    pub(crate) name: String,
    pub(crate) shape: Shape,
    pub(crate) values: OutputValues,
}

pub(crate) fn extract_output(
    outputs: &Outputs<'_>,
    index: usize,
    info: &TensorInfo,
) -> AppResult<OutputData> {
    let context = |error: mnnx::Error| {
        CliError::new(format!(
            "failed to extract output '{}': {error}",
            info.name()
        ))
    };
    let values = match info.dtype() {
        DType::Float32 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<f32>(index)
                .map_err(context)?;
            OutputValues::Float32(values)
        }
        DType::Float64 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<f64>(index)
                .map_err(context)?;
            OutputValues::Float64(values)
        }
        DType::Int8 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<i8>(index)
                .map_err(context)?;
            OutputValues::Signed(values.into_iter().map(i64::from).collect())
        }
        DType::Int16 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<i16>(index)
                .map_err(context)?;
            OutputValues::Signed(values.into_iter().map(i64::from).collect())
        }
        DType::Int32 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<i32>(index)
                .map_err(context)?;
            OutputValues::Signed(values.into_iter().map(i64::from).collect())
        }
        DType::Int64 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<i64>(index)
                .map_err(context)?;
            OutputValues::Signed(values)
        }
        DType::UInt8 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<u8>(index)
                .map_err(context)?;
            OutputValues::Unsigned(values.into_iter().map(u64::from).collect())
        }
        DType::UInt16 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<u16>(index)
                .map_err(context)?;
            OutputValues::Unsigned(values.into_iter().map(u64::from).collect())
        }
        DType::UInt32 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<u32>(index)
                .map_err(context)?;
            OutputValues::Unsigned(values.into_iter().map(u64::from).collect())
        }
        DType::UInt64 => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<u64>(index)
                .map_err(context)?;
            OutputValues::Unsigned(values)
        }
        DType::Bool => {
            let (_, values) = outputs
                .try_extract_tensor_owned_at::<bool>(index)
                .map_err(context)?;
            OutputValues::Bool(values)
        }
        other => {
            return Err(CliError::new(format!(
                "output '{}' has dtype {other:?}, which this benchmark cannot dump or compare",
                info.name()
            )));
        }
    };
    Ok(OutputData {
        name: info.name().to_owned(),
        shape: info.shape().clone(),
        values,
    })
}

#[derive(Debug)]
pub(crate) struct OutputComparison {
    pub(crate) position: usize,
    pub(crate) name: String,
    pub(crate) elements: usize,
    pub(crate) mismatches: usize,
    pub(crate) max_abs: f64,
    pub(crate) max_rel: f64,
}

pub(crate) fn compare_outputs(
    reference_dir: &Path,
    outputs: &[OutputData],
    model_first_output: Option<&str>,
    atol: f64,
    rtol: f64,
) -> AppResult<Vec<OutputComparison>> {
    let mut resolved = Vec::with_capacity(outputs.len());
    let mut seen = std::collections::HashMap::new();
    for output in outputs {
        let path = resolve_reference_path(reference_dir, output, model_first_output)?;
        if let Some(previous) = seen.insert(path.clone(), output.name.clone()) {
            return Err(CliError::new(format!(
                "outputs '{}' and '{}' resolve to the same reference file '{}'",
                previous,
                output.name,
                path.display()
            )));
        }
        resolved.push(path);
    }
    let mut reports = Vec::with_capacity(outputs.len());
    for (position, (output, path)) in outputs.iter().zip(&resolved).enumerate() {
        let text = fs::read_to_string(path).map_err(|error| {
            CliError::new(format!(
                "failed to read reference output '{}': {error}",
                path.display()
            ))
        })?;
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let stats = output
            .values
            .compare_tokens(&tokens, atol, rtol)
            .map_err(|error| {
                CliError::new(format!(
                    "failed to compare output '{}' against '{}': {error}",
                    output.name,
                    path.display()
                ))
            })?;
        reports.push(OutputComparison {
            position,
            name: output.name.clone(),
            elements: tokens.len(),
            mismatches: stats.mismatches,
            max_abs: stats.max_abs,
            max_rel: stats.max_rel,
        });
    }
    Ok(reports)
}

fn resolve_reference_path(
    reference_dir: &Path,
    output: &OutputData,
    model_first_output: Option<&str>,
) -> AppResult<PathBuf> {
    let output_dir = reference_dir.join("output");
    if let Some(relative) = safe_reference_relative_path(&output.name) {
        let raw = output_dir.join(format!("{}.txt", relative.display()));
        if raw.is_file() {
            return Ok(raw);
        }
    }
    let safe_name = safe_output_name(&output.name);
    let named = output_dir.join(format!("{safe_name}.txt"));
    if named.is_file() {
        return Ok(named);
    }
    if model_first_output == Some(output.name.as_str()) {
        let default_file = reference_dir.join("output.txt");
        if default_file.is_file() {
            return Ok(default_file);
        }
    }
    Err(CliError::new(format!(
        "reference output for '{}' not found at '{}'",
        output.name,
        named.display()
    )))
}

fn safe_reference_relative_path(name: &str) -> Option<PathBuf> {
    if name.is_empty() || name.contains('\0') {
        return None;
    }
    let mut relative = PathBuf::new();
    let mut has_normal = false;
    for component in Path::new(name).components() {
        match component {
            std::path::Component::Normal(part) => {
                relative.push(part);
                has_normal = true;
            }
            _ => return None,
        }
    }
    has_normal.then_some(relative)
}

#[derive(Debug, Default)]
struct ComparisonStats {
    mismatches: usize,
    max_abs: f64,
    max_rel: f64,
}

impl OutputValues {
    fn compare_tokens(&self, tokens: &[&str], atol: f64, rtol: f64) -> AppResult<ComparisonStats> {
        if tokens.len() != self.len() {
            return Err(CliError::new(format!(
                "reference has {} values, actual output has {}",
                tokens.len(),
                self.len()
            )));
        }
        match self {
            Self::Float32(values) => compare_floats(values, tokens, atol, rtol),
            Self::Float64(values) => compare_floats(values, tokens, atol, rtol),
            Self::Signed(values) => compare_signed(values, tokens),
            Self::Unsigned(values) => compare_unsigned(values, tokens),
            Self::Bool(values) => compare_bools(values, tokens),
        }
    }
}

trait FloatSample: Copy {
    fn to_f64(self) -> f64;
    fn parse(token: &str) -> Option<Self>;
}

impl FloatSample for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    fn parse(token: &str) -> Option<Self> {
        token.parse::<f32>().ok()
    }
}

impl FloatSample for f64 {
    fn to_f64(self) -> f64 {
        self
    }

    fn parse(token: &str) -> Option<Self> {
        token.parse::<f64>().ok()
    }
}

fn compare_floats<T: FloatSample>(
    values: &[T],
    tokens: &[&str],
    atol: f64,
    rtol: f64,
) -> AppResult<ComparisonStats> {
    let mut stats = ComparisonStats::default();
    for (index, (value, token)) in values.iter().zip(tokens).enumerate() {
        let reference = T::parse(token).ok_or_else(|| {
            CliError::new(format!(
                "reference value at index {index} is not a valid float: '{token}'"
            ))
        })?;
        let actual = value.to_f64();
        let expected = reference.to_f64();
        let exact = actual == expected;
        let finite = actual.is_finite() && expected.is_finite();
        let diff = if exact {
            0.0
        } else {
            (actual - expected).abs()
        };
        let rel = if exact {
            0.0
        } else if finite && expected != 0.0 {
            diff / expected.abs()
        } else if finite {
            diff
        } else {
            f64::INFINITY
        };
        let within = exact || (finite && diff <= atol + rtol * expected.abs());
        if !within {
            stats.mismatches += 1;
        }
        if finite {
            stats.max_abs = stats.max_abs.max(diff);
            stats.max_rel = stats.max_rel.max(rel);
        } else if !exact {
            stats.max_abs = f64::INFINITY;
            stats.max_rel = f64::INFINITY;
        }
    }
    Ok(stats)
}

fn compare_signed(values: &[i64], tokens: &[&str]) -> AppResult<ComparisonStats> {
    let mut stats = ComparisonStats::default();
    for (index, (value, token)) in values.iter().zip(tokens).enumerate() {
        let reference: i64 = token.parse().map_err(|_| {
            CliError::new(format!(
                "reference value at index {index} is not a valid i64: '{token}'"
            ))
        })?;
        if *value != reference {
            stats.mismatches += 1;
            let diff = (*value as i128 - reference as i128).unsigned_abs() as f64;
            stats.max_abs = stats.max_abs.max(diff);
            let rel = if reference == 0 {
                diff
            } else {
                diff / (reference as f64).abs()
            };
            stats.max_rel = stats.max_rel.max(rel);
        }
    }
    Ok(stats)
}

fn compare_unsigned(values: &[u64], tokens: &[&str]) -> AppResult<ComparisonStats> {
    let mut stats = ComparisonStats::default();
    for (index, (value, token)) in values.iter().zip(tokens).enumerate() {
        let reference: u64 = token.parse().map_err(|_| {
            CliError::new(format!(
                "reference value at index {index} is not a valid u64: '{token}'"
            ))
        })?;
        if *value != reference {
            stats.mismatches += 1;
            let diff = value.abs_diff(reference) as f64;
            stats.max_abs = stats.max_abs.max(diff);
            let rel = if reference == 0 {
                diff
            } else {
                diff / reference as f64
            };
            stats.max_rel = stats.max_rel.max(rel);
        }
    }
    Ok(stats)
}

fn compare_bools(values: &[bool], tokens: &[&str]) -> AppResult<ComparisonStats> {
    let mut stats = ComparisonStats::default();
    for (index, (value, token)) in values.iter().zip(tokens).enumerate() {
        let reference = match *token {
            "1" | "true" => true,
            "0" | "false" => false,
            other => {
                return Err(CliError::new(format!(
                    "reference value at index {index} is not a valid bool: '{other}'"
                )));
            }
        };
        if *value != reference {
            stats.mismatches += 1;
            stats.max_abs = stats.max_abs.max(1.0);
            stats.max_rel = stats.max_rel.max(1.0);
        }
    }
    Ok(stats)
}

pub(crate) fn format_diff(value: f64) -> String {
    if value == 0.0 {
        "0".to_owned()
    } else {
        format!("{value:.6e}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_output_values_with_tolerance() {
        let output = OutputValues::Float32(vec![1.0, 2.0, -3.5]);
        let ok = output
            .compare_tokens(&["1", "2.000001", "-3.5"], 1e-5, 1e-4)
            .expect("comparison");
        assert_eq!(ok.mismatches, 0);

        let failed = output
            .compare_tokens(&["1", "2.1", "-3.5"], 1e-5, 1e-4)
            .expect("comparison");
        assert_eq!(failed.mismatches, 1);
        assert!(failed.max_abs > 0.09);

        assert!(output.compare_tokens(&["1", "2"], 1e-5, 1e-4).is_err());
        assert!(
            output
                .compare_tokens(&["1", "2", "bad"], 1e-5, 1e-4)
                .is_err()
        );

        let signed = OutputValues::Signed(vec![-1, 2]);
        assert_eq!(
            signed
                .compare_tokens(&["-1", "2"], 0.0, 0.0)
                .expect("signed")
                .mismatches,
            0
        );
        assert_eq!(
            signed
                .compare_tokens(&["-1", "3"], 0.0, 0.0)
                .expect("signed")
                .mismatches,
            1
        );

        let unsigned = OutputValues::Unsigned(vec![1, u64::MAX]);
        assert_eq!(
            unsigned
                .compare_tokens(&["1", "18446744073709551615"], 0.0, 0.0)
                .expect("unsigned")
                .mismatches,
            0
        );

        let bools = OutputValues::Bool(vec![true, false]);
        assert_eq!(
            bools
                .compare_tokens(&["1", "false"], 0.0, 0.0)
                .expect("bool")
                .mismatches,
            0
        );
    }

    #[test]
    fn formats_diff_values() {
        assert_eq!(format_diff(0.0), "0");
        assert_eq!(format_diff(f64::INFINITY), "inf");
        assert!(format_diff(1e-9).contains('e'));
    }

    #[test]
    fn reference_paths_reject_traversal_and_keep_relative_names() {
        assert_eq!(safe_reference_relative_path(""), None);
        assert_eq!(safe_reference_relative_path("../secret"), None);
        assert_eq!(safe_reference_relative_path("/absolute/name"), None);
        assert_eq!(
            safe_reference_relative_path("MobileNetV2/Predictions/Reshape_1"),
            Some(PathBuf::from("MobileNetV2/Predictions/Reshape_1"))
        );
        assert_eq!(
            safe_reference_relative_path("plain"),
            Some(PathBuf::from("plain"))
        );
    }
}
