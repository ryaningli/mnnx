//! Text output dumping for `mnnx-bench` and native tool comparison.

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use mnnx::TensorInfo;

use crate::inputs::InputBuffer;
use crate::outputs::{OutputData, OutputValues};
use crate::{AppResult, CliError};

pub(crate) fn dump_outputs(
    dir: &Path,
    outputs: &[OutputData],
    model_first_output: Option<&str>,
) -> AppResult<()> {
    let output_dir = dir.join("output");
    fs::create_dir_all(&output_dir).map_err(|error| {
        CliError::new(format!(
            "failed to create output directory '{}': {error}",
            output_dir.display()
        ))
    })?;
    let mut names = HashSet::new();
    for output in outputs {
        let safe_name = safe_output_name(&output.name);
        if !names.insert(safe_name.clone()) {
            return Err(CliError::new(format!(
                "output names collide after filename sanitization: '{}'",
                output.name
            )));
        }
        let path = output_dir.join(format!("{safe_name}.txt"));
        write_output_text(&path, output)?;
        if model_first_output == Some(output.name.as_str()) {
            write_output_text(&dir.join("output.txt"), output)?;
        }
    }
    Ok(())
}

pub(crate) fn dump_input(
    path: &Path,
    buffers: &[InputBuffer],
    infos: &[TensorInfo],
) -> AppResult<()> {
    if buffers.len() != 1 {
        return Err(CliError::new(format!(
            "--dump-input supports single-input models; model has {} inputs",
            buffers.len()
        )));
    }
    let width = last_dim_width(&infos[0]);
    match &buffers[0] {
        InputBuffer::Bool(values) => write_bool_file(path, values, width),
        InputBuffer::Int8(values) => write_text_file(path, values, width),
        InputBuffer::UInt8(values) => write_text_file(path, values, width),
        InputBuffer::Int16(values) => write_text_file(path, values, width),
        InputBuffer::UInt16(values) => write_text_file(path, values, width),
        InputBuffer::Int32(values) => write_text_file(path, values, width),
        InputBuffer::UInt32(values) => write_text_file(path, values, width),
        InputBuffer::Int64(values) => write_text_file(path, values, width),
        InputBuffer::UInt64(values) => write_text_file(path, values, width),
        InputBuffer::Float32(values) => write_text_file(path, values, width),
        InputBuffer::Float64(values) => write_text_file(path, values, width),
    }
}

pub(crate) fn safe_output_name(name: &str) -> String {
    let mut sanitized: String = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        sanitized = "output".to_owned();
    }
    if sanitized.len() > 120 {
        // The string contains only ASCII characters, so this cutoff is a
        // character boundary.
        sanitized.truncate(120);
    }
    sanitized
}

fn last_dim_width(info: &TensorInfo) -> usize {
    info.shape()
        .dims()
        .last()
        .copied()
        .filter(|&dim| dim > 0)
        .map_or(1, |dim| dim as usize)
}

fn write_output_text(path: &Path, output: &OutputData) -> AppResult<()> {
    let width = output
        .shape
        .dims()
        .last()
        .copied()
        .filter(|&dim| dim > 0)
        .map_or(1, |dim| dim as usize);
    match &output.values {
        OutputValues::Float32(values) => write_text_file(path, values, width),
        OutputValues::Float64(values) => write_text_file(path, values, width),
        OutputValues::Signed(values) => write_text_file(path, values, width),
        OutputValues::Unsigned(values) => write_text_file(path, values, width),
        OutputValues::Bool(values) => write_bool_file(path, values, width),
    }
}

fn write_bool_file(path: &Path, values: &[bool], width: usize) -> AppResult<()> {
    let file = File::create(path).map_err(|error| {
        CliError::new(format!(
            "failed to create text file '{}': {error}",
            path.display()
        ))
    })?;
    let mut writer = BufWriter::new(file);
    write_bool_values(&mut writer, values, width)
        .map_err(|error| CliError::new(format!("failed to write '{}': {error}", path.display())))?;
    writer
        .flush()
        .map_err(|error| CliError::new(format!("failed to flush '{}': {error}", path.display())))
}

fn write_bool_values<W: Write>(writer: &mut W, values: &[bool], width: usize) -> AppResult<()> {
    for (index, value) in values.iter().enumerate() {
        writer
            .write_all(if *value { b"1" } else { b"0" })
            .map_err(|error| CliError::new(format!("failed to format values: {error}")))?;
        if (index + 1) % width == 0 || index + 1 == values.len() {
            writeln!(writer)
                .map_err(|error| CliError::new(format!("failed to format values: {error}")))?;
        } else {
            writer
                .write_all(b"\t")
                .map_err(|error| CliError::new(format!("failed to format values: {error}")))?;
        }
    }
    Ok(())
}

fn write_text_file<T: fmt::Display>(path: &Path, values: &[T], width: usize) -> AppResult<()> {
    let file = File::create(path).map_err(|error| {
        CliError::new(format!(
            "failed to create text file '{}': {error}",
            path.display()
        ))
    })?;
    let mut writer = BufWriter::new(file);
    write_values(&mut writer, values, width)
        .map_err(|error| CliError::new(format!("failed to write '{}': {error}", path.display())))?;
    writer
        .flush()
        .map_err(|error| CliError::new(format!("failed to flush '{}': {error}", path.display())))
}

fn write_values<W: Write, T: fmt::Display>(
    writer: &mut W,
    values: &[T],
    width: usize,
) -> AppResult<()> {
    for (index, value) in values.iter().enumerate() {
        write!(writer, "{value}")
            .map_err(|error| CliError::new(format!("failed to format values: {error}")))?;
        if (index + 1) % width == 0 || index + 1 == values.len() {
            writeln!(writer)
                .map_err(|error| CliError::new(format!("failed to format values: {error}")))?;
        } else {
            writer
                .write_all(b"\t")
                .map_err(|error| CliError::new(format!("failed to format values: {error}")))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_output_names_for_filesystem_use() {
        assert_eq!(safe_output_name("predictions"), "predictions");
        assert_eq!(safe_output_name("../a/b"), ".._a_b");
        assert_eq!(safe_output_name(""), "output");
        assert_eq!(safe_output_name(".."), "output");
        let long = "a".repeat(200);
        assert_eq!(safe_output_name(&long).len(), 120);
    }

    #[test]
    fn formats_output_text_in_rows() {
        let mut buffer = Vec::new();
        write_values(&mut buffer, &[1.0_f32, 2.0, 3.0, 4.0], 2).expect("write");
        assert_eq!(String::from_utf8(buffer).expect("utf8"), "1\t2\n3\t4\n");

        let mut buffer = Vec::new();
        write_values(&mut buffer, &[1, 2, 3], 2).expect("write");
        assert_eq!(String::from_utf8(buffer).expect("utf8"), "1\t2\n3\n");
    }

    #[test]
    fn formats_boolean_values_as_numeric_text() {
        let mut buffer = Vec::new();
        write_bool_values(&mut buffer, &[true, false, true], 2).expect("write");
        assert_eq!(String::from_utf8(buffer).expect("utf8"), "1\t0\n1\n");
    }
}
