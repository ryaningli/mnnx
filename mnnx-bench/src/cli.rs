//! Command-line arguments and their validation for `mnnx-bench`.

use std::collections::HashSet;
use std::path::PathBuf;

use clap::{Parser, ValueEnum};

use mnnx::{Backend, Memory, Power, Precision};

use crate::{AppResult, CliError};

/// Execution backend selected on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum BackendArg {
    #[value(name = "cpu")]
    Cpu,
    #[value(name = "auto")]
    Auto,
    #[value(name = "metal")]
    Metal,
    #[value(name = "cuda")]
    Cuda,
    #[value(name = "opencl")]
    OpenCl,
    #[value(name = "opengl")]
    OpenGl,
    #[value(name = "vulkan")]
    Vulkan,
    #[value(name = "nn")]
    Nn,
    #[value(name = "hexagon")]
    Hexagon,
    #[value(name = "cpu-extension")]
    CpuExtension,
    #[value(name = "musa")]
    Musa,
    #[value(name = "qnn")]
    Qnn,
}

impl BackendArg {
    pub(crate) fn to_mnnx(self) -> Backend {
        match self {
            Self::Cpu => Backend::Cpu,
            Self::Auto => Backend::Auto,
            Self::Metal => Backend::Metal,
            Self::Cuda => Backend::Cuda,
            Self::OpenCl => Backend::OpenCl,
            Self::OpenGl => Backend::OpenGl,
            Self::Vulkan => Backend::Vulkan,
            Self::Nn => Backend::Nn,
            Self::Hexagon => Backend::Hexagon,
            Self::CpuExtension => Backend::CpuExtension,
            Self::Musa => Backend::Musa,
            Self::Qnn => Backend::Qnn,
        }
    }
}

/// Numerical precision selected on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum PrecisionArg {
    Normal,
    High,
    Low,
    #[value(name = "low-bf16")]
    LowBf16,
}

impl PrecisionArg {
    pub(crate) fn to_mnnx(self) -> Precision {
        match self {
            Self::Normal => Precision::Normal,
            Self::High => Precision::High,
            Self::Low => Precision::Low,
            Self::LowBf16 => Precision::LowBf16,
        }
    }
}

/// Memory mode selected on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum MemoryArg {
    Normal,
    High,
    Low,
}

impl MemoryArg {
    pub(crate) fn to_mnnx(self) -> Memory {
        match self {
            Self::Normal => Memory::Normal,
            Self::High => Memory::High,
            Self::Low => Memory::Low,
        }
    }
}

/// Power mode selected on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum PowerArg {
    Normal,
    High,
    Low,
}

impl PowerArg {
    pub(crate) fn to_mnnx(self) -> Power {
        match self {
            Self::Normal => Power::Normal,
            Self::High => Power::High,
            Self::Low => Power::Low,
        }
    }
}

/// Deterministic input value pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum InputPatternArg {
    Ramp,
    Zeros,
    Random,
}

/// Command-line arguments for `mnnx-bench`.
#[derive(Debug, Parser)]
#[command(
    name = "mnnx-bench",
    about = "Benchmark a weighted MNN model through the mnnx safe API"
)]
pub(crate) struct Args {
    /// Path to a weighted `.mnn` model.
    #[arg(long)]
    pub(crate) model: PathBuf,

    /// Number of timed inference iterations.
    #[arg(long = "loops", visible_alias = "loop", default_value_t = 20)]
    pub(crate) loops: u32,

    /// Number of untimed warmup iterations.
    #[arg(long, default_value_t = 5)]
    pub(crate) warmup: u32,

    /// Execution backend.
    #[arg(long, value_enum, default_value_t = BackendArg::Cpu)]
    pub(crate) backend: BackendArg,

    /// Number of worker threads.
    #[arg(long, default_value_t = 4)]
    pub(crate) threads: usize,

    /// Backend precision mode.
    #[arg(long, value_enum, default_value_t = PrecisionArg::Normal)]
    pub(crate) precision: PrecisionArg,

    /// Backend memory mode.
    #[arg(long, value_enum, default_value_t = MemoryArg::Normal)]
    pub(crate) memory: MemoryArg,

    /// Backend power mode.
    #[arg(long, value_enum, default_value_t = PowerArg::Normal)]
    pub(crate) power: PowerArg,

    /// Resize an input before running: `NAME:D0,D1,...` (repeatable).
    #[arg(long = "input-shape", value_name = "NAME:DIMS")]
    pub(crate) input_shapes: Vec<String>,

    /// Deterministic input value pattern.
    #[arg(long, value_enum, default_value_t = InputPatternArg::Ramp)]
    pub(crate) input_pattern: InputPatternArg,

    /// Seed used by `--input-pattern random`.
    #[arg(long, default_value_t = 1)]
    pub(crate) random_seed: u64,

    /// Write the generated input tensor as whitespace-separated text for
    /// `MNNV2Basic`'s `input_0.txt` (single-input models only).
    #[arg(long, value_name = "FILE")]
    pub(crate) dump_input: Option<PathBuf>,

    /// Output tensor to map during each run (repeatable; default all).
    #[arg(long = "output", value_name = "NAME")]
    pub(crate) outputs: Vec<String>,

    /// Keep the model alive after session creation instead of MNN benchmark's
    /// release mode and model release.
    #[arg(long)]
    pub(crate) keep_model: bool,

    /// Write selected outputs as text files under this directory using the
    /// `MNNV2Basic` layout (`output.txt` and `output/<name>.txt`).
    #[arg(long, value_name = "DIR")]
    pub(crate) dump_output: Option<PathBuf>,

    /// Compare selected outputs against text dumps under this directory.
    #[arg(long, value_name = "DIR")]
    pub(crate) reference_output: Option<PathBuf>,

    /// Absolute tolerance for floating-point output comparison.
    #[arg(long, default_value_t = 1e-5)]
    pub(crate) atol: f64,

    /// Relative tolerance for floating-point output comparison.
    #[arg(long, default_value_t = 1e-4)]
    pub(crate) rtol: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct InputShapeOverride {
    pub(crate) name: String,
    pub(crate) dims: Vec<i32>,
}

pub(crate) fn validate_args(args: &Args) -> AppResult<()> {
    if args.threads == 0 {
        return Err(CliError::new("--threads must be positive"));
    }
    if args.loops == 0 {
        return Err(CliError::new("--loops must be positive"));
    }
    if !args.atol.is_finite() || args.atol < 0.0 {
        return Err(CliError::new("--atol must be a finite non-negative number"));
    }
    if !args.rtol.is_finite() || args.rtol < 0.0 {
        return Err(CliError::new("--rtol must be a finite non-negative number"));
    }
    Ok(())
}

pub(crate) fn parse_input_shapes(specs: &[String]) -> AppResult<Vec<InputShapeOverride>> {
    let mut overrides = Vec::with_capacity(specs.len());
    let mut seen = HashSet::new();
    for spec in specs {
        let (name, dims_text) = spec.split_once(':').ok_or_else(|| {
            CliError::new(format!(
                "invalid --input-shape '{spec}': expected NAME:D0,D1,..."
            ))
        })?;
        let name = name.trim();
        if name.is_empty() {
            return Err(CliError::new(format!(
                "invalid --input-shape '{spec}': input name is empty"
            )));
        }
        if !seen.insert(name.to_owned()) {
            return Err(CliError::new(format!(
                "duplicate --input-shape entry for input '{name}'"
            )));
        }
        if dims_text.trim().is_empty() {
            return Err(CliError::new(format!(
                "invalid --input-shape '{spec}': dimensions are empty"
            )));
        }
        let mut dims = Vec::new();
        for token in dims_text.split(',') {
            let token = token.trim();
            let dim: i32 = token.parse().map_err(|_| {
                CliError::new(format!(
                    "invalid --input-shape '{spec}': '{token}' is not an i32 dimension"
                ))
            })?;
            if dim <= 0 {
                return Err(CliError::new(format!(
                    "invalid --input-shape '{spec}': dimension {dim} must be positive"
                )));
            }
            dims.push(dim);
        }
        overrides.push(InputShapeOverride {
            name: name.to_owned(),
            dims,
        });
    }
    Ok(overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_arguments() {
        let args = Args::parse_from(["mnnx-bench", "--model", "model.mnn"]);
        validate_args(&args).expect("defaults are valid");

        let invalid = Args::parse_from(["mnnx-bench", "--model", "model.mnn", "--threads", "0"]);
        assert!(validate_args(&invalid).is_err());

        let invalid = Args::parse_from(["mnnx-bench", "--model", "model.mnn", "--loops", "0"]);
        assert!(validate_args(&invalid).is_err());

        let invalid = Args::parse_from(["mnnx-bench", "--model", "model.mnn", "--atol=-1"]);
        assert!(validate_args(&invalid).is_err());

        let invalid = Args::parse_from(["mnnx-bench", "--model", "model.mnn", "--rtol=NaN"]);
        assert!(validate_args(&invalid).is_err());
    }

    #[test]
    fn parses_input_shape_overrides() {
        let parsed = parse_input_shapes(&["images:1,3,224,224".to_owned()]).expect("shape");
        assert_eq!(
            parsed,
            vec![InputShapeOverride {
                name: "images".to_owned(),
                dims: vec![1, 3, 224, 224],
            }]
        );

        for invalid in [
            "images",
            ":1,2",
            "images:",
            "images:1,0",
            "images:1,-1",
            "images:1,x",
        ] {
            assert!(
                parse_input_shapes(&[invalid.to_owned()]).is_err(),
                "invalid shape '{invalid}' must fail"
            );
        }
        assert!(
            parse_input_shapes(&["x:1,2".to_owned(), "x:3,4".to_owned()]).is_err(),
            "duplicate input names must fail"
        );
    }
}
