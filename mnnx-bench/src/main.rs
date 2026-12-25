//! Core inference benchmark and numerical comparison tool for `mnnx`.
//!
//! Loads a weighted `.mnn` model, prepares deterministic inputs, runs warmup
//! plus timed iterations through the public safe API, and reports wall-clock
//! latency statistics. Optional input/output dumps and reference comparison
//! validate numerical parity with MNN's native tools.
//!
//! Run with `cargo run --release -p mnnx-bench -- --help`.

#![forbid(unsafe_code)]

mod cli;
mod inputs;
mod outputs;
mod stats;
mod textio;

use std::fmt;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;

use mnnx::{
    Inputs, Interpreter, InterpreterOptions, RunOptions, Session, SessionConfig, SessionMode,
    TensorInfo,
};

use cli::{Args, InputShapeOverride, parse_input_shapes, validate_args};
use inputs::{InputBuffer, build_input_buffers};
use outputs::{OutputData, compare_outputs, extract_output, format_diff};
use stats::compute_stats;
use textio::{dump_input, dump_outputs};

type AppResult<T> = Result<T, CliError>;

/// Tool-local error that prints its message without extra quotes.
#[derive(Debug)]
struct CliError(String);

impl CliError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for CliError {}

fn main() -> ExitCode {
    let args = Args::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> AppResult<()> {
    validate_args(args)?;
    let overrides = parse_input_shapes(&args.input_shapes)?;

    if let (Some(dump), Some(reference)) = (&args.dump_output, &args.reference_output) {
        if same_existing_directory(dump, reference) {
            return Err(CliError::new(
                "--dump-output and --reference-output must not point to the same directory",
            ));
        }
    }

    let mut interpreter_options = InterpreterOptions::new();
    if !args.keep_model {
        interpreter_options = interpreter_options.with_mode(SessionMode::Release);
    }
    let interpreter = Interpreter::from_file_with_options(&args.model, &interpreter_options)
        .map_err(|error| {
            CliError::new(format!(
                "failed to load model '{}': {error}",
                args.model.display()
            ))
        })?;

    let config = SessionConfig::new()
        .with_backend(args.backend.to_mnnx())
        .with_threads(args.threads)
        .with_precision(args.precision.to_mnnx())
        .with_memory(args.memory.to_mnnx())
        .with_power(args.power.to_mnnx());
    let mut session = interpreter
        .create_session(&config)
        .map_err(|error| CliError::new(format!("failed to create session: {error}")))?;

    apply_input_shapes(&mut session, &overrides)?;
    let input_infos = session
        .input_infos()
        .map_err(|error| CliError::new(format!("failed to query input metadata: {error}")))?;
    let model_first_output = session.output_names().first().cloned();
    let selected_outputs = select_outputs(&session, &args.outputs)?;
    let run_options = if args.outputs.is_empty() {
        RunOptions::new()
    } else {
        RunOptions::new().with_outputs(selected_outputs.clone())
    };
    let selected_output_infos = selected_outputs
        .iter()
        .map(|name| {
            session.output_info(name).map_err(|error| {
                CliError::new(format!("failed to query output '{name}' metadata: {error}"))
            })
        })
        .collect::<AppResult<Vec<_>>>()?;
    let input_buffers = build_input_buffers(&input_infos, args.input_pattern, args.random_seed)?;
    if let Some(path) = &args.dump_input {
        dump_input(path, &input_buffers, &input_infos)?;
        println!("dumped input to {}", path.display());
    }

    print_setup(args, &session, &input_infos, &selected_output_infos)?;

    if !args.keep_model {
        interpreter.release_model().map_err(|error| {
            CliError::new(format!(
                "failed to release model after session creation: {error}"
            ))
        })?;
    }

    for iteration in 0..args.warmup {
        run_once(&mut session, &input_buffers, &run_options).map_err(|error| {
            CliError::new(format!("warmup iteration {iteration} failed: {error}"))
        })?;
    }

    let mut samples = Vec::with_capacity(args.loops as usize);
    for iteration in 0..args.loops {
        samples.push(
            timed_run(&mut session, &input_buffers, &run_options).map_err(|error| {
                CliError::new(format!("benchmark iteration {iteration} failed: {error}"))
            })?,
        );
    }
    let stats = compute_stats(&samples)?;
    println!(
        "results: min={:.3} ms  median={:.3} ms  avg={:.3} ms  max={:.3} ms",
        stats.min_ms, stats.median_ms, stats.avg_ms, stats.max_ms
    );

    if args.dump_output.is_some() || args.reference_output.is_some() {
        let outputs = run_and_extract(&mut session, &input_buffers, &run_options)?;
        let mut failed = false;
        if let Some(reference) = &args.reference_output {
            let reports = compare_outputs(
                reference,
                &outputs,
                model_first_output.as_deref(),
                args.atol,
                args.rtol,
            )?;
            for report in &reports {
                println!(
                    "output[{}] {}: max_abs_diff={}  max_rel_diff={}  mismatches={}/{}",
                    report.position,
                    report.name,
                    format_diff(report.max_abs),
                    format_diff(report.max_rel),
                    report.mismatches,
                    report.elements
                );
                if report.mismatches > 0 {
                    failed = true;
                }
            }
        }
        if let Some(dump) = &args.dump_output {
            dump_outputs(dump, &outputs, model_first_output.as_deref())?;
            println!("dumped outputs to {}", dump.display());
        }
        if failed {
            return Err(CliError::new("output verification failed"));
        }
    }

    Ok(())
}

fn print_setup(
    args: &Args,
    session: &Session,
    inputs: &[TensorInfo],
    outputs: &[TensorInfo],
) -> AppResult<()> {
    let stats = session
        .stats()
        .map_err(|error| CliError::new(format!("failed to query session stats: {error}")))?;
    let backends = session
        .backends()
        .map_err(|error| CliError::new(format!("failed to query session backends: {error}")))?;

    println!("model: {}", args.model.display());
    println!(
        "backend: {}  threads: {}  precision: {}  memory: {}  power: {}",
        args.backend.to_mnnx().name(),
        args.threads,
        args.precision.to_mnnx().name(),
        args.memory.to_mnnx().name(),
        args.power.to_mnnx().name()
    );
    println!(
        "model released after session creation: {}",
        !args.keep_model
    );
    println!(
        "session: backends={:?} threads={} memory={:.3} MB flops={:.3} M",
        backends, stats.threads, stats.memory_mb, stats.flops_m
    );
    for (index, info) in inputs.iter().enumerate() {
        println!(
            "input[{index}]: {} shape={:?} dtype={:?} layout={:?}",
            info.name(),
            info.shape().dims(),
            info.dtype(),
            info.layout()
        );
    }
    for (index, info) in outputs.iter().enumerate() {
        println!(
            "output[{index}]: {} shape={:?} dtype={:?} layout={:?}",
            info.name(),
            info.shape().dims(),
            info.dtype(),
            info.layout()
        );
    }
    println!("warmup: {}  loops: {}", args.warmup, args.loops);
    Ok(())
}

fn run_once(
    session: &mut Session,
    buffers: &[InputBuffer],
    options: &RunOptions,
) -> mnnx::Result<()> {
    let inputs = make_inputs(buffers);
    let outputs = session.run_with_options(inputs, options.clone())?;
    drop(outputs);
    Ok(())
}

fn timed_run(
    session: &mut Session,
    buffers: &[InputBuffer],
    options: &RunOptions,
) -> mnnx::Result<f64> {
    let started = Instant::now();
    run_once(session, buffers, options)?;
    Ok(started.elapsed().as_secs_f64() * 1000.0)
}

fn make_inputs(buffers: &[InputBuffer]) -> Inputs<'_> {
    let mut inputs = Inputs::new();
    for buffer in buffers {
        buffer.push_positional(&mut inputs);
    }
    inputs
}

fn run_and_extract(
    session: &mut Session,
    buffers: &[InputBuffer],
    options: &RunOptions,
) -> AppResult<Vec<OutputData>> {
    let inputs = make_inputs(buffers);
    let outputs = session
        .run_with_options(inputs, options.clone())
        .map_err(|error| CliError::new(format!("verification run failed: {error}")))?;
    let mut extracted = Vec::with_capacity(outputs.len());
    for (index, info) in outputs.infos().iter().enumerate() {
        extracted.push(extract_output(&outputs, index, info)?);
    }
    Ok(extracted)
}

fn apply_input_shapes(session: &mut Session, overrides: &[InputShapeOverride]) -> AppResult<()> {
    let infos = session
        .input_infos()
        .map_err(|error| CliError::new(format!("failed to query input metadata: {error}")))?;
    for override_shape in overrides {
        if !infos.iter().any(|info| info.name() == override_shape.name) {
            let names: Vec<&str> = infos.iter().map(TensorInfo::name).collect();
            return Err(CliError::new(format!(
                "--input-shape names unknown input '{}'; model inputs are {names:?}",
                override_shape.name
            )));
        }
    }
    let missing: Vec<String> = infos
        .iter()
        .filter(|info| {
            info.shape().is_dynamic() && !overrides.iter().any(|entry| entry.name == info.name())
        })
        .map(|info| format!("{} {:?}", info.name(), info.shape().dims()))
        .collect();
    if !missing.is_empty() {
        return Err(CliError::new(format!(
            "model has dynamic inputs without --input-shape: {}",
            missing.join(", ")
        )));
    }
    if overrides.is_empty() {
        return Ok(());
    }

    let updates: Vec<(&str, &[i32])> = overrides
        .iter()
        .map(|override_shape| (override_shape.name.as_str(), override_shape.dims.as_slice()))
        .collect();
    session.resize_inputs(updates).map_err(|error| {
        CliError::new(format!(
            "failed to resize inputs with --input-shape: {error}"
        ))
    })?;

    let resized = session
        .input_infos()
        .map_err(|error| CliError::new(format!("failed to query resized inputs: {error}")))?;
    for info in &resized {
        if info.shape().is_dynamic() || info.element_count().is_none() {
            return Err(CliError::new(format!(
                "input '{}' still has dynamic shape {:?} after resize",
                info.name(),
                info.shape().dims()
            )));
        }
    }
    Ok(())
}

fn select_outputs(session: &Session, requested: &[String]) -> AppResult<Vec<String>> {
    let available = session.output_names();
    if available.is_empty() {
        return Err(CliError::new("model declares no outputs"));
    }
    if requested.is_empty() {
        return Ok(available.to_vec());
    }
    let mut seen = std::collections::HashSet::new();
    let mut selected = Vec::with_capacity(requested.len());
    for name in requested {
        if !available.iter().any(|candidate| candidate == name) {
            return Err(CliError::new(format!(
                "output '{name}' not found in model outputs {available:?}"
            )));
        }
        if !seen.insert(name.as_str()) {
            return Err(CliError::new(format!(
                "output '{name}' was selected more than once"
            )));
        }
        selected.push(name.clone());
    }
    Ok(selected)
}

fn same_existing_directory(left: &Path, right: &Path) -> bool {
    match (fs::canonicalize(left), fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}
