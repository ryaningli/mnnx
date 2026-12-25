//! Model-gated integration tests for the core interpreter and session API.
//!
//! Every test in this file requires `MNNX_TEST_MODEL` and skips cleanly when the
//! variable is unset, empty, or points to a missing file. Some metadata and
//! diagnostics tests fall back to the vendored benchmark template
//! `MobileNetV2_224.mnn`. Model access is serialized through a static mutex
//! because MNN inference shares process-wide executor state.

use std::path::PathBuf;
use std::sync::{Arc, Barrier, Mutex, MutexGuard};

use mnnx::{
    Backend, DType, DimensionType, ErrorKind, Interpreter, InterpreterOptions, RunOptions,
    SessionConfig, SessionHint, SessionMode,
};

const REC_INPUT_SHAPE: [i32; 4] = [1, 3, 48, 320];
const REC_INPUT_ELEMENTS: usize = 46_080;
const BENCHMARK_MODEL_NAME: &str = "MobileNetV2_224.mnn";
const CONCURRENT_WORKERS: usize = 2;

static MODEL_LOCK: Mutex<()> = Mutex::new(());

fn lock_model() -> MutexGuard<'static, ()> {
    MODEL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn skip(test: &str, reason: &str) {
    eprintln!("skipping {test}: {reason}");
}

fn model_path() -> Option<PathBuf> {
    let value = std::env::var_os("MNNX_TEST_MODEL")?;
    if value.is_empty() {
        return None;
    }
    let path = PathBuf::from(value);
    path.is_file().then_some(path)
}

fn benchmark_model_path() -> Option<PathBuf> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("mnnx-sys/vendor/MNN/benchmark/models")
        .join(BENCHMARK_MODEL_NAME);
    path.is_file().then_some(path)
}

fn create_session(interpreter: &Interpreter, threads: usize) -> mnnx::Session {
    interpreter
        .create_session(
            &SessionConfig::new()
                .with_backend(Backend::Cpu)
                .with_threads(threads),
        )
        .expect("create CPU session")
}

fn first_input_name(session: &mnnx::Session) -> String {
    session
        .input_names()
        .first()
        .expect("model must declare an input")
        .clone()
}

fn run_zeros(interpreter: &Interpreter) -> (Vec<i32>, Vec<f32>) {
    let mut session = create_session(interpreter, 1);
    let input_name = first_input_name(&session);
    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input to recognition shape");
    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];
    let outputs = session.run(mnnx::inputs![data.as_slice()]).expect("run");
    let (shape, values) = outputs
        .try_extract_tensor_at::<f32>(0)
        .expect("extract typed output");
    (shape.dims().to_vec(), values.to_vec())
}

fn assert_cpu_family_backends(backends: &[Backend], label: &str) {
    assert!(
        !backends.is_empty(),
        "{label}: session must report at least one backend"
    );
    assert!(
        backends
            .iter()
            .all(|backend| matches!(backend, Backend::Cpu | Backend::CpuExtension)),
        "{label}: unexpected backends {backends:?}"
    );
    assert!(
        !backends.contains(&Backend::Auto),
        "{label}: Auto is not a concrete session backend: {backends:?}"
    );
}

fn worker_input(worker: usize) -> Vec<f32> {
    let offset = worker as f32 * 0.17;
    let scale = 0.01 + worker as f32 * 0.013;
    (0..REC_INPUT_ELEMENTS)
        .map(|index| ((index % 64) as f32 - 32.0) * scale + offset)
        .collect()
}

#[test]
fn interpreter_options_apply_metadata_and_cache_update() {
    let _guard = lock_model();
    let Some(model) = model_path().or_else(benchmark_model_path) else {
        skip(
            "interpreter_options_apply_metadata_and_cache_update",
            "MNNX_TEST_MODEL is unset, empty, or missing and the vendored benchmark model is unavailable",
        );
        return;
    };

    let options = InterpreterOptions::new()
        .with_mode(SessionMode::Debug)
        .with_mode(SessionMode::BackendFix)
        .with_hint(SessionHint::StrictCheckModel, 1);
    assert_eq!(
        options.modes(),
        &[SessionMode::Debug, SessionMode::BackendFix]
    );
    assert_eq!(options.hints(), &[(SessionHint::StrictCheckModel, 1)]);

    let interpreter =
        Interpreter::from_file_with_options(&model, &options).expect("load model with options");
    let version = interpreter.model_version().expect("model version");
    let biz_code = interpreter.biz_code().expect("business code");
    let uuid = interpreter.uuid().expect("model UUID");
    assert!(!version.is_empty(), "model version must not be empty");
    for text in [&version, &biz_code, &uuid] {
        assert!(!text.contains('\0'), "metadata must not contain NUL");
    }

    let buffer = interpreter.model_buffer().expect("model buffer");
    assert!(!buffer.is_empty(), "model buffer must not be empty");
    let reloaded =
        Interpreter::from_memory_with_options(&buffer, &options).expect("reload model buffer");
    assert_eq!(reloaded.model_version().unwrap(), version);
    assert_eq!(reloaded.biz_code().unwrap(), biz_code);
    assert_eq!(reloaded.uuid().unwrap(), uuid);

    let mut session = create_session(&interpreter, 1);
    match interpreter.update_cache_file(&mut session) {
        Ok(()) => {}
        Err(error) => {
            assert_ne!(
                error.raw_code(),
                0,
                "cache update error must preserve a raw code"
            );
        }
    }

    let other = Interpreter::from_file(&model).expect("load second interpreter");
    let mut other_session = create_session(&other, 1);
    let error = other
        .update_cache_file(&mut session)
        .expect_err("session from another interpreter must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
    assert_eq!(error.raw_code(), -7);

    other.release_model().expect("release second model");
    assert_eq!(
        other.model_version().expect("model version after release"),
        version
    );
    let error = other_session
        .resize()
        .expect_err("resize after release_model must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
    assert_eq!(error.raw_code(), -7);
}

#[test]
fn interpreter_options_run_and_reload_model() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "interpreter_options_run_and_reload_model",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };

    let options = InterpreterOptions::new()
        .with_mode(SessionMode::Debug)
        .with_mode(SessionMode::BackendFix)
        .with_hint(SessionHint::StrictCheckModel, 1);
    let interpreter =
        Interpreter::from_file_with_options(&model, &options).expect("load model with options");
    let buffer = interpreter.model_buffer().expect("model buffer");
    let reloaded =
        Interpreter::from_memory_with_options(&buffer, &options).expect("reload model buffer");

    let (shape, values) = run_zeros(&interpreter);
    let (reloaded_shape, reloaded_values) = run_zeros(&reloaded);
    assert!(!values.is_empty(), "output must not be empty");
    assert_eq!(reloaded_shape, shape);
    assert_eq!(reloaded_values.len(), values.len());
    for (index, (actual, expected)) in reloaded_values.iter().zip(&values).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "reloaded output mismatch at {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn resize_input_and_run_works() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "resize_input_and_run_works",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 2);

    let input_names = session.input_names().to_vec();
    assert!(!input_names.is_empty(), "model must declare an input");
    let input_name = input_names[0].clone();
    let input_info = session.input_info(&input_name).expect("input info");
    assert_eq!(input_info.name(), input_name);
    assert_eq!(input_info.shape().dims(), &[1, 3, 48, -1]);
    assert!(input_info.shape().is_dynamic());
    assert_eq!(input_info.dtype(), DType::Float32);
    assert_eq!(input_info.layout(), DimensionType::Nchw);
    assert_eq!(session.input_info_at(0).unwrap(), input_info);
    let input_infos = session.input_infos().expect("input infos");
    assert_eq!(input_infos.len(), input_names.len());
    assert_eq!(&input_infos[0], &input_info);

    let out_of_range = session
        .input_info_at(input_names.len())
        .expect_err("out-of-range input info must fail");
    assert_eq!(out_of_range.kind(), ErrorKind::InvalidArgument);

    session
        .resize_input_at(0, &REC_INPUT_SHAPE)
        .expect("resize input at index");
    session.resize().expect("explicit session resize");
    let resized_info = session.input_info(&input_name).expect("resized input info");
    assert_eq!(resized_info.shape().dims(), &REC_INPUT_SHAPE);
    assert_eq!(resized_info.layout(), DimensionType::Nchw);

    let output_names = session.output_names().to_vec();
    assert!(!output_names.is_empty(), "model must declare an output");
    let output_infos = session.output_infos().expect("output infos");
    assert_eq!(output_infos.len(), output_names.len());
    let output_info = session
        .output_info(&output_names[0])
        .expect("output info by name");
    assert_eq!(output_info.name(), output_names[0]);
    assert_eq!(
        session.output_info_at(0).expect("output info at index"),
        output_info
    );
    assert_eq!(
        session
            .output_info_at(output_names.len())
            .expect_err("out of range")
            .kind(),
        ErrorKind::InvalidArgument
    );

    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];
    let outputs = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("run session");
    assert_eq!(outputs.len(), output_names.len());
    assert!(!outputs.is_empty());
    let collected: Vec<&str> = outputs.names().collect();
    assert_eq!(
        collected,
        output_names.iter().map(String::as_str).collect::<Vec<_>>()
    );
    assert_eq!(outputs.infos().len(), outputs.len());

    let (shape, values) = outputs
        .try_extract_tensor_at::<f32>(0)
        .expect("extract output by index");
    assert_eq!(shape.rank(), 3);
    assert_eq!(shape.dims()[0], 1);
    assert_eq!(shape.element_count(), Some(values.len()));
    assert!(!values.is_empty());

    let output_name = output_names[0].clone();
    let info = outputs.info(&output_name).expect("output info");
    assert_eq!(info.shape(), shape);
    assert_eq!(outputs.info_at(0).expect("output info at index"), info);
    assert_eq!(
        outputs
            .info_at(outputs.len())
            .expect_err("out of range")
            .kind(),
        ErrorKind::InvalidArgument
    );

    let (named_shape, named_values) = outputs
        .try_extract_tensor::<f32>(&output_name)
        .expect("extract output by name");
    assert_eq!(named_shape, shape);
    assert_eq!(named_values.len(), values.len());
    assert!(std::ptr::eq(named_values.as_ptr(), values.as_ptr()));

    let (owned_shape, owned_values) = outputs
        .try_extract_tensor_owned::<f32>(&output_name)
        .expect("extract owned output by name");
    assert_eq!(&owned_shape, shape);
    assert_eq!(owned_values, values);

    let (owned_at_shape, owned_at_values) = outputs
        .try_extract_tensor_owned_at::<f32>(0)
        .expect("extract owned output at index");
    assert_eq!(owned_at_shape, owned_shape);
    assert_eq!(owned_at_values, owned_values);

    assert_eq!(
        outputs
            .try_extract_tensor_at::<u8>(0)
            .expect_err("dtype mismatch must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        outputs
            .try_extract_tensor_at::<f32>(outputs.len())
            .expect_err("out-of-range output must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        outputs
            .info("missing")
            .expect_err("unknown output must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
}

#[test]
fn run_with_options_selects_outputs_and_raw_bytes() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "run_with_options_selects_outputs_and_raw_bytes",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 1);
    let input_name = first_input_name(&session);
    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input");
    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];
    let elem_size = DType::Float32.size_in_bytes();
    assert_eq!(elem_size, 4);
    let output_names = session.output_names().to_vec();
    assert!(!output_names.is_empty(), "model must declare an output");

    let all_payloads: Vec<(Vec<i32>, Vec<f32>)> = {
        let outputs = session
            .run(mnnx::inputs![data.as_slice()])
            .expect("run default outputs");
        assert_eq!(outputs.len(), output_names.len());
        assert_eq!(
            outputs.names().collect::<Vec<_>>(),
            output_names.iter().map(String::as_str).collect::<Vec<_>>()
        );
        let mut payloads = Vec::with_capacity(outputs.len());
        for (index, name) in output_names.iter().enumerate() {
            let (shape, values) = outputs
                .try_extract_tensor_at::<f32>(index)
                .expect("extract typed output");
            let (raw_shape, raw_bytes) = outputs
                .try_extract_bytes_at(index)
                .expect("extract raw output bytes at index");
            assert_eq!(raw_shape, shape);
            assert_eq!(raw_bytes.len(), values.len() * elem_size);
            assert_eq!(
                raw_bytes.len(),
                shape.element_count().expect("concrete output shape") * elem_size
            );
            for (chunk, value) in raw_bytes.chunks_exact(elem_size).zip(values.iter()) {
                let bytes: [u8; 4] = chunk.try_into().expect("four-byte f32 chunk");
                assert_eq!(f32::from_ne_bytes(bytes).to_bits(), value.to_bits());
            }
            let (named_shape, named_bytes) = outputs
                .try_extract_bytes(name)
                .expect("extract raw output bytes by name");
            assert_eq!(named_shape, shape);
            assert!(std::ptr::eq(named_bytes.as_ptr(), raw_bytes.as_ptr()));
            payloads.push((shape.dims().to_vec(), values.to_vec()));
        }
        assert_eq!(
            outputs
                .try_extract_bytes_at(outputs.len())
                .expect_err("out-of-range raw extraction must fail")
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            outputs
                .try_extract_bytes("missing-output")
                .expect_err("unknown raw extraction must fail")
                .kind(),
            ErrorKind::InvalidArgument
        );
        payloads
    };

    let selected_names: Vec<&str> = output_names.iter().rev().map(String::as_str).collect();
    let selected = session
        .run_with_options(
            mnnx::inputs![data.as_slice()],
            RunOptions::new().with_outputs(selected_names.clone()),
        )
        .expect("run with reordered output selection");
    assert_eq!(selected.len(), selected_names.len());
    assert_eq!(selected.names().collect::<Vec<_>>(), selected_names);
    for (selected_index, source_index) in (0..output_names.len()).rev().enumerate() {
        let (shape, values) = selected
            .try_extract_tensor_at::<f32>(selected_index)
            .expect("extract selected output");
        let (expected_shape, expected_values) = &all_payloads[source_index];
        assert_eq!(shape.dims(), expected_shape.as_slice());
        assert_eq!(values.len(), expected_values.len());
        for (actual, expected) in values.iter().zip(expected_values) {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "selected output mismatch at {selected_index}: {actual} vs {expected}"
            );
        }
        let (raw_shape, raw_bytes) = selected
            .try_extract_bytes_at(selected_index)
            .expect("extract selected raw bytes");
        assert_eq!(raw_shape.dims(), expected_shape.as_slice());
        assert_eq!(raw_bytes.len(), expected_values.len() * elem_size);
    }
    drop(selected);

    // An explicit empty output list executes without mapping any output.
    let no_outputs = session
        .run_with_options(
            mnnx::inputs![data.as_slice()],
            RunOptions::new().with_outputs(Vec::<String>::new()),
        )
        .expect("empty selection maps no outputs");
    assert!(no_outputs.is_empty());
    drop(no_outputs);

    let duplicate_name = output_names[0].as_str();
    let error = session
        .run_with_options(
            mnnx::inputs![],
            RunOptions::new().with_outputs([duplicate_name, duplicate_name]),
        )
        .expect_err("duplicate output selection must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    let error = session
        .run_with_options(
            mnnx::inputs![],
            RunOptions::new().with_outputs(["missing-output"]),
        )
        .expect_err("unknown output selection must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    let recovered = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("run succeeds after selection errors");
    assert_eq!(recovered.len(), output_names.len());
    for (index, (expected_shape, expected_values)) in all_payloads.iter().enumerate() {
        let (shape, values) = recovered
            .try_extract_tensor_at::<f32>(index)
            .expect("extract recovered output");
        assert_eq!(shape.dims(), expected_shape.as_slice());
        for (actual, expected) in values.iter().zip(expected_values) {
            assert!((actual - expected).abs() <= 1e-6);
        }
    }
}

#[test]
fn resize_inputs_validation_and_batch_resize() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "resize_inputs_validation_and_batch_resize",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 1);
    let input_name = first_input_name(&session);

    let error = session
        .resize_inputs([("missing", &[1_i32][..])])
        .expect_err("unknown input must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    let error = session
        .resize_inputs([
            (input_name.as_str(), &REC_INPUT_SHAPE[..]),
            (input_name.as_str(), &REC_INPUT_SHAPE[..]),
        ])
        .expect_err("duplicate input resizing must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    for invalid in [&[1_i32, 0, 3][..], &[][..], &[1, -1][..]] {
        let error = session
            .resize_input(&input_name, invalid)
            .expect_err("invalid resize shape must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }
    let error = session
        .resize_input_at(session.input_names().len(), &REC_INPUT_SHAPE)
        .expect_err("out-of-range input resize must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    // Failed resizes leave the dynamic input shape untouched.
    let info = session.input_info(&input_name).expect("input info");
    assert!(info.shape().is_dynamic());
    assert_eq!(info.shape().dims(), &[1, 3, 48, -1]);

    session
        .resize_inputs([(input_name.as_str(), &REC_INPUT_SHAPE[..])])
        .expect("resize batch");
    let info = session.input_info(&input_name).expect("input info");
    assert_eq!(info.shape().dims(), &REC_INPUT_SHAPE);

    // An empty update list is a no-op and does not resynchronize the session.
    session
        .resize_inputs(Vec::<(&str, &[i32])>::new())
        .expect("empty resize batch");
    assert_eq!(
        session.input_info(&input_name).unwrap().shape().dims(),
        &REC_INPUT_SHAPE
    );
}

#[test]
fn session_stats_backends_resize_status_and_wait() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "session_stats_backends_resize_status_and_wait",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 2);
    let input_name = first_input_name(&session);
    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input");
    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];
    let outputs = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("run session");
    assert!(!outputs.is_empty());
    drop(outputs);

    let stats = session.stats().expect("query session stats");
    assert_eq!(stats.threads, 2, "session must report configured threads");
    assert!(stats.memory_mb.is_finite() && stats.memory_mb >= 0.0);
    assert!(stats.flops_m.is_finite() && stats.flops_m > 0.0);
    assert_eq!(stats.resize_status, mnnx::ResizeStatus::Ready);

    assert_eq!(session.threads().expect("threads"), 2);
    let memory_mb = session.memory_mb().expect("memory_mb");
    assert!(memory_mb.is_finite() && memory_mb >= 0.0);
    let flops_m = session.flops_m().expect("flops_m");
    assert!(flops_m.is_finite() && flops_m > 0.0);
    assert_eq!(
        session.resize_status().expect("resize status"),
        mnnx::ResizeStatus::Ready
    );

    let backends = session.backends().expect("session backends");
    assert_cpu_family_backends(&backends, "rec session");
    session.wait().expect("wait session outputs");
}

#[test]
fn session_resize_and_interpreter_model_passthroughs() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "session_resize_and_interpreter_model_passthroughs",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 1);
    let input_name = first_input_name(&session);
    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input");
    session.resize().expect("explicit session resize");

    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];
    let outputs = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("run session");
    assert!(!outputs.is_empty());
    drop(outputs);
    assert_eq!(
        session.stats().expect("query session stats").resize_status,
        mnnx::ResizeStatus::Ready
    );

    interpreter
        .update_session_to_model(&mut session)
        .expect("update session to model from a ready session");

    let other = Interpreter::from_file(&model).expect("load second interpreter");
    let error = other
        .update_session_to_model(&mut session)
        .expect_err("session from another interpreter must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
    assert_eq!(error.raw_code(), -7);
    other.release_model().expect("release second model");

    drop(session);
    interpreter
        .release_model()
        .expect("release interpreter model");
}

#[test]
fn benchmark_session_diagnostics_without_execution() {
    let _guard = lock_model();
    let Some(model) = benchmark_model_path() else {
        skip(
            "benchmark_session_diagnostics_without_execution",
            "vendored benchmark model is unavailable",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load benchmark model");
    let mut session = create_session(&interpreter, 2);

    let stats = session.stats().expect("query benchmark session stats");
    assert_eq!(stats.threads, 2, "session must report configured threads");
    assert!(stats.memory_mb.is_finite() && stats.memory_mb >= 0.0);
    assert!(stats.flops_m.is_finite() && stats.flops_m > 0.0);
    assert_eq!(stats.resize_status, mnnx::ResizeStatus::NeedResize);
    assert_eq!(
        session.resize_status().expect("resize status"),
        mnnx::ResizeStatus::NeedResize
    );

    let backends = session.backends().expect("benchmark backends");
    assert_cpu_family_backends(&backends, "benchmark session");
    session.wait().expect("wait benchmark outputs");
}

#[test]
fn run_named_and_positional_match() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "run_named_and_positional_match",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 1);
    let input_name = first_input_name(&session);
    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input");

    let data: Vec<f32> = (0..REC_INPUT_ELEMENTS)
        .map(|index| index as f32 * 0.001)
        .collect();

    let positional_outputs = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("run with positional input");
    let (positional_shape, positional_values) = positional_outputs
        .try_extract_tensor_at::<f32>(0)
        .expect("extract positional output");
    let positional_shape = positional_shape.dims().to_vec();
    let positional_values = positional_values.to_vec();
    drop(positional_outputs);

    let named_outputs = session
        .run(mnnx::inputs![input_name.as_str() => data.as_slice()])
        .expect("run with named input");
    let (named_shape, named_values) = named_outputs
        .try_extract_tensor_at::<f32>(0)
        .expect("extract named output");
    assert_eq!(named_shape.dims(), positional_shape.as_slice());
    assert_eq!(named_values.len(), positional_values.len());
    for (named, positional) in named_values.iter().zip(&positional_values) {
        assert!(
            (named - positional).abs() <= 1e-6,
            "output mismatch: {named} vs {positional}"
        );
    }

    // A named input using an owned runtime string must also bind correctly.
    drop(named_outputs);
    let owned_name = input_name.clone();
    let outputs = session
        .run(mnnx::inputs![owned_name.as_str() => data.as_slice()])
        .expect("run with owned runtime named input");
    assert!(!outputs.is_empty());
}

#[test]
fn run_rejects_invalid_inputs_and_recovers() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "run_rejects_invalid_inputs_and_recovers",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 1);
    let input_name = first_input_name(&session);
    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];

    // The input starts with a dynamic width, so data validation rejects it.
    let error = session
        .run(mnnx::inputs![data.as_slice()])
        .expect_err("dynamic shape must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input");

    let wrong_dtype = [0_u8; REC_INPUT_ELEMENTS];
    assert_eq!(
        session
            .run(mnnx::inputs![&wrong_dtype[..]])
            .expect_err("dtype mismatch must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    let wrong_length = vec![0.0_f32; 10];
    assert_eq!(
        session
            .run(mnnx::inputs![wrong_length.as_slice()])
            .expect_err("length mismatch must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        session
            .run(mnnx::inputs![])
            .expect_err("missing input must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );

    let mut duplicate = mnnx::Inputs::new();
    duplicate.push_named(input_name.as_str(), data.as_slice());
    duplicate.push_named(input_name.as_str(), data.as_slice());
    assert_eq!(
        session
            .run(duplicate)
            .expect_err("duplicate input must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );

    let mut mixed = mnnx::Inputs::new();
    mixed.push_positional(data.as_slice());
    mixed.push_named(input_name.as_str(), data.as_slice());
    assert_eq!(
        session
            .run(mixed)
            .expect_err("mixed named and positional inputs must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );

    assert_eq!(
        session
            .run(mnnx::inputs!["missing" => data.as_slice()])
            .expect_err("unknown input must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        session
            .run(mnnx::inputs![data.as_slice(), data.as_slice()])
            .expect_err("extra positional input must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );

    let outputs = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("valid run after rejected inputs");
    assert!(!outputs.is_empty());
}

#[test]
fn multipath_session_runs_model() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "multipath_session_runs_model",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");

    let empty = interpreter
        .create_multipath_session(&[])
        .expect_err("empty multipath configuration must fail");
    assert_eq!(empty.kind(), ErrorKind::InvalidArgument);

    let mut session = interpreter
        .create_multipath_session(&[
            SessionConfig::new()
                .with_backend(Backend::Cpu)
                .with_threads(2),
            SessionConfig::new()
                .with_backend(Backend::Cpu)
                .with_threads(1),
        ])
        .expect("create multipath session");
    let input_name = first_input_name(&session);
    let input_info = session.input_info(&input_name).expect("input info");
    assert_eq!(input_info.dtype(), DType::Float32);
    assert_eq!(input_info.shape().dims(), &[1, 3, 48, -1]);

    let backends = session.backends().expect("multipath backends");
    assert_eq!(backends.len(), 2);
    assert_cpu_family_backends(&backends, "multipath session");

    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize multipath input");
    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];
    let outputs = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("run multipath session");
    let (shape, values) = outputs
        .try_extract_tensor_at::<f32>(0)
        .expect("extract multipath output");
    assert!(!values.is_empty());
    assert_eq!(shape.element_count(), Some(values.len()));
}

#[test]
fn callback_observes_operators() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "callback_observes_operators",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 1);
    let input_name = first_input_name(&session);
    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input");
    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];

    // Rc/Cell are not Send; capturing them proves the callback API adds no Send
    // bounds to user closures.
    let before_count = std::rc::Rc::new(std::cell::Cell::new(0_usize));
    let after_count = std::rc::Rc::new(std::cell::Cell::new(0_usize));
    let seen_flops = std::rc::Rc::new(std::cell::Cell::new(false));

    let before_counter = std::rc::Rc::clone(&before_count);
    let before_flops = std::rc::Rc::clone(&seen_flops);
    let before = move |info: &mnnx::OperatorInfo| {
        assert!(!info.name().is_empty(), "before op name must not be empty");
        assert!(
            !info.type_name().is_empty(),
            "before op type must not be empty"
        );
        assert!(info.flops().is_finite(), "before flops must be finite");
        assert!(
            info.tensor_count() > 0,
            "before tensor_count must be positive for '{}'",
            info.name()
        );
        if info.flops() > 0.0 {
            before_flops.set(true);
        }
        before_counter.set(before_counter.get() + 1);
        true
    };
    let after_counter = std::rc::Rc::clone(&after_count);
    let after = move |info: &mnnx::OperatorInfo| {
        assert!(!info.name().is_empty(), "after op name must not be empty");
        assert!(
            !info.type_name().is_empty(),
            "after op type must not be empty"
        );
        assert!(info.flops().is_finite(), "after flops must be finite");
        assert!(
            info.tensor_count() > 0,
            "after tensor_count must be positive for '{}'",
            info.name()
        );
        after_counter.set(after_counter.get() + 1);
        true
    };

    let outputs = session
        .run_with_callback(mnnx::inputs![data.as_slice()], before, after)
        .expect("run with callbacks");
    assert!(before_count.get() > 0, "before callback must run");
    assert!(after_count.get() > 0, "after callback must run");
    assert!(
        seen_flops.get(),
        "at least one operator reports positive flops"
    );
    assert!(!outputs.is_empty(), "outputs must be mapped");
    let (shape, values) = outputs
        .try_extract_tensor_at::<f32>(0)
        .expect("extract callback output");
    assert_eq!(shape.element_count(), Some(values.len()));
    assert!(!values.is_empty());
}

#[test]
fn callback_controls_and_panic_containment() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "callback_controls_and_panic_containment",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let mut session = create_session(&interpreter, 1);
    let input_name = first_input_name(&session);
    session
        .resize_input(&input_name, &REC_INPUT_SHAPE)
        .expect("resize input");
    let data = vec![0.0_f32; REC_INPUT_ELEMENTS];

    // After returning false asks MNN to stop with CALL_BACK_STOP (11).
    let error = session
        .run_with_callback(mnnx::inputs![data.as_slice()], |_info| true, |_info| false)
        .expect_err("after callback interrupting the session must fail");
    assert_eq!(error.kind(), ErrorKind::CallbackStop);
    assert_eq!(error.raw_code(), 11);

    // Before returning false skips the operator on the first invocation.
    let before_calls = std::cell::Cell::new(0_usize);
    let after_calls = std::cell::Cell::new(0_usize);
    let output_count = session.output_names().len();
    let outputs = session
        .run_with_callback(
            mnnx::inputs![data.as_slice()],
            |_info| {
                let call = before_calls.get();
                before_calls.set(call + 1);
                call != 0
            },
            |_info| {
                after_calls.set(after_calls.get() + 1);
                true
            },
        )
        .expect("skipping the first operator must still succeed");
    assert!(before_calls.get() > 1, "before callback must see later ops");
    assert!(after_calls.get() > 0, "after callback must run");
    assert_eq!(outputs.len(), output_count);
    assert_eq!(outputs.names().count(), output_count);
    assert_eq!(outputs.infos().len(), output_count);
    drop(outputs);

    // A callback panic is contained inside the FFI trampoline, skips later
    // callbacks, and is resumed on the caller's side.
    let after_calls = std::cell::Cell::new(0_usize);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = session.run_with_callback(
            mnnx::inputs![data.as_slice()],
            |_info| panic!("callback boom"),
            |_info| {
                after_calls.set(after_calls.get() + 1);
                true
            },
        );
    }))
    .expect_err("panic from callback must be caught by the caller");
    let message = if let Some(text) = caught.downcast_ref::<&str>() {
        (*text).to_owned()
    } else if let Some(text) = caught.downcast_ref::<String>() {
        text.clone()
    } else {
        String::from("<non-string panic>")
    };
    assert!(
        message.contains("callback boom"),
        "unexpected panic payload: {message:?}"
    );
    assert_eq!(
        after_calls.get(),
        0,
        "after callback must not run after a before panic"
    );

    let outputs = session
        .run(mnnx::inputs![data.as_slice()])
        .expect("session remains usable after contained callback panic");
    let (_, values) = outputs
        .try_extract_tensor_at::<f32>(0)
        .expect("extract recovered output");
    assert!(!values.is_empty());
}

#[test]
fn concurrent_sessions_from_shared_interpreter() {
    let _guard = lock_model();
    let Some(model) = model_path() else {
        skip(
            "concurrent_sessions_from_shared_interpreter",
            "MNNX_TEST_MODEL is unset, empty, or does not point to a model file",
        );
        return;
    };
    let interpreter = Interpreter::from_file(&model).expect("load test model");
    let barrier = Arc::new(Barrier::new(CONCURRENT_WORKERS));

    let handles: Vec<_> = (0..CONCURRENT_WORKERS)
        .map(|worker| {
            let interpreter = interpreter.clone();
            let input = worker_input(worker);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                let mut session = create_session(&interpreter, 1);
                let input_name = first_input_name(&session);
                session
                    .resize_input(&input_name, &REC_INPUT_SHAPE)
                    .expect("resize worker input");
                let outputs = session
                    .run(mnnx::inputs![input.as_slice()])
                    .expect("run worker session");
                let (shape, data) = outputs
                    .try_extract_tensor_at::<f32>(0)
                    .expect("extract worker output");
                let result = (shape.dims().to_vec(), data.to_vec());
                drop(outputs);
                (worker, result)
            })
        })
        .collect();

    let results: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().expect("worker thread panicked"))
        .collect();

    for (worker, (shape, values)) in results {
        let input = worker_input(worker);
        let mut reference = create_session(&interpreter, 1);
        let input_name = first_input_name(&reference);
        reference
            .resize_input(&input_name, &REC_INPUT_SHAPE)
            .expect("resize reference input");
        let reference_outputs = reference
            .run(mnnx::inputs![input.as_slice()])
            .expect("run reference session");
        let (reference_shape, reference_values) = reference_outputs
            .try_extract_tensor_at::<f32>(0)
            .expect("extract reference output");
        let reference_shape = reference_shape.dims().to_vec();
        let reference_values = reference_values.to_vec();
        drop(reference_outputs);

        assert!(!reference_values.is_empty());
        assert_eq!(shape, reference_shape, "worker {worker} shape mismatch");
        assert_eq!(values.len(), reference_values.len());
        for (index, (actual, expected)) in values.iter().zip(&reference_values).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "worker {worker} output mismatch at {index}: {actual} vs {expected}"
            );
        }
    }
}
