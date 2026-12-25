//! Integration tests against the vendored MNN benchmark models and a local
//! weighted model supplied through `MNNX_TEST_MODEL`.
//!
//! The benchmark files under `mnnx-sys/vendor/MNN/benchmark/models` (or
//! `MNNX_BENCHMARK_DIR`) are weightless templates. They load, report metadata,
//! and support session diagnostics, but MNN cannot build an execution graph for
//! them, so full inference runs are exercised by the `MNNX_TEST_MODEL`-gated
//! test at the bottom of this file. Model access is serialized through a static
//! mutex and every test skips cleanly when its files are unavailable.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use mnnx::{
    Backend, DType, DimensionType, ErrorKind, HostTensor, Interpreter, InterpreterOptions,
    PathMode, ResizeStatus, RunOptions, SchedulePath, SessionConfig, SessionHint, SessionMode,
    Shape, inputs,
};

/// Fallback extent for a dynamic dimension of a supplied weighted model.
const DYNAMIC_DIM_FALLBACK: i32 = 32;
/// Recognition-style OCR width used when the weighted model has the dynamic
/// `[1, 3, 48, -1]` input shape.
const REC_DYNAMIC_WIDTH: i32 = 320;

/// Vendored benchmark models with a fallback spatial extent used only when an
/// input dimension is non-positive.
const BENCHMARK_MODELS: [(&str, i32); 8] = [
    ("MobileNetV2_224.mnn", 224),
    ("SqueezeNetV1.0.mnn", 224),
    ("inception-v3.mnn", 299),
    ("mobilenet-v1-1.0.mnn", 224),
    ("mobilenetV3.mnn", 224),
    ("nasnet.mnn", 331),
    ("resnet-v2-50.mnn", 224),
    ("squeezenetv1.1.mnn", 224),
];

/// Accelerator and extension backends represented in the public enum. Rust
/// passes each value through to MNN; availability is decided natively.
const NON_CPU_BACKENDS: [Backend; 10] = [
    Backend::Metal,
    Backend::Cuda,
    Backend::OpenCl,
    Backend::Nn,
    Backend::OpenGl,
    Backend::Vulkan,
    Backend::Hexagon,
    Backend::CpuExtension,
    Backend::Musa,
    Backend::Qnn,
];

static MODEL_LOCK: Mutex<()> = Mutex::new(());
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

fn lock_model() -> MutexGuard<'static, ()> {
    MODEL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn note(message: &str) {
    eprintln!("benchmark_models: {message}");
}

fn benchmark_models_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("MNNX_BENCHMARK_DIR") {
        if dir.is_empty() {
            note("MNNX_BENCHMARK_DIR is empty; skipping benchmark models");
            return None;
        }
        let path = PathBuf::from(dir);
        if path.is_dir() {
            return Some(path);
        }
        note(&format!(
            "MNNX_BENCHMARK_DIR is not a directory: {}",
            path.display()
        ));
        return None;
    }
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("mnnx-sys/vendor/MNN/benchmark/models");
    if path.is_dir() {
        Some(path)
    } else {
        note(&format!(
            "vendored benchmark models directory is unavailable: {}",
            path.display()
        ));
        None
    }
}

fn available_models() -> Vec<(PathBuf, i32)> {
    let Some(dir) = benchmark_models_dir() else {
        return Vec::new();
    };
    BENCHMARK_MODELS
        .iter()
        .filter_map(|&(name, fallback)| {
            let path = dir.join(name);
            if path.is_file() {
                Some((path, fallback))
            } else {
                note(&format!("skipping missing benchmark model {name}"));
                None
            }
        })
        .collect()
}

fn weighted_model_path() -> Option<PathBuf> {
    let value = std::env::var_os("MNNX_TEST_MODEL")?;
    if value.is_empty() {
        return None;
    }
    let path = PathBuf::from(value);
    path.is_file().then_some(path)
}

fn positive_shape(shape: &Shape, fallback: i32) -> Vec<i32> {
    shape
        .dims()
        .iter()
        .map(|&dim| if dim > 0 { dim } else { fallback })
        .collect()
}

fn element_count(shape: &[i32]) -> usize {
    shape
        .iter()
        .try_fold(1_usize, |total, &dim| total.checked_mul(dim as usize))
        .expect("test shape element count must not overflow")
}

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: element count mismatch"
    );
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "{label}: mismatch at {index}: {actual} vs {expected}"
        );
    }
}

struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}

struct OutputPayload {
    shape: Shape,
    values: Vec<f32>,
}

fn assert_cpu_family_backends(backends: &[Backend], label: &str) {
    assert!(
        !backends.is_empty(),
        "{label}: must report at least one backend"
    );
    assert!(
        backends
            .iter()
            .all(|backend| matches!(backend, Backend::Cpu | Backend::CpuExtension)),
        "{label}: unexpected backends {backends:?}"
    );
    assert!(
        !backends.contains(&Backend::Auto),
        "{label}: Auto is not a concrete backend: {backends:?}"
    );
}

fn signature_payload(session: &mut mnnx::Session, data: &[f32]) -> Vec<OutputPayload> {
    let outputs = session.run(inputs![data]).expect("run session");
    assert!(!outputs.is_empty(), "session run must produce outputs");
    let mut payloads = Vec::with_capacity(outputs.len());
    for index in 0..outputs.len() {
        let info = outputs.info_at(index).expect("output info");
        assert_eq!(info.dtype(), DType::Float32);
        let (shape, values) = outputs
            .try_extract_tensor_at::<f32>(index)
            .expect("extract f32 output");
        assert_eq!(shape.element_count(), Some(values.len()));
        assert!(!values.is_empty());
        assert!(values.iter().all(|value| value.is_finite()));
        let (raw_shape, raw_bytes) = outputs
            .try_extract_bytes_at(index)
            .expect("extract raw output bytes");
        assert_eq!(raw_shape, shape);
        assert_eq!(raw_bytes.len(), values.len() * 4);
        for (chunk, value) in raw_bytes.chunks_exact(4).zip(values) {
            let bytes: [u8; 4] = chunk.try_into().expect("four-byte f32 chunk");
            assert_eq!(f32::from_ne_bytes(bytes).to_bits(), value.to_bits());
        }
        payloads.push(OutputPayload {
            shape: shape.clone(),
            values: values.to_vec(),
        });
    }
    payloads
}

#[test]
fn benchmark_models_matrix_load_configure_and_inspect() {
    let _guard = lock_model();
    let models = available_models();
    if models.is_empty() {
        note("benchmark models unavailable; skipping matrix test");
        return;
    }

    let mut exercised = 0_usize;
    for (path, fallback_dim) in models {
        let name = path
            .file_name()
            .expect("benchmark model path has a file name")
            .to_string_lossy()
            .into_owned();

        let interpreter = Interpreter::from_file(&path)
            .unwrap_or_else(|error| panic!("{name}: load benchmark model: {error:?}"));

        let version = interpreter
            .model_version()
            .unwrap_or_else(|error| panic!("{name}: model version: {error:?}"));
        let biz_code = interpreter
            .biz_code()
            .unwrap_or_else(|error| panic!("{name}: business code: {error:?}"));
        let uuid = interpreter
            .uuid()
            .unwrap_or_else(|error| panic!("{name}: model UUID: {error:?}"));
        assert!(!version.is_empty(), "{name}: version must not be empty");
        assert!(
            !biz_code.is_empty(),
            "{name}: business code must not be empty"
        );
        for text in [&version, &biz_code, &uuid] {
            assert!(
                !text.contains('\0'),
                "{name}: metadata must not contain NUL"
            );
        }

        let buffer = interpreter
            .model_buffer()
            .unwrap_or_else(|error| panic!("{name}: model buffer: {error:?}"));
        assert!(!buffer.is_empty(), "{name}: model buffer must not be empty");
        let reloaded = Interpreter::from_memory(&buffer)
            .unwrap_or_else(|error| panic!("{name}: reload model buffer: {error:?}"));
        assert_eq!(reloaded.model_version().unwrap(), version);
        assert_eq!(reloaded.biz_code().unwrap(), biz_code);
        assert_eq!(reloaded.uuid().unwrap(), uuid);

        let mut session = interpreter
            .create_session(
                &SessionConfig::new()
                    .with_backend(Backend::Cpu)
                    .with_threads(1),
            )
            .unwrap_or_else(|error| panic!("{name}: create session: {error:?}"));

        let input_names = session.input_names().to_vec();
        let output_names = session.output_names().to_vec();
        assert!(!input_names.is_empty(), "{name}: must declare an input");
        assert!(!output_names.is_empty(), "{name}: must declare an output");

        let input_infos = session
            .input_infos()
            .unwrap_or_else(|error| panic!("{name}: input infos: {error:?}"));
        let output_infos = session
            .output_infos()
            .unwrap_or_else(|error| panic!("{name}: output infos: {error:?}"));
        assert_eq!(input_infos.len(), input_names.len());
        assert_eq!(output_infos.len(), output_names.len());

        for (index, info) in input_infos.iter().enumerate() {
            assert_eq!(info.name(), input_names[index]);
            assert_eq!(info.dtype(), DType::Float32, "{name}: input dtype");
            assert!(
                info.shape().element_count().is_some_and(|count| count > 0),
                "{name}: input shape must be concrete and non-empty: {:?}",
                info.shape().dims()
            );
            assert_eq!(session.input_info(info.name()).unwrap(), *info);
            assert_eq!(session.input_info_at(index).unwrap(), *info);
        }
        for (index, info) in output_infos.iter().enumerate() {
            assert_eq!(info.name(), output_names[index]);
            assert!(
                matches!(info.dtype(), DType::Float32 | DType::Int32),
                "{name}: unexpected output dtype {:?}",
                info.dtype()
            );
            assert!(
                info.shape().element_count().is_some_and(|count| count > 0),
                "{name}: output shape must be concrete and non-empty: {:?}",
                info.shape().dims()
            );
            assert_eq!(session.output_info(info.name()).unwrap(), *info);
            assert_eq!(session.output_info_at(index).unwrap(), *info);
        }

        let stats = session
            .stats()
            .unwrap_or_else(|error| panic!("{name}: session stats: {error:?}"));
        assert_eq!(stats.threads, 1, "{name}: configured thread count");
        assert!(
            stats.memory_mb.is_finite() && stats.memory_mb >= 0.0,
            "{name}: memory_mb"
        );
        assert!(
            stats.flops_m.is_finite() && stats.flops_m > 0.0,
            "{name}: flops_m"
        );
        assert_eq!(
            stats.resize_status,
            ResizeStatus::NeedResize,
            "{name}: fresh session resize state"
        );
        assert_eq!(session.threads().unwrap(), 1);
        assert_eq!(session.resize_status().unwrap(), ResizeStatus::NeedResize);

        let backends = session
            .backends()
            .unwrap_or_else(|error| panic!("{name}: session backends: {error:?}"));
        assert_cpu_family_backends(&backends, &format!("{name}: session"));

        session
            .wait()
            .unwrap_or_else(|error| panic!("{name}: wait: {error:?}"));

        let first_input = &input_infos[0];
        let target_shape = positive_shape(first_input.shape(), fallback_dim);
        session
            .resize_input_at(0, &target_shape)
            .unwrap_or_else(|error| panic!("{name}: resize input: {error:?}"));
        let resized = session
            .input_info_at(0)
            .unwrap_or_else(|error| panic!("{name}: resized input info: {error:?}"));
        assert_eq!(
            resized.shape().dims(),
            target_shape.as_slice(),
            "{name}: resized shape"
        );

        let after_resize = session
            .stats()
            .unwrap_or_else(|error| panic!("{name}: stats after resize: {error:?}"));
        assert_eq!(after_resize.threads, 1);
        assert!(after_resize.memory_mb.is_finite() && after_resize.memory_mb >= 0.0);
        assert!(after_resize.flops_m.is_finite() && after_resize.flops_m > 0.0);
        assert_eq!(
            after_resize.resize_status,
            ResizeStatus::NeedResize,
            "{name}: weightless template resize state"
        );

        let elements = element_count(&target_shape);
        let data = vec![0.0_f32; elements];
        let error = session
            .run(inputs![data.as_slice()])
            .expect_err("weightless benchmark template must not execute");
        assert_ne!(error.raw_code(), 0, "{name}: run error raw code");

        let tensor = HostTensor::from_slice(target_shape.clone(), first_input.layout(), &data)
            .unwrap_or_else(|error| panic!("{name}: host tensor from slice: {error:?}"));
        assert_eq!(tensor.element_count(), elements);
        assert_eq!(tensor.shape().dims(), target_shape.as_slice());
        let (tensor, values) = std::thread::spawn(move || {
            let values = tensor
                .copy_to_vec::<f32>()
                .expect("host tensor copy_to_vec");
            (tensor, values)
        })
        .join()
        .unwrap_or_else(|_| panic!("{name}: host tensor worker panicked"));
        assert_eq!(values, data, "{name}: host tensor values");
        assert_eq!(tensor.copy_to_vec::<f32>().unwrap(), data);
        drop(session);

        let empty = reloaded
            .create_multipath_session(&[])
            .expect_err("empty multipath configuration must fail");
        assert_eq!(empty.kind(), ErrorKind::InvalidArgument);
        let mut multipath = reloaded
            .create_multipath_session(&[
                SessionConfig::new()
                    .with_backend(Backend::Cpu)
                    .with_threads(1),
                SessionConfig::new()
                    .with_backend(Backend::Cpu)
                    .with_threads(2),
            ])
            .unwrap_or_else(|error| panic!("{name}: create multipath session: {error:?}"));
        assert_eq!(multipath.input_names(), input_names.as_slice());
        assert_eq!(multipath.output_names(), output_names.as_slice());
        let multipath_stats = multipath
            .stats()
            .unwrap_or_else(|error| panic!("{name}: multipath stats: {error:?}"));
        assert_eq!(multipath_stats.threads, 1, "{name}: multipath threads");
        assert!(multipath_stats.flops_m.is_finite() && multipath_stats.flops_m > 0.0);
        let multipath_backends = multipath
            .backends()
            .unwrap_or_else(|error| panic!("{name}: multipath backends: {error:?}"));
        assert_eq!(
            multipath_backends.len(),
            2,
            "{name}: one backend per schedule path: {multipath_backends:?}"
        );
        assert_cpu_family_backends(&multipath_backends, &format!("{name}: multipath"));
        multipath
            .resize_input_at(0, &target_shape)
            .unwrap_or_else(|error| panic!("{name}: multipath resize: {error:?}"));
        multipath
            .wait()
            .unwrap_or_else(|error| panic!("{name}: multipath wait: {error:?}"));

        exercised += 1;
    }

    note(&format!("exercised {exercised} benchmark model(s)"));
    assert!(
        exercised > 0,
        "at least one benchmark model must be exercised"
    );
}

#[test]
fn benchmark_model_advanced_core_features() {
    let _guard = lock_model();
    let Some(dir) = benchmark_models_dir() else {
        note("benchmark models unavailable; skipping advanced benchmark test");
        return;
    };
    let path = dir.join("MobileNetV2_224.mnn");
    if !path.is_file() {
        note("MobileNetV2_224.mnn missing; skipping advanced benchmark test");
        return;
    }

    let options = InterpreterOptions::new()
        .with_mode(SessionMode::Debug)
        .with_mode(SessionMode::BackendFix)
        .with_hint(SessionHint::StrictCheckModel, 1);
    let interpreter = Interpreter::from_file_with_options(&path, &options)
        .expect("load benchmark model with interpreter options");
    let version = interpreter.model_version().expect("model version");
    let biz_code = interpreter.biz_code().expect("business code");
    let uuid = interpreter.uuid().expect("model UUID");
    let buffer = interpreter.model_buffer().expect("model buffer");
    assert!(!buffer.is_empty());
    let reloaded = Interpreter::from_memory_with_options(&buffer, &options)
        .expect("reload benchmark model buffer with options");
    assert_eq!(reloaded.model_version().unwrap(), version);
    assert_eq!(reloaded.biz_code().unwrap(), biz_code);
    assert_eq!(reloaded.uuid().unwrap(), uuid);

    let default_config = SessionConfig::new();
    assert_eq!(default_config.backend(), None);
    assert_eq!(default_config.threads(), None);
    assert_eq!(default_config.precision(), None);
    assert_eq!(default_config.power(), None);
    assert_eq!(default_config.memory(), None);
    assert_eq!(default_config.backup_backend(), None);
    assert_eq!(default_config.backend_flags(), None);
    assert!(default_config.save_tensors().is_empty());
    assert_eq!(default_config.schedule_path(), None);

    let input_name = "input";
    let expected_output = "MobilenetV2/Predictions/Reshape_1";
    let config = SessionConfig::new()
        .with_backend(Backend::Cpu)
        .with_threads(1)
        .with_backup_backend(Backend::Cpu)
        .with_backend_flags(0)
        .with_save_tensors([expected_output]);
    assert_eq!(config.backend(), Some(Backend::Cpu));
    assert_eq!(config.threads(), Some(1));
    assert_eq!(config.backup_backend(), Some(Backend::Cpu));
    assert_eq!(config.backend_flags(), Some(0));
    assert_eq!(config.save_tensors(), &[expected_output.to_owned()]);
    let mut session = interpreter
        .create_session(&config)
        .expect("create session with saved tensors");
    assert_eq!(session.input_names(), &[input_name.to_owned()]);
    assert_eq!(session.output_names(), &[expected_output.to_owned()]);

    let input_shape = [1, 3, 224, 224];
    session
        .resize_input(input_name, &input_shape)
        .expect("resize benchmark input");
    session.resize().expect("explicit session resize");
    assert_eq!(
        session
            .input_info(input_name)
            .expect("input info")
            .shape()
            .dims(),
        &input_shape
    );
    session.wait().expect("wait benchmark session");

    let data = vec![0.0_f32; 3 * 224 * 224];
    let duplicate = session
        .run_with_options(
            inputs![data.as_slice()],
            RunOptions::new().with_outputs([expected_output, expected_output]),
        )
        .expect_err("duplicate output selection must fail");
    assert_eq!(duplicate.kind(), ErrorKind::InvalidArgument);

    let unknown = session
        .run_with_options(
            inputs![data.as_slice()],
            RunOptions::new().with_outputs(["missing-output"]),
        )
        .expect_err("unknown output selection must fail");
    assert_eq!(unknown.kind(), ErrorKind::InvalidArgument);

    let empty_selection = session
        .run_with_options(
            inputs![data.as_slice()],
            RunOptions::new().with_outputs(Vec::<String>::new()),
        )
        .expect_err("weightless template cannot execute");
    assert_ne!(empty_selection.raw_code(), 0);
    drop(session);

    let empty_multipath = reloaded
        .create_multipath_session(&[])
        .expect_err("empty multipath configuration must fail");
    assert_eq!(empty_multipath.kind(), ErrorKind::InvalidArgument);
    let mut multipath = reloaded
        .create_multipath_session(&[SessionConfig::new()
            .with_backend(Backend::Cpu)
            .with_threads(1)])
        .expect("multipath session");
    assert_eq!(multipath.input_names(), &[input_name.to_owned()]);
    assert_eq!(multipath.output_names(), &[expected_output.to_owned()]);
    multipath
        .resize_input(input_name, &input_shape)
        .expect("resize multipath input");
    multipath.wait().expect("wait multipath session");
    drop(multipath);

    for mode in [PathMode::Op, PathMode::Tensor] {
        let path = SchedulePath::new([input_name], [expected_output]).with_mode(mode);
        assert_eq!(path.inputs(), &[input_name.to_owned()]);
        assert_eq!(path.outputs(), &[expected_output.to_owned()]);
        assert_eq!(path.mode(), mode);
        let session = interpreter
            .create_session(
                &SessionConfig::new()
                    .with_backend(Backend::Cpu)
                    .with_threads(1)
                    .with_schedule_path(path),
            )
            .unwrap_or_else(|error| panic!("schedule path mode {mode:?}: {error:?}"));
        assert_eq!(session.input_names(), &[input_name.to_owned()]);
        assert_eq!(session.output_names(), &[expected_output.to_owned()]);
        let stats = session.stats().expect("schedule path stats");
        assert_eq!(stats.threads, 1);
        assert!(stats.flops_m > 0.0);
    }

    let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let cache_path =
        std::env::temp_dir().join(format!("mnnx-bench-cache-{}-{id}.tmp", std::process::id()));
    let external_path = std::env::temp_dir().join(format!(
        "mnnx-bench-external-{}-{id}.bin",
        std::process::id()
    ));
    let _temp = TempFiles(vec![cache_path.clone(), external_path.clone()]);
    let path_options = InterpreterOptions::new()
        .with_cache_file(&cache_path)
        .with_external_file(&external_path);
    assert_eq!(path_options.cache_file(), Some(cache_path.as_path()));
    assert_eq!(path_options.external_file(), Some(external_path.as_path()));
    let path_interpreter = Interpreter::from_file_with_options(&path, &path_options)
        .expect("load with cache and external paths");
    let mut cache_session = path_interpreter
        .create_session(
            &SessionConfig::new()
                .with_backend(Backend::Cpu)
                .with_threads(1),
        )
        .expect("create session with path options");
    if let Err(error) = path_interpreter.update_cache_file(&mut cache_session) {
        assert_ne!(error.raw_code(), 0);
    }
    drop(cache_session);

    for backend in NON_CPU_BACKENDS {
        let config = SessionConfig::new().with_backend(backend).with_threads(1);
        assert_eq!(config.backend(), Some(backend), "{backend:?}");
        match interpreter.create_session(&config) {
            Ok(session) => {
                let backends = session.backends().expect("session backends");
                assert!(
                    !backends.is_empty(),
                    "backend {backend:?}: session must report a backend"
                );
            }
            Err(error) => {
                assert_ne!(
                    error.raw_code(),
                    0,
                    "backend {backend:?} must fail from MNN with a raw code: {error:?}"
                );
            }
        }

        let backup_config = SessionConfig::new()
            .with_backend(Backend::Auto)
            .with_backup_backend(backend)
            .with_threads(1);
        assert_eq!(backup_config.backup_backend(), Some(backend), "{backend:?}");
        match interpreter.create_session(&backup_config) {
            Ok(session) => {
                let backends = session.backends().expect("session backends");
                assert!(
                    !backends.is_empty(),
                    "backup backend {backend:?}: session must report a backend"
                );
            }
            Err(error) => {
                assert_ne!(
                    error.raw_code(),
                    0,
                    "backup backend {backend:?} must fail from MNN with a raw code: {error:?}"
                );
            }
        }
    }

    for backend in [Backend::Cpu, Backend::Auto] {
        let config = SessionConfig::new()
            .with_backend(backend)
            .with_backup_backend(Backend::Cpu)
            .with_threads(1);
        assert_eq!(config.backend(), Some(backend));
        assert_eq!(config.backup_backend(), Some(Backend::Cpu));
        let session = interpreter
            .create_session(&config)
            .unwrap_or_else(|error| panic!("backend {backend:?}: {error:?}"));
        let backends = session.backends().expect("session backends");
        assert_cpu_family_backends(&backends, &format!("backend {backend:?}"));
    }

    for dtype in [DType::Float16, DType::BFloat16] {
        let tensor =
            HostTensor::new([2, 2], dtype, DimensionType::Nhwc).expect("16-bit host tensor");
        assert_eq!(tensor.dtype(), dtype);
        let error = tensor
            .map_read()
            .expect("read map")
            .as_slice::<f32>()
            .expect_err("f32 view mismatch must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }
}

#[test]
fn host_tensor_roundtrip_and_thread_transfer() {
    let data: Vec<f32> = (0..24).map(|index| index as f32 * 0.5).collect();
    let mut tensor = HostTensor::from_slice([2, 3, 4], DimensionType::Nchw, &data)
        .expect("create host tensor from slice");
    assert_eq!(tensor.shape().dims(), &[2, 3, 4]);
    assert_eq!(tensor.dtype(), DType::Float32);
    assert_eq!(tensor.layout(), DimensionType::Nchw);
    assert_eq!(tensor.element_count(), 24);
    assert_eq!(tensor.byte_len(), 96);
    assert_eq!(tensor.copy_to_vec::<f32>().expect("copy_to_vec"), data);

    {
        let view = tensor.map_read().expect("map read");
        assert_eq!(view.dtype(), DType::Float32);
        assert_eq!(view.layout(), DimensionType::Nchw);
        assert_eq!(view.len(), data.len());
        assert!(!view.is_empty());
        assert_eq!(view.as_slice::<f32>().expect("as_slice"), data.as_slice());
        assert!(view.as_slice::<u8>().is_err());
    }
    {
        let mut view = tensor.map_write().expect("map write");
        view.as_mut_slice::<f32>().expect("as_mut_slice")[0] = 99.0;
    }
    let mut expected = data;
    expected[0] = 99.0;
    assert_eq!(tensor.copy_to_vec::<f32>().unwrap(), expected);

    let (tensor, values) = std::thread::spawn(move || {
        let values = tensor.copy_to_vec::<f32>().expect("copy_to_vec on worker");
        (tensor, values)
    })
    .join()
    .expect("host tensor worker thread must not panic");
    assert_eq!(values, expected);
    assert_eq!(tensor.copy_to_vec::<f32>().unwrap(), expected);
}

#[test]
fn weighted_model_combined_inference_workflow() {
    let _guard = lock_model();
    let Some(model) = weighted_model_path() else {
        note("MNNX_TEST_MODEL is unset, empty, or missing; skipping weighted model test");
        return;
    };

    let options = InterpreterOptions::new()
        .with_mode(SessionMode::Debug)
        .with_mode(SessionMode::BackendFix)
        .with_hint(SessionHint::StrictCheckModel, 1);
    let interpreter = Interpreter::from_file_with_options(&model, &options)
        .expect("load weighted model with options");
    let version = interpreter.model_version().expect("model version");
    let biz_code = interpreter.biz_code().expect("business code");
    let uuid = interpreter.uuid().expect("model UUID");
    for text in [&version, &biz_code, &uuid] {
        assert!(!text.contains('\0'), "metadata must not contain NUL");
    }
    let buffer = interpreter.model_buffer().expect("model buffer");
    assert!(!buffer.is_empty(), "model buffer must not be empty");
    let reloaded = Interpreter::from_memory_with_options(&buffer, &options)
        .expect("reload weighted model buffer with options");
    assert_eq!(reloaded.model_version().unwrap(), version);
    assert_eq!(reloaded.biz_code().unwrap(), biz_code);
    assert_eq!(reloaded.uuid().unwrap(), uuid);

    let session_config = SessionConfig::new()
        .with_backend(Backend::Cpu)
        .with_threads(1);
    let mut session = interpreter
        .create_session(&session_config)
        .expect("create weighted session");
    let input_name = session
        .input_names()
        .first()
        .expect("weighted model must declare an input")
        .clone();
    let input_info = session.input_info(&input_name).expect("input info");
    assert_eq!(input_info.dtype(), DType::Float32);
    let fallback = if input_info.shape().dims() == [1, 3, 48, -1] {
        REC_DYNAMIC_WIDTH
    } else {
        DYNAMIC_DIM_FALLBACK
    };
    let shape = positive_shape(input_info.shape(), fallback);
    assert!(shape.iter().all(|&dim| dim > 0));
    session
        .resize_input(&input_name, &shape)
        .expect("resize weighted input");
    session.resize().expect("explicit weighted session resize");
    assert_eq!(
        session
            .input_info(&input_name)
            .expect("resized input info")
            .shape()
            .dims(),
        shape.as_slice()
    );

    let elements = element_count(&shape);
    let data: Vec<f32> = (0..elements)
        .map(|index| {
            let bucket = (index % 37) as f32 - 18.0;
            bucket * 0.001 + ((index / 37) % 5) as f32 * 0.0005
        })
        .collect();

    let baseline = signature_payload(&mut session, &data);
    let baseline_names = session.output_names().to_vec();
    assert_eq!(baseline.len(), baseline_names.len());

    let mut reloaded_session = reloaded
        .create_session(&session_config)
        .expect("create reloaded session");
    reloaded_session
        .resize_input(&input_name, &shape)
        .expect("resize reloaded input");
    reloaded_session
        .resize()
        .expect("explicit reloaded session resize");

    let selected_names: Vec<&str> = baseline_names.iter().rev().map(String::as_str).collect();
    let selected = reloaded_session
        .run_with_options(
            inputs![data.as_slice()],
            RunOptions::new().with_outputs(selected_names.clone()),
        )
        .expect("run selected outputs");
    assert_eq!(selected.names().collect::<Vec<_>>(), selected_names);
    for (selected_index, source_index) in (0..baseline_names.len()).rev().enumerate() {
        let (shape, values) = selected
            .try_extract_tensor_at::<f32>(selected_index)
            .expect("extract selected output");
        let expected = &baseline[source_index];
        assert_eq!(shape, &expected.shape);
        assert_close(values, &expected.values, "selected output");
        let (raw_shape, raw_bytes) = selected
            .try_extract_bytes_at(selected_index)
            .expect("extract selected raw bytes");
        assert_eq!(raw_shape, &expected.shape);
        assert_eq!(raw_bytes.len(), expected.values.len() * 4);
    }
    drop(selected);

    let named = session
        .run(inputs![input_name.as_str() => data.as_slice()])
        .expect("run named input");
    for (index, expected) in baseline.iter().enumerate() {
        let (shape, values) = named
            .try_extract_tensor_at::<f32>(index)
            .expect("extract named output");
        assert_eq!(shape, &expected.shape);
        assert_close(values, &expected.values, "named output");
    }
    drop(named);

    let wrong_dtype = vec![0_u8; elements];
    assert_eq!(
        session
            .run(inputs![wrong_dtype.as_slice()])
            .expect_err("dtype mismatch must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    let wrong_length = vec![0.0_f32; 3];
    assert_eq!(
        session
            .run(inputs![wrong_length.as_slice()])
            .expect_err("length mismatch must fail")
            .kind(),
        ErrorKind::InvalidArgument
    );
    let unknown_output = session
        .run_with_options(
            inputs![data.as_slice()],
            RunOptions::new().with_outputs(["missing-output"]),
        )
        .expect_err("unknown output selection must fail");
    assert_eq!(unknown_output.kind(), ErrorKind::InvalidArgument);

    let recovered = signature_payload(&mut session, &data);
    for (actual, expected) in recovered.iter().zip(&baseline) {
        assert_eq!(actual.shape, expected.shape);
        assert_close(&actual.values, &expected.values, "recovered output");
    }

    drop(session);
    drop(reloaded_session);
    reloaded
        .release_model()
        .expect("release reloaded weighted model");
    interpreter.release_model().expect("release weighted model");
}
