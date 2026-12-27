//! Model-gated LLM token and engine flow tests.
//!
//! Every test in this file requires `MNNX_LLM_MODEL` and skips cleanly when the
//! variable is unset, empty, or points to a missing path. Run model-backed
//! suites serially with `--test-threads=1 --nocapture`.

#![cfg(feature = "llm")]

use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::SystemTime;

use mnnx::error::ErrorKind;
use mnnx::llm::{
    ChatMessage, Llm, LlmConfig, LlmOptions, LlmStatus, MediaPrompt, SamplerConfig, Stage, TokenId,
    Tokenizer, Var,
};

static MODEL_LOCK: Mutex<()> = Mutex::new(());

fn lock_model() -> MutexGuard<'static, ()> {
    MODEL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn env_model_path() -> Option<PathBuf> {
    let value = std::env::var_os("MNNX_LLM_MODEL")?;
    if value.is_empty() {
        eprintln!("skipping LLM test: MNNX_LLM_MODEL is empty");
        return None;
    }
    let path = PathBuf::from(value);
    if path.is_dir() {
        if path.join("config.json").is_file() {
            return Some(path);
        }
        eprintln!("skipping LLM test: MNNX_LLM_MODEL directory has no config.json");
        return None;
    }
    if !path.is_file() {
        eprintln!("skipping LLM test: MNNX_LLM_MODEL points to a missing path");
        return None;
    }
    Some(path)
}

fn open_greedy(path: &Path) -> Llm {
    Llm::open(
        path,
        &LlmOptions::new().with_sampler(SamplerConfig::greedy()),
    )
    .expect("model opens with greedy sampler patch")
}

fn model_directory(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    }
}

fn reset_for_generation(llm: &mut Llm) {
    llm.reset().expect("reset");
    llm.generate_init(None).expect("generate_init");
}

fn greedy_decode(llm: &mut Llm, mut logits: Var, max_tokens: usize) -> Vec<TokenId> {
    let mut tokens = Vec::new();
    for _ in 0..max_tokens {
        let next = llm.sample(&logits).expect("sample");
        if llm.is_stop(next).expect("is_stop") {
            break;
        }
        tokens.push(next);
        if tokens.len() == max_tokens {
            break;
        }
        logits = llm.forward(&[next], false).expect("decode forward");
    }
    tokens
}

fn baseline_decode(llm: &mut Llm, prompt: &[TokenId], max_tokens: usize) -> Vec<TokenId> {
    reset_for_generation(llm);
    let logits = llm.forward(prompt, true).expect("baseline prefill");
    greedy_decode(llm, logits, max_tokens)
}

fn continuation_decode(llm: &mut Llm, max_tokens: usize) -> Vec<TokenId> {
    let mut tokens = Vec::new();
    for _ in 0..max_tokens {
        llm.generate_continuation(1)
            .expect("generate_continuation(1)");
        let context = llm.context().expect("context after continuation step");
        let Some(token) = context.current_token else {
            break;
        };
        if llm.is_stop(token).expect("stop check") {
            break;
        }
        assert_eq!(
            context.status,
            LlmStatus::MaxTokensFinished,
            "continuation step must finish at max tokens"
        );
        tokens.push(token);
    }
    tokens
}

static PREFIX_CACHE_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unique_temp_dir(prefix: &str) -> TempDirGuard {
    let counter = PREFIX_CACHE_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&base).expect("create target tmp dir");
    let nonce = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let path = base.join(format!("{prefix}-{}-{counter}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&path).expect("create temp dir");
    TempDirGuard(path)
}

fn open_prefix_cache_llm(model_path: &Path, cache_dir: &Path) -> Llm {
    let cache_path = cache_dir.to_str().expect("UTF-8 prefix cache dir");
    let options = LlmOptions::new()
        .with_sampler(SamplerConfig::greedy())
        .with_reuse_kv(true)
        .with_kvcache_mmap(true)
        .with_prefix_cache_path(cache_path);
    Llm::open(model_path, &options).expect("open prefix-cache llm")
}

fn open_snapshot_cache_llm(model_path: &Path, cache_dir: &Path) -> Llm {
    let cache_path = cache_dir.to_str().expect("UTF-8 prefix cache dir");
    let tmp_path = cache_dir.join("tmp");
    std::fs::create_dir_all(&tmp_path).expect("create tmp cache dir");
    let options = LlmOptions::new()
        .with_sampler(SamplerConfig::greedy())
        .with_reuse_kv(true)
        .with_kvcache_mmap(true)
        .with_prefix_cache_path(cache_path)
        .with_tmp_path(tmp_path.to_str().expect("UTF-8 tmp cache dir"));
    Llm::open(model_path, &options).expect("open snapshot-cache llm")
}

fn prefix_sync_k_files(dir: &Path, filename: &str) -> Vec<PathBuf> {
    let prefix = format!("{filename}_");
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read prefix cache dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(&prefix) && name.ends_with("_sync.k"))
        })
        .collect();
    files.sort();
    files
}

type PrefixFileSnapshot = Vec<(String, u64, u64, Option<SystemTime>)>;

fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn prefix_group_snapshot(dir: &Path, filename: &str) -> PrefixFileSnapshot {
    let prefix = format!("{filename}_");
    let mut entries: PrefixFileSnapshot = std::fs::read_dir(dir)
        .expect("read prefix cache dir")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(&prefix))
        })
        .map(|path| {
            let metadata = std::fs::metadata(&path).expect("prefix file metadata");
            let bytes = std::fs::read(&path).expect("read prefix file");
            (
                path.file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or_default()
                    .to_string(),
                metadata.len(),
                fnv1a_hash(&bytes),
                metadata.modified().ok(),
            )
        })
        .collect();
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    entries
}

fn assert_logits_var(logits: &mut Var) -> Vec<f32> {
    assert_eq!(logits.dtype().expect("logits dtype"), mnnx::DType::Float32);
    let shape = logits.shape().expect("logits shape");
    assert!(!shape.is_empty(), "logits shape must not be empty");
    let element_count = logits.element_count().expect("logits element count");
    assert!(element_count > 0, "logits must have elements");
    let shape_elements = shape
        .iter()
        .try_fold(1_usize, |total, &dim| {
            total.checked_mul(usize::try_from(dim).ok()?)
        })
        .expect("logits shape must form a positive product");
    assert_eq!(shape_elements, element_count);
    assert!(matches!(
        logits.layout().expect("logits layout"),
        mnnx::DimensionType::Nhwc | mnnx::DimensionType::Nchw | mnnx::DimensionType::Nc4hw4
    ));

    let values = logits.read_f32().expect("read logits").to_vec();
    assert_eq!(values.len(), element_count);
    assert!(values.iter().all(|value| value.is_finite()));
    assert_eq!(logits.to_f32_vec().expect("to_f32_vec"), values);

    let mut cloned = logits.clone();
    assert_eq!(cloned.shape().expect("cloned shape"), shape);
    assert_eq!(cloned.element_count().expect("cloned count"), element_count);
    let cloned_values = cloned.read_f32().expect("cloned read");
    assert_eq!(cloned_values.len(), values.len());
    for (left, right) in cloned_values.iter().zip(&values) {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    values
}

fn assert_same_logits(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len(), "{label}: length mismatch");
    let scale = left
        .iter()
        .chain(right)
        .fold(1.0_f32, |maximum, value| maximum.max(value.abs()));
    let max_diff = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-4 * scale,
        "{label}: max logits difference {max_diff} exceeds tolerance"
    );
}

#[test]
fn llm_open_config_tokenizer_and_templates() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let mut llm = open_greedy(&model_path);

    let capabilities = llm.capabilities().expect("capabilities");
    let config = llm.config().expect("config snapshot");
    assert_eq!(config.sampler_type().expect("sampler_type"), "greedy");
    assert_eq!(capabilities.vision, config.is_visual().expect("is_visual"));
    assert_eq!(capabilities.audio, config.is_audio().expect("is_audio"));
    assert_eq!(
        capabilities.talker,
        config.has_talker().expect("has_talker")
    );
    let _ = config.temperature().expect("temperature");
    let _ = config.max_new_tokens().expect("max_new_tokens");
    let _ = config.system_prompt().expect("system_prompt");
    let _ = config.tokenizer_file().expect("tokenizer_file");
    let _ = config.model_type().expect("model_type");
    let _ = config.use_template().expect("use_template");
    let _ = config.reuse_kv().expect("reuse_kv");

    let dump = llm.dump_config().expect("dump_config");
    assert!(!dump.is_empty());

    // set_config merges into the shared snapshot and is visible to existing and
    // new LlmConfig handles as well as dump_config.
    llm.set_config(r#"{"temperature":0.25,"top_k":7}"#)
        .expect("set_config patch");
    let patched = llm.config().expect("patched config snapshot");
    assert!((patched.temperature().expect("temperature") - 0.25).abs() < 1e-6);
    assert_eq!(patched.top_k().expect("top_k"), 7);
    assert!((config.temperature().expect("shared temperature") - 0.25).abs() < 1e-6);
    let patched_dump = llm.dump_config().expect("patched dump_config");
    assert!(patched_dump.contains("temperature"), "{patched_dump}");

    let tokens = llm
        .tokenizer_encode("Hello", true)
        .expect("tokenizer_encode with special tokens");
    assert!(!tokens.is_empty());
    let plain = llm
        .tokenizer_encode("Hello", false)
        .expect("tokenizer_encode without special tokens");
    assert!(!plain.is_empty());
    let mut decoded = Vec::new();
    for token in &plain {
        decoded.extend(llm.tokenizer_decode(*token).expect("tokenizer_decode"));
    }
    assert!(!decoded.is_empty());

    let multimodal_tokens = llm
        .tokenizer_encode_multimodal(&MediaPrompt::new("Hello"), true)
        .expect("tokenizer_encode_multimodal");
    assert!(!multimodal_tokens.is_empty());

    if llm.has_chat_template().expect("has_chat_template") {
        let rendered = llm
            .apply_chat_template("Hello")
            .expect("apply_chat_template");
        assert!(!rendered.is_empty());
        let messages = [
            ChatMessage::new("user", "Hello"),
            ChatMessage::new("assistant", "Hi"),
        ];
        let rendered_messages = llm
            .apply_chat_template_messages(&messages)
            .expect("apply_chat_template_messages");
        assert!(!rendered_messages.is_empty());
    } else {
        eprintln!("skipping chat template assertions: model has no chat template");
    }

    // Recoverable argument validation errors happen before native calls.
    let error = llm
        .tokenizer_encode("bad\0text", true)
        .expect_err("NUL text must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = llm
        .apply_chat_template("bad\0text")
        .expect_err("NUL template content must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    let error = llm
        .set_config("bad\0json")
        .expect_err("NUL config patch must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    let error = llm
        .generate_init(Some("bad\0end"))
        .expect_err("NUL end string must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
}

#[test]
fn llm_manual_forward_sample_and_generate_flow() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let mut llm = open_greedy(&model_path);

    let has_template = llm.has_chat_template().expect("has_chat_template");
    let prompt = if has_template {
        llm.apply_chat_template("Hello")
            .expect("apply_chat_template")
    } else {
        "Hello".to_string()
    };
    let prompt_tokens = llm
        .tokenizer_encode(&prompt, !has_template)
        .expect("tokenizer_encode prompt");
    assert!(!prompt_tokens.is_empty());

    // Manual prefill forward -> sample -> decode forward -> sample.
    llm.reset().expect("reset");
    llm.generate_init(Some("\n")).expect("generate_init");
    let initial = llm.context().expect("initial context");
    assert_eq!(initial.status, LlmStatus::Running);
    assert_eq!(initial.current_token, None);

    let logits = llm.forward(&prompt_tokens, true).expect("prefill forward");
    let element_count = logits.element_count().expect("logits element count");
    assert!(element_count > 0);
    let first_token = llm.sample(&logits).expect("sample after prefill");
    if element_count > 1 {
        let _ = llm
            .sample_range(&logits, 1, element_count - 1)
            .expect("sample suffix range");
        let zero_offset = llm
            .sample_range(&logits, 0, 1)
            .expect("zero offset follows MNN full-tensor sampling");
        let _ = llm
            .is_stop(zero_offset)
            .expect("is_stop zero-offset sample");
    }
    let error = llm
        .sample_range(&logits, 0, element_count + 1)
        .expect_err("out-of-bounds range must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = llm
        .sample_range(&logits, usize::MAX, 0)
        .expect_err("out-of-range offset must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    let _ = llm.is_stop(first_token).expect("is_stop");

    let decode_logits = llm.forward(&[first_token], false).expect("decode forward");
    let _ = llm.sample(&decode_logits).expect("sample after decode");

    let manual_context = llm.context().expect("manual context");
    assert_eq!(manual_context.status, LlmStatus::Running);
    assert!(manual_context.all_seq_len >= prompt_tokens.len());
    let history = llm.history_tokens().expect("history tokens");
    assert!(!history.is_empty());

    let error = llm
        .forward(&[], true)
        .expect_err("empty forward tokens must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = llm
        .generate(&[], Some(1))
        .expect_err("empty generate tokens must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    let out_of_range = TokenId::new(i32::MAX).expect("non-negative token id");
    for (label, result) in [
        ("forward", llm.forward(&[out_of_range], true).map(|_| ())),
        (
            "generate",
            llm.generate(&[out_of_range], Some(1)).map(|_| ()),
        ),
    ] {
        let error = result.expect_err("out-of-vocabulary token must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{label}");
        assert_eq!(error.raw_code(), -1, "{label}");
    }

    // MNN's token generation loop.
    llm.reset().expect("reset before generate");
    llm.generate_init(None)
        .expect("generate_init before generate");
    let generated = llm
        .generate(&prompt_tokens, Some(2))
        .expect("generate tokens");
    assert!(!generated.is_empty());
    assert!(generated.len() <= 2);
    let output_tokens = llm.output_tokens().expect("output tokens");
    assert_eq!(output_tokens, generated);
    let history_after = llm.history_tokens().expect("history after generate");
    assert!(!history_after.is_empty());
    let history_count = llm.current_history().expect("current_history");
    assert!(history_count > 0);
    let _ = llm.stoped().expect("stoped");
    let generated_context = llm.context().expect("context after generate");
    assert!(generated_context.current_token.is_some());
    assert!(
        generated_context.status == LlmStatus::NormalFinished
            || generated_context.status == LlmStatus::MaxTokensFinished
    );

    let error = llm
        .generate(&prompt_tokens, Some(usize::MAX))
        .expect_err("overflowing max_new_tokens must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    let error = llm
        .erase_history(2, 1)
        .expect_err("begin > end must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    llm.erase_history(0, history_count)
        .expect("erase full history");
    let error = llm
        .set_kv_cache_info(0, history_count, Some(&[1]))
        .expect_err("odd reserve pair count must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    llm.set_kv_cache_info(0, history_count, Some(&[0, 0]))
        .expect("set_kv_cache_info with reserve pair");
    llm.reset().expect("reset after reserve update");
    llm.set_kv_cache_info(0, history_count, None)
        .expect("set_kv_cache_info");
    llm.switch_mode(Stage::Prefill).expect("switch to prefill");
    llm.switch_mode(Stage::Decode).expect("switch to decode");
    let _ = llm.reuse_kv().expect("reuse_kv");
}

#[test]
fn llm_config_snapshot_getters_and_errors() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let directory = model_directory(&model_path);

    let config = LlmConfig::open(&model_path).expect("open config snapshot");
    let cloned = config.clone();
    let dump = config.dump_json().expect("dump config snapshot");
    assert!(!dump.is_empty(), "config dump must not be empty");

    let _ = config.sampler_type().expect("sampler_type");
    let _ = config.temperature().expect("temperature");
    let _ = config.top_k().expect("top_k");
    let _ = config.top_p().expect("top_p");
    let _ = config.min_p().expect("min_p");
    let _ = config.tfs_z().expect("tfs_z");
    let _ = config.typical().expect("typical");
    let _ = config.repetition_penalty().expect("repetition_penalty");
    let _ = config.presence_penalty().expect("presence_penalty");
    let _ = config.frequency_penalty().expect("frequency_penalty");
    let _ = config.penalty_window().expect("penalty_window");
    let _ = config.ngram().expect("ngram");
    let _ = config.ngram_factor().expect("ngram_factor");
    let _ = config.penalty_sampler().expect("penalty_sampler");
    let _ = config.max_new_tokens().expect("max_new_tokens");
    let _ = config.max_all_tokens().expect("max_all_tokens");
    let _ = config.system_prompt().expect("system_prompt");
    let tokenizer_file = config.tokenizer_file().expect("tokenizer_file");
    assert!(!tokenizer_file.is_empty());
    let _ = config.model_type().expect("model_type");
    let is_visual = config.is_visual().expect("is_visual");
    let is_audio = config.is_audio().expect("is_audio");
    let has_talker = config.has_talker().expect("has_talker");
    let _ = config.use_template().expect("use_template");
    let _ = config.reuse_kv().expect("reuse_kv");
    let _ = config.prompt_cache().expect("prompt_cache");
    let _ = config.kvcache_mmap().expect("kvcache_mmap");
    let _ = config.prefix_cache_path().expect("prefix_cache_path");
    let _ = config.tmp_path().expect("tmp_path");
    let _ = config.attention_mode().expect("attention_mode");
    assert_eq!(
        cloned.system_prompt().unwrap(),
        config.system_prompt().unwrap()
    );

    let llm = open_greedy(&model_path);
    let capabilities = llm.capabilities().expect("capabilities");
    assert_eq!(capabilities.vision, is_visual);
    assert_eq!(capabilities.audio, is_audio);
    assert_eq!(capabilities.talker, has_talker);
    let llm_config = llm.config().expect("llm config snapshot");
    assert_eq!(llm_config.sampler_type().expect("sampler_type"), "greedy");
    assert_eq!(
        llm_config.system_prompt().expect("system_prompt"),
        config.system_prompt().expect("system_prompt")
    );

    let patched_options = LlmOptions::new()
        .with_backend(mnnx::Backend::Cpu)
        .with_threads(1)
        .with_prompt_cache(true)
        .with_prefix_cache_path("prefixcache")
        .with_sampler(SamplerConfig::greedy().with_max_new_tokens(12));
    let mut patched = Llm::open(&directory, &patched_options).expect("open patched llm");
    let patched_config = patched.config().expect("patched config");
    assert_eq!(
        patched_config.sampler_type().expect("sampler_type"),
        "greedy"
    );
    assert_eq!(patched_config.max_new_tokens().expect("max_new_tokens"), 12);
    assert!(patched_config.prompt_cache().expect("prompt_cache"));
    assert_eq!(
        patched_config
            .prefix_cache_path()
            .expect("prefix_cache_path"),
        "prefixcache"
    );
    assert!(
        patched
            .dump_config()
            .expect("patched dump")
            .contains("max_new_tokens")
    );

    drop(llm);
    drop(patched);

    let error = LlmConfig::open("bad\0path").expect_err("NUL config path");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let missing = std::env::temp_dir().join(format!("mnnx-missing-config-{}", std::process::id()));
    let error = LlmConfig::open(&missing).expect_err("missing config path");
    assert_eq!(error.kind(), ErrorKind::OperationFailed);
    assert_eq!(error.raw_code(), -4);

    let error = Llm::open("bad\0model", &LlmOptions::new()).expect_err("NUL LLM path");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = Llm::open(&missing, &LlmOptions::new()).expect_err("missing LLM path");
    assert_eq!(error.kind(), ErrorKind::OperationFailed);
    assert_eq!(error.raw_code(), -4);

    let bad_options =
        LlmOptions::new().with_sampler(SamplerConfig::new().with_temperature(f32::NAN));
    let error = Llm::open(&directory, &bad_options).expect_err("NaN option must fail early");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    let error = Tokenizer::open_model("bad\0model").expect_err("NUL tokenizer path");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = Tokenizer::open_model(&missing).expect_err("missing tokenizer model");
    assert_eq!(error.kind(), ErrorKind::OperationFailed);
    assert_eq!(error.raw_code(), -4);
}

#[test]
fn standalone_tokenizer_parity_and_templates() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let directory = model_directory(&model_path);

    let mut llm = Llm::open(&directory, &LlmOptions::new()).expect("open model");
    let mut tokenizer = Tokenizer::open_model(&directory).expect("open model tokenizer");
    let mut config_tokenizer =
        Tokenizer::open_model(&model_path).expect("open tokenizer from configured path");
    let config = llm.config().expect("config snapshot");
    let system_prompt = config.system_prompt().expect("system_prompt");
    assert_eq!(tokenizer.system_prompt(), system_prompt);
    assert_eq!(config_tokenizer.system_prompt(), system_prompt);

    let prompt = "Hello, world!";
    for add_special in [false, true] {
        let from_llm = llm
            .tokenizer_encode(prompt, add_special)
            .expect("LLM tokenizer encode");
        let standalone = tokenizer
            .encode(prompt, add_special)
            .expect("standalone encode");
        assert_eq!(
            standalone, from_llm,
            "standalone tokenizer must match Llm tokenizer (add_special={add_special})"
        );
        assert!(!standalone.is_empty());
        assert_eq!(
            config_tokenizer
                .encode(prompt, add_special)
                .expect("config-path encode"),
            standalone
        );
        assert_eq!(
            llm.tokenizer_encode(prompt, add_special)
                .expect("repeat LLM encode"),
            from_llm
        );
        assert_eq!(
            tokenizer
                .encode(prompt, add_special)
                .expect("repeat encode"),
            standalone
        );

        for &token in standalone.iter().take(4) {
            let standalone_bytes = tokenizer.decode(token).expect("standalone decode");
            let llm_bytes = llm.tokenizer_decode(token).expect("LLM decode");
            assert_eq!(
                standalone_bytes,
                llm_bytes,
                "token bytes must match for token {}",
                token.get()
            );
            let _ = tokenizer.is_stop(token).expect("is_stop");
            let _ = tokenizer.is_special(token).expect("is_special");
        }
        assert!(
            !tokenizer
                .decode_many(&standalone)
                .expect("decode_many")
                .is_empty()
        );
    }
    assert!(
        tokenizer
            .decode_many(&[])
            .expect("empty decode_many")
            .is_empty()
    );

    let error = tokenizer
        .encode("bad\0text", false)
        .expect_err("NUL standalone text must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = TokenId::new(-1).expect_err("negative token ID must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    let has_template = tokenizer.has_chat_template().expect("template flag");
    assert_eq!(
        has_template,
        llm.has_chat_template().expect("LLM template flag")
    );
    if has_template {
        let template = tokenizer.chat_template().expect("chat template");
        assert!(!template.is_empty());
        let _ = tokenizer.chat_template_eos().expect("chat template eos");
        let rendered_llm = llm
            .apply_chat_template("你好")
            .expect("LLM template render");
        let rendered_standalone = tokenizer
            .apply_chat_template_user("你好", tokenizer.system_prompt())
            .expect("standalone user template");
        assert_eq!(rendered_llm, rendered_standalone);
        assert!(rendered_llm.contains("你好"), "{rendered_llm:?}");

        let messages = [ChatMessage::new("user", "你好")];
        let rendered_messages = llm
            .apply_chat_template_messages(&messages)
            .expect("LLM message template");
        let rendered_messages_standalone = tokenizer
            .apply_chat_template(&messages, true)
            .expect("standalone message template");
        assert_eq!(rendered_messages, rendered_messages_standalone);
        assert!(rendered_messages.contains("你好"));
        assert_eq!(
            tokenizer
                .encode(&rendered_llm, false)
                .expect("encode rendered"),
            llm.tokenizer_encode(&rendered_llm, false)
                .expect("LLM encode rendered")
        );
    } else {
        let rendered_llm = llm.apply_chat_template("你好").expect("LLM fallback");
        let rendered_standalone = tokenizer
            .apply_chat_template_user("你好", tokenizer.system_prompt())
            .expect("standalone fallback");
        assert_eq!(rendered_llm, rendered_standalone);
        assert!(rendered_llm.contains("你好"));
    }

    tokenizer
        .set_chat_template("USER:{{ messages[0].content }}", "<eos>", "{}")
        .expect("set custom template");
    assert!(tokenizer.has_chat_template().expect("configured template"));
    assert_eq!(
        tokenizer
            .apply_chat_template_user("hello", "")
            .expect("render custom user template"),
        "USER:hello"
    );
    assert_eq!(
        tokenizer
            .apply_chat_template(&[ChatMessage::new("user", "hello")], false)
            .expect("render custom message template"),
        "USER:hello"
    );

    tokenizer
        .set_chat_template("{{ custom }}", "<eos>", "{}")
        .expect("set context template");
    tokenizer
        .set_chat_template_context(r#"{"custom":"ctx"}"#)
        .expect("set template context");
    assert_eq!(
        tokenizer
            .apply_chat_template_user("hello", "")
            .expect("render context template"),
        "ctx"
    );

    for (label, result) in [
        (
            "NUL set_chat_template",
            tokenizer
                .set_chat_template("bad\0template", "<eos>", "{}")
                .err(),
        ),
        (
            "NUL set context",
            tokenizer.set_chat_template_context("bad\0json").err(),
        ),
        (
            "NUL apply messages",
            tokenizer
                .apply_chat_template(&[ChatMessage::new("bad\0role", "hello")], false)
                .err(),
        ),
        (
            "NUL apply user",
            tokenizer
                .apply_chat_template_user("hello", "bad\0system")
                .err(),
        ),
    ] {
        let error = result.unwrap_or_else(|| panic!("{label} must fail"));
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{label}");
        assert_eq!(error.raw_code(), -1, "{label}");
    }

    tokenizer
        .set_chat_template("", "<eos>", "{}")
        .expect("clear chat template");
    assert!(!tokenizer.has_chat_template().expect("cleared template"));
    assert_eq!(
        tokenizer
            .apply_chat_template_user("hello", "")
            .expect("no-template fallback after clear"),
        "hello"
    );

    let mut raw_tokenizer_checked = false;
    for name in ["tokenizer.mtok", "tokenizer.txt"] {
        let raw_path = directory.join(name);
        if raw_path.is_file() {
            let mut raw_tokenizer = Tokenizer::open(&raw_path).expect("open raw tokenizer");
            assert_eq!(raw_tokenizer.system_prompt(), "");
            assert_eq!(
                raw_tokenizer.encode(prompt, true).expect("raw encode"),
                Tokenizer::open_model(&directory)
                    .expect("model tokenizer")
                    .encode(prompt, true)
                    .expect("model encode")
            );
            raw_tokenizer_checked = true;
            break;
        }
    }
    if !raw_tokenizer_checked {
        eprintln!(
            "skipping raw tokenizer parity: neither tokenizer.mtok nor tokenizer.txt exists in {}",
            directory.display()
        );
    }
}

#[test]
fn sampler_modes_and_config_patch_errors() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let directory = model_directory(&model_path);

    let options = LlmOptions::new()
        .with_backend(mnnx::Backend::Cpu)
        .with_threads(1)
        .with_sampler(
            SamplerConfig::greedy()
                .with_max_new_tokens(24)
                .with_max_all_tokens(256),
        );
    let mut llm = Llm::open(&directory, &options).expect("open patched LLM");
    let config = llm.config().expect("config");
    assert_eq!(config.sampler_type().expect("sampler_type"), "greedy");
    assert_eq!(config.max_new_tokens().expect("max_new_tokens"), 24);
    assert_eq!(config.max_all_tokens().expect("max_all_tokens"), 256);
    let dump = llm.dump_config().expect("dump");
    assert!(dump.contains("sampler_type"));
    assert!(dump.contains("greedy"));
    assert!(dump.contains("max_new_tokens"));

    llm.set_config(r#"{"max_new_tokens":32,"temperature":0.75}"#)
        .expect("valid patch");
    let config = llm.config().expect("config after patch");
    assert_eq!(config.max_new_tokens().expect("max_new_tokens"), 32);
    assert!((config.temperature().expect("temperature") - 0.75).abs() < 1e-6);
    assert!(
        llm.dump_config()
            .expect("dump after patch")
            .contains("max_new_tokens")
    );

    // MNN owns JSON parsing: malformed patches may be ignored by MNN or
    // rejected by the shim, but they must not alter the configuration.
    for invalid in ["", "not json", "{"] {
        if let Err(error) = llm.set_config(invalid) {
            assert_ne!(error.raw_code(), 0, "input {invalid:?}");
        }
        assert_eq!(
            llm.config()
                .expect("config after invalid patch")
                .max_new_tokens()
                .expect("max_new_tokens"),
            32,
            "invalid patch {invalid:?} must not alter config"
        );
    }
    let error = llm
        .set_config("bad\0json")
        .expect_err("NUL config must be rejected before native calls");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    let prompt = llm.tokenizer_encode("Hello", true).expect("encode prompt");
    reset_for_generation(&mut llm);
    let mut logits = llm.forward(&prompt, true).expect("prefill");
    let first_logits = logits.to_f32_vec().expect("snapshot logits");
    let first = llm.sample(&logits).expect("greedy sample");
    let second = llm.sample(&logits).expect("repeated greedy sample");
    assert_eq!(first, second, "greedy sampling must be deterministic");

    let element_count = logits.element_count().expect("logits elements");
    assert!(element_count > 1);
    let full_range = llm
        .sample_range(&logits, 0, element_count)
        .expect("full range sample");
    assert_eq!(full_range, first);
    let zero_offset = llm
        .sample_range(&logits, 0, 1)
        .expect("zero offset samples the full tensor");
    assert_eq!(zero_offset, first);
    let zero_size = llm
        .sample_range(&logits, 1, 0)
        .expect("zero size falls back to full-tensor sampling");
    assert_eq!(zero_size, first);
    let suffix = llm
        .sample_range(&logits, 1, element_count - 1)
        .expect("suffix range sample");
    assert!(suffix.get() >= 0);

    for (offset, size, label) in [
        (0, element_count + 1, "oversized range"),
        (1, element_count, "crossing suffix range"),
        (usize::MAX, 0, "oversized offset"),
        (0, usize::MAX, "oversized size"),
    ] {
        let error = llm.sample_range(&logits, offset, size).expect_err(label);
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{label}");
        assert_eq!(error.raw_code(), -1, "{label}");
    }

    reset_for_generation(&mut llm);
    let mut second_logits = llm.forward(&prompt, true).expect("second prefill");
    let second_logits = second_logits.to_f32_vec().expect("snapshot second logits");
    assert_same_logits(&first_logits, &second_logits, "greedy prefill logits");

    let stochastic_options = LlmOptions::new().with_sampler(
        SamplerConfig::new()
            .with_sampler_type("temperature")
            .with_top_k(5)
            .with_temperature(0.8)
            .with_max_new_tokens(2),
    );
    let mut stochastic = Llm::open(&directory, &stochastic_options).expect("open stochastic LLM");
    let stochastic_config = stochastic.config().expect("stochastic config");
    assert_eq!(
        stochastic_config.sampler_type().expect("sampler_type"),
        "temperature"
    );
    assert_eq!(stochastic_config.top_k().expect("top_k"), 5);
    assert!((stochastic_config.temperature().expect("temperature") - 0.8).abs() < 1e-6);
    let prompt = stochastic
        .tokenizer_encode("Hello", true)
        .expect("tokenize stochastic prompt");
    reset_for_generation(&mut stochastic);
    let logits = stochastic
        .forward(&prompt, true)
        .expect("stochastic prefill");
    let sampled = stochastic.sample(&logits).expect("stochastic sample");
    assert!(sampled.get() >= 0);
}

#[test]
fn history_erase_and_error_recovery() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let directory = model_directory(&model_path);

    let mut llm = open_greedy(&directory);
    let prompt_one = llm.tokenizer_encode("Hello", true).expect("tokenize first");
    let prompt_two = llm
        .tokenizer_encode("World", true)
        .expect("tokenize second");
    assert!(!prompt_one.is_empty());
    assert!(!prompt_two.is_empty());

    reset_for_generation(&mut llm);
    let mut logits = llm.forward(&prompt_one, true).expect("prefill first");
    let _ = assert_logits_var(&mut logits);
    assert_eq!(llm.history_tokens().expect("history"), prompt_one);
    assert_eq!(
        llm.current_history().expect("history count"),
        prompt_one.len()
    );
    assert!(llm.output_tokens().expect("output tokens").is_empty());

    let first = llm.sample(&logits).expect("sample token");
    let _ = llm.is_stop(first).expect("is_stop");
    let _ = llm.forward(&[first], false).expect("decode sample");
    let mut expected_history = prompt_one.clone();
    expected_history.push(first);
    assert_eq!(
        llm.history_tokens().expect("history after decode"),
        expected_history
    );
    assert_eq!(
        llm.current_history().expect("history count after decode"),
        expected_history.len()
    );
    assert!(!llm.stoped().expect("stoped"));

    let error = llm
        .erase_history(3, 2)
        .expect_err("begin greater than end must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = llm
        .erase_history(usize::MAX, 0)
        .expect_err("reversed oversized history must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    let current = llm.current_history().expect("history count");
    llm.erase_history(0, current).expect("erase full history");
    let logits = llm
        .forward(&prompt_two, true)
        .expect("prefill second prompt");
    assert_eq!(
        llm.history_tokens().expect("history after erase"),
        prompt_two
    );
    assert_eq!(
        llm.current_history().expect("history count"),
        prompt_two.len()
    );

    let baseline_max_new_tokens = llm
        .config()
        .expect("config before invalid patch")
        .max_new_tokens()
        .expect("max_new_tokens");
    let error = llm
        .tokenizer_encode("before\0after", false)
        .expect_err("NUL text must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    if let Err(error) = llm.set_config("not json") {
        assert_ne!(error.raw_code(), 0);
    }
    assert_eq!(
        llm.config()
            .expect("config after invalid patch")
            .max_new_tokens()
            .expect("max_new_tokens"),
        baseline_max_new_tokens
    );
    let error = llm
        .generate(&prompt_two, Some(usize::MAX))
        .expect_err("oversized max_new_tokens must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = llm
        .sample_range(&logits, 0, usize::MAX)
        .expect_err("oversized sample range must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = llm
        .forward(&[], true)
        .expect_err("empty forward tokens must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = llm
        .generate(&[], Some(1))
        .expect_err("empty generate tokens must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    llm.set_kv_cache_info(0, prompt_two.len(), None)
        .expect("set_kv_cache_info");
    llm.switch_mode(Stage::Prefill).expect("switch to prefill");
    llm.switch_mode(Stage::Decode).expect("switch to decode");
    let _ = llm.reuse_kv().expect("reuse_kv");

    reset_for_generation(&mut llm);
    let logits = llm
        .forward(&prompt_two, true)
        .expect("prefill after errors");
    let recovered = greedy_decode(&mut llm, logits, 2);
    assert!(
        !recovered.is_empty(),
        "generation must recover after rejected arguments"
    );
    llm.set_config(r#"{"max_new_tokens":16}"#)
        .expect("valid patch after rejected patch");
    assert_eq!(
        llm.config()
            .expect("config after recovery")
            .max_new_tokens()
            .expect("max_new_tokens"),
        16
    );
}

#[test]
fn llm_response_overloads_and_callback_streaming() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let options = || {
        LlmOptions::new()
            .with_sampler(SamplerConfig::greedy())
            .with_prompt_cache(true)
            .with_reuse_kv(true)
            .with_kvcache_mmap(false)
    };

    let mut llm = Llm::open(&model_path, &options()).expect("open response llm");
    let tokens = llm.tokenizer_encode("Hello", true).expect("encode prompt");
    assert!(!tokens.is_empty());
    let buffered = llm
        .response_tokens(&tokens, Some(""), Some(2))
        .expect("response_tokens");
    assert!(
        !buffered.is_empty(),
        "response_tokens must produce output bytes"
    );
    assert!(
        !llm.output_tokens().expect("output_tokens").is_empty(),
        "response_tokens must record generated tokens"
    );
    let context = llm.context().expect("context after response_tokens");
    assert_eq!(context.prompt_len, tokens.len());
    assert!(context.prefill_us > 0, "prefill timing must be recorded");
    assert!(context.all_seq_len >= tokens.len());
    assert!(matches!(
        context.status,
        LlmStatus::NormalFinished | LlmStatus::MaxTokensFinished
    ));
    llm.reset()
        .expect("reset before raw generate after response");
    let generated_after_response = llm
        .generate(&tokens, Some(1))
        .expect("raw generate after response");
    assert!(
        !generated_after_response.is_empty(),
        "raw generate after response must succeed without a dangling output stream"
    );
    drop(llm);

    let mut streamed = Llm::open(&model_path, &options()).expect("open second response llm");
    let mut chunks = Vec::new();
    let mut callback_calls = 0_usize;
    streamed
        .response_tokens_with_callback(&tokens, Some(""), Some(2), |chunk| {
            callback_calls += 1;
            chunks.extend_from_slice(chunk);
        })
        .expect("response_tokens_with_callback");
    assert!(callback_calls > 0, "callback must receive output chunks");
    assert_eq!(
        chunks, buffered,
        "callback chunks must equal buffered output for greedy generation"
    );

    streamed.reset().expect("reset before response_text");
    let text_reply = streamed
        .response_text("Hello", Some(""), Some(1))
        .expect("response_text");
    assert!(
        !text_reply.is_empty(),
        "response_text must produce output bytes"
    );
    streamed
        .reset()
        .expect("reset before streaming response_text");
    let mut text_chunks = Vec::new();
    streamed
        .response_text_with_callback("Hello", Some(""), Some(1), |chunk| {
            text_chunks.extend_from_slice(chunk);
        })
        .expect("response_text_with_callback");
    assert_eq!(
        text_chunks, text_reply,
        "text callback chunks must equal buffered output for greedy generation"
    );

    streamed
        .reset()
        .expect("reset before first messages response");
    let first_messages = [ChatMessage::new("user", "Hello")];
    let first_reply = streamed
        .response_messages(&first_messages, Some(""), Some(1))
        .expect("first response_messages");
    assert!(
        !first_reply.is_empty(),
        "first response_messages must produce output bytes"
    );
    let first_context = streamed
        .context()
        .expect("context after first messages response");
    let mut messages = first_messages.to_vec();
    messages.push(ChatMessage::new(
        "assistant",
        String::from_utf8_lossy(&first_reply).into_owned(),
    ));
    messages.push(ChatMessage::new("user", "Again"));
    let second_prompt_tokens = {
        let rendered = streamed
            .apply_chat_template_messages(&messages)
            .expect("render second messages");
        let add_special = !streamed.has_chat_template().expect("has_chat_template");
        streamed
            .tokenizer_encode(&rendered, add_special)
            .expect("encode second messages")
            .len()
    };
    let second_reply = streamed
        .response_messages(&messages, Some(""), Some(1))
        .expect("second response_messages");
    assert!(
        !second_reply.is_empty(),
        "second response_messages must produce output bytes"
    );
    let second_context = streamed
        .context()
        .expect("context after second messages response");
    assert!(
        second_context.all_seq_len > first_context.all_seq_len,
        "second turn must grow MNN's sequence length"
    );
    assert!(
        second_context.prompt_len < second_prompt_tokens,
        "second turn must reuse the prompt-cache prefix (eval {} of {})",
        second_context.prompt_len,
        second_prompt_tokens
    );

    streamed
        .reset()
        .expect("reset before messages callback response");
    let mut message_chunks = Vec::new();
    streamed
        .response_messages_with_callback(&first_messages, Some(""), Some(1), |chunk| {
            message_chunks.extend_from_slice(chunk);
        })
        .expect("response_messages_with_callback");
    assert_eq!(
        message_chunks, first_reply,
        "messages callback chunks must equal buffered output for greedy generation"
    );

    streamed.reset().expect("reset before callback panic test");
    let panic_outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        let _ = streamed.response_text_with_callback("Hello", Some(""), Some(1), |_chunk| {
            panic!("callback panic");
        });
    }));
    let payload = panic_outcome.expect_err("callback panic must resume after response");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"callback panic"),
        "resumed payload must be the original panic"
    );
    let after_panic = streamed.context().expect("context after callback panic");
    assert!(
        matches!(
            after_panic.status,
            LlmStatus::NormalFinished | LlmStatus::MaxTokensFinished
        ),
        "response must still complete when callback panics"
    );
    streamed.reset().expect("reset after callback panic");
    let recovered = streamed
        .response_text("Hello", Some(""), Some(1))
        .expect("response after callback panic");
    assert!(
        !recovered.is_empty(),
        "handle must remain usable after callback panic"
    );

    let mut synced = messages.clone();
    synced.push(ChatMessage::new(
        "assistant",
        String::from_utf8_lossy(&second_reply).into_owned(),
    ));
    streamed
        .sync_prompt_cache(&synced)
        .expect("sync_prompt_cache");

    for (label, error) in [
        (
            "tokens NUL end_with",
            streamed
                .response_tokens(&tokens, Some("bad\0end"), Some(1))
                .expect_err("NUL end_with must be rejected"),
        ),
        (
            "tokens empty",
            streamed
                .response_tokens(&[], Some(""), Some(1))
                .expect_err("empty tokens must be rejected"),
        ),
        (
            "tokens max overflow",
            streamed
                .response_tokens(&tokens, Some(""), Some(usize::MAX))
                .expect_err("usize::MAX max_new_tokens must be rejected"),
        ),
        (
            "text NUL text",
            streamed
                .response_text("bad\0text", Some(""), Some(1))
                .expect_err("NUL response text must be rejected"),
        ),
        (
            "text max overflow",
            streamed
                .response_text("Hello", None, Some(usize::MAX))
                .expect_err("usize::MAX max_new_tokens must be rejected"),
        ),
        (
            "messages NUL content",
            streamed
                .response_messages(
                    &[ChatMessage::new("user", "bad\0content")],
                    Some(""),
                    Some(1),
                )
                .expect_err("NUL message content must be rejected"),
        ),
    ] {
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{label}");
        assert_eq!(error.raw_code(), -1, "{label}");
    }

    assert!(
        !streamed
            .set_prefix_cache_file("unused", 0)
            .expect("prefix cache query"),
        "prefix cache requires kvcache_mmap and must report false without error"
    );
    let _has_linear = streamed
        .prefix_cache_has_linear_attention()
        .expect("prefix cache layout query");
    let error = streamed
        .save_prefix_cache_file("")
        .expect_err("empty snapshot filename must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = streamed
        .save_prefix_cache_file("bad\0name")
        .expect_err("NUL snapshot filename must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let error = streamed
        .save_prefix_cache_file("unused")
        .expect_err("snapshot save requires kvcache_mmap");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
    let error = streamed
        .load_prefix_cache_file("", &tokens)
        .expect_err("empty snapshot filename must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    let error = streamed
        .load_prefix_cache_file("unused", &[])
        .expect_err("empty base token history must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    let error = streamed
        .load_prefix_cache_file("unused", &tokens)
        .expect_err("fast restore requires kvcache_mmap");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
}

#[test]
fn generate_continuation_steps_after_prefill_only_response() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let options = LlmOptions::new()
        .with_sampler(SamplerConfig::greedy())
        .with_prompt_cache(true)
        .with_reuse_kv(true);
    let mut llm = Llm::open(&model_path, &options).expect("open continuation llm");
    let messages = [ChatMessage::new("user", "Hello")];
    llm.response_messages(&messages, Some(""), Some(0))
        .expect("prefill-only response");
    let mut tokens = Vec::new();
    for _ in 0..8 {
        llm.generate_continuation(1)
            .expect("continuation generation step");
        let context = llm.context().expect("context after continuation step");
        let Some(token) = context.current_token else {
            break;
        };
        if llm.is_stop(token).expect("stop check") {
            break;
        }
        tokens.push(token);
    }
    assert!(
        !tokens.is_empty(),
        "continuation steps must sample at least one non-stop token"
    );
    let mut decoded = Vec::new();
    for token in &tokens {
        decoded.extend(llm.tokenizer_decode(*token).expect("decode sampled token"));
    }
    assert!(
        !decoded.is_empty(),
        "sampled tokens must decode to non-empty bytes"
    );
    let overflow = llm
        .generate_continuation(usize::MAX)
        .expect_err("usize::MAX must be rejected");
    assert_eq!(overflow.kind(), ErrorKind::InvalidArgument);
    assert_eq!(overflow.raw_code(), -1);
}

/// Verifies MNN's two-stage disk prefix-cache protocol across fresh writes,
/// in-place entry switches, and a reopened handle.
#[test]
fn prefix_cache_file_two_stage_switch_and_reload() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let cache_dir = unique_temp_dir("mnnx-prefix-cache");
    let cache_root = cache_dir.0.as_path();

    let mut llm = open_prefix_cache_llm(&model_path, cache_root);

    let text_a = "The quick brown fox jumps over the lazy dog while counting every green tree beside the winding river and watching the silver fish swim beneath the old wooden bridge.";
    let text_b = "A sturdy metal compass points north across the quiet harbor as three fishing boats return home carrying crates of fresh apples and bread to the crowded market square.";
    let ids_a = llm.tokenizer_encode(text_a, true).expect("encode text_a");
    let ids_b = llm.tokenizer_encode(text_b, true).expect("encode text_b");
    assert!(
        ids_a.len() >= 20,
        "text_a must encode to at least 20 tokens, got {}",
        ids_a.len()
    );
    assert!(
        ids_b.len() >= 20,
        "text_b must encode to at least 20 tokens, got {}",
        ids_b.len()
    );
    assert_ne!(
        ids_a[..12],
        ids_b[..12],
        "the two prompts must diverge early"
    );
    let base_a = &ids_a[..ids_a.len() - 1];
    let suffix_a = &ids_a[ids_a.len() - 1..];
    let base_b = &ids_b[..ids_b.len() - 1];
    let suffix_b = &ids_b[ids_b.len() - 1..];

    let baseline_a = baseline_decode(&mut llm, &ids_a, 6);
    let baseline_b = baseline_decode(&mut llm, &ids_b, 6);
    assert!(!baseline_a.is_empty(), "baseline A must decode tokens");
    assert!(!baseline_b.is_empty(), "baseline B must decode tokens");
    eprintln!("baseline_a={baseline_a:?} baseline_b={baseline_b:?}");

    // Fresh write A: the prefill-only base call persists the prefix and the
    // final-token call continues from in-memory state.
    llm.reset().expect("reset before fresh write A");
    assert!(
        !llm.set_prefix_cache_file("entry_a", 0)
            .expect("select fresh entry_a"),
        "fresh entry_a must report no existing prefix cache"
    );
    llm.response_tokens(base_a, Some(""), Some(0))
        .expect("prefill base_a prefix");
    let base_a_context = llm.context().expect("context after base_a prefill");
    eprintln!(
        "fresh A after base: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        base_a_context.all_seq_len,
        base_a_context.prompt_len,
        base_a_context.prefill_us,
        base_a_context.status
    );
    assert_eq!(base_a_context.all_seq_len, base_a.len());
    assert_eq!(base_a_context.prompt_len, base_a.len());
    assert_eq!(base_a_context.status, LlmStatus::Running);
    llm.response_tokens(suffix_a, Some(""), Some(0))
        .expect("prefill suffix_a");
    let full_a_context = llm.context().expect("context after full fresh A prompt");
    eprintln!(
        "fresh A after suffix: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        full_a_context.all_seq_len,
        full_a_context.prompt_len,
        full_a_context.prefill_us,
        full_a_context.status
    );
    assert_eq!(full_a_context.all_seq_len, ids_a.len());
    assert_eq!(full_a_context.prompt_len, suffix_a.len());
    assert_eq!(full_a_context.status, LlmStatus::Running);
    let fresh_a = continuation_decode(&mut llm, 6);
    assert!(!fresh_a.is_empty(), "fresh write A must decode tokens");
    if fresh_a != baseline_a {
        eprintln!(
            "NOTE fresh write A decode differs from full-forward baseline (MNN prefill numerics): fresh={fresh_a:?} baseline={baseline_a:?}"
        );
    }
    assert!(
        !prefix_sync_k_files(cache_root, "entry_a").is_empty(),
        "fresh write must create entry_a_*_sync.k markers"
    );

    // Fresh write B on the same handle after a reset.
    llm.reset().expect("reset before fresh write B");
    assert!(
        !llm.set_prefix_cache_file("entry_b", 0)
            .expect("select fresh entry_b"),
        "fresh entry_b must report no existing prefix cache"
    );
    llm.response_tokens(base_b, Some(""), Some(0))
        .expect("prefill base_b prefix");
    let base_b_context = llm.context().expect("context after fresh base_b prefill");
    eprintln!(
        "fresh B after base: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        base_b_context.all_seq_len,
        base_b_context.prompt_len,
        base_b_context.prefill_us,
        base_b_context.status
    );
    assert_eq!(base_b_context.all_seq_len, base_b.len());
    assert_eq!(base_b_context.prompt_len, base_b.len());
    assert_eq!(base_b_context.status, LlmStatus::Running);
    llm.response_tokens(suffix_b, Some(""), Some(0))
        .expect("prefill suffix_b");
    let full_b_context = llm.context().expect("context after full fresh B prompt");
    eprintln!(
        "fresh B after suffix: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        full_b_context.all_seq_len,
        full_b_context.prompt_len,
        full_b_context.prefill_us,
        full_b_context.status
    );
    assert_eq!(full_b_context.all_seq_len, ids_b.len());
    assert_eq!(full_b_context.prompt_len, suffix_b.len());
    assert_eq!(full_b_context.status, LlmStatus::Running);
    let fresh_b = continuation_decode(&mut llm, 6);
    assert!(!fresh_b.is_empty(), "fresh write B must decode tokens");
    if fresh_b != baseline_b {
        eprintln!(
            "NOTE fresh write B decode differs from full-forward baseline (MNN prefill numerics): fresh={fresh_b:?} baseline={baseline_b:?}"
        );
    }
    assert!(
        !prefix_sync_k_files(cache_root, "entry_b").is_empty(),
        "fresh write must create entry_b_*_sync.k markers"
    );

    // Switch back to A on the same handle; the existing-file branch skips the
    // base prefill and loads the persisted prefix during the suffix call.
    let a_files_before_restore = prefix_group_snapshot(cache_root, "entry_a");
    llm.reset().expect("reset before restoring entry_a");
    assert!(
        llm.set_prefix_cache_file("entry_a", 0)
            .expect("select entry_a"),
        "written entry_a must validate as an existing prefix cache"
    );
    llm.response_tokens(base_a, Some(""), Some(0))
        .expect("restore base_a prefill-only");
    let restore_base_a = llm.context().expect("context after restore base_a");
    eprintln!(
        "restore A after base: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        restore_base_a.all_seq_len,
        restore_base_a.prompt_len,
        restore_base_a.prefill_us,
        restore_base_a.status
    );
    assert_eq!(restore_base_a.all_seq_len, base_a.len());
    assert_eq!(restore_base_a.prompt_len, base_a.len());
    assert_eq!(
        restore_base_a.prefill_us, 0,
        "existing prefix cache skips base prefill"
    );
    assert_eq!(restore_base_a.status, LlmStatus::MaxTokensFinished);
    llm.response_tokens(suffix_a, Some(""), Some(0))
        .expect("restore suffix_a prefill");
    let restore_full_a = llm.context().expect("context after restore full A");
    eprintln!(
        "restore A after suffix: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        restore_full_a.all_seq_len,
        restore_full_a.prompt_len,
        restore_full_a.prefill_us,
        restore_full_a.status
    );
    assert_eq!(restore_full_a.all_seq_len, ids_a.len());
    assert_eq!(restore_full_a.prompt_len, suffix_a.len());
    assert_eq!(restore_full_a.status, LlmStatus::Running);
    let restored_a = continuation_decode(&mut llm, 6);
    assert_eq!(
        restored_a, fresh_a,
        "restored A decode must match fresh write A"
    );
    let a_files_after_restore = prefix_group_snapshot(cache_root, "entry_a");
    assert_eq!(
        a_files_after_restore, a_files_before_restore,
        "restore must not modify entry_a prefix cache files (length/content/mtime)"
    );

    // Switch to B on the same handle.
    let b_files_before_restore = prefix_group_snapshot(cache_root, "entry_b");
    llm.reset().expect("reset before restoring entry_b");
    assert!(
        llm.set_prefix_cache_file("entry_b", 0)
            .expect("select entry_b"),
        "written entry_b must validate as an existing prefix cache"
    );
    llm.response_tokens(base_b, Some(""), Some(0))
        .expect("restore base_b prefill-only");
    let restore_base_b = llm.context().expect("context after restore base_b");
    eprintln!(
        "restore B after base: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        restore_base_b.all_seq_len,
        restore_base_b.prompt_len,
        restore_base_b.prefill_us,
        restore_base_b.status
    );
    assert_eq!(restore_base_b.all_seq_len, base_b.len());
    assert_eq!(restore_base_b.prompt_len, base_b.len());
    assert_eq!(
        restore_base_b.prefill_us, 0,
        "existing prefix cache skips base prefill for B"
    );
    assert_eq!(restore_base_b.status, LlmStatus::MaxTokensFinished);
    llm.response_tokens(suffix_b, Some(""), Some(0))
        .expect("restore suffix_b prefill");
    let restore_full_b = llm.context().expect("context after restore full B");
    eprintln!(
        "restore B after suffix: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        restore_full_b.all_seq_len,
        restore_full_b.prompt_len,
        restore_full_b.prefill_us,
        restore_full_b.status
    );
    assert_eq!(restore_full_b.all_seq_len, ids_b.len());
    assert_eq!(restore_full_b.prompt_len, suffix_b.len());
    assert_eq!(restore_full_b.status, LlmStatus::Running);
    let restored_b = continuation_decode(&mut llm, 6);
    assert_eq!(
        restored_b, fresh_b,
        "restored B decode must match fresh write B"
    );
    let b_files_after_restore = prefix_group_snapshot(cache_root, "entry_b");
    assert_eq!(
        b_files_after_restore, b_files_before_restore,
        "restore must not modify entry_b prefix cache files (length/content/mtime)"
    );

    // Reopen the model on the same prefix cache directory.
    drop(llm);
    let mut reloaded = open_prefix_cache_llm(&model_path, cache_root);
    reloaded.reset().expect("reset before reloading entry_b");
    assert!(
        reloaded
            .set_prefix_cache_file("entry_b", 0)
            .expect("select entry_b after reopen"),
        "entry_b must validate after reopening the model"
    );
    reloaded
        .response_tokens(base_b, Some(""), Some(0))
        .expect("reload base_b prefill-only");
    let reload_base_b = reloaded.context().expect("context after reload base_b");
    eprintln!(
        "reload B after base: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        reload_base_b.all_seq_len,
        reload_base_b.prompt_len,
        reload_base_b.prefill_us,
        reload_base_b.status
    );
    assert_eq!(reload_base_b.all_seq_len, base_b.len());
    assert_eq!(reload_base_b.prompt_len, base_b.len());
    assert_eq!(
        reload_base_b.prefill_us, 0,
        "existing prefix cache skips base prefill after reopen"
    );
    assert_eq!(reload_base_b.status, LlmStatus::MaxTokensFinished);
    reloaded
        .response_tokens(suffix_b, Some(""), Some(0))
        .expect("reload suffix_b prefill");
    let reload_full_b = reloaded.context().expect("context after reload full B");
    eprintln!(
        "reload B after suffix: all_seq_len={} prompt_len={} prefill_us={} status={:?}",
        reload_full_b.all_seq_len,
        reload_full_b.prompt_len,
        reload_full_b.prefill_us,
        reload_full_b.status
    );
    assert_eq!(reload_full_b.all_seq_len, ids_b.len());
    assert_eq!(reload_full_b.prompt_len, suffix_b.len());
    assert_eq!(reload_full_b.status, LlmStatus::Running);
    let reloaded_b = continuation_decode(&mut reloaded, 6);
    assert_eq!(
        reloaded_b, fresh_b,
        "reloaded B decode must match fresh write B"
    );
}

/// Verifies full KV snapshot save/restore and the linear-attention layout
/// query for both full-attention and hybrid models.
#[test]
fn prefix_cache_snapshot_save_and_restore() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let cache_dir = unique_temp_dir("mnnx-snapshot-cache");
    let cache_root = cache_dir.0.as_path();
    let mut llm = open_snapshot_cache_llm(&model_path, cache_root);
    let has_linear_attention = llm
        .prefix_cache_has_linear_attention()
        .expect("query prefix cache layout");
    eprintln!("snapshot test has_linear_attention={has_linear_attention}");

    let text = "The quick brown fox jumps over the lazy dog while counting every green tree beside the winding river and watching the silver fish swim beneath the old wooden bridge.";
    let ids = llm.tokenizer_encode(text, true).expect("encode prompt");
    assert!(ids.len() >= 20);

    reset_for_generation(&mut llm);
    llm.response_tokens(&ids, Some(""), Some(0))
        .expect("full prefill");
    let generated = continuation_decode(&mut llm, 4);
    assert!(!generated.is_empty(), "must generate continuation tokens");
    let mut state_tokens = ids.clone();
    state_tokens.extend(generated);
    let context = llm.context().expect("context after decode");
    assert_eq!(context.all_seq_len, state_tokens.len());

    llm.save_prefix_cache_file("snap")
        .expect("save full KV snapshot");
    assert!(!prefix_sync_k_files(cache_root, "snap").is_empty());

    // Append one token to the live state and sample the next token.
    let extra_token = ids[0];
    llm.response_tokens(&[extra_token], Some(""), Some(0))
        .expect("live append token");
    llm.generate_continuation(1).expect("live continuation");
    let live_next = llm.context().expect("live context").current_token;
    let live_next = live_next.expect("live next token");

    // Fast restore copies snapshot state into the active KV files.
    llm.load_prefix_cache_file("snap", &state_tokens)
        .expect("fast full restore");
    llm.response_tokens(&[extra_token], Some(""), Some(0))
        .expect("fast restore suffix token");
    llm.generate_continuation(1)
        .expect("fast restored continuation");
    let fast_next = llm
        .context()
        .expect("fast restored context")
        .current_token
        .expect("fast restored next token");
    assert_eq!(
        fast_next.get(),
        live_next.get(),
        "fast restored snapshot must continue identically"
    );

    // Restore the full snapshot and prefill the same extra token.
    llm.reset().expect("reset before restore");
    assert!(
        llm.set_prefix_cache_file("snap", 0)
            .expect("select snapshot"),
        "snapshot must validate"
    );
    llm.response_tokens(&state_tokens, Some(""), Some(0))
        .expect("restore prefix base (skipped)");
    llm.response_tokens(&[extra_token], Some(""), Some(0))
        .expect("restore suffix token");
    let restored_context = llm.context().expect("restored context");
    assert_eq!(restored_context.all_seq_len, state_tokens.len() + 1);
    llm.generate_continuation(1).expect("restored continuation");
    let restored_next = llm
        .context()
        .expect("restored next context")
        .current_token
        .expect("restored next token");
    assert_eq!(
        restored_next.get(),
        live_next.get(),
        "restored snapshot must continue identically"
    );

    if !has_linear_attention {
        // Partial restore: load an arbitrary shorter prefix of the snapshot and
        // prefill a diverging suffix.
        let other_text = "Completely different suffix tokens that should diverge from the saved conversation entirely.";
        let other = llm
            .tokenizer_encode(other_text, false)
            .expect("encode other");
        let prefix_len = state_tokens.len() / 2;
        let mut prompt = state_tokens[..prefix_len].to_vec();
        prompt.extend(other);

        reset_for_generation(&mut llm);
        llm.response_tokens(&prompt[..prompt.len() - 1], Some(""), Some(0))
            .expect("baseline prompt prefill");
        llm.response_tokens(&prompt[prompt.len() - 1..], Some(""), Some(0))
            .expect("baseline last token");
        llm.generate_continuation(1).expect("baseline continuation");
        let baseline_next = llm
            .context()
            .expect("baseline context")
            .current_token
            .expect("baseline next token");

        llm.load_prefix_cache_file("snap", &prompt[..prefix_len])
            .expect("fast partial restore");
        llm.response_tokens(&prompt[prefix_len..], Some(""), Some(0))
            .expect("fast partial suffix prefill");
        let fast_partial_context = llm.context().expect("fast partial context");
        assert_eq!(fast_partial_context.all_seq_len, prompt.len());
        llm.generate_continuation(1)
            .expect("fast partial continuation");
        let fast_partial_next = llm
            .context()
            .expect("fast partial next context")
            .current_token
            .expect("fast partial next token");
        assert_eq!(
            fast_partial_next.get(),
            baseline_next.get(),
            "fast partial snapshot restore must match clean prefill"
        );

        llm.reset().expect("reset before partial restore");
        assert!(
            llm.set_prefix_cache_file("snap", 0)
                .expect("select snapshot for partial restore"),
            "snapshot must validate for partial restore"
        );
        llm.response_tokens(&prompt[..prefix_len], Some(""), Some(0))
            .expect("partial prefix skipped");
        llm.response_tokens(&prompt[prefix_len..], Some(""), Some(0))
            .expect("partial suffix prefill");
        let partial_context = llm.context().expect("partial context");
        assert_eq!(partial_context.all_seq_len, prompt.len());
        llm.generate_continuation(1).expect("partial continuation");
        let partial_next = llm
            .context()
            .expect("partial next context")
            .current_token
            .expect("partial next token");
        assert_eq!(
            partial_next.get(),
            baseline_next.get(),
            "partial snapshot restore must match clean prefill"
        );
    }
}

/// Verifies save/load guards, metadata validation, and prefix-state reset.
#[test]
fn prefix_cache_snapshot_guards_and_metadata() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let cache_dir = unique_temp_dir("mnnx-snapshot-guards");
    let cache_root = cache_dir.0.as_path();
    let mut llm = open_snapshot_cache_llm(&model_path, cache_root);
    let has_linear_attention = llm
        .prefix_cache_has_linear_attention()
        .expect("query prefix cache layout");

    let error = llm
        .save_prefix_cache_file("fresh")
        .expect_err("save before any prefill must fail without touching MNN");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
    let error = llm
        .generate_continuation(1)
        .expect_err("continuation before prefill must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidState);

    let text = "The quick brown fox jumps over the lazy dog while counting every green tree beside the winding river and watching the silver fish swim beneath the old wooden bridge.";
    let ids = llm.tokenizer_encode(text, true).expect("encode prompt");
    assert!(ids.len() >= 20);
    reset_for_generation(&mut llm);
    llm.response_tokens(&ids, Some(""), Some(0))
        .expect("full prefill");
    let generated = continuation_decode(&mut llm, 3);
    assert!(!generated.is_empty(), "must generate continuation tokens");
    let mut state_tokens = ids.clone();
    state_tokens.extend(generated);

    // A missing prefix entry leaves MNN in prefix mode; the explicit reset
    // must clear that bookkeeping so saving works again.
    llm.save_prefix_cache_file("snap")
        .expect("save snapshot with metadata");
    let marker = cache_root.join("snap_0_sync.k");
    let marker_text = std::fs::read_to_string(&marker).expect("read marker metadata");
    assert!(
        marker_text.starts_with("mnnx-snapshot-v1 tokens="),
        "marker must carry snapshot metadata: {marker_text:?}"
    );
    assert!(
        !llm.set_prefix_cache_file("missing-prefix", 0)
            .expect("select missing prefix")
    );
    let error = llm
        .save_prefix_cache_file("blocked")
        .expect_err("save while prefix mode is active must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidState);
    llm.reset_prefix_cache_state()
        .expect("reset prefix cache state");
    llm.save_prefix_cache_file("after-reset")
        .expect("save after prefix state reset");

    // MNN's own prefix-write path leaves mSaveShareKvPrefix set; a later fast
    // restore must still succeed and safely release the old active files.
    llm.reset().expect("reset before sticky prefix write");
    assert!(
        !llm.set_prefix_cache_file("sticky-prefix", 0)
            .expect("select fresh sticky prefix")
    );
    llm.response_tokens(&[ids[0]], Some(""), Some(0))
        .expect("sticky prefix base prefill");
    llm.response_tokens(&[ids[1]], Some(""), Some(0))
        .expect("sticky prefix suffix prefill");
    llm.load_prefix_cache_file("snap", &state_tokens)
        .expect("fast load after MNN prefix-write path");
    let sticky_restored = llm.context().expect("context after sticky restore");
    assert_eq!(sticky_restored.all_seq_len, state_tokens.len());

    // Missing sync markers must be rejected as a corrupt snapshot.
    llm.save_prefix_cache_file("missing-sync")
        .expect("save snapshot for marker check");
    let sync_marker = cache_root.join("missing-sync_0_sync.k");
    std::fs::remove_file(&sync_marker).expect("remove sync marker");
    let error = llm
        .load_prefix_cache_file("missing-sync", &state_tokens)
        .expect_err("snapshot without sync marker must be rejected");
    assert_eq!(error.kind(), ErrorKind::OperationFailed);

    // Token-count metadata rejects a longer history and, for linear
    // attention, a shorter history as well.
    llm.save_prefix_cache_file("snap-length")
        .expect("save snapshot for length checks");
    let mut longer = state_tokens.clone();
    longer.push(ids[0]);
    let error = llm
        .load_prefix_cache_file("snap-length", &longer)
        .expect_err("history longer than saved snapshot must be rejected");
    assert_eq!(error.kind(), ErrorKind::OperationFailed);
    if has_linear_attention {
        let shorter = &state_tokens[..state_tokens.len() - 1];
        let error = llm
            .load_prefix_cache_file("snap-length", shorter)
            .expect_err("linear snapshot must require exact saved length");
        assert_eq!(error.kind(), ErrorKind::OperationFailed);
    }
}

/// Verifies snapshot save/restore under non-flash CPU attention layout.
#[test]
fn prefix_cache_snapshot_non_flash_attention() {
    let Some(model_path) = env_model_path() else {
        return;
    };
    let _guard = lock_model();
    let cache_dir = unique_temp_dir("mnnx-snapshot-nonflash");
    let cache_root = cache_dir.0.as_path();
    let tmp_path = cache_root.join("tmp");
    std::fs::create_dir_all(&tmp_path).expect("create tmp dir");
    let mut llm = Llm::open(
        &model_path,
        &LlmOptions::new()
            .with_sampler(SamplerConfig::greedy())
            .with_reuse_kv(true)
            .with_kvcache_mmap(true)
            .with_prefix_cache_path(cache_root.to_str().expect("UTF-8 prefix dir"))
            .with_tmp_path(tmp_path.to_str().expect("UTF-8 tmp dir"))
            .with_attention_mode(0),
    )
    .expect("open non-flash attention llm");
    let text =
        "Non-flash attention snapshot test: causal KV rows must remain aligned after restore.";
    let ids = llm.tokenizer_encode(text, true).expect("encode prompt");
    assert!(ids.len() >= 12);
    reset_for_generation(&mut llm);
    llm.response_tokens(&ids, Some(""), Some(0))
        .expect("non-flash prefill");
    let generated = continuation_decode(&mut llm, 3);
    assert!(!generated.is_empty());
    let mut state_tokens = ids.clone();
    state_tokens.extend(generated);
    llm.save_prefix_cache_file("snap")
        .expect("save non-flash snapshot");
    let extra = ids[0];
    llm.response_tokens(&[extra], Some(""), Some(0))
        .expect("live non-flash append");
    llm.generate_continuation(1)
        .expect("live non-flash continuation");
    let live_next = llm
        .context()
        .expect("live non-flash context")
        .current_token
        .expect("live next token");
    llm.load_prefix_cache_file("snap", &state_tokens)
        .expect("fast non-flash restore");
    llm.response_tokens(&[extra], Some(""), Some(0))
        .expect("non-flash suffix");
    llm.generate_continuation(1)
        .expect("non-flash restored continuation");
    let restored_next = llm
        .context()
        .expect("restored non-flash context")
        .current_token
        .expect("restored next token");
    assert_eq!(restored_next.get(), live_next.get());
}
