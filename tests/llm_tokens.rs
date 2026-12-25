//! Model-gated LLM token and engine flow tests.
//!
//! Every test in this file requires `MNNX_LLM_MODEL` and skips cleanly when the
//! variable is unset, empty, or points to a missing path. Run model-backed
//! suites serially with `--test-threads=1 --nocapture`.

#![cfg(feature = "llm")]

use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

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
}
