//! Model-gated tests for multimodal VLM and ASR inputs through `MediaPrompt`.
//!
//! VLM tests require `MNNX_VLM_MODEL` + `MNNX_VLM_IMAGE`; ASR tests require
//! `MNNX_ASR_MODEL` + `MNNX_ASR_AUDIO`. Every test skips cleanly when the
//! required variables are unset, empty, or point to missing files, and model
//! access is serialized through a static mutex.

#![cfg(feature = "llm")]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use mnnx::llm::{
    AudioInput, ChatMessage, ImageInput, Llm, LlmOptions, LlmStatus, MediaPrompt, SamplerConfig,
    TokenId, Tokenizer, Var,
};
use mnnx::{DType, ErrorKind};

static MODEL_LOCK: Mutex<()> = Mutex::new(());

fn lock_model() -> MutexGuard<'static, ()> {
    MODEL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn note(message: &str) {
    eprintln!("llm_media: {message}");
}

fn env_model_path(var: &str, label: &str) -> Option<PathBuf> {
    let Some(raw) = std::env::var_os(var) else {
        note(&format!("skipping {label}: {var} is not set"));
        return None;
    };
    if raw.is_empty() {
        note(&format!("skipping {label}: {var} is empty"));
        return None;
    }
    let path = PathBuf::from(raw);
    let Some(text) = path.to_str() else {
        note(&format!("skipping {label}: {var} is not valid UTF-8"));
        return None;
    };
    if text.contains('\0') {
        note(&format!("skipping {label}: {var} contains NUL"));
        return None;
    }
    if path.is_dir() {
        if path.join("config.json").is_file() {
            Some(path)
        } else {
            note(&format!(
                "skipping {label}: {var} directory has no config.json: {}",
                path.display()
            ));
            None
        }
    } else if path.is_file() {
        Some(path)
    } else {
        note(&format!(
            "skipping {label}: {var} path is unavailable: {}",
            path.display()
        ));
        None
    }
}

fn env_media_file(var: &str, label: &str) -> Option<PathBuf> {
    let Some(raw) = std::env::var_os(var) else {
        note(&format!("skipping {label}: {var} is not set"));
        return None;
    };
    if raw.is_empty() {
        note(&format!("skipping {label}: {var} is empty"));
        return None;
    }
    let path = PathBuf::from(raw);
    let Some(text) = path.to_str() else {
        note(&format!("skipping {label}: {var} is not valid UTF-8"));
        return None;
    };
    if text.contains('\0') {
        note(&format!("skipping {label}: {var} contains NUL"));
        return None;
    }
    if path.is_file() {
        Some(path)
    } else {
        note(&format!(
            "skipping {label}: {var} file is unavailable: {}",
            path.display()
        ));
        None
    }
}

fn vlm_assets(label: &str) -> Option<(PathBuf, PathBuf)> {
    let model = env_model_path("MNNX_VLM_MODEL", label)?;
    let image = env_media_file("MNNX_VLM_IMAGE", label)?;
    Some((model, image))
}

fn asr_assets(label: &str) -> Option<(PathBuf, PathBuf)> {
    let model = env_model_path("MNNX_ASR_MODEL", label)?;
    let audio = env_media_file("MNNX_ASR_AUDIO", label)?;
    Some((model, audio))
}

fn vlm_template(key: &str) -> String {
    format!(
        "<|im_start|>user\n<img>{key}</img>Describe this image.<|im_end|>\n<|im_start|>assistant\n\n"
    )
}

fn asr_template(key: &str) -> String {
    format!(
        "<|im_start|>system<|im_end|><|im_start|>user<audio>{key}</audio><|im_end|><|im_start|>assistantlanguage Chinese<asr_text>"
    )
}

fn greedy_options() -> LlmOptions {
    LlmOptions::new().with_sampler(SamplerConfig::greedy())
}

fn reset_for_generation(llm: &mut Llm) {
    llm.reset().expect("reset");
    llm.generate_init(None).expect("generate_init");
}

fn greedy_decode(llm: &mut Llm, mut logits: Var, max_tokens: usize) -> Vec<TokenId> {
    let mut tokens = Vec::new();
    for _ in 0..max_tokens {
        let next = llm.sample(&logits).expect("sample token");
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

fn snapshot_logits(logits: &mut Var) -> Vec<f32> {
    assert_eq!(logits.dtype().expect("logits dtype"), DType::Float32);
    let shape = logits.shape().expect("logits shape");
    assert!(!shape.is_empty());
    let element_count = logits.element_count().expect("logits element count");
    assert!(element_count > 0);
    let values = logits.read_f32().expect("read logits").to_vec();
    assert_eq!(values.len(), element_count);
    assert!(values.iter().all(|value| value.is_finite()));
    assert_eq!(logits.to_f32_vec().expect("copy logits"), values);
    values
}

fn assert_logits_close(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len(), "{label}: logits length differs");
    let scale = left.iter().chain(right).fold(1.0_f32, |maximum, value| {
        assert!(value.is_finite(), "{label}: logits must be finite");
        maximum.max(value.abs())
    });
    let max_diff = left
        .iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff <= 1e-3 * scale,
        "{label}: logits differ by {max_diff}, exceeding tolerance {}",
        1e-3 * scale
    );
}

/// Reads a standard 16-bit mono PCM WAV file into normalized f32 samples.
fn read_wav_pcm16_mono(path: &Path) -> (u32, Vec<f32>) {
    let bytes = fs::read(path).expect("read WAV audio asset");
    assert!(bytes.len() >= 12, "WAV file is too short");
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut position = 12_usize;
    let mut sample_rate = None;
    let mut data = None;
    while position + 8 <= bytes.len() {
        let id = &bytes[position..position + 4];
        let size = u32::from_le_bytes(
            bytes[position + 4..position + 8]
                .try_into()
                .expect("four-byte chunk size"),
        ) as usize;
        let payload_start = position + 8;
        let payload_end = payload_start
            .checked_add(size)
            .expect("chunk size overflow");
        assert!(payload_end <= bytes.len(), "chunk extends past file end");
        if id == b"fmt " {
            assert!(size >= 16, "fmt chunk is too short");
            let format = u16::from_le_bytes(
                bytes[payload_start..payload_start + 2]
                    .try_into()
                    .expect("audio format"),
            );
            let channels = u16::from_le_bytes(
                bytes[payload_start + 2..payload_start + 4]
                    .try_into()
                    .expect("channel count"),
            );
            let rate = u32::from_le_bytes(
                bytes[payload_start + 4..payload_start + 8]
                    .try_into()
                    .expect("sample rate"),
            );
            let bits = u16::from_le_bytes(
                bytes[payload_start + 14..payload_start + 16]
                    .try_into()
                    .expect("bits per sample"),
            );
            assert_eq!(format, 1, "test WAV must be PCM");
            assert_eq!(channels, 1, "test WAV must be mono");
            assert_eq!(bits, 16, "test WAV must be 16-bit PCM");
            sample_rate = Some(rate);
        } else if id == b"data" {
            data = Some(&bytes[payload_start..payload_end]);
            break;
        }
        position = payload_end + (size & 1);
    }
    let sample_rate = sample_rate.expect("WAV fmt chunk");
    let data = data.expect("WAV data chunk");
    let samples = data
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32_768.0)
        .collect();
    (sample_rate, samples)
}

#[test]
fn vlm_multimodal_path_generation_and_context() {
    let Some((model, image)) = vlm_assets("VLM multimodal generation test") else {
        return;
    };
    let _guard = lock_model();

    let mut llm = Llm::open(&model, &greedy_options()).expect("open VLM model");
    let capabilities = llm.capabilities().expect("VLM capabilities");
    let config = llm.config().expect("VLM config");
    assert!(capabilities.vision, "VLM must report vision capability");
    assert!(!capabilities.audio, "VLM must not report audio capability");
    assert_eq!(capabilities.vision, config.is_visual().unwrap());
    assert_eq!(capabilities.audio, config.is_audio().unwrap());
    assert_eq!(capabilities.talker, config.has_talker().unwrap());

    let image_input = ImageInput::from_path(&image).expect("image path input");
    let prompt = MediaPrompt::new(vlm_template("img0")).with_image("img0", image_input);

    reset_for_generation(&mut llm);
    let ids = llm
        .tokenizer_encode_multimodal(&prompt, false)
        .expect("encode multimodal prompt");
    assert!(!ids.is_empty(), "multimodal tokens must not be empty");
    let mut logits = llm.forward(&ids, true).expect("prefill multimodal tokens");
    let _ = snapshot_logits(&mut logits);

    let context = llm.context().expect("context after multimodal prefill");
    assert!(context.all_seq_len >= ids.len());
    assert!(context.vision_us > 0, "vision_us must be positive");
    assert!(context.pixels_mp > 0.0, "pixels_mp must be positive");
    assert_eq!(context.audio_us, 0);
    assert_eq!(context.audio_input_s, 0.0);

    let first = greedy_decode(&mut llm, logits, 8);
    assert!(
        !first.is_empty(),
        "VLM greedy decoding should produce at least one non-stop token"
    );
    assert!(first.len() <= 8);
    let bytes = llm.tokenizer_decode(first[0]).expect("decode VLM token");
    assert!(!bytes.is_empty());

    let after_decode = llm.context().expect("context after VLM decoding");
    assert!(after_decode.vision_us > 0);
    assert!(after_decode.pixels_mp > 0.0);
    assert!(after_decode.sample_us > 0);
    assert_eq!(after_decode.audio_us, 0);
    assert_eq!(after_decode.audio_input_s, 0.0);

    llm.reset().expect("reset VLM after generation");
    let reset_context = llm.context().expect("context after VLM reset");
    assert_eq!(reset_context.all_seq_len, 0);
    assert_eq!(reset_context.gen_seq_len, 0);
    assert_eq!(reset_context.vision_us, 0);
    assert_eq!(reset_context.audio_us, 0);
    assert_eq!(reset_context.pixels_mp, 0.0);
    assert_eq!(reset_context.audio_input_s, 0.0);

    llm.generate_init(None)
        .expect("initialize second VLM generation");
    let second_ids = llm
        .tokenizer_encode_multimodal(&prompt, false)
        .expect("second multimodal encode");
    assert_eq!(second_ids, ids);
    let second_logits = llm
        .forward(&second_ids, true)
        .expect("second multimodal prefill");
    let second = greedy_decode(&mut llm, second_logits, 8);
    assert_eq!(second, first);
    let second_context = llm.context().expect("context after second VLM decode");
    assert!(second_context.vision_us > 0);
    assert!(second_context.pixels_mp > 0.0);
    assert_eq!(second_context.audio_us, 0);
    assert_eq!(second_context.audio_input_s, 0.0);
    llm.reset().expect("final VLM reset");
}

#[test]
fn vlm_response_multimodal_streams_and_reports_full_prompt() {
    let Some((model, image)) = vlm_assets("VLM response multimodal test") else {
        return;
    };
    let _guard = lock_model();
    let options = LlmOptions::new()
        .with_sampler(SamplerConfig::greedy())
        .with_prompt_cache(true)
        .with_reuse_kv(true)
        .with_kvcache_mmap(false)
        .with_config_json(r#"{"use_template":false}"#);
    let prompt = MediaPrompt::new(vlm_template("img0")).with_image(
        "img0",
        ImageInput::from_path(&image).expect("image path input"),
    );
    let mut llm = Llm::open(&model, &options).expect("open VLM model for response");

    let first = llm
        .response_multimodal(&prompt, Some(""), Some(4))
        .expect("response_multimodal");
    assert!(!first.is_empty(), "multimodal response must produce bytes");
    let first_context = llm
        .context()
        .expect("context after first multimodal response");
    assert!(first_context.prompt_len > 0);
    assert!(first_context.vision_us > 0, "vision_us must be positive");
    assert_eq!(first_context.audio_us, 0);
    assert!(matches!(
        first_context.status,
        LlmStatus::NormalFinished | LlmStatus::MaxTokensFinished
    ));

    let second = llm
        .response_multimodal(&prompt, Some(""), Some(4))
        .expect("second response_multimodal");
    assert!(
        !second.is_empty(),
        "second multimodal response must produce bytes"
    );
    let second_context = llm
        .context()
        .expect("context after second multimodal response");
    assert_eq!(
        second_context.prompt_len, first_context.prompt_len,
        "MNN multimodal response re-evaluates the full prompt without prompt-cache delta"
    );
    assert!(second_context.all_seq_len > first_context.all_seq_len);

    llm.reset().expect("reset before callback response");
    let mut chunks = Vec::new();
    let mut callback_calls = 0_usize;
    llm.response_multimodal_with_callback(&prompt, Some(""), Some(4), |chunk| {
        callback_calls += 1;
        chunks.extend_from_slice(chunk);
    })
    .expect("response_multimodal_with_callback");
    assert!(callback_calls > 0, "callback must receive output chunks");
    assert_eq!(
        chunks, first,
        "callback chunks must equal buffered output for greedy generation"
    );
}

#[test]
fn vlm_rgb8_and_encoded_png_are_equivalent() {
    let Some((model, image)) = vlm_assets("VLM RGB8/PNG equivalence test") else {
        return;
    };
    let _guard = lock_model();

    let rgb = image::open(&image)
        .expect("decode test image with image crate")
        .to_rgb8();
    let width = rgb.width();
    let height = rgb.height();
    let pixels = rgb.into_raw();
    let rgb_image =
        image::RgbImage::from_raw(width, height, pixels.clone()).expect("rebuild RGB8 buffer");
    let mut png_cursor = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(rgb_image)
        .write_to(&mut png_cursor, image::ImageFormat::Png)
        .expect("encode RGB8 image as PNG");
    let png_bytes = png_cursor.into_inner();

    let mut llm = Llm::open(&model, &greedy_options()).expect("open VLM model");

    let rgb_prompt = MediaPrompt::new(vlm_template("img0")).with_image(
        "img0",
        ImageInput::from_rgb8(width, height, pixels).expect("RGB8 input"),
    );
    reset_for_generation(&mut llm);
    let rgb_ids = llm
        .tokenizer_encode_multimodal(&rgb_prompt, false)
        .expect("encode RGB8 prompt");
    let mut rgb_logits_var = llm.forward(&rgb_ids, true).expect("prefill RGB8 prompt");
    let rgb_logits = snapshot_logits(&mut rgb_logits_var);
    let rgb_tokens = greedy_decode(&mut llm, rgb_logits_var, 8);

    let encoded_prompt = MediaPrompt::new(vlm_template("img0")).with_image(
        "img0",
        ImageInput::from_encoded_bytes(png_bytes).expect("encoded PNG input"),
    );
    reset_for_generation(&mut llm);
    let encoded_ids = llm
        .tokenizer_encode_multimodal(&encoded_prompt, false)
        .expect("encode PNG prompt");
    let mut encoded_logits_var = llm.forward(&encoded_ids, true).expect("prefill PNG prompt");
    let encoded_logits = snapshot_logits(&mut encoded_logits_var);
    let encoded_tokens = greedy_decode(&mut llm, encoded_logits_var, 8);

    assert!(
        !rgb_tokens.is_empty(),
        "VLM greedy decoding should produce at least one token"
    );
    assert_eq!(
        encoded_tokens, rgb_tokens,
        "RGB8 and equivalent PNG input must produce the same greedy tokens"
    );
    assert_logits_close(&rgb_logits, &encoded_logits, "RGB8 vs PNG logits");
    llm.reset().expect("reset after equivalence test");
}

#[test]
fn vlm_invalid_media_errors_are_recoverable() {
    let Some((model, image)) = vlm_assets("VLM validation test") else {
        return;
    };
    let _guard = lock_model();

    let mut llm = Llm::open(&model, &greedy_options()).expect("open VLM model");
    let valid_image = ImageInput::from_path(&image).expect("image path input");
    let valid_prompt =
        MediaPrompt::new(vlm_template("img0")).with_image("img0", valid_image.clone());

    for (label, error) in [
        (
            "zero width RGB8",
            ImageInput::from_rgb8(0, 1, Vec::new()).expect_err("zero width must fail"),
        ),
        (
            "short RGB8",
            ImageInput::from_rgb8(1, 1, vec![0_u8; 2]).expect_err("short RGB8 must fail"),
        ),
        (
            "empty encoded image",
            ImageInput::from_encoded_bytes(Vec::new()).expect_err("empty encoded must fail"),
        ),
        (
            "NUL image path",
            ImageInput::from_path("bad\0image.png").expect_err("NUL path must fail"),
        ),
        (
            "empty PCM",
            AudioInput::from_pcm_f32(Vec::new()).expect_err("empty PCM must fail"),
        ),
    ] {
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{label}");
        assert_eq!(error.raw_code(), -1, "{label}");
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = AudioInput::from_pcm_f32(vec![0.0, bad]).expect_err("non-finite PCM must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    let nul_template = MediaPrompt::new("bad\0template").with_image("img0", valid_image.clone());
    let error = llm
        .tokenizer_encode_multimodal(&nul_template, false)
        .expect_err("NUL template must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let nul_key = MediaPrompt::new(vlm_template("k")).with_image("bad\0key", valid_image.clone());
    let error = llm
        .tokenizer_encode_multimodal(&nul_key, false)
        .expect_err("NUL key must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    let corrupt_png = ImageInput::from_encoded_bytes(vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0,
    ])
    .expect("PNG magic passes construction validation");
    let corrupt_prompt = MediaPrompt::new(vlm_template("bad")).with_image("bad", corrupt_png);
    let error = llm
        .tokenizer_encode_multimodal(&corrupt_prompt, false)
        .expect_err("corrupt encoded image must fail decode");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -6);

    let missing =
        std::env::temp_dir().join(format!("mnnx-missing-image-{}.png", std::process::id()));
    let missing_input = ImageInput::from_path(&missing).expect("missing path construction is ok");
    let missing_prompt = MediaPrompt::new(vlm_template("gone")).with_image("gone", missing_input);
    let error = llm
        .tokenizer_encode_multimodal(&missing_prompt, false)
        .expect_err("missing image path must fail decode");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -6);

    reset_for_generation(&mut llm);
    let ids = llm
        .tokenizer_encode_multimodal(&valid_prompt, false)
        .expect("valid multimodal encode after errors");
    assert!(!ids.is_empty());
    let logits = llm.forward(&ids, true).expect("valid prefill after errors");
    let token = llm.sample(&logits).expect("sample recovered logits");
    let _ = llm.tokenizer_decode(token).expect("decode recovered token");
    let context = llm.context().expect("recovered VLM context");
    assert!(context.vision_us > 0);
    assert!(context.pixels_mp > 0.0);
    assert_eq!(context.audio_us, 0);
    llm.reset().expect("final VLM reset");
}

#[test]
fn vlm_standalone_tokenizer_parity() {
    let Some(model) = env_model_path("MNNX_VLM_MODEL", "VLM standalone tokenizer test") else {
        return;
    };
    let _guard = lock_model();

    let mut llm = Llm::open(&model, &LlmOptions::new()).expect("open VLM model");
    let mut tokenizer = Tokenizer::open_model(&model).expect("open standalone VLM tokenizer");
    let config = llm.config().expect("VLM config");
    assert!(config.is_visual().expect("is_visual"));
    assert!(!config.is_audio().expect("is_audio"));
    let capabilities = llm.capabilities().expect("VLM capabilities");
    assert_eq!(capabilities.vision, config.is_visual().unwrap());
    assert_eq!(capabilities.talker, config.has_talker().unwrap());
    assert_eq!(
        tokenizer.system_prompt(),
        config.system_prompt().expect("system_prompt")
    );

    let prompt = "Describe this image.";
    for add_special in [false, true] {
        let standalone = tokenizer
            .encode(prompt, add_special)
            .expect("standalone VLM encode");
        assert!(!standalone.is_empty());
        assert_eq!(
            standalone,
            llm.tokenizer_encode(prompt, add_special)
                .expect("LLM VLM tokenize")
        );
    }
    let standalone = tokenizer
        .encode(prompt, true)
        .expect("standalone VLM encode");
    assert_eq!(
        tokenizer.decode(standalone[0]).expect("standalone decode"),
        llm.tokenizer_decode(standalone[0]).expect("LLM decode")
    );

    let has_template = tokenizer.has_chat_template().expect("VLM template flag");
    assert_eq!(
        has_template,
        llm.has_chat_template().expect("LLM VLM template flag")
    );
    if has_template {
        assert!(
            !tokenizer
                .chat_template()
                .expect("VLM chat template")
                .is_empty()
        );
        let _ = tokenizer.chat_template_eos().expect("VLM template eos");
        let rendered_standalone = tokenizer
            .apply_chat_template_user(prompt, tokenizer.system_prompt())
            .expect("render standalone VLM template");
        let rendered_llm = llm
            .apply_chat_template(prompt)
            .expect("render LLM VLM template");
        assert_eq!(rendered_standalone, rendered_llm);
        assert!(rendered_standalone.contains(prompt));
        assert_ne!(rendered_standalone, prompt);

        let messages = [ChatMessage::new("user", prompt)];
        let messages_standalone = tokenizer
            .apply_chat_template(&messages, true)
            .expect("standalone VLM messages");
        let messages_llm = llm
            .apply_chat_template_messages(&messages)
            .expect("LLM VLM messages");
        assert_eq!(messages_standalone, messages_llm);
        assert!(messages_standalone.contains(prompt));
    }
    let rendered = llm
        .apply_chat_template(prompt)
        .expect("render VLM template");
    assert_eq!(
        tokenizer.encode(&rendered, false).expect("encode rendered"),
        llm.tokenizer_encode(&rendered, false)
            .expect("LLM encode rendered")
    );

    let error = tokenizer
        .encode("bad\0text", false)
        .expect_err("NUL text must be rejected");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
}

#[test]
fn asr_wav_and_pcm_generation_and_context() {
    let Some((model, audio)) = asr_assets("ASR multimodal generation test") else {
        return;
    };
    let _guard = lock_model();

    let (wav_rate, samples) = read_wav_pcm16_mono(&audio);
    let mut llm = Llm::open(&model, &greedy_options()).expect("open ASR model");
    let capabilities = llm.capabilities().expect("ASR capabilities");
    let config = llm.config().expect("ASR config");
    assert!(capabilities.audio, "ASR must report audio capability");
    assert!(
        !capabilities.vision,
        "ASR must not report vision capability"
    );
    assert_eq!(capabilities.audio, config.is_audio().unwrap());
    assert_eq!(capabilities.vision, config.is_visual().unwrap());
    assert_eq!(capabilities.talker, config.has_talker().unwrap());

    let wav_prompt = MediaPrompt::new(asr_template("aud0")).with_audio(
        "aud0",
        AudioInput::from_wav_path(&audio).expect("WAV path input"),
    );
    reset_for_generation(&mut llm);
    let wav_ids = llm
        .tokenizer_encode_multimodal(&wav_prompt, false)
        .expect("encode WAV prompt");
    assert!(!wav_ids.is_empty());
    let mut wav_logits_var = llm.forward(&wav_ids, true).expect("prefill WAV prompt");
    let wav_logits = snapshot_logits(&mut wav_logits_var);
    let wav_tokens = greedy_decode(&mut llm, wav_logits_var, 8);
    assert!(
        !wav_tokens.is_empty(),
        "ASR greedy decoding should produce at least one non-stop token"
    );
    assert!(wav_tokens.len() <= 8);
    let bytes = llm
        .tokenizer_decode(wav_tokens[0])
        .expect("decode ASR token");
    assert!(!bytes.is_empty());

    let wav_context = llm.context().expect("ASR context after WAV decode");
    assert!(wav_context.all_seq_len >= wav_ids.len());
    assert!(wav_context.sample_us > 0);
    assert!(wav_context.audio_us > 0, "audio_us must be positive");
    assert!(
        wav_context.audio_input_s > 0.0,
        "audio_input_s must be positive"
    );
    assert_eq!(wav_context.vision_us, 0);
    assert_eq!(wav_context.pixels_mp, 0.0);

    llm.reset().expect("reset ASR after WAV decode");
    let reset_context = llm.context().expect("ASR context after reset");
    assert_eq!(reset_context.all_seq_len, 0);
    assert_eq!(reset_context.gen_seq_len, 0);
    assert_eq!(reset_context.audio_us, 0);
    assert_eq!(reset_context.audio_input_s, 0.0);
    assert_eq!(reset_context.vision_us, 0);
    assert_eq!(reset_context.pixels_mp, 0.0);

    llm.generate_init(None)
        .expect("initialize second ASR generation");
    let second_wav_ids = llm
        .tokenizer_encode_multimodal(&wav_prompt, false)
        .expect("second WAV encode");
    assert_eq!(second_wav_ids, wav_ids);
    let second_logits = llm
        .forward(&second_wav_ids, true)
        .expect("second WAV prefill");
    let second_wav_tokens = greedy_decode(&mut llm, second_logits, 8);
    assert_eq!(second_wav_tokens, wav_tokens);

    let pcm_prompt = MediaPrompt::new(asr_template("aud0")).with_audio(
        "aud0",
        AudioInput::from_pcm_f32(samples.clone()).expect("PCM input"),
    );
    reset_for_generation(&mut llm);
    let pcm_ids = llm
        .tokenizer_encode_multimodal(&pcm_prompt, false)
        .expect("encode PCM prompt");
    assert!(!pcm_ids.is_empty());
    let mut pcm_logits_var = llm.forward(&pcm_ids, true).expect("prefill PCM prompt");
    let pcm_logits = snapshot_logits(&mut pcm_logits_var);
    let pcm_tokens = greedy_decode(&mut llm, pcm_logits_var, 8);
    let pcm_context = llm.context().expect("ASR context after PCM decode");
    assert!(pcm_context.audio_us > 0);
    assert!(pcm_context.audio_input_s > 0.0);
    assert_eq!(pcm_context.vision_us, 0);
    assert_eq!(pcm_context.pixels_mp, 0.0);
    assert!(!pcm_tokens.is_empty());

    if wav_rate == 16_000 {
        assert_eq!(
            pcm_tokens, wav_tokens,
            "PCM at 16 kHz must produce the same greedy tokens as the WAV file"
        );
        assert_logits_close(&wav_logits, &pcm_logits, "WAV vs PCM logits");
        let expected_duration = samples.len() as f32 / 16_000.0;
        assert!(
            (wav_context.audio_input_s - expected_duration).abs() <= expected_duration * 0.05,
            "WAV audio_input_s {} should approximate duration {expected_duration}",
            wav_context.audio_input_s
        );
    } else {
        note(&format!(
            "WAV sample rate {wav_rate} is not 16 kHz; skipping PCM/WAV equivalence assertion"
        ));
    }
    llm.reset().expect("final ASR reset");
}

#[test]
fn asr_invalid_inputs_and_recoverability() {
    let Some((model, audio)) = asr_assets("ASR validation test") else {
        return;
    };
    let _guard = lock_model();

    let mut llm = Llm::open(&model, &greedy_options()).expect("open ASR model");
    let valid_prompt = MediaPrompt::new(asr_template("aud0")).with_audio(
        "aud0",
        AudioInput::from_wav_path(&audio).expect("WAV path input"),
    );

    for (label, error) in [
        (
            "empty PCM",
            AudioInput::from_pcm_f32(Vec::new()).expect_err("empty PCM must fail"),
        ),
        (
            "NUL WAV path",
            AudioInput::from_wav_path("bad\0audio.wav").expect_err("NUL WAV path must fail"),
        ),
        (
            "short RGB8",
            ImageInput::from_rgb8(1, 1, vec![0_u8; 2]).expect_err("short RGB8 must fail"),
        ),
    ] {
        assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{label}");
        assert_eq!(error.raw_code(), -1, "{label}");
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = AudioInput::from_pcm_f32(vec![bad]).expect_err("non-finite PCM must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    let pcm = AudioInput::from_pcm_f32(vec![0.0_f32; 16]).expect("valid PCM");
    let nul_template = MediaPrompt::new("bad\0template").with_audio("aud0", pcm.clone());
    let error = llm
        .tokenizer_encode_multimodal(&nul_template, false)
        .expect_err("NUL template must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);
    let nul_key = MediaPrompt::new(asr_template("k")).with_audio("bad\0key", pcm.clone());
    let error = llm
        .tokenizer_encode_multimodal(&nul_key, false)
        .expect_err("NUL key must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    let corrupt = ImageInput::from_encoded_bytes(vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0,
    ])
    .expect("PNG magic passes construction validation");
    let corrupt_prompt = MediaPrompt::new("<img>bad</img>Describe").with_image("bad", corrupt);
    let error = llm
        .tokenizer_encode_multimodal(&corrupt_prompt, false)
        .expect_err("corrupt image must fail materialization");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -6);

    let missing =
        std::env::temp_dir().join(format!("mnnx-missing-audio-{}.wav", std::process::id()));
    let missing_input =
        AudioInput::from_wav_path(&missing).expect("missing WAV construction is ok");
    let missing_prompt = MediaPrompt::new(asr_template("aud0")).with_audio("aud0", missing_input);
    let error = llm
        .tokenizer_encode_multimodal(&missing_prompt, false)
        .expect_err("missing audio file must fail MNN audio processing");
    assert_eq!(error.kind(), ErrorKind::OperationFailed);
    assert_eq!(error.raw_code(), -4);
    let failed_context = llm.context().expect("context after failed media encode");
    assert_eq!(failed_context.status, LlmStatus::InternalError);

    let text_ids = llm
        .tokenizer_encode("hello", true)
        .expect("text encode while MNN context is errored");
    let error = llm
        .generate(&text_ids, Some(1))
        .expect_err("generate while MNN context is errored must fail");
    assert_eq!(error.kind(), ErrorKind::OperationFailed);
    assert_eq!(error.raw_code(), -4);

    reset_for_generation(&mut llm);
    let ids = llm
        .tokenizer_encode_multimodal(&valid_prompt, false)
        .expect("valid ASR encode after errors");
    assert!(!ids.is_empty());
    let mut logits = llm
        .forward(&ids, true)
        .expect("valid ASR prefill after errors");
    let _ = snapshot_logits(&mut logits);
    let token = llm.sample(&logits).expect("sample recovered ASR logits");
    let _ = llm.tokenizer_decode(token).expect("decode recovered token");
    let context = llm.context().expect("recovered ASR context");
    assert!(context.audio_us > 0);
    assert!(context.audio_input_s > 0.0);
    assert_eq!(context.vision_us, 0);
    assert_eq!(context.pixels_mp, 0.0);
    llm.reset().expect("final ASR reset");
}

#[test]
fn asr_standalone_tokenizer_parity() {
    let Some(model) = env_model_path("MNNX_ASR_MODEL", "ASR standalone tokenizer test") else {
        return;
    };
    let _guard = lock_model();

    let mut llm = Llm::open(&model, &LlmOptions::new()).expect("open ASR model");
    let mut tokenizer = Tokenizer::open_model(&model).expect("open standalone ASR tokenizer");
    let config = llm.config().expect("ASR config");
    assert!(config.is_audio().expect("is_audio"));
    assert!(!config.is_visual().expect("is_visual"));
    assert_eq!(
        tokenizer.system_prompt(),
        config.system_prompt().expect("system_prompt")
    );

    let prompt = "Hello";
    for add_special in [false, true] {
        let standalone = tokenizer
            .encode(prompt, add_special)
            .expect("standalone ASR encode");
        assert!(!standalone.is_empty());
        assert_eq!(
            standalone,
            llm.tokenizer_encode(prompt, add_special)
                .expect("LLM ASR tokenize")
        );
    }
    let standalone = tokenizer
        .encode(prompt, true)
        .expect("standalone ASR encode");
    assert_eq!(
        tokenizer.decode(standalone[0]).expect("standalone decode"),
        llm.tokenizer_decode(standalone[0]).expect("LLM decode")
    );

    let has_template = tokenizer.has_chat_template().expect("ASR template flag");
    assert_eq!(
        has_template,
        llm.has_chat_template().expect("LLM ASR template flag")
    );
    if has_template {
        assert!(
            !tokenizer
                .chat_template()
                .expect("ASR chat template")
                .is_empty()
        );
        let _ = tokenizer.chat_template_eos().expect("ASR template eos");
        let rendered_standalone = tokenizer
            .apply_chat_template_user(prompt, tokenizer.system_prompt())
            .expect("render standalone ASR template");
        let rendered_llm = llm
            .apply_chat_template(prompt)
            .expect("render LLM ASR template");
        assert_eq!(rendered_standalone, rendered_llm);
        assert!(rendered_standalone.contains(prompt));

        let messages = [ChatMessage::new("user", prompt)];
        let messages_standalone = tokenizer
            .apply_chat_template(&messages, true)
            .expect("standalone ASR messages");
        let messages_llm = llm
            .apply_chat_template_messages(&messages)
            .expect("LLM ASR messages");
        assert_eq!(messages_standalone, messages_llm);
    }
}

#[test]
fn text_model_media_prompt_tokenization_and_errors() {
    let Some(model) = env_model_path("MNNX_LLM_MODEL", "text model media prompt test") else {
        return;
    };
    let _guard = lock_model();

    let mut llm = Llm::open(&model, &greedy_options()).expect("open text model");
    let capabilities = llm.capabilities().expect("text capabilities");
    assert!(!capabilities.vision);
    assert!(!capabilities.audio);

    let rgb = ImageInput::from_rgb8(1, 1, vec![1_u8, 2, 3]).expect("valid RGB8");
    let image_template = vlm_template("k");
    let image_prompt = MediaPrompt::new(image_template.clone()).with_image("k", rgb);
    let multimodal_ids = llm
        .tokenizer_encode_multimodal(&image_prompt, false)
        .expect("text model multimodal tokenization");
    let text_ids = llm
        .tokenizer_encode(&image_template, false)
        .expect("text tokenization");
    assert!(!multimodal_ids.is_empty());
    assert_eq!(
        multimodal_ids, text_ids,
        "the text LLM tokenizes the prompt template and ignores media"
    );

    let pcm = AudioInput::from_pcm_f32(vec![0.0_f32; 16]).expect("valid PCM");
    let audio_template = asr_template("k");
    let audio_prompt = MediaPrompt::new(audio_template.clone()).with_audio("k", pcm);
    let multimodal_audio_ids = llm
        .tokenizer_encode_multimodal(&audio_prompt, false)
        .expect("text model audio prompt tokenization");
    let text_audio_ids = llm
        .tokenizer_encode(&audio_template, false)
        .expect("text audio template tokenization");
    assert_eq!(multimodal_audio_ids, text_audio_ids);

    let corrupt = ImageInput::from_encoded_bytes(vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0,
    ])
    .expect("PNG magic passes construction validation");
    let corrupt_prompt = MediaPrompt::new(vlm_template("bad")).with_image("bad", corrupt);
    let error = llm
        .tokenizer_encode_multimodal(&corrupt_prompt, false)
        .expect_err("corrupt encoded image must fail decode");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -6);

    let nul_template = MediaPrompt::new("bad\0template");
    let error = llm
        .tokenizer_encode_multimodal(&nul_template, false)
        .expect_err("NUL template must fail before native calls");
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(error.raw_code(), -1);

    reset_for_generation(&mut llm);
    let ids = llm
        .tokenizer_encode_multimodal(&image_prompt, false)
        .expect("valid multimodal encode on text model");
    let mut logits = llm.forward(&ids, true).expect("text prefill");
    let _ = snapshot_logits(&mut logits);
    let token = llm.sample(&logits).expect("sample text logits");
    let _ = llm.tokenizer_decode(token).expect("decode sampled token");
    llm.reset().expect("final text reset");
}
