//! One-shot low-level MNN-LLM CLI example.
//!
//! Drives the raw token loop exposed by `mnnx::llm`: the standalone tokenizer
//! renders the model's single-user chat template and tokenizes the prompt, then
//! `Llm::reset`, `Llm::generate_init`, `Llm::forward`, `Llm::sample`, and
//! `Llm::is_stop` run one token at a time. Decoded token bytes are assembled by
//! a caller-side incremental UTF-8 decoder and printed to stdout.
//!
//! The chat template is applied by default; `--no-chat-template` passes the
//! prompt verbatim. MNN owns configuration and sampling defaults: CLI sampler
//! flags build an optional `SamplerConfig` patch and unset flags are omitted.
//! Media arguments accept `PATH` or `KEY=PATH`, and missing media markers are
//! prepended automatically so `--audio PATH` alone works for ASR.
//!
//! Run with `cargo run --example mnnx-cli --features llm -- --help` for the
//! full flag list.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fmt;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use mnnx::llm::{
    AudioInput, ImageInput, Llm, LlmContext, LlmOptions, MediaPrompt, MediaRuntimeOptions,
    SamplerConfig, Tokenizer,
};

/// Default upper bound on generated tokens.
const DEFAULT_MAX_NEW_TOKENS: usize = 256;

/// Example-local error printed as a concise message without debug quotes.
#[derive(Debug)]
struct CliError(String);

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl From<String> for CliError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for CliError {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

impl From<mnnx::Error> for CliError {
    fn from(error: mnnx::Error) -> Self {
        Self(error.to_string())
    }
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self(format!("I/O error: {error}"))
    }
}

type AppResult<T> = Result<T, CliError>;

/// Command-line arguments for the one-shot CLI.
#[derive(Debug, Parser)]
#[command(
    name = "mnnx-cli",
    about = "One-shot low-level MNN-LLM token generation CLI"
)]
struct Args {
    /// Model directory or model package/config file.
    #[arg(value_name = "MODEL")]
    model: PathBuf,

    /// Prompt content, rendered through the model's chat template by default.
    /// Optional when media inputs are present: missing media markers are
    /// prepended automatically, and `--audio` alone becomes an ASR prompt.
    #[arg(short = 'p', long)]
    prompt: Option<String>,

    /// Image input as PATH or KEY=PATH (plain paths get key img0, img1, ...).
    /// An `<img>KEY</img>` marker is prepended to the prompt when absent.
    #[arg(long = "image", value_name = "PATH|KEY=PATH")]
    image: Vec<String>,

    /// Audio input as PATH or KEY=PATH (plain paths get key audio0, audio1,
    /// ...). An `<audio>KEY</audio>` marker is prepended when absent.
    #[arg(long = "audio", value_name = "PATH|KEY=PATH")]
    audio: Vec<String>,

    /// Ask MNN's tokenizer to add special tokens.
    #[arg(long = "add-special-tokens")]
    add_special_tokens: bool,

    /// Pass --prompt verbatim instead of applying the model's chat template.
    #[arg(long = "no-chat-template")]
    no_chat_template: bool,

    /// Maximum number of tokens to generate (must be greater than zero).
    #[arg(
        short = 'n',
        long = "max-new-tokens",
        default_value_t = DEFAULT_MAX_NEW_TOKENS,
        value_parser = parse_max_new_tokens
    )]
    max_new_tokens: usize,

    /// Select MNN's greedy sampler instead of the model configuration mode.
    #[arg(long)]
    greedy: bool,

    /// Sampler temperature override (default: model configuration).
    #[arg(long)]
    temperature: Option<f32>,

    /// Sampler top-k override (default: model configuration).
    #[arg(long = "top-k")]
    top_k: Option<u32>,

    /// Sampler nucleus probability threshold override (default: model configuration).
    #[arg(long = "top-p")]
    top_p: Option<f32>,

    /// Sampler min-p probability threshold override (default: model configuration).
    #[arg(long = "min-p")]
    min_p: Option<f32>,

    /// Repetition penalty override (default: model configuration).
    #[arg(long = "repetition-penalty")]
    repetition_penalty: Option<f32>,

    /// LLM worker thread count override.
    #[arg(long)]
    threads: Option<usize>,

    /// Multimodal runtime worker thread count override.
    #[arg(long = "media-threads")]
    media_threads: Option<usize>,

    /// Print generated token IDs to stderr.
    #[arg(long = "show-tokens")]
    show_tokens: bool,

    /// Print LLM statistics to stderr after generation.
    #[arg(long = "show-stats")]
    show_stats: bool,
}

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

/// Parses and validates `--max-new-tokens`.
fn parse_max_new_tokens(value: &str) -> Result<usize, String> {
    let parsed: usize = value
        .parse()
        .map_err(|error| format!("invalid max new tokens {value:?}: {error}"))?;
    if parsed == 0 {
        return Err("max new tokens must be greater than zero".to_owned());
    }
    Ok(parsed)
}

/// One media argument with its explicit or auto-assigned prompt key.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MediaArg {
    key: String,
    path: String,
    explicit_key: bool,
}

/// Returns `true` when `key` matches `[A-Za-z0-9_.-]+`.
fn is_valid_media_key(key: &str) -> bool {
    !key.is_empty()
        && key
            .chars()
            .all(|value| value.is_ascii_alphanumeric() || matches!(value, '_' | '.' | '-'))
}

/// Parses a media argument as `PATH` or `KEY=PATH`.
///
/// A plain path receives a deterministic key (`img0`, `audio0`, ...). An
/// argument containing `=` is treated as `KEY=PATH` only when the prefix before
/// the first `=` is a valid media key; otherwise the whole argument is a path.
fn parse_media_arg(spec: &str, kind: &str, index: usize) -> Result<MediaArg, String> {
    if spec.is_empty() {
        return Err(format!("invalid {kind} argument: path must not be empty"));
    }
    if let Some((key, path)) = spec.split_once('=') {
        if key.is_empty() {
            return Err(format!(
                "invalid {kind} argument {spec:?}: key must not be empty"
            ));
        }
        if is_valid_media_key(key) {
            if path.is_empty() {
                return Err(format!(
                    "invalid {kind} argument {spec:?}: path must not be empty"
                ));
            }
            return Ok(MediaArg {
                key: key.to_owned(),
                path: path.to_owned(),
                explicit_key: true,
            });
        }
    }
    let prefix = if kind == "image" { "img" } else { "audio" };
    Ok(MediaArg {
        key: format!("{prefix}{index}"),
        path: spec.to_owned(),
        explicit_key: false,
    })
}

/// Resolves image and audio CLI arguments into keyed media descriptors.
fn resolve_media_args(args: &Args) -> Result<(Vec<MediaArg>, Vec<MediaArg>), String> {
    fn resolve(specs: &[String], kind: &str, prefix: &str) -> Result<Vec<MediaArg>, String> {
        let parsed = specs
            .iter()
            .enumerate()
            .map(|(index, spec)| parse_media_arg(spec, kind, index))
            .collect::<Result<Vec<_>, _>>()?;
        let mut used = HashSet::new();
        for arg in &parsed {
            if arg.explicit_key && !used.insert(arg.key.clone()) {
                return Err(format!("duplicate {kind} key '{}'", arg.key));
            }
        }
        let mut resolved = Vec::with_capacity(parsed.len());
        for (position, arg) in parsed.into_iter().enumerate() {
            let key = if arg.explicit_key {
                arg.key
            } else {
                let mut candidate_index = position;
                loop {
                    let candidate = format!("{prefix}{candidate_index}");
                    if used.insert(candidate.clone()) {
                        break candidate;
                    }
                    candidate_index += 1;
                }
            };
            resolved.push(MediaArg {
                key,
                path: arg.path,
                explicit_key: arg.explicit_key,
            });
        }
        Ok(resolved)
    }
    let images = resolve(&args.image, "image", "img")?;
    let audios = resolve(&args.audio, "audio", "audio")?;
    Ok((images, audios))
}

/// Builds the raw prompt text and prepends media markers that are absent.
fn build_prompt_text(args: &Args, images: &[MediaArg], audios: &[MediaArg]) -> AppResult<String> {
    let mut prompt = args.prompt.clone().unwrap_or_default();
    let mut prefix = String::new();
    for image in images {
        let marker = format!("<img>{}</img>", image.key);
        if !prompt.contains(&marker) {
            prefix.push_str(&marker);
        }
    }
    for audio in audios {
        let marker = format!("<audio>{}</audio>", audio.key);
        if !prompt.contains(&marker) {
            prefix.push_str(&marker);
        }
    }
    if prefix.is_empty() && prompt.is_empty() {
        return Err(CliError::from(
            "--prompt is required unless --image or --audio is provided",
        ));
    }
    if !prefix.is_empty() {
        prompt.insert_str(0, &prefix);
    }
    Ok(prompt)
}

/// Builds a sampler configuration patch from explicit CLI sampler flags.
///
/// Unset flags are omitted so the model configuration remains authoritative.
fn build_sampler_patch(args: &Args) -> AppResult<SamplerConfig> {
    let mut patch = if args.greedy {
        SamplerConfig::greedy()
    } else {
        SamplerConfig::new()
    };
    if let Some(temperature) = args.temperature {
        patch = patch.with_temperature(temperature);
    }
    if let Some(top_k) = args.top_k {
        let top_k = i32::try_from(top_k)
            .map_err(|_| format!("invalid --top-k {top_k}: exceeds i32::MAX"))?;
        patch = patch.with_top_k(top_k);
    }
    if let Some(top_p) = args.top_p {
        patch = patch.with_top_p(top_p);
    }
    if let Some(min_p) = args.min_p {
        patch = patch.with_min_p(min_p);
    }
    if let Some(repetition_penalty) = args.repetition_penalty {
        patch = patch.with_repetition_penalty(repetition_penalty);
    }
    Ok(patch)
}

/// Builds LLM options from thread and sampler flags.
///
/// Only explicitly set flags are included in the configuration patch.
fn build_llm_options(args: &Args) -> AppResult<LlmOptions> {
    let mut options = LlmOptions::new();
    if let Some(threads) = args.threads {
        options = options.with_threads(threads);
    }
    if let Some(media_threads) = args.media_threads {
        options =
            options.with_media_runtime(MediaRuntimeOptions::new().with_threads(media_threads));
    }
    let sampler = build_sampler_patch(args)?;
    if !sampler.is_empty() {
        options = options.with_sampler(sampler);
    }
    Ok(options)
}

/// Builds a multimodal prompt from a final template and resolved media.
fn build_media_prompt(
    template: &str,
    images: &[MediaArg],
    audios: &[MediaArg],
) -> AppResult<MediaPrompt> {
    let mut prompt = MediaPrompt::new(template);
    for image in images {
        prompt = prompt.with_image(image.key.clone(), ImageInput::from_path(&image.path)?);
    }
    for audio in audios {
        prompt = prompt.with_audio(audio.key.clone(), AudioInput::from_wav_path(&audio.path)?);
    }
    Ok(prompt)
}

/// Returns elapsed microseconds with saturation instead of panicking.
fn elapsed_us(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Runs one-shot generation for the parsed arguments.
fn run(args: &Args) -> AppResult<()> {
    let (images, audios) = resolve_media_args(args)?;
    let raw_prompt = build_prompt_text(args, &images, &audios)?;
    let options = build_llm_options(args)?;
    let mut tokenizer = Tokenizer::open_model(&args.model)?;
    let mut llm = Llm::open(&args.model, &options)?;

    let rendered = if args.no_chat_template {
        None
    } else {
        if !tokenizer.has_chat_template()? {
            return Err(CliError::from(
                "model tokenizer has no chat template; pass --no-chat-template to use --prompt verbatim",
            ));
        }
        Some(tokenizer.apply_chat_template_user(&raw_prompt, tokenizer.system_prompt())?)
    };
    let prompt_text = rendered.as_deref().unwrap_or(&raw_prompt);

    let has_media = !images.is_empty() || !audios.is_empty();
    let media_prompt = if has_media {
        Some(build_media_prompt(prompt_text, &images, &audios)?)
    } else {
        None
    };

    llm.reset()?;
    llm.generate_init(None)?;
    let prompt_tokens = match &media_prompt {
        Some(prompt) => llm.tokenizer_encode_multimodal(prompt, args.add_special_tokens)?,
        None => tokenizer.encode(prompt_text, args.add_special_tokens)?,
    };
    let prompt_token_count = prompt_tokens.len();
    let prefill_started = Instant::now();
    let mut logits = llm.forward(&prompt_tokens, true)?;
    let prefill_us = elapsed_us(prefill_started);

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut decoder = IncrementalUtf8Decoder::new();
    let mut generated = Vec::new();
    let mut output_ended_with_newline = true;
    let mut decode_us = 0u64;
    let mut decode_steps = 0usize;

    for step in 0..args.max_new_tokens {
        let token = llm.sample(&logits)?;
        if llm.is_stop(token)? {
            break;
        }
        let index = generated.len();
        generated.push(token);
        if args.show_tokens {
            eprintln!("token[{index}] = {}", token.get());
        }
        let bytes = llm.tokenizer_decode(token)?;
        let text = decoder.push(&bytes);
        if !text.is_empty() {
            output_ended_with_newline = text.ends_with('\n');
            out.write_all(text.as_bytes())?;
            out.flush()?;
        }
        if step + 1 < args.max_new_tokens {
            let decode_started = Instant::now();
            logits = llm.forward(&[token], false)?;
            decode_us = decode_us.saturating_add(elapsed_us(decode_started));
            decode_steps += 1;
        }
    }

    let tail = decoder.finish();
    if !tail.is_empty() {
        output_ended_with_newline = tail.ends_with('\n');
        out.write_all(tail.as_bytes())?;
        out.flush()?;
    }
    drop(out);

    if args.show_stats {
        let context = llm.context()?;
        let stats = StatsView::from_context(
            &context,
            prompt_token_count,
            generated.len(),
            decode_steps,
            prefill_us,
            decode_us,
        );
        eprintln!("{}", format_stats_report(&stats, output_ended_with_newline));
    }
    Ok(())
}

/// Snapshot of the fields needed for human-readable stats output.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StatsView {
    prompt_tokens: usize,
    decoded_tokens: usize,
    decode_steps: usize,
    prefill_us: u64,
    decode_us: u64,
    vision_us: u64,
    audio_us: u64,
    pixels_mp: f32,
    audio_input_s: f32,
}

impl StatsView {
    /// Builds a stats view from MNN's context plus caller-tracked token counts
    /// and durations.
    ///
    /// MNN's raw forward loop does not populate `prompt_len`, `prefill_us`, or
    /// `decode_us`, so the example times its own prefill and decode forward
    /// calls while reading media fields from the MNN context snapshot.
    fn from_context(
        context: &LlmContext,
        prompt_tokens: usize,
        decoded_tokens: usize,
        decode_steps: usize,
        prefill_us: u64,
        decode_us: u64,
    ) -> Self {
        Self {
            prompt_tokens,
            decoded_tokens,
            decode_steps,
            prefill_us,
            decode_us,
            vision_us: context.vision_us,
            audio_us: context.audio_us,
            pixels_mp: context.pixels_mp,
            audio_input_s: context.audio_input_s,
        }
    }
}

/// Formats the stats report, prepending a newline when output lacks one.
fn format_stats_report(stats: &StatsView, output_ended_with_newline: bool) -> String {
    let line = format_stats(stats);
    if output_ended_with_newline {
        line
    } else {
        format!("\n{line}")
    }
}

/// Formats stats as one line, omitting media fields that are zero/unused.
fn format_stats(stats: &StatsView) -> String {
    let mut line = format!(
        "stats: prompt_tokens={} decoded_tokens={} prefill={}{} decode={}{}",
        stats.prompt_tokens,
        stats.decoded_tokens,
        format_duration_us(stats.prefill_us),
        format_rate_suffix(stats.prompt_tokens, stats.prefill_us),
        format_duration_us(stats.decode_us),
        format_rate_suffix(stats.decode_steps, stats.decode_us)
    );
    if stats.vision_us > 0 || stats.pixels_mp > 0.0 {
        line.push_str(&format!(
            " vision={} pixels_mp={:.2}",
            format_duration_us(stats.vision_us),
            stats.pixels_mp
        ));
    }
    if stats.audio_us > 0 || stats.audio_input_s > 0.0 {
        line.push_str(&format!(
            " audio={} audio_input_s={:.2}",
            format_duration_us(stats.audio_us),
            stats.audio_input_s
        ));
    }
    line
}

/// Formats a throughput suffix as tokens per second when both inputs are non-zero.
fn format_rate_suffix(tokens: usize, micros: u64) -> String {
    if tokens == 0 || micros == 0 {
        return String::new();
    }
    let rate = tokens as f64 * 1_000_000.0 / micros as f64;
    format!(" ({rate:.2} tok/s)")
}

/// Formats a microsecond duration with compact human-readable units.
fn format_duration_us(micros: u64) -> String {
    if micros >= 1_000_000 {
        format!("{:.2}s", micros as f64 / 1_000_000.0)
    } else if micros >= 1_000 {
        format!("{:.1}ms", micros as f64 / 1_000.0)
    } else {
        format!("{micros}us")
    }
}

/// Caller-side incremental UTF-8 decoder over raw token bytes.
///
/// Incomplete trailing sequences are buffered across pushes; invalid bytes are
/// replaced with U+FFFD; an incomplete tail at [`Self::finish`] becomes one
/// U+FFFD replacement.
#[derive(Debug, Default)]
struct IncrementalUtf8Decoder {
    pending: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    fn new() -> Self {
        Self::default()
    }

    /// Appends `bytes` and returns newly decoded text.
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut output = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    output.push_str(valid);
                    self.pending.clear();
                    return output;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            output.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to).for_each(drop);
                    }
                    match error.error_len() {
                        Some(invalid_len) => {
                            output.push('\u{FFFD}');
                            self.pending.drain(..invalid_len).for_each(drop);
                        }
                        None => return output,
                    }
                }
            }
        }
    }

    /// Flushes an incomplete trailing sequence as U+FFFD.
    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        self.pending.clear();
        '\u{FFFD}'.to_string()
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use mnnx::ErrorKind;
    use mnnx::llm::LlmStatus;

    use super::*;

    fn parse_test_args(extra: &[&str]) -> Args {
        let mut argv = vec!["mnnx-cli", "model", "-p", "prompt"];
        argv.extend_from_slice(extra);
        Args::try_parse_from(argv).expect("valid test arguments")
    }

    fn args_without_prompt() -> Args {
        Args::try_parse_from(["mnnx-cli", "model"]).expect("parse deferred prompt")
    }

    #[test]
    fn defaults_and_flag_parsing_match_cli_contract() {
        let args = parse_test_args(&[]);
        assert_eq!(args.model, PathBuf::from("model"));
        assert_eq!(args.prompt.as_deref(), Some("prompt"));
        assert_eq!(args.max_new_tokens, 256);
        assert!(!args.add_special_tokens);
        assert!(!args.no_chat_template);
        assert!(!args.greedy);
        assert!(!args.show_tokens);
        assert!(!args.show_stats);
        assert!(args.image.is_empty());
        assert!(args.audio.is_empty());
        assert_eq!(args.temperature, None);
        assert_eq!(args.top_k, None);
        assert_eq!(args.top_p, None);
        assert_eq!(args.min_p, None);
        assert_eq!(args.repetition_penalty, None);
        assert_eq!(args.threads, None);
        assert_eq!(args.media_threads, None);

        let args = parse_test_args(&[
            "--add-special-tokens",
            "--no-chat-template",
            "--greedy",
            "-n",
            "8",
            "--temperature",
            "0.5",
            "--top-k",
            "4",
            "--top-p",
            "0.9",
            "--min-p",
            "0.05",
            "--repetition-penalty",
            "1.1",
            "--threads",
            "4",
            "--media-threads",
            "2",
            "--show-tokens",
            "--show-stats",
            "--image",
            "img=a.png",
            "--audio",
            "aud=b.wav",
        ]);
        assert!(args.add_special_tokens);
        assert!(args.no_chat_template);
        assert!(args.greedy);
        assert_eq!(args.max_new_tokens, 8);
        assert_eq!(args.temperature, Some(0.5));
        assert_eq!(args.top_k, Some(4));
        assert_eq!(args.top_p, Some(0.9));
        assert_eq!(args.min_p, Some(0.05));
        assert_eq!(args.repetition_penalty, Some(1.1));
        assert_eq!(args.threads, Some(4));
        assert_eq!(args.media_threads, Some(2));
        assert!(args.show_tokens);
        assert!(args.show_stats);
        assert_eq!(args.image, ["img=a.png"]);
        assert_eq!(args.audio, ["aud=b.wav"]);

        let audio_only =
            Args::try_parse_from(["mnnx-cli", "model", "--audio", "sample.wav"]).expect("audio");
        assert_eq!(audio_only.prompt, None);
        assert_eq!(audio_only.audio, ["sample.wav"]);

        let long = Args::try_parse_from([
            "mnnx-cli",
            "model",
            "--prompt",
            "other",
            "--max-new-tokens",
            "1",
        ])
        .expect("long flags");
        assert_eq!(long.prompt.as_deref(), Some("other"));
        assert_eq!(long.max_new_tokens, 1);
    }

    #[test]
    fn max_new_tokens_rejects_zero_and_invalid_values() {
        assert_eq!(parse_max_new_tokens("1").expect("one token"), 1);
        assert_eq!(parse_max_new_tokens("256").expect("default"), 256);
        let error = parse_max_new_tokens("0").expect_err("zero must fail");
        assert!(error.contains("greater than zero"), "{error}");
        assert!(parse_max_new_tokens("-1").is_err());
        assert!(parse_max_new_tokens("abc").is_err());

        let error = Args::try_parse_from(["mnnx-cli", "model", "-p", "prompt", "-n", "0"])
            .expect_err("clap must reject zero max new tokens");
        assert!(error.to_string().contains("greater than zero"), "{error}");
    }

    #[test]
    fn media_arg_parsing_accepts_plain_paths_and_explicit_keys() {
        let explicit_image =
            parse_media_arg("img=/path/a=b.png", "image", 0).expect("valid explicit image arg");
        assert_eq!(explicit_image.key, "img");
        assert_eq!(explicit_image.path, "/path/a=b.png");

        let explicit_audio =
            parse_media_arg("aud=/a=b=c.wav", "audio", 0).expect("valid explicit audio arg");
        assert_eq!(explicit_audio.key, "aud");
        assert_eq!(explicit_audio.path, "/a=b=c.wav");

        let plain_audio =
            parse_media_arg("/path/sample.wav", "audio", 2).expect("plain audio path");
        assert_eq!(plain_audio.key, "audio2");
        assert_eq!(plain_audio.path, "/path/sample.wav");

        let equals_path = parse_media_arg("/path/a=b.wav", "audio", 1).expect("path with equals");
        assert_eq!(equals_path.key, "audio1");
        assert_eq!(equals_path.path, "/path/a=b.wav");

        let plain_image = parse_media_arg("photo.png", "image", 0).expect("plain image path");
        assert_eq!(plain_image.key, "img0");
        assert_eq!(plain_image.path, "photo.png");

        let invalid_key_prefix =
            parse_media_arg("bad key=photo.png", "image", 3).expect("invalid key prefix is a path");
        assert_eq!(invalid_key_prefix.key, "img3");
        assert_eq!(invalid_key_prefix.path, "bad key=photo.png");

        let punctuation_key =
            parse_media_arg("img.0-a_b=photo.png", "image", 0).expect("valid key characters");
        assert_eq!(punctuation_key.key, "img.0-a_b");
        assert_eq!(punctuation_key.path, "photo.png");

        let error = parse_media_arg("=path.png", "image", 0).expect_err("empty key");
        assert!(error.contains("key must not be empty"), "{error}");
        let error = parse_media_arg("img=", "image", 0).expect_err("empty path");
        assert!(error.contains("path must not be empty"), "{error}");
        let error = parse_media_arg("=", "audio", 0).expect_err("empty key and path");
        assert!(error.contains("key must not be empty"), "{error}");
        let error = parse_media_arg("", "audio", 0).expect_err("empty path");
        assert!(error.contains("path must not be empty"), "{error}");
    }

    #[test]
    fn media_args_reject_duplicate_keys_and_skip_explicit_auto_keys() {
        let duplicate = Args::try_parse_from([
            "mnnx-cli",
            "model",
            "--audio",
            "aud=a.wav",
            "--audio",
            "aud=b.wav",
        ])
        .expect("duplicate media arguments parse");
        let error = resolve_media_args(&duplicate).expect_err("duplicate key must fail");
        assert!(error.contains("duplicate audio key 'aud'"), "{error}");

        let collision = Args::try_parse_from([
            "mnnx-cli",
            "model",
            "--image",
            "img1=a.png",
            "--image",
            "b.png",
        ])
        .expect("colliding media arguments parse");
        let (images, audios) = resolve_media_args(&collision).expect("auto key skips explicit");
        assert!(audios.is_empty());
        assert_eq!(images[0].key, "img1");
        assert_eq!(images[1].key, "img2");
    }

    #[test]
    fn prompt_text_prepends_missing_media_markers_and_audio_needs_no_prompt() {
        let audio_only =
            Args::try_parse_from(["mnnx-cli", "model", "--audio", "sample.wav"]).expect("audio");
        let (images, audios) = resolve_media_args(&audio_only).expect("resolve audio");
        assert!(images.is_empty());
        assert_eq!(audios.len(), 1);
        assert_eq!(
            build_prompt_text(&audio_only, &images, &audios).expect("audio prompt"),
            "<audio>audio0</audio>"
        );

        let with_prompt = Args::try_parse_from([
            "mnnx-cli",
            "model",
            "--audio",
            "a.wav",
            "-p",
            "Transcribe this.",
        ])
        .expect("audio with prompt");
        let (images, audios) = resolve_media_args(&with_prompt).expect("resolve audio");
        assert_eq!(
            build_prompt_text(&with_prompt, &images, &audios).expect("combined prompt"),
            "<audio>audio0</audio>Transcribe this."
        );

        let explicit_marker = Args::try_parse_from([
            "mnnx-cli",
            "model",
            "--audio",
            "aud=a.wav",
            "-p",
            "Before <audio>aud</audio> after",
        ])
        .expect("explicit marker");
        let (images, audios) = resolve_media_args(&explicit_marker).expect("resolve audio");
        assert_eq!(
            build_prompt_text(&explicit_marker, &images, &audios).expect("kept prompt"),
            "Before <audio>aud</audio> after"
        );

        let mixed = Args::try_parse_from([
            "mnnx-cli",
            "model",
            "--image",
            "photo.png",
            "--audio",
            "sample.wav",
            "-p",
            "Describe both.",
        ])
        .expect("mixed media");
        let (images, audios) = resolve_media_args(&mixed).expect("resolve mixed");
        assert_eq!(
            build_prompt_text(&mixed, &images, &audios).expect("mixed prompt"),
            "<img>img0</img><audio>audio0</audio>Describe both."
        );

        let text_only = args_without_prompt();
        let (images, audios) = resolve_media_args(&text_only).expect("resolve empty media");
        let error = build_prompt_text(&text_only, &images, &audios)
            .expect_err("prompt is required without media");
        assert!(
            error.to_string().contains("--prompt is required"),
            "{error}"
        );
    }

    #[test]
    fn sampler_patch_only_sets_explicit_flags_and_greedy() {
        let empty = build_sampler_patch(&parse_test_args(&[])).expect("valid empty patch");
        assert_eq!(empty, SamplerConfig::new());
        assert!(empty.is_empty());

        let greedy = build_sampler_patch(&parse_test_args(&["--greedy"])).expect("valid greedy");
        assert_eq!(greedy, SamplerConfig::greedy());
        assert!(!greedy.is_empty());

        let configured = build_sampler_patch(&parse_test_args(&[
            "--greedy",
            "--temperature",
            "0.5",
            "--top-k",
            "4",
            "--top-p",
            "0.9",
            "--min-p",
            "0.05",
            "--repetition-penalty",
            "1.2",
        ]))
        .expect("valid greedy overrides");
        let expected = SamplerConfig::greedy()
            .with_temperature(0.5)
            .with_top_k(4)
            .with_top_p(0.9)
            .with_min_p(0.05)
            .with_repetition_penalty(1.2);
        assert_eq!(configured, expected);

        let stochastic = build_sampler_patch(&parse_test_args(&[
            "--temperature",
            "0.5",
            "--top-k",
            "4",
            "--top-p",
            "0.9",
            "--min-p",
            "0.05",
            "--repetition-penalty",
            "1.2",
        ]))
        .expect("valid sampler overrides");
        let expected_stochastic = SamplerConfig::new()
            .with_temperature(0.5)
            .with_top_k(4)
            .with_top_p(0.9)
            .with_min_p(0.05)
            .with_repetition_penalty(1.2);
        assert_eq!(stochastic, expected_stochastic);
        assert_ne!(configured, stochastic);

        let error = build_sampler_patch(&parse_test_args(&["--top-k", "4294967295"]))
            .expect_err("top-k exceeding i32::MAX must fail");
        assert!(error.to_string().contains("--top-k"), "{error}");

        let empty_options = build_llm_options(&parse_test_args(&[])).expect("empty options");
        assert!(empty_options.sampler().is_none());
        let greedy_options =
            build_llm_options(&parse_test_args(&["--greedy"])).expect("greedy options");
        let greedy_patch = SamplerConfig::greedy();
        assert_eq!(greedy_options.sampler(), Some(&greedy_patch));

        let invalid =
            LlmOptions::new().with_sampler(SamplerConfig::new().with_temperature(f32::NAN));
        let error = Llm::open("model", &invalid).expect_err("non-finite temperature must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn llm_options_apply_thread_flags_only_when_present() {
        let empty = build_llm_options(&parse_test_args(&[])).expect("empty options");
        assert_eq!(empty.threads(), None);
        assert!(empty.media_runtime().is_none());
        assert!(empty.sampler().is_none());

        let media_only = build_llm_options(&parse_test_args(&["--media-threads", "2"]))
            .expect("media thread options");
        assert_eq!(media_only.threads(), None);
        assert_eq!(
            media_only
                .media_runtime()
                .and_then(|runtime| runtime.threads()),
            Some(2)
        );

        let both = build_llm_options(&parse_test_args(&[
            "--threads",
            "3",
            "--media-threads",
            "2",
        ]))
        .expect("thread options");
        assert_eq!(both.threads(), Some(3));
        assert_eq!(
            both.media_runtime().and_then(|runtime| runtime.threads()),
            Some(2)
        );
    }

    #[test]
    fn incremental_utf8_decoder_handles_split_multibyte_sequences() {
        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.push(&[0xE4]), "");
        assert_eq!(decoder.push(&[0xBD]), "");
        assert_eq!(decoder.push(&[0xA0]), "\u{4F60}");
        assert_eq!(decoder.finish(), "");

        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.push(b"a"), "a");
        assert_eq!(decoder.push(&[0xF0]), "");
        assert_eq!(decoder.push(&[0x9F]), "");
        assert_eq!(decoder.push(&[0x98]), "");
        assert_eq!(decoder.push(&[0x80]), "\u{1F600}");
        assert_eq!(decoder.push(b"b"), "b");
        assert_eq!(decoder.finish(), "");

        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.push(&[0xE4, 0xBD]), "");
        assert_eq!(decoder.push(&[0xA0, 0xE5]), "\u{4F60}");
        assert_eq!(decoder.push(&[0xA5]), "");
        assert_eq!(decoder.push(&[0xBD]), "\u{597D}");
        assert_eq!(decoder.finish(), "");
    }

    #[test]
    fn incremental_utf8_decoder_replaces_invalid_bytes_and_incomplete_tail() {
        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.push(b"ok\xff!"), "ok\u{FFFD}!");
        assert_eq!(decoder.finish(), "");

        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.push(b"hi\xe4\xbd"), "hi");
        assert_eq!(decoder.finish(), "\u{FFFD}");
        assert_eq!(decoder.finish(), "");

        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.push(&[0xE4, 0xBD]), "");
        assert_eq!(decoder.push(b"A"), "\u{FFFD}A");
        assert_eq!(decoder.finish(), "");

        let mut decoder = IncrementalUtf8Decoder::new();
        assert_eq!(decoder.push(&[0xC0, 0xAF]), "\u{FFFD}\u{FFFD}");
        assert_eq!(decoder.finish(), "");
    }

    #[test]
    fn stats_view_reads_timings_and_media_from_llm_context() {
        let context = LlmContext {
            prompt_len: 99,
            gen_seq_len: 77,
            all_seq_len: 176,
            load_us: 1,
            vision_us: 2_000_000,
            audio_us: 3,
            prefill_us: 400,
            decode_us: 500,
            sample_us: 1,
            ttfa_us: 1,
            pixels_mp: 2.5,
            audio_input_s: 1.25,
            current_token: None,
            status: LlmStatus::NormalFinished,
        };
        let view = StatsView::from_context(&context, 12, 34, 33, 400, 500);
        assert_eq!(view.prompt_tokens, 12);
        assert_eq!(view.decoded_tokens, 34);
        assert_eq!(view.decode_steps, 33);
        assert_eq!(view.prefill_us, 400);
        assert_eq!(view.decode_us, 500);
        assert_eq!(view.vision_us, 2_000_000);
        assert_eq!(view.audio_us, 3);
        assert_eq!(view.pixels_mp, 2.5);
        assert_eq!(view.audio_input_s, 1.25);
    }

    #[test]
    fn stats_formatting_is_single_line_and_conditional_on_media() {
        let text = StatsView {
            prompt_tokens: 10,
            decoded_tokens: 140,
            decode_steps: 140,
            prefill_us: 34_678,
            decode_us: 1_271_286,
            vision_us: 0,
            audio_us: 0,
            pixels_mp: 0.0,
            audio_input_s: 0.0,
        };
        assert_eq!(
            format_stats(&text),
            "stats: prompt_tokens=10 decoded_tokens=140 prefill=34.7ms (288.37 tok/s) decode=1.27s (110.12 tok/s)"
        );

        let vlm = StatsView {
            prompt_tokens: 2056,
            decoded_tokens: 15,
            decode_steps: 15,
            prefill_us: 26_235_316,
            decode_us: 344_475,
            vision_us: 18_832_701,
            audio_us: 0,
            pixels_mp: 2.088_960_2,
            audio_input_s: 0.0,
        };
        assert_eq!(
            format_stats(&vlm),
            "stats: prompt_tokens=2056 decoded_tokens=15 prefill=26.24s (78.37 tok/s) decode=344.5ms (43.54 tok/s) vision=18.83s pixels_mp=2.09"
        );

        let asr = StatsView {
            prompt_tokens: 62,
            decoded_tokens: 8,
            decode_steps: 8,
            prefill_us: 877_649,
            decode_us: 456_104,
            vision_us: 0,
            audio_us: 174_314,
            pixels_mp: 0.0,
            audio_input_s: 3.791,
        };
        assert_eq!(
            format_stats(&asr),
            "stats: prompt_tokens=62 decoded_tokens=8 prefill=877.6ms (70.64 tok/s) decode=456.1ms (17.54 tok/s) audio=174.3ms audio_input_s=3.79"
        );

        let both = StatsView {
            vision_us: 5_000_000,
            audio_us: 500,
            pixels_mp: 1.0,
            audio_input_s: 1.5,
            ..vlm
        };
        assert_eq!(
            format_stats(&both),
            "stats: prompt_tokens=2056 decoded_tokens=15 prefill=26.24s (78.37 tok/s) decode=344.5ms (43.54 tok/s) vision=5.00s pixels_mp=1.00 audio=500us audio_input_s=1.50"
        );
    }

    #[test]
    fn stats_report_prepends_newline_only_when_output_lacks_one() {
        let stats = StatsView {
            prompt_tokens: 1,
            decoded_tokens: 2,
            decode_steps: 0,
            prefill_us: 0,
            decode_us: 0,
            vision_us: 0,
            audio_us: 0,
            pixels_mp: 0.0,
            audio_input_s: 0.0,
        };
        let line = format_stats(&stats);
        assert_eq!(format_stats_report(&stats, true), line);
        assert_eq!(format_stats_report(&stats, false), format!("\n{line}"));
    }

    #[test]
    fn stats_omit_rate_when_tokens_or_duration_are_zero() {
        assert_eq!(format_rate_suffix(0, 100), "");
        assert_eq!(format_rate_suffix(10, 0), "");
        assert_eq!(format_rate_suffix(10, 1_000_000), " (10.00 tok/s)");
    }

    #[test]
    fn duration_formatting_uses_readable_units() {
        assert_eq!(format_duration_us(0), "0us");
        assert_eq!(format_duration_us(999), "999us");
        assert_eq!(format_duration_us(1_000), "1.0ms");
        assert_eq!(format_duration_us(10_000), "10.0ms");
        assert_eq!(format_duration_us(1_000_000), "1.00s");
        assert_eq!(format_duration_us(1_234_567), "1.23s");
    }
}
