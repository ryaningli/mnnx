//! Option-patch builders for MNN-LLM configuration.
//!
//! [`LlmOptions`] and [`MediaRuntimeOptions`] collect only explicitly set
//! fields. Preparing an [`LlmOptions`] serializes those fields into MNN
//! configuration keys followed by raw `config_json` overrides in insertion
//! order. Rust never parses configuration; MNN's `set_config` applies every
//! patch and owns all defaults.

use crate::backend::Backend;
use crate::config::{Memory, Power, Precision};
use crate::error::{Error, Result};

use super::patch::JsonObject;
use super::sampler::SamplerConfig;

/// Returns the MNN LLM `backend_type` value for `backend`.
///
/// MNN's LLM config recognizes `"npu"` for `MNN_FORWARD_NN` rather than
/// `"nn"`, and recognizes `"cpu"` without a separate CPU-extension name.
/// `Backend::CpuExtension` therefore serializes as `"cpu"`; all other values
/// use [`Backend::name`]. MNN's LLM backend converter maps unrecognized names
/// (for example `"musa"`) to `MNN_FORWARD_AUTO`.
fn llm_backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Nn => "npu",
        Backend::CpuExtension => "cpu",
        other => other.name(),
    }
}

/// Option-patch builder for the nested `mllm` media-runtime configuration.
///
/// Every field is unset until explicitly configured; unset fields are omitted
/// from the emitted object so MNN's defaults apply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaRuntimeOptions {
    backend: Option<Backend>,
    threads: Option<usize>,
    precision: Option<Precision>,
    power: Option<Power>,
    memory: Option<Memory>,
}

impl MediaRuntimeOptions {
    /// Creates an empty media-runtime patch with every field unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the media-runtime `backend_type`.
    ///
    /// See [`LlmOptions::with_backend`] for the MNN LLM backend-name mapping.
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Sets the media-runtime `thread_num`.
    ///
    /// The value must fit MNN's `i32` configuration integer range; larger
    /// values fail option preparation.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Sets the media-runtime `precision` name.
    pub fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = Some(precision);
        self
    }

    /// Sets the media-runtime `power` name.
    pub fn with_power(mut self, power: Power) -> Self {
        self.power = Some(power);
        self
    }

    /// Sets the media-runtime `memory` name.
    pub fn with_memory(mut self, memory: Memory) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Returns the configured media-runtime backend.
    pub fn backend(&self) -> Option<Backend> {
        self.backend
    }

    /// Returns the configured media-runtime thread count.
    pub fn threads(&self) -> Option<usize> {
        self.threads
    }

    /// Returns the configured media-runtime precision.
    pub fn precision(&self) -> Option<Precision> {
        self.precision
    }

    /// Returns the configured media-runtime power mode.
    pub fn power(&self) -> Option<Power> {
        self.power
    }

    /// Returns the configured media-runtime memory mode.
    pub fn memory(&self) -> Option<Memory> {
        self.memory
    }
}

fn write_runtime_fields(
    object: &mut JsonObject,
    backend: Option<Backend>,
    threads: Option<usize>,
    precision: Option<Precision>,
    power: Option<Power>,
    memory: Option<Memory>,
) -> Result<()> {
    if let Some(backend) = backend {
        object.string("backend_type", llm_backend_name(backend));
    }
    if let Some(threads) = threads {
        let threads = i32::try_from(threads).map_err(|_| Error::invalid_argument())?;
        object.int("thread_num", i64::from(threads));
    }
    if let Some(precision) = precision {
        object.string("precision", precision.name());
    }
    if let Some(power) = power {
        object.string("power", power.name());
    }
    if let Some(memory) = memory {
        object.string("memory", memory.name());
    }
    Ok(())
}

/// Option-patch builder for `Llm::open`.
///
/// Unset typed fields are omitted so MNN's defaults remain in effect. Prepared
/// patches apply the typed object first, then each raw `config_json` override
/// in insertion order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LlmOptions {
    backend: Option<Backend>,
    threads: Option<usize>,
    precision: Option<Precision>,
    power: Option<Power>,
    memory: Option<Memory>,
    reuse_kv: Option<bool>,
    prompt_cache: Option<bool>,
    kvcache_mmap: Option<bool>,
    prefix_cache_path: Option<String>,
    tmp_path: Option<String>,
    attention_mode: Option<i32>,
    media_runtime: Option<MediaRuntimeOptions>,
    sampler: Option<SamplerConfig>,
    config_json: Vec<String>,
}

impl LlmOptions {
    /// Creates empty options with every typed field and override list unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the MNN `backend_type` key.
    ///
    /// `Backend::Nn` serializes as `"npu"` because MNN's LLM config recognizes
    /// `"npu"` for `MNN_FORWARD_NN`. `Backend::CpuExtension` serializes as
    /// `"cpu"` because MNN's LLM config has no separate CPU-extension name.
    /// Other backends use [`Backend::name`]; MNN maps unrecognized LLM backend
    /// names (such as `"musa"`) to `MNN_FORWARD_AUTO`.
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Sets the MNN `thread_num` key.
    ///
    /// The value must fit MNN's `i32` configuration integer range; larger
    /// values fail option preparation.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Sets the MNN `precision` key.
    pub fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = Some(precision);
        self
    }

    /// Sets the MNN `power` key.
    pub fn with_power(mut self, power: Power) -> Self {
        self.power = Some(power);
        self
    }

    /// Sets the MNN `memory` key.
    pub fn with_memory(mut self, memory: Memory) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Sets the MNN `reuse_kv` key.
    ///
    /// Controls whether MNN keeps KV state across generation calls. Unset
    /// leaves MNN's default in effect.
    pub fn with_reuse_kv(mut self, reuse_kv: bool) -> Self {
        self.reuse_kv = Some(reuse_kv);
        self
    }

    /// Sets the MNN `prompt_cache` key.
    ///
    /// Enables MNN's prompt-cache prefix matching and delta prefill for
    /// [`Llm::response_messages`](super::Llm::response_messages). Unset leaves
    /// MNN's default in effect.
    pub fn with_prompt_cache(mut self, prompt_cache: bool) -> Self {
        self.prompt_cache = Some(prompt_cache);
        self
    }

    /// Sets the MNN `kvcache_mmap` key.
    ///
    /// Enables MNN's disk-backed KV cache and is required by
    /// [`Llm::set_prefix_cache_file`](super::Llm::set_prefix_cache_file). MNN
    /// captures this during runtime setup, so set it before load.
    pub fn with_kvcache_mmap(mut self, kvcache_mmap: bool) -> Self {
        self.kvcache_mmap = Some(kvcache_mmap);
        self
    }

    /// Sets the MNN `prefix_cache_path` key.
    ///
    /// MNN manages prefix file naming under this directory
    /// (`<prefix_cache_path>/<filename>_<layer>...`) and captures the path
    /// during runtime setup at load. The caller owns the directory and file
    /// lifecycle.
    pub fn with_prefix_cache_path(mut self, prefix_cache_path: impl Into<String>) -> Self {
        self.prefix_cache_path = Some(prefix_cache_path.into());
        self
    }

    /// Sets the MNN `tmp_path` key.
    ///
    /// MNN uses this directory for disk cache files and captures it during
    /// runtime setup at load.
    pub fn with_tmp_path(mut self, tmp_path: impl Into<String>) -> Self {
        self.tmp_path = Some(tmp_path.into());
        self
    }

    /// Sets the MNN `attention_mode` key.
    ///
    /// Unset leaves MNN's default and any MNN-derived attention mode in effect.
    pub fn with_attention_mode(mut self, attention_mode: i32) -> Self {
        self.attention_mode = Some(attention_mode);
        self
    }

    /// Sets the nested `mllm` media-runtime patch.
    ///
    /// Calling this method emits an `mllm` object even when the nested patch
    /// has no fields set; nested unset fields are still omitted.
    pub fn with_media_runtime(mut self, value: MediaRuntimeOptions) -> Self {
        self.media_runtime = Some(value);
        self
    }

    /// Sets the top-level sampler patch.
    pub fn with_sampler(mut self, value: SamplerConfig) -> Self {
        self.sampler = Some(value);
        self
    }

    /// Appends a raw JSON override applied after the typed patch.
    ///
    /// Overrides are kept verbatim in insertion order and are never parsed or
    /// rewritten in Rust; MNN's `set_config` consumes them.
    pub fn with_config_json(mut self, json: impl Into<String>) -> Self {
        self.config_json.push(json.into());
        self
    }

    /// Returns the configured backend.
    pub fn backend(&self) -> Option<Backend> {
        self.backend
    }

    /// Returns the configured thread count.
    pub fn threads(&self) -> Option<usize> {
        self.threads
    }

    /// Returns the configured precision.
    pub fn precision(&self) -> Option<Precision> {
        self.precision
    }

    /// Returns the configured power mode.
    pub fn power(&self) -> Option<Power> {
        self.power
    }

    /// Returns the configured memory mode.
    pub fn memory(&self) -> Option<Memory> {
        self.memory
    }

    /// Returns the configured `reuse_kv` value.
    pub fn reuse_kv(&self) -> Option<bool> {
        self.reuse_kv
    }

    /// Returns the configured `prompt_cache` value.
    pub fn prompt_cache(&self) -> Option<bool> {
        self.prompt_cache
    }

    /// Returns the configured `kvcache_mmap` value.
    pub fn kvcache_mmap(&self) -> Option<bool> {
        self.kvcache_mmap
    }

    /// Returns the configured `prefix_cache_path` value.
    pub fn prefix_cache_path(&self) -> Option<&str> {
        self.prefix_cache_path.as_deref()
    }

    /// Returns the configured `tmp_path` value.
    pub fn tmp_path(&self) -> Option<&str> {
        self.tmp_path.as_deref()
    }

    /// Returns the configured `attention_mode` value.
    pub fn attention_mode(&self) -> Option<i32> {
        self.attention_mode
    }

    /// Returns the configured media-runtime patch.
    pub fn media_runtime(&self) -> Option<&MediaRuntimeOptions> {
        self.media_runtime.as_ref()
    }

    /// Returns the configured sampler patch.
    pub fn sampler(&self) -> Option<&SamplerConfig> {
        self.sampler.as_ref()
    }

    /// Returns the raw JSON overrides in insertion order.
    pub fn config_json_overrides(&self) -> &[String] {
        &self.config_json
    }

    /// Serializes the option patches for `Llm::open`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for non-finite sampler floats or a
    /// thread count outside MNN's `i32` range.
    pub(crate) fn prepare(&self) -> Result<PreparedLlmOptions> {
        let mut object = JsonObject::new();
        write_runtime_fields(
            &mut object,
            self.backend,
            self.threads,
            self.precision,
            self.power,
            self.memory,
        )?;
        if let Some(reuse_kv) = self.reuse_kv {
            object.bool("reuse_kv", reuse_kv);
        }
        if let Some(prompt_cache) = self.prompt_cache {
            object.bool("prompt_cache", prompt_cache);
        }
        if let Some(kvcache_mmap) = self.kvcache_mmap {
            object.bool("kvcache_mmap", kvcache_mmap);
        }
        if let Some(prefix_cache_path) = &self.prefix_cache_path {
            object.string("prefix_cache_path", prefix_cache_path);
        }
        if let Some(tmp_path) = &self.tmp_path {
            object.string("tmp_path", tmp_path);
        }
        if let Some(attention_mode) = self.attention_mode {
            object.int("attention_mode", i64::from(attention_mode));
        }
        if let Some(media_runtime) = &self.media_runtime {
            let mut nested = JsonObject::new();
            write_runtime_fields(
                &mut nested,
                media_runtime.backend,
                media_runtime.threads,
                media_runtime.precision,
                media_runtime.power,
                media_runtime.memory,
            )?;
            object.object("mllm", nested);
        }
        if let Some(sampler) = &self.sampler {
            sampler.write_fields(&mut object)?;
        }

        let mut patches =
            Vec::with_capacity(usize::from(!object.is_empty()) + self.config_json.len());
        if !object.is_empty() {
            patches.push(object.finish());
        }
        patches.extend(self.config_json.iter().cloned());
        Ok(PreparedLlmOptions { patches })
    }
}

/// Ordered JSON patches produced from [`LlmOptions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedLlmOptions {
    patches: Vec<String>,
}

impl PreparedLlmOptions {
    /// Returns the patches in application order.
    pub(crate) fn patches(&self) -> &[String] {
        &self.patches
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;
    use crate::llm::token::TokenId;

    fn patches(options: &LlmOptions) -> Vec<String> {
        options
            .prepare()
            .expect("options prepare")
            .patches()
            .to_vec()
    }

    #[test]
    fn empty_options_produce_no_patches() {
        let options = LlmOptions::new();
        assert!(options.prepare().unwrap().patches().is_empty());
        assert_eq!(options, LlmOptions::default());
        assert!(patches(&options).is_empty());
    }

    #[test]
    fn llm_option_fields_map_to_mnn_keys() {
        let cases = [
            (
                LlmOptions::new().with_backend(Backend::Cpu),
                r#"{"backend_type":"cpu"}"#,
            ),
            (
                LlmOptions::new().with_backend(Backend::Nn),
                r#"{"backend_type":"npu"}"#,
            ),
            (
                LlmOptions::new().with_backend(Backend::CpuExtension),
                r#"{"backend_type":"cpu"}"#,
            ),
            (
                LlmOptions::new().with_backend(Backend::Vulkan),
                r#"{"backend_type":"vulkan"}"#,
            ),
            (LlmOptions::new().with_threads(4), r#"{"thread_num":4}"#),
            (
                LlmOptions::new().with_precision(Precision::LowBf16),
                r#"{"precision":"low_bf16"}"#,
            ),
            (
                LlmOptions::new().with_power(Power::High),
                r#"{"power":"high"}"#,
            ),
            (
                LlmOptions::new().with_memory(Memory::Low),
                r#"{"memory":"low"}"#,
            ),
            (
                LlmOptions::new().with_reuse_kv(true),
                r#"{"reuse_kv":true}"#,
            ),
            (
                LlmOptions::new().with_prompt_cache(false),
                r#"{"prompt_cache":false}"#,
            ),
            (
                LlmOptions::new().with_kvcache_mmap(true),
                r#"{"kvcache_mmap":true}"#,
            ),
            (
                LlmOptions::new().with_prefix_cache_path("prefixcache"),
                r#"{"prefix_cache_path":"prefixcache"}"#,
            ),
            (
                LlmOptions::new().with_tmp_path("tmp"),
                r#"{"tmp_path":"tmp"}"#,
            ),
            (
                LlmOptions::new().with_attention_mode(10),
                r#"{"attention_mode":10}"#,
            ),
        ];
        for (options, expected) in cases {
            assert_eq!(patches(&options), vec![expected.to_string()]);
        }
    }

    #[test]
    fn cache_option_fields_preserve_order_and_unset_fields() {
        let options = LlmOptions::new()
            .with_reuse_kv(true)
            .with_prompt_cache(true)
            .with_kvcache_mmap(true)
            .with_prefix_cache_path("prefixcache")
            .with_tmp_path("tmp")
            .with_attention_mode(10);
        assert_eq!(
            patches(&options),
            vec![
                r#"{"reuse_kv":true,"prompt_cache":true,"kvcache_mmap":true,"prefix_cache_path":"prefixcache","tmp_path":"tmp","attention_mode":10}"#
                    .to_string()
            ]
        );
        assert_eq!(options.reuse_kv(), Some(true));
        assert_eq!(options.prompt_cache(), Some(true));
        assert_eq!(options.kvcache_mmap(), Some(true));
        assert_eq!(options.prefix_cache_path(), Some("prefixcache"));
        assert_eq!(options.tmp_path(), Some("tmp"));
        assert_eq!(options.attention_mode(), Some(10));

        let partial = LlmOptions::new()
            .with_prefix_cache_path("escaped\"path\n")
            .with_attention_mode(-1);
        assert_eq!(
            patches(&partial),
            vec![r#"{"prefix_cache_path":"escaped\"path\n","attention_mode":-1}"#.to_string()]
        );
        assert_eq!(partial.reuse_kv(), None);
        assert_eq!(partial.prompt_cache(), None);
        assert_eq!(partial.kvcache_mmap(), None);
        assert_eq!(partial.prefix_cache_path(), Some("escaped\"path\n"));
        assert_eq!(partial.tmp_path(), None);
        assert_eq!(partial.attention_mode(), Some(-1));

        let ordered = LlmOptions::new()
            .with_memory(Memory::Low)
            .with_reuse_kv(true)
            .with_media_runtime(MediaRuntimeOptions::new())
            .with_sampler(SamplerConfig::greedy());
        assert_eq!(
            patches(&ordered),
            vec![
                r#"{"memory":"low","reuse_kv":true,"mllm":{},"sampler_type":"greedy"}"#.to_string()
            ]
        );
    }

    #[test]
    fn media_runtime_fields_map_to_nested_mllm_keys() {
        let runtime = MediaRuntimeOptions::new()
            .with_backend(Backend::Vulkan)
            .with_threads(2)
            .with_precision(Precision::Low)
            .with_power(Power::Low)
            .with_memory(Memory::High);
        assert_eq!(runtime.backend(), Some(Backend::Vulkan));
        assert_eq!(runtime.threads(), Some(2));
        assert_eq!(runtime.precision(), Some(Precision::Low));
        assert_eq!(runtime.power(), Some(Power::Low));
        assert_eq!(runtime.memory(), Some(Memory::High));

        let options = LlmOptions::new().with_media_runtime(runtime);
        assert_eq!(
            patches(&options),
            vec![
                r#"{"mllm":{"backend_type":"vulkan","thread_num":2,"precision":"low","power":"low","memory":"high"}}"#
                    .to_string()
            ]
        );

        let empty_runtime = LlmOptions::new().with_media_runtime(MediaRuntimeOptions::new());
        assert_eq!(patches(&empty_runtime), vec![r#"{"mllm":{}}"#.to_string()]);
    }

    #[test]
    fn full_llm_options_serialize_typed_object_then_nothing_else() {
        let options = LlmOptions::new()
            .with_backend(Backend::Nn)
            .with_threads(4)
            .with_precision(Precision::LowBf16)
            .with_power(Power::High)
            .with_memory(Memory::Low)
            .with_media_runtime(
                MediaRuntimeOptions::new()
                    .with_backend(Backend::CpuExtension)
                    .with_threads(2)
                    .with_precision(Precision::Low)
                    .with_power(Power::Low)
                    .with_memory(Memory::High),
            )
            .with_sampler(SamplerConfig::greedy());
        assert_eq!(
            patches(&options),
            vec![
                r#"{"backend_type":"npu","thread_num":4,"precision":"low_bf16","power":"high","memory":"low","mllm":{"backend_type":"cpu","thread_num":2,"precision":"low","power":"low","memory":"high"},"sampler_type":"greedy"}"#
                    .to_string()
            ]
        );
    }

    #[test]
    fn empty_sampler_adds_no_keys() {
        let options = LlmOptions::new().with_sampler(SamplerConfig::new());
        assert!(patches(&options).is_empty());
    }

    #[test]
    fn raw_json_overrides_follow_typed_patches_in_insertion_order() {
        let options = LlmOptions::new()
            .with_config_json(r#"{"raw":"first"}"#)
            .with_threads(2)
            .with_config_json(r#"{"raw":"second"}"#);
        assert_eq!(
            patches(&options),
            vec![
                r#"{"thread_num":2}"#.to_string(),
                r#"{"raw":"first"}"#.to_string(),
                r#"{"raw":"second"}"#.to_string(),
            ]
        );
    }

    #[test]
    fn raw_only_options_preserve_order_and_getters() {
        let options = LlmOptions::new()
            .with_config_json(r#"{"a":1}"#)
            .with_config_json(r#"{"b":2}"#);
        assert_eq!(
            options.config_json_overrides(),
            &[r#"{"a":1}"#.to_string(), r#"{"b":2}"#.to_string()]
        );
        assert_eq!(
            patches(&options),
            vec![r#"{"a":1}"#.to_string(), r#"{"b":2}"#.to_string()]
        );
    }

    #[test]
    fn getters_return_configured_values() {
        let runtime = MediaRuntimeOptions::new().with_threads(3);
        let sampler = SamplerConfig::greedy();
        let options = LlmOptions::new()
            .with_backend(Backend::OpenCl)
            .with_threads(6)
            .with_precision(Precision::High)
            .with_power(Power::Low)
            .with_memory(Memory::High)
            .with_media_runtime(runtime.clone())
            .with_sampler(sampler.clone())
            .with_config_json("{}");

        assert_eq!(options.backend(), Some(Backend::OpenCl));
        assert_eq!(options.threads(), Some(6));
        assert_eq!(options.precision(), Some(Precision::High));
        assert_eq!(options.power(), Some(Power::Low));
        assert_eq!(options.memory(), Some(Memory::High));
        assert_eq!(options.media_runtime(), Some(&runtime));
        assert_eq!(options.sampler(), Some(&sampler));
        assert_eq!(options.config_json_overrides(), &["{}".to_string()]);
    }

    #[test]
    fn sampler_with_non_finite_float_fails_preparation() {
        let options =
            LlmOptions::new().with_sampler(SamplerConfig::new().with_temperature(f32::NAN));
        let error = options.prepare().expect_err("NaN must fail preparation");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn thread_counts_outside_mnn_i32_range_are_rejected() {
        let overflow = i32::MAX as usize + 1;

        let top = LlmOptions::new().with_threads(overflow);
        let error = top.prepare().expect_err("overflowing top-level threads");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);

        let nested =
            LlmOptions::new().with_media_runtime(MediaRuntimeOptions::new().with_threads(overflow));
        let error = nested.prepare().expect_err("overflowing nested threads");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);

        let max = LlmOptions::new().with_threads(i32::MAX as usize);
        assert_eq!(
            patches(&max),
            vec![format!(r#"{{"thread_num":{}}}"#, i32::MAX)]
        );
    }

    #[test]
    fn full_sampler_fields_flatten_into_top_level_object() {
        let token = TokenId::new(5).unwrap();
        let options = LlmOptions::new().with_sampler(
            SamplerConfig::new()
                .with_temperature(0.75)
                .with_top_k(40)
                .with_logit_bias(token, -0.5)
                .with_banned_token(token),
        );
        assert_eq!(
            patches(&options),
            vec![
                r#"{"temperature":0.75,"top_k":40,"logit_bias":{"5":-0.5},"banned_tokens":[5]}"#
                    .to_string()
            ]
        );
    }
}
