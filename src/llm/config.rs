//! Read-only handle over an MNN `LlmConfig` snapshot.
//!
//! [`LlmConfig`] owns an MNN config snapshot loaded through the shim's
//! `context_file` merge glue. Getters forward directly to MNN's `LlmConfig`
//! accessors; Rust does not parse or merge configuration. Clones share the same
//! MNN snapshot.

use std::fmt;
use std::path::Path;
use std::ptr::NonNull;

use mnnx_sys::ffi as sys;

use super::ffi;
use crate::error::Result;

/// A read-only handle over an MNN `LlmConfig` snapshot.
///
/// `LlmConfig` is `Clone + Send + !Sync`. Clones and [`Llm::config`](super::Llm::config)
/// share the same MNN config snapshot; shim access to the snapshot is
/// serialized by a shared mutex. Each handle releases itself exactly once.
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<mnnx::llm::LlmConfig>();
/// ```
pub struct LlmConfig {
    raw: NonNull<sys::MnnxLlmConfig>,
}

// SAFETY: `LlmConfig` owns one wrapper handle around a shared snapshot. The
// snapshot and its mutex are shared by all descendant handles and the owning
// `Llm`; every shim read and merge takes that mutex. `!Sync` is preserved
// because MNN's own config accessors are not synchronized for shared borrows.
unsafe impl Send for LlmConfig {}

impl fmt::Debug for LlmConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmConfig").finish_non_exhaustive()
    }
}

impl Clone for LlmConfig {
    fn clone(&self) -> Self {
        // The shim retain shares the snapshot; allocation failure is the only
        // failure path and cannot be reported through `Clone`.
        let raw = ffi::config_retain(self.raw).expect("failed to retain MNN LlmConfig handle");
        Self { raw }
    }
}

impl Drop for LlmConfig {
    fn drop(&mut self) {
        ffi::config_destroy(self.raw);
    }
}

impl LlmConfig {
    /// Takes ownership of a config handle returned by the shim.
    pub(crate) fn from_raw(raw: NonNull<sys::MnnxLlmConfig>) -> Self {
        Self { raw }
    }

    /// Loads an MNN model or config snapshot from `path`.
    ///
    /// The path is forwarded to MNN; directory paths resolve to their
    /// `config.json`, packages use MNN's resource loader, and filesystem
    /// configurations apply MNN's `context_file` merge glue in the shim.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the path contains an interior
    /// NUL (or is not valid UTF-8 on non-Unix targets), or an MNN or shim error
    /// when the config cannot be loaded.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = ffi::path_cstring(path.as_ref())?;
        let raw = ffi::config_create(path.as_c_str())?;
        Ok(Self { raw })
    }

    /// Returns MNN's dumped configuration JSON.
    ///
    /// # Errors
    ///
    /// Returns an error when the config cannot be read or its dump is not
    /// valid UTF-8.
    pub fn dump_json(&self) -> Result<String> {
        ffi::config_dump(self.raw)
    }

    /// Returns MNN's sampler type (`sampler_type`).
    pub fn sampler_type(&self) -> Result<String> {
        ffi::config_sampler_type(self.raw)
    }

    /// Returns MNN's temperature value.
    pub fn temperature(&self) -> Result<f32> {
        ffi::config_temperature(self.raw)
    }

    /// Returns MNN's top-k value.
    pub fn top_k(&self) -> Result<i32> {
        ffi::config_top_k(self.raw)
    }

    /// Returns MNN's top-p value.
    pub fn top_p(&self) -> Result<f32> {
        ffi::config_top_p(self.raw)
    }

    /// Returns MNN's min-p value.
    pub fn min_p(&self) -> Result<f32> {
        ffi::config_min_p(self.raw)
    }

    /// Returns MNN's tail-free-sampling z value.
    pub fn tfs_z(&self) -> Result<f32> {
        ffi::config_tfs_z(self.raw)
    }

    /// Returns MNN's typical-sampling value.
    pub fn typical(&self) -> Result<f32> {
        ffi::config_typical(self.raw)
    }

    /// Returns MNN's repetition penalty.
    pub fn repetition_penalty(&self) -> Result<f32> {
        ffi::config_repetition_penalty(self.raw)
    }

    /// Returns MNN's presence penalty.
    pub fn presence_penalty(&self) -> Result<f32> {
        ffi::config_presence_penalty(self.raw)
    }

    /// Returns MNN's frequency penalty.
    pub fn frequency_penalty(&self) -> Result<f32> {
        ffi::config_frequency_penalty(self.raw)
    }

    /// Returns MNN's penalty window size.
    pub fn penalty_window(&self) -> Result<i32> {
        ffi::config_penalty_window(self.raw)
    }

    /// Returns MNN's n-gram size.
    pub fn ngram(&self) -> Result<i32> {
        ffi::config_ngram(self.raw)
    }

    /// Returns MNN's n-gram factor.
    pub fn ngram_factor(&self) -> Result<f32> {
        ffi::config_ngram_factor(self.raw)
    }

    /// Returns MNN's penalty sampler name.
    pub fn penalty_sampler(&self) -> Result<String> {
        ffi::config_penalty_sampler(self.raw)
    }

    /// Returns MNN's maximum new-token count.
    pub fn max_new_tokens(&self) -> Result<i32> {
        ffi::config_max_new_tokens(self.raw)
    }

    /// Returns MNN's maximum total-token count.
    pub fn max_all_tokens(&self) -> Result<i32> {
        ffi::config_max_all_tokens(self.raw)
    }

    /// Returns the configured system prompt.
    pub fn system_prompt(&self) -> Result<String> {
        ffi::config_system_prompt(self.raw)
    }

    /// Returns the configured tokenizer file path.
    pub fn tokenizer_file(&self) -> Result<String> {
        ffi::config_tokenizer_file(self.raw)
    }

    /// Returns the configured model type key.
    pub fn model_type(&self) -> Result<String> {
        ffi::config_model_type(self.raw)
    }

    /// Returns MNN's visual-model capability flag.
    pub fn is_visual(&self) -> Result<bool> {
        ffi::config_is_visual(self.raw)
    }

    /// Returns MNN's audio-model capability flag.
    pub fn is_audio(&self) -> Result<bool> {
        ffi::config_is_audio(self.raw)
    }

    /// Returns MNN's talker capability flag.
    pub fn has_talker(&self) -> Result<bool> {
        ffi::config_has_talker(self.raw)
    }

    /// Returns MNN's template-usage flag.
    pub fn use_template(&self) -> Result<bool> {
        ffi::config_use_template(self.raw)
    }

    /// Returns MNN's KV-reuse flag.
    pub fn reuse_kv(&self) -> Result<bool> {
        ffi::config_reuse_kv(self.raw)
    }

    /// Returns MNN's prompt-cache flag.
    pub fn prompt_cache(&self) -> Result<bool> {
        ffi::config_prompt_cache(self.raw)
    }

    /// Returns MNN's `kvcache_mmap` flag.
    pub fn kvcache_mmap(&self) -> Result<bool> {
        ffi::config_kvcache_mmap(self.raw)
    }

    /// Returns MNN's prefix-cache directory (`prefix_cache_path`).
    pub fn prefix_cache_path(&self) -> Result<String> {
        ffi::config_prefix_cache_path(self.raw)
    }

    /// Returns MNN's temporary cache directory (`tmp_path`).
    pub fn tmp_path(&self) -> Result<String> {
        ffi::config_tmp_path(self.raw)
    }

    /// Returns MNN's attention mode value.
    pub fn attention_mode(&self) -> Result<i32> {
        ffi::config_attention_mode(self.raw)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::error::ErrorKind;

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("mnnx-llm-{label}-{}-{unique}", std::process::id()));
            fs::create_dir_all(&path).expect("temp directory must be creatable");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn open_rejects_nul_path_before_native_call() {
        let error = LlmConfig::open("bad\0path").expect_err("NUL path");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn open_and_clone_share_the_snapshot() {
        let directory = TempDir::new("config");
        fs::write(
            directory.0.join("config.json"),
            r#"{
                "system_prompt": "hello",
                "temperature": 0.75,
                "top_k": 12,
                "is_visual": true,
                "prompt_cache": true,
                "kvcache_mmap": true,
                "prefix_cache_path": "custom_prefix",
                "tmp_path": "custom_tmp",
                "attention_mode": 10
            }"#,
        )
        .expect("config.json must be writable");
        fs::write(directory.0.join("context.json"), r#"{"user_name": "test"}"#)
            .expect("context.json must be writable");

        let config = LlmConfig::open(&directory.0).expect("config opens from directory");
        let clone = config.clone();

        assert_eq!(config.system_prompt().unwrap(), "hello");
        assert_eq!(clone.system_prompt().unwrap(), "hello");
        assert!((config.temperature().unwrap() - 0.75).abs() < 1e-6);
        assert_eq!(config.top_k().unwrap(), 12);
        assert!(config.is_visual().unwrap());
        assert!(!config.is_audio().unwrap());
        assert!(!config.has_talker().unwrap());
        for handle in [&config, &clone] {
            assert!(handle.prompt_cache().unwrap());
            assert!(handle.kvcache_mmap().unwrap());
            assert_eq!(handle.prefix_cache_path().unwrap(), "custom_prefix");
            assert_eq!(handle.tmp_path().unwrap(), "custom_tmp");
            assert_eq!(handle.attention_mode().unwrap(), 10);
        }

        let dump = config.dump_json().unwrap();
        assert!(dump.contains("\"system_prompt\":\"hello\""), "{dump}");
        assert!(dump.contains("\"user_name\":\"test\""), "{dump}");
        assert!(config.tokenizer_file().unwrap().ends_with("tokenizer.txt"));

        drop(clone);
        assert_eq!(config.system_prompt().unwrap(), "hello");
    }
}
