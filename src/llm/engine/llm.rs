//! Safe handle over MNN's LLM engine.
//!
//! [`Llm`] owns one `MnnxLlm` shim handle. Every operation forwards to the
//! matching `mnnx_llm_*` entry: MNN owns loading, generation, sampling,
//! tokenization, template rendering, history, and KV-cache state. Rust only
//! converts strings and token slices, checks status codes, and releases the
//! handle on drop.

use std::ffi::CStr;
use std::fmt;
use std::path::Path;
use std::ptr::NonNull;

use mnnx_sys::ffi as sys;

use crate::error::{Error, Result};
use crate::llm::config::LlmConfig;
use crate::llm::ffi;
use crate::llm::media::MediaPrompt;
use crate::llm::options::{LlmOptions, PreparedLlmOptions};
use crate::llm::token::TokenId;
use crate::llm::tokenizer::ChatMessage;
use crate::llm::var::Var;

use super::context::{LlmCapabilities, LlmContext, Stage};

/// A loaded MNN-LLM engine handle.
///
/// `Llm` is `Send` and not `Sync`. It owns the native MNN handle and releases
/// it when dropped. Configuration patches are applied in order during
/// [`Llm::open`], and all generation, sampling, tokenization, and context
/// operations delegate directly to MNN.
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<mnnx::llm::Llm>();
/// ```
pub struct Llm {
    raw: NonNull<sys::MnnxLlm>,
}

// SAFETY: `Llm` uniquely owns one MNN LLM handle. Mutating operations take
// `&mut self`, and MNN's LLM state is not synchronized for shared access, so
// `Send` is implemented while `Sync` is not.
unsafe impl Send for Llm {}

impl fmt::Debug for Llm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Llm").finish_non_exhaustive()
    }
}

impl Drop for Llm {
    fn drop(&mut self) {
        ffi::llm_destroy(self.raw);
    }
}

fn token_ids_to_raw(tokens: &[TokenId]) -> Vec<i32> {
    tokens.iter().map(|token| token.get()).collect()
}

fn max_new_tokens_arg(max_new_tokens: Option<usize>) -> Result<i32> {
    match max_new_tokens {
        Some(value) => i32::try_from(value).map_err(|_| Error::invalid_argument()),
        None => Ok(-1),
    }
}

fn run_response_buffered(
    end_with: Option<&str>,
    max_new_tokens: Option<usize>,
    call: impl FnOnce(Option<&CStr>, i32) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let end_with = end_with.map(ffi::c_string).transpose()?;
    let max_new_tokens = max_new_tokens_arg(max_new_tokens)?;
    call(end_with.as_deref(), max_new_tokens)
}

fn run_response_callback<F>(
    end_with: Option<&str>,
    max_new_tokens: Option<usize>,
    mut on_output: F,
    call: impl FnOnce(Option<&CStr>, i32, &mut ffi::OutputCallbackState) -> Result<()>,
) -> Result<()>
where
    F: FnMut(&[u8]),
{
    let end_with = end_with.map(ffi::c_string).transpose()?;
    let max_new_tokens = max_new_tokens_arg(max_new_tokens)?;
    let mut callback = |chunk: &[u8]| {
        on_output(chunk);
        true
    };
    let mut state = ffi::OutputCallbackState::new(&mut callback);
    call(end_with.as_deref(), max_new_tokens, &mut state)
}

/// Applies prepared patches in order, loads the handle, and destroys it if any
/// step fails.
fn apply_prepared_patches_and_load<H>(
    handle: H,
    prepared: &PreparedLlmOptions,
    mut set_config: impl FnMut(&H, &str) -> Result<()>,
    mut load: impl FnMut(&H) -> Result<()>,
    destroy: impl FnOnce(H),
) -> Result<H> {
    let outcome = (|| {
        for patch in prepared.patches() {
            set_config(&handle, patch)?;
        }
        load(&handle)
    })();
    match outcome {
        Ok(()) => Ok(handle),
        Err(error) => {
            destroy(handle);
            Err(error)
        }
    }
}

impl Llm {
    /// Opens and loads an MNN LLM model at `path`.
    ///
    /// [`LlmOptions`] typed patches and raw overrides are applied in order
    /// through MNN's `set_config`, then MNN loads the model. Any failure after
    /// the native handle is created destroys it before returning the error.
    /// Option preparation (for example non-finite float rejection) happens
    /// before any native call.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the path or an option string
    /// contains an interior NUL (or the path is not valid UTF-8 on non-Unix
    /// targets), when option preparation fails, or an MNN or shim error when
    /// creation, configuration, or loading fails.
    pub fn open(path: impl AsRef<Path>, options: &LlmOptions) -> Result<Self> {
        let path = ffi::path_cstring(path.as_ref())?;
        let prepared = options.prepare()?;
        let raw = ffi::llm_create(path.as_c_str())?;
        let raw = apply_prepared_patches_and_load(
            raw,
            &prepared,
            |raw, patch| {
                let content = ffi::c_string(patch)?;
                ffi::llm_set_config(*raw, content.as_c_str())
            },
            |raw| ffi::llm_load(*raw),
            ffi::llm_destroy,
        )?;
        Ok(Self { raw })
    }

    /// Returns the model capabilities reported by the resolved config snapshot.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the capability query fails.
    pub fn capabilities(&self) -> Result<LlmCapabilities> {
        let raw = ffi::llm_capabilities(self.raw)?;
        Ok(LlmCapabilities::from_raw(&raw))
    }

    /// Returns a config handle sharing the engine's config snapshot.
    ///
    /// [`Llm::set_config`] updates the shared snapshot, so existing handles
    /// observe accepted patches.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the config handle cannot be created.
    pub fn config(&self) -> Result<LlmConfig> {
        let raw = ffi::config_clone_from_llm(self.raw)?;
        Ok(LlmConfig::from_raw(raw))
    }

    /// Returns MNN's dumped configuration JSON.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the config dump fails or is not valid
    /// UTF-8.
    pub fn dump_config(&mut self) -> Result<String> {
        ffi::llm_dump_config(self.raw)
    }

    /// Applies one JSON configuration patch through MNN and updates the
    /// snapshot shared with [`Llm::config`] and [`Llm::dump_config`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `json` contains an interior NUL,
    /// or an MNN or shim error when MNN rejects the patch.
    pub fn set_config(&mut self, json: &str) -> Result<()> {
        let content = ffi::c_string(json)?;
        ffi::llm_set_config(self.raw, content.as_c_str())
    }

    /// Resets MNN's LLM context state.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the model is not loaded or the reset
    /// fails.
    pub fn reset(&mut self) -> Result<()> {
        ffi::llm_reset(self.raw)
    }

    /// Initializes MNN's generation state, optionally setting the end string.
    ///
    /// `None` leaves MNN's existing end string untouched.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `end_with` contains an interior
    /// NUL, or an MNN or shim error when initialization fails.
    pub fn generate_init(&mut self, end_with: Option<&str>) -> Result<()> {
        let end_with = end_with.map(ffi::c_string).transpose()?;
        ffi::llm_generate_init(self.raw, end_with.as_deref())
    }

    /// Runs one MNN forward step for `tokens` and returns the logits [`Var`].
    ///
    /// `is_prefill` selects MNN's initial prefill versus incremental decode
    /// step; no Rust state machine wraps the call.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty `tokens` slice, a
    /// negative ID, or an ID outside the loaded model's vocabulary, or an MNN
    /// or shim error when the forward step fails.
    pub fn forward(&mut self, tokens: &[TokenId], is_prefill: bool) -> Result<Var> {
        let raw_tokens = token_ids_to_raw(tokens);
        let raw = ffi::llm_forward(self.raw, &raw_tokens, is_prefill)?;
        Ok(Var::from_raw(raw))
    }

    /// Samples a token from `logits` using MNN's sampler over the full tensor.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when sampling fails or MNN reports an
    /// invalid token.
    pub fn sample(&mut self, logits: &Var) -> Result<TokenId> {
        self.sample_offset_size(logits, 0, 0)
    }

    /// Samples a token from `logits` using MNN's validated offset/size
    /// semantics.
    ///
    /// Offset and size are range checked to fit MNN's `i32` arguments. The
    /// shim rejects negative values and ranges outside `logits`; otherwise it
    /// forwards to MNN, whose `offset && size` condition samples the full
    /// tensor when either value is zero.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `offset` or `size` exceeds MNN's
    /// `i32` range or the shim rejects the range, or an MNN or shim error when
    /// sampling fails.
    pub fn sample_range(&mut self, logits: &Var, offset: usize, size: usize) -> Result<TokenId> {
        let offset = i32::try_from(offset).map_err(|_| Error::invalid_argument())?;
        let size = i32::try_from(size).map_err(|_| Error::invalid_argument())?;
        self.sample_offset_size(logits, offset, size)
    }

    fn sample_offset_size(&mut self, logits: &Var, offset: i32, size: i32) -> Result<TokenId> {
        let token = ffi::llm_sample(self.raw, logits.raw(), offset, size)?;
        TokenId::new(token)
    }

    /// Runs MNN's token generation loop for `tokens`.
    ///
    /// `None` leaves MNN's configured `max_new_tokens` default in effect.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty `tokens` slice, a
    /// negative ID, an ID outside the loaded model's vocabulary, or a
    /// `max_new_tokens` value outside MNN's `i32` range; returns an MNN or shim
    /// error when generation fails or MNN ends in an error status.
    pub fn generate(
        &mut self,
        tokens: &[TokenId],
        max_new_tokens: Option<usize>,
    ) -> Result<Vec<TokenId>> {
        let raw_tokens = token_ids_to_raw(tokens);
        let max_new_tokens = match max_new_tokens {
            Some(value) => i32::try_from(value).map_err(|_| Error::invalid_argument())?,
            None => -1,
        };
        ffi::llm_generate(self.raw, &raw_tokens, max_new_tokens)
    }

    /// Advances MNN's stateful generation loop by `max_new_tokens`.
    ///
    /// Maps to MNN's `Llm::generate(int max_token)` continuation form: it
    /// consumes logits produced by a prior prefill-only `response`/`generate`
    /// call and writes any text through MNN's current context ostream (which
    /// remains unset in `mnnx`). `0` performs no generation (MNN marks the
    /// context status `MaxTokensFinished`). Intended for caller-owned stepping
    /// loops: sample tokens are visible through [`Llm::context`]
    /// (`current_token` / `status`) after each call.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `max_new_tokens` exceeds MNN's
    /// `i32` range, an invalid-state error when the model is not loaded or has
    /// no prefill logits from a non-empty sequence, or an MNN or shim error
    /// when generation ends in an error status.
    pub fn generate_continuation(&mut self, max_new_tokens: usize) -> Result<()> {
        let max_new_tokens =
            i32::try_from(max_new_tokens).map_err(|_| Error::invalid_argument())?;
        ffi::llm_generate_continuation(self.raw, max_new_tokens)
    }

    /// Runs MNN's `Llm::response` for pre-encoded `tokens` and returns the raw
    /// output bytes.
    ///
    /// MNN owns tokenization state, history rollback, generation, and terminal
    /// status; this overload calls MNN's token response path and does not use
    /// `response_messages`' prompt-cache prefix matching. `end_with == None`
    /// leaves MNN's default `"\n"`; `Some("")` suppresses the extra newline.
    /// `max_new_tokens == Some(0)` performs MNN's prefill-only response.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty `tokens` slice, a
    /// negative or out-of-vocabulary token id, a NUL in `end_with`, or a
    /// `max_new_tokens` value outside MNN's `i32` range, or an MNN or shim
    /// error when MNN ends the response in an error status.
    pub fn response_tokens(
        &mut self,
        tokens: &[TokenId],
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
    ) -> Result<Vec<u8>> {
        let raw_tokens = token_ids_to_raw(tokens);
        run_response_buffered(end_with, max_new_tokens, |end_with, max_new_tokens| {
            ffi::llm_response_tokens(self.raw, &raw_tokens, end_with, max_new_tokens)
        })
    }

    /// Runs MNN's `Llm::response` for pre-encoded `tokens` and streams raw
    /// output bytes to `on_output`.
    ///
    /// MNN owns tokenization state, history rollback, generation, and terminal
    /// status; this overload calls MNN's token response path and does not use
    /// `response_messages`' prompt-cache prefix matching. The callback receives
    /// raw bytes in MNN write order and may split UTF-8 sequences. A panic in
    /// `on_output` is caught before crossing the FFI boundary, stops further
    /// callback invocations, and is resumed after the MNN call returns;
    /// `end_with` and `max_new_tokens` follow [`Llm::response_tokens`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty `tokens` slice, a
    /// negative or out-of-vocabulary token id, a NUL in `end_with`, or a
    /// `max_new_tokens` value outside MNN's `i32` range, or an MNN or shim
    /// error when MNN ends the response in an error status.
    ///
    /// # Panics
    ///
    /// Resumes the first panic raised by `on_output` after the MNN call
    /// completes.
    pub fn response_tokens_with_callback<F>(
        &mut self,
        tokens: &[TokenId],
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
        on_output: F,
    ) -> Result<()>
    where
        F: FnMut(&[u8]),
    {
        let raw_tokens = token_ids_to_raw(tokens);
        run_response_callback(
            end_with,
            max_new_tokens,
            on_output,
            |end_with, max_new_tokens, state| {
                ffi::llm_response_tokens_with_callback(
                    self.raw,
                    &raw_tokens,
                    end_with,
                    max_new_tokens,
                    state,
                )
            },
        )
    }

    /// Runs MNN's `Llm::response` for `text` and returns the raw output bytes.
    ///
    /// MNN owns chat-template application, tokenization, history rollback,
    /// generation, and terminal status; this overload calls MNN's token
    /// response path and does not use `response_messages`' prompt-cache prefix
    /// matching. Empty text is forwarded so MNN applies its own error handling.
    /// `end_with == None` leaves MNN's default `"\n"`; `Some("")` suppresses the
    /// extra newline.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a NUL in `text`, `end_with`, or a
    /// `max_new_tokens` value outside MNN's `i32` range, or an MNN or shim
    /// error when the response fails.
    pub fn response_text(
        &mut self,
        text: &str,
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
    ) -> Result<Vec<u8>> {
        let text = ffi::c_string(text)?;
        run_response_buffered(end_with, max_new_tokens, |end_with, max_new_tokens| {
            ffi::llm_response_text(self.raw, text.as_c_str(), end_with, max_new_tokens)
        })
    }

    /// Runs MNN's `Llm::response` for `text` and streams raw output bytes to
    /// `on_output`.
    ///
    /// MNN owns chat-template application, tokenization, history rollback,
    /// generation, and terminal status; this overload calls MNN's token
    /// response path and does not use `response_messages`' prompt-cache prefix
    /// matching. The callback receives raw bytes in MNN write order; a panic is
    /// contained and resumed after the MNN call. `end_with` and
    /// `max_new_tokens` follow [`Llm::response_text`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a NUL in `text`, `end_with`, or a
    /// `max_new_tokens` value outside MNN's `i32` range, or an MNN or shim
    /// error when the response fails.
    ///
    /// # Panics
    ///
    /// Resumes the first panic raised by `on_output` after the MNN call
    /// completes.
    pub fn response_text_with_callback<F>(
        &mut self,
        text: &str,
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
        on_output: F,
    ) -> Result<()>
    where
        F: FnMut(&[u8]),
    {
        let text = ffi::c_string(text)?;
        run_response_callback(
            end_with,
            max_new_tokens,
            on_output,
            |end_with, max_new_tokens, state| {
                ffi::llm_response_text_with_callback(
                    self.raw,
                    text.as_c_str(),
                    end_with,
                    max_new_tokens,
                    state,
                )
            },
        )
    }

    /// Runs MNN's `Llm::response` for chat `messages` and returns the raw
    /// output bytes.
    ///
    /// MNN owns template rendering, prompt-cache prefix matching and delta
    /// prefill, history rollback, generation, and terminal status; this overload
    /// is the one where MNN applies its prompt-cache prefix matching. Empty
    /// `messages` are forwarded (MNN no-ops when loaded). `end_with == None`
    /// passes NULL to MNN: the non-delta path defaults to `"\n"`, while MNN's
    /// prompt-cache delta path retains the previous `LlmContext::end_with`
    /// (which can be empty). `Some("")` suppresses the newline.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a NUL in any role, content, or
    /// `end_with`, or a `max_new_tokens` value outside MNN's `i32` range, or an
    /// MNN or shim error when the response fails.
    pub fn response_messages(
        &mut self,
        messages: &[ChatMessage],
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
    ) -> Result<Vec<u8>> {
        let prepared = ffi::ChatMessages::new(
            messages
                .iter()
                .map(|message| (message.role(), message.content())),
        )?;
        run_response_buffered(end_with, max_new_tokens, |end_with, max_new_tokens| {
            ffi::llm_response_messages(self.raw, &prepared, end_with, max_new_tokens)
        })
    }

    /// Runs MNN's `Llm::response` for chat `messages` and streams raw output
    /// bytes to `on_output`.
    ///
    /// MNN owns template rendering, prompt-cache prefix matching and delta
    /// prefill, history rollback, generation, and terminal status; this overload
    /// is the one where MNN applies its prompt-cache prefix matching. The
    /// callback receives raw bytes in MNN write order; a panic is contained and
    /// resumed after the MNN call. `end_with` and `max_new_tokens` follow
    /// [`Llm::response_messages`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a NUL in any role, content, or
    /// `end_with`, or a `max_new_tokens` value outside MNN's `i32` range, or an
    /// MNN or shim error when the response fails.
    ///
    /// # Panics
    ///
    /// Resumes the first panic raised by `on_output` after the MNN call
    /// completes.
    pub fn response_messages_with_callback<F>(
        &mut self,
        messages: &[ChatMessage],
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
        on_output: F,
    ) -> Result<()>
    where
        F: FnMut(&[u8]),
    {
        let prepared = ffi::ChatMessages::new(
            messages
                .iter()
                .map(|message| (message.role(), message.content())),
        )?;
        run_response_callback(
            end_with,
            max_new_tokens,
            on_output,
            |end_with, max_new_tokens, state| {
                ffi::llm_response_messages_with_callback(
                    self.raw,
                    &prepared,
                    end_with,
                    max_new_tokens,
                    state,
                )
            },
        )
    }

    /// Runs MNN's `Llm::response` for a multimodal `prompt` and returns the raw
    /// output bytes.
    ///
    /// MNN owns multimodal template policy, media decoding, marker matching,
    /// history rollback, and generation. This overload calls MNN's token
    /// response path and does not use `response_messages`' prompt-cache prefix
    /// matching. Media validation is structural/range only.
    /// `end_with == None` leaves MNN's default `"\n"`; `Some("")` suppresses the
    /// extra newline.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a NUL in the template or a media
    /// key, a NUL in `end_with`, or a `max_new_tokens` value outside MNN's
    /// `i32` range, or an MNN or shim media/response error when materialization
    /// or generation fails.
    pub fn response_multimodal(
        &mut self,
        prompt: &MediaPrompt,
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
    ) -> Result<Vec<u8>> {
        let prepared = prompt.prepare()?;
        let raw_prompt = prepared.raw();
        run_response_buffered(end_with, max_new_tokens, |end_with, max_new_tokens| {
            ffi::llm_response_multimodal(self.raw, &raw_prompt, end_with, max_new_tokens)
        })
    }

    /// Runs MNN's `Llm::response` for a multimodal `prompt` and streams raw
    /// output bytes to `on_output`.
    ///
    /// MNN owns multimodal template policy, media decoding, marker matching,
    /// history rollback, and generation. This overload calls MNN's token
    /// response path and does not use `response_messages`' prompt-cache prefix
    /// matching. The callback receives raw bytes in MNN write order; a panic is
    /// contained and resumed after the MNN call. `end_with` and
    /// `max_new_tokens` follow [`Llm::response_multimodal`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for a NUL in the template or a media
    /// key, a NUL in `end_with`, or a `max_new_tokens` value outside MNN's
    /// `i32` range, or an MNN or shim media/response error when materialization
    /// or generation fails.
    ///
    /// # Panics
    ///
    /// Resumes the first panic raised by `on_output` after the MNN call
    /// completes.
    pub fn response_multimodal_with_callback<F>(
        &mut self,
        prompt: &MediaPrompt,
        end_with: Option<&str>,
        max_new_tokens: Option<usize>,
        on_output: F,
    ) -> Result<()>
    where
        F: FnMut(&[u8]),
    {
        let prepared = prompt.prepare()?;
        let raw_prompt = prepared.raw();
        run_response_callback(
            end_with,
            max_new_tokens,
            on_output,
            |end_with, max_new_tokens, state| {
                ffi::llm_response_multimodal_with_callback(
                    self.raw,
                    &raw_prompt,
                    end_with,
                    max_new_tokens,
                    state,
                )
            },
        )
    }

    /// Forwards MNN's prompt-cache text sync for `messages`.
    ///
    /// Useful after post-processing an assistant reply so MNN's cached prompt
    /// text matches the conversation content used on the next turn.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when a role or content contains an
    /// interior NUL, or an MNN or shim error when MNN ends in an error status.
    pub fn sync_prompt_cache(&mut self, messages: &[ChatMessage]) -> Result<()> {
        let prepared = ffi::ChatMessages::new(
            messages
                .iter()
                .map(|message| (message.role(), message.content())),
        )?;
        ffi::llm_sync_prompt_cache(self.raw, &prepared)
    }

    /// Selects an MNN prefix cache file under `prefix_cache_path`.
    ///
    /// MNN requires `kvcache_mmap=true`, uses
    /// `<prefix_cache_path>/<filename>_<layer>...` for its files, and returns
    /// whether a valid cache file already exists. A `false` result is not an
    /// error. `flag` is forwarded unchanged (`0` for MNN's default). The caller
    /// owns the directory, per-branch filenames, and disk lifecycle.
    ///
    /// MNN owns the prefix-cache protocol. Callers must follow MNN's sequence:
    /// a prefill-only response (`max_new_tokens == Some(0)`) for the cached base
    /// prefix before suffix responses. Calling a normal response directly when
    /// a valid cache file exists is not a supported MNN sequence.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `filename` contains an interior
    /// NUL, or an MNN or shim error when the model is not loaded or the call
    /// fails.
    pub fn set_prefix_cache_file(&mut self, filename: &str, flag: i32) -> Result<bool> {
        let filename = ffi::c_string(filename)?;
        ffi::llm_set_prefix_cache_file(self.raw, filename.as_c_str(), flag)
    }

    /// Clears MNN's prefix-cache bookkeeping without touching live KV.
    ///
    /// Resets MNN's prefix mode, prefix filename/call counters, pending erase
    /// flag, cached prompt text, and pending `KVMeta` prefix fields. Callers
    /// reset or re-prefill the KV afterwards.
    ///
    /// # Errors
    ///
    /// Returns an invalid-state error when the model is not loaded, or an MNN
    /// or shim error when the reset fails.
    pub fn reset_prefix_cache_state(&mut self) -> Result<()> {
        ffi::llm_reset_prefix_cache_state(self.raw)
    }

    /// Saves MNN's current KV and linear-attention state as a prefix-cache
    /// file group under MNN's captured `prefix_cache_path`.
    ///
    /// Writes MNN's `<filename>_<layer>.k/.v` files and `_sync.k`/`_sync.v`
    /// markers from the live state; the markers also carry compact
    /// `mnnx-snapshot-v1` layout/token metadata for validation by
    /// [`Llm::load_prefix_cache_file`]. The files remain readable by MNN's own
    /// [`Llm::set_prefix_cache_file`] protocol. Requires a loaded model with
    /// `kvcache_mmap=true`, inactive prefix state, no pending erase/append,
    /// initialized disk-backed active KV for full-attention layers (or
    /// initialized linear state), no `ple_ngram` config, and a supported layer
    /// layout. The caller owns `filename` and its disk lifecycle; existing
    /// files for `filename` are overwritten.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `filename` is empty or contains
    /// an interior NUL, an invalid-state error when the model is not loaded,
    /// `kvcache_mmap` is off, prefix state is active or has pending edits, or
    /// active KV is uninitialized/memory-backed, and an operation-failed error
    /// for unsupported cache layouts, quantized KV, `ple_ngram`, or file write
    /// failures.
    pub fn save_prefix_cache_file(&mut self, filename: &str) -> Result<()> {
        if filename.is_empty() {
            return Err(Error::invalid_argument());
        }
        let filename = ffi::c_string(filename)?;
        ffi::llm_save_prefix_cache_file(self.raw, filename.as_c_str())
    }

    /// Returns whether the model's prefix-cache layout contains linear
    /// attention layers.
    ///
    /// Uses MNN's own cached layout inspection; shared KV layers are excluded
    /// from prefix layers and supported. Linear-attention state records one
    /// recurrent state at the exact saved token count, so a snapshot for such
    /// a model can only be restored at its full token length; full-attention
    /// models allow restoring any shorter prefix.
    ///
    /// # Errors
    ///
    /// Returns an invalid-state error when the model is not loaded, or an
    /// operation-failed error when the layout is unsupported.
    pub fn prefix_cache_has_linear_attention(&self) -> Result<bool> {
        ffi::llm_prefix_cache_has_linear_attention(self.raw)
    }

    /// Restores MNN's active KV and linear-attention state from a saved
    /// prefix-cache file group without MNN's PendingRead copy pass.
    ///
    /// `base_tokens` is the exact token history represented by the snapshot;
    /// after success, normal token responses continue from `base_tokens.len()`
    /// and snapshot files remain unchanged. Active KV uses copied files under
    /// MNN's captured `tmp_path`, requiring `kvcache_mmap=true`. Snapshots
    /// written by [`Llm::save_prefix_cache_file`] validate their `_sync`
    /// markers and layout/token metadata: linear-attention models require
    /// `base_tokens.len()` to equal the saved token count, while full-attention
    /// models accept shorter prefixes. Legacy snapshots with empty sync
    /// markers (written by MNN's own prefix-write path) are accepted without
    /// metadata checks.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error for an empty/NUL filename or empty
    /// `base_tokens`; an invalid-state error when the model is not loaded, the
    /// layout is unsupported or quantized, `ple_ngram` is configured, captured
    /// `tmp_path` is empty, managers are not initialized yet, or prefix mode is
    /// active (callers may fall back to [`Llm::set_prefix_cache_file`]); and
    /// an operation-failed error for missing, malformed, truncated, or
    /// layout/token-mismatched snapshot files.
    pub fn load_prefix_cache_file(
        &mut self,
        filename: &str,
        base_tokens: &[TokenId],
    ) -> Result<()> {
        if filename.is_empty() || base_tokens.is_empty() {
            return Err(Error::invalid_argument());
        }
        let filename = ffi::c_string(filename)?;
        let tokens: Vec<i32> = base_tokens.iter().map(|token| token.get()).collect();
        ffi::llm_load_prefix_cache_file(self.raw, filename.as_c_str(), &tokens)
    }

    /// Queries whether `token` is a stop token.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the query fails.
    pub fn is_stop(&mut self, token: TokenId) -> Result<bool> {
        ffi::llm_is_stop(self.raw, token.get())
    }

    /// Queries whether MNN's current token is a stop token.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the query fails.
    pub fn stoped(&mut self) -> Result<bool> {
        ffi::llm_stoped(self.raw)
    }

    /// Encodes `text` with the model's MNN tokenizer.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `text` contains an interior NUL,
    /// or an MNN or shim error when encoding fails.
    pub fn tokenizer_encode(
        &mut self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<TokenId>> {
        let text = ffi::c_string(text)?;
        ffi::llm_tokenizer_encode(self.raw, text.as_c_str(), add_special_tokens)
    }

    /// Encodes a multimodal prompt with the model's MNN tokenizer.
    ///
    /// Media materialization, marker matching, and media decoding are owned by
    /// the C shim and MNN.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the template or a key contains
    /// an interior NUL, or an MNN or shim error when media materialization
    /// fails or MNN ends encoding in an error status.
    pub fn tokenizer_encode_multimodal(
        &mut self,
        prompt: &MediaPrompt,
        add_special_tokens: bool,
    ) -> Result<Vec<TokenId>> {
        let prepared = prompt.prepare()?;
        let raw_prompt = prepared.raw();
        ffi::llm_tokenizer_encode_multimodal(self.raw, &raw_prompt, add_special_tokens)
    }

    /// Decodes one token into raw bytes without UTF-8 conversion.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when decoding fails.
    pub fn tokenizer_decode(&mut self, token: TokenId) -> Result<Vec<u8>> {
        ffi::llm_tokenizer_decode(self.raw, token)
    }

    /// Returns `true` when the model has a chat template.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the query fails.
    pub fn has_chat_template(&self) -> Result<bool> {
        ffi::llm_has_chat_template(self.raw)
    }

    /// Renders one user message through MNN's chat template.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `user_content` contains an
    /// interior NUL, or an MNN or shim error when rendering fails.
    pub fn apply_chat_template(&self, user_content: &str) -> Result<String> {
        let content = ffi::c_string(user_content)?;
        ffi::llm_apply_chat_template(self.raw, content.as_c_str())
    }

    /// Renders chat messages through MNN's chat template.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when a role or content contains an
    /// interior NUL, or an MNN or shim error when rendering fails.
    pub fn apply_chat_template_messages(&self, messages: &[ChatMessage]) -> Result<String> {
        let prepared = ffi::ChatMessages::new(
            messages
                .iter()
                .map(|message| (message.role(), message.content())),
        )?;
        ffi::llm_apply_chat_template_messages(self.raw, &prepared)
    }

    /// Returns a scalar snapshot of MNN's LLM context.
    ///
    /// Token vectors are read through [`Llm::history_tokens`] and
    /// [`Llm::output_tokens`]; a negative MNN current token maps to `None`.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the context cannot be read or contains
    /// an unrepresentable value.
    pub fn context(&self) -> Result<LlmContext> {
        let raw = ffi::llm_context(self.raw)?;
        LlmContext::from_raw(&raw)
    }

    /// Copies MNN's context history tokens.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when reading the history fails.
    pub fn history_tokens(&self) -> Result<Vec<TokenId>> {
        ffi::llm_history_tokens(self.raw)
    }

    /// Copies MNN's context output tokens.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when reading the output tokens fails.
    pub fn output_tokens(&self) -> Result<Vec<TokenId>> {
        ffi::llm_output_tokens(self.raw)
    }

    /// Returns MNN's current history count.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when reading the count fails.
    pub fn current_history(&self) -> Result<usize> {
        ffi::llm_current_history(self.raw)
    }

    /// Erases history in `begin..end` through MNN.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `begin > end`, or an MNN or shim
    /// error when erasing fails.
    pub fn erase_history(&mut self, begin: usize, end: usize) -> Result<()> {
        ffi::llm_erase_history(self.raw, begin, end)
    }

    /// Forwards KV-cache `add`/`remove` counts and reserve pairs to MNN.
    ///
    /// `reserve` holds MNN `(begin, count)` pairs flattened as `[begin, count,
    /// ...]`; `None` or an empty slice passes NULL/0. The shim copies the paired
    /// values into stable storage because MNN retains the `int*` pointer in its
    /// KV metadata until the next forward/sync call.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `reserve` has an odd length or a
    /// pair count outside MNN's `i32` range, or an MNN or shim error when the
    /// model is not loaded or the update fails.
    pub fn set_kv_cache_info(
        &mut self,
        add: usize,
        remove: usize,
        reserve: Option<&[i32]>,
    ) -> Result<()> {
        ffi::llm_set_kv_cache_info(self.raw, add, remove, reserve)
    }

    /// Switches MNN's execution stage between prefill and decode.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the model is not loaded or the switch
    /// fails.
    pub fn switch_mode(&mut self, stage: Stage) -> Result<()> {
        ffi::llm_switch_mode(self.raw, stage.to_raw())
    }

    /// Returns MNN's `reuse_kv` config flag from the wrapper's snapshot.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the flag cannot be read.
    pub fn reuse_kv(&self) -> Result<bool> {
        ffi::llm_reuse_kv(self.raw)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::error::ErrorKind;
    use crate::llm::sampler::SamplerConfig;

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "mnnx-engine-{label}-{}-{unique}",
                std::process::id()
            ));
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
    fn prepared_patches_apply_in_order_before_load() {
        let calls = RefCell::new(Vec::<String>::new());
        let options = LlmOptions::new()
            .with_threads(2)
            .with_config_json(r#"{"raw":"one"}"#)
            .with_config_json(r#"{"raw":"two"}"#);
        let prepared = options.prepare().expect("options prepare");

        let handle = apply_prepared_patches_and_load(
            9_u32,
            &prepared,
            |_, patch| {
                calls.borrow_mut().push(format!("set:{patch}"));
                Ok(())
            },
            |_| {
                calls.borrow_mut().push("load".to_string());
                Ok(())
            },
            |handle| calls.borrow_mut().push(format!("destroy:{handle}")),
        )
        .expect("open sequence succeeds");

        assert_eq!(handle, 9);
        assert_eq!(
            *calls.borrow(),
            vec![
                r#"set:{"thread_num":2}"#.to_string(),
                r#"set:{"raw":"one"}"#.to_string(),
                r#"set:{"raw":"two"}"#.to_string(),
                "load".to_string(),
            ]
        );
    }

    #[test]
    fn set_config_failure_destroys_handle_and_skips_remaining_steps() {
        let calls = RefCell::new(Vec::<String>::new());
        let options = LlmOptions::new()
            .with_threads(2)
            .with_config_json(r#"{"raw":"fail"}"#)
            .with_config_json(r#"{"raw":"after"}"#);
        let prepared = options.prepare().expect("options prepare");

        let error = apply_prepared_patches_and_load(
            7_u32,
            &prepared,
            |_, patch| {
                calls.borrow_mut().push(format!("set:{patch}"));
                if patch.contains("fail") {
                    Err(Error::from_code(sys::MNNX_ERROR_INVALID_ARGUMENT))
                } else {
                    Ok(())
                }
            },
            |_| {
                calls.borrow_mut().push("load".to_string());
                Ok(())
            },
            |handle| calls.borrow_mut().push(format!("destroy:{handle}")),
        )
        .expect_err("failed patch aborts open");

        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
        assert_eq!(
            *calls.borrow(),
            vec![
                r#"set:{"thread_num":2}"#.to_string(),
                r#"set:{"raw":"fail"}"#.to_string(),
                "destroy:7".to_string(),
            ]
        );
    }

    #[test]
    fn load_failure_destroys_handle_after_all_patches() {
        let calls = RefCell::new(Vec::<String>::new());
        let options = LlmOptions::new().with_config_json(r#"{"raw":1}"#);
        let prepared = options.prepare().expect("options prepare");

        let error = apply_prepared_patches_and_load(
            3_u32,
            &prepared,
            |_, patch| {
                calls.borrow_mut().push(format!("set:{patch}"));
                Ok(())
            },
            |_| {
                calls.borrow_mut().push("load".to_string());
                Err(Error::from_code(sys::MNNX_ERROR_OPERATION_FAILED))
            },
            |handle| calls.borrow_mut().push(format!("destroy:{handle}")),
        )
        .expect_err("load failure aborts open");

        assert_eq!(error.kind(), ErrorKind::OperationFailed);
        assert_eq!(
            *calls.borrow(),
            vec![
                r#"set:{"raw":1}"#.to_string(),
                "load".to_string(),
                "destroy:3".to_string(),
            ]
        );
    }

    #[test]
    fn nan_options_fail_before_native_creation() {
        let options =
            LlmOptions::new().with_sampler(SamplerConfig::new().with_temperature(f32::NAN));
        let error = Llm::open("/definitely/missing/model", &options)
            .expect_err("non-finite option must fail before create");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn max_new_tokens_arg_maps_none_and_validates_range() {
        assert_eq!(max_new_tokens_arg(None).unwrap(), -1);
        assert_eq!(max_new_tokens_arg(Some(0)).unwrap(), 0);
        assert_eq!(max_new_tokens_arg(Some(17)).unwrap(), 17);
        assert_eq!(
            max_new_tokens_arg(Some(i32::MAX as usize)).unwrap(),
            i32::MAX
        );

        let error = max_new_tokens_arg(Some(i32::MAX as usize + 1))
            .expect_err("i32 overflow must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
        let error = max_new_tokens_arg(Some(usize::MAX)).expect_err("usize::MAX must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn open_rejects_nul_path_before_native_call() {
        let error = Llm::open("bad\0model", &LlmOptions::new()).expect_err("NUL path");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn open_cleans_up_when_patch_conversion_fails() {
        let directory = TempDir::new("cleanup");
        fs::write(
            directory.0.join("config.json"),
            r#"{"system_prompt": "hello"}"#,
        )
        .expect("config.json must be writable");
        let options =
            LlmOptions::new().with_config_json(r#"{"temperature":0.5}"#.to_string() + "\0");

        let error = Llm::open(&directory.0, &options).expect_err("NUL patch must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }
}
