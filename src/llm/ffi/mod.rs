//! Private helpers for the LLM safe layer.
//!
//! This module owns every C-string conversion, path conversion, buffer guard,
//! and raw call into the LLM C ABI. The safe modules above it only see owned
//! Rust values and [`Result`](crate::Result).

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::slice;

use mnnx_sys::ffi;

use crate::error::{Error, Result};
use crate::llm::token::TokenId;

mod engine;
mod output;

pub(crate) use self::engine::*;
pub(crate) use self::output::OutputCallbackState;

/// Converts a Rust string into a NUL-terminated C string.
///
/// # Errors
///
/// Returns an invalid-argument error when `value` contains an interior NUL.
pub(crate) fn c_string(value: &str) -> Result<CString> {
    CString::new(value).map_err(|_| Error::invalid_argument())
}

/// Converts a Rust path into a NUL-terminated C string without checking that
/// the path exists.
///
/// On Unix the path bytes are forwarded as-is. On other targets the path must
/// be valid UTF-8.
///
/// # Errors
///
/// Returns an invalid-argument error for an interior NUL (or non-UTF-8 path on
/// non-Unix targets).
pub(crate) fn path_cstring(path: &Path) -> Result<CString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        CString::new(path.as_os_str().as_bytes()).map_err(|_| Error::invalid_argument())
    }
    #[cfg(not(unix))]
    {
        let text = path.to_str().ok_or_else(Error::invalid_argument)?;
        CString::new(text).map_err(|_| Error::invalid_argument())
    }
}

/// Builds the shim's unsupported-operation error.
pub(crate) fn unsupported() -> Error {
    Error::from_code(ffi::MNNX_ERROR_UNSUPPORTED)
}

fn handle_from_status<T>(raw: *mut T, status: ffi::MnnxStatus) -> Result<NonNull<T>> {
    Error::from_status(status)?;
    NonNull::new(raw).ok_or_else(Error::operation_failed)
}

/// Owns one `MnnxLlmBuffer` and releases it on drop.
#[derive(Default)]
pub(crate) struct LlmBuffer {
    raw: ffi::MnnxLlmBuffer,
}

impl LlmBuffer {
    /// Returns the out-parameter pointer passed to shim functions.
    pub(crate) fn as_out(&mut self) -> *mut ffi::MnnxLlmBuffer {
        &mut self.raw
    }

    /// Copies the shim's bytes into an owned `Vec` and frees the native buffer.
    pub(crate) fn into_bytes(self) -> Result<Vec<u8>> {
        let len = self.raw.size;
        if len == 0 {
            return Ok(Vec::new());
        }
        if self.raw.data.is_null() {
            return Err(Error::operation_failed());
        }
        // SAFETY: on success the shim allocates `len` initialized bytes at
        // `data`; `self` keeps that allocation alive until this copy completes
        // and its `Drop` releases it afterwards.
        let bytes = unsafe { slice::from_raw_parts(self.raw.data, len) }.to_vec();
        Ok(bytes)
    }

    /// Copies the shim's bytes into an owned UTF-8 `String`.
    ///
    /// Invalid UTF-8 is reported as an operation failure.
    pub(crate) fn into_string(self) -> Result<String> {
        let bytes = self.into_bytes()?;
        String::from_utf8(bytes).map_err(|_| Error::operation_failed())
    }
}

impl Drop for LlmBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was zero-initialized or populated by a shim output
        // function; `mnnx_llm_buffer_free` accepts NULL and clears the struct.
        unsafe { ffi::mnnx_llm_buffer_free(&mut self.raw) };
    }
}

/// Owns one `MnnxTokenBuffer` and releases it on drop.
#[derive(Default)]
pub(crate) struct TokenBuffer {
    raw: ffi::MnnxTokenBuffer,
}

impl TokenBuffer {
    /// Returns the out-parameter pointer passed to shim functions.
    pub(crate) fn as_out(&mut self) -> *mut ffi::MnnxTokenBuffer {
        &mut self.raw
    }

    /// Copies the shim's token IDs and frees the native buffer.
    pub(crate) fn into_token_ids(self) -> Result<Vec<TokenId>> {
        let len = self.raw.size;
        if len == 0 {
            return Ok(Vec::new());
        }
        if self.raw.data.is_null() {
            return Err(Error::operation_failed());
        }
        // SAFETY: on success the shim allocates `len` initialized `int32_t`
        // values at `data`; `self` keeps that allocation alive until this copy
        // completes and its `Drop` releases it afterwards.
        let values = unsafe { slice::from_raw_parts(self.raw.data, len) };
        values
            .iter()
            .map(|&value| TokenId::new(value))
            .collect::<Result<Vec<_>>>()
    }
}

impl Drop for TokenBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was zero-initialized or populated by a shim output
        // function; `mnnx_token_buffer_free` accepts NULL and clears the struct.
        unsafe { ffi::mnnx_token_buffer_free(&mut self.raw) };
    }
}

/// NUL-terminated strings plus a stable array of their pointers.
pub(crate) struct CStringArray {
    _strings: Vec<CString>,
    pointers: Vec<*const c_char>,
}

impl CStringArray {
    /// Builds an array from Rust strings, rejecting NUL bytes.
    pub(crate) fn from_strings<'a>(values: impl IntoIterator<Item = &'a str>) -> Result<Self> {
        let strings = values
            .into_iter()
            .map(c_string)
            .collect::<Result<Vec<_>>>()?;
        let pointers = strings.iter().map(|string| string.as_ptr()).collect();
        Ok(Self {
            _strings: strings,
            pointers,
        })
    }

    /// Returns the number of strings.
    pub(crate) fn len(&self) -> usize {
        self.pointers.len()
    }

    /// Returns `true` when the array has no strings.
    pub(crate) fn is_empty(&self) -> bool {
        self.pointers.is_empty()
    }

    /// Returns the pointer array, or NULL when empty.
    pub(crate) fn ffi_ptr(&self) -> *const *const c_char {
        if self.is_empty() {
            ptr::null()
        } else {
            self.pointers.as_ptr()
        }
    }
}

/// Prepared `MnnxChatMessage` array backed by owned C strings.
pub(crate) struct ChatMessages {
    _strings: Vec<CString>,
    entries: Vec<ffi::MnnxChatMessage>,
}

impl ChatMessages {
    /// Builds the ABI message array from role/content pairs.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when any role or content contains a
    /// NUL byte.
    pub(crate) fn new<'a, I>(messages: I) -> Result<Self>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let pairs: Vec<(&'a str, &'a str)> = messages.into_iter().collect();
        let mut strings = Vec::with_capacity(pairs.len().saturating_mul(2));
        for (role, content) in &pairs {
            strings.push(c_string(role)?);
            strings.push(c_string(content)?);
        }
        let entries = (0..pairs.len())
            .map(|index| ffi::MnnxChatMessage {
                role: strings[index * 2].as_ptr(),
                content: strings[index * 2 + 1].as_ptr(),
            })
            .collect();
        Ok(Self {
            _strings: strings,
            entries,
        })
    }

    /// Returns the ABI message entries.
    pub(crate) fn messages(&self) -> &[ffi::MnnxChatMessage] {
        &self.entries
    }
}

fn string_output(call: impl FnOnce(*mut ffi::MnnxLlmBuffer) -> ffi::MnnxStatus) -> Result<String> {
    let mut buffer = LlmBuffer::default();
    let status = call(buffer.as_out());
    Error::from_status(status)?;
    buffer.into_string()
}

fn bytes_output(call: impl FnOnce(*mut ffi::MnnxLlmBuffer) -> ffi::MnnxStatus) -> Result<Vec<u8>> {
    let mut buffer = LlmBuffer::default();
    let status = call(buffer.as_out());
    Error::from_status(status)?;
    buffer.into_bytes()
}

fn token_output(
    call: impl FnOnce(*mut ffi::MnnxTokenBuffer) -> ffi::MnnxStatus,
) -> Result<Vec<TokenId>> {
    let mut buffer = TokenBuffer::default();
    let status = call(buffer.as_out());
    Error::from_status(status)?;
    buffer.into_token_ids()
}

fn scalar_output<T: Default>(call: impl FnOnce(*mut T) -> ffi::MnnxStatus) -> Result<T> {
    let mut value = T::default();
    let status = call(&mut value);
    Error::from_status(status)?;
    Ok(value)
}

// ---- LlmConfig ----

/// Creates a config snapshot handle for `path`.
pub(crate) fn config_create(path: &CStr) -> Result<NonNull<ffi::MnnxLlmConfig>> {
    let mut status = ffi::MNNX_OK;
    // SAFETY: `path` is NUL-terminated and `status` is writable; the shim
    // returns an owned handle or NULL and never lets exceptions escape.
    let raw = unsafe { ffi::mnnx_llm_config_create(path.as_ptr(), &mut status) };
    handle_from_status(raw, status)
}

/// Retains a shared handle to an existing config snapshot.
pub(crate) fn config_retain(
    config: NonNull<ffi::MnnxLlmConfig>,
) -> Result<NonNull<ffi::MnnxLlmConfig>> {
    let mut status = ffi::MNNX_OK;
    // SAFETY: `config` is a live handle and `status` is writable; the shim
    // returns an owned handle sharing the snapshot or NULL.
    let raw = unsafe { ffi::mnnx_llm_config_retain(config.as_ptr(), &mut status) };
    handle_from_status(raw, status)
}

/// Creates a config handle sharing the snapshot held by `llm`.
pub(crate) fn config_clone_from_llm(
    llm: NonNull<ffi::MnnxLlm>,
) -> Result<NonNull<ffi::MnnxLlmConfig>> {
    let mut status = ffi::MNNX_OK;
    // SAFETY: `llm` is a live handle and `status` is writable; the shim
    // returns an owned config handle or NULL.
    let raw = unsafe { ffi::mnnx_llm_config_clone(llm.as_ptr(), &mut status) };
    handle_from_status(raw, status)
}

/// Destroys a config handle.
pub(crate) fn config_destroy(config: NonNull<ffi::MnnxLlmConfig>) {
    // SAFETY: `config` was returned by a config creation/retain function and is
    // owned exclusively by the caller.
    unsafe { ffi::mnnx_llm_config_destroy(config.as_ptr()) };
}

macro_rules! config_string_getter {
    ($name:ident, $ffi_name:ident) => {
        pub(crate) fn $name(config: NonNull<ffi::MnnxLlmConfig>) -> Result<String> {
            string_output(|out| {
                // SAFETY: `config` is a live handle and `out` points to a
                // buffer guard owned by `string_output`.
                unsafe { ffi::$ffi_name(config.as_ptr(), out) }
            })
        }
    };
}

macro_rules! config_scalar_getter {
    ($name:ident, $ffi_name:ident, $ty:ty) => {
        pub(crate) fn $name(config: NonNull<ffi::MnnxLlmConfig>) -> Result<$ty> {
            scalar_output(|out| {
                // SAFETY: `config` is a live handle and `out` points to a
                // writable scalar owned by `scalar_output`.
                unsafe { ffi::$ffi_name(config.as_ptr(), out) }
            })
        }
    };
}

config_string_getter!(config_dump, mnnx_llm_config_dump);
config_string_getter!(config_sampler_type, mnnx_llm_config_sampler_type);
config_string_getter!(config_penalty_sampler, mnnx_llm_config_penalty_sampler);
config_string_getter!(config_system_prompt, mnnx_llm_config_system_prompt);
config_string_getter!(config_tokenizer_file, mnnx_llm_config_tokenizer_file);
config_string_getter!(config_model_type, mnnx_llm_config_model_type);

config_scalar_getter!(config_temperature, mnnx_llm_config_temperature, f32);
config_scalar_getter!(config_top_p, mnnx_llm_config_top_p, f32);
config_scalar_getter!(config_min_p, mnnx_llm_config_min_p, f32);
config_scalar_getter!(config_tfs_z, mnnx_llm_config_tfs_z, f32);
config_scalar_getter!(config_typical, mnnx_llm_config_typical, f32);
config_scalar_getter!(
    config_repetition_penalty,
    mnnx_llm_config_repetition_penalty,
    f32
);
config_scalar_getter!(
    config_presence_penalty,
    mnnx_llm_config_presence_penalty,
    f32
);
config_scalar_getter!(
    config_frequency_penalty,
    mnnx_llm_config_frequency_penalty,
    f32
);
config_scalar_getter!(config_ngram_factor, mnnx_llm_config_ngram_factor, f32);
config_scalar_getter!(config_top_k, mnnx_llm_config_top_k, i32);
config_scalar_getter!(config_penalty_window, mnnx_llm_config_penalty_window, i32);
config_scalar_getter!(config_ngram, mnnx_llm_config_ngram, i32);
config_scalar_getter!(config_max_new_tokens, mnnx_llm_config_max_new_tokens, i32);
config_scalar_getter!(config_max_all_tokens, mnnx_llm_config_max_all_tokens, i32);
config_scalar_getter!(config_is_visual, mnnx_llm_config_is_visual, bool);
config_scalar_getter!(config_is_audio, mnnx_llm_config_is_audio, bool);
config_scalar_getter!(config_has_talker, mnnx_llm_config_has_talker, bool);
config_scalar_getter!(config_use_template, mnnx_llm_config_use_template, bool);
config_scalar_getter!(config_reuse_kv, mnnx_llm_config_reuse_kv, bool);
config_scalar_getter!(config_prompt_cache, mnnx_llm_config_prompt_cache, bool);
config_scalar_getter!(config_kvcache_mmap, mnnx_llm_config_kvcache_mmap, bool);
config_string_getter!(config_prefix_cache_path, mnnx_llm_config_prefix_cache_path);
config_string_getter!(config_tmp_path, mnnx_llm_config_tmp_path);
config_scalar_getter!(config_attention_mode, mnnx_llm_config_attention_mode, i32);

// ---- Tokenizer ----

/// Creates a standalone tokenizer for a raw MNN tokenizer file.
pub(crate) fn tokenizer_create(path: &CStr) -> Result<NonNull<ffi::MnnxTokenizer>> {
    let mut status = ffi::MNNX_OK;
    // SAFETY: `path` is NUL-terminated and `status` is writable; the shim
    // returns an owned handle or NULL and contains exceptions.
    let raw = unsafe { ffi::mnnx_tokenizer_create(path.as_ptr(), &mut status) };
    handle_from_status(raw, status)
}

/// Creates a standalone tokenizer from an MNN model config path.
pub(crate) fn tokenizer_create_from_model(path: &CStr) -> Result<NonNull<ffi::MnnxTokenizer>> {
    let mut status = ffi::MNNX_OK;
    // SAFETY: `path` is NUL-terminated and `status` is writable; the shim
    // returns an owned handle or NULL and contains exceptions.
    let raw = unsafe { ffi::mnnx_tokenizer_create_from_model(path.as_ptr(), &mut status) };
    handle_from_status(raw, status)
}

/// Destroys a standalone tokenizer handle.
pub(crate) fn tokenizer_destroy(tokenizer: NonNull<ffi::MnnxTokenizer>) {
    // SAFETY: `tokenizer` was returned by a tokenizer creation function and is
    // owned exclusively by the caller.
    unsafe { ffi::mnnx_tokenizer_destroy(tokenizer.as_ptr()) };
}

/// Reads the tokenizer's stored system prompt.
pub(crate) fn tokenizer_system_prompt(tokenizer: NonNull<ffi::MnnxTokenizer>) -> Result<String> {
    let mut buffer = LlmBuffer::default();
    // SAFETY: `tokenizer` is a live handle and `buffer.as_out()` is a writable
    // shim buffer.
    let status = unsafe { ffi::mnnx_tokenizer_system_prompt(tokenizer.as_ptr(), buffer.as_out()) };
    Error::from_status(status)?;
    buffer.into_string()
}

/// Encodes text with the standalone tokenizer.
pub(crate) fn tokenizer_encode(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    text: &CStr,
    add_special_tokens: bool,
) -> Result<Vec<TokenId>> {
    token_output(|out| {
        // SAFETY: `tokenizer` is live, `text` is NUL-terminated, and `out` is a
        // writable shim token buffer.
        unsafe {
            ffi::mnnx_tokenizer_encode(tokenizer.as_ptr(), text.as_ptr(), add_special_tokens, out)
        }
    })
}

/// Decodes one token into raw bytes.
pub(crate) fn tokenizer_decode(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    token: TokenId,
) -> Result<Vec<u8>> {
    bytes_output(|out| {
        // SAFETY: `tokenizer` is live, `token` is validated, and `out` is a
        // writable shim byte buffer.
        unsafe { ffi::mnnx_tokenizer_decode(tokenizer.as_ptr(), token.get(), out) }
    })
}

/// Decodes a token slice into raw bytes using MNN's full-sequence decoder.
pub(crate) fn tokenizer_decode_many(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    tokens: &[TokenId],
) -> Result<Vec<u8>> {
    let raw_tokens: Vec<i32> = tokens.iter().map(|token| token.get()).collect();
    let (pointer, count) = if raw_tokens.is_empty() {
        (ptr::null(), 0)
    } else {
        (raw_tokens.as_ptr(), raw_tokens.len())
    };
    bytes_output(|out| {
        // SAFETY: `tokenizer` is live, `(pointer, count)` describes the live
        // token array (or NULL/0), and `out` is a writable shim byte buffer.
        unsafe { ffi::mnnx_tokenizer_decode_many(tokenizer.as_ptr(), pointer, count, out) }
    })
}

/// Queries whether a token is a stop token.
pub(crate) fn tokenizer_is_stop(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    token: TokenId,
) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `tokenizer` is live, `token` is validated, and `out` is a
        // writable bool.
        unsafe { ffi::mnnx_tokenizer_is_stop(tokenizer.as_ptr(), token.get(), out) }
    })
}

/// Queries whether a token is a special token.
pub(crate) fn tokenizer_is_special(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    token: TokenId,
) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `tokenizer` is live, `token` is validated, and `out` is a
        // writable bool.
        unsafe { ffi::mnnx_tokenizer_is_special(tokenizer.as_ptr(), token.get(), out) }
    })
}

/// Queries whether the tokenizer has a chat template.
pub(crate) fn tokenizer_has_chat_template(tokenizer: NonNull<ffi::MnnxTokenizer>) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `tokenizer` is live and `out` is a writable bool.
        unsafe { ffi::mnnx_tokenizer_has_chat_template(tokenizer.as_ptr(), out) }
    })
}

/// Reads the tokenizer's chat template.
pub(crate) fn tokenizer_chat_template(tokenizer: NonNull<ffi::MnnxTokenizer>) -> Result<String> {
    string_output(|out| {
        // SAFETY: `tokenizer` is live and `out` is a writable shim buffer.
        unsafe { ffi::mnnx_tokenizer_chat_template(tokenizer.as_ptr(), out) }
    })
}

/// Reads the tokenizer's chat-template end-of-sequence marker.
pub(crate) fn tokenizer_chat_template_eos(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
) -> Result<String> {
    string_output(|out| {
        // SAFETY: `tokenizer` is live and `out` is a writable shim buffer.
        unsafe { ffi::mnnx_tokenizer_chat_template_eos(tokenizer.as_ptr(), out) }
    })
}

/// Installs a chat template, EOS marker, and context JSON on the tokenizer.
pub(crate) fn tokenizer_set_chat_template(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    template: &CStr,
    eos: &CStr,
    context_json: &CStr,
) -> Result<()> {
    // SAFETY: `tokenizer` is live and all three strings are NUL-terminated for
    // the duration of the call.
    let status = unsafe {
        ffi::mnnx_tokenizer_set_chat_template(
            tokenizer.as_ptr(),
            template.as_ptr(),
            eos.as_ptr(),
            context_json.as_ptr(),
        )
    };
    Error::from_status(status)
}

/// Installs a chat-template context JSON object on the tokenizer.
pub(crate) fn tokenizer_set_chat_template_context(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    context_json: &CStr,
) -> Result<()> {
    // SAFETY: `tokenizer` is live and `context_json` is NUL-terminated for the
    // duration of the call.
    let status = unsafe {
        ffi::mnnx_tokenizer_set_chat_template_context(tokenizer.as_ptr(), context_json.as_ptr())
    };
    Error::from_status(status)
}

/// Renders chat messages through MNN's Jinja template engine.
pub(crate) fn tokenizer_apply_chat_template_messages(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    messages: &ChatMessages,
    add_generation_prompt: bool,
) -> Result<String> {
    let entries = messages.messages();
    let (pointer, count) = if entries.is_empty() {
        (ptr::null(), 0)
    } else {
        (entries.as_ptr(), entries.len())
    };
    string_output(|out| {
        // SAFETY: `tokenizer` is live, `(pointer, count)` describes the live
        // message entries (or NULL/0), and `out` is a writable shim buffer.
        unsafe {
            ffi::mnnx_tokenizer_apply_chat_template_messages(
                tokenizer.as_ptr(),
                pointer,
                count,
                add_generation_prompt,
                out,
            )
        }
    })
}

/// Renders a single user message with an explicit system prompt.
pub(crate) fn tokenizer_apply_chat_template_user(
    tokenizer: NonNull<ffi::MnnxTokenizer>,
    user_content: &CStr,
    system_prompt: &CStr,
) -> Result<String> {
    string_output(|out| {
        // SAFETY: `tokenizer` is live, both strings are NUL-terminated, and
        // `out` is a writable shim buffer.
        unsafe {
            ffi::mnnx_tokenizer_apply_chat_template_user(
                tokenizer.as_ptr(),
                user_content.as_ptr(),
                system_prompt.as_ptr(),
                out,
            )
        }
    })
}

// ---- Var ----

/// Clones the shared handle of an MNN Express `VARP`.
pub(crate) fn var_clone(var: NonNull<ffi::MnnxVar>) -> Result<NonNull<ffi::MnnxVar>> {
    let mut out: *mut ffi::MnnxVar = ptr::null_mut();
    // SAFETY: `var` is a live handle and `out` is a writable out pointer.
    let status = unsafe { ffi::mnnx_var_clone(var.as_ptr(), &mut out) };
    handle_from_status(out, status)
}

/// Destroys an MNN Express `VARP` handle.
pub(crate) fn var_destroy(var: NonNull<ffi::MnnxVar>) {
    // SAFETY: `var` was returned by the shim and is owned exclusively by the
    // caller; any clone shares the underlying `VARP`, not this handle.
    unsafe { ffi::mnnx_var_destroy(var.as_ptr()) };
}

/// Reads the shape of a `VARP`.
pub(crate) fn var_shape(var: NonNull<ffi::MnnxVar>) -> Result<Vec<i32>> {
    let mut rank = 0_i32;
    // SAFETY: `var` is live; a NULL buffer with capacity 0 is the shim's
    // two-call rank query.
    let status = unsafe { ffi::mnnx_var_shape(var.as_ptr(), ptr::null_mut(), 0, &mut rank) };
    Error::from_status(status)?;
    if rank < 0 {
        return Err(Error::operation_failed());
    }
    let capacity = rank as usize;
    let mut dims = vec![0_i32; capacity];
    let mut reported_rank = 0_i32;
    // SAFETY: `var` is live, `dims` has `capacity` elements, and
    // `reported_rank` is writable. When `dims` is empty we pass NULL/0.
    let status = if capacity == 0 {
        unsafe { ffi::mnnx_var_shape(var.as_ptr(), ptr::null_mut(), 0, &mut reported_rank) }
    } else {
        unsafe {
            ffi::mnnx_var_shape(
                var.as_ptr(),
                dims.as_mut_ptr(),
                dims.len(),
                &mut reported_rank,
            )
        }
    };
    Error::from_status(status)?;
    if reported_rank < 0 || reported_rank as usize != capacity {
        return Err(Error::operation_failed());
    }
    Ok(dims)
}

/// Reads the Halide element type of a `VARP`.
pub(crate) fn var_dtype(var: NonNull<ffi::MnnxVar>) -> Result<ffi::MnnxDType> {
    let mut dtype = ffi::MnnxDType::default();
    // SAFETY: `var` is live and `dtype` is writable.
    let status = unsafe { ffi::mnnx_var_dtype(var.as_ptr(), &mut dtype) };
    Error::from_status(status)?;
    Ok(dtype)
}

/// Reads the raw MNN layout value of a `VARP`.
pub(crate) fn var_layout(var: NonNull<ffi::MnnxVar>) -> Result<i32> {
    scalar_output(|out| {
        // SAFETY: `var` is live and `out` is a writable `i32`.
        unsafe { ffi::mnnx_var_layout(var.as_ptr(), out) }
    })
}

/// Reads the element count of a `VARP`.
pub(crate) fn var_element_count(var: NonNull<ffi::MnnxVar>) -> Result<usize> {
    scalar_output(|out| {
        // SAFETY: `var` is live and `out` is a writable `usize`.
        unsafe { ffi::mnnx_var_element_count(var.as_ptr(), out) }
    })
}

/// Maps a float32 `VARP` and returns MNN's borrowed data pointer.
pub(crate) fn var_read_f32(var: NonNull<ffi::MnnxVar>) -> Result<*const f32> {
    let mut data: *const f32 = ptr::null();
    // SAFETY: `var` is live and `data` is a writable out pointer.
    let status = unsafe { ffi::mnnx_var_read_f32(var.as_ptr(), &mut data) };
    Error::from_status(status)?;
    if data.is_null() {
        return Err(Error::operation_failed());
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c_string_text(string: &CString) -> &str {
        string.to_str().expect("test strings are UTF-8")
    }

    #[test]
    fn c_string_accepts_plain_text_and_rejects_nul() {
        assert_eq!(c_string_text(&c_string("hello").unwrap()), "hello");
        let error = c_string("bad\0text").expect_err("NUL must be rejected");
        assert_eq!(error.kind(), crate::error::ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn path_cstring_accepts_regular_paths_and_rejects_nul() {
        let path = path_cstring(Path::new("/no/such/model.bin")).unwrap();
        assert_eq!(c_string_text(&path), "/no/such/model.bin");

        let error = path_cstring(Path::new("bad\0path")).expect_err("NUL path");
        assert_eq!(error.kind(), crate::error::ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn chat_messages_preserve_role_and_content_pairs() {
        let messages = ChatMessages::new([("user", "hello"), ("assistant", "world")]).unwrap();
        assert_eq!(messages.messages().len(), 2);
        for (entry, (role, content)) in messages
            .messages()
            .iter()
            .zip([("user", "hello"), ("assistant", "world")])
        {
            // SAFETY: `entry` points into C strings owned by `messages`.
            let entry_role = unsafe { CStr::from_ptr(entry.role) };
            // SAFETY: same as above; content is also NUL-terminated.
            let entry_content = unsafe { CStr::from_ptr(entry.content) };
            assert_eq!(entry_role.to_str().unwrap(), role);
            assert_eq!(entry_content.to_str().unwrap(), content);
        }
    }

    #[test]
    fn chat_messages_reject_nul_in_role_or_content() {
        let bad_role = ChatMessages::new([("bad\0role", "ok")]).err().unwrap();
        assert_eq!(bad_role.kind(), crate::error::ErrorKind::InvalidArgument);
        let bad_content = ChatMessages::new([("user", "bad\0content")]).err().unwrap();
        assert_eq!(bad_content.kind(), crate::error::ErrorKind::InvalidArgument);
    }

    #[test]
    fn empty_chat_messages_are_valid() {
        let messages = ChatMessages::new(Vec::<(&str, &str)>::new()).unwrap();
        assert!(messages.messages().is_empty());
    }

    #[test]
    fn default_buffers_drop_safely() {
        drop(LlmBuffer::default());
        drop(TokenBuffer::default());
    }

    #[test]
    fn c_string_array_reports_empty_and_pointer_state() {
        let empty = CStringArray::from_strings(Vec::<&str>::new()).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert!(empty.ffi_ptr().is_null());

        let array = CStringArray::from_strings(["a", "b"]).unwrap();
        assert!(!array.is_empty());
        assert_eq!(array.len(), 2);
        assert!(!array.ffi_ptr().is_null());

        assert!(CStringArray::from_strings(["bad\0key"]).is_err());
    }
}
