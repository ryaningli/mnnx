//! Raw `MnnxLlm` engine ABI wrappers.
//!
//! Every function validates arguments that cannot cross the boundary safely,
//! forwards to the matching `mnnx_llm_*` shim entry, and maps the returned
//! status code while preserving raw codes.

use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::ptr::{self, NonNull};

use mnnx_sys::ffi;

use super::{
    ChatMessages, LlmBuffer, OutputCallbackState, bytes_output, handle_from_status, scalar_output,
    string_output, token_output,
};
use crate::error::{Error, Result};
use crate::llm::token::TokenId;

/// Creates an LLM handle for a resolved model config path.
pub(crate) fn llm_create(path: &CStr) -> Result<NonNull<ffi::MnnxLlm>> {
    let mut status = ffi::MNNX_OK;
    // SAFETY: `path` is NUL-terminated and `status` is writable; the shim
    // returns an owned handle or NULL and contains exceptions.
    let raw = unsafe { ffi::mnnx_llm_create(path.as_ptr(), &mut status) };
    handle_from_status(raw, status)
}

/// Destroys an LLM handle.
pub(crate) fn llm_destroy(llm: NonNull<ffi::MnnxLlm>) {
    // SAFETY: `llm` was returned by `mnnx_llm_create` and is owned exclusively
    // by the caller.
    unsafe { ffi::mnnx_llm_destroy(llm.as_ptr()) };
}

/// Loads the model behind `llm`.
pub(crate) fn llm_load(llm: NonNull<ffi::MnnxLlm>) -> Result<()> {
    // SAFETY: `llm` is a live handle; the shim contains exceptions.
    let status = unsafe { ffi::mnnx_llm_load(llm.as_ptr()) };
    Error::from_status(status)
}

/// Applies one MNN configuration patch through `Llm::set_config`.
pub(crate) fn llm_set_config(llm: NonNull<ffi::MnnxLlm>, content: &CStr) -> Result<()> {
    // SAFETY: `llm` is live and `content` is NUL-terminated for the call.
    let status = unsafe { ffi::mnnx_llm_set_config(llm.as_ptr(), content.as_ptr()) };
    Error::from_status(status)
}

/// Dumps MNN's configuration JSON for `llm`.
pub(crate) fn llm_dump_config(llm: NonNull<ffi::MnnxLlm>) -> Result<String> {
    string_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable shim buffer.
        unsafe { ffi::mnnx_llm_dump_config(llm.as_ptr(), out) }
    })
}

/// Reads the model capabilities from the wrapper's config snapshot.
pub(crate) fn llm_capabilities(llm: NonNull<ffi::MnnxLlm>) -> Result<ffi::MnnxLlmCapabilities> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable capabilities struct.
        unsafe { ffi::mnnx_llm_capabilities(llm.as_ptr(), out) }
    })
}

/// Resets MNN's LLM context state.
pub(crate) fn llm_reset(llm: NonNull<ffi::MnnxLlm>) -> Result<()> {
    // SAFETY: `llm` is a live handle; the shim contains exceptions.
    let status = unsafe { ffi::mnnx_llm_reset(llm.as_ptr()) };
    Error::from_status(status)
}

/// Initializes MNN's generation state, optionally setting the end string.
pub(crate) fn llm_generate_init(llm: NonNull<ffi::MnnxLlm>, end_with: Option<&CStr>) -> Result<()> {
    let end_with = end_with.map_or(ptr::null(), CStr::as_ptr);
    // SAFETY: `llm` is live and `end_with` is either NULL or a NUL-terminated
    // string valid for the call.
    let status = unsafe { ffi::mnnx_llm_generate_init(llm.as_ptr(), end_with) };
    Error::from_status(status)
}

/// Runs MNN's forward step and returns the logits `VARP` handle.
pub(crate) fn llm_forward(
    llm: NonNull<ffi::MnnxLlm>,
    tokens: &[i32],
    is_prefill: bool,
) -> Result<NonNull<ffi::MnnxVar>> {
    if tokens.is_empty() {
        return Err(Error::invalid_argument());
    }
    let mut out: *mut ffi::MnnxVar = ptr::null_mut();
    // SAFETY: `llm` is live, `tokens` points to `tokens.len()` initialized
    // token ids during the call, and `out` is writable.
    let status = unsafe {
        ffi::mnnx_llm_forward(
            llm.as_ptr(),
            tokens.as_ptr(),
            tokens.len(),
            is_prefill,
            &mut out,
        )
    };
    handle_from_status(out, status)
}

/// Runs MNN's sampler with an offset/size range and returns the sampled token.
pub(crate) fn llm_sample(
    llm: NonNull<ffi::MnnxLlm>,
    logits: NonNull<ffi::MnnxVar>,
    offset: i32,
    size: i32,
) -> Result<i32> {
    let mut token = 0_i32;
    // SAFETY: `llm` and `logits` are live handles, `offset`/`size` were range
    // checked by the caller, and `token` is writable.
    let status =
        unsafe { ffi::mnnx_llm_sample(llm.as_ptr(), logits.as_ptr(), offset, size, &mut token) };
    Error::from_status(status)?;
    Ok(token)
}

/// Runs MNN's token generation loop and copies the generated tokens.
pub(crate) fn llm_generate(
    llm: NonNull<ffi::MnnxLlm>,
    tokens: &[i32],
    max_new_tokens: i32,
) -> Result<Vec<TokenId>> {
    if tokens.is_empty() {
        return Err(Error::invalid_argument());
    }
    token_output(|out| {
        // SAFETY: `llm` is live, `tokens` points to `tokens.len()` initialized
        // token ids during the call, and `out` is a writable shim token buffer.
        unsafe {
            ffi::mnnx_llm_generate(
                llm.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                max_new_tokens,
                out,
            )
        }
    })
}

/// Runs MNN's continuation generation loop from the current prefill logits.
pub(crate) fn llm_generate_continuation(
    llm: NonNull<ffi::MnnxLlm>,
    max_new_tokens: i32,
) -> Result<()> {
    // SAFETY: `llm` is a live handle and `max_new_tokens` is forwarded as-is.
    let status = unsafe { ffi::mnnx_llm_generate_continuation(llm.as_ptr(), max_new_tokens) };
    Error::from_status(status)
}

/// Queries whether `token` is a stop token.
pub(crate) fn llm_is_stop(llm: NonNull<ffi::MnnxLlm>, token: i32) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable bool.
        unsafe { ffi::mnnx_llm_is_stop(llm.as_ptr(), token, out) }
    })
}

/// Queries whether the current MNN token is a stop token.
pub(crate) fn llm_stoped(llm: NonNull<ffi::MnnxLlm>) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable bool.
        unsafe { ffi::mnnx_llm_stoped(llm.as_ptr(), out) }
    })
}

type ResponseCall<'a> = Box<
    dyn FnOnce(
            *const c_char,
            i32,
            ffi::MnnxLlmOutputCallback,
            *mut c_void,
            *mut ffi::MnnxLlmBuffer,
        ) -> ffi::MnnxStatus
        + 'a,
>;

fn response_buffered(
    end_with: Option<&CStr>,
    max_new_tokens: i32,
    call: ResponseCall<'_>,
) -> Result<Vec<u8>> {
    let end_with = end_with.map_or(ptr::null(), CStr::as_ptr);
    let mut buffer = LlmBuffer::default();
    let status = call(
        end_with,
        max_new_tokens,
        None,
        ptr::null_mut(),
        buffer.as_out(),
    );
    Error::from_status(status)?;
    buffer.into_bytes()
}

fn response_with_callback(
    end_with: Option<&CStr>,
    max_new_tokens: i32,
    state: &mut OutputCallbackState,
    call: ResponseCall<'_>,
) -> Result<()> {
    let end_with = end_with.map_or(ptr::null(), CStr::as_ptr);
    let callback = OutputCallbackState::callback();
    let user_data = state.user_data();
    let status = call(
        end_with,
        max_new_tokens,
        callback,
        user_data,
        ptr::null_mut(),
    );
    state.resolve_status(status)
}

fn message_entries(messages: &ChatMessages) -> (*const ffi::MnnxChatMessage, usize) {
    let entries = messages.messages();
    if entries.is_empty() {
        (ptr::null(), 0)
    } else {
        (entries.as_ptr(), entries.len())
    }
}

/// Runs `Llm::response(tokens)` and copies the buffered bytes.
pub(crate) fn llm_response_tokens(
    llm: NonNull<ffi::MnnxLlm>,
    tokens: &[i32],
    end_with: Option<&CStr>,
    max_new_tokens: i32,
) -> Result<Vec<u8>> {
    if tokens.is_empty() {
        return Err(Error::invalid_argument());
    }
    response_buffered(
        end_with,
        max_new_tokens,
        Box::new(move |end_with, max_new_tokens, callback, user_data, out| {
            // SAFETY: `llm` is live, `tokens` points to `tokens.len()` initialized
            // token ids during the call, `end_with` is NULL or NUL-terminated, and
            // `out` is a writable shim byte buffer.
            unsafe {
                ffi::mnnx_llm_response_tokens(
                    llm.as_ptr(),
                    tokens.as_ptr(),
                    tokens.len(),
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    out,
                )
            }
        }),
    )
}

/// Runs `Llm::response(tokens)` and streams chunks to the callback state.
pub(crate) fn llm_response_tokens_with_callback(
    llm: NonNull<ffi::MnnxLlm>,
    tokens: &[i32],
    end_with: Option<&CStr>,
    max_new_tokens: i32,
    state: &mut OutputCallbackState,
) -> Result<()> {
    if tokens.is_empty() {
        return Err(Error::invalid_argument());
    }
    response_with_callback(
        end_with,
        max_new_tokens,
        state,
        Box::new(move |end_with, max_new_tokens, callback, user_data, _out| {
            // SAFETY: `llm` is live, `tokens` points to `tokens.len()` initialized
            // token ids during the call, `end_with` is NULL or NUL-terminated, and
            // the callback/user-data pair describes `state` for the call.
            unsafe {
                ffi::mnnx_llm_response_tokens(
                    llm.as_ptr(),
                    tokens.as_ptr(),
                    tokens.len(),
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    ptr::null_mut(),
                )
            }
        }),
    )
}

/// Runs `Llm::response(text)` and copies the buffered bytes.
pub(crate) fn llm_response_text(
    llm: NonNull<ffi::MnnxLlm>,
    text: &CStr,
    end_with: Option<&CStr>,
    max_new_tokens: i32,
) -> Result<Vec<u8>> {
    response_buffered(
        end_with,
        max_new_tokens,
        Box::new(move |end_with, max_new_tokens, callback, user_data, out| {
            // SAFETY: `llm` is live, `text` and `end_with` are NULL or
            // NUL-terminated strings, and `out` is a writable shim byte buffer.
            unsafe {
                ffi::mnnx_llm_response_text(
                    llm.as_ptr(),
                    text.as_ptr(),
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    out,
                )
            }
        }),
    )
}

/// Runs `Llm::response(text)` and streams chunks to the callback state.
pub(crate) fn llm_response_text_with_callback(
    llm: NonNull<ffi::MnnxLlm>,
    text: &CStr,
    end_with: Option<&CStr>,
    max_new_tokens: i32,
    state: &mut OutputCallbackState,
) -> Result<()> {
    response_with_callback(
        end_with,
        max_new_tokens,
        state,
        Box::new(move |end_with, max_new_tokens, callback, user_data, _out| {
            // SAFETY: `llm` is live, `text` and `end_with` are NUL-terminated
            // strings when non-NULL, and the callback/user-data pair describes
            // `state` for the call.
            unsafe {
                ffi::mnnx_llm_response_text(
                    llm.as_ptr(),
                    text.as_ptr(),
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    ptr::null_mut(),
                )
            }
        }),
    )
}

/// Runs `Llm::response(messages)` and copies the buffered bytes.
pub(crate) fn llm_response_messages(
    llm: NonNull<ffi::MnnxLlm>,
    messages: &ChatMessages,
    end_with: Option<&CStr>,
    max_new_tokens: i32,
) -> Result<Vec<u8>> {
    let (pointer, count) = message_entries(messages);
    response_buffered(
        end_with,
        max_new_tokens,
        Box::new(move |end_with, max_new_tokens, callback, user_data, out| {
            // SAFETY: `llm` is live, `(pointer, count)` describes the live message
            // entries (or NULL/0), `end_with` is NULL or NUL-terminated, and `out`
            // is a writable shim byte buffer.
            unsafe {
                ffi::mnnx_llm_response_messages(
                    llm.as_ptr(),
                    pointer,
                    count,
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    out,
                )
            }
        }),
    )
}

/// Runs `Llm::response(messages)` and streams chunks to the callback state.
pub(crate) fn llm_response_messages_with_callback(
    llm: NonNull<ffi::MnnxLlm>,
    messages: &ChatMessages,
    end_with: Option<&CStr>,
    max_new_tokens: i32,
    state: &mut OutputCallbackState,
) -> Result<()> {
    let (pointer, count) = message_entries(messages);
    response_with_callback(
        end_with,
        max_new_tokens,
        state,
        Box::new(move |end_with, max_new_tokens, callback, user_data, _out| {
            // SAFETY: `llm` is live, `(pointer, count)` describes the live message
            // entries (or NULL/0), `end_with` is NULL or NUL-terminated, and the
            // callback/user-data pair describes `state` for the call.
            unsafe {
                ffi::mnnx_llm_response_messages(
                    llm.as_ptr(),
                    pointer,
                    count,
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    ptr::null_mut(),
                )
            }
        }),
    )
}

/// Runs `Llm::response(MultimodalPrompt)` and copies the buffered bytes.
pub(crate) fn llm_response_multimodal(
    llm: NonNull<ffi::MnnxLlm>,
    prompt: &ffi::MnnxLlmMediaPrompt,
    end_with: Option<&CStr>,
    max_new_tokens: i32,
) -> Result<Vec<u8>> {
    response_buffered(
        end_with,
        max_new_tokens,
        Box::new(move |end_with, max_new_tokens, callback, user_data, out| {
            // SAFETY: `llm` is live, `prompt` and every buffer it references stay
            // valid for the call, `end_with` is NULL or NUL-terminated, and `out`
            // is a writable shim byte buffer.
            unsafe {
                ffi::mnnx_llm_response_multimodal(
                    llm.as_ptr(),
                    ptr::from_ref(prompt),
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    out,
                )
            }
        }),
    )
}

/// Runs `Llm::response(MultimodalPrompt)` and streams chunks to the callback.
pub(crate) fn llm_response_multimodal_with_callback(
    llm: NonNull<ffi::MnnxLlm>,
    prompt: &ffi::MnnxLlmMediaPrompt,
    end_with: Option<&CStr>,
    max_new_tokens: i32,
    state: &mut OutputCallbackState,
) -> Result<()> {
    response_with_callback(
        end_with,
        max_new_tokens,
        state,
        Box::new(move |end_with, max_new_tokens, callback, user_data, _out| {
            // SAFETY: `llm` is live, `prompt` and every buffer it references stay
            // valid for the call, `end_with` is NULL or NUL-terminated, and the
            // callback/user-data pair describes `state` for the call.
            unsafe {
                ffi::mnnx_llm_response_multimodal(
                    llm.as_ptr(),
                    ptr::from_ref(prompt),
                    end_with,
                    max_new_tokens,
                    callback,
                    user_data,
                    ptr::null_mut(),
                )
            }
        }),
    )
}

/// Forwards MNN's prompt-cache text sync for `messages`.
pub(crate) fn llm_sync_prompt_cache(
    llm: NonNull<ffi::MnnxLlm>,
    messages: &ChatMessages,
) -> Result<()> {
    let (pointer, count) = message_entries(messages);
    // SAFETY: `llm` is live and `(pointer, count)` describes the live message
    // entries (or NULL/0) for the call.
    let status = unsafe { ffi::mnnx_llm_sync_prompt_cache(llm.as_ptr(), pointer, count) };
    Error::from_status(status)
}

/// Forwards `filename` and `flag` to MNN and returns MNN's existence flag.
pub(crate) fn llm_set_prefix_cache_file(
    llm: NonNull<ffi::MnnxLlm>,
    filename: &CStr,
    flag: i32,
) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `llm` is live, `filename` is NUL-terminated, and `out` is a
        // writable bool.
        unsafe { ffi::mnnx_llm_set_prefix_cache_file(llm.as_ptr(), filename.as_ptr(), flag, out) }
    })
}

/// Clears MNN's prefix-cache bookkeeping without touching live KV.
pub(crate) fn llm_reset_prefix_cache_state(llm: NonNull<ffi::MnnxLlm>) -> Result<()> {
    // SAFETY: `llm` is live.
    let status = unsafe { ffi::mnnx_llm_reset_prefix_cache_state(llm.as_ptr()) };
    Error::from_status(status)
}

/// Writes MNN's current KV state as a prefix-cache file group.
pub(crate) fn llm_save_prefix_cache_file(
    llm: NonNull<ffi::MnnxLlm>,
    filename: &CStr,
) -> Result<()> {
    // SAFETY: `llm` is live and `filename` is NUL-terminated.
    let status = unsafe { ffi::mnnx_llm_save_prefix_cache_file(llm.as_ptr(), filename.as_ptr()) };
    Error::from_status(status)
}

/// Reports whether the model's prefix-cache layout contains linear attention.
pub(crate) fn llm_prefix_cache_has_linear_attention(llm: NonNull<ffi::MnnxLlm>) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable bool.
        unsafe { ffi::mnnx_llm_prefix_cache_has_linear_attention(llm.as_ptr(), out) }
    })
}

/// Restores MNN's active KV state from a saved prefix-cache file group.
pub(crate) fn llm_load_prefix_cache_file(
    llm: NonNull<ffi::MnnxLlm>,
    filename: &CStr,
    base_tokens: &[i32],
) -> Result<()> {
    // SAFETY: `llm` and `filename` are live for the call; `base_tokens`
    // points to `base_tokens.len()` initialized i32 values (or is dangling
    // with length zero, which the shim rejects without reading).
    let status = unsafe {
        ffi::mnnx_llm_load_prefix_cache_file(
            llm.as_ptr(),
            filename.as_ptr(),
            base_tokens.as_ptr(),
            base_tokens.len(),
        )
    };
    Error::from_status(status)
}

/// Encodes text through MNN's tokenizer.
pub(crate) fn llm_tokenizer_encode(
    llm: NonNull<ffi::MnnxLlm>,
    text: &CStr,
    add_special_tokens: bool,
) -> Result<Vec<TokenId>> {
    token_output(|out| {
        // SAFETY: `llm` is live, `text` is NUL-terminated, and `out` is a
        // writable shim token buffer.
        unsafe {
            ffi::mnnx_llm_tokenizer_encode(llm.as_ptr(), text.as_ptr(), add_special_tokens, out)
        }
    })
}

/// Encodes a multimodal prompt through MNN's tokenizer.
pub(crate) fn llm_tokenizer_encode_multimodal(
    llm: NonNull<ffi::MnnxLlm>,
    prompt: &ffi::MnnxLlmMediaPrompt,
    add_special_tokens: bool,
) -> Result<Vec<TokenId>> {
    token_output(|out| {
        // SAFETY: `llm` is live, `prompt` and every buffer it references stay
        // valid for the call, and `out` is a writable shim token buffer.
        unsafe {
            ffi::mnnx_llm_tokenizer_encode_multimodal(
                llm.as_ptr(),
                ptr::from_ref(prompt),
                add_special_tokens,
                out,
            )
        }
    })
}

/// Decodes one token into raw bytes.
pub(crate) fn llm_tokenizer_decode(llm: NonNull<ffi::MnnxLlm>, token: TokenId) -> Result<Vec<u8>> {
    bytes_output(|out| {
        // SAFETY: `llm` is live, `token` is validated, and `out` is a writable
        // shim byte buffer.
        unsafe { ffi::mnnx_llm_tokenizer_decode(llm.as_ptr(), token.get(), out) }
    })
}

/// Queries whether the loaded model has a chat template.
pub(crate) fn llm_has_chat_template(llm: NonNull<ffi::MnnxLlm>) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable bool.
        unsafe { ffi::mnnx_llm_has_chat_template(llm.as_ptr(), out) }
    })
}

/// Renders one user message through MNN's chat template.
pub(crate) fn llm_apply_chat_template(
    llm: NonNull<ffi::MnnxLlm>,
    user_content: &CStr,
) -> Result<String> {
    string_output(|out| {
        // SAFETY: `llm` is live, `user_content` is NUL-terminated, and `out` is
        // a writable shim buffer.
        unsafe { ffi::mnnx_llm_apply_chat_template(llm.as_ptr(), user_content.as_ptr(), out) }
    })
}

/// Renders chat messages through MNN's chat template.
pub(crate) fn llm_apply_chat_template_messages(
    llm: NonNull<ffi::MnnxLlm>,
    messages: &ChatMessages,
) -> Result<String> {
    let entries = messages.messages();
    let (pointer, count) = if entries.is_empty() {
        (ptr::null(), 0)
    } else {
        (entries.as_ptr(), entries.len())
    };
    string_output(|out| {
        // SAFETY: `llm` is live, `(pointer, count)` describes the live message
        // entries (or NULL/0), and `out` is a writable shim buffer.
        unsafe { ffi::mnnx_llm_apply_chat_template_messages(llm.as_ptr(), pointer, count, out) }
    })
}

/// Reads the scalar MNN context snapshot.
pub(crate) fn llm_context(llm: NonNull<ffi::MnnxLlm>) -> Result<ffi::MnnxLlmContext> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable context struct.
        unsafe { ffi::mnnx_llm_context(llm.as_ptr(), out) }
    })
}

/// Copies the context history tokens.
pub(crate) fn llm_history_tokens(llm: NonNull<ffi::MnnxLlm>) -> Result<Vec<TokenId>> {
    token_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable shim token buffer.
        unsafe { ffi::mnnx_llm_history_tokens(llm.as_ptr(), out) }
    })
}

/// Copies the context output tokens.
pub(crate) fn llm_output_tokens(llm: NonNull<ffi::MnnxLlm>) -> Result<Vec<TokenId>> {
    token_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable shim token buffer.
        unsafe { ffi::mnnx_llm_output_tokens(llm.as_ptr(), out) }
    })
}

/// Reads MNN's current history count.
pub(crate) fn llm_current_history(llm: NonNull<ffi::MnnxLlm>) -> Result<usize> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable `size_t`.
        unsafe { ffi::mnnx_llm_current_history(llm.as_ptr(), out) }
    })
}

/// Erases the inclusive history range through MNN.
pub(crate) fn llm_erase_history(
    llm: NonNull<ffi::MnnxLlm>,
    begin: usize,
    end: usize,
) -> Result<()> {
    // SAFETY: `llm` is a live handle; the shim validates `begin <= end`.
    let status = unsafe { ffi::mnnx_llm_erase_history(llm.as_ptr(), begin, end) };
    Error::from_status(status)
}

/// Forwards KV cache add/remove counts and optional reserve pairs to MNN.
pub(crate) fn llm_set_kv_cache_info(
    llm: NonNull<ffi::MnnxLlm>,
    add: usize,
    remove: usize,
    reserve: Option<&[i32]>,
) -> Result<()> {
    let (reserve_ptr, pair_count) = match reserve {
        Some(values) => {
            if values.len() % 2 != 0 {
                return Err(Error::invalid_argument());
            }
            let pairs = values.len() / 2;
            if pairs > i32::MAX as usize {
                return Err(Error::invalid_argument());
            }
            if pairs == 0 {
                (ptr::null(), 0)
            } else {
                (values.as_ptr(), pairs)
            }
        }
        None => (ptr::null(), 0),
    };
    // SAFETY: `llm` is a live handle; `reserve_ptr` points to `2 * pair_count`
    // initialized values when non-NULL and `pair_count` is non-zero, and the
    // shim copies the values before returning.
    let status = unsafe {
        ffi::mnnx_llm_set_kv_cache_info(llm.as_ptr(), add, remove, reserve_ptr, pair_count)
    };
    Error::from_status(status)
}

/// Switches MNN's LLM execution stage (`0` = prefill, `1` = decode).
pub(crate) fn llm_switch_mode(llm: NonNull<ffi::MnnxLlm>, stage: i32) -> Result<()> {
    // SAFETY: `llm` is a live handle and `stage` is a validated MNN stage value.
    let status = unsafe { ffi::mnnx_llm_switch_mode(llm.as_ptr(), stage) };
    Error::from_status(status)
}

/// Reads the wrapper's `reuse_kv` config flag.
pub(crate) fn llm_reuse_kv(llm: NonNull<ffi::MnnxLlm>) -> Result<bool> {
    scalar_output(|out| {
        // SAFETY: `llm` is live and `out` is a writable bool.
        unsafe { ffi::mnnx_llm_reuse_kv(llm.as_ptr(), out) }
    })
}
