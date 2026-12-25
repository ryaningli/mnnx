//! Standalone MNN tokenizer and chat-message representation.
//!
//! [`Tokenizer`] delegates encoding, decoding, special/stop classification, and
//! Jinja template rendering to MNN's tokenizer. Decoded output is returned as
//! raw bytes without UTF-8 conversion. Template context assembly and model
//! template setup live in the C shim; Rust only maps strings, paths, and chat
//! messages.

use std::fmt;
use std::path::Path;
use std::ptr::NonNull;

use mnnx_sys::ffi as sys;

use crate::error::Result;

use super::ffi;
use super::token::TokenId;

/// A chat message with a role and content string.
///
/// Messages are forwarded to MNN's chat-template renderer. [`ChatMessage::json`]
/// constructs the `"json"` role/content pair used by MNN's multimodal prompt
/// path.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChatMessage {
    role: String,
    content: String,
}

impl ChatMessage {
    /// Creates a message with the given role and content.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }

    /// Creates a message with the MNN `"json"` role.
    pub fn json(content: impl Into<String>) -> Self {
        Self::new("json", content)
    }

    /// Returns the message role.
    pub fn role(&self) -> &str {
        &self.role
    }

    /// Returns the message content.
    pub fn content(&self) -> &str {
        &self.content
    }
}

/// A standalone MNN tokenizer handle.
///
/// `Tokenizer` is `Send` and not `Sync`. It owns the MNN tokenizer object and
/// releases it when dropped.
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<mnnx::llm::Tokenizer>();
/// ```
pub struct Tokenizer {
    raw: NonNull<sys::MnnxTokenizer>,
    system_prompt: String,
}

// SAFETY: `Tokenizer` uniquely owns one MNN tokenizer handle. Mutating
// operations take `&mut self`; MNN tokenizer state is not synchronized for
// concurrent shared access, so `!Sync` is preserved.
unsafe impl Send for Tokenizer {}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer").finish_non_exhaustive()
    }
}

impl Drop for Tokenizer {
    fn drop(&mut self) {
        ffi::tokenizer_destroy(self.raw);
    }
}

impl Tokenizer {
    fn from_raw(raw: NonNull<sys::MnnxTokenizer>) -> Result<Self> {
        let mut tokenizer = Self {
            raw,
            system_prompt: String::new(),
        };
        tokenizer.system_prompt = ffi::tokenizer_system_prompt(raw)?;
        Ok(tokenizer)
    }

    /// Opens a raw MNN tokenizer file.
    ///
    /// Templates embedded in the tokenizer file are preserved; no model
    /// configuration is merged.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the path contains an interior NUL
    /// (or is not valid UTF-8 on non-Unix targets), or an MNN or shim error
    /// when the tokenizer cannot be created.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = ffi::path_cstring(path.as_ref())?;
        let raw = ffi::tokenizer_create(path.as_c_str())?;
        Self::from_raw(raw)
    }

    /// Opens a tokenizer through an MNN model configuration path.
    ///
    /// MNN resolves the tokenizer file and applies the configured Jinja
    /// template setup; the configured system prompt is captured for
    /// [`Tokenizer::system_prompt`].
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the path contains an interior NUL
    /// (or is not valid UTF-8 on non-Unix targets), or an MNN or shim error
    /// when the configuration or tokenizer cannot be loaded.
    pub fn open_model(path: impl AsRef<Path>) -> Result<Self> {
        let path = ffi::path_cstring(path.as_ref())?;
        let raw = ffi::tokenizer_create_from_model(path.as_c_str())?;
        Self::from_raw(raw)
    }

    /// Returns the system prompt stored when the tokenizer was created from a
    /// model configuration.
    ///
    /// Raw tokenizer files have an empty system prompt.
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Encodes text using MNN's tokenizer.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `text` contains an interior NUL,
    /// or an MNN or shim error when encoding fails.
    pub fn encode(&mut self, text: &str, add_special_tokens: bool) -> Result<Vec<TokenId>> {
        let text = ffi::c_string(text)?;
        ffi::tokenizer_encode(self.raw, text.as_c_str(), add_special_tokens)
    }

    /// Decodes one token into raw bytes.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when decoding fails.
    pub fn decode(&mut self, token: TokenId) -> Result<Vec<u8>> {
        ffi::tokenizer_decode(self.raw, token)
    }

    /// Decodes a token slice into raw bytes using MNN's full-sequence decoder.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when decoding fails.
    pub fn decode_many(&mut self, tokens: &[TokenId]) -> Result<Vec<u8>> {
        ffi::tokenizer_decode_many(self.raw, tokens)
    }

    /// Queries whether `token` is a stop token.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the query fails.
    pub fn is_stop(&mut self, token: TokenId) -> Result<bool> {
        ffi::tokenizer_is_stop(self.raw, token)
    }

    /// Queries whether `token` is a special token.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the query fails.
    pub fn is_special(&mut self, token: TokenId) -> Result<bool> {
        ffi::tokenizer_is_special(self.raw, token)
    }

    /// Returns `true` when the tokenizer has a chat template.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the query fails.
    pub fn has_chat_template(&self) -> Result<bool> {
        ffi::tokenizer_has_chat_template(self.raw)
    }

    /// Returns the tokenizer's chat template string.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the template cannot be read or is not
    /// valid UTF-8.
    pub fn chat_template(&self) -> Result<String> {
        ffi::tokenizer_chat_template(self.raw)
    }

    /// Returns the chat-template end-of-sequence marker.
    ///
    /// # Errors
    ///
    /// Returns an MNN or shim error when the marker cannot be read or is not
    /// valid UTF-8.
    pub fn chat_template_eos(&self) -> Result<String> {
        ffi::tokenizer_chat_template_eos(self.raw)
    }

    /// Installs a chat template, end-of-sequence marker, and context JSON.
    ///
    /// `context_json` is forwarded verbatim to MNN.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when an argument contains an interior
    /// NUL, or an MNN or shim error when setup fails.
    pub fn set_chat_template(
        &mut self,
        template: &str,
        eos: &str,
        context_json: &str,
    ) -> Result<()> {
        let template = ffi::c_string(template)?;
        let eos = ffi::c_string(eos)?;
        let context_json = ffi::c_string(context_json)?;
        ffi::tokenizer_set_chat_template(
            self.raw,
            template.as_c_str(),
            eos.as_c_str(),
            context_json.as_c_str(),
        )
    }

    /// Installs a chat-template context JSON object.
    ///
    /// `context_json` is forwarded verbatim to MNN.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `context_json` contains an
    /// interior NUL, or an MNN or shim error when setup fails.
    pub fn set_chat_template_context(&mut self, context_json: &str) -> Result<()> {
        let context_json = ffi::c_string(context_json)?;
        ffi::tokenizer_set_chat_template_context(self.raw, context_json.as_c_str())
    }

    /// Renders chat messages through MNN's Jinja template engine.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when a role or content contains an
    /// interior NUL, or an MNN or shim error when rendering fails.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let prepared = ffi::ChatMessages::new(
            messages
                .iter()
                .map(|message| (message.role(), message.content())),
        )?;
        ffi::tokenizer_apply_chat_template_messages(self.raw, &prepared, add_generation_prompt)
    }

    /// Renders a user message with an explicit system prompt.
    ///
    /// Both strings are forwarded to MNN; callers pass
    /// [`Tokenizer::system_prompt`] when that is the configured behavior.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when an argument contains an interior
    /// NUL, or an MNN or shim error when rendering fails.
    pub fn apply_chat_template_user(
        &self,
        user_content: &str,
        system_prompt: &str,
    ) -> Result<String> {
        let user_content = ffi::c_string(user_content)?;
        let system_prompt = ffi::c_string(system_prompt)?;
        ffi::tokenizer_apply_chat_template_user(
            self.raw,
            user_content.as_c_str(),
            system_prompt.as_c_str(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn chat_message_exposes_role_and_content() {
        let message = ChatMessage::new("user", "hello");
        assert_eq!(message.role(), "user");
        assert_eq!(message.content(), "hello");

        let json = ChatMessage::json("{\"prompt\":\"hi\"}");
        assert_eq!(json.role(), "json");
        assert_eq!(json.content(), "{\"prompt\":\"hi\"}");
        assert_eq!(json, ChatMessage::new("json", "{\"prompt\":\"hi\"}"));
    }

    #[test]
    fn open_rejects_nul_path_before_native_call() {
        for result in [
            Tokenizer::open("bad\0tokenizer.json").err(),
            Tokenizer::open_model("bad\0model").err(),
        ] {
            let error = result.expect("NUL path must fail");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert_eq!(error.raw_code(), -1);
        }
    }
}
