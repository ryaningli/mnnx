//! MNN-LLM bindings (requires the `llm` feature).
//!
//! This module is a thin, safe localization over the LLM C ABI in
//! `mnnx-sys`. MNN owns model loading, tokenization, template rendering,
//! sampling, media decoding, and configuration defaults. Rust owns
//! representation, ownership, error translation, and option-patch
//! serialization.
//!
//! The public surface is organized into:
//!
//! - [`token`]: [`TokenId`] validation and access.
//! - [`var`]: [`Var`], an opaque MNN Express `VARP` handle for logits.
//! - [`config`]: [`LlmConfig`], a read-only handle over an MNN config snapshot.
//! - [`options`]: [`LlmOptions`] and [`MediaRuntimeOptions`] option-patch
//!   builders.
//! - [`sampler`]: [`SamplerConfig`], an option-patch builder for MNN's sampler.
//! - [`media`]: [`ImageInput`], [`AudioInput`], and [`MediaPrompt`] media
//!   descriptors.
//! - [`tokenizer`]: [`Tokenizer`] and [`ChatMessage`].
//! - [`engine`]: [`Llm`], [`LlmContext`], [`LlmCapabilities`], [`LlmStatus`],
//!   and [`Stage`].

mod ffi;
mod patch;

pub mod config;
pub mod engine;
pub mod media;
pub mod options;
pub mod sampler;
pub mod token;
pub mod tokenizer;
pub mod var;

pub use self::config::LlmConfig;
pub use self::engine::{Llm, LlmCapabilities, LlmContext, LlmStatus, Stage};
pub use self::media::{AudioInput, ImageInput, MediaPrompt};
pub use self::options::{LlmOptions, MediaRuntimeOptions};
pub use self::sampler::SamplerConfig;
pub use self::token::TokenId;
pub use self::tokenizer::{ChatMessage, Tokenizer};
pub use self::var::Var;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    fn assert_clone<T: Clone>() {}

    #[test]
    fn public_types_have_expected_auto_traits() {
        assert_clone::<TokenId>();
        assert_send::<TokenId>();
        assert_sync::<TokenId>();

        assert_clone::<Var>();
        assert_send::<Var>();

        assert_clone::<LlmConfig>();
        assert_send::<LlmConfig>();

        assert_clone::<SamplerConfig>();
        assert_send::<SamplerConfig>();
        assert_sync::<SamplerConfig>();

        assert_clone::<MediaRuntimeOptions>();
        assert_send::<MediaRuntimeOptions>();
        assert_sync::<MediaRuntimeOptions>();

        assert_clone::<LlmOptions>();
        assert_send::<LlmOptions>();
        assert_sync::<LlmOptions>();

        assert_clone::<ImageInput>();
        assert_send::<ImageInput>();
        assert_sync::<ImageInput>();

        assert_clone::<AudioInput>();
        assert_send::<AudioInput>();
        assert_sync::<AudioInput>();

        assert_clone::<MediaPrompt>();
        assert_send::<MediaPrompt>();
        assert_sync::<MediaPrompt>();

        assert_clone::<ChatMessage>();
        assert_send::<ChatMessage>();
        assert_sync::<ChatMessage>();

        assert_send::<Tokenizer>();

        assert_send::<Llm>();

        assert_sync::<Stage>();
        assert_sync::<LlmStatus>();
        assert_send::<LlmCapabilities>();
        assert_sync::<LlmCapabilities>();
        assert_send::<LlmContext>();
        assert_sync::<LlmContext>();
    }
}
