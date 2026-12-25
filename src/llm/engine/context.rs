//! LLM stage, status, capability, and context snapshot types.
//!
//! These types are direct translations of MNN-LLM values: [`Stage`] maps to
//! MNN's `Llm::Stage`, [`LlmStatus`] maps `-1..=5` from MNN's `LlmStatus`, and
//! [`LlmContext`] copies the scalar context snapshot taken by the shim under
//! MNN's context mutex. Negative MNN current-token sentinels map to `None`.

use mnnx_sys::ffi as sys;

use crate::error::{Error, Result};
use crate::llm::token::TokenId;

/// MNN's LLM execution stage for [`Llm::switch_mode`](super::Llm::switch_mode).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Prefill stage; maps to MNN `Llm::Prefill` (`0`).
    Prefill,
    /// Decode stage; maps to MNN `Llm::Decode` (`1`).
    Decode,
}

impl Stage {
    /// Returns the raw MNN `Llm::Stage` value.
    pub(crate) fn to_raw(self) -> i32 {
        match self {
            Self::Prefill => 0,
            Self::Decode => 1,
        }
    }
}

/// MNN's LLM generation status.
///
/// Variants map the raw MNN `LlmStatus` values `-1..=5`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LlmStatus {
    /// No model is loaded (`-1`).
    NotLoaded,
    /// Generation is running (`0`).
    Running,
    /// Generation finished normally (`1`).
    NormalFinished,
    /// Generation reached its maximum token count (`2`).
    MaxTokensFinished,
    /// Generation was cancelled by the caller (`3`).
    UserCancel,
    /// Generation failed internally (`4`).
    InternalError,
    /// Generation timed out (`5`).
    Timeout,
}

impl LlmStatus {
    /// Maps a raw MNN `LlmStatus` value to its Rust variant.
    pub(crate) fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            -1 => Some(Self::NotLoaded),
            0 => Some(Self::Running),
            1 => Some(Self::NormalFinished),
            2 => Some(Self::MaxTokensFinished),
            3 => Some(Self::UserCancel),
            4 => Some(Self::InternalError),
            5 => Some(Self::Timeout),
            _ => None,
        }
    }
}

/// Capabilities reported by the loaded model's MNN config snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LlmCapabilities {
    /// Whether the model config marks the model as visual (`is_visual`).
    pub vision: bool,
    /// Whether the model config marks the model as audio-capable (`is_audio`).
    pub audio: bool,
    /// Whether the model config reports a talker (`has_talker`).
    pub talker: bool,
}

impl LlmCapabilities {
    /// Converts the shim capability flags into booleans.
    pub(crate) fn from_raw(raw: &sys::MnnxLlmCapabilities) -> Self {
        Self {
            vision: raw.vision != 0,
            audio: raw.audio != 0,
            talker: raw.talker != 0,
        }
    }
}

/// Snapshot of MNN's `LlmContext` scalar fields.
///
/// Token vectors and strings are exposed through dedicated
/// [`Llm`](super::Llm) methods. `current_token` is `None` when MNN reports a
/// negative token sentinel, and `status` is the mapped [`LlmStatus`].
#[derive(Debug, Clone, PartialEq)]
pub struct LlmContext {
    /// Prompt token count.
    pub prompt_len: usize,
    /// Generated sequence length.
    pub gen_seq_len: usize,
    /// Total sequence length.
    pub all_seq_len: usize,
    /// Model load time in microseconds.
    pub load_us: u64,
    /// Vision processing time in microseconds.
    pub vision_us: u64,
    /// Audio processing time in microseconds.
    pub audio_us: u64,
    /// Prefill time in microseconds.
    pub prefill_us: u64,
    /// Decode time in microseconds.
    pub decode_us: u64,
    /// Sampling time in microseconds.
    pub sample_us: u64,
    /// Time to first token in microseconds.
    pub ttfa_us: u64,
    /// Pixels processed for vision input, in megapixels.
    pub pixels_mp: f32,
    /// Seconds of audio input processed.
    pub audio_input_s: f32,
    /// Most recently sampled token, or `None` when MNN reports a negative
    /// sentinel.
    pub current_token: Option<TokenId>,
    /// Mapped MNN generation status.
    pub status: LlmStatus,
}

impl LlmContext {
    /// Converts the shim scalar snapshot into a [`LlmContext`].
    ///
    /// # Errors
    ///
    /// Returns an internal error when a negative length/time or unknown MNN
    /// status value cannot be represented by the public types.
    pub(crate) fn from_raw(raw: &sys::MnnxLlmContext) -> Result<Self> {
        let status = LlmStatus::from_raw(raw.status)
            .ok_or_else(|| Error::from_code(sys::MNNX_ERROR_INTERNAL))?;
        let current_token = if raw.current_token < 0 {
            None
        } else {
            Some(TokenId::new(raw.current_token)?)
        };
        Ok(Self {
            prompt_len: length(raw.prompt_len)?,
            gen_seq_len: length(raw.gen_seq_len)?,
            all_seq_len: length(raw.all_seq_len)?,
            load_us: time(raw.load_us)?,
            vision_us: time(raw.vision_us)?,
            audio_us: time(raw.audio_us)?,
            prefill_us: time(raw.prefill_us)?,
            decode_us: time(raw.decode_us)?,
            sample_us: time(raw.sample_us)?,
            ttfa_us: time(raw.ttfa_us)?,
            pixels_mp: raw.pixels_mp,
            audio_input_s: raw.audio_input_s,
            current_token,
            status,
        })
    }
}

fn invalid_context() -> Error {
    Error::from_code(sys::MNNX_ERROR_INTERNAL)
}

fn length(value: i32) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid_context())
}

fn time(value: i64) -> Result<u64> {
    u64::try_from(value).map_err(|_| invalid_context())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn stage_maps_to_mnn_values() {
        assert_eq!(Stage::Prefill.to_raw(), 0);
        assert_eq!(Stage::Decode.to_raw(), 1);
    }

    #[test]
    fn status_maps_every_mnn_value() {
        let cases = [
            (-1, LlmStatus::NotLoaded),
            (0, LlmStatus::Running),
            (1, LlmStatus::NormalFinished),
            (2, LlmStatus::MaxTokensFinished),
            (3, LlmStatus::UserCancel),
            (4, LlmStatus::InternalError),
            (5, LlmStatus::Timeout),
        ];
        for (raw, expected) in cases {
            assert_eq!(LlmStatus::from_raw(raw), Some(expected));
        }
        for raw in [-2, 6, i32::MIN, i32::MAX] {
            assert_eq!(LlmStatus::from_raw(raw), None);
        }
    }

    #[test]
    fn capabilities_convert_nonzero_flags_to_true() {
        let raw = sys::MnnxLlmCapabilities {
            vision: 1,
            audio: 0,
            talker: 2,
        };
        assert_eq!(
            LlmCapabilities::from_raw(&raw),
            LlmCapabilities {
                vision: true,
                audio: false,
                talker: true,
            }
        );
    }

    #[test]
    fn context_maps_scalar_fields_and_present_token() {
        let raw = sys::MnnxLlmContext {
            prompt_len: 3,
            gen_seq_len: 4,
            all_seq_len: 7,
            load_us: 10,
            vision_us: 11,
            audio_us: 12,
            prefill_us: 13,
            decode_us: 14,
            sample_us: 15,
            ttfa_us: 16,
            pixels_mp: 1.5,
            audio_input_s: 2.25,
            current_token: 42,
            status: 1,
        };
        let context = LlmContext::from_raw(&raw).expect("valid context snapshot");
        assert_eq!(context.prompt_len, 3);
        assert_eq!(context.gen_seq_len, 4);
        assert_eq!(context.all_seq_len, 7);
        assert_eq!(context.load_us, 10);
        assert_eq!(context.vision_us, 11);
        assert_eq!(context.audio_us, 12);
        assert_eq!(context.prefill_us, 13);
        assert_eq!(context.decode_us, 14);
        assert_eq!(context.sample_us, 15);
        assert_eq!(context.ttfa_us, 16);
        assert_eq!(context.pixels_mp, 1.5);
        assert_eq!(context.audio_input_s, 2.25);
        assert_eq!(context.current_token, Some(TokenId::new(42).unwrap()));
        assert_eq!(context.status, LlmStatus::NormalFinished);
    }

    #[test]
    fn context_maps_negative_current_token_to_none() {
        for raw_token in [-1, -123, i32::MIN] {
            let raw = sys::MnnxLlmContext {
                current_token: raw_token,
                status: -1,
                ..sys::MnnxLlmContext::default()
            };
            let context = LlmContext::from_raw(&raw).expect("negative token is absent");
            assert_eq!(context.current_token, None);
            assert_eq!(context.status, LlmStatus::NotLoaded);
        }
    }

    #[test]
    fn context_rejects_unknown_status_and_negative_scalars() {
        let unknown = sys::MnnxLlmContext {
            status: 99,
            ..sys::MnnxLlmContext::default()
        };
        let error = LlmContext::from_raw(&unknown).expect_err("unknown status");
        assert_eq!(error.kind(), ErrorKind::Internal);
        assert_eq!(error.raw_code(), -3);

        let negative_length = sys::MnnxLlmContext {
            prompt_len: -1,
            ..sys::MnnxLlmContext::default()
        };
        let error = LlmContext::from_raw(&negative_length).expect_err("negative length");
        assert_eq!(error.kind(), ErrorKind::Internal);

        let negative_time = sys::MnnxLlmContext {
            load_us: -1,
            ..sys::MnnxLlmContext::default()
        };
        let error = LlmContext::from_raw(&negative_time).expect_err("negative time");
        assert_eq!(error.kind(), ErrorKind::Internal);
    }
}
