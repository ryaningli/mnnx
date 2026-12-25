//! LLM engine handle, context snapshot, and lifecycle types.
//!
//! [`Llm`] is a thin ownership wrapper over MNN's `MnnxLlm` handle. It adds no
//! generation loop, sampler, configuration parser, or sequence state machine:
//! every method maps to one MNN call through the shim, and context snapshots
//! translate MNN's values without inventing defaults.

mod context;
mod llm;

pub use self::context::{LlmCapabilities, LlmContext, LlmStatus, Stage};
pub use self::llm::Llm;
