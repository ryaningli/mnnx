//! Compile-time thread-safety and handle trait assertions.
//!
//! Positive assertions live here; negative `!Sync` / `!Send` guarantees are
//! covered by `compile_fail` doctests on the public types themselves.

use mnnx::{
    Backend, Capabilities, DType, DimensionType, Error, ErrorKind, HostTensor, Interpreter,
    InterpreterOptions, Memory, OperatorInfo, PathMode, Power, Precision, ResizeStatus, RunOptions,
    SchedulePath, Session, SessionConfig, SessionHint, SessionMode, SessionStats, Shape,
    TensorInfo,
};

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}
#[cfg(feature = "llm")]
fn assert_clone_send<T: Clone + Send>() {}
fn assert_clone_send_sync<T: Clone + Send + Sync>() {}
fn assert_copy_send_sync<T: Copy + Send + Sync>() {}

#[test]
fn interpreter_is_clone_send_and_sync() {
    assert_clone_send_sync::<Interpreter>();
    assert_sync::<Interpreter>();
}

#[test]
fn session_and_host_tensor_are_send() {
    assert_send::<Session>();
    assert_send::<HostTensor>();
}

#[test]
fn core_handles_and_views_have_expected_auto_traits() {
    assert_clone_send_sync::<SessionConfig>();
    assert_clone_send_sync::<InterpreterOptions>();
    assert_clone_send_sync::<SchedulePath>();
    assert_clone_send_sync::<Shape>();
    assert_clone_send_sync::<TensorInfo>();
    assert_clone_send_sync::<OperatorInfo>();
    assert_clone_send_sync::<RunOptions>();

    assert_copy_send_sync::<Backend>();
    assert_copy_send_sync::<Capabilities>();
    assert_copy_send_sync::<DType>();
    assert_copy_send_sync::<DimensionType>();
    assert_copy_send_sync::<Error>();
    assert_copy_send_sync::<ErrorKind>();
    assert_copy_send_sync::<Memory>();
    assert_copy_send_sync::<PathMode>();
    assert_copy_send_sync::<Power>();
    assert_copy_send_sync::<Precision>();
    assert_copy_send_sync::<ResizeStatus>();
    assert_copy_send_sync::<SessionHint>();
    assert_copy_send_sync::<SessionMode>();
    assert_copy_send_sync::<SessionStats>();
}

#[cfg(feature = "llm")]
mod llm {
    use super::*;
    use mnnx::llm::{
        AudioInput, ChatMessage, ImageInput, Llm, LlmCapabilities, LlmConfig, LlmContext,
        LlmOptions, LlmStatus, MediaPrompt, MediaRuntimeOptions, SamplerConfig, Stage, TokenId,
        Tokenizer, Var,
    };

    #[test]
    fn llm_engine_handles_are_send_and_config_is_clone() {
        assert_send::<Llm>();
        assert_send::<Tokenizer>();
        assert_clone_send::<LlmConfig>();
        assert_clone_send::<Var>();
    }

    #[test]
    fn llm_value_types_are_clone_send_and_sync() {
        assert_clone_send_sync::<SamplerConfig>();
        assert_clone_send_sync::<MediaRuntimeOptions>();
        assert_clone_send_sync::<LlmOptions>();
        assert_clone_send_sync::<ImageInput>();
        assert_clone_send_sync::<AudioInput>();
        assert_clone_send_sync::<MediaPrompt>();
        assert_clone_send_sync::<ChatMessage>();
        assert_clone_send_sync::<LlmCapabilities>();
        assert_clone_send_sync::<LlmContext>();

        assert_copy_send_sync::<TokenId>();
        assert_copy_send_sync::<Stage>();
        assert_copy_send_sync::<LlmStatus>();
    }
}
