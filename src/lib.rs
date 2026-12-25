//! Faithful low-level Rust bindings for Alibaba MNN.
//!
//! This crate is a thin, safe localization over the raw `mnnx-sys` C ABI.
//! MNN owns inference behavior and defaults; `mnnx` owns Rust representation,
//! ownership, error translation, and ergonomic builders. The `llm` feature
//! enables the MNN-LLM bindings and the corresponding native build targets.
//!
//! The core surface is organized into:
//!
//! - [`error`]: [`Error`], [`ErrorKind`], and [`Result`] with raw code
//!   preservation.
//! - [`runtime`]: MNN [`version`] and runtime [`capabilities`].
//! - [`backend`]: [`Backend`] mapped to MNN `MNNForwardType` values.
//! - [`tensor`]: [`DType`], [`DimensionType`], [`Shape`], [`TensorInfo`], and
//!   [`TensorElement`].
//! - [`config`]: [`InterpreterOptions`] and [`SessionConfig`] builders.
//! - [`host_tensor`]: owned [`HostTensor`] values and mapped views.
//! - [`interpreter`]: [`Interpreter`] model loading, options, metadata, and
//!   session creation.
//! - [`session`]: [`Session`] execution, inputs, outputs, resizing, metadata,
//!   and operator callbacks.
//!
//! With the `llm` feature enabled, [`llm`] exposes the MNN-LLM bindings.

pub mod backend;
pub mod config;
pub mod error;
pub mod host_tensor;
pub mod interpreter;
#[cfg(feature = "llm")]
pub mod llm;
pub mod runtime;
pub mod session;
pub mod tensor;
mod tensor_map;

pub use backend::Backend;
pub use config::{
    InterpreterOptions, Memory, PathMode, Power, Precision, SchedulePath, SessionConfig,
    SessionHint, SessionMode,
};
pub use error::{Error, ErrorKind, Result};
pub use host_tensor::{HostTensor, HostTensorView, HostTensorViewMut};
pub use interpreter::Interpreter;
pub use runtime::{Capabilities, capabilities, version};
pub use session::{
    InputRef, Inputs, OperatorInfo, Outputs, ResizeStatus, RunOptions, Session, SessionStats,
};
pub use tensor::{DType, DimensionType, Shape, TensorElement, TensorInfo};
