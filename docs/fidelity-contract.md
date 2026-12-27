# Fidelity Contract and MNN Coverage Matrix

**Date:** 2026-12-25

**Status:** Implementation contract for the faithful binding.

This document is the normative summary of the fidelity boundary and the
`MNN object -> C shim -> Rust` coverage record for `mnnx`. It separates:

1. what Rust may do when wrapping MNN;
2. what Rust must not reimplement or invent;
3. every MNN API exposed, exposed indirectly, or deliberately left unbound;
4. the exact binding glue implemented in the C shim; and
5. the checks reviewers use before accepting a change.

MNN owns every behavior and default. Rust owns representation, ownership,
lifetimes, error translation, and ergonomic chaining.

## 1. Fidelity Contract

### 1.1 Allowed in `mnnx`

1. **Type mapping.** C integers, strings, vectors, opaque handles, and Halide
   types map to `i32`, `&str`, slices, owned handles, and typed Rust enums.
2. **Ownership and lifetimes.** RAII, `Drop`, borrowed views, `Send`/`!Sync`,
   and `&mut self` for operations MNN mutates.
3. **Error mapping.** Shim status codes and MNN `ErrorCode` values map to
   `ErrorKind`; raw codes remain available through `Error::raw_code()` and
   `Error::kind()` exposes the classification.
4. **Rust surface localization.** Newtypes such as `TokenId`,
   `#[non_exhaustive]` enums, `Option`-based chained builders, `impl Into<T>`,
   iterators, and borrowed `&str`/`&[T]` arguments.
5. **Safety validation required to prevent undefined behavior.** Non-null
   pointers, lengths, integer ranges, finite floats before JSON serialization,
   UTF-8/NUL path validation, and buffer bounds.
6. **Optional convenience that only forwards to MNN getters/methods without
   inventing values or decisions.** For example, `LlmCapabilities` is a typed
   view of `LlmConfig::is_visual`, `is_audio`, and `has_talker`.

Option-patch serialization is part of surface localization, not a second
configuration implementation. `LlmOptions`, `MediaRuntimeOptions`, and
`SamplerConfig` serialize only fields explicitly set by the caller into MNN
configuration keys documented in Section 2.4; MNN applies those patches,
supplies every fallback, and runs every algorithm.

### 1.2 Forbidden in `mnnx`

1. **Reimplementing MNN algorithms in Rust.** Sampling pipelines, tokenizer
   encoding/decoding, Jinja rendering, tokenizer loading, or model
   configuration loading/merging.
2. **Duplicating MNN defaults or fallbacks as Rust constants.** Builder fields
   are `Option<T>`; unset fields are not emitted, so MNN's own defaults apply.
3. **Replacing MNN objects with invented Rust state machines or step APIs that
   change MNN semantics.** For example, custom combined `reset` +
   `generate_init` + `forward` helpers.
4. **Adding policy that MNN already owns.** Media marker validation, media file
   decoding, WAV parsing/resampling, reserved-tag filtering, or chat-template
   context assembly in Rust.
5. **Keeping a compatibility layer, deprecated aliases, or a second
   implementation of an MNN concept.**

### 1.3 Extensions and binding glue

Any behavior that MNN does not provide must be:

- (a) necessary for memory safety or for making an MNN-owned operation reachable;
- (b) implemented in the C shim using MNN types; and
- (c) documented in Section 3 as `mnnx` binding glue.

Current binding glue is limited to the items in Section 3:

1. loading `LlmConfig` for a path, including directory-to-`config.json`
   resolution and the `context_file` merge that MNN performs in `Llm::load`;
2. applying MNN's `jinja` configuration to a standalone `Tokenizer` using the
   same `Tokenizer::set_chat_template*` calls that `Llm::setChatTemplate`
   makes;
3. normalizing the `<0xNN>` byte-token form returned by standalone
   `Tokenizer::decode(int)` to one byte, mirroring MNN's `Llm::tokenizer_decode`;
4. encoding paths, RGB8 pixels, and encoded image bytes into MNN
   `PromptImagePart` values using MNN CV APIs, WAV paths through
   `PromptAudioPart::file_path`, and PCM samples into a MNN waveform `VARP`;
5. tracking the resolved config JSON alongside a loaded `Llm` so `LlmConfig`
   getters, `Llm::capabilities`, and `Llm::dump_config` reflect `set_config`
   patches;
6. adapting MNN `std::ostream` response output to C callbacks/buffers and
   copying `setKVCacheInfo` reserve pairs into stable shim storage;
7. writing/restoring MNN's full-attention KV / linear-attention state in
   MNN's own prefix-cache file layout and reporting whether that layout
   contains linear attention (Section 3.7).

A change that adds behavior outside these items is not an acceptable
extension unless it is first added to this document.

### 1.4 Error, ABI, and ownership obligations

- Keep raw shim status codes and their classification:

  | Raw code | `MnnxStatus` | `ErrorKind` |
  |---|---|---|
  | `0` | `MNNX_OK` | success (`Ok`) |
  | `-1` | `MNNX_ERROR_INVALID_ARGUMENT` | `InvalidArgument` |
  | `-2` | `MNNX_ERROR_NULL_POINTER` | `Internal` |
  | `-3` | `MNNX_ERROR_INTERNAL` | `Internal` |
  | `-4` | `MNNX_ERROR_OPERATION_FAILED` | `OperationFailed` |
  | `-5` | `MNNX_ERROR_UNSUPPORTED` | `Unsupported` |
  | `-6` | `MNNX_ERROR_MEDIA_DECODE` | `InvalidArgument` |
  | `-7` | `MNNX_ERROR_INVALID_STATE` | `InvalidState` |

- Positive MNN `ErrorCode` values keep their granular classification and raw
  code:

  | Raw code | MNN `ErrorCode` | `ErrorKind` |
  |---|---|---|
  | `1` | `OUT_OF_MEMORY` | `OutOfMemory` |
  | `2` | `NOT_SUPPORT` | `Unsupported` |
  | `3` | `COMPUTE_SIZE_ERROR` | `ComputeSizeError` |
  | `4` | `NO_EXECUTION` | `NoExecution` |
  | `5` | `INVALID_VALUE` | `InvalidValue` |
  | `10` | `INPUT_DATA_ERROR` | `InputDataError` |
  | `11` | `CALL_BACK_STOP` | `CallbackStop` |
  | `20` | `TENSOR_NOT_SUPPORT` | `TensorNotSupport` |
  | `21` | `TENSOR_NEED_DIVIDE` | `TensorNeedDivide` |
  | `30` | `FILE_CREATE_FAILED` | `FileCreateFailed` |
  | `31` | `FILE_REMOVE_FAILED` | `FileRemoveFailed` |
  | `32` | `FILE_OPEN_FAILED` | `FileOpenFailed` |
  | `33` | `FILE_CLOSE_FAILED` | `FileCloseFailed` |
  | `34` | `FILE_RESIZE_FAILED` | `FileResizeFailed` |
  | `35` | `FILE_SEEK_FAILED` | `FileSeekFailed` |
  | `36` | `FILE_NOT_EXIST` | `FileNotExist` |
  | `37` | `FILE_UNMAP_FAILED` | `FileUnmapFailed` |
  | other | unknown | `Unknown` |

  `Error` stores the classification and unmodified raw code; `Error::kind()`
  returns `ErrorKind`, `Error::raw_code()` returns the raw `i32`, and `Display`
  formats `"<kind> (code <raw_code>)"`. Local Rust validation uses `-1`; invalid
  UTF-8 metadata strings map to `-4`; unsupported dtype/layout/rank/backend
  values map to `-5`. LLM shim entries return shim status codes only (MNN
  boolean failures `-4`, exceptions/allocation failures `-3`, unloaded-state
  calls `-7`, media decode/read failures `-6`, invalid arguments `-1`, null
  pointers `-2`).
- Every `extern "C"` entry validates arguments and contains C++ exceptions. No
  C++ exception or Rust panic crosses an FFI boundary.
- Safe public APIs expose no raw pointers. `Send`/`!Sync` and `&mut self`
  requirements follow MNN ownership and mutation. No speculative `unsafe impl
  Send`/`Sync` is added.
- Capabilities are two-dimensional: compile-time features describe what was
  built; MNN probes and model configuration describe what is available at
  runtime. `LlmCapabilities` comes from the loaded model's config snapshot, not
  from the `llm` Cargo feature.

## 2. Coverage Matrix

Status vocabulary:

- **bound** — Rust calls a shim entry that directly maps to the MNN API.
- **bound-via** — Rust reaches the MNN facility through another MNN-owned
  object or configuration key rather than a standalone Rust handle.
- **deliberately unbound** — the MNN API exists but is intentionally not
  exposed; the reason is recorded in the row.

MNN namespace qualifiers are omitted for readability (`Interpreter` means
`MNN::Interpreter`; `Llm` means `MNN::Transformer::Llm`).

### 2.1 Rust module and public-surface index

The public surface is split across the core modules:

- `error` — `Error { kind(), raw_code() }`, `ErrorKind`
  (`#[non_exhaustive]`), `Result<T>`.
- `runtime` — `version()`, `capabilities()`, `Capabilities { fp16, dot_product,
  low_power }`.
- `backend` — `Backend` (`#[non_exhaustive]`; `Cpu`, `Auto`, `Metal`, `Cuda`,
  `OpenCl`, `OpenGl`, `Vulkan`, `Nn`, `Hexagon`, `CpuExtension`, `Musa`,
  `Qnn`; `name()`).
- `tensor` — `DType` (`#[non_exhaustive]`: `Bool`, `Int8`, `UInt8`, `Int16`,
  `UInt16`, `Int32`, `UInt32`, `Int64`, `UInt64`, `Float16`, `Float32`,
  `Float64`, `BFloat16`, `Handle`; `size_in_bytes()`), `DimensionType`
  (`Nhwc`, `Nchw`, `Nc4hw4`), `Shape` (`new`, `dims`, `rank`, `is_empty`,
  `is_dynamic`, `element_count`, conversions), `TensorInfo { name, shape,
  dtype, layout, element_count }`, sealed `TensorElement`.
- `config` — `Precision`, `Power`, `Memory`, `SessionMode`, `SessionHint`,
  `InterpreterOptions`, `SchedulePath`, `PathMode`, `SessionConfig`.
- `host_tensor` — `HostTensor`, `HostTensorView`, `HostTensorViewMut`.
- `tensor_map` — private RAII mapping helper (`MappedRegion`, `MapType`).
- `interpreter` — `Interpreter`.
- `session` — `Session`, `SessionStats`, `ResizeStatus`, `RunOptions`,
  `Inputs`, `InputRef`, `Outputs`, `OperatorInfo`, `inputs!` macro, and
  callback execution. `Outputs::infos()` returns `&[TensorInfo]`;
  `Outputs::names()` returns an exact-size iterator; `Session::threads()`
  returns `Result<i32>`.
- `lib` — root re-exports of the common core types and `inputs!`.
- Private `ffi` helpers in `src/interpreter.rs`/`src/session/` handle strings,
  buffers, status mapping, and ABI option preparation only.

The gated `llm` module adds:

- private `ffi` (`ffi/mod.rs`, `ffi/engine.rs`) for C-string/path conversion,
  buffer-owner guards, `ChatMessages`/`CStringArray`, and raw ABI calls;
- private `patch` containing a JSON writer only (never a parser);
- `token` — `TokenId::new` (rejects negative IDs), `TokenId::get`;
- `var` — `Var` (`Clone`, `Send`, `!Sync`; `shape`, `dtype`, `layout`,
  `element_count`, `read_f32`, `to_f32_vec`);
- `config` — `LlmConfig` (`Clone` via `mnnx_llm_config_retain`, `Send`,
  `!Sync`; `open`, `dump_json`, and every typed getter);
- `options` — `LlmOptions`, `MediaRuntimeOptions` (`Option`-based builders);
- `sampler` — `SamplerConfig` (`Option`-based patch builder, `greedy`,
  `is_empty`);
- `media` — `ImageInput`, `AudioInput`, `MediaPrompt`;
- `tokenizer` — `ChatMessage::{new, json, role, content}`, `Tokenizer`;
- `engine` — `Llm`, `LlmCapabilities`, `LlmContext`, `LlmStatus`, `Stage`.

The matrix below records each MNN API behind these types.

### 2.2 Core

#### Version, capabilities, and backend

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `getVersion()` | `mnnx_version` | `runtime::version()` | bound | Cached once from MNN as `&'static str`; empty string on a null or non-UTF-8 result. |
| `ExecutorScope::Current()`, `Executor::getCurrentRuntimeStatus` (`STATUS_SUPPORT_FP16`, `STATUS_SUPPORT_DOT_PRODUCT`, `STATUS_SUPPORT_POWER_LOW`) | `mnnx_capabilities` (`MnnxCapabilities`) | `runtime::capabilities()` -> `Capabilities { fp16, dot_product, low_power }` | bound | Shim requires a current executor (returns `MNNX_ERROR_INVALID_STATE` otherwise) and probes the three statuses. Other runtime status bits and executor objects are not exposed. |
| `MNNForwardType` | `MNNX_BACKEND_*` constants; `MnnxSessionOptions` backend fields | `Backend` (`name`); `Backend::{Cpu = 0, Metal = 1, Cuda = 2, OpenCl = 3, Auto = 4, Nn = 5, OpenGl = 6, Vulkan = 7, Hexagon = 10, CpuExtension = 13, Musa = 15, Qnn = 16}` | bound | Every public `Backend` value is accepted and passed to MNN, including `Auto`; the shim also accepts MNN's remaining declared forward-type values from raw C callers. Rust performs no availability filtering; unknown or unavailable selections surface as MNN errors. `Backend::name()` returns lowercase names (`cpu`, `auto`, `metal`, `cuda`, `opencl`, `opengl`, `vulkan`, `nn`, `hexagon`, `cpu_extension`, `musa`, `qnn`). |

#### Interpreter lifecycle, options, and metadata

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Interpreter::createFromFile`, `Interpreter::createFromBuffer` | `mnnx_interpreter_create_from_file`, `mnnx_interpreter_create_from_buffer` (`MnnxInterpreter`) | `Interpreter::{from_file, from_file_with_options, from_memory, from_memory_with_options}` | bound | Options are applied in MNN order (modes, hints, cache file, external file) after creation; any option failure destroys the interpreter. Rust rejects empty memory buffers and validates paths for NUL/UTF-8 before the call; the shim rejects buffer sizes above `i32::MAX` before MNN's `int` truncation. The handle caches `getModelVersion()` at creation so metadata stays valid after `release_model()`. |
| `Interpreter::destroy` | `mnnx_interpreter_destroy` | `Interpreter` `Drop` | bound | Shim releases any remaining sessions before destroying the MNN interpreter; sessions keep the interpreter alive via shared ownership. |
| `Interpreter::setSessionMode` | `mnnx_interpreter_set_session_mode` | `InterpreterOptions::{new, with_mode, modes}`, `SessionMode` | bound | Ordered mode list; raw values `0..=17`; empty by default so MNN defaults apply. MNN applies `ResizeCheck`/`ResizeFix` only to sessions that already exist and its mode group ignores `ModuleForward*`; those values are forwarded unchanged and documented on the Rust enum. |
| `Interpreter::setSessionHint` (scalar overload) | `mnnx_interpreter_set_session_hint` | `InterpreterOptions::{with_hint, hints}`, `SessionHint` | bound | Ordered `(hint, value)` pairs; raw hint values `0..=17`; unset hints leave MNN defaults untouched. MNN's scalar overload ignores `CpuCoreIds` and `KvcacheInfo`; those hints are forwarded unchanged and documented on the Rust enum. |
| `Interpreter::setSessionHint` (pointer/size overload) | — | — | deliberately unbound | The safe builder exposes scalar hints only; pointer-valued hints would leak raw pointer ownership and are outside the Public API Contract. |
| `Interpreter::setCacheFile` | `mnnx_interpreter_set_cache_file` | `InterpreterOptions::{with_cache_file, cache_file}` | bound | Optional; only emitted when set; path is NUL-validated in Rust before native creation. |
| `Interpreter::setExternalFile` | `mnnx_interpreter_set_external_file` | `InterpreterOptions::{with_external_file, external_file}` | bound | Optional path form; MNN's flag argument and `ExternalPathType` enumeration are not exposed. |
| `Interpreter::updateCacheFile` | `mnnx_interpreter_update_cache_file` | `Interpreter::update_cache_file(&mut Session)` | bound | Rust verifies session ownership (`-7` for a foreign session); the shim verifies ownership under the interpreter mutex and delegates the cache rewrite decision to MNN. |
| `Interpreter::updateSessionToModel` | `mnnx_interpreter_update_session_to_model` | `Interpreter::update_session_to_model(&mut Session)` | bound | Direct passthrough; the shim checks session ownership and serializes with session creation/release. |
| `Interpreter::releaseModel` | `mnnx_interpreter_release_model` | `Interpreter::release_model()` | bound | Direct passthrough; session/model lifetime follows MNN's rules and the call is serialized with session creation/release. Resizing a session after release returns `InvalidState`; cached model version remains readable. |
| `Interpreter::getModelVersion`, `bizCode`, `uuid`, `getModelBuffer` | `mnnx_interpreter_model_version`, `mnnx_interpreter_biz_code`, `mnnx_interpreter_uuid`, `mnnx_interpreter_model_buffer` | `Interpreter::{model_version, biz_code, uuid, model_buffer}` | bound | Strings are copied out through the two-call convention; the model version is captured at handle creation to stay safe after `release_model()`, and the model buffer is copied into `Vec<u8>`. Invalid UTF-8 metadata maps to `OperationFailed` (`-4`). |

#### Session configuration (`ScheduleConfig` / `BackendConfig`)

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Interpreter::createSession`, `Interpreter::createMultiPathSession` with `ScheduleConfig` and `BackendConfig` | `mnnx_interpreter_create_session`, `mnnx_interpreter_create_multipath_session` (`MnnxSessionOptions`, `MnnxSchedulePath`, flag-based) | `Interpreter::create_session(&SessionConfig)`, `Interpreter::create_multipath_session(&[SessionConfig])`, `SessionConfig::{new, ...}` | bound | Shim starts from default-constructed `ScheduleConfig` and `BackendConfig` and overwrites only fields whose `has_*` flag is set. Rust rejects an empty multipath list and keeps backing strings alive for the call. |
| `ScheduleConfig::type`, `ScheduleConfig::backupType` | `MnnxSessionOptions` fields `has_backend`/`backend` and `has_backup_backend`/`backup_backend`, consumed by `mnnx_interpreter_create_session`/`mnnx_interpreter_create_multipath_session` | `SessionConfig::{with_backend, with_backup_backend, backend, backup_backend}`, `Backend` | bound | Defaults remain in MNN; Rust does not pre-validate backend availability. |
| `ScheduleConfig::numThread` | `MnnxSessionOptions` fields `has_num_threads`/`num_threads`, consumed by `mnnx_interpreter_create_session`/`mnnx_interpreter_create_multipath_session` | `SessionConfig::{with_threads, threads}` | bound | Rust validates `1..=i32::MAX` before FFI; shim rejects non-positive values; unset leaves the MNN default. |
| `ScheduleConfig::saveTensors` | `MnnxSessionOptions` fields `save_tensors`/`save_tensor_count`, consumed by `mnnx_interpreter_create_session`/`mnnx_interpreter_create_multipath_session` | `SessionConfig::{with_save_tensors, save_tensors}` | bound | Unset or empty list is not emitted; NUL names are rejected in Rust. |
| `ScheduleConfig::path` (`inputs`, `outputs`, `Mode`) | `MnnxSessionOptions` fields `has_path`/`path` (`MnnxSchedulePath`), consumed by `mnnx_interpreter_create_session`/`mnnx_interpreter_create_multipath_session` | `SchedulePath::{new, with_mode, inputs, outputs, mode}`, `PathMode`, `SessionConfig::{with_schedule_path, schedule_path}` | bound | `PathMode::{Op = 0, Tensor = 1}` map to MNN `Path::Mode`; `SchedulePath::new` selects `Op`; a set path is emitted even with empty lists. |
| `BackendConfig::memory`, `power`, `precision`, `flags` | `MnnxSessionOptions` flagged scalar fields, consumed by `mnnx_interpreter_create_session`/`mnnx_interpreter_create_multipath_session` | `Memory`, `Power`, `Precision`, `SessionConfig::{with_memory, with_power, with_precision, with_backend_flags, memory, power, precision, backend_flags}` | bound | `Precision` values `Normal = 0`, `High = 1`, `Low = 2`, `LowBf16 = 3`; `Power`/`Memory` values `0..=2`; `flags` maps to the backend-config union as `u64` (checked against `size_t` in the shim). Backend config is attached only when at least one field is set. |
| `BackendConfig::sharedContext` | — | — | deliberately unbound | Raw pointer union member cannot appear in a safe public API; only `flags` is exposed. |

#### Session execution, tensors, and metadata

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Interpreter::runSession` | `mnnx_interpreter_run_session` | `Session::{run, run_with_options}`, `Inputs::{new, push_positional, push_named}`, `InputRef`, `inputs!`, `RunOptions`, `Outputs` | bound | Inputs are resolved and validated before any write (positional exact order, or named exact one-to-one; mixing is rejected; empty only for inputless sessions). Values are mapped linearly, written, unmapped, then MNN executes. Selected outputs are mapped eagerly for reading; no explicit selection maps every output in MNN order, and an explicit empty selection maps no outputs. Execution and semantics stay in MNN. |
| `Interpreter::runSessionWithCallBackInfo` | `mnnx_interpreter_run_session_with_callback` | `Session::run_with_callback`, `OperatorInfo` | bound | Shim converts C callbacks into MNN `TensorCallBackWithInfo` closures, passes operator name/type/flops/tensor count, and runs synchronously. Rust trampolines contain panics (`catch_unwind`), stop further callbacks after the first panic, and resume the first panic after the native call. `before` false skips an operator; `after` false stops execution; MNN `CALL_BACK_STOP` (`11`) maps to `CallbackStop`. |
| `Interpreter::runSessionWithCallBack` | — | — | deliberately unbound | Non-info callback overload; the richer info callback path binds the same MNN hook. |
| `Interpreter::resizeTensor`, `Interpreter::resizeSession` | `mnnx_interpreter_resize_tensor`, `mnnx_interpreter_resize_session` | `Session::{resize_input, resize_input_at, resize_inputs, resize, resize_status}` | bound | Shapes are validated for rank `1..=9` and positive dimensions; batch updates validate all names (no unknown/duplicate names) and shapes before touching tensors, then resize the session once; empty batch is a no-op. The scalar NCHW resize overload is covered by the dimensions-slice path. The shim rejects resize after `release_model()` with `InvalidState`. MNN's `resizeSession` returns `void`; internal resize failures surface via `resize_status` and the next run. |
| `Interpreter::getSessionInput`, `getSessionOutput`, `getSessionInputAll`, `getSessionOutputAll` | `mnnx_interpreter_input_count`, `mnnx_interpreter_output_count`, `mnnx_interpreter_input_name`, `mnnx_interpreter_output_name`, `mnnx_interpreter_input_at`, `mnnx_interpreter_output_at` | `Session::{input_names, output_names, input_infos, output_infos, input_info, input_info_at, output_info, output_info_at}`, `Inputs`, `Outputs::{len, is_empty, names, infos, info, info_at, try_extract_tensor, try_extract_tensor_at, try_extract_bytes, try_extract_bytes_at, try_extract_tensor_owned, try_extract_tensor_owned_at}` | bound | Map iteration order is preserved; names are cached at session creation; borrowed tensor wrappers are cached per session and valid while the session lives. `Outputs` borrows the session (`!Send`) and unmaps on drop. |
| `Interpreter::getSessionInfo` (`MEMORY`, `FLOPS`, `THREAD_NUMBER`, `RESIZE_STATUS`) | `mnnx_interpreter_session_stats` (`MnnxSessionStats`) | `Session::{stats, memory_mb, flops_m, threads, resize_status}`, `SessionStats { memory_mb, flops_m, threads: i32, resize_status }`, `ResizeStatus::{Ready = 0, NeedMalloc = 1, NeedResize = 2}` | bound | Values come from MNN; `Session::threads()` returns `Result<i32>`; `SessionInfoCode::ALL` is a sentinel and is not queried. Unrecognized resize-status values map to `Unsupported`. |
| `Interpreter::getSessionInfo` (`BACKENDS`) | `mnnx_interpreter_session_backends` | `Session::backends()` -> `Result<Vec<Backend>>` | bound | Copies the backend list reported by MNN (one entry per pipeline path); the shim allocates MNN's required capacity (`config count + 1`); no Rust-side availability table. Raw values outside `Backend` map to `Unsupported`. |
| `Tensor::wait` (public wait path; private `Interpreter::waitSessionFinish` is not called) | `mnnx_interpreter_wait_session` | `Session::wait(&mut self)` | bound | Shim iterates session outputs and calls `Tensor::wait(MAP_TENSOR_READ, true)`. |
| `Interpreter::releaseSession` | `mnnx_interpreter_release_session` | `Session` `Drop` | bound | Shim verifies the interpreter owns the session; the Rust session keeps the interpreter alive through shared ownership. |
| `Tensor::create` (host tensor) | `mnnx_tensor_create_host` (`MnnxTensor`) | `HostTensor::{new, from_slice}` | bound | Shim calls `Tensor::create(shape, halide_type, nullptr, layout)` and zeroes the mapped bytes. Linear NCHW/NHWC host layouts only; zero/negative dimensions, rank outside `1..=9`, element/byte overflow, byte size above `i32::MAX`, and NC4HW4 are rejected. |
| `Tensor::destroy` | `mnnx_tensor_destroy` | `HostTensor` `Drop` | bound | Frees owned host tensors only; borrowed session tensor wrappers are owned by the session cache and are not destroyed. |
| `Tensor::getDimensionType`, `getType`, `shape`, `usize()` | `mnnx_tensor_layout`, `mnnx_tensor_dtype`, `mnnx_tensor_rank`, `mnnx_tensor_shape`, `mnnx_tensor_byte_size` | `TensorInfo { name, shape, dtype, layout }` (`name`, `shape`, `dtype`, `layout`, `element_count`), `Shape::{new, dims, rank, is_empty, is_dynamic, element_count}`, `DType::{..., Float32, ...}` (`size_in_bytes`), `DimensionType`, `HostTensor::{shape, dtype, layout, element_count, byte_len}` | bound | Halide type maps to `DType` (single-lane scalar types only; vector types are unsupported); layout maps NHWC/NCHW/NC4HW4; shape/dtype/size are MNN values. `mnnx_tensor_byte_size` exposes `Tensor::usize()` and is used by session mapping validation (physical bytes may exceed logical bytes for packed NC4HW4). |
| `Tensor::map`, `Tensor::unmap` | `mnnx_tensor_map`, `mnnx_tensor_unmap` | `HostTensor::{map_read, map_write, copy_from_slice, copy_to_vec}`, `HostTensorView`, `HostTensorViewMut`, `TensorElement`, `Outputs::try_extract_*`, private `tensor_map::MappedRegion` | bound | Layout, byte bounds, dtype, alignment, and `bool` byte encoding (`0`/`1`) are validated for safety; unmapping is RAII; borrowed view lifetimes are tied to `&self`/`&mut self`. Session tensors map in linear layout (`Nhwc` for NHWC; `Nchw` for NCHW and packed NC4HW4). |
| `Tensor::createDevice`, `Tensor::clone`, `Tensor::copyFromHostTensor`, `Tensor::copyToHostTensor`, `Tensor::createHostTensorFromDevice` | — | — | deliberately unbound | Session tensors are MNN-owned borrowed handles mapped in place; standalone device-tensor allocation/clone/copy helpers are not in the Public API Contract. |
| `ErrorCode` | `MnnxStatus` returns / status out-parameters; `raw_mnn_status` positive code passthrough | `Error`, `ErrorKind`, `Result<T>`, `Error::kind()`, `Error::raw_code()` | bound | Full mapping is in Section 1.4; every entry validates arguments and contains exceptions. |

#### Runtime and executor scope

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `RuntimeInfo`, `Interpreter::createRuntime`, `createSession(config, runtime)`, `createMultiPathSession(configs, runtime)` | — | — | deliberately unbound | Runtime handles shared across sessions are intentionally not exposed. Each Rust session follows MNN's normal session creation path. |
| `Executor`, `Executor::RuntimeManager`, `ExecutorScope`, `Executor::{getRuntime, newExecutor}`, `RuntimeManager::{getInfo, getDeviceInfo, setHint}`, `Interpreter::getBackend`, `Module` | Shim uses `ExecutorScope::Current()` and `getCurrentRuntimeStatus` internally only for `mnnx_capabilities` | — | deliberately unbound | Runtime introspection beyond the three `Capabilities` bits, per-tensor backend lookup, runtime-manager tuning, and Express module objects are outside the binding contract. |

### 2.3 LLM

#### ABI support helpers

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| (shim-owned buffer ABI) | `mnnx_llm_buffer_free`, `mnnx_token_buffer_free`; `MnnxLlmBuffer`, `MnnxTokenBuffer` | private `ffi::LlmBuffer`, `ffi::TokenBuffer` `Drop`; public string/byte/token outputs copy into owned `String`/`Vec<u8>`/`Vec<TokenId>` | bound | Shim ABI support, not an MNN API call. Buffers are allocated by output functions, NUL-terminated for byte data, and freed exactly once on drop. |

#### `Llm` lifecycle and configuration

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Llm::createLLM(const std::string&)`, `Llm::destroy` | `mnnx_llm_create`, `mnnx_llm_destroy` (`MnnxLlm`) | `Llm::open(path, &LlmOptions)`, `Llm` `Drop` | bound | `mnnx_llm_create` resolves an existing directory to `config.json` (Section 3.1), loads the config snapshot, calls MNN's factory with the resolved path, and stores `Llm*`, `shared_ptr<LlmConfig>`, and a loaded flag. `Llm::open` applies patches, calls `mnnx_llm_load`, and destroys the handle on failure. |
| `Llm::createLLM(std::shared_ptr<LlmResources>)` | — | — | deliberately unbound | Virtual package-provider construction is not exposed; path-based `Llm::open` uses MNN's resource detection. |
| `Llm::Llm(std::shared_ptr<LlmConfig>)` | — | — | deliberately unbound | Construction is path-based through `mnnx_llm_create`; raw config injection is not part of the contract. |
| `Llm::load` | `mnnx_llm_load` | Called by `Llm::open` (no separate public method) | bound | `open` creates, applies typed/raw config patches, then loads; the shim records MNN's boolean result in the loaded flag. On success the shim repeats MNN's `context_file` merge on the wrapper snapshot because MNN re-reads the context file during `load`. |
| `Llm::set_config` | `mnnx_llm_set_config` | `Llm::set_config(&mut self, &str)`; also used by `Llm::open` for `LlmOptions` | bound | Omitting an option leaves MNN's setting untouched. MNN's boolean result controls success; the accepted JSON patch is merged into the snapshot by binding glue (Section 3.5) under the snapshot mutex. Works before or after load. |
| `Llm::dump_config` | `mnnx_llm_dump_config` (`MnnxLlmBuffer`) | `Llm::dump_config(&mut self)` | bound | Returns MNN's config JSON bytes as a UTF-8 string. |
| `Llm::reuse_kv` | `mnnx_llm_reuse_kv` | `Llm::reuse_kv(&self)` | bound | Reads the wrapper's config snapshot; works before load. |
| `LlmConfig::is_visual`, `is_audio`, `has_talker` from the resolved snapshot | `mnnx_llm_capabilities` | `Llm::capabilities(&self) -> Result<LlmCapabilities>`, `LlmCapabilities { vision, audio, talker }` | bound | Runtime capabilities are derived from the loaded model's config snapshot; compile-time features are not conflated with model capabilities. |
| `Llm` resolved `mConfig` (`shared_ptr<LlmConfig>`) | `mnnx_llm_config_clone` (`MnnxLlmConfig`) | `Llm::config(&self) -> Result<LlmConfig>` | bound | Returns a handle sharing the engine's snapshot; later `set_config` merges are observed by cloned handles (Section 3.5). The shared snapshot and its mutex protect all shim reads and merges. |

#### `Llm` forward, sampling, tokens, and templates

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Llm::reset` | `mnnx_llm_reset` | `Llm::reset(&mut self)` | bound | Direct MNN reset; requires loaded state. |
| `Llm::generate_init(std::ostream*, const char*)` | `mnnx_llm_generate_init` | `Llm::generate_init(&mut self, Option<&str>)` | bound | The `std::ostream*` sink is always null; `end_with` is forwarded or null. |
| `Llm::forward(const std::vector<int>&, bool)` | `mnnx_llm_forward` (`MnnxVar`) | `Llm::forward(&mut self, &[TokenId], bool)` -> `Var` | bound | Token slices must be non-empty (checked in Rust and the shim); negative and out-of-vocabulary IDs (checked through MNN tokenizer decoding) fail `InvalidArgument`. The boolean selects MNN's initial vs. incremental forward step; returns the logits `VARP` wrapper. No Rust state machine wraps the call. |
| `Llm::forward(Express::VARP)` (input embeddings) | — | — | deliberately unbound | Embedding-input forward and caller-built Express input graphs are outside the contract; token-ID input is bound. |
| `Llm::sample(Express::VARP, int offset, int size)` | `mnnx_llm_sample` | `Llm::sample(&mut self, &Var)`, `Llm::sample_range(&mut self, &Var, offset: usize, size: usize)` | bound | Executes MNN's sampler owned by `Llm`. Rust converts `usize` to `i32` (overflow -> `InvalidArgument`). The shim requires a float32 scalar logits tensor, rejects negative values, `offset > element_count`, `size > element_count`, and `offset + size > element_count` when both are positive; other zero/positive combinations are forwarded to MNN, whose `offset && size` condition samples the full tensor when either is zero. A negative MNN result becomes `OperationFailed`; Rust validates the token with `TokenId::new`. |
| `Llm::generate(const std::vector<int>&, int max_new_tokens)` | `mnnx_llm_generate` (`MnnxTokenBuffer`) | `Llm::generate(&mut self, &[TokenId], Option<usize>)` | bound | `None` maps to MNN's `-1` default; `Some` must fit `i32`; non-empty tokens required; negative and out-of-vocabulary IDs fail `InvalidArgument`; MNN error statuses after the call map to `OperationFailed` (`InvalidState` for not-loaded). Token buffer converted to `Vec<TokenId>`. |
| `Llm::is_stop(int)` | `mnnx_llm_is_stop` | `Llm::is_stop(&mut self, TokenId)` | bound | Direct MNN query; requires loaded state. |
| `Llm::stoped()` | `mnnx_llm_stoped` | `Llm::stoped(&mut self)` | bound | MNN's spelling is preserved. |
| `Llm::tokenizer_encode(const std::string&, bool)` | `mnnx_llm_tokenizer_encode` (`MnnxTokenBuffer`) | `Llm::tokenizer_encode(&mut self, &str, bool)` | bound | Delegates to MNN's tokenizer; no Rust-side tag filtering; requires loaded state. |
| `Llm::tokenizer_encode(const MultimodalPrompt&, bool)` | `mnnx_llm_tokenizer_encode_multimodal` (`MnnxLlmMediaPrompt`) | `Llm::tokenizer_encode_multimodal(&mut self, &MediaPrompt, bool)` | bound | Virtual dispatch reaches MNN's multimodal implementation. Prompt structure/input validation runs before the loaded-state check, media decode/materialization runs only after the loaded check, and MNN error statuses after the call map to `OperationFailed`. Media materialization is glue (Section 3.4); markers and key correspondence remain MNN policy. |
| `Llm::tokenizer_decode(int)` | `mnnx_llm_tokenizer_decode` (`MnnxLlmBuffer`) | `Llm::tokenizer_decode(&mut self, TokenId)` | bound | Returns raw bytes; no UTF-8 conversion. |
| `Llm::generate(int max_token)` (continuation form) | `mnnx_llm_generate_continuation` | `Llm::generate_continuation(&mut self, max_new_tokens: usize)` | bound | `max_new_tokens` must fit `i32` (negative values rejected; `0` verifies preconditions and marks `MAX_TOKENS_FINISHED` without generating); requires loaded state, non-empty prefill outputs, and a non-empty sequence (`all_seq_len > 0`), otherwise returns `InvalidState`; MNN error statuses after the call map to `OperationFailed`. Consumes logits from a prior prefill-only `response`/`generate` call; sampler and stepping remain MNN-owned, and sampled tokens are observed through `Llm::context` (`current_token`/`status`). |
| `Llm::generate(Express::VARP, int)` | — | — | deliberately unbound | Embedding-input generation; same reason as `forward(VARP)`. |
| `Llm::getOutputs`, `Llm::getOutputIndex`, `Llm::forwardRaw` | — | — | deliberately unbound | Raw hidden-state and internal graph output accessors; full Express graph binding is out of scope. |
| `Llm::gen_attention_mask`, `Llm::gen_position_ids`, `Llm::embedding` | — | — | deliberately unbound | Public Express graph helpers for mask/position/embedding graphs; only the logits `Var` from `forward` is bound. |
| `Llm::setKVCacheInfo(add, remove, reserve, n_reserve)` | `mnnx_llm_set_kv_cache_info` | `Llm::set_kv_cache_info(&mut self, add, remove, reserve: Option<&[i32]>)` | bound | `add`/`remove` and `(begin, count)` reserve pairs are passed through; the shim copies the pairs into stable `MnnxLlm` storage because MNN retains the `int*` in `KVMeta` until the next forward/sync. `None`/empty maps to NULL/0; odd lengths and pair counts outside `i32` fail `InvalidArgument` in Rust. |
| `Llm::getCurrentHistory` | `mnnx_llm_current_history` | `Llm::current_history(&self)` | bound | Direct MNN query; requires loaded state. |
| `Llm::eraseHistory(begin, end)` | `mnnx_llm_erase_history` | `Llm::erase_history(&mut self, begin, end)` | bound | Shim checks `begin <= end` and loaded state; range semantics are MNN's. |
| `Llm::switchMode(Stage)` | `mnnx_llm_switch_mode` | `Llm::switch_mode(&mut self, Stage)`, `Stage::{Prefill, Decode}` | bound | Mode values map directly to MNN `Stage` (`0`/`1`); shim rejects other values. |
| `Llm::getContext` and `LlmContext` | `mnnx_llm_context` (`MnnxLlmContext`), `mnnx_llm_history_tokens`, `mnnx_llm_output_tokens` | `Llm::context(&self) -> Result<LlmContext>`, `LlmContext`, `LlmStatus`, `Llm::history_tokens(&self)`, `Llm::output_tokens(&self)` | bound | Scalar snapshot fields, token vectors, current token, and status are copied under MNN's context mutex. `os`, `end_with`, `generate_str`, `log_buffer`, and the mutex are not exposed. `current_token < 0` becomes `None`; status maps `-1..=5` to `LlmStatus`; unknown status or negative length/time becomes an internal error (`-3`). `history_tokens`/`output_tokens` require loaded state. |
| `Llm::has_chat_template`, `Llm::apply_chat_template(const std::string&)`, `Llm::apply_chat_template(const ChatMessages&)` | `mnnx_llm_has_chat_template`, `mnnx_llm_apply_chat_template`, `mnnx_llm_apply_chat_template_messages` | `Llm::{has_chat_template, apply_chat_template, apply_chat_template_messages}`, `ChatMessage::{new, json, role, content}` | bound | MNN renders templates and supplies configured system prompts. `ChatMessage::json` preserves the `"json"` role/content pair shape. Requires loaded state. |
| `Llm::response(const std::vector<int>&, std::ostream*, const char*, int)` | `mnnx_llm_response_tokens` (`MnnxLlmBuffer` optional, `MnnxLlmOutputCallback` optional) | `Llm::{response_tokens, response_tokens_with_callback}` | bound | Token slices must be non-empty; negative/out-of-vocabulary IDs fail `InvalidArgument` before MNN. `end_with == NULL` keeps MNN's `"\n"` default; `Some("")` suppresses it. The shim adapts MNN's `std::ostream` writes to a custom `std::streambuf` that forwards raw bytes to an optional callback and/or owned output buffer (binding glue Section 3.6). MNN terminal status maps to `OperationFailed`. |
| `Llm::response(const std::string&, std::ostream*, const char*, int)` | `mnnx_llm_response_text` | `Llm::{response_text, response_text_with_callback}` | bound | NUL validation in Rust; MNN owns template application, tokenization, history, and generation. Calls MNN's token response path and does not take the chat-messages prompt-cache branch. Same output transport/status rules as token response. |
| `Llm::response(const ChatMessages&, std::ostream*, const char*, int)` | `mnnx_llm_response_messages` | `Llm::{response_messages, response_messages_with_callback}` | bound | Empty messages are forwarded (MNN no-op when loaded); NUL in role/content/end-with fails `InvalidArgument`. MNN owns template rendering, prompt-cache prefix matching/delta prefill, edited-history reuse, and cache text updates. |
| `Llm::response(const MultimodalPrompt&, std::ostream*, const char*, int)` | `mnnx_llm_response_multimodal` | `Llm::{response_multimodal, response_multimodal_with_callback}` | bound | Prompt structure/input descriptors are validated before the loaded-state check; media materialization uses the same glue as multimodal tokenization (Section 3.4); MNN owns multimodal template policy, decoding, marker matching, and generation. Calls MNN's token response path and does not take the chat-messages prompt-cache branch. |
| `Llm::response(Express::VARP, ...)` (embedding input) | — | — | deliberately unbound | Embedding-input response requires caller-built Express input graphs, outside the contract; token/text/messages/media response paths are bound. |
| `Llm::setDebugCallback` | — | — | deliberately unbound | LLM operator debug callback hook; core `Session` callbacks remain the bound callback surface. |
| `Llm::tuning(TuneType, std::vector<int>)` | — | — | deliberately unbound | Offline tuning/op-encoder optimization API; outside the runtime binding. |
| `Llm::create_lora` | — | — | deliberately unbound | LoRA adapter creation/side-loading is a tuning/adaptation workflow, not part of the runtime handle contract. |
| `Llm::generateTTS`, `Llm::generateWavform`, `Llm::setWavformCallback` | — | — | deliberately unbound | Talker/TTS waveform generation and callbacks are outside the token-level LLM contract. |
| `Llm::setPrefixCacheFile(const std::string&, int)` | `mnnx_llm_set_prefix_cache_file` | `Llm::set_prefix_cache_file(&mut self, &str, flag: i32) -> Result<bool>` | bound | Forwards `filename` and `flag` unchanged; MNN requires `kvcache_mmap=true` and returns whether a valid cache file exists (`false` is not an error). MNN validates/names files under `prefix_cache_path`; caller owns the directory and per-branch filenames/disk lifecycle, and must follow MNN's sequence (prefill-only response for the cached base prefix before suffix responses; calling a normal response directly against an existing cache is not supported by MNN). |
| Live KV / `CPULinearAttention` state (no public MNN snapshot API) | `mnnx_llm_save_prefix_cache_file` | `Llm::save_prefix_cache_file(&mut self, &str) -> Result<()>` | extension (Section 3.7) | Writes the live KV / linear-attention state into MNN's `<prefix_cache_path>/<filename>_<layer>.k/.v` layout with `_sync.k`/`_sync.v` markers carrying compact `mnnx-snapshot-v1` token/layout metadata. Uses MNN's captured layer paths, validates active disk-backed KV (or initialized linear state) before copying, and never mutates live KV/`KVMeta`. Requires loaded state, `kvcache_mmap=true`, inactive prefix mode, no pending erase/append, supported layout, and no `ple_ngram`; caller owns filename and disk lifecycle. |
| Prefix-cache layout inspection (no public MNN getter) | `mnnx_llm_prefix_cache_has_linear_attention` | `Llm::prefix_cache_has_linear_attention(&self) -> Result<bool>` | extension (Section 3.7) | Reuses MNN's own `Llm::inspectCacheLayout` state (`mHasLinearAttention`, `mHasSparseCache`, `mPrefixCacheNums`, `mPrefixNeedsValue`); reports whether the supported layout includes `LinearAttention` layers (shared KV layers excluded as MNN does). Linear-attention snapshots can only be restored at their exact saved token length, whereas full-attention snapshots allow shorter prefixes. |
| Prefix-cache bookkeeping reset (no public MNN reset) | `mnnx_llm_reset_prefix_cache_state` | `Llm::reset_prefix_cache_state(&mut self) -> Result<()>` | extension (Section 3.7) | Resets MNN's prefix mode/filename/call counters/file-exist flag, pending erase and cached prompt text, plus pending `KVMeta` prefix fields, without touching live KV. Requires loaded state. |
| Fast prefix-cache restore (no public MNN API) | `mnnx_llm_load_prefix_cache_file` | `Llm::load_prefix_cache_file(&mut self, &str, &[TokenId]) -> Result<()>` | extension (Section 3.7) | Validates sync markers and `mnnx-snapshot-v1` metadata when present (legacy empty markers accepted without metadata checks), copies full-attention layer files into MNN's captured `tmp_path` and maps them, restores linear state, installs manager fields including `mFlashAttentionUpperKv` plus `KVMeta`/`LlmContext` state, and clears cached prompt-prefix bookkeeping. Requires initialized managers, non-quantized KV, `kvcache_mmap=true`, captured tmp path, no `ple_ngram`, and inactive prefix mode; returns `InvalidState` before modifying live state when the fast path is unavailable so callers may fall back to `setPrefixCacheFile`, and `OperationFailed` for corrupt or layout/token-mismatched snapshots. |
| `Llm::syncPromptCache(const ChatMessages&)` | `mnnx_llm_sync_prompt_cache` | `Llm::sync_prompt_cache(&mut self, &[ChatMessage])` | bound | NUL validation in Rust; forwards MNN prompt-cache text synchronization after post-processing an assistant reply. |
| `Llm::getLog` | — | — | deliberately unbound | Compile-time-gated diagnostic log buffer; `mnnx` has no logging framework. |
| `Llm::getExecutor` | — | — | deliberately unbound | Exposes MNN's runtime manager/executor object; runtime introspection beyond capabilities is out of scope. |
| `Embedding` subclass (`createEmbedding`, `ids_embedding`, `txt_embedding`, `dist`, `cos_sim`, `dim`) | — | — | deliberately unbound | Embedding-specific API is not part of the binding contract; only the `Llm` token flow is bound. |

#### `LlmConfig`

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `LlmConfig` construction and destruction; copy/retain from an `Llm` or existing config snapshot | `mnnx_llm_config_create`, `mnnx_llm_config_clone`, `mnnx_llm_config_retain`, `mnnx_llm_config_destroy` (`MnnxLlmConfig`) | `LlmConfig::open`, `Llm::config() -> Result<LlmConfig>`, `LlmConfig` `Clone`/`Drop` | bound | `create` loads an independent snapshot for a path (directory resolution and `context_file` merge glue, Section 3.1); `clone` shares an `Llm`'s snapshot; `retain` increments the handle around the same `shared_ptr` for `LlmConfig::clone`; destroy accepts NULL. |
| `LlmConfig` config dump | `mnnx_llm_config_dump` (`MnnxLlmBuffer`) | `LlmConfig::dump_json(&self)` | bound | Returns `config_.dump()` bytes as UTF-8. |
| `LlmConfig::{sampler_type, temperature, topK, topP, minP, tfsZ, typical, repetition_penalty, presence_penalty, frequency_penalty, penalty_window, ngram, ngram_factor, penalty_sampler}` | `mnnx_llm_config_sampler_type`, `mnnx_llm_config_temperature`, `mnnx_llm_config_top_k`, `mnnx_llm_config_top_p`, `mnnx_llm_config_min_p`, `mnnx_llm_config_tfs_z`, `mnnx_llm_config_typical`, `mnnx_llm_config_repetition_penalty`, `mnnx_llm_config_presence_penalty`, `mnnx_llm_config_frequency_penalty`, `mnnx_llm_config_penalty_window`, `mnnx_llm_config_ngram`, `mnnx_llm_config_ngram_factor`, `mnnx_llm_config_penalty_sampler` | `LlmConfig::{sampler_type, temperature, top_k, top_p, min_p, tfs_z, typical, repetition_penalty, presence_penalty, frequency_penalty, penalty_window, ngram, ngram_factor, penalty_sampler}` | bound | MNN getters own alias/fallback handling (for example `top_k`/`topK`); Rust only translates types and errors. |
| `LlmConfig::{max_new_tokens, max_all_tokens, system_prompt, tokenizer_file, is_visual, is_audio, has_talker, use_template, reuse_kv}` and the `model_type` config key | `mnnx_llm_config_max_new_tokens`, `mnnx_llm_config_max_all_tokens`, `mnnx_llm_config_system_prompt`, `mnnx_llm_config_tokenizer_file`, `mnnx_llm_config_model_type`, `mnnx_llm_config_is_visual`, `mnnx_llm_config_is_audio`, `mnnx_llm_config_has_talker`, `mnnx_llm_config_use_template`, `mnnx_llm_config_reuse_kv` | `LlmConfig::{max_new_tokens, max_all_tokens, system_prompt, tokenizer_file, model_type, is_visual, is_audio, has_talker, use_template, reuse_kv}` | bound | `model_type` reads the snapshot's `model_type` key because the MNN header exposes it as a config value rather than a standalone accessor. Booleans come back through out-parameters. |
| `LlmConfig::{prompt_cache, kvcache_mmap, prefix_cache_path, tmp_path, attention_mode}` | `mnnx_llm_config_prompt_cache`, `mnnx_llm_config_kvcache_mmap`, `mnnx_llm_config_prefix_cache_path`, `mnnx_llm_config_tmp_path`, `mnnx_llm_config_attention_mode` | `LlmConfig::{prompt_cache, kvcache_mmap, prefix_cache_path, tmp_path, attention_mode}` | bound | Reads MNN's KV/prompt-cache configuration under the shared snapshot mutex; `attention_mode` is MNN's resolved value (including MNN's reuse-kv adjustment). |
| `LlmConfig` list/map getters (`mixed_samplers`, `logit_bias`, `banned_tokens`, `tie_embeddings`, `key_value_shape`, `ple_quant`) and remaining getters (model paths, talker/speculative settings, etc.) | Not individually wrapped; readable through `mnnx_llm_config_dump` | Via `LlmConfig::dump_json()` | deliberately unbound | Keeping the typed surface focused avoids duplicating MNN's configuration schema; the full JSON remains reachable. `LlmConfig` is read-only in Rust; patches use `Llm::set_config`. |

#### `Tokenizer`

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Tokenizer::createTokenizer(const std::string&)` | `mnnx_tokenizer_create` (`MnnxTokenizer`) | `Tokenizer::open(path)` | bound | Raw tokenizer file; templates embedded in the tokenizer file are preserved, and no model configuration is merged. System prompt is empty. |
| `Tokenizer::createTokenizer(const LlmResources::Resource&)` plus `LlmConfig` | `mnnx_tokenizer_create_from_model` (`MnnxTokenizer`) | `Tokenizer::open_model(path)` | bound | Resolves the tokenizer through MNN configuration. Template setup is binding glue (Section 3.2); the configured system prompt is stored on the handle for `system_prompt()`. |
| `Tokenizer::~Tokenizer` | `mnnx_tokenizer_destroy` | `Tokenizer` `Drop` | bound | Destroys the MNN tokenizer handle. |
| `LlmConfig::system_prompt` stored for the standalone handle | `mnnx_tokenizer_system_prompt` | `Tokenizer::system_prompt(&self)` | bound | Stored by `mnnx_tokenizer_create_from_model` from MNN's config; raw tokenizer creation has an empty system prompt. |
| `Tokenizer::encode(const std::string&, bool)` | `mnnx_tokenizer_encode` (`MnnxTokenBuffer`) | `Tokenizer::encode(&mut self, &str, bool)` | bound | Direct MNN encoding; no Rust-side tag filtering. |
| `Tokenizer::decode(int)` | `mnnx_tokenizer_decode` (`MnnxLlmBuffer`) | `Tokenizer::decode(&mut self, TokenId)` | bound | Raw bytes; the shim mirrors MNN's `Llm::tokenizer_decode` `<0xNN>` byte-token normalization (Section 3.3); no UTF-8 conversion. |
| `Tokenizer::decode(const std::vector<int>&)` | `mnnx_tokenizer_decode_many` (`MnnxLlmBuffer`) | `Tokenizer::decode_many(&mut self, &[TokenId])` | bound | Uses MNN's full-sequence decoder; raw bytes; no `<0xNN>` normalization. |
| `Tokenizer::is_stop`, `Tokenizer::is_special` | `mnnx_tokenizer_is_stop`, `mnnx_tokenizer_is_special` | `Tokenizer::{is_stop, is_special}` | bound | Direct MNN token classification; `&mut self`. |
| `Tokenizer::set_chat_template`, `set_chat_template_context`, `chat_template`, `chat_template_eos` | `mnnx_tokenizer_set_chat_template`, `mnnx_tokenizer_set_chat_template_context`, `mnnx_tokenizer_chat_template`, `mnnx_tokenizer_chat_template_eos` | `Tokenizer::{set_chat_template, set_chat_template_context, chat_template, chat_template_eos}` | bound | MNN-mutating setters take `&mut self`; getters take `&self`. |
| Template presence for a standalone tokenizer | `mnnx_tokenizer_has_chat_template` | `Tokenizer::has_chat_template(&self)` | bound | Shim derives presence from MNN's tokenizer template (`!chat_template().empty()`); no Rust template parsing or assembly. |
| `Tokenizer::apply_chat_template(const ChatMessages&, bool)` | `mnnx_tokenizer_apply_chat_template_messages` | `Tokenizer::apply_chat_template(&self, &[ChatMessage], bool)` | bound | MNN Jinja rendering; messages map from `ChatMessage`. |
| `Tokenizer::apply_chat_template(const std::string&, const std::string& system_prompt)` | `mnnx_tokenizer_apply_chat_template_user` | `Tokenizer::apply_chat_template_user(&self, &str, &str)` | bound | Both strings are forwarded to MNN; callers pass `system_prompt()` when that is MNN's configured behavior. |
| `Tokenizer::post_process` / `PostProcessorInfo`, concrete tokenizer subclasses (`Sentencepiece`, `Tiktoken`, `BertTokenizer`, `HuggingfaceTokenizer`, `PipelineTokenizer`), `TokenizerType` | — | — | deliberately unbound | MNN's factory selects the implementation; post-processing is an internal encode/decode detail and the class hierarchy is not exposed. |

#### `Sampler` and `SamplerConfig`

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Sampler` (`createSampler`, `sample`, `setConfig`, pipeline, RNG, device sampling) | `mnnx_llm_sample` through `Llm` | `Llm::sample(&Var)`, `Llm::sample_range(&Var, offset, size)`; no standalone Rust handle | bound-via | MNN's sampler is owned by `Llm`; Rust executes it through `Llm::sample`. There is no Rust sampling algorithm, PRNG, or independent sampler state. |
| `Sampler::SamplerConfig` and `LlmConfig` sampler keys | `mnnx_llm_set_config` (typed patch from `SamplerConfig` via `LlmOptions`), plus the getter functions named in the `LlmConfig` section above | `SamplerConfig` builder (`with_sampler_type`, `with_mixed_samplers`, `with_temperature`, `with_top_k`, `with_top_p`, `with_min_p`, `with_tfs_z`, `with_typical`, `with_repetition_penalty`, `with_presence_penalty`, `with_frequency_penalty`, `with_penalty_window`, `with_ngram`, `with_ngram_factor`, `with_penalty_sampler`, `with_logit_bias`, `with_banned_token`, `with_max_new_tokens`, `with_max_all_tokens`), `greedy()`, `is_empty()`, `LlmOptions::with_sampler` | bound-via | `SamplerConfig` is a patch representation only: it emits explicitly set keys, adds no defaults, rejects non-finite floats before a native call, and lets MNN's `Sampler::setConfig` consume the resulting configuration. `greedy()` sets `sampler_type = "greedy"`; an empty config adds no keys; `with_mixed_samplers(empty)` still emits `[]`. |

#### Media and `MultimodalPrompt`

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `PromptImagePart` and MNN CV APIs | `mnnx_llm_tokenizer_encode_multimodal` (`MnnxLlmMediaPrompt` image variants) | `ImageInput::{from_path, from_rgb8, from_encoded_bytes}`, `MediaPrompt::{new, with_image, with_audio, template, images, audios}`, `Llm::tokenizer_encode_multimodal` | bound | Shim materializes paths with `imread`, RGB8 pixels through a MNN Express `_Input` tensor plus `cvtColor(COLOR_RGB2BGR)`, and encoded bytes with `imdecode`, then calls MNN's virtual `tokenizer_encode`. Image decode/read failures map to `MNNX_ERROR_MEDIA_DECODE` (`-6` -> `InvalidArgument`). No image decoding or marker validation in Rust. |
| `PromptAudioPart` (file path and waveform) | `mnnx_llm_tokenizer_encode_multimodal` (`MnnxLlmMediaPrompt` audio variants) | `AudioInput::{from_wav_path, from_pcm_f32}`, `MediaPrompt::with_audio`, `Llm::tokenizer_encode_multimodal` | bound | WAV paths are passed as MNN `PromptAudioPart::file_path` so MNN loads/resamples with its own audio configuration; PCM f32 becomes a MNN Express waveform `VARP`. Sample rate is owned by MNN. |
| `MultimodalPrompt` (`prompt_template`, `images`, `audios`) | `mnnx_llm_tokenizer_encode_multimodal` (`MnnxLlmMediaPrompt`) | `MediaPrompt::{new, with_image, with_audio, template, images, audios}` | bound | Template and keyed media are forwarded to MNN's virtual `tokenizer_encode`; `BTreeMap` key order is used. Validation is limited to null pointers, lengths, integer overflow, and finite PCM samples. |
| `PromptVideoPart` and the `videos` map in `MultimodalPrompt` | — | — | deliberately unbound | Video I/O is disabled by the build configuration; only image and audio media parts are described. |

#### Express `VARP` / `Variable`

| MNN API | C shim function(s) / handles | Rust type / method(s) | Status | Notes / reason |
|---|---|---|---|---|
| `Express::VARP` / `Variable` metadata and read access (`getInfo`, `readMap<T>`, clone) | `mnnx_var_destroy`, `mnnx_var_clone`, `mnnx_var_shape`, `mnnx_var_dtype`, `mnnx_var_layout`, `mnnx_var_element_count`, `mnnx_var_read_f32` (`MnnxVar`) | `Var::{shape, dtype, layout, element_count, read_f32, to_f32_vec}`, `Var` `Clone`/`Drop` | bound | Owns a shared MNN `VARP`. Shape (two-call), dtype, layout (`NHWC -> Nhwc`, `NCHW -> Nchw`, `NC4HW4 -> Nc4hw4`), element count, and read come from MNN `Info`/`readMap`; unknown layouts return `Unsupported`. `read_f32` borrows for `&mut self`, is valid while the variable lives, and rejects non-float32 scalar data. |
| Express operator graph, `ExprCreator`, op factories (`MathOp`, `NeuralNetWorkOp`), `Module`, `Executor`, `ExecutorScope`, external graph loading | — | — | deliberately unbound | Only a `Var` produced by MNN `Llm::forward` is bound. Full Express operator-graph / Module / Executor binding is out of scope. |

### 2.4 Option patch key mapping

`LlmOptions`, `MediaRuntimeOptions`, and `SamplerConfig` are `Option`-based
builders. `LlmOptions::{new, with_backend, with_threads, with_precision,
with_power, with_memory, with_reuse_kv, with_prompt_cache, with_kvcache_mmap,
with_prefix_cache_path, with_tmp_path, with_attention_mode,
with_media_runtime, with_sampler, with_config_json}` and its getters
(`backend`, `threads`, `precision`, `power`, `memory`, `reuse_kv`,
`prompt_cache`, `kvcache_mmap`, `prefix_cache_path`, `tmp_path`,
`attention_mode`, `media_runtime`, `sampler`, `config_json_overrides`), plus
`MediaRuntimeOptions::{new, with_backend, with_threads, with_precision,
with_power, with_memory, backend, threads, precision, power, memory}` and
`SamplerConfig::new`, emit only explicitly set fields. Unset fields are omitted
from the patch so MNN's own configuration defaults remain in effect. Typed
fields are written in a fixed order (`backend_type`, `thread_num`, `precision`,
`power`, `memory`, `reuse_kv`, `prompt_cache`, `kvcache_mmap`,
`prefix_cache_path`, `tmp_path`, `attention_mode`, `mllm`, then sampler keys);
the typed object is emitted only
when at least one typed field/sampler key is set. Raw `config_json` overrides
are applied after the typed object in insertion order. Non-finite floats fail
option preparation with `ErrorKind::InvalidArgument` (raw `-1`) before any
native call; thread counts outside `i32` fail the same way.

| Builder field | JSON key | Value |
|---|---|---|
| `LlmOptions::backend`, `MediaRuntimeOptions::backend` | `backend_type` | MNN LLM backend name: `Backend::name()`, except `Backend::Nn` -> `"npu"` (MNN's LLM name for `MNN_FORWARD_NN`) and `Backend::CpuExtension` -> `"cpu"` (no separate LLM config name) |
| `LlmOptions::threads`, `MediaRuntimeOptions::threads` | `thread_num` | integer (`usize` must fit `i32`) |
| `LlmOptions::precision`, `MediaRuntimeOptions::precision` | `precision` | `normal`, `high`, `low`, `low_bf16` |
| `LlmOptions::power`, `MediaRuntimeOptions::power` | `power` | `normal`, `high`, `low` |
| `LlmOptions::memory`, `MediaRuntimeOptions::memory` | `memory` | `normal`, `high`, `low` |
| `LlmOptions::reuse_kv` | `reuse_kv` | boolean; omitted when unset (MNN default) |
| `LlmOptions::prompt_cache` | `prompt_cache` | boolean; omitted when unset (MNN default) |
| `LlmOptions::kvcache_mmap` | `kvcache_mmap` | boolean; omitted when unset (MNN default) |
| `LlmOptions::prefix_cache_path` | `prefix_cache_path` | JSON-escaped string; MNN captures it at load |
| `LlmOptions::tmp_path` | `tmp_path` | JSON-escaped string; MNN captures it at load |
| `LlmOptions::attention_mode` | `attention_mode` | `i32`; MNN owns the bit encoding and reuse adjustment |
| `LlmOptions::media_runtime` | `mllm` | nested object with the above keys; explicitly set even when empty (`"mllm":{}`) |
| `LlmOptions::sampler` | top-level sampler keys | flattened into the typed object; empty `SamplerConfig` adds no keys |
| `LlmOptions::config_json` | raw JSON | Applied after the typed object in insertion order |

MNN's LLM `backend_type_convert` maps unrecognized names (including `"musa"`)
to `MNN_FORWARD_AUTO`; `mnnx` forwards `Backend::name()` unchanged and leaves
that mapping to MNN.

| `SamplerConfig` field/helper | JSON key | Notes |
|---|---|---|
| `with_sampler_type`, `greedy` | `sampler_type` | `greedy()` selects `"greedy"`; no numeric defaults. |
| `with_mixed_samplers` | `mixed_samplers` | String list; an explicitly set empty list emits `[]`. |
| `with_temperature` | `temperature` | Non-finite rejected. |
| `with_top_k` | `top_k` | Integer. |
| `with_top_p` | `top_p` | Non-finite rejected. |
| `with_min_p` | `min_p` | Non-finite rejected. |
| `with_tfs_z` | `tfs_z` | Non-finite rejected. |
| `with_typical` | `typical` | Non-finite rejected. |
| `with_repetition_penalty` | `repetition_penalty` | Non-finite rejected. |
| `with_presence_penalty` | `presence_penalty` | Non-finite rejected. |
| `with_frequency_penalty` | `frequency_penalty` | Non-finite rejected. |
| `with_penalty_window` | `penalty_window` | Integer. |
| `with_ngram` | `n_gram` | Integer. |
| `with_ngram_factor` | `ngram_factor` | Non-finite rejected. |
| `with_penalty_sampler` | `penalty_sampler` | String. |
| `with_logit_bias` | `logit_bias` | Object keyed by decimal token ID; keys are sorted numerically (`BTreeMap`) and a later bias for the same token wins. |
| `with_banned_token` | `banned_tokens` | Token ID list in insertion order. |
| `with_max_new_tokens` | `max_new_tokens` | Integer. |
| `with_max_all_tokens` | `max_all_tokens` | Integer. |

`SamplerConfig` keys mirror the `LlmConfig` getters; alias/fallback behavior
(such as `top_k`/`topK`) stays in MNN.

## 3. Binding Glue

The following are the only behaviors implemented outside direct MNN method
passthrough. All live in the C shim and use MNN types.

### 3.1 Config snapshot load including directory resolution and `context_file` merge

`mnnx_internal_resolve_model_path(path)` returns `<dir>/config.json` when
`MNNDirExist(path)` is true (joining with a `/` unless the path already ends in
`/` or `\`), and otherwise returns the path unchanged.

`mnnx_internal_load_llm_config(path)` returns null for an empty path. It
resolves the path as above, then:

- calls MNN's `tryOpenLlmFile(path, resources)`; if it succeeds, requires a
  non-null resource and constructs `LlmConfig` from it (packaged resources do
  not get the filesystem merge below);
- otherwise requires `MNNFileExist(path)`, constructs `LlmConfig(path)`, and
  requires its config JSON to be an object;
- for filesystem configs (no package resource), reads `config->context_file()`
  with `std::ifstream`; if it parses to a non-null `ujson::json`, merges a
  `jinja.context` patch into the snapshot and refreshes `mllm_config_` from the
  snapshot's `mllm` key. This mirrors the `context_file` merge that MNN's
  `Llm::load` performs because `LlmConfig(const std::string&)` does not do it
  itself.

The helper is also called by `mnnx_llm_load` after a successful load to refresh
the wrapper snapshot with MNN's load-time `context_file` merge. `mnnx_llm_load`,
`mnnx_llm_config_create`, `mnnx_llm_create` (which also passes the resolved
path to `Llm::createLLM`), and `mnnx_tokenizer_create_from_model` use the
helper.

### 3.2 Standalone tokenizer template application

`mnnx_internal_apply_config_to_tokenizer(config, tokenizer)` mirrors the setup
that `Llm::setChatTemplate` performs, using public MNN tokenizer methods because
MNN does not expose that setup for standalone tokenizers. It returns early when
the config has no `jinja` object. From `jinja` it builds a context object:
`bos_token` when `jinja.bos` is a string, then merges `jinja.context` when it
is an object, then adds `asr_language` when the top-level config contains it
(via `config->asr_language()`). It then:

- calls `Tokenizer::set_chat_template(chat_template, jinja.value("eos", ""),
  context.dump())` when `jinja.chat_template` is present; otherwise
- calls `Tokenizer::set_chat_template_context(context.dump())` when `jinja.bos`,
  `jinja.context`, or top-level `asr_language` is present.

`mnnx_tokenizer_create_from_model` resolves the tokenizer resource from the
config, creates it through MNN, applies this helper, and stores
`config->system_prompt()` on `MnnxTokenizer`. `mnnx_tokenizer_create` on a raw
tokenizer file preserves embedded templates without applying model config.

### 3.3 Standalone tokenizer byte-token normalization

MNN's `Llm::tokenizer_decode(int)` post-processes the tokenizer's decoded string:
if it is exactly six characters shaped `<0xNN>`, it parses `NN` as two hex
digits and replaces the whole string with that single byte. The standalone
`Tokenizer::decode(int)` class does not do this. `mnnx_tokenizer_decode`
therefore applies `mnnx_internal_normalize_token_bytes` after
`Tokenizer::decode(int)` to keep standalone decoding consistent with
`Llm::tokenizer_decode`. `mnnx_tokenizer_decode_many` uses MNN's full-sequence
`Tokenizer::decode(vector<int>)` without this single-token normalization.

### 3.4 Media materialization

For `mnnx_llm_tokenizer_encode_multimodal`, the shim builds MNN
`PromptImagePart`/`PromptAudioPart` values from `MnnxLlmMediaPrompt`:

- image paths: `MNN::CV::imread(path, MNN::CV::IMREAD_COLOR)`;
- RGB8 pixels: a MNN Express `_Input({height, width, 3}, NHWC, uint8)` filled
  with the packed RGB bytes, converted with `MNN::CV::cvtColor(rgb,
  COLOR_RGB2BGR)`;
- encoded image bytes: `MNN::CV::imdecode(bytes, MNN::CV::IMREAD_COLOR)`;
- WAV paths: stored in `PromptAudioPart::file_path` so MNN loads and resamples
  them with its own audio configuration;
- PCM f32 samples: a MNN Express `_Input({samples}, NHWC)` waveform `VARP`
  filled with the finite samples.

Images must materialize to three-dimensional `(H, W, 3)` floats/bytes; image
load or shape failures map to `MNNX_ERROR_MEDIA_DECODE`. The shim then calls
MNN's virtual `Llm::tokenizer_encode(MultimodalPrompt, add_special_tokens)`.
Validation is limited to null pointers, lengths, integer overflow, dimension
bounds, and finite PCM samples; there is no marker scanning, key validation,
WAV parsing, or image decoding in Rust.

### 3.5 Config snapshot sync on `set_config` and `load`

`MnnxLlm` holds a shared `MnnxConfigSnapshot` containing the resolved
`std::shared_ptr<LlmConfig>` and a mutex alongside its
`MNN::Transformer::Llm*`. `mnnx_llm_set_config` calls `Llm::set_config(content)`
and returns `MNNX_ERROR_OPERATION_FAILED` when MNN returns false. On success it
parses the accepted JSON patch with MNN's `ujson`, merges it into the snapshot
(`config_.merge(patch)`), and refreshes `mllm_config_` from the snapshot's
`mllm` key when present. All `LlmConfig` getters, `Llm::capabilities()`, and
`Llm::reuse_kv()` lock the same snapshot mutex. As a result, `LlmConfig`
getters, `Llm::config()`, `Llm::capabilities()`, `Llm::reuse_kv()`, and config
dumps reflect patches made through `LlmOptions` or `Llm::set_config` without a
data race across handles. Handles returned by `Llm::config()` and
`LlmConfig::clone()` share the same snapshot; `LlmConfig::open` creates an
independent snapshot.

MNN's `Llm::load` merges `context_file` after patches have been applied. On a
successful load the shim calls `mnnx_internal_merge_context_file` on the
wrapper snapshot under the same mutex so the snapshot matches MNN's final
loaded configuration (`context_file` changes applied through `set_config` are
re-read in the same way).

### 3.6 LLM response output transport and KV reserve lifetime

MNN's `Llm::response` overloads write generated text through
`std::ostream*`. The shim adapts that stream with a custom
`CallbackStreamBuf : std::streambuf` so the same MNN call can deliver raw bytes
to an optional C callback (`MnnxLlmOutputCallback`), copy them into an owned
`MnnxLlmBuffer`, or both. MNN still owns template rendering, tokenization,
prompt-cache prefix matching/delta prefill on the chat-messages overload,
generation, and status; the shim only maps byte writes. The shim clears
`LlmContext::os` when the synchronous response returns because MNN retains the
stream pointer for later raw generation calls. `end_with == NULL` is passed
through unchanged: MNN's token/text/multimodal overloads default it to `"\n"`,
while the ChatMessages prompt-cache delta path keeps the prior
`LlmContext::end_with`. `""` suppresses MNN's trailing newline. A `false` callback
return stops later callback invocations but does not cancel MNN generation;
Rust catches callback panics inside the FFI trampoline and resumes the first
panic after the native call returns (Section 1.4).

`Llm::setKVCacheInfo` accepts an `int* reserve` pointer that MNN stores in
`KVMeta` until the next forward/sync. `mnnx_llm_set_kv_cache_info` copies the
caller's `(begin, count)` pairs into `MnnxLlm::kv_reserve` and passes that
stable pointer to MNN so a temporary Rust slice cannot dangle. This is a
pointer-lifetime adaptation only; the reserve semantics and validation remain
MNN's.

### 3.7 Prefix-cache snapshot writer, fast restore, and prefix-state reset

MNN's public prefix-cache API only reads or writes prefix files through
prefill responses and offers no generic method to dump the current KV /
linear-attention state or to clear its prefix bookkeeping. The shim reads MNN's
internal `Llm::mModule`, `StaticModule::getSession()`,
`CPUAttention::mKVCacheManager`, `CPULinearAttention::mStateCache`, and MNN's
own layout-inspection fields (`mHasLinearAttention`, `mHasSparseCache`,
`mPrefixCacheNums`, `mPrefixNeedsValue`) to map the loaded pipeline.

`mnnx_llm_save_prefix_cache_file` validates the supported layout (same
`inspectCacheLayout` rules as `setPrefixCacheFile`, including shared KV layer
exclusion and unsupported sparse/linear types), active prefix state, pending
edits, `ple_ngram`, and initialized disk-backed active KV managers (or linear
state tensors) before writing. It copies full-attention active KV bytes and
linear-attention state tensors into MNN's `<filename>_<layer>.k/.v` layout
under the manager's captured `prefix_cache_path`, writes `_sync.k`/`_sync.v`
markers containing a compact `mnnx-snapshot-v1` token/layout metadata line,
and removes stale value markers for stateless linear layers and extra layer
files. It never mutates live KV or `KVMeta`, so failures do not corrupt the
active session.

`mnnx_llm_load_prefix_cache_file` is the restore counterpart. It validates
sync markers and metadata when present (legacy empty markers written by MNN's
own prefix-write path are accepted without metadata checks), enforces token
count (limited by saved length for full attention; exact saved length for
linear attention), validates head/packing/flash layout, copies full-attention
layer files into MNN's captured tmp directory and maps them, restores linear
state tensors, installs manager fields including `mFlashAttentionUpperKv` (also
safely releasing old active managers, including the sticky
`mSaveShareKvPrefix` case), resets `KVMeta`/prefix bookkeeping and cached
prompt text, and seeds `LlmContext` history with `base_tokens`. Normal token
responses then continue from that prefix. Snapshot files under
`prefix_cache_path` are left unchanged; active KV uses separate copied files.
It returns `InvalidState` before modifying live state when the fast path is
unavailable (layout/quantization/`ple_ngram`/config problems, uninitialized
managers, missing captured tmp path, or active prefix mode) so callers may fall back to
MNN's `setPrefixCacheFile` protocol, and `OperationFailed` for missing,
corrupt, or layout/token-mismatched snapshot files. All failure paths clean up
staged temp files with RAII.

`mnnx_llm_prefix_cache_has_linear_attention` reuses MNN's cached layout
inspection and reports whether the supported layout includes linear attention
(shared KV layers excluded as MNN does). `mnnx_llm_reset_prefix_cache_state`
clears MNN's prefix mode/filename/call counters/file-exist flag, pending erase,
cached prompt text, and pending `KVMeta` prefix fields without touching KV.

All four helpers depend on the vendored MNN internal C++ layout and must be
rechecked on MNN upgrades.

Prefix-cache file naming/validation (`setPrefixCacheFile`) and prompt-cache
text sync/matching (`syncPromptCache`, `Llm::response(ChatMessages)`) are
direct MNN passthroughs; `mnnx` reuses MNN's prefix-cache file layout in the
Section 3.7 writer instead of defining a new KV format; the marker metadata is
ignored by MNN's own reader and validated only by mnnx.

## 4. Review Governance Checklist

Reviewers should be able to answer every question below from the diff and from
this document. A "no" requires a stated reason or a contract update first.

### 4.1 MNN ownership and behavior

- [ ] Does MNN already implement this behavior (algorithm, loader, merge,
      renderer, decoder, validator, or default)? If yes, does the change call
      MNN instead of reimplementing it?
- [ ] Are defaults and fallbacks coming from MNN? Do new builders use
      `Option<T>` or `has_*` flags so unset values are not emitted and no MNN
      default is copied into Rust?
- [ ] Does the change avoid inventing state machines, combined steps, or
      convenience loops that change MNN call ordering or semantics?
- [ ] Is policy that MNN owns (media markers, media decoding, WAV handling and
      resampling, reserved tags, chat-template context assembly, configuration
      merging) left in MNN?

### 4.2 Surface, safety, and ABI

- [ ] Is the change limited to allowed type mapping, ownership/lifetimes, error
      mapping, or ergonomic surface localization in the sense of Section 1?
- [ ] Are safe APIs free of raw pointers, with `Send`/`!Sync` and `&mut self`
      matching MNN ownership and mutation, and no new speculative unsafe impls?
- [ ] Is Rust-side validation limited to UB prevention (null pointers, lengths,
      integer ranges, finite floats, UTF-8/NUL paths, buffer bounds)?
- [ ] Do error translations preserve raw codes and exact `ErrorKind`
      classifications (Section 1.4), and does every new `extern "C"` entry
      validate arguments and contain C++ exceptions?

### 4.3 Extensions and binding glue

- [ ] Is this an explicit extension (MNN does not provide the behavior)? If so,
      is it necessary, implemented in the C shim using MNN types, and added to
      Section 3 as binding glue (and to this document first if it is
      new)?
- [ ] Does the change avoid a compatibility layer, deprecated alias, or second
      implementation of an MNN concept?
- [ ] Do `LlmCapabilities` and runtime capability checks come from MNN's
      config/runtime probe rather than compile-time features?
- [ ] Does option-patch serialization write only explicitly set keys, reject
      non-finite floats before native calls, and apply raw overrides after
      typed patches?

### 4.4 Coverage record and tests

- [ ] Does every newly bound MNN API have a row in the Coverage Matrix naming
      the exact shim function(s)/handle and Rust type/method names?
- [ ] Are newly exposed limitations or intentionally unbound MNN methods added
      to the matrix with a reason?
- [ ] Are option-builder keys limited to explicitly set fields and reflected in
      Section 2.4?
- [ ] On an MNN update, were MNN public headers diffed, the matrix updated, the
      shim and wrappers adjusted, and the deliberately unbound list rechecked?
- [ ] Are there unit tests for mapping/validation and model-gated tests for
      each affected MNN path, with clean skips when model/media environment
      variables are unset, empty, or missing?
