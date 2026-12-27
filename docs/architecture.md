# Architecture

**Date:** 2026-12-25

**Status:** Current implementation architecture for `mnnx`.

This document describes how MNN objects map to the C shim and Rust types, how
ownership, lifetimes, and concurrency are enforced, how errors and ABI buffers
behave, how the native build is configured, how LLM configuration patches and
workflows operate, and how the test suite is gated. The normative fidelity
rules and per-API coverage matrix are in
[`docs/fidelity-contract.md`](fidelity-contract.md).

## 1. Layering

```text
mnnx-bench (private workspace tool)
  └── mnnx (safe API, optional `llm` module)
        └── mnnx-sys (C ABI bindings, C++ shim, MNN CMake build/link)
              └── vendored or MNN_SRC MNN (static libMNN.a or MNN.lib; a separate
                  libllm is linked when MNN emits one with `llm`)
```

- `mnnx-bench` is an unpublished workspace binary crate that depends only on
  `mnnx`. It uses public APIs, forbids `unsafe`, and is never a dependency of
  the binding crates.
- `mnnx-sys` depends on no workspace crate. Its `build.rs` compiles MNN, the
  hand-written C++ shim, and runs `bindgen` over
  `mnnx-sys/csrc/mnnx_shim.h`.
- `mnnx-sys` exposes only generated `ffi` declarations from the shim headers;
  no raw MNN headers are exposed to downstream crates.
- `mnnx` depends on `mnnx-sys` and wraps FFI in safe Rust types. Raw FFI calls
  live in private `ffi` helpers; the only public modules are safe.
- The `llm` feature is additive and opt-in:
  `mnnx/llm -> mnnx-sys/llm -> {Rust mnnx::llm, native LLM build targets, LLM C shim}`.
  Core modules do not depend on `llm`; `llm` reuses core primitives such as
  `Backend`, `DType`, `DimensionType`, `Precision`, `Power`, `Memory`,
  `Error`, and `ErrorKind`.
- Examples (`ppocr`, `mnnx-cli`) use only public `mnnx` APIs, forbid
  `unsafe`, and keep orchestration in the example.

### Source layout

| Path | Role |
|---|---|
| `src/error.rs` | `Error`, `ErrorKind`, `Result`, status classification |
| `src/runtime.rs` | Cached `version()`, `capabilities()` probe |
| `src/backend.rs` | `Backend` mirroring `MNNForwardType` |
| `src/tensor.rs` | `DType`, `DimensionType`, `Shape`, `TensorInfo`, sealed `TensorElement` |
| `src/config/mod.rs` | `Precision`, `Power`, `Memory`, `SessionMode`, `SessionHint`, `InterpreterOptions` |
| `src/config/session.rs` | `PathMode`, `SchedulePath`, `SessionConfig`, private ABI preparation |
| `src/tensor_map.rs` | Private RAII `MappedRegion`/`MapType` mapping helper |
| `src/host_tensor.rs` | Owned `HostTensor`, `HostTensorView`, `HostTensorViewMut` |
| `src/interpreter.rs` | `Interpreter`, `InterpreterInner`, metadata helpers |
| `src/session/{mod,inputs,outputs,run,callback}.rs` | `Session`, `Inputs`/`InputRef`/`inputs!`, `Outputs`, `RunOptions`, callbacks/metrics |
| `src/llm/mod.rs` | Feature-gated public modules and re-exports |
| `src/llm/{token,var,config,options,sampler,media,tokenizer}.rs` | LLM support handles and patch builders |
| `src/llm/engine/{mod,llm,context}.rs` | `Llm`, `LlmCapabilities`, `LlmContext`, `LlmStatus`, `Stage` |
| `src/llm/patch.rs` | Private JSON writer only (never parses configuration) |
| `src/llm/ffi/mod.rs`, `src/llm/ffi/engine.rs` | Private LLM C ABI wrappers and owned buffer guards |
| `mnnx-sys/csrc/mnnx_core_abi.h` | Core C ABI declarations and ownership/status docs |
| `mnnx-sys/csrc/mnnx_core_internal.hpp`, `mnnx_core_shim.cpp`, `mnnx_tensor_shim.cpp` | Core opaque handles and shim implementation |
| `mnnx-sys/csrc/mnnx_llm_abi.h` | LLM C ABI declarations (`MNNX_LLM`) |
| `mnnx-sys/csrc/mnnx_llm_internal.hpp` | LLM opaque handles, buffer helpers, glue declarations |
| `mnnx-sys/csrc/mnnx_llm_{config,tokenizer,media,engine,var}.cpp` | LLM config, tokenizer, media, engine, and `Var` shims |
| `mnnx-sys/build.rs` | MNN CMake build, bindgen, shim compilation, link policy |
| `mnnx-bench/Cargo.toml`, `mnnx-bench/src/{main,cli,inputs,outputs,stats,textio}.rs` | Private benchmark and numerical comparison tool built on public `mnnx` APIs |

## 2. Object Mapping

### 2.1 Core MNN objects

| MNN object | C shim handle / ABI | Rust type | Notes |
|---|---|---|---|
| `MNN::Interpreter*` | Opaque `MnnxInterpreter` containing `Interpreter*`, a `std::mutex`, and a map of owned `MnnxSession` wrappers | `Interpreter` (`Arc<InterpreterInner>`, `Clone + Send + Sync`) | All interpreter/session shim calls lock `interpreter->mutex`. `Drop` destroys the interpreter after releasing any remaining sessions. |
| `MNN::Session*` | Opaque `MnnxSession` containing owner interpreter, MNN `Session*`, pipeline count, and per-session `MnnxTensor` cache | `Session` (`Send + !Sync`) | Created by `Interpreter::create_session`/`create_multipath_session`; keeps the interpreter alive with an `Arc` clone. Input/output names are cached at creation in MNN map order. |
| `MNN::Tensor*` (owned host) | Opaque `MnnxTensor` with `owned = true` | `HostTensor`, mapped by `HostTensorView`/`HostTensorViewMut` | `HostTensor` owns a tensor created by `Tensor::create` and zero-initializes it through a write mapping. |
| `MNN::Tensor*` (session input/output) | Borrowed `MnnxTensor` cached per session (`owned = false`, `owner_session` set) | Not directly public; `Session` metadata methods and `Outputs` map them | The session owns the wrapper; `mnnx_tensor_destroy` is a no-op on borrowed wrappers. Session mapping always requests a linear layout. |
| `MNN::ScheduleConfig` / `MNN::BackendConfig` | Flagged `MnnxSessionOptions`, `MnnxSchedulePath`, string arrays | `SessionConfig`, `SchedulePath`, `PathMode`, `Backend`, `Precision`, `Power`, `Memory` | Zero-initialized options leave every MNN default intact; `has_*` flags emit only set fields. |
| `MNN::Interpreter::SessionMode` / `HintMode` | Scalar `int32_t` setters | `SessionMode` (0..=17), `SessionHint` (0..=17), `InterpreterOptions` | Modes and hints are applied in insertion order. |
| `halide_type_t` | `MnnxDType { code, bits, lanes }` | `DType` | Single-lane scalar types map to `Bool`, `Int8`..`UInt64`, `Float16`, `Float32`, `Float64`, `BFloat16`, `Handle`; vectors are rejected. |
| `Tensor::DimensionType` | `MnnxDimensionType` (`0..=2`) | `DimensionType` (`Nhwc`, `Nchw`, `Nc4hw4`) | `Nc4hw4` is accepted for session tensors and materialized linearly as `Nchw`; host tensors reject it. |
| Tensor shape | `mnnx_tensor_rank` + `mnnx_tensor_shape` | `Shape` (`dims`, `rank`, `is_empty`, `is_dynamic`, `element_count`) | Non-positive dimensions are dynamic; `element_count()` returns `None` for dynamic or overflowing shapes. |
| Tensor metadata | `mnnx_tensor_layout`/`dtype`/`rank`/`shape`/`byte_size` | `TensorInfo` | `byte_size` wraps MNN `Tensor::usize()`; session mapping validates physical bytes are not smaller than logical mapped bytes. |
| `RuntimeStatus` / executor | `mnnx_capabilities` uses `ExecutorScope::Current()` and `getCurrentRuntimeStatus` | `runtime::capabilities() -> Capabilities { fp16, dot_product, low_power }` | No executor object is exposed; the probe reports MNN errors instead of defaults. |
| `MNNForwardType` | `MnnxBackend` values and `int32_t` session option fields | `Backend` (`Cpu=0`, `Metal=1`, `Cuda=2`, `OpenCl=3`, `Auto=4`, `Nn=5`, `OpenGl=6`, `Vulkan=7`, `Hexagon=10`, `CpuExtension=13`, `Musa=15`, `Qnn=16`) | `Backend::name()` returns lowercase MNN names; LLM config uses a separate mapping (Section 6). No availability filtering in Rust. |

### 2.2 LLM objects

| MNN object | C shim handle / ABI | Rust type | Notes |
|---|---|---|---|
| `MNN::Transformer::Llm*` + resolved `shared_ptr<LlmConfig>` + loaded flag | Opaque `MnnxLlm` | `Llm` (`Send + !Sync`) | Thin ownership wrapper; no sequence state, counters, sampler, or config parser. |
| `std::shared_ptr<LlmConfig>` snapshot | Opaque `MnnxLlmConfig` owning a `shared_ptr<LlmConfig>` | `LlmConfig` (`Clone + Send + !Sync`) | `open` creates an independent snapshot; `Llm::config()` shares the engine snapshot via `mnnx_llm_config_clone`; `Clone` shares through `mnnx_llm_config_retain`. |
| `MNN::Transformer::Tokenizer*` + optional stored system prompt | Opaque `MnnxTokenizer` | `Tokenizer` (`Send + !Sync`) | Owns a tokenizer created from a raw file or via model config; `system_prompt()` is cached at construction. |
| `MNN::Express::VARP` | Opaque `MnnxVar` holding `Express::VARP` | `Var` (`Clone + Send + !Sync`) | `Llm::forward` returns logits; `Var::clone` shares the `VARP`. |
| `MNN::Transformer::LlmContext` | `MnnxLlmContext` scalar snapshot + token buffer functions | `LlmContext` (public fields), `LlmStatus`, `Stage` | Scalar fields and token vectors are copied under MNN's context mutex; `current_token < 0` maps to `None`. |
| Config capability flags | `MnnxLlmCapabilities { vision, audio, talker }` | `LlmCapabilities` | Derived from the loaded model's config snapshot (`is_visual`, `is_audio`, `has_talker`), not the `llm` feature. |
| `MultimodalPrompt` / `PromptImagePart` / `PromptAudioPart` | `MnnxLlmMediaPrompt`, `MnnxLlmMediaInput`, `MnnxLlmMediaKind` | `MediaPrompt`, `ImageInput`, `AudioInput` | Rust constructs validated descriptors; the shim materializes MNN prompt parts (Section 7.4). |
| Chat message list | `MnnxChatMessage` (`role`, `content`) | `ChatMessage` | `ChatMessage::json` creates the `"json"` role pair. |
| Sampler configuration keys | `mnnx_llm_set_config` with typed JSON patches | `SamplerConfig` (builder only) | MNN's sampler is owned by `Llm` and invoked via `Llm::sample`; no standalone sampler object or algorithm exists in Rust. |
| Token identifiers | `int32_t` token arrays / buffers | `TokenId(i32)` | Constructed only for non-negative values; MNN negative sentinels map to `None`/errors. |

## 3. Ownership, Lifetimes, and Concurrency

### 3.1 Shim synchronization and lifetime rules

- `MnnxInterpreter` owns a mutex that serializes session creation, release,
  execution, resize, input/output lookup, metadata, stats, backends, wait, and
  model/cache updates. Every shim entry looks up the passed `MnnxSession*` by
  identity in the interpreter's session map before dereferencing it, so a
  wrong-interpreter or released session returns `MNNX_ERROR_INVALID_STATE` or
  `MNNX_ERROR_INVALID_ARGUMENT`.
- `InterpreterInner::drop` calls `mnnx_interpreter_destroy`, which first
  releases any sessions still tracked by the shim. Every `Session` holds an
  `Arc` clone of `InterpreterInner`, so the native interpreter outlives all
  sessions created from it.
- A session's borrowed tensor wrappers stay valid while the session lives.
  `HostTensor::drop` and `Session::drop` release their own handles; borrowed
  wrappers are never destroyed by Rust.
- `MnnxLlm`, `MnnxLlmConfig`, `MnnxTokenizer`, and `MnnxVar` are single-owner
  handles. Cloning `Var` or `LlmConfig` creates another shim handle sharing
  the same MNN `VARP`/`shared_ptr<LlmConfig>`; each handle is destroyed once.
- `mnnx_llm_context` and the token-vector read functions copy MNN's
  `LlmContext` fields under `context->mutex`. Other LLM calls are not
  synchronized by the shim; Rust enforces exclusive access with `&mut self` and
  `!Sync`.
- Operator callbacks are invoked synchronously on the session's thread while
  the shim holds the interpreter mutex. Panics are contained in the Rust
  trampoline (never unwind into C++), and the first panic is resumed after the
  native call returns.

### 3.2 Public type contracts

| Type | Traits | Mutation / ownership | Drop / lifetime behavior |
|---|---|---|---|
| `Interpreter` | `Clone + Send + Sync` | Shared native interpreter; methods take `&self` | Last `Interpreter`/`Session` clone drops `InterpreterInner` and destroys MNN interpreter |
| `Session` | `Send + !Sync` | Unique native session; `run*`, `resize*`, `wait` take `&mut self`; metadata/stats `&self` | Releases native session; keeps interpreter alive |
| `HostTensor` | `Send + !Sync` | Unique owned host tensor; `copy_from_slice`/`map_write` take `&mut self`; `copy_to_vec`/`map_read` take `&self` | Calls `mnnx_tensor_destroy` |
| `HostTensorView<'a>` | Borrows `&'a HostTensor` | Immutable mapped view | Unmaps on drop; cannot outlive tensor borrow |
| `HostTensorViewMut<'a>` | Borrows `&'a mut HostTensor` | Exclusive mapped view | Unmaps on drop |
| `Outputs<'s>` | `!Send`, borrows `&'s Session` | Eager read mappings for selected outputs | Unmaps all regions on drop; a subsequent `&mut Session` call requires the borrow to end |
| `Inputs<'a>`, `InputRef<'a>` | Borrow caller slices for `'a` | Built positionally or by name; `Inputs` entries are copied only during a run | No ownership of input data |
| `RunOptions`, `Shape`, `TensorInfo`, `InterpreterOptions`, `SessionConfig`, `SchedulePath`, `Error`, `ErrorKind`, `OperatorInfo`, `SessionStats`, enums | `Clone`/`Copy` and `Send + Sync` as appropriate | Owned value types | None |
| `Llm` | `Send + !Sync` | Unique engine handle; mutating methods take `&mut self` | Destroys MNN `Llm` on drop |
| `Tokenizer` | `Send + !Sync` | Unique tokenizer; `encode`, `decode*`, `is_stop`, `is_special`, `set_chat_template*` take `&mut self`; queries/template rendering take `&self` | Destroys MNN tokenizer on drop |
| `LlmConfig` | `Clone + Send + !Sync` | Read-only snapshot; all getters take `&self` | Clones share one snapshot; each handle releases once |
| `Var` | `Clone + Send + !Sync` | Shared `VARP`; `read_f32`/`to_f32_vec` take `&mut self`; metadata takes `&self` | Each handle releases once; `VARP` lives while any clone/handle exists |
| `ImageInput`, `AudioInput`, `MediaPrompt`, `ChatMessage`, `SamplerConfig`, `MediaRuntimeOptions`, `LlmOptions` | `Clone + Send + Sync` | Owned data and builders | None |
| `LlmContext`, `LlmCapabilities`, `Stage`, `LlmStatus`, `TokenId` | Value types (`LlmCapabilities`/`Stage`/`LlmStatus`/`TokenId` `Copy`; `LlmContext` `Clone`) | Public fields where documented | None |

`HostTensorView`/`HostTensorViewMut` contain a mapped pointer and cannot be
sent across threads. Negative trait guarantees are covered by `compile_fail`
doctests on `HostTensor` (`!Sync`), `Session` (`!Sync`), `Outputs` (`!Send`),
`Llm` (`!Sync`), `Tokenizer` (`!Sync`), `LlmConfig` (`!Sync`), and `Var`
(`!Sync`). `tests/traits.rs` asserts the positive `Send`/`Sync`/`Clone`/`Copy`
contracts for the public types.

## 4. Errors, Status Codes, and Buffers

### 4.1 Shim status mapping

Every fallible shim entry returns `MnnxStatus` (`int32_t`) or writes it through
a status out-parameter for handle-creating functions.

| Raw code | `MnnxStatus` | `ErrorKind` |
|---|---|---|
| `0` | `MNNX_OK` | Success (`Ok`) |
| `-1` | `MNNX_ERROR_INVALID_ARGUMENT` | `InvalidArgument` |
| `-2` | `MNNX_ERROR_NULL_POINTER` | `Internal` |
| `-3` | `MNNX_ERROR_INTERNAL` | `Internal` |
| `-4` | `MNNX_ERROR_OPERATION_FAILED` | `OperationFailed` |
| `-5` | `MNNX_ERROR_UNSUPPORTED` | `Unsupported` |
| `-6` | `MNNX_ERROR_MEDIA_DECODE` | `InvalidArgument` |
| `-7` | `MNNX_ERROR_INVALID_STATE` | `InvalidState` |

### 4.2 Positive MNN `ErrorCode` mapping

Core shim entries that call MNN functions returning `MNN::ErrorCode` pass the
positive code through unchanged (`raw_mnn_status`; `0` becomes `MnnxStatus` 0).
`Error::from_code` classifies known MNN codes as follows; unknown positive or
negative codes map to `ErrorKind::Unknown`:

| MNN code | MNN `ErrorCode` | `ErrorKind` |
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

`Error` stores both the classified `kind` and the unmodified `raw_code`:

- `Error::kind() -> ErrorKind` returns the classification.
- `Error::raw_code() -> i32` returns the raw shim status or MNN code.
- `Display` formats `"<kind> (code <raw_code>)"`; `Error` implements
  `std::error::Error`.
- Rust-side validation errors use `-1` (`InvalidArgument`); metadata strings
  that are not valid UTF-8 map to `-4` (`OperationFailed`); unsupported
  dtype/layout/rank/backend values map to `-5` (`Unsupported`).
- `ErrorKind` is `#[non_exhaustive]`. Errors carry no message string or
  operation context; callers and examples attach context around the failing
  operation.

LLM shim entries do not return positive MNN `ErrorCode` values directly.
They return shim codes: null pointers `-2`, invalid values/ranges `-1`, calls
requiring loaded state before load `-7`, media decode/read failures `-6`,
MNN boolean-API failures `-4`, and exception containment/allocation failures
`-3`. In Rust these classify as `Internal`, `InvalidArgument`, `InvalidState`,
and `OperationFailed` respectively, with raw codes preserved.

### 4.3 Buffer and string conventions

- **Two-call core copy.** Core string/byte queries use
  `(buffer, capacity, out_len/out_size)`. Passing `buffer == NULL` and
  `capacity == 0` returns the required size (strings include the terminating
  NUL). If the buffer is too small, the required size is written and
  `MNNX_ERROR_INVALID_ARGUMENT` is returned. Rust's `read_string`/`read_bytes`
  perform the size query, allocate, copy, and strip the string terminator.
- **Owned LLM buffers.** `MnnxLlmBuffer { data, size }` and
  `MnnxTokenBuffer { data, size }` are caller-provided value structs filled by
  output functions. On success `data` is non-NULL even for zero size; byte
  buffers are NUL-terminated at `data[size]` (terminator not counted in
  `size`). Release with `mnnx_llm_buffer_free`/`mnnx_token_buffer_free`, which
  accept NULL and zero the struct. Rust wraps them in RAII `LlmBuffer` and
  `TokenBuffer` guards that always free on drop.
- **LLM handle creation.** `mnnx_llm_create`, `mnnx_llm_config_create`,
  `mnnx_llm_config_clone`, `mnnx_llm_config_retain`, `mnnx_tokenizer_create`,
  and `mnnx_tokenizer_create_from_model` return a handle or NULL and write the
  status through a non-NULL `MnnxStatus*`. Destroy/free entries accept NULL as
  a no-op.
- **LLM string inputs.** String arguments are NUL-terminated UTF-8 byte
  strings forwarded from Rust; the shim checks non-null pointers and, where
  applicable, non-empty paths/length limits. Rust rejects interior NULs (and
  non-UTF-8 paths on non-Unix) before the native call.

## 5. FFI and Build Policy

### 5.1 ABI split

- `mnnx-sys/csrc/mnnx_shim.h` includes `mnnx_core_abi.h` and includes
  `mnnx_llm_abi.h` when compiled with `-DMNNX_LLM` (the Cargo `llm` feature).
- `build.rs` runs `bindgen` on `mnnx_shim.h` with C++17 mode, the `csrc` include
  path, and `-DMNNX_LLM` under the `llm` feature. Bindings allowlist `Mnnx.*`
  types, `mnnx_.*` functions, and `MNNX_.*` constants, with
  `prepend_enum_name(false)`, derived `Default`/`Debug`, and layout tests.
  `mnnx-sys/src/ffi.rs` includes the generated file and applies lint allowances
  for generated code. Never hand-edit generated bindings.
- Core ABI handles are `MnnxInterpreter`, `MnnxSession`, and `MnnxTensor`
  (`mnnx_core_abi.h`). Core implementation is split across
  `mnnx_core_shim.cpp` (interpreter, session, callbacks, metadata) and
  `mnnx_tensor_shim.cpp` (host tensor lifecycle, metadata, map/unmap).
- LLM ABI handles are `MnnxLlm`, `MnnxLlmConfig`, `MnnxTokenizer`, and
  `MnnxVar` (`mnnx_llm_abi.h`). Implementation is split across
  `mnnx_llm_config.cpp`, `mnnx_llm_tokenizer.cpp`, `mnnx_llm_media.cpp`,
  `mnnx_llm_engine.cpp`, and `mnnx_llm_var.cpp`; shared handle helpers live in
  `mnnx_llm_internal.hpp`.
- Every `extern "C"` entry validates pointers/values and catches C++
  exceptions; no exception crosses the ABI. `unsafe_op_in_unsafe_fn = "deny"`
  applies to Rust, and every Rust `unsafe` block carries a `SAFETY:` comment.

### 5.2 Build and link policy

`mnnx-sys/build.rs` builds static MNN with CMake:

- **Core options:** `MNN_BUILD_SHARED_LIBS=OFF`, `MNN_SEP_BUILD=OFF`,
  `MNN_BUILD_CONVERTER=OFF`, `MNN_BUILD_TOOLS=OFF`, `MNN_BUILD_DEMO=OFF`,
  `MNN_BUILD_TEST=OFF`, `MNN_BUILD_OPENCV=OFF`, `MNN_BUILD_AUDIO=OFF`,
  `MNN_BUILD_LLM=OFF`, `MNN_BUILD_LLM_OMNI=OFF`, `MNN_PORTABLE_BUILD=ON`,
  `MNN_USE_SYSTEM_LIB=OFF`, `CMAKE_BUILD_TYPE=Release`.
- **Additional `llm` options:** `MNN_BUILD_LLM=ON`, `MNN_BUILD_LLM_OMNI=ON`,
  `MNN_LLM_BUILD_DEMO=OFF`, `MNN_LLM_BUILD_TEST=OFF`, `BUILD_MLS=OFF`,
  `LLM_SUPPORT_HTTP_RESOURCE=OFF`, `MNN_LOW_MEMORY=ON`,
  `MNN_SUPPORT_TRANSFORMER_FUSE=ON`. MNN's CMake force-enables its OpenCV,
  audio, and image-codec targets when `MNN_BUILD_LLM_OMNI=ON`, overriding the
  core `OFF` values for Omni media support.
- **MNN source:** `MNN_SRC` if set and non-empty (relative paths resolve under
  `mnnx-sys`), otherwise `mnnx-sys/vendor/MNN`. The directory must contain
  `CMakeLists.txt`.
- **Cross-compilation:** `MNN_CMAKE_TOOLCHAIN_FILE` is passed to CMake as
  `CMAKE_TOOLCHAIN_FILE` and is required when `TARGET` differs from `HOST`;
  CMake otherwise fails fast instead of compiling host MNN.
- **Build cache:** The build directory is keyed by an FNV hash of the source
  path, feature state, and any explicit toolchain-related environment
  (`CC`, `CXX`, `CFLAGS`, `CXXFLAGS`, `CMAKE`, `MNN_CMAKE_TOOLCHAIN_FILE`); a
  fingerprint of source files, options, and the toolchain file in
  `MNN_SOURCE_PATHS` (`CMakeLists.txt`, `cmake`, `include`, `source`, `express`,
  `tools`, `transformers`, `schema`, `codegen`, `3rd_party`) avoids rebuilding
  when unchanged and a static MNN library exists. `CMAKE` overrides the CMake
  executable; `NUM_JOBS` sets `--parallel`; MSVC builds pass `--config Release`.
  Static libraries are located as `libMNN.a`, `Release/libMNN.a`, `MNN.lib`,
  or `Release/MNN.lib`.
- **Shim compilation:** `cc` compiles the shim as C++17 static library
  `mnnx_shim` with `csrc` and MNN `include`. With `llm`, it also includes
  existing MNN paths (`transformers/llm/engine/include`,
  `transformers/llm/engine/src`, `tools/cv/include`, `tools/audio/include`,
  `3rd_party`, `source`, `express`, `schema/current`, `codegen`) and compiles
  the fixed LLM shim source list. LLM headers/sources are excluded otherwise.
  A missing listed LLM source fails compilation instead of being skipped.
- **Linking:** With `MNN_SEP_BUILD=OFF`, MNN folds its LLM objects into the
  MNN static library. If MNN emits a separate static LLM library
  (`libllm.a`/`llm.lib`), it is linked first, then MNN. Adds `pthread`, `dl`,
  `m` on Linux and `log`, `m`, `dl` on Android. No `-march=native` is injected
  and no upstream MNN source is patched.

## 6. Option Patch Keys

### 6.1 Core options

`SessionConfig` and `InterpreterOptions` are `Option`/list based; the shim
starts from default-constructed MNN `ScheduleConfig`/`BackendConfig` and only
overwrites set fields. `SessionConfig` thread counts are validated as
`1..=i32::MAX`; NUL bytes in tensor/path names are rejected before FFI. An
empty `save_tensors` list is not emitted; a set `schedule_path` is emitted even
with empty input/output lists. `InterpreterOptions` applies modes, then hints,
then cache file, then external file, each in the caller's order.

`Backend::name()` values (core configuration names):

| `Backend` | `name()` | `Backend` | `name()` |
|---|---|---|---|
| `Cpu` | `cpu` | `Hexagon` | `hexagon` |
| `Auto` | `auto` | `CpuExtension` | `cpu_extension` |
| `Metal` | `metal` | `Musa` | `musa` |
| `Cuda` | `cuda` | `Qnn` | `qnn` |
| `OpenCl` | `opencl` | `Nn` | `nn` |
| `OpenGl` | `opengl` | `Vulkan` | `vulkan` |

### 6.2 LLM options and sampler patches

`LlmOptions`, `MediaRuntimeOptions`, and `SamplerConfig` serialize only fields
explicitly set by the caller into JSON objects. `LlmOptions::prepare()` emits
one typed object when at least one typed field/sampler key is set, then each
raw `config_json` override in insertion order. Typed keys are written in fixed
insertion order: `backend_type`, `thread_num`, `precision`, `power`, `memory`,
`reuse_kv`, `prompt_cache`, `kvcache_mmap`, `prefix_cache_path`, `tmp_path`,
`attention_mode`, `mllm` (when `media_runtime` was set), then sampler keys.
Non-finite floats fail preparation with `ErrorKind::InvalidArgument` (raw `-1`)
before any native call; thread counts outside `i32` fail the same way.

| Rust field / setter | JSON key | Value / notes |
|---|---|---|
| `LlmOptions::backend`, `MediaRuntimeOptions::backend` | `backend_type` | `Backend::name()`, except `Backend::Nn -> "npu"` and `Backend::CpuExtension -> "cpu"` |
| `LlmOptions::threads`, `MediaRuntimeOptions::threads` | `thread_num` | integer (`usize` must fit `i32`) |
| `LlmOptions::precision`, `MediaRuntimeOptions::precision` | `precision` | `normal`, `high`, `low`, `low_bf16` |
| `LlmOptions::power`, `MediaRuntimeOptions::power` | `power` | `normal`, `high`, `low` |
| `LlmOptions::memory`, `MediaRuntimeOptions::memory` | `memory` | `normal`, `high`, `low` |
| `LlmOptions::reuse_kv` | `reuse_kv` | boolean; MNN decides how KV state is kept across calls |
| `LlmOptions::prompt_cache` | `prompt_cache` | boolean; enables MNN prompt-cache prefix matching for `response_messages` |
| `LlmOptions::kvcache_mmap` | `kvcache_mmap` | boolean; MNN requires it for `setPrefixCacheFile` and disk-backed snapshot/prefix KV |
| `LlmOptions::prefix_cache_path` | `prefix_cache_path` | string; caller-owned directory for MNN prefix cache files |
| `LlmOptions::tmp_path` | `tmp_path` | string; caller-selected MNN temporary cache directory |
| `LlmOptions::attention_mode` | `attention_mode` | `i32`; MNN owns bit encoding and reuse adjustment |
| `LlmOptions::media_runtime` | `mllm` | nested object with the keys above; explicitly set even when empty (`"mllm":{}`) |
| `LlmOptions::sampler` | top-level sampler keys | flattened into the typed object; empty `SamplerConfig` adds no keys |
| `LlmOptions::config_json` | raw JSON strings | appended after the typed object in insertion order, untouched |

| `SamplerConfig` setter / helper | JSON key | Notes |
|---|---|---|
| `with_sampler_type`, `greedy` | `sampler_type` | `greedy()` writes `"greedy"` |
| `with_mixed_samplers` | `mixed_samplers` | string array; an explicitly set empty list emits `[]` |
| `with_temperature` | `temperature` | finite `f32` |
| `with_top_k` | `top_k` | `i32` |
| `with_top_p` | `top_p` | finite `f32` |
| `with_min_p` | `min_p` | finite `f32` |
| `with_tfs_z` | `tfs_z` | finite `f32` |
| `with_typical` | `typical` | finite `f32` |
| `with_repetition_penalty` | `repetition_penalty` | finite `f32` |
| `with_presence_penalty` | `presence_penalty` | finite `f32` |
| `with_frequency_penalty` | `frequency_penalty` | finite `f32` |
| `with_penalty_window` | `penalty_window` | `i32` |
| `with_ngram` | `n_gram` | `i32` |
| `with_ngram_factor` | `ngram_factor` | finite `f32` |
| `with_penalty_sampler` | `penalty_sampler` | string |
| `with_logit_bias` | `logit_bias` | object keyed by decimal token ID; `BTreeMap` sorts numeric keys; setting a token again keeps the later bias |
| `with_banned_token` | `banned_tokens` | `i32` array in insertion order |
| `with_max_new_tokens` | `max_new_tokens` | `i32` |
| `with_max_all_tokens` | `max_all_tokens` | `i32` |

The JSON writer preserves insertion order and escapes strings. It never parses
configuration; MNN's `set_config` applies every patch and owns aliases and
fallbacks (for example `top_k`/`topK`).

## 7. LLM Workflow

### 7.1 Config loading and snapshots

`mnnx_llm_config_create` and `mnnx_llm_create` resolve paths through
`mnnx_internal_load_llm_config` (Section 3.1 of the fidelity contract): an
existing directory resolves to `<dir>/config.json`; MNN's `tryOpenLlmFile`
handles packaged resources; otherwise the path must exist as a file and is
loaded with `LlmConfig(path)`. For filesystem configs without a package
resource, the shim mirrors `Llm::load` by reading `context_file()` and merging
its JSON into `jinja.context` with MNN's `ujson`, then refreshing
`mllm_config_`. The config must be a JSON object.

`LlmConfig::open(path)` creates an independent snapshot handle.
`Llm::config()` returns a handle sharing the loaded `Llm`'s snapshot.
`LlmConfig::clone()` retains a shared snapshot with
`mnnx_llm_config_retain`.

### 7.2 Opening an `Llm`

`Llm::open(path, &options)`:

1. Converts the path and prepares `LlmOptions` patches in Rust (option
   validation happens before any native call).
2. Calls `mnnx_llm_create`, which loads the config snapshot, creates MNN's
   concrete LLM with `createLLM(resolved_path)`, and wraps the `Llm*`,
   snapshot, and loaded flag in `MnnxLlm`.
3. Applies each prepared patch (typed object first, then raw overrides) via
   `mnnx_llm_set_config`, which calls MNN's `Llm::set_config` and merges the
   accepted JSON into the wrapper snapshot with MNN's `ujson`.
4. Calls `mnnx_llm_load` (`Llm::load`); the loaded flag is set from MNN's
   return value.
5. On any patch or load failure, destroys the native handle before returning
   the error.

Before `load` succeeds, configuration/dump/capability/`reuse_kv` and cache
getter calls work against the snapshot, while runtime calls (`reset`,
`generate_init`, `forward`, `sample`, `generate`, `response_*`,
`sync_prompt_cache`, `set_prefix_cache_file`, `reset_prefix_cache_state`,
`save_prefix_cache_file`, `load_prefix_cache_file`,
`prefix_cache_has_linear_attention`, tokenizer encode/decode, template
rendering, context and history, `erase_history`, `set_kv_cache_info`,
`switch_mode`) return `InvalidState` from the shim. Cache paths
(`prefix_cache_path`, `tmp_path`, `kvcache_mmap`) are configuration captured by
MNN during `load`, so set them through `LlmOptions` before opening.

### 7.3 Generation and sampling

`Llm` exposes MNN's raw steps without combining them:

- `reset()` → MNN `reset`.
- `generate_init(end_with: Option<&str>)` → MNN `generate_init(nullptr, end_with)`;
  `None` passes NULL.
- `forward(&[TokenId], is_prefill)` → MNN `forward(vector<int>, bool)`; returns
  logits in `Var`. Token slices must be non-empty; negative or out-of-vocabulary
  IDs fail with `InvalidArgument`.
- `sample(&Var)` → samples the full logits tensor (calls MNN with offset/size
  `0/0`).
- `sample_range(&Var, offset: usize, size: usize)` converts to `i32` (values
  above `i32::MAX` fail `InvalidArgument`) and forwards to `mnnx_llm_sample`.
  The shim validates that the `Var` is a float32 scalar, rejects negative or
  out-of-bounds `offset`/`size` (`offset > element_count`,
  `size > element_count`, or `offset + size > element_count`), then forwards
  the values to MNN. MNN's own `offset && size` condition samples the full
  tensor when either value is zero.
  A negative MNN token result becomes `OperationFailed`; Rust validates the
  returned token into `TokenId`.
- `generate(&[TokenId], Option<usize>)` → MNN `generate(vector<int>, max_new_tokens)`;
  `None` maps to MNN's `-1` default; `Some` must fit `i32`; empty input,
  negative IDs, and out-of-vocabulary IDs are rejected; MNN error statuses
  return `OperationFailed`.
- `is_stop(TokenId)` / `stoped()`, `tokenizer_encode(text, add_special_tokens)`,
  `tokenizer_encode_multimodal(&MediaPrompt, add_special_tokens)`,
  `tokenizer_decode(TokenId)` (raw bytes), `has_chat_template`,
  `apply_chat_template(user_content)`,
  `apply_chat_template_messages(&[ChatMessage])`.
- Context/history: `context()` returns scalar snapshot fields under MNN's
  context mutex; `history_tokens()`/`output_tokens()` copy the vectors under
  the same mutex; `current_history()`, `erase_history(begin, end)` (shim
  requires `begin <= end`), `set_kv_cache_info(add, remove, Option<&[i32]>)`
  (reserve `(begin, count)` pairs copied into stable shim storage for MNN's
  `KVMeta` lifetime), `switch_mode(Stage)` (`Prefill=0`, `Decode=1`).
- Response/cache: `response_tokens`, `response_text`, `response_messages`, and
  `response_multimodal` (each plus a `*_with_callback` streaming variant)
  forward MNN's `Llm::response` overloads. MNN owns template application where
  applicable, history rollback, generation, and terminal status.
  `response_messages` is the overload that uses MNN's prompt-cache prefix
  matching, delta prefill, and edited-history reuse; the other overloads call
  MNN's token response path and do not take that prefix-cache branch.
  `end_with == None` passes NULL: MNN's token/text/multimodal overloads default
  it to `"\n"`, while the `response_messages` prompt-cache delta path keeps the
  previous `LlmContext::end_with`; `Some("")` suppresses it. Buffered calls copy
  raw bytes; callback calls receive raw MNN write chunks (UTF-8 can be split)
  and contain panics in the FFI trampoline, resuming the first panic after MNN
  returns.
- `sync_prompt_cache(&[ChatMessage])` forwards MNN's prompt-cache text sync for
  post-processed assistant replies. `set_prefix_cache_file(filename, flag)`
  forwards MNN's disk prefix-cache selection and returns MNN's bool result
  (false when `kvcache_mmap` is off or the layout is unsupported; not an
  error). MNN requires `kvcache_mmap=true` and manages file naming under
  `prefix_cache_path`; the caller chooses directory/filenames and owns disk
  lifecycle. Callers must follow MNN's prefix-cache sequence: a prefill-only
  response (`max_new_tokens == Some(0)`) for the cached base prefix before
  suffix responses.
- `save_prefix_cache_file(filename)` (Section 3.7 binding glue) validates active
  disk-backed KV/state and writes MNN's live full-attention KV /
  linear-attention state into that same prefix-cache file layout with sync
  markers carrying `mnnx-snapshot-v1` token/layout metadata;
  `load_prefix_cache_file(filename, base_tokens)` validates markers/layout/token
  metadata, restores that state into active KV under MNN's captured temp path
  (including flash-attention layout fields), clears cached prompt-prefix state,
  and seeds history with `base_tokens`, returning `InvalidState` when the fast
  path is unavailable so callers can fall back to `set_prefix_cache_file` and
  `OperationFailed` for corrupt/mismatched snapshots. `prefix_cache_has_linear_attention()`
  reuses MNN's layout inspection (shared KV layers supported) and reports
  whether the layout contains linear attention layers. Linear state can only be
  restored at its exact saved token length; full-attention snapshots allow
  shorter prefix restores. `reset_prefix_cache_state()` clears MNN prefix
  bookkeeping without touching live KV.
- Multi-turn and branching: `response_messages` with `prompt_cache=true` lets
  MNN reuse the unchanged conversation prefix across turns. Callers can edit
  the message list and call `erase_history(begin, end)` to return to an earlier
  token boundary for an in-memory branch; MNN's prompt-cache handling owns the
  resulting reuse/replay policy. Disk snapshot capture/restore remains
  caller-driven through `save_prefix_cache_file` and `set_prefix_cache_file`.
- `capabilities()` returns `is_visual`/`is_audio`/`has_talker` from the config
  snapshot; `config()` shares the snapshot; `dump_config()`/`set_config()`
  operate on MNN's config; `reuse_kv()` and the cache getters
  (`prompt_cache`, `kvcache_mmap`, `prefix_cache_path`, `tmp_path`,
  `attention_mode`) read the snapshot.

`LlmStatus` maps MNN values `-1..=5` to `NotLoaded`, `Running`,
`NormalFinished`, `MaxTokensFinished`, `UserCancel`, `InternalError`,
`Timeout`. Unknown status values and negative lengths/times are rejected as
internal errors (`-3`); `current_token < 0` becomes `None`.

### 7.4 Standalone tokenizer and media

`Tokenizer::open(path)` creates MNN's tokenizer from a raw tokenizer file
(embedded templates preserved; empty system prompt). `Tokenizer::open_model(path)`
loads an MNN config snapshot, resolves the configured tokenizer resource, calls
`mnnx_internal_apply_config_to_tokenizer`, and stores `system_prompt()`. That
glue mirrors MNN's `Llm::setChatTemplate` using public
`Tokenizer::set_chat_template*` calls with the config's `jinja` context
(`bos_token`, merged `jinja.context`, and `asr_language`).

Single-token `Tokenizer::decode` calls MNN `Tokenizer::decode(int)` and then
applies MNN's `Llm::tokenizer_decode` `<0xNN>` byte-token normalization in the
shim. `decode_many` calls MNN's full-sequence `Tokenizer::decode(vector<int>)`
without normalization. All decode results are raw bytes; Rust performs no
UTF-8 conversion or reserved-tag handling.

`MediaPrompt` carries a prompt template and keyed `ImageInput`/`AudioInput`
values in `BTreeMap` order. `mnnx_llm_tokenizer_encode_multimodal` materializes:

- **Image path:** `MNN::CV::imread(path, IMREAD_COLOR)`.
- **RGB8 pixels:** MNN Express `_Input({h, w, 3}, NHWC, uint8)` filled with the
  packed RGB bytes, then `MNN::CV::cvtColor(..., COLOR_RGB2BGR)`.
- **Encoded image bytes:** `MNN::CV::imdecode(bytes, IMREAD_COLOR)`.
- **WAV path:** `PromptAudioPart::file_path` (MNN loads and resamples).
- **PCM f32:** MNN Express `_Input({samples}, NHWC)` waveform `VARP` filled
  with the finite samples.

The shim then calls MNN's virtual
`Llm::tokenizer_encode(MultimodalPrompt, add_special_tokens)`. Image
read/decode failures map to `MNNX_ERROR_MEDIA_DECODE` (`-6`, classified as
`InvalidArgument`). MNN owns marker matching, key correspondence, image
decoding, WAV parsing/resampling, and the audio sample rate. Rust validation is
limited to path/C-string encoding, positive dimensions and exact RGB8 length,
non-empty encoded bytes, non-empty finite PCM, pointer/length checks, and
integer ranges. Video parts are not bound.

- `Llm::snapshot` shared by all config handles is guarded by a mutex in the
  shim. Every getter, `dump_json`, `set_config` merge, `capabilities`, and
  `reuse_kv` read takes the snapshot mutex, so a `Llm` sending `set_config` on
  one thread cannot race with another thread reading an existing `LlmConfig`.
- In `mnnx_llm_load`, MNN re-reads `context_file()` after config patches have
  been applied. After a successful load, the shim repeats that same
  `jinja.context` merge on the wrapper snapshot so `Llm::config()` getters and
  dumps match what MNN actually loaded.
- `Llm::forward` and `Llm::generate` reject negative token IDs and IDs that
  MNN's tokenizer cannot decode (out-of-vocabulary IDs), preventing unbounded
  embedding-table indexing inside MNN. `Llm::generate` and
  `Llm::tokenizer_encode_multimodal` check MNN's context status after the call
  and map MNN error statuses to shim errors instead of returning empty or
  partial results.
- `mnnx_llm_tokenizer_encode_multimodal` and
  `mnnx_llm_response_multimodal` validate prompt structure and input
  descriptors before the loaded-state check, then check `llm->loaded` before
  any file or image decoding. This keeps argument errors deterministic while
  ensuring unloaded handles return `InvalidState` before media side effects.
- `mnnx_llm_response_*` uses a shim `std::streambuf` to adapt MNN's
  `std::ostream` output to an optional C callback and/or owned `MnnxLlmBuffer`;
  the shim clears MNN's `LlmContext::os` before the response returns so later
  raw generation calls cannot write through a destroyed stream. MNN terminal
  status is checked after the response and mapped like `Llm::generate`
  (OperationFailed, InvalidState when unloaded).
- `mnnx_llm_set_kv_cache_info` copies caller reserve pairs into
  `MnnxLlm::kv_reserve` because MNN retains the `int*` pointer in `KVMeta`
  until the next forward/sync; no Rust slice lifetime escapes.

### 7.5 Current scope and limitations

- `mnnx` exposes MNN's low-level `Llm::response` transports and cache controls
  but adds no Rust chat/session manager, streaming framework, UTF-8 renderer,
  or generation loop; callers and examples drive conversation flow.
- MNN's disk prefix cache stores state keyed by a caller-chosen filename
  under `prefix_cache_path`. `mnnx` exposes MNN's own prefix file layout
  through `save_prefix_cache_file` without defining a new format; callers own
  snapshot scheduling, matching policy, and cache-file lifecycle.
- MNN's prompt-cache prefix matching is reached through `response_messages`;
  `response_tokens`, `response_text`, and `response_multimodal` call MNN's token
  response path and do not receive prompt-cache prefix reuse. Multimodal
  responses therefore re-run media encoding and full prefill on each call
  unless the caller drives MNN's low-level KV/history APIs.
- `ErrorKind` carries classification and raw code only; it has no message or
  operation context. Examples add context when reporting failures.
- MNN's `Llm::set_config` return value controls success; the shim merges the
  patch into the snapshot with MNN's `ujson` so getters/dumps reflect accepted
  patches. MNN owns validation/aliasing behavior of configuration JSON.
- `Llm::sample_range` has the range rules described above (`offset && size`
  zero cases follow MNN full-tensor sampling); it does not synthesize
  endpoints.
- `Tokenizer::decode` applies the `<0xNN>` normalization only to the
  single-token path, matching `Llm::tokenizer_decode`.
- Runtime/executor objects, shared-context backend options, device tensor
  allocation/copy helpers, full Express operator graphs, embedding-input LLM
  response/forward/generate, tuning/LoRA/TTS/embedding APIs, debug log
  callbacks, and video media remain deliberately unbound (see
  `docs/fidelity-contract.md`).

## 8. Core Operating Notes

### 8.1 Interpreter and sessions

- `Interpreter::from_file_with_options`/`from_memory_with_options` create the
  MNN interpreter first and then apply options in order: session modes,
  session hints, cache file, external file. Any option failure destroys the
  newly created interpreter. Empty in-memory buffers are rejected in Rust and
  buffer sizes above `i32::MAX` are rejected in the shim before MNN's `int`
  truncation.
- `Interpreter::model_version()` reads a copy captured when the interpreter
  handle is created, so it stays safe after `release_model()` (MNN's own
  `getModelVersion` would dereference the released model buffer).
- `InterpreterOptions` runs before any session exists. MNN's
  `Session_Resize_Check` and `Session_Resize_Fix` modes only apply to existing
  sessions, and `SessionMode::{ModuleForwardSeparate, ModuleForwardCombine}`
  and scalar `SessionHint::{CpuCoreIds, KvcacheInfo}` have no effect in MNN's
  mode group; these variants are passed through and documented on the Rust
  enums.
- `SessionConfig::prepare` validates thread counts, NUL-terminated names, and
  path modes, and owns all backing C strings until session creation completes.
  `create_multipath_session` rejects an empty config list.
- Session input/output names are read immediately after creation and cached in
  MNN map order; metadata (`input_infos`, `output_infos`, name/index lookups)
  reads current tensor state after resizes.
- `Interpreter::update_cache_file` and `update_session_to_model` verify Rust-
  side that the session belongs to the interpreter and return raw `-7`
  (`InvalidState`) for a foreign session; the shim checks ownership again.
- `Session::backends()` reads the backend list reported by MNN and maps raw
  forward types through `Backend`; the shim allocates the capacity required by
  MNN's `BACKENDS` contract (`config count + 1`). Values outside the public
  `Backend` contract produce `Unsupported`. `Session::wait()` iterates session
  outputs and calls MNN's `Tensor::wait`.
- `Session::resize()` returns `InvalidState` when the model buffer has been
  released. MNN's `resizeSession` returns `void`, so internal shape/allocation
  failures are not returned by that call; callers inspect `resize_status` and
  the next run result.
- `Session::stats()` reads `MEMORY`, `FLOPS`, `THREAD_NUMBER`, and
  `RESIZE_STATUS` from MNN; `Session::threads()` returns `i32` as reported by
  MNN. Unrecognized resize status values map to `Unsupported`.

### 8.2 Runs, mapping, and resizing

- `Session::run`/`run_with_options`: output selection is resolved first (no
  explicit selection maps every output in MNN order; an explicit empty list
  maps no outputs; explicit names preserve order and reject unknown/duplicate
  names). Inputs are then resolved (all
  positional with exact count, or all named exactly once; mixing forms is
  rejected; empty input is accepted only for inputless sessions), validated
  against tensor metadata (dtype, element count, dynamic shape, physical byte
  length), mapped write-only in linear layout, copied, and unmapped before the
  native run. Selected outputs are mapped read eagerly after the run.
- `mapping_layout` uses `Nhwc` for `Nhwc` and `Nchw` for both `Nchw` and
  `Nc4hw4`. MNN's `getDimensionType()` reports packed NC4HW4 tensors as CAFFE
  while `Tensor::usize()` includes padding, so physical storage may exceed the
  logical mapped byte length; a physical size smaller than logical is rejected.
  Typed views additionally check pointer alignment and exact logical byte
  length.
- `Session::resize_input`/`resize_input_at`/`resize_inputs` validate rank
  `1..=9` and positive dimensions; batch updates validate every name and shape
  before touching tensors, reject duplicate names, and resize the session once
  after updating tensors. An empty batch is a no-op. `Session::resize()` calls
  MNN `resizeSession` directly.
- `HostTensor::new`/`from_slice` accept only linear `Nchw`/`Nhwc` layouts,
  rank `1..=9`, positive dimensions, non-overflowing element/byte counts, and
  byte size `<= i32::MAX`; NC4HW4 and dynamic/zero/negative shapes are
  rejected. Memory is zero-initialized through MNN.
- `run_with_callback`: `before` returning `false` skips an operator; `after`
  returning `false` stops execution (MNN `CALL_BACK_STOP` raw code `11` maps to
  `ErrorKind::CallbackStop`). Operator info strings are copied during the
  callback; callback strings use lossy UTF-8 conversion because they are
  transient diagnostic values.

## 9. Testing and Quality Gates

Unit tests live in `#[cfg(test)]` modules and cover error mapping, option
preparation and serialization, validation paths, handle logic, panic
containment, and mockable mapping helpers without models. Integration tests:

| Test file | Scope | Environment gate |
|---|---|---|
| `tests/model_flow.rs` | Core interpreter/session workflows, resize, callbacks, multipath, concurrency, recovery | `MNNX_TEST_MODEL` per test |
| `tests/benchmark_models.rs` | Vendored weightless benchmark templates, options, host tensor, multipath, weighted model workflow | Templates via `MNNX_BENCHMARK_DIR` or vendored dir; weighted workflow via `MNNX_TEST_MODEL` |
| `tests/llm_tokens.rs` | Text LLM open/config/tokenizer/templates/sampling/generate/history/errors | `MNNX_LLM_MODEL` |
| `tests/llm_media.rs` | VLM/ASR media encode, RGB8/PCM equivalence, error recovery, text media behavior | `MNNX_VLM_MODEL`/`MNNX_VLM_IMAGE`; `MNNX_ASR_MODEL`/`MNNX_ASR_AUDIO`; text case via `MNNX_LLM_MODEL` |
| `tests/traits.rs` | Positive `Send`/`Sync`/`Clone`/`Copy` assertions | none |
| `mnnx-sys/tests/ffi_smoke.rs` | Direct C ABI validation, error codes, buffer protocols, core/LLM/media model paths | `MNNX_TEST_MODEL`, `MNNX_LLM_MODEL`, `MNNX_VLM_*`, `MNNX_ASR_*` per test |

Model/media tests must skip cleanly when their variables are unset, empty, or
point at missing paths; they must never require local models, media, or network
access in CI. Run model suites serially (`--test-threads=1 --nocapture`) and do
not run `cargo test --workspace` concurrently with them. MNN may emit upstream
diagnostics (CPU group probes, parser messages, experimental converter notices)
that are expected.

Quality gates (see `AGENTS.md` for the full list): `cargo fmt --all -- --check`;
clippy with and without `llm` using `-D warnings`; workspace and `llm` tests
with `--all-targets`; doctests with and without `llm` (including `compile_fail`
trait/borrow proofs); both example builds; and the `mnnx-bench` build. Unit
tests inside `mnnx-bench/src/` cover argument validation, deterministic inputs,
latency statistics, output formatting, and numerical comparison. CI leaves all
model/media gate variables unset so only model-free tests execute.
