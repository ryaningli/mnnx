# AGENTS.md

Guidance for AI coding agents and human contributors working in `mnnx`. This is
the canonical contributor guide.

## Project

`mnnx` is an independent Rust workspace providing faithful low-level bindings
for [Alibaba MNN](https://github.com/alibaba/MNN) and MNN-LLM. It is standalone
open-source software with no dependency on external application crates.

MNN owns every behavior, algorithm, policy, and default. Rust owns
representation, ownership, lifetimes, error translation, and ergonomic
chaining. This is a low-level binding library: MNN's own `response` methods are
bound as passthroughs, while conversation orchestration, streaming UI, UTF-8
rendering, and caller-side loops stay in callers and examples.

MNN-LLM is the feature-gated module `mnnx::llm` (Cargo feature `llm`), not a
separate crate. The feature gates the Rust module, native MNN-LLM/Omni build
targets, and the LLM C shim, so core-only consumers pay no LLM build or link
cost. The default build links static CPU-only MNN. `Backend` mirrors
`MNNForwardType`; selections are forwarded to MNN and unavailable backends
surface as MNN errors rather than Rust-side filtering. LLM `backend_type`
strings are forwarded to MNN's LLM config converter, which maps unrecognized
names (including `musa`) to `MNN_FORWARD_AUTO`.

`mnnx-bench` is a private workspace tool crate (`publish = false`) that depends
on `mnnx` and uses only its public API. It is not part of the binding surface
and is never a dependency of `mnnx` or `mnnx-sys`.

`docs/architecture.md` describes the object model, ownership, errors, FFI/build
policy, and tests. `docs/fidelity-contract.md` is the normative fidelity
contract, binding-glue list, and MNN coverage matrix. Prefer updating those
documents for detailed behavior instead of duplicating them here.

## Fidelity (Non-Negotiable)

Before changing code, answer: does MNN already implement this behavior, and if
so, are we calling MNN instead of reimplementing it?

### Allowed in `mnnx`

- **Type mapping.** C integers, strings, vectors, opaque handles, and Halide
  types map to `i32`, `&str`, slices, owned handles, and typed Rust enums.
- **Ownership and lifetimes.** RAII, `Drop`, borrowed views, explicit
  `Send`/`!Sync`, and `&mut self` for operations MNN mutates.
- **Error mapping.** Shim status codes and MNN `ErrorCode` values map to
  `ErrorKind` while `Error::raw_code()` preserves the raw code.
- **Rust surface localization.** Newtypes such as `TokenId`, `#[non_exhaustive]`
  enums, `Option`-based chained builders, `impl Into<T>`, iterators, and
  borrowed `&str`/`&[T]` arguments.
- **Safety validation required to prevent undefined behavior.** Non-null
  pointers, lengths, integer ranges, finite floats before JSON serialization,
  UTF-8/NUL path validation, and buffer bounds.
- **Convenience that only forwards to MNN getters/methods without inventing
  values or decisions.** For example `LlmCapabilities` is a typed view of
  MNN's `is_visual`, `is_audio`, and `has_talker` config flags.

### Forbidden in `mnnx`

- Reimplementing MNN algorithms in Rust: sampling pipelines, tokenizer loading
  or encoding/decoding, Jinja rendering, or configuration loading/merging.
- Duplicating MNN defaults or fallbacks as Rust constants. Builders use
  `Option<T>` fields and the shim uses `has_*` flags so unset values are
  omitted and MNN's defaults apply.
- Inventing Rust state machines, combined step APIs, or loops that change MNN
  call ordering or semantics (for example `prefill`/`decode_step` helpers that
  combine `reset`, `generate_init`, and `forward`).
- Adding policy MNN owns: media marker validation, media decoding, WAV
  parsing/resampling, reserved-tag handling, or chat-template context assembly.
- Compatibility layers, deprecated aliases, or a second implementation of an
  MNN concept.

### Extensions and Binding Glue

Behavior MNN does not provide must be (a) necessary for memory safety or to
make an MNN-owned operation reachable, (b) implemented in the C shim using MNN
types, and (c) documented in `docs/fidelity-contract.md`. Current glue is
limited to:

1. Loading `LlmConfig` for a path: resolving an existing directory to
   `<dir>/config.json`, using MNN's `tryOpenLlmFile`/`LlmConfig`, and mirroring
   `Llm::load`'s `context_file` merge into `jinja.context` for filesystem
   configs.
2. Applying MNN's `jinja` configuration to a standalone `Tokenizer` using the
   same `Tokenizer::set_chat_template*` calls that `Llm::setChatTemplate` makes,
   and storing the configured system prompt.
3. Normalizing a standalone `Tokenizer::decode(int)` result that MNN returns as
   the 6-character `<0xNN>` byte-token token form into one byte, mirroring
   `Llm::tokenizer_decode`.
4. Materializing paths, RGB8 pixels, and encoded image bytes into MNN
   `PromptImagePart` values using MNN CV APIs, WAV paths through
   `PromptAudioPart::file_path`, and PCM samples into a MNN waveform `VARP`.
5. Tracking the resolved config JSON alongside a loaded `Llm` so `LlmConfig`
   getters, `capabilities()`, and config dumps reflect `set_config` patches.
6. Adapting MNN `Llm::response` output writes from `std::ostream` to an optional
   C callback and/or owned output buffer with a custom `std::streambuf`, and
   clearing `LlmContext::os` after each synchronous response because MNN retains
   that pointer for later raw generation; MNN still owns template rendering,
   prompt-cache prefix matching on the chat-messages response overload,
   generation, and status. Rust trampolines contain callback panics.
7. Copying `setKVCacheInfo` reserve pairs into stable shim storage because MNN
   retains the `int*` in `KVMeta` until the next forward/sync.
8. Writing/restoring the live full-attention KV / linear-attention state in
   MNN's prefix-cache file layout (`save_prefix_cache_file`,
   `load_prefix_cache_file`), reporting whether the prefix-cache layout
   contains linear attention, and clearing MNN prefix-cache bookkeeping
   (`reset_prefix_cache_state`), because MNN has no public snapshot/reset API.
   See `docs/fidelity-contract.md` Section 3.7.

Anything else requires updating `docs/fidelity-contract.md` first.

## Review Checklist

Every change should let a reviewer answer these questions from the diff:

- [ ] Does MNN already implement this behavior, and does the change call MNN?
- [ ] Are all defaults and fallbacks from MNN (unset builder fields omitted,
      `has_*` flags preserved)?
- [ ] Are state machines, combined steps, and ordering left in MNN?
- [ ] Is MNN-owned policy (markers, media decoding, WAV handling, reserved
      tags, template context, config merge) left in MNN?
- [ ] Is Rust validation limited to UB prevention, with raw codes preserved and
      every new `extern "C"` entry validating arguments and containing
      exceptions?
- [ ] If this is an extension, is it necessary, implemented in the C shim
      using MNN types, and documented as binding glue?
- [ ] Are safe APIs free of raw pointers, with accurate `Send`/`!Sync`,
      `&mut self`, and no speculative `unsafe impl`?
- [ ] Does every newly bound or deliberately unbound MNN API have a coverage
      matrix row naming the actual shim function and Rust method, option keys
      documented, and focused tests?
- [ ] Are test edits aligned with the new API, and do model/media tests skip
      cleanly when environment variables are unset/empty/missing?
- [ ] Did the change keep English-only content and avoid local model/media
      paths?

## MNN Upgrade Procedure

1. Update `mnnx-sys/vendor/MNN` (or `MNN_SRC`) to the target revision; never
   patch upstream sources in place.
2. Diff MNN public headers (`include/MNN`,
   `transformers/llm/engine/include`, `tools/cv/include`,
   `tools/audio/include`) and internal headers the shim includes
   (`llm/llm.hpp`, `llmconfig.hpp`, `tokenizer/tokenizer.hpp`, `ujson.hpp`,
   `module/StaticModule.hpp`, `backend/cpu/CPUAttention.hpp`,
   `backend/cpu/CPULinearAttention.hpp`, `backend/cpu/CPUKVCacheManager.hpp`,
   `core/KVCacheManager.hpp`, `core/KVMeta.hpp`). Recheck private-member
   accessors and the Section 3.7 snapshot layout/metadata on every MNN bump.
3. Update `docs/fidelity-contract.md` (coverage matrix and deliberately unbound
   reasons) if contracts change.
4. Update the C shim headers and implementations as passthroughs, then update
   Rust wrappers and option-key mappings without re-deriving MNN semantics.
5. Update unit and model-gated tests and docs; rerun every quality gate below
   and recheck the deliberately unbound list.

## Layout

| Path | Purpose |
|---|---|
| `src/` | Safe `mnnx` core; `src/llm/` is feature-gated and split into `config`, `engine`, `ffi`, `media`, `options`, `sampler`, `token`, `tokenizer`, `var`, plus private `patch` |
| `mnnx-sys/csrc/` | Hand-written C ABI headers and C++ shim (`mnnx_core_abi.h`, `mnnx_llm_abi.h`, `mnnx_core_shim.cpp`, `mnnx_tensor_shim.cpp`, LLM config/tokenizer/media/engine/var shims) |
| `mnnx-sys/src/` | `ffi` module including bindgen-generated declarations from `csrc/mnnx_shim.h` |
| `mnnx-sys/build.rs` | Static MNN CMake build, bindgen, and shim compilation policy |
| `mnnx-sys/vendor/MNN` | Upstream MNN submodule; default source when `MNN_SRC` is unset |
| `mnnx-bench/` | Private workspace benchmark and numerical comparison crate built on public `mnnx` APIs |
| `tests/` | Integration tests: `model_flow`, `benchmark_models`, `llm_tokens`, `llm_media`, `traits` |
| `mnnx-sys/tests/ffi_smoke.rs` | Core and LLM C ABI smoke tests |
| `examples/` | `ppocr` (core) and `mnnx-cli` (`llm` feature) |
| `docs/architecture.md` | Object mapping, ownership, errors, FFI/build, LLM workflow, test contracts |
| `docs/fidelity-contract.md` | Fidelity rules, binding glue, and MNN coverage matrix |
| `docs/benchmark.md` | `mnnx-bench` usage and native MNN comparison workflow |

## Build and Test

Prerequisites: Rust 1.85+, CMake, a C++17 compiler, and `libclang` for
`bindgen` (for example `clang`, `libclang-dev`, `llvm-dev` on Debian/Ubuntu).

```bash
cargo build --workspace
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo test --workspace --doc
cargo check -p mnnx --all-targets --features llm
cargo clippy --workspace --all-targets --features llm -- -D warnings
cargo test -p mnnx --all-targets --features llm
cargo test -p mnnx-sys --all-targets --features llm
cargo test -p mnnx --doc --features llm
cargo build -p mnnx --example ppocr
cargo build -p mnnx-bench
cargo build -p mnnx --example mnnx-cli --features llm
```

- MNN sources default to `mnnx-sys/vendor/MNN`; set `MNN_SRC=/path/to/MNN`
  when the submodule is not initialized. `CMAKE` overrides the CMake executable
  and `NUM_JOBS` controls native build parallelism. Crossing `TARGET` !=
  `HOST` requires `MNN_CMAKE_TOOLCHAIN_FILE`.
- Never run `cargo clean` or delete `target/` unless build artifacts are
  genuinely broken; MNN rebuilds are expensive.
- Do not commit build artifacts. Large temporary files belong outside `/tmp`
  on hosts where it is a memory-backed tmpfs.

### Environment-Gated Tests

Model and media tests must skip cleanly when paths are unset, empty, or
missing. They must never require local models, media, or network access in CI.

| Variable | Gates |
|---|---|
| `MNNX_TEST_MODEL` | Weighted-model core tests in `tests/model_flow.rs`, the weighted workflow in `tests/benchmark_models.rs`, and core model tests in `mnnx-sys/tests/ffi_smoke.rs` |
| `MNNX_BENCHMARK_DIR` | Optional override for vendored weightless benchmark templates used by `tests/benchmark_models.rs` |
| `MNNX_LLM_MODEL` | Text LLM tests in `tests/llm_tokens.rs`, model-backed tokenizer/media tests, and LLM model tests in `mnnx-sys/tests/ffi_smoke.rs` |
| `MNNX_VLM_MODEL` + `MNNX_VLM_IMAGE` | VLM multimodal tests (standalone tokenizer tests need only `MNNX_VLM_MODEL`) |
| `MNNX_ASR_MODEL` + `MNNX_ASR_AUDIO` | ASR multimodal tests (standalone tokenizer tests need only `MNNX_ASR_MODEL`) |

Run model-gated suites serially with `--test-threads=1 --nocapture`, and do not
run `cargo test --workspace` concurrently with them. No local model/media paths
belong in repository files; use `/path/to/...` in docs and tests.

## Non-Negotiable Constraints

- **English only** - source code, comments, documentation, error messages,
  logs, test names, and commit messages.
- **Independence** - no dependency on external application crates. Core has no
  async runtime, HTTP stack, or global logger framework.
- **Layering** - `mnnx-sys` depends on no workspace crate; `mnnx` depends on
  `mnnx-sys`; safe code never links MNN directly. Core modules must not depend
  on `llm`; `llm` may use shared core primitives.
- **LLM is opt-in** - `llm` is off by default. Never enable MNN-LLM/Omni build
  targets or `mnnx-sys/llm` outside the `llm` feature chain. Keep `llm`
  internally decoupled so it could be extracted later.
- **Unsafe containment** - raw FFI is restricted to `mnnx-sys` and small,
  dedicated `ffi` modules in `mnnx`. No raw pointers in safe public APIs. Every
  `unsafe` block needs a `SAFETY:` comment. Never let C++ exceptions or Rust
  panics cross an FFI boundary. `unsafe_op_in_unsafe_fn = "deny"` is enforced.
- **Sound concurrency** - never add speculative `unsafe impl Send/Sync`.
  `Interpreter` is `Clone + Send + Sync`; `Session` is `Send + !Sync`;
  `HostTensor` is `Send + !Sync`; `Outputs` is `!Send`; `Llm`, `Tokenizer`, and
  `LlmConfig` are `Send + !Sync`; `Var` is `Clone + Send + !Sync`. Mutating
  MNN operations take `&mut self`.
- **Capabilities are two-dimensional** - compile-time features describe what
  was built; runtime probes and model configuration describe what is actually
  available. Never conflate them. `LlmCapabilities` comes from the loaded
  model's MNN config snapshot, never from the `llm` feature or a runtime probe.
- **Public API discipline** - public enums are `#[non_exhaustive]`; builders
  use `Option` fields and omit unset fields; docs use `# Errors`, `# Safety`,
  and `# Panics` where applicable. Comments describe current behavior, not
  history. Keep one implementation; no compatibility layer or deprecated
  aliases.

## FFI and Build Rules

- Keep C++ objects inside `mnnx-sys` opaque handles with explicit status codes,
  out-parameters, and documented ownership. Do not scatter pointer casts in
  callers.
- Preserve raw shim status codes when mapping to `ErrorKind`: `-1`
  `InvalidArgument`, `-2`/`-3` `Internal`, `-4` `OperationFailed`, `-5`
  `Unsupported`, `-6` media decode -> `InvalidArgument`, `-7` `InvalidState`.
  Positive MNN `ErrorCode` values keep their `ErrorKind` classification
  (`OutOfMemory`, `Unsupported`, `ComputeSizeError`, `NoExecution`,
  `InvalidValue`, `InputDataError`, `CallbackStop`, `TensorNotSupport`,
  `TensorNeedDivide`, `File*Failed`, `FileNotExist`, ...) and
  `Error::raw_code()` preserves the raw code in all cases.
- FFI declarations are generated by `bindgen` from `mnnx-sys/csrc/mnnx_shim.h`;
  never hand-edit generated bindings. Keep ABI constants and ownership
  documentation in the header comments. Every `extern "C"` entry validates
  arguments and contains C++ exceptions.
- Core build compiles static, CPU-only MNN from `MNN_SRC`/`vendor/MNN`
  (`MNN_BUILD_LLM=OFF`, `MNN_BUILD_LLM_OMNI=OFF`, CV/audio/OpenCV targets off,
  `MNN_PORTABLE_BUILD=ON`). The `llm` feature adds `MNN_BUILD_LLM=ON`,
  `MNN_BUILD_LLM_OMNI=ON`, `MNN_LLM_BUILD_DEMO=OFF`, `MNN_LLM_BUILD_TEST=OFF`,
  `BUILD_MLS=OFF`, `LLM_SUPPORT_HTTP_RESOURCE=OFF`, `MNN_LOW_MEMORY=ON`, and
  `MNN_SUPPORT_TRANSFORMER_FUSE=ON` (MNN's Omni target force-enables its CV and
  audio targets), compiles the LLM C shim sources, and adds the LLM/CV/audio
  include paths plus MNN internal include needs
  (`transformers/llm/engine/include`, `transformers/llm/engine/src`,
  `tools/cv/include`, `tools/audio/include`, `3rd_party`, `source`, `express`,
  `schema/current`, `codegen`). If MNN emits a separate `libllm.a`, link it
  before `libMNN.a`.
- Never patch upstream MNN sources in a user's source tree and never inject
  `-march=native`. User-facing features name capabilities (`llm`, backend,
  load policy), not raw upstream build flags; validate non-additive feature
  conflicts explicitly.
- All string/byte copy functions use explicit buffer/capacity/out-length
  arguments and a size-query convention; LLM outputs use `MnnxLlmBuffer` /
  `MnnxTokenBuffer` freed by shim functions. Add new buffers as owned values,
  not caller-allocated pointers returned by MNN.

## LLM Invariants

The invariants most likely to regress are:

- **Raw handles, no hidden state.** `Llm` is a thin ownership wrapper over
  MNN's `Llm` object plus its config snapshot and loaded flag. It forwards
  methods directly (`reset`, `generate_init`, `forward`, `sample`, `generate`,
  `response_*`, `sync_prompt_cache`, `set_prefix_cache_file`,
  `tokenizer_encode`, template, context, history) and adds no sequence state
  machine, counters, sampling, configuration parser, or orchestration loop.
  `forward` returns MNN's logits `VARP` in `Var`. MNN's `Llm::response`
  prompt-cache prefix matching (chat-messages overload), edited-history reuse,
  and generation stay inside MNN; `response_*_with_callback` only changes byte
  delivery.
- **Sampler patch only.** MNN's sampler is owned by `Llm` and invoked through
  `Llm::sample`/`sample_range`. `SamplerConfig` only collects `Option` fields
  and serializes MNN sampler keys; it must not add defaults, sampling
  algorithms, PRNG state, or a standalone Rust sampler handle.
- **Options.** `LlmOptions` and `MediaRuntimeOptions` are `Option`-based patch
  builders. Emit only set fields, serialize typed patches before raw
  `config_json` overrides in insertion order, reject non-finite floats before
  native calls, and map `Backend::Nn` to `"npu"` and `Backend::CpuExtension`
  to `"cpu"` for `backend_type`. Cache keys (`reuse_kv`, `prompt_cache`,
  `kvcache_mmap`, `prefix_cache_path`, `tmp_path`, `attention_mode`) follow the
  same omission rule; MNN owns their defaults and runtime capture behavior.
- **Config snapshot.** `LlmConfig` is a read-only handle over an MNN
  `LlmConfig` snapshot. Loading config for a path follows MNN's resource
  detection, directory-to-`config.json` resolution, and `context_file` merge
  glue; `Llm::set_config` merges accepted patches into the snapshot so getters
  (including `prompt_cache`, `kvcache_mmap`, `prefix_cache_path`, `tmp_path`,
  and `attention_mode`), capabilities, and dumps reflect them. Never
  reimplement configuration loading, merging, aliases, or fallbacks in Rust.
  Clones share the snapshot through `mnnx_llm_config_retain`; `Llm::config()`
  shares the loaded engine's snapshot through `mnnx_llm_config_clone`.
- **Tokenizer.** `Tokenizer` is an independent MNN tokenizer wrapper with
  `open` (raw file, preserving embedded templates) and `open_model` (MNN config
  plus MNN template setup glue). Encoding/decoding and Jinja rendering call
  MNN and return raw bytes; no Rust tokenizer loading, template assembly, or
  reserved-tag handling. Single-token `decode` mirrors MNN's
  `Llm::tokenizer_decode` `<0xNN>` byte normalization in the shim.
- **Media.** `ImageInput`, `AudioInput`, and `MediaPrompt` carry validated
  inputs. The shim materializes paths/RGB8/encoded bytes and WAV/PCM into MNN
  prompt parts; MNN decodes images, loads/resamples WAV, matches markers, and
  owns the audio sample rate. Rust and shim validation is limited to null
  pointers, lengths, integer overflow, and finite PCM samples. Video remains
  disabled.
- **KV cache and prefix cache.** MNN owns prompt-cache prefix matching for
  `response_messages`, delta prefill, edited-history reuse, and prefix-cache
  file validation/naming. `response_tokens`/`response_text`/`response_messages`/
  `response_multimodal` and their `*_with_callback` variants forward MNN
  `Llm::response`; the non-messages overloads call MNN's token response path and
  do not take the prompt-cache prefix branch. No Rust prefix matcher, delta
  calculator, template renderer, or cache-file format.
  `set_kv_cache_info` passes `(begin, count)` reserve pairs through stable shim
  storage; `set_prefix_cache_file` forwards MNN's bool result and callers follow
  MNN's base-prefix prefill-only response sequence before suffix responses.
  Callers choose `prefix_cache_path`, `tmp_path`, and per-branch filenames and
  manage disk files themselves. `erase_history` + `response_messages` support in-memory
  branch rollback; MNN exposes disk prefix cache rather than a generic KV
  snapshot format.
- **Context and capabilities.** `LlmContext` snapshots MNN's context under its
  mutex, mapping negative counts to internal errors, negative current tokens to
  `None`, and unknown status values to internal errors. `LlmCapabilities`
  reflects MNN's model config flags. `Stage`, `LlmStatus`, and `LlmContext`
  values follow MNN's enums.
- **Scope.** No Rust-side high-level chat manager, conversation framework,
  streaming framework, UTF-8 renderer, or generation loop in the library;
  MNN's response methods are passed through. `mnnx-cli` uses only public APIs
  and no `unsafe`, supports one-shot text/media and interactive multi-turn
  chat (using MNN `response_messages` + `prompt_cache`/KV controls), and keeps
  template usage, media prompt/key handling, stop rules, caller-side UTF-8
  decoding, commands, and stats display in the example. `ppocr` uses core
  public APIs only.

## Testing and Quality

- Unit-test pure validation/parsing/mapping logic without models. Integration
  tests cover FFI lifecycles, callback panic containment, memory mapping,
  trait/thread-safety contracts, and model-gated core/LLM text/VLM/ASR paths.
- Changing behavior requires focused tests, including error and recovery paths
  and all affected model types. Keep model/media tests cleanly skipped by
  default and run them serially with `--test-threads=1`.
- Before claiming completion, run the default and `llm` checks from **Build and
  Test**, including both doctest configurations, both example builds, and the
  `mnnx-bench` build.
- Treat `mnnx-sys/vendor/MNN` and generated bindings as read-only.
- Keep edits scoped: do not add dependencies or abstractions unless required.

## Git Conventions

Use Conventional Commits with an English description and mandatory scope:

```text
<type>(<scope>): <description>
```

Types: `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`,
`chore`. Scopes name the crate or module (`mnnx-sys`, `mnnx`, `ffi`, `llm`,
`tensor`, `docs`, `ci`, ...). Mark breaking changes with `!` and explain in the
body. Use `feat/<desc>`, `fix/<desc>`, `refactor/<desc>`, or `docs/<desc>`
branches, one logical change per commit, and never commit secrets or build
artifacts. Include the repository's required `Co-Authored-By` attribution when
committing.

Ownership remains with the repository owner. **Agents must not run `git add`,
`git commit`, `git push`, branch, or otherwise mutate git state unless the user
or repository owner explicitly asks for that git action.** Read-only
inspection (`git status`, `git diff`) is allowed for auditing.
