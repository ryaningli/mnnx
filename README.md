English | [简体中文](README.zh-CN.md)

# mnnx

Faithful low-level Rust bindings for [Alibaba MNN](https://github.com/alibaba/MNN)
and MNN-LLM.

`mnnx` is a thin safe layer over MNN's C++ APIs, with Rust types, ownership,
lifetimes, error mapping, and builders.

## Features

- **Core inference** (default build): `Interpreter`, `Session`, `HostTensor`,
  typed inputs/outputs, resizing, operator callbacks, and session stats.
- **LLM** (`llm` feature): `Llm`, `LlmConfig`, `Tokenizer`, `LlmOptions`,
  `SamplerConfig`, media prompts, and `Var` under `mnnx::llm`, including MNN's
  `response` methods, prompt/KV cache controls, and disk prefix-cache hooks.

## Installation

Requirements:

- Rust 1.85+ (edition 2024)
- CMake and a C++17 compiler
- `libclang` for `bindgen`

Native builds compile MNN for the host target. For cross-compilation, set
`MNN_CMAKE_TOOLCHAIN_FILE` to a CMake toolchain file for the target.

Build from source:

```bash
git clone --recurse-submodules <repository-url>
cd mnnx
cargo build

# With MNN-LLM/Omni support
cargo build --features llm
```

## Quick Start

### Core inference

```rust
use mnnx::{inputs, Backend, Interpreter, SessionConfig};

fn main() -> mnnx::Result<()> {
    let interpreter = Interpreter::from_file("/path/to/model.mnn")?;
    let mut session = interpreter.create_session(
        &SessionConfig::new()
            .with_backend(Backend::Cpu)
            .with_threads(4),
    )?;

    let input = [0.0_f32; 3 * 48 * 320];
    let outputs = session.run(inputs![&input])?;
    let (shape, values) = outputs.try_extract_tensor_at::<f32>(0)?;
    println!("output {:?}: {} values", shape.dims(), values.len());
    Ok(())
}
```

Dynamic-shape inputs need `session.resize_input(...)` before running. Outputs
borrow the session until dropped.

### LLM (`llm` feature)

```rust
use mnnx::llm::{Llm, LlmOptions, SamplerConfig, Tokenizer};

fn main() -> mnnx::Result<()> {
    let model = "/path/to/llm-model";

    let mut tokenizer = Tokenizer::open_model(model)?;
    let mut llm = Llm::open(
        model,
        &LlmOptions::new().with_sampler(SamplerConfig::greedy()),
    )?;

    let prompt = tokenizer.apply_chat_template_user("Hello", tokenizer.system_prompt())?;
    let prompt_tokens = tokenizer.encode(&prompt, true)?;

    llm.reset()?;
    llm.generate_init(None)?;
    let mut logits = llm.forward(&prompt_tokens, true)?;
    let token = llm.sample(&logits)?;
    let text = llm.tokenizer_decode(token)?;
    print!("{}", String::from_utf8_lossy(&text));

    logits = llm.forward(&[token], false)?;
    let next = llm.sample(&logits)?;
    println!(" next token id {}", next.get());
    Ok(())
}
```

Drive tokens with `reset`, `generate_init`, `forward`, `sample`, `is_stop`,
and `tokenizer_decode`, or call `Llm::generate`.

For multi-turn chat, let MNN's `response` own template rendering, prompt-cache
prefix matching, and generation while Rust owns the message list and output
sink:

```rust
use mnnx::llm::{ChatMessage, Llm, LlmOptions};

fn chat(model: &str) -> mnnx::Result<()> {
    let mut llm = Llm::open(
        model,
        &LlmOptions::new().with_prompt_cache(true).with_reuse_kv(true),
    )?;
    let mut messages = vec![ChatMessage::new("user", "Hello")];
    let reply = llm.response_messages(&messages, Some(""), Some(128))?;
    let assistant = String::from_utf8_lossy(&reply).into_owned();
    println!("{assistant}");
    messages.push(ChatMessage::new("assistant", assistant));
    messages.push(ChatMessage::new("user", "Again"));
    let _ = llm.response_messages(&messages, Some(""), Some(128))?;
    Ok(())
}
```

`Llm::set_prefix_cache_file` exposes MNN's disk prefix-cache files under the
configured `prefix_cache_path` (`kvcache_mmap=true` required); callers manage
directories and filenames and follow MNN's prefix-cache sequence (a
prefill-only response for the cached base prefix before suffix responses).
`Llm::save_prefix_cache_file` writes the live KV / linear-attention state into
that same MNN prefix-file layout with validated metadata markers,
`Llm::load_prefix_cache_file` validates and restores a saved group into active
KV without MNN's PendingRead copy pass, `Llm::prefix_cache_has_linear_attention`
reuses MNN's layout inspection to report whether shorter prefix restores are
unsupported by linear attention, and `Llm::reset_prefix_cache_state` clears
prefix bookkeeping without touching live KV.
`Llm::erase_history` and `Llm::set_kv_cache_info` expose MNN's history/KV
rollback controls.

## Examples

```bash
cargo run -p mnnx --example ppocr -- /path/to/image.jpg \
  --det-model /path/to/det.mnn --rec-model /path/to/rec.mnn --dict /path/to/dict.txt
cargo run -p mnnx --example ppocr -- /path/to/line.jpg \
  --rec-model /path/to/rec.mnn --dict /path/to/dict.txt
cargo run -p mnnx --example mnnx-cli --features llm -- \
  /path/to/model --prompt "Hello" --greedy
cargo run -p mnnx --example mnnx-cli --features llm -- \
  /path/to/model --show-stats
```

- `ppocr` — PP-OCR text detection and recognition using core inference. Omit
  `--det-model` to recognize the whole image as a single line.
- `mnnx-cli` — interactive multi-turn chat (run without `--prompt`/media) with
  streaming output, MNN prompt/KV cache reuse, `/help`, `/stats`, `/reset`,
  `/regen`, and `/exit`; `--show-stats` prints cache-aware prefill/decode stats
  after every turn (`effective` prompt speed counts cached + evaluated tokens
  over this turn's prefill time, so cache hits raise it; `eval` reports tokens
  actually prefilled), and `/stats` prints the last turn's stats even without
  `--show-stats`. `--prompt` without `-i` and media inputs stay one-shot.
  Cache flags include `--prompt-cache`/`--no-prompt-cache`,
  `--reuse-kv`/`--no-reuse-kv` (interactive/response mode), `--kvcache-mmap`,
  `--prefix-cache-dir`, `--tmp-path`, and `--attention-mode`; one-shot mode
  rejects the response-only prompt-cache/reuse-kv flags.

## Benchmarking

`mnnx-bench` benchmarks a weighted `.mnn` model with deterministic inputs,
warmup, latency statistics, optional input/output dumps, and reference output
comparison:

```bash
cargo run --release -p mnnx-bench -- \
  --model /path/to/model.mnn --loops 20 --warmup 5 --threads 4
```

See [`docs/benchmark.md`](docs/benchmark.md) for options and comparison with
MNN's `benchmark.out` and `MNNV2Basic`.

## Documentation

- API docs: `cargo doc -p mnnx --open` (add `--features llm` for LLM)
- [Architecture](docs/architecture.md)
- [Fidelity contract and MNN coverage](docs/fidelity-contract.md)

## Crates

- [`mnnx`](src/lib.rs) — safe API; `mnnx::llm` is gated by the `llm` feature.
- [`mnnx-sys`](mnnx-sys) — C shim, generated bindings, and static MNN build.
- [`mnnx-bench`](mnnx-bench) — benchmark and numerical comparison tool.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
