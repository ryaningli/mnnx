English | [简体中文](README.zh-CN.md)

# mnnx

[![CI](https://github.com/ryaningli/mnnx/actions/workflows/ci.yml/badge.svg)](https://github.com/ryaningli/mnnx/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/mnnx.svg)](https://crates.io/crates/mnnx)

Faithful low-level Rust bindings for [Alibaba MNN](https://github.com/alibaba/MNN)
and MNN-LLM.

## Features

- **Core inference** (default): `Interpreter`, `Session`, `HostTensor`, typed
  inputs/outputs, resizing, operator callbacks, and session stats.
- **LLM** (`llm` feature): `mnnx::llm` with `Llm`, `LlmConfig`, `Tokenizer`,
  `LlmOptions`, `SamplerConfig`, media prompts, `Var`, `response` methods,
  prompt/KV cache controls, and prefix-cache hooks.

## Installation

Requirements:

- Rust 1.85+ (edition 2024)
- CMake and a C++17 compiler
- `libclang` for `bindgen`

```bash
cargo add mnnx
cargo add mnnx --features llm
```

To build from a source checkout:

```bash
git clone --recurse-submodules <repository-url>
cd mnnx
cargo build
cargo build --features llm
```

Cross-compilation uses `MNN_CMAKE_TOOLCHAIN_FILE` (a CMake toolchain file for
the target).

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

- `ppocr` — PP-OCR text detection and recognition using core inference.
- `mnnx-cli` — one-shot and interactive multi-turn LLM CLI.

## Benchmarking

```bash
cargo run --release -p mnnx-bench -- \
  --model /path/to/model.mnn --loops 20 --warmup 5 --threads 4
```

See [`docs/benchmark.md`](docs/benchmark.md) for options.

## Documentation

- API docs: `cargo doc -p mnnx --open` (add `--features llm` for LLM)
- [Architecture](docs/architecture.md)
- [Fidelity contract and MNN coverage](docs/fidelity-contract.md)

## Crates

- [`mnnx`](src/lib.rs) — safe API; `mnnx::llm` is gated by the `llm` feature.
- [`mnnx-sys`](mnnx-sys) — C shim, generated bindings, and static MNN build.
- [`mnnx-bench`](mnnx-bench) — benchmark and numerical comparison tool.

## License

Apache-2.0. See [`LICENSE`](LICENSE). Binaries built with this crate
statically include [MNN](https://github.com/alibaba/MNN) (Apache-2.0), which
bundles its own third-party components; see the MNN repository for their
notices.
