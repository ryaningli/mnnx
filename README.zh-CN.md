# mnnx

[English](README.md) | 简体中文

[![CI](https://github.com/ryaningli/mnnx/actions/workflows/ci.yml/badge.svg)](https://github.com/ryaningli/mnnx/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/mnnx.svg)](https://crates.io/crates/mnnx)

面向 [Alibaba MNN](https://github.com/alibaba/MNN) 与 MNN-LLM 的忠实低层
Rust 绑定。

## 功能

- **核心推理**（默认构建）：`Interpreter`、`Session`、`HostTensor`、类型化
  输入/输出、resize、算子回调和 session 统计。
- **LLM**（`llm` feature）：`mnnx::llm` 提供 `Llm`、`LlmConfig`、
  `Tokenizer`、`LlmOptions`、`SamplerConfig`、媒体 prompt、`Var`、
  `response` 方法、prompt/KV 缓存控制与 prefix cache 接口。

## 安装

环境要求：

- Rust 1.85+（edition 2024）
- CMake 和 C++17 编译器
- `bindgen` 所需的 `libclang`

```bash
cargo add mnnx
cargo add mnnx --features llm
```

从源码构建：

```bash
git clone --recurse-submodules <repository-url>
cd mnnx
cargo build
cargo build --features llm
```

交叉编译通过 `MNN_CMAKE_TOOLCHAIN_FILE` 指定目标平台的 CMake toolchain 文件。

## 快速开始

### 核心推理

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

### LLM（`llm` feature）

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

## 示例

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

- `ppocr` —— 基于核心推理的 PP-OCR 文本检测与识别。
- `mnnx-cli` —— 一次性与交互式多轮 LLM 命令行工具。

## 基准测试

```bash
cargo run --release -p mnnx-bench -- \
  --model /path/to/model.mnn --loops 20 --warmup 5 --threads 4
```

参数说明见 [`docs/benchmark.md`](docs/benchmark.md)。

## 文档

- API 文档：`cargo doc -p mnnx --open`（LLM 加 `--features llm`）
- [架构](docs/architecture.md)
- [忠实绑定契约与 MNN 覆盖矩阵](docs/fidelity-contract.md)

## Crates

- [`mnnx`](src/lib.rs) —— 安全 API；`mnnx::llm` 由 `llm` feature 门控。
- [`mnnx-sys`](mnnx-sys) —— C shim、生成的绑定和静态 MNN 构建。
- [`mnnx-bench`](mnnx-bench) —— 基准与数值对比工具。

## 许可证

Apache-2.0。见 [`LICENSE`](LICENSE)。使用本库构建的二进制静态包含
[MNN](https://github.com/alibaba/MNN)（Apache-2.0），MNN 自带的第三方组件
见其仓库中的相应声明。
