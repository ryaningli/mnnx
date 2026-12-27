# mnnx

[English](README.md) | 简体中文

面向 [Alibaba MNN](https://github.com/alibaba/MNN) 与 MNN-LLM 的忠实低层
Rust 绑定。

`mnnx` 是 MNN C++ API 之上的薄安全层，提供 Rust 类型、所有权、生命周期、
错误映射和构建器。

## 功能

- **核心推理**（默认构建）：`Interpreter`、`Session`、`HostTensor`、类型化
  输入/输出、resize、算子回调和 session 统计。
- **LLM**（`llm` feature）：`mnnx::llm` 下的 `Llm`、`LlmConfig`、
  `Tokenizer`、`LlmOptions`、`SamplerConfig`、媒体 prompt 和 `Var`，包含 MNN
  的 `response` 方法、prompt/KV 缓存控制与磁盘 prefix cache 接口。

## 安装

环境要求：

- Rust 1.85+（edition 2024）
- CMake 和 C++17 编译器
- `bindgen` 所需的 `libclang`

原生构建会为宿主机目标编译 MNN。交叉编译时，通过
`MNN_CMAKE_TOOLCHAIN_FILE` 指定目标平台的 CMake toolchain 文件。

从源码构建：

```bash
git clone --recurse-submodules <repository-url>
cd mnnx
cargo build

# 启用 MNN-LLM/Omni 支持
cargo build --features llm
```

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

动态 shape 输入在运行前需要调用 `session.resize_input(...)`。输出会借用
session，直到 drop 为止。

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

使用 `reset`、`generate_init`、`forward`、`sample`、`is_stop` 和
`tokenizer_decode` 逐步驱动 token，或直接调用 `Llm::generate`。

多轮对话可以交给 MNN 的 `response` 处理模板渲染、prompt cache 前缀匹配和
生成，Rust 只维护消息列表和输出回调：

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

`Llm::set_prefix_cache_file` 暴露 MNN 的磁盘前缀缓存文件（位于配置的
`prefix_cache_path`，要求 `kvcache_mmap=true`），目录和文件生命周期由调用方
自行管理，并遵循 MNN 的前缀缓存调用顺序（先对缓存的基础前缀做一次
`max_new_tokens=0` 的 prefill-only response，再发后续 suffix response）。
`Llm::save_prefix_cache_file` 将当前 KV / 线性注意力状态写入同一套 MNN
前缀文件布局（带校验用元数据标记），`Llm::load_prefix_cache_file` 校验并将
保存的快照恢复到活动 KV（绕过 MNN PendingRead 的逐层拷贝路径），
`Llm::prefix_cache_has_linear_attention` 复用 MNN 布局检查报告模型是否含线性
注意力（此类快照只支持按完整保存长度恢复），`Llm::reset_prefix_cache_state`
清除 prefix 记账状态而不触碰活动 KV。
`Llm::erase_history` 与 `Llm::set_kv_cache_info` 暴露 MNN 的历史/KV 回滚能力。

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

- `ppocr` —— 使用核心推理运行 PP-OCR 文本检测与识别；省略 `--det-model`
  时将整张图片作为单行识别。
- `mnnx-cli` —— 不带 `--prompt`/媒体参数时进入交互式多轮对话，流式输出并
  复用 MNN prompt/KV cache，支持 `/help`、`/stats`、`/reset`、`/regen`、
  `/exit`；`--show-stats` 每轮打印带缓存信息的 prefill/decode 统计。
  stats 中 `effective` prompt 速度按（cached + eval）token / 本轮 prefill
  时间计算，因此缓存命中时会提高；`eval` 是实际 prefill 的 token 速度。
  `/stats` 即使未传 `--show-stats` 也会打印上一轮统计。`--prompt` 不带 `-i`
  以及媒体输入仍为一次性模式。缓存参数包括
  `--prompt-cache`/`--no-prompt-cache`、`--reuse-kv`/`--no-reuse-kv`
  （交互/response 模式）、`--kvcache-mmap`、`--prefix-cache-dir`、
  `--tmp-path` 和 `--attention-mode`；一次性模式会拒绝仅用于 response 的
  prompt-cache/reuse-kv 参数。

## 基准测试

`mnnx-bench` 使用确定性输入测试带权重的 `.mnn` 模型，提供预热、延迟统计、
可选输入/输出 dump 和参考输出对比：

```bash
cargo run --release -p mnnx-bench -- \
  --model /path/to/model.mnn --loops 20 --warmup 5 --threads 4
```

完整参数及与 MNN `benchmark.out`、`MNNV2Basic` 的对比流程见
[`docs/benchmark.md`](docs/benchmark.md)。

## 文档

- API 文档：`cargo doc -p mnnx --open`（LLM 加 `--features llm`）
- [架构](docs/architecture.md)
- [忠实绑定契约与 MNN 覆盖矩阵](docs/fidelity-contract.md)

## Crates

- [`mnnx`](src/lib.rs) —— 安全 API；`mnnx::llm` 由 `llm` feature 门控。
- [`mnnx-sys`](mnnx-sys) —— C shim、生成的绑定和静态 MNN 构建。
- [`mnnx-bench`](mnnx-bench) —— 基准与数值对比工具。

## 许可证

Apache-2.0。见 [`LICENSE`](LICENSE)。
