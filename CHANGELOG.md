# Changelog

## 0.1.0 - 2026-12-29

Initial release.

- Core inference bindings (default build): `Interpreter`, `Session`,
  `HostTensor`, typed inputs/outputs, resizing, operator callbacks, and
  session stats over a static CPU-only MNN build.
- `llm` feature: `Llm`, `LlmConfig`, `Tokenizer`, `LlmOptions`,
  `SamplerConfig`, media prompts, and `Var` under `mnnx::llm`, including
  MNN's `response` methods, prompt/KV cache controls, and disk prefix-cache
  snapshot save/restore.
- Examples: `ppocr` (core) and `mnnx-cli` (`llm`).
- `mnnx-bench`: benchmark and numerical comparison tool built on public
  `mnnx` APIs.
