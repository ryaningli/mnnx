# mnnx-sys

Raw C ABI shim, bindgen-generated bindings, and static MNN build policy for
[`mnnx`](https://github.com/ryaningli/mnnx), the Rust bindings for
[Alibaba MNN](https://github.com/alibaba/MNN) and MNN-LLM.

See the workspace [README](https://github.com/ryaningli/mnnx#readme) for the
overview, usage, and the safe API.

## Build requirements

Building this crate compiles MNN from source:

- Rust 1.85+ (edition 2024)
- CMake and a C++17 compiler
- `libclang` for `bindgen`
- MNN sources at `mnnx-sys/vendor/MNN` (git submodule) or the path in
  `MNN_SRC`

The `llm` feature adds the MNN-LLM/Omni targets and the LLM C shim.

## License

Apache-2.0; see [`LICENSE`](LICENSE). Built binaries statically include
[MNN](https://github.com/alibaba/MNN), also distributed under Apache-2.0.
