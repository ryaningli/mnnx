# Benchmarking

`mnnx-bench` is a private workspace crate (`publish = false`) that measures a
weighted `.mnn` model through the same public `mnnx` APIs applications use. It
exists to answer two binding-level questions:

1. Does the safe binding add measurable overhead over native MNN?
2. Does the binding preserve native numerical results for the same model, input,
   and session configuration?

It is not a replacement for MNN's benchmark suite and does not evaluate model
task accuracy (top-1, mAP, PPL, and so on). MNN's `benchmark/benchmark.cpp` is a
performance-only tool: it uses weightless templates materialized by
`tools/cpp/revertMNNModel.cpp`, does not fill inputs, and does not inspect
outputs. Accuracy checks belong in model tests and MNN's evaluation scripts.

## What is measured

- Inputs are deterministic and generated once before warmup. Patterns are
  `ramp` (default), `zeros`, and `random` with a fixed seed.
- Warmup runs are untimed. Each timed iteration covers the full public run path:
  input validation, input mapping/write/unmap, MNN `runSession`, and output
  mapping/unmapping when `Outputs` is dropped. It excludes setup, output
  extraction, printing, and the optional verification run.
- By default the tool matches MNN `benchmark.cpp`: it sets
  `SessionMode::Release` and calls `Interpreter::release_model` after session
  creation and any resize. Pass `--keep-model` to keep the normal interpreter
  mode and model alive.
- Reported statistics are `min`, `median`, `avg`, and `max` in milliseconds.

## Usage

```bash
cargo run --release -p mnnx-bench -- \
  --model /path/to/model.mnn \
  --loops 20 --warmup 5 \
  --backend cpu --threads 4 --precision normal
```

Dynamic-shape models require an explicit override per dynamic input:

```bash
cargo run --release -p mnnx-bench -- \
  --model /path/to/rec.mnn \
  --input-shape x:1,3,48,320 \
  --loops 20 --warmup 5 --threads 4
```

Main options:

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | required | Weighted `.mnn` model |
| `--loops N` | `20` | Timed iterations (alias `--loop`) |
| `--warmup N` | `5` | Untimed warmup iterations |
| `--backend NAME` | `cpu` | `cpu`, `auto`, `metal`, `cuda`, `opencl`, `opengl`, `vulkan`, `nn`, `hexagon`, `cpu-extension`, `musa`, `qnn` |
| `--threads N` | `4` | Worker threads |
| `--precision MODE` | `normal` | `normal`, `high`, `low`, `low-bf16` |
| `--memory MODE` | `normal` | `normal`, `high`, `low` |
| `--power MODE` | `normal` | `normal`, `high`, `low` |
| `--input-shape NAME:D0,D1,...` | none | Resize an input before running (repeatable) |
| `--input-pattern PATTERN` | `ramp` | `ramp`, `zeros`, `random` |
| `--random-seed N` | `1` | Seed for `--input-pattern random` |
| `--output NAME` | all outputs | Map only the named outputs (repeatable) |
| `--keep-model` | off | Do not use release mode or release the model |
| `--dump-input FILE` | none | Write the single generated input as whitespace-separated text |
| `--dump-output DIR` | none | Write selected outputs as text (`output.txt`, `output/<name>.txt`) |
| `--reference-output DIR` | none | Compare selected outputs with text dumps in `DIR` |
| `--atol F` | `1e-5` | Absolute tolerance for floating-point comparison |
| `--rtol F` | `1e-4` | Relative tolerance for floating-point comparison |

Supported input and dump/compare dtypes are `Bool`, `Int8`, `UInt8`, `Int16`,
`UInt16`, `Int32`, `UInt32`, `Int64`, `UInt64`, `Float32`, and `Float64`
(booleans are written as `1`/`0`). MNN's `MNNV2Basic` can load and write text
for `Float32`, `Int32`, `Int8`, and `UInt8` (including `Bool` as `uint8`);
comparison through that native tool is limited to those dtypes. Timing still
works for models with other output/input dtypes as long as input generation is
supported.

Output filenames are sanitized before writing; collisions after sanitization
are rejected. `dump_output` and `reference_output` may not point at the same
existing directory. `output.txt` is written or read as MNN's default output
only when the model's first output is selected. Reference lookup tries the
native raw name under `output/<name>.txt` first (for example
`output/MobilenetV2/Predictions/Reshape_1.txt`), then the sanitized filename,
and rejects outputs that resolve to the same reference file; MNN's
`MNNV2Basic` requires parent directories for names containing `/` to exist
before it writes them.

## Comparing performance with native MNN

Build MNN's native `benchmark.out` from the same MNN revision in an out-of-tree
build (do not modify the vendored source):

```bash
cmake -S /path/to/MNN -B /path/to/mnn-native-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DMNN_BUILD_BENCHMARK=ON \
  -DMNN_BUILD_TOOLS=ON
cmake --build /path/to/mnn-native-build --target benchmark.out -j
```

`benchmark.out` takes a directory of `.mnn` files:

```bash
/path/to/mnn-native-build/benchmark.out \
  /path/to/models-dir 20 5 0 4 2
```

Arguments are `models_folder loop warmup forwardtype threads precision ...`.
MNN's defaults are `precision=2` (`Low`) and `Power_High`; pass matching Rust
flags (for example `--precision low --power high`) and use the same model,
backend, thread count, and host. Use `--output` to match `benchmark.cpp`, which
maps only the default output, and keep the default released-model behavior.

Caveats when reading native numbers:

- `benchmark.cpp` does not set input data and only maps/unmaps the default
  output. For models with data-dependent control flow (or many outputs), use
  `--input-pattern zeros` and the same output selection, or treat the
  comparison as approximate.
- `benchmark.cpp` does not resize inputs (its resize call is commented out).
  Dynamic-shape models can report near-zero times because MNN skips execution;
  compare performance only on fixed-shape models, and use `MNNV2Basic` with an
  explicit shape for dynamic-shape numerical checks.
- Time boundaries are similar but not identical: `mnnx` validates and maps
  inputs through its safe wrapper, while `benchmark.cpp` times a raw
  `runSession` with map/unmap sync calls. Small differences are expected; large
  differences indicate a binding regression.
- Historical numbers under `benchmark/result/` were produced on different
  hardware and are not a valid baseline.

## Comparing numerical results with native MNN

Precision comparison uses the same deterministic input on both paths. For a
single-input model, generate `input_0.txt` and run MNN's `MNNV2Basic`:

```bash
# 1. Generate the Rust input and run one quick inference.
cargo run --release -p mnnx-bench -- \
  --model /path/to/model.mnn \
  --input-shape x:1,3,48,320 \
  --input-pattern ramp --dump-input /path/to/input_0.txt \
  --loops 1 --warmup 0

# 2. From the directory containing MNNV2Basic.out, place input_0.txt beside
#    the executable and run it with the same shape and session settings.
cd /path/to/mnn-native-build
cp /path/to/input_0.txt ./input_0.txt
./MNNV2Basic.out /path/to/model.mnn 1 0 0 4 0 1x3x48x320

# 3. Run mnnx again, regenerating the same input, and compare against the
#    native output directory.
cargo run --release -p mnnx-bench -- \
  --model /path/to/model.mnn \
  --input-shape x:1,3,48,320 \
  --input-pattern ramp \
  --threads 4 --precision normal --memory normal \
  --loops 1 --warmup 0 \
  --reference-output /path/to/mnn-native-build
```

`MNNV2Basic` reads `input_0.txt` and writes `output.txt` next to its executable
directory. Per-output files are written to `output/<name>.txt` there only when
that `output/` directory already exists; create it before running for
multi-output models. Its precision/memory argument is a combined mask:
`precision + 4 * memory`, with `0` meaning normal/normal. `MNNV2Basic` prints
values with default stream precision, so use a small tolerance (the defaults
`--atol 1e-5 --rtol 1e-4` normally suffice); exact bitwise comparison requires
a full-precision reference dump.

For multi-input models, `--dump-input` is rejected; generate the input data
with a small helper or use `--input-pattern zeros` and compare against a
matching zero-input native run.

`MNNV2Basic` timing includes per-operator callbacks and is not suitable for
performance comparison; use `benchmark.out` for timing and `MNNV2Basic` for
numerical parity.

## Limitations

- Core (non-LLM) models only. LLM prefill/decode metrics belong in a separate
  LLM benchmark.
- No `Revert` or weightless benchmark-template support; supply a weighted model.
- No sparsity, quantized-model overwrite, or KleidiAI benchmark switches; those
  are MNN tool options outside the binding surface.
- Do not gate CI on latency thresholds; timing varies with host load, frequency
  scaling, and backend availability.
