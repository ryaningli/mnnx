//! Deterministic input generation for `mnnx-bench`.

use mnnx::{DType, Inputs, TensorInfo};

use crate::cli::InputPatternArg;
use crate::{AppResult, CliError};

/// Owned deterministic input buffers, one per session input.
#[derive(Debug)]
pub(crate) enum InputBuffer {
    Bool(Vec<bool>),
    Int8(Vec<i8>),
    UInt8(Vec<u8>),
    Int16(Vec<i16>),
    UInt16(Vec<u16>),
    Int32(Vec<i32>),
    UInt32(Vec<u32>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
}

impl InputBuffer {
    pub(crate) fn push_positional<'a>(&'a self, inputs: &mut Inputs<'a>) {
        match self {
            Self::Bool(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::Int8(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::UInt8(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::Int16(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::UInt16(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::Int32(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::UInt32(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::Int64(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::UInt64(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::Float32(values) => {
                inputs.push_positional(values.as_slice());
            }
            Self::Float64(values) => {
                inputs.push_positional(values.as_slice());
            }
        }
    }
}

pub(crate) fn build_input_buffers(
    infos: &[TensorInfo],
    pattern: InputPatternArg,
    seed: u64,
) -> AppResult<Vec<InputBuffer>> {
    infos
        .iter()
        .enumerate()
        .map(|(index, info)| build_input_buffer(info, pattern, mix_seed(seed, index as u64)))
        .collect()
}

fn mix_seed(seed: u64, index: u64) -> u64 {
    seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn build_input_buffer(
    info: &TensorInfo,
    pattern: InputPatternArg,
    seed: u64,
) -> AppResult<InputBuffer> {
    let len = info.element_count().ok_or_else(|| {
        CliError::new(format!(
            "input '{}' has unresolved shape {:?}",
            info.name(),
            info.shape().dims()
        ))
    })?;
    let mut rng = SplitMix64::new(seed);
    let buffer = match info.dtype() {
        DType::Bool => InputBuffer::Bool(collect_values(len, |index| {
            bool_sample(pattern, index, &mut rng)
        })?),
        DType::Int8 => InputBuffer::Int8(collect_values(len, |index| {
            int_sample(pattern, index, &mut rng) as i8
        })?),
        DType::UInt8 => InputBuffer::UInt8(collect_values(len, |index| {
            uint_sample(pattern, index, &mut rng) as u8
        })?),
        DType::Int16 => InputBuffer::Int16(collect_values(len, |index| {
            int_sample(pattern, index, &mut rng) as i16
        })?),
        DType::UInt16 => InputBuffer::UInt16(collect_values(len, |index| {
            uint_sample(pattern, index, &mut rng) as u16
        })?),
        DType::Int32 => InputBuffer::Int32(collect_values(len, |index| {
            int_sample(pattern, index, &mut rng) as i32
        })?),
        DType::UInt32 => InputBuffer::UInt32(collect_values(len, |index| {
            uint_sample(pattern, index, &mut rng) as u32
        })?),
        DType::Int64 => InputBuffer::Int64(collect_values(len, |index| {
            int_sample(pattern, index, &mut rng)
        })?),
        DType::UInt64 => InputBuffer::UInt64(collect_values(len, |index| {
            uint_sample(pattern, index, &mut rng)
        })?),
        DType::Float32 => InputBuffer::Float32(collect_values(len, |index| {
            float_sample(pattern, index, &mut rng) as f32
        })?),
        DType::Float64 => InputBuffer::Float64(collect_values(len, |index| {
            float_sample(pattern, index, &mut rng)
        })?),
        other => {
            return Err(CliError::new(format!(
                "input '{}' has dtype {other:?}, which this benchmark does not generate",
                info.name()
            )));
        }
    };
    Ok(buffer)
}

fn collect_values<T>(len: usize, mut make: impl FnMut(usize) -> T) -> AppResult<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|error| {
        CliError::new(format!("failed to allocate {len} input elements: {error}"))
    })?;
    for index in 0..len {
        values.push(make(index));
    }
    Ok(values)
}

fn bool_sample(pattern: InputPatternArg, index: usize, rng: &mut SplitMix64) -> bool {
    match pattern {
        InputPatternArg::Zeros => false,
        InputPatternArg::Ramp => index % 2 == 1,
        InputPatternArg::Random => rng.next_u64() & 1 == 1,
    }
}

fn int_sample(pattern: InputPatternArg, index: usize, rng: &mut SplitMix64) -> i64 {
    match pattern {
        InputPatternArg::Zeros => 0,
        InputPatternArg::Ramp => (index % 21) as i64 - 10,
        InputPatternArg::Random => (rng.next_u64() % 21) as i64 - 10,
    }
}

fn uint_sample(pattern: InputPatternArg, index: usize, rng: &mut SplitMix64) -> u64 {
    match pattern {
        InputPatternArg::Zeros => 0,
        InputPatternArg::Ramp => (index % 21) as u64,
        InputPatternArg::Random => rng.next_u64() % 21,
    }
}

fn float_sample(pattern: InputPatternArg, index: usize, rng: &mut SplitMix64) -> f64 {
    match pattern {
        InputPatternArg::Zeros => 0.0,
        InputPatternArg::Ramp => (index % 61) as f64 / 30.0 - 1.0,
        InputPatternArg::Random => rng.unit_f64() * 2.0 - 1.0,
    }
}

/// Small deterministic PRNG used only for reproducible benchmark inputs.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn unit_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mnnx::DimensionType;

    #[test]
    fn builds_deterministic_inputs() {
        let info = TensorInfo::new("input", [2, 3], DType::Float32, DimensionType::Nhwc);
        let ramp = build_input_buffer(&info, InputPatternArg::Ramp, 1).expect("ramp");
        let InputBuffer::Float32(values) = ramp else {
            panic!("expected float32 buffer");
        };
        assert_eq!(values.len(), 6);
        assert_eq!(values[0], -1.0);
        assert_eq!(values[1], (-29.0_f64 / 30.0) as f32);
        assert_eq!(values[5], (-25.0_f64 / 30.0) as f32);

        let zeros = build_input_buffer(&info, InputPatternArg::Zeros, 1).expect("zeros");
        let InputBuffer::Float32(values) = zeros else {
            panic!("expected float32 buffer");
        };
        assert!(values.iter().all(|&value| value == 0.0));

        let random_a = build_input_buffer(&info, InputPatternArg::Random, 7).expect("random");
        let random_b = build_input_buffer(&info, InputPatternArg::Random, 7).expect("random");
        let random_c = build_input_buffer(&info, InputPatternArg::Random, 8).expect("random");
        let InputBuffer::Float32(a) = random_a else {
            panic!("expected float32 buffer");
        };
        let InputBuffer::Float32(b) = random_b else {
            panic!("expected float32 buffer");
        };
        let InputBuffer::Float32(c) = random_c else {
            panic!("expected float32 buffer");
        };
        assert_eq!(a, b);
        assert_ne!(a, c);

        let bool_info = TensorInfo::new("mask", [4], DType::Bool, DimensionType::Nhwc);
        let bool_buffer =
            build_input_buffer(&bool_info, InputPatternArg::Ramp, 1).expect("bool ramp");
        let InputBuffer::Bool(values) = bool_buffer else {
            panic!("expected bool buffer");
        };
        assert_eq!(values, vec![false, true, false, true]);
    }

    #[test]
    fn rejects_dynamic_input_shapes() {
        let info = TensorInfo::new("x", [1, 3, -1], DType::Float32, DimensionType::Nhwc);
        assert!(build_input_buffer(&info, InputPatternArg::Ramp, 1).is_err());
    }
}
