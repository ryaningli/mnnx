//! Execution backends mapped to MNN `MNNForwardType` values.
//!
//! `Backend` mirrors the MNN forward types accepted by the core shim. Selections
//! are passed to MNN unchanged; `mnnx` performs no Rust-side availability
//! filtering, and unavailable selections surface as MNN errors.

use mnnx_sys::ffi;

/// An MNN execution backend (`MNNForwardType`).
///
/// The discriminant values match MNN's `MNNForwardType` constants exactly.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// CPU backend (`MNN_FORWARD_CPU = 0`).
    Cpu = 0,
    /// Automatically choose a backend (`MNN_FORWARD_AUTO = 4`).
    Auto = 4,
    /// Metal backend (`MNN_FORWARD_METAL = 1`).
    Metal = 1,
    /// CUDA backend (`MNN_FORWARD_CUDA = 2`).
    Cuda = 2,
    /// OpenCL backend (`MNN_FORWARD_OPENCL = 3`).
    OpenCl = 3,
    /// OpenGL backend (`MNN_FORWARD_OPENGL = 6`).
    OpenGl = 6,
    /// Vulkan backend (`MNN_FORWARD_VULKAN = 7`).
    Vulkan = 7,
    /// NNAPI or CoreML backend (`MNN_FORWARD_NN = 5`).
    Nn = 5,
    /// Hexagon backend (`MNN_FORWARD_HEXAGON = 10`).
    Hexagon = 10,
    /// CPU extension backend (`MNN_FORWARD_CPU_EXTENSION = 13`).
    CpuExtension = 13,
    /// Moore Threads GPU backend (`MNN_FORWARD_MUSA = 15`).
    Musa = 15,
    /// Qualcomm QNN backend (`MNN_FORWARD_QNN = 16`).
    Qnn = 16,
}

impl Backend {
    /// Returns the lowercase MNN backend name.
    ///
    /// These are the names MNN configuration uses for `backend_type` values.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Auto => "auto",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::OpenCl => "opencl",
            Self::OpenGl => "opengl",
            Self::Vulkan => "vulkan",
            Self::Nn => "nn",
            Self::Hexagon => "hexagon",
            Self::CpuExtension => "cpu_extension",
            Self::Musa => "musa",
            Self::Qnn => "qnn",
        }
    }

    /// Returns the raw `MNNForwardType` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }

    /// Converts a raw `MNNForwardType` value back to a `Backend`.
    ///
    /// Returns `None` for forward types that are not part of the public
    /// `Backend` contract.
    pub(crate) fn from_raw(raw: i32) -> Option<Self> {
        match raw {
            value if value == ffi::MNNX_BACKEND_CPU as i32 => Some(Self::Cpu),
            value if value == ffi::MNNX_BACKEND_AUTO as i32 => Some(Self::Auto),
            value if value == ffi::MNNX_BACKEND_METAL as i32 => Some(Self::Metal),
            value if value == ffi::MNNX_BACKEND_CUDA as i32 => Some(Self::Cuda),
            value if value == ffi::MNNX_BACKEND_OPENCL as i32 => Some(Self::OpenCl),
            value if value == ffi::MNNX_BACKEND_OPENGL as i32 => Some(Self::OpenGl),
            value if value == ffi::MNNX_BACKEND_VULKAN as i32 => Some(Self::Vulkan),
            value if value == ffi::MNNX_BACKEND_NN as i32 => Some(Self::Nn),
            value if value == ffi::MNNX_BACKEND_HEXAGON as i32 => Some(Self::Hexagon),
            value if value == ffi::MNNX_BACKEND_CPU_EXTENSION as i32 => Some(Self::CpuExtension),
            value if value == ffi::MNNX_BACKEND_MUSA as i32 => Some(Self::Musa),
            value if value == ffi::MNNX_BACKEND_QNN as i32 => Some(Self::Qnn),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Backend; 12] = [
        Backend::Cpu,
        Backend::Auto,
        Backend::Metal,
        Backend::Cuda,
        Backend::OpenCl,
        Backend::OpenGl,
        Backend::Vulkan,
        Backend::Nn,
        Backend::Hexagon,
        Backend::CpuExtension,
        Backend::Musa,
        Backend::Qnn,
    ];

    #[test]
    fn raw_values_match_mnn_forward_types() {
        let expected = [
            (Backend::Cpu, 0),
            (Backend::Metal, 1),
            (Backend::Cuda, 2),
            (Backend::OpenCl, 3),
            (Backend::Auto, 4),
            (Backend::Nn, 5),
            (Backend::OpenGl, 6),
            (Backend::Vulkan, 7),
            (Backend::Hexagon, 10),
            (Backend::CpuExtension, 13),
            (Backend::Musa, 15),
            (Backend::Qnn, 16),
        ];
        for (backend, raw) in expected {
            assert_eq!(backend.as_raw(), raw);
            assert_eq!(Backend::from_raw(raw), Some(backend));
        }
    }

    #[test]
    fn round_trip_covers_every_variant() {
        for backend in ALL {
            assert_eq!(Backend::from_raw(backend.as_raw()), Some(backend));
        }
    }

    #[test]
    fn names_are_lowercase_mnn_names() {
        let expected = [
            (Backend::Cpu, "cpu"),
            (Backend::Auto, "auto"),
            (Backend::Metal, "metal"),
            (Backend::Cuda, "cuda"),
            (Backend::OpenCl, "opencl"),
            (Backend::OpenGl, "opengl"),
            (Backend::Vulkan, "vulkan"),
            (Backend::Nn, "nn"),
            (Backend::Hexagon, "hexagon"),
            (Backend::CpuExtension, "cpu_extension"),
            (Backend::Musa, "musa"),
            (Backend::Qnn, "qnn"),
        ];
        for (backend, name) in expected {
            assert_eq!(backend.name(), name);
        }
    }

    #[test]
    fn unknown_forward_types_do_not_round_trip() {
        assert_eq!(Backend::from_raw(8), None);
        assert_eq!(Backend::from_raw(-1), None);
    }
}
