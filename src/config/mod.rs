//! Interpreter and session configuration types.
//!
//! All configuration builders are `Option`-based. Unset fields are omitted when
//! options are applied so MNN's own defaults remain in effect.

mod session;

pub use session::{PathMode, SchedulePath, SessionConfig};

use std::path::{Path, PathBuf};

/// Backend precision mode mapped to MNN `BackendConfig::PrecisionMode`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    /// Normal precision (`MNNX_PRECISION_NORMAL = 0`).
    Normal = 0,
    /// High precision (`MNNX_PRECISION_HIGH = 1`).
    High = 1,
    /// Low precision (`MNNX_PRECISION_LOW = 2`).
    Low = 2,
    /// Low precision using bfloat16 (`MNNX_PRECISION_LOW_BF16 = 3`).
    LowBf16 = 3,
}

impl Precision {
    /// Returns the lowercase MNN configuration name (`"normal"`, `"high"`,
    /// `"low"`, or `"low_bf16"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::High => "high",
            Self::Low => "low",
            Self::LowBf16 => "low_bf16",
        }
    }

    /// Returns the raw `BackendConfig::PrecisionMode` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Backend power mode mapped to MNN `BackendConfig::PowerMode`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Power {
    /// Normal power mode (`MNNX_POWER_NORMAL = 0`).
    Normal = 0,
    /// High power mode (`MNNX_POWER_HIGH = 1`).
    High = 1,
    /// Low power mode (`MNNX_POWER_LOW = 2`).
    Low = 2,
}

impl Power {
    /// Returns the lowercase MNN configuration name (`"normal"`, `"high"`, or
    /// `"low"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::High => "high",
            Self::Low => "low",
        }
    }

    /// Returns the raw `BackendConfig::PowerMode` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Backend memory mode mapped to MNN `BackendConfig::MemoryMode`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Memory {
    /// Normal memory mode (`MNNX_MEMORY_NORMAL = 0`).
    Normal = 0,
    /// High memory mode (`MNNX_MEMORY_HIGH = 1`).
    High = 1,
    /// Low memory mode (`MNNX_MEMORY_LOW = 2`).
    Low = 2,
}

impl Memory {
    /// Returns the lowercase MNN configuration name (`"normal"`, `"high"`, or
    /// `"low"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::High => "high",
            Self::Low => "low",
        }
    }

    /// Returns the raw `BackendConfig::MemoryMode` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }
}

/// MNN interpreter session mode (`MNN::Interpreter::SessionMode`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionMode {
    /// Enable debug callbacks and operator information (`Session_Debug = 0`).
    Debug = 0,
    /// Release mode (`Session_Release = 1`).
    Release = 1,
    /// Session allocates input tensors (`Session_Input_Inside = 2`).
    InputInside = 2,
    /// User allocates input tensors (`Session_Input_User = 3`).
    InputUser = 3,
    /// Output tensors depend on the session (`Session_Output_Inside = 4`).
    OutputInside = 4,
    /// Output tensors can be separated from the session (`Session_Output_User = 5`).
    OutputUser = 5,
    /// Resize the session during creation (`Session_Resize_Direct = 6`).
    ResizeDirect = 6,
    /// Defer resizing (`Session_Resize_Defer = 7`).
    ResizeDefer = 7,
    /// Use the caller-selected backend (`Session_Backend_Fix = 8`).
    BackendFix = 8,
    /// Automatically select backends (`Session_Backend_Auto = 9`).
    BackendAuto = 9,
    /// Recycle static memory on resize (`Session_Memory_Collect = 10`).
    MemoryCollect = 10,
    /// Cache static memory between resizes (`Session_Memory_Cache = 11`).
    MemoryCache = 11,
    /// Disable code generation (`Session_Codegen_Disable = 12`).
    CodegenDisable = 12,
    /// Enable code generation (`Session_Codegen_Enable = 13`).
    CodegenEnable = 13,
    /// Enable resize tracing (`Session_Resize_Check = 14`).
    ///
    /// MNN applies this mode only to sessions that already exist, so setting
    /// it before session creation has no effect.
    ResizeCheck = 14,
    /// Enable resize optimization (`Session_Resize_Fix = 15`).
    ///
    /// MNN applies this mode only to sessions that already exist, so setting
    /// it before session creation has no effect.
    ResizeFix = 15,
    /// Trace or optimize module forwards separately (`Module_Forward_Separate = 16`).
    ///
    /// MNN's core interpreter mode group does not act on this variant.
    ModuleForwardSeparate = 16,
    /// Combine module forwards (`Module_Forward_Combine = 17`).
    ///
    /// MNN's core interpreter mode group does not act on this variant.
    ModuleForwardCombine = 17,
}

impl SessionMode {
    /// Returns the raw `MNN::Interpreter::SessionMode` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }
}

/// MNN interpreter session hint (`MNN::Interpreter::HintMode`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SessionHint {
    /// Maximum operator count for async tuning (`MAX_TUNING_NUMBER = 0`).
    MaxTuningNumber = 0,
    /// Strict model file validation (`STRICT_CHECK_MODEL = 1`).
    StrictCheckModel = 1,
    /// Memory allocator type (`MEM_ALLOCATOR_TYPE = 2`).
    MemAllocatorType = 2,
    /// Winograd candidate memory level (`WINOGRAD_MEMORY_LEVEL = 3`).
    WinogradMemoryLevel = 3,
    /// Geometry compute option mask (`GEOMETRY_COMPUTE_MASK = 4`).
    GeometryComputeMask = 4,
    /// Dynamic quantization options (`DYNAMIC_QUANT_OPTIONS = 5`).
    DynamicQuantOptions = 5,
    /// Little-core capacity percentage (`CPU_LITTLECORE_DECREASE_RATE = 6`).
    CpuLittleCoreDecreaseRate = 6,
    /// Attention options (`ATTENTION_OPTION = 7`).
    AttentionOption = 7,
    /// KVCache memory size limit (`KVCACHE_SIZE_LIMIT = 8`).
    KvcacheSizeLimit = 8,
    /// Encoder operators committed per batch (`OP_ENCODER_NUMBER_FOR_COMMIT = 9`).
    OpEncoderNumberForCommit = 9,
    /// KVCache information (`KVCACHE_INFO = 10`).
    ///
    /// MNN's scalar `setSessionHint` overload does not handle this hint.
    KvcacheInfo = 10,
    /// Memory-mapped file size in KB (`MMAP_FILE_SIZE = 11`).
    MmapFileSize = 11,
    /// Use cached memory mapping (`USE_CACHED_MMAP = 12`).
    UseCachedMmap = 12,
    /// Module load thread count (`INIT_THREAD_NUMBER = 13`).
    InitThreadNumber = 13,
    /// CPU core identifiers (`CPU_CORE_IDS = 14`).
    ///
    /// MNN's scalar `setSessionHint` overload does not handle this hint; it
    /// requires the pointer/size overload, which is not bound.
    CpuCoreIds = 14,
    /// CPU SME2 instruction option (`CPU_SME2_INSTRUCTIONS = 15`).
    CpuSme2Instructions = 15,
    /// Enable KleidiAI (`CPU_ENABLE_KLEIDIAI = 16`).
    CpuEnableKleidiAi = 16,
    /// CPU SME2 NEON division ratio (`CPU_SME2_NEON_DIVISION_RATIO = 17`).
    CpuSme2NeonDivisionRatio = 17,
}

impl SessionHint {
    /// Returns the raw `MNN::Interpreter::HintMode` value.
    pub(crate) fn as_raw(self) -> i32 {
        self as i32
    }
}

/// Ordered interpreter options applied before sessions are created.
///
/// Modes and hints are stored in insertion order and only emit values the
/// caller set; an empty `InterpreterOptions` leaves every MNN default intact.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InterpreterOptions {
    modes: Vec<SessionMode>,
    hints: Vec<(SessionHint, i32)>,
    cache_file: Option<PathBuf>,
    external_file: Option<PathBuf>,
}

impl InterpreterOptions {
    /// Creates empty interpreter options with no modes, hints, or paths.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a session mode in insertion order.
    pub fn with_mode(mut self, mode: SessionMode) -> Self {
        self.modes.push(mode);
        self
    }

    /// Appends a session hint with its value in insertion order.
    pub fn with_hint(mut self, hint: SessionHint, value: i32) -> Self {
        self.hints.push((hint, value));
        self
    }

    /// Sets the MNN cache file path.
    pub fn with_cache_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.cache_file = Some(path.into());
        self
    }

    /// Sets the MNN external data file path.
    pub fn with_external_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.external_file = Some(path.into());
        self
    }

    /// Returns the configured session modes in insertion order.
    pub fn modes(&self) -> &[SessionMode] {
        &self.modes
    }

    /// Returns the configured session hints in insertion order.
    pub fn hints(&self) -> &[(SessionHint, i32)] {
        &self.hints
    }

    /// Returns the configured cache file path, if set.
    pub fn cache_file(&self) -> Option<&Path> {
        self.cache_file.as_deref()
    }

    /// Returns the configured external file path, if set.
    pub fn external_file(&self) -> Option<&Path> {
        self.external_file.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_config_enums_map_to_mnn_values() {
        assert_eq!(Precision::Normal.as_raw(), 0);
        assert_eq!(Precision::High.as_raw(), 1);
        assert_eq!(Precision::Low.as_raw(), 2);
        assert_eq!(Precision::LowBf16.as_raw(), 3);
        assert_eq!(Precision::Normal.name(), "normal");
        assert_eq!(Precision::LowBf16.name(), "low_bf16");

        assert_eq!(Power::Normal.as_raw(), 0);
        assert_eq!(Power::High.as_raw(), 1);
        assert_eq!(Power::Low.as_raw(), 2);
        assert_eq!(Power::High.name(), "high");

        assert_eq!(Memory::Normal.as_raw(), 0);
        assert_eq!(Memory::High.as_raw(), 1);
        assert_eq!(Memory::Low.as_raw(), 2);
        assert_eq!(Memory::Low.name(), "low");
    }

    #[test]
    fn session_modes_map_to_mnn_values_in_order() {
        let modes = [
            (SessionMode::Debug, 0),
            (SessionMode::Release, 1),
            (SessionMode::InputInside, 2),
            (SessionMode::InputUser, 3),
            (SessionMode::OutputInside, 4),
            (SessionMode::OutputUser, 5),
            (SessionMode::ResizeDirect, 6),
            (SessionMode::ResizeDefer, 7),
            (SessionMode::BackendFix, 8),
            (SessionMode::BackendAuto, 9),
            (SessionMode::MemoryCollect, 10),
            (SessionMode::MemoryCache, 11),
            (SessionMode::CodegenDisable, 12),
            (SessionMode::CodegenEnable, 13),
            (SessionMode::ResizeCheck, 14),
            (SessionMode::ResizeFix, 15),
            (SessionMode::ModuleForwardSeparate, 16),
            (SessionMode::ModuleForwardCombine, 17),
        ];
        for (mode, raw) in modes {
            assert_eq!(mode.as_raw(), raw);
        }
    }

    #[test]
    fn session_hints_map_to_mnn_values_in_order() {
        let hints = [
            (SessionHint::MaxTuningNumber, 0),
            (SessionHint::StrictCheckModel, 1),
            (SessionHint::MemAllocatorType, 2),
            (SessionHint::WinogradMemoryLevel, 3),
            (SessionHint::GeometryComputeMask, 4),
            (SessionHint::DynamicQuantOptions, 5),
            (SessionHint::CpuLittleCoreDecreaseRate, 6),
            (SessionHint::AttentionOption, 7),
            (SessionHint::KvcacheSizeLimit, 8),
            (SessionHint::OpEncoderNumberForCommit, 9),
            (SessionHint::KvcacheInfo, 10),
            (SessionHint::MmapFileSize, 11),
            (SessionHint::UseCachedMmap, 12),
            (SessionHint::InitThreadNumber, 13),
            (SessionHint::CpuCoreIds, 14),
            (SessionHint::CpuSme2Instructions, 15),
            (SessionHint::CpuEnableKleidiAi, 16),
            (SessionHint::CpuSme2NeonDivisionRatio, 17),
        ];
        for (hint, raw) in hints {
            assert_eq!(hint.as_raw(), raw);
        }
    }

    #[test]
    fn empty_interpreter_options_leave_every_field_unset() {
        let options = InterpreterOptions::new();
        assert!(options.modes().is_empty());
        assert!(options.hints().is_empty());
        assert_eq!(options.cache_file(), None);
        assert_eq!(options.external_file(), None);
        assert_eq!(options, InterpreterOptions::default());
    }

    #[test]
    fn interpreter_options_preserve_insertion_order() {
        let options = InterpreterOptions::new()
            .with_mode(SessionMode::Debug)
            .with_hint(SessionHint::MaxTuningNumber, 7)
            .with_mode(SessionMode::Release)
            .with_hint(SessionHint::StrictCheckModel, 0)
            .with_hint(SessionHint::MaxTuningNumber, 3)
            .with_cache_file("cache.mnncache")
            .with_external_file("weights.external");

        assert_eq!(options.modes(), &[SessionMode::Debug, SessionMode::Release]);
        assert_eq!(
            options.hints(),
            &[
                (SessionHint::MaxTuningNumber, 7),
                (SessionHint::StrictCheckModel, 0),
                (SessionHint::MaxTuningNumber, 3),
            ]
        );
        assert_eq!(options.cache_file(), Some(Path::new("cache.mnncache")));
        assert_eq!(options.external_file(), Some(Path::new("weights.external")));
    }
}
