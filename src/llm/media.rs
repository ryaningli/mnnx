//! Media descriptors for MNN-LLM multimodal prompts.
//!
//! [`ImageInput`] and [`AudioInput`] carry validated media descriptors;
//! materialization into MNN `PromptImagePart`/`PromptAudioPart` values happens
//! in the C shim. Rust validation is limited to C-string/path encoding, length
//! and integer-range checks, and finite PCM samples. Constructors never check
//! file existence, decode images, parse WAV data, or inspect prompt markers.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::ptr;

use mnnx_sys::ffi as sys;

use crate::error::{Error, Result};

use super::ffi;

#[derive(Debug, Clone)]
enum ImageKind {
    Path(CString),
    Rgb8 {
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
    Encoded(Vec<u8>),
}

/// A validated image input for a multimodal prompt.
///
/// Constructors validate only path/C-string encoding, RGB8 dimension and
/// length bounds, and encoded-byte length. They do not check whether files
/// exist or decode image data; MNN performs image loading and decoding.
#[derive(Debug, Clone)]
pub struct ImageInput {
    kind: ImageKind,
}

impl ImageInput {
    /// Creates an image input backed by a file path.
    ///
    /// The path is validated for encoding and interior NUL bytes only; file
    /// existence and image decoding are left to MNN.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the path contains an interior NUL
    /// (or is not valid UTF-8 on non-Unix targets).
    pub fn from_path(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let encoded = ffi::path_cstring(&path)?;
        Ok(Self {
            kind: ImageKind::Path(encoded),
        })
    }

    /// Creates an image input from packed RGB8 pixel bytes.
    ///
    /// `width` and `height` must be non-zero and fit MNN's `i32` range;
    /// `pixels` must contain exactly `width * height * 3` bytes.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when a dimension is zero or outside
    /// MNN's `i32` range, the byte count overflows, or `pixels.len()` does not
    /// equal `width * height * 3`.
    pub fn from_rgb8(width: u32, height: u32, pixels: impl Into<Vec<u8>>) -> Result<Self> {
        let pixels = pixels.into();
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(Error::invalid_argument());
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|count| count.checked_mul(3))
            .ok_or_else(Error::invalid_argument)?;
        if pixels.len() != expected {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            kind: ImageKind::Rgb8 {
                width,
                height,
                pixels,
            },
        })
    }

    /// Creates an image input from encoded image bytes.
    ///
    /// The bytes are validated for non-zero length and MNN's `i32` length
    /// range only; decoding is left to MNN.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `bytes` is empty or longer than
    /// `i32::MAX` bytes.
    pub fn from_encoded_bytes(bytes: impl Into<Vec<u8>>) -> Result<Self> {
        let bytes = bytes.into();
        if bytes.is_empty() || bytes.len() > i32::MAX as usize {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            kind: ImageKind::Encoded(bytes),
        })
    }

    fn raw_input(&self) -> sys::MnnxLlmMediaInput {
        let mut raw = sys::MnnxLlmMediaInput::default();
        match &self.kind {
            ImageKind::Path(path) => {
                raw.kind = sys::MNNX_LLM_MEDIA_IMAGE_PATH as i32;
                raw.path = path.as_ptr();
            }
            ImageKind::Rgb8 {
                width,
                height,
                pixels,
            } => {
                raw.kind = sys::MNNX_LLM_MEDIA_IMAGE_RGB8 as i32;
                raw.width = *width;
                raw.height = *height;
                raw.bytes = pixels.as_ptr();
                raw.byte_count = pixels.len();
            }
            ImageKind::Encoded(bytes) => {
                raw.kind = sys::MNNX_LLM_MEDIA_IMAGE_ENCODED as i32;
                raw.bytes = bytes.as_ptr();
                raw.byte_count = bytes.len();
            }
        }
        raw
    }
}

#[derive(Debug, Clone)]
enum AudioKind {
    WavPath(CString),
    Pcm(Vec<f32>),
}

/// A validated audio input for a multimodal prompt.
///
/// Constructors validate only path encoding, PCM length bounds, and finite PCM
/// samples. WAV loading and resampling are owned by MNN; sample rate is owned
/// by MNN.
#[derive(Debug, Clone)]
pub struct AudioInput {
    kind: AudioKind,
}

impl AudioInput {
    /// Creates an audio input backed by a WAV file path.
    ///
    /// The path is validated for encoding and interior NUL bytes only; file
    /// existence and WAV decoding/resampling are left to MNN.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the path contains an interior NUL
    /// (or is not valid UTF-8 on non-Unix targets).
    pub fn from_wav_path(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let encoded = ffi::path_cstring(&path)?;
        Ok(Self {
            kind: AudioKind::WavPath(encoded),
        })
    }

    /// Creates an audio input from float32 PCM samples.
    ///
    /// The sample slice must be non-empty, fit MNN's `i32` sample-count range,
    /// and contain only finite values.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `samples` is empty, longer than
    /// `i32::MAX` samples, or contains a non-finite value.
    pub fn from_pcm_f32(samples: impl Into<Vec<f32>>) -> Result<Self> {
        let samples = samples.into();
        if samples.is_empty() || samples.len() > i32::MAX as usize {
            return Err(Error::invalid_argument());
        }
        if !samples.iter().all(|sample| sample.is_finite()) {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            kind: AudioKind::Pcm(samples),
        })
    }

    fn raw_input(&self) -> sys::MnnxLlmMediaInput {
        let mut raw = sys::MnnxLlmMediaInput::default();
        match &self.kind {
            AudioKind::WavPath(path) => {
                raw.kind = sys::MNNX_LLM_MEDIA_AUDIO_WAV_PATH as i32;
                raw.path = path.as_ptr();
            }
            AudioKind::Pcm(samples) => {
                raw.kind = sys::MNNX_LLM_MEDIA_AUDIO_PCM_F32 as i32;
                raw.samples = samples.as_ptr();
                raw.sample_count = samples.len();
            }
        }
        raw
    }
}

/// A keyed multimodal prompt for MNN-LLM tokenization.
///
/// The prompt template is forwarded verbatim; MNN owns marker matching,
/// media-key correspondence, and template rendering.
#[derive(Debug, Clone)]
pub struct MediaPrompt {
    template: String,
    images: BTreeMap<String, ImageInput>,
    audios: BTreeMap<String, AudioInput>,
}

impl MediaPrompt {
    /// Creates an empty media prompt with the given template string.
    pub fn new(template: impl Into<String>) -> Self {
        Self {
            template: template.into(),
            images: BTreeMap::new(),
            audios: BTreeMap::new(),
        }
    }

    /// Inserts an image under `key`, replacing any previous image with the same
    /// key.
    ///
    /// Key encoding is validated when the prompt is prepared for multimodal
    /// tokenization.
    pub fn with_image(mut self, key: impl Into<String>, image: ImageInput) -> Self {
        self.images.insert(key.into(), image);
        self
    }

    /// Inserts an audio input under `key`, replacing any previous audio with
    /// the same key.
    ///
    /// Key encoding is validated when the prompt is prepared for multimodal
    /// tokenization.
    pub fn with_audio(mut self, key: impl Into<String>, audio: AudioInput) -> Self {
        self.audios.insert(key.into(), audio);
        self
    }

    /// Returns the prompt template string.
    pub fn template(&self) -> &str {
        &self.template
    }

    /// Returns the keyed image inputs in key order.
    pub fn images(&self) -> &BTreeMap<String, ImageInput> {
        &self.images
    }

    /// Returns the keyed audio inputs in key order.
    pub fn audios(&self) -> &BTreeMap<String, AudioInput> {
        &self.audios
    }

    /// Builds the shim prompt descriptor while keeping all pointers valid.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when the template or a media key
    /// contains an interior NUL byte.
    pub(crate) fn prepare(&self) -> Result<PreparedMediaPrompt<'_>> {
        let template = ffi::c_string(&self.template)?;
        let image_keys = ffi::CStringArray::from_strings(self.images.keys().map(String::as_str))?;
        let images = self
            .images
            .values()
            .map(ImageInput::raw_input)
            .collect::<Vec<_>>();
        let audio_keys = ffi::CStringArray::from_strings(self.audios.keys().map(String::as_str))?;
        let audios = self
            .audios
            .values()
            .map(AudioInput::raw_input)
            .collect::<Vec<_>>();
        Ok(PreparedMediaPrompt {
            template,
            image_keys,
            images,
            audio_keys,
            audios,
            _borrow: PhantomData,
        })
    }
}

/// Owns the ABI-ready form of a [`MediaPrompt`].
pub(crate) struct PreparedMediaPrompt<'a> {
    template: CString,
    image_keys: ffi::CStringArray,
    images: Vec<sys::MnnxLlmMediaInput>,
    audio_keys: ffi::CStringArray,
    audios: Vec<sys::MnnxLlmMediaInput>,
    _borrow: PhantomData<&'a MediaPrompt>,
}

impl PreparedMediaPrompt<'_> {
    /// Returns the shim descriptor whose pointers stay valid while `self` and
    /// the borrowed prompt live.
    pub(crate) fn raw(&self) -> sys::MnnxLlmMediaPrompt {
        sys::MnnxLlmMediaPrompt {
            prompt_template: self.template.as_ptr(),
            image_keys: self.image_keys.ffi_ptr(),
            images: if self.images.is_empty() {
                ptr::null()
            } else {
                self.images.as_ptr()
            },
            image_count: self.image_keys.len(),
            audio_keys: self.audio_keys.ffi_ptr(),
            audios: if self.audios.is_empty() {
                ptr::null()
            } else {
                self.audios.as_ptr()
            },
            audio_count: self.audio_keys.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;
    use std::slice;

    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn image_path_does_not_check_existence_or_encoding_beyond_c_string() {
        assert!(ImageInput::from_path("/definitely/missing/image.png").is_ok());
        assert!(ImageInput::from_path("").is_ok());

        let error = ImageInput::from_path("bad\0image.png").expect_err("NUL path");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn image_rgb8_validates_dimensions_and_byte_length() {
        let image = ImageInput::from_rgb8(2, 2, vec![0_u8; 12]).expect("2x2 RGB8");
        let raw = image.raw_input();
        assert_eq!(raw.kind, sys::MNNX_LLM_MEDIA_IMAGE_RGB8 as i32);
        assert_eq!(raw.width, 2);
        assert_eq!(raw.height, 2);
        assert_eq!(raw.byte_count, 12);
        assert!(!raw.bytes.is_null());

        let invalid = [
            (0, 2, vec![0_u8; 0]),
            (2, 0, vec![0_u8; 0]),
            (u32::MAX, 1, vec![0_u8; 3]),
            (i32::MAX as u32 + 1, 1, vec![0_u8; 3]),
            (1, i32::MAX as u32 + 1, vec![0_u8; 3]),
            (2, 2, vec![0_u8; 11]),
            (i32::MAX as u32, i32::MAX as u32, Vec::new()),
        ];
        for (width, height, pixels) in invalid {
            let error = ImageInput::from_rgb8(width, height, pixels)
                .expect_err("invalid RGB8 input must be rejected");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert_eq!(error.raw_code(), -1);
        }
    }

    #[test]
    fn image_encoded_bytes_validate_length() {
        let image = ImageInput::from_encoded_bytes(vec![1_u8, 2, 3]).expect("encoded");
        let raw = image.raw_input();
        assert_eq!(raw.kind, sys::MNNX_LLM_MEDIA_IMAGE_ENCODED as i32);
        assert_eq!(raw.byte_count, 3);
        assert!(!raw.bytes.is_null());

        let error = ImageInput::from_encoded_bytes(Vec::<u8>::new())
            .expect_err("empty encoded image must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn audio_wav_path_does_not_check_existence_or_encoding_beyond_c_string() {
        assert!(AudioInput::from_wav_path("/definitely/missing/audio.wav").is_ok());
        assert!(AudioInput::from_wav_path("").is_ok());

        let error = AudioInput::from_wav_path("bad\0audio.wav").expect_err("NUL path");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }

    #[test]
    fn audio_pcm_requires_non_empty_finite_samples() {
        let audio =
            AudioInput::from_pcm_f32(vec![-1.0_f32, 0.0, 1.0, f32::MAX]).expect("finite PCM");
        let raw = audio.raw_input();
        assert_eq!(raw.kind, sys::MNNX_LLM_MEDIA_AUDIO_PCM_F32 as i32);
        assert_eq!(raw.sample_count, 4);
        assert!(!raw.samples.is_null());

        let error =
            AudioInput::from_pcm_f32(Vec::<f32>::new()).expect_err("empty PCM must be rejected");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let error = AudioInput::from_pcm_f32(vec![0.0_f32, bad])
                .expect_err("non-finite PCM must be rejected");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert_eq!(error.raw_code(), -1);
        }
    }

    #[test]
    fn prompt_builder_exposes_template_and_keyed_media() {
        let image = ImageInput::from_encoded_bytes(vec![1_u8]).unwrap();
        let replacement = ImageInput::from_encoded_bytes(vec![2_u8]).unwrap();
        let audio = AudioInput::from_pcm_f32(vec![0.5_f32]).unwrap();

        let prompt = MediaPrompt::new("template")
            .with_image("image", image)
            .with_image("image", replacement)
            .with_audio("audio", audio);

        assert_eq!(prompt.template(), "template");
        assert_eq!(prompt.images().len(), 1);
        assert_eq!(prompt.images().keys().next().unwrap(), "image");
        assert_eq!(prompt.audios().len(), 1);
        assert_eq!(prompt.audios().keys().next().unwrap(), "audio");
    }

    #[test]
    fn prepare_builds_keyed_media_descriptors_in_key_order() {
        let prompt = MediaPrompt::new("template .image .audio")
            .with_image(
                "z_image",
                ImageInput::from_path("/models/image.png").unwrap(),
            )
            .with_image(
                "a_image",
                ImageInput::from_rgb8(1, 1, vec![7_u8, 8, 9]).unwrap(),
            )
            .with_image(
                "m_image",
                ImageInput::from_encoded_bytes(vec![4_u8, 5]).unwrap(),
            )
            .with_audio(
                "z_audio",
                AudioInput::from_wav_path("/models/audio.wav").unwrap(),
            )
            .with_audio(
                "a_audio",
                AudioInput::from_pcm_f32(vec![0.25_f32, -0.5]).unwrap(),
            );

        let prepared = prompt.prepare().expect("prompt prepares");
        let raw = prepared.raw();

        // SAFETY: `prepared` owns the NUL-terminated template for its lifetime.
        let template = unsafe { CStr::from_ptr(raw.prompt_template) };
        assert_eq!(template.to_str().unwrap(), "template .image .audio");
        assert_eq!(raw.image_count, 3);
        assert_eq!(raw.audio_count, 2);

        // SAFETY: `prepared` owns the key pointer arrays and input entries for
        // counts reported by the raw descriptor.
        let keys = unsafe { slice::from_raw_parts(raw.image_keys, raw.image_count) };
        let key_strings: Vec<&str> = keys
            .iter()
            .map(|&pointer| {
                // SAFETY: each key pointer is a live NUL-terminated C string
                // owned by `prepared`.
                unsafe { CStr::from_ptr(pointer) }.to_str().unwrap()
            })
            .collect();
        assert_eq!(key_strings, vec!["a_image", "m_image", "z_image"]);

        // SAFETY: `images` points to `image_count` initialized descriptors.
        let images = unsafe { slice::from_raw_parts(raw.images, raw.image_count) };

        assert_eq!(images[0].kind, sys::MNNX_LLM_MEDIA_IMAGE_RGB8 as i32);
        assert_eq!((images[0].width, images[0].height), (1, 1));
        assert_eq!(images[0].byte_count, 3);
        // SAFETY: the RGB8 descriptor points to live pixel bytes in the prompt.
        let rgb = unsafe { slice::from_raw_parts(images[0].bytes, images[0].byte_count) };
        assert_eq!(rgb, &[7, 8, 9]);

        assert_eq!(images[1].kind, sys::MNNX_LLM_MEDIA_IMAGE_ENCODED as i32);
        assert_eq!(images[1].byte_count, 2);
        // SAFETY: the encoded descriptor points to live bytes in the prompt.
        let encoded = unsafe { slice::from_raw_parts(images[1].bytes, images[1].byte_count) };
        assert_eq!(encoded, &[4, 5]);

        assert_eq!(images[2].kind, sys::MNNX_LLM_MEDIA_IMAGE_PATH as i32);
        // SAFETY: the path descriptor points to a live NUL-terminated string.
        let image_path = unsafe { CStr::from_ptr(images[2].path) };
        assert_eq!(image_path.to_str().unwrap(), "/models/image.png");

        // SAFETY: `prepared` owns the audio key pointer array and entries.
        let audio_keys = unsafe { slice::from_raw_parts(raw.audio_keys, raw.audio_count) };
        let audio_key_strings: Vec<&str> = audio_keys
            .iter()
            .map(|&pointer| {
                // SAFETY: each key pointer is a live NUL-terminated C string.
                unsafe { CStr::from_ptr(pointer) }.to_str().unwrap()
            })
            .collect();
        assert_eq!(audio_key_strings, vec!["a_audio", "z_audio"]);

        // SAFETY: `audios` points to `audio_count` initialized descriptors.
        let audios = unsafe { slice::from_raw_parts(raw.audios, raw.audio_count) };

        assert_eq!(audios[0].kind, sys::MNNX_LLM_MEDIA_AUDIO_PCM_F32 as i32);
        assert_eq!(audios[0].sample_count, 2);
        // SAFETY: the PCM descriptor points to live sample data in the prompt.
        let samples = unsafe { slice::from_raw_parts(audios[0].samples, audios[0].sample_count) };
        assert_eq!(samples, &[0.25, -0.5]);

        assert_eq!(audios[1].kind, sys::MNNX_LLM_MEDIA_AUDIO_WAV_PATH as i32);
        // SAFETY: the WAV descriptor points to a live NUL-terminated string.
        let audio_path = unsafe { CStr::from_ptr(audios[1].path) };
        assert_eq!(audio_path.to_str().unwrap(), "/models/audio.wav");
    }

    #[test]
    fn prepare_rejects_nul_in_template_or_keys() {
        let error = MediaPrompt::new("bad\0template")
            .prepare()
            .err()
            .expect("NUL template must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);

        let error = MediaPrompt::new("template")
            .with_image("bad\0key", ImageInput::from_path("/image.png").unwrap())
            .prepare()
            .err()
            .expect("NUL image key must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);

        let error = MediaPrompt::new("template")
            .with_audio("bad\0key", AudioInput::from_wav_path("/audio.wav").unwrap())
            .prepare()
            .err()
            .expect("NUL audio key must fail");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn empty_prompt_prepares_with_null_media_arrays() {
        let prompt = MediaPrompt::new("template");
        let prepared = prompt.prepare().expect("empty prompt prepares");
        let raw = prepared.raw();
        assert!(!raw.prompt_template.is_null());
        assert!(raw.image_keys.is_null());
        assert!(raw.images.is_null());
        assert_eq!(raw.image_count, 0);
        assert!(raw.audio_keys.is_null());
        assert!(raw.audios.is_null());
        assert_eq!(raw.audio_count, 0);
    }
}
