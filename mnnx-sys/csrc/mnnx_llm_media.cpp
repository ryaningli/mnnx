#include "mnnx_llm_internal.hpp"

#include <cv/imgcodecs.hpp>
#include <cv/imgproc/color.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using MNN::Express::VARP;
using MNN::Transformer::MultimodalPrompt;
using MNN::Transformer::PromptAudioPart;
using MNN::Transformer::PromptImagePart;

MnnxStatus image_from_var(VARP image, PromptImagePart& out) {
    if (!image.get() || image->getInfo() == nullptr) {
        return MNNX_ERROR_MEDIA_DECODE;
    }
    const auto& dims = image->getInfo()->dim;
    if (dims.size() != 3 || dims[0] <= 0 || dims[1] <= 0 || dims[2] != 3) {
        return MNNX_ERROR_MEDIA_DECODE;
    }
    out.image_data = std::move(image);
    out.height = dims[0];
    out.width = dims[1];
    return MNNX_OK;
}

MnnxStatus build_image_part(const MnnxLlmMediaInput& input,
                            PromptImagePart& out) {
    out = PromptImagePart{};
    switch (input.kind) {
    case MNNX_LLM_MEDIA_IMAGE_PATH: {
        if (input.path == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        VARP image =
            MNN::CV::imread(std::string(input.path), MNN::CV::IMREAD_COLOR);
        return image_from_var(std::move(image), out);
    }
    case MNNX_LLM_MEDIA_IMAGE_ENCODED: {
        if (input.bytes == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        if (input.byte_count == 0 ||
            input.byte_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        std::vector<uint8_t> buffer(input.bytes, input.bytes + input.byte_count);
        VARP image =
            MNN::CV::imdecode(buffer, MNN::CV::IMREAD_COLOR);
        return image_from_var(std::move(image), out);
    }
    case MNNX_LLM_MEDIA_IMAGE_RGB8: {
        if (input.bytes == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        if (input.width == 0 || input.height == 0) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        if (input.width >
                static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
            input.height >
                static_cast<uint32_t>(std::numeric_limits<int>::max())) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        const size_t width = static_cast<size_t>(input.width);
        const size_t height = static_cast<size_t>(input.height);
        if (height > std::numeric_limits<size_t>::max() / width) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        const size_t pixel_count = width * height;
        if (pixel_count > std::numeric_limits<size_t>::max() / 3) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        const size_t required_bytes = pixel_count * 3;
        if (input.byte_count != required_bytes) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        VARP rgb = MNN::Express::_Input(
            {static_cast<int>(height), static_cast<int>(width), 3},
            MNN::Express::NHWC, halide_type_of<uint8_t>());
        if (!rgb.get() || rgb->getInfo() == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        uint8_t* destination = rgb->writeMap<uint8_t>();
        if (destination == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        std::memcpy(destination, input.bytes, required_bytes);
        VARP bgr = MNN::CV::cvtColor(rgb, MNN::CV::COLOR_RGB2BGR);
        if (!bgr.get() || bgr->getInfo() == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        out.image_data = std::move(bgr);
        out.width = static_cast<int>(width);
        out.height = static_cast<int>(height);
        return MNNX_OK;
    }
    default:
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
}

MnnxStatus build_audio_part(const MnnxLlmMediaInput& input,
                            PromptAudioPart& out) {
    out = PromptAudioPart{};
    switch (input.kind) {
    case MNNX_LLM_MEDIA_AUDIO_WAV_PATH: {
        if (input.path == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        out.file_path = input.path;
        return MNNX_OK;
    }
    case MNNX_LLM_MEDIA_AUDIO_PCM_F32: {
        if (input.samples == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        if (input.sample_count == 0 ||
            input.sample_count >
                static_cast<size_t>(std::numeric_limits<int>::max()) ||
            input.sample_count >
                std::numeric_limits<size_t>::max() / sizeof(float)) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < input.sample_count; ++i) {
            if (!std::isfinite(input.samples[i])) {
                return MNNX_ERROR_INVALID_ARGUMENT;
            }
        }
        VARP waveform = MNN::Express::_Input(
            {static_cast<int>(input.sample_count)}, MNN::Express::NHWC);
        if (!waveform.get() || waveform->getInfo() == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        float* destination = waveform->writeMap<float>();
        if (destination == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        std::memcpy(destination, input.samples,
                    input.sample_count * sizeof(float));
        out.waveform = std::move(waveform);
        return MNNX_OK;
    }
    default:
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
}

MnnxStatus validate_image_input(const MnnxLlmMediaInput& input) {
    switch (input.kind) {
    case MNNX_LLM_MEDIA_IMAGE_PATH:
        return input.path == nullptr ? MNNX_ERROR_NULL_POINTER : MNNX_OK;
    case MNNX_LLM_MEDIA_IMAGE_ENCODED:
        if (input.bytes == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        if (input.byte_count == 0 ||
            input.byte_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        return MNNX_OK;
    case MNNX_LLM_MEDIA_IMAGE_RGB8: {
        if (input.bytes == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        if (input.width == 0 || input.height == 0 ||
            input.width >
                static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
            input.height >
                static_cast<uint32_t>(std::numeric_limits<int>::max())) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        const size_t width = static_cast<size_t>(input.width);
        const size_t height = static_cast<size_t>(input.height);
        if (height > std::numeric_limits<size_t>::max() / width) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        const size_t pixel_count = width * height;
        if (pixel_count > std::numeric_limits<size_t>::max() / 3 ||
            input.byte_count != pixel_count * 3) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        return MNNX_OK;
    }
    default:
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
}

MnnxStatus validate_audio_input(const MnnxLlmMediaInput& input) {
    switch (input.kind) {
    case MNNX_LLM_MEDIA_AUDIO_WAV_PATH:
        return input.path == nullptr ? MNNX_ERROR_NULL_POINTER : MNNX_OK;
    case MNNX_LLM_MEDIA_AUDIO_PCM_F32:
        if (input.samples == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        if (input.sample_count == 0 ||
            input.sample_count >
                static_cast<size_t>(std::numeric_limits<int>::max()) ||
            input.sample_count >
                std::numeric_limits<size_t>::max() / sizeof(float)) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < input.sample_count; ++i) {
            if (!std::isfinite(input.samples[i])) {
                return MNNX_ERROR_INVALID_ARGUMENT;
            }
        }
        return MNNX_OK;
    default:
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
}

MnnxStatus validate_prompt(const MnnxLlmMediaPrompt& prompt) {
    if (prompt.prompt_template == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (prompt.image_count > 0 &&
        (prompt.image_keys == nullptr || prompt.images == nullptr)) {
        return MNNX_ERROR_NULL_POINTER;
    }
    for (size_t i = 0; i < prompt.image_count; ++i) {
        if (prompt.image_keys[i] == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        const MnnxStatus status = validate_image_input(prompt.images[i]);
        if (status != MNNX_OK) {
            return status;
        }
    }
    if (prompt.audio_count > 0 &&
        (prompt.audio_keys == nullptr || prompt.audios == nullptr)) {
        return MNNX_ERROR_NULL_POINTER;
    }
    for (size_t i = 0; i < prompt.audio_count; ++i) {
        if (prompt.audio_keys[i] == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        const MnnxStatus status = validate_audio_input(prompt.audios[i]);
        if (status != MNNX_OK) {
            return status;
        }
    }
    return MNNX_OK;
}

MnnxStatus materialize_prompt(const MnnxLlmMediaPrompt& prompt,
                              MultimodalPrompt& out) {
    out.prompt_template = prompt.prompt_template;
    for (size_t i = 0; i < prompt.image_count; ++i) {
        PromptImagePart part;
        const MnnxStatus status = build_image_part(prompt.images[i], part);
        if (status != MNNX_OK) {
            return status;
        }
        out.images[std::string(prompt.image_keys[i])] = std::move(part);
    }
    for (size_t i = 0; i < prompt.audio_count; ++i) {
        PromptAudioPart part;
        const MnnxStatus status = build_audio_part(prompt.audios[i], part);
        if (status != MNNX_OK) {
            return status;
        }
        out.audios[std::string(prompt.audio_keys[i])] = std::move(part);
    }
    return MNNX_OK;
}

} // namespace

MnnxStatus mnnx_internal_validate_prompt(const MnnxLlmMediaPrompt& prompt) {
    return validate_prompt(prompt);
}

MnnxStatus mnnx_internal_materialize_prompt(
    const MnnxLlmMediaPrompt& prompt,
    MNN::Transformer::MultimodalPrompt& out) {
    return materialize_prompt(prompt, out);
}

extern "C" MnnxStatus mnnx_llm_tokenizer_encode_multimodal(
    MnnxLlm* llm, const MnnxLlmMediaPrompt* prompt, bool add_special_tokens,
    MnnxTokenBuffer* out_tokens) {
    if (out_tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_tokens(out_tokens);
    const MnnxStatus handle_ready = mnnx_internal_require_llm(llm, false);
    if (handle_ready != MNNX_OK) {
        return handle_ready;
    }
    if (prompt == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        const MnnxStatus validated = mnnx_internal_validate_prompt(*prompt);
        if (validated != MNNX_OK) {
            return validated;
        }
        if (!llm->loaded) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MultimodalPrompt multimodal;
        const MnnxStatus materialized =
            mnnx_internal_materialize_prompt(*prompt, multimodal);
        if (materialized != MNNX_OK) {
            return materialized;
        }
        const std::vector<int> tokens =
            llm->llm->tokenizer_encode(multimodal, add_special_tokens);
        const MnnxStatus status_error =
            mnnx_internal_llm_status_error(llm->llm);
        if (status_error != MNNX_OK) {
            return status_error;
        }
        return mnnx_internal_set_tokens(out_tokens, tokens);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
