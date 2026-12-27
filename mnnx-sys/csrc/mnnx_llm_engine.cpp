#include "mnnx_llm_internal.hpp"

#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

MnnxStatus convert_tokens(const int32_t* tokens, size_t token_count,
                          std::vector<int>& out) {
    if (tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (token_count == 0) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (token_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    out.clear();
    out.reserve(token_count);
    for (size_t i = 0; i < token_count; ++i) {
        if (tokens[i] < 0) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        out.push_back(static_cast<int>(tokens[i]));
    }
    return MNNX_OK;
}

MnnxStatus validate_token_ids(MNN::Transformer::Llm* llm,
                              const std::vector<int>& tokens) {
    // MNN indexes its embedding table without bounds checks. A token id is
    // accepted only if MNN's tokenizer can decode it to a non-empty piece;
    // out-of-range ids decode to an empty string in MNN tokenizers.
    for (int token : tokens) {
        if (llm->tokenizer_decode(token).empty()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
    }
    return MNNX_OK;
}

struct LlmDeleter {
    void operator()(MNN::Transformer::Llm* llm) const {
        if (llm != nullptr) {
            MNN::Transformer::Llm::destroy(llm);
        }
    }
};

} // namespace

extern "C" void mnnx_llm_buffer_free(MnnxLlmBuffer* buffer) {
    if (buffer == nullptr) {
        return;
    }
    std::free(buffer->data);
    buffer->data = nullptr;
    buffer->size = 0;
}

extern "C" void mnnx_token_buffer_free(MnnxTokenBuffer* buffer) {
    if (buffer == nullptr) {
        return;
    }
    std::free(buffer->data);
    buffer->data = nullptr;
    buffer->size = 0;
}

extern "C" MnnxLlm* mnnx_llm_create(const char* config_path,
                                    MnnxStatus* status) {
    if (status == nullptr) {
        return nullptr;
    }
    *status = MNNX_OK;
    if (config_path == nullptr) {
        *status = MNNX_ERROR_NULL_POINTER;
        return nullptr;
    }
    if (config_path[0] == '\0') {
        *status = MNNX_ERROR_INVALID_ARGUMENT;
        return nullptr;
    }
    try {
        const std::string raw_path(config_path);
        const std::string resolved =
            mnnx_internal_resolve_model_path(raw_path);
        auto snapshot = mnnx_internal_load_llm_config(raw_path);
        if (!snapshot) {
            *status = MNNX_ERROR_OPERATION_FAILED;
            return nullptr;
        }
        std::unique_ptr<MNN::Transformer::Llm, LlmDeleter> owned(
            MNN::Transformer::Llm::createLLM(resolved));
        if (!owned) {
            *status = MNNX_ERROR_OPERATION_FAILED;
            return nullptr;
        }
        auto* handle = new MnnxLlm{
            owned.get(),
            std::make_shared<MnnxConfigSnapshot>(std::move(snapshot)), false, {}};
        owned.release();
        return handle;
    } catch (...) {
        *status = MNNX_ERROR_INTERNAL;
        return nullptr;
    }
}

extern "C" void mnnx_llm_destroy(MnnxLlm* llm) {
    if (llm == nullptr) {
        return;
    }
    try {
        if (llm->llm != nullptr) {
            MNN::Transformer::Llm::destroy(llm->llm);
        }
        delete llm;
    } catch (...) {
    }
}

extern "C" MnnxStatus mnnx_llm_load(MnnxLlm* llm) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const bool loaded = llm->llm->load();
        if (loaded) {
            std::lock_guard<std::mutex> lock(llm->config->mutex);
            mnnx_internal_merge_context_file(*llm->config->config);
        }
        llm->loaded = loaded;
        return loaded ? MNNX_OK : MNNX_ERROR_OPERATION_FAILED;
    } catch (...) {
        llm->loaded = false;
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_set_config(MnnxLlm* llm, const char* content) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (content == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        if (!llm->llm->set_config(std::string(content))) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        auto patch = ujson::json::parse(std::string(content));
        std::lock_guard<std::mutex> lock(llm->config->mutex);
        llm->config->config->config_.merge(patch);
        llm->config->config->mllm_config_ =
            llm->config->config->config_.contains("mllm")
                ? llm->config->config->config_["mllm"]
                : ujson::json();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_dump_config(MnnxLlm* llm,
                                           MnnxLlmBuffer* out_json) {
    if (out_json == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_bytes(out_json);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        return mnnx_internal_set_string(out_json, llm->llm->dump_config());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_capabilities(
    const MnnxLlm* llm, MnnxLlmCapabilities* out_capabilities) {
    if (out_capabilities == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_capabilities = MnnxLlmCapabilities{};
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(llm->config->mutex);
        const MNN::Transformer::LlmConfig& config = *llm->config->config;
        out_capabilities->vision =
            config.is_visual() ? uint8_t{1} : uint8_t{0};
        out_capabilities->audio =
            config.is_audio() ? uint8_t{1} : uint8_t{0};
        out_capabilities->talker =
            config.has_talker() ? uint8_t{1} : uint8_t{0};
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_reset(MnnxLlm* llm) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        llm->llm->reset();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_generate_init(MnnxLlm* llm,
                                             const char* end_with) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        llm->llm->generate_init(nullptr, end_with);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_forward(MnnxLlm* llm, const int32_t* tokens,
                                       size_t token_count, bool is_prefill,
                                       MnnxVar** out_logits) {
    if (out_logits == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_logits = nullptr;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::vector<int> converted;
        const MnnxStatus converted_ready =
            convert_tokens(tokens, token_count, converted);
        if (converted_ready != MNNX_OK) {
            return converted_ready;
        }
        if (!llm->loaded) {
            return MNNX_ERROR_INVALID_STATE;
        }
        const MnnxStatus tokens_ready =
            validate_token_ids(llm->llm, converted);
        if (tokens_ready != MNNX_OK) {
            return tokens_ready;
        }
        MNN::Express::VARP logits =
            llm->llm->forward(converted, is_prefill);
        if (logits.get() == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        auto* handle = new MnnxVar{std::move(logits)};
        *out_logits = handle;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_sample(MnnxLlm* llm, const MnnxVar* logits,
                                      int32_t offset, int32_t size,
                                      int32_t* out_token) {
    if (out_token == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_token = 0;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    const MnnxStatus var_ready = mnnx_internal_require_var(logits);
    if (var_ready != MNNX_OK) {
        return var_ready;
    }
    if (offset < 0 || size < 0) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        const MNN::Express::Variable::Info* info = logits->var->getInfo();
        if (info == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        if (info->type.code != halide_type_float || info->type.bits != 32 ||
            info->type.lanes != 1) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        const size_t element_count = info->size;
        const size_t offset_value = static_cast<size_t>(offset);
        const size_t size_value = static_cast<size_t>(size);
        if (offset_value > element_count || size_value > element_count) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        int token = -1;
        if (size == 0) {
            token = llm->llm->sample(logits->var, 0, 0);
        } else {
            if (offset_value > element_count - size_value) {
                return MNNX_ERROR_INVALID_ARGUMENT;
            }
            token = llm->llm->sample(logits->var, offset, size);
        }
        if (token < 0) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        *out_token = static_cast<int32_t>(token);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_generate(MnnxLlm* llm, const int32_t* tokens,
                                        size_t token_count,
                                        int32_t max_new_tokens,
                                        MnnxTokenBuffer* out_tokens) {
    if (out_tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_tokens(out_tokens);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::vector<int> converted;
        const MnnxStatus converted_ready =
            convert_tokens(tokens, token_count, converted);
        if (converted_ready != MNNX_OK) {
            return converted_ready;
        }
        if (!llm->loaded) {
            return MNNX_ERROR_INVALID_STATE;
        }
        const MnnxStatus tokens_ready =
            validate_token_ids(llm->llm, converted);
        if (tokens_ready != MNNX_OK) {
            return tokens_ready;
        }
        const std::vector<int> generated = llm->llm->generate(
            converted, static_cast<int>(max_new_tokens));
        const MnnxStatus status_error =
            mnnx_internal_llm_status_error(llm->llm);
        if (status_error != MNNX_OK) {
            return status_error;
        }
        return mnnx_internal_set_tokens(out_tokens, generated);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_generate_continuation(
    MnnxLlm* llm, int32_t max_new_tokens) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    if (max_new_tokens < 0) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    try {
        auto* engine = llm->llm;
        auto* context = engine->getContext();
        if (context == nullptr || engine->getOutputs().empty()) {
            return MNNX_ERROR_INVALID_STATE;
        }
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            if (context->all_seq_len <= 0) {
                return MNNX_ERROR_INVALID_STATE;
            }
        }
        engine->generate(static_cast<int>(max_new_tokens));
        return mnnx_internal_llm_status_error(engine);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_is_stop(MnnxLlm* llm, int32_t token,
                                       bool* out_stop) {
    if (out_stop == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_stop = false;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        *out_stop = llm->llm->is_stop(static_cast<int>(token));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_stoped(MnnxLlm* llm, bool* out_stoped) {
    if (out_stoped == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_stoped = false;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        *out_stoped = llm->llm->stoped();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_tokenizer_encode(MnnxLlm* llm,
                                                const char* text,
                                                bool add_special_tokens,
                                                MnnxTokenBuffer* out_tokens) {
    if (out_tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_tokens(out_tokens);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (text == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        const std::vector<int> tokens =
            llm->llm->tokenizer_encode(std::string(text), add_special_tokens);
        return mnnx_internal_set_tokens(out_tokens, tokens);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_tokenizer_decode(MnnxLlm* llm,
                                                int32_t token,
                                                MnnxLlmBuffer* out_bytes) {
    if (out_bytes == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_bytes(out_bytes);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        const std::string bytes =
            llm->llm->tokenizer_decode(static_cast<int>(token));
        return mnnx_internal_set_bytes(out_bytes, bytes.data(), bytes.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_has_chat_template(const MnnxLlm* llm,
                                                 bool* out_has) {
    if (out_has == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_has = false;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        *out_has = llm->llm->has_chat_template();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_apply_chat_template(
    const MnnxLlm* llm, const char* user_content, MnnxLlmBuffer* out_text) {
    if (out_text == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_bytes(out_text);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (user_content == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        const std::string rendered =
            llm->llm->apply_chat_template(std::string(user_content));
        return mnnx_internal_set_bytes(out_text, rendered.data(),
                                       rendered.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_apply_chat_template_messages(
    const MnnxLlm* llm, const MnnxChatMessage* messages,
    size_t message_count, MnnxLlmBuffer* out_text) {
    if (out_text == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_bytes(out_text);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::vector<MNN::Transformer::ChatMessage> converted;
        const MnnxStatus messages_ready =
            mnnx_internal_build_messages(messages, message_count, converted);
        if (messages_ready != MNNX_OK) {
            return messages_ready;
        }
        if (!llm->loaded) {
            return MNNX_ERROR_INVALID_STATE;
        }
        const std::string rendered = llm->llm->apply_chat_template(converted);
        return mnnx_internal_set_bytes(out_text, rendered.data(),
                                       rendered.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_context(const MnnxLlm* llm,
                                       MnnxLlmContext* out_context) {
    if (out_context == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_context = MnnxLlmContext{};
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        const MNN::Transformer::LlmContext* context =
            llm->llm->getContext();
        if (context == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        std::lock_guard<std::mutex> lock(context->mutex);
        out_context->prompt_len = context->prompt_len;
        out_context->gen_seq_len = context->gen_seq_len;
        out_context->all_seq_len = context->all_seq_len;
        out_context->load_us = context->load_us;
        out_context->vision_us = context->vision_us;
        out_context->audio_us = context->audio_us;
        out_context->prefill_us = context->prefill_us;
        out_context->decode_us = context->decode_us;
        out_context->sample_us = context->sample_us;
        out_context->ttfa_us = context->ttfa_us;
        out_context->pixels_mp = context->pixels_mp;
        out_context->audio_input_s = context->audio_input_s;
        out_context->current_token = context->current_token;
        out_context->status = static_cast<int32_t>(context->status);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_history_tokens(
    const MnnxLlm* llm, MnnxTokenBuffer* out_tokens) {
    if (out_tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_tokens(out_tokens);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        const MNN::Transformer::LlmContext* context =
            llm->llm->getContext();
        if (context == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        std::vector<int> tokens;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            tokens = context->history_tokens;
        }
        return mnnx_internal_set_tokens(out_tokens, tokens);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_output_tokens(
    const MnnxLlm* llm, MnnxTokenBuffer* out_tokens) {
    if (out_tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_tokens(out_tokens);
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        const MNN::Transformer::LlmContext* context =
            llm->llm->getContext();
        if (context == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        std::vector<int> tokens;
        {
            std::lock_guard<std::mutex> lock(context->mutex);
            tokens = context->output_tokens;
        }
        return mnnx_internal_set_tokens(out_tokens, tokens);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_current_history(const MnnxLlm* llm,
                                               size_t* out_count) {
    if (out_count == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_count = 0;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        *out_count = llm->llm->getCurrentHistory();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_erase_history(MnnxLlm* llm, size_t begin,
                                             size_t end) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (begin > end) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        llm->llm->eraseHistory(begin, end);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_set_kv_cache_info(
    MnnxLlm* llm, size_t add, size_t remove,
    const int32_t* reserve, size_t reserve_pair_count) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (reserve_pair_count >
            static_cast<size_t>(std::numeric_limits<int>::max()) ||
        reserve_pair_count > std::numeric_limits<size_t>::max() / 2) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (reserve_pair_count > 0 && reserve == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        llm->kv_reserve.clear();
        if (reserve_pair_count > 0) {
            const size_t value_count = reserve_pair_count * 2;
            llm->kv_reserve.reserve(value_count);
            for (size_t i = 0; i < value_count; ++i) {
                llm->kv_reserve.push_back(static_cast<int>(reserve[i]));
            }
        }
        int* reserve_ptr =
            llm->kv_reserve.empty() ? nullptr : llm->kv_reserve.data();
        llm->llm->setKVCacheInfo(
            add, remove, reserve_ptr, static_cast<int>(reserve_pair_count));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_switch_mode(MnnxLlm* llm, int32_t stage) {
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (stage != 0 && stage != 1) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        llm->llm->switchMode(stage == 0 ? MNN::Transformer::Llm::Prefill
                                        : MNN::Transformer::Llm::Decode);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_reuse_kv(const MnnxLlm* llm,
                                        bool* out_reuse) {
    if (out_reuse == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_reuse = false;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(llm->config->mutex);
        *out_reuse = llm->config->config->reuse_kv();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
