#include "mnnx_llm_internal.hpp"

#include <memory>
#include <string>
#include <vector>

void mnnx_internal_apply_config_to_tokenizer(
    const std::shared_ptr<MNN::Transformer::LlmConfig>& config,
    MNN::Transformer::Tokenizer* tokenizer) {
    if (!config || tokenizer == nullptr) {
        return;
    }
    if (!config->config_.contains("jinja")) {
        return;
    }
    auto jinja = config->config_["jinja"];

    auto context = ujson::json::object();
    if (jinja.contains("bos") && jinja["bos"].is_string()) {
        context["bos_token"] = jinja["bos"];
    }
    if (jinja.contains("context") && jinja["context"].is_object()) {
        context.merge(jinja["context"]);
    }
    if (config->config_.contains("asr_language")) {
        context["asr_language"] = config->asr_language();
    }

    if (jinja.contains("chat_template")) {
        tokenizer->set_chat_template(jinja["chat_template"].get<std::string>(),
                                     jinja.value("eos", ""), context.dump());
    } else if (jinja.contains("bos") || jinja.contains("context") ||
               config->config_.contains("asr_language")) {
        tokenizer->set_chat_template_context(context.dump());
    }
}

std::string mnnx_internal_normalize_token_bytes(std::string word) {
    if (word.length() == 6 && word[0] == '<' && word[word.length() - 1] == '>' &&
        word[1] == '0' && word[2] == 'x') {
        const int value = std::stoi(word.substr(3, 2), nullptr, 16);
        word = std::string(1, static_cast<char>(value));
    }
    return word;
}

namespace {

MnnxStatus require_tokenizer_and_bytes(const MnnxTokenizer* tokenizer,
                                       MnnxLlmBuffer* out) {
    if (out == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_bytes(out);
    return mnnx_internal_require_tokenizer(tokenizer);
}

MnnxStatus require_tokenizer_and_tokens(MnnxTokenizer* tokenizer,
                                        MnnxTokenBuffer* out) {
    if (out == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_tokens(out);
    return mnnx_internal_require_tokenizer(tokenizer);
}

} // namespace

extern "C" MnnxTokenizer* mnnx_tokenizer_create(const char* path,
                                                MnnxStatus* status) {
    if (status == nullptr) {
        return nullptr;
    }
    *status = MNNX_OK;
    if (path == nullptr) {
        *status = MNNX_ERROR_NULL_POINTER;
        return nullptr;
    }
    if (path[0] == '\0') {
        *status = MNNX_ERROR_INVALID_ARGUMENT;
        return nullptr;
    }
    try {
        std::unique_ptr<MNN::Transformer::Tokenizer> owned(
            MNN::Transformer::Tokenizer::createTokenizer(std::string(path)));
        if (!owned) {
            *status = MNNX_ERROR_OPERATION_FAILED;
            return nullptr;
        }
        auto* handle = new MnnxTokenizer{owned.get(), std::string()};
        owned.release();
        return handle;
    } catch (...) {
        *status = MNNX_ERROR_INTERNAL;
        return nullptr;
    }
}

extern "C" MnnxTokenizer* mnnx_tokenizer_create_from_model(
    const char* path, MnnxStatus* status) {
    if (status == nullptr) {
        return nullptr;
    }
    *status = MNNX_OK;
    if (path == nullptr) {
        *status = MNNX_ERROR_NULL_POINTER;
        return nullptr;
    }
    if (path[0] == '\0') {
        *status = MNNX_ERROR_INVALID_ARGUMENT;
        return nullptr;
    }
    try {
        auto config = mnnx_internal_load_llm_config(std::string(path));
        if (!config) {
            *status = MNNX_ERROR_OPERATION_FAILED;
            return nullptr;
        }
        std::unique_ptr<MNN::Transformer::Tokenizer> owned(
            MNN::Transformer::Tokenizer::createTokenizer(
                config->resource(config->tokenizer_file())));
        if (!owned) {
            *status = MNNX_ERROR_OPERATION_FAILED;
            return nullptr;
        }
        mnnx_internal_apply_config_to_tokenizer(config, owned.get());
        auto* handle =
            new MnnxTokenizer{owned.get(), config->system_prompt()};
        owned.release();
        return handle;
    } catch (...) {
        *status = MNNX_ERROR_INTERNAL;
        return nullptr;
    }
}

extern "C" void mnnx_tokenizer_destroy(MnnxTokenizer* tokenizer) {
    if (tokenizer == nullptr) {
        return;
    }
    try {
        delete tokenizer->tokenizer;
        delete tokenizer;
    } catch (...) {
    }
}

extern "C" MnnxStatus mnnx_tokenizer_system_prompt(
    const MnnxTokenizer* tokenizer, MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_tokenizer_and_bytes(tokenizer, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        return mnnx_internal_set_string(out_value, tokenizer->system_prompt);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_encode(MnnxTokenizer* tokenizer,
                                            const char* text,
                                            bool add_special_tokens,
                                            MnnxTokenBuffer* out_tokens) {
    const MnnxStatus ready = require_tokenizer_and_tokens(tokenizer, out_tokens);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (text == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::vector<int> tokens =
            tokenizer->tokenizer->encode(std::string(text), add_special_tokens);
        return mnnx_internal_set_tokens(out_tokens, tokens);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_decode(MnnxTokenizer* tokenizer,
                                            int32_t token,
                                            MnnxLlmBuffer* out_bytes) {
    const MnnxStatus ready = require_tokenizer_and_bytes(tokenizer, out_bytes);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::string word =
            tokenizer->tokenizer->decode(static_cast<int>(token));
        word = mnnx_internal_normalize_token_bytes(std::move(word));
        return mnnx_internal_set_bytes(out_bytes, word.data(), word.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_decode_many(MnnxTokenizer* tokenizer,
                                                 const int32_t* tokens,
                                                 size_t token_count,
                                                 MnnxLlmBuffer* out_bytes) {
    const MnnxStatus ready = require_tokenizer_and_bytes(tokenizer, out_bytes);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (token_count > 0 && tokens == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::vector<int> ids;
        ids.reserve(token_count);
        for (size_t i = 0; i < token_count; ++i) {
            ids.push_back(static_cast<int>(tokens[i]));
        }
        const std::string bytes = tokenizer->tokenizer->decode(ids);
        return mnnx_internal_set_bytes(out_bytes, bytes.data(), bytes.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_is_stop(MnnxTokenizer* tokenizer,
                                             int32_t token, bool* out_stop) {
    if (out_stop == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_stop = false;
    const MnnxStatus ready = mnnx_internal_require_tokenizer(tokenizer);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        *out_stop = tokenizer->tokenizer->is_stop(static_cast<int>(token));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_is_special(MnnxTokenizer* tokenizer,
                                                int32_t token,
                                                bool* out_special) {
    if (out_special == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_special = false;
    const MnnxStatus ready = mnnx_internal_require_tokenizer(tokenizer);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        *out_special =
            tokenizer->tokenizer->is_special(static_cast<int>(token));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_has_chat_template(
    const MnnxTokenizer* tokenizer, bool* out_has) {
    if (out_has == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_has = false;
    const MnnxStatus ready = mnnx_internal_require_tokenizer(tokenizer);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        *out_has = !tokenizer->tokenizer->chat_template().empty();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_chat_template(
    const MnnxTokenizer* tokenizer, MnnxLlmBuffer* out_text) {
    const MnnxStatus ready = require_tokenizer_and_bytes(tokenizer, out_text);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const std::string& value = tokenizer->tokenizer->chat_template();
        return mnnx_internal_set_bytes(out_text, value.data(), value.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_chat_template_eos(
    const MnnxTokenizer* tokenizer, MnnxLlmBuffer* out_text) {
    const MnnxStatus ready = require_tokenizer_and_bytes(tokenizer, out_text);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const std::string& value = tokenizer->tokenizer->chat_template_eos();
        return mnnx_internal_set_bytes(out_text, value.data(), value.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_set_chat_template(
    MnnxTokenizer* tokenizer, const char* chat_template, const char* eos,
    const char* context_json) {
    const MnnxStatus ready = mnnx_internal_require_tokenizer(tokenizer);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (chat_template == nullptr || eos == nullptr || context_json == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        tokenizer->tokenizer->set_chat_template(
            std::string(chat_template), std::string(eos),
            std::string(context_json));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_set_chat_template_context(
    MnnxTokenizer* tokenizer, const char* context_json) {
    const MnnxStatus ready = mnnx_internal_require_tokenizer(tokenizer);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (context_json == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        tokenizer->tokenizer->set_chat_template_context(
            std::string(context_json));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_apply_chat_template_messages(
    const MnnxTokenizer* tokenizer, const MnnxChatMessage* messages,
    size_t message_count, bool add_generation_prompt,
    MnnxLlmBuffer* out_text) {
    const MnnxStatus ready = require_tokenizer_and_bytes(tokenizer, out_text);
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
        const std::string rendered =
            tokenizer->tokenizer->apply_chat_template(converted,
                                                      add_generation_prompt);
        return mnnx_internal_set_bytes(out_text, rendered.data(),
                                       rendered.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tokenizer_apply_chat_template_user(
    const MnnxTokenizer* tokenizer, const char* user_content,
    const char* system_prompt, MnnxLlmBuffer* out_text) {
    const MnnxStatus ready = require_tokenizer_and_bytes(tokenizer, out_text);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (user_content == nullptr || system_prompt == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        const std::string rendered = tokenizer->tokenizer->apply_chat_template(
            std::string(user_content), std::string(system_prompt));
        return mnnx_internal_set_bytes(out_text, rendered.data(),
                                       rendered.size());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
