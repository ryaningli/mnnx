#ifndef MNNX_LLM_INTERNAL_HPP
#define MNNX_LLM_INTERNAL_HPP

#include "mnnx_llm_abi.h"

#include <MNN/expr/Expr.hpp>
#include <llm/llm.hpp>
#include <llmconfig.hpp>
#include <tokenizer/tokenizer.hpp>

#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

/*
 * Shared config snapshot guarded by a mutex. All `LlmConfig` handles and the
 * owning `Llm` share one snapshot, and every shim read or patch of
 * `config_`/`mllm_config_` holds this mutex.
 */
struct MnnxConfigSnapshot {
    explicit MnnxConfigSnapshot(
        std::shared_ptr<MNN::Transformer::LlmConfig> config_in)
        : config(std::move(config_in)) {}

    std::shared_ptr<MNN::Transformer::LlmConfig> config;
    mutable std::mutex mutex;
};

struct MnnxLlm {
    MNN::Transformer::Llm* llm = nullptr;
    std::shared_ptr<MnnxConfigSnapshot> config;
    bool loaded = false;
    /* Stable copy of `setKVCacheInfo` reserve pairs; MNN retains the pointer
     * in its KV metadata until the next forward/sync call. */
    std::vector<int> kv_reserve;
};

struct MnnxLlmConfig {
    std::shared_ptr<MnnxConfigSnapshot> config;
};

struct MnnxTokenizer {
    MNN::Transformer::Tokenizer* tokenizer = nullptr;
    std::string system_prompt;
};

struct MnnxVar {
    MNN::Express::VARP var;
};

/*
 * Shared binding-glue helpers.
 *
 * - resolve_model_path: resolves an existing directory to its config.json.
 * - load_llm_config: loads a config snapshot through MNN's tryOpenLlmFile /
 *   LlmConfig and applies the context_file merge that MNN performs in
 *   Llm::load for filesystem configurations.
 * - apply_config_to_tokenizer: mirrors Llm::setChatTemplate using public
 *   Tokenizer::set_chat_template* methods.
 * - normalize_token_bytes: mirrors Llm::tokenizer_decode's single-byte
 *   "<0xNN>" conversion for standalone tokenizer decoding.
 */
std::string mnnx_internal_resolve_model_path(const std::string& path);
std::shared_ptr<MNN::Transformer::LlmConfig> mnnx_internal_load_llm_config(
    const std::string& path);
void mnnx_internal_merge_context_file(MNN::Transformer::LlmConfig& config);
void mnnx_internal_apply_config_to_tokenizer(
    const std::shared_ptr<MNN::Transformer::LlmConfig>& config,
    MNN::Transformer::Tokenizer* tokenizer);
std::string mnnx_internal_normalize_token_bytes(std::string word);
MnnxStatus mnnx_internal_validate_prompt(const MnnxLlmMediaPrompt& prompt);
MnnxStatus mnnx_internal_materialize_prompt(
    const MnnxLlmMediaPrompt& prompt,
    MNN::Transformer::MultimodalPrompt& out);

inline MnnxStatus mnnx_internal_require_llm(const MnnxLlm* llm,
                                            bool require_loaded) {
    if (llm == nullptr || llm->llm == nullptr || !llm->config ||
        !llm->config->config) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (require_loaded && !llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    return MNNX_OK;
}

inline MnnxStatus mnnx_internal_require_config(
    const MnnxLlmConfig* config) {
    if (config == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (!config->config || !config->config->config) {
        return MNNX_ERROR_INVALID_STATE;
    }
    return MNNX_OK;
}

/*
 * Maps MNN's terminal error statuses to a shim error after an MNN call that
 * returns a value instead of an ErrorCode. Normal and finished statuses return
 * MNNX_OK.
 */
inline MnnxStatus mnnx_internal_llm_status_error(
    const MNN::Transformer::Llm* llm) {
    if (llm == nullptr || llm->getContext() == nullptr) {
        return MNNX_ERROR_INVALID_STATE;
    }
    const MNN::Transformer::LlmContext* context = llm->getContext();
    MNN::Transformer::LlmStatus status;
    {
        std::lock_guard<std::mutex> lock(context->mutex);
        status = context->status;
    }
    switch (status) {
        case MNN::Transformer::LlmStatus::NOT_LOADED:
            return MNNX_ERROR_INVALID_STATE;
        case MNN::Transformer::LlmStatus::INTERNAL_ERROR:
        case MNN::Transformer::LlmStatus::TIMEOUT:
        case MNN::Transformer::LlmStatus::USER_CANCEL:
            return MNNX_ERROR_OPERATION_FAILED;
        default:
            return MNNX_OK;
    }
}

inline MnnxStatus mnnx_internal_require_tokenizer(
    const MnnxTokenizer* tokenizer) {
    if (tokenizer == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (tokenizer->tokenizer == nullptr) {
        return MNNX_ERROR_INVALID_STATE;
    }
    return MNNX_OK;
}

inline MnnxStatus mnnx_internal_require_var(const MnnxVar* var) {
    if (var == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (var->var.get() == nullptr) {
        return MNNX_ERROR_INVALID_STATE;
    }
    return MNNX_OK;
}

inline void mnnx_internal_reset_bytes(MnnxLlmBuffer* out) {
    out->data = nullptr;
    out->size = 0;
}

inline void mnnx_internal_reset_tokens(MnnxTokenBuffer* out) {
    out->data = nullptr;
    out->size = 0;
}

inline MnnxStatus mnnx_internal_set_bytes(MnnxLlmBuffer* out,
                                          const void* data, size_t size) {
    mnnx_internal_reset_bytes(out);
    if (size > 0 && data == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (size == std::numeric_limits<size_t>::max()) {
        return MNNX_ERROR_INTERNAL;
    }
    uint8_t* copy = static_cast<uint8_t*>(std::malloc(size + 1));
    if (copy == nullptr) {
        return MNNX_ERROR_INTERNAL;
    }
    if (size > 0) {
        std::memcpy(copy, data, size);
    }
    copy[size] = 0;
    out->data = copy;
    out->size = size;
    return MNNX_OK;
}

inline MnnxStatus mnnx_internal_set_string(MnnxLlmBuffer* out,
                                           const std::string& value) {
    return mnnx_internal_set_bytes(out, value.data(), value.size());
}

inline MnnxStatus mnnx_internal_set_tokens(MnnxTokenBuffer* out,
                                           const std::vector<int>& tokens) {
    mnnx_internal_reset_tokens(out);
    if (tokens.size() >
        std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
        return MNNX_ERROR_INTERNAL;
    }
    const size_t allocation =
        (tokens.empty() ? 1 : tokens.size()) * sizeof(int32_t);
    int32_t* copy = static_cast<int32_t*>(std::malloc(allocation));
    if (copy == nullptr) {
        return MNNX_ERROR_INTERNAL;
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        copy[i] = static_cast<int32_t>(tokens[i]);
    }
    out->data = copy;
    out->size = tokens.size();
    return MNNX_OK;
}

inline MnnxStatus mnnx_internal_build_messages(
    const MnnxChatMessage* messages, size_t message_count,
    std::vector<MNN::Transformer::ChatMessage>& out) {
    out.clear();
    if (message_count > 0 && messages == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    out.reserve(message_count);
    for (size_t i = 0; i < message_count; ++i) {
        if (messages[i].role == nullptr || messages[i].content == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        out.emplace_back(std::string(messages[i].role),
                         std::string(messages[i].content));
    }
    return MNNX_OK;
}

#endif /* MNNX_LLM_INTERNAL_HPP */
