#include "mnnx_llm_internal.hpp"

#include <limits>
#include <memory>
#include <ostream>
#include <streambuf>
#include <string>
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
    // accepted only if MNN's tokenizer can decode it to a non-empty piece.
    for (int token : tokens) {
        if (llm->tokenizer_decode(token).empty()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
    }
    return MNNX_OK;
}

/*
 * Streambuf that forwards MNN response output to an optional C callback and/or
 * an optional byte buffer. Each written byte reaches each configured sink
 * exactly once. Once the callback returns false, later bytes are still
 * buffered but the callback is not invoked again.
 */
class CallbackStreamBuf : public std::streambuf {
public:
    CallbackStreamBuf(MnnxLlmOutputCallback callback_in, void* user_data_in,
                      std::string* buffer_in)
        : callback(callback_in),
          user_data(user_data_in),
          buffer(buffer_in) {}

protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        if (count <= 0) {
            return 0;
        }
        write_bytes(data, static_cast<size_t>(count));
        return count;
    }

    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        const char byte = traits_type::to_char_type(ch);
        write_bytes(&byte, 1);
        return ch;
    }

    int sync() override {
        return 0;
    }

private:
    void write_bytes(const char* data, size_t size) {
        if (buffer != nullptr) {
            buffer->append(data, size);
        }
        if (callback != nullptr && !stopped) {
            if (!callback(user_data, reinterpret_cast<const uint8_t*>(data),
                          size)) {
                stopped = true;
            }
        }
    }

    MnnxLlmOutputCallback callback;
    void* user_data;
    std::string* buffer;
    bool stopped = false;
};

/*
 * MNN stores the response ostream in LlmContext::os and does not clear it.
 * Clearing it when the synchronous response returns prevents later raw
 * generate calls from writing through a destroyed stack stream.
 */
class ResponseContextGuard {
public:
    explicit ResponseContextGuard(MNN::Transformer::Llm* llm)
        : context(llm != nullptr ? llm->getContext() : nullptr) {}

    ~ResponseContextGuard() {
        if (context != nullptr) {
            std::lock_guard<std::mutex> lock(context->mutex);
            // Llm::getContext() returns a const view of the live context; the
            // stream pointer is an internal field MNN expects callers that set
            // it to leave valid until the next generate_init.
            const_cast<MNN::Transformer::LlmContext*>(context)->os = nullptr;
        }
    }

    ResponseContextGuard(const ResponseContextGuard&) = delete;
    ResponseContextGuard& operator=(const ResponseContextGuard&) = delete;

private:
    const MNN::Transformer::LlmContext* context;
};

/*
 * Owns the optional output stream. A NULL stream is passed to MNN when neither
 * a callback nor an output buffer is requested.
 */
struct ResponseOutput {
    ResponseOutput(MnnxLlmOutputCallback callback, void* user_data,
                   MnnxLlmBuffer* out_text)
        : stream_buf(callback, user_data,
                     out_text != nullptr ? &buffered : nullptr) {
        if (callback != nullptr || out_text != nullptr) {
            stream = std::make_unique<std::ostream>(&stream_buf);
        }
    }

    std::ostream* ostream() const {
        return stream.get();
    }

    std::string buffered;
    CallbackStreamBuf stream_buf;
    std::unique_ptr<std::ostream> stream;
};

MnnxStatus finish_response(MNN::Transformer::Llm* llm,
                           const ResponseOutput& output,
                           MnnxLlmBuffer* out_text) {
    const MnnxStatus status_error = mnnx_internal_llm_status_error(llm);
    if (out_text != nullptr) {
        const MnnxStatus set_status = mnnx_internal_set_bytes(
            out_text, output.buffered.data(), output.buffered.size());
        if (set_status != MNNX_OK) {
            return set_status;
        }
    }
    return status_error;
}

} // namespace

extern "C" MnnxStatus mnnx_llm_response_tokens(
    MnnxLlm* llm, const int32_t* tokens, size_t token_count,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text) {
    if (out_text != nullptr) {
        mnnx_internal_reset_bytes(out_text);
    }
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
        ResponseOutput output(callback, user_data, out_text);
        ResponseContextGuard stream_guard(llm->llm);
        llm->llm->response(converted, output.ostream(), end_with,
                           static_cast<int>(max_new_tokens));
        return finish_response(llm->llm, output, out_text);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_response_text(
    MnnxLlm* llm, const char* text,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text) {
    if (out_text != nullptr) {
        mnnx_internal_reset_bytes(out_text);
    }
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
        ResponseOutput output(callback, user_data, out_text);
        ResponseContextGuard stream_guard(llm->llm);
        llm->llm->response(std::string(text), output.ostream(), end_with,
                           static_cast<int>(max_new_tokens));
        return finish_response(llm->llm, output, out_text);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_response_messages(
    MnnxLlm* llm, const MnnxChatMessage* messages, size_t message_count,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text) {
    if (out_text != nullptr) {
        mnnx_internal_reset_bytes(out_text);
    }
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
        ResponseOutput output(callback, user_data, out_text);
        ResponseContextGuard stream_guard(llm->llm);
        llm->llm->response(converted, output.ostream(), end_with,
                           static_cast<int>(max_new_tokens));
        return finish_response(llm->llm, output, out_text);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_response_multimodal(
    MnnxLlm* llm, const MnnxLlmMediaPrompt* prompt,
    const char* end_with, int32_t max_new_tokens,
    MnnxLlmOutputCallback callback, void* user_data,
    MnnxLlmBuffer* out_text) {
    if (out_text != nullptr) {
        mnnx_internal_reset_bytes(out_text);
    }
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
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
        MNN::Transformer::MultimodalPrompt multimodal;
        const MnnxStatus materialized =
            mnnx_internal_materialize_prompt(*prompt, multimodal);
        if (materialized != MNNX_OK) {
            return materialized;
        }
        ResponseOutput output(callback, user_data, out_text);
        ResponseContextGuard stream_guard(llm->llm);
        llm->llm->response(multimodal, output.ostream(), end_with,
                           static_cast<int>(max_new_tokens));
        return finish_response(llm->llm, output, out_text);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_sync_prompt_cache(
    MnnxLlm* llm, const MnnxChatMessage* messages, size_t message_count) {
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
        llm->llm->syncPromptCache(converted);
        return mnnx_internal_llm_status_error(llm->llm);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_set_prefix_cache_file(
    MnnxLlm* llm, const char* filename, int32_t flag, bool* out_exists) {
    if (out_exists == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_exists = false;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (filename == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (!llm->loaded) {
        return MNNX_ERROR_INVALID_STATE;
    }
    try {
        *out_exists =
            llm->llm->setPrefixCacheFile(std::string(filename),
                                         static_cast<int>(flag));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
