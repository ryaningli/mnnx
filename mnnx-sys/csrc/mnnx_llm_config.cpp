#include "mnnx_llm_internal.hpp"

#include <core/MNNFileUtils.h>

#include <fstream>
#include <sstream>
#include <string>
#include <utility>

namespace {

std::string join_config_json(const std::string& directory) {
    if (directory.empty()) {
        return directory;
    }
    const char last = directory[directory.size() - 1];
    if (last == '/' || last == '\\') {
        return directory + "config.json";
    }
    return directory + "/config.json";
}

MnnxStatus require_config_and_buffer(const MnnxLlmConfig* config,
                                     MnnxLlmBuffer* out) {
    if (out == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    mnnx_internal_reset_bytes(out);
    return mnnx_internal_require_config(config);
}

} // namespace

std::string mnnx_internal_resolve_model_path(const std::string& path) {
    if (!path.empty() && MNNDirExist(path.c_str())) {
        return join_config_json(path);
    }
    return path;
}

void mnnx_internal_merge_context_file(
    MNN::Transformer::LlmConfig& config) {
    // Mirror the context_file merge Llm::load performs for filesystem configs.
    if (config.resources_) {
        return;
    }
    std::ifstream context_file(config.context_file());
    if (!context_file.is_open()) {
        return;
    }
    std::ostringstream context_stream;
    context_stream << context_file.rdbuf();
    auto context = ujson::json::parse(context_stream.str());
    if (!context.is_null()) {
        ujson::json patch = ujson::json::object();
        patch["jinja"]["context"] = context;
        config.config_.merge(patch);
        config.mllm_config_ = config.config_.contains("mllm")
                                  ? config.config_["mllm"]
                                  : ujson::json();
    }
}

std::shared_ptr<MNN::Transformer::LlmConfig>
mnnx_internal_load_llm_config(const std::string& raw_path) {
    if (raw_path.empty()) {
        return nullptr;
    }
    const std::string path = mnnx_internal_resolve_model_path(raw_path);
    std::shared_ptr<MNN::Transformer::LlmResources> resources;
    if (MNN::Transformer::tryOpenLlmFile(path, resources)) {
        if (!resources) {
            return nullptr;
        }
        auto config = std::make_shared<MNN::Transformer::LlmConfig>(
            std::move(resources));
        if (!config->config_.is_object()) {
            return nullptr;
        }
        return config;
    }
    if (!MNNFileExist(path.c_str())) {
        return nullptr;
    }
    auto config =
        std::make_shared<MNN::Transformer::LlmConfig>(path);
    if (!config->config_.is_object()) {
        return nullptr;
    }
    mnnx_internal_merge_context_file(*config);
    return config;
}

extern "C" MnnxLlmConfig* mnnx_llm_config_create(const char* path,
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
        auto config = mnnx_internal_load_llm_config(std::string(path));
        if (!config) {
            *status = MNNX_ERROR_OPERATION_FAILED;
            return nullptr;
        }
        return new MnnxLlmConfig{
            std::make_shared<MnnxConfigSnapshot>(std::move(config))};
    } catch (...) {
        *status = MNNX_ERROR_INTERNAL;
        return nullptr;
    }
}

extern "C" MnnxLlmConfig* mnnx_llm_config_clone(const MnnxLlm* llm,
                                                MnnxStatus* status) {
    if (status == nullptr) {
        return nullptr;
    }
    *status = MNNX_OK;
    const MnnxStatus ready = mnnx_internal_require_llm(llm, false);
    if (ready != MNNX_OK) {
        *status = ready;
        return nullptr;
    }
    try {
        return new MnnxLlmConfig{llm->config};
    } catch (...) {
        *status = MNNX_ERROR_INTERNAL;
        return nullptr;
    }
}

extern "C" MnnxLlmConfig* mnnx_llm_config_retain(
    const MnnxLlmConfig* config, MnnxStatus* status) {
    if (status == nullptr) {
        return nullptr;
    }
    *status = MNNX_OK;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        *status = ready;
        return nullptr;
    }
    try {
        return new MnnxLlmConfig{config->config};
    } catch (...) {
        *status = MNNX_ERROR_INTERNAL;
        return nullptr;
    }
}

extern "C" void mnnx_llm_config_destroy(MnnxLlmConfig* config) {
    if (config == nullptr) {
        return;
    }
    try {
        delete config;
    } catch (...) {
    }
}

extern "C" MnnxStatus mnnx_llm_config_dump(const MnnxLlmConfig* config,
                                           MnnxLlmBuffer* out_json) {
    const MnnxStatus ready = require_config_and_buffer(config, out_json);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(out_json,
                                        config->config->config->config_.dump());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_sampler_type(
    const MnnxLlmConfig* config, MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_config_and_buffer(config, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(out_value, config->config->config->sampler_type());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_temperature(const MnnxLlmConfig* config,
                                                  float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->temperature();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_top_k(const MnnxLlmConfig* config,
                                            int32_t* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = static_cast<int32_t>(config->config->config->topK());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_top_p(const MnnxLlmConfig* config,
                                            float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->topP();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_min_p(const MnnxLlmConfig* config,
                                            float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->minP();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_tfs_z(const MnnxLlmConfig* config,
                                            float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->tfsZ();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_typical(const MnnxLlmConfig* config,
                                              float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->typical();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_repetition_penalty(
    const MnnxLlmConfig* config, float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->repetition_penalty();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_presence_penalty(
    const MnnxLlmConfig* config, float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->presence_penalty();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_frequency_penalty(
    const MnnxLlmConfig* config, float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->frequency_penalty();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_penalty_window(
    const MnnxLlmConfig* config, int32_t* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = static_cast<int32_t>(config->config->config->penalty_window());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_ngram(const MnnxLlmConfig* config,
                                            int32_t* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = static_cast<int32_t>(config->config->config->ngram());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_ngram_factor(
    const MnnxLlmConfig* config, float* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0.0f;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->ngram_factor();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_penalty_sampler(
    const MnnxLlmConfig* config, MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_config_and_buffer(config, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(out_value, config->config->config->penalty_sampler());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_max_new_tokens(
    const MnnxLlmConfig* config, int32_t* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = static_cast<int32_t>(config->config->config->max_new_tokens());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_max_all_tokens(
    const MnnxLlmConfig* config, int32_t* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = static_cast<int32_t>(config->config->config->max_all_tokens());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_system_prompt(
    const MnnxLlmConfig* config, MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_config_and_buffer(config, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(out_value, config->config->config->system_prompt());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_tokenizer_file(
    const MnnxLlmConfig* config, MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_config_and_buffer(config, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(out_value, config->config->config->tokenizer_file());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_model_type(const MnnxLlmConfig* config,
                                                 MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_config_and_buffer(config, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(
            out_value,
            config->config->config->config_.value("model_type", std::string()));
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_is_visual(const MnnxLlmConfig* config,
                                                bool* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = false;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->is_visual();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_is_audio(const MnnxLlmConfig* config,
                                               bool* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = false;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->is_audio();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_has_talker(const MnnxLlmConfig* config,
                                                 bool* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = false;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->has_talker();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_use_template(
    const MnnxLlmConfig* config, bool* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = false;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->use_template();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_reuse_kv(const MnnxLlmConfig* config,
                                               bool* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = false;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->reuse_kv();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_prompt_cache(
    const MnnxLlmConfig* config, bool* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = false;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->prompt_cache();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_kvcache_mmap(
    const MnnxLlmConfig* config, bool* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = false;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = config->config->config->kvcache_mmap();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_prefix_cache_path(
    const MnnxLlmConfig* config, MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_config_and_buffer(config, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(
            out_value, config->config->config->prefix_cache_path());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_tmp_path(
    const MnnxLlmConfig* config, MnnxLlmBuffer* out_value) {
    const MnnxStatus ready = require_config_and_buffer(config, out_value);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        return mnnx_internal_set_string(
            out_value, config->config->config->tmp_path());
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_llm_config_attention_mode(
    const MnnxLlmConfig* config, int32_t* out_value) {
    if (out_value == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_value = 0;
    const MnnxStatus ready = mnnx_internal_require_config(config);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::lock_guard<std::mutex> lock(config->config->mutex);
        *out_value = static_cast<int32_t>(
            config->config->config->attention_mode());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
