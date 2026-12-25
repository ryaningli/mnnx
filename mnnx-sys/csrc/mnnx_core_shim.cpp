#include "mnnx_core_internal.hpp"

#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

bool is_valid_forward_type(int32_t value) {
    switch (value) {
        case MNN_FORWARD_CPU:
        case MNN_FORWARD_METAL:
        case MNN_FORWARD_CUDA:
        case MNN_FORWARD_MUSA:
        case MNN_FORWARD_OPENCL:
        case MNN_FORWARD_OPENGL:
        case MNN_FORWARD_VULKAN:
        case MNN_FORWARD_NN:
        case MNN_FORWARD_AUTO:
        case MNN_FORWARD_USER_0:
        case MNN_FORWARD_USER_1:
        case MNN_FORWARD_HEXAGON:
        case MNN_FORWARD_USER_3:
        case MNN_FORWARD_ALL:
        case MNN_FORWARD_CPU_EXTENSION:
        case MNN_MEMORY_AHARDWAREBUFFER:
        case MNN_FORWARD_QNN:
        case MNN_CONVERT_QNN:
        case MNN_CONVERT_NEUROPILOT:
        case MNN_CONVERT_COREML:
            return true;
        default:
            return false;
    }
}

MnnxStatus copy_string(const char* source, char* buffer, size_t capacity,
                       size_t* out_len) {
    if (out_len == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_len = 0;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (source == nullptr) {
        source = "";
    }
    size_t source_len = std::strlen(source);
    if (source_len == std::numeric_limits<size_t>::max()) {
        return MNNX_ERROR_INTERNAL;
    }
    size_t needed = source_len + 1;
    *out_len = needed;
    if (buffer == nullptr) {
        return MNNX_OK;
    }
    if (capacity < needed) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    std::memcpy(buffer, source, needed);
    return MNNX_OK;
}

MnnxStatus copy_bytes(const void* source, size_t source_len, uint8_t* buffer,
                      size_t capacity, size_t* out_size) {
    if (out_size == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_size = source_len;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (buffer == nullptr) {
        return MNNX_OK;
    }
    if (capacity < source_len) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (source_len > 0) {
        if (source == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
        std::memcpy(buffer, source, source_len);
    }
    return MNNX_OK;
}

MnnxStatus validate_string_array(const char* const* values, size_t count) {    if (count == 0) {
        return MNNX_OK;
    }
    if (values == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    for (size_t i = 0; i < count; ++i) {
        if (values[i] == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }
    }
    return MNNX_OK;
}

MnnxStatus validate_session_options(const MnnxSessionOptions& options) {
    if (options.has_backend != 0 &&
        !is_valid_forward_type(options.backend)) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (options.has_backup_backend != 0 &&
        !is_valid_forward_type(options.backup_backend)) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (options.has_num_threads != 0 && options.num_threads <= 0) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (options.has_precision != 0 &&
        (options.precision < MNNX_PRECISION_NORMAL ||
         options.precision > MNNX_PRECISION_LOW_BF16)) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (options.has_power != 0 &&
        (options.power < MNNX_POWER_NORMAL ||
         options.power > MNNX_POWER_LOW)) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (options.has_memory != 0 &&
        (options.memory < MNNX_MEMORY_NORMAL ||
         options.memory > MNNX_MEMORY_LOW)) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (options.has_flags != 0 &&
        options.flags >
            static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    MnnxStatus status =
        validate_string_array(options.save_tensors, options.save_tensor_count);
    if (status != MNNX_OK) {
        return status;
    }
    if (options.has_path != 0) {
        if (options.path.mode != MNNX_PATH_OP &&
            options.path.mode != MNNX_PATH_TENSOR) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        status =
            validate_string_array(options.path.inputs, options.path.input_count);
        if (status != MNNX_OK) {
            return status;
        }
        status = validate_string_array(options.path.outputs,
                                       options.path.output_count);
        if (status != MNNX_OK) {
            return status;
        }
    }
    return MNNX_OK;
}

MnnxStatus prepare_session_configs(
    const MnnxSessionOptions* options, size_t count,
    std::vector<MNN::ScheduleConfig>* configs,
    std::vector<MNN::BackendConfig>* backend_configs,
    std::vector<uint8_t>* use_backend_config) {
    if (options == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (count == 0) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < count; ++i) {
        MnnxStatus status = validate_session_options(options[i]);
        if (status != MNNX_OK) {
            return status;
        }
    }

    configs->resize(count);
    backend_configs->resize(count);
    use_backend_config->assign(count, 0);

    for (size_t i = 0; i < count; ++i) {
        const MnnxSessionOptions& option = options[i];
        MNN::ScheduleConfig& config = (*configs)[i];
        MNN::BackendConfig& backend = (*backend_configs)[i];
        bool use_backend = false;

        if (option.has_backend != 0) {
            config.type = static_cast<MNNForwardType>(option.backend);
        }
        if (option.has_backup_backend != 0) {
            config.backupType =
                static_cast<MNNForwardType>(option.backup_backend);
        }
        if (option.has_num_threads != 0) {
            config.numThread = option.num_threads;
        }
        if (option.has_precision != 0) {
            backend.precision = static_cast<MNN::BackendConfig::PrecisionMode>(
                option.precision);
            use_backend = true;
        }
        if (option.has_power != 0) {
            backend.power = static_cast<MNN::BackendConfig::PowerMode>(
                option.power);
            use_backend = true;
        }
        if (option.has_memory != 0) {
            backend.memory = static_cast<MNN::BackendConfig::MemoryMode>(
                option.memory);
            use_backend = true;
        }
        if (option.has_flags != 0) {
            backend.flags = static_cast<size_t>(option.flags);
            use_backend = true;
        }
        if (option.save_tensor_count > 0) {
            config.saveTensors.reserve(option.save_tensor_count);
            for (size_t j = 0; j < option.save_tensor_count; ++j) {
                config.saveTensors.emplace_back(option.save_tensors[j]);
            }
        }
        if (option.has_path != 0) {
            config.path.mode = static_cast<MNN::ScheduleConfig::Path::Mode>(
                option.path.mode);
            config.path.inputs.reserve(option.path.input_count);
            for (size_t j = 0; j < option.path.input_count; ++j) {
                config.path.inputs.emplace_back(option.path.inputs[j]);
            }
            config.path.outputs.reserve(option.path.output_count);
            for (size_t j = 0; j < option.path.output_count; ++j) {
                config.path.outputs.emplace_back(option.path.outputs[j]);
            }
        }
        (*use_backend_config)[i] = use_backend ? 1 : 0;
        config.backendConfig = use_backend ? &backend : nullptr;
    }
    return MNNX_OK;
}

MnnxStatus create_session_impl(MnnxInterpreter* interpreter,
                               const MnnxSessionOptions* options,
                               size_t option_count, bool multipath,
                               MnnxSession** out_session) {
    if (out_session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_session = nullptr;
    if (options == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::vector<MNN::ScheduleConfig> configs;
        std::vector<MNN::BackendConfig> backend_configs;
        std::vector<uint8_t> use_backend_config;
        MnnxStatus status = prepare_session_configs(
            options, option_count, &configs, &backend_configs,
            &use_backend_config);
        if (status != MNNX_OK) {
            return status;
        }
        if (interpreter == nullptr) {
            return MNNX_ERROR_NULL_POINTER;
        }

        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MNN::Session* created = multipath
                                    ? interpreter->interpreter
                                          ->createMultiPathSession(configs)
                                    : interpreter->interpreter
                                          ->createSession(configs[0]);
        if (created == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        try {
            std::unique_ptr<MnnxSession> wrapper(new MnnxSession());
            wrapper->session = created;
            wrapper->config_count = option_count;
            MnnxSession* raw = wrapper.get();
            auto inserted =
                interpreter->sessions.emplace(created, std::move(wrapper));
            if (!inserted.second) {
                interpreter->interpreter->releaseSession(created);
                return MNNX_ERROR_INVALID_STATE;
            }
            *out_session = raw;
            return MNNX_OK;
        } catch (...) {
            interpreter->interpreter->releaseSession(created);
            return MNNX_ERROR_INTERNAL;
        }
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

const MNN::OperatorInfo* callback_info_or_null(const MNN::OperatorInfo* info) {
    return info;
}

MNN::TensorCallBackWithInfo make_callback(MnnxRunCallback callback,
                                          void* user_data) {
    return [callback, user_data](const std::vector<MNN::Tensor*>& tensors,
                                 const MNN::OperatorInfo* info) -> bool {
        if (callback == nullptr) {
            return true;
        }
        const MNN::OperatorInfo* safe_info = callback_info_or_null(info);
        MnnxOperatorInfo output{};
        if (safe_info != nullptr) {
            output.name = safe_info->name().c_str();
            output.type_name = safe_info->type().c_str();
            output.flops = safe_info->flops();
        } else {
            output.name = "";
            output.type_name = "";
            output.flops = 0.0F;
        }
        output.tensor_count = tensors.size();
        return callback(user_data, &output);
    };
}

MnnxStatus raw_mnn_status(MNN::ErrorCode code) {
    if (code == MNN::NO_ERROR) {
        return MNNX_OK;
    }
    return static_cast<MnnxStatus>(code);
}

}  // namespace

extern "C" const char* mnnx_version(void) {
    try {
        const char* version = MNN::getVersion();
        return version != nullptr ? version : "";
    } catch (...) {
        return "";
    }
}

extern "C" MnnxStatus mnnx_capabilities(MnnxCapabilities* out) {
    if (out == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out = MnnxCapabilities{};
    try {
        std::shared_ptr<MNN::Express::Executor> executor =
            MNN::Express::ExecutorScope::Current();
        if (!executor) {
            return MNNX_ERROR_INVALID_STATE;
        }
        out->fp16 =
            executor->getCurrentRuntimeStatus(MNN::STATUS_SUPPORT_FP16) != 0
                ? 1
                : 0;
        out->dot_product =
            executor->getCurrentRuntimeStatus(MNN::STATUS_SUPPORT_DOT_PRODUCT) !=
                    0
                ? 1
                : 0;
        out->low_power =
            executor->getCurrentRuntimeStatus(MNN::STATUS_SUPPORT_POWER_LOW) != 0
                ? 1
                : 0;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_create_from_file(
    const char* path, MnnxInterpreter** out_interpreter) {
    if (out_interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_interpreter = nullptr;
    if (path == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::unique_ptr<MNN::Interpreter, MnnInterpreterDeleter> created(
            MNN::Interpreter::createFromFile(path));
        if (!created) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        std::unique_ptr<MnnxInterpreter> wrapper(new MnnxInterpreter());
        wrapper->interpreter = created.release();
        const char* version = wrapper->interpreter->getModelVersion();
        wrapper->model_version = version != nullptr ? version : "";
        *out_interpreter = wrapper.release();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_create_from_buffer(
    const uint8_t* buffer, size_t size, MnnxInterpreter** out_interpreter) {
    if (out_interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_interpreter = nullptr;
    if (buffer == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (size == 0 ||
        size > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    try {
        std::unique_ptr<MNN::Interpreter, MnnInterpreterDeleter> created(
            MNN::Interpreter::createFromBuffer(buffer, size));
        if (!created) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        std::unique_ptr<MnnxInterpreter> wrapper(new MnnxInterpreter());
        wrapper->interpreter = created.release();
        const char* version = wrapper->interpreter->getModelVersion();
        wrapper->model_version = version != nullptr ? version : "";
        *out_interpreter = wrapper.release();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" void mnnx_interpreter_destroy(MnnxInterpreter* interpreter) {
    if (interpreter == nullptr) {
        return;
    }
    try {
        if (interpreter->interpreter != nullptr) {
            for (auto& entry : interpreter->sessions) {
                if (entry.second != nullptr &&
                    entry.second->session != nullptr) {
                    interpreter->interpreter->releaseSession(
                        entry.second->session);
                }
            }
            interpreter->sessions.clear();
            MNN::Interpreter::destroy(interpreter->interpreter);
            interpreter->interpreter = nullptr;
        } else {
            interpreter->sessions.clear();
        }
    } catch (...) {
    }
    delete interpreter;
}

extern "C" MnnxStatus mnnx_interpreter_set_session_mode(
    MnnxInterpreter* interpreter, int32_t mode) {
    if (interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (mode < 0 || mode > MNN::Interpreter::Module_Forward_Combine) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        interpreter->interpreter->setSessionMode(
            static_cast<MNN::Interpreter::SessionMode>(mode));
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_set_session_hint(
    MnnxInterpreter* interpreter, int32_t hint, int32_t value) {
    if (interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (hint < 0 || hint > MNN::Interpreter::CPU_SME2_NEON_DIVISION_RATIO) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        interpreter->interpreter->setSessionHint(
            static_cast<MNN::Interpreter::HintMode>(hint), value);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_set_cache_file(
    MnnxInterpreter* interpreter, const char* path) {
    if (interpreter == nullptr || path == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        interpreter->interpreter->setCacheFile(path);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_set_external_file(
    MnnxInterpreter* interpreter, const char* path) {
    if (interpreter == nullptr || path == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        interpreter->interpreter->setExternalFile(path);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_model_version(
    const MnnxInterpreter* interpreter, char* buffer, size_t capacity,
    size_t* out_len) {
    if (out_len == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_len = 0;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        return copy_string(interpreter->model_version.c_str(), buffer, capacity,
                           out_len);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_biz_code(
    const MnnxInterpreter* interpreter, char* buffer, size_t capacity,
    size_t* out_len) {
    if (out_len == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_len = 0;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        return copy_string(interpreter->interpreter->bizCode(), buffer,
                           capacity, out_len);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_uuid(const MnnxInterpreter* interpreter,
                                            char* buffer, size_t capacity,
                                            size_t* out_len) {
    if (out_len == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_len = 0;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        return copy_string(interpreter->interpreter->uuid(), buffer, capacity,
                           out_len);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_model_buffer(
    const MnnxInterpreter* interpreter, uint8_t* buffer, size_t capacity,
    size_t* out_size) {
    if (out_size == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_size = 0;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        std::pair<const void*, size_t> model_buffer =
            interpreter->interpreter->getModelBuffer();
        const void* source = model_buffer.first;
        size_t source_size = source != nullptr ? model_buffer.second : 0;
        return copy_bytes(source, source_size, buffer, capacity, out_size);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_update_cache_file(
    MnnxInterpreter* interpreter, MnnxSession* session) {
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        MNN::ErrorCode code = interpreter->interpreter->updateCacheFile(
            session->session);
        return raw_mnn_status(code);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_update_session_to_model(
    MnnxInterpreter* interpreter, MnnxSession* session) {
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        MNN::ErrorCode code =
            interpreter->interpreter->updateSessionToModel(session->session);
        return raw_mnn_status(code);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_release_model(
    MnnxInterpreter* interpreter) {
    if (interpreter == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        interpreter->interpreter->releaseModel();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_create_session(
    MnnxInterpreter* interpreter, const MnnxSessionOptions* options,
    MnnxSession** out_session) {
    return create_session_impl(interpreter, options, 1, false, out_session);
}

extern "C" MnnxStatus mnnx_interpreter_create_multipath_session(
    MnnxInterpreter* interpreter, const MnnxSessionOptions* options,
    size_t option_count, MnnxSession** out_session) {
    return create_session_impl(interpreter, options, option_count, true,
                               out_session);
}

extern "C" MnnxStatus mnnx_interpreter_release_session(
    MnnxInterpreter* interpreter, MnnxSession* session) {
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        bool released =
            interpreter->interpreter->releaseSession(session->session);
        for (auto it = interpreter->sessions.begin();
             it != interpreter->sessions.end(); ++it) {
            if (it->second.get() == session) {
                interpreter->sessions.erase(it);
                break;
            }
        }
        return released ? MNNX_OK : MNNX_ERROR_INVALID_STATE;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_run_session(
    MnnxInterpreter* interpreter, MnnxSession* session) {
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        return raw_mnn_status(
            interpreter->interpreter->runSession(session->session));
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_run_session_with_callback(
    MnnxInterpreter* interpreter, MnnxSession* session,
    MnnxRunCallback before, MnnxRunCallback after, void* user_data) {
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        MNN::TensorCallBackWithInfo before_cb =
            make_callback(before, user_data);
        MNN::TensorCallBackWithInfo after_cb =
            make_callback(after, user_data);
        return raw_mnn_status(
            interpreter->interpreter->runSessionWithCallBackInfo(
                session->session, before_cb, after_cb, true));
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_resize_tensor(
    MnnxInterpreter* interpreter, MnnxSession* session, MnnxTensor* tensor,
    const int32_t* dims, size_t dims_count) {
    if (interpreter == nullptr || session == nullptr || tensor == nullptr ||
        dims == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (dims_count == 0 || dims_count > MNNX_MAX_TENSOR_DIMENSIONS) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    try {
        std::vector<int> shape;
        shape.reserve(dims_count);
        for (size_t i = 0; i < dims_count; ++i) {
            if (dims[i] <= 0) {
                return MNNX_ERROR_INVALID_ARGUMENT;
            }
            shape.push_back(static_cast<int>(dims[i]));
        }

        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        if (tensor->tensor == nullptr || tensor->owned ||
            tensor->owner_session != session) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        interpreter->interpreter->resizeTensor(tensor->tensor, shape);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_resize_session(
    MnnxInterpreter* interpreter, MnnxSession* session) {
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        if (interpreter->interpreter->getModelBuffer().first == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        interpreter->interpreter->resizeSession(session->session);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_input_count(
    MnnxInterpreter* interpreter, MnnxSession* session, size_t* out_count) {
    if (out_count == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_count = 0;
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        *out_count = interpreter->interpreter
                         ->getSessionInputAll(session->session)
                         .size();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_output_count(
    MnnxInterpreter* interpreter, MnnxSession* session, size_t* out_count) {
    if (out_count == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_count = 0;
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        *out_count = interpreter->interpreter
                         ->getSessionOutputAll(session->session)
                         .size();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_input_name(
    MnnxInterpreter* interpreter, MnnxSession* session, size_t index,
    char* buffer, size_t capacity, size_t* out_len) {
    if (out_len == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_len = 0;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        const auto& inputs =
            interpreter->interpreter->getSessionInputAll(session->session);
        if (index >= inputs.size()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        auto it = inputs.begin();
        std::advance(it, static_cast<std::ptrdiff_t>(index));
        return copy_string(it->first.c_str(), buffer, capacity, out_len);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_output_name(
    MnnxInterpreter* interpreter, MnnxSession* session, size_t index,
    char* buffer, size_t capacity, size_t* out_len) {
    if (out_len == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_len = 0;
    if (buffer == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        const auto& outputs =
            interpreter->interpreter->getSessionOutputAll(session->session);
        if (index >= outputs.size()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        auto it = outputs.begin();
        std::advance(it, static_cast<std::ptrdiff_t>(index));
        return copy_string(it->first.c_str(), buffer, capacity, out_len);
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_input_at(
    MnnxInterpreter* interpreter, MnnxSession* session, size_t index,
    MnnxTensor** out_tensor) {
    if (out_tensor == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_tensor = nullptr;
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        const auto& inputs =
            interpreter->interpreter->getSessionInputAll(session->session);
        if (index >= inputs.size()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        auto it = inputs.begin();
        std::advance(it, static_cast<std::ptrdiff_t>(index));
        MNN::Tensor* tensor = it->second;
        if (tensor == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        MnnxTensor* wrapper =
            mnnx_internal_get_session_tensor(session, tensor);
        if (wrapper == nullptr) {
            return MNNX_ERROR_INTERNAL;
        }
        *out_tensor = wrapper;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_output_at(
    MnnxInterpreter* interpreter, MnnxSession* session, size_t index,
    MnnxTensor** out_tensor) {
    if (out_tensor == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_tensor = nullptr;
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        const auto& outputs =
            interpreter->interpreter->getSessionOutputAll(session->session);
        if (index >= outputs.size()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        auto it = outputs.begin();
        std::advance(it, static_cast<std::ptrdiff_t>(index));
        MNN::Tensor* tensor = it->second;
        if (tensor == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        MnnxTensor* wrapper =
            mnnx_internal_get_session_tensor(session, tensor);
        if (wrapper == nullptr) {
            return MNNX_ERROR_INTERNAL;
        }
        *out_tensor = wrapper;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_session_stats(
    MnnxInterpreter* interpreter, MnnxSession* session,
    MnnxSessionStats* out_stats) {
    if (out_stats == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_stats = MnnxSessionStats{};
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        float memory_mb = 0.0F;
        float flops_m = 0.0F;
        int threads = 0;
        int resize_status = 0;
        if (!interpreter->interpreter->getSessionInfo(
                session->session, MNN::Interpreter::MEMORY, &memory_mb) ||
            !interpreter->interpreter->getSessionInfo(
                session->session, MNN::Interpreter::FLOPS, &flops_m) ||
            !interpreter->interpreter->getSessionInfo(
                session->session, MNN::Interpreter::THREAD_NUMBER,
                &threads) ||
            !interpreter->interpreter->getSessionInfo(
                session->session, MNN::Interpreter::RESIZE_STATUS,
                &resize_status)) {
            return MNNX_ERROR_UNSUPPORTED;
        }
        out_stats->memory_mb = memory_mb;
        out_stats->flops_m = flops_m;
        out_stats->threads = static_cast<int32_t>(threads);
        out_stats->resize_status = static_cast<int32_t>(resize_status);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_session_backends(
    MnnxInterpreter* interpreter, MnnxSession* session,
    int32_t* out_backends, size_t capacity, size_t* out_count) {
    if (out_count == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_count = 0;
    if (out_backends == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        size_t count = session->config_count;
        *out_count = count;
        if (out_backends == nullptr) {
            return MNNX_OK;
        }
        if (capacity < count) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        // MNN's BACKENDS contract requires capacity >= 1 + config count.
        std::vector<int> backends(count + 1, 0);
        if (!interpreter->interpreter->getSessionInfo(
                session->session, MNN::Interpreter::BACKENDS,
                backends.data())) {
            return MNNX_ERROR_UNSUPPORTED;
        }
        for (size_t i = 0; i < count; ++i) {
            out_backends[i] = static_cast<int32_t>(backends[i]);
        }
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_interpreter_wait_session(
    MnnxInterpreter* interpreter, MnnxSession* session) {
    if (interpreter == nullptr || session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        std::lock_guard<std::mutex> lock(interpreter->mutex);
        if (interpreter->interpreter == nullptr) {
            return MNNX_ERROR_INVALID_STATE;
        }
        MnnxStatus status =
            mnnx_internal_session_locked(interpreter, session);
        if (status != MNNX_OK) {
            return status;
        }
        const auto& outputs =
            interpreter->interpreter->getSessionOutputAll(session->session);
        for (const auto& entry : outputs) {
            if (entry.second == nullptr) {
                continue;
            }
            int result =
                entry.second->wait(MNN::Tensor::MAP_TENSOR_READ, true);
            if (result != 0) {
                return static_cast<MnnxStatus>(result);
            }
        }
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
