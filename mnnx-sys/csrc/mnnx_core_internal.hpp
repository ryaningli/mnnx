#ifndef MNNX_CORE_INTERNAL_HPP
#define MNNX_CORE_INTERNAL_HPP

#include "mnnx_core_abi.h"

#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

struct MnnxTensor {
    MNN::Tensor* tensor = nullptr;
    bool owned = false;
    MnnxSession* owner_session = nullptr;
};

struct MnnxSession {
    MNN::Session* session = nullptr;
    size_t config_count = 0;
    std::unordered_map<MNN::Tensor*, std::unique_ptr<MnnxTensor>> tensor_cache;
};

struct MnnxInterpreter {
    MNN::Interpreter* interpreter = nullptr;
    std::string model_version;
    mutable std::mutex mutex;
    std::unordered_map<MNN::Session*, std::unique_ptr<MnnxSession>> sessions;
};

struct MnnTensorDeleter {
    void operator()(MNN::Tensor* tensor) const {
        if (tensor != nullptr) {
            MNN::Tensor::destroy(tensor);
        }
    }
};

struct MnnInterpreterDeleter {
    void operator()(MNN::Interpreter* interpreter) const {
        if (interpreter != nullptr) {
            MNN::Interpreter::destroy(interpreter);
        }
    }
};

/*
 * Session lookup helpers. Callers must hold `interpreter->mutex`. The
 * pointer is compared by value before dereferencing so stale handles are not
 * followed.
 */
inline MnnxStatus mnnx_internal_session_locked(MnnxInterpreter* interpreter,
                                               MnnxSession* session) {
    if (session == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    for (const auto& entry : interpreter->sessions) {
        if (entry.second.get() == session) {
            return MNNX_OK;
        }
    }
    return MNNX_ERROR_INVALID_STATE;
}

/* Returns a cached borrowed wrapper for `tensor`; the wrapper is owned by the session. */
MnnxTensor* mnnx_internal_get_session_tensor(MnnxSession* session,
                                             MNN::Tensor* tensor);

#endif /* MNNX_CORE_INTERNAL_HPP */
