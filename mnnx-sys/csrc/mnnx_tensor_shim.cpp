#include "mnnx_core_internal.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace {

bool checked_mul(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool valid_map_type(int32_t map_type) {
    return map_type == MNNX_TENSOR_MAP_READ || map_type == MNNX_TENSOR_MAP_WRITE;
}

bool valid_layout(int32_t layout) {
    return layout == MNNX_DIMENSION_TENSORFLOW ||
           layout == MNNX_DIMENSION_CAFFE ||
           layout == MNNX_DIMENSION_CAFFE_C4;
}

MnnxStatus tensor_ready(const MnnxTensor* tensor) {
    if (tensor == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (tensor->tensor == nullptr) {
        return MNNX_ERROR_INVALID_STATE;
    }
    return MNNX_OK;
}

}  // namespace

MnnxTensor* mnnx_internal_get_session_tensor(MnnxSession* session,
                                             MNN::Tensor* tensor) {
    if (session == nullptr || tensor == nullptr) {
        return nullptr;
    }
    auto found = session->tensor_cache.find(tensor);
    if (found != session->tensor_cache.end()) {
        return found->second.get();
    }
    std::unique_ptr<MnnxTensor> wrapper(new MnnxTensor());
    wrapper->tensor = tensor;
    wrapper->owned = false;
    wrapper->owner_session = session;
    MnnxTensor* raw = wrapper.get();
    session->tensor_cache.emplace(tensor, std::move(wrapper));
    return raw;
}

extern "C" MnnxStatus mnnx_tensor_create_host(const int32_t* dims,
                                              size_t dims_count,
                                              uint8_t dtype_code,
                                              uint8_t dtype_bits,
                                              uint16_t dtype_lanes,
                                              int32_t layout,
                                              MnnxTensor** out_tensor) {
    if (out_tensor == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_tensor = nullptr;
    if (dims_count == 0 || dims_count > MNNX_MAX_TENSOR_DIMENSIONS) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (dims == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    if (layout < MNNX_DIMENSION_TENSORFLOW || layout > MNNX_DIMENSION_CAFFE) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (dtype_code > MNNX_DTYPE_CODE_BFLOAT || dtype_bits == 0 ||
        dtype_lanes == 0) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }

    size_t elements = 1;
    std::vector<int> shape;
    try {
        shape.reserve(dims_count);
        for (size_t i = 0; i < dims_count; ++i) {
            if (dims[i] <= 0) {
                return MNNX_ERROR_INVALID_ARGUMENT;
            }
            if (!checked_mul(elements, static_cast<size_t>(dims[i]),
                             &elements)) {
                return MNNX_ERROR_INVALID_ARGUMENT;
            }
            shape.push_back(static_cast<int>(dims[i]));
        }
        size_t bytes_per_element =
            (static_cast<size_t>(dtype_bits) + 7U) / 8U;
        size_t total_bytes = 0;
        if (!checked_mul(elements, bytes_per_element, &total_bytes) ||
            total_bytes > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }

        try {
            halide_type_t type(
                static_cast<halide_type_code_t>(dtype_code), dtype_bits,
                dtype_lanes);
            auto dimension_type =
                static_cast<MNN::Tensor::DimensionType>(layout);
            std::unique_ptr<MNN::Tensor, MnnTensorDeleter> tensor(
                MNN::Tensor::create(shape, type, nullptr, dimension_type));
            if (!tensor) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            void* mapped = tensor->map(MNN::Tensor::MAP_TENSOR_WRITE,
                                       dimension_type);
            if (mapped == nullptr) {
                return MNNX_ERROR_OPERATION_FAILED;
            }
            std::memset(mapped, 0, total_bytes);
            tensor->unmap(MNN::Tensor::MAP_TENSOR_WRITE, dimension_type,
                          mapped);

            std::unique_ptr<MnnxTensor> wrapper(new MnnxTensor());
            wrapper->tensor = tensor.release();
            wrapper->owned = true;
            wrapper->owner_session = nullptr;
            *out_tensor = wrapper.release();
            return MNNX_OK;
        } catch (...) {
            return MNNX_ERROR_INTERNAL;
        }
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" void mnnx_tensor_destroy(MnnxTensor* tensor) {
    if (tensor == nullptr) {
        return;
    }
    try {
        if (!tensor->owned) {
            // Session tensor wrappers are owned by the session cache.
            return;
        }
        MNN::Tensor* owned = tensor->tensor;
        tensor->tensor = nullptr;
        delete tensor;
        if (owned != nullptr) {
            MNN::Tensor::destroy(owned);
        }
    } catch (...) {
    }
}

extern "C" MnnxStatus mnnx_tensor_layout(const MnnxTensor* tensor,
                                         int32_t* out_layout) {
    if (out_layout == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_layout = 0;
    MnnxStatus ready = tensor_ready(tensor);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        *out_layout =
            static_cast<int32_t>(tensor->tensor->getDimensionType());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tensor_dtype(const MnnxTensor* tensor,
                                        MnnxDType* out_dtype) {
    if (out_dtype == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_dtype = MnnxDType{};
    MnnxStatus ready = tensor_ready(tensor);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        halide_type_t type = tensor->tensor->getType();
        out_dtype->code = static_cast<uint8_t>(type.code);
        out_dtype->bits = type.bits;
        out_dtype->lanes = type.lanes;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tensor_rank(const MnnxTensor* tensor,
                                       int32_t* out_rank) {
    if (out_rank == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_rank = 0;
    MnnxStatus ready = tensor_ready(tensor);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        *out_rank = static_cast<int32_t>(tensor->tensor->dimensions());
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tensor_shape(const MnnxTensor* tensor,
                                        int32_t* out_dims, size_t capacity,
                                        int32_t* out_rank) {
    if (out_rank == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_rank = 0;
    if (out_dims == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    MnnxStatus ready = tensor_ready(tensor);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        std::vector<int> shape = tensor->tensor->shape();
        *out_rank = static_cast<int32_t>(shape.size());
        if (out_dims == nullptr) {
            return MNNX_OK;
        }
        if (capacity < shape.size()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < shape.size(); ++i) {
            out_dims[i] = static_cast<int32_t>(shape[i]);
        }
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tensor_byte_size(const MnnxTensor* tensor,
                                            size_t* out_bytes) {
    if (out_bytes == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_bytes = 0;
    MnnxStatus ready = tensor_ready(tensor);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        *out_bytes = tensor->tensor->usize();
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tensor_map(MnnxTensor* tensor, int32_t map_type,
                                      int32_t layout, void** out_ptr) {
    if (out_ptr == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_ptr = nullptr;
    MnnxStatus ready = tensor_ready(tensor);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!valid_map_type(map_type) || !valid_layout(layout)) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    try {
        void* mapped = tensor->tensor->map(
            static_cast<MNN::Tensor::MapType>(map_type),
            static_cast<MNN::Tensor::DimensionType>(layout));
        if (mapped == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        *out_ptr = mapped;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_tensor_unmap(MnnxTensor* tensor, int32_t map_type,
                                        int32_t layout, void* mapped_ptr) {
    MnnxStatus ready = tensor_ready(tensor);
    if (ready != MNNX_OK) {
        return ready;
    }
    if (!valid_map_type(map_type) || !valid_layout(layout)) {
        return MNNX_ERROR_INVALID_ARGUMENT;
    }
    if (mapped_ptr == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    try {
        tensor->tensor->unmap(static_cast<MNN::Tensor::MapType>(map_type),
                              static_cast<MNN::Tensor::DimensionType>(layout),
                              mapped_ptr);
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
