#include "mnnx_llm_internal.hpp"

#include <limits>

extern "C" void mnnx_var_destroy(MnnxVar* var) {
    if (var == nullptr) {
        return;
    }
    try {
        delete var;
    } catch (...) {
    }
}

extern "C" MnnxStatus mnnx_var_clone(const MnnxVar* var, MnnxVar** out_var) {
    if (out_var == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_var = nullptr;
    const MnnxStatus ready = mnnx_internal_require_var(var);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        auto* handle = new MnnxVar{var->var};
        *out_var = handle;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_var_shape(const MnnxVar* var, int32_t* out_dims,
                                     size_t capacity, int32_t* out_rank) {
    if (out_rank == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_rank = 0;
    if (out_dims == nullptr && capacity != 0) {
        return MNNX_ERROR_NULL_POINTER;
    }
    const MnnxStatus ready = mnnx_internal_require_var(var);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const MNN::Express::Variable::Info* info = var->var->getInfo();
        if (info == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        const std::vector<int>& dims = info->dim;
        if (dims.size() >
            static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            return MNNX_ERROR_INTERNAL;
        }
        *out_rank = static_cast<int32_t>(dims.size());
        if (out_dims == nullptr) {
            return MNNX_OK;
        }
        if (capacity < dims.size()) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < dims.size(); ++i) {
            out_dims[i] = static_cast<int32_t>(dims[i]);
        }
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_var_dtype(const MnnxVar* var,
                                     MnnxDType* out_dtype) {
    if (out_dtype == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_dtype = MnnxDType{};
    const MnnxStatus ready = mnnx_internal_require_var(var);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const MNN::Express::Variable::Info* info = var->var->getInfo();
        if (info == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        out_dtype->code = static_cast<uint8_t>(info->type.code);
        out_dtype->bits = info->type.bits;
        out_dtype->lanes = info->type.lanes;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_var_layout(const MnnxVar* var,
                                      int32_t* out_layout) {
    if (out_layout == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_layout = 0;
    const MnnxStatus ready = mnnx_internal_require_var(var);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const MNN::Express::Variable::Info* info = var->var->getInfo();
        if (info == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        switch (info->order) {
        case MNN::Express::NHWC:
            *out_layout = MNNX_DIMENSION_TENSORFLOW;
            return MNNX_OK;
        case MNN::Express::NCHW:
            *out_layout = MNNX_DIMENSION_CAFFE;
            return MNNX_OK;
        case MNN::Express::NC4HW4:
            *out_layout = MNNX_DIMENSION_CAFFE_C4;
            return MNNX_OK;
        }
        return MNNX_ERROR_UNSUPPORTED;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_var_element_count(const MnnxVar* var,
                                             size_t* out_count) {
    if (out_count == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_count = 0;
    const MnnxStatus ready = mnnx_internal_require_var(var);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const MNN::Express::Variable::Info* info = var->var->getInfo();
        if (info == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        *out_count = info->size;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}

extern "C" MnnxStatus mnnx_var_read_f32(MnnxVar* var,
                                        const float** out_data) {
    if (out_data == nullptr) {
        return MNNX_ERROR_NULL_POINTER;
    }
    *out_data = nullptr;
    const MnnxStatus ready = mnnx_internal_require_var(var);
    if (ready != MNNX_OK) {
        return ready;
    }
    try {
        const MNN::Express::Variable::Info* info = var->var->getInfo();
        if (info == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        if (info->type.code != halide_type_float || info->type.bits != 32 ||
            info->type.lanes != 1) {
            return MNNX_ERROR_INVALID_ARGUMENT;
        }
        const float* data = var->var->readMap<float>();
        if (data == nullptr) {
            return MNNX_ERROR_OPERATION_FAILED;
        }
        *out_data = data;
        return MNNX_OK;
    } catch (...) {
        return MNNX_ERROR_INTERNAL;
    }
}
