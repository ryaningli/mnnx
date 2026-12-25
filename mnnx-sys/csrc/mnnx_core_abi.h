/*
 * mnnx_core_abi.h
 *
 * Core C ABI for the mnnx shim.
 *
 * Ownership and error conventions:
 * - `MnnxInterpreter`, `MnnxSession`, and `MnnxTensor` are opaque handles.
 * - Host tensors are owned by the caller and released with
 *   `mnnx_tensor_destroy`. Session tensor handles are borrowed from the
 *   session; they stay valid until `mnnx_interpreter_release_session` or
 *   `mnnx_interpreter_destroy` and must not be destroyed by the caller.
 * - Fallible functions return `MnnxStatus`. Negative values are shim status
 *   codes; positive non-zero values are raw MNN `ErrorCode` values passed
 *   through from the native call.
 * - Copy functions with `buffer`, `capacity`, and `out_len`/`out_size`
 *   support a size query: pass `buffer == NULL` and `capacity == 0` to receive
 *   the required size. For strings the required size includes the terminating
 *   NUL byte. If the buffer is too small the required size is still written
 *   and `MNNX_ERROR_INVALID_ARGUMENT` is returned.
 * - Unless stated otherwise, null pointer arguments return
 *   `MNNX_ERROR_NULL_POINTER`.
 */

#ifndef MNNX_CORE_ABI_H
#define MNNX_CORE_ABI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MnnxInterpreter MnnxInterpreter;
typedef struct MnnxSession MnnxSession;
typedef struct MnnxTensor MnnxTensor;

/*
 * Interpreter notes:
 * - `mnnx_interpreter_create_from_buffer` rejects `size == 0` and
 *   `size > INT32_MAX` (MNN truncates the size to `int`).
 * - `mnnx_interpreter_model_version` returns a string captured when the handle
 *   is created, so it stays valid after `mnnx_interpreter_release_model`.
 * - `mnnx_interpreter_resize_session` returns MNNX_ERROR_INVALID_STATE after
 *   `mnnx_interpreter_release_model`; MNN's resizeSession itself returns void.
 */

typedef enum MnnxStatus {
    MNNX_OK = 0,
    MNNX_ERROR_INVALID_ARGUMENT = -1,
    MNNX_ERROR_NULL_POINTER = -2,
    MNNX_ERROR_INTERNAL = -3,
    MNNX_ERROR_OPERATION_FAILED = -4,
    MNNX_ERROR_UNSUPPORTED = -5,
    MNNX_ERROR_MEDIA_DECODE = -6,
    MNNX_ERROR_INVALID_STATE = -7
} MnnxStatus;

/* MNNForwardType values. */
typedef enum MnnxBackend {
    MNNX_BACKEND_CPU = 0,
    MNNX_BACKEND_METAL = 1,
    MNNX_BACKEND_CUDA = 2,
    MNNX_BACKEND_OPENCL = 3,
    MNNX_BACKEND_AUTO = 4,
    MNNX_BACKEND_NN = 5,
    MNNX_BACKEND_OPENGL = 6,
    MNNX_BACKEND_VULKAN = 7,
    MNNX_BACKEND_HEXAGON = 10,
    MNNX_BACKEND_CPU_EXTENSION = 13,
    MNNX_BACKEND_MUSA = 15,
    MNNX_BACKEND_QNN = 16
} MnnxBackend;

/* MNN Tensor::DimensionType values. */
typedef enum MnnxDimensionType {
    MNNX_DIMENSION_TENSORFLOW = 0,
    MNNX_DIMENSION_CAFFE = 1,
    MNNX_DIMENSION_CAFFE_C4 = 2
} MnnxDimensionType;

/* MNN BackendConfig precision values. */
typedef enum MnnxPrecision {
    MNNX_PRECISION_NORMAL = 0,
    MNNX_PRECISION_HIGH = 1,
    MNNX_PRECISION_LOW = 2,
    MNNX_PRECISION_LOW_BF16 = 3
} MnnxPrecision;

/* MNN BackendConfig power values. */
typedef enum MnnxPower {
    MNNX_POWER_NORMAL = 0,
    MNNX_POWER_HIGH = 1,
    MNNX_POWER_LOW = 2
} MnnxPower;

/* MNN BackendConfig memory values. */
typedef enum MnnxMemory {
    MNNX_MEMORY_NORMAL = 0,
    MNNX_MEMORY_HIGH = 1,
    MNNX_MEMORY_LOW = 2
} MnnxMemory;

/* MNN Tensor::MapType values. */
typedef enum MnnxTensorMapType {
    MNNX_TENSOR_MAP_WRITE = 0,
    MNNX_TENSOR_MAP_READ = 1
} MnnxTensorMapType;

/* MNN ScheduleConfig::Path::Mode values. */
typedef enum MnnxPathMode {
    MNNX_PATH_OP = 0,
    MNNX_PATH_TENSOR = 1
} MnnxPathMode;

/* halide_type_code_t values. */
typedef enum MnnxDTypeCode {
    MNNX_DTYPE_CODE_INT = 0,
    MNNX_DTYPE_CODE_UINT = 1,
    MNNX_DTYPE_CODE_FLOAT = 2,
    MNNX_DTYPE_CODE_HANDLE = 3,
    MNNX_DTYPE_CODE_BFLOAT = 4
} MnnxDTypeCode;

/* Maximum dimensions stored by MNN::Tensor. */
#define MNNX_MAX_TENSOR_DIMENSIONS 9

typedef struct MnnxCapabilities {
    uint8_t fp16;
    uint8_t dot_product;
    uint8_t low_power;
} MnnxCapabilities;

typedef struct MnnxDType {
    uint8_t code;
    uint8_t bits;
    uint16_t lanes;
} MnnxDType;

typedef struct MnnxSchedulePath {
    const char* const* inputs;
    size_t input_count;
    const char* const* outputs;
    size_t output_count;
    int32_t mode;
} MnnxSchedulePath;

/*
 * Flag-based session configuration. The shim starts from default-constructed
 * MNN ScheduleConfig and BackendConfig and overwrites only fields whose
 * `has_*` flag is non-zero. A zero-initialized struct leaves every MNN
 * default intact.
 */
typedef struct MnnxSessionOptions {
    uint8_t has_backend;
    int32_t backend;

    uint8_t has_num_threads;
    int32_t num_threads;

    uint8_t has_precision;
    int32_t precision;

    uint8_t has_power;
    int32_t power;

    uint8_t has_memory;
    int32_t memory;

    uint8_t has_flags;
    uint64_t flags;

    uint8_t has_backup_backend;
    int32_t backup_backend;

    const char* const* save_tensors;
    size_t save_tensor_count;

    uint8_t has_path;
    MnnxSchedulePath path;
} MnnxSessionOptions;

typedef struct MnnxSessionStats {
    float memory_mb;
    float flops_m;
    int32_t threads;
    int32_t resize_status;
} MnnxSessionStats;

typedef struct MnnxOperatorInfo {
    const char* name;
    const char* type_name;
    float flops;
    size_t tensor_count;
} MnnxOperatorInfo;

/*
 * Run callback invoked before and after each operator. Return true to
 * continue, false to skip/cancel. The `info` strings are valid only for the
 * duration of the callback. Either callback may be NULL.
 */
typedef bool (*MnnxRunCallback)(void* user_data, const MnnxOperatorInfo* info);

/* Version and runtime capabilities. */
const char* mnnx_version(void);
MnnxStatus mnnx_capabilities(MnnxCapabilities* out);

/* Interpreter lifecycle, options, and metadata. */
MnnxStatus mnnx_interpreter_create_from_file(const char* path,
                                             MnnxInterpreter** out_interpreter);
MnnxStatus mnnx_interpreter_create_from_buffer(const uint8_t* buffer,
                                               size_t size,
                                               MnnxInterpreter** out_interpreter);
void mnnx_interpreter_destroy(MnnxInterpreter* interpreter);
MnnxStatus mnnx_interpreter_set_session_mode(MnnxInterpreter* interpreter,
                                             int32_t mode);
MnnxStatus mnnx_interpreter_set_session_hint(MnnxInterpreter* interpreter,
                                             int32_t hint,
                                             int32_t value);
MnnxStatus mnnx_interpreter_set_cache_file(MnnxInterpreter* interpreter,
                                           const char* path);
MnnxStatus mnnx_interpreter_set_external_file(MnnxInterpreter* interpreter,
                                              const char* path);
MnnxStatus mnnx_interpreter_model_version(
    const MnnxInterpreter* interpreter, char* buffer, size_t capacity,
    size_t* out_len);
MnnxStatus mnnx_interpreter_biz_code(const MnnxInterpreter* interpreter,
                                     char* buffer, size_t capacity,
                                     size_t* out_len);
MnnxStatus mnnx_interpreter_uuid(const MnnxInterpreter* interpreter,
                                 char* buffer, size_t capacity,
                                 size_t* out_len);
MnnxStatus mnnx_interpreter_model_buffer(const MnnxInterpreter* interpreter,
                                         uint8_t* buffer, size_t capacity,
                                         size_t* out_size);
MnnxStatus mnnx_interpreter_update_cache_file(MnnxInterpreter* interpreter,
                                              MnnxSession* session);
MnnxStatus mnnx_interpreter_update_session_to_model(
    MnnxInterpreter* interpreter, MnnxSession* session);
MnnxStatus mnnx_interpreter_release_model(MnnxInterpreter* interpreter);

/*
 * Session creation. Options are validated before the interpreter handle is
 * checked, so invalid options return MNNX_ERROR_INVALID_ARGUMENT even if the
 * interpreter pointer is NULL. Zero thread counts, out-of-range enum values,
 * and invalid path modes are rejected.
 */
MnnxStatus mnnx_interpreter_create_session(
    MnnxInterpreter* interpreter, const MnnxSessionOptions* options,
    MnnxSession** out_session);
MnnxStatus mnnx_interpreter_create_multipath_session(
    MnnxInterpreter* interpreter, const MnnxSessionOptions* options,
    size_t option_count, MnnxSession** out_session);
MnnxStatus mnnx_interpreter_release_session(MnnxInterpreter* interpreter,
                                            MnnxSession* session);

/* Session execution, resizing, tensors, and metadata. */
MnnxStatus mnnx_interpreter_run_session(MnnxInterpreter* interpreter,
                                        MnnxSession* session);
MnnxStatus mnnx_interpreter_run_session_with_callback(
    MnnxInterpreter* interpreter, MnnxSession* session,
    MnnxRunCallback before, MnnxRunCallback after, void* user_data);
MnnxStatus mnnx_interpreter_resize_tensor(
    MnnxInterpreter* interpreter, MnnxSession* session, MnnxTensor* tensor,
    const int32_t* dims, size_t dims_count);
MnnxStatus mnnx_interpreter_resize_session(MnnxInterpreter* interpreter,
                                           MnnxSession* session);
MnnxStatus mnnx_interpreter_input_count(MnnxInterpreter* interpreter,
                                        MnnxSession* session,
                                        size_t* out_count);
MnnxStatus mnnx_interpreter_output_count(MnnxInterpreter* interpreter,
                                         MnnxSession* session,
                                         size_t* out_count);
MnnxStatus mnnx_interpreter_input_name(MnnxInterpreter* interpreter,
                                       MnnxSession* session, size_t index,
                                       char* buffer, size_t capacity,
                                       size_t* out_len);
MnnxStatus mnnx_interpreter_output_name(MnnxInterpreter* interpreter,
                                        MnnxSession* session, size_t index,
                                        char* buffer, size_t capacity,
                                        size_t* out_len);
MnnxStatus mnnx_interpreter_input_at(MnnxInterpreter* interpreter,
                                     MnnxSession* session, size_t index,
                                     MnnxTensor** out_tensor);
MnnxStatus mnnx_interpreter_output_at(MnnxInterpreter* interpreter,
                                      MnnxSession* session, size_t index,
                                      MnnxTensor** out_tensor);
MnnxStatus mnnx_interpreter_session_stats(MnnxInterpreter* interpreter,
                                          MnnxSession* session,
                                          MnnxSessionStats* out_stats);
MnnxStatus mnnx_interpreter_session_backends(MnnxInterpreter* interpreter,
                                             MnnxSession* session,
                                             int32_t* out_backends,
                                             size_t capacity,
                                             size_t* out_count);
MnnxStatus mnnx_interpreter_wait_session(MnnxInterpreter* interpreter,
                                         MnnxSession* session);

/* Host tensor creation, metadata, mapping, and destruction. */
MnnxStatus mnnx_tensor_create_host(const int32_t* dims, size_t dims_count,
                                   uint8_t dtype_code, uint8_t dtype_bits,
                                   uint16_t dtype_lanes, int32_t layout,
                                   MnnxTensor** out_tensor);
void mnnx_tensor_destroy(MnnxTensor* tensor);
MnnxStatus mnnx_tensor_layout(const MnnxTensor* tensor, int32_t* out_layout);
MnnxStatus mnnx_tensor_dtype(const MnnxTensor* tensor, MnnxDType* out_dtype);
MnnxStatus mnnx_tensor_rank(const MnnxTensor* tensor, int32_t* out_rank);
MnnxStatus mnnx_tensor_shape(const MnnxTensor* tensor, int32_t* out_dims,
                             size_t capacity, int32_t* out_rank);
MnnxStatus mnnx_tensor_byte_size(const MnnxTensor* tensor, size_t* out_bytes);
MnnxStatus mnnx_tensor_map(MnnxTensor* tensor, int32_t map_type,
                           int32_t layout, void** out_ptr);
MnnxStatus mnnx_tensor_unmap(MnnxTensor* tensor, int32_t map_type,
                             int32_t layout, void* mapped_ptr);

#ifdef __cplusplus
}
#endif

#endif /* MNNX_CORE_ABI_H */
