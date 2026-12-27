//! Smoke tests for the raw `mnnx-sys` core C ABI.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::{Mutex, MutexGuard};

use mnnx_sys::ffi;

static MODEL_LOCK: Mutex<()> = Mutex::new(());

fn lock_model() -> MutexGuard<'static, ()> {
    MODEL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn version_is_non_empty() {
    // SAFETY: mnnx_version returns a static NUL-terminated MNN version string.
    let pointer = unsafe { ffi::mnnx_version() };
    assert!(!pointer.is_null(), "MNN version pointer must not be null");
    // SAFETY: the pointer is non-null and points to a NUL-terminated string.
    let version = unsafe { CStr::from_ptr(pointer) }
        .to_str()
        .expect("MNN version must be valid UTF-8");
    assert!(!version.is_empty(), "MNN version must not be empty");
}

#[test]
fn capabilities_probe_succeeds() {
    let mut capabilities = ffi::MnnxCapabilities::default();
    // SAFETY: the output pointer points to a writable struct for the call.
    let status = unsafe { ffi::mnnx_capabilities(&mut capabilities) };
    assert_eq!(status, ffi::MNNX_OK);
    assert!(capabilities.fp16 <= 1);
    assert!(capabilities.dot_product <= 1);
    assert!(capabilities.low_power <= 1);
}

#[test]
fn null_and_invalid_interpreter_arguments_are_rejected() {
    let mut interpreter: *mut ffi::MnnxInterpreter = ptr::null_mut();
    // SAFETY: null path is tested for documented rejection.
    let status = unsafe { ffi::mnnx_interpreter_create_from_file(ptr::null(), &mut interpreter) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
    assert!(interpreter.is_null());

    let missing_path = CString::new("/path/to/missing.mnn").expect("static path is valid");
    // SAFETY: a null out pointer is tested for documented rejection.
    let status =
        unsafe { ffi::mnnx_interpreter_create_from_file(missing_path.as_ptr(), ptr::null_mut()) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);

    let buffer = [0_u8; 8];
    // SAFETY: a null buffer with a non-zero size is tested.
    let status =
        unsafe { ffi::mnnx_interpreter_create_from_buffer(ptr::null(), 8, &mut interpreter) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
    // SAFETY: a non-null buffer with zero size is tested.
    let status =
        unsafe { ffi::mnnx_interpreter_create_from_buffer(buffer.as_ptr(), 0, &mut interpreter) };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);
    // SAFETY: the size is rejected before MNN reads the buffer.
    let oversized = i32::MAX as usize + 1;
    let status = unsafe {
        ffi::mnnx_interpreter_create_from_buffer(buffer.as_ptr(), oversized, &mut interpreter)
    };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);
    assert!(interpreter.is_null());
    // SAFETY: a non-null zero buffer fails MNN model parsing.
    let status = unsafe {
        ffi::mnnx_interpreter_create_from_buffer(buffer.as_ptr(), buffer.len(), &mut interpreter)
    };
    assert_eq!(status, ffi::MNNX_ERROR_OPERATION_FAILED);
    assert!(interpreter.is_null());

    // SAFETY: null interpreter handle is tested against option setters.
    let status = unsafe { ffi::mnnx_interpreter_set_session_mode(ptr::null_mut(), 0) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
    // SAFETY: null interpreter handle is tested against hint setter.
    let status = unsafe { ffi::mnnx_interpreter_set_session_hint(ptr::null_mut(), 0, 1) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
    // SAFETY: null interpreter handle is tested against cache path setter.
    let status =
        unsafe { ffi::mnnx_interpreter_set_cache_file(ptr::null_mut(), missing_path.as_ptr()) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
    // SAFETY: null interpreter handle is tested against external path setter.
    let status =
        unsafe { ffi::mnnx_interpreter_set_external_file(ptr::null_mut(), missing_path.as_ptr()) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);

    let mut version_len = 0_usize;
    let mut version = [0 as c_char; 8];
    // SAFETY: null interpreter handle is tested for metadata copy.
    let status = unsafe {
        ffi::mnnx_interpreter_model_version(
            ptr::null(),
            version.as_mut_ptr(),
            version.len(),
            &mut version_len,
        )
    };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
    // SAFETY: null out-length pointer is tested for metadata copy.
    let status =
        unsafe { ffi::mnnx_interpreter_uuid(ptr::null(), ptr::null_mut(), 0, ptr::null_mut()) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);

    // SAFETY: destroy accepts null handles as a no-op.
    unsafe {
        ffi::mnnx_interpreter_destroy(ptr::null_mut());
        ffi::mnnx_interpreter_destroy(interpreter);
    }
}

#[test]
fn invalid_session_options_are_rejected_without_a_model() {
    let mut session: *mut ffi::MnnxSession = ptr::null_mut();

    let options = ffi::MnnxSessionOptions {
        has_num_threads: 1,
        num_threads: 0,
        ..Default::default()
    };
    // SAFETY: invalid options are validated before the null interpreter check.
    let status =
        unsafe { ffi::mnnx_interpreter_create_session(ptr::null_mut(), &options, &mut session) };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);
    assert!(session.is_null());

    let options = ffi::MnnxSessionOptions {
        has_precision: 1,
        precision: 99,
        ..Default::default()
    };
    // SAFETY: out-of-range precision is rejected by option validation.
    let status =
        unsafe { ffi::mnnx_interpreter_create_session(ptr::null_mut(), &options, &mut session) };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);

    let options = ffi::MnnxSessionOptions {
        has_backend: 1,
        backend: -5,
        ..Default::default()
    };
    // SAFETY: unknown forward types are rejected by option validation.
    let status =
        unsafe { ffi::mnnx_interpreter_create_session(ptr::null_mut(), &options, &mut session) };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);

    let options = ffi::MnnxSessionOptions::default();
    // SAFETY: valid default options reach the null interpreter check.
    let status =
        unsafe { ffi::mnnx_interpreter_create_session(ptr::null_mut(), &options, &mut session) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);

    // SAFETY: null options pointer is rejected.
    let status =
        unsafe { ffi::mnnx_interpreter_create_session(ptr::null_mut(), ptr::null(), &mut session) };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);

    // SAFETY: empty multipath option list is rejected.
    let status = unsafe {
        ffi::mnnx_interpreter_create_multipath_session(ptr::null_mut(), &options, 0, &mut session)
    };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);
    // SAFETY: null multipath option list is rejected.
    let status = unsafe {
        ffi::mnnx_interpreter_create_multipath_session(
            ptr::null_mut(),
            ptr::null(),
            1,
            &mut session,
        )
    };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
}

#[test]
fn host_tensor_metadata_mapping_and_zero_initialization_work() {
    let dims = [2_i32, 3_i32];
    let mut tensor: *mut ffi::MnnxTensor = ptr::null_mut();
    // SAFETY: all inputs are valid and the out pointer is writable.
    let status = unsafe {
        ffi::mnnx_tensor_create_host(
            dims.as_ptr(),
            dims.len(),
            ffi::MNNX_DTYPE_CODE_FLOAT as u8,
            32,
            1,
            ffi::MNNX_DIMENSION_TENSORFLOW as i32,
            &mut tensor,
        )
    };
    assert_eq!(status, ffi::MNNX_OK);
    assert!(!tensor.is_null());

    let mut layout = -1_i32;
    // SAFETY: tensor is a valid host tensor handle.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_layout(tensor, &mut layout) },
        ffi::MNNX_OK
    );
    assert_eq!(layout, ffi::MNNX_DIMENSION_TENSORFLOW as i32);

    let mut dtype = ffi::MnnxDType::default();
    // SAFETY: tensor is a valid host tensor handle.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_dtype(tensor, &mut dtype) },
        ffi::MNNX_OK
    );
    assert_eq!(dtype.code, ffi::MNNX_DTYPE_CODE_FLOAT as u8);
    assert_eq!(dtype.bits, 32);
    assert_eq!(dtype.lanes, 1);

    let mut rank = -1_i32;
    // SAFETY: tensor is a valid host tensor handle.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_rank(tensor, &mut rank) },
        ffi::MNNX_OK
    );
    assert_eq!(rank, 2);

    let mut shape = [0_i32; 2];
    let mut shape_rank = -1_i32;
    // SAFETY: tensor is valid and the output buffer holds two dimensions.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_shape(tensor, shape.as_mut_ptr(), shape.len(), &mut shape_rank) },
        ffi::MNNX_OK
    );
    assert_eq!(shape_rank, 2);
    assert_eq!(shape, dims);

    let mut bytes = 0_usize;
    // SAFETY: tensor is a valid host tensor handle.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_byte_size(tensor, &mut bytes) },
        ffi::MNNX_OK
    );
    assert_eq!(bytes, 2 * 3 * 4);

    let mut mapped: *mut c_void = ptr::null_mut();
    // SAFETY: tensor is valid and mapped is writable.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_map(
                tensor,
                ffi::MNNX_TENSOR_MAP_READ as i32,
                ffi::MNNX_DIMENSION_TENSORFLOW as i32,
                &mut mapped,
            )
        },
        ffi::MNNX_OK
    );
    assert!(!mapped.is_null());
    // SAFETY: the mapped buffer has `bytes` readable bytes until unmap.
    let contents = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), bytes) };
    assert!(
        contents.iter().all(|byte| *byte == 0),
        "host tensor memory must be zero-initialized"
    );
    // SAFETY: unmapping the pointer returned by map with the same layout.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_unmap(
                tensor,
                ffi::MNNX_TENSOR_MAP_READ as i32,
                ffi::MNNX_DIMENSION_TENSORFLOW as i32,
                mapped,
            )
        },
        ffi::MNNX_OK
    );

    // SAFETY: destroying a valid owned host tensor releases it.
    unsafe { ffi::mnnx_tensor_destroy(tensor) };
    // SAFETY: destroy accepts null handles as a no-op.
    unsafe { ffi::mnnx_tensor_destroy(ptr::null_mut()) };
}

#[test]
fn invalid_host_tensor_arguments_are_rejected() {
    let dims = [2_i32, 3_i32];
    let mut tensor: *mut ffi::MnnxTensor = ptr::null_mut();
    // SAFETY: null dims pointer is tested.
    let status = unsafe {
        ffi::mnnx_tensor_create_host(
            ptr::null(),
            2,
            ffi::MNNX_DTYPE_CODE_FLOAT as u8,
            32,
            1,
            ffi::MNNX_DIMENSION_TENSORFLOW as i32,
            &mut tensor,
        )
    };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);

    // SAFETY: zero dimension count is tested.
    let status = unsafe {
        ffi::mnnx_tensor_create_host(
            dims.as_ptr(),
            0,
            ffi::MNNX_DTYPE_CODE_FLOAT as u8,
            32,
            1,
            ffi::MNNX_DIMENSION_TENSORFLOW as i32,
            &mut tensor,
        )
    };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);

    let zero_dim = [0_i32, 3_i32];
    // SAFETY: non-positive dimension is tested.
    let status = unsafe {
        ffi::mnnx_tensor_create_host(
            zero_dim.as_ptr(),
            zero_dim.len(),
            ffi::MNNX_DTYPE_CODE_FLOAT as u8,
            32,
            1,
            ffi::MNNX_DIMENSION_TENSORFLOW as i32,
            &mut tensor,
        )
    };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);

    // SAFETY: packed NC4HW4 layout is not a linear host layout.
    let status = unsafe {
        ffi::mnnx_tensor_create_host(
            dims.as_ptr(),
            dims.len(),
            ffi::MNNX_DTYPE_CODE_FLOAT as u8,
            32,
            1,
            ffi::MNNX_DIMENSION_CAFFE_C4 as i32,
            &mut tensor,
        )
    };
    assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);

    // SAFETY: null out pointer is tested.
    let status = unsafe {
        ffi::mnnx_tensor_create_host(
            dims.as_ptr(),
            dims.len(),
            ffi::MNNX_DTYPE_CODE_FLOAT as u8,
            32,
            1,
            ffi::MNNX_DIMENSION_TENSORFLOW as i32,
            ptr::null_mut(),
        )
    };
    assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
    assert!(tensor.is_null());
}

#[test]
fn model_smoke_when_configured() {
    let Some(model) = std::env::var_os("MNNX_TEST_MODEL") else {
        eprintln!("skipping model smoke test: MNNX_TEST_MODEL is not set");
        return;
    };
    if model.is_empty() {
        eprintln!("skipping model smoke test: MNNX_TEST_MODEL is empty");
        return;
    }
    let model_path = std::path::PathBuf::from(model);
    if !model_path.is_file() {
        eprintln!("skipping model smoke test: MNNX_TEST_MODEL points to a missing path");
        return;
    }
    let path = CString::new(model_path.to_string_lossy().as_bytes())
        .expect("model path must not contain NUL bytes");
    let _guard = lock_model();
    let mut interpreter: *mut ffi::MnnxInterpreter = ptr::null_mut();
    // SAFETY: path is a valid NUL-terminated string and interpreter is writable.
    let status = unsafe { ffi::mnnx_interpreter_create_from_file(path.as_ptr(), &mut interpreter) };
    assert_eq!(status, ffi::MNNX_OK);
    assert!(!interpreter.is_null());

    let mut version_len = 0_usize;
    // SAFETY: null buffer queries the required model version length.
    let status = unsafe {
        ffi::mnnx_interpreter_model_version(interpreter, ptr::null_mut(), 0, &mut version_len)
    };
    assert_eq!(status, ffi::MNNX_OK);
    assert!(version_len >= 1);

    // SAFETY: interpreter is valid and owned by this test.
    unsafe { ffi::mnnx_interpreter_destroy(interpreter) };
}

fn query_string(mut call: impl FnMut(*mut c_char, usize, *mut usize) -> i32) -> String {
    let mut needed = 0usize;
    assert_eq!(
        call(ptr::null_mut(), 0, &mut needed),
        ffi::MNNX_OK,
        "size query must succeed"
    );
    assert!(needed >= 1, "string size includes the terminating NUL");
    let mut small = vec![0 as c_char; needed - 1];
    let mut reported = 0usize;
    assert_eq!(
        call(small.as_mut_ptr(), small.len(), &mut reported),
        ffi::MNNX_ERROR_INVALID_ARGUMENT,
        "undersized string buffer must be rejected"
    );
    assert_eq!(reported, needed);
    let mut buffer = vec![0 as c_char; needed];
    let mut written = 0usize;
    assert_eq!(
        call(buffer.as_mut_ptr(), buffer.len(), &mut written),
        ffi::MNNX_OK
    );
    assert_eq!(written, needed);
    assert_eq!(buffer[needed - 1], 0, "string must be NUL-terminated");
    // SAFETY: the shim wrote `needed` characters including the trailing NUL.
    let bytes = unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), needed - 1) };
    String::from_utf8(bytes.to_vec()).expect("metadata string must be UTF-8")
}

fn query_bytes(mut call: impl FnMut(*mut u8, usize, *mut usize) -> i32) -> Vec<u8> {
    let mut needed = 0usize;
    assert_eq!(
        call(ptr::null_mut(), 0, &mut needed),
        ffi::MNNX_OK,
        "size query must succeed"
    );
    if needed == 0 {
        return Vec::new();
    }
    let mut small = vec![0_u8; needed - 1];
    let mut reported = 0usize;
    assert_eq!(
        call(small.as_mut_ptr(), small.len(), &mut reported),
        ffi::MNNX_ERROR_INVALID_ARGUMENT,
        "undersized byte buffer must be rejected"
    );
    assert_eq!(reported, needed);
    let mut buffer = vec![0_u8; needed];
    let mut written = 0usize;
    assert_eq!(
        call(buffer.as_mut_ptr(), buffer.len(), &mut written),
        ffi::MNNX_OK
    );
    assert_eq!(written, needed);
    buffer.truncate(written);
    buffer
}

fn query_tensor_shape(tensor: *const ffi::MnnxTensor) -> Vec<i32> {
    let mut rank = 0_i32;
    // SAFETY: tensor is a live borrowed session tensor handle.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_rank(tensor, &mut rank) },
        ffi::MNNX_OK
    );
    assert!(rank >= 0);
    assert!(rank as usize <= ffi::MNNX_MAX_TENSOR_DIMENSIONS as usize);
    if rank == 0 {
        return Vec::new();
    }
    let mut dims = vec![0_i32; rank as usize];
    let mut out_rank = 0_i32;
    // SAFETY: dims has capacity for rank entries and out_rank is writable.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_shape(tensor, dims.as_mut_ptr(), dims.len(), &mut out_rank) },
        ffi::MNNX_OK
    );
    assert_eq!(out_rank, rank);
    dims
}

#[derive(Default)]
struct CallbackState {
    before: usize,
    after: usize,
    saw_name: bool,
    saw_type: bool,
    saw_flops: bool,
    saw_tensors: bool,
}

unsafe extern "C" fn counting_before(
    user_data: *mut c_void,
    info: *const ffi::MnnxOperatorInfo,
) -> bool {
    if user_data.is_null() {
        return true;
    }
    // SAFETY: user_data points to the live CallbackState on the caller stack
    // for the duration of the synchronous native call.
    let state = unsafe { &mut *user_data.cast::<CallbackState>() };
    state.before += 1;
    if !info.is_null() {
        // SAFETY: the shim owns a live MnnxOperatorInfo for this callback.
        let info = unsafe { &*info };
        state.saw_name |= !info.name.is_null();
        state.saw_type |= !info.type_name.is_null();
        state.saw_flops |= info.flops > 0.0 && info.flops.is_finite();
        state.saw_tensors |= info.tensor_count > 0;
    }
    true
}

unsafe extern "C" fn counting_after(
    user_data: *mut c_void,
    info: *const ffi::MnnxOperatorInfo,
) -> bool {
    if user_data.is_null() {
        return true;
    }
    // SAFETY: user_data points to the live CallbackState on the caller stack.
    let state = unsafe { &mut *user_data.cast::<CallbackState>() };
    state.after += 1;
    if !info.is_null() {
        // SAFETY: the shim owns a live MnnxOperatorInfo for this callback.
        let info = unsafe { &*info };
        state.saw_name |= !info.name.is_null();
        state.saw_type |= !info.type_name.is_null();
        state.saw_tensors |= info.tensor_count > 0;
    }
    true
}

unsafe extern "C" fn stopping_after(
    user_data: *mut c_void,
    _info: *const ffi::MnnxOperatorInfo,
) -> bool {
    if !user_data.is_null() {
        // SAFETY: user_data points to the live CallbackState.
        let state = unsafe { &mut *user_data.cast::<CallbackState>() };
        state.after += 1;
    }
    false
}

unsafe extern "C" fn skipping_before(
    user_data: *mut c_void,
    _info: *const ffi::MnnxOperatorInfo,
) -> bool {
    let mut count = 0usize;
    if !user_data.is_null() {
        // SAFETY: user_data points to the live CallbackState.
        let state = unsafe { &mut *user_data.cast::<CallbackState>() };
        state.before += 1;
        count = state.before;
    }
    count > 1
}

fn env_model_path(var: &str, label: &str) -> Option<std::path::PathBuf> {
    let Some(value) = std::env::var_os(var) else {
        eprintln!("skipping {label}: {var} is not set");
        return None;
    };
    if value.is_empty() {
        eprintln!("skipping {label}: {var} is empty");
        return None;
    }
    let path = std::path::PathBuf::from(value);
    if !path.is_file() {
        eprintln!(
            "skipping {label}: {var} does not point to a model file: {}",
            path.display()
        );
        return None;
    }
    Some(path)
}

#[test]
fn model_session_ffi_flow_when_configured() {
    let Some(model_path) = env_model_path("MNNX_TEST_MODEL", "core FFI model flow") else {
        return;
    };
    let _guard = lock_model();
    let path = CString::new(model_path.to_string_lossy().as_bytes())
        .expect("model path must not contain NUL bytes");
    let mut interpreter: *mut ffi::MnnxInterpreter = ptr::null_mut();
    // SAFETY: path is a valid NUL-terminated string and interpreter is writable.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_create_from_file(path.as_ptr(), &mut interpreter) },
        ffi::MNNX_OK
    );
    assert!(!interpreter.is_null());

    let version = query_string(|buffer, capacity, out_len| {
        // SAFETY: interpreter is live and buffer follows the copy convention.
        unsafe { ffi::mnnx_interpreter_model_version(interpreter, buffer, capacity, out_len) }
    });
    assert!(!version.is_empty());
    let biz_code = query_string(|buffer, capacity, out_len| {
        // SAFETY: interpreter is live and buffer follows the copy convention.
        unsafe { ffi::mnnx_interpreter_biz_code(interpreter, buffer, capacity, out_len) }
    });
    assert!(!biz_code.is_empty());
    let uuid = query_string(|buffer, capacity, out_len| {
        // SAFETY: interpreter is live and buffer follows the copy convention.
        unsafe { ffi::mnnx_interpreter_uuid(interpreter, buffer, capacity, out_len) }
    });
    let buffer = query_bytes(|buffer, capacity, out_size| {
        // SAFETY: interpreter is live and buffer follows the copy convention.
        unsafe { ffi::mnnx_interpreter_model_buffer(interpreter, buffer, capacity, out_size) }
    });
    assert!(!buffer.is_empty());
    for text in [&version, &biz_code, &uuid] {
        assert!(!text.contains('\0'));
    }
    let reloaded = create_interpreter_from_buffer(&buffer);
    let reloaded_version = query_string(|b, c, o| {
        // SAFETY: reloaded interpreter is live.
        unsafe { ffi::mnnx_interpreter_model_version(reloaded, b, c, o) }
    });
    assert_eq!(reloaded_version, version);
    // SAFETY: reloaded interpreter handle is owned by this test.
    unsafe { ffi::mnnx_interpreter_destroy(reloaded) };

    let options = ffi::MnnxSessionOptions {
        has_backend: 1,
        backend: ffi::MNNX_BACKEND_CPU as i32,
        has_num_threads: 1,
        num_threads: 1,
        ..Default::default()
    };
    let mut session: *mut ffi::MnnxSession = ptr::null_mut();
    // SAFETY: interpreter, options, and session out pointer are valid.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_create_session(interpreter, &options, &mut session) },
        ffi::MNNX_OK
    );
    assert!(!session.is_null());

    let mut input_count = 0usize;
    let mut output_count = 0usize;
    // SAFETY: interpreter and session are live and counts are writable.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_input_count(interpreter, session, &mut input_count) },
        ffi::MNNX_OK
    );
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_output_count(interpreter, session, &mut output_count) },
        ffi::MNNX_OK
    );
    assert!(input_count > 0);
    assert!(output_count > 0);
    let input_name = query_string(|buffer, capacity, out_len| {
        // SAFETY: interpreter, session, and index 0 are valid.
        unsafe {
            ffi::mnnx_interpreter_input_name(interpreter, session, 0, buffer, capacity, out_len)
        }
    });
    assert!(!input_name.is_empty());
    let output_name = query_string(|buffer, capacity, out_len| {
        // SAFETY: interpreter, session, and index 0 are valid.
        unsafe {
            ffi::mnnx_interpreter_output_name(interpreter, session, 0, buffer, capacity, out_len)
        }
    });
    assert!(!output_name.is_empty());

    let mut input_tensor: *mut ffi::MnnxTensor = ptr::null_mut();
    let mut output_tensor: *mut ffi::MnnxTensor = ptr::null_mut();
    // SAFETY: interpreter and session are live; pointers are writable.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_input_at(interpreter, session, 0, &mut input_tensor) },
        ffi::MNNX_OK
    );
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_output_at(interpreter, session, 0, &mut output_tensor) },
        ffi::MNNX_OK
    );
    assert!(!input_tensor.is_null());
    assert!(!output_tensor.is_null());
    assert_eq!(query_tensor_shape(input_tensor), vec![1, 3, 48, -1]);
    assert!(!query_tensor_shape(output_tensor).is_empty());

    let mut layout = -1_i32;
    // SAFETY: input_tensor is a live borrowed tensor handle.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_layout(input_tensor, &mut layout) },
        ffi::MNNX_OK
    );
    assert!((0..=2).contains(&layout));
    let mut dtype = ffi::MnnxDType::default();
    // SAFETY: input_tensor is live and dtype is writable.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_dtype(input_tensor, &mut dtype) },
        ffi::MNNX_OK
    );
    assert_eq!(dtype.bits, 32);
    assert_eq!(dtype.lanes, 1);
    let mut byte_size = 0usize;
    // SAFETY: input_tensor is live and byte_size is writable.
    assert_eq!(
        unsafe { ffi::mnnx_tensor_byte_size(input_tensor, &mut byte_size) },
        ffi::MNNX_OK
    );
    assert!(byte_size > 0);

    let dims = [1_i32, 3, 48, 320];
    // SAFETY: handles and dims are live for the call.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_resize_tensor(
                interpreter,
                session,
                input_tensor,
                dims.as_ptr(),
                dims.len(),
            )
        },
        ffi::MNNX_OK
    );
    // SAFETY: interpreter and session handles are live.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_resize_session(interpreter, session) },
        ffi::MNNX_OK
    );
    assert_eq!(query_tensor_shape(input_tensor), dims);

    let mut mapped: *mut c_void = ptr::null_mut();
    // SAFETY: invalid map arguments are rejected before use.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_map(
                ptr::null_mut(),
                ffi::MNNX_TENSOR_MAP_READ as i32,
                layout,
                &mut mapped,
            )
        },
        ffi::MNNX_ERROR_NULL_POINTER
    );
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_map(
                input_tensor,
                ffi::MNNX_TENSOR_MAP_READ as i32,
                99,
                &mut mapped,
            )
        },
        ffi::MNNX_ERROR_INVALID_ARGUMENT
    );
    // SAFETY: input_tensor is a valid session tensor.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_map(
                input_tensor,
                ffi::MNNX_TENSOR_MAP_WRITE as i32,
                layout,
                &mut mapped,
            )
        },
        ffi::MNNX_OK
    );
    assert!(!mapped.is_null());
    let logical_bytes: usize = 3 * 48 * 320 * 4;
    // SAFETY: the mapped buffer holds at least the logical float32 bytes.
    unsafe { ptr::write_bytes(mapped.cast::<u8>(), 0, logical_bytes) };
    // SAFETY: unmapping the pointer returned by map with the same arguments.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_unmap(
                input_tensor,
                ffi::MNNX_TENSOR_MAP_WRITE as i32,
                layout,
                mapped,
            )
        },
        ffi::MNNX_OK
    );
    // SAFETY: null mapped pointer is rejected.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_unmap(
                input_tensor,
                ffi::MNNX_TENSOR_MAP_READ as i32,
                layout,
                ptr::null_mut(),
            )
        },
        ffi::MNNX_ERROR_NULL_POINTER
    );
    let mut mapped_read: *mut c_void = ptr::null_mut();
    // SAFETY: input_tensor is a valid session tensor.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_map(
                input_tensor,
                ffi::MNNX_TENSOR_MAP_READ as i32,
                layout,
                &mut mapped_read,
            )
        },
        ffi::MNNX_OK
    );
    assert!(!mapped_read.is_null());
    // SAFETY: the read mapping points to logical_bytes readable bytes.
    let mapped_bytes =
        unsafe { std::slice::from_raw_parts(mapped_read.cast::<u8>(), logical_bytes) };
    assert!(mapped_bytes.iter().all(|&byte| byte == 0));
    // SAFETY: unmapping the pointer returned by map with the same arguments.
    assert_eq!(
        unsafe {
            ffi::mnnx_tensor_unmap(
                input_tensor,
                ffi::MNNX_TENSOR_MAP_READ as i32,
                layout,
                mapped_read,
            )
        },
        ffi::MNNX_OK
    );

    let mut stats = ffi::MnnxSessionStats::default();
    // SAFETY: interpreter, session, and stats pointer are valid.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_session_stats(interpreter, session, &mut stats) },
        ffi::MNNX_OK
    );
    assert_eq!(stats.threads, 1);
    assert!(stats.memory_mb.is_finite() && stats.memory_mb >= 0.0);
    assert!(stats.flops_m.is_finite() && stats.flops_m > 0.0);
    assert!((0..=2).contains(&stats.resize_status));

    let mut backend_count = 0usize;
    // SAFETY: count query accepts a null buffer with zero capacity.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_session_backends(
                interpreter,
                session,
                ptr::null_mut(),
                0,
                &mut backend_count,
            )
        },
        ffi::MNNX_OK
    );
    assert!(backend_count > 0);
    let mut too_small = vec![0_i32; backend_count - 1];
    let mut reported_count = 0usize;
    // SAFETY: undersized capacity must be rejected without writing beyond it.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_session_backends(
                interpreter,
                session,
                too_small.as_mut_ptr(),
                too_small.len(),
                &mut reported_count,
            )
        },
        ffi::MNNX_ERROR_INVALID_ARGUMENT
    );
    assert_eq!(reported_count, backend_count);
    let mut backends = vec![0_i32; backend_count];
    let mut written_backends = 0usize;
    // SAFETY: backends has capacity for backend_count entries.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_session_backends(
                interpreter,
                session,
                backends.as_mut_ptr(),
                backends.len(),
                &mut written_backends,
            )
        },
        ffi::MNNX_OK
    );
    assert_eq!(written_backends, backend_count);
    assert!(
        backends
            .iter()
            .all(|&backend| backend == ffi::MNNX_BACKEND_CPU as i32
                || backend == ffi::MNNX_BACKEND_CPU_EXTENSION as i32)
    );

    // Operator callbacks observe operators and can stop execution.
    let mut callback_state = CallbackState::default();
    let callback_data = (&mut callback_state as *mut CallbackState).cast::<c_void>();
    // SAFETY: handles and callback state are live for the synchronous call.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_run_session_with_callback(
                interpreter,
                session,
                Some(counting_before),
                Some(counting_after),
                callback_data,
            )
        },
        ffi::MNNX_OK
    );
    assert!(callback_state.before > 0);
    assert!(callback_state.after > 0);
    assert!(callback_state.saw_name);
    assert!(callback_state.saw_type);
    assert!(callback_state.saw_flops);
    assert!(callback_state.saw_tensors);

    let mut stop_state = CallbackState::default();
    let stop_data = (&mut stop_state as *mut CallbackState).cast::<c_void>();
    // SAFETY: after returning false asks MNN to stop execution with code 11.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_run_session_with_callback(
                interpreter,
                session,
                Some(counting_before),
                Some(stopping_after),
                stop_data,
            )
        },
        11
    );
    assert_eq!(stop_state.after, 1);

    let mut skip_state = CallbackState::default();
    let skip_data = (&mut skip_state as *mut CallbackState).cast::<c_void>();
    // SAFETY: before returning false on the first operator only skips it.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_run_session_with_callback(
                interpreter,
                session,
                Some(skipping_before),
                Some(counting_after),
                skip_data,
            )
        },
        ffi::MNNX_OK
    );
    assert!(skip_state.before > 1);
    assert!(skip_state.after > 0);

    // SAFETY: plain session run after callback runs succeeds.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_run_session(interpreter, session) },
        ffi::MNNX_OK
    );
    // SAFETY: interpreter and session handles are live.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_wait_session(interpreter, session) },
        ffi::MNNX_OK
    );
    // SAFETY: update session to model is a direct passthrough.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_update_session_to_model(interpreter, session) },
        ffi::MNNX_OK
    );
    // Cache update may report an MNN status; either success or an error is
    // acceptable as long as the handle stays valid.
    let _ = unsafe { ffi::mnnx_interpreter_update_cache_file(interpreter, session) };

    // Multipath session creation mirrors the same tensor set.
    let multipath_options = [
        ffi::MnnxSessionOptions {
            has_backend: 1,
            backend: ffi::MNNX_BACKEND_CPU as i32,
            has_num_threads: 1,
            num_threads: 1,
            ..Default::default()
        },
        ffi::MnnxSessionOptions {
            has_backend: 1,
            backend: ffi::MNNX_BACKEND_CPU as i32,
            has_num_threads: 1,
            num_threads: 2,
            ..Default::default()
        },
    ];
    let mut multipath: *mut ffi::MnnxSession = ptr::null_mut();
    // SAFETY: interpreter and the two options entries are valid.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_create_multipath_session(
                interpreter,
                multipath_options.as_ptr(),
                multipath_options.len(),
                &mut multipath,
            )
        },
        ffi::MNNX_OK
    );
    assert!(!multipath.is_null());
    let mut multipath_inputs = 0usize;
    // SAFETY: interpreter and multipath handles are live.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_input_count(interpreter, multipath, &mut multipath_inputs) },
        ffi::MNNX_OK
    );
    assert_eq!(multipath_inputs, input_count);
    let mut multipath_backend_count = 0usize;
    // SAFETY: count query for the multipath session.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_session_backends(
                interpreter,
                multipath,
                ptr::null_mut(),
                0,
                &mut multipath_backend_count,
            )
        },
        ffi::MNNX_OK
    );
    assert_eq!(multipath_backend_count, 2);
    let mut multipath_stats = ffi::MnnxSessionStats::default();
    // SAFETY: interpreter, multipath, and stats pointer are valid.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_session_stats(interpreter, multipath, &mut multipath_stats)
        },
        ffi::MNNX_OK
    );
    assert_eq!(multipath_stats.threads, 1);
    let mut multipath_input_tensor: *mut ffi::MnnxTensor = ptr::null_mut();
    // SAFETY: interpreter and multipath handles are live.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_input_at(interpreter, multipath, 0, &mut multipath_input_tensor)
        },
        ffi::MNNX_OK
    );
    // SAFETY: multipath input tensor is live and dims are valid.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_resize_tensor(
                interpreter,
                multipath,
                multipath_input_tensor,
                dims.as_ptr(),
                dims.len(),
            )
        },
        ffi::MNNX_OK
    );
    // SAFETY: multipath session has been resized.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_resize_session(interpreter, multipath) },
        ffi::MNNX_OK
    );
    // SAFETY: multipath session is live.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_wait_session(interpreter, multipath) },
        ffi::MNNX_OK
    );
    // SAFETY: release each session exactly once.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_release_session(interpreter, multipath) },
        ffi::MNNX_OK
    );
    // SAFETY: release each session exactly once.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_release_session(interpreter, session) },
        ffi::MNNX_OK
    );
    // SAFETY: release model after sessions are released.
    assert_eq!(
        unsafe { ffi::mnnx_interpreter_release_model(interpreter) },
        ffi::MNNX_OK
    );
    let version_after_release = query_string(|buffer, capacity, out_len| {
        // SAFETY: interpreter is live and metadata version is cached.
        unsafe { ffi::mnnx_interpreter_model_version(interpreter, buffer, capacity, out_len) }
    });
    assert_eq!(version_after_release, version);
    // SAFETY: interpreter handle is owned by this test and destroyed once.
    unsafe { ffi::mnnx_interpreter_destroy(interpreter) };
}

fn create_interpreter_from_buffer(buffer: &[u8]) -> *mut ffi::MnnxInterpreter {
    let mut reloaded: *mut ffi::MnnxInterpreter = ptr::null_mut();
    // SAFETY: buffer is readable and reloaded is writable.
    assert_eq!(
        unsafe {
            ffi::mnnx_interpreter_create_from_buffer(buffer.as_ptr(), buffer.len(), &mut reloaded)
        },
        ffi::MNNX_OK
    );
    assert!(!reloaded.is_null());
    reloaded
}

#[cfg(feature = "llm")]
mod llm {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system time must be after the Unix epoch")
                .as_nanos();
            let path = std::env::temp_dir()
                .join(format!("mnnx-sys-{label}-{}-{nanos}", std::process::id()));
            std::fs::create_dir_all(&path).expect("temporary directory must be creatable");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn path_cstring(path: &Path) -> CString {
        CString::new(path.to_string_lossy().as_bytes()).expect("path must not contain NUL bytes")
    }

    fn buffer_bytes(buffer: &ffi::MnnxLlmBuffer) -> Vec<u8> {
        if buffer.size == 0 {
            Vec::new()
        } else {
            assert!(!buffer.data.is_null(), "non-empty buffer must have data");
            // SAFETY: the buffer owns `size` readable bytes until freed.
            unsafe { std::slice::from_raw_parts(buffer.data, buffer.size) }.to_vec()
        }
    }

    fn buffer_string(buffer: &ffi::MnnxLlmBuffer) -> String {
        String::from_utf8(buffer_bytes(buffer)).expect("string buffer must be valid UTF-8")
    }

    fn token_values(buffer: &ffi::MnnxTokenBuffer) -> Vec<i32> {
        if buffer.size == 0 {
            Vec::new()
        } else {
            assert!(!buffer.data.is_null(), "non-empty buffer must have data");
            // SAFETY: the buffer owns `size` readable tokens until freed.
            unsafe { std::slice::from_raw_parts(buffer.data, buffer.size) }.to_vec()
        }
    }

    #[test]
    fn llm_null_and_missing_paths_are_rejected_cleanly() {
        let mut status = ffi::MNNX_OK;

        let handle = unsafe { ffi::mnnx_llm_config_create(ptr::null(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
        let empty = CString::new("").expect("static string is valid");
        let handle = unsafe { ffi::mnnx_llm_config_create(empty.as_ptr(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);
        let handle = unsafe { ffi::mnnx_llm_config_create(empty.as_ptr(), ptr::null_mut()) };
        assert!(handle.is_null());

        let temp = TempDir::new("missing");
        let missing = path_cstring(&temp.0.join("missing"));
        let handle = unsafe { ffi::mnnx_llm_config_create(missing.as_ptr(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_OPERATION_FAILED);

        let handle = unsafe { ffi::mnnx_llm_create(ptr::null(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
        let handle = unsafe { ffi::mnnx_llm_create(empty.as_ptr(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);
        let handle = unsafe { ffi::mnnx_llm_create(missing.as_ptr(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_OPERATION_FAILED);

        let handle = unsafe { ffi::mnnx_tokenizer_create(ptr::null(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
        let handle = unsafe { ffi::mnnx_tokenizer_create(empty.as_ptr(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_INVALID_ARGUMENT);
        let handle = unsafe { ffi::mnnx_tokenizer_create(missing.as_ptr(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_OPERATION_FAILED);
        let handle = unsafe { ffi::mnnx_tokenizer_create_from_model(ptr::null(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
        let handle =
            unsafe { ffi::mnnx_tokenizer_create_from_model(missing.as_ptr(), &mut status) };
        assert!(handle.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_OPERATION_FAILED);

        // Destroy functions accept null handles.
        unsafe {
            ffi::mnnx_llm_config_destroy(ptr::null_mut());
            ffi::mnnx_llm_destroy(ptr::null_mut());
            ffi::mnnx_tokenizer_destroy(ptr::null_mut());
            ffi::mnnx_var_destroy(ptr::null_mut());
            ffi::mnnx_llm_buffer_free(ptr::null_mut());
            ffi::mnnx_token_buffer_free(ptr::null_mut());
        }
    }

    #[test]
    fn llm_null_handles_and_out_pointers_are_rejected() {
        let mut status = ffi::MNNX_OK;
        let config = unsafe { ffi::mnnx_llm_config_retain(ptr::null(), &mut status) };
        assert!(config.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
        let config = unsafe { ffi::mnnx_llm_config_clone(ptr::null(), &mut status) };
        assert!(config.is_null());
        assert_eq!(status, ffi::MNNX_ERROR_NULL_POINTER);
        let config = unsafe { ffi::mnnx_llm_config_retain(ptr::null(), ptr::null_mut()) };
        assert!(config.is_null());

        let mut bytes = ffi::MnnxLlmBuffer::default();
        let mut tokens = ffi::MnnxTokenBuffer::default();
        let mut float_value = 0.0_f32;
        let mut int_value = 0_i32;
        let mut bool_value = false;
        let mut count = 0_usize;
        let mut context = ffi::MnnxLlmContext::default();
        let mut capabilities = ffi::MnnxLlmCapabilities::default();
        let response_text_input = CString::new("Hello").expect("static text is valid");

        unsafe {
            assert_eq!(
                ffi::mnnx_llm_config_dump(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_dump(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_temperature(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_temperature(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_top_k(ptr::null(), &mut int_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_sampler_type(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_is_visual(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_is_audio(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_max_new_tokens(ptr::null(), &mut int_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_prompt_cache(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_kvcache_mmap(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_prefix_cache_path(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_tmp_path(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_attention_mode(ptr::null(), &mut int_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );

            assert_eq!(
                ffi::mnnx_llm_load(ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_set_config(ptr::null_mut(), ptr::null()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_dump_config(ptr::null_mut(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_dump_config(ptr::null_mut(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_capabilities(ptr::null(), &mut capabilities),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_capabilities(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_reset(ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_generate_init(ptr::null_mut(), ptr::null()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            let mut var: *mut ffi::MnnxVar = ptr::null_mut();
            assert_eq!(
                ffi::mnnx_llm_forward(ptr::null_mut(), ptr::null(), 0, true, &mut var,),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert!(var.is_null());
            let tokens_array = [1_i32];
            assert_eq!(
                ffi::mnnx_llm_forward(
                    ptr::null_mut(),
                    tokens_array.as_ptr(),
                    tokens_array.len(),
                    true,
                    ptr::null_mut(),
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_sample(ptr::null_mut(), ptr::null(), 0, 0, &mut int_value,),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_generate(
                    ptr::null_mut(),
                    tokens_array.as_ptr(),
                    tokens_array.len(),
                    -1,
                    &mut tokens,
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_is_stop(ptr::null_mut(), 1, &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_stoped(ptr::null_mut(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_tokenizer_encode(ptr::null_mut(), ptr::null(), true, &mut tokens),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_tokenizer_decode(ptr::null_mut(), 0, &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_has_chat_template(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_apply_chat_template(ptr::null(), ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_apply_chat_template_messages(ptr::null(), ptr::null(), 0, &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_context(ptr::null(), &mut context),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_history_tokens(ptr::null(), &mut tokens),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_output_tokens(ptr::null(), &mut tokens),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_current_history(ptr::null(), &mut count),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_erase_history(ptr::null_mut(), 0, 0),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_set_kv_cache_info(ptr::null_mut(), 0, 0, ptr::null(), 0),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_response_tokens(
                    ptr::null_mut(),
                    tokens_array.as_ptr(),
                    tokens_array.len(),
                    ptr::null(),
                    -1,
                    None,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_response_text(
                    ptr::null_mut(),
                    response_text_input.as_ptr(),
                    ptr::null(),
                    -1,
                    None,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_response_messages(
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    -1,
                    None,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_response_multimodal(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    -1,
                    None,
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_sync_prompt_cache(ptr::null_mut(), ptr::null(), 0),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_set_prefix_cache_file(
                    ptr::null_mut(),
                    response_text_input.as_ptr(),
                    0,
                    &mut bool_value,
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_save_prefix_cache_file(ptr::null_mut(), response_text_input.as_ptr(),),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_prefix_cache_has_linear_attention(ptr::null(), &mut bool_value,),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_load_prefix_cache_file(
                    ptr::null_mut(),
                    response_text_input.as_ptr(),
                    ptr::null(),
                    0,
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_reset_prefix_cache_state(ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_generate_continuation(ptr::null_mut(), 1),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_switch_mode(ptr::null_mut(), 0),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_reuse_kv(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_tokenizer_encode_multimodal(
                    ptr::null_mut(),
                    ptr::null(),
                    true,
                    &mut tokens
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );

            assert_eq!(
                ffi::mnnx_tokenizer_system_prompt(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_encode(ptr::null_mut(), ptr::null(), true, &mut tokens),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_decode(ptr::null_mut(), 0, &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_decode_many(ptr::null_mut(), ptr::null(), 0, &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_is_stop(ptr::null_mut(), 0, &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_is_special(ptr::null_mut(), 0, &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_has_chat_template(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_chat_template(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_chat_template_eos(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_set_chat_template(
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null()
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_set_chat_template_context(ptr::null_mut(), ptr::null()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_apply_chat_template_messages(
                    ptr::null(),
                    ptr::null(),
                    0,
                    true,
                    &mut bytes
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_apply_chat_template_user(
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    &mut bytes
                ),
                ffi::MNNX_ERROR_NULL_POINTER
            );

            let mut cloned: *mut ffi::MnnxVar = ptr::null_mut();
            assert_eq!(
                ffi::mnnx_var_clone(ptr::null(), &mut cloned),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            let mut rank = 0_i32;
            assert_eq!(
                ffi::mnnx_var_shape(ptr::null(), ptr::null_mut(), 0, &mut rank),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_var_dtype(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_var_layout(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_var_element_count(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            let mut data: *const f32 = ptr::null();
            assert_eq!(
                ffi::mnnx_var_read_f32(ptr::null_mut(), &mut data),
                ffi::MNNX_ERROR_NULL_POINTER
            );
        }
    }

    #[test]
    fn config_directory_resolution_snapshot_and_option_paths() {
        let temp = TempDir::new("config");
        std::fs::write(
            temp.0.join("config.json"),
            r#"{
                "system_prompt": "hello",
                "temperature": 0.75,
                "top_k": 12,
                "is_visual": true
            }"#,
        )
        .expect("config.json must be writable");
        std::fs::write(temp.0.join("context.json"), r#"{"user_name": "test"}"#)
            .expect("context.json must be writable");
        let path = path_cstring(&temp.0);

        let mut status = ffi::MNNX_OK;
        let config = unsafe { ffi::mnnx_llm_config_create(path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!config.is_null());

        let mut json = ffi::MnnxLlmBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_dump(config, &mut json) },
            ffi::MNNX_OK
        );
        let dump = buffer_string(&json);
        assert!(dump.contains("\"system_prompt\":\"hello\""), "{dump}");
        assert!(dump.contains("\"user_name\":\"test\""), "{dump}");
        assert!(dump.contains("\"context\""), "{dump}");
        unsafe { ffi::mnnx_llm_buffer_free(&mut json) };

        let mut temperature = 0.0_f32;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_temperature(config, &mut temperature) },
            ffi::MNNX_OK
        );
        assert!((temperature - 0.75).abs() < 1e-6);
        let mut top_k = 0_i32;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_top_k(config, &mut top_k) },
            ffi::MNNX_OK
        );
        assert_eq!(top_k, 12);
        let mut visual = false;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_is_visual(config, &mut visual) },
            ffi::MNNX_OK
        );
        assert!(visual);
        let mut audio = true;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_is_audio(config, &mut audio) },
            ffi::MNNX_OK
        );
        assert!(!audio);
        let mut talker = true;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_has_talker(config, &mut talker) },
            ffi::MNNX_OK
        );
        assert!(!talker);
        let mut system_prompt = ffi::MnnxLlmBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_system_prompt(config, &mut system_prompt) },
            ffi::MNNX_OK
        );
        assert_eq!(buffer_string(&system_prompt), "hello");
        unsafe { ffi::mnnx_llm_buffer_free(&mut system_prompt) };
        let mut tokenizer_file = ffi::MnnxLlmBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_tokenizer_file(config, &mut tokenizer_file) },
            ffi::MNNX_OK
        );
        assert!(buffer_string(&tokenizer_file).ends_with("tokenizer.txt"));
        unsafe { ffi::mnnx_llm_buffer_free(&mut tokenizer_file) };
        let mut model_type = ffi::MnnxLlmBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_model_type(config, &mut model_type) },
            ffi::MNNX_OK
        );
        assert_eq!(buffer_string(&model_type), "");
        unsafe { ffi::mnnx_llm_buffer_free(&mut model_type) };

        // Retained handles share the config snapshot.
        let retained = unsafe { ffi::mnnx_llm_config_retain(config, &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!retained.is_null());
        let mut retained_temperature = 0.0_f32;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_temperature(retained, &mut retained_temperature) },
            ffi::MNNX_OK
        );
        assert!((retained_temperature - 0.75).abs() < 1e-6);
        unsafe { ffi::mnnx_llm_config_destroy(retained) };

        // Llm creation works without native model loading and syncs snapshots.
        let llm = unsafe { ffi::mnnx_llm_create(path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!llm.is_null());
        let mut capabilities = ffi::MnnxLlmCapabilities::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_capabilities(llm, &mut capabilities) },
            ffi::MNNX_OK
        );
        assert_eq!(capabilities.vision, 1);
        assert_eq!(capabilities.audio, 0);
        assert_eq!(capabilities.talker, 0);

        let cloned = unsafe { ffi::mnnx_llm_config_clone(llm, &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!cloned.is_null());
        let patch = CString::new(r#"{"temperature": 0.5, "reuse_kv": true}"#)
            .expect("static JSON is valid");
        assert_eq!(
            unsafe { ffi::mnnx_llm_set_config(llm, patch.as_ptr()) },
            ffi::MNNX_OK
        );
        let mut patched_temperature = 0.0_f32;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_temperature(cloned, &mut patched_temperature) },
            ffi::MNNX_OK
        );
        assert!((patched_temperature - 0.5).abs() < 1e-6);
        let mut reuse = false;
        assert_eq!(
            unsafe { ffi::mnnx_llm_reuse_kv(llm, &mut reuse) },
            ffi::MNNX_OK
        );
        assert!(reuse);
        let mut reuse_from_config = false;
        assert_eq!(
            unsafe { ffi::mnnx_llm_config_reuse_kv(config, &mut reuse_from_config) },
            ffi::MNNX_OK
        );
        assert!(!reuse_from_config);

        let mut dump_buffer = ffi::MnnxLlmBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_dump_config(llm, &mut dump_buffer) },
            ffi::MNNX_OK
        );
        let llm_dump = buffer_string(&dump_buffer);
        assert!(llm_dump.contains("\"temperature\":0.5"), "{llm_dump}");
        assert!(llm_dump.contains("\"reuse_kv\":true"), "{llm_dump}");
        unsafe { ffi::mnnx_llm_buffer_free(&mut dump_buffer) };

        assert_eq!(
            unsafe { ffi::mnnx_llm_set_config(llm, ptr::null()) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        // Runtime operations require a loaded Llm, but argument validation
        // runs before the loaded-state check.
        assert_eq!(
            unsafe { ffi::mnnx_llm_reset(llm) },
            ffi::MNNX_ERROR_INVALID_STATE
        );
        let mut context = ffi::MnnxLlmContext::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut context) },
            ffi::MNNX_ERROR_INVALID_STATE
        );
        let tokens_array = [1_i32];
        let empty_tokens = [0_i32; 0];
        let mut tokens = ffi::MnnxTokenBuffer::default();
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_generate(
                    llm,
                    tokens_array.as_ptr(),
                    tokens_array.len(),
                    -1,
                    &mut tokens,
                )
            },
            ffi::MNNX_ERROR_INVALID_STATE
        );
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate(llm, empty_tokens.as_ptr(), 0, -1, &mut tokens,) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        let negative_tokens = [-1_i32];
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_generate(
                    llm,
                    negative_tokens.as_ptr(),
                    negative_tokens.len(),
                    -1,
                    &mut tokens,
                )
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate(llm, ptr::null(), 1, -1, &mut tokens) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_generate(llm, tokens_array.as_ptr(), usize::MAX, -1, &mut tokens)
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );

        let template = CString::new("hi").expect("static template is valid");
        let empty_prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 0,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &empty_prompt, true, &mut tokens)
            },
            ffi::MNNX_ERROR_INVALID_STATE
        );
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, ptr::null(), true, &mut tokens)
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let null_template = ffi::MnnxLlmMediaPrompt {
            prompt_template: ptr::null(),
            ..empty_prompt
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &null_template, true, &mut tokens)
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let key = CString::new("img").expect("static key is valid");
        let keys = [key.as_ptr()];
        let null_keys = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &null_keys, true, &mut tokens)
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let null_path = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_PATH as i32,
            path: ptr::null(),
            width: 0,
            height: 0,
            bytes: ptr::null(),
            byte_count: 0,
            samples: ptr::null(),
            sample_count: 0,
        };
        let images = [null_path];
        let image_prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: keys.as_ptr(),
            images: images.as_ptr(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &image_prompt, true, &mut tokens)
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let pixel_bytes = [0_u8; 4];
        let zero_size = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_RGB8 as i32,
            width: 0,
            height: 0,
            bytes: pixel_bytes.as_ptr(),
            byte_count: 0,
            ..null_path
        };
        let images = [zero_size];
        let image_prompt = ffi::MnnxLlmMediaPrompt {
            images: images.as_ptr(),
            ..image_prompt
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &image_prompt, true, &mut tokens)
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        let bad_kind = ffi::MnnxLlmMediaInput {
            kind: 99,
            ..null_path
        };
        let images = [bad_kind];
        let image_prompt = ffi::MnnxLlmMediaPrompt {
            images: images.as_ptr(),
            ..image_prompt
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &image_prompt, true, &mut tokens)
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        let missing_image_path = CString::new("/path/to/missing.png").unwrap();
        let valid_path = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_PATH as i32,
            path: missing_image_path.as_ptr(),
            ..null_path
        };
        let images = [valid_path];
        let image_prompt = ffi::MnnxLlmMediaPrompt {
            images: images.as_ptr(),
            ..image_prompt
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &image_prompt, true, &mut tokens)
            },
            ffi::MNNX_ERROR_INVALID_STATE
        );

        assert_eq!(
            unsafe { ffi::mnnx_llm_erase_history(llm, 2, 1) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { ffi::mnnx_llm_switch_mode(llm, 2) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        let mut var: *mut ffi::MnnxVar = ptr::null_mut();
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_forward(
                    llm,
                    tokens_array.as_ptr(),
                    tokens_array.len(),
                    true,
                    &mut var,
                )
            },
            ffi::MNNX_ERROR_INVALID_STATE
        );
        assert!(var.is_null());
        assert_eq!(
            unsafe { ffi::mnnx_llm_forward(llm, empty_tokens.as_ptr(), 0, true, &mut var,) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { ffi::mnnx_llm_forward(llm, ptr::null(), 1, true, &mut var) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_forward(llm, tokens_array.as_ptr(), usize::MAX, true, &mut var)
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );

        unsafe {
            ffi::mnnx_llm_config_destroy(cloned);
            ffi::mnnx_llm_destroy(llm);
            ffi::mnnx_llm_config_destroy(config);
        }
    }

    fn env_file_path(var: &str, label: &str) -> Option<PathBuf> {
        let Some(value) = std::env::var_os(var) else {
            eprintln!("skipping {label}: {var} is not set");
            return None;
        };
        if value.is_empty() {
            eprintln!("skipping {label}: {var} is empty");
            return None;
        }
        let path = PathBuf::from(value);
        if !path.is_file() {
            eprintln!(
                "skipping {label}: {var} is not a usable file: {}",
                path.display()
            );
            return None;
        }
        Some(path)
    }

    fn env_file_cstring(var: &str, label: &str) -> Option<CString> {
        let path = env_file_path(var, label)?;
        Some(path_cstring(&path))
    }

    fn env_model_cstring(var: &str, label: &str) -> Option<CString> {
        let Some(value) = std::env::var_os(var) else {
            eprintln!("skipping {label}: {var} is not set");
            return None;
        };
        if value.is_empty() {
            eprintln!("skipping {label}: {var} is empty");
            return None;
        }
        let path = PathBuf::from(value);
        if path.is_dir() {
            if !path.join("config.json").is_file() {
                eprintln!(
                    "skipping {label}: {var} directory has no config.json: {}",
                    path.display()
                );
                return None;
            }
            return Some(path_cstring(&path));
        }
        if !path.is_file() {
            eprintln!(
                "skipping {label}: {var} is not a usable model path: {}",
                path.display()
            );
            return None;
        }
        Some(path_cstring(&path))
    }

    fn read_config_string(
        config: *const ffi::MnnxLlmConfig,
        getter: unsafe extern "C" fn(
            *const ffi::MnnxLlmConfig,
            *mut ffi::MnnxLlmBuffer,
        ) -> ffi::MnnxStatus,
    ) -> String {
        let mut out = ffi::MnnxLlmBuffer::default();
        // SAFETY: config is live and out is writable for the call.
        assert_eq!(unsafe { getter(config, &mut out) }, ffi::MNNX_OK);
        let value = buffer_string(&out);
        // SAFETY: out is an owned buffer populated by the successful getter.
        unsafe { ffi::mnnx_llm_buffer_free(&mut out) };
        value
    }

    fn read_config_f32(
        config: *const ffi::MnnxLlmConfig,
        getter: unsafe extern "C" fn(*const ffi::MnnxLlmConfig, *mut f32) -> ffi::MnnxStatus,
    ) -> f32 {
        let mut value = 0.0_f32;
        // SAFETY: config is live and value is writable for the call.
        assert_eq!(unsafe { getter(config, &mut value) }, ffi::MNNX_OK);
        value
    }

    fn read_config_i32(
        config: *const ffi::MnnxLlmConfig,
        getter: unsafe extern "C" fn(*const ffi::MnnxLlmConfig, *mut i32) -> ffi::MnnxStatus,
    ) -> i32 {
        let mut value = 0_i32;
        // SAFETY: config is live and value is writable for the call.
        assert_eq!(unsafe { getter(config, &mut value) }, ffi::MNNX_OK);
        value
    }

    fn read_config_bool(
        config: *const ffi::MnnxLlmConfig,
        getter: unsafe extern "C" fn(*const ffi::MnnxLlmConfig, *mut bool) -> ffi::MnnxStatus,
    ) -> bool {
        let mut value = false;
        // SAFETY: config is live and value is writable for the call.
        assert_eq!(unsafe { getter(config, &mut value) }, ffi::MNNX_OK);
        value
    }

    fn read_tokenizer_string(
        tokenizer: *const ffi::MnnxTokenizer,
        getter: unsafe extern "C" fn(
            *const ffi::MnnxTokenizer,
            *mut ffi::MnnxLlmBuffer,
        ) -> ffi::MnnxStatus,
    ) -> String {
        let mut out = ffi::MnnxLlmBuffer::default();
        // SAFETY: tokenizer is live and out is writable for the call.
        assert_eq!(unsafe { getter(tokenizer, &mut out) }, ffi::MNNX_OK);
        let value = buffer_string(&out);
        // SAFETY: out is an owned buffer populated by the successful getter.
        unsafe { ffi::mnnx_llm_buffer_free(&mut out) };
        value
    }

    fn create_loaded_llm(path: &CString) -> *mut ffi::MnnxLlm {
        let mut status = ffi::MNNX_OK;
        // SAFETY: path is a valid NUL-terminated string and status is writable.
        let llm = unsafe { ffi::mnnx_llm_create(path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!llm.is_null());
        let greedy = CString::new(r#"{"sampler_type":"greedy"}"#).expect("valid JSON literal");
        // SAFETY: llm is live and greedy is a valid NUL-terminated string.
        assert_eq!(
            unsafe { ffi::mnnx_llm_set_config(llm, greedy.as_ptr()) },
            ffi::MNNX_OK
        );
        // SAFETY: llm is live and has not been loaded yet.
        assert_eq!(unsafe { ffi::mnnx_llm_load(llm) }, ffi::MNNX_OK);
        llm
    }

    fn read_var_f32(var: *mut ffi::MnnxVar) -> Vec<f32> {
        let mut count = 0usize;
        // SAFETY: var is live and count is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_element_count(var, &mut count) },
            ffi::MNNX_OK
        );
        assert!(count > 0);
        let mut data: *const f32 = ptr::null();
        // SAFETY: var is live and data is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_read_f32(var, &mut data) },
            ffi::MNNX_OK
        );
        assert!(!data.is_null());
        // SAFETY: data points to count readable floats owned by var.
        let values = unsafe { std::slice::from_raw_parts(data, count) };
        assert!(values.iter().all(|value| value.is_finite()));
        values.to_vec()
    }

    fn env_model_path() -> Option<PathBuf> {
        let value = std::env::var_os("MNNX_LLM_MODEL")?;
        if value.is_empty() {
            eprintln!("skipping LLM smoke test: MNNX_LLM_MODEL is empty");
            return None;
        }
        let path = PathBuf::from(value);
        if path.is_dir() {
            if path.join("config.json").is_file() {
                return Some(path);
            }
            eprintln!("skipping LLM smoke test: MNNX_LLM_MODEL directory has no config.json");
            return None;
        }
        if !path.is_file() {
            eprintln!("skipping LLM smoke test: MNNX_LLM_MODEL points to a missing path");
            return None;
        }
        Some(path)
    }

    #[test]
    fn llm_model_smoke_when_configured() {
        let Some(model_path) = env_model_path() else {
            return;
        };
        let _guard = lock_model();
        let path = path_cstring(&model_path);
        let mut status = ffi::MNNX_OK;

        let config = unsafe { ffi::mnnx_llm_config_create(path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!config.is_null());
        unsafe { ffi::mnnx_llm_config_destroy(config) };

        let tokenizer =
            unsafe { ffi::mnnx_tokenizer_create_from_model(path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!tokenizer.is_null());
        let text = CString::new("hello").expect("static text is valid");
        let mut tokens = ffi::MnnxTokenBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_tokenizer_encode(tokenizer, text.as_ptr(), true, &mut tokens) },
            ffi::MNNX_OK
        );
        let encoded = token_values(&tokens);
        assert!(!encoded.is_empty());
        let mut encoded_json = ffi::MnnxLlmBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_tokenizer_chat_template(tokenizer, &mut encoded_json) },
            ffi::MNNX_OK
        );
        unsafe {
            ffi::mnnx_llm_buffer_free(&mut encoded_json);
            ffi::mnnx_token_buffer_free(&mut tokens);
        }
        if let Some(token) = encoded.first() {
            let mut bytes = ffi::MnnxLlmBuffer::default();
            assert_eq!(
                unsafe { ffi::mnnx_tokenizer_decode(tokenizer, *token, &mut bytes) },
                ffi::MNNX_OK
            );
            unsafe { ffi::mnnx_llm_buffer_free(&mut bytes) };
        }
        let all_tokens = encoded;
        if !all_tokens.is_empty() {
            let mut bytes = ffi::MnnxLlmBuffer::default();
            assert_eq!(
                unsafe {
                    ffi::mnnx_tokenizer_decode_many(
                        tokenizer,
                        all_tokens.as_ptr(),
                        all_tokens.len(),
                        &mut bytes,
                    )
                },
                ffi::MNNX_OK
            );
            unsafe { ffi::mnnx_llm_buffer_free(&mut bytes) };
        }
        unsafe { ffi::mnnx_tokenizer_destroy(tokenizer) };

        let llm = unsafe { ffi::mnnx_llm_create(path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!llm.is_null());
        assert_eq!(unsafe { ffi::mnnx_llm_load(llm) }, ffi::MNNX_OK);

        let mut capabilities = ffi::MnnxLlmCapabilities::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_capabilities(llm, &mut capabilities) },
            ffi::MNNX_OK
        );
        let mut dump = ffi::MnnxLlmBuffer::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_dump_config(llm, &mut dump) },
            ffi::MNNX_OK
        );
        assert!(!buffer_bytes(&dump).is_empty());
        unsafe { ffi::mnnx_llm_buffer_free(&mut dump) };

        // Invalid multimodal descriptors fail before MNN encodes anything.
        let mut tokens = ffi::MnnxTokenBuffer::default();
        let null_template = ffi::MnnxLlmMediaPrompt {
            prompt_template: ptr::null(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 0,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &null_template, true, &mut tokens)
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );

        let template = CString::new("hi").expect("static template is valid");
        let key = CString::new("img").expect("static key is valid");
        let keys = [key.as_ptr()];
        let null_error = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &null_error, true, &mut tokens)
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );

        let bad_rgb = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_RGB8 as i32,
            path: ptr::null(),
            width: 2,
            height: 2,
            bytes: ptr::null(),
            byte_count: 0,
            samples: ptr::null(),
            sample_count: 0,
        };
        let images = [bad_rgb];
        let prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: keys.as_ptr(),
            images: images.as_ptr(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        assert_eq!(
            unsafe { ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &prompt, true, &mut tokens) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let pixels = [0_u8; 4];
        let small_rgb = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_RGB8 as i32,
            path: ptr::null(),
            width: 2,
            height: 2,
            bytes: pixels.as_ptr(),
            byte_count: pixels.len(),
            samples: ptr::null(),
            sample_count: 0,
        };
        let images = [small_rgb];
        let prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: keys.as_ptr(),
            images: images.as_ptr(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        assert_eq!(
            unsafe { ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &prompt, true, &mut tokens) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        let nan_samples = [f32::NAN];
        let bad_audio = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_AUDIO_PCM_F32 as i32,
            path: ptr::null(),
            width: 0,
            height: 0,
            bytes: ptr::null(),
            byte_count: 0,
            samples: nan_samples.as_ptr(),
            sample_count: nan_samples.len(),
        };
        let audio_keys = [key.as_ptr()];
        let audios = [bad_audio];
        let prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 0,
            audio_keys: audio_keys.as_ptr(),
            audios: audios.as_ptr(),
            audio_count: 1,
        };
        assert_eq!(
            unsafe { ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &prompt, true, &mut tokens) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );

        let mut var: *mut ffi::MnnxVar = ptr::null_mut();
        assert_eq!(
            unsafe { ffi::mnnx_llm_forward(llm, ptr::null(), 0, true, &mut var) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let empty_tokens = [0_i32; 0];
        assert_eq!(
            unsafe { ffi::mnnx_llm_forward(llm, empty_tokens.as_ptr(), 0, true, &mut var,) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        let mut sampled_token = 0_i32;
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, ptr::null(), 0, 0, &mut sampled_token,) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        assert_eq!(
            unsafe { ffi::mnnx_llm_erase_history(llm, 2, 1) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            unsafe { ffi::mnnx_llm_switch_mode(llm, 2) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        let mut context = ffi::MnnxLlmContext::default();
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut context) },
            ffi::MNNX_OK
        );
        unsafe { ffi::mnnx_llm_destroy(llm) };
    }
    #[test]
    fn llm_config_cache_getters_return_configured_and_default_values() {
        let configured = TempDir::new("config-cache");
        std::fs::write(
            configured.0.join("config.json"),
            r#"{
                "prompt_cache": true,
                "kvcache_mmap": true,
                "prefix_cache_path": "custom_prefix",
                "tmp_path": "custom_tmp",
                "attention_mode": 10
            }"#,
        )
        .expect("config.json must be writable");
        let configured_path = path_cstring(&configured.0);
        let mut status = ffi::MNNX_OK;
        let config = unsafe { ffi::mnnx_llm_config_create(configured_path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!config.is_null());
        assert!(read_config_bool(config, ffi::mnnx_llm_config_prompt_cache));
        assert!(read_config_bool(config, ffi::mnnx_llm_config_kvcache_mmap));
        assert_eq!(
            read_config_string(config, ffi::mnnx_llm_config_prefix_cache_path),
            "custom_prefix"
        );
        assert_eq!(
            read_config_string(config, ffi::mnnx_llm_config_tmp_path),
            "custom_tmp"
        );
        assert_eq!(
            read_config_i32(config, ffi::mnnx_llm_config_attention_mode),
            10
        );
        unsafe { ffi::mnnx_llm_config_destroy(config) };

        let defaults = TempDir::new("config-cache-default");
        std::fs::write(
            defaults.0.join("config.json"),
            r#"{"system_prompt": "hello"}"#,
        )
        .expect("config.json must be writable");
        let defaults_path = path_cstring(&defaults.0);
        let config = unsafe { ffi::mnnx_llm_config_create(defaults_path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!config.is_null());
        assert!(!read_config_bool(config, ffi::mnnx_llm_config_prompt_cache));
        assert!(!read_config_bool(config, ffi::mnnx_llm_config_kvcache_mmap));
        assert_eq!(
            read_config_string(config, ffi::mnnx_llm_config_prefix_cache_path),
            "prefixcache"
        );
        assert_eq!(
            read_config_string(config, ffi::mnnx_llm_config_tmp_path),
            ""
        );
        assert!(read_config_i32(config, ffi::mnnx_llm_config_attention_mode) > 0);
        unsafe { ffi::mnnx_llm_config_destroy(config) };
    }

    #[test]
    fn llm_config_getters_validate_null_pointers() {
        let mut bytes = ffi::MnnxLlmBuffer::default();
        let mut float_value = 0.0_f32;
        let mut int_value = 0_i32;
        let mut bool_value = false;
        // SAFETY: every call passes null handles or out pointers to verify
        // argument validation before native access.
        unsafe {
            assert_eq!(
                ffi::mnnx_llm_config_top_p(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_top_p(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_min_p(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_tfs_z(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_typical(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_repetition_penalty(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_presence_penalty(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_frequency_penalty(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_penalty_window(ptr::null(), &mut int_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_ngram(ptr::null(), &mut int_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_ngram_factor(ptr::null(), &mut float_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_penalty_sampler(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_max_all_tokens(ptr::null(), &mut int_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_system_prompt(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_tokenizer_file(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_model_type(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_has_talker(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_has_talker(ptr::null(), ptr::null_mut()),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_use_template(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_reuse_kv(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_prompt_cache(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_kvcache_mmap(ptr::null(), &mut bool_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_prefix_cache_path(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_tmp_path(ptr::null(), &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_llm_config_attention_mode(ptr::null(), &mut int_value),
                ffi::MNNX_ERROR_NULL_POINTER
            );
            assert_eq!(
                ffi::mnnx_tokenizer_decode_many(ptr::null_mut(), [1_i32].as_ptr(), 1, &mut bytes),
                ffi::MNNX_ERROR_NULL_POINTER
            );
        }
    }

    #[test]
    fn llm_model_abi_flow_when_configured() {
        let Some(config_path) = env_model_cstring("MNNX_LLM_MODEL", "LLM ABI flow") else {
            return;
        };
        let _guard = lock_model();
        let llm = create_loaded_llm(&config_path);

        let mut prefix_exists = true;
        // SAFETY: llm is loaded; null filename is rejected by the shim.
        assert_eq!(
            unsafe { ffi::mnnx_llm_set_prefix_cache_file(llm, ptr::null(), 0, &mut prefix_exists) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        // SAFETY: llm is loaded; null filename is rejected by the shim.
        assert_eq!(
            unsafe { ffi::mnnx_llm_save_prefix_cache_file(llm, ptr::null()) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let mut has_linear_attention = true;
        // SAFETY: llm is loaded and has_linear_attention is writable.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_prefix_cache_has_linear_attention(llm, &mut has_linear_attention)
            },
            ffi::MNNX_OK
        );
        // SAFETY: llm is loaded; null out parameters are rejected by the shim.
        assert_eq!(
            unsafe { ffi::mnnx_llm_prefix_cache_has_linear_attention(llm, ptr::null_mut()) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        // SAFETY: llm is loaded; null base tokens are rejected by the shim.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_load_prefix_cache_file(llm, c"unused".as_ptr(), ptr::null(), 1)
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let one_token = [1_i32];
        // SAFETY: llm is loaded; empty token history is invalid.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_load_prefix_cache_file(llm, c"unused".as_ptr(), one_token.as_ptr(), 0)
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        // SAFETY: llm is loaded; negative token ids are invalid.
        let negative_token = [-1_i32];
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_load_prefix_cache_file(
                    llm,
                    c"unused".as_ptr(),
                    negative_token.as_ptr(),
                    1,
                )
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        // SAFETY: llm is loaded; negative continuation budget is invalid.
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate_continuation(llm, -1) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        // SAFETY: llm is loaded but has no prefill logits yet.
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate_continuation(llm, 1) },
            ffi::MNNX_ERROR_INVALID_STATE
        );
        // SAFETY: llm is loaded; resetting prefix bookkeeping is valid.
        assert_eq!(
            unsafe { ffi::mnnx_llm_reset_prefix_cache_state(llm) },
            ffi::MNNX_OK
        );
        // SAFETY: llm is loaded; null reserve with a non-zero pair count is
        // rejected by the shim.
        assert_eq!(
            unsafe { ffi::mnnx_llm_set_kv_cache_info(llm, 0, 0, ptr::null(), 1) },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        let reserve_pair = [0_i32, 0_i32];
        // SAFETY: llm is loaded and reserve_pair holds one (begin, count) pair.
        assert_eq!(
            unsafe { ffi::mnnx_llm_set_kv_cache_info(llm, 0, 0, reserve_pair.as_ptr(), 1) },
            ffi::MNNX_OK
        );
        // SAFETY: llm is loaded; clearing the reserve pairs is valid.
        assert_eq!(
            unsafe { ffi::mnnx_llm_set_kv_cache_info(llm, 0, 0, ptr::null(), 0) },
            ffi::MNNX_OK
        );
        let response_tokens_array = [1_i32];
        // SAFETY: llm is loaded; null tokens with a non-zero count is rejected.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_response_tokens(
                    llm,
                    ptr::null(),
                    1,
                    ptr::null(),
                    -1,
                    None,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );
        // SAFETY: llm is loaded; an empty token count is rejected before MNN.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_response_tokens(
                    llm,
                    response_tokens_array.as_ptr(),
                    0,
                    ptr::null(),
                    -1,
                    None,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        // SAFETY: llm is loaded; null messages with a non-zero count is rejected.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_response_messages(
                    llm,
                    ptr::null(),
                    1,
                    ptr::null(),
                    -1,
                    None,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            ffi::MNNX_ERROR_NULL_POINTER
        );

        let mut capabilities = ffi::MnnxLlmCapabilities::default();
        // SAFETY: llm is loaded and capabilities is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_capabilities(llm, &mut capabilities) },
            ffi::MNNX_OK
        );
        assert!(capabilities.vision <= 1);
        assert!(capabilities.audio <= 1);
        assert!(capabilities.talker <= 1);

        let mut status = ffi::MNNX_OK;
        // SAFETY: llm is live and status is writable.
        let config = unsafe { ffi::mnnx_llm_config_clone(llm, &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!config.is_null());
        assert_eq!(
            read_config_string(config, ffi::mnnx_llm_config_sampler_type),
            "greedy"
        );
        let _ = read_config_f32(config, ffi::mnnx_llm_config_temperature);
        let _ = read_config_i32(config, ffi::mnnx_llm_config_top_k);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_top_p);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_min_p);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_tfs_z);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_typical);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_repetition_penalty);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_presence_penalty);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_frequency_penalty);
        let _ = read_config_i32(config, ffi::mnnx_llm_config_penalty_window);
        let _ = read_config_i32(config, ffi::mnnx_llm_config_ngram);
        let _ = read_config_f32(config, ffi::mnnx_llm_config_ngram_factor);
        let _ = read_config_string(config, ffi::mnnx_llm_config_penalty_sampler);
        let max_new_tokens = read_config_i32(config, ffi::mnnx_llm_config_max_new_tokens);
        let _ = read_config_i32(config, ffi::mnnx_llm_config_max_all_tokens);
        let system_prompt = read_config_string(config, ffi::mnnx_llm_config_system_prompt);
        assert!(!read_config_string(config, ffi::mnnx_llm_config_tokenizer_file).is_empty());
        let _ = read_config_string(config, ffi::mnnx_llm_config_model_type);
        let _ = read_config_bool(config, ffi::mnnx_llm_config_is_visual);
        let _ = read_config_bool(config, ffi::mnnx_llm_config_is_audio);
        let _ = read_config_bool(config, ffi::mnnx_llm_config_has_talker);
        let _ = read_config_bool(config, ffi::mnnx_llm_config_use_template);
        let _ = read_config_bool(config, ffi::mnnx_llm_config_reuse_kv);

        let mut dumped = ffi::MnnxLlmBuffer::default();
        // SAFETY: llm is live and dumped is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_dump_config(llm, &mut dumped) },
            ffi::MNNX_OK
        );
        let dump = buffer_string(&dumped);
        assert!(dump.contains("greedy"), "{dump}");
        // SAFETY: dumped is an owned buffer.
        unsafe { ffi::mnnx_llm_buffer_free(&mut dumped) };

        // Standalone tokenizer parity with the Llm tokenizer.
        // SAFETY: config_path is a valid NUL-terminated path and status is writable.
        let tokenizer =
            unsafe { ffi::mnnx_tokenizer_create_from_model(config_path.as_ptr(), &mut status) };
        assert_eq!(status, ffi::MNNX_OK);
        assert!(!tokenizer.is_null());
        assert_eq!(
            read_tokenizer_string(tokenizer, ffi::mnnx_tokenizer_system_prompt),
            system_prompt
        );
        let text = CString::new("Hello").expect("static text is valid");
        let mut standalone_tokens = ffi::MnnxTokenBuffer::default();
        let mut llm_tokens_buffer = ffi::MnnxTokenBuffer::default();
        // SAFETY: tokenizer, llm, and text are live; buffers are writable.
        assert_eq!(
            unsafe {
                ffi::mnnx_tokenizer_encode(tokenizer, text.as_ptr(), true, &mut standalone_tokens)
            },
            ffi::MNNX_OK
        );
        // SAFETY: llm and text are live; llm_tokens_buffer is writable.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode(llm, text.as_ptr(), true, &mut llm_tokens_buffer)
            },
            ffi::MNNX_OK
        );
        let tokens = token_values(&standalone_tokens);
        assert!(!tokens.is_empty());
        assert_eq!(tokens, token_values(&llm_tokens_buffer));
        // SAFETY: buffer is owned and freed once.
        unsafe { ffi::mnnx_token_buffer_free(&mut llm_tokens_buffer) };

        let mut standalone_bytes = ffi::MnnxLlmBuffer::default();
        let mut llm_bytes = ffi::MnnxLlmBuffer::default();
        // SAFETY: tokenizer is live and standalone_bytes is writable.
        assert_eq!(
            unsafe { ffi::mnnx_tokenizer_decode(tokenizer, tokens[0], &mut standalone_bytes) },
            ffi::MNNX_OK
        );
        // SAFETY: llm is live and llm_bytes is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_tokenizer_decode(llm, tokens[0], &mut llm_bytes) },
            ffi::MNNX_OK
        );
        assert_eq!(buffer_bytes(&standalone_bytes), buffer_bytes(&llm_bytes));
        // SAFETY: both buffers are owned and freed once.
        unsafe {
            ffi::mnnx_llm_buffer_free(&mut standalone_bytes);
            ffi::mnnx_llm_buffer_free(&mut llm_bytes);
        }

        let mut decoded_many = ffi::MnnxLlmBuffer::default();
        // SAFETY: tokenizer is live and tokens is readable.
        assert_eq!(
            unsafe {
                ffi::mnnx_tokenizer_decode_many(
                    tokenizer,
                    tokens.as_ptr(),
                    tokens.len(),
                    &mut decoded_many,
                )
            },
            ffi::MNNX_OK
        );
        assert!(!buffer_bytes(&decoded_many).is_empty());
        // SAFETY: decoded_many is an owned buffer.
        unsafe { ffi::mnnx_llm_buffer_free(&mut decoded_many) };

        for kind_check in [ffi::mnnx_tokenizer_is_stop, ffi::mnnx_tokenizer_is_special] {
            let mut value = false;
            // SAFETY: tokenizer is live and value is writable.
            assert_eq!(
                unsafe { kind_check(tokenizer, tokens[0], &mut value) },
                ffi::MNNX_OK
            );
        }

        let mut has_template = false;
        // SAFETY: tokenizer is live and has_template is writable.
        assert_eq!(
            unsafe { ffi::mnnx_tokenizer_has_chat_template(tokenizer, &mut has_template) },
            ffi::MNNX_OK
        );
        if has_template {
            let template = read_tokenizer_string(tokenizer, ffi::mnnx_tokenizer_chat_template);
            assert!(!template.is_empty());
            let _ = read_tokenizer_string(tokenizer, ffi::mnnx_tokenizer_chat_template_eos);

            let mut llm_rendered = ffi::MnnxLlmBuffer::default();
            let mut standalone_rendered = ffi::MnnxLlmBuffer::default();
            let system = CString::new(system_prompt.as_str()).expect("config string has no NUL");
            // SAFETY: llm and text are live; buffer is writable.
            assert_eq!(
                unsafe { ffi::mnnx_llm_apply_chat_template(llm, text.as_ptr(), &mut llm_rendered) },
                ffi::MNNX_OK
            );
            // SAFETY: tokenizer and strings are live; buffer is writable.
            assert_eq!(
                unsafe {
                    ffi::mnnx_tokenizer_apply_chat_template_user(
                        tokenizer,
                        text.as_ptr(),
                        system.as_ptr(),
                        &mut standalone_rendered,
                    )
                },
                ffi::MNNX_OK
            );
            assert_eq!(
                buffer_string(&llm_rendered),
                buffer_string(&standalone_rendered)
            );
            // SAFETY: both buffers are owned.
            unsafe {
                ffi::mnnx_llm_buffer_free(&mut llm_rendered);
                ffi::mnnx_llm_buffer_free(&mut standalone_rendered);
            }

            let role = CString::new("user").expect("static role is valid");
            let messages = [ffi::MnnxChatMessage {
                role: role.as_ptr(),
                content: text.as_ptr(),
            }];
            let mut llm_messages = ffi::MnnxLlmBuffer::default();
            let mut standalone_messages = ffi::MnnxLlmBuffer::default();
            // SAFETY: llm and messages are live; buffer is writable.
            assert_eq!(
                unsafe {
                    ffi::mnnx_llm_apply_chat_template_messages(
                        llm,
                        messages.as_ptr(),
                        messages.len(),
                        &mut llm_messages,
                    )
                },
                ffi::MNNX_OK
            );
            // SAFETY: tokenizer and messages are live; buffer is writable.
            assert_eq!(
                unsafe {
                    ffi::mnnx_tokenizer_apply_chat_template_messages(
                        tokenizer,
                        messages.as_ptr(),
                        messages.len(),
                        true,
                        &mut standalone_messages,
                    )
                },
                ffi::MNNX_OK
            );
            assert_eq!(
                buffer_string(&llm_messages),
                buffer_string(&standalone_messages)
            );
            // SAFETY: both buffers are owned.
            unsafe {
                ffi::mnnx_llm_buffer_free(&mut llm_messages);
                ffi::mnnx_llm_buffer_free(&mut standalone_messages);
            }
        }

        // Prefill, logits metadata, sampling ranges, and context queries.
        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_reset(llm) }, ffi::MNNX_OK);
        // SAFETY: llm is loaded.
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate_init(llm, ptr::null()) },
            ffi::MNNX_OK
        );
        let mut context = ffi::MnnxLlmContext::default();
        // SAFETY: llm is live and context is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut context) },
            ffi::MNNX_OK
        );
        assert_eq!(context.status, 0);
        assert_eq!(context.current_token, -1);
        assert_eq!(context.gen_seq_len, 0);
        assert_eq!(context.all_seq_len, 0);

        let mut var: *mut ffi::MnnxVar = ptr::null_mut();
        // SAFETY: llm is loaded, tokens readable, var and status writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_forward(llm, tokens.as_ptr(), tokens.len(), true, &mut var,) },
            ffi::MNNX_OK
        );
        assert!(!var.is_null());

        let mut rank = 0_i32;
        // SAFETY: var is live and rank is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_shape(var, ptr::null_mut(), 0, &mut rank) },
            ffi::MNNX_OK
        );
        assert!(rank > 0);
        let mut dims = vec![0_i32; rank as usize];
        let mut written = 0_i32;
        // SAFETY: dims has capacity for rank entries and written is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_shape(var, dims.as_mut_ptr(), dims.len(), &mut written) },
            ffi::MNNX_OK
        );
        assert_eq!(written, rank);
        if rank > 1 {
            let mut small = [0_i32; 1];
            let mut required = 0_i32;
            // SAFETY: insufficient capacity is reported without overflowing.
            assert_eq!(
                unsafe { ffi::mnnx_var_shape(var, small.as_mut_ptr(), small.len(), &mut required) },
                ffi::MNNX_ERROR_INVALID_ARGUMENT
            );
            assert_eq!(required, rank);
        }
        let mut dtype = ffi::MnnxDType::default();
        // SAFETY: var is live and dtype is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_dtype(var, &mut dtype) },
            ffi::MNNX_OK
        );
        assert_eq!(dtype.code, ffi::MNNX_DTYPE_CODE_FLOAT as u8);
        assert_eq!(dtype.bits, 32);
        assert_eq!(dtype.lanes, 1);
        let mut layout = -1_i32;
        // SAFETY: var is live and layout is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_layout(var, &mut layout) },
            ffi::MNNX_OK
        );
        assert!((0..=2).contains(&layout));
        let mut element_count = 0usize;
        // SAFETY: var is live and element_count is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_element_count(var, &mut element_count) },
            ffi::MNNX_OK
        );
        assert!(element_count > 0);
        let dimension_product = dims
            .iter()
            .try_fold(1_usize, |total, &dim| {
                let dim = usize::try_from(dim).ok()?;
                total.checked_mul(dim)
            })
            .expect("logits dims must form a positive product");
        assert_eq!(dimension_product, element_count);

        let logits = read_var_f32(var);
        assert_eq!(logits.len(), element_count);
        let mut cloned: *mut ffi::MnnxVar = ptr::null_mut();
        // SAFETY: var is live and cloned is writable.
        assert_eq!(
            unsafe { ffi::mnnx_var_clone(var, &mut cloned) },
            ffi::MNNX_OK
        );
        assert!(!cloned.is_null());
        let cloned_logits = read_var_f32(cloned);
        assert_eq!(cloned_logits.len(), logits.len());
        for (left, right) in cloned_logits.iter().zip(&logits) {
            assert_eq!(left.to_bits(), right.to_bits());
        }

        let count_i32 = i32::try_from(element_count).expect("logits count fits i32");
        let mut sampled_token = -1_i32;
        // SAFETY: llm and var are live and sampled_token is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, var, 0, 0, &mut sampled_token) },
            ffi::MNNX_OK
        );
        assert!(sampled_token >= 0);
        // SAFETY: llm and var are live and sampled_token is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, var, 0, count_i32, &mut sampled_token) },
            ffi::MNNX_OK
        );
        assert!(sampled_token >= 0);
        // SAFETY: llm and var are live and sampled_token is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, var, 1, 0, &mut sampled_token) },
            ffi::MNNX_OK
        );
        assert!(sampled_token >= 0);
        // SAFETY: zero offset with non-zero size forwards to MNN full sampling.
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, var, 0, 1, &mut sampled_token) },
            ffi::MNNX_OK
        );
        assert!(sampled_token >= 0);
        for (offset, size, expected) in [
            (0, count_i32 + 1, ffi::MNNX_ERROR_INVALID_ARGUMENT),
            (-1, 0, ffi::MNNX_ERROR_INVALID_ARGUMENT),
            (0, -1, ffi::MNNX_ERROR_INVALID_ARGUMENT),
        ] {
            // SAFETY: invalid sample ranges are rejected by the shim.
            assert_eq!(
                unsafe { ffi::mnnx_llm_sample(llm, var, offset, size, &mut sampled_token) },
                expected,
                "range {offset}/{size}"
            );
        }
        if count_i32 > 1 {
            // SAFETY: suffix range lies inside the logits tensor.
            assert_eq!(
                unsafe { ffi::mnnx_llm_sample(llm, var, 1, count_i32 - 1, &mut sampled_token) },
                ffi::MNNX_OK
            );
            assert!(sampled_token >= 0);
        }

        let mut context_after_prefill = ffi::MnnxLlmContext::default();
        // SAFETY: llm is live and context is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut context_after_prefill) },
            ffi::MNNX_OK
        );
        assert!(context_after_prefill.all_seq_len as usize >= tokens.len());
        let mut history = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is live and history is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_history_tokens(llm, &mut history) },
            ffi::MNNX_OK
        );
        assert_eq!(token_values(&history), tokens);
        // SAFETY: history is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut history) };
        let mut current_history = 0usize;
        // SAFETY: llm is live and current_history is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_current_history(llm, &mut current_history) },
            ffi::MNNX_OK
        );
        assert_eq!(current_history, tokens.len());
        let mut output = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is live and output is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_output_tokens(llm, &mut output) },
            ffi::MNNX_OK
        );
        assert!(token_values(&output).is_empty());
        // SAFETY: output is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut output) };

        // SAFETY: llm is live.
        assert_eq!(
            unsafe { ffi::mnnx_llm_erase_history(llm, 2, 1) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );

        // MNN's generate loop populates output tokens and context stats.
        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_reset(llm) }, ffi::MNNX_OK);
        // SAFETY: llm is loaded.
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate_init(llm, ptr::null()) },
            ffi::MNNX_OK
        );
        let mut generated_buffer = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is loaded, tokens readable, generated_buffer writable.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_generate(llm, tokens.as_ptr(), tokens.len(), 2, &mut generated_buffer)
            },
            ffi::MNNX_OK
        );
        let generated = token_values(&generated_buffer);
        assert!(!generated.is_empty());
        assert!(generated.len() <= 2);
        // SAFETY: generated_buffer is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut generated_buffer) };

        let mut generated_output = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is live and generated_output is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_output_tokens(llm, &mut generated_output) },
            ffi::MNNX_OK
        );
        assert_eq!(token_values(&generated_output), generated);
        // SAFETY: generated_output is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut generated_output) };

        let mut generated_history = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is live and generated_history is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_history_tokens(llm, &mut generated_history) },
            ffi::MNNX_OK
        );
        let history_tokens = token_values(&generated_history);
        assert_eq!(history_tokens.len(), tokens.len() + generated.len());
        assert_eq!(&history_tokens[..tokens.len()], tokens.as_slice());
        assert_eq!(&history_tokens[tokens.len()..], generated.as_slice());
        // SAFETY: generated_history is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut generated_history) };

        let mut generated_context = ffi::MnnxLlmContext::default();
        // SAFETY: llm is live and generated_context is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut generated_context) },
            ffi::MNNX_OK
        );
        assert_eq!(generated_context.prompt_len as usize, tokens.len());
        assert_eq!(generated_context.gen_seq_len as usize, generated.len());
        assert!(matches!(generated_context.status, 1 | 2));
        assert_eq!(generated_context.current_token, *generated.last().unwrap());
        let mut stoped = false;
        // SAFETY: llm is live and stoped is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_stoped(llm, &mut stoped) },
            ffi::MNNX_OK
        );

        let mut generated_history_count = 0usize;
        // SAFETY: llm is live and generated_history_count is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_current_history(llm, &mut generated_history_count) },
            ffi::MNNX_OK
        );
        assert_eq!(generated_history_count, history_tokens.len());
        // SAFETY: llm is live and generated_history_count is a valid count.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_set_kv_cache_info(llm, 0, generated_history_count, ptr::null(), 0)
            },
            ffi::MNNX_OK
        );
        // SAFETY: llm is loaded.
        assert_eq!(
            unsafe { ffi::mnnx_llm_switch_mode(llm, 2) },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_switch_mode(llm, 0) }, ffi::MNNX_OK);
        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_switch_mode(llm, 1) }, ffi::MNNX_OK);
        let mut reuse_kv = false;
        // SAFETY: llm is live and reuse_kv is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_reuse_kv(llm, &mut reuse_kv) },
            ffi::MNNX_OK
        );

        // set_config updates the shared snapshot; MNN owns parsing of patches.
        let patch = CString::new(r#"{"max_new_tokens":7}"#).expect("valid JSON literal");
        // SAFETY: llm is live and patch is a valid string.
        assert_eq!(
            unsafe { ffi::mnnx_llm_set_config(llm, patch.as_ptr()) },
            ffi::MNNX_OK
        );
        assert_eq!(
            read_config_i32(config, ffi::mnnx_llm_config_max_new_tokens),
            7
        );
        let invalid_patch = CString::new("not json").expect("static text is valid");
        // MNN owns JSON parsing; malformed patches may be ignored or rejected,
        // but they must not alter the shared configuration snapshot.
        // SAFETY: llm is live and invalid_patch is a valid string.
        let _invalid_status = unsafe { ffi::mnnx_llm_set_config(llm, invalid_patch.as_ptr()) };
        assert_eq!(
            read_config_i32(config, ffi::mnnx_llm_config_max_new_tokens),
            7
        );

        // SAFETY: llm is live and erase_history(0, generated_history_count) is valid.
        assert_eq!(
            unsafe { ffi::mnnx_llm_erase_history(llm, 0, generated_history_count) },
            ffi::MNNX_OK
        );
        // MNN applies the erased history to the next forward pass.
        let mut post_erase_var: *mut ffi::MnnxVar = ptr::null_mut();
        // SAFETY: llm is loaded and tokens is readable.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_forward(
                    llm,
                    tokens.as_ptr(),
                    tokens.len(),
                    true,
                    &mut post_erase_var,
                )
            },
            ffi::MNNX_OK
        );
        assert!(!post_erase_var.is_null());
        let mut post_erase_history = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is live and post_erase_history is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_history_tokens(llm, &mut post_erase_history) },
            ffi::MNNX_OK
        );
        assert_eq!(token_values(&post_erase_history), tokens);
        // SAFETY: post_erase_history is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut post_erase_history) };
        assert!(max_new_tokens > 0);

        // SAFETY: every handle and buffer is live and destroyed exactly once.
        unsafe {
            ffi::mnnx_var_destroy(post_erase_var);
            ffi::mnnx_var_destroy(cloned);
            ffi::mnnx_var_destroy(var);
            ffi::mnnx_llm_config_destroy(config);
            ffi::mnnx_tokenizer_destroy(tokenizer);
            ffi::mnnx_token_buffer_free(&mut standalone_tokens);
            ffi::mnnx_llm_destroy(llm);
        }
    }

    #[test]
    fn llm_vlm_media_ffi_flow_when_configured() {
        let Some(config_path) = env_model_cstring("MNNX_VLM_MODEL", "VLM media FFI flow") else {
            return;
        };
        let Some(image_path) = env_file_path("MNNX_VLM_IMAGE", "VLM media FFI flow") else {
            return;
        };
        let _guard = lock_model();
        let image = path_cstring(&image_path);
        let image_bytes = std::fs::read(&image_path).expect("read VLM image file");
        let llm = create_loaded_llm(&config_path);

        let key = CString::new("img0").expect("static key is valid");
        let template = CString::new(
            "<|im_start|>user\n<img>img0</img>Describe this image.<|im_end|>\n<|im_start|>assistant\n\n",
        )
        .expect("static template is valid");

        let path_input = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_PATH as i32,
            path: image.as_ptr(),
            ..Default::default()
        };
        let image_keys = [key.as_ptr()];
        let images = [path_input];
        let prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: image_keys.as_ptr(),
            images: images.as_ptr(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };

        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_reset(llm) }, ffi::MNNX_OK);
        // SAFETY: llm is loaded.
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate_init(llm, ptr::null()) },
            ffi::MNNX_OK
        );
        let mut token_buffer = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is loaded; prompt and template are valid for the call.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &prompt, false, &mut token_buffer)
            },
            ffi::MNNX_OK
        );
        let tokens = token_values(&token_buffer);
        assert!(!tokens.is_empty());

        let mut var: *mut ffi::MnnxVar = ptr::null_mut();
        // SAFETY: llm is loaded and tokens is readable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_forward(llm, tokens.as_ptr(), tokens.len(), true, &mut var) },
            ffi::MNNX_OK
        );
        assert!(!var.is_null());
        let logits = read_var_f32(var);
        assert!(!logits.is_empty());
        let mut sampled_token = -1_i32;
        // SAFETY: llm and var are live and sampled_token is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, var, 0, 0, &mut sampled_token) },
            ffi::MNNX_OK
        );
        assert!(sampled_token >= 0);
        let mut context = ffi::MnnxLlmContext::default();
        // SAFETY: llm is live and context is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut context) },
            ffi::MNNX_OK
        );
        assert!(context.all_seq_len > 0);
        assert!(context.vision_us > 0, "vision_us must be positive");
        assert!(context.pixels_mp > 0.0, "pixels_mp must be positive");
        assert_eq!(context.audio_us, 0);
        assert_eq!(context.audio_input_s, 0.0);
        // SAFETY: token_buffer is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut token_buffer) };

        // RGB8 descriptor materializes through the shim.
        let rgb_key = CString::new("rgb").expect("static key is valid");
        let rgb_template =
            CString::new("<img>rgb</img>Describe this image.").expect("static template is valid");
        let pixels = [128_u8; 2 * 2 * 3];
        let rgb_input = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_RGB8 as i32,
            width: 2,
            height: 2,
            bytes: pixels.as_ptr(),
            byte_count: pixels.len(),
            ..Default::default()
        };
        let rgb_keys = [rgb_key.as_ptr()];
        let rgb_images = [rgb_input];
        let rgb_prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: rgb_template.as_ptr(),
            image_keys: rgb_keys.as_ptr(),
            images: rgb_images.as_ptr(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        let mut rgb_tokens = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is loaded and the RGB8 descriptor points to live pixels.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &rgb_prompt, false, &mut rgb_tokens)
            },
            ffi::MNNX_OK
        );
        assert!(!token_values(&rgb_tokens).is_empty());
        // SAFETY: rgb_tokens is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut rgb_tokens) };

        // Encoded image descriptor materializes bytes read from the image file.
        let encoded_key = CString::new("enc").expect("static key is valid");
        let encoded_template =
            CString::new("<img>enc</img>Describe this image.").expect("static template is valid");
        let encoded_input = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_ENCODED as i32,
            bytes: image_bytes.as_ptr(),
            byte_count: image_bytes.len(),
            ..Default::default()
        };
        let encoded_keys = [encoded_key.as_ptr()];
        let encoded_inputs = [encoded_input];
        let encoded_prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: encoded_template.as_ptr(),
            image_keys: encoded_keys.as_ptr(),
            images: encoded_inputs.as_ptr(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        let mut encoded_tokens = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is loaded and the encoded descriptor points to live bytes.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(
                    llm,
                    &encoded_prompt,
                    false,
                    &mut encoded_tokens,
                )
            },
            ffi::MNNX_OK
        );
        assert!(!token_values(&encoded_tokens).is_empty());
        // SAFETY: encoded_tokens is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut encoded_tokens) };

        // Corrupt encoded bytes report the media decode status and leave the
        // handle usable afterwards.
        let corrupt = [
            0x89_u8, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0,
        ];
        let corrupt_key = CString::new("bad").expect("static key is valid");
        let corrupt_template =
            CString::new("<img>bad</img>Describe this image.").expect("static template is valid");
        let corrupt_input = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_IMAGE_ENCODED as i32,
            bytes: corrupt.as_ptr(),
            byte_count: corrupt.len(),
            ..Default::default()
        };
        let corrupt_keys = [corrupt_key.as_ptr()];
        let corrupt_inputs = [corrupt_input];
        let corrupt_prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: corrupt_template.as_ptr(),
            image_keys: corrupt_keys.as_ptr(),
            images: corrupt_inputs.as_ptr(),
            image_count: 1,
            audio_keys: ptr::null(),
            audios: ptr::null(),
            audio_count: 0,
        };
        let mut failed_tokens = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is loaded and descriptors are valid for the call.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(
                    llm,
                    &corrupt_prompt,
                    false,
                    &mut failed_tokens,
                )
            },
            ffi::MNNX_ERROR_MEDIA_DECODE
        );
        // SAFETY: failed_tokens is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut failed_tokens) };

        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_reset(llm) }, ffi::MNNX_OK);
        let mut reset_context = ffi::MnnxLlmContext::default();
        // SAFETY: llm is live and reset_context is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut reset_context) },
            ffi::MNNX_OK
        );
        assert_eq!(reset_context.vision_us, 0);
        assert_eq!(reset_context.pixels_mp, 0.0);

        // SAFETY: all handles are live and destroyed exactly once.
        unsafe {
            ffi::mnnx_var_destroy(var);
            ffi::mnnx_llm_destroy(llm);
        }
    }

    #[test]
    fn llm_asr_media_ffi_flow_when_configured() {
        let Some(config_path) = env_model_cstring("MNNX_ASR_MODEL", "ASR media FFI flow") else {
            return;
        };
        let Some(audio) = env_file_cstring("MNNX_ASR_AUDIO", "ASR media FFI flow") else {
            return;
        };
        let _guard = lock_model();
        let llm = create_loaded_llm(&config_path);

        let key = CString::new("aud0").expect("static key is valid");
        let template = CString::new(
            "<|im_start|>system<|im_end|><|im_start|>user<audio>aud0</audio><|im_end|><|im_start|>assistantlanguage Chinese<asr_text>",
        )
        .expect("static template is valid");
        let audio_input = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_AUDIO_WAV_PATH as i32,
            path: audio.as_ptr(),
            ..Default::default()
        };
        let audio_keys = [key.as_ptr()];
        let audios = [audio_input];
        let prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 0,
            audio_keys: audio_keys.as_ptr(),
            audios: audios.as_ptr(),
            audio_count: 1,
        };

        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_reset(llm) }, ffi::MNNX_OK);
        // SAFETY: llm is loaded.
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate_init(llm, ptr::null()) },
            ffi::MNNX_OK
        );
        let mut token_buffer = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is loaded and template/audio path are valid for the call.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &prompt, false, &mut token_buffer)
            },
            ffi::MNNX_OK
        );
        let tokens = token_values(&token_buffer);
        assert!(!tokens.is_empty());
        let mut var: *mut ffi::MnnxVar = ptr::null_mut();
        // SAFETY: llm is loaded and tokens is readable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_forward(llm, tokens.as_ptr(), tokens.len(), true, &mut var) },
            ffi::MNNX_OK
        );
        assert!(!var.is_null());
        let logits = read_var_f32(var);
        assert!(!logits.is_empty());
        let mut sampled_token = -1_i32;
        // SAFETY: llm and var are live and sampled_token is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, var, 0, 0, &mut sampled_token) },
            ffi::MNNX_OK
        );
        assert!(sampled_token >= 0);
        let mut context = ffi::MnnxLlmContext::default();
        // SAFETY: llm is live and context is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut context) },
            ffi::MNNX_OK
        );
        assert!(context.all_seq_len > 0);
        assert!(context.audio_us > 0, "audio_us must be positive");
        assert!(
            context.audio_input_s > 0.0,
            "audio_input_s must be positive"
        );
        assert_eq!(context.vision_us, 0);
        assert_eq!(context.pixels_mp, 0.0);
        // SAFETY: token_buffer is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut token_buffer) };

        // PCM descriptor materializes a float32 waveform through the shim.
        let pcm_key = CString::new("pcm").expect("static key is valid");
        let pcm_template = CString::new(
            "<|im_start|>system<|im_end|><|im_start|>user<audio>pcm</audio><|im_end|><|im_start|>assistantlanguage Chinese<asr_text>",
        )
        .expect("static template is valid");
        let samples = vec![0.0_f32; 16_000];
        let pcm_input = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_AUDIO_PCM_F32 as i32,
            samples: samples.as_ptr(),
            sample_count: samples.len(),
            ..Default::default()
        };
        let pcm_keys = [pcm_key.as_ptr()];
        let pcm_inputs = [pcm_input];
        let pcm_prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: pcm_template.as_ptr(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 0,
            audio_keys: pcm_keys.as_ptr(),
            audios: pcm_inputs.as_ptr(),
            audio_count: 1,
        };
        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_reset(llm) }, ffi::MNNX_OK);
        // SAFETY: llm is loaded.
        assert_eq!(
            unsafe { ffi::mnnx_llm_generate_init(llm, ptr::null()) },
            ffi::MNNX_OK
        );
        let mut pcm_tokens = ffi::MnnxTokenBuffer::default();
        // SAFETY: llm is loaded and PCM samples are live for the call.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &pcm_prompt, false, &mut pcm_tokens)
            },
            ffi::MNNX_OK
        );
        let pcm_ids = token_values(&pcm_tokens);
        assert!(!pcm_ids.is_empty());
        let mut pcm_var: *mut ffi::MnnxVar = ptr::null_mut();
        // SAFETY: llm is loaded and pcm_ids is readable.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_forward(llm, pcm_ids.as_ptr(), pcm_ids.len(), true, &mut pcm_var)
            },
            ffi::MNNX_OK
        );
        assert!(!pcm_var.is_null());
        let pcm_logits = read_var_f32(pcm_var);
        assert!(!pcm_logits.is_empty());
        // SAFETY: llm and pcm_var are live and sampled_token is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_sample(llm, pcm_var, 0, 0, &mut sampled_token) },
            ffi::MNNX_OK
        );
        assert!(sampled_token >= 0);
        let mut pcm_context = ffi::MnnxLlmContext::default();
        // SAFETY: llm is live and pcm_context is writable.
        assert_eq!(
            unsafe { ffi::mnnx_llm_context(llm, &mut pcm_context) },
            ffi::MNNX_OK
        );
        assert!(pcm_context.audio_us > 0);
        assert!(pcm_context.audio_input_s > 0.0);
        assert_eq!(pcm_context.vision_us, 0);
        assert_eq!(pcm_context.pixels_mp, 0.0);
        // SAFETY: pcm_tokens is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut pcm_tokens) };

        // Invalid PCM samples are rejected before native materialization.
        let bad_samples = [f32::NAN];
        let bad_audio = ffi::MnnxLlmMediaInput {
            kind: ffi::MNNX_LLM_MEDIA_AUDIO_PCM_F32 as i32,
            samples: bad_samples.as_ptr(),
            sample_count: bad_samples.len(),
            ..Default::default()
        };
        let bad_audios = [bad_audio];
        let bad_prompt = ffi::MnnxLlmMediaPrompt {
            prompt_template: template.as_ptr(),
            image_keys: ptr::null(),
            images: ptr::null(),
            image_count: 0,
            audio_keys: audio_keys.as_ptr(),
            audios: bad_audios.as_ptr(),
            audio_count: 1,
        };
        let mut bad_tokens = ffi::MnnxTokenBuffer::default();
        // SAFETY: invalid NaN PCM must be rejected by descriptor validation.
        assert_eq!(
            unsafe {
                ffi::mnnx_llm_tokenizer_encode_multimodal(llm, &bad_prompt, false, &mut bad_tokens)
            },
            ffi::MNNX_ERROR_INVALID_ARGUMENT
        );
        // SAFETY: bad_tokens is an owned buffer.
        unsafe { ffi::mnnx_token_buffer_free(&mut bad_tokens) };

        // SAFETY: llm is loaded.
        assert_eq!(unsafe { ffi::mnnx_llm_reset(llm) }, ffi::MNNX_OK);
        // SAFETY: all handles are live and destroyed exactly once.
        unsafe {
            ffi::mnnx_var_destroy(pcm_var);
            ffi::mnnx_var_destroy(var);
            ffi::mnnx_llm_destroy(llm);
        }
    }
}
