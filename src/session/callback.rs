//! Panic-contained operator callbacks for [`Session::run_with_callback`].
//!
//! The C shim invokes `extern "C"` trampolines before and after each operator.
//! Rust panics must never unwind across that FFI boundary, so each trampoline
//! catches panics, records the first payload in the callback state, and
//! returns `false` to stop further work. After the native call returns, the
//! first caught panic is resumed so callers observe the original panic instead
//! of a wrapped error.
//!
//! [`Session::run_with_callback`]: crate::Session::run_with_callback

use std::any::Any;
use std::ffi::{CStr, c_void};
use std::panic::{self, AssertUnwindSafe};

use mnnx_sys::ffi;

use crate::error::{Error, Result};

/// Information about one operator reported by an MNN execution callback.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorInfo {
    name: String,
    type_name: String,
    flops: f32,
    tensor_count: usize,
}

impl OperatorInfo {
    /// Returns the operator name reported by MNN.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the operator type name reported by MNN.
    pub fn type_name(&self) -> &str {
        &self.type_name
    }

    /// Returns MNN's reported FLOP count for the operator.
    pub fn flops(&self) -> f32 {
        self.flops
    }

    /// Returns the number of tensors passed to the callback.
    pub fn tensor_count(&self) -> usize {
        self.tensor_count
    }
}

fn c_string_to_string(pointer: *const std::os::raw::c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
    // SAFETY: MNN provides a NUL-terminated string valid for the duration of
    // the callback; the result is copied before returning.
    let bytes = unsafe { CStr::from_ptr(pointer) }.to_bytes();
    String::from_utf8_lossy(bytes).into_owned()
}

unsafe fn operator_info_from_raw(info: *const ffi::MnnxOperatorInfo) -> OperatorInfo {
    if info.is_null() {
        return OperatorInfo {
            name: String::new(),
            type_name: String::new(),
            flops: 0.0,
            tensor_count: 0,
        };
    }
    // SAFETY: the shim owns a live `MnnxOperatorInfo` for the duration of this
    // callback invocation.
    let raw = unsafe { &*info };
    OperatorInfo {
        name: c_string_to_string(raw.name),
        type_name: c_string_to_string(raw.type_name),
        flops: raw.flops,
        tensor_count: raw.tensor_count,
    }
}

type Invoker = unsafe fn(*mut c_void, &OperatorInfo) -> bool;

struct CallbackSlot {
    invoke: Option<Invoker>,
    data: *mut c_void,
}

unsafe fn invoke_closure<F>(data: *mut c_void, info: &OperatorInfo) -> bool
where
    F: FnMut(&OperatorInfo) -> bool,
{
    if data.is_null() {
        return true;
    }
    // SAFETY: `data` points to the live closure owned by the caller of
    // `CallbackState::new` for the duration of the synchronous native run.
    let closure = unsafe { &mut *data.cast::<F>() };
    closure(info)
}

/// State shared between `Session::run_with_callback` and the FFI trampolines.
pub(super) struct CallbackState {
    before: CallbackSlot,
    after: CallbackSlot,
    panic: Option<Box<dyn Any + Send>>,
}

impl CallbackState {
    pub(super) fn new<B, A>(before: &mut B, after: &mut A) -> Self
    where
        B: FnMut(&OperatorInfo) -> bool,
        A: FnMut(&OperatorInfo) -> bool,
    {
        Self {
            before: CallbackSlot {
                invoke: Some(invoke_closure::<B>),
                data: (before as *mut B).cast::<c_void>(),
            },
            after: CallbackSlot {
                invoke: Some(invoke_closure::<A>),
                data: (after as *mut A).cast::<c_void>(),
            },
            panic: None,
        }
    }

    pub(super) fn take_panic(&mut self) -> Option<Box<dyn Any + Send>> {
        self.panic.take()
    }

    /// Resolves the native status, resuming the first caught panic if any.
    pub(super) fn resolve_status(&mut self, status: i32) -> Result<()> {
        if let Some(payload) = self.take_panic() {
            panic::resume_unwind(payload);
        }
        Error::from_status(status)
    }
}

unsafe fn run_trampoline(
    user_data: *mut c_void,
    info: *const ffi::MnnxOperatorInfo,
    before: bool,
) -> bool {
    if user_data.is_null() {
        return true;
    }
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` is the `CallbackState` pointer passed by
        // `run_with_callback`; it stays alive until the synchronous native call
        // returns and is accessed only from the calling thread during the call.
        let state = unsafe { &mut *user_data.cast::<CallbackState>() };
        if state.panic.is_some() {
            return false;
        }
        let slot = if before { &state.before } else { &state.after };
        let Some(invoke) = slot.invoke else {
            return true;
        };
        // SAFETY: `info` is either null or points to a live shim struct for
        // this callback invocation.
        let operator_info = unsafe { operator_info_from_raw(info) };
        // SAFETY: `slot.data` points to the closure supplied when this state
        // was built, and `invoke` matches that closure's concrete type.
        unsafe { invoke(slot.data, &operator_info) }
    }));

    match outcome {
        Ok(continue_run) => continue_run,
        Err(payload) => {
            // SAFETY: the caught panic ended the only borrow of the state
            // inside the closure above; the state is still alive for the
            // duration of the native call.
            let state = unsafe { &mut *user_data.cast::<CallbackState>() };
            if state.panic.is_none() {
                state.panic = Some(payload);
            }
            false
        }
    }
}

unsafe extern "C" fn before_trampoline(
    user_data: *mut c_void,
    info: *const ffi::MnnxOperatorInfo,
) -> bool {
    // SAFETY: argument validity follows the shim callback contract; the
    // trampoline contains any Rust panic and never unwinds into C++.
    unsafe { run_trampoline(user_data, info, true) }
}

unsafe extern "C" fn after_trampoline(
    user_data: *mut c_void,
    info: *const ffi::MnnxOperatorInfo,
) -> bool {
    // SAFETY: argument validity follows the shim callback contract; the
    // trampoline contains any Rust panic and never unwinds into C++.
    unsafe { run_trampoline(user_data, info, false) }
}

pub(super) const BEFORE_CALLBACK: ffi::MnnxRunCallback = Some(before_trampoline);
pub(super) const AFTER_CALLBACK: ffi::MnnxRunCallback = Some(after_trampoline);

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::ffi::CString;

    use super::*;
    use crate::error::ErrorKind;

    fn raw_info(
        name: *const std::os::raw::c_char,
        type_name: *const std::os::raw::c_char,
    ) -> ffi::MnnxOperatorInfo {
        ffi::MnnxOperatorInfo {
            name,
            type_name,
            flops: 2.5,
            tensor_count: 3,
        }
    }

    #[test]
    fn trampoline_passes_operator_info_and_checks_return_values() {
        let events = RefCell::new(Vec::new());
        let mut before = |info: &OperatorInfo| {
            events.borrow_mut().push(format!(
                "before:{}:{}:{}:{}",
                info.name(),
                info.type_name(),
                info.flops(),
                info.tensor_count()
            ));
            true
        };
        let mut after = |info: &OperatorInfo| {
            events.borrow_mut().push(format!("after:{}", info.name()));
            false
        };
        let mut state = CallbackState::new(&mut before, &mut after);

        let name = CString::new("Conv").unwrap();
        let type_name = CString::new("Convolution").unwrap();
        let info = raw_info(name.as_ptr(), type_name.as_ptr());
        let data = (&mut state as *mut CallbackState).cast::<c_void>();

        // SAFETY: `data` points to `state` and `info` is a valid stack struct
        // for the duration of the call.
        assert!(unsafe { before_trampoline(data, &info) });
        // SAFETY: same as above.
        assert!(!unsafe { after_trampoline(data, &info) });
        assert_eq!(
            events.into_inner(),
            vec!["before:Conv:Convolution:2.5:3", "after:Conv"]
        );
        assert!(state.take_panic().is_none());
    }

    #[test]
    fn trampoline_handles_null_info_and_null_user_data() {
        let seen = RefCell::new(Vec::new());
        let mut before = |info: &OperatorInfo| {
            seen.borrow_mut()
                .push((info.name().to_owned(), info.tensor_count()));
            true
        };
        let mut after = |_info: &OperatorInfo| true;
        let mut state = CallbackState::new(&mut before, &mut after);
        let data = (&mut state as *mut CallbackState).cast::<c_void>();

        // SAFETY: `data` points to `state`; null info is explicitly handled.
        assert!(unsafe { before_trampoline(data, std::ptr::null()) });
        assert_eq!(seen.into_inner(), vec![(String::new(), 0)]);

        // SAFETY: null user data is explicitly handled without dereferencing.
        assert!(unsafe { before_trampoline(std::ptr::null_mut(), std::ptr::null()) });
    }

    #[test]
    fn panic_in_before_is_caught_stored_and_skips_later_callbacks() {
        let calls = RefCell::new(0_u32);
        let mut before = |_info: &OperatorInfo| {
            *calls.borrow_mut() += 1;
            panic!("before panic");
        };
        let mut after = |_info: &OperatorInfo| {
            *calls.borrow_mut() += 1;
            panic!("after panic");
        };
        let mut state = CallbackState::new(&mut before, &mut after);
        let data = (&mut state as *mut CallbackState).cast::<c_void>();

        // SAFETY: `data` points to `state`; the trampoline contains the panic.
        assert!(!unsafe { before_trampoline(data, std::ptr::null()) });
        // Subsequent callbacks must not invoke user closures after a panic.
        // SAFETY: same as above.
        assert!(!unsafe { after_trampoline(data, std::ptr::null()) });
        assert!(!unsafe { before_trampoline(data, std::ptr::null()) });
        assert_eq!(*calls.borrow(), 1);

        let payload = state.take_panic().expect("first panic was stored");
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .expect("panic payload is a string");
        assert_eq!(message, "before panic");
    }

    #[test]
    fn first_caught_panic_is_resumed_over_the_native_status() {
        let mut before = |_info: &OperatorInfo| -> bool {
            panic!("first panic");
        };
        let mut after = |_info: &OperatorInfo| -> bool {
            panic!("second panic");
        };
        let mut state = CallbackState::new(&mut before, &mut after);
        let data = (&mut state as *mut CallbackState).cast::<c_void>();

        // SAFETY: `data` points to `state`; the trampoline contains the panic.
        assert!(!unsafe { before_trampoline(data, std::ptr::null()) });

        let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = state.resolve_status(11);
        }));
        let payload = outcome.expect_err("panic must be resumed");
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .expect("panic payload is a string");
        assert_eq!(message, "first panic");
    }

    #[test]
    fn cancellation_status_preserves_raw_code_11() {
        let mut before = |_info: &OperatorInfo| true;
        let mut after = |_info: &OperatorInfo| true;
        let mut state = CallbackState::new(&mut before, &mut after);

        state.resolve_status(ffi::MNNX_OK).expect("OK status");
        let error = state
            .resolve_status(11)
            .expect_err("callback cancellation is an error");
        assert_eq!(error.kind(), ErrorKind::CallbackStop);
        assert_eq!(error.raw_code(), 11);
    }

    #[test]
    fn callback_false_results_propagate_without_panicking() {
        let mut before = |_info: &OperatorInfo| false;
        let mut after = |_info: &OperatorInfo| true;
        let mut state = CallbackState::new(&mut before, &mut after);
        let data = (&mut state as *mut CallbackState).cast::<c_void>();

        // SAFETY: `data` points to `state` and `info` is null-safe.
        assert!(!unsafe { before_trampoline(data, std::ptr::null()) });
        assert!(state.take_panic().is_none());
    }
}
