//! Panic-contained output callback state for MNN response streaming.
//!
//! The C shim invokes an `extern "C"` trampoline from a custom `std::streambuf`
//! as MNN writes response bytes. Rust panics must never unwind across that FFI
//! boundary, so the trampoline catches panics, records the first payload in the
//! callback state, stops further callback invocations, and returns `false`.
//! After the native response returns, the first caught panic is resumed so
//! callers observe the original panic instead of a wrapped error.

use std::any::Any;
use std::ffi::c_void;
use std::panic::{self, AssertUnwindSafe};
use std::slice;

use mnnx_sys::ffi;

use crate::error::{Error, Result};

type Invoker = unsafe fn(*mut c_void, &[u8]) -> bool;

unsafe fn invoke_closure<F>(data: *mut c_void, chunk: &[u8]) -> bool
where
    F: FnMut(&[u8]) -> bool,
{
    if data.is_null() {
        return true;
    }
    // SAFETY: `data` points to the live closure owned by the caller of
    // `OutputCallbackState::new` for the duration of the synchronous native
    // call.
    let closure = unsafe { &mut *data.cast::<F>() };
    closure(chunk)
}

/// State shared between response wrappers and the FFI output trampoline.
pub(crate) struct OutputCallbackState {
    invoke: Invoker,
    data: *mut c_void,
    stopped: bool,
    panic: Option<Box<dyn Any + Send>>,
}

impl OutputCallbackState {
    /// Builds state for a closure that returns whether further chunks should be
    /// forwarded.
    pub(crate) fn new<F>(on_output: &mut F) -> Self
    where
        F: FnMut(&[u8]) -> bool,
    {
        Self {
            invoke: invoke_closure::<F>,
            data: (on_output as *mut F).cast::<c_void>(),
            stopped: false,
            panic: None,
        }
    }

    /// Returns the constant C callback trampoline.
    pub(crate) fn callback() -> ffi::MnnxLlmOutputCallback {
        Some(output_trampoline)
    }

    /// Returns the user-data pointer passed to the C callback.
    pub(crate) fn user_data(&mut self) -> *mut c_void {
        (self as *mut Self).cast::<c_void>()
    }

    /// Resolves the native status, resuming the first caught panic if any.
    pub(crate) fn resolve_status(&mut self, status: ffi::MnnxStatus) -> Result<()> {
        if let Some(payload) = self.panic.take() {
            panic::resume_unwind(payload);
        }
        Error::from_status(status)
    }
}

unsafe extern "C" fn output_trampoline(
    user_data: *mut c_void,
    data: *const u8,
    size: usize,
) -> bool {
    if user_data.is_null() {
        return true;
    }
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user_data` is the `OutputCallbackState` pointer passed by
        // the engine wrapper; it stays alive until the synchronous native call
        // returns and is accessed only from the calling thread during the call.
        let state = unsafe { &mut *user_data.cast::<OutputCallbackState>() };
        if state.stopped || state.panic.is_some() {
            return false;
        }
        if size > 0 && data.is_null() {
            return false;
        }
        let chunk: &[u8] = if size == 0 {
            &[]
        } else {
            // SAFETY: the shim passes `data` pointing to `size` bytes written
            // by MNN and valid for the duration of this callback invocation.
            unsafe { slice::from_raw_parts(data, size) }
        };
        // SAFETY: `state.data` points to the closure supplied when this state
        // was built, and `state.invoke` matches that closure's concrete type.
        let keep_going = unsafe { (state.invoke)(state.data, chunk) };
        if !keep_going {
            state.stopped = true;
        }
        keep_going
    }));

    match outcome {
        Ok(keep_going) => keep_going,
        Err(payload) => {
            // SAFETY: the caught panic ended the mutable borrow of the state
            // inside the closure above; the state is still alive for the
            // duration of the native call.
            let state = unsafe { &mut *user_data.cast::<OutputCallbackState>() };
            state.stopped = true;
            if state.panic.is_none() {
                state.panic = Some(payload);
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;
    use crate::error::ErrorKind;

    fn deliver(state: &mut OutputCallbackState, chunks: &[&[u8]]) -> Vec<bool> {
        let callback = OutputCallbackState::callback().expect("output callback is set");
        chunks
            .iter()
            .map(|chunk| {
                // SAFETY: `state` is alive for the call and `chunk` stays valid
                // while its pointer is passed to the trampoline.
                unsafe { callback(state.user_data(), chunk.as_ptr(), chunk.len()) }
            })
            .collect()
    }

    #[test]
    fn forwarding_callback_receives_exact_chunks_and_false_stops() {
        let seen = RefCell::new(Vec::<Vec<u8>>::new());
        let calls = Cell::new(0_u32);
        let mut closure = |chunk: &[u8]| {
            seen.borrow_mut().push(chunk.to_vec());
            calls.set(calls.get() + 1);
            calls.get() < 2
        };
        let mut state = OutputCallbackState::new(&mut closure);

        let results = deliver(&mut state, &[b"hello", b" ", b"world"]);

        assert_eq!(results, vec![true, false, false]);
        assert_eq!(*seen.borrow(), vec![b"hello".to_vec(), b" ".to_vec()]);
        assert_eq!(calls.get(), 2);
        assert!(state.panic.is_none());
    }

    #[test]
    fn panic_in_callback_is_stored_and_skipped_after_first() {
        let calls = Cell::new(0_u32);
        let mut closure = |_chunk: &[u8]| {
            calls.set(calls.get() + 1);
            panic!("output panic");
        };
        let mut state = OutputCallbackState::new(&mut closure);

        let results = deliver(&mut state, &[b"first", b"second", b"third"]);

        assert_eq!(results, vec![false, false, false]);
        assert_eq!(calls.get(), 1);
        let payload = state.panic.as_ref().expect("first panic was stored");
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .expect("panic payload is a string");
        assert_eq!(message, "output panic");
    }

    #[test]
    fn resolve_status_resumes_stored_panic() {
        let mut closure = |_chunk: &[u8]| -> bool {
            panic!("first output panic");
        };
        let mut state = OutputCallbackState::new(&mut closure);
        let results = deliver(&mut state, &[b"chunk"]);
        assert_eq!(results, vec![false]);

        let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = state.resolve_status(ffi::MNNX_OK);
        }));
        let payload = outcome.expect_err("panic must be resumed");
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .expect("panic payload is a string");
        assert_eq!(message, "first output panic");

        // Without a stored panic the native status maps normally.
        let mut closure = |_chunk: &[u8]| true;
        let mut state = OutputCallbackState::new(&mut closure);
        state.resolve_status(ffi::MNNX_OK).expect("OK status");
        let error = state
            .resolve_status(ffi::MNNX_ERROR_INVALID_ARGUMENT)
            .expect_err("invalid-argument status is an error");
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        assert_eq!(error.raw_code(), -1);
    }
}
