//! Token identifiers used by the MNN-LLM bindings.
//!
//! MNN token IDs are non-negative integers. [`TokenId`] rejects negative
//! values at construction with [`crate::ErrorKind::InvalidArgument`], preserving the
//! shim status code.

use crate::error::{Error, Result};

/// A validated MNN token identifier.
///
/// Token IDs are non-negative `i32` values. Negative MNN sentinel values (for
/// example an absent current token) are represented in the higher-level API as
/// `None` rather than as a `TokenId`. Model-specific vocabulary bounds are
/// checked by [`Llm::forward`](super::Llm::forward) and
/// [`Llm::generate`](super::Llm::generate), which reject IDs outside the
/// loaded model's vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TokenId(i32);

impl TokenId {
    /// Creates a token identifier from a raw MNN token value.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `id` is negative.
    pub fn new(id: i32) -> Result<Self> {
        if id < 0 {
            return Err(Error::invalid_argument());
        }
        Ok(Self(id))
    }

    /// Returns the raw MNN token identifier.
    pub fn get(self) -> i32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn accepts_non_negative_token_ids() {
        assert_eq!(TokenId::new(0).unwrap().get(), 0);
        assert_eq!(TokenId::new(42).unwrap().get(), 42);
        assert_eq!(TokenId::new(i32::MAX).unwrap().get(), i32::MAX);
    }

    #[test]
    fn rejects_negative_token_ids() {
        for raw in [-1, -42, i32::MIN] {
            let error = TokenId::new(raw).expect_err("negative token IDs are invalid");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert_eq!(error.raw_code(), -1);
        }
    }
}
