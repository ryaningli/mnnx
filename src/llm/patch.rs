//! Minimal JSON writer for option patches.
//!
//! This module writes JSON only. It never parses configuration. Builders emit
//! only fields the caller explicitly set so MNN's own defaults remain in
//! effect; non-finite floats are rejected before they can reach MNN.

use crate::error::{Error, Result};

/// Builds one JSON object in insertion order.
#[derive(Debug)]
pub(crate) struct JsonObject {
    buffer: String,
    first: bool,
}

impl JsonObject {
    /// Starts an empty JSON object.
    pub(crate) fn new() -> Self {
        Self {
            buffer: String::from("{"),
            first: true,
        }
    }

    /// Returns `true` when no fields have been written.
    pub(crate) fn is_empty(&self) -> bool {
        self.first
    }

    fn key(&mut self, key: &str) {
        if !self.first {
            self.buffer.push(',');
        }
        self.first = false;
        write_json_string(&mut self.buffer, key);
        self.buffer.push(':');
    }

    /// Writes a string field.
    pub(crate) fn string(&mut self, key: &str, value: &str) {
        self.key(key);
        write_json_string(&mut self.buffer, value);
    }

    /// Writes an integer field.
    pub(crate) fn int(&mut self, key: &str, value: i64) {
        self.key(key);
        self.buffer.push_str(&value.to_string());
    }

    /// Writes a boolean field.
    pub(crate) fn bool(&mut self, key: &str, value: bool) {
        self.key(key);
        self.buffer.push_str(if value { "true" } else { "false" });
    }

    /// Writes a float field.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when `value` is not finite.
    pub(crate) fn float(&mut self, key: &str, value: f32) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::invalid_argument());
        }
        self.key(key);
        self.buffer.push_str(&value.to_string());
        Ok(())
    }

    /// Writes a string array field in slice order.
    pub(crate) fn string_array(&mut self, key: &str, values: &[String]) {
        self.key(key);
        self.buffer.push('[');
        for (index, value) in values.iter().enumerate() {
            if index > 0 {
                self.buffer.push(',');
            }
            write_json_string(&mut self.buffer, value);
        }
        self.buffer.push(']');
    }

    /// Writes an integer array field in slice order.
    pub(crate) fn int_array(&mut self, key: &str, values: &[i32]) {
        self.key(key);
        self.buffer.push('[');
        for (index, value) in values.iter().enumerate() {
            if index > 0 {
                self.buffer.push(',');
            }
            self.buffer.push_str(&value.to_string());
        }
        self.buffer.push(']');
    }

    /// Writes a nested object field.
    pub(crate) fn object(&mut self, key: &str, object: JsonObject) {
        self.key(key);
        self.buffer.push_str(&object.finish());
    }

    /// Consumes the object and returns its JSON text.
    pub(crate) fn finish(mut self) -> String {
        self.buffer.push('}');
        self.buffer
    }
}

fn write_json_string(out: &mut String, value: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                let code = control as u32;
                out.push_str("\\u00");
                out.push(HEX[((code >> 4) & 0x0f) as usize] as char);
                out.push(HEX[(code & 0x0f) as usize] as char);
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn empty_object_serializes_to_braces() {
        let object = JsonObject::new();
        assert!(object.is_empty());
        assert_eq!(object.finish(), "{}");
    }

    #[test]
    fn fields_preserve_insertion_order() {
        let mut object = JsonObject::new();
        object.string("name", "value");
        object.int("count", 7);
        object.bool("enabled", true);
        object.bool("disabled", false);
        object.float("ratio", 0.75).unwrap();
        assert!(!object.is_empty());
        assert_eq!(
            object.finish(),
            r#"{"name":"value","count":7,"enabled":true,"disabled":false,"ratio":0.75}"#
        );
    }

    #[test]
    fn strings_escape_json_metacharacters_and_controls() {
        let mut object = JsonObject::new();
        object.string("text", "a\"b\\c\n\r\t\u{0001}\u{001f}");
        assert_eq!(object.finish(), r#"{"text":"a\"b\\c\n\r\t\u0001\u001f"}"#);
    }

    #[test]
    fn non_finite_floats_are_rejected() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut object = JsonObject::new();
            let error = object.float("value", value).expect_err("non-finite");
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
            assert_eq!(error.raw_code(), -1);
        }
    }

    #[test]
    fn arrays_and_nested_objects_serialize() {
        let mut object = JsonObject::new();
        object.string_array("names", &["first".to_string(), "second".to_string()]);
        object.int_array("ids", &[1, 2, 3]);
        let mut nested = JsonObject::new();
        nested.string("kind", "nested");
        object.object("inner", nested);
        assert_eq!(
            object.finish(),
            r#"{"names":["first","second"],"ids":[1,2,3],"inner":{"kind":"nested"}}"#
        );
    }
}
