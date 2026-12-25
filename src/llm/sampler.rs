//! Option-patch builder for MNN's sampler configuration.
//!
//! [`SamplerConfig`] only collects explicitly set fields and serializes MNN's
//! sampler configuration keys. It contains no sampling algorithm, defaults, or
//! PRNG; MNN's sampler consumes the resulting patch through `Llm::set_config`
//! and executes through `Llm::sample`.

use std::collections::BTreeMap;

use super::patch::JsonObject;
use super::token::TokenId;
use crate::error::Result;

/// An `Option`-based patch builder for MNN sampler configuration keys.
///
/// Every field is unset until explicitly configured, so MNN's own defaults
/// apply to omitted keys. Non-finite float values are rejected when the patch
/// is prepared for `Llm::open`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplerConfig {
    pub(crate) sampler_type: Option<String>,
    pub(crate) mixed_samplers: Option<Vec<String>>,
    pub(crate) temperature: Option<f32>,
    pub(crate) top_k: Option<i32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) min_p: Option<f32>,
    pub(crate) tfs_z: Option<f32>,
    pub(crate) typical: Option<f32>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    pub(crate) penalty_window: Option<i32>,
    pub(crate) ngram: Option<i32>,
    pub(crate) ngram_factor: Option<f32>,
    pub(crate) penalty_sampler: Option<String>,
    pub(crate) logit_bias: BTreeMap<i32, f32>,
    pub(crate) banned_tokens: Vec<i32>,
    pub(crate) max_new_tokens: Option<i32>,
    pub(crate) max_all_tokens: Option<i32>,
}

impl SamplerConfig {
    /// Creates an empty sampler patch with every field unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a patch selecting MNN's `"greedy"` sampler type.
    pub fn greedy() -> Self {
        Self::new().with_sampler_type("greedy")
    }

    /// Sets the MNN `sampler_type` key.
    pub fn with_sampler_type(mut self, value: impl Into<String>) -> Self {
        self.sampler_type = Some(value.into());
        self
    }

    /// Sets the MNN `mixed_samplers` key, preserving iterator order.
    pub fn with_mixed_samplers<I, S>(mut self, values: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.mixed_samplers = Some(values.into_iter().map(Into::into).collect());
        self
    }

    /// Sets the MNN `temperature` key.
    pub fn with_temperature(mut self, value: f32) -> Self {
        self.temperature = Some(value);
        self
    }

    /// Sets the MNN `top_k` key.
    pub fn with_top_k(mut self, value: i32) -> Self {
        self.top_k = Some(value);
        self
    }

    /// Sets the MNN `top_p` key.
    pub fn with_top_p(mut self, value: f32) -> Self {
        self.top_p = Some(value);
        self
    }

    /// Sets the MNN `min_p` key.
    pub fn with_min_p(mut self, value: f32) -> Self {
        self.min_p = Some(value);
        self
    }

    /// Sets the MNN `tfs_z` key.
    pub fn with_tfs_z(mut self, value: f32) -> Self {
        self.tfs_z = Some(value);
        self
    }

    /// Sets the MNN `typical` key.
    pub fn with_typical(mut self, value: f32) -> Self {
        self.typical = Some(value);
        self
    }

    /// Sets the MNN `repetition_penalty` key.
    pub fn with_repetition_penalty(mut self, value: f32) -> Self {
        self.repetition_penalty = Some(value);
        self
    }

    /// Sets the MNN `presence_penalty` key.
    pub fn with_presence_penalty(mut self, value: f32) -> Self {
        self.presence_penalty = Some(value);
        self
    }

    /// Sets the MNN `frequency_penalty` key.
    pub fn with_frequency_penalty(mut self, value: f32) -> Self {
        self.frequency_penalty = Some(value);
        self
    }

    /// Sets the MNN `penalty_window` key.
    pub fn with_penalty_window(mut self, value: i32) -> Self {
        self.penalty_window = Some(value);
        self
    }

    /// Sets the MNN `n_gram` key.
    pub fn with_ngram(mut self, value: i32) -> Self {
        self.ngram = Some(value);
        self
    }

    /// Sets the MNN `ngram_factor` key.
    pub fn with_ngram_factor(mut self, value: f32) -> Self {
        self.ngram_factor = Some(value);
        self
    }

    /// Sets the MNN `penalty_sampler` key.
    pub fn with_penalty_sampler(mut self, value: impl Into<String>) -> Self {
        self.penalty_sampler = Some(value.into());
        self
    }

    /// Sets one `logit_bias` entry keyed by the decimal token ID.
    ///
    /// Setting the same token twice keeps the later bias.
    pub fn with_logit_bias(mut self, token: TokenId, bias: f32) -> Self {
        self.logit_bias.insert(token.get(), bias);
        self
    }

    /// Appends a token ID to the `banned_tokens` list in insertion order.
    pub fn with_banned_token(mut self, token: TokenId) -> Self {
        self.banned_tokens.push(token.get());
        self
    }

    /// Sets the MNN `max_new_tokens` key.
    pub fn with_max_new_tokens(mut self, value: i32) -> Self {
        self.max_new_tokens = Some(value);
        self
    }

    /// Sets the MNN `max_all_tokens` key.
    pub fn with_max_all_tokens(mut self, value: i32) -> Self {
        self.max_all_tokens = Some(value);
        self
    }

    /// Returns `true` when no sampler field has been set.
    pub fn is_empty(&self) -> bool {
        self.sampler_type.is_none()
            && self.mixed_samplers.is_none()
            && self.temperature.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.min_p.is_none()
            && self.tfs_z.is_none()
            && self.typical.is_none()
            && self.repetition_penalty.is_none()
            && self.presence_penalty.is_none()
            && self.frequency_penalty.is_none()
            && self.penalty_window.is_none()
            && self.ngram.is_none()
            && self.ngram_factor.is_none()
            && self.penalty_sampler.is_none()
            && self.logit_bias.is_empty()
            && self.banned_tokens.is_empty()
            && self.max_new_tokens.is_none()
            && self.max_all_tokens.is_none()
    }

    /// Writes only explicitly set sampler keys into `object`.
    ///
    /// # Errors
    ///
    /// Returns an invalid-argument error when any configured float is not
    /// finite.
    pub(crate) fn write_fields(&self, object: &mut JsonObject) -> Result<()> {
        if let Some(value) = &self.sampler_type {
            object.string("sampler_type", value);
        }
        if let Some(values) = &self.mixed_samplers {
            object.string_array("mixed_samplers", values);
        }
        if let Some(value) = self.temperature {
            object.float("temperature", value)?;
        }
        if let Some(value) = self.top_k {
            object.int("top_k", i64::from(value));
        }
        if let Some(value) = self.top_p {
            object.float("top_p", value)?;
        }
        if let Some(value) = self.min_p {
            object.float("min_p", value)?;
        }
        if let Some(value) = self.tfs_z {
            object.float("tfs_z", value)?;
        }
        if let Some(value) = self.typical {
            object.float("typical", value)?;
        }
        if let Some(value) = self.repetition_penalty {
            object.float("repetition_penalty", value)?;
        }
        if let Some(value) = self.presence_penalty {
            object.float("presence_penalty", value)?;
        }
        if let Some(value) = self.frequency_penalty {
            object.float("frequency_penalty", value)?;
        }
        if let Some(value) = self.penalty_window {
            object.int("penalty_window", i64::from(value));
        }
        if let Some(value) = self.ngram {
            object.int("n_gram", i64::from(value));
        }
        if let Some(value) = self.ngram_factor {
            object.float("ngram_factor", value)?;
        }
        if let Some(value) = &self.penalty_sampler {
            object.string("penalty_sampler", value);
        }
        if !self.logit_bias.is_empty() {
            let mut biases = JsonObject::new();
            for (&token, &bias) in &self.logit_bias {
                biases.float(&token.to_string(), bias)?;
            }
            object.object("logit_bias", biases);
        }
        if !self.banned_tokens.is_empty() {
            object.int_array("banned_tokens", &self.banned_tokens);
        }
        if let Some(value) = self.max_new_tokens {
            object.int("max_new_tokens", i64::from(value));
        }
        if let Some(value) = self.max_all_tokens {
            object.int("max_all_tokens", i64::from(value));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn render(config: &SamplerConfig) -> Result<String> {
        let mut object = JsonObject::new();
        config.write_fields(&mut object)?;
        Ok(object.finish())
    }

    fn token(id: i32) -> TokenId {
        TokenId::new(id).expect("test token is non-negative")
    }

    #[test]
    fn new_is_empty_and_renders_an_empty_object() {
        let config = SamplerConfig::new();
        assert!(config.is_empty());
        assert_eq!(render(&config).unwrap(), "{}");
        assert_eq!(config, SamplerConfig::default());
    }

    #[test]
    fn greedy_sets_only_the_sampler_type() {
        let config = SamplerConfig::greedy();
        assert!(!config.is_empty());
        assert_eq!(render(&config).unwrap(), r#"{"sampler_type":"greedy"}"#);
    }

    #[test]
    fn every_setter_maps_to_its_documented_json_key() {
        let cases = [
            (
                SamplerConfig::new().with_sampler_type("mixed"),
                r#"{"sampler_type":"mixed"}"#,
            ),
            (
                SamplerConfig::new().with_mixed_samplers(["topK", "topP"]),
                r#"{"mixed_samplers":["topK","topP"]}"#,
            ),
            (
                SamplerConfig::new().with_temperature(0.75),
                r#"{"temperature":0.75}"#,
            ),
            (SamplerConfig::new().with_top_k(40), r#"{"top_k":40}"#),
            (SamplerConfig::new().with_top_p(0.5), r#"{"top_p":0.5}"#),
            (SamplerConfig::new().with_min_p(0.25), r#"{"min_p":0.25}"#),
            (SamplerConfig::new().with_tfs_z(0.75), r#"{"tfs_z":0.75}"#),
            (
                SamplerConfig::new().with_typical(1.25),
                r#"{"typical":1.25}"#,
            ),
            (
                SamplerConfig::new().with_repetition_penalty(1.5),
                r#"{"repetition_penalty":1.5}"#,
            ),
            (
                SamplerConfig::new().with_presence_penalty(0.25),
                r#"{"presence_penalty":0.25}"#,
            ),
            (
                SamplerConfig::new().with_frequency_penalty(0.5),
                r#"{"frequency_penalty":0.5}"#,
            ),
            (
                SamplerConfig::new().with_penalty_window(64),
                r#"{"penalty_window":64}"#,
            ),
            (SamplerConfig::new().with_ngram(8), r#"{"n_gram":8}"#),
            (
                SamplerConfig::new().with_ngram_factor(1.25),
                r#"{"ngram_factor":1.25}"#,
            ),
            (
                SamplerConfig::new().with_penalty_sampler("greedy"),
                r#"{"penalty_sampler":"greedy"}"#,
            ),
            (
                SamplerConfig::new().with_logit_bias(token(1), -1.5),
                r#"{"logit_bias":{"1":-1.5}}"#,
            ),
            (
                SamplerConfig::new().with_banned_token(token(7)),
                r#"{"banned_tokens":[7]}"#,
            ),
            (
                SamplerConfig::new().with_max_new_tokens(128),
                r#"{"max_new_tokens":128}"#,
            ),
            (
                SamplerConfig::new().with_max_all_tokens(1024),
                r#"{"max_all_tokens":1024}"#,
            ),
        ];
        for (config, expected) in cases {
            assert!(
                !config.is_empty(),
                "expected non-empty config for {expected}"
            );
            assert_eq!(render(&config).unwrap(), expected);
        }
    }

    #[test]
    fn mixed_samplers_empty_list_is_still_explicit() {
        let config = SamplerConfig::new().with_mixed_samplers(Vec::<String>::new());
        assert!(!config.is_empty());
        assert_eq!(render(&config).unwrap(), r#"{"mixed_samplers":[]}"#);
    }

    #[test]
    fn logit_bias_uses_sorted_decimal_keys_and_later_bias_wins() {
        let config = SamplerConfig::new()
            .with_logit_bias(token(10), -0.5)
            .with_logit_bias(token(2), 0.5)
            .with_logit_bias(token(10), -0.75);
        assert_eq!(
            render(&config).unwrap(),
            r#"{"logit_bias":{"2":0.5,"10":-0.75}}"#
        );
    }

    #[test]
    fn banned_tokens_preserve_insertion_order() {
        let config = SamplerConfig::new()
            .with_banned_token(token(9))
            .with_banned_token(token(3));
        assert_eq!(render(&config).unwrap(), r#"{"banned_tokens":[9,3]}"#);
    }

    #[test]
    fn full_config_serializes_every_key_in_table_order() {
        let config = SamplerConfig::new()
            .with_sampler_type("mixed")
            .with_mixed_samplers(["topK", "topP"])
            .with_temperature(0.75)
            .with_top_k(40)
            .with_top_p(0.5)
            .with_min_p(0.25)
            .with_tfs_z(0.75)
            .with_typical(1.25)
            .with_repetition_penalty(1.5)
            .with_presence_penalty(0.25)
            .with_frequency_penalty(0.5)
            .with_penalty_window(64)
            .with_ngram(8)
            .with_ngram_factor(1.25)
            .with_penalty_sampler("greedy")
            .with_logit_bias(token(2), -0.5)
            .with_banned_token(token(3))
            .with_max_new_tokens(128)
            .with_max_all_tokens(1024);
        assert_eq!(
            render(&config).unwrap(),
            concat!(
                r#"{"sampler_type":"mixed","mixed_samplers":["topK","topP"],"#,
                r#""temperature":0.75,"top_k":40,"top_p":0.5,"min_p":0.25,"#,
                r#""tfs_z":0.75,"typical":1.25,"repetition_penalty":1.5,"#,
                r#""presence_penalty":0.25,"frequency_penalty":0.5,"#,
                r#""penalty_window":64,"n_gram":8,"ngram_factor":1.25,"#,
                r#""penalty_sampler":"greedy","logit_bias":{"2":-0.5},"#,
                r#""banned_tokens":[3],"max_new_tokens":128,"#,
                r#""max_all_tokens":1024}"#
            )
        );
    }

    #[test]
    fn non_finite_floats_are_rejected_for_every_float_setter() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let cases = [
                SamplerConfig::new().with_temperature(value),
                SamplerConfig::new().with_top_p(value),
                SamplerConfig::new().with_min_p(value),
                SamplerConfig::new().with_tfs_z(value),
                SamplerConfig::new().with_typical(value),
                SamplerConfig::new().with_repetition_penalty(value),
                SamplerConfig::new().with_presence_penalty(value),
                SamplerConfig::new().with_frequency_penalty(value),
                SamplerConfig::new().with_ngram_factor(value),
                SamplerConfig::new().with_logit_bias(token(1), value),
            ];
            for config in cases {
                let error = render(&config).expect_err("non-finite float must fail");
                assert_eq!(error.kind(), ErrorKind::InvalidArgument);
                assert_eq!(error.raw_code(), -1);
            }
        }
    }

    #[test]
    fn strings_are_json_escaped() {
        let config = SamplerConfig::new().with_sampler_type("a\"b\\c\nd");
        assert_eq!(render(&config).unwrap(), r#"{"sampler_type":"a\"b\\c\nd"}"#);
    }
}
