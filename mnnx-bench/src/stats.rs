//! Latency statistics for `mnnx-bench`.

use crate::{AppResult, CliError};

/// Latency statistics in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RunStats {
    pub(crate) min_ms: f64,
    pub(crate) median_ms: f64,
    pub(crate) avg_ms: f64,
    pub(crate) max_ms: f64,
}

pub(crate) fn compute_stats(samples: &[f64]) -> AppResult<RunStats> {
    if samples.is_empty() {
        return Err(CliError::new("cannot compute statistics without samples"));
    }
    if samples
        .iter()
        .any(|sample| !sample.is_finite() || *sample < 0.0)
    {
        return Err(CliError::new(
            "timing samples must be finite and non-negative",
        ));
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let min_ms = sorted[0];
    let max_ms = sorted[sorted.len() - 1];
    let avg_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    let middle = sorted.len() / 2;
    let median_ms = if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    };
    Ok(RunStats {
        min_ms,
        median_ms,
        avg_ms,
        max_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_latency_statistics() {
        let stats = compute_stats(&[3.0, 1.0, 2.0]).expect("stats");
        assert_eq!(
            stats,
            RunStats {
                min_ms: 1.0,
                median_ms: 2.0,
                avg_ms: 2.0,
                max_ms: 3.0,
            }
        );

        let even = compute_stats(&[4.0, 1.0, 3.0, 2.0]).expect("stats");
        assert_eq!(even.min_ms, 1.0);
        assert_eq!(even.max_ms, 4.0);
        assert_eq!(even.median_ms, 2.5);
        assert_eq!(even.avg_ms, 2.5);

        assert!(compute_stats(&[]).is_err());
        assert!(compute_stats(&[f64::NAN]).is_err());
        assert!(compute_stats(&[-1.0]).is_err());
    }
}
