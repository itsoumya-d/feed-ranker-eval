//! Scores a feed ranker output payload from 0 to 100 against the default rubric rules.
#![forbid(unsafe_code)]

use std::fmt;

const REQUIRED_KEYS: [&str; 5] = [
    "items",
    "ild_at_k",
    "cold_start_recall_at_k",
    "mou_at_k",
    "elapsed_ms",
];
const UNIT_METRIC_KEYS: [&str; 3] = ["ild_at_k", "cold_start_recall_at_k", "mou_at_k"];
const ITEM_SCORE_KEYS: [&str; 3] = ["smoothed_ctr", "base_utility", "final_score"];

/// Errors returned when the payload cannot be verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    /// The top-level payload was not a mapping/object.
    InvalidPayload,
    /// Score accumulation overflowed `i64`.
    ScoreOverflow,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPayload => f.write_str("payload must be a dict."),
            Self::ScoreOverflow => f.write_str("rubric score overflowed i64."),
        }
    }
}

impl std::error::Error for VerifyError {}

/// Dynamic JSON-like value representing a feed-ranker payload without external crates.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// JSON `null`.
    Null,
    /// Boolean value (distinct from numeric values, matching Python's bool check).
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// IEEE-754 floating-point number.
    Float(f64),
    /// UTF-8 string value.
    Str(String),
    /// Ordered sequence of field values.
    List(Vec<FieldValue>),
    /// Key-value mapping preserving insertion order.
    Map(Vec<(String, FieldValue)>),
}

impl FieldValue {
    fn get(&self, key: &str) -> Option<&FieldValue> {
        match self {
            Self::Map(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
}

/// Result of a single rubric check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResult {
    /// Check identifier from `rubric.json`.
    pub name: String,
    /// Point weight awarded when the check passes.
    pub weight: i64,
    /// Whether this check passed.
    pub passed: bool,
    /// Whether failures can be repaired mechanically.
    pub mechanical: bool,
    /// Diagnostic string matching the Python implementation.
    pub details: String,
}

/// Aggregate verification report returned by `verify_output`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReport {
    /// Sum of weights for passing checks.
    pub score: i64,
    /// Minimum score required to pass.
    pub threshold: i64,
    /// True when `score >= threshold`.
    pub passed: bool,
    /// Ordered per-check evaluation results.
    pub checks: Vec<CheckResult>,
}

/// Threshold settings matching `rubric.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubricConfig {
    /// Passing score threshold (default `80`).
    pub passing_threshold: i64,
    /// Minimum intra-list diversity for `ranking_quality` (default `0.7`).
    pub min_ild: f64,
    /// Minimum cold-start recall for `ranking_quality` (default `0.5`).
    pub min_cold_start_recall: f64,
}

impl Default for RubricConfig {
    fn default() -> Self {
        Self {
            passing_threshold: 80,
            min_ild: 0.7,
            min_cold_start_recall: 0.5,
        }
    }
}

fn parse_finite_float(val: &FieldValue) -> Option<f64> {
    match val {
        FieldValue::Bool(_) | FieldValue::Null | FieldValue::List(_) | FieldValue::Map(_) => None,
        FieldValue::Int(n) => {
            let f = *n as f64;
            if f.is_finite() {
                Some(f)
            } else {
                None
            }
        }
        FieldValue::Float(f) => {
            if f.is_finite() {
                Some(*f)
            } else {
                None
            }
        }
        FieldValue::Str(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            let parsed = trimmed.parse::<f64>().ok()?;
            if parsed.is_finite() {
                Some(parsed)
            } else {
                None
            }
        }
    }
}

fn is_strict_non_string_finite(val: &FieldValue) -> Option<f64> {
    match val {
        FieldValue::Str(_) => None,
        other => parse_finite_float(other),
    }
}

fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

fn py_list(items: &[String]) -> String {
    let mut out = String::from("[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push('\'');
        out.push_str(item);
        out.push('\'');
    }
    out.push(']');
    out
}

fn check_required_fields(payload: &FieldValue) -> CheckResult {
    let missing: Vec<String> = REQUIRED_KEYS
        .iter()
        .filter(|k| !payload.contains_key(k))
        .map(|k| (*k).to_string())
        .collect();
    let items_is_list = matches!(payload.get("items"), Some(FieldValue::List(_)));
    let passed = missing.is_empty() && items_is_list;
    let details = if passed {
        "ok".to_string()
    } else {
        format!("missing={}", py_list(&missing))
    };
    CheckResult {
        name: "required_fields".to_string(),
        weight: 20,
        passed,
        mechanical: true,
        details,
    }
}

fn check_category_format(payload: &FieldValue) -> CheckResult {
    let mut bad = Vec::new();
    match payload.get("items") {
        Some(FieldValue::List(items)) => {
            for (idx, item) in items.iter().enumerate() {
                if !matches!(item, FieldValue::Map(_)) {
                    bad.push(format!("item[{idx}]"));
                    continue;
                }
                let iid_ok = match item.get("item_id") {
                    Some(FieldValue::Str(s)) => {
                        let t = s.trim();
                        !t.is_empty() && s == t
                    }
                    _ => false,
                };
                if !iid_ok {
                    bad.push(format!("item[{idx}].item_id"));
                }
                let cat_ok = match item.get("category") {
                    Some(FieldValue::Str(s)) => {
                        let t = s.trim();
                        !t.is_empty() && *s == t.to_lowercase()
                    }
                    _ => false,
                };
                if !cat_ok {
                    bad.push(format!("item[{idx}].category"));
                }
            }
        }
        _ => bad.push("items".to_string()),
    }
    let passed = bad.is_empty();
    let details = if passed {
        "ok".to_string()
    } else {
        format!("bad_format={}", py_list(&bad))
    };
    CheckResult {
        name: "category_format".to_string(),
        weight: 15,
        passed,
        mechanical: true,
        details,
    }
}

fn check_metrics_range(payload: &FieldValue) -> CheckResult {
    let mut bad = Vec::new();
    for key in UNIT_METRIC_KEYS {
        let ok = payload
            .get(key)
            .and_then(is_strict_non_string_finite)
            .is_some_and(|v| (0.0..=1.0).contains(&v));
        if !ok {
            bad.push(key.to_string());
        }
    }
    let el_ok = payload
        .get("elapsed_ms")
        .and_then(is_strict_non_string_finite)
        .is_some_and(|v| v >= 0.0);
    if !el_ok {
        bad.push("elapsed_ms".to_string());
    }
    let passed = bad.is_empty();
    let details = if passed {
        "ok".to_string()
    } else {
        format!("out_of_range={}", py_list(&bad))
    };
    CheckResult {
        name: "metrics_range".to_string(),
        weight: 20,
        passed,
        mechanical: true,
        details,
    }
}

fn check_item_scores_range(payload: &FieldValue) -> CheckResult {
    let mut bad = Vec::new();
    match payload.get("items") {
        Some(FieldValue::List(items)) => {
            for (idx, item) in items.iter().enumerate() {
                if !matches!(item, FieldValue::Map(_)) {
                    bad.push(format!("item[{idx}]"));
                    continue;
                }
                for key in ITEM_SCORE_KEYS {
                    let ok = item
                        .get(key)
                        .and_then(is_strict_non_string_finite)
                        .is_some_and(|v| (0.0..=1.0).contains(&v));
                    if !ok {
                        bad.push(format!("item[{idx}].{key}"));
                    }
                }
            }
        }
        _ => bad.push("items".to_string()),
    }
    let passed = bad.is_empty();
    let details = if passed {
        "ok".to_string()
    } else {
        format!("out_of_range={}", py_list(&bad))
    };
    CheckResult {
        name: "item_scores_range".to_string(),
        weight: 15,
        passed,
        mechanical: true,
        details,
    }
}

fn check_ranking_quality(payload: &FieldValue, config: RubricConfig) -> CheckResult {
    let non_empty =
        matches!(payload.get("items"), Some(FieldValue::List(items)) if !items.is_empty());
    let ild_ok = payload
        .get("ild_at_k")
        .and_then(parse_finite_float)
        .is_some_and(|v| v >= config.min_ild);
    let cs_ok = payload
        .get("cold_start_recall_at_k")
        .and_then(parse_finite_float)
        .is_some_and(|v| v >= config.min_cold_start_recall);
    let passed = non_empty && ild_ok && cs_ok;
    let details = if passed {
        "ok".to_string()
    } else {
        format!(
            "non_empty={}, ild>={}={}, cs>={}={}",
            py_bool(non_empty),
            config.min_ild,
            py_bool(ild_ok),
            config.min_cold_start_recall,
            py_bool(cs_ok)
        )
    };
    CheckResult {
        name: "ranking_quality".to_string(),
        weight: 30,
        passed,
        mechanical: false,
        details,
    }
}

/// Scores a feed ranker payload from 0 to 100 against the default `rubric.json` checks.
pub fn verify_output(payload: &FieldValue) -> Result<VerifyReport, VerifyError> {
    if !matches!(payload, FieldValue::Map(_)) {
        return Err(VerifyError::InvalidPayload);
    }
    let config = RubricConfig::default();
    let checks = vec![
        check_required_fields(payload),
        check_category_format(payload),
        check_metrics_range(payload),
        check_item_scores_range(payload),
        check_ranking_quality(payload, config),
    ];
    let mut score: i64 = 0;
    for check in &checks {
        if check.passed {
            score = score
                .checked_add(check.weight)
                .ok_or(VerifyError::ScoreOverflow)?;
        }
    }
    Ok(VerifyReport {
        score,
        threshold: config.passing_threshold,
        passed: score >= config.passing_threshold,
        checks,
    })
}
