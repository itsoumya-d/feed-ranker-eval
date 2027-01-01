# Notes: verify_output

This crate scores a feed ranker output payload from 0 to 100 against the five rubric checks without any external runtime dependencies.

## Design decisions

1. **Custom `FieldValue` enum instead of `serde_json`:** Keeps `src/lib.rs` pure Rust stdlib with zero external dependencies while still representing nested JSON payloads, lists, strings, integers, floats, and booleans faithfully.
2. **Separate strict vs. permissive float parsing:** `metrics_range` and `item_scores_range` reject strings and booleans to match Python's `isinstance(v, str)` guard, while `ranking_quality` accepts finite numeric strings just like Python's `_is_finite_float`.
3. **Checked `i64` score accumulation and `#![forbid(unsafe_code)]`:** Weight totals use `checked_add` and return `VerifyError::ScoreOverflow` instead of wrapping silently, with zero `unwrap`, `expect`, or `panic` calls.

## Interviewer questions

1. Q: Why did you distinguish booleans from numbers inside `parse_finite_float`?
   A: In Python, `bool` subclasses `int`, so `verify_repair.py` explicitly rejects `True` and `False`. Mirroring that check in Rust prevents boolean fields from passing numeric range or quality gates.
2. Q: How do you guarantee parity with Python's diagnostic strings?
   A: Helper functions format failed field lists with single quotes and booleans as `True`/`False`, and `tests/parity.rs` compares every check field against fixtures generated directly by Python.
3. Q: What happens if a caller passes a non-object payload or an unexpected type?
   A: Non-map top-level payloads return `Err(VerifyError::InvalidPayload)`, while wrong inner field types record failed check entries rather than panicking.
