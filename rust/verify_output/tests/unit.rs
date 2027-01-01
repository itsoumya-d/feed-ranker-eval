use verify_output::*;

fn valid_item(id: &str, cat: &str, ctr: f64, util: f64, final_s: f64) -> FieldValue {
    FieldValue::Map(vec![
        ("item_id".to_string(), FieldValue::Str(id.to_string())),
        ("category".to_string(), FieldValue::Str(cat.to_string())),
        ("smoothed_ctr".to_string(), FieldValue::Float(ctr)),
        ("base_utility".to_string(), FieldValue::Float(util)),
        ("final_score".to_string(), FieldValue::Float(final_s)),
    ])
}

#[test]
fn valid_payload_scores_100_and_passes() {
    let payload = FieldValue::Map(vec![
        (
            "items".to_string(),
            FieldValue::List(vec![valid_item("post-1", "tech", 0.12, 0.88, 0.84)]),
        ),
        ("ild_at_k".to_string(), FieldValue::Float(0.9)),
        (
            "cold_start_recall_at_k".to_string(),
            FieldValue::Float(0.75),
        ),
        ("mou_at_k".to_string(), FieldValue::Float(0.88)),
        ("elapsed_ms".to_string(), FieldValue::Float(0.35)),
    ]);
    let report = verify_output(&payload);
    assert_eq!(report.map(|r| (r.score, r.passed)), Ok((100, true)));
}

#[test]
fn empty_payload_scores_zero_and_fails() {
    let payload = FieldValue::Map(Vec::new());
    let report = verify_output(&payload);
    assert_eq!(report.map(|r| (r.score, r.passed)), Ok((0, false)));
}

#[test]
fn invalid_non_map_payload_returns_error() {
    let payload = FieldValue::Str("not-a-dict".to_string());
    assert_eq!(verify_output(&payload), Err(VerifyError::InvalidPayload));
}

#[test]
fn negative_elapsed_and_out_of_range_scores_fail_range_checks() {
    let payload = FieldValue::Map(vec![
        (
            "items".to_string(),
            FieldValue::List(vec![valid_item("p-1", "ops", 0.1, 1.25, -0.05)]),
        ),
        ("ild_at_k".to_string(), FieldValue::Float(1.0)),
        ("cold_start_recall_at_k".to_string(), FieldValue::Float(1.0)),
        ("mou_at_k".to_string(), FieldValue::Float(1.4)),
        ("elapsed_ms".to_string(), FieldValue::Float(-1.0)),
    ]);
    let report = verify_output(&payload);
    assert_eq!(report.map(|r| (r.score, r.passed)), Ok((65, false)));
}

#[test]
fn limit_ranking_quality_boundaries_pass_at_exact_minima() {
    let payload = FieldValue::Map(vec![
        (
            "items".to_string(),
            FieldValue::List(vec![valid_item("p-2", "news", 0.0, 1.0, 0.0)]),
        ),
        ("ild_at_k".to_string(), FieldValue::Float(0.7)),
        ("cold_start_recall_at_k".to_string(), FieldValue::Float(0.5)),
        ("mou_at_k".to_string(), FieldValue::Float(0.5)),
        ("elapsed_ms".to_string(), FieldValue::Float(0.0)),
    ]);
    let report = verify_output(&payload);
    assert_eq!(report.map(|r| (r.score, r.passed)), Ok((100, true)));
}

#[test]
fn unicode_lowercase_category_and_trimmed_id_pass() {
    let payload = FieldValue::Map(vec![
        (
            "items".to_string(),
            FieldValue::List(vec![valid_item("記事-01", "café", 0.2, 0.7, 0.65)]),
        ),
        ("ild_at_k".to_string(), FieldValue::Float(0.8)),
        ("cold_start_recall_at_k".to_string(), FieldValue::Float(0.6)),
        ("mou_at_k".to_string(), FieldValue::Float(0.7)),
        ("elapsed_ms".to_string(), FieldValue::Float(0.2)),
    ]);
    let report = verify_output(&payload);
    assert_eq!(report.map(|r| (r.score, r.passed)), Ok((100, true)));
}

#[test]
fn zero_items_list_fails_only_ranking_quality() {
    let payload = FieldValue::Map(vec![
        ("items".to_string(), FieldValue::List(Vec::new())),
        ("ild_at_k".to_string(), FieldValue::Float(0.0)),
        ("cold_start_recall_at_k".to_string(), FieldValue::Float(0.0)),
        ("mou_at_k".to_string(), FieldValue::Float(0.0)),
        ("elapsed_ms".to_string(), FieldValue::Float(0.0)),
    ]);
    let report = verify_output(&payload);
    assert_eq!(report.map(|r| (r.score, r.passed)), Ok((70, false)));
}
