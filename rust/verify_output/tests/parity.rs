//! Parity: the crate must agree with the original `verify_output` on every case of `fixtures/verify_output.json`.
use serde_json::Value;

/// One case. `args` holds the arguments of the original function, in order.
/// An input that the crate refuses must give `Err`.
fn to_field_value(v: &Value) -> verify_output::FieldValue {
    match v {
        Value::Null => verify_output::FieldValue::Null,
        Value::Bool(b) => verify_output::FieldValue::Bool(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                verify_output::FieldValue::Int(i)
            } else {
                verify_output::FieldValue::Float(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(s) => verify_output::FieldValue::Str(s.clone()),
        Value::Array(arr) => {
            verify_output::FieldValue::List(arr.iter().map(to_field_value).collect())
        }
        Value::Object(map) => verify_output::FieldValue::Map(
            map.iter()
                .map(|(k, val)| (k.clone(), to_field_value(val)))
                .collect(),
        ),
    }
}

fn run_case(args: &[Value]) -> Result<Value, String> {
    let payload = to_field_value(args.first().ok_or("missing payload argument")?);
    let report = verify_output::verify_output(&payload).map_err(|e| e.to_string())?;
    let checks: Vec<Value> = report
        .checks
        .into_iter()
        .map(|c| {
            serde_json::json!({
                "name": c.name,
                "weight": c.weight,
                "passed": c.passed,
                "mechanical": c.mechanical,
                "details": c.details,
            })
        })
        .collect();
    Ok(serde_json::json!({
        "score": report.score,
        "threshold": report.threshold,
        "passed": report.passed,
        "checks": checks,
    }))
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() || y.is_f64() => {
            match (x.as_f64(), y.as_f64()) {
                (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0),
                _ => false,
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

#[test]
fn parity_with_the_original_on_every_case() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/verify_output.json"
    );
    let text = std::fs::read_to_string(path).expect("the fixtures file");
    let data: Value = serde_json::from_str(&text).expect("valid JSON");
    let cases = data["cases"].as_array().expect("a list of cases");
    assert!(cases.len() >= 10, "only {} cases", cases.len());
    for case in cases {
        let args = case["args"].as_array().expect("a list of arguments");
        match (run_case(args), case.get("expected")) {
            (Ok(got), Some(want)) => {
                assert!(same(&got, want), "{}: got {got}, want {want}", case["name"])
            }
            (Err(_), None) => {}
            (got, want) => panic!("{}: got {got:?}, want {want:?}", case["name"]),
        }
    }
}
