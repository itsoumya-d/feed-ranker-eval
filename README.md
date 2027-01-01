# feed-ranker-eval

Multi-objective feed recall, empirical Bayes cold-start smoothing, and MMR diversity re-ranking with offline evaluation gates packaged as target surface rule packs.

## Problem

Greedy CTR-only rankers over-index on high-impression viral items, starve cold-start creators (`impressions == 0`), and collapse category diversity. `feed-ranker-eval` evaluates and enforces balanced **retention**, **CTR/CVR**, **monetization**, **cold-start recall**, and **intra-list diversity (ILD@k)** across versioned target surface packs.

## Measured Impact (Offline Baseline -> Multi-Objective Ranker)

Run one command locally:

```bash
python3 -m feed_ranker
```

| Metric (Top-4 Offline Suite) | Naive CTR Baseline | Multi-Objective MMR |
|---|---:|---:|
| Policy Gates Passed (`ILD >= 0.7`, `ColdStart >= 0.5`) | `0 / 2` | `2 / 2` |
| Intra-List Diversity (`ILD@4`) | `0.5000` | `1.0000` |
| Cold-Start Recall (`ColdStartRecall@4`) | `0.0000` | `1.0000` |

## Surface Packs

| Surface | Config Path | Primary Objectives | Source Reference |
|---|---|---|---|
| Social Feed | `packs/social_feed/rules.json` | Retention (`0.45`), CTR (`0.25`), MMR diversity (`0.22`) | `sources.lock.json` |
| Commerce Discovery | `packs/commerce_discovery/rules.json` | CVR (`0.40`), Monetization (`0.25`), CTR (`0.20`) | `sources.lock.json` |

## Verify-and-Repair Loop (`feed_ranker/verify_repair.py`, `rubric.json`)

`verify_output(payload)` scores feed-ranker outputs from `0` to `100` against `rubric.json` (passing threshold `80`). `repair_output(payload, ledger_path=...)` fixes only mechanical defects (missing defaults, whitespace/casing, numeric strings, out-of-range clamps) in up to 3 rounds, writing one JSONL entry per round. Non-mechanical quality failures (`ranking_quality`) are never fabricated and are surfaced in `human_items` for ML review.

| Check | Weight | Type | Rule |
|---|---:|---|---|
| `required_fields` | 20 | Mechanical | Contains `items`, `ild_at_k`, `cold_start_recall_at_k`, `mou_at_k`, `elapsed_ms` |
| `category_format` | 15 | Mechanical | Trimmed non-empty `item_id` and lowercase trimmed `category` |
| `metrics_range` | 20 | Mechanical | Aggregate metrics finite floats in `[0, 1]`, `elapsed_ms >= 0` |
| `item_scores_range` | 15 | Mechanical | Item `smoothed_ctr`, `base_utility`, `final_score` finite floats in `[0, 1]` |
| `ranking_quality` | 30 | Non-mechanical | Non-empty feed with `ild_at_k >= 0.7` and `cold_start_recall_at_k >= 0.5` |

**Measured before / after (broken mechanical fixture, `tests/test_verify_repair.py`):**
- Before (`verify_output`): **`30 / 100` (`passed=False`)** — missing `elapsed_ms`, `"  post-101  "`, `"  TECH  "`, `"0.35"`, `base_utility=1.25`, `final_score=-0.05`, `mou_at_k=1.4`.
- After (`repair_output`, 1 round): **`100 / 100` (`passed=True`)** — normalized strings, clamped ranges, defaulted `elapsed_ms=0.0`, JSONL ledger appended.
- Non-mechanical fixture (`ild_at_k=0.2`, `cold_start_recall_at_k=0.0`): **`70 / 100` (`passed=False`)** — untouched, reported in `human_items`.

## Quick Start & Tests

```bash
python3 -m pytest -v
python3 -m feed_ranker
```

## Limits (Not Covered Yet)

- Runs offline deterministic evaluation in pure Python 3 without distributed GPU embedding training or an online Redis/Kafka feature store.
- Online A/B traffic splitting and shadow logging are handled externally; objective weight pack promotions require human ML review.

## Native core (Rust)

`rust/verify_output` is the Rust version of `verify_output` in `feed_ranker/verify_repair.py`. It scores feed ranker output payloads from 0 to 100 across the five rubric checks using pure Rust standard library code and checked integer totals.

Why native: It runs without a Python or Node runtime, forbids unsafe code, and returns explicit errors instead of panicking or overflowing silently.

Run its tests: `cd rust && cargo test --all`

Parity: the Rust code and the original give the same answer on all 13 cases of `fixtures/verify_output.json`, which `scripts/native_fixtures.py` writes by running the original.
