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

## Quick Start & Tests

```bash
python3 -m pytest -v
python3 -m feed_ranker
```

## Limits (Not Covered Yet)

- Runs offline deterministic evaluation in pure Python 3 without distributed GPU embedding training or an online Redis/Kafka feature store.
- Online A/B traffic splitting and shadow logging are handled externally; objective weight pack promotions require human ML review.
