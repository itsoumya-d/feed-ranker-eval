"""Tests for feed_ranker.verify_repair rubric scoring and mechanical repair loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from feed_ranker.verify_repair import load_rubric, repair_output, verify_output


def test_rubric_weights_sum_to_100() -> None:
    rubric = load_rubric()
    assert sum(int(c["weight"]) for c in rubric["checks"]) == 100
    assert rubric["passing_threshold"] == 80


def test_broken_mechanical_fixture_repairs_to_pass_and_writes_ledger(tmp_path: Path) -> None:
    broken = {
        "items": [
            {
                "item_id": "  post-101  ",
                "category": "  TECH  ",
                "smoothed_ctr": "0.35",
                "base_utility": 1.25,
                "final_score": -0.05,
            }
        ],
        "ild_at_k": "0.85",
        "cold_start_recall_at_k": 0.75,
        "mou_at_k": 1.4,
        # missing elapsed_ms
    }
    ledger = tmp_path / "repair_ledger.jsonl"
    before = verify_output(broken)
    assert before.passed is False
    assert before.score == 30  # only non-mechanical ranking_quality passes initially

    report = repair_output(broken, ledger_path=ledger)
    assert report.initial_score == 30
    assert report.final_score == 100
    assert report.passed is True
    assert report.rounds >= 1
    assert report.human_items == ()
    assert report.repaired_output["items"][0]["item_id"] == "post-101"
    assert report.repaired_output["items"][0]["category"] == "tech"
    assert report.repaired_output["items"][0]["base_utility"] == 1.0
    assert report.repaired_output["items"][0]["final_score"] == 0.0
    assert report.repaired_output["mou_at_k"] == 1.0
    assert report.repaired_output["elapsed_ms"] == 0.0

    lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == report.rounds
    assert lines[-1]["score"] == 100
    assert lines[-1]["passed"] is True


def test_non_mechanical_fault_reported_and_never_fabricated(tmp_path: Path) -> None:
    low_quality = {
        "items": [
            {
                "item_id": "p-1",
                "category": "news",
                "smoothed_ctr": 0.2,
                "base_utility": 0.3,
                "final_score": 0.25,
            }
        ],
        "ild_at_k": 0.2,
        "cold_start_recall_at_k": 0.0,
        "mou_at_k": 0.4,
        "elapsed_ms": 1.2,
    }
    ledger = tmp_path / "human_ledger.jsonl"
    report = repair_output(low_quality, ledger_path=ledger)
    assert report.passed is False
    assert report.final_score == 70
    assert report.repaired_fields == ()
    assert len(report.human_items) == 1
    assert "ranking_quality" in report.human_items[0]
    assert report.repaired_output["ild_at_k"] == 0.2
    assert report.repaired_output["cold_start_recall_at_k"] == 0.0


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        verify_output(["not-a-dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        repair_output({}, max_rounds=0)
