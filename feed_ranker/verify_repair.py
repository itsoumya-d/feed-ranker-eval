"""Verify-and-repair loop for feed-ranker-eval output payloads with JSONL ledger."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubric.json"
REQUIRED_KEYS = ("items", "ild_at_k", "cold_start_recall_at_k", "mou_at_k", "elapsed_ms")
UNIT_METRIC_KEYS = ("ild_at_k", "cold_start_recall_at_k", "mou_at_k")
ITEM_SCORE_KEYS = ("smoothed_ctr", "base_utility", "final_score")


@dataclass(frozen=True)
class CheckResult:
    name: str
    weight: int
    passed: bool
    mechanical: bool
    details: str


@dataclass(frozen=True)
class VerifyReport:
    score: int
    threshold: int
    passed: bool
    checks: Tuple[CheckResult, ...]


@dataclass(frozen=True)
class RepairReport:
    initial_score: int
    final_score: int
    threshold: int
    passed: bool
    rounds: int
    repaired_fields: Tuple[str, ...]
    human_items: Tuple[str, ...]
    repaired_output: Dict[str, Any]
    ledger_path: Optional[str]


def load_rubric(path: Optional[str | Path] = None) -> Dict[str, Any]:
    p = Path(path) if path else DEFAULT_RUBRIC_PATH
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("checks"), list):
        raise ValueError(f"Invalid rubric JSON at {p}.")
    return raw


def _is_finite_float(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _clamp01(val: float) -> float:
    return round(max(0.0, min(1.0, val)), 4)


def verify_output(
    payload: Dict[str, Any],
    rubric_path: Optional[str | Path] = None,
) -> VerifyReport:
    """Score a feed ranker output dict from 0 to 100 against rubric.json."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict.")
    rubric = load_rubric(rubric_path)
    threshold = int(rubric.get("passing_threshold", 80))
    checks: List[CheckResult] = []
    score = 0

    for spec in rubric["checks"]:
        name = str(spec["name"])
        weight = int(spec["weight"])
        mechanical = bool(spec.get("mechanical", False))
        passed = False
        details = ""

        if name == "required_fields":
            missing = [k for k in REQUIRED_KEYS if k not in payload]
            passed = not missing and isinstance(payload.get("items"), list)
            details = "ok" if passed else f"missing={missing}"
        elif name == "category_format":
            items = payload.get("items")
            bad = []
            if isinstance(items, list):
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        bad.append(f"item[{idx}]")
                        continue
                    iid = item.get("item_id")
                    cat = item.get("category")
                    if not isinstance(iid, str) or not iid.strip() or iid != iid.strip():
                        bad.append(f"item[{idx}].item_id")
                    if not isinstance(cat, str) or not cat.strip() or cat != cat.strip().lower():
                        bad.append(f"item[{idx}].category")
            else:
                bad.append("items")
            passed = not bad
            details = "ok" if passed else f"bad_format={bad}"
        elif name == "metrics_range":
            bad = []
            for k in UNIT_METRIC_KEYS:
                v = payload.get(k)
                if not _is_finite_float(v) or not (0.0 <= float(v) <= 1.0) or isinstance(v, str):
                    bad.append(k)
            el = payload.get("elapsed_ms")
            if not _is_finite_float(el) or float(el) < 0.0 or isinstance(el, str):
                bad.append("elapsed_ms")
            passed = not bad
            details = "ok" if passed else f"out_of_range={bad}"
        elif name == "item_scores_range":
            items = payload.get("items")
            bad = []
            if isinstance(items, list):
                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        bad.append(f"item[{idx}]")
                        continue
                    for k in ITEM_SCORE_KEYS:
                        v = item.get(k)
                        if (
                            not _is_finite_float(v)
                            or not (0.0 <= float(v) <= 1.0)
                            or isinstance(v, str)
                        ):
                            bad.append(f"item[{idx}].{k}")
            else:
                bad.append("items")
            passed = not bad
            details = "ok" if passed else f"out_of_range={bad}"
        elif name == "ranking_quality":
            min_ild = float(spec.get("min_ild", 0.7))
            min_cs = float(spec.get("min_cold_start_recall", 0.5))
            items = payload.get("items")
            ild = payload.get("ild_at_k")
            cs = payload.get("cold_start_recall_at_k")
            non_empty = isinstance(items, list) and len(items) > 0
            ild_ok = _is_finite_float(ild) and float(ild) >= min_ild
            cs_ok = _is_finite_float(cs) and float(cs) >= min_cs
            passed = non_empty and ild_ok and cs_ok
            details = (
                "ok"
                if passed
                else f"non_empty={non_empty}, ild>={min_ild}={ild_ok}, cs>={min_cs}={cs_ok}"
            )
        else:
            details = f"unknown_check={name}"

        if passed:
            score += weight
        checks.append(CheckResult(name, weight, passed, mechanical, details))

    return VerifyReport(score=score, threshold=threshold, passed=score >= threshold, checks=tuple(checks))


def _repair_once(data: Dict[str, Any]) -> List[str]:
    fixed: List[str] = []
    if "items" not in data or not isinstance(data["items"], list):
        data["items"] = []
        fixed.append("items")
    for k in UNIT_METRIC_KEYS:
        if k not in data:
            data[k] = 0.0
            fixed.append(k)
        elif _is_finite_float(data[k]):
            orig = data[k]
            clamped = _clamp01(float(orig))
            if isinstance(orig, str) or float(orig) != clamped:
                data[k] = clamped
                fixed.append(k)
    if "elapsed_ms" not in data:
        data["elapsed_ms"] = 0.0
        fixed.append("elapsed_ms")
    elif _is_finite_float(data["elapsed_ms"]):
        orig_el = data["elapsed_ms"]
        clamped_el = round(max(0.0, float(orig_el)), 4)
        if isinstance(orig_el, str) or float(orig_el) != clamped_el:
            data["elapsed_ms"] = clamped_el
            fixed.append("elapsed_ms")

    for idx, item in enumerate(data["items"]):
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("item_id"), str):
            norm_id = item["item_id"].strip()
            if norm_id != item["item_id"]:
                item["item_id"] = norm_id
                fixed.append(f"items[{idx}].item_id")
        if isinstance(item.get("category"), str):
            norm_cat = item["category"].strip().lower()
            if norm_cat != item["category"]:
                item["category"] = norm_cat
                fixed.append(f"items[{idx}].category")
        for k in ITEM_SCORE_KEYS:
            if k in item and _is_finite_float(item[k]):
                orig_v = item[k]
                clamped_v = _clamp01(float(orig_v))
                if isinstance(orig_v, str) or float(orig_v) != clamped_v:
                    item[k] = clamped_v
                    fixed.append(f"items[{idx}].{k}")
    return fixed


def repair_output(
    payload: Dict[str, Any],
    ledger_path: Optional[str | Path] = None,
    rubric_path: Optional[str | Path] = None,
    max_rounds: int = 3,
) -> RepairReport:
    """Apply mechanical repairs up to max_rounds, logging every round to a JSONL ledger."""
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1.")
    data = copy.deepcopy(payload)
    initial = verify_output(data, rubric_path=rubric_path)
    all_repaired: List[str] = []
    ledger_lines: List[Dict[str, Any]] = []
    rounds_run = 0
    current = initial

    for r in range(1, max_rounds + 1):
        if current.passed and all(c.passed for c in current.checks if c.mechanical):
            break
        rounds_run = r
        changed = _repair_once(data)
        all_repaired.extend(changed)
        current = verify_output(data, rubric_path=rubric_path)
        ledger_lines.append(
            {
                "round": r,
                "score": current.score,
                "passed": current.passed,
                "repaired_fields": changed,
                "failed_non_mechanical": [
                    c.name for c in current.checks if not c.passed and not c.mechanical
                ],
            }
        )
        if not changed:
            break

    human_items = tuple(
        f"{c.name}: {c.details}" for c in current.checks if not c.passed and not c.mechanical
    )
    lpath_str: Optional[str] = None
    if ledger_path is not None and ledger_lines:
        lp = Path(ledger_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("a", encoding="utf-8") as fh:
            for row in ledger_lines:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        lpath_str = str(lp)

    return RepairReport(
        initial_score=initial.score,
        final_score=current.score,
        threshold=current.threshold,
        passed=current.passed,
        rounds=rounds_run,
        repaired_fields=tuple(dict.fromkeys(all_repaired)),
        human_items=human_items,
        repaired_output=data,
        ledger_path=lpath_str,
    )
