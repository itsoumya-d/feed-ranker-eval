"""Runs the original `verify_output` of this repo and writes fixtures/verify_output.json.

The Rust core in rust/verify_output must give the same answer for every case.
"""

import dataclasses
import enum
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from feed_ranker.verify_repair import verify_output  # noqa: E402

# Each case: ("short_name", [first argument, second argument, ...]).
CASES = [
    ("valid_full_pass", [{
        "items": [
            {"item_id": "post-1", "category": "tech", "smoothed_ctr": 0.12, "base_utility": 0.88, "final_score": 0.84},
            {"item_id": "post-2", "category": "science", "smoothed_ctr": 0.09, "base_utility": 0.81, "final_score": 0.78},
        ],
        "ild_at_k": 1.0,
        "cold_start_recall_at_k": 1.0,
        "mou_at_k": 0.845,
        "elapsed_ms": 0.42,
    }]),
    ("exact_threshold_80", [{
        "items": [
            {"item_id": "p-1", "category": "news", "smoothed_ctr": 0.1, "base_utility": 0.5, "final_score": 0.45},
        ],
        "ild_at_k": 0.7,
        "cold_start_recall_at_k": 0.5,
        "mou_at_k": 0.5,
        "elapsed_ms": 1.5,
    }]),
    ("low_quality_70", [{
        "items": [
            {"item_id": "bait-1", "category": "gossip", "smoothed_ctr": 0.09, "base_utility": 0.12, "final_score": 0.12},
        ],
        "ild_at_k": 0.2,
        "cold_start_recall_at_k": 0.0,
        "mou_at_k": 0.12,
        "elapsed_ms": 0.25,
    }]),
    ("bad_category_case", [{
        "items": [
            {"item_id": "  post-9  ", "category": "  TECH  ", "smoothed_ctr": 0.2, "base_utility": 0.7, "final_score": 0.65},
        ],
        "ild_at_k": 0.9,
        "cold_start_recall_at_k": 0.6,
        "mou_at_k": 0.7,
        "elapsed_ms": 0.1,
    }]),
    ("string_metric_score", [{
        "items": [
            {"item_id": "a1", "category": "finance", "smoothed_ctr": "0.35", "base_utility": 0.8, "final_score": 0.75},
        ],
        "ild_at_k": "0.85",
        "cold_start_recall_at_k": "0.75",
        "mou_at_k": 0.8,
        "elapsed_ms": 0.3,
    }]),
    ("missing_elapsed_ms", [{
        "items": [
            {"item_id": "a2", "category": "design", "smoothed_ctr": 0.15, "base_utility": 0.65, "final_score": 0.6},
        ],
        "ild_at_k": 0.8,
        "cold_start_recall_at_k": 0.5,
        "mou_at_k": 0.65,
    }]),
    ("empty_payload", [{}]),
    ("zero_items_list", [{
        "items": [],
        "ild_at_k": 0.0,
        "cold_start_recall_at_k": 0.0,
        "mou_at_k": 0.0,
        "elapsed_ms": 0.0,
    }]),
    ("limit_boundary_scores", [{
        "items": [
            {"item_id": "edge", "category": "ai", "smoothed_ctr": 0.0, "base_utility": 1.0, "final_score": 0.0},
        ],
        "ild_at_k": 0.6999,
        "cold_start_recall_at_k": 0.4999,
        "mou_at_k": 1.0,
        "elapsed_ms": 0.0,
    }]),
    ("negative_elapsed_and_score", [{
        "items": [
            {"item_id": "neg-1", "category": "ops", "smoothed_ctr": 0.1, "base_utility": 1.25, "final_score": -0.05},
        ],
        "ild_at_k": 1.0,
        "cold_start_recall_at_k": 1.0,
        "mou_at_k": 1.4,
        "elapsed_ms": -1.2,
    }]),
    ("unicode_item_fields", [{
        "items": [
            {"item_id": "記事-01", "category": "café", "smoothed_ctr": 0.25, "base_utility": 0.8, "final_score": 0.72},
        ],
        "ild_at_k": 0.9,
        "cold_start_recall_at_k": 0.8,
        "mou_at_k": 0.8,
        "elapsed_ms": 0.5,
    }]),
    ("invalid_bool_and_non_dict", ["not-a-dict"]),
    ("invalid_bool_metrics", [{
        "items": [
            {"item_id": "b-1", "category": "tech", "smoothed_ctr": True, "base_utility": 0.5, "final_score": 0.5},
        ],
        "ild_at_k": True,
        "cold_start_recall_at_k": False,
        "mou_at_k": 0.5,
        "elapsed_ms": False,
    }]),
]


def call(args):
    """Calls the original function with the arguments of one case."""
    return verify_output(*args)


def plain(value):
    """Turns a result into plain JSON data."""
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def main():
    cases = []
    for name, args in CASES:
        case = {"name": name, "args": plain(args)}
        try:
            case["expected"] = plain(call(args))
        except Exception as error:
            case["error"] = type(error).__name__
        cases.append(case)
    data = {"unit": "verify_output", "source": "feed_ranker/verify_repair.py:verify_output", "cases": cases}
    out = ROOT / "fixtures" / "verify_output.json"
    out.parent.mkdir(exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"{len(cases)} cases written to fixtures/verify_output.json")


if __name__ == "__main__":
    main()
