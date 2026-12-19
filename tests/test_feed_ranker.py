from __future__ import annotations

import json
import pytest

from feed_ranker import (
    FeedCandidate,
    SurfacePack,
    evaluate_suite,
    load_surface_pack,
    rank_feed,
    recall_and_smooth_ctr,
)
from feed_ranker.ranker import DEFAULT_PACK


def _cand(iid: str, cat: str, clicks: int = 0, imp: int = 0, vec: tuple[float, float] = (1.0, 0.0), ret: float = 0.8) -> FeedCandidate:
    return FeedCandidate(iid, cat, f"creator-{iid}", (1.0, 0.0), vec, clicks, imp, 0.1, ret, 0.5)


def test_normal_multi_objective_rerank_lifts_diversity_and_cold_start() -> None:
    pack = load_surface_pack(DEFAULT_PACK)
    out = rank_feed([_cand("a", "gossip", 90, 1000, (0.1, 0.9), 0.1), _cand("b", "tech", 20, 400, (0.9, 0.1), 0.9), _cand("c", "science", 0, 0, (0.95, 0.05), 0.9)], pack, top_k=3)
    assert [i.item_id for i in out.items] != ["a", "a", "a"]
    assert out.ild_at_k == 1.0
    assert out.cold_start_recall_at_k == 1.0


def test_empty_candidates_and_zero_top_k_return_empty_result() -> None:
    pack = load_surface_pack(DEFAULT_PACK)
    empty = rank_feed([], pack, top_k=5)
    zero_k = rank_feed([_cand("x", "tech", 5, 50)], pack, top_k=0)
    assert empty.items == () and empty.mou_at_k == 0.0
    assert zero_k.items == () and zero_k.ild_at_k == 0.0


def test_malformed_candidate_or_duplicate_id_raises_value_error() -> None:
    pack = load_surface_pack(DEFAULT_PACK)
    with pytest.raises(ValueError):
        rank_feed([_cand("", "tech")], pack)
    with pytest.raises(ValueError):
        rank_feed([_cand("dup", "tech", 10, 5), _cand("dup", "news", 1, 5)], pack)


def test_cold_start_boundary_and_latency_budget_enforcement() -> None:
    pack = load_surface_pack(DEFAULT_PACK)
    cold = _cand("cold", "tech", clicks=0, imp=0, vec=(1.0, 0.0))
    ctr = recall_and_smooth_ctr(cold, pack)
    assert 0.0 < ctr < 1.0
    tight = SurfacePack("t", 0.3, 0.2, 0.3, 0.2, 0.2, 1, 20.0, 0.05, budget_ms=1e-9)
    with pytest.raises(TimeoutError):
        rank_feed([_cand(f"id-{i}", f"cat-{i}", i, 100) for i in range(40)], tight, top_k=20)


def test_missing_or_corrupt_pack_dependency_fails_clearly(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_surface_pack(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"surface": "s", "w_ctr": 0, "w_cvr": 0, "w_retention": 0, "w_monetization": 0, "diversity_penalty": 0.1, "max_per_category": 1, "cold_start_prior_strength": 10, "cold_start_prior_ctr": 0.05, "budget_ms": 10}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_surface_pack(bad)


def test_property_unique_ids_category_spread_and_eval_uplift() -> None:
    report = evaluate_suite(DEFAULT_PACK)
    assert report["baseline_gates"] < report["ranked_gates"]
    assert report["ranked_ild"] >= 0.95
    assert report["ranked_cold_recall"] == 1.0
    pack = load_surface_pack(DEFAULT_PACK)
    out = rank_feed([_cand(f"c{i}", f"cat{i % 3}", i, 100) for i in range(9)], pack, top_k=3)
    assert len({i.item_id for i in out.items}) == 3
