from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_PACK = Path(__file__).resolve().parent.parent / "packs" / "social_feed" / "rules.json"


@dataclass(frozen=True)
class SurfacePack:
    surface: str
    w_ctr: float
    w_cvr: float
    w_retention: float
    w_monetization: float
    diversity_penalty: float
    max_per_category: int
    cold_start_prior_strength: float
    cold_start_prior_ctr: float
    budget_ms: float


@dataclass(frozen=True)
class FeedCandidate:
    item_id: str
    category: str
    creator_id: str
    user_embedding: tuple[float, ...]
    item_embedding: tuple[float, ...]
    clicks: int
    impressions: int
    cvr: float
    retention_utility: float
    monetization_value: float

    def validate(self) -> None:
        if not self.item_id.strip() or not self.category.strip() or not self.creator_id.strip():
            raise ValueError("Candidate item_id, category, and creator_id must be non-empty.")
        if not self.user_embedding or len(self.user_embedding) != len(self.item_embedding):
            raise ValueError(f"Embedding mismatch on candidate {self.item_id}.")
        if self.clicks < 0 or self.impressions < 0 or self.clicks > self.impressions:
            raise ValueError(f"Invalid engagement counts on candidate {self.item_id}.")
        for name, val in (("cvr", self.cvr), ("retention_utility", self.retention_utility), ("monetization_value", self.monetization_value)):
            if not (0.0 <= val <= 1.0) or math.isnan(val):
                raise ValueError(f"Candidate {self.item_id} {name} must be in [0, 1].")


@dataclass(frozen=True)
class RankedItem:
    item_id: str
    category: str
    smoothed_ctr: float
    base_utility: float
    final_score: float
    is_cold_start: bool


@dataclass(frozen=True)
class RankResult:
    items: tuple[RankedItem, ...]
    ild_at_k: float
    cold_start_recall_at_k: float
    mou_at_k: float
    elapsed_ms: float


def load_surface_pack(path: str | Path) -> SurfacePack:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not str(raw.get("surface", "")).strip():
        raise ValueError("Invalid surface pack: missing surface name.")
    pack = SurfacePack(
        surface=str(raw["surface"]).strip(),
        w_ctr=float(raw["w_ctr"]),
        w_cvr=float(raw["w_cvr"]),
        w_retention=float(raw["w_retention"]),
        w_monetization=float(raw["w_monetization"]),
        diversity_penalty=float(raw["diversity_penalty"]),
        max_per_category=int(raw["max_per_category"]),
        cold_start_prior_strength=float(raw["cold_start_prior_strength"]),
        cold_start_prior_ctr=float(raw["cold_start_prior_ctr"]),
        budget_ms=float(raw["budget_ms"]),
    )
    if any(w < 0.0 for w in (pack.w_ctr, pack.w_cvr, pack.w_retention, pack.w_monetization)) or (
        pack.w_ctr + pack.w_cvr + pack.w_retention + pack.w_monetization <= 0.0
    ):
        raise ValueError("Objective weights must be non-negative and sum above zero.")
    if pack.diversity_penalty < 0.0 or pack.max_per_category < 1 or pack.cold_start_prior_strength <= 0.0:
        raise ValueError("Invalid diversity or empirical-Bayes parameters.")
    if not (0.0 <= pack.cold_start_prior_ctr <= 1.0) or pack.budget_ms <= 0.0:
        raise ValueError("Prior CTR must be in [0, 1] and budget_ms > 0.")
    return pack


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))


def recall_and_smooth_ctr(candidate: FeedCandidate, pack: SurfacePack) -> float:
    candidate.validate()
    sim_prob = (_cosine(candidate.user_embedding, candidate.item_embedding) + 1.0) * 0.5
    prior = 0.65 * pack.cold_start_prior_ctr + 0.35 * sim_prob
    return (candidate.clicks + pack.cold_start_prior_strength * prior) / (
        candidate.impressions + pack.cold_start_prior_strength
    )


def rank_feed(candidates: Sequence[FeedCandidate], pack: SurfacePack, top_k: int = 5) -> RankResult:
    if top_k <= 0 or not candidates:
        return RankResult(items=(), ild_at_k=0.0, cold_start_recall_at_k=0.0, mou_at_k=0.0, elapsed_ms=0.0)
    t0 = time.perf_counter()
    scored = []
    seen_ids: set[str] = set()
    for c in candidates:
        if c.item_id in seen_ids:
            raise ValueError(f"Duplicate candidate item_id: {c.item_id}")
        seen_ids.add(c.item_id)
        ctr = recall_and_smooth_ctr(c, pack)
        util = pack.w_ctr * ctr + pack.w_cvr * c.cvr + pack.w_retention * c.retention_utility + pack.w_monetization * c.monetization_value
        scored.append((c, ctr, util))

    remaining = list(scored)
    chosen: list[tuple[FeedCandidate, RankedItem]] = []
    cat_counts: dict[str, int] = {}
    k = min(top_k, len(scored))
    while len(chosen) < k and remaining:
        if (time.perf_counter() - t0) * 1000.0 > pack.budget_ms:
            raise TimeoutError(f"Ranking exceeded latency budget of {pack.budget_ms} ms.")
        eligible = [row for row in remaining if cat_counts.get(row[0].category, 0) < pack.max_per_category]
        pool = eligible or remaining
        best_row, best_score = max(
            ((r, r[2] - (pack.diversity_penalty * max((1.0 if r[0].category == ch[0].category else max(0.0, _cosine(r[0].item_embedding, ch[0].item_embedding))) for ch in chosen) if chosen else 0.0)) for r in pool),
            key=lambda pair: (pair[1], pair[0][2], pair[0][0].item_id),
        )
        c, ctr, util = best_row
        chosen.append((c, RankedItem(c.item_id, c.category, round(ctr, 4), round(util, 4), round(best_score, 4), c.impressions == 0)))
        cat_counts[c.category] = cat_counts.get(c.category, 0) + 1
        remaining.remove(best_row)

    items = tuple(ri for _, ri in chosen)
    pairs = [(chosen[i][0], chosen[j][0]) for i in range(len(chosen)) for j in range(i + 1, len(chosen))]
    ild = sum(1.0 if a.category != b.category else 0.0 for a, b in pairs) / len(pairs) if pairs else 1.0
    total_cold = sum(1 for c in candidates if c.impressions == 0)
    cold_hits = sum(1 for ri in items if ri.is_cold_start)
    mou = sum(ri.base_utility for ri in items) / len(items)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RankResult(items, round(ild, 4), round((cold_hits / total_cold) if total_cold else 1.0, 4), round(mou, 4), round(elapsed_ms, 3))


def evaluate_suite(pack_path: str | Path = DEFAULT_PACK) -> dict[str, float | int]:
    pack = load_surface_pack(pack_path)
    fixtures = [
        FeedCandidate("bait-1", "gossip", "c1", (1.0, 0.0), (0.2, 0.8), 90, 1000, 0.01, 0.12, 0.10),
        FeedCandidate("bait-2", "gossip", "c2", (1.0, 0.0), (0.2, 0.8), 85, 1000, 0.01, 0.14, 0.12),
        FeedCandidate("bait-3", "gossip", "c3", (1.0, 0.0), (0.2, 0.8), 80, 1000, 0.01, 0.15, 0.11),
        FeedCandidate("ret-1", "tech", "c4", (1.0, 0.0), (0.95, 0.05), 35, 500, 0.09, 0.92, 0.45),
        FeedCandidate("ret-2", "finance", "c5", (1.0, 0.0), (0.90, 0.10), 28, 400, 0.12, 0.88, 0.62),
        FeedCandidate("cold-1", "science", "c6", (1.0, 0.0), (0.99, 0.01), 0, 0, 0.11, 0.90, 0.55),
        FeedCandidate("cold-2", "design", "c7", (1.0, 0.0), (0.94, 0.06), 0, 0, 0.10, 0.86, 0.50),
    ]
    naive = sorted(fixtures, key=lambda c: (c.clicks / c.impressions) if c.impressions else 0.0, reverse=True)[:4]
    naive_ild = sum(1.0 if naive[i].category != naive[j].category else 0.0 for i in range(4) for j in range(i + 1, 4)) / 6.0
    naive_cold = sum(1 for c in naive if c.impressions == 0) / 2.0
    ranked = rank_feed(fixtures, pack, top_k=4)
    baseline_gates = int(naive_ild >= 0.7) + int(naive_cold >= 0.5)
    ranked_gates = int(ranked.ild_at_k >= 0.7) + int(ranked.cold_start_recall_at_k >= 0.5)
    return {
        "baseline_gates": baseline_gates,
        "ranked_gates": ranked_gates,
        "baseline_ild": round(naive_ild, 4),
        "ranked_ild": ranked.ild_at_k,
        "baseline_cold_recall": round(naive_cold, 4),
        "ranked_cold_recall": ranked.cold_start_recall_at_k,
        "ranked_mou": ranked.mou_at_k,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_suite(), indent=2))
