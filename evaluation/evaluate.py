"""
Phase 9: offline evaluation of the recommendation pipeline.

Methodology
-----------
Train/test split — TEMPORAL, not random. Each student has an ordered
transcript (enrollment_date). For every student with at least
`min_finished_courses` PASSED finished enrollments, the most recent
~`test_fraction` of them become held-out test items. The cutoff is the
earliest held-out date; TRAIN keeps only enrollments dated strictly
before it (any status). This simulates "recommend the next courses given
everything known up to time T" and prevents leakage:

- held-out grades never enter the grade matrix or CF similarity
- held-out courses never enter market-basket transactions or rule mining
- engagement/activity is filtered to train enrollments only
- prerequisite checks use only courses passed BEFORE the cutoff
- student profile fields (major, level, interests) are static attributes,
  not derived from enrollments, so they carry no leakage

Relevance = the held-out course_ids (all are passing grades by
construction). Students below `min_finished_courses` are excluded from
ranking metrics — documented, not silent.

Metrics (per student, then averaged over students WITH relevant items):
- Precision@K  = |relevant ∩ topK| / K          (fixed-K denominator)
- Recall@K     = |relevant ∩ topK| / |relevant|
- F1@K         = harmonic mean
- MAP@K        = mean average precision, denominator min(|relevant|, K)
- NDCG@K       = DCG / IDCG with binary relevance, gain 1/log2(rank+1)

Coverage (K-independent):
- catalog_coverage        = |union of recommended course_ids| / N_COURSES
- recommendation_coverage = fraction of evaluated students with >= 1 rec
- avg_list_length         = mean recommendations per student
- ineligible_rate         = fraction of recommendations violating the
  prerequisite/attempted gate (must be 0; sanity check, not a feature)

Baselines compared on the SAME split and SAME legality gate:
collaborative_filtering, profile_matching, hybrid, association_rules
(the rule-mining signal alone, from the hybrid's rule index).
Apriori and FP-Growth are alternative miners of ONE signal — the hybrid
runs exactly one (config.HYBRID_RULE_MINER); runtime for both is measured
separately in runtimes() for the Phase 5 comparison story.
"""

from __future__ import annotations

import time
from math import ceil, log2
from typing import Any

import numpy as np
import pandas as pd

import config
from algorithms import (
    apriori,
    collaborative_filtering,
    fp_growth,
    hybrid_recommender,
    profile_matching,
)
from preprocessing import preprocess
from utils.helpers import build_prerequisite_map, eligible_course_ids

ALGORITHMS = (
    "collaborative_filtering",
    "profile_matching",
    "hybrid",
    "association_rules",
)


# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------


def temporal_train_test_split(
    enrollments: pd.DataFrame,
    test_fraction: float = config.EVAL_TEST_FRACTION,
    min_finished_courses: int = 5,
) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Split enrollments into train (before cutoff) and held-out relevance.

    Returns (train_enrollments, relevance) where relevance maps
    student_id -> set of held-out PASSED course_ids. Deterministic: no
    randomness, ties broken by course_id. Students with fewer than
    `min_finished_courses` passed courses are skipped (thin history cannot
    produce a meaningful temporal holdout).
    """
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    if min_finished_courses < 2:
        raise ValueError("min_finished_courses must be >= 2")

    df = enrollments.copy()
    df["completed"] = pd.to_numeric(df["completed"], errors="coerce").fillna(0).astype(int)
    passing = df[
        (df["completed"] == 1) & (df["grade"].isin(config.PASSING_GRADES))
    ].copy()

    held_out_indices: list[int] = []
    relevance: dict[str, set[str]] = {}
    cutoffs: dict[str, str] = {}

    for student_id, sub in passing.groupby("student_id"):
        ordered = sub.sort_values(
            ["enrollment_date", "course_id"], kind="mergesort"
        )
        n = len(ordered)
        if n < min_finished_courses:
            continue
        n_holdout = max(1, ceil(test_fraction * n))
        held = ordered.tail(n_holdout)
        held_out_indices.extend(held.index.tolist())
        relevance[student_id] = set(held["course_id"])
        cutoffs[student_id] = held["enrollment_date"].min()

    # Train = rows dated strictly before that student's cutoff. This drops
    # the held-out courses AND any later failures/in-progress attempts —
    # true "predict at time T" semantics. Students skipped by the split
    # keep all their rows in train.
    train_mask = pd.Series(True, index=df.index)
    dates = pd.to_datetime(df["enrollment_date"], errors="coerce")
    for student_id, cutoff in cutoffs.items():
        student_rows = df["student_id"] == student_id
        train_mask &= ~(student_rows & (dates >= pd.Timestamp(cutoff)))

    train = df[train_mask].reset_index(drop=True)
    return train, relevance


def build_train_frames(
    frames: dict[str, pd.DataFrame], train_enrollments: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Rebuild the four-table frames using train enrollments only.

    Activity rows are kept only for (student, course) pairs present in the
    train enrollments — held-out attempts contribute no engagement signal.
    """
    train_pairs = set(
        zip(train_enrollments["student_id"], train_enrollments["course_id"])
    )
    activity = frames["activity"]
    activity_mask = [
        (sid, cid) in train_pairs
        for sid, cid in zip(activity["student_id"], activity["course_id"])
    ]
    train_activity = activity.loc[activity_mask].reset_index(drop=True)
    return {
        "students": frames["students"],
        "courses": frames["courses"],
        "enrollments": train_enrollments,
        "activity": train_activity,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _dedupe_ranked(ranked: list[str]) -> list[str]:
    return list(dict.fromkeys(ranked))


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """|relevant ∩ topK| / K — fixed denominator, 0 when K slots unfilled."""
    if k <= 0:
        raise ValueError("k must be positive")
    ranked = _dedupe_ranked(ranked)
    hits = len(set(ranked[:k]) & relevant)
    return hits / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("relevant set must be non-empty")
    ranked = _dedupe_ranked(ranked)
    hits = len(set(ranked[:k]) & relevant)
    return hits / len(relevant)


def f1_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    p = precision_at_k(ranked, relevant, k)
    r = recall_at_k(ranked, relevant, k)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def map_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Mean Average Precision at K.

    AP = sum over relevant positions r<=K of P@r, divided by
    min(|relevant|, K) — the standard convention.
    """
    if not relevant:
        raise ValueError("relevant set must be non-empty")
    ranked = _dedupe_ranked(ranked)
    denom = min(len(relevant), k)
    hits = 0
    ap = 0.0
    for i, course_id in enumerate(ranked[:k], start=1):
        if course_id in relevant:
            hits += 1
            ap += hits / i
    return ap / denom


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """NDCG@K with binary relevance and gain 1/log2(rank+1)."""
    if not relevant:
        raise ValueError("relevant set must be non-empty")
    ranked = _dedupe_ranked(ranked)
    dcg = sum(
        1.0 / log2(i + 1)
        for i, course_id in enumerate(ranked[:k], start=1)
        if course_id in relevant
    )
    ideal = min(len(relevant), k)
    idcg = sum(1.0 / log2(i + 1) for i in range(1, ideal + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Recommendation runners -> per-student ranked lists
# ---------------------------------------------------------------------------


def _ranked_from_recommendations(recs: pd.DataFrame) -> dict[str, list[str]]:
    """Long recommendations df -> {student_id: [course_id by rank]}."""
    result: dict[str, list[str]] = {}
    if recs.empty:
        return result
    for student_id, group in recs.groupby("student_id"):
        ordered = group.sort_values(["rank", "course_id"], kind="mergesort")
        result[student_id] = ordered["course_id"].tolist()
    return result


def _legal_course_ids(
    courses: pd.DataFrame,
    prerequisite_map: dict[str, frozenset[str]],
    history: dict[str, set[str]],
) -> set[str]:
    eligible = set(eligible_course_ids(courses, prerequisite_map, history["passed"]))
    return eligible - history["attempted"]


def _association_ranked_lists(
    rule_index: dict,
    histories: dict[str, dict[str, set[str]]],
    courses: pd.DataFrame,
    prerequisite_map: dict[str, frozenset[str]],
    student_ids: list[str],
) -> dict[str, list[str]]:
    """Association-rules-only baseline: applicable rules -> ranked courses."""
    result: dict[str, list[str]] = {}
    for student_id in student_ids:
        history = histories.get(student_id, {"attempted": set(), "passed": set()})
        legal = _legal_course_ids(courses, prerequisite_map, history)
        if not legal:
            continue
        scores = hybrid_recommender.association_scores_for_student(
            history["passed"], rule_index
        )
        scored = [(cid, s) for cid, s in scores.items() if cid in legal]
        scored.sort(key=lambda item: (-item[1], item[0]))
        if scored:
            result[student_id] = [cid for cid, _ in scored]
    return result


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------


def evaluate_recommenders(
    frames: dict[str, pd.DataFrame],
    k_values: tuple[int, ...] = config.EVAL_K_VALUES,
    test_fraction: float = config.EVAL_TEST_FRACTION,
    min_finished_courses: int = 5,
    student_ids: list[str] | None = None,
    rule_miner: str | None = None,
) -> dict[str, Any]:
    """Run the full leakage-free evaluation on one temporal split.

    Returns {
        "metrics": per-algorithm per-K metric DataFrame,
        "per_student": per-student metric rows,
        "coverage": coverage summary DataFrame,
        "runtimes": per-stage timing DataFrame,
        "split_info": split statistics,
        "relevance": held-out relevance dict,
    }
    """
    preprocess._validate_frames(frames)
    _validate_k_values(k_values)

    # --- split (leakage-free) ---------------------------------------------
    train_enrollments, relevance = temporal_train_test_split(
        frames["enrollments"],
        test_fraction=test_fraction,
        min_finished_courses=min_finished_courses,
    )
    train_frames = build_train_frames(frames, train_enrollments)

    if student_ids is None:
        eval_ids = sorted(relevance)
    else:
        known = set(relevance)
        eval_ids = [sid for sid in student_ids if sid in known]
        missing = [sid for sid in student_ids if sid not in known]
        if missing:
            # Students skipped by the split have no relevance; warn via info.
            pass
    if not eval_ids:
        raise ValueError("No students qualify for evaluation after the split.")

    # --- run each algorithm on TRAIN frames only ---------------------------
    runtimes: list[dict] = []
    ranked_lists: dict[str, dict[str, list[str]]] = {}

    t0 = time.perf_counter()
    cf_result = collaborative_filtering.run_collaborative_filtering(
        train_frames, student_ids=eval_ids
    )
    runtimes.append({"stage": "collaborative_filtering", "seconds": time.perf_counter() - t0})
    ranked_lists["collaborative_filtering"] = _ranked_from_recommendations(
        cf_result["recommendations"]
    )

    t0 = time.perf_counter()
    pm_result = profile_matching.run_profile_matching(train_frames, student_ids=eval_ids)
    runtimes.append({"stage": "profile_matching", "seconds": time.perf_counter() - t0})
    ranked_lists["profile_matching"] = _ranked_from_recommendations(
        pm_result["recommendations"]
    )

    t0 = time.perf_counter()
    hyb_result = hybrid_recommender.run_hybrid_recommender(
        train_frames, student_ids=eval_ids, miner=rule_miner
    )
    runtimes.append({"stage": "hybrid", "seconds": time.perf_counter() - t0})
    ranked_lists["hybrid"] = _ranked_from_recommendations(
        hyb_result["recommendations"]
    )

    # Association-only baseline reuses the hybrid's already-mined rules.
    t0 = time.perf_counter()
    histories = preprocess.build_course_histories(train_enrollments)
    prereq_map = build_prerequisite_map(train_frames["courses"])
    ranked_lists["association_rules"] = _association_ranked_lists(
        hyb_result["association"]["rule_index"],
        histories,
        train_frames["courses"],
        prereq_map,
        eval_ids,
    )
    runtimes.append({"stage": "association_rules_lookup", "seconds": time.perf_counter() - t0})

    # --- metrics -----------------------------------------------------------
    per_student_rows: list[dict] = []
    for algorithm, lists in ranked_lists.items():
        for student_id in eval_ids:
            ranked = lists.get(student_id, [])
            rel = relevance[student_id]
            row = {
                "algorithm": algorithm,
                "student_id": student_id,
                "n_recommendations": len(ranked),
            }
            for k in k_values:
                row[f"precision@{k}"] = precision_at_k(ranked, rel, k)
                row[f"recall@{k}"] = recall_at_k(ranked, rel, k)
                row[f"f1@{k}"] = f1_at_k(ranked, rel, k)
                row[f"map@{k}"] = map_at_k(ranked, rel, k)
                row[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
            per_student_rows.append(row)

    per_student = pd.DataFrame(per_student_rows)

    metric_cols = [c for c in per_student.columns if "@" in c]
    metrics = (
        per_student.groupby("algorithm")[metric_cols].mean().reset_index()
    )
    metrics.insert(1, "n_students", len(eval_ids))

    # --- coverage ----------------------------------------------------------
    coverage_rows = []
    n_courses = len(train_frames["courses"])
    for algorithm, lists in ranked_lists.items():
        all_recommended = {cid for ranked in lists.values() for cid in ranked}
        has_recs = sum(1 for sid in eval_ids if lists.get(sid))
        lengths = [len(lists.get(sid, [])) for sid in eval_ids]
        coverage_rows.append(
            {
                "algorithm": algorithm,
                "catalog_coverage": len(all_recommended) / n_courses if n_courses else 0.0,
                "recommendation_coverage": has_recs / len(eval_ids),
                "avg_list_length": float(np.mean(lengths)) if lengths else 0.0,
                "ineligible_rate": _ineligible_rate(
                    lists, histories, prereq_map, eval_ids
                ),
            }
        )
    coverage = pd.DataFrame(coverage_rows)

    # --- mining runtimes for the Apriori vs FP-Growth comparison -----------
    transactions = preprocess.build_course_transactions(
        train_enrollments, train_frames["courses"]
    )
    for miner_name, miner_mod in (("apriori", apriori), ("fp_growth", fp_growth)):
        t0 = time.perf_counter()
        mined = miner_mod.find_frequent_itemsets(
            transactions, min_support=config.HYBRID_ASSOCIATION_MIN_SUPPORT
        )
        t_itemsets = time.perf_counter() - t0
        t0 = time.perf_counter()
        miner_mod.mine_association_rules(mined)
        runtimes.append(
            {
                "stage": f"{miner_name}_itemsets",
                "seconds": t_itemsets,
                "n_itemsets": len(mined),
            }
        )
        runtimes.append(
            {
                "stage": f"{miner_name}_rules",
                "seconds": time.perf_counter() - t0,
                "n_itemsets": len(mined),
            }
        )

    runtimes_df = pd.DataFrame(runtimes)

    return {
        "metrics": metrics,
        "per_student": per_student,
        "coverage": coverage,
        "runtimes": runtimes_df,
        "relevance": relevance,
        "split_info": {
            "n_students_evaluated": len(eval_ids),
            "n_students_skipped": int(
                frames["students"]["student_id"].nunique() - len(relevance)
            ),
            "n_train_enrollments": len(train_enrollments),
            "n_heldout_courses": int(sum(len(v) for v in relevance.values())),
            "test_fraction": test_fraction,
            "min_finished_courses": min_finished_courses,
        },
    }


def _validate_k_values(k_values: tuple[int, ...]) -> None:
    if not k_values or any(not isinstance(k, int) or k <= 0 for k in k_values):
        raise ValueError(f"k_values must be positive ints, got {k_values}")


def _ineligible_rate(
    ranked_lists: dict[str, list[str]],
    histories: dict[str, dict[str, set[str]]],
    prerequisite_map: dict[str, frozenset[str]],
    student_ids: list[str],
) -> float:
    """Fraction of recommended courses violating prereq/attempted rules."""
    total = 0
    violations = 0
    for student_id in student_ids:
        history = histories.get(student_id, {"attempted": set(), "passed": set()})
        for course_id in ranked_lists.get(student_id, []):
            total += 1
            if course_id in history["attempted"] or (
                prerequisite_map.get(course_id, frozenset()) - history["passed"]
            ):
                violations += 1
    return violations / total if total else 0.0


# ---------------------------------------------------------------------------
# CLI entry point — regenerates eval_*.csv consumed by the Evaluation page
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the full evaluation and write eval_metrics/eval_coverage/
    eval_runtimes CSVs to the project root."""
    from data_generation.generate_dataset import load_generated_dataset

    frames = load_generated_dataset()
    result = evaluate_recommenders(frames)

    out = config.PROJECT_ROOT
    result["metrics"].to_csv(out / "eval_metrics.csv", index=False)
    result["coverage"].to_csv(out / "eval_coverage.csv", index=False)
    result["runtimes"].to_csv(out / "eval_runtimes.csv", index=False)

    print("split:", result["split_info"])
    print(result["metrics"].to_string(index=False))
    print(result["coverage"].to_string(index=False))
    print(result["runtimes"].to_string(index=False))
    print("wrote eval_metrics.csv, eval_coverage.csv, eval_runtimes.csv")


if __name__ == "__main__":
    main()
