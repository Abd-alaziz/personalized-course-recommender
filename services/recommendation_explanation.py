"""
Explainable recommendations: structured, evidence-backed explanations.

For a (student, course) pair that appears in the hybrid output, builds a
dict describing WHY the course was recommended:

- hybrid score decomposition (each component's normalized score AND its
  weighted contribution to final_score, with renormalized weights when
  a signal is missing — same formula as hybrid_recommender.fuse)
- collaborative filtering: aggregate evidence only — number of similar
  students who took the course, mean similarity, shared-history size,
  weighted average grade. Neighbor student_ids are NEVER exposed.
- profile matching: the five component scores and weights from the
  existing profile_matching output (no recomputation, no conflicting score)
- association rules: the actual mined rules whose antecedent is satisfied
  by the student's passed courses and whose consequent contains the
  course — with support/confidence/lift, sorted by the same rule_score
  the hybrid engine uses
- eligibility: prerequisite confirmation from the shared gate

Everything is deterministic for identical inputs and read-only: no
mining is repeated (rules come from the cached engine bundle) and no
recommendation is recomputed (rows come from cached service calls).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

import config
from algorithms import collaborative_filtering, hybrid_recommender
from services import recommendation_service as svc
from utils import helpers, ui

ALGORITHM_LABELS = {
    "collaborative_filtering": "Collaborative filtering",
    "association_rules": "Association rules",
    "profile_matching": "Profile matching",
}

PROFILE_COMPONENT_LABELS = {
    "interest_match": "Interest alignment",
    "major_match": "Major alignment",
    "level_difficulty_fit": "Level–difficulty fit",
    "performance_fit": "Performance readiness",
    "engagement_fit": "Category engagement",
}

COMPONENT_NORM = {
    "collaborative_filtering": lambda row: row["cf_score"],
    "association_rules": lambda row: row["association_score"],
    "profile_matching": lambda row: row["profile_score"],
}


# ---------------------------------------------------------------------------
# Cached per-student evidence
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _applicable_rules(student_id: str) -> pd.DataFrame:
    """Mined rules whose antecedent ⊆ the student's PASSED courses.

    Computed once per student (~150k-row filter) and reused for every
    course explanation. Restricted to antecedent size ≤
    HYBRID_MAX_ANTECEDENT_SIZE because larger antecedents never
    contributed to the hybrid score.
    """
    bundle = svc.engine_bundle()
    rules = bundle["association"]["rules"]
    max_size = config.HYBRID_MAX_ANTECEDENT_SIZE
    empty = rules.iloc[0:0]
    if rules.empty:
        return empty
    passed = bundle["histories"].get(student_id, {}).get("passed", set())
    if not passed:
        return empty
    max_len = min(max_size, len(passed))
    mask = rules["antecedents"].map(
        lambda a: 0 < len(a) <= max_len and frozenset(a) <= passed
    )
    return rules[mask].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _cf_evidence(student_id: str, course_id: str) -> dict[str, Any]:
    """Aggregate CF evidence for one course — no neighbor identities."""
    bundle = svc.engine_bundle()
    neighbors = collaborative_filtering.find_similar_students(
        bundle["similarity_matrix"], student_id
    )
    if neighbors.empty:
        return {"n_neighbors": 0}
    grades = bundle["grade_matrix"].reindex(index=neighbors["student_id"])[course_id]
    rated = grades.notna()
    n = int(rated.sum())
    if n == 0:
        return {"n_neighbors": 0}
    rated_ids = grades.index[rated.to_numpy()]
    sims = neighbors.set_index("student_id")["similarity"].reindex(
        grades.index
    )
    # Weighted average grade points among neighbors who took the course —
    # identical formula to collaborative_filtering._score_candidates.
    weights = sims.fillna(0.0)
    weighted = (grades.fillna(0.0) * weights).sum() / weights[rated].sum()
    # Shared-history evidence: how many passed courses neighbors share.
    histories = bundle["histories"]
    my_passed = histories.get(student_id, {}).get("passed", set())
    shared = []
    for nid in rated_ids:
        shared.append(len(histories.get(nid, {}).get("passed", set()) & my_passed))
    return {
        "n_neighbors": n,
        "avg_similarity": float(sims[rated].mean()),
        "avg_shared_courses": float(pd.Series(shared).mean()) if shared else 0.0,
        "weighted_avg_grade": float(weighted),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _hybrid_components(row: pd.Series) -> dict[str, dict[str, Any]]:
    """Per-component normalized score + weighted contribution to final."""
    algos = ui.parse_algorithm_list(row["contributing_algorithms"])
    weights = config.HYBRID_WEIGHTS
    weight_sum = sum(weights[a] for a in algos)
    out: dict[str, dict[str, Any]] = {}
    for algo in config.HYBRID_WEIGHTS:
        present = algo in algos
        norm = float(COMPONENT_NORM[algo](row)) if present else 0.0
        contribution = (
            100.0 * weights[algo] * norm / weight_sum if present and weight_sum else 0.0
        )
        out[algo] = {
            "available": present,
            "normalized_score": norm,
            "weight": weights[algo],
            "weight_share": (weights[algo] / weight_sum) if present and weight_sum else 0.0,
            "contribution": contribution,
        }
    return out


def _profile_component_shares(profile_row: pd.Series | None) -> dict[str, float]:
    """Each profile component's share of the profile score (0–1)."""
    if profile_row is None:
        return {}
    weights = config.PROFILE_WEIGHTS
    values = {
        k: float(profile_row[k]) for k in weights if k in profile_row
    }
    total = sum(weights[k] * v for k, v in values.items())
    if total <= 0:
        return {k: 0.0 for k in values}
    return {k: weights[k] * v / total for k, v in values.items()}


def _rule_evidence(student_id: str, course_id: str, top_n: int = 3) -> list[dict[str, Any]]:
    """Real mined rules supporting this recommendation, best first."""
    rules = _applicable_rules(student_id)
    if rules.empty:
        return []
    mask = rules["consequents"].map(lambda s: course_id in s)
    candidates = rules[mask].copy()
    if candidates.empty:
        return []
    candidates["sort_score"] = [
        hybrid_recommender._rule_score(r.confidence, r.lift, r.support)
        for r in candidates.itertuples(index=False)
    ]
    candidates = candidates.sort_values(
        ["sort_score", "support"], ascending=[False, False]
    ).head(top_n)

    courses = svc.load_frames()["courses"].set_index("course_id")

    def names(ids) -> str:
        return " + ".join(
            f"{cid} {courses.loc[cid, 'course_name']}"
            if cid in courses.index else cid
            for cid in sorted(ids)
        )

    return [
        {
            "antecedent": names(r.antecedents),
            "consequent": names(r.consequents),
            "support": float(r.support),
            "confidence": float(r.confidence),
            "lift": float(r.lift),
            "rule_score": float(r.sort_score),
        }
        for r in candidates.itertuples(index=False)
    ]


def explain_recommendation(student_id: str, course_id: str) -> dict[str, Any]:
    """Structured explanation for one hybrid recommendation.

    Returns a dict; raises ValueError for unknown students. If the course
    is not in the student's current hybrid output, returns a dict with
    "recommended": False and the reason.
    """
    if student_id not in set(svc.student_ids()):
        raise ValueError(f"Unknown student_id: {student_id!r}")

    recs = svc.hybrid_recommendations(student_id)
    match = recs[recs["course_id"] == course_id]
    if match.empty:
        return {
            "student_id": student_id,
            "course_id": course_id,
            "recommended": False,
            "reason": "Course is not in the current hybrid recommendation list.",
        }
    row = match.iloc[0]

    bundle = svc.engine_bundle()
    frames = bundle["frames"]
    courses = frames["courses"].set_index("course_id")
    history = bundle["histories"].get(
        student_id, {"attempted": set(), "passed": set(), "finished": set()}
    )

    meta = courses.loc[course_id] if course_id in courses.index else None
    course_name = meta["course_name"] if meta is not None else course_id

    # --- component decomposition -------------------------------------------
    components = _hybrid_components(row)

    # --- CF evidence ---------------------------------------------------------
    cf_info = components["collaborative_filtering"]
    cf_evidence = _cf_evidence(student_id, course_id) if cf_info["available"] else {}

    # --- profile breakdown -----------------------------------------------------
    profile_recs = svc.profile_recommendations(student_id)
    prof_match = profile_recs[profile_recs["course_id"] == course_id]
    profile_row = prof_match.iloc[0] if not prof_match.empty else None
    breakdown = {}
    if profile_row is not None:
        shares = _profile_component_shares(profile_row)
        for key, label in PROFILE_COMPONENT_LABELS.items():
            breakdown[key] = {
                "label": label,
                "value": float(profile_row[key]),
                "weight": config.PROFILE_WEIGHTS[key],
                "share_of_profile_score": shares.get(key, 0.0),
            }

    # --- association rules ------------------------------------------------------
    assoc_info = components["association_rules"]
    rules = _rule_evidence(student_id, course_id) if assoc_info["available"] else []

    # --- eligibility -------------------------------------------------------------
    prereq_ids = helpers.split_multi_value(
        meta["prerequisites"] if meta is not None else ""
    )
    prereq_names = [
        f"{pid} {courses.loc[pid, 'course_name']}"
        for pid in prereq_ids
        if pid in courses.index
    ]
    unmet = helpers.unmet_prerequisites(
        course_id, bundle["prerequisite_map"], history["passed"]
    )

    # --- human-readable reasons ---------------------------------------------------
    reasons: list[str] = []
    if cf_info["available"] and cf_evidence.get("n_neighbors"):
        reasons.append(
            f"{cf_evidence['n_neighbors']} similar students passed this "
            f"course (mean similarity {cf_evidence['avg_similarity']:.2f}); "
            f"their weighted average grade is "
            f"{cf_evidence['weighted_avg_grade']:.1f}/4."
        )
        if cf_evidence.get("avg_shared_courses"):
            reasons.append(
                f"Those neighbors share ~{cf_evidence['avg_shared_courses']:.0f} "
                "passed courses with you on average."
            )
    if assoc_info["available"] and rules:
        top = rules[0]
        reasons.append(
            f"Association rule: {top['antecedent']} → this course "
            f"(support {top['support']:.2f}, confidence {top['confidence']:.2f}, "
            f"lift {top['lift']:.2f})."
        )
    if components["profile_matching"]["available"] and breakdown:
        top_components = sorted(
            breakdown.items(), key=lambda kv: kv[1]["share_of_profile_score"],
            reverse=True,
        )[:2]
        desc = ", ".join(
            f"{v['label'].lower()} ({v['value']:.2f})"
            for _, v in top_components if v["share_of_profile_score"] > 0
        )
        if desc:
            reasons.append(f"Profile fit driven by: {desc}.")

    missing = []
    if not components["collaborative_filtering"]["available"]:
        missing.append(
            "Collaborative filtering unavailable — too little finished "
            "history or no similar students with this course."
        )
    if not components["association_rules"]["available"]:
        missing.append(
            "No mined association rule connects your passed courses to this "
            "course."
        )
    if not components["profile_matching"]["available"]:
        missing.append("Profile matching produced no score for this course.")

    return {
        "student_id": student_id,
        "course_id": course_id,
        "course_name": course_name,
        "category": meta["category"] if meta is not None else None,
        "difficulty": meta["difficulty"] if meta is not None else None,
        "recommended": True,
        "final_score": float(row["final_score"]),
        "rank": int(row["rank"]),
        "contributing_algorithms": ui.parse_algorithm_list(
            row["contributing_algorithms"]
        ),
        "components": components,
        "reasons": reasons,
        "profile_breakdown": breakdown,
        "association_rules": rules,
        "n_supporting_rules": len(rules),
        "eligibility": {
            "prerequisites": prereq_names,
            "prerequisites_met": not unmet,
            "unmet_prerequisites": sorted(unmet),
            "previously_attempted": course_id in history["attempted"],
        },
        "missing_signals": missing,
        "engine_explanation": row["explanation"],
    }


def explain_recommendations(student_id: str, top_n: int | None = None) -> list[dict[str, Any]]:
    """Explanations for a student's ranked recommendations (top_n or all)."""
    recs = svc.hybrid_recommendations(student_id)
    if top_n is not None:
        recs = recs.head(top_n)
    return [explain_recommendation(student_id, cid) for cid in recs["course_id"]]
