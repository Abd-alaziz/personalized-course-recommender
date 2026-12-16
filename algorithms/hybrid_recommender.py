"""
Hybrid recommendation engine (Phase 8).

Fuses three recommendation signals into one ranked list per student:

    collaborative_filtering (0.40) — similar students' grade points
    association_rules       (0.35) — mined course co-occurrence rules
    profile_matching        (0.25) — interests, major, level, performance

Scoring formula
---------------
Each component is normalized to [0, 1] on a FIXED scale (not per-student
min-max, which would inflate weak students' best courses to 1.0):

    cf_norm       = cf.score / 4.0          # grade points, max = A = 4
    profile_norm  = profile.score / 100.0   # profile score is already 0-100
    assoc_norm    = association_score       # already in [0, 1)

Association contribution: rules are mined ONCE per dataset (never per
student). A rule scores

    rule_score = confidence * lift/(lift+1) * support

using all three rule metrics, each bounded in [0, 1). For a student, a rule
applies when its antecedent is a subset of the student's PASSED courses.
Each consequent course keeps the MAX rule_score over applicable rules —
rules overlap heavily, so max avoids rewarding redundant evidence.

Fusion: candidates are the union of all three sources, filtered by the
shared legality gate (prerequisites met by PASSED courses, course never
attempted). The final score is the weighted mean over the components that
actually produced the course:

    final_score = 100 * sum(w_k * norm_k) / sum(w_k over present k)

A missing component drops out and the remaining weights renormalize, so an
unavailable algorithm never drags a score down (cold-start safe). These are
ranking scores, not calibrated probabilities.

Apriori and FP-Growth are alternative miners producing identical rules —
exactly one runs (config.HYBRID_RULE_MINER), so mining counts as ONE signal.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

import config
from algorithms import (
    apriori,
    collaborative_filtering,
    fp_growth,
    profile_matching,
)
from preprocessing import preprocess
from utils.helpers import build_prerequisite_map, eligible_course_ids

RECOMMENDATION_COLUMNS = [
    "course_id",
    "final_score",
    "rank",
    "cf_score",
    "profile_score",
    "association_score",
    "contributing_algorithms",
    "explanation",
]

ALGORITHM_ORDER = [
    "collaborative_filtering",
    "association_rules",
    "profile_matching",
]

MAX_GRADE_POINTS = max(config.CF_GRADE_SCALE.values())  # 4.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_hybrid_weights() -> None:
    weights = config.HYBRID_WEIGHTS
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"HYBRID_WEIGHTS must sum to 1.0, got {total}")
    for name in ALGORITHM_ORDER:
        if name not in weights:
            raise ValueError(f"HYBRID_WEIGHTS missing '{name}'")
        if not 0 <= weights[name] <= 1:
            raise ValueError(f"HYBRID_WEIGHTS['{name}'] out of range")


def _empty_recommendations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "course_id": pd.Series(dtype=object),
            "final_score": pd.Series(dtype=float),
            "rank": pd.Series(dtype=int),
            "cf_score": pd.Series(dtype=float),
            "profile_score": pd.Series(dtype=float),
            "association_score": pd.Series(dtype=float),
            "contributing_algorithms": pd.Series(dtype=object),
            "explanation": pd.Series(dtype=object),
        }
    )


# ---------------------------------------------------------------------------
# Association-rule component (mined once per dataset)
# ---------------------------------------------------------------------------


def _rule_score(confidence: float, lift: float, support: float) -> float:
    """confidence * lift/(lift+1) * support — all factors in [0, 1)."""
    lift_factor = lift / (lift + 1.0) if lift > 0 else 0.0
    return float(confidence * lift_factor * support)


def build_rule_index(
    rules: pd.DataFrame, max_antecedent_size: int | None = None
) -> dict[frozenset, dict[str, float]]:
    """Index rules as antecedent -> {consequent_course_id: best score}.

    Only the strongest rule per (antecedent, course) is kept. Antecedents
    larger than `max_antecedent_size` (default config.HYBRID_MAX_ANTECEDENT_SIZE)
    are dropped: they are redundant lookups and dominate the index size.
    """
    max_size = (
        config.HYBRID_MAX_ANTECEDENT_SIZE if max_antecedent_size is None else max_antecedent_size
    )
    index: dict[frozenset, dict[str, float]] = {}
    if rules.empty:
        return index
    for row in rules.itertuples(index=False):
        antecedent = frozenset(row.antecedents)
        if not antecedent or len(antecedent) > max_size:
            continue
        score = _rule_score(row.confidence, row.lift, row.support)
        bucket = index.setdefault(antecedent, {})
        for course_id in row.consequents:
            if score > bucket.get(course_id, -1.0):
                bucket[course_id] = score
    return index


def association_scores_for_student(
    passed_course_ids: set[str] | frozenset[str],
    rule_index: dict[frozenset, dict[str, float]],
    max_antecedent_size: int | None = None,
) -> dict[str, float]:
    """course_id -> best association score for rules applicable to a student.

    A rule applies when its antecedent is a subset of the student's PASSED
    courses. Enumerates all antecedent-sized subsets of the passed set —
    cheap because |passed| is small (~15 courses) and lookups are dict hits.
    """
    max_size = (
        config.HYBRID_MAX_ANTECEDENT_SIZE if max_antecedent_size is None else max_antecedent_size
    )
    scores: dict[str, float] = {}
    passed = sorted(passed_course_ids)
    for size in range(1, min(max_size, len(passed)) + 1):
        for subset in combinations(passed, size):
            bucket = rule_index.get(frozenset(subset))
            if not bucket:
                continue
            for course_id, score in bucket.items():
                if score > scores.get(course_id, -1.0):
                    scores[course_id] = score
    return scores


def mine_rules_once(
    frames: dict[str, pd.DataFrame],
    miner: str | None = None,
    min_support: float | None = None,
) -> dict[str, Any]:
    """Mine association rules ONCE for the whole dataset.

    Returns {"rules": rules DataFrame, "rule_index": lookup index,
    "miner": name used}. `miner` is "apriori" or "fp_growth"
    (config.HYBRID_RULE_MINER); they produce identical rules, so exactly
    one runs — mining is a single signal, not two.
    """
    preprocess._validate_frames(frames)
    name = config.HYBRID_RULE_MINER if miner is None else miner
    module = {"apriori": apriori, "fp_growth": fp_growth}.get(name)
    if module is None:
        raise ValueError(f"Unknown rule miner {name!r}; use 'apriori' or 'fp_growth'.")
    support = (
        config.HYBRID_ASSOCIATION_MIN_SUPPORT if min_support is None else min_support
    )

    transactions = preprocess.build_course_transactions(
        frames["enrollments"], frames["courses"]
    )
    runner = apriori.run_apriori if name == "apriori" else fp_growth.run_fp_growth
    result = runner(transactions, min_support=support)
    rules = result["rules"]
    return {
        "rules": rules,
        "rule_index": build_rule_index(rules),
        "miner": name,
        "frequent_itemsets": result["frequent_itemsets"],
    }


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def _eligible_and_unattempted(
    courses: pd.DataFrame,
    prerequisite_map: dict[str, frozenset[str]],
    history: dict[str, set[str]],
) -> set[str]:
    eligible = set(
        eligible_course_ids(courses, prerequisite_map, history["passed"])
    )
    return eligible - history["attempted"]


def fuse_student_recommendations(
    cf_recommendations: pd.DataFrame,
    profile_recommendations: pd.DataFrame,
    association_scores: dict[str, float],
    legal_course_ids: set[str],
) -> pd.DataFrame:
    """Merge the three signals into final_score / rank / explanations.

    `legal_course_ids` is the shared eligibility gate; every candidate —
    from any algorithm — must belong to it.
    """
    weights = config.HYBRID_WEIGHTS

    cf_map = {
        row.course_id: min(row.score / MAX_GRADE_POINTS, 1.0)
        for row in cf_recommendations.itertuples(index=False)
    }
    profile_map = {
        row.course_id: min(row.score / 100.0, 1.0)
        for row in profile_recommendations.itertuples(index=False)
    }
    assoc_map = {cid: score for cid, score in association_scores.items()}

    candidates = (
        set(cf_map) | set(profile_map) | set(assoc_map)
    ) & legal_course_ids
    if not candidates:
        return _empty_recommendations()

    rows = []
    for course_id in candidates:
        components = {
            "collaborative_filtering": cf_map.get(course_id),
            "association_rules": assoc_map.get(course_id),
            "profile_matching": profile_map.get(course_id),
        }
        present = {k: v for k, v in components.items() if v is not None}
        weight_sum = sum(weights[k] for k in present)
        if weight_sum <= 0:
            continue
        final = 100.0 * sum(weights[k] * v for k, v in present.items()) / weight_sum

        contributing = [k for k in ALGORITHM_ORDER if k in present]
        strongest = max(present, key=present.get)
        rows.append(
            {
                "course_id": course_id,
                "final_score": final,
                "cf_score": components["collaborative_filtering"] or 0.0,
                "profile_score": components["profile_matching"] or 0.0,
                "association_score": components["association_rules"] or 0.0,
                "contributing_algorithms": "+".join(contributing),
                "explanation": (
                    f"Signals: {', '.join(contributing)}; "
                    f"strongest: {strongest}"
                ),
            }
        )

    if not rows:
        return _empty_recommendations()
    result = pd.DataFrame(rows)
    result = result.sort_values(
        ["final_score", "course_id"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    return result[RECOMMENDATION_COLUMNS]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def recommend_for_student(
    student_id: str,
    frames: dict[str, pd.DataFrame],
    association: dict[str, Any] | None = None,
    grade_matrix: pd.DataFrame | None = None,
    similarity_matrix: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Hybrid recommendations for one student.

    `association` is the precomputed output of mine_rules_once(); when None
    it is built on the fly (expensive — callers should cache it, e.g. the
    recommendation service). `grade_matrix`/`similarity_matrix` may also be
    precomputed by the caller to avoid rebuilding them per request.
    """
    _validate_hybrid_weights()
    preprocess._validate_frames(frames)
    students = frames["students"]
    courses = frames["courses"]
    enrollments = frames["enrollments"]
    activity = frames["activity"]

    if student_id not in set(students["student_id"]):
        raise ValueError(f"Unknown student_id: {student_id!r}")

    if association is None:
        association = mine_rules_once(frames)
    rule_index = association["rule_index"]

    # Reindex to ALL students: cold-start students with zero enrollments are
    # absent from the grade matrix but must still get profile/association
    # recommendations instead of an error.
    if grade_matrix is None:
        grade_matrix = preprocess.build_grade_matrix(enrollments, courses)
    grade_matrix = grade_matrix.reindex(index=list(students["student_id"]))
    if similarity_matrix is None:
        similarity_matrix = collaborative_filtering.calculate_student_similarity(
            grade_matrix
        )
    cf_recs = collaborative_filtering.recommend_courses_for_student(
        student_id, grade_matrix, similarity_matrix, courses, enrollments
    )
    profile_recs = profile_matching.recommend_courses_for_student(
        student_id, students, courses, enrollments, activity
    )

    history = preprocess.student_course_history(enrollments, student_id)
    prerequisite_map = build_prerequisite_map(courses)
    legal_ids = _eligible_and_unattempted(courses, prerequisite_map, history)
    if not legal_ids:
        return _empty_recommendations()

    assoc_scores = association_scores_for_student(history["passed"], rule_index)
    return fuse_student_recommendations(
        cf_recs, profile_recs, assoc_scores, legal_ids
    )


def run_hybrid_recommender(
    frames: dict[str, pd.DataFrame],
    student_ids: list[str] | None = None,
    miner: str | None = None,
) -> dict[str, Any]:
    """Hybrid recommendations for one or all students.

    Rules are mined ONCE up front; per-student work is only lookups and
    fusion. Returns {
        "recommendations": long DataFrame (student_id + RECOMMENDATION_COLUMNS),
        "association": mining result (rules, rule_index, miner),
    }.
    """
    _validate_hybrid_weights()
    preprocess._validate_frames(frames)
    students = frames["students"]
    courses = frames["courses"]
    enrollments = frames["enrollments"]
    activity = frames["activity"]

    association = mine_rules_once(frames, miner=miner)
    rule_index = association["rule_index"]

    grade_matrix = preprocess.build_grade_matrix(enrollments, courses).reindex(
        index=list(students["student_id"])
    )
    similarity_matrix = collaborative_filtering.calculate_student_similarity(grade_matrix)
    prerequisite_map = build_prerequisite_map(courses)
    histories = preprocess.build_course_histories(enrollments)

    if student_ids is None:
        student_ids = list(students["student_id"])
    else:
        known = set(students["student_id"])
        unknown = [sid for sid in student_ids if sid not in known]
        if unknown:
            raise ValueError(f"Unknown student_ids: {unknown}")

    rows: list[pd.DataFrame] = []
    for student_id in student_ids:
        student = students.loc[students["student_id"] == student_id].iloc[0]
        history = histories.get(student_id, {"attempted": set(), "passed": set()})
        legal_ids = _eligible_and_unattempted(courses, prerequisite_map, history)
        if not legal_ids:
            continue

        cf_recs = collaborative_filtering.recommend_courses_for_student(
            student_id, grade_matrix, similarity_matrix, courses, enrollments
        )
        profile_recs = profile_matching.recommend_courses_for_student(
            student_id, students, courses, enrollments, activity
        )
        assoc_scores = association_scores_for_student(history["passed"], rule_index)
        fused = fuse_student_recommendations(
            cf_recs, profile_recs, assoc_scores, legal_ids
        )
        if not fused.empty:
            fused.insert(0, "student_id", student_id)
            rows.append(fused)

    recommendations = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["student_id", *RECOMMENDATION_COLUMNS])
    )
    return {"recommendations": recommendations, "association": association}
