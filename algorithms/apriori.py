"""
Apriori frequent itemsets and association rules (MLxtend).

Phase 4. Each student's PASSED courses form one market-basket transaction
(see preprocessing.build_course_transactions). Apriori finds itemsets whose
support clears config.DEFAULT_MIN_SUPPORT, then derives rules such as
{Python, Statistics} -> {Machine Learning} scored by confidence and lift.

Output contract
---------------
find_frequent_itemsets() returns a DataFrame with columns:
    support   float in [0, 1] — fraction of transactions containing the itemset
    itemsets  frozenset of course_id strings

mine_association_rules() / run_apriori() rules DataFrame has columns:
    antecedents  frozenset of course_id strings (the "if" part)
    consequents  frozenset of course_id strings (the "then" part)
    support      fraction of transactions containing antecedent + consequent
    confidence   P(consequent | antecedent)
    lift         confidence / P(consequent); > 1 means a real association
    leverage     support - P(antecedent) * P(consequent)
    conviction   (1 - P(consequent)) / (1 - confidence)

These are descriptive statistics of the transaction set, not probabilities
of a student passing a course.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

import config

FREQUENT_ITEMSETS_COLUMNS = ["support", "itemsets"]
RULES_COLUMNS = [
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Return a bool one-hot matrix or raise ValueError."""
    if not isinstance(transactions, pd.DataFrame):
        raise ValueError("transactions must be a pandas DataFrame.")
    if transactions.empty:
        return transactions
    if transactions.isna().any().any():
        raise ValueError("transactions must not contain missing values.")
    # mlxtend expects boolean (or 0/1) one-hot cells.
    return transactions.astype(bool)


def _validate_threshold(value: float, name: str, low: float, high: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}.")
    if not low < value <= high:
        raise ValueError(f"{name} must be in ({low}, {high}], got {value}.")
    return float(value)


def _empty_itemsets() -> pd.DataFrame:
    return pd.DataFrame({"support": pd.Series(dtype=float), "itemsets": pd.Series(dtype=object)})[
        FREQUENT_ITEMSETS_COLUMNS
    ]


def _empty_rules() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=object) for column in RULES_COLUMNS})[
        RULES_COLUMNS
    ]


# ---------------------------------------------------------------------------
# Core mining
# ---------------------------------------------------------------------------


def find_frequent_itemsets(
    transactions: pd.DataFrame,
    min_support: float | None = None,
) -> pd.DataFrame:
    """Mine frequent itemsets with the Apriori algorithm.

    `transactions` is the one-hot student x course matrix from
    preprocessing.build_course_transactions (True = student passed course).
    Returns columns [support, itemsets]; empty DataFrame when nothing is
    frequent enough or the input has no transactions.
    """
    support = (
        config.DEFAULT_MIN_SUPPORT if min_support is None else min_support
    )
    support = _validate_threshold(support, "min_support", 0.0, 1.0)

    matrix = _validate_transactions(transactions)
    if matrix.empty or len(matrix.columns) == 0:
        return _empty_itemsets()

    result = apriori(matrix, min_support=support, use_colnames=True)
    if result.empty or "itemsets" not in result.columns:
        return _empty_itemsets()
    return result[FREQUENT_ITEMSETS_COLUMNS].reset_index(drop=True)


def mine_association_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float | None = None,
    min_lift: float | None = None,
) -> pd.DataFrame:
    """Derive association rules from a frequent-itemsets DataFrame.

    Rules are first filtered by confidence via mlxtend, then by lift.
    Rule support is already bounded below by the itemset min_support used
    upstream, so no separate support filter is needed here.
    """
    confidence = (
        config.DEFAULT_MIN_CONFIDENCE if min_confidence is None else min_confidence
    )
    lift = config.DEFAULT_MIN_LIFT if min_lift is None else min_lift
    confidence = _validate_threshold(confidence, "min_confidence", 0.0, 1.0)
    if not isinstance(lift, (int, float)) or isinstance(lift, bool):
        raise ValueError(f"min_lift must be a number, got {lift!r}.")
    if lift < 0:
        raise ValueError(f"min_lift must be >= 0, got {lift}.")

    if (
        not isinstance(frequent_itemsets, pd.DataFrame)
        or frequent_itemsets.empty
        or "itemsets" not in frequent_itemsets.columns
        or "support" not in frequent_itemsets.columns
    ):
        return _empty_rules()

    # Rules need at least one 2+-item itemset; skip the mlxtend call otherwise.
    if not frequent_itemsets["itemsets"].map(len).gt(1).any():
        return _empty_rules()

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=confidence,
    )
    if rules.empty:
        return _empty_rules()

    rules = rules[rules["lift"] >= lift].reset_index(drop=True)
    if rules.empty:
        return _empty_rules()
    return rules[RULES_COLUMNS]


def run_apriori(
    transactions: pd.DataFrame,
    min_support: float | None = None,
    min_confidence: float | None = None,
    min_lift: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Full Apriori pipeline: transactions -> itemsets -> rules.

    Returns {"frequent_itemsets": DataFrame, "rules": DataFrame} with the
    schemas documented at the top of this module. Thresholds default to
    config.DEFAULT_MIN_SUPPORT / DEFAULT_MIN_CONFIDENCE / DEFAULT_MIN_LIFT.
    """
    itemsets = find_frequent_itemsets(transactions, min_support=min_support)
    rules = mine_association_rules(
        itemsets, min_confidence=min_confidence, min_lift=min_lift
    )
    return {"frequent_itemsets": itemsets, "rules": rules}


# ---------------------------------------------------------------------------
# Readability helpers (IDs stay canonical; these are for display only)
# ---------------------------------------------------------------------------


def itemset_to_names(itemset, courses: pd.DataFrame) -> str:
    """Render a frozenset of course_ids as 'Name (ID)' joined by ' + '."""
    names = dict(zip(courses["course_id"], courses["course_name"]))
    parts = [
        f"{names.get(course_id, course_id)} ({course_id})"
        for course_id in sorted(itemset)
    ]
    return " + ".join(parts)


def rules_relevant_to_courses(
    rules: pd.DataFrame, completed_course_ids: set[str] | frozenset[str]
) -> pd.DataFrame:
    """Rules whose antecedent is fully contained in the given course set.

    Useful for "students who completed X also took Y" lookups. Ranking these
    into recommendations is the hybrid engine's job (Phase 8), not here.
    """
    if rules.empty or "antecedents" not in rules.columns:
        return rules.iloc[0:0].copy()
    completed = set(completed_course_ids)
    mask = rules["antecedents"].map(lambda a: set(a).issubset(completed))
    return rules.loc[mask].sort_values("confidence", ascending=False).reset_index(drop=True)


def rules_frame_summary(result: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Small dict of counts for logging/UI headers."""
    return {
        "n_itemsets": len(result["frequent_itemsets"]),
        "n_rules": len(result["rules"]),
        "min_itemset_size": int(
            result["frequent_itemsets"]["itemsets"].map(len).max()
        )
        if len(result["frequent_itemsets"])
        else 0,
    }
