"""
FP-Growth frequent itemsets and association rules (MLxtend).

Phase 5. Same input and output contract as algorithms/apriori.py — each
student's PASSED courses are one market-basket transaction — but the search
strategy differs: FP-Growth builds an FP-tree and mines it directly instead
of generating-and-testing candidate itemsets. On sparse course baskets this
is typically much faster and produces far fewer intermediate candidates.

Validation, empty-result schemas, and readability helpers are shared with
the Apriori module so both algorithms behave identically.
"""

from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

import config
from algorithms.apriori import (
    FREQUENT_ITEMSETS_COLUMNS,
    RULES_COLUMNS,
    _empty_itemsets,
    _empty_rules,
    _validate_threshold,
    _validate_transactions,
    itemset_to_names,
    rules_frame_summary,
    rules_relevant_to_courses,
)

__all__ = [
    "FREQUENT_ITEMSETS_COLUMNS",
    "RULES_COLUMNS",
    "find_frequent_itemsets",
    "mine_association_rules",
    "run_fp_growth",
    "itemset_to_names",
    "rules_relevant_to_courses",
    "rules_frame_summary",
]


def find_frequent_itemsets(
    transactions: pd.DataFrame,
    min_support: float | None = None,
) -> pd.DataFrame:
    """Mine frequent itemsets with FP-Growth.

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

    result = fpgrowth(matrix, min_support=support, use_colnames=True)
    if result.empty or "itemsets" not in result.columns:
        return _empty_itemsets()
    return result[FREQUENT_ITEMSETS_COLUMNS].reset_index(drop=True)


def mine_association_rules(
    frequent_itemsets: pd.DataFrame,
    min_confidence: float | None = None,
    min_lift: float | None = None,
) -> pd.DataFrame:
    """Derive association rules from a frequent-itemsets DataFrame.

    Identical semantics to algorithms.apriori.mine_association_rules:
    confidence filter via mlxtend, then a lift filter. Itemsets must come
    from FP-Growth (or Apriori — the formats are interchangeable).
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


def run_fp_growth(
    transactions: pd.DataFrame,
    min_support: float | None = None,
    min_confidence: float | None = None,
    min_lift: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Full FP-Growth pipeline: transactions -> itemsets -> rules.

    Returns {"frequent_itemsets": DataFrame, "rules": DataFrame} with the
    same schemas as algorithms.apriori.run_apriori, so the two results can
    be compared or swapped downstream.
    """
    itemsets = find_frequent_itemsets(transactions, min_support=min_support)
    rules = mine_association_rules(
        itemsets, min_confidence=min_confidence, min_lift=min_lift
    )
    return {"frequent_itemsets": itemsets, "rules": rules}
