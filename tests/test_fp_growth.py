"""Phase 5 checks: FP-Growth itemsets, rules, and parity with Apriori.

Same hand-computed transaction set as test_apriori.py:

    T1 {C01,C02,C03}   T4 {C02,C03}
    T2 {C01,C02}       T5 {C01,C02,C03}
    T3 {C01,C03}       T6 {C04}

n = 6 transactions.
  singles : C01=C02=C03=4/6, C04=1/6
  pairs   : C01C02 = C01C03 = C02C03 = 3/6 = 0.5
  triple  : C01C02C03 = 2/6 ~= 0.3333

FP-Growth and Apriori search differently but must return identical
itemsets and rules for identical thresholds — the parity tests below
verify that on several datasets and thresholds.
"""

import numpy as np
import pandas as pd
import pytest

from algorithms import apriori, fp_growth


def _transactions() -> pd.DataFrame:
    rows = {
        "S001": ["C01", "C02", "C03"],
        "S002": ["C01", "C02"],
        "S003": ["C01", "C03"],
        "S004": ["C02", "C03"],
        "S005": ["C01", "C02", "C03"],
        "S006": ["C04"],
    }
    courses = ["C01", "C02", "C03", "C04"]
    data = {sid: [course in taken for course in courses] for sid, taken in rows.items()}
    return pd.DataFrame(data, index=courses).T


def _random_transactions(seed: int, n_students: int = 60) -> pd.DataFrame:
    """Larger synthetic basket set for parity stress tests."""
    rng = np.random.default_rng(seed)
    courses = [f"C{i:02d}" for i in range(1, 13)]
    # Plant a correlation: C01+C02 co-occur often.
    data = {}
    for i in range(n_students):
        taken = set()
        for course in courses:
            if rng.random() < 0.35:
                taken.add(course)
        if rng.random() < 0.5:
            taken.update({"C01", "C02"})
        data[f"S{i:03d}"] = [course in taken for course in courses]
    return pd.DataFrame(data, index=courses).T


def _itemset_supports(itemsets_df: pd.DataFrame) -> dict[frozenset, float]:
    return {row.itemsets: row.support for row in itemsets_df.itertuples(index=False)}


def _find_rule(rules: pd.DataFrame, antecedent, consequent):
    for row in rules.itertuples(index=False):
        if row.antecedents == frozenset(antecedent) and row.consequents == frozenset(
            consequent
        ):
            return row
    return None


def _assert_same_itemsets(left: pd.DataFrame, right: pd.DataFrame):
    assert list(left.columns) == list(right.columns) == ["support", "itemsets"]
    assert len(left) == len(right)
    left_map = _itemset_supports(left)
    right_map = _itemset_supports(right)
    assert left_map.keys() == right_map.keys()
    for itemset in left_map:
        assert left_map[itemset] == pytest.approx(right_map[itemset])


def _assert_same_rules(left: pd.DataFrame, right: pd.DataFrame):
    assert list(left.columns) == list(right.columns) == [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift",
        "leverage",
        "conviction",
    ]
    assert len(left) == len(right)
    key = lambda r: (r.antecedents, r.consequents)
    left_map = {key(r): r for r in left.itertuples(index=False)}
    right_map = {key(r): r for r in right.itertuples(index=False)}
    assert left_map.keys() == right_map.keys()
    for k in left_map:
        for field in ("support", "confidence", "lift", "leverage", "conviction"):
            assert getattr(left_map[k], field) == pytest.approx(
                getattr(right_map[k], field)
            )


# ---------------------------------------------------------------------------
# Frequent itemsets (hand-computed)
# ---------------------------------------------------------------------------


def test_frequent_itemsets_match_manual_supports():
    result = fp_growth.find_frequent_itemsets(_transactions(), min_support=0.4)
    supports = _itemset_supports(result)

    expected = {
        frozenset({"C01"}): pytest.approx(4 / 6),
        frozenset({"C02"}): pytest.approx(4 / 6),
        frozenset({"C03"}): pytest.approx(4 / 6),
        frozenset({"C01", "C02"}): pytest.approx(0.5),
        frozenset({"C01", "C03"}): pytest.approx(0.5),
        frozenset({"C02", "C03"}): pytest.approx(0.5),
    }
    assert len(supports) == 6
    for itemset, support in expected.items():
        assert supports[itemset] == support


def test_frequent_itemsets_schema():
    result = fp_growth.find_frequent_itemsets(_transactions(), min_support=0.4)
    assert list(result.columns) == fp_growth.FREQUENT_ITEMSETS_COLUMNS
    assert result["itemsets"].map(type).eq(frozenset).all()


# ---------------------------------------------------------------------------
# Association rules (hand-computed)
# ---------------------------------------------------------------------------


def test_rules_match_manual_metrics():
    itemsets = fp_growth.find_frequent_itemsets(_transactions(), min_support=0.4)
    rules = fp_growth.mine_association_rules(
        itemsets, min_confidence=0.5, min_lift=1.0
    )
    assert list(rules.columns) == fp_growth.RULES_COLUMNS

    row = _find_rule(rules, {"C01"}, {"C02"})
    assert row is not None
    assert row.support == pytest.approx(0.5)
    assert row.confidence == pytest.approx(0.75)
    assert row.lift == pytest.approx(1.125)
    assert row.leverage == pytest.approx(0.5 - (4 / 6) ** 2)
    assert row.conviction == pytest.approx(4 / 3)
    assert len(rules) == 6


def test_confidence_and_lift_thresholds_filter_rules():
    itemsets = fp_growth.find_frequent_itemsets(_transactions(), min_support=0.4)
    assert fp_growth.mine_association_rules(
        itemsets, min_confidence=0.9, min_lift=1.0
    ).empty
    assert fp_growth.mine_association_rules(
        itemsets, min_confidence=0.5, min_lift=1.2
    ).empty
    assert len(
        fp_growth.mine_association_rules(itemsets, min_confidence=0.5, min_lift=1.1)
    ) == 6


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_transactions_return_empty_frames():
    empty = pd.DataFrame(columns=["C01", "C02"])
    result = fp_growth.run_fp_growth(empty, min_support=0.1)
    assert result["frequent_itemsets"].empty
    assert result["rules"].empty
    assert list(result["frequent_itemsets"].columns) == fp_growth.FREQUENT_ITEMSETS_COLUMNS
    assert list(result["rules"].columns) == fp_growth.RULES_COLUMNS


def test_single_course_dataset_has_itemsets_but_no_rules():
    transactions = pd.DataFrame(
        {"S001": [True], "S002": [True], "S003": [False]}, index=["C01"]
    ).T
    result = fp_growth.run_fp_growth(transactions, min_support=0.5)
    assert len(result["frequent_itemsets"]) == 1
    assert result["frequent_itemsets"].iloc[0].itemsets == frozenset({"C01"})
    assert result["rules"].empty


def test_no_itemset_meets_support_returns_empty_rules():
    itemsets = fp_growth.find_frequent_itemsets(_transactions(), min_support=0.6)
    assert len(itemsets) == 3
    rules = fp_growth.mine_association_rules(itemsets, min_confidence=0.1, min_lift=0.0)
    assert rules.empty
    assert list(rules.columns) == fp_growth.RULES_COLUMNS


# ---------------------------------------------------------------------------
# Input validation (same behavior as Apriori)
# ---------------------------------------------------------------------------


def test_invalid_transactions_rejected():
    with pytest.raises(ValueError):
        fp_growth.find_frequent_itemsets("not a dataframe")
    with pytest.raises(ValueError):
        fp_growth.find_frequent_itemsets(pd.DataFrame({"C01": [np.nan]}))


@pytest.mark.parametrize("bad", [0, -0.1, 1.5, "high"])
def test_invalid_min_support_rejected(bad):
    with pytest.raises(ValueError):
        fp_growth.find_frequent_itemsets(_transactions(), min_support=bad)


@pytest.mark.parametrize("bad", [0, -0.5, 1.5, "x"])
def test_invalid_min_confidence_rejected(bad):
    itemsets = fp_growth.find_frequent_itemsets(_transactions(), min_support=0.4)
    with pytest.raises(ValueError):
        fp_growth.mine_association_rules(itemsets, min_confidence=bad)


@pytest.mark.parametrize("bad", [-0.1, "x"])
def test_invalid_min_lift_rejected(bad):
    itemsets = fp_growth.find_frequent_itemsets(_transactions(), min_support=0.4)
    with pytest.raises(ValueError):
        fp_growth.mine_association_rules(itemsets, min_lift=bad)


# ---------------------------------------------------------------------------
# Orchestration, determinism, helpers
# ---------------------------------------------------------------------------


def test_run_fp_growth_returns_documented_schema():
    result = fp_growth.run_fp_growth(_transactions(), min_support=0.4)
    assert set(result) == {"frequent_itemsets", "rules"}
    assert list(result["frequent_itemsets"].columns) == fp_growth.FREQUENT_ITEMSETS_COLUMNS
    assert list(result["rules"].columns) == fp_growth.RULES_COLUMNS
    assert len(result["rules"]) == 6


def test_run_fp_growth_is_deterministic():
    first = fp_growth.run_fp_growth(_transactions(), min_support=0.4)
    second = fp_growth.run_fp_growth(_transactions(), min_support=0.4)
    pd.testing.assert_frame_equal(first["frequent_itemsets"], second["frequent_itemsets"])
    pd.testing.assert_frame_equal(first["rules"], second["rules"])


def test_rules_relevant_to_courses():
    result = fp_growth.run_fp_growth(_transactions(), min_support=0.4)
    relevant = fp_growth.rules_relevant_to_courses(result["rules"], {"C01", "C02"})
    assert len(relevant) == 4
    assert fp_growth.rules_relevant_to_courses(result["rules"], {"C04"}).empty


def test_itemset_to_names():
    courses = pd.DataFrame(
        {"course_id": ["C01", "C02"], "course_name": ["Intro", "Python"]}
    )
    assert fp_growth.itemset_to_names(frozenset({"C02", "C01"}), courses) == (
        "Intro (C01) + Python (C02)"
    )


def test_rules_frame_summary():
    result = fp_growth.run_fp_growth(_transactions(), min_support=0.4)
    assert fp_growth.rules_frame_summary(result) == {
        "n_itemsets": 6,
        "n_rules": 6,
        "min_itemset_size": 2,
    }


# ---------------------------------------------------------------------------
# Parity with Apriori — the core Phase 5 requirement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("min_support", [0.2, 0.34, 0.4, 0.5])
def test_parity_with_apriori_on_tiny_dataset(min_support):
    transactions = _transactions()
    apriori_result = apriori.run_apriori(transactions, min_support=min_support)
    fpgrowth_result = fp_growth.run_fp_growth(transactions, min_support=min_support)
    _assert_same_itemsets(
        apriori_result["frequent_itemsets"], fpgrowth_result["frequent_itemsets"]
    )
    _assert_same_rules(apriori_result["rules"], fpgrowth_result["rules"])


@pytest.mark.parametrize("seed", [1, 7, 42])
@pytest.mark.parametrize("min_support", [0.1, 0.25])
def test_parity_with_apriori_on_random_datasets(seed, min_support):
    transactions = _random_transactions(seed)
    apriori_result = apriori.run_apriori(transactions, min_support=min_support)
    fpgrowth_result = fp_growth.run_fp_growth(transactions, min_support=min_support)
    _assert_same_itemsets(
        apriori_result["frequent_itemsets"], fpgrowth_result["frequent_itemsets"]
    )
    _assert_same_rules(apriori_result["rules"], fpgrowth_result["rules"])


def test_parity_with_apriori_on_generated_dataset(dataset):
    """End-to-end parity on the real 400-student transaction matrix."""
    from preprocessing import preprocess

    inputs = preprocess.build_mining_inputs(dataset)
    transactions = inputs["transactions"]
    # Keep thresholds high enough for Apriori to finish quickly.
    apriori_result = apriori.run_apriori(transactions, min_support=0.20)
    fpgrowth_result = fp_growth.run_fp_growth(transactions, min_support=0.20)
    _assert_same_itemsets(
        apriori_result["frequent_itemsets"], fpgrowth_result["frequent_itemsets"]
    )
    _assert_same_rules(apriori_result["rules"], fpgrowth_result["rules"])
