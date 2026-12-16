"""Phase 4 checks: Apriori itemsets, rules, thresholds, and edge cases.

Expected values are computed by hand from the tiny transaction set:

    T1 {C01,C02,C03}   T4 {C02,C03}
    T2 {C01,C02}       T5 {C01,C02,C03}
    T3 {C01,C03}       T6 {C04}

n = 6 transactions.
  singles : C01=C02=C03=4/6, C04=1/6
  pairs   : C01C02 = C01C03 = C02C03 = 3/6 = 0.5
  triple  : C01C02C03 = 2/6 ~= 0.3333
"""

import numpy as np
import pandas as pd
import pytest

from algorithms import apriori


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
    data = {
        sid: [course in taken for course in courses]
        for sid, taken in rows.items()
    }
    return pd.DataFrame(data, index=courses).T


def _itemset_supports(itemsets_df: pd.DataFrame) -> dict[frozenset, float]:
    return {
        row.itemsets: row.support for row in itemsets_df.itertuples(index=False)
    }


def _find_rule(rules: pd.DataFrame, antecedent, consequent):
    for row in rules.itertuples(index=False):
        if row.antecedents == frozenset(antecedent) and row.consequents == frozenset(
            consequent
        ):
            return row
    return None


# ---------------------------------------------------------------------------
# Frequent itemsets
# ---------------------------------------------------------------------------


def test_frequent_itemsets_match_manual_supports():
    result = apriori.find_frequent_itemsets(_transactions(), min_support=0.4)
    supports = _itemset_supports(result)

    expected = {
        frozenset({"C01"}): pytest.approx(4 / 6),
        frozenset({"C02"}): pytest.approx(4 / 6),
        frozenset({"C03"}): pytest.approx(4 / 6),
        frozenset({"C01", "C02"}): pytest.approx(0.5),
        frozenset({"C01", "C03"}): pytest.approx(0.5),
        frozenset({"C02", "C03"}): pytest.approx(0.5),
    }
    # C04 (1/6) and the triple (1/3) are below 0.4.
    assert len(supports) == 6
    for itemset, support in expected.items():
        assert supports[itemset] == support


def test_frequent_itemsets_include_triple_at_lower_support():
    result = apriori.find_frequent_itemsets(_transactions(), min_support=0.3)
    supports = _itemset_supports(result)
    assert supports[frozenset({"C01", "C02", "C03"})] == pytest.approx(2 / 6)


def test_frequent_itemsets_schema():
    result = apriori.find_frequent_itemsets(_transactions(), min_support=0.4)
    assert list(result.columns) == apriori.FREQUENT_ITEMSETS_COLUMNS
    assert result["itemsets"].map(type).eq(frozenset).all()


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------


def test_rules_match_manual_metrics():
    itemsets = apriori.find_frequent_itemsets(_transactions(), min_support=0.4)
    rules = apriori.mine_association_rules(
        itemsets, min_confidence=0.5, min_lift=1.0
    )
    assert list(rules.columns) == apriori.RULES_COLUMNS

    # {C01} -> {C02}: support 0.5, confidence 0.5/(4/6)=0.75,
    # lift 0.75/(4/6)=1.125, leverage 0.5-(4/6)^2=1/18, conviction (1/3)/(1/4)=4/3.
    row = _find_rule(rules, {"C01"}, {"C02"})
    assert row is not None
    assert row.support == pytest.approx(0.5)
    assert row.confidence == pytest.approx(0.75)
    assert row.lift == pytest.approx(1.125)
    assert row.leverage == pytest.approx(0.5 - (4 / 6) ** 2)
    assert row.conviction == pytest.approx(4 / 3)

    # Six directional rules from the three pairs.
    assert len(rules) == 6
    assert all(len(r.antecedents) == 1 and len(r.consequents) == 1 for r in rules.itertuples())


def test_rules_with_three_item_antencedent_literals():
    itemsets = apriori.find_frequent_itemsets(_transactions(), min_support=0.3)
    rules = apriori.mine_association_rules(
        itemsets, min_confidence=0.5, min_lift=0.9
    )
    # {C01,C02} -> {C03}: support 1/3, confidence (1/3)/0.5 = 2/3, lift 1.0.
    row = _find_rule(rules, {"C01", "C02"}, {"C03"})
    assert row is not None
    assert row.support == pytest.approx(1 / 3)
    assert row.confidence == pytest.approx(2 / 3)
    assert row.lift == pytest.approx(1.0)


def test_confidence_and_lift_thresholds_filter_rules():
    itemsets = apriori.find_frequent_itemsets(_transactions(), min_support=0.4)

    strict = apriori.mine_association_rules(
        itemsets, min_confidence=0.9, min_lift=1.0
    )
    assert strict.empty

    no_lift = apriori.mine_association_rules(
        itemsets, min_confidence=0.5, min_lift=1.2
    )
    assert no_lift.empty  # best lift here is 1.125

    loose = apriori.mine_association_rules(
        itemsets, min_confidence=0.5, min_lift=1.1
    )
    assert len(loose) == 6


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_transactions_return_empty_frames():
    empty = pd.DataFrame(columns=["C01", "C02"])
    result = apriori.run_apriori(empty, min_support=0.1)
    assert result["frequent_itemsets"].empty
    assert result["rules"].empty
    assert list(result["frequent_itemsets"].columns) == apriori.FREQUENT_ITEMSETS_COLUMNS
    assert list(result["rules"].columns) == apriori.RULES_COLUMNS


def test_single_course_dataset_has_itemsets_but_no_rules():
    transactions = pd.DataFrame(
        {"S001": [True], "S002": [True], "S003": [False]}, index=["C01"]
    ).T
    result = apriori.run_apriori(transactions, min_support=0.5)
    assert len(result["frequent_itemsets"]) == 1
    assert result["frequent_itemsets"].iloc[0].itemsets == frozenset({"C01"})
    assert result["rules"].empty


def test_no_itemset_meets_support_returns_empty_rules():
    itemsets = apriori.find_frequent_itemsets(_transactions(), min_support=0.6)
    # Only the three singles survive -> no possible rules.
    assert len(itemsets) == 3
    rules = apriori.mine_association_rules(
        itemsets, min_confidence=0.1, min_lift=0.0
    )
    assert rules.empty
    assert list(rules.columns) == apriori.RULES_COLUMNS


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_invalid_transactions_rejected():
    with pytest.raises(ValueError):
        apriori.find_frequent_itemsets("not a dataframe")
    with pytest.raises(ValueError):
        apriori.find_frequent_itemsets(pd.DataFrame({"C01": [np.nan]}))


@pytest.mark.parametrize("bad", [0, -0.1, 1.5, "high"])
def test_invalid_min_support_rejected(bad):
    # None is allowed (uses config default); everything else must be in (0, 1].
    with pytest.raises(ValueError):
        apriori.find_frequent_itemsets(_transactions(), min_support=bad)


def test_none_thresholds_use_config_defaults():
    import config

    result = apriori.run_apriori(_transactions())
    # With default support 0.05 every itemset is frequent on 6 transactions.
    assert len(result["frequent_itemsets"]) > 0
    assert config.DEFAULT_MIN_SUPPORT == 0.05


@pytest.mark.parametrize("bad", [0, -0.5, 1.5, "x"])
def test_invalid_min_confidence_rejected(bad):
    itemsets = apriori.find_frequent_itemsets(_transactions(), min_support=0.4)
    with pytest.raises(ValueError):
        apriori.mine_association_rules(itemsets, min_confidence=bad)


@pytest.mark.parametrize("bad", [-0.1, "x"])
def test_invalid_min_lift_rejected(bad):
    itemsets = apriori.find_frequent_itemsets(_transactions(), min_support=0.4)
    with pytest.raises(ValueError):
        apriori.mine_association_rules(itemsets, min_lift=bad)


# ---------------------------------------------------------------------------
# run_apriori orchestration and helpers
# ---------------------------------------------------------------------------


def test_run_apriori_returns_documented_schema():
    result = apriori.run_apriori(_transactions(), min_support=0.4)
    assert set(result) == {"frequent_itemsets", "rules"}
    assert list(result["frequent_itemsets"].columns) == apriori.FREQUENT_ITEMSETS_COLUMNS
    assert list(result["rules"].columns) == apriori.RULES_COLUMNS
    assert len(result["rules"]) == 6


def test_run_apriori_is_deterministic():
    first = apriori.run_apriori(_transactions(), min_support=0.4)
    second = apriori.run_apriori(_transactions(), min_support=0.4)
    pd.testing.assert_frame_equal(first["frequent_itemsets"], second["frequent_itemsets"])
    pd.testing.assert_frame_equal(first["rules"], second["rules"])


def test_rules_relevant_to_courses():
    result = apriori.run_apriori(_transactions(), min_support=0.4)
    rules = result["rules"]

    relevant = apriori.rules_relevant_to_courses(rules, {"C01", "C02"})
    # Every rule whose antecedent is inside {C01, C02}: the four rules
    # sourced from C01 or C02 (antecedents are single courses here).
    assert len(relevant) == 4
    for row in relevant.itertuples(index=False):
        assert set(row.antecedents) <= {"C01", "C02"}

    none = apriori.rules_relevant_to_courses(rules, {"C04"})
    assert none.empty


def test_itemset_to_names():
    courses = pd.DataFrame(
        {"course_id": ["C01", "C02"], "course_name": ["Intro", "Python"]}
    )
    text = apriori.itemset_to_names(frozenset({"C02", "C01"}), courses)
    assert text == "Intro (C01) + Python (C02)"


def test_rules_frame_summary():
    result = apriori.run_apriori(_transactions(), min_support=0.4)
    summary = apriori.rules_frame_summary(result)
    assert summary == {"n_itemsets": 6, "n_rules": 6, "min_itemset_size": 2}
