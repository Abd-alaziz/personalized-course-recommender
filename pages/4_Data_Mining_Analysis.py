"""Page 4 — Data Mining Analysis: Apriori vs FP-Growth comparison."""

import pandas as pd
import streamlit as st

import config
from services import recommendation_service as svc
from utils import ui, visualizations as viz

st.set_page_config(page_title="Data Mining Analysis", layout="wide")
ui.inject_theme()
ui.page_header(
    "Data Mining Analysis",
    "Apriori and FP-Growth are two implementations of the SAME association-"
    "rule signal — this page compares them, it does not treat them as "
    "independent models.",
)

frames = svc.load_frames()
courses = frames["courses"].set_index("course_id")

def cname(cid: str) -> str:
    if cid in courses.index:
        return f"{cid} {courses.loc[cid, 'course_name']}"
    return cid

# --- Controls -------------------------------------------------------------------
ui.section_label("Mining parameters")
c1, c2, c3 = st.columns(3)
with c1:
    miner = st.selectbox("Algorithm", ["apriori", "fp_growth"],
                         help="Both produce identical rule sets; FP-Growth is "
                              "usually faster on large data — mlxtend's "
                              "implementation is not, on this dataset.")
with c2:
    min_support = st.slider(
        "Min support", 0.20, 0.50, 0.20, 0.01,
        help="Fraction of baskets that must contain an itemset. Floor is "
             "0.20: lower values explode rule counts (0.15 → 560k rules, "
             "~400MB) and take minutes — measured in Phase 4.",
    )
with c3:
    min_lift = st.slider("Min lift (display filter)", 1.0, 3.0, 1.0, 0.1,
                         help="Only show rules with lift ≥ this value.")

result = svc.mine_analysis(min_support, miner)
itemsets = result["frequent_itemsets"]
rules = result["rules"]

ui.kpi_cards(
    [
        ("Frequent itemsets", f"{len(itemsets):,}", f"support ≥ {min_support:.0%}"),
        ("Association rules", f"{len(rules):,}", f"lift ≥ {config.DEFAULT_MIN_LIFT}"),
        ("Transactions", f"{len(svc.course_transactions()):,}", "passed-course baskets"),
        ("Runtime", f"{result['runtime_seconds']:.2f}s", f"{miner} this run"),
    ]
)

st.markdown("---")

# --- Itemset size distribution -----------------------------------------------------
ui.section_label("Frequent itemset sizes")
if not itemsets.empty:
    sizes = itemsets["itemsets"].apply(len).value_counts().sort_index()
    size_df = sizes.rename_axis("itemset_size").reset_index(name="count")
    viz.bar_chart(size_df, x="itemset_size", y="count",
                  title="Itemsets by size")

# --- Top rules ----------------------------------------------------------------------
st.markdown("---")
ui.section_label(f"Association rules (lift ≥ {min_lift:.1f}, top 50 by lift)")
if rules.empty:
    ui.empty_state("No rules survived the thresholds — try a lower min support.")
else:
    top = rules[rules["lift"] >= min_lift].nlargest(50, "lift").copy()
    top["antecedent"] = top["antecedents"].apply(
        lambda t: " + ".join(cname(c) for c in t)
    )
    top["consequent"] = top["consequents"].apply(
        lambda t: " + ".join(cname(c) for c in t)
    )
    show = top[["antecedent", "consequent", "support", "confidence", "lift"]]
    show["support"] = show["support"].round(4)
    show["confidence"] = show["confidence"].round(4)
    show["lift"] = show["lift"].round(3)
    ui.dataframe_with_index_hidden(
        show.rename(columns={
            "antecedent": "If student passed…", "consequent": "…then also passed",
            "support": "Support", "confidence": "Confidence", "lift": "Lift",
        }),
        use_container_width=True, hide_index=True, height=420,
    )

# --- Runtime comparison ----------------------------------------------------------------
st.markdown("---")
ui.section_label("Mining runtime comparison (measured on this dataset)")
try:
    runtimes = svc.load_eval_runtimes()
    mine_rows = runtimes[
        runtimes["stage"].str.contains("itemsets|rules", case=False, na=False)
    ]
    if not mine_rows.empty:
        cmp_df = mine_rows[["stage", "seconds"]].copy()
        viz.bar_chart(cmp_df, x="stage", y="seconds",
                      title="Apriori vs FP-Growth runtime (evaluation split)",
                      horizontal=True)
        st.caption(
            "From the Phase 9 evaluation run on training data. Note mlxtend's "
            "fpgrowth was slower than apriori here — an honest, measured result."
        )
except FileNotFoundError:
    ui.empty_state("Run the evaluation (Phase 9) to populate runtime data.")

# --- Largest itemsets --------------------------------------------------------------------
with st.expander("Inspect largest frequent itemsets", expanded=False):
    big = itemsets.assign(size=itemsets["itemsets"].apply(len))
    big = big.sort_values(["size", "support"], ascending=[False, False]).head(15)
    big["courses"] = big["itemsets"].apply(
        lambda t: " + ".join(cname(c) for c in t)
    )
    ui.dataframe_with_index_hidden(
        big[["courses", "size", "support"]].rename(columns={
            "courses": "Itemset", "size": "Size", "support": "Support"
        }),
        use_container_width=True, hide_index=True,
    )
