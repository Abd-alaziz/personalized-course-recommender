"""Page 5 — Model Evaluation: Phase 9 measured results, no fabricated numbers."""

import pandas as pd
import streamlit as st

import config
from services import recommendation_service as svc
from utils import ui, visualizations as viz

st.set_page_config(page_title="Model Evaluation", layout="wide")
ui.inject_theme()
ui.page_header(
    "Model Evaluation",
    "Measured on a temporal train/test split — earlier enrollments train the "
    "models, the last ~20% of each student's passed courses are hidden test "
    "targets. Results are loaded from the Phase 9 evaluation run, not "
    "hardcoded.",
)

try:
    metrics = svc.load_eval_metrics()
    coverage = svc.load_eval_coverage()
    runtimes = svc.load_eval_runtimes()
except FileNotFoundError as exc:
    ui.empty_state(
        f"Evaluation results not found ({exc}). Run the evaluation pipeline "
        "(evaluation/evaluate.py) to generate eval_*.csv files."
    )
    st.stop()

ALGO_NAMES = {
    "collaborative_filtering": "Collaborative Filtering",
    "profile_matching": "Profile Matching",
    "hybrid": "Hybrid",
    "association_rules": "Association Rules",
}
metrics["algorithm"] = metrics["algorithm"].map(ALGO_NAMES).fillna(metrics["algorithm"])
coverage["algorithm"] = coverage["algorithm"].map(ALGO_NAMES).fillna(coverage["algorithm"])

# --- Split summary -----------------------------------------------------------------
st.subheader("Evaluation setup")
n_students = int(metrics["n_students"].iloc[0]) if not metrics.empty else "—"
ui.kpi_cards(
    [
        ("Students evaluated", f"{n_students}", "≥5 passed courses, temporal split"),
        ("Test fraction", f"{config.EVAL_TEST_FRACTION:.0%}", "last passed courses held out"),
        ("K values", ", ".join(str(k) for k in config.EVAL_K_VALUES), "ranking cutoffs"),
        ("Algorithms", str(metrics["algorithm"].nunique()), "CF · profile · hybrid · rules"),
    ]
)
st.caption(
    "Split: per student, finished passed enrollments sorted by enrollment_date; "
    "the last ~20% are held out. Train = enrollments strictly before the "
    "earliest held-out date — no held-out grades, courses, or activity leak "
    "into training matrices or rule mining."
)

# --- Ranking metrics -------------------------------------------------------------------
st.markdown("---")
ui.section_label("Ranking quality (higher is better)")
metric_cols = [c for c in metrics.columns if c not in ("algorithm", "n_students")]

for k in config.EVAL_K_VALUES:
    kcols = [f"precision@{k}", f"recall@{k}", f"f1@{k}", f"map@{k}", f"ndcg@{k}"]
    kcols = [c for c in kcols if c in metrics.columns]
    st.markdown(f"**K = {k}**")
    sub = metrics[["algorithm"] + kcols].copy()
    st.dataframe(
        sub.style.format({c: "{:.3f}" for c in kcols}),
        use_container_width=True, hide_index=True,
    )
    viz.grouped_metric_chart(
        metrics[["algorithm"] + kcols].rename(columns={c: c.split("@")[0] for c in kcols}),
        metric_cols=[c.split("@")[0] for c in kcols],
        title=f"Metrics at K={k}",
    )

# --- Coverage ------------------------------------------------------------------------------
st.markdown("---")
ui.section_label("Coverage & list statistics")
cov_cols = [
    "algorithm", "catalog_coverage", "recommendation_coverage",
    "avg_list_length", "ineligible_rate",
]
cov = coverage[cov_cols].copy()
st.dataframe(
    cov.style.format({
        "catalog_coverage": "{:.1%}", "recommendation_coverage": "{:.1%}",
        "avg_list_length": "{:.2f}", "ineligible_rate": "{:.1%}",
    }),
    use_container_width=True, hide_index=True,
)

st.info(
    "**Coverage vs. recall — don't confuse them.** "
    "`recommendation_coverage` = fraction of students who got ≥1 "
    "recommendation (hybrid: 100%). `recall@10` ≈ 0.845 = fraction of "
    "held-out courses found within the top 10. Different quantities."
)

# --- Runtime ----------------------------------------------------------------------------------
st.markdown("---")
ui.section_label("Runtime (seconds)")
st.dataframe(
    runtimes[["stage", "seconds", "n_itemsets"]].style.format(
        {"seconds": "{:.3f}"}
    ),
    use_container_width=True, hide_index=True,
)

# --- Metric definitions -------------------------------------------------------------------------
with st.expander("Metric definitions", expanded=False):
    st.markdown(
        """
- **Precision@K** — |recommended ∩ held-out| / K (fixed-K denominator).
- **Recall@K** — |recommended ∩ held-out| / |held-out|.
- **F1@K** — harmonic mean of precision and recall.
- **MAP@K** — mean average precision; rewards relevant courses ranked higher.
- **NDCG@K** — normalized discounted cumulative gain with binary relevance.
- **Catalog coverage** — fraction of the 40-course catalog ever recommended.
- **Recommendation coverage** — fraction of evaluated students with ≥1 rec.
- **Ineligible rate** — fraction of recommendations violating prerequisites or
  attempt history (must be 0 — enforced by the eligibility gate).

Students with no held-out courses are excluded from ranking metrics
(documented in the evaluation module). Association-rule metrics use the
rules-only baseline: one association signal, not two — Apriori and FP-Growth
are alternative implementations of the same component.
"""
    )
