"""
Shared renderer for recommendation explanations (pages 3 and 8).

Renders the dict produced by
services.recommendation_explanation.explain_recommendation() — keeps the
explanation UI identical wherever it appears.
"""

import pandas as pd
import streamlit as st

from services import recommendation_explanation as explain
from utils import ui

ALGO_TITLES = {
    "collaborative_filtering": "Collaborative filtering",
    "association_rules": "Association rules",
    "profile_matching": "Profile matching",
}


def show_explanation(
    student_id: str, course_id: str, expanded: bool = False, compact: bool = False
) -> None:
    """Expandable 'Why is this course recommended?' panel.

    compact=True renders only reasons, the top association rule, and
    missing signals — used on the dashboard where space is tight.
    """
    title = "Why this pick?" if compact else "Why is this course recommended?"
    with st.expander(title, expanded=expanded):
        info = explain.explain_recommendation(student_id, course_id)
        if not info.get("recommended"):
            ui.empty_state(info.get("reason", "No explanation available."))
            return

        # --- reasons ---------------------------------------------------------
        if info["reasons"]:
            st.markdown("**Main reasons**")
            for reason in info["reasons"]:
                st.markdown(f"- {reason}")
        else:
            st.caption(info["engine_explanation"])

        if compact:
            if info["association_rules"]:
                top = info["association_rules"][0]
                st.caption(
                    f"Top rule: {top['antecedent']} → this course "
                    f"(lift {top['lift']:.2f})"
                )
            for msg in info["missing_signals"]:
                st.caption(f"• {msg}")
            return

        # --- hybrid contribution ---------------------------------------------
        st.markdown("**Score composition** (weighted contribution to final score)")
        comp_rows = []
        for algo, c in info["components"].items():
            comp_rows.append(
                {
                    "Algorithm": ALGO_TITLES[algo],
                    "Normalized score": round(c["normalized_score"], 3),
                    "Weight": c["weight"],
                    "Weight share": f"{c['weight_share']:.0%}",
                    "Contribution": round(c["contribution"], 2),
                    "Status": "used" if c["available"] else "unavailable",
                }
            )
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(
            comp_df.style.format({"Contribution": "{:.2f}"}),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            f"Final score {info['final_score']:.2f} = sum of contributions "
            "(weights renormalize over available signals only)."
        )

        # --- profile breakdown --------------------------------------------------
        if info["profile_breakdown"]:
            st.markdown("**Profile match factors**")
            prof_rows = [
                {
                    "Factor": v["label"],
                    "Component score": round(v["value"], 3),
                    "Weight": v["weight"],
                    "Share of profile score": f"{v['share_of_profile_score']:.0%}",
                }
                for v in info["profile_breakdown"].values()
            ]
            st.dataframe(
                pd.DataFrame(prof_rows),
                use_container_width=True, hide_index=True,
            )

        # --- association rules -----------------------------------------------------
        st.markdown("**Association-rule evidence**")
        if info["association_rules"]:
            rule_rows = [
                {
                    "Rule": f"{r['antecedent']} → {r['consequent']}",
                    "Support": round(r["support"], 3),
                    "Confidence": round(r["confidence"], 3),
                    "Lift": round(r["lift"], 2),
                }
                for r in info["association_rules"]
            ]
            st.dataframe(
                pd.DataFrame(rule_rows),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                f"{info['n_supporting_rules']} supporting rule(s) mined from "
                "the full dataset; only rules whose antecedent you have "
                "passed are shown."
            )
        else:
            st.caption("No supporting association rules for this course.")

        # --- eligibility ----------------------------------------------------------------
        elig = info["eligibility"]
        if elig["prerequisites"]:
            status = "✅ met" if elig["prerequisites_met"] else "❌ unmet"
            st.markdown(
                f"**Prerequisites:** {'; '.join(elig['prerequisites'])} — {status}"
            )
        else:
            st.markdown("**Prerequisites:** none required")
        st.caption(
            "Never attempted" if not elig["previously_attempted"]
            else "⚠️ Previously attempted"
        )

        # --- missing signals ---------------------------------------------------------------
        if info["missing_signals"]:
            st.markdown("**Unavailable signals**")
            for msg in info["missing_signals"]:
                st.caption(f"• {msg}")
