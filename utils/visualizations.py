"""
Plotly chart builders used by Streamlit pages.

Thin wrappers so pages share one consistent look (accent color, clean
axes, no chart junk) instead of repeating plotly boilerplate.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.ui import ACCENT, MUTED


def _base_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(size=12, color=MUTED),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#F3F4F6")
    return fig


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    color: str | None = None,
    horizontal: bool = False,
    height: int = 320,
) -> None:
    """Single-series bar chart; `horizontal` swaps axes for long labels."""
    if df.empty:
        return
    orientation = "h" if horizontal else "v"
    fig = px.bar(
        df,
        x=y if horizontal else x,
        y=x if horizontal else y,
        orientation=orientation,
        color=color,
        title=title,
        color_discrete_sequence=[ACCENT] if color else None,
    )
    st.plotly_chart(_base_layout(fig, height), use_container_width=True)


def donut_chart(
    names: list[str],
    values: list[float],
    title: str = "",
    height: int = 300,
) -> None:
    fig = go.Figure(
        go.Pie(
            labels=names,
            values=values,
            hole=0.55,
            marker_colors=[ACCENT] + px.colors.qualitative.Set2[1:],
            textinfo="percent",
            textfont_size=11,
        )
    )
    fig.update_layout(title=title, height=height, margin=dict(t=40, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)


def grouped_metric_chart(
    df: pd.DataFrame,
    metric_cols: list[str],
    title: str = "",
    height: int = 340,
) -> None:
    """Grouped bar chart: one bar group per algorithm for several metrics."""
    if df.empty:
        return
    fig = px.bar(
        df.melt(id_vars=["algorithm"], value_vars=metric_cols),
        x="algorithm",
        y="value",
        color="variable",
        barmode="group",
        title=title,
        labels={"value": "score", "variable": "metric"},
    )
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(size=11, color=MUTED),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(range=[0, 1]),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#F3F4F6")
    st.plotly_chart(fig, use_container_width=True)
