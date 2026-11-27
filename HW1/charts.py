"""Apply the AutoValue Plotly theme and render accessible figures."""

from collections.abc import Iterable
from textwrap import wrap

import plotly.graph_objects as go
import streamlit as st

GOLD = "#B0823A"
GRAPHITE = "#121820"
PAPER = "#F4F3EE"
BLUE = "#587686"
COLORS = [GOLD, BLUE, "#929B83", "#A87B6A", "#737387"]

TITLE_SIZE = 20
AXIS_TITLE_SIZE = 16
TICK_SIZE = 14
DETAIL_SIZE = 15


def wrap_labels(labels: Iterable[str], width: int = 18) -> list[str]:
    """Wrap long category labels for narrow Plotly charts."""
    return ["<br>".join(wrap(label, width=width)) for label in labels]


def style(figure: go.Figure, height: int = 420) -> go.Figure:
    """Apply shared typography, colors and spacing in place.

    Args:
        figure: Plotly figure to style.
        height: Chart height in pixels.

    Returns:
        The styled figure.
    """
    figure.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(
            family="Manrope, sans-serif", size=TICK_SIZE, color=GRAPHITE
        ),
        title=dict(
            font_size=TITLE_SIZE,
            x=0.04,
            xanchor="left",
            y=1,
            yanchor="top",
            pad_t=27,
        ),
        modebar=dict(bgcolor=PAPER, color=BLUE, activecolor=GRAPHITE),
        colorway=COLORS,
        margin=dict(l=16, r=18, t=78, b=figure.layout.margin.b or 50),
        separators=", ",
        hoverlabel=dict(
            bgcolor=GRAPHITE, font_color=PAPER, font_size=DETAIL_SIZE
        ),
        legend=dict(
            title_text="",
            font_size=DETAIL_SIZE,
            orientation="h",
            x=0,
            y=-0.23,
            yanchor="top",
        ),
    )
    axis_style = {
        "gridcolor": "#DFE1DC",
        "zerolinecolor": "#ADB4B6",
        "automargin": True,
        "title_font_size": AXIS_TITLE_SIZE,
        "title_standoff": 10,
        "tickfont_size": TICK_SIZE,
        "ticklabelstandoff": 4,
    }
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style)
    figure.update_coloraxes(colorbar_tickfont_size=TICK_SIZE)
    figure.update_traces(
        colorbar_tickfont_size=TICK_SIZE,
        selector={"type": "heatmap"},
    )
    return figure


def show(
    figure: go.Figure,
    alt: str,
    key: str,
    height: int = 420,
    *,
    stretch_height: bool = False,
) -> None:
    """Render a styled chart with accessible text and standard controls."""
    st.plotly_chart(
        style(figure, height),
        theme=None,
        width="stretch",
        height="stretch" if stretch_height else "content",
        key=key,
        alt=alt,
        config={
            "displaylogo": False,
            "scrollZoom": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            "toImageButtonOptions": {
                "filename": "autovalue-chart",
                "scale": 2,
            },
        },
    )
