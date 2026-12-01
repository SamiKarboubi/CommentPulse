"""PNG chart rendering.

Uses matplotlib's object API (Figure) instead of pyplot, so rendering is
thread-safe under a multi-threaded WSGI server and needs no display.
"""

from __future__ import annotations

import io

import pandas as pd
from matplotlib.figure import Figure
from wordcloud import WordCloud

from src.utils.text import preprocess_comment

COLORS = {"1": "#22c55e", "0": "#94a3b8", "-1": "#ef4444"}
NAMES = {"1": "Positive", "0": "Neutral", "-1": "Negative"}
TEXT_COLOR = "#e5e5e5"
GRID_COLOR = "#2a2a2a"
# Light tones that stay readable on the extension's dark background.
WORD_PALETTE = ["#ff3b3b", "#ff7a7a", "#fca5a5", "#f1f1f1", "#cbd5e1", "#94a3b8"]


def _to_png(fig: Figure) -> io.BytesIO:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", transparent=True, bbox_inches="tight", dpi=120)
    buffer.seek(0)
    return buffer


def sentiment_donut(counts: dict[str, int]) -> io.BytesIO:
    keys = [key for key in ("1", "0", "-1") if counts.get(key, 0) > 0]
    if not keys:
        raise ValueError("Sentiment counts sum to zero")

    fig = Figure(figsize=(4, 4))
    ax = fig.subplots()
    ax.pie(
        [counts[key] for key in keys],
        labels=[NAMES[key] for key in keys],
        colors=[COLORS[key] for key in keys],
        autopct="%1.0f%%",
        startangle=90,
        pctdistance=0.78,
        wedgeprops={"width": 0.42, "edgecolor": "#0f0f0f", "linewidth": 2},
        textprops={"color": TEXT_COLOR, "fontsize": 10},
    )
    total = sum(counts.get(key, 0) for key in keys)
    ax.text(0, 0, f"{total}\ncomments", ha="center", va="center", color=TEXT_COLOR, fontsize=12)
    ax.axis("equal")
    return _to_png(fig)


def word_cloud(comments: list[str]) -> io.BytesIO:
    text = " ".join(preprocess_comment(comment) for comment in comments)
    if not text.strip():
        raise ValueError("No words left to draw after cleaning")

    cloud = WordCloud(
        width=800,
        height=400,
        mode="RGBA",
        background_color=None,
        color_func=lambda *args, random_state=None, **kwargs: random_state.choice(WORD_PALETTE),
        random_state=42,
        max_words=120,
        collocations=False,
    ).generate(text)

    buffer = io.BytesIO()
    cloud.to_image().save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def sentiment_trend(points: list[dict]) -> io.BytesIO:
    """Share of each sentiment over time. `points` = [{"published_at", "sentiment"}]."""
    df = pd.DataFrame(points)
    if df.empty or not {"published_at", "sentiment"} <= set(df.columns):
        raise ValueError("No timestamped sentiment data provided")

    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
    df = df.dropna(subset=["published_at", "sentiment"])
    df = df[df["sentiment"].isin([-1, 0, 1])]
    if df.empty:
        raise ValueError("No valid timestamped sentiment data provided")

    span_days = (df["published_at"].max() - df["published_at"].min()).days
    freq, label = ("D", "Day") if span_days <= 60 else ("MS", "Month")

    grouped = (
        df.set_index("published_at")
        .groupby([pd.Grouper(freq=freq), "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=[1, 0, -1], fill_value=0)
    )
    shares = grouped.div(grouped.sum(axis=1).replace(0, 1), axis=0) * 100

    fig = Figure(figsize=(7, 3.2))
    ax = fig.subplots()
    for value in (1, 0, -1):
        key = str(value)
        ax.plot(
            shares.index,
            shares[value],
            marker="o",
            markersize=3,
            linewidth=2,
            color=COLORS[key],
            label=NAMES[key],
        )

    ax.set_ylim(0, 100)
    ax.set_ylabel("% of comments", color=TEXT_COLOR)
    ax.set_xlabel(label, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax.grid(color=GRID_COLOR, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.legend(
        frameon=False,
        labelcolor=TEXT_COLOR,
        fontsize=8,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
    )
    fig.autofmt_xdate()
    return _to_png(fig)
