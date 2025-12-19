from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt


def plot_overview_and_zoom(
    *,
    x_over: pd.DatetimeIndex,
    y_over: pd.Series,
    x_zoom: pd.DatetimeIndex,
    y_zoom: pd.Series,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    title_over: str,
    title_zoom: str,
    ylabel: str,
) -> "plt.Figure":
    """
    Two stacked charts:
      1) overview with highlighted window [window_start, window_end]
      2) zoomed view (app timeframe)

    Returns a matplotlib Figure (caller saves via save_fig_png()).
    """
    fig, (ax1, ax2) = plt.subplots(figsize=(9, 7.2), nrows=2)

    # --- Overview ---
    ax1.plot(x_over, y_over)
    ax1.set_title(title_over)
    ax1.set_ylabel(ylabel)
    ax1.grid(True, alpha=0.3)

    # window highlight
    ax1.axvspan(window_start, window_end, alpha=0.15)
    ax1.axvline(window_start, linewidth=1.0)
    ax1.axvline(window_end, linewidth=1.0)

    # --- Zoom ---
    ax2.plot(x_zoom, y_zoom)
    ax2.set_title(title_zoom)
    ax2.set_ylabel(ylabel)
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def should_use_overview(
    *,
    provider_start: pd.Timestamp,
    provider_end: pd.Timestamp,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    ratio_threshold: float = 1.2,
) -> bool:
    prov_days = max(1, (provider_end - provider_start).days)
    win_days = max(1, (window_end - window_start).days)
    return (prov_days / win_days) >= ratio_threshold


def plot_overview_and_zoom_single(
    *,
    series_over: pd.Series,
    series_zoom: pd.Series,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    title_over: str,
    title_zoom: str,
    ylabel: str,
) -> "plt.Figure":
    fig, (ax1, ax2) = plt.subplots(figsize=(9, 7.2), nrows=2)

    # Overview
    ax1.plot(series_over.index, series_over.values)
    ax1.set_title(title_over)
    ax1.set_ylabel(ylabel)
    ax1.grid(True, alpha=0.3)

    ax1.axvspan(window_start, window_end, alpha=0.15)
    ax1.axvline(window_start, linewidth=1.0)
    ax1.axvline(window_end, linewidth=1.0)

    # Zoom
    ax2.plot(series_zoom.index, series_zoom.values)
    ax2.set_title(title_zoom)
    ax2.set_ylabel(ylabel)
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_overview_and_zoom_two_lines(
    *,
    df_over: pd.DataFrame,
    df_zoom: pd.DataFrame,
    col1: str,
    col2: str,
    label1: str,
    label2: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    title_over: str,
    title_zoom: str,
    ylabel: str,
    regime_text: str | None = None,
) -> "plt.Figure":
    fig, (ax1, ax2) = plt.subplots(figsize=(9, 7.2), nrows=2)

    # Overview
    ax1.plot(df_over.index, df_over[col1], color="tab:orange", label=label1, linewidth=2.0)
    ax1.plot(df_over.index, df_over[col2], color="tab:blue", label=label2, linewidth=2.0)
    ax1.set_title(title_over)
    ax1.set_ylabel(ylabel)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", frameon=False)

    ax1.axvspan(window_start, window_end, alpha=0.15)
    ax1.axvline(window_start, linewidth=1.0)
    ax1.axvline(window_end, linewidth=1.0)

    if regime_text:
        ax1.text(
            0.01, 0.98,
            regime_text,
            transform=ax1.transAxes,
            va="top", ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff4e5", edgecolor="#fbbc04", alpha=0.95),
        )

    # Zoom
    ax2.plot(df_zoom.index, df_zoom[col1], color="tab:orange", label=label1, linewidth=2.0)
    ax2.plot(df_zoom.index, df_zoom[col2], color="tab:blue", label=label2, linewidth=2.0)
    ax2.set_title(title_zoom)
    ax2.set_ylabel(ylabel)
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    return fig


def plot_overview_and_zoom_dual_axis(
    *,
    df_over: pd.DataFrame,
    df_zoom: pd.DataFrame,
    left_col: str,
    right_col: str,
    left_label: str,
    right_label: str,
    left_ylabel: str,
    right_ylabel: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    title_over: str,
    title_zoom: str,
    badge_text: str | None = None,
    left_color: str = "tab:orange",
    right_color: str = "tab:blue",
) -> "plt.Figure":
    fig, (ax1, ax3) = plt.subplots(figsize=(9, 7.2), nrows=2)

    # --- Overview (top) ---
    ax2 = ax1.twinx()

    l1, = ax1.plot(df_over.index, df_over[left_col], color=left_color, label=left_label, linewidth=2.0)
    l2, = ax2.plot(df_over.index, df_over[right_col], color=right_color, label=right_label, linewidth=2.0)

    ax1.set_title(title_over)
    ax1.set_ylabel(left_ylabel, color=left_color)
    ax1.tick_params(axis="y", labelcolor=left_color)
    ax2.set_ylabel(right_ylabel, color=right_color)
    ax2.tick_params(axis="y", labelcolor=right_color)
    ax1.grid(True, alpha=0.3)

    ax1.axvspan(window_start, window_end, alpha=0.15)
    ax1.axvline(window_start, linewidth=1.0)
    ax1.axvline(window_end, linewidth=1.0)

    if badge_text:
        ax1.text(
            0.01, 0.98,
            badge_text,
            transform=ax1.transAxes,
            va="top", ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#e6f4ea", edgecolor="#34a853", alpha=0.95),
        )

    ax1.legend(handles=[l1, l2], loc="upper left", frameon=False)

    # --- Zoom (bottom) ---
    ax4 = ax3.twinx()

    z1, = ax3.plot(df_zoom.index, df_zoom[left_col], color=left_color, label=left_label, linewidth=2.0)
    z2, = ax4.plot(df_zoom.index, df_zoom[right_col], color=right_color, label=right_label, linewidth=2.0)

    ax3.set_title(title_zoom)
    ax3.set_xlabel("Date")
    ax3.set_ylabel(left_ylabel, color=left_color)
    ax3.tick_params(axis="y", labelcolor=left_color)
    ax4.set_ylabel(right_ylabel, color=right_color)
    ax4.tick_params(axis="y", labelcolor=right_color)
    ax3.grid(True, alpha=0.3)

    ax3.legend(handles=[z1, z2], loc="upper left", frameon=False)

    fig.tight_layout()
    return fig
