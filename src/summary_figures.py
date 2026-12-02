"""Figures for the executive summary (plain labels), saved in results/figures as summary_*.png.

Inputs: results/tables/05_airport_ranking.csv, results/tables/09_profile_costs.csv and the cleaned strikes (2016–2023).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.filters import drop_holdout, filter_rows
from src.plots import CATEGORICAL_COLORS, NEUTRAL_COLOR, SERIES_COLOR, TEXT_COLOR, save_figure, set_plot_style

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
DAMAGE_LEVELS = ["minor", "substantial", "destroyed", "undetermined"]
# Airport names that don't say where the airport is
SHORT_NAMES = {"MEM": "Memphis", "SUX": "Sioux City", "PWM": "Portland, Maine", "MLI": "Quad City, Moline"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def plot_top_airports(ranking, national_rate, n_top=15):
    """Dot plot of the airports with the highest estimated 2023 strike rate, with likely ranges.

    Args:
        ranking: Table 05_airport_ranking (rank, name, locid, rate_per_10k, rate_low, rate_high).
        national_rate: National reported strikes per 10,000 operations in 2023.
        n_top: Number of airports shown.

    Returns:
        Matplotlib figure.
    """
    top = ranking.nsmallest(n_top, "rank").iloc[::-1]
    names = top["name"].str.replace(r" (International |Regional |Municipal )?(Airport|Jetport).*$", "", regex=True)
    names = top["locid"].map(SHORT_NAMES).fillna(names)
    labels = names + " (" + top["locid"] + ")"
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(top))
    ax.hlines(y, top["rate_low"], top["rate_high"], color=SERIES_COLOR, alpha=0.45, lw=3)
    ax.plot(top["rate_per_10k"], y, "o", color=SERIES_COLOR, ms=8)
    ax.axvline(national_rate, color=NEUTRAL_COLOR, ls="--")
    ax.text(national_rate + 0.2, len(top) - 0.6, f"National rate {national_rate:.1f}", color=TEXT_COLOR, va="center")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, None)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Reported strikes per 10,000 take-offs and landings (dot: estimate; bar: likely range)")
    ax.set_title(f"The {n_top} airports with the highest strike rate, 2023")
    return fig


def plot_seasonality(strikes):
    """Share of each year's strikes that falls in each month: all strikes vs damaging strikes.

    Args:
        strikes: Cleaned strike reports (incident_month, damage_level), already restricted to the years shown.

    Returns:
        Matplotlib figure.
    """
    damaging = strikes["damage_level"].isin(DAMAGE_LEVELS)
    share_all = strikes["incident_month"].value_counts(normalize=True).sort_index() * 100
    share_damaging = strikes.loc[damaging, "incident_month"].value_counts(normalize=True).sort_index() * 100
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(MONTHS, share_all.values, "o-", color=SERIES_COLOR, label=f"All strikes ({len(strikes):,})")
    ax.plot(MONTHS, share_damaging.values, "o-", color=CATEGORICAL_COLORS[1],
            label=f"Strikes that caused damage ({damaging.sum():,})")
    ax.set_ylim(0, None)
    ax.set_xlabel("Month")
    ax.set_ylabel("Share of the year's strikes (%)")
    ax.set_title("Strikes peak in summer; damaging strikes peak in April and October (2016–2023)")
    ax.legend(frameon=False, loc="upper left")
    return fig


def plot_cost_shares(profiles):
    """Share of strikes vs share of expected repair cost, by animal size and by flight phase.

    Args:
        profiles: Table 09_profile_costs (size, phase, share_of_strikes, share_of_cost).

    Returns:
        Matplotlib figure.
    """
    phase_names = {"ground": "Ground roll / taxi", "climb/departure": "Take-off climb",
                   "approach/descent": "Approach / landing", "en route/local": "En route"}
    by_size = profiles.groupby("size")[["share_of_strikes", "share_of_cost"]].sum().loc[["Small", "Medium", "Large"]]
    by_size.index = by_size.index + " animals"
    by_phase = profiles.groupby("phase")[["share_of_strikes", "share_of_cost"]].sum().rename(index=phase_names)
    by_phase = by_phase.loc[["Approach / landing", "Ground roll / taxi", "Take-off climb", "En route"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, table, title in zip(axes, [by_size, by_phase], ["By animal size", "By flight phase"]):
        y = np.arange(len(table))[::-1]
        ax.barh(y + 0.2, table["share_of_strikes"] * 100, 0.4, color=NEUTRAL_COLOR, label="Share of strikes")
        ax.barh(y - 0.2, table["share_of_cost"] * 100, 0.4, color=CATEGORICAL_COLORS[1],
                label="Share of repair cost")
        for yi, value in zip(y - 0.2, table["share_of_cost"] * 100):
            ax.text(value + 1, yi, f"{value:.0f}%", va="center", color=TEXT_COLOR, fontsize=9)
        for yi, value in zip(y + 0.2, table["share_of_strikes"] * 100):
            ax.text(value + 1, yi, f"{value:.0f}%", va="center", color=TEXT_COLOR, fontsize=9)
        ax.set_yticks(y, table.index)
        ax.set_xlim(0, 90)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("%")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Where the repair cost comes from (airplane strikes 2016–2023, model-expected cost)")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


if __name__ == "__main__":
    set_plot_style()
    # National rate of the ranking year: sum of strikes over sum of operations across the 516 airports
    ranking = pd.read_csv(TABLES / "05_airport_ranking.csv")
    national_rate = ranking["strikes_2023"].sum() / ranking["operations_2023"].sum() * 1e4
    save_figure(plot_top_airports(ranking, national_rate), "summary_top_airports")

    filter_log = []
    strikes = drop_holdout(pd.read_parquet(ROOT / "data" / "processed" / "strikes_clean.parquet"), filter_log)
    strikes = filter_rows(strikes, strikes["incident_year"] >= 2016, "Years 2016-2023", filter_log)
    save_figure(plot_seasonality(strikes), "summary_seasonality")

    save_figure(plot_cost_shares(pd.read_csv(TABLES / "09_profile_costs.csv")), "summary_cost_shares")
    print(f"national rate 2023: {national_rate:.2f}")
