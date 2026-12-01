"""
Step 4 - Exploratory data analysis.

Input : data/processed/plans_enriched.csv
Output: figures/eda/*.png  +  printed summary

Figures
    01_target.png              - planning-stage distribution
    02_leakage.png             - date columns vs. stage (why they are excluded)
    03_plan_timing.png         - when plans entered the process, by stage (plan-age effect)
    04_units.png               - plan size (housing units) by outcome
    05_rates_categorical.png   - approval rate by developer / municipal type / district / settlement type
    06_numeric_by_class.png    - settlement features by outcome
    07_map.png                 - location of plans, by outcome
    08_correlation.png         - correlation between numeric features
    09_missing.png             - missing values
"""

### CODE BY CLAUDE ###
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "plans_enriched.csv"
OUT = ROOT / "figures" / "eda"

# ---- palette (reference categorical slots 1-3, light mode) and text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLORS = {"Approved": BLUE, "In process": ORANGE}
STAGE_COLORS = {"threshold": ORANGE, "deposit": AQUA, "approved": BLUE}
STAGE_ORDER = ["threshold", "deposit", "approved"]

DISTRICTS = {1: "Jerusalem", 2: "North", 3: "Haifa", 4: "Center", 5: "Tel Aviv", 6: "South", 7: "Judea & Samaria"}
MUNI = {"city": "City", "local_council": "Local council", "rc_locality": "Locality in RC",
        "regional_council": "Regional council"}
DEVELOPERS = {"rmi": "RMI", "housing_ministry": "Housing ministry", "local_authority": "Local authority",
              "unknown": "Not recorded", "dira_lehaskir": "Dira Lehaskir", "moshav_kibbutz": "Moshav/kibbutz",
              "private": "Private"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  saved", name)


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date_threshold", "date_deposit", "date_approval"])
    df["outcome"] = np.where(df["is_approved"] == 1, "Approved", "In process")
    df["district_name"] = df["district"].map(DISTRICTS)
    df["muni_name"] = df["muni_type"].map(MUNI)
    df["developer_name"] = df["developer"].map(DEVELOPERS)
    # settlement type of a single-settlement plan; regional councils get their own group
    df["settlement_type"] = np.select(
        [df["muni_type"] == "regional_council", df["is_urban"] == 1, df["is_moshav"] == 1, df["is_kibbutz"] == 1],
        ["Regional council", "Urban", "Moshav", "Kibbutz"], default="Other rural")
    return df


# ------------------------------------------------------------------ figures
def fig_target(df):
    counts = df["stage"].value_counts().reindex(STAGE_ORDER)
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(STAGE_ORDER, counts, color=[STAGE_COLORS[s] for s in STAGE_ORDER], height=0.6)
    for b, v in zip(bars, counts):
        ax.text(b.get_width() + 10, b.get_y() + b.get_height() / 2, f"{v}  ({v / len(df):.0%})",
                va="center", color=INK)
    ax.set_yticks(range(3), ["Threshold", "Deposit", "Approved (in force)"])
    ax.set_xlabel("Number of plans")
    ax.set_title("Planning stage of the 1,112 plans")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.22)
    save(fig, "01_target.png")


def fig_leakage(df):
    cols = {"date_threshold": "Threshold date", "date_deposit": "Deposit date", "date_approval": "Approval date"}
    share = pd.DataFrame({lab: df.groupby("stage")[c].apply(lambda s: s.notna().mean())
                          for c, lab in cols.items()}).reindex(STAGE_ORDER)
    share["RMI link"] = df.groupby("stage")["has_rmi_link"].mean().reindex(STAGE_ORDER)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    im = ax.imshow(share.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(share.shape[1]), share.columns)
    ax.set_yticks(range(3), ["Threshold", "Deposit", "Approved"])
    ax.grid(False)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.55 else INK)
    ax.set_title("Share of plans with each field filled, by stage\n"
                 "Approval date and RMI link reveal the stage → excluded from features")
    fig.colorbar(im, ax=ax, fraction=0.03, format=lambda x, _: f"{x:.0%}")
    save(fig, "02_leakage.png")


def fig_timing(df):
    # year the plan entered the pipeline: earliest known date
    first = df[["date_threshold", "date_deposit", "date_approval"]].min(axis=1).dt.year
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.arange(1955, 2020, 2)
    ax.hist([first[df["outcome"] == k].dropna() for k in CLASS_COLORS], bins=bins, stacked=True,
            color=list(CLASS_COLORS.values()), label=list(CLASS_COLORS), edgecolor="white", linewidth=0.6)
    ax.set_xlabel("Year of the plan's earliest recorded date")
    ax.set_ylabel("Number of plans")
    ax.set_title("Plans still in process are all recent – plan age is a confounder")
    ax.legend()
    save(fig, "03_plan_timing.png")


def fig_units(df):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    # histogram of log10(units): equal-width bins in log space, so densities are comparable
    bins = np.linspace(0, np.log10(df["housing_units"].max()) + 0.1, 30)
    for label, color in CLASS_COLORS.items():
        sub = df.loc[df["outcome"] == label, "housing_units"]
        ax.hist(np.log10(sub), bins=bins, density=True, histtype="step", linewidth=2, color=color,
                label=f"{label} (median {sub.median():.0f})")
    ax.set_xticks(range(5), ["1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("Housing units in the plan (log scale)")
    ax.set_ylabel("Share of plans (density)")
    ax.set_title("Plans still in process are much larger")
    ax.legend()
    save(fig, "04_units.png")


def fig_rates(df):
    overall = df["is_approved"].mean()
    groups = [("developer_name", "Developer"), ("muni_name", "Municipal type"),
              ("district_name", "District"), ("settlement_type", "Settlement type")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, (col, title) in zip(axes.flat, groups):
        g = df.groupby(col)["is_approved"].agg(["mean", "size"])
        g = g[g["size"] >= 10].sort_values("mean")  # hide tiny groups
        ax.barh(g.index, g["mean"], color=BLUE, height=0.6)
        for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(m + 0.01, i, f"{m:.0%}  (n={n})", va="center", fontsize=9, color=INK)
        ax.axvline(overall, color=INK2, linestyle="--", linewidth=1)
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Approval rate by group (dashed line = overall {overall:.0%}; groups with n<10 hidden)",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "05_rates_categorical.png")


def fig_numeric(df):
    feats = [("log_population", "Population (log)"), ("socio_cluster", "Socio-economic cluster"),
             ("share_arab", "Share Arab population"), ("altitude", "Altitude (m)"),
             ("welfare_rate", "Welfare recipients per capita"), ("y", "North–south coordinate (ITM y)")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5))
    for ax, (col, title) in zip(axes.flat, feats):
        data = [df.loc[df["outcome"] == k, col].dropna() for k in CLASS_COLORS]
        bp = ax.boxplot(data, tick_labels=list(CLASS_COLORS), patch_artist=True, widths=0.5,
                        medianprops={"color": INK, "linewidth": 1.5}, flierprops={"markersize": 3, "alpha": 0.4})
        for patch, color in zip(bp["boxes"], CLASS_COLORS.values()):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
            patch.set_edgecolor("white")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Settlement features by outcome", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "06_numeric_by_class.png")


def fig_map(df):
    fig, ax = plt.subplots(figsize=(4.5, 8))
    for label, color in [("Approved", BLUE), ("In process", ORANGE)]:  # in-process drawn on top
        sub = df[df["outcome"] == label]
        ax.scatter(sub["x"], sub["y"], s=np.clip(np.sqrt(sub["housing_units"]) * 2, 8, 200), color=color,
                   alpha=0.6, edgecolor="white", linewidth=0.6, label=label)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Plan locations (settlement centroid)\nmarker size = housing units")
    ax.legend(loc="upper left")
    save(fig, "07_map.png")


def fig_corr(df):
    cols = {"log_units": "Housing units (log)", "log_population": "Population (log)", "share_arab": "Share Arab",
            "is_jewish": "Jewish settlement", "socio_cluster": "Socio-econ. cluster", "welfare_rate": "Welfare rate",
            "altitude": "Altitude", "x": "x (east)", "y": "y (north)", "founded": "Founding year",
            "is_urban": "Urban", "is_moshav": "Moshav", "is_kibbutz": "Kibbutz", "n_localities": "No. localities",
            "moch_units": "MoCH units", "is_tamal": "VATMAL plan", "kw_expansion": "'Expansion' in name",
            "is_approved": "APPROVED (target)"}
    corr = df[list(cols)].corr().rename(index=cols, columns=cols)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), corr.index)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title("Pearson correlation between numeric features")
    save(fig, "08_correlation.png")


def fig_missing(df):
    feature_cols = ["founded", "moch_mean_floors", "moch_first_year", "welfare_rate", "socio_cluster",
                    "altitude", "population", "district"]
    miss = df[feature_cols].isna().mean().sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.barh(miss.index, miss.values, color=BLUE, height=0.6)
    for i, v in enumerate(miss.values):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_title("Share of missing values (enrichment features)")
    ax.grid(axis="y", visible=False)
    save(fig, "09_missing.png")


def summary(df):
    print("\n=== Summary ===")
    print(f"rows: {len(df)}   approved: {df['is_approved'].mean():.1%}")
    print("\nMedian by outcome:")
    cols = ["housing_units", "population", "socio_cluster", "altitude", "share_arab", "welfare_rate", "y"]
    print(df.groupby("outcome")[cols].median().round(2).T.to_string())
    first = df[["date_threshold", "date_deposit", "date_approval"]].min(axis=1).dt.year
    print("\nEarliest-date year by outcome:")
    print(first.groupby(df["outcome"]).describe()[["min", "25%", "50%", "max"]].to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    fig_target(df)
    fig_leakage(df)
    fig_timing(df)
    fig_units(df)
    fig_rates(df)
    fig_numeric(df)
    fig_map(df)
    fig_corr(df)
    fig_missing(df)
    summary(df)


if __name__ == "__main__":
    main()
####
