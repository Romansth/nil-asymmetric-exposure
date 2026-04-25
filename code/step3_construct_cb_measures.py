"""
Step 3: derive team-level variables and conference-level competitive-balance
measures (HHI, Gini, Noll-Scully, top-3 share) from the step 2 panel.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from _pipeline_utils import (
    atomic_write_csv,
    step_banner,
    step_done,
    validate_schema,
    write_provenance,
)

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
INPUT_FILE = PROC_DIR / "step2_panel_with_treatment.csv"

POWER_5 = {"ACC", "Big 12", "Big Ten", "Pac-12", "SEC"}

_t0 = step_banner("step3")


def compute_hhi(values):
    values = values.dropna()
    if len(values) < 2 or values.sum() == 0:
        return np.nan
    shares = values / values.sum()
    return (shares ** 2).sum() * 10000


def compute_gini(values):
    values = values.dropna().sort_values().values
    n = len(values)
    if n < 2 or values.sum() == 0:
        return np.nan
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * values) - (n + 1) * np.sum(values)) / (n * np.sum(values))


def compute_sd(values):
    values = values.dropna()
    if len(values) < 2:
        return np.nan
    return values.std(ddof=1)


def compute_top3_share(values):
    values = values.dropna()
    if len(values) < 3 or values.sum() == 0:
        return np.nan
    sorted_vals = values.sort_values(ascending=False)
    return sorted_vals.iloc[:3].sum() / sorted_vals.sum()


def compute_noll_scully(win_pcts, avg_games):
    win_pcts = win_pcts.dropna()
    if len(win_pcts) < 2 or avg_games < 3:
        return np.nan
    actual_sd = win_pcts.std(ddof=1)
    idealized_sd = 0.5 / np.sqrt(avg_games)
    if idealized_sd == 0:
        return np.nan
    return actual_sd / idealized_sd


# Phase 1: load data and derive team-level variables

print("=" * 70)
print("STEP 3 SCRIPT 1: Construct Derived Variables & CB Measures")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)
validate_schema(
    df,
    ["team", "year", "conference", "StateLawActive", "Amended", "YearsSinceLaw",
     "5stars", "4stars", "total_commits", "log_revenue_2019", "revenue_2019",
     "win_loss_pct", "win_loss_pct_conf", "points", "transfers_in_avg_rating",
     "wins", "losses", "wins_conf", "losses_conf"],
    INPUT_FILE,
)
print(f"\nLoaded: {df.shape[0]} rows, {df.shape[1]} columns")

df["high_star_share"] = np.where(
    df["total_commits"] > 0,
    (df["5stars"] + df["4stars"]) / df["total_commits"],
    np.nan,
)
print(f"high_star_share: mean={df['high_star_share'].mean():.4f}, "
      f"NaN={df['high_star_share'].isna().sum()}")

log_rev_mean = df["log_revenue_2019"].mean()
print(f"log_revenue_2019 mean (non-null): {log_rev_mean:.4f}")
df["log_rev_centered"] = df["log_revenue_2019"] - log_rev_mean

df["high_conference"] = df["conference"].isin(POWER_5).astype(int)
print(f"Power 5 observations: {df['high_conference'].sum()}/{len(df)}")

df["StateLaw_x_logrev_c"] = df["StateLawActive"] * df["log_rev_centered"]
df["Amended_x_logrev_c"] = df["Amended"] * df["log_rev_centered"]


# Leave-one-out conference NIL exposure: peer share of treated teams excluding
# team i. Avoids the mechanical correlation / reflection-problem (Manski 1993)
# that would arise from including i in its own peer group.
def compute_loo_lawshare(group):
    n = len(group)
    if n <= 1:
        return pd.Series(np.nan, index=group.index)
    total_treated = group["StateLawActive"].sum()
    return (total_treated - group["StateLawActive"]) / (n - 1)

df["LOO_LawShare"] = df.groupby(["conference", "year"], group_keys=False).apply(
    compute_loo_lawshare
)
df.loc[df["conference"] == "Independent", "LOO_LawShare"] = np.nan

_loo_mean = df["LOO_LawShare"].mean()
df["StateLaw_x_LOOLawShare"] = df["StateLawActive"] * (df["LOO_LawShare"] - _loo_mean)

# 0.5 threshold: majority of conference peers are treated. A majority-rule cut
# is sample-invariant, unlike a median or quantile split. NaN for Independents.
df["HighPeerExposure"] = np.where(
    df["LOO_LawShare"].notna(),
    (df["LOO_LawShare"] > 0.5).astype(int),
    np.nan,
)
df["StateLaw_x_HighPeer"] = df["StateLawActive"] * df["HighPeerExposure"]

print(f"LOO_LawShare: mean={df['LOO_LawShare'].mean():.4f}, "
      f"NaN={df['LOO_LawShare'].isna().sum()}, "
      f"range=[{df['LOO_LawShare'].min():.4f}, {df['LOO_LawShare'].max():.4f}]")
_treated_lo = int(((df['StateLawActive']==1) & (df['HighPeerExposure']==0)).sum())
_treated_hi = int(((df['StateLawActive']==1) & (df['HighPeerExposure']==1)).sum())
print(f"HighPeerExposure (>0.5): treated×low={_treated_lo}, treated×high={_treated_hi}")

treated = df[df["StateLawActive"] == 1].groupby("team")["year"].min()
treated.name = "adoption_year"
df = df.merge(treated.reset_index(), on="team", how="left")
n_treated = df["adoption_year"].notna().sum()
n_never = df["adoption_year"].isna().sum()
print(f"Adoption year assigned: {df['adoption_year'].nunique()} distinct years, "
      f"{n_never} obs never-treated")

df["rel_time"] = df["year"] - df["adoption_year"]

df["rel_time_le_m4"] = ((df["rel_time"] <= -4)).astype(float)
df["rel_time_m3"] = (df["rel_time"] == -3).astype(float)
df["rel_time_m2"] = (df["rel_time"] == -2).astype(float)
# k = -1 omitted as the reference period
df["rel_time_0"] = (df["rel_time"] == 0).astype(float)
df["rel_time_p1"] = (df["rel_time"] == 1).astype(float)
df["rel_time_p2"] = (df["rel_time"] == 2).astype(float)
df["rel_time_p3"] = (df["rel_time"] >= 3).astype(float)

# NaN comparisons on never-treated teams yield False (0.0); cast to int so the
# dummies stay as 0 rather than leaking NaNs downstream.
for col in ["rel_time_le_m4", "rel_time_m3", "rel_time_m2",
            "rel_time_0", "rel_time_p1", "rel_time_p2", "rel_time_p3"]:
    df[col] = df[col].fillna(0).astype(int)

print(f"Relative time range: {df['rel_time'].min():.0f} to {df['rel_time'].max():.0f} "
      f"(for treated teams)")
print("Event study dummy sums:")
for col in ["rel_time_le_m4", "rel_time_m3", "rel_time_m2",
            "rel_time_0", "rel_time_p1", "rel_time_p2", "rel_time_p3"]:
    print(f"  {col}: {df[col].sum()}")

# String-valued conference×year key used as a single FE throughout the analysis.
df["conf_year"] = df["conference"] + "_" + df["year"].astype(str)

team_panel_path = PROC_DIR / "step3_team_panel.csv"
atomic_write_csv(df, team_panel_path, index=False)
print(f"\nSaved team panel: {df.shape[0]} rows, {df.shape[1]} columns -> {team_panel_path}")


# Phase 2: conference-level competitive balance measures

print("\n" + "=" * 70)
print("Phase 2: Conference-Level Competitive Balance Measures")
print("=" * 70)

# Independents have no conference, so they cannot have a conference-level CB
# measure — drop them from this panel.
df_conf_teams = df[df["conference"] != "Independent"].copy()
print(f"Excluding Independent: {len(df) - len(df_conf_teams)} obs removed")

conferences = sorted(df_conf_teams["conference"].unique())
years = sorted(df_conf_teams["year"].unique())
print(f"Conferences: {conferences}")
print(f"Years: {years}")

# Teams that never switched conferences during the panel window; the
# stable-teams CB measure uses only these to isolate within-conference
# dispersion from realignment churn.
team_conf_counts = df_conf_teams.groupby("team")["conference"].nunique()
stable_teams = set(team_conf_counts[team_conf_counts == 1].index)
print(f"Stable teams (same conference all years): {len(stable_teams)}/{df_conf_teams['team'].nunique()}")

ever_present = {}
for conf in conferences:
    ever_present[conf] = set(df_conf_teams[df_conf_teams["conference"] == conf]["team"].unique())

BASE_METRICS = {
    "points": "points",
    "winpct": "win_loss_pct",
    "confwinpct": "win_loss_pct_conf",
    "avg_transfer_in": "transfers_in_avg_rating",
}

conf_rows = []

for conf in conferences:
    for yr in years:
        group = df_conf_teams[(df_conf_teams["conference"] == conf) &
                              (df_conf_teams["year"] == yr)]
        if len(group) == 0:
            continue

        row = {"conference": conf, "year": yr, "n_teams": len(group)}

        stable_group = group[group["team"].isin(stable_teams)]

        ever_teams = ever_present.get(conf, set())
        ever_group = df[(df["team"].isin(ever_teams)) & (df["year"] == yr)]

        for metric_key, col in BASE_METRICS.items():
            vals = group[col].dropna()
            stable_vals = stable_group[col].dropna() if len(stable_group) > 0 else pd.Series(dtype=float)

            row[f"cb_hhi_{metric_key}"] = compute_hhi(vals)
            row[f"cb_hhi_stable_{metric_key}"] = compute_hhi(stable_vals)
            row[f"cb_gini_{metric_key}"] = compute_gini(vals)
            row[f"cb_sd_{metric_key}"] = compute_sd(vals)
            row[f"cb_top3_{metric_key}"] = compute_top3_share(vals)

        ever_vals = ever_group["win_loss_pct"].dropna()
        row["cb_hhi_ever_winpct"] = compute_hhi(ever_vals)

        conf_games = (group["wins_conf"].fillna(0) + group["losses_conf"].fillna(0))
        avg_conf_games = conf_games.mean()
        row["cb_nollscully_confwinpct"] = compute_noll_scully(
            group["win_loss_pct_conf"], avg_conf_games
        )

        total_games = (group["wins"].fillna(0) + group["losses"].fillna(0))
        avg_total_games = total_games.mean()
        row["cb_nollscully_winpct"] = compute_noll_scully(
            group["win_loss_pct"], avg_total_games
        )

        row["LawShare"] = group["StateLawActive"].mean()

        # Revenue-weighted LawShare; fall back to the unweighted mean when no
        # team in the conference has revenue data (avoids a 0/0 NaN).
        rev = group["revenue_2019"].fillna(0)
        if rev.sum() > 0:
            row["LawShare_rev"] = (group["StateLawActive"] * rev).sum() / rev.sum()
        else:
            row["LawShare_rev"] = group["StateLawActive"].mean()

        row["AvgExposure"] = group["YearsSinceLaw"].mean()
        row["AmendedShare"] = group["Amended"].mean()
        row["MaxExposure"] = group["YearsSinceLaw"].max()
        row["covid_season"] = 1 if yr == 2020 else 0

        conf_rows.append(row)

conf_panel = pd.DataFrame(conf_rows)

conf_panel_path = PROC_DIR / "step3_conference_panel.csv"
atomic_write_csv(conf_panel, conf_panel_path, index=False)
print(f"\nSaved conference panel: {conf_panel.shape[0]} rows, {conf_panel.shape[1]} columns "
      f"-> {conf_panel_path}")


# Phase 3: diagnostics

print("\n" + "=" * 70)
print("Phase 3: Diagnostics")
print("=" * 70)

print(f"\n--- Team Panel ---")
print(f"Shape: {df.shape}")
new_cols = ["high_star_share", "log_rev_centered", "high_conference",
            "StateLaw_x_logrev_c", "Amended_x_logrev_c", "StateLaw_x_P5",
            "LOO_LawShare",
            "adoption_year", "rel_time", "conf_year",
            "rel_time_le_m4", "rel_time_m3", "rel_time_m2",
            "rel_time_0", "rel_time_p1", "rel_time_p2", "rel_time_p3"]
for col in new_cols:
    if col in df.columns:
        n_nan = df[col].isna().sum()
        if df[col].dtype in ["float64", "int64", "float32", "int32"]:
            print(f"  {col}: mean={df[col].mean():.4f}, NaN={n_nan}")
        else:
            print(f"  {col}: nunique={df[col].nunique()}, NaN={n_nan}")

print(f"\n--- Conference Panel ---")
print(f"Shape: {conf_panel.shape}")
print(f"Conferences: {sorted(conf_panel['conference'].unique())}")

# Small conferences produce noisy CB measures; flag so downstream analysis can
# assess whether to drop them.
small = conf_panel[conf_panel["n_teams"] < 6]
if len(small) > 0:
    print(f"\nConference-years with < 6 teams ({len(small)}):")
    for _, r in small.iterrows():
        print(f"  {r['conference']} {r['year']}: {r['n_teams']} teams")

cb_cols = [c for c in conf_panel.columns if c.startswith("cb_")]
print(f"\nCB measures ({len(cb_cols)} columns):")
for col in cb_cols:
    n_nan = conf_panel[col].isna().sum()
    n_inf = np.isinf(conf_panel[col]).sum() if conf_panel[col].dtype == float else 0
    if n_nan < len(conf_panel):
        print(f"  {col}: mean={conf_panel[col].mean():.2f}, "
              f"sd={conf_panel[col].std():.2f}, NaN={n_nan}, inf={n_inf}")
    else:
        print(f"  {col}: ALL NaN")

print(f"\nConference-level treatment variables:")
for col in ["LawShare", "LawShare_rev", "AvgExposure", "AmendedShare", "MaxExposure"]:
    print(f"  {col}: mean={conf_panel[col].mean():.3f}, "
          f"min={conf_panel[col].min():.3f}, max={conf_panel[col].max():.3f}")

print("\n" + "=" * 70)
print("Script 1 complete.")
print("=" * 70)

write_provenance(
    "step3",
    [team_panel_path, conf_panel_path],
    extra={
        "team_panel_rows": int(df.shape[0]),
        "team_panel_cols": int(df.shape[1]),
        "conf_panel_rows": int(conf_panel.shape[0]),
        "conf_panel_cols": int(conf_panel.shape[1]),
    },
)

step_done("step3", _t0)
