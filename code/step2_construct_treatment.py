"""
Build the NIL treatment variables.
Takes the step 1 panel and adds the state-law based treatment columns
(binary active, years since, conference-level law share, etc.).
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from _pipeline_utils import (
    atomic_write_csv,
    step_banner,
    step_done,
    validate_schema,
    write_provenance,
)

# Phase 0: configuration and state NIL law database

BASE_DIR = Path(__file__).resolve().parent.parent
INT_DIR = BASE_DIR / "data" / "intermediate"
PROC_DIR = BASE_DIR / "data" / "processed"
RES_DIR = BASE_DIR / "results" / "step2"

for d in [INT_DIR, PROC_DIR, RES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

_t0 = step_banner("step2")

# A law is coded as "active" for season t if it was operative on August 1 of
# year t: effective on or before that date and not yet repealed.
REFERENCE_MONTH = 8
REFERENCE_DAY = 1

report_lines = []


def log(msg=""):
    print(msg)
    report_lines.append(str(msg))


# Hand-coded state NIL law timeline. Each entry has {law_effective,
# law_repealed, amendments} with ISO date strings (or None). A law is active
# for season t when effective <= Aug 1 of t and (not repealed or repealed
# strictly after Aug 1 of t). Sources and per-state rationale live in
# docs/nil_state.txt; notable edge cases:
#   AL repealed 2022-02-03 → active only for 2021.
#   CA effective 2021-08-31 → first treated 2022 (after Aug 1 cutoff).
#   CT effective 2021-09-01 → first treated 2022.
#   GA EO 2024-09-17 → Amended stays 0 across panel.
#   MD enacted 2021 but not effective until 2023-07-01.
#   MI effective 2022-12-31, MN 2023-01-01 → both first treated 2023.
#   MO effective 2021-08-28 → first treated 2022 (after Aug 1 cutoff).
#   NC executive order 2024-03-08 is treated as a law.
#   NY effective 2022-11-21 → first treated 2023.
#   OH EO 2024-11-18 after Aug 1 → Amended stays 0 across panel.
#   TN original effective date assumed 2021-07-01 (see thesis footnote).
#   UT late adopter, 2024-05-01.
#   WA limited law, 2024-06-06.
#   NJ/WV effective dates fall outside the 2018-2024 panel.

STATE_NIL_LAWS = {
    "AL": {"law_effective": "2021-07-01", "law_repealed": "2022-02-03", "amendments": []},
    "AZ": {"law_effective": "2021-07-23", "law_repealed": None, "amendments": ["2025-05-07"]},
    "AR": {"law_effective": "2022-01-01", "law_repealed": None, "amendments": ["2023-04-11"]},
    "CA": {"law_effective": "2021-08-31", "law_repealed": None, "amendments": []},
    "CO": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2023-06-06"]},
    "CT": {"law_effective": "2021-09-01", "law_repealed": None, "amendments": []},
    "FL": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2023-02-16"]},
    "GA": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2024-09-17"]},
    "IL": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": []},
    "KY": {"law_effective": "2022-03-09", "law_repealed": None, "amendments": ["2024-04-16"]},
    "LA": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": []},
    "MD": {"law_effective": "2023-07-01", "law_repealed": None, "amendments": []},
    "MI": {"law_effective": "2022-12-31", "law_repealed": None, "amendments": []},
    "MN": {"law_effective": "2023-01-01", "law_repealed": None, "amendments": []},
    "MS": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2022-08-28", "2024-04-18"]},
    "MO": {"law_effective": "2021-08-28", "law_repealed": None, "amendments": ["2023-08-28"]},
    "MT": {"law_effective": "2021-06-01", "law_repealed": None, "amendments": []},
    "NE": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2022-04-18"]},
    "NV": {"law_effective": "2022-01-01", "law_repealed": None, "amendments": []},
    "NM": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2023-04-04"]},
    "NY": {"law_effective": "2022-11-21", "law_repealed": None, "amendments": ["2023-06-30"]},
    "NC": {"law_effective": "2024-03-08", "law_repealed": None, "amendments": []},
    "OH": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2024-11-18"]},
    "OK": {"law_effective": "2022-01-01", "law_repealed": None, "amendments": ["2023-05-26"]},
    "OR": {"law_effective": "2021-06-29", "law_repealed": None, "amendments": ["2022-07-01"]},
    "PA": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2022-11-03"]},
    "SC": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2024-05-07"]},
    "TN": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2022-04-20", "2024-05-01"]},
    "TX": {"law_effective": "2021-07-01", "law_repealed": None, "amendments": ["2023-07-01"]},
    "UT": {"law_effective": "2024-05-01", "law_repealed": None, "amendments": []},
    "VA": {"law_effective": "2022-04-11", "law_repealed": None, "amendments": ["2024-07-01"]},
    "WA": {"law_effective": "2024-06-06", "law_repealed": None, "amendments": []},
    "ME": {"law_effective": "2022-03-31", "law_repealed": None, "amendments": []},

    # States with no in-panel NIL law (never adopted, or adopted after 2024).
    "AK": {"law_effective": None, "law_repealed": None, "amendments": []},
    "DE": {"law_effective": None, "law_repealed": None, "amendments": []},
    "DC": {"law_effective": "2023-03-08", "law_repealed": None, "amendments": []},
    "HI": {"law_effective": None, "law_repealed": None, "amendments": []},
    "ID": {"law_effective": None, "law_repealed": None, "amendments": []},
    "IN": {"law_effective": None, "law_repealed": None, "amendments": []},
    "IA": {"law_effective": None, "law_repealed": None, "amendments": []},
    "KS": {"law_effective": None, "law_repealed": None, "amendments": []},
    "MA": {"law_effective": None, "law_repealed": None, "amendments": []},
    "NH": {"law_effective": None, "law_repealed": None, "amendments": []},
    "NJ": {"law_effective": None, "law_repealed": None, "amendments": []},
    "ND": {"law_effective": None, "law_repealed": None, "amendments": []},
    "RI": {"law_effective": None, "law_repealed": None, "amendments": []},
    "SD": {"law_effective": None, "law_repealed": None, "amendments": []},
    "VT": {"law_effective": None, "law_repealed": None, "amendments": []},
    "WI": {"law_effective": None, "law_repealed": None, "amendments": []},
    "WV": {"law_effective": None, "law_repealed": None, "amendments": []},
    "WY": {"law_effective": None, "law_repealed": None, "amendments": []},
}


def _ref_date(year):
    return date(year, REFERENCE_MONTH, REFERENCE_DAY)


def _parse(d):
    return date.fromisoformat(d)


def compute_state_law_active(state_abbr, year):
    info = STATE_NIL_LAWS.get(state_abbr)
    if info is None or info["law_effective"] is None:
        return 0
    ref = _ref_date(year)
    eff = _parse(info["law_effective"])
    if eff > ref:
        return 0
    if info["law_repealed"] is not None:
        rep = _parse(info["law_repealed"])
        if rep <= ref:
            return 0
    return 1


def compute_amended(state_abbr, year):
    info = STATE_NIL_LAWS.get(state_abbr)
    if info is None or info["law_effective"] is None:
        return 0
    ref = _ref_date(year)
    eff = _parse(info["law_effective"])
    if eff > ref:
        return 0
    if info["law_repealed"] is not None and _parse(info["law_repealed"]) <= ref:
        return 0
    for amd in info.get("amendments", []):
        if _parse(amd) <= ref:
            return 1
    return 0


def compute_years_since_law(state_abbr, year):
    """Years of exposure as of season `year`; 0 in the first treated season."""
    info = STATE_NIL_LAWS.get(state_abbr)
    if info is None or info["law_effective"] is None:
        return 0
    ref = _ref_date(year)
    eff = _parse(info["law_effective"])
    if eff > ref:
        return 0
    if info["law_repealed"] is not None and _parse(info["law_repealed"]) <= ref:
        return 0
    if eff <= date(eff.year, REFERENCE_MONTH, REFERENCE_DAY):
        first_season = eff.year
    else:
        first_season = eff.year + 1
    return max(0, year - first_season)


def compute_permissiveness(state_abbr, year):
    """Ordinal score: 0 = no law, 1 = basic law, 2 = amended law."""
    if compute_state_law_active(state_abbr, year) == 0:
        return 0
    if compute_amended(state_abbr, year) == 1:
        return 2
    return 1


# Phase 1: load panel and validate

log("=" * 72)
log("STEP 2: NIL TREATMENT VARIABLE CONSTRUCTION")
log("=" * 72)

panel_path = PROC_DIR / "step1_panel_merged.csv"
df = pd.read_csv(panel_path)

validate_schema(
    df,
    ["team", "year", "state", "conference",
     "revenue_2019", "log_revenue_2019", "has_revenue"],
    panel_path,
)

log(f"\nLoaded panel: {len(df)} rows, {df.shape[1]} columns")
log(f"  Teams: {df['team'].nunique()}")
log(f"  Years: {sorted(df['year'].unique())}")
log(f"  States: {df['state'].nunique()}")

assert df["state"].notna().all(), "Some teams have missing state"

panel_states = sorted(df["state"].unique())
states_with_law = [s for s in panel_states if STATE_NIL_LAWS.get(s, {}).get("law_effective") is not None]
states_no_law = [s for s in panel_states if s not in states_with_law]

log(f"\nPanel states with NIL laws ({len(states_with_law)}): {', '.join(states_with_law)}")
log(f"Panel states without NIL laws ({len(states_no_law)}): {', '.join(states_no_law)}")

missing_from_db = [s for s in panel_states if s not in STATE_NIL_LAWS]
if missing_from_db:
    log(f"\n*** WARNING: States in panel but not in database: {missing_from_db}")
    sys.exit(1)
else:
    log("\nAll panel states found in NIL law database")


# Phase 2: construct treatment variables

log("\n" + "=" * 72)
log("CONSTRUCTING TREATMENT VARIABLES")
log("=" * 72)

log("\nComputing team-level treatment variables...")

df["StateLawActive"] = df.apply(
    lambda r: compute_state_law_active(r["state"], r["year"]), axis=1
)
df["Amended"] = df.apply(
    lambda r: compute_amended(r["state"], r["year"]), axis=1
)
df["YearsSinceLaw"] = df.apply(
    lambda r: compute_years_since_law(r["state"], r["year"]), axis=1
)
df["Permissiveness"] = df.apply(
    lambda r: compute_permissiveness(r["state"], r["year"]), axis=1
)

log(f"  StateLawActive: {df['StateLawActive'].sum()} / {len(df)} obs treated ({df['StateLawActive'].mean():.1%})")
log(f"  Amended: {df['Amended'].sum()} obs ({df['Amended'].mean():.1%})")
log(f"  YearsSinceLaw: range [{df['YearsSinceLaw'].min()}, {df['YearsSinceLaw'].max()}]")
log(f"  Permissiveness distribution: {df['Permissiveness'].value_counts().sort_index().to_dict()}")

log("\nComputing conference-level treatment variables...")

conf_stats = df.groupby(["conference", "year"]).agg(
    n_teams=("team", "count"),
    n_treated=("StateLawActive", "sum"),
).reset_index()
conf_stats["LawShare"] = conf_stats["n_treated"] / conf_stats["n_teams"]

# Revenue-weighted share uses fixed 2019 revenue so exposure differences across
# conferences are not driven by post-treatment revenue changes.
df["_rev_treated"] = df["StateLawActive"] * df["revenue_2019"]
conf_rev = df[df["has_revenue"] == 1].groupby(["conference", "year"]).agg(
    rev_treated=("_rev_treated", "sum"),
    rev_total=("revenue_2019", "sum"),
).reset_index()
conf_rev["LawShare_rev"] = conf_rev["rev_treated"] / conf_rev["rev_total"]

df = df.merge(
    conf_stats[["conference", "year", "LawShare"]],
    on=["conference", "year"],
    how="left",
)
df = df.merge(
    conf_rev[["conference", "year", "LawShare_rev"]],
    on=["conference", "year"],
    how="left",
)
df.drop(columns=["_rev_treated"], inplace=True)

log(f"  LawShare: mean={df['LawShare'].mean():.3f}, range [{df['LawShare'].min():.3f}, {df['LawShare'].max():.3f}]")
log(f"  LawShare_rev: {df['LawShare_rev'].notna().sum()} non-null values")

log("\nComputing interaction terms...")

df["StateLaw_x_logrev"] = np.where(
    df["log_revenue_2019"].notna(),
    df["StateLawActive"] * df["log_revenue_2019"],
    np.nan,
)
df["Amended_x_logrev"] = np.where(
    df["log_revenue_2019"].notna(),
    df["Amended"] * df["log_revenue_2019"],
    np.nan,
)

log(f"  StateLaw_x_logrev: {df['StateLaw_x_logrev'].notna().sum()} non-null")
log(f"  Amended_x_logrev: {df['Amended_x_logrev'].notna().sum()} non-null")


# Phase 3: save outputs

log("\n" + "=" * 72)
log("SAVING OUTPUTS")
log("=" * 72)

law_rows = []
for st in sorted(STATE_NIL_LAWS.keys()):
    info = STATE_NIL_LAWS[st]
    law_rows.append({
        "state_abbr": st,
        "law_effective": info["law_effective"],
        "law_repealed": info["law_repealed"],
        "first_amendment": info["amendments"][0] if info["amendments"] else None,
        "n_amendments": len(info["amendments"]),
        "has_law": 1 if info["law_effective"] is not None else 0,
    })
law_df = pd.DataFrame(law_rows)
law_path = PROC_DIR / "state_nil_laws.csv"
law_df.to_csv(law_path, index=False)
log(f"\nSaved state law database: {law_path} ({len(law_df)} states)")

panel_out_path = PROC_DIR / "step2_panel_with_treatment.csv"
atomic_write_csv(df, panel_out_path, index=False)
log(f"Saved treatment panel: {panel_out_path} ({len(df)} rows, {df.shape[1]} cols)")

new_cols = ["StateLawActive", "Amended", "YearsSinceLaw", "Permissiveness",
            "LawShare", "LawShare_rev", "StateLaw_x_logrev", "Amended_x_logrev"]
log(f"New columns added: {new_cols}")


# Phase 4: validation and diagnostics

log("\n" + "=" * 72)
log("VALIDATION & DIAGNOSTICS")
log("=" * 72)

year_summary = df.groupby("year").agg(
    n_obs=("team", "count"),
    n_treated=("StateLawActive", "sum"),
    frac_treated=("StateLawActive", "mean"),
    n_amended=("Amended", "sum"),
    frac_amended=("Amended", "mean"),
    mean_years_since=("YearsSinceLaw", "mean"),
    mean_permissiveness=("Permissiveness", "mean"),
).round(3)
year_summary.to_csv(RES_DIR / "treatment_summary_by_year.csv")
log("\nTreatment by year:")
log(year_summary.to_string())

state_summary_rows = []
for st in sorted(df["state"].unique()):
    st_data = df[df["state"] == st]
    first_treated = st_data.loc[st_data["StateLawActive"] == 1, "year"].min()
    first_amended = st_data.loc[st_data["Amended"] == 1, "year"].min()
    max_perm = st_data["Permissiveness"].max()
    state_summary_rows.append({
        "state": st,
        "n_teams": st_data["team"].nunique(),
        "first_treated_season": first_treated if pd.notna(first_treated) else "never",
        "first_amended_season": first_amended if pd.notna(first_amended) else "never",
        "max_permissiveness": max_perm,
    })
state_summary = pd.DataFrame(state_summary_rows)
state_summary.to_csv(RES_DIR / "treatment_by_state.csv", index=False)
log(f"\nTreatment by state saved ({len(state_summary)} states)")

conf_year = df.groupby(["conference", "year"]).agg(
    n_teams=("team", "count"),
    LawShare=("LawShare", "first"),
).reset_index()
conf_year.to_csv(RES_DIR / "treatment_by_conference_year.csv", index=False)
log(f"Conference-year treatment saved ({len(conf_year)} rows)")

log("\n--- SPOT CHECKS ---")
checks_passed = 0
checks_total = 0


def spot_check(description, condition):
    global checks_passed, checks_total
    checks_total += 1
    status = "PASS" if condition else "FAIL"
    if condition:
        checks_passed += 1
    log(f"  [{status}] {description}")
    return condition


def get_val(team, year, col):
    mask = (df["team"] == team) & (df["year"] == year)
    vals = df.loc[mask, col]
    if len(vals) == 0:
        return None
    return vals.iloc[0]


# Alabama: treated only in 2021
spot_check("Alabama 2021: StateLawActive=1",
           get_val("Alabama", 2021, "StateLawActive") == 1)
spot_check("Alabama 2022: StateLawActive=0 (repealed)",
           get_val("Alabama", 2022, "StateLawActive") == 0)
spot_check("Alabama 2023: StateLawActive=0",
           get_val("Alabama", 2023, "StateLawActive") == 0)
spot_check("Alabama 2024: StateLawActive=0",
           get_val("Alabama", 2024, "StateLawActive") == 0)

# California: NOT treated in 2021 (effective 8/31, after Aug 1)
spot_check("California 2021: StateLawActive=0 (eff 8/31)",
           get_val("California", 2021, "StateLawActive") == 0)
spot_check("California 2022: StateLawActive=1",
           get_val("California", 2022, "StateLawActive") == 1)

# Maryland: effective 7/1/2023
spot_check("Maryland 2022: StateLawActive=0",
           get_val("Maryland", 2022, "StateLawActive") == 0)
spot_check("Maryland 2023: StateLawActive=1 (eff 7/1/2023)",
           get_val("Maryland", 2023, "StateLawActive") == 1)

# Wisconsin: never treated
for y in range(2018, 2025):
    val = get_val("Wisconsin", y, "StateLawActive")
    if val is not None:
        spot_check(f"Wisconsin {y}: StateLawActive=0", val == 0)

# Florida: amended 2/16/2023
spot_check("Florida 2022: Amended=0",
           get_val("Florida", 2022, "Amended") == 0)
spot_check("Florida 2023: Amended=1 (amend 2/16/2023)",
           get_val("Florida", 2023, "Amended") == 1)

# Texas: law effective 7/1/2021, amended 7/1/2023
spot_check("Texas 2021: StateLawActive=1",
           get_val("Texas", 2021, "StateLawActive") == 1)
spot_check("Texas 2022: Amended=0",
           get_val("Texas", 2022, "Amended") == 0)
spot_check("Texas 2023: Amended=1 (amend 7/1/2023)",
           get_val("Texas", 2023, "Amended") == 1)

# Utah: late adopter, effective 5/1/2024
spot_check("Utah 2023: StateLawActive=0",
           get_val("Utah", 2023, "StateLawActive") == 0)
spot_check("Utah 2024: StateLawActive=1 (eff 5/1/2024)",
           get_val("Utah", 2024, "StateLawActive") == 1)

# Pre-NIL years should all be zero
pre_nil = df[df["year"] <= 2020]
spot_check("All pre-NIL (2018-2020): StateLawActive=0",
           pre_nil["StateLawActive"].sum() == 0)
spot_check("All pre-NIL (2018-2020): Amended=0",
           pre_nil["Amended"].sum() == 0)
spot_check("All pre-NIL (2018-2020): YearsSinceLaw=0",
           pre_nil["YearsSinceLaw"].sum() == 0)

# YearsSinceLaw for Florida: 0 in 2021, 1 in 2022, 2 in 2023, 3 in 2024
spot_check("Florida 2021: YearsSinceLaw=0",
           get_val("Florida", 2021, "YearsSinceLaw") == 0)
spot_check("Florida 2022: YearsSinceLaw=1",
           get_val("Florida", 2022, "YearsSinceLaw") == 1)
spot_check("Florida 2024: YearsSinceLaw=3",
           get_val("Florida", 2024, "YearsSinceLaw") == 3)

spot_check("Florida 2021: Permissiveness=1",
           get_val("Florida", 2021, "Permissiveness") == 1)
spot_check("Florida 2023: Permissiveness=2 (amended)",
           get_val("Florida", 2023, "Permissiveness") == 2)
spot_check("Alabama 2022: Permissiveness=0 (repealed)",
           get_val("Alabama", 2022, "Permissiveness") == 0)

log(f"\nSpot checks: {checks_passed}/{checks_total} passed")

with open(RES_DIR / "spot_checks.txt", "w") as f:
    f.write(f"Spot checks: {checks_passed}/{checks_total} passed\n\n")
    for line in report_lines:
        if "[PASS]" in str(line) or "[FAIL]" in str(line):
            f.write(str(line) + "\n")

log("\n--- PRE-TREATMENT BALANCE ---")

# "Eventually treated" = state passes a NIL law at any point in the panel window.
eventually_treated_states = set(states_with_law)
df["eventually_treated"] = df["state"].isin(eventually_treated_states).astype(int)

pre_nil_df = df[df["year"] <= 2020].copy()
balance_vars = ["points", "win_loss_pct", "revenue_2019", "transfers_in_count",
                "avg_rating", "total_commits"]
balance_rows = []

for var in balance_vars:
    if var not in pre_nil_df.columns:
        continue
    treated = pre_nil_df.loc[pre_nil_df["eventually_treated"] == 1, var].dropna()
    control = pre_nil_df.loc[pre_nil_df["eventually_treated"] == 0, var].dropna()
    if len(treated) > 1 and len(control) > 1:
        t_stat, p_val = stats.ttest_ind(treated, control, equal_var=False)
    else:
        t_stat, p_val = np.nan, np.nan
    balance_rows.append({
        "variable": var,
        "treated_mean": treated.mean(),
        "treated_sd": treated.std(),
        "treated_n": len(treated),
        "control_mean": control.mean(),
        "control_sd": control.std(),
        "control_n": len(control),
        "diff": treated.mean() - control.mean(),
        "t_stat": t_stat,
        "p_value": p_val,
    })

balance_df = pd.DataFrame(balance_rows).round(4)
balance_df.to_csv(RES_DIR / "pre_treatment_balance.csv", index=False)
log(f"\nPre-treatment balance table:")
log(balance_df.to_string(index=False))

log("\n--- TREATMENT VARIATION SUMMARY ---")

n_treated_states = len(states_with_law)
n_control_states = len(states_no_law)
n_treated_teams = df.loc[df["StateLawActive"] == 1, "team"].nunique()

switches = int(
    df.sort_values(["team", "year"])
      .groupby("team")["StateLawActive"]
      .diff().abs().sum()
)

variation_lines = [
    f"States with NIL law (in panel): {n_treated_states}",
    f"States without NIL law (in panel): {n_control_states}",
    f"Teams ever treated: {n_treated_teams} / {df['team'].nunique()}",
    f"Treatment switches (team-level 0↔1): {switches}",
    f"Observations with StateLawActive=1: {df['StateLawActive'].sum()} / {len(df)}",
    f"Observations with Amended=1: {df['Amended'].sum()} / {len(df)}",
    f"Permissiveness distribution: {df['Permissiveness'].value_counts().sort_index().to_dict()}",
    f"",
    f"Treated by year:",
]
for y in sorted(df["year"].unique()):
    yr_data = df[df["year"] == y]
    n = yr_data["StateLawActive"].sum()
    variation_lines.append(f"  {y}: {int(n)} teams ({n/len(yr_data):.1%})")

with open(RES_DIR / "treatment_variation_summary.txt", "w") as f:
    f.write("\n".join(variation_lines))

for line in variation_lines:
    log(line)

log("\n" + "=" * 72)
log("STEP 2 COMPLETE")
log("=" * 72)

with open(RES_DIR / "step2_validation_report.txt", "w") as f:
    f.write("\n".join(report_lines))

log(f"\nAll outputs saved to {RES_DIR}/")
log(f"Final panel: {panel_out_path}")

write_provenance(
    "step2",
    [panel_out_path],
    extra={
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_treated_obs": int(df["StateLawActive"].sum()),
    },
)

step_done("step2", _t0)
