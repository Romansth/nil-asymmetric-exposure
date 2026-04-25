"""
runs steps 1-3 (panel build, treatment construction, CB
measures) as subprocesses, then executes step 4 (final analysis, writing
tables and figures to results/step4/).

Inputs:
    data/processed/step3_team_panel.csv
    data/processed/step3_conference_panel.csv
  (Regenerated if missing or if --force is passed.)
"""

import argparse
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from csdid.att_gt import ATTgt
from linearmodels.panel import PanelOLS
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
np.random.seed(42)

START_TIME = time.time()

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
RES_DIR  = BASE_DIR / "results" / "step4"
RES_DIR.mkdir(parents=True, exist_ok=True)

TEAM_PANEL = PROC_DIR / "step3_team_panel.csv"
CONF_PANEL = PROC_DIR / "step3_conference_panel.csv"

# Four outcomes retained after the pre-trend screen
MAIN_OUTCOMES = [
    "pts_diff", "win_loss_pct", "points", "high_star_share",
]

VAR_LABELS = {
    "pts_diff": "Point Differential",
    "win_loss_pct": "Win \\%",
    "opp_points_per_g": "Opp.\\ Points/Game",
    "points_per_g": "Points/Game",
    "points": "Recruiting Points",
    "total_commits": "Total Commits",
    "avg_rating": "Avg.\\ Recruit Rating",
    "high_star_share": "High-Star Share",
    "5stars": "5-Star Recruits",
    "transfers_in_count": "Transfers In",
    "transfers_out_count": "Transfers Out",
    "net_transfers": "Net Transfers",
    "net_transfer_rating_diff": "Net Transfer Rating",
    "revenue_2019": "Total Revenue (2019)",
    "StateLawActive": "State NIL Law",
    "YearsSinceLaw": "Years Since Law",
    "Amended": "Amended Law",
    "StateLaw_x_logrev_c": "NIL Law $\\times$ Log Rev.",
    "StateLaw_x_P5": "NIL Law $\\times$ Power 5",
    "HighPeerExposure": "High Peer Exposure",
    "StateLaw_x_HighPeer": "NIL Law $\\times$ High Peer",
    "LOO_LawShare": "Peer NIL Law Share",
    "LawShare": "NIL Law Share",
    "LawShare_rev": "Rev.-Weighted Law Share",
    "AvgExposure": "Avg.\\ Cumulative Exposure",
    "cb_top3_confwinpct": "Top-3 Conf.\\ Win\\% Share",
    "cb_hhi_winpct": "HHI (Win\\%)",
    "cb_hhi_ptsdiff": "HHI (Pt.\\ Diff.)",
    "cb_gini_winpct": "Gini (Win\\%)",
    "PlaceboLaw": "Placebo NIL Law",
    "PlaceboYearsSince": "Placebo Years Since Law",
    "cb_hhi_confwinpct": "HHI (Conf.\\ Win\\%)",
    "cb_nollscully_confwinpct": "Noll-Scully (Conf.\\ Win\\%)",
}


def stars(p):
    if pd.isna(p): return ""
    if p < 0.01:   return "^{***}"
    if p < 0.05:   return "^{**}"
    if p < 0.10:   return "^{*}"
    return ""


def fmt_coef(est, p, dec=3):
    return f"${est:.{dec}f}{stars(p)}$"


def fmt_se(se, dec=3):
    return f"$({se:.{dec}f})$"


def label(var):
    return VAR_LABELS.get(var, var.replace("_", " ").title())


def run_panel_ols(df, outcome, exog_cols, entity_col="team", time_col="year",
                  cluster_col="state", cluster_entity=False,
                  time_effects=True, conf_year_fe=False,
                  sample_filter=None, drop_covid=False):
    """Fit one PanelOLS spec; return coef/se/p/N/R2 dict, or None if insufficient data."""
    d = df.copy()
    if sample_filter:
        d = d.query(sample_filter)
    if drop_covid:
        d = d[d["covid_season"] != 1]

    needed = [outcome] + exog_cols + [entity_col, time_col]
    if cluster_col and cluster_col not in needed:
        needed.append(cluster_col)
    if conf_year_fe and "conf_year" not in needed:
        needed.append("conf_year")

    d = d[needed].dropna(subset=[outcome] + exog_cols).copy()
    if len(d) < 20 or d[entity_col].nunique() < 3:
        return None

    d = d.set_index([entity_col, time_col])

    if conf_year_fe:
        cy = pd.get_dummies(d["conf_year"], prefix="cy", drop_first=True, dtype=float)
        exog = pd.concat([d[exog_cols].astype(float), cy], axis=1)
        mod = PanelOLS(d[outcome].astype(float), exog,
                       entity_effects=True, time_effects=False, drop_absorbed=True)
    else:
        exog = d[exog_cols].astype(float)
        mod = PanelOLS(d[outcome].astype(float), exog,
                       entity_effects=True, time_effects=time_effects,
                       drop_absorbed=True)

    if cluster_entity:
        res = mod.fit(cov_type="clustered", cluster_entity=True)
    elif cluster_col:
        cdata = d[[cluster_col]] if cluster_col in d.columns else d.reset_index()[[cluster_col]]
        res = mod.fit(cov_type="clustered", cluster_entity=False, clusters=cdata)
    else:
        res = mod.fit(cov_type="unadjusted")

    ci = res.conf_int()
    out = {
        "n_obs": int(res.nobs),
        "n_entities": int(d.index.get_level_values(0).nunique()),
        "r2_within": res.rsquared_within,
        "res_obj": res,
        "coefs": {},
    }
    for c in exog_cols:
        if c in res.params.index:
            out["coefs"][c] = {
                "estimate": res.params[c],
                "std_error": res.std_errors[c],
                "pvalue": res.pvalues[c],
                "ci_lower": ci.loc[c, "lower"],
                "ci_upper": ci.loc[c, "upper"],
            }
    return out


def compute_wald_pretrends(res, pre_dummy_names):
    """Joint Wald F on pre-period event-study coefs; null is parallel trends."""
    available = [d for d in pre_dummy_names if d in res.params.index]
    if len(available) == 0:
        return np.nan, np.nan, 0

    q = len(available)
    beta = res.params[available].values
    V = res.cov[available].loc[available].values

    try:
        F_stat = float(beta @ np.linalg.solve(V, beta)) / q
        p_value = float(stats.f.sf(F_stat, q, res.df_resid))
    except np.linalg.LinAlgError:
        F_stat, p_value = np.nan, np.nan

    return F_stat, p_value, q


def create_placebo_variables(df, shift=2):
    """Falsification: shift each treated team's adoption back by `shift` seasons."""
    d = df.copy()
    d["placebo_adoption"] = d["adoption_year"].apply(
        lambda x: x - shift if pd.notna(x) else np.nan
    )
    d["PlaceboLaw"] = 0
    mask = d["placebo_adoption"].notna() & (d["year"] >= d["placebo_adoption"])
    d.loc[mask, "PlaceboLaw"] = 1

    d["PlaceboYearsSince"] = 0.0
    d.loc[mask, "PlaceboYearsSince"] = d.loc[mask, "year"] - d.loc[mask, "placebo_adoption"]
    return d


def load_data():
    team = pd.read_csv(TEAM_PANEL)
    conf = pd.read_csv(CONF_PANEL)
    print(f"Team panel:  {team.shape[0]:,} obs, {team['team'].nunique()} teams, "
          f"{team['year'].nunique()} years")
    print(f"Conf panel:  {conf.shape[0]:,} obs, {conf['conference'].nunique()} conferences, "
          f"{conf['year'].nunique()} years")
    return team, conf


def save_tex(path, content):
    path.write_text(content, encoding="utf-8")
    print(f"  Saved: {path.name}")


def table1_summary_stats(team):
    print("\n" + "=" * 70)
    print("TABLE 1: Summary Statistics")
    print("=" * 70)

    vars_perf = ["pts_diff", "win_loss_pct", "points_per_g", "opp_points_per_g"]
    vars_recruit = ["points", "total_commits", "avg_rating", "high_star_share"]
    vars_transfer = []
    vars_revenue = []
    vars_treatment = ["StateLawActive", "YearsSinceLaw"]

    all_vars = vars_perf + vars_recruit + vars_transfer + vars_revenue + vars_treatment
    var_groups = {
        "Performance": vars_perf,
        "Recruitment": vars_recruit,
        "Treatment": vars_treatment,
    }

    pre = team[team["year"] <= 2020]
    post = team[team["year"] >= 2021]

    rows = []
    for v in all_vars:
        pre_vals = pre[v].dropna()
        post_vals = post[v].dropna()
        diff = post_vals.mean() - pre_vals.mean() if len(pre_vals) > 0 and len(post_vals) > 0 else np.nan
        if len(pre_vals) > 1 and len(post_vals) > 1:
            _, diff_p = stats.ttest_ind(pre_vals, post_vals, equal_var=False)
        else:
            diff_p = np.nan
        rows.append({
            "Variable": label(v).replace("\\", ""),
            "N": int(team[v].notna().sum()),
            "Mean": team[v].mean(),
            "SD": team[v].std(),
            "Pre-NIL N": int(pre_vals.shape[0]),
            "Pre-NIL Mean": pre_vals.mean() if len(pre_vals) > 0 else np.nan,
            "Pre-NIL SD": pre_vals.std() if len(pre_vals) > 0 else np.nan,
            "Post-NIL N": int(post_vals.shape[0]),
            "Post-NIL Mean": post_vals.mean() if len(post_vals) > 0 else np.nan,
            "Post-NIL SD": post_vals.std() if len(post_vals) > 0 else np.nan,
            "Difference": diff,
            "Diff p-value": diff_p,
        })
    csv_df = pd.DataFrame(rows)
    csv_df.to_csv(RES_DIR / "table1_summary_stats.csv", index=False)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Summary Statistics}")
    lines.append(r"\label{tab:summary_stats}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(r"\begin{tabular}{lrcccccccc}")
    lines.append(r"\toprule")
    lines.append(r" & & \multicolumn{3}{c}{Full Sample} & "
                r"\multicolumn{2}{c}{Pre-NIL (2018--20)} & "
                r"\multicolumn{2}{c}{Post-NIL (2021--24)} & \\")
    lines.append(r"\cmidrule(lr){3-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}")
    lines.append(r" & $N$ & Mean & SD & Median & Mean & SD & Mean & SD & Diff.\ $p$ \\")
    lines.append(r"\midrule")

    for grp_name, grp_vars in var_groups.items():
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{grp_name}}}}} \\\\[2pt]")
        for v in grp_vars:
            lbl = label(v)
            n_obs = int(team[v].notna().sum())
            med = team[v].median()
            pre_vals = pre[v].dropna()
            post_vals = post[v].dropna()
            if len(pre_vals) > 1 and len(post_vals) > 1:
                _, dp = stats.ttest_ind(pre_vals, post_vals, equal_var=False)
                dp_str = f"{dp:.3f}"
            else:
                dp_str = ""
            vals = [
                f"{n_obs:,}",
                f"{team[v].mean():.3f}", f"{team[v].std():.3f}",
                f"{med:.3f}" if pd.notna(med) else "",
                f"{pre[v].mean():.3f}" if len(pre_vals) > 0 else "",
                f"{pre[v].std():.3f}" if len(pre_vals) > 0 else "",
                f"{post[v].mean():.3f}" if len(post_vals) > 0 else "",
                f"{post[v].std():.3f}" if len(post_vals) > 0 else "",
                dp_str,
            ]
            lines.append(f"\\quad {lbl} & " + " & ".join(vals) + r" \\")
        lines.append(r"\\[-6pt]")

    lines.append(r"\midrule")
    lines.append(f"Observations & \\multicolumn{{3}}{{c}}{{{len(team):,}}} & & "
                f"\\multicolumn{{2}}{{c}}{{{len(pre):,}}} & "
                f"\\multicolumn{{2}}{{c}}{{{len(post):,}}} & \\\\")
    lines.append(f"Teams & \\multicolumn{{3}}{{c}}{{{team['team'].nunique()}}} & & "
                f"\\multicolumn{{2}}{{c}}{{{pre['team'].nunique()}}} & "
                f"\\multicolumn{{2}}{{c}}{{{post['team'].nunique()}}} & \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} NCAA FBS teams, 2018--2024. Pre-NIL: 2018--2020; post-NIL: 2021--2024. "
                r"Diff.\ $p$ is the Welch $t$-test $p$-value for equality of period means. "
                r"Point differential is points scored minus points allowed per game; "
                r"high-star share is the fraction of 4- or 5-star recruits.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table1_summary_stats.tex", "\n".join(lines))
    print(f"  Full sample: {len(team):,} obs | Pre-NIL: {len(pre):,} | Post-NIL: {len(post):,}")


def table2_balance(team):
    print("\n" + "=" * 70)
    print("TABLE 2: Pre-Treatment Balance")
    print("=" * 70)

    def cohort_label(x):
        if pd.isna(x):
            return "Never"
        elif x == 2021:
            return "Early (2021)"
        else:
            return "Late (2022+)"

    team_c = team.copy()
    team_c["adoption_cohort"] = team_c["adoption_year"].apply(cohort_label)

    pre = team_c[team_c["year"] <= 2020]

    balance_vars = ["pts_diff", "win_loss_pct", "points", "avg_rating",
                    "high_star_share"]
    cohort_order = ["Early (2021)", "Late (2022+)", "Never"]

    cohort_counts = pre.groupby("adoption_cohort")["team"].nunique()
    for c in cohort_order:
        n = cohort_counts.get(c, 0)
        print(f"  Cohort '{c}': {n} teams")

    csv_rows = []
    for v in balance_vars:
        row = {"Variable": label(v).replace("\\", "")}
        groups = []
        for c in cohort_order:
            vals = pre.loc[pre["adoption_cohort"] == c, v].dropna()
            row[f"{c} Mean"] = vals.mean() if len(vals) > 0 else np.nan
            row[f"{c} SD"] = vals.std() if len(vals) > 0 else np.nan
            row[f"{c} N"] = len(vals)
            if len(vals) > 0:
                groups.append(vals.values)

        if len(groups) >= 2 and all(len(g) > 1 for g in groups):
            f_stat, f_p = stats.f_oneway(*groups)
            row["F-test p"] = f_p
        else:
            row["F-test p"] = np.nan
        csv_rows.append(row)

    csv_df = pd.DataFrame(csv_rows)
    csv_df.to_csv(RES_DIR / "table2_balance.csv", index=False)

    # Normalized difference (Imbens-Rubin): a scale-free balance summary that
    # isn't pushed around by sample size the way a t-stat is.
    def norm_diff(vals_a, vals_b):
        if len(vals_a) < 2 or len(vals_b) < 2:
            return np.nan
        pooled_sd = np.sqrt((vals_a.std()**2 + vals_b.std()**2) / 2)
        if pooled_sd == 0:
            return 0.0
        return (vals_a.mean() - vals_b.mean()) / pooled_sd

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Pre-Treatment Balance Across Adoption Cohorts}")
    lines.append(r"\label{tab:balance}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r" & Early (2021) & Late (2022+) & Never Treated & $F$-test $p$ & Max $|\Delta|$ \\")
    lines.append(r"\midrule")

    for v in balance_vars:
        lbl = label(v)
        cells = []
        groups = {}
        for c in cohort_order:
            vals = pre.loc[pre["adoption_cohort"] == c, v].dropna()
            if len(vals) > 0:
                cells.append(f"{vals.mean():.3f}")
                groups[c] = vals
            else:
                cells.append("")

        group_list = list(groups.values())
        if len(group_list) >= 2 and all(len(g) > 1 for g in group_list):
            _, f_p = stats.f_oneway(*group_list)
            cells.append(f"{f_p:.3f}")
        else:
            cells.append("")

        nd_vals = []
        cohort_keys = list(groups.keys())
        for i in range(len(cohort_keys)):
            for j in range(i + 1, len(cohort_keys)):
                nd = norm_diff(groups[cohort_keys[i]], groups[cohort_keys[j]])
                if not np.isnan(nd):
                    nd_vals.append(abs(nd))
        if nd_vals:
            max_nd = max(nd_vals)
            nd_str = f"{max_nd:.3f}"
            if max_nd > 0.25:
                nd_str += "$^{\\dagger}$"
            cells.append(nd_str)
        else:
            cells.append("")

        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")

        sd_cells = []
        for c in cohort_order:
            vals = pre.loc[pre["adoption_cohort"] == c, v].dropna()
            if len(vals) > 0:
                sd_cells.append(f"({vals.std():.3f})")
            else:
                sd_cells.append("")
        sd_cells.extend(["", ""])
        lines.append(f" & " + " & ".join(sd_cells) + r" \\[3pt]")

    lines.append(r"\midrule")

    n_cells = []
    for c in cohort_order:
        n = cohort_counts.get(c, 0)
        n_cells.append(str(n))
    n_cells.extend(["", ""])
    lines.append("Teams & " + " & ".join(n_cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")

    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Pre-treatment means (2018--2020) by adoption cohort. "
                r"Standard deviations in parentheses. $F$-test $p$-value tests equality of means across cohorts. "
                r"Max $|\Delta|$ is the largest pairwise normalized difference; "
                r"$^{\dagger}$ flags imbalance exceeding conventional thresholds.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")

    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")
    save_tex(RES_DIR / "table2_balance.tex", "\n".join(lines))

    for v in balance_vars:
        groups = []
        for c in cohort_order:
            vals = pre.loc[pre["adoption_cohort"] == c, v].dropna()
            if len(vals) > 0:
                groups.append(vals.values)
        if len(groups) >= 2 and all(len(g) > 1 for g in groups):
            _, f_p = stats.f_oneway(*groups)
            status = "BALANCED" if f_p > 0.05 else "IMBALANCED"
            print(f"  {v}: F-test p={f_p:.3f} [{status}]")


def table3_treatment_timeline(team):
    print("\n" + "=" * 70)
    print("TABLE 3: Treatment Timeline")
    print("=" * 70)

    p5_confs = {"ACC", "Big 12", "Big Ten", "Pac-12", "SEC"}

    years = sorted(team["year"].unique())
    rows = []
    for yr in years:
        sub = team[team["year"] == yr]
        n_total = sub["team"].nunique()
        n_law = sub[sub["StateLawActive"] == 1]["team"].nunique()
        n_amended = sub[sub["Amended"] == 1]["team"].nunique()
        pct_treated = 100 * n_law / n_total if n_total > 0 else 0
        n_states = sub[sub["StateLawActive"] == 1]["state"].nunique()
        sub_law = sub[sub["StateLawActive"] == 1]
        n_p5 = sub_law[sub_law["conference"].isin(p5_confs)]["team"].nunique()
        n_g5 = sub_law[~sub_law["conference"].isin(p5_confs)]["team"].nunique()
        rows.append({
            "Year": yr,
            "Total Teams": n_total,
            "State Law Active": n_law,
            "States": n_states,
            "Amended": n_amended,
            "P5 Treated": n_p5,
            "G5 Treated": n_g5,
            "% Treated": round(pct_treated, 1),
        })
    csv_df = pd.DataFrame(rows)
    csv_df.to_csv(RES_DIR / "table3_treatment_timeline.csv", index=False)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{NIL Law Treatment Adoption Over Time}")
    lines.append(r"\label{tab:treatment_timeline}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(r"\begin{tabular}{lccccccc}")
    lines.append(r"\toprule")
    lines.append(r"Year & Teams & Law Active & States & Amended & P5 Treated & G5 Treated & \% Treated \\")
    lines.append(r"\midrule")
    for r in rows:
        lines.append(f"{r['Year']} & {r['Total Teams']} & {r['State Law Active']} & "
                    f"{r['States']} & {r['Amended']} & {r['P5 Treated']} & "
                    f"{r['G5 Treated']} & {r['% Treated']:.1f}\\% \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} FBS teams with an active state NIL law by year. "
                r"P5 and G5 report treated teams by conference tier. "
                r"All teams are subject to the NCAA federal NIL policy from July 2021.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table3_treatment_timeline.tex", "\n".join(lines))
    for r in rows:
        print(f"  {r['Year']}: {r['State Law Active']}/{r['Total Teams']} treated "
              f"({r['% Treated']:.0f}%), {r['States']} states, {r['Amended']} amended")


def figure1_descriptive_trends(team):
    print("\n" + "=" * 70)
    print("FIGURE 1: Relative Exposure Trends by Treatment Status")
    print("=" * 70)

    outcomes = ["pts_diff", "win_loss_pct", "points",
                "avg_rating", "high_star_share"]
    outcome_titles = {
        "pts_diff": "Point Differential",
        "win_loss_pct": "Win %",
        "points": "Recruiting Points",
        "avg_rating": "Avg. Recruit Rating",
        "high_star_share": "High-Star Share",
    }

    d = team.copy()

    def treatment_status(row):
        if row["StateLawActive"] == 0:
            return "Control"
        loo = row.get("LOO_LawShare", np.nan)
        if pd.isna(loo):
            return "Control"
        return "Symmetric (Protected)" if loo >= 0.5 else "Asymmetric (Disadvantaged)"

    d["treatment_status"] = d.apply(treatment_status, axis=1)

    group_styles = {
        "Control":                  ("#2166AC", "-.",  "D"),
        "Asymmetric (Disadvantaged)": ("#B2182B", "--", "s"),
        "Symmetric (Protected)":    ("#1A9850", "-",   "o"),
    }
    group_order = ["Control", "Asymmetric (Disadvantaged)", "Symmetric (Protected)"]
    years = sorted(d["year"].unique())

    counts = d.groupby("treatment_status")["team"].nunique()
    for g in group_order:
        print(f"  {g}: {counts.get(g, 0)} teams")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes_flat = axes.flatten()

    for idx, out in enumerate(outcomes):
        ax = axes_flat[idx]
        for grp in group_order:
            color, ls, marker = group_styles[grp]
            sub = d[d["treatment_status"] == grp]
            means = sub.groupby("year")[out].mean().reindex(years)
            sems  = sub.groupby("year")[out].sem().reindex(years)
            valid = means.notna()
            ax.plot(means.index[valid], means.values[valid],
                    marker=marker, linestyle=ls, color=color,
                    label=grp, markersize=4, linewidth=1.5)
            if sems[valid].notna().any():
                ax.fill_between(means.index[valid],
                               (means - 1.96 * sems).values[valid],
                               (means + 1.96 * sems).values[valid],
                               alpha=0.1, color=color)

        ax.axvline(x=2020.5, color="gray", linestyle=":", linewidth=1, alpha=0.7)
        title = outcome_titles.get(out, out)
        ax.set_xlabel("Year", fontsize=10)
        ax.set_ylabel(title, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        if idx == 0:
            ax.legend(fontsize=7, loc="best")
        ax.grid(axis="y", alpha=0.3)
        ax.set_xticks(years)
        ax.tick_params(axis="x", labelsize=8)

    for k in range(len(outcomes), len(axes_flat)):
        axes_flat[k].axis("off")

    fig.suptitle("Outcome Trends by Treatment Status (Exposure Asymmetry)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(RES_DIR / "figure1_descriptive_trends.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(RES_DIR / "figure1_descriptive_trends.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  Saved: figure1_descriptive_trends.pdf / .png")

    trend_rows = []
    for grp in group_order:
        sub = d[d["treatment_status"] == grp]
        for out in outcomes:
            means = sub.groupby("year")[out].mean()
            for yr, val in means.items():
                trend_rows.append({"treatment_status": grp, "outcome": out,
                                   "year": yr, "mean": val})
    pd.DataFrame(trend_rows).to_csv(RES_DIR / "figure1_descriptive_trends_data.csv", index=False)


def figure3_event_study(team):
    print("\n" + "=" * 70)
    print("FIGURE 3: Event Study with Pre-Trends F-Test")
    print("=" * 70)

    outcomes = MAIN_OUTCOMES
    outcome_titles = {
        "pts_diff": "Point Differential",
        "win_loss_pct": "Win %",
        "points": "Recruiting Points",
        "high_star_share": "High-Star Share",
    }
    outcome_ylabels = {
        "pts_diff": "Effect on Pt. Diff.",
        "win_loss_pct": "Effect on Win %",
        "points": "Effect on Recruit Pts.",
        "high_star_share": "Effect on High-Star Sh.",
    }

    rel_time_dummies = [
        "rel_time_le_m4", "rel_time_m3", "rel_time_m2",
        "rel_time_0", "rel_time_p1", "rel_time_p2", "rel_time_p3",
    ]
    pre_dummies = ["rel_time_le_m4", "rel_time_m3", "rel_time_m2"]
    k_map = {
        "rel_time_le_m4": -4, "rel_time_m3": -3, "rel_time_m2": -2,
        "rel_time_0": 0, "rel_time_p1": 1, "rel_time_p2": 2, "rel_time_p3": 3,
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes_flat = axes.flatten()
    all_es_data = []

    for idx, out in enumerate(outcomes):
        ax = axes_flat[idx]
        r = run_panel_ols(team, out, rel_time_dummies, cluster_col="state")

        ks, estimates, ci_lowers, ci_uppers = [], [], [], []

        for dummy in rel_time_dummies:
            if dummy in r["coefs"]:
                c = r["coefs"][dummy]
                k = k_map[dummy]
                ks.append(k)
                estimates.append(c["estimate"])
                ci_lowers.append(c["ci_lower"])
                ci_uppers.append(c["ci_upper"])
                all_es_data.append({
                    "outcome": out, "k": k, "dummy": dummy,
                    "estimate": c["estimate"], "std_error": c["std_error"],
                    "pvalue": c["pvalue"], "ci_lower": c["ci_lower"],
                    "ci_upper": c["ci_upper"],
                })

        # k=-1 is the omitted reference category; pin to zero so it plots on the x-axis
        ks.append(-1)
        estimates.append(0)
        ci_lowers.append(0)
        ci_uppers.append(0)
        all_es_data.append({
            "outcome": out, "k": -1, "dummy": "ref",
            "estimate": 0, "std_error": 0, "pvalue": np.nan,
            "ci_lower": 0, "ci_upper": 0,
        })

        order = np.argsort(ks)
        ks = np.array(ks)[order]
        estimates = np.array(estimates)[order]
        ci_lowers = np.array(ci_lowers)[order]
        ci_uppers = np.array(ci_uppers)[order]

        ax.fill_between(ks, ci_lowers, ci_uppers, alpha=0.2, color="#2166AC")
        ax.plot(ks, estimates, "o-", color="#2166AC", markersize=6, linewidth=1.5)
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
        ax.axvline(x=-0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_xlabel("Years Relative to State NIL Law Adoption", fontsize=10)
        ax.set_ylabel(outcome_ylabels[out], fontsize=10)
        ax.set_title(outcome_titles[out], fontsize=11, fontweight="bold")
        ax.set_xticks(range(-4, 4))
        ax.set_xticklabels([r"$\leq$-4", "-3", "-2", "-1\n(ref)", "0", "+1", "+2", r"$\geq$+3"],
                           fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", alpha=0.3)

        F_stat, F_p, q = compute_wald_pretrends(r["res_obj"], pre_dummies)
        if not np.isnan(F_stat):
            ax.text(0.03, 0.97,
                    f"Pre-trends $F$({q})={F_stat:.2f}\n$p$={F_p:.3f}",
                    transform=ax.transAxes, fontsize=8, va="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="gray", alpha=0.8))
            print(f"  {out}: F({q})={F_stat:.2f}, p={F_p:.3f} "
                  f"[{'PASS' if F_p > 0.05 else 'VIOLATION'}]")
        else:
            print(f"  {out}: F-test could not be computed")

    fig.suptitle("Event Study: Dynamic Treatment Effects of State NIL Laws",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(RES_DIR / "figure3_event_study.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(RES_DIR / "figure3_event_study.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  Saved: figure3_event_study.pdf / .png")

    pd.DataFrame(all_es_data).to_csv(RES_DIR / "figure3_event_study_data.csv", index=False)


def table4_team_main(team):
    """Main team-level results: TWFE binary (Panel A) as naive benchmark,
    Callaway-Sant'Anna overall ATT (Panel B) as preferred estimator,
    CS dynamic event-study aggregation (Panel C)."""
    print("\n" + "=" * 70)
    print("TABLE 4: Main Results (TWFE + CS)")
    print("=" * 70)

    outcomes = MAIN_OUTCOMES

    twfe_results = {}
    for out in outcomes:
        r = run_panel_ols(team, out, ["StateLawActive"], cluster_col="state")
        twfe_results[out] = r
        c = r["coefs"]["StateLawActive"]
        sig = "*" if c["pvalue"] < 0.10 else ""
        print(f"  TWFE {out}: coef={c['estimate']:.3f}{sig}, p={c['pvalue']:.3f}, N={r['n_obs']}")

    d = team[["team", "year", "adoption_year"] + outcomes].copy()
    d["ggroup"] = d["adoption_year"].fillna(0).astype(int)
    team_map = {t: i + 1 for i, t in enumerate(sorted(d["team"].unique()))}
    d["team_id"] = d["team"].map(team_map)

    cs_results = {}
    for out in outcomes:
        print(f"\n  --- CS: {label(out)} ---")
        dd = d[["team_id", "year", "ggroup", out]].dropna().copy()
        try:
            model = ATTgt(
                yname=out, tname="year", idname="team_id", gname="ggroup",
                data=dd, control_group='nevertreated', anticipation=0, biters=999,
            )
            model.fit(est_method='reg')

            model.aggte(typec='simple')
            simple = model.atte
            overall_att = float(simple['overall_att'])
            overall_se = float(np.atleast_1d(simple['overall_se']).ravel()[0])
            p_overall = 2 * (1 - stats.norm.cdf(abs(overall_att / overall_se))) if overall_se > 0 else np.nan
            print(f"  CS Overall ATT: {overall_att:.4f}, SE: {overall_se:.4f}, p: {p_overall:.4f}")

            model.aggte(typec='dynamic')
            dyn = model.atte
            dyn_egt = np.array(dyn['egt']).astype(int)
            dyn_att = np.array(dyn['att_egt']).ravel()
            dyn_se = np.atleast_2d(dyn['se_egt']).ravel()

            cs_results[out] = {
                "overall_att": overall_att, "overall_se": overall_se,
                "overall_p": p_overall,
                "dyn_egt": dyn_egt, "dyn_att": dyn_att, "dyn_se": dyn_se,
            }
        except Exception as e:
            print(f"  CS ERROR for {out}: {e}")
            cs_results[out] = None

    csv_rows = []
    for out in outcomes:
        tw = twfe_results[out]["coefs"]["StateLawActive"]
        csv_rows.append({
            "outcome": out, "estimator": "TWFE_Binary",
            "estimate": tw["estimate"], "std_error": tw["std_error"],
            "pvalue": tw["pvalue"], "n_obs": twfe_results[out]["n_obs"],
            "r2_within": twfe_results[out]["r2_within"],
        })
        if cs_results.get(out):
            cs = cs_results[out]
            csv_rows.append({
                "outcome": out, "estimator": "CS_Overall_ATT",
                "estimate": cs["overall_att"], "std_error": cs["overall_se"],
                "pvalue": cs["overall_p"],
            })
            for k, att_k, se_k in zip(cs["dyn_egt"], cs["dyn_att"], cs["dyn_se"]):
                p_k = 2 * (1 - stats.norm.cdf(abs(att_k / se_k))) if se_k > 0 else np.nan
                csv_rows.append({
                    "outcome": out, "estimator": f"CS_dynamic_e{k:+d}",
                    "estimate": att_k, "std_error": se_k, "pvalue": p_k,
                })
    pd.DataFrame(csv_rows).to_csv(RES_DIR / "table4_team_main.csv", index=False)

    valid = [o for o in outcomes if cs_results.get(o) is not None]
    ncols = len(outcomes)
    col_spec = "l" + "c" * ncols
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{The Effect of State NIL Laws on Team Outcomes}")
    lines.append(r"\label{tab:team_main}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    headers = " & ".join([f"({i+1})" for i in range(ncols)])
    lines.append(f" & {headers} \\\\")
    outcome_headers = " & ".join([label(o) for o in outcomes])
    lines.append(f" & {outcome_headers} \\\\")
    lines.append(r"\midrule")

    lines.append(r"\multicolumn{" + str(ncols + 1) + r"}{l}{\textit{Panel A: TWFE Binary}} \\[3pt]")
    coef_row = "State NIL Law"
    se_row = ""
    for out in outcomes:
        c = twfe_results[out]["coefs"]["StateLawActive"]
        coef_row += f" & {fmt_coef(c['estimate'], c['pvalue'])}"
        se_row += f" & {fmt_se(c['std_error'])}"
    lines.append(coef_row + r" \\")
    lines.append(se_row + r" \\[6pt]")

    lines.append(r"\multicolumn{" + str(ncols + 1) + r"}{l}{\textit{Panel B: Callaway \& Sant'Anna Overall ATT}} \\[3pt]")
    coef_row = r"CS ATT"
    se_row = ""
    for out in outcomes:
        cs = cs_results.get(out)
        if cs:
            coef_row += f" & {fmt_coef(cs['overall_att'], cs['overall_p'])}"
            se_row += f" & {fmt_se(cs['overall_se'])}"
        else:
            coef_row += " &"
            se_row += " &"
    lines.append(coef_row + r" \\")
    lines.append(se_row + r" \\[6pt]")

    lines.append(r"\multicolumn{" + str(ncols + 1) + r"}{l}{\textit{Panel C: CS Dynamic Effects (Event Study)}} \\[3pt]")
    all_egt = set()
    for out in valid:
        all_egt.update(cs_results[out]["dyn_egt"].tolist())
    all_egt = sorted([k for k in all_egt if -4 <= k <= 4])

    for k in all_egt:
        k_label = f"$e = {k:+d}$" if k != 0 else "$e = 0$ (Adoption)"
        coef_row = k_label
        se_row = ""
        for out in outcomes:
            cs = cs_results.get(out)
            if cs:
                idx = np.where(cs["dyn_egt"] == k)[0]
                if len(idx) > 0:
                    i = idx[0]
                    att_k = cs["dyn_att"][i]
                    se_k = cs["dyn_se"][i]
                    p_k = 2 * (1 - stats.norm.cdf(abs(att_k / se_k))) if se_k > 0 else np.nan
                    coef_row += f" & {fmt_coef(att_k, p_k)}"
                    se_row += f" & {fmt_se(se_k)}"
                else:
                    coef_row += " &"
                    se_row += " &"
            else:
                coef_row += " &"
                se_row += " &"
        lines.append(coef_row + r" \\")
        lines.append(se_row + r" \\[2pt]")

    lines.append(r"\midrule")
    lines.append("Team FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Year FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Cluster (Panel A) & " + " & ".join(["State"] * ncols) + r" \\")
    lines.append("Control Group (B, C) & " + " & ".join(["Never-treated"] * ncols) + r" \\")

    obs_row = "Observations"
    for out in outcomes:
        obs_row += f" & {twfe_results[out]['n_obs']:,}"
    lines.append(obs_row + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Each column is a separate outcome. "
                r"Panel A: TWFE with team and year fixed effects; state-clustered standard errors. "
                r"Panels B--C: Callaway--Sant'Anna (2021) estimates, never-treated control group. "
                r"Panel B is the overall ATT; Panel C shows event-time effects ($e = -1$ omitted). "
                r"Bootstrap standard errors (999 iterations) in parentheses. "
                r"$^{*}p < 0.10$, $^{**}p < 0.05$, $^{***}p < 0.01$.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table4_team_main.tex", "\n".join(lines))
    return twfe_results, cs_results


def table5_heterogeneous(team):
    """Spillover heterogeneity. Panel A: additive own-law + peer-share.
    Panel B: own-law x high-peer-exposure interaction."""
    print("\n" + "=" * 70)
    print("TABLE 5: Spillover Heterogeneity (LOO LawShare)")
    print("=" * 70)

    outcomes = MAIN_OUTCOMES

    exog_a = ["StateLawActive", "LOO_LawShare"]
    results_a = {}
    for out in outcomes:
        r = run_panel_ols(team, out, exog_a, cluster_col="state")
        results_a[out] = r
        if r:
            for coef_name in exog_a:
                if coef_name in r["coefs"]:
                    c = r["coefs"][coef_name]
                    sig = "*" if c["pvalue"] < 0.10 else ""
                    print(f"  A | {out} | {coef_name}: coef={c['estimate']:.3f}{sig}, p={c['pvalue']:.3f}")
        else:
            print(f"  A | {out}: insufficient data")

    # HighPeerExposure is the binary majority-peers-treated split (defined in
    # step 3). StateLaw_x_HighPeer asks whether the own-law effect differs for
    # teams whose conference is majority- vs. minority-treated.
    exog_b = ["StateLawActive", "HighPeerExposure", "StateLaw_x_HighPeer"]
    results_b = {}
    for out in outcomes:
        r = run_panel_ols(team, out, exog_b, cluster_col="state")
        results_b[out] = r
        if r:
            for coef_name in exog_b:
                if coef_name in r["coefs"]:
                    c = r["coefs"][coef_name]
                    sig = "*" if c["pvalue"] < 0.10 else ""
                    print(f"  B | {out} | {coef_name}: coef={c['estimate']:.3f}{sig}, p={c['pvalue']:.3f}")
        else:
            print(f"  B | {out}: insufficient data")

    csv_rows = []
    for panel_label, exog_list, res_dict in [("A_additive", exog_a, results_a),
                                              ("B_interaction", exog_b, results_b)]:
        for out in outcomes:
            if res_dict[out] is None:
                continue
            for coef_name in exog_list:
                if coef_name in res_dict[out]["coefs"]:
                    c = res_dict[out]["coefs"][coef_name]
                    csv_rows.append({
                        "panel": panel_label, "outcome": out, "coefficient": coef_name,
                        "estimate": c["estimate"], "std_error": c["std_error"],
                        "pvalue": c["pvalue"], "n_obs": res_dict[out]["n_obs"],
                        "r2_within": res_dict[out]["r2_within"],
                    })
    pd.DataFrame(csv_rows).to_csv(RES_DIR / "table5_heterogeneous.csv", index=False)

    valid_outcomes = [o for o in outcomes if results_a[o] is not None]
    ncols = len(valid_outcomes)
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Spillover Effects of NIL Laws: Leave-One-Out Conference Exposure}")
    lines.append(r"\label{tab:heterogeneous}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(f"\\begin{{tabular}}{{l{'c' * ncols}}}")
    lines.append(r"\toprule")
    headers = " & ".join([f"({i+1})" for i in range(ncols)])
    lines.append(f" & {headers} \\\\")
    outcome_headers = " & ".join([label(o) for o in valid_outcomes])
    lines.append(f" & {outcome_headers} \\\\")
    lines.append(r"\midrule")

    lines.append(r"\multicolumn{" + str(ncols + 1) + r"}{l}{\textit{Panel A: Additive Spillover}} \\[3pt]")
    for coef_name in exog_a:
        coef_row = label(coef_name)
        se_row = ""
        for out in valid_outcomes:
            if coef_name in results_a[out]["coefs"]:
                c = results_a[out]["coefs"][coef_name]
                coef_row += f" & {fmt_coef(c['estimate'], c['pvalue'])}"
                se_row += f" & {fmt_se(c['std_error'])}"
            else:
                coef_row += " &"
                se_row += " &"
        lines.append(coef_row + r" \\")
        lines.append(se_row + r" \\[3pt]")

    lines.append(r"\\[-6pt]")

    lines.append(r"\multicolumn{" + str(ncols + 1) + r"}{l}{\textit{Panel B: High-Peer-Exposure Interaction}} \\[3pt]")
    for coef_name in exog_b:
        coef_row = label(coef_name)
        se_row = ""
        for out in valid_outcomes:
            if coef_name in results_b[out]["coefs"]:
                c = results_b[out]["coefs"][coef_name]
                coef_row += f" & {fmt_coef(c['estimate'], c['pvalue'])}"
                se_row += f" & {fmt_se(c['std_error'])}"
            else:
                coef_row += " &"
                se_row += " &"
        lines.append(coef_row + r" \\")
        lines.append(se_row + r" \\[3pt]")

    lines.append(r"\midrule")
    lines.append("Team FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Year FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Cluster & " + " & ".join(["State"] * ncols) + r" \\")

    obs_row = "Observations"
    for out in valid_outcomes:
        obs_row += f" & {results_a[out]['n_obs']:,}"
    lines.append(obs_row + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Team and year fixed effects; standard errors clustered at the state level. "
                r"Panel A: additive effects of own state NIL law and leave-one-out peer-law share. "
                r"Panel B: own-law indicator interacted with High Peer Exposure "
                r"($\mathbf{1}[\text{LOO\_LawShare}_{i,c,t} > 0.5]$). "
                r"State NIL Law captures the own-law effect when fewer than half of conference peers are treated; "
                r"NIL Law $\times$ High Peer captures the differential effect when the majority are also treated. "
                r"Independent teams excluded. "
                r"$^{*}p < 0.10$, $^{**}p < 0.05$, $^{***}p < 0.01$.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table5_heterogeneous.tex", "\n".join(lines))
    return results_a, results_b


def table6_conference(conf):
    """Conference-level HHI / Noll-Scully on LawShare. With ~10 clusters,
    asymptotic SEs are unreliable, so a wild cluster bootstrap is reported
    alongside the asymptotic p-values."""
    print("\n" + "=" * 70)
    print("TABLE 6: Conference-Level Competitive Balance")
    print("=" * 70)

    cb_outcomes = ["cb_hhi_confwinpct", "cb_nollscully_confwinpct"]

    results = {}
    for out in cb_outcomes:
        r = run_panel_ols(conf, out, ["LawShare"],
                          entity_col="conference", time_col="year",
                          cluster_col=None, cluster_entity=True)
        results[out] = r
        if r and "LawShare" in r["coefs"]:
            c = r["coefs"]["LawShare"]
            sig = "*" if c["pvalue"] < 0.10 else ""
            print(f"  {out}: coef={c['estimate']:.3f}{sig}, p={c['pvalue']:.3f}")

    def wild_cluster_bootstrap(y, X, cluster_ids, param_idx, n_boot=9999, seed=42):
        """Wild cluster bootstrap (Rademacher weights, restricted null) per
        Cameron, Gelbach & Miller (2008); G~=10 conferences makes asymptotic
        cluster-robust SEs unreliable."""
        rng = np.random.RandomState(seed)
        n = len(y)
        clusters = np.unique(cluster_ids)
        G = len(clusters)

        beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
        t_orig = beta_hat[param_idx]

        X_r = np.delete(X, param_idx, axis=1)
        beta_r = np.linalg.lstsq(X_r, y, rcond=None)[0]
        y_r = X_r @ beta_r
        resid_r = y - y_r

        t_boots = np.empty(n_boot)
        for b in range(n_boot):
            w = rng.choice([-1.0, 1.0], size=G)
            y_star = y_r.copy()
            for g_idx, g in enumerate(clusters):
                mask = cluster_ids == g
                y_star[mask] += w[g_idx] * resid_r[mask]
            beta_star = np.linalg.lstsq(X, y_star, rcond=None)[0]
            t_boots[b] = beta_star[param_idx]

        p_value = np.mean(np.abs(t_boots - 0) >= np.abs(t_orig))
        return p_value

    wcb_pvalues = {}
    for out in cb_outcomes:
        try:
            d = conf[["conference", "year", out, "LawShare"]].dropna().copy()
            conf_dums = pd.get_dummies(d["conference"], prefix="c", drop_first=True, dtype=float)
            year_dums = pd.get_dummies(d["year"], prefix="y", drop_first=True, dtype=float)
            X = pd.concat([d[["LawShare"]], conf_dums, year_dums], axis=1)
            X = sm.add_constant(X)
            X_arr = X.values.astype(float)
            y_arr = d[out].values.astype(float)
            cluster_arr = d["conference"].values
            param_idx = list(X.columns).index("LawShare")

            wcb_p = wild_cluster_bootstrap(y_arr, X_arr, cluster_arr,
                                           param_idx, n_boot=9999, seed=42)
            wcb_pvalues[out] = wcb_p
            print(f"  {out} WCB p-value: {wcb_p:.4f}")
        except Exception as e:
            print(f"  {out} WCB failed: {e}")
            import traceback; traceback.print_exc()
            wcb_pvalues[out] = np.nan

    csv_rows = []
    for out in cb_outcomes:
        r = results[out]
        if r and "LawShare" in r["coefs"]:
            c = r["coefs"]["LawShare"]
            csv_rows.append({
                "treatment": "LawShare", "outcome": out,
                "estimate": c["estimate"], "std_error": c["std_error"],
                "pvalue_asymptotic": c["pvalue"],
                "pvalue_wcb": wcb_pvalues.get(out, np.nan),
                "n_obs": r["n_obs"], "r2_within": r["r2_within"],
            })
    pd.DataFrame(csv_rows).to_csv(RES_DIR / "table6_conference.csv", index=False)

    ncols = len(cb_outcomes)
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{NIL Law Exposure and Within-Conference Competitive Balance}")
    lines.append(r"\label{tab:conference}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(f"\\begin{{tabular}}{{l{'c' * ncols}}}")
    lines.append(r"\toprule")
    headers = " & ".join([f"({i+1})" for i in range(ncols)])
    lines.append(f" & {headers} \\\\")
    outcome_headers = " & ".join([label(o) for o in cb_outcomes])
    lines.append(f" & {outcome_headers} \\\\")
    lines.append(r"\midrule")

    coef_row = "NIL Law Share"
    se_row = ""
    for out in cb_outcomes:
        r = results[out]
        if r and "LawShare" in r["coefs"]:
            c = r["coefs"]["LawShare"]
            dec = 1 if abs(c["estimate"]) > 10 else 3
            coef_row += f" & {fmt_coef(c['estimate'], c['pvalue'], dec=dec)}"
            se_row += f" & {fmt_se(c['std_error'], dec=dec)}"
        else:
            coef_row += " &"
            se_row += " &"
    lines.append(coef_row + r" \\")
    lines.append(se_row + r" \\[3pt]")

    p_asym_row = "Asymptotic $p$-value"
    for out in cb_outcomes:
        r = results[out]
        if r and "LawShare" in r["coefs"]:
            p = r["coefs"]["LawShare"]["pvalue"]
            p_asym_row += f" & {p:.3f}"
        else:
            p_asym_row += " &"
    lines.append(p_asym_row + r" \\")

    p_wcb_row = "Wild bootstrap $p$-value"
    for out in cb_outcomes:
        wp = wcb_pvalues.get(out, np.nan)
        if not np.isnan(wp):
            p_wcb_row += f" & {wp:.3f}"
        else:
            p_wcb_row += " &"
    lines.append(p_wcb_row + r" \\[3pt]")

    lines.append(r"\midrule")
    lines.append("Conference FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Year FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Cluster & " + " & ".join(["Conf."] * ncols) + r" \\")

    obs_row = "Observations"
    for out in cb_outcomes:
        r = results[out]
        obs_row += f" & {r['n_obs']}"
    lines.append(obs_row + r" \\")
    lines.append("Conferences & " + " & ".join(
        [str(results[cb_outcomes[0]]["n_entities"])] * ncols) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Conference-year panel with conference and year fixed effects. "
                r"NIL Law Share is the fraction of conference teams with an active state NIL law. "
                r"Standard errors clustered at the conference level (10 clusters); "
                r"wild cluster bootstrap $p$-values (Rademacher weights, 9{,}999 replications) in brackets. "
                r"$^{*}p < 0.10$, $^{**}p < 0.05$, $^{***}p < 0.01$.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table6_conference.tex", "\n".join(lines))
    return results, wcb_pvalues


def table7_placebo(team):
    """Falsification check: shift adoption back 2 years and re-estimate on the
    pre-treatment sample. Significance here would flag pre-trends or
    specification error rather than a real effect."""
    print("\n" + "=" * 70)
    print("TABLE 7: Placebo Test (Binary)")
    print("=" * 70)

    outcomes = MAIN_OUTCOMES

    team_placebo = create_placebo_variables(team, shift=2)
    pre_only = team_placebo[team_placebo["year"] <= 2020].copy()

    print(f"  Pre-treatment sample: {len(pre_only)} obs, {pre_only['team'].nunique()} teams")
    print(f"  Placebo-treated in pre-period: {pre_only['PlaceboLaw'].sum()} obs")

    placebo_binary = {}
    for out in outcomes:
        r = run_panel_ols(pre_only, out, ["PlaceboLaw"], cluster_col="state")
        placebo_binary[out] = r
        if r and "PlaceboLaw" in r["coefs"]:
            c = r["coefs"]["PlaceboLaw"]
            sig = "*" if c["pvalue"] < 0.10 else ""
            print(f"  Placebo {out}: coef={c['estimate']:.3f}{sig}, p={c['pvalue']:.3f}")
        else:
            print(f"  Placebo {out}: could not estimate")

    csv_rows = []
    for out in outcomes:
        if placebo_binary[out] and "PlaceboLaw" in placebo_binary[out]["coefs"]:
            c = placebo_binary[out]["coefs"]["PlaceboLaw"]
            csv_rows.append({
                "outcome": out, "spec": "Placebo_binary", "coefficient": "PlaceboLaw",
                "estimate": c["estimate"], "std_error": c["std_error"],
                "pvalue": c["pvalue"], "n_obs": placebo_binary[out]["n_obs"],
                "r2_within": placebo_binary[out]["r2_within"],
            })
    pd.DataFrame(csv_rows).to_csv(RES_DIR / "table7_placebo.csv", index=False)

    ncols = len(outcomes)
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Placebo Test: Falsified Treatment Timing}")
    lines.append(r"\label{tab:placebo}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(f"\\begin{{tabular}}{{l{'c' * ncols}}}")
    lines.append(r"\toprule")
    headers = " & ".join([f"({i+1})" for i in range(ncols)])
    lines.append(f" & {headers} \\\\")
    outcome_headers = " & ".join([label(o) for o in outcomes])
    lines.append(f" & {outcome_headers} \\\\")
    lines.append(r"\midrule")

    coef_row = "Placebo NIL Law"
    se_row = ""
    for out in outcomes:
        if placebo_binary[out] and "PlaceboLaw" in placebo_binary[out]["coefs"]:
            c = placebo_binary[out]["coefs"]["PlaceboLaw"]
            coef_row += f" & {fmt_coef(c['estimate'], c['pvalue'])}"
            se_row += f" & {fmt_se(c['std_error'])}"
        else:
            coef_row += " &"
            se_row += " &"
    lines.append(coef_row + r" \\")
    lines.append(se_row + r" \\[6pt]")

    lines.append(r"\midrule")
    lines.append("Team FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Year FE & " + " & ".join(["Yes"] * ncols) + r" \\")
    lines.append("Cluster & " + " & ".join(["State"] * ncols) + r" \\")
    lines.append("Sample & " + " & ".join(["2018--2020"] * ncols) + r"\\")

    obs_row = "Observations"
    for out in outcomes:
        r = placebo_binary[out]
        if r:
            obs_row += f" & {r['n_obs']:,}"
        else:
            obs_row += " &"
    lines.append(obs_row + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Placebo test shifting treatment two years before actual adoption; "
                r"sample restricted to 2018--2020. Standard errors clustered at the state level. "
                r"$^{*}p < 0.10$, $^{**}p < 0.05$, $^{***}p < 0.01$.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table7_placebo.tex", "\n".join(lines))
    return placebo_binary


def table8_robustness(team, conf):
    """Robustness. Panel A (team): vary CS control group, anticipation, COVID.
    Panel B (conference): vary COVID and a minimum-conference-size filter."""
    print("\n" + "=" * 70)
    print("TABLE 8: Robustness Checks")
    print("=" * 70)

    team_outcomes = MAIN_OUTCOMES
    robustness_configs = [
        ("Base",            {"drop_covid": False, "control_group": "nevertreated",  "anticipation": 0}),
        ("No COVID",        {"drop_covid": True,  "control_group": "nevertreated",  "anticipation": 0}),
        ("Not-yet-treated", {"drop_covid": False, "control_group": "notyettreated", "anticipation": 0}),
        ("Anticipation=1",  {"drop_covid": False, "control_group": "nevertreated",  "anticipation": 1}),
    ]

    cs_base = team[["team", "year", "adoption_year", "covid_season"] + team_outcomes].copy()
    cs_base["ggroup"] = cs_base["adoption_year"].fillna(0).astype(int)
    _team_map = {t: i + 1 for i, t in enumerate(sorted(cs_base["team"].unique()))}
    cs_base["team_id"] = cs_base["team"].map(_team_map)

    team_robust = {}
    for out in team_outcomes:
        team_robust[out] = []
        for rob_name, rob_cfg in robustness_configs:
            print(f"\n  --- CS Robustness [{rob_name}]: {out} ---")
            d_rob = cs_base.copy()
            if rob_cfg["drop_covid"]:
                d_rob = d_rob[d_rob["covid_season"] != 1]
            dd = d_rob[["team_id", "year", "ggroup", out]].dropna().copy()
            try:
                model = ATTgt(
                    yname=out, tname="year", idname="team_id", gname="ggroup",
                    data=dd, control_group=rob_cfg["control_group"],
                    anticipation=rob_cfg["anticipation"], biters=999,
                )
                model.fit(est_method='reg')
                model.aggte(typec='simple')
                simple = model.atte
                overall_att = float(simple['overall_att'])
                overall_se = float(np.atleast_1d(simple['overall_se']).ravel()[0])
                p_overall = (2 * (1 - stats.norm.cdf(abs(overall_att / overall_se)))
                             if overall_se > 0 else np.nan)
                c = {"estimate": overall_att, "std_error": overall_se, "pvalue": p_overall}
                r = {"n_obs": len(dd)}
                sig = "*" if p_overall < 0.10 else ""
                print(f"  CS ATT: {overall_att:.3f}{sig}, SE={overall_se:.3f}, p={p_overall:.3f}, N={len(dd)}")
            except Exception as e:
                print(f"  CS ERROR [{rob_name}] for {out}: {e}")
                c = {"estimate": np.nan, "std_error": np.nan, "pvalue": np.nan}
                r = {"n_obs": 0}
            team_robust[out].append((rob_name, r, c))

    conf_outcomes = ["cb_hhi_confwinpct", "cb_nollscully_confwinpct"]
    conf_robust_configs = [
        ("Base",       {"drop_covid": False, "min_teams": 0}),
        ("No COVID",   {"drop_covid": True,  "min_teams": 0}),
        ("Min 6 teams",{"drop_covid": False, "min_teams": 6}),
    ]

    conf_robust = {}
    for cout in conf_outcomes:
        conf_robust[cout] = []
        for rob_name, rob_cfg in conf_robust_configs:
            d = conf.copy()
            if rob_cfg["drop_covid"]:
                d = d[d["covid_season"] != 1]
            if rob_cfg["min_teams"] > 0:
                d = d[d["n_teams"] >= rob_cfg["min_teams"]]
            r = run_panel_ols(d, cout, ["LawShare"],
                              entity_col="conference", time_col="year",
                              cluster_col=None, cluster_entity=True)
            c = r["coefs"]["LawShare"]
            conf_robust[cout].append((rob_name, r, c))
            sig = "*" if c["pvalue"] < 0.10 else ""
            print(f"  {cout} [{rob_name}]: coef={c['estimate']:.3f}{sig}, p={c['pvalue']:.3f}")

    csv_rows = []
    for out in team_outcomes:
        for rob_name, r, c in team_robust[out]:
            csv_rows.append({
                "level": "team", "outcome": out, "treatment": "CS_Overall_ATT",
                "robustness": rob_name, "estimate": c["estimate"],
                "std_error": c["std_error"], "pvalue": c["pvalue"],
                "n_obs": r["n_obs"],
            })
    for cout in conf_outcomes:
        for rob_name, r, c in conf_robust[cout]:
            csv_rows.append({
                "level": "conference", "outcome": cout, "treatment": "LawShare",
                "robustness": rob_name, "estimate": c["estimate"],
                "std_error": c["std_error"], "pvalue": c["pvalue"],
                "n_obs": r["n_obs"], "r2_within": r["r2_within"],
            })
    pd.DataFrame(csv_rows).to_csv(RES_DIR / "table8_robustness.csv", index=False)

    n_rob = len(robustness_configs)
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Robustness Checks}")
    lines.append(r"\label{tab:robustness}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(f"\\begin{{tabular}}{{l{'c' * n_rob}}}")
    lines.append(r"\toprule")
    lines.append(r"\multicolumn{" + str(n_rob + 1) +
                r"}{l}{\textit{Panel A: Team-Level --- Callaway \& Sant'Anna Overall ATT}} \\[3pt]")
    headers = " & ".join([f"({i+1})" for i in range(n_rob)])
    lines.append(f" & {headers} \\\\")
    rob_headers = " & ".join([name for name, _, _ in team_robust["pts_diff"]])
    lines.append(f" & {rob_headers} \\\\")
    lines.append(r"\midrule")

    for out in team_outcomes:
        lines.append(f"\\textit{{Dep.\\ var.: {label(out)}}} \\\\[2pt]")
        coef_row = "CS ATT"
        se_row = ""
        for _, _, c in team_robust[out]:
            coef_row += f" & {fmt_coef(c['estimate'], c['pvalue'])}"
            se_row += f" & {fmt_se(c['std_error'])}"
        lines.append(coef_row + r" \\")
        lines.append(se_row + r" \\")

        obs_row = "Observations"
        for _, r, _ in team_robust[out]:
            obs_row += f" & {r['n_obs']:,}"
        lines.append(obs_row + r" \\[6pt]")

    lines.append(r"\midrule")

    n_crob = len(conf_robust_configs)
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{" + str(n_rob + 1) +
                r"}{l}{\textit{Panel B: Conference-Level --- NIL Law Share}} \\[3pt]")

    conf_headers = " & ".join([name for name, _ in conf_robust_configs])
    # Pad to match Panel A's column count when Panel B has fewer specs.
    padding = " & " * (n_rob - n_crob)
    lines.append(f" & {conf_headers}{padding} \\\\")
    lines.append(r"\midrule")

    for cout in conf_outcomes:
        lines.append(f"\\textit{{Dep.\\ var.: {label(cout)}}} \\\\[2pt]")
        coef_row = "NIL Law Share"
        se_row = ""
        obs_row = "Observations"

        for rob_name, r, c in conf_robust[cout]:
            coef_row += f" & {fmt_coef(c['estimate'], c['pvalue'])}"
            se_row += f" & {fmt_se(c['std_error'])}"
            obs_row += f" & {r['n_obs']:,}"

        for _ in range(n_rob - n_crob):
            coef_row += " & "
            se_row += " & "
            obs_row += " & "

        lines.append(coef_row + r" \\")
        lines.append(se_row + r" \\")
        lines.append(obs_row + r" \\[6pt]")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Panel A: Callaway--Sant'Anna (2021) overall ATT; team and year fixed effects; "
                r"bootstrap standard errors (999 iterations). "
                r"Col.\ (1) baseline (never-treated controls); (2) excludes 2020; "
                r"(3) not-yet-treated controls; (4) one period of anticipation. "
                r"Panel B: coefficient on NIL Law Share from conference fixed-effects models across alternative samples. "
                r"$^{*}p < 0.10$, $^{**}p < 0.05$, $^{***}p < 0.01$.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table8_robustness.tex", "\n".join(lines))
    return team_robust, conf_robust


def figure2_cb_trends(conf, team):
    print("\n" + "=" * 70)
    print("FIGURE 2: Competitive Balance Trends by Exposure Asymmetry")
    print("=" * 70)

    d = conf[["conference", "year", "LawShare", "cb_hhi_confwinpct"]].dropna().copy()

    def asymmetry_group(ls):
        if ls == 0:
            return "No Law"
        if ls < 0.5:
            return "High Asymmetry"
        return "Symmetric"

    d["asym_group"] = d["LawShare"].apply(asymmetry_group)

    counts = d.groupby("asym_group")["conference"].nunique()
    print(f"  Conference-years per group: {d.groupby('asym_group').size().to_dict()}")
    print(f"  Unique conferences per group: {counts.to_dict()}")

    group_styles = {
        "No Law":          ("#2166AC", "-.",  "D"),
        "High Asymmetry":  ("#B2182B", "--",  "s"),
        "Symmetric":       ("#1A9850", "-",   "o"),
    }
    group_order = ["No Law", "High Asymmetry", "Symmetric"]
    years = sorted(d["year"].unique())

    fig, ax = plt.subplots(figsize=(8, 5))

    for grp in group_order:
        color, ls, marker = group_styles[grp]
        sub = d[d["asym_group"] == grp]
        means = sub.groupby("year")["cb_hhi_confwinpct"].mean().reindex(years)
        sems  = sub.groupby("year")["cb_hhi_confwinpct"].sem().reindex(years)
        valid = means.notna()
        ax.plot(means.index[valid], means.values[valid],
                marker=marker, linestyle=ls, color=color,
                label=grp, markersize=5, linewidth=1.8)
        if sems[valid].notna().any():
            ax.fill_between(means.index[valid],
                           (means - 1.96 * sems).values[valid],
                           (means + 1.96 * sems).values[valid],
                           alpha=0.12, color=color)

    ax.axvline(x=2020.5, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("HHI (Conference Win %)", fontsize=11)
    ax.set_title("Conference Competitive Balance by Exposure Asymmetry",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticks(years)
    ax.tick_params(axis="x", labelsize=9)

    plt.tight_layout()
    fig.savefig(RES_DIR / "figure2_cb_trends.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(RES_DIR / "figure2_cb_trends.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  Saved: figure2_cb_trends.pdf / .png")


def goodman_bacon_decompose(team):
    """Goodman-Bacon (2021) decomposition of the pts_diff TWFE estimator into
    its constituent 2x2 DiD comparisons and their weights."""
    print("\n" + "=" * 70)
    print("TABLE 9 + FIGURE 4: Goodman-Bacon Decomposition")
    print("=" * 70)

    outcome = "pts_diff"
    treatment = "StateLawActive"

    d = team[["team", "year", outcome, treatment, "adoption_year", "state"]].dropna(
        subset=[outcome]).copy()

    def get_cohort(x):
        if pd.isna(x):
            return "Never"
        return str(int(x))

    d["cohort"] = d["adoption_year"].apply(get_cohort)
    cohorts = sorted(d["cohort"].unique())
    print(f"  Cohorts: {cohorts}")
    print(f"  Cohort sizes: {d.groupby('cohort')['team'].nunique().to_dict()}")

    twfe_result = run_panel_ols(team, outcome, [treatment], cluster_col="state")
    twfe_est = twfe_result["coefs"][treatment]["estimate"]
    print(f"  Overall TWFE estimate: {twfe_est:.4f}")

    decomp_rows = []

    for i, g in enumerate(cohorts):
        for j, gprime in enumerate(cohorts):
            if i >= j:
                continue

            pair = d[d["cohort"].isin([g, gprime])].copy()
            if pair["team"].nunique() < 4:
                continue

            n_g = pair[pair["cohort"] == g]["team"].nunique()
            n_gprime = pair[pair["cohort"] == gprime]["team"].nunique()

            if g == "Never" or gprime == "Never":
                comp_type = "Treated vs. Never"
            else:
                g_year = int(g)
                gp_year = int(gprime)
                if g_year < gp_year:
                    comp_type = "Early vs. Late"
                else:
                    comp_type = "Late vs. Early"

            try:
                pair_indexed = pair.set_index(["team", "year"])
                mod = PanelOLS(
                    pair_indexed[outcome].astype(float),
                    pair_indexed[[treatment]].astype(float),
                    entity_effects=True, time_effects=True, drop_absorbed=True,
                )
                res = mod.fit(cov_type="unadjusted")

                if treatment in res.params.index:
                    did_est = res.params[treatment]
                    did_se = res.std_errors[treatment]

                    # Goodman-Bacon (2021): weight = cohort-size product times within-pair treatment variance
                    treat_var = pair[treatment].var()
                    weight = n_g * n_gprime * treat_var

                    decomp_rows.append({
                        "cohort_g": g,
                        "cohort_gprime": gprime,
                        "comparison_type": comp_type,
                        "did_estimate": did_est,
                        "did_se": did_se,
                        "n_g": n_g,
                        "n_gprime": n_gprime,
                        "weight_raw": weight,
                    })
            except Exception as e:
                print(f"  Warning: Could not estimate {g} vs {gprime}: {e}")
                continue

    if len(decomp_rows) == 0:
        print("  WARNING: No valid 2x2 comparisons found")
        return

    decomp_df = pd.DataFrame(decomp_rows)

    total_weight = decomp_df["weight_raw"].sum()
    if total_weight > 0:
        decomp_df["weight"] = decomp_df["weight_raw"] / total_weight
    else:
        decomp_df["weight"] = 1.0 / len(decomp_df)

    weighted_avg = (decomp_df["did_estimate"] * decomp_df["weight"]).sum()
    print(f"  Weighted average of 2x2 DiDs: {weighted_avg:.4f}")
    print(f"  TWFE estimate: {twfe_est:.4f}")

    for ct in decomp_df["comparison_type"].unique():
        sub = decomp_df[decomp_df["comparison_type"] == ct]
        w = sub["weight"].sum()
        avg_est = (sub["did_estimate"] * sub["weight"]).sum() / w if w > 0 else np.nan
        print(f"  {ct}: weight={w:.3f}, avg 2x2 DiD={avg_est:.3f}, n_pairs={len(sub)}")

    decomp_df.to_csv(RES_DIR / "table9_staggered_did.csv", index=False)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Goodman-Bacon Decomposition of TWFE Estimator}")
    lines.append(r"\label{tab:staggered_did}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Comparison Type & Weight & Avg.\ 2$\times$2 DiD & $N$ Pairs & $N$ Teams \\")
    lines.append(r"\midrule")

    for ct in ["Treated vs. Never", "Early vs. Late", "Late vs. Early"]:
        sub = decomp_df[decomp_df["comparison_type"] == ct]
        if len(sub) == 0:
            continue
        w = sub["weight"].sum()
        avg_est = (sub["did_estimate"] * sub["weight"]).sum() / w if w > 0 else np.nan
        n_pairs = len(sub)
        n_teams = sub[["n_g", "n_gprime"]].values.sum()
        lines.append(f"{ct} & {w:.3f} & {avg_est:.3f} & {n_pairs} & {n_teams} \\\\")

    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Overall TWFE}} & \\textbf{{1.000}} & "
                f"\\textbf{{{twfe_est:.3f}}} & & \\\\")
    lines.append(f"Weighted avg.\\ of 2$\\times$2 & 1.000 & {weighted_avg:.3f} & & \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Goodman-Bacon decomposition of the TWFE estimator for point differential. "
                r"Each row reports a 2$\times$2 DiD comparison type and its weight in the aggregate estimate.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table9_staggered_did.tex", "\n".join(lines))

    fig, ax = plt.subplots(figsize=(7, 4.5))

    colors = {
        "Treated vs. Never": "#2166AC",
        "Early vs. Late": "#B2182B",
        "Late vs. Early": "#F4A582",
    }
    markers = {
        "Treated vs. Never": "o",
        "Early vs. Late": "s",
        "Late vs. Early": "D",
    }

    for ct in ["Treated vs. Never", "Early vs. Late", "Late vs. Early"]:
        sub = decomp_df[decomp_df["comparison_type"] == ct]
        if len(sub) == 0:
            continue
        ax.scatter(sub["did_estimate"], sub["weight"],
                   c=colors.get(ct, "gray"), marker=markers.get(ct, "o"),
                   s=80, label=ct, edgecolors="black", linewidth=0.5, zorder=5)

    ax.axvline(x=twfe_est, color="black", linestyle="--", linewidth=1.5,
               label=f"TWFE estimate ({twfe_est:.2f})", zorder=3)

    ax.set_xlabel("2×2 DiD Estimate (Point Differential)", fontsize=11)
    ax.set_ylabel("Weight", fontsize=11)
    ax.set_title("Goodman-Bacon Decomposition", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="best")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(RES_DIR / "figure4_goodman_bacon.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(RES_DIR / "figure4_goodman_bacon.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved: figure4_goodman_bacon.pdf / .png")

    return decomp_df


def table10_callaway_santanna(team):
    """CS sensitivity: re-estimate with not-yet-treated controls (larger
    comparison set) to compare against Table 4's never-treated baseline."""
    print("\n" + "=" * 70)
    print("TABLE 10: CS Not-Yet-Treated Sensitivity")
    print("=" * 70)

    outcomes = MAIN_OUTCOMES

    d = team[["team", "year", "adoption_year"] + outcomes].copy()
    d["ggroup"] = d["adoption_year"].fillna(0).astype(int)
    team_map = {t: i + 1 for i, t in enumerate(sorted(d["team"].unique()))}
    d["team_id"] = d["team"].map(team_map)

    cohort_counts = d.groupby("ggroup")["team_id"].nunique()
    print(f"  Cohort sizes: {cohort_counts.to_dict()}")

    cs_never = {}
    cs_notyet = {}

    for out in outcomes:
        dd = d[["team_id", "year", "ggroup", out]].dropna().copy()

        for cg_name, cg_label, store in [
            ("nevertreated", "Never-treated", cs_never),
            ("notyettreated", "Not-yet-treated", cs_notyet),
        ]:
            print(f"\n  --- {label(out)} ({cg_label}) ---")
            try:
                model = ATTgt(
                    yname=out, tname="year", idname="team_id", gname="ggroup",
                    data=dd, control_group=cg_name, anticipation=0, biters=999,
                )
                model.fit(est_method='reg')

                model.aggte(typec='simple')
                simple = model.atte
                overall_att = float(simple['overall_att'])
                overall_se = float(np.atleast_1d(simple['overall_se']).ravel()[0])
                p_overall = 2 * (1 - stats.norm.cdf(abs(overall_att / overall_se))) if overall_se > 0 else np.nan
                print(f"  CS ATT ({cg_label}): {overall_att:.4f}, SE: {overall_se:.4f}, p: {p_overall:.4f}")

                model.aggte(typec='dynamic')
                dyn = model.atte
                dyn_egt = np.array(dyn['egt']).astype(int)
                dyn_att = np.array(dyn['att_egt']).ravel()
                dyn_se = np.atleast_2d(dyn['se_egt']).ravel()

                store[out] = {
                    "overall_att": overall_att, "overall_se": overall_se,
                    "overall_p": p_overall,
                    "dyn_egt": dyn_egt, "dyn_att": dyn_att, "dyn_se": dyn_se,
                }
            except Exception as e:
                print(f"  CS ERROR ({cg_label}) for {out}: {e}")
                store[out] = None

    csv_rows = []
    for out in outcomes:
        for cg_label, store in [("never_treated", cs_never), ("not_yet_treated", cs_notyet)]:
            cs = store.get(out)
            if cs:
                csv_rows.append({
                    "outcome": out, "control_group": cg_label,
                    "estimate": cs["overall_att"], "std_error": cs["overall_se"],
                    "pvalue": cs["overall_p"],
                })
                for k, att_k, se_k in zip(cs["dyn_egt"], cs["dyn_att"], cs["dyn_se"]):
                    p_k = 2 * (1 - stats.norm.cdf(abs(att_k / se_k))) if se_k > 0 else np.nan
                    csv_rows.append({
                        "outcome": out, "control_group": cg_label,
                        "estimator": f"CS_dynamic_e{k:+d}",
                        "estimate": att_k, "std_error": se_k, "pvalue": p_k,
                    })
    pd.DataFrame(csv_rows).to_csv(RES_DIR / "table10_callaway_santanna.csv", index=False)

    valid = [o for o in outcomes if cs_never.get(o) is not None and cs_notyet.get(o) is not None]
    if not valid:
        print("  No valid CS results — skipping LaTeX table")
        return cs_never, cs_notyet

    ncols = len(valid)
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Callaway \& Sant'Anna (2021): Control Group Sensitivity}")
    lines.append(r"\label{tab:callaway_santanna}")
    lines.append(r"\small")
    lines.append(r"\begin{threeparttable}")
    lines.append(r"\begin{adjustbox}{max totalsize={\textwidth}{0.90\textheight},center}")
    lines.append(f"\\begin{{tabular}}{{l{'c' * ncols}}}")
    lines.append(r"\toprule")
    headers = " & ".join([f"({i+1})" for i in range(ncols)])
    lines.append(f" & {headers} \\\\")
    outcome_headers = " & ".join([label(o) for o in valid])
    lines.append(f" & {outcome_headers} \\\\")
    lines.append(r"\midrule")

    lines.append(r"\multicolumn{" + str(ncols + 1) +
                r"}{l}{\textit{Panel A: Never-Treated Control Group}} \\[3pt]")
    coef_row = "CS ATT"
    se_row = ""
    for out in valid:
        cs = cs_never[out]
        coef_row += f" & {fmt_coef(cs['overall_att'], cs['overall_p'])}"
        se_row += f" & {fmt_se(cs['overall_se'])}"
    lines.append(coef_row + r" \\")
    lines.append(se_row + r" \\[6pt]")

    lines.append(r"\multicolumn{" + str(ncols + 1) +
                r"}{l}{\textit{Panel B: Not-Yet-Treated Control Group}} \\[3pt]")
    coef_row = "CS ATT"
    se_row = ""
    for out in valid:
        cs = cs_notyet[out]
        coef_row += f" & {fmt_coef(cs['overall_att'], cs['overall_p'])}"
        se_row += f" & {fmt_se(cs['overall_se'])}"
    lines.append(coef_row + r" \\")
    lines.append(se_row + r" \\[6pt]")

    lines.append(r"\midrule")
    lines.append("Est.\\ Method & " + " & ".join(["Outcome reg."] * ncols) + r" \\")
    lines.append("Bootstrap Iters & " + " & ".join(["999"] * ncols) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    lines.append(r"\begin{tablenotes}[flushleft]")
    lines.append(r"\footnotesize")
    lines.append(r"\item[] \begin{minipage}[t]{0.97\textwidth}")
    lines.append(r"\textit{Notes:} Callaway--Sant'Anna (2021) overall ATT under two control group specifications. "
                r"Panel A: never-treated controls (baseline). Panel B: not-yet-treated controls. "
                r"Bootstrap standard errors (999 iterations). "
                r"$^{*}p < 0.10$, $^{**}p < 0.05$, $^{***}p < 0.01$.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{threeparttable}")
    lines.append(r"\end{table}")

    save_tex(RES_DIR / "table10_callaway_santanna.tex", "\n".join(lines))
    return cs_never, cs_notyet


def verify_against_step3():
    print("\n" + "=" * 70)
    print("VERIFICATION: Cross-checking against Step 3")
    print("=" * 70)

    s3_team_path = BASE_DIR / "results" / "step3" / "team_level_results.csv"
    s3_conf_path = BASE_DIR / "results" / "step3" / "conference_level_results.csv"
    s3_es_path   = BASE_DIR / "results" / "step3" / "event_study_coefficients.csv"

    if not s3_team_path.exists():
        print("  Step 3 results not found, skipping verification")
        return

    s3_team = pd.read_csv(s3_team_path)
    s3_conf = pd.read_csv(s3_conf_path)
    s3_es   = pd.read_csv(s3_es_path)

    s3_check = s3_team[(s3_team["outcome"] == "pts_diff") &
                        (s3_team["spec"] == "T5_cumulative_exposure") &
                        (s3_team["robustness"] == "base")]
    if len(s3_check) > 0:
        s3_est = s3_check.iloc[0]["estimate"]
        print(f"  T5 pts_diff (Step 3): {s3_est:.6f}")

    s3_check = s3_team[(s3_team["outcome"] == "pts_diff") &
                        (s3_team["spec"] == "T1_baseline") &
                        (s3_team["robustness"] == "base")]
    if len(s3_check) > 0:
        s3_est = s3_check.iloc[0]["estimate"]
        print(f"  T1 pts_diff (Step 3): {s3_est:.6f}")

    s3_check = s3_conf[(s3_conf["outcome"] == "cb_top3_confwinpct") &
                        (s3_conf["spec"] == "C1_unweighted_share") &
                        (s3_conf["robustness"] == "base")]
    if len(s3_check) > 0:
        s3_est = s3_check.iloc[0]["estimate"]
        print(f"  C1 cb_top3_confwinpct (Step 3): {s3_est:.6f}")

    s3_check = s3_es[(s3_es["outcome"] == "pts_diff") &
                      (s3_es["robustness"] == "base") &
                      (s3_es["rel_time_k"] == 3)]
    if len(s3_check) > 0:
        s3_est = s3_check.iloc[0]["estimate"]
        print(f"  Event study pts_diff k=+3 (Step 3): {s3_est:.6f}")

    print("  (Compare these with Step 4 output above — they should match exactly)")


def run_prior_steps(force=False):
    code_dir = Path(__file__).resolve().parent
    steps = [
        ("step1_build_panel.py",         PROC_DIR / "step1_panel_merged.csv"),
        ("step2_construct_treatment.py", PROC_DIR / "step2_panel_with_treatment.csv"),
        ("step3_construct_cb_measures.py", PROC_DIR / "step3_team_panel.csv"),
    ]
    for script, expected_output in steps:
        if not force and expected_output.exists():
            print(f"[skip] {script} — output exists at {expected_output.name}")
            continue
        print(f"[run ] {script}")
        subprocess.run([sys.executable, str(code_dir / script)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="Re-run steps 1-3 even if their outputs exist")
    parser.add_argument("--skip-prior", action="store_true",
                        help="Skip steps 1-3 and only run step 4")
    args = parser.parse_args()

    if not args.skip_prior:
        run_prior_steps(force=args.force)

    print("=" * 70)
    print("STEP 4: FINAL EMPIRICAL ANALYSIS")
    print("=" * 70)

    team, conf = load_data()

    table1_summary_stats(team)
    table2_balance(team)
    table3_treatment_timeline(team)
    figure1_descriptive_trends(team)
    figure2_cb_trends(conf, team)
    figure3_event_study(team)

    twfe_results, cs_results_t4 = table4_team_main(team)
    t5_results = table5_heterogeneous(team)
    conf_results, wcb_pvals = table6_conference(conf)

    placebo_b = table7_placebo(team)
    team_robust, conf_robust = table8_robustness(team, conf)
    gb_decomp = goodman_bacon_decompose(team)
    cs_results = table10_callaway_santanna(team)

    verify_against_step3()

    elapsed = time.time() - START_TIME
    print("\n" + "=" * 70)
    print("OUTPUT FILES")
    print("=" * 70)
    for f in sorted(RES_DIR.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:45s} {size_kb:8.1f} KB")

    print(f"\nTotal runtime: {elapsed:.1f} seconds")
    print("Step 4 complete.")
