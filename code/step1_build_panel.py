"""
Build the team-year panel.
Merges four raw sources (performance, recruiting, transfers, revenue)
into a single FBS panel for 2018-2024.
"""

import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

from _pipeline_utils import (
    atomic_write_csv,
    step_banner,
    step_done,
    write_provenance,
)

# Phase 0: configuration and crosswalks

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
INT_DIR = BASE_DIR / "data" / "intermediate"
RES_DIR = BASE_DIR / "results" / "step1"

YEAR_MIN, YEAR_MAX = 2018, 2024

_t0 = step_banner("step1")

report_lines = []


def log(msg=""):
    print(msg)
    report_lines.append(str(msg))


FBS_CONFERENCES = {
    "AAC", "ACC", "Big 12", "Big Ten", "C-USA",
    "Independent", "MAC", "MWC", "Pac-12", "SEC", "Sun Belt",
}

RECRUIT_CONF_MAP = {
    "AAC": "AAC", "ACC": "ACC", "Big%2012": "Big 12", "Big%20Ten": "Big Ten",
    "C-USA": "C-USA", "IND": "Independent", "Ivy": "Ivy", "MAC": "MAC",
    "MWC": "MWC", "Pac-12": "Pac-12", "SBC": "Sun Belt", "SEC": "SEC",
    # FCS keys retained so the mapping does not silently drop rows; FCS teams
    # are filtered out further below when we restrict to FBS_CONFERENCES.
    "A-SUN": "A-Sun", "B-South": "Big South", "Big-Sky": "Big Sky",
    "CAA": "CAA", "G-West": "Great West", "MEAC": "MEAC", "MVC": "MVC",
    "NEC": "NEC", "OVC": "OVC", "OVC-BSOU": "OVC-Big South",
    "Patriot": "Patriot", "Pioneer": "Pioneer", "SLC": "Southland",
    "Southern": "Southern", "SW-AC": "SWAC", "UAC": "UAC", "WAC": "WAC",
}

STANDINGS_CONF_MAP = {
    "AMERICAN": "AAC", "ACC": "ACC", "BIG-12": "Big 12", "BIG-TEN": "Big Ten",
    "CUSA": "C-USA", "INDEPENDENT": "Independent", "MAC": "MAC", "MWC": "MWC",
    "PAC-12": "Pac-12", "SEC": "SEC", "SUN-BELT": "Sun Belt",
    # AAC duplicate and Ivy rows are dropped before this map is applied.
}

# Maps every observed team-name variant to its canonical recruitment-feed form.
TEAM_ALIAS = {
    "Byu": "BYU", "Fiu": "FIU", "Lsu": "LSU", "Smu": "SMU", "Tcu": "TCU",
    "Uab": "UAB", "Ucf": "UCF", "Ucla": "UCLA", "Unlv": "UNLV", "Usc": "USC",
    "Utep": "UTEP", "Utsa": "UTSA", "Uconn": "UConn", "Umass": "UMass",
    "Miami (Fl)": "Miami", "Miami (Oh)": "Miami (OH)",
    "Nc State": "NC State", "Pitt": "Pittsburgh",
    "Nevada-Las Vegas": "UNLV", "Connecticut": "UConn",
    "Florida International": "FIU", "Massachusetts": "UMass",
    "Middle Tennessee State": "Middle Tennessee",
    "North Carolina State": "NC State",
    "Southern Mississippi": "Southern Miss",
    "Texas Christian": "TCU",
    "Alabama Birmingham": "UAB", "Central Florida": "UCF",
    "Texas Am": "Texas A&M", "Miami Ohio": "Miami (OH)",
    "Sam Houston State": "Sam Houston",
    "Bethune Cookman": "Bethune-Cookman",
    "Arkansas Pine Bluff": "Arkansas-Pine Bluff",
    "Louisiana Monroe": "Louisiana-Monroe",
    "Southeastern Louisiana": "SE Louisiana",
    "Mcneese State": "McNeese", "Mcneese": "McNeese",
    "Ccsu": "Central Connecticut State",
    "Etsu": "East Tennessee State",
    "Aamu": "Alabama A&M",
    "Sfa": "Stephen F. Austin",
    "Southern Mississippi": "Southern Miss",
    "North Carolina State": "NC State",
    "Middle Tennessee State": "Middle Tennessee",
    "Southern Methodist": "SMU",
    "Brigham Young": "BYU",
    "Texas Christian": "TCU",
    "Hawai'I": "Hawaii",
    "Hawai'i": "Hawaii",
    "San José State": "San Jose State",
}


def normalize_team(name):
    if pd.isna(name):
        return name
    name = urllib.parse.unquote(str(name)).strip()
    if name in TEAM_ALIAS:
        return TEAM_ALIAS[name]
    return name


# Canonical team name → IPEDS school name. Private schools map to None because
# they are not required to file IPEDS revenue data.
TEAM_TO_REVNAME = {
    "Air Force": "U.S. Air Force Academy",
    "Akron": "University of Akron",
    "Alabama": "University of Alabama",
    "Appalachian State": "Appalachian State University",
    "Arizona": "University of Arizona",
    "Arizona State": "Arizona State University",
    "Arkansas": "University of Arkansas",
    "Arkansas State": "Arkansas State University",
    "Army": "U.S. Military Academy",
    "Auburn": "Auburn University",
    "Ball State": "Ball State University",
    "Baylor": None,  # private
    "Boston College": None,  # private
    "BYU": None,  # private
    "Boise State": "Boise State University",
    "Bowling Green": "Bowling Green State University",
    "Buffalo": "University at Buffalo, The State University of New York",
    "California": "University of California, Berkeley",
    "Central Michigan": "Central Michigan University",
    "Charlotte": "The University of North Carolina at Charlotte",
    "Cincinnati": "University of Cincinnati",
    "Clemson": "Clemson University",
    "Coastal Carolina": "Coastal Carolina University",
    "Colorado": "University of Colorado Boulder",
    "Colorado State": "Colorado State University",
    "Duke": None,  # private
    "East Carolina": "East Carolina University",
    "Eastern Michigan": "Eastern Michigan University",
    "FIU": "Florida International University",
    "Florida": "University of Florida",
    "Florida Atlantic": "Florida Atlantic University",
    "Florida State": "Florida State University",
    "Fresno State": "California State University, Fresno",
    "Georgia": "University of Georgia",
    "Georgia Southern": "Georgia Southern University",
    "Georgia State": "Georgia State University",
    "Georgia Tech": "Georgia Institute of Technology",
    "Hawaii": "University of Hawaii, Manoa",
    "Houston": "University of Houston",
    "Illinois": "University of Illinois Urbana-Champaign",
    "Indiana": "Indiana University, Bloomington",
    "Iowa": "University of Iowa",
    "Iowa State": "Iowa State University",
    "Jacksonville State": "Jacksonville State University",
    "James Madison": "James Madison University",
    "Kansas": "University of Kansas",
    "Kansas State": "Kansas State University",
    "Kennesaw State": "Kennesaw State University",
    "Kent State": "Kent State University",
    "Kentucky": "University of Kentucky",
    "LSU": "Louisiana State University",
    "Liberty": None,  # private
    "Louisiana": "University of Louisiana at Lafayette",
    "Louisiana Tech": "Louisiana Tech University",
    "Louisiana-Monroe": "University of Louisiana at Monroe",
    "Louisville": "University of Louisville",
    "Marshall": "Marshall University",
    "Maryland": "University of Maryland, College Park",
    "Memphis": "University of Memphis",
    "Miami": None,  # University of Miami is private
    "Miami (OH)": "Miami University",
    "Michigan": "University of Michigan",
    "Michigan State": "Michigan State University",
    "Middle Tennessee": "Middle Tennessee State University",
    "Minnesota": "University of Minnesota, Twin Cities",
    "Mississippi State": "Mississippi State University",
    "Missouri": "University of Missouri, Columbia",
    "NC State": "North Carolina State University",
    "Navy": "U.S. Naval Academy",
    "Nebraska": "University of Nebraska-Lincoln",
    "Nevada": "University of Nevada, Reno",
    "New Mexico": "University of New Mexico",
    "New Mexico State": "New Mexico State University",
    "North Carolina": "University of North Carolina, Chapel Hill",
    "North Texas": "University of North Texas",
    "Northern Illinois": "Northern Illinois University",
    "Northwestern": None,  # private
    "Notre Dame": None,  # private
    "Ohio": "Ohio University",
    "Ohio State": "The Ohio State University",
    "Oklahoma": "University of Oklahoma",
    "Oklahoma State": "Oklahoma State University",
    "Old Dominion": "Old Dominion University",
    "Ole Miss": "University of Mississippi",
    "Oregon": "University of Oregon",
    "Oregon State": "Oregon State University",
    "Penn State": "Pennsylvania State University",
    "Pittsburgh": "University of Pittsburgh",
    "Purdue": "Purdue University",
    "Rice": None,  # private
    "Rutgers": "Rutgers, The State University of New Jersey-New Brunswick",
    "SMU": None,  # private
    "Sam Houston": "Sam Houston State University",
    "San Diego State": "San Diego State University",
    "San Jose State": "San Jose State University",
    "South Alabama": "University of South Alabama",
    "South Carolina": "University of South Carolina",
    "South Florida": "University of South Florida",
    "Southern Miss": "The University of Southern Mississippi",
    "Stanford": None,  # private
    "Syracuse": None,  # private
    "TCU": None,  # private
    "Temple": "Temple University",
    "Tennessee": "The University of Tennessee",
    "Texas": "University of Texas at Austin",
    "Texas A&M": "Texas A & M University",
    "Texas State": "Texas State University",
    "Texas Tech": "Texas Tech University",
    "Toledo": "University of Toledo",
    "Troy": "Troy University",
    "Tulane": None,  # private
    "Tulsa": None,  # private
    "UAB": "University of Alabama at Birmingham",
    "UCF": "University of Central Florida",
    "UCLA": "University of California, Los Angeles",
    "UConn": "University of Connecticut",
    "UMass": "University of Massachusetts Amherst",
    "UNLV": "University of Nevada, Las Vegas",
    "USC": None,  # private
    "UTEP": "University of Texas at El Paso",
    "UTSA": "University of Texas at San Antonio",
    "Utah": "University of Utah",
    "Utah State": "Utah State University",
    "Vanderbilt": None,  # private
    "Virginia": "University of Virginia",
    "Virginia Tech": "Virginia Polytechnic Institute and State University",
    "Wake Forest": None,  # private
    "Washington": "University of Washington",
    "Washington State": "Washington State University",
    "West Virginia": "West Virginia University",
    "Western Kentucky": "Western Kentucky University",
    "Western Michigan": "Western Michigan University",
    "Wisconsin": "University of Wisconsin-Madison",
    "Wyoming": "University of Wyoming",
}

TEAM_TO_STATE = {
    "Air Force": "CO", "Akron": "OH", "Alabama": "AL", "Appalachian State": "NC",
    "Arizona": "AZ", "Arizona State": "AZ", "Arkansas": "AR", "Arkansas State": "AR",
    "Army": "NY", "Auburn": "AL", "Ball State": "IN", "Baylor": "TX",
    "Boise State": "ID", "Boston College": "MA", "Bowling Green": "OH",
    "Buffalo": "NY", "BYU": "UT", "California": "CA", "Central Michigan": "MI",
    "Charlotte": "NC", "Cincinnati": "OH", "Clemson": "SC",
    "Coastal Carolina": "SC", "Colorado": "CO", "Colorado State": "CO",
    "Duke": "NC", "East Carolina": "NC", "Eastern Michigan": "MI",
    "FIU": "FL", "Florida": "FL", "Florida Atlantic": "FL", "Florida State": "FL",
    "Fresno State": "CA", "Georgia": "GA", "Georgia Southern": "GA",
    "Georgia State": "GA", "Georgia Tech": "GA", "Hawaii": "HI",
    "Houston": "TX", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Iowa State": "IA", "Jacksonville State": "AL", "James Madison": "VA",
    "Kansas": "KS", "Kansas State": "KS", "Kennesaw State": "GA",
    "Kent State": "OH", "Kentucky": "KY", "LSU": "LA", "Liberty": "VA",
    "Louisiana": "LA", "Louisiana Tech": "LA", "Louisiana-Monroe": "LA",
    "Louisville": "KY", "Marshall": "WV", "Maryland": "MD",
    "Memphis": "TN", "Miami": "FL", "Miami (OH)": "OH", "Michigan": "MI",
    "Michigan State": "MI", "Middle Tennessee": "TN", "Minnesota": "MN",
    "Mississippi State": "MS", "Missouri": "MO", "NC State": "NC",
    "Navy": "MD", "Nebraska": "NE", "Nevada": "NV", "New Mexico": "NM",
    "New Mexico State": "NM", "North Carolina": "NC", "North Texas": "TX",
    "Northern Illinois": "IL", "Northwestern": "IL", "Notre Dame": "IN",
    "Ohio": "OH", "Ohio State": "OH", "Oklahoma": "OK", "Oklahoma State": "OK",
    "Old Dominion": "VA", "Ole Miss": "MS", "Oregon": "OR", "Oregon State": "OR",
    "Penn State": "PA", "Pittsburgh": "PA", "Purdue": "IN", "Rice": "TX",
    "Rutgers": "NJ", "SMU": "TX", "Sam Houston": "TX",
    "San Diego State": "CA", "San Jose State": "CA", "South Alabama": "AL",
    "South Carolina": "SC", "South Florida": "FL", "Southern Miss": "MS",
    "Stanford": "CA", "Syracuse": "NY", "TCU": "TX", "Temple": "PA",
    "Tennessee": "TN", "Texas": "TX", "Texas A&M": "TX", "Texas State": "TX",
    "Texas Tech": "TX", "Toledo": "OH", "Troy": "AL", "Tulane": "LA",
    "Tulsa": "OK", "UAB": "AL", "UCF": "FL", "UCLA": "CA", "UConn": "CT",
    "UMass": "MA", "UNLV": "NV", "USC": "CA", "UTEP": "TX", "UTSA": "TX",
    "Utah": "UT", "Utah State": "UT", "Vanderbilt": "TN", "Virginia": "VA",
    "Virginia Tech": "VA", "Wake Forest": "NC", "Washington": "WA",
    "Washington State": "WA", "West Virginia": "WV",
    "Western Kentucky": "KY", "Western Michigan": "MI", "Wisconsin": "WI",
    "Wyoming": "WY",
}


# Phase 1: load and clean standings

log("=" * 70)
log("PHASE 1: LOAD & CLEAN STANDINGS")
log("=" * 70)

standings_raw = pd.read_csv(RAW_DIR / "college_lvl_cfb_standings_2015_2024.csv")
log(f"Raw standings: {standings_raw.shape}")

drop_cols = [c for c in standings_raw.columns if c.startswith("Unnamed")]
drop_cols += [c for c in ["notes", "sport", "rank_current"] if c in standings_raw.columns]
standings = standings_raw.drop(columns=drop_cols)

# AAC rows are a duplicate of the AMERICAN rows but with missing performance data.
n_aac = (standings["conference"] == "AAC").sum()
standings = standings[standings["conference"] != "AAC"].copy()
log(f"Dropped {n_aac} AAC duplicate rows")

# Ivy League is FCS; the panel is restricted to FBS.
n_ivy = (standings["conference"] == "Ivy").sum()
standings = standings[standings["conference"] != "Ivy"].copy()
log(f"Dropped {n_ivy} Ivy League rows")

standings["conf_std"] = standings["conference"].map(STANDINGS_CONF_MAP)
unmapped_conf = standings[standings["conf_std"].isna()]["conference"].unique()
if len(unmapped_conf) > 0:
    log(f"WARNING: Unmapped standings conferences: {unmapped_conf}")

standings["team"] = standings["team"].apply(normalize_team)

standings = standings[(standings["year"] >= YEAR_MIN) & (standings["year"] <= YEAR_MAX)].copy()

# After the Pac-12 dissolved in 2024, Oregon State and Washington State
# appear in both PAC-12 and INDEPENDENT rows; keep only the non-Pac-12 row.
dupes = standings.duplicated(subset=["team", "year"], keep=False)
if dupes.any():
    log(f"Found {dupes.sum()} duplicate (team, year) rows in standings — deduplicating:")
    log(standings[dupes][["team", "year", "conference", "conf_std"]].to_string())
    mask_pac12_2024 = (standings["conference"] == "PAC-12") & (standings["year"] == 2024)
    standings = standings[~(dupes & mask_pac12_2024)].copy()
    log(f"Dropped PAC-12 2024 duplicates. Standings now: {standings.shape[0]} rows")

dupes = standings.duplicated(subset=["team", "year"], keep=False)
if dupes.any():
    log(f"WARNING: Still {dupes.sum()} duplicate (team, year) rows after dedup!")
else:
    log("No duplicate (team, year) in standings")

log(f"Clean standings: {standings.shape[0]} rows, "
    f"{standings['team'].nunique()} teams, "
    f"{standings['conf_std'].nunique()} conferences, "
    f"years {standings['year'].min()}-{standings['year'].max()}")

for col in ["win_loss_pct", "points_per_g", "opp_points_per_g"]:
    n_miss = standings[col].isna().sum()
    if n_miss > 0:
        log(f"  {col}: {n_miss} missing")
        log(f"    -> {standings[standings[col].isna()][['team', 'year']].to_string(index=False)}")

log()


# Phase 2: load and clean recruitment

log("=" * 70)
log("PHASE 2: LOAD & CLEAN RECRUITMENT")
log("=" * 70)

recruit_raw = pd.read_csv(RAW_DIR / "football_recruitment_2015_2026.csv")
log(f"Raw recruitment: {recruit_raw.shape}")

recruit = recruit_raw[(recruit_raw["year"] >= YEAR_MIN) & (recruit_raw["year"] <= YEAR_MAX)].copy()

recruit["conf_std"] = recruit["conference"].map(RECRUIT_CONF_MAP)
unmapped = recruit[recruit["conf_std"].isna()]["conference"].unique()
if len(unmapped) > 0:
    log(f"WARNING: Unmapped recruitment conferences: {unmapped}")

recruit["team"] = recruit["team"].apply(normalize_team)

recruit = recruit.drop(columns=[c for c in ["sport", "ranking_type"] if c in recruit.columns])

recruit_fbs = recruit[recruit["conf_std"].isin(FBS_CONFERENCES)].copy()

log(f"Recruitment (all): {recruit.shape[0]} rows, "
    f"{recruit['team'].nunique()} teams, "
    f"{recruit['conf_std'].nunique()} conferences")
log(f"Recruitment (FBS): {recruit_fbs.shape[0]} rows, "
    f"{recruit_fbs['team'].nunique()} teams, "
    f"{recruit_fbs['conf_std'].nunique()} conferences")

dupes = recruit_fbs.duplicated(subset=["team", "year"], keep=False)
if dupes.any():
    log(f"WARNING: {dupes.sum()} duplicate (team, year) in FBS recruitment:")
    log(recruit_fbs[dupes][["team", "year", "conf_std"]].to_string())
else:
    log("No duplicate (team, year) in FBS recruitment")

log()


# Phase 3: load and clean transfer portal

log("=" * 70)
log("PHASE 3: LOAD & CLEAN TRANSFER PORTAL")
log("=" * 70)

portal_raw = pd.read_csv(RAW_DIR / "transfer_portal_fb.csv")
log(f"Raw transfer portal: {portal_raw.shape}")

portal = portal_raw.drop(columns=[c for c in portal_raw.columns if c.startswith("Unnamed")])

# Ratings come in as strings with "(N/A)" sentinels and are on a 0–1 scale.
portal["rating"] = portal["rating"].replace(r"^\(\s*N/A\s*\)$", np.nan, regex=True)
portal["rating"] = pd.to_numeric(portal["rating"], errors="coerce")
portal["rating"] = portal["rating"] * 100
log(f"Ratings parsed: {portal['rating'].notna().sum()} valid, "
    f"{portal['rating'].isna().sum()} missing")

portal["home_school"] = portal["home_school"].apply(normalize_team)
portal["destination_school"] = portal["destination_school"].apply(normalize_team)

portal = portal[(portal["year"] >= YEAR_MIN) & (portal["year"] <= YEAR_MAX)].copy()
log(f"Portal after year filter: {portal.shape[0]} rows, "
    f"years {portal['year'].min()}-{portal['year'].max()}")

log("Portal year distribution:")
log(portal["year"].value_counts().sort_index().to_string())

portal_out = (
    portal.groupby(["home_school", "year"])
    .agg(
        transfers_out_count=("name", "count"),
        transfers_out_avg_rating=("rating", "mean"),
        transfers_out_rated_count=("rating", "count"),
    )
    .reset_index()
    .rename(columns={"home_school": "team"})
)

# Transfers in exclude uncommitted rows so the destination team is known.
portal_committed = portal[portal["destination_school"].notna()].copy()
portal_in = (
    portal_committed.groupby(["destination_school", "year"])
    .agg(
        transfers_in_count=("name", "count"),
        transfers_in_avg_rating=("rating", "mean"),
        transfers_in_rated_count=("rating", "count"),
    )
    .reset_index()
    .rename(columns={"destination_school": "team"})
)

portal_agg = portal_out.merge(portal_in, on=["team", "year"], how="outer")

# A missing count means the team had no transfers that year, not missing data.
for col in ["transfers_out_count", "transfers_in_count",
            "transfers_out_rated_count", "transfers_in_rated_count"]:
    portal_agg[col] = portal_agg[col].fillna(0).astype(int)

log(f"Portal aggregated: {portal_agg.shape[0]} team-year rows")
log()


# Phase 4: load and clean revenue

log("=" * 70)
log("PHASE 4: LOAD & CLEAN REVENUE")
log("=" * 70)

rev_raw = pd.read_excel(RAW_DIR / "revenue_data.xlsx", sheet_name="Data")
log(f"Raw revenue: {rev_raw.shape}")
log(f"Revenue columns: {list(rev_raw.columns)}")

# The school-name column is labelled "Data" in some exports and "School" in others.
school_col = "Data" if "Data" in rev_raw.columns else "School"
rev_raw = rev_raw.rename(columns={school_col: "school_name"})

rev_fbs = rev_raw[rev_raw["NCAA Subdivision"] == "Football Bowl Subdivision"].copy()
log(f"FBS revenue rows: {rev_fbs.shape[0]}, "
    f"{rev_fbs['school_name'].nunique()} unique schools")

# Revenue enters the panel as a single 2019 cross-section; see README for the rationale.
rev_2019 = rev_fbs[rev_fbs["Year"] == 2019][
    ["school_name", "Total Revenues", "Total Football Spending"]
].copy()
rev_2019 = rev_2019.rename(columns={
    "Total Revenues": "revenue_2019",
    "Total Football Spending": "football_spending_2019",
})
log(f"2019 revenue cross-section: {rev_2019.shape[0]} schools")

revname_to_team = {}
for team, revname in TEAM_TO_REVNAME.items():
    if revname is not None:
        revname_to_team[revname] = team

rev_2019["team"] = rev_2019["school_name"].map(revname_to_team)
matched = rev_2019["team"].notna().sum()
unmatched_rev = rev_2019[rev_2019["team"].isna()]["school_name"].tolist()
log(f"Revenue matched: {matched}/{rev_2019.shape[0]}")
if unmatched_rev:
    log(f"Unmatched revenue schools (first 20): {unmatched_rev[:20]}")

rev_2019 = rev_2019[rev_2019["team"].notna()][
    ["team", "revenue_2019", "football_spending_2019"]
].copy()

log()


# Phase 5: merge into panel

log("=" * 70)
log("PHASE 5: MERGE INTO PANEL")
log("=" * 70)

# FBS recruitment defines the panel backbone: every team-year observation
# originates from a recruitment row and other sources are left-joined onto it.
panel = recruit_fbs[["team", "year", "conf_std", "rank", "total_commits",
                      "avg_rating", "points", "5stars", "4stars", "3stars"]].copy()
panel = panel.rename(columns={"conf_std": "conference"})
log(f"Backbone (FBS recruitment): {panel.shape[0]} rows, "
    f"{panel['team'].nunique()} teams")

standings_cols = ["team", "year", "wins", "losses", "win_loss_pct",
                  "wins_conf", "losses_conf", "win_loss_pct_conf",
                  "points_per_g", "opp_points_per_g", "srs", "sos",
                  "rank_pre", "rank_min", "rank_final"]
standings_merge = standings[[c for c in standings_cols if c in standings.columns]].copy()

panel = panel.merge(standings_merge, on=["team", "year"], how="left")

standings_matched = panel["win_loss_pct"].notna().sum()
standings_total = panel.shape[0]
log(f"\nStandings merge: {standings_matched}/{standings_total} matched "
    f"({100*standings_matched/standings_total:.1f}%)")

unmatched_standings = (
    panel[panel["win_loss_pct"].isna()]
    .groupby("team")["year"].apply(list)
    .to_dict()
)
if unmatched_standings:
    log(f"Teams missing standings ({len(unmatched_standings)}):")
    for t, yrs in sorted(unmatched_standings.items()):
        log(f"  {t}: {yrs}")

panel = panel.merge(portal_agg, on=["team", "year"], how="left")

# A NaN count after the left-join means the team had no transfers that year,
# not missing data — the portal data covers every panel year.
transfer_count_cols = ["transfers_out_count", "transfers_in_count",
                       "transfers_out_rated_count", "transfers_in_rated_count"]
for col in transfer_count_cols:
    panel[col] = panel[col].fillna(0).astype(int)

portal_matched = panel[
    (panel["transfers_out_count"] > 0) | (panel["transfers_in_count"] > 0)
].shape[0]
log(f"\nPortal merge: {portal_matched}/{panel.shape[0]} have transfer activity")

panel = panel.merge(rev_2019, on="team", how="left")

rev_matched = panel["revenue_2019"].notna().sum()
n_teams_with_rev = panel[panel["revenue_2019"].notna()]["team"].nunique()
n_teams_total = panel["team"].nunique()
log(f"\nRevenue merge: {n_teams_with_rev}/{n_teams_total} teams have 2019 revenue")

teams_no_rev = sorted(panel[panel["revenue_2019"].isna()]["team"].unique())
private_missing = [t for t in teams_no_rev if TEAM_TO_REVNAME.get(t) is None]
not_in_map = [t for t in teams_no_rev if t not in TEAM_TO_REVNAME]
nan_in_source = [t for t in teams_no_rev
                 if t in TEAM_TO_REVNAME and TEAM_TO_REVNAME.get(t) is not None
                 and t not in private_missing and t not in not_in_map]
log(f"  Private schools (no IPEDS filing): {private_missing}")
log(f"  Not in revenue map: {not_in_map}")
log(f"  In map but NaN revenue in 2019: {nan_in_source}")

log()


# Phase 6: derive variables

log("=" * 70)
log("PHASE 6: DERIVE VARIABLES")
log("=" * 70)

panel["pts_diff"] = panel["points_per_g"] - panel["opp_points_per_g"]
panel["post_nil_era"] = (panel["year"] >= 2021).astype(int)
panel["covid_season"] = (panel["year"] == 2020).astype(int)
panel["log_revenue_2019"] = np.log(panel["revenue_2019"])
panel["has_revenue"] = panel["revenue_2019"].notna().astype(int)
panel["net_transfers"] = panel["transfers_in_count"] - panel["transfers_out_count"]
panel["net_transfer_rating_diff"] = (
    panel["transfers_in_avg_rating"] - panel["transfers_out_avg_rating"]
)

panel["state"] = panel["team"].map(TEAM_TO_STATE)
missing_state = panel[panel["state"].isna()]["team"].unique()
if len(missing_state) > 0:
    log(f"WARNING: Teams missing state mapping: {sorted(missing_state)}")
else:
    log(f"All {panel['team'].nunique()} teams have state mappings")

log(f"Derived variables added: pts_diff, post_nil_era, covid_season, "
    f"log_revenue_2019, has_revenue, net_transfers, state")
log()


# Phase 7: validation and diagnostics

log("=" * 70)
log("PHASE 7: VALIDATION & DIAGNOSTICS")
log("=" * 70)

log(f"Panel dimensions: {panel.shape[0]} rows × {panel.shape[1]} columns")
log(f"Teams: {panel['team'].nunique()}")
log(f"Conferences: {panel['conference'].nunique()}")
log(f"Years: {panel['year'].min()}-{panel['year'].max()}")
log(f"States: {panel['state'].nunique()}")

dupes = panel.duplicated(subset=["team", "year"], keep=False)
if dupes.any():
    log(f"WARNING: {dupes.sum()} duplicate (team, year) rows!")
else:
    log("Unique (team, year)")

team_year_counts = panel.groupby("team")["year"].count()
n_balanced = (team_year_counts == (YEAR_MAX - YEAR_MIN + 1)).sum()
log(f"Balanced teams (all {YEAR_MAX - YEAR_MIN + 1} years): "
    f"{n_balanced}/{panel['team'].nunique()}")
unbalanced = team_year_counts[team_year_counts < (YEAR_MAX - YEAR_MIN + 1)]
if len(unbalanced) > 0:
    log(f"Unbalanced teams:")
    for t, n in unbalanced.items():
        log(f"  {t}: {n} years")

log(f"\nVariable completeness:")
log(f"{'Column':<30} {'Non-null':>8} {'Missing':>8} {'% Missing':>10}")
log("-" * 60)
for col in panel.columns:
    n_valid = panel[col].notna().sum()
    n_miss = panel[col].isna().sum()
    pct_miss = 100 * n_miss / panel.shape[0]
    if n_miss > 0:
        log(f"{col:<30} {n_valid:>8} {n_miss:>8} {pct_miss:>9.1f}%")
    else:
        log(f"{col:<30} {n_valid:>8} {n_miss:>8} {'0.0%':>10}")

log(f"\nTeams per conference per year:")
conf_year = panel.groupby(["conference", "year"])["team"].nunique().unstack(fill_value=0)
log(conf_year.to_string())

small_cells = []
for conf in conf_year.index:
    for yr in conf_year.columns:
        if conf_year.loc[conf, yr] < 4 and conf_year.loc[conf, yr] > 0:
            small_cells.append((conf, yr, conf_year.loc[conf, yr]))
if small_cells:
    log(f"\nWARNING: Small conference-year cells (< 4 teams):")
    for conf, yr, n in small_cells:
        log(f"  {conf} {yr}: {n} teams")

log(f"\n--- Comparison with Previous Dataset ---")
log(f"Previous: 876 obs, 138 teams, 11 conferences, 2018-2024")
log(f"New:      {panel.shape[0]} obs, {panel['team'].nunique()} teams, "
    f"{panel['conference'].nunique()} conferences, "
    f"{panel['year'].min()}-{panel['year'].max()}")

log(f"\nKey variable means by post_nil_era:")
summary_vars = ["points", "avg_rating", "total_commits", "win_loss_pct",
                "pts_diff", "transfers_in_count", "transfers_out_count"]
existing_vars = [v for v in summary_vars if v in panel.columns]
era_means = panel.groupby("post_nil_era")[existing_vars].mean()
log(era_means.round(3).to_string())

log()


# Phase 8: write outputs

log("=" * 70)
log("PHASE 8: WRITE OUTPUTS")
log("=" * 70)

panel_out = PROCESSED_DIR / "step1_panel_merged.csv"
atomic_write_csv(panel, panel_out, index=False)
log(f"Wrote: {panel_out}")

with open(RES_DIR / "step1_data_quality_report.txt", "w") as f:
    f.write("\n".join(report_lines))
log(f"Wrote: {RES_DIR / 'step1_data_quality_report.txt'}")

summary = panel.describe(include="all").T
summary.to_csv(RES_DIR / "step1_summary_stats.csv")
log(f"Wrote: {RES_DIR / 'step1_summary_stats.csv'}")

write_provenance(
    "step1",
    [panel_out],
    extra={"n_rows": int(len(panel)), "n_cols": int(panel.shape[1])},
)

step_done("step1", _t0)
