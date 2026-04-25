# Asymmetric Regulation and Competitive Balance: Evidence from State NIL Laws in College Football

Replication code for my undergraduate thesis (Vassar College, 2026). The paper
examines how cross-state heterogeneity in NIL (name, image, likeness)
regulation affects team performance, recruiting, and conference-level
competitive balance in NCAA Division I FBS football, 2018–2024.

The compiled paper is `draft.pdf`; the LaTeX source is `draft.tex`.

## Repository layout

```
.
├── code/
│   ├── step1_build_panel.py           Merges raw sources into a team-year FBS panel
│   ├── step2_construct_treatment.py   Builds NIL treatment variables from state laws
│   ├── step3_construct_cb_measures.py Derives team variables and conference CB measures
│   ├── run_all.py                     Analysis code
│   └── _pipeline_utils.py             Utility functions
├── data/
│   ├── raw/                           Raw inputs (see "Data sources" below)
│   ├── intermediate/                  Phase outputs from step 1
│   └── processed/                     Step 1-3 panels used by step 4
├── results/
│   ├── step1/                         Data-quality report and summary stats
│   ├── step2/                         Treatment construction diagnostics
│   └── step4/                         Tables (.tex/.csv) and figures (.pdf/.png)
├── draft.tex                          LaTeX source
├── references.bib                     Bibliography
├── requirements.txt                   Python dependencies
└── .python-version                    3.12.6
```

## Requirements

- Python 3.12.6 (see `.python-version`)
- A LaTeX distribution for compiling `draft.tex` (TeX Live or MacTeX)

Install Python dependencies:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the analysis

The four scripts run in order, but `run_all.py` orchestrates the prior steps
automatically. To regenerate every output from scratch:

```bash
cd code
python run_all.py --force
```

Flags:

| Flag            | Behavior                                                              |
|-----------------|-----------------------------------------------------------------------|
| (none)          | Skip steps 1-3 if their outputs already exist; always run step 4.     |
| `--force`       | Re-run steps 1-3 even if their outputs exist.                         |
| `--skip-prior`  | Skip steps 1-3 entirely; only run step 4 against the existing panels. |

To run a step in isolation:

```bash
python code/step1_build_panel.py
python code/step2_construct_treatment.py
python code/step3_construct_cb_measures.py
```

Each step prints a start/end banner and elapsed time, validates its input
schema, writes its primary panel atomically, and writes a sibling
`stepN_provenance.json` with timestamp, Python and pandas versions, and row
counts.

## Pipeline outputs

| Step    | Primary output                                       | Consumed by  |
|---------|------------------------------------------------------|--------------|
| step 1  | `data/processed/step1_panel_merged.csv`              | step 2       |
| step 2  | `data/processed/step2_panel_with_treatment.csv`      | step 3       |
| step 3  | `data/processed/step3_team_panel.csv`                | step 4       |
| step 3  | `data/processed/step3_conference_panel.csv`          | step 4       |
| step 4  | `results/step4/table*.tex`, `figure*.pdf`            | `draft.tex`  |

LaTeX tables and figures in `results/step4/` are referenced directly from
`draft.tex` via `\input{...}` and `\includegraphics{...}`.

## Data sources

Place these files in `data/raw/`:

- `college_lvl_cfb_standings_2015_2024.csv` — team-level standings (wins,
  losses, conference results, points scored).
- `football_recruitment_2015_2026.csv` — 247Sports recruit-class metrics
  (commit count, average rating, star distribution).

The raw data files are licensed and are not redistributed in this
repository. They are available upon request from the author
(roman.shrestha312@gmail.com).

## Citation

If you use this code, please cite:

> Shrestha, Roman. *Asymmetric Regulation and Competitive Balance: Evidence
> from State NIL Laws in College Football*. Undergraduate thesis, Vassar
> College, 2026.

## License

Code in this repository is released under the [MIT License](LICENSE). The
manuscript (`draft.tex`, `draft.pdf`) is the author's copyright; please cite
rather than redistribute.

## Author

Roman Shrestha — roman.shrestha312@gmail.com
