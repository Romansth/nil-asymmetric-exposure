"""
Shared pipeline helpers: timing banner, schema validation, atomic CSV writes,
and provenance metadata. Each step in the pipeline imports from here so that
start/end logging, fail-fast schema checks, and reproducibility metadata are
applied uniformly.
"""

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def step_banner(name):
    """Print a start banner and return the perf-counter timestamp."""
    started = datetime.now().isoformat(timespec="seconds")
    print(f"[{name}] start {started}")
    return time.perf_counter()


def step_done(name, t0):
    elapsed = time.perf_counter() - t0
    print(f"[{name}] done in {elapsed:.1f}s")


def validate_schema(df, required_cols, source):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Schema check failed for {source}: missing columns {missing}."
        )


def atomic_write_csv(df, path, **kwargs):
    """Write to a sibling .tmp file, then rename, so a crashed run never
    leaves a half-written CSV that the next step would silently consume."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, **kwargs)
    os.replace(tmp, path)


def write_provenance(step, outputs, extra=None):
    meta = {
        "step": step,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "outputs": [str(p) for p in outputs],
    }
    if extra:
        meta.update(extra)
    out_dir = Path(outputs[0]).parent
    prov_path = out_dir / f"{step}_provenance.json"
    with open(prov_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return prov_path
