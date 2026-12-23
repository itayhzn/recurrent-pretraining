"""Consolidate the harness' per-stage parquet parts into one file per (unit, stage, table)."""
import glob
import os

import pandas as pd

from common import CACHE, RAW, UNITS

CACHE.mkdir(parents=True, exist_ok=True)
for unit in UNITS:
    for stage in sorted(os.listdir(RAW / "main" / unit)):
        d = RAW / "main" / unit / stage
        if not d.is_dir() or stage == "states":
            continue
        for t in sorted({os.path.basename(p).split("-part")[0] for p in glob.glob(str(d / "*-part*.parquet"))}):
            df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(d / f"{t}-part*.parquet")))],
                           ignore_index=True)
            df.to_parquet(CACHE / f"{unit}__{stage}__{t}.parquet", index=False)
            print(unit, stage, t, df.shape)
