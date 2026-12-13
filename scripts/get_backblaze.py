"""Backblaze Drive Stats -> monthly drive snapshots with 30-day failure label (data/raw/backblaze/snapshots.parquet).

Download first, e.g. for 2023-2024:
    for y in 2023 2024; do for q in 1 2 3 4; do
      curl -O https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q${q}_${y}.zip; done; done
Snapshot = the drive's row on the first day of a month; failures come from every daily file.
"""

from __future__ import annotations

import glob
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.csv as pc

DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "backblaze"
SMART = [1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 192, 193, 194, 197, 198, 199, 241, 242]
COLS = ["date", "serial_number", "model", "capacity_bytes", "failure"] + [
    f"smart_{i}_{k}" for i in SMART for k in ("raw", "normalized")]


def _read(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    raw = z.read(name)
    head = raw[: raw.index(b"\n")].decode().split(",")
    keep = [c for c in cols if c in head]
    t = pc.read_csv(io.BytesIO(raw), convert_options=pc.ConvertOptions(include_columns=keep))
    return t.to_pandas()


def one_zip(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
    snaps, fails = [], []
    for n in names:
        day = Path(n).stem
        if day.endswith("-01"):
            snaps.append(_read(z, n, COLS))
        d = _read(z, n, ["date", "serial_number", "model", "failure"])
        fails.append(d[d["failure"] == 1])
    return pd.concat(snaps), pd.concat(fails)


def main() -> None:
    zips = sorted(glob.glob(str(DIR / "data_Q*_*.zip")))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one_zip, zips))
    snaps = pd.concat([r[0] for r in res], ignore_index=True)
    fails = pd.concat([r[1] for r in res], ignore_index=True)
    snaps["date"] = pd.to_datetime(snaps["date"])
    fails["date"] = pd.to_datetime(fails["date"])
    fails = fails.sort_values("date").drop_duplicates("serial_number")
    fails[["serial_number", "date", "model"]].to_parquet(DIR / "failures.parquet")
    snaps.to_parquet(DIR / "snapshots.parquet")
    print(snaps.shape, len(fails), snaps["date"].min(), snaps["date"].max())


if __name__ == "__main__":
    main()
