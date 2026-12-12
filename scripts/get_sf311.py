"""SF 311 street cleaning requests with a reporter photo (DataSF vw6y-z8j6, public domain).

Label: did the crew find work to do? y_no_work = 1 for "No Work Needed" / "Unable to Locate", 0 for "Resolved";
duplicates, transfers and bare "Case Resolved" are dropped. Images are fetched resized via the Cloudinary URL.

  uv run python scripts/get_sf311.py --meta
  uv run python scripts/get_sf311.py --images 10000
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "sf311"
API = "https://data.sf.gov/resource/vw6y-z8j6.json"
COLS = ["service_request_id", "requested_datetime", "status_notes", "service_subtype", "service_details",
        "analysis_neighborhood", "supervisor_district", "police_district", "source", "lat", "long", "media_url",
        "street"]


def meta(start: str = "2025-01-01", end: str = "2026-01-01", page: int = 50_000) -> None:
    where = (f"service_name='Street and Sidewalk Cleaning' AND status_description='Closed' AND media_url IS NOT NULL "
             f"AND requested_datetime >= '{start}' AND requested_datetime < '{end}'")
    rows, off = [], 0
    while True:
        r = requests.get(API, params={"$select": ",".join(COLS), "$where": where, "$order": "service_request_id",
                                      "$limit": page, "$offset": off}, timeout=300)
        r.raise_for_status()
        b = r.json()
        rows += b
        print(off, len(b), flush=True)
        if len(b) < page:
            break
        off += page
    d = pd.DataFrame(rows)
    d["media_url"] = d["media_url"].map(lambda m: m.get("url") if isinstance(m, dict) else None)
    d.to_pickle(DIR / "meta.pkl")
    print(d.shape)


def _fetch(item: tuple[str, str]) -> bool:
    sid, url = item
    out = DIR / "img" / f"{sid}.jpg"
    if out.exists():
        return True
    try:
        r = requests.get(url.replace("/image/upload/", "/image/upload/w_448,c_limit/"), timeout=60)
        r.raise_for_status()
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        im.thumbnail((448, 448))
        im.save(out, quality=90)
        return True
    except Exception:  # noqa: BLE001
        return False


def images(n: int, seed: int = 0) -> None:
    from ramp_transfer import sf311

    c = sf311.load_cases(with_images=False)
    c = c[c["media_url"].str.contains("cloudinary", na=False)].sample(n, random_state=seed)
    (DIR / "img").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(_fetch, zip(c["service_request_id"], c["media_url"], strict=True)))
    print(f"{sum(ok)}/{len(ok)} images")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", action="store_true")
    ap.add_argument("--images", type=int, default=0)
    a = ap.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    if a.meta:
        meta()
    if a.images:
        images(a.images)


if __name__ == "__main__":
    main()
