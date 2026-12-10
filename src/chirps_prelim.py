"""
SuddWatch - CHIRPS preliminary daily rainfall for the days final CHIRPS does not cover yet (live website only).

The model was trained on final CHIRPS v2.0 (from Earth Engine), which is published about six weeks after each month
ends. CHIRPS preliminary is the same product made with fewer station reports; the Climate Hazards Center publishes it
about two days after each day and later replaces it with the final version. FEWS NET uses it for the same purpose.

fetch  For each day after the last final-CHIRPS day in data/raw/gee/chirps_daily_by_county.csv, download the global
       0.05 degree preliminary file, cut it to South Sudan and average it over each county (pixel centres inside the
       county; the same simplified county outlines as the Earth Engine extraction).
       -> data/raw/gee/chirps_prelim_daily_by_county.csv  (adm2_pcode, date, precip_mm)
check  For the last CHECK_DAYS days that ARE in final CHIRPS, compute county rainfall from the preliminary files and
       from the final files with this same local method, and compare both with the Earth Engine values. This measures
       the method's error and the preliminary-versus-final difference instead of assuming them.
       -> data/raw/gee/chirps_prelim_check.csv

Usage: .venv\\Scripts\\python.exe -m src.chirps_prelim [fetch|check]
"""
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
GEE = ROOT / "data/raw/gee"
CACHE = ROOT / "data/raw/chirps_prelim"          # downloaded .tif.gz files (git-ignored, re-downloadable)
ADMIN2 = ROOT / "data/raw/ssd_admin_boundaries/ssd_admin2.geojson"
BASE = "https://data.chc.ucsb.edu/products/CHIRPS/v2.0"
URL = {"prelim": BASE + "/prelim/global_daily/tifs/p05/{y}/chirps-v2.0.{y}.{m:02d}.{d:02d}.tif.gz",
       "final": BASE + "/africa_daily/tifs/p05/{y}/chirps-v2.0.{y}.{m:02d}.{d:02d}.tif.gz"}
OUT = GEE / "chirps_prelim_daily_by_county.csv"
CHECK_OUT = GEE / "chirps_prelim_check.csv"
CHECK_DAYS = 31
HEADERS = {"User-Agent": "SuddWatch-research/1.0 (county flood forecast)"}


def download(kind: str, day: date) -> Path | None:
    """Cached download; None if the file does not exist (yet)."""
    out = CACHE / kind / f"{day:%Y%m%d}.tif.gz"
    if out.exists():
        return out
    url = URL[kind].format(y=day.year, m=day.month, d=day.day)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            time.sleep(1.0)                      # be gentle with the CHC server
            return out
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            wait = 20 * (attempt + 1)            # 429 / 5xx: back off
        except (urllib.error.URLError, TimeoutError):
            wait = 20 * (attempt + 1)
        print(f"   retry {attempt + 1} for {url} in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"could not download {url}")


class CountyMeans:
    """County means of a CHIRPS 0.05 degree grid: rasterize the counties once on the grid's South Sudan window."""

    def __init__(self, sample: Path):
        g = gpd.read_file(ADMIN2)[["adm2_pcode", "geometry"]]
        g["geometry"] = g.geometry.simplify(0.002, preserve_topology=True)   # as in src/gee_extract.py
        self.codes = g["adm2_pcode"].tolist()
        with rasterio.open(f"/vsigzip/{sample}") as src:
            minx, miny, maxx, maxy = g.total_bounds
            self.window = from_bounds(minx - 0.1, miny - 0.1, maxx + 0.1, maxy + 0.1, src.transform).round_offsets().round_lengths()
            transform = src.window_transform(self.window)
            shape = (int(self.window.height), int(self.window.width))
        self.labels = rasterize(((geom, i + 1) for i, geom in enumerate(g.geometry)), out_shape=shape,
                                transform=transform, fill=0, all_touched=False, dtype="int32")
        self.n = np.bincount(self.labels.ravel(), minlength=len(self.codes) + 1)
        assert (self.n[1:] > 0).all(), "a county has no CHIRPS pixel centre"

    def __call__(self, path: Path, day: date) -> pd.DataFrame:
        with rasterio.open(f"/vsigzip/{path}") as src:
            a = src.read(1, window=self.window, boundless=True, fill_value=src.nodata).astype("float64")
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
        a[a < 0] = np.nan
        ok = ~np.isnan(a)
        s = np.bincount(self.labels[ok], weights=a[ok], minlength=len(self.codes) + 1)
        n = np.bincount(self.labels[ok], minlength=len(self.codes) + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = s / n
        return pd.DataFrame({"adm2_pcode": self.codes, "date": str(day), "precip_mm": mean[1:]})


def daterange(a: date, b: date):
    while a <= b:
        yield a
        a += timedelta(days=1)


def final_last_day() -> date:
    ch = pd.read_csv(GEE / "chirps_daily_by_county.csv", usecols=["date"])
    return date.fromisoformat(ch["date"].max())


def fetch():
    start = final_last_day() + timedelta(days=1)
    rows, means = [], None
    for day in daterange(start, date.today()):
        p = download("prelim", day)
        if p is None:                             # not published yet: stop at the first gap
            break
        means = means or CountyMeans(p)
        rows.append(means(p, day))
    if not rows:
        print("no preliminary days after", start - timedelta(days=1)); return
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {df['date'].min()} .. {df['date'].max()}, {len(df)} rows", flush=True)


def check():
    last = final_last_day()
    days = list(daterange(last - timedelta(days=CHECK_DAYS - 1), last))
    gee = pd.read_csv(GEE / "chirps_daily_by_county.csv")
    gee = gee[gee["date"].isin([str(d) for d in days])].rename(columns={"precip_mm": "gee_final"})
    parts = {}
    for kind in ("final", "prelim"):
        rows, means = [], None
        for day in days:
            p = download(kind, day)
            if p is None:
                raise RuntimeError(f"{kind} file missing for {day}")
            means = means or CountyMeans(p)
            rows.append(means(p, day))
        parts[kind] = pd.concat(rows).rename(columns={"precip_mm": f"local_{kind}"})
    d = gee.merge(parts["final"], on=["adm2_pcode", "date"]).merge(parts["prelim"], on=["adm2_pcode", "date"])
    sums = d.groupby("adm2_pcode")[["gee_final", "local_final", "local_prelim"]].sum()

    def stats(a, b, label):
        return {"comparison": label, "days": len(days), "first_day": str(days[0]), "last_day": str(days[-1]),
                "daily_mean_abs_diff_mm": round(float((d[a] - d[b]).abs().mean()), 3),
                "daily_corr": round(float(d[a].corr(d[b])), 4),
                "period_total_mean_abs_diff_mm": round(float((sums[a] - sums[b]).abs().mean()), 2),
                "period_total_bias_mm": round(float((sums[a] - sums[b]).mean()), 2),
                "period_total_mean_mm": round(float(sums[b].mean()), 1)}

    res = pd.DataFrame([stats("local_final", "gee_final", "local method on final files vs Earth Engine (method error)"),
                        stats("local_prelim", "gee_final", "preliminary vs final, Earth Engine (what the live site risks)")])
    res.to_csv(CHECK_OUT, index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    {"fetch": fetch, "check": check}[what]()
