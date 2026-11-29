"""
Export the data the API serves.

api/latest_features.csv  the most recent issue date's 79 county feature rows (what /forecast/latest scores)
api/county_history.csv   every county's time series 2017-2026, for the "Why this forecast?" view (/history, /explain):
                         observed water fraction, its age, rainfall, the county threshold, the outcome two windows
                         later, and the model's own forecast made at that time (out-of-sample scores from
                         phase3_modeling/results/predictions.csv: training years by expanding-window models,
                         validation by the train-only model, test by the final model).

Usage: .venv\\Scripts\\python.exe -m src.export_latest
"""
from pathlib import Path

import pandas as pd

from .pipeline_v2 import INPUT_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
HISTORY_COLS = ["adm2_pcode", "issue_date", "split", "sensor_era", "month", "water_frac", "water_frac_days",
                "n_scenes", "obs_frac", "rain_36d_mm", "rain_90d_anom_mm", "y_threshold_frac", "y_flood_2_4wk"]


def main():
    d = pd.read_csv(ROOT / "data/processed/panel_v2_features.csv", parse_dates=["issue_date"])
    latest = d[d["issue_date"] == d["issue_date"].max()]
    cols = ["adm2_name", "issue_date"] + INPUT_COLUMNS + ["vh26_frac"]
    out = ROOT / "api/latest_features.csv"
    latest[cols].assign(issue_date=latest["issue_date"].dt.date).to_csv(out, index=False)
    print("wrote", out.relative_to(ROOT), latest.shape[0], "counties, issue date", latest["issue_date"].max().date())

    preds = pd.read_csv(ROOT / "phase3_modeling/results/predictions.csv", parse_dates=["issue_date"])
    hist = d[HISTORY_COLS].merge(preds[["adm2_pcode", "issue_date", "p_dyn"]].rename(columns={"p_dyn": "p_forecast"}),
                                 on=["adm2_pcode", "issue_date"], how="left")
    hist = hist.sort_values(["adm2_pcode", "issue_date"]).assign(issue_date=lambda x: x["issue_date"].dt.date)
    for c in ("water_frac", "y_threshold_frac", "obs_frac", "p_forecast"):
        hist[c] = hist[c].round(5)
    for c in ("rain_36d_mm", "rain_90d_anom_mm", "water_frac_days"):
        hist[c] = hist[c].round(1)
    out_h = ROOT / "api/county_history.csv"
    hist.to_csv(out_h, index=False)
    print("wrote", out_h.relative_to(ROOT), hist.shape, f"{out_h.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
