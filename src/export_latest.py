"""
Export the data the API serves.

api/latest_features.csv  the most recent issue date's 79 county feature rows (what /forecast/latest scores)
api/county_history.csv   every county's time series from 2017, for the "Why this forecast?" view (/history, /explain):
                         observed water fraction, its age, rainfall, the county threshold, the outcome two windows
                         later, and the model's own forecast made at that time. Study period: out-of-sample scores from
                         phase3_modeling/results/predictions.csv (training years by expanding-window models, validation
                         by the train-only model, test by the final model). After the study period ("live" rows): the
                         served model's forecast from the data available on that date, adjusted to the flood rate known then.
api/live_status.json     what the latest forecast is built from (radar window, rainfall source) and the recent
                         national flood rate known on the issue date, which the API uses for the prior-shift step.

The data come from data/live/panel_live_features.csv when it exists (src/gee_extract.py live, src/chirps_prelim.py,
src/build_panel.py --live, src/features_v2.py --live), otherwise from the study panel. The model is not retrained.

Usage: .venv\\Scripts\\python.exe -m src.export_latest
"""
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .calibration import prior_shift
from .pipeline_v2 import INPUT_COLUMNS, TARGET
from .train_model import GAP, known_prevalence

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "data/processed/panel_v2_features.csv"
LIVE = ROOT / "data/live/panel_live_features.csv"
GEE = ROOT / "data/raw/gee"
HISTORY_COLS = ["adm2_pcode", "issue_date", "split", "sensor_era", "month", "water_frac", "water_frac_days",
                "n_scenes", "obs_frac", "rain_36d_mm", "rain_90d_anom_mm", "y_threshold_frac", "y_flood_2_4wk"]


def known_rate_by_window(d: pd.DataFrame) -> pd.Series:
    """train_model.known_prevalence (national flood rate of the labels known at each issue date: windows <= i-GAP,
    trailing 30 windows), evaluated at every issue window, including the newest ones whose own labels are not known."""
    windows = np.sort(d["window_start"].unique())
    lab = d.assign(w_idx=np.searchsorted(windows, d["window_start"].values)).dropna(subset=[TARGET])[["w_idx", TARGET]]
    # one unlabelled row at the newest window extends the index to it (count ignores NaN, so the rate is unchanged)
    lab = pd.concat([lab, pd.DataFrame({"w_idx": [len(windows) - 1], TARGET: [np.nan]})], ignore_index=True)
    return pd.Series(known_prevalence(lab).values, index=pd.DatetimeIndex(windows))


def main():
    live_mode = LIVE.exists()
    d = pd.read_csv(LIVE if live_mode else STUDY, parse_dates=["window_start", "issue_date"])
    bundle = joblib.load(ROOT / "models/suddwatch_model.joblib")
    pipe, platt = bundle["pipeline"], bundle["platt"]

    # the method must reproduce the rate stored in the model on the study panel before it is used on new dates
    study = pd.read_csv(STUDY, parse_dates=["window_start", "issue_date"])
    study_rate = known_rate_by_window(study)
    last_labelled = study.dropna(subset=[TARGET])["window_start"].max()
    assert abs(study_rate[last_labelled] - bundle["pi_latest_known"]) < 1e-9, "flood-rate method does not reproduce the model's"
    rate = known_rate_by_window(d)

    latest_issue = d["issue_date"].max()
    latest = d[d["issue_date"] == latest_issue]
    cols = ["adm2_name", "issue_date"] + INPUT_COLUMNS + ["vh26_frac"]
    out = ROOT / "api/latest_features.csv"
    latest[cols].assign(issue_date=latest["issue_date"].dt.date).to_csv(out, index=False)
    print("wrote", out.relative_to(ROOT), latest.shape[0], "counties, issue date", latest_issue.date())

    preds = pd.read_csv(ROOT / "phase3_modeling/results/predictions.csv", parse_dates=["issue_date"])
    hist = d[HISTORY_COLS + ["window_start"]].merge(
        preds[["adm2_pcode", "issue_date", "p_dyn"]].rename(columns={"p_dyn": "p_forecast"}),
        on=["adm2_pcode", "issue_date"], how="left")
    assert len(hist) == len(d)                      # a left merge on unique keys keeps d's rows and order
    new = hist["split"].eq("live")
    if new.any():                                   # forecasts the live site issued after the study period
        X = d.loc[new.values, bundle["input_columns"]]
        p_cal = platt(pipe.predict_proba(X)[:, 1])
        pi = np.clip(hist.loc[new, "window_start"].map(rate).values, 0.02, 0.98)
        hist.loc[new, "p_forecast"] = prior_shift(p_cal, platt.base_prior, pi)
    hist = hist.drop(columns="window_start").sort_values(["adm2_pcode", "issue_date"])
    hist = hist.assign(issue_date=lambda x: x["issue_date"].dt.date)
    for c in ("water_frac", "y_threshold_frac", "obs_frac", "p_forecast"):
        hist[c] = hist[c].round(5)
    for c in ("rain_36d_mm", "rain_90d_anom_mm", "water_frac_days"):
        hist[c] = hist[c].round(1)
    out_h = ROOT / "api/county_history.csv"
    hist.to_csv(out_h, index=False)
    print("wrote", out_h.relative_to(ROOT), hist.shape, f"{out_h.stat().st_size / 1e6:.1f} MB")

    final = pd.read_csv(GEE / "chirps_daily_by_county.csv", usecols=["date"])["date"].max()
    prelim_path = GEE / "chirps_prelim_daily_by_county.csv"
    prelim = None
    if live_mode and prelim_path.exists():
        p = pd.read_csv(prelim_path, usecols=["date"])["date"]
        p = p[(p > final) & (p <= str(latest_issue.date()))]
        prelim = {"from": p.min(), "to": p.max()} if len(p) else None
    w0 = latest["window_start"].iloc[0]
    status = {
        "issue_date": str(latest_issue.date()),
        "radar_window": {"start": str(w0.date()), "end": str(latest_issue.date()),
                         "sentinel1_scenes": int(latest["n_scenes"].iloc[0])},
        "rainfall": {"chirps_final_until": final, "chirps_preliminary": prelim},
        "recent_known_flood_rate": round(float(rate[w0]), 6),
        "recent_known_flood_rate_at_training": round(float(bundle["pi_latest_known"]), 6),
        "study_period_ends": "2026-08-31",
        "exported": str(date.today()),
    }
    (ROOT / "api/live_status.json").write_text(json.dumps(status, indent=2))
    print("wrote api/live_status.json:", json.dumps(status))


if __name__ == "__main__":
    main()
