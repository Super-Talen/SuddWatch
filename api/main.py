"""
SuddWatch API - county-level flood-risk forecasts for South Sudan, 13-24 days ahead.

Run locally:  .venv\\Scripts\\python.exe -m uvicorn api.main:app --reload
Docs:         http://127.0.0.1:8000/docs
"""
import json
import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.calibration import prior_shift

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/suddwatch_model.joblib"
LATEST_PATH = ROOT / "api/latest_features.csv"
STATIC_DIR = ROOT / "api/static"

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("suddwatch")

_t_load = time.perf_counter()
bundle = joblib.load(MODEL_PATH)
PIPE, PLATT = bundle["pipeline"], bundle["platt"]
THRESHOLD = bundle["threshold_dynamic"]
INPUTS = bundle["input_columns"]
latest = pd.read_csv(LATEST_PATH)
STATUS_PATH = ROOT / "api/live_status.json"
# what the latest forecast is built from + the national flood rate known on its issue date (src/export_latest.py);
# without it, the rate stored in the model at training time is used
LIVE_STATUS = json.loads(STATUS_PATH.read_text()) if STATUS_PATH.exists() else {}
PI_LATEST = float(LIVE_STATUS.get("recent_known_flood_rate", bundle["pi_latest_known"]))
history = pd.read_csv(ROOT / "api/county_history.csv")
_train_hist = history[history["split"] == "train"]
REF_WATER = _train_hist.groupby(["adm2_pcode", "month"])["water_frac"].median()     # "normal" for county x month
REF_RAIN = _train_hist.groupby(["adm2_pcode", "month"])["rain_36d_mm"].median()
REF_COVER = _train_hist.groupby("adm2_pcode")[["n_scenes", "obs_frac"]].median()
MODEL_LOAD_MS = round(1000 * (time.perf_counter() - _t_load), 1)
log.info(json.dumps({"event": "startup", "model_load_ms": MODEL_LOAD_MS, "counties": int(len(latest))}))
MAX_PREDICT_ROWS = 500

app = FastAPI(
    title="SuddWatch flood-risk API",
    version="1.0.0",
    description=("Forecasts whether each South Sudan county's surface water will exceed its own normal "
                 "high-water level (training-period 75th percentile) 13-24 days after the issue date. "
                 "Model: gradient-boosted trees on Sentinel-1, CHIRPS and terrain features, calibrated, "
                 "with a dynamic decision threshold that adapts to the recently observed flood rate."),
)


@app.middleware("http")
async def timing_log(request: Request, call_next):
    """One structured log line per request (shown in Azure Log Analytics) and the server time as a header."""
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = round(1000 * (time.perf_counter() - t0), 2)
    response.headers["X-Process-Time-ms"] = str(ms)
    if not request.url.path.startswith("/static"):
        log.info(json.dumps({"method": request.method, "path": request.url.path, "status": response.status_code, "ms": ms}))
    return response


def score(df: pd.DataFrame, known_prevalence: Optional[float] = None, detail: bool = False) -> pd.DataFrame:
    """Calibrated probability, prior-shift-corrected to the recent known flood rate, and the alert flag.
    detail=True also returns the two intermediate steps (raw model score, calibrated probability)."""
    X = df.reindex(columns=INPUTS)
    p_raw = PIPE.predict_proba(X)[:, 1]
    p_cal = PLATT(p_raw)
    pi = PI_LATEST if known_prevalence is None else known_prevalence
    p = prior_shift(p_cal, PLATT.base_prior, float(np.clip(pi, 0.02, 0.98)))
    out = pd.DataFrame({"probability": np.round(p, 4), "alert": p >= THRESHOLD}, index=df.index)
    if detail:
        out["model_score"], out["calibrated_probability"] = np.round(p_raw, 4), np.round(p_cal, 4)
    return out


def window(issue: str) -> dict:
    d = date.fromisoformat(str(issue))
    return {"issue_date": d.isoformat(), "forecast_window_start": (d + timedelta(days=13)).isoformat(),
            "forecast_window_end": (d + timedelta(days=24)).isoformat()}


def data_quality(age_days: pd.Series) -> np.ndarray:
    """Deployment limit from the stress tests (phase3_modeling/audit/stress_tests_test.csv): one missed radar pass
    costs ~0.02 PR-AUC, two ~0.04, six months ~0.15. Forecasts say how old their water observation is."""
    age = age_days.fillna(999)
    return np.select([age <= 12, age <= 24, age <= 60],
                     ["ok", "degraded: latest radar pass missing",
                      "low confidence: no radar water observation for more than 24 days"],
                     "unreliable: no radar water observation for more than 60 days; use local information")


def as_records(df: pd.DataFrame) -> list:
    s = score(df)
    out = df[["adm2_pcode", "adm2_name", "adm1_name"]].join(s)
    out["risk_level"] = np.where(out["alert"], "HIGH: above county normal expected", "LOW")
    out["water_observation_age_days"] = df["water_frac_days"].round().astype("Int64")
    out["data_quality"] = data_quality(df["water_frac_days"])
    out = out.rename(columns={"adm2_pcode": "county_pcode", "adm2_name": "county", "adm1_name": "state"})
    return out.sort_values("probability", ascending=False).to_dict(orient="records")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def homepage():
    """Public web page (map + county list); it reads /forecast/latest and /model in the browser."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api", tags=["info"])
def api_index():
    return {"service": "SuddWatch flood-risk API", "web": "/", "docs": "/docs", "latest_forecast": "/forecast/latest",
            "model_card": "/model", **window(latest["issue_date"].iloc[0])}


@app.get("/health", tags=["info"])
def health():
    return {"status": "ok", "model_loaded": True, "counties_available": int(len(latest)), "model_load_ms": MODEL_LOAD_MS}


@app.get("/model", tags=["info"])
def model_card():
    return {"target": "county surface-water fraction in window w+2 exceeds the county's training-period P75 (floor 1 km2)",
            "horizon": bundle["horizon"], "trained_on": bundle["trained_on"], "created": bundle["created"],
            "decision_threshold": THRESHOLD, "recent_known_flood_rate": round(PI_LATEST, 4),
            "recent_known_flood_rate_at_training": round(bundle["pi_latest_known"], 4), "latest_data": LIVE_STATUS or None,
            "calibration_base_rate": round(PLATT.base_prior, 4), "uses_vh_feature": bundle["uses_vh"],
            "test_metrics": bundle["metrics"]["test"], "validation_metrics": bundle["metrics"]["validation"],
            "versions": bundle["versions"], "input_columns": INPUTS}


@app.get("/counties", tags=["data"])
def counties():
    c = latest[["adm2_pcode", "adm2_name", "adm1_name", "y_threshold_frac"]].sort_values("adm2_pcode")
    return c.rename(columns={"adm2_pcode": "county_pcode", "adm2_name": "county", "adm1_name": "state",
                             "y_threshold_frac": "flood_threshold_water_fraction"}).to_dict(orient="records")


@app.get("/forecast/latest", tags=["forecast"])
def forecast_latest(state: Optional[str] = Query(None, description="Filter by state, e.g. Jonglei"),
                    top: Optional[int] = Query(None, ge=1, le=79, description="Return only the N highest-risk counties")):
    df = latest if state is None else latest[latest["adm1_name"].str.lower() == state.lower()]
    if df.empty:
        raise HTTPException(404, f"No counties for state '{state}'. See /counties.")
    recs = as_records(df)
    return {**window(latest["issue_date"].iloc[0]), "counties_on_alert": int(sum(r["alert"] for r in recs)),
            "latest_data": LIVE_STATUS or None, "forecasts": recs[:top] if top else recs}


@app.get("/forecast/latest/{county_pcode}", tags=["forecast"])
def forecast_county(county_pcode: str):
    df = latest[latest["adm2_pcode"].str.upper() == county_pcode.upper()]
    if df.empty:
        raise HTTPException(404, f"Unknown county pcode '{county_pcode}'. See /counties.")
    return {**window(latest["issue_date"].iloc[0]), **as_records(df)[0]}


def _clean(v):
    """JSON-safe scalar: NaN -> None, numpy -> Python."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
        return None if isinstance(v, float) and np.isnan(v) else v
    return v


def _county(pcode: str) -> pd.DataFrame:
    df = latest[latest["adm2_pcode"].str.upper() == pcode.upper()]
    if df.empty:
        raise HTTPException(404, f"Unknown county pcode '{pcode}'. See /counties.")
    return df


@app.get("/history/{county_pcode}", tags=["explain"])
def county_history(county_pcode: str, fmt: str = Query("json", pattern="^(json|csv)$",
                                                       description="json, or csv to download")):
    """The county's data stream 2017-2026: what the satellite saw each 12-day window, rainfall, the flood
    threshold, whether the county was above it two windows later, and the forecast the model made at the time
    (out-of-sample: each period scored by a model that never saw it)."""
    row = _county(county_pcode).iloc[0]
    h = history[history["adm2_pcode"] == row["adm2_pcode"]]
    if fmt == "csv":
        from fastapi.responses import Response
        return Response(h.to_csv(index=False), media_type="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=suddwatch_{row['adm2_pcode']}_history.csv"})
    cols = ["issue_date", "split", "water_frac", "water_frac_days", "rain_36d_mm", "y_flood_2_4wk", "p_forecast"]
    return {"county_pcode": row["adm2_pcode"], "county": row["adm2_name"], "state": row["adm1_name"],
            "flood_threshold_water_fraction": float(row["y_threshold_frac"]), "decision_threshold": THRESHOLD,
            "columns": cols, "rows": [[_clean(v) for v in r] for r in h[cols].itertuples(index=False)]}


def _p_dyn(X: pd.DataFrame) -> float:
    p = PLATT(PIPE.predict_proba(X.reindex(columns=INPUTS))[:, 1])
    return float(prior_shift(p, PLATT.base_prior, float(np.clip(PI_LATEST, 0.02, 0.98)))[0])


@app.get("/explain/{county_pcode}", tags=["explain"])
def explain(county_pcode: str):
    """How the latest decision for one county was reached: the raw inputs, the features the pipeline derived from
    them, each step from model score to alert, and what moved the probability. Each driver = the probability with
    that input group as it is, minus the probability with the group set to this county's normal (training-period
    median) for the month; the drivers are not additive."""
    row = _county(county_pcode)
    X = row.reindex(columns=INPUTS)
    r = row.iloc[0]
    pc, month = r["adm2_pcode"], int(r["month"])
    derived = PIPE[:6].transform(X).iloc[0]                       # imputation, delta, anomaly, ratio, clipping
    p_raw = float(PIPE.predict_proba(X)[:, 1][0])
    p_cal = float(PLATT([p_raw])[0])
    pi_new = float(np.clip(PI_LATEST, 0.02, 0.98))
    p_dyn = float(prior_shift(np.array([p_cal]), PLATT.base_prior, pi_new)[0])

    w_norm = REF_WATER.get((pc, month), np.nan)
    rain_norm = REF_RAIN.get((pc, month), np.nan)
    cover = REF_COVER.loc[pc] if pc in REF_COVER.index else None

    def with_(**kv):
        Z = X.copy()
        for k, v in kv.items():
            Z[k] = v
        return Z
    cur = r["water_frac"] if pd.notna(r["water_frac"]) else derived["water_frac"]
    scenarios = {
        "current water level": with_(water_frac=w_norm, water_frac_last=w_norm, water_frac_days=0.0),
        "change since last window": with_(water_frac_lag1=cur, water_frac_lag1_last=cur, water_frac_lag1_days=12.0),
        "water vs the last 12 months": with_(water_frac_12m_mean=cur),
        "rainfall (36-day total and 90-day anomaly)": with_(rain_36d_mm=rain_norm, rain_90d_anom_mm=0.0),
    }
    if cover is not None:
        scenarios["radar coverage (scenes, share imaged)"] = with_(n_scenes=cover["n_scenes"], obs_frac=cover["obs_frac"])
    drivers = [{"driver": k, "change_pct_points": round(100 * (p_dyn - _p_dyn(Z)), 1)} for k, Z in scenarios.items()]
    normal = with_(water_frac=w_norm, water_frac_last=w_norm, water_frac_days=0.0, water_frac_lag1=w_norm,
                   water_frac_lag1_last=w_norm, water_frac_lag1_days=12.0, water_frac_12m_mean=w_norm,
                   rain_36d_mm=rain_norm, rain_90d_anom_mm=0.0)
    thr = float(r["y_threshold_frac"])
    return {
        **window(r["issue_date"]), "county_pcode": pc, "county": r["adm2_name"], "state": r["adm1_name"],
        "inputs": {c: _clean(r[c]) for c in INPUTS},
        "derived_features": {
            "water_frac_used": _clean(derived["water_frac"]),
            "water_frac_was_filled": bool(derived["water_frac_was_missing"]),
            "water_ratio_to_threshold": _clean(derived["water_ratio"]),
            "water_frac_delta": _clean(derived["water_frac_delta"]),
            "water_frac_anomaly_vs_12_months": _clean(derived["water_frac_anomaly"]),
            "rain_36d_mm_after_clipping": _clean(derived["rain_36d_mm"]),
            "county_flood_threshold_water_frac": thr,
            "county_normal_water_frac_this_month": _clean(w_norm),
            "county_normal_rain_36d_mm_this_month": _clean(rain_norm),
        },
        "decision_steps": [
            {"step": "model score", "value": round(p_raw, 4),
             "how": "gradient-boosted trees (200 trees) on the 26 pipeline features"},
            {"step": "calibrated probability", "value": round(p_cal, 4),
             "how": "Platt scaling fitted on out-of-sample predictions"},
            {"step": "adjusted to the current flood rate", "value": round(p_dyn, 4),
             "how": f"Bayes prior shift from the calibration flood rate {PLATT.base_prior:.3f} to the recent national rate {pi_new:.3f}"},
            {"step": "decision", "value": bool(p_dyn >= THRESHOLD),
             "how": f"alert if the adjusted probability >= {THRESHOLD} (chosen on validation: best Macro-F1 with false alarms <= 15%)"},
        ],
        "probability": round(p_dyn, 4), "alert": bool(p_dyn >= THRESHOLD), "decision_threshold": THRESHOLD,
        "flood_rates": {"when_calibrated": round(PLATT.base_prior, 4), "recent_national": round(pi_new, 4)},
        "probability_if_conditions_were_normal": round(_p_dyn(normal), 4),
        "drivers": sorted(drivers, key=lambda d: -abs(d["change_pct_points"])),
        "data_quality": str(data_quality(pd.Series([r["water_frac_days"]]))[0]),
    }


class FeatureRow(BaseModel):
    adm2_pcode: str = Field(..., examples=["SS0302"])
    adm1_name: str = Field(..., examples=["Jonglei"])
    month: int = Field(..., ge=1, le=12)
    n_scenes: float
    obs_frac: float = Field(..., ge=0, le=1)
    water_frac: Optional[float] = None
    water_frac_last: Optional[float] = None
    water_frac_days: Optional[float] = None
    water_frac_lag1: Optional[float] = None
    water_frac_lag1_last: Optional[float] = None
    water_frac_lag1_days: Optional[float] = None
    water_frac_12m_mean: Optional[float] = None
    rain_36d_mm: float
    rain_90d_anom_mm: float
    county_area_km2: float
    jrc_water_occurrence_pct: float
    y_threshold_frac: float = Field(..., gt=0, description="County flood threshold (training-period P75); see /counties")
    elev_mean_m: float
    elev_std_m: float
    slope_mean_deg: float
    hand_mean_m: float
    hand_lt5m_frac: float
    twi_mean: float
    vh26_frac: Optional[float] = None


class PredictRequest(BaseModel):
    rows: list[FeatureRow] = Field(..., min_length=1, max_length=MAX_PREDICT_ROWS)
    known_prevalence: Optional[float] = Field(None, ge=0.0, le=1.0,
                                              description="Recent national flood rate; defaults to the latest known rate")


@app.post("/predict", tags=["forecast"])
def predict(req: PredictRequest):
    df = pd.DataFrame([r.model_dump() for r in req.rows]).astype({c: float for c in INPUTS if c not in ("adm2_pcode", "adm1_name", "month")})
    s = score(df, req.known_prevalence, detail=True)
    pi = PI_LATEST if req.known_prevalence is None else req.known_prevalence
    return {"threshold": THRESHOLD,
            "flood_rates": {"when_calibrated": round(PLATT.base_prior, 4), "used_for_adjustment": round(float(np.clip(pi, 0.02, 0.98)), 4)},
            "predictions": [{"county_pcode": c, "model_score": float(m), "calibrated_probability": float(k),
                             "probability": float(p), "alert": bool(a)}
                            for c, m, k, p, a in zip(df["adm2_pcode"], s["model_score"], s["calibrated_probability"],
                                                     s["probability"], s["alert"])]}
