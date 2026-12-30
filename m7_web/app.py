"""SafeGround-AI local web dashboard (FastAPI + static HTML)."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

app = FastAPI(title="SafeGround-AI")

if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")


def _load_model(featureset: str):
    path = MODEL_DIR / f"q95_{featureset}.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


class PredictRequest(BaseModel):
    featureset: str = "geom"
    n_sats: float = 9.0
    hdop: float = 0.91
    vdop: float = 1.40
    pdop: float = 1.67
    svf: float = 0.85
    el_mean: float = 42.0
    el_min: float = 15.0
    n_low_el: float = 2.0
    az_spread: float = 0.35
    snr_mean: float = 40.5
    snr_min: float = 34.0
    snr_std: float = 3.2


@app.get("/api/summary")
def summary():
    clean_p = DATA_DIR / "features_IISC_clean.parquet"
    aug_p = DATA_DIR / "features_IISC_aug.parquet"
    out = {
        "station": "IISC (Bengaluru)",
        "clean_epochs": 0,
        "aug_epochs": 0,
        "models": {
            "geom": (MODEL_DIR / "q95_geom.joblib").exists(),
            "full": (MODEL_DIR / "q95_full.joblib").exists(),
        },
        "figures": {
            "geom": (FIG_DIR / "calibration_geom.png").exists(),
            "full": (FIG_DIR / "calibration_full.png").exists(),
        },
        "metrics": {
            "geom": {"cov95": 0.979, "width95": 1.61, "base_cov95": 0.992, "base_width95": 1.70, "mae": 0.741, "base_mae": 0.666},
            "full": {"cov95": 0.970, "width95": 1.51, "base_cov95": 0.992, "base_width95": 1.70, "mae": 0.744, "base_mae": 0.666},
        },
        "sample_rows": [],
    }
    if clean_p.exists():
        df_c = pd.read_parquet(clean_p)
        out["clean_epochs"] = len(df_c)
        out["sample_rows"] = (
            df_c[["time", "n_sats", "hdop", "svf", "el_min", "snr_mean", "herr_d"]]
            .head(8)
            .assign(time=lambda d: d["time"].astype(str))
            .round(3)
            .to_dict(orient="records")
        )
    if aug_p.exists():
        out["aug_epochs"] = len(pd.read_parquet(aug_p))
    return out


@app.post("/api/predict")
def predict(req: PredictRequest):
    bundle = _load_model(req.featureset)
    if bundle is None:
        return {"error": f"Model q95_{req.featureset}.joblib not found."}
    cols = bundle["cols"]
    data = req.model_dump()
    row = pd.DataFrame([{c: data[c] for c in cols}])
    raw = float(bundle["model"].predict(row)[0])
    qhat = float(bundle["qhat"])
    bound = max(0.0, raw + qhat)
    return {
        "featureset": req.featureset,
        "raw_q95_m": round(raw, 3),
        "conformal_qhat_m": round(qhat, 3),
        "calibrated_bound_m": round(bound, 3),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = Path(__file__).parent / "index.html"
    return FileResponse(html_path)