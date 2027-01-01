# SafeGround-AI

**An evacuation app for schools that knows when it can't trust your phone's location.**

Built for **CORS Hackathon 2026** (IITTNiF), theme *"CORS for Everyday Solutions"*, problem statement *Disaster Preparedness for Schools*.

> Most evacuation apps draw a blue dot and assume it is right. Around school buildings, phone GPS can be off by several metres, enough to point a child through a wall or toward the wrong gate. SafeGround-AI uses CORS data to learn **how wrong GNSS is likely to be**, and uses that to decide where navigation can be trusted and where a printed QR anchor is needed.

---

## How it works

1. **CORS stations have known, fixed coordinates.** Every epoch computed from a station's raw RINEX data therefore has a free ground-truth label: `error = computed position - known position`.
2. We solve a single-point GPS position for every epoch and label it with its true error.
3. We build features (satellite geometry, DOP, elevation and SNR statistics, sky-view factor).
4. A **LightGBM quantile model with conformal calibration** predicts a *calibrated upper bound* on position error (for example, "95% of the time the error is below X m"), and is compared with an HDOP-only baseline.
5. An **obstruction simulator** removes satellites that building horizons would block and re-solves the position, which creates realistic urban-canyon error cases from clean CORS data.
6. The model is applied to the school's OpenStreetMap layout to produce a **trust map**: each corridor is marked green, amber or red by comparing predicted error with corridor width. QR anchors are recommended in the red zones.
7. A web app routes evacuees around fire and flood hazards and switches to "scan the nearest QR" when position uncertainty exceeds the corridor width.

## Project status

| Module | Purpose | Status |
|---|---|---|
| M1 `m1_ingest` | RINEX parsing | Done |
| M2 `m2_solver` | GPS single-point solver and error labels | Done |
| M3 `m3_features` | Features and obstruction simulator | Done |
| M4 `m4_model` | Baseline, quantile model, conformal bounds | Done |
| M4b | SHAP explainability, cross-station test | In progress |
| M5 `m5_school_geo` | School graph from OSM, DEM heights | Planned |
| M6 `m6_trust_map` | Trust map and QR anchor placement | Planned |
| M7 `app` | React/MapLibre PWA (routing, hazards, trust logic, QR) | Planned |

## Data

| Source | Use |
|---|---|
| Survey of India CORS RINEX (R2 Maharashtra1, R3) | Training and testing data |
| Broadcast ephemeris (RINEX NAV) | Satellite positions |
| OpenStreetMap | School buildings and paths |
| Public DEM (SRTM or Copernicus) | Flood-level layer |

- CORS data comes from the Survey of India CORS portal under our hackathon subscription. Raw data is **not** committed to this repository (see `.gitignore`). To reproduce, obtain RINEX from the same portal, or use any public IGS station.
- Station coordinates used as ground truth are listed in