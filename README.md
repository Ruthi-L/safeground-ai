# SafeGround-AI

**An evacuation app for schools that knows when it can't trust your phone's location.**
 PROTOTYPE - https://safeground-ai.onrender.com/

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
| :--- | :--- |
| **[IISC00IND](https://network.igs.org/IISC00IND)** (IGS Station, Bangalore) | Current public RINEX data used for training and testing |
| Survey of India CORS RINEX (R2 Maharashtra1, R3) | Planned multi-station CORS training and cross-station testing |
| Broadcast ephemeris (RINEX NAV) | Satellite positions |
| OpenStreetMap | School buildings and paths |
| Public DEM (SRTM or Copernicus) | Flood-level layer |

- **Current data:** For reproducible prototyping, the current pipeline uses public RINEX observation data from the **[IISC00IND IGS station](https://network.igs.org/IISC00IND)** (Indian Institute of Science, Bangalore; DOMES `22306M002`). Raw data is *not* committed to this repository (see `.gitignore`).
- **Hackathon CORS data:** Survey of India CORS portal data will be added for cross-station evaluation under the hackathon subscription.
- **Ground truth:** Station coordinates used as ground truth are listed in `m1_ingest/stations.yaml`

## Repository layout

```
safeground-ai/
├── m1_ingest/        RINEX parser, station config
├── m2_solver/        SPP solver, error labelling
├── m3_features/      feature engineering, sky-mask simulator
├── m4_model/         baseline, quantile model, conformal, evaluation
├── m5_school_geo/    OSM extraction, graph, DEM
├── m6_trust_map/     trust map, QR anchors
├── m7/_web/          FastAPI prototype 
├── app/              React + Vite + MapLibre PWA
├── notebooks/        exploration and evaluation
├── reports/figures/  plots used in the report
├── docs/             technical report, AI declaration
└── requirements.txt
```

## Setup

Requires Python 3.10+ and Node 18+.

```bash
git clone https://github.com/<your-username>/safeground-ai.git
cd safeground-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the ML pipeline

Put a RINEX observation file and the matching broadcast navigation file under `data/raw/`, and add the station to `m1_ingest/stations.yaml` (`python m1_ingest/header_pos.py <obs file>` prints a starting block).

```bash
NAV=<path to navigation file>

python -m m1_ingest.parse_rinex --obs <obs file> --station IISC
python -W ignore -m m2_solver.label_errors --nav $NAV --station IISC --step 1
python -W ignore -m m3_features.features --station IISC
python -W ignore -m m3_features.sky_mask --station IISC --nav $NAV --n-profiles 8 --step 5
python -W ignore -m m4_model.train_quantile --stations IISC --featureset geom
```

Cross-station test (after a second station is processed):

```bash
python -W ignore -m m4_model.train_quantile --stations IISC --test-stations <OTHER> --featureset geom
```

Outputs go to `data/processed/`, `models/` and `reports/figures/`.

## Run the app

```bash
cd app
npm install
npm run dev
```

## Results

Fill these in from your runs. Report every number, including unflattering ones.

| Metric | HDOP baseline | SafeGround-AI |
|---|---|---|
| MAE of horizontal error (m) | 0.666 | 0.741 |
| Coverage at 95% nominal | 0.992 | 0.979 |
| Mean 95% bound size (m) | 1.70 | 1.61 |
| Coverage under heavy obstruction (low sky-view) | Not yet run | Not yet run |
| Cross-station coverage at 95% | Not yet run | Not yet run |

Figures: `reports/figures/calibration_geom.png` (calibration and sharpness).

## Limitations

- Errors are single-frequency GPS solutions from a **static CORS antenna**. A handheld phone has a worse antenna and receiver, so we model error *conditions* (geometry and obstruction), not the exact error of any particular phone.
- Phones cannot use CORS corrections directly. CORS provides the ground-truth training labels and the basis for QR anchor positions.
- Obstruction is simulated from building horizons and is not measured at the school.
- Consecutive epochs are correlated, so the conformal coverage guarantee holds only approximately. We report empirical coverage.
- Errors are measured about the station's median position to remove a constant coordinate offset. <update once official coordinates are used>.
- <add results-specific limitations: number of days, number of stations>

## AI and third-party declaration

- **Libraries:** georinex, pyproj, numpy, pandas, scikit-learn, LightGBM, SHAP, matplotlib, osmnx, geopandas, React, MapLibre GL JS (each under its own licence).
- **Data:** Survey of India CORS data, OpenStreetMap contributors (ODbL).
- **AI assistance:** Claude (Anthropic) was used for planning and for drafting parts of the documentation

## Team


Ruthi Lakshya L
Yazhini M
Anupriya T
Aathika K
Aathira K
