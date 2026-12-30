"""Module 4: quantile model + conformal calibration vs the HDOP baseline."""
import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from m4_model.common import FULL, GEOM, conformal_q, load, time_split
from m4_model.train_baseline import baseline_bound, baseline_point


def fit(train, cols, alpha):
    m = lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=400,
                          learning_rate=0.03, num_leaves=15, min_child_samples=40,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          verbose=-1)
    return m.fit(train[cols], train["herr_d"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", required=True, help="comma list used for train/cal")
    ap.add_argument("--test-stations", default=None, help="held-out stations")
    ap.add_argument("--featureset", choices=["geom", "full"], default="geom")
    a = ap.parse_args()
    cols = GEOM if a.featureset == "geom" else FULL

    train, cal, test = time_split(load(a.stations.split(",")))
    if a.test_stations:
        test = load(a.test_stations.split(","))
    print(f"train {len(train)}  cal {len(cal)}  test {len(test)}  features={a.featureset}")

    # point accuracy
    med = fit(train, cols, 0.5)
    mae_m = np.abs(med.predict(test[cols]) - test["herr_d"]).mean()
    mae_b = np.abs(baseline_point(train, test) - test["herr_d"]).mean()
    print(f"\nMAE  HDOP-linear {mae_b:.3f} m   LightGBM-median {mae_m:.3f} m")

    # calibrated bounds
    levels = [0.5, 0.7, 0.8, 0.9, 0.95]
    cov_m, cov_b, wid_m, wid_b = [], [], [], []
    print("\nlevel  cov_model cov_base  raw_cov  size_model size_base")
    for lv in levels:
        q = fit(train, cols, lv)
        qhat = conformal_q(cal["herr_d"] - q.predict(cal[cols]), lv)
        raw = q.predict(test[cols])
        bm = np.clip(raw + qhat, 0, None)
        bb = baseline_bound(cal, test, lv)
        cov_m.append((test["herr_d"] <= bm).mean()); cov_b.append((test["herr_d"] <= bb).mean())
        wid_m.append(bm.mean()); wid_b.append(bb.mean())
        print(f"{lv:.2f}   {cov_m[-1]:.3f}     {cov_b[-1]:.3f}     "
              f"{(test['herr_d'] <= raw).mean():.3f}    {wid_m[-1]:.2f}       {wid_b[-1]:.2f}")
        if lv == 0.95:
            Path("models").mkdir(exist_ok=True)
            joblib.dump({"model": q, "qhat": float(qhat), "cols": cols},
                        f"models/q95_{a.featureset}.joblib")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([0, 1], [0, 1], "k--", label="ideal")
    ax[0].plot(levels, cov_m, "o-", label="LightGBM + conformal")
    ax[0].plot(levels, cov_b, "s-", label="HDOP baseline")
    ax[0].set(xlabel="nominal level", ylabel="empirical coverage", title="Calibration")
    ax[0].legend()
    ax[1].plot(levels, wid_b, "s-", label="HDOP baseline")
    ax[1].plot(levels, wid_m, "o-", label="LightGBM + conformal")
    ax[1].set(xlabel="nominal level", ylabel="mean error bound (m)",
              title="Sharpness (lower = tighter at same coverage)")
    ax[1].legend()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"reports/figures/calibration_{a.featureset}.png", dpi=150)
    print("\nsaved figure and models/q95 file")


if __name__ == "__main__":
    main()