"""Module 3: per-epoch features. Error is measured about the station's median
position (a static station has a constant offset from the header coordinates)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _az_spread(a):
    r = np.radians(a.to_numpy())
    return 1.0 - float(np.hypot(np.cos(r).mean(), np.sin(r).mean()))


def make_features(labels, sats, bias):
    keys = ["variant", "time"]
    g = sats.groupby(keys)
    sf = pd.DataFrame({
        "el_mean": g["el"].mean(),
        "el_min": g["el"].min(),
        "n_low_el": g["el"].apply(lambda s: int((s < 25).sum())),
        "az_spread": g["az"].apply(_az_spread),
        "snr_mean": g["snr"].mean(),
        "snr_min": g["snr"].min(),
        "snr_std": g["snr"].std(),
    }).reset_index()
    df = labels.merge(sf, on=keys, how="inner")
    df["herr_d"] = np.hypot(df["e"] - bias["e0"], df["n"] - bias["n0"])
    df["verr_d"] = (df["u"] - bias["u0"]).abs()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", required=True)
    ap.add_argument("--dir", default="data/processed")
    a = ap.parse_args()
    d = Path(a.dir)

    labels = pd.read_parquet(d / f"labels_{a.station}.parquet")
    sats = pd.read_parquet(d / f"sats_{a.station}.parquet")
    labels["variant"], sats["variant"], labels["svf"] = 0, 0, 1.0

    bias = {"e0": float(labels["e"].median()), "n0": float(labels["n"].median()),
            "u0": float(labels["u"].median())}
    json.dump(bias, open(d / f"bias_{a.station}.json", "w"))

    df = make_features(labels, sats, bias)
    df.to_parquet(d / f"features_{a.station}_clean.parquet", index=False)
    print(f"{len(df)} epochs, bias (m): {bias}")
    print(df[["herr_d", "verr_d", "hdop", "n_sats", "el_min", "snr_mean"]].describe().round(2))


if __name__ == "__main__":
    main()