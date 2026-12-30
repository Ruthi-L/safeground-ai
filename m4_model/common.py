import glob

import numpy as np
import pandas as pd

GEOM = ["n_sats", "hdop", "vdop", "pdop", "svf", "el_mean", "el_min", "n_low_el", "az_spread"]
FULL = GEOM + ["snr_mean", "snr_min", "snr_std"]


def load(stations):
    parts = [pd.read_parquet(f) for s in stations
             for f in glob.glob(f"data/processed/features_{s}_*.parquet")]
    return pd.concat(parts, ignore_index=True)


def time_split(df, f_train=0.70, f_cal=0.15):
    """Chronological split. All obstruction variants of an epoch stay together."""
    t = np.sort(df["time"].unique())
    a, b = t[int(len(t) * f_train)], t[int(len(t) * (f_train + f_cal))]
    return df[df["time"] < a], df[(df["time"] >= a) & (df["time"] < b)], df[df["time"] >= b]


def conformal_q(scores, level):
    scores = np.sort(np.asarray(scores))
    k = max(1, min(len(scores), int(np.ceil((len(scores) + 1) * level))))
    return scores[k - 1]