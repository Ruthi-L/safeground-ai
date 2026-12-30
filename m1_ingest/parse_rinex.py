"""Module 1: read a RINEX observation file into a tidy per-satellite table."""
import warnings
import argparse
from pathlib import Path

import georinex as gr
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# Observation codes differ between RINEX 2 and 3, so take the first one present.
CANDIDATES = {
    "C1": ["C1C", "C1W", "C1P", "C1", "P1"],
    "C2": ["C2W", "C2P", "C2L", "C2X", "C2", "P2"],
    "L1": ["L1C", "L1W", "L1P", "L1"],
    "L2": ["L2W", "L2P", "L2L", "L2X", "L2"],
    "S1": ["S1C", "S1W", "S1P", "S1"],
}


def load_obs(obs_path: str, constellation: str = "G") -> pd.DataFrame:
    ds = gr.load(obs_path, use=constellation)
    cols = {}
    for key, options in CANDIDATES.items():
        name = next((o for o in options if o in ds.data_vars), None)
        if name is not None:
            cols[key] = ds[name].to_series()
            print(f"{key} <- {name}")
        else:
            print(f"{key}: not found in file")
    if "C1" not in cols:
        raise ValueError("No L1 pseudorange (C1) found in this file.")
    df = pd.concat(cols, axis=1).reset_index()
    df = df.rename(columns={"index": "time"})
    return df.dropna(subset=["C1"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", required=True)
    ap.add_argument("--station", required=True)
    ap.add_argument("--out", default="data/processed/obs.parquet")
    a = ap.parse_args()

    df = load_obs(a.obs)
    df["station"] = a.station
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} satellite observations, "
          f"{df['time'].nunique()} epochs -> {a.out}")


if __name__ == "__main__":
    main()