"""Module 2 runner: solve every epoch and label it with its true position error."""
import argparse
from pathlib import Path

import pandas as pd
import yaml

from m2_solver.spp_solve import build_ephemerides, llh_to_ecef, solve_dataframe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", default="data/processed/obs.parquet")
    ap.add_argument("--nav", required=True)
    ap.add_argument("--station", required=True)
    ap.add_argument("--stations", default="m1_ingest/stations.yaml")
    ap.add_argument("--step", type=int, default=1, help="use every Nth epoch")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()

    st = yaml.safe_load(open(a.stations))[a.station]
    truth = llh_to_ecef(st["lat"], st["lon"], st["h"])

    obs = pd.read_parquet(a.obs)
    eph = build_ephemerides(a.nav)
    print(f"Ephemerides for {len(eph)} satellites")

    labels, sats = solve_dataframe(obs, eph, truth, st["lat"], st["lon"], a.step)
    labels["station"] = a.station
    sats["station"] = a.station
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(out / f"labels_{a.station}.parquet", index=False)
    sats.to_parquet(out / f"sats_{a.station}.parquet", index=False)

    print(f"{len(labels)} labelled epochs")
    print(labels[["herr", "verr", "hdop", "n_sats"]].describe().round(2))


if __name__ == "__main__":
    main()