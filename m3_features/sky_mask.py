"""Module 3: obstruction simulator. Remove satellites hidden by a horizon mask,
re-solve, and record the resulting real position error."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from m2_solver.spp_solve import build_ephemerides, gps_seconds, llh_to_ecef, solve_epoch
from m3_features.features import make_features


def horizon_from_buildings(gdf, lat, lon, max_dist=150.0, default_height=9.0):
    """Horizon elevation (deg) for each azimuth degree, seen from (lat, lon).
    gdf needs a geometry column and optionally height_m (missing = ~3 floors)."""
    import shapely
    from pyproj import Transformer

    utm = gdf.to_crs(gdf.estimate_utm_crs())
    px, py = Transformer.from_crs("EPSG:4326", utm.crs, always_xy=True).transform(lon, lat)
    heights = utm["height_m"].fillna(default_height) if "height_m" in utm else \
        pd.Series(default_height, index=utm.index)
    hor = np.zeros(360)
    for geom, h in zip(utm.geometry, heights):
        xy = shapely.get_coordinates(shapely.segmentize(geom, 2.0))
        dx, dy = xy[:, 0] - px, xy[:, 1] - py
        d = np.hypot(dx, dy)
        ok = (d > 1.0) & (d < max_dist)
        az = (np.degrees(np.arctan2(dx[ok], dy[ok])) % 360).astype(int) % 360
        el = np.degrees(np.arctan2(h, d[ok]))
        np.maximum.at(hor, az, el)
    # fill gaps between vertices
    return np.maximum.reduce([np.roll(hor, s) for s in range(-3, 4)])


def random_canyon(rng):
    az = np.arange(360)
    hor = np.zeros(360)
    for _ in range(rng.integers(1, 5)):
        c, w, e = rng.uniform(0, 360), rng.uniform(40, 140), rng.uniform(15, 65)
        dist = np.abs((az - c + 180) % 360 - 180)
        hor = np.maximum(hor, np.where(dist <= w / 2, e, 0.0))
    return hor


def sky_view_factor(hor):
    return float(np.mean(np.cos(np.radians(hor)) ** 2))


def visible(sg, hor):
    idx = np.round(sg["az"].to_numpy()).astype(int) % 360
    return sg[sg["el"].to_numpy() >= hor[idx]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", required=True)
    ap.add_argument("--nav", required=True)
    ap.add_argument("--stations", default="m1_ingest/stations.yaml")
    ap.add_argument("--n-profiles", type=int, default=8)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dir", default="data/processed")
    a = ap.parse_args()
    d = Path(a.dir)

    st = yaml.safe_load(open(a.stations))[a.station]
    truth = llh_to_ecef(st["lat"], st["lon"], st["h"])
    obs = pd.read_parquet(d / "obs.parquet")
    sats = pd.read_parquet(d / f"sats_{a.station}.parquet")
    bias = json.load(open(d / f"bias_{a.station}.json"))
    eph = build_ephemerides(a.nav)

    obs_g = dict(tuple(obs.groupby("time")))
    sat_g = dict(tuple(sats.groupby("time")))
    times = sorted(sat_g)[::a.step]
    rng = np.random.default_rng(a.seed)
    lab, sat_rows = [], []

    for k in range(a.n_profiles):
        hor = random_canyon(rng)
        svf = sky_view_factor(hor)
        for ts in times:
            g_all = obs_g.get(ts)
            if g_all is None:
                continue
            vis = visible(sat_g[ts], hor)
            g = g_all[g_all["sv"].isin(vis["sv"])]
            if len(g) < 6:
                continue
            res = solve_epoch(float(gps_seconds([ts])[0]), g, eph, truth, st["lat"], st["lon"])
            if res is None:
                continue
            enu = res["R"] @ (res["xyz"] - truth)
            lab.append({
                "variant": k + 1, "svf": svf, "time": ts, "n_sats": res["n_sats"],
                "hdop": res["hdop"], "vdop": res["vdop"], "pdop": res["pdop"],
                "e": enu[0], "n": enu[1], "u": enu[2],
                "herr": float(np.hypot(enu[0], enu[1])), "verr": float(abs(enu[2])),
                "station": a.station,
            })
            for sv, az, el, snr in res["sats"]:
                sat_rows.append({
                    "variant": k + 1, "time": ts, "sv": sv,
                    "az": az, "el": el, "snr": snr,
                })
        print(f"profile {k + 1}/{a.n_profiles}: SVF={svf:.2f}, {len(lab)} epochs so far")

    if not lab:
        print("no obstructed epochs solved; nothing saved")
        return

    df = make_features(pd.DataFrame(lab), pd.DataFrame(sat_rows), bias)
    df.to_parquet(d / f"features_{a.station}_aug.parquet", index=False)
    print(f"saved {len(df)} obstructed epochs")


if __name__ == "__main__":
    main()