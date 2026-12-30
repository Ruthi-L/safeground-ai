"""Module 2: single-point positioning (GPS, L1 code) from broadcast ephemeris."""
import warnings
import georinex as gr
import numpy as np
import pandas as pd
from pyproj import Transformer

warnings.filterwarnings("ignore", category=FutureWarning)

C = 299792458.0
MU = 3.986005e14
OMGE = 7.2921151467e-5
F_REL = -4.442807633e-10
GPS_EPOCH = np.datetime64("1980-01-06T00:00:00")
WEEK = 604800.0

_to_ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
_to_llh = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)

EPH_FIELDS = ["sqrtA", "Toe", "M0", "DeltaN", "Eccentricity", "omega", "Cic",
              "Cis", "Crc", "Crs", "Cuc", "Cus", "Io", "IDOT", "Omega0",
              "OmegaDot", "TGD", "SVclockBias", "SVclockDrift",
              "SVclockDriftRate"]


def llh_to_ecef(lat, lon, h):
    return np.array(_to_ecef.transform(lon, lat, h))


def ecef_to_llh(xyz):
    lon, lat, h = _to_llh.transform(*xyz)
    return lat, lon, h


def enu_matrix(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([
        [-np.sin(lo), np.cos(lo), 0],
        [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
        [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)],
    ])


def gps_seconds(times):
    t = np.asarray(times, dtype="datetime64[ns]")
    return (t - GPS_EPOCH) / np.timedelta64(1, "s")


# ---------- broadcast ephemeris ----------
def build_ephemerides(nav_path):
    nav = gr.load(nav_path, use="G")
    eph = {}
    for sv in nav.sv.values:
        d = nav.sel(sv=sv)
        toc = gps_seconds(d.time.values)
        rec = {f: d[f].values.astype(float) for f in EPH_FIELDS}
        ok = (np.isfinite(rec["sqrtA"]) & np.isfinite(rec["Toe"])
              & np.isfinite(rec["M0"]))
        if not ok.any():
            continue
        rec = {k: v[ok] for k, v in rec.items()}
        toc = toc[ok]
        for k in ("TGD", "IDOT", "SVclockDrift", "SVclockDriftRate"):
            rec[k] = np.nan_to_num(rec[k])
        dtoe = (rec["Toe"] - (toc % WEEK) + WEEK / 2) % WEEK - WEEK / 2
        rec["toc"] = toc
        rec["toe"] = toc + dtoe
        eph[str(sv)] = rec
    return eph


def sat_state(e, t):
    """ECEF position (m) and clock correction (s) of a satellite at time t."""
    i = int(np.argmin(np.abs(e["toc"] - t)))
    if abs(e["toc"][i] - t) > 4 * 3600:
        return None
    g = {k: v[i] for k, v in e.items()}
    A = g["sqrtA"] ** 2
    tk = t - g["toe"]
    n = np.sqrt(MU / A ** 3) + g["DeltaN"]
    M = g["M0"] + n * tk
    ecc = g["Eccentricity"]
    E = M
    for _ in range(12):
        E = M + ecc * np.sin(E)
    nu = np.arctan2(np.sqrt(1 - ecc ** 2) * np.sin(E), np.cos(E) - ecc)
    phi = nu + g["omega"]
    s2, c2 = np.sin(2 * phi), np.cos(2 * phi)
    u = phi + g["Cus"] * s2 + g["Cuc"] * c2
    r = A * (1 - ecc * np.cos(E)) + g["Crs"] * s2 + g["Crc"] * c2
    inc = g["Io"] + g["IDOT"] * tk + g["Cis"] * s2 + g["Cic"] * c2
    xp, yp = r * np.cos(u), r * np.sin(u)
    om = g["Omega0"] + (g["OmegaDot"] - OMGE) * tk - OMGE * g["Toe"]
    x = xp * np.cos(om) - yp * np.cos(inc) * np.sin(om)
    y = xp * np.sin(om) + yp * np.cos(inc) * np.cos(om)
    z = yp * np.sin(inc)
    dt = t - g["toc"]
    clk = (g["SVclockBias"] + g["SVclockDrift"] * dt
           + g["SVclockDriftRate"] * dt ** 2
           + F_REL * ecc * g["sqrtA"] * np.sin(E) - g["TGD"])
    return np.array([x, y, z]), clk


def azel(rx, sat, R):
    d = R @ (sat - rx)
    el = np.arcsin(d[2] / np.linalg.norm(d))
    az = np.arctan2(d[0], d[1])
    return np.degrees(az) % 360, np.degrees(el)


def solve_epoch(t_rx, sats, eph, x0, lat, lon, el_mask=10.0):
    """sats: DataFrame with columns sv, C1, S1 (and others). Returns result or None."""
    R = enu_matrix(lat, lon)
    xr = np.array(x0, dtype=float)
    dtr = 0.0  # receiver clock bias in seconds
    sol = None
    for _ in range(3):  # outer loop refines transmit time
        rows = []
        for sv, P, snr in zip(sats["sv"], sats["C1"], sats.get("S1", [np.nan] * len(sats))):
            if sv not in eph:
                continue
            t_tx = t_rx - (P - C * dtr) / C
            st = sat_state(eph[sv], t_tx)
            if st is None:
                continue
            t_tx -= st[1]
            st = sat_state(eph[sv], t_tx)
            if st is None:
                continue
            pos, clk = st
            tau = (P - C * dtr) / C
            th = OMGE * tau  # Earth rotation during signal travel
            pos = np.array([pos[0] * np.cos(th) + pos[1] * np.sin(th),
                            -pos[0] * np.sin(th) + pos[1] * np.cos(th), pos[2]])
            rows.append((sv, P, snr, pos, clk))
        if len(rows) < 5:
            return None
        x = np.append(xr, C * dtr)
        for _ in range(8):
            H, y, w, keep = [], [], [], []
            for sv, P, snr, pos, clk in rows:
                rho = np.linalg.norm(pos - x[:3])
                az, el = azel(x[:3], pos, R)
                if el < el_mask:
                    continue
                trop = 2.47 / (np.sin(np.radians(el)) + 0.0121)
                Pc = P + C * clk - trop
                H.append(np.append(-(pos - x[:3]) / rho, 1.0))
                y.append(Pc - rho - x[3])
                w.append(np.sin(np.radians(el)) ** 2)
                keep.append((sv, az, el, snr))
            if len(H) < 5:
                return None
            H, y, W = np.array(H), np.array(y), np.diag(w)
            dx = np.linalg.solve(H.T @ W @ H, H.T @ W @ y)
            x = x + dx
            if np.linalg.norm(dx[:3]) < 1e-3:
                break
        xr, dtr = x[:3], x[3] / C
        sol = (x, H, y, keep, dx)
    x, H, y, keep, _ = sol
    Q = np.linalg.inv(H.T @ H)
    Qenu = R @ Q[:3, :3] @ R.T
    return {
        "xyz": x[:3], "dtr": x[3], "n_sats": len(keep),
        "hdop": float(np.sqrt(Qenu[0, 0] + Qenu[1, 1])),
        "vdop": float(np.sqrt(Qenu[2, 2])),
        "pdop": float(np.sqrt(np.trace(Qenu))),
        "res_rms": float(np.sqrt(np.mean((y - H @ np.zeros(4)) ** 2))),
        "sats": keep, "R": R,
    }


def solve_dataframe(obs: pd.DataFrame, eph: dict, truth_xyz, lat, lon, step=1):
    """Solve every epoch; return (epoch_table, per_satellite_table)."""
    times = sorted(obs["time"].unique())[::step]
    groups = dict(tuple(obs.groupby("time")))
    ep_rows, sat_rows = [], []
    for ts in times:
        g = groups[ts]
        t_rx = float(gps_seconds([ts])[0])
        res = solve_epoch(t_rx, g, eph, truth_xyz, lat, lon)
        if res is None:
            continue
        d_enu = res["R"] @ (res["xyz"] - truth_xyz)
        ep_rows.append({
            "time": ts, "n_sats": res["n_sats"], "hdop": res["hdop"],
            "vdop": res["vdop"], "pdop": res["pdop"],
            "e": d_enu[0], "n": d_enu[1], "u": d_enu[2],
            "herr": float(np.hypot(d_enu[0], d_enu[1])),
            "verr": float(abs(d_enu[2])),
        })
        for sv, az, el, snr in res["sats"]:
            sat_rows.append({"time": ts, "sv": sv, "az": az, "el": el, "snr": snr})
    return pd.DataFrame(ep_rows), pd.DataFrame(sat_rows)