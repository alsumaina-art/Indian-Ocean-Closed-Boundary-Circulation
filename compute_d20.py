"""
compute_d20.py
==============
Thermocline depth (depth of the 20 °C isotherm, D20) along each southern-boundary latitude y0
of the closed Indian Ocean regions, from ECCO V4r4 THETA, 1992-2017.

For each latitude y0 the "row" is the set of wet ocean columns that are inside the closed region
north of y0 (boundary_faces.npz, key "inside", the same mask as the budgets) and lie within
±ROW_HALF degrees of y0. D20 is found in every column (linear interpolation between level
centres) and averaged over the row, weighted by cell area. Columns whose surface temperature is
below 20 °C have no D20; the fraction of the row area that has a D20 is printed, and D20 is set
to NaN where it is below MIN_FRAC (it is then not meaningful, e.g. at 35°S in winter).

Seasonal means (DJF, MAM, JJA, SON) and the annual mean are month-length weighted.

Input:
  * monthly-mean THETA (ECCO_L4_TEMP_SALINITY_LLC0090GRID_MONTHLY_V4R4) if present, otherwise
  * THETA snapshots on the 1st of each month (..._SNAPSHOT_V4R4); month m is then the mean of the
    snapshots on the 1st of m and the 1st of m+1.
Output: closed_budget_out/d20_seasonal.csv  (lat, ANN, DJF, MAM, JJA, SON in m, and area fractions)

Run:  exec(open("/home/phd/Downloads/compute_d20.py").read())
"""
import glob
import os
import re

import numpy as np
import pandas as pd

ROOT = "/home/phd/Downloads/ECCO_V4r4_PODAAC"
GRID_GLOB = f"{ROOT}/ECCO_L4_GEOMETRY_LLC0090GRID_V4R4/*.nc"
MONTHLY_GLOB = f"{ROOT}/ECCO_L4_TEMP_SALINITY_LLC0090GRID_MONTHLY_V4R4/*.nc"
SNAP_GLOB = f"{ROOT}/ECCO_L4_TEMP_SALINITY_LLC0090GRID_SNAPSHOT_V4R4/*.nc"
MASKS = "/home/phd/Downloads/closed_budget_out/boundary_faces.npz"
OUT_CSV = "/home/phd/Downloads/closed_budget_out/d20_seasonal.csv"
LAT_VALS = np.arange(-35, 30, 5)
FIRST, LAST = "1992-01", "2017-12"
T_ISO = 20.0          # isotherm (°C)
ROW_HALF = 1.0        # half-width of the latitude row (degrees)
MIN_FRAC = 0.5        # D20 reported only where at least this fraction of the row has SST > 20 °C
SEASONS = {"ANN": list(range(1, 13)), "DJF": [12, 1, 2], "MAM": [3, 4, 5],
           "JJA": [6, 7, 8], "SON": [9, 10, 11]}


def _read(path, var):
    """One variable from one file, ordered (k, tile, j, i) or (tile, j, i); fill values -> NaN."""
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        v = nc.variables[var]
        v.set_auto_mask(False)
        dims = list(v.dimensions)
        a = np.asarray(v[tuple(0 if d == "time" else slice(None) for d in dims)], "f8")
        fill = getattr(v, "_FillValue", None)
    dims = [d for d in dims if d != "time"]
    if fill is not None:
        a[a == fill] = np.nan
    if "tile" not in dims:
        return a.ravel()
    order = [d for d in ("k",) if d in dims] + ["tile", "j", "i"]
    return np.transpose(a, [dims.index(d) for d in order])


def d20_columns(T, z, t_iso=T_ISO):
    """D20 for many columns. T (k, n) with NaN below the bottom, z (k,) positive depths.
    Returns (n,) depth of the first crossing below t_iso; NaN where the surface is colder."""
    warm = T >= t_iso
    below = (~warm) & np.isfinite(T)
    first = np.argmax(below, axis=0)                          # first level colder than t_iso
    ok = warm[0] & below.any(axis=0) & (first > 0)
    n = np.arange(T.shape[1])
    k1 = np.clip(first, 1, None)
    t0, t1 = T[k1 - 1, n], T[k1, n]
    with np.errstate(divide="ignore", invalid="ignore"):          # invalid columns are masked below
        d = z[k1 - 1] + (t_iso - t0) * (z[k1] - z[k1 - 1]) / (t1 - t0)
    return np.where(ok, d, np.nan)


def file_dates(pattern, day01=False):
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = re.search(r"(\d{4})-(\d{2})(?:-(\d{2}))?", os.path.basename(f))
        if not m or (day01 and m.group(3) != "01"):
            continue
        out.setdefault(np.datetime64(f"{m.group(1)}-{m.group(2)}"), f)
    return out


def setup():
    g = sorted(glob.glob(GRID_GLOB))[0]
    rA, hF, yc = _read(g, "rA"), _read(g, "hFacC"), _read(g, "YC")
    z = np.abs(_read(g, "Z"))
    F = np.load(MASKS)
    lats = np.asarray(F["lats"] if "lats" in F else LAT_VALS, float)
    inside = F["inside"].astype(bool).reshape(lats.size, *rA.shape)
    rows = []
    for i, y0 in enumerate(lats):
        m = inside[i] & (np.abs(yc - y0) <= ROW_HALF) & (hF[0] > 0)
        rows.append(np.flatnonzero(m.ravel()))
        print(f"  {y0:+5.0f}: {rows[-1].size} wet columns in the row")
    return dict(z=z, rA=rA.ravel(), hF=hF.reshape(hF.shape[0], -1), lats=lats, rows=rows)


def row_values(path, S):
    """Area-weighted mean D20 and fraction of row area with a D20, for every latitude."""
    T = _read(path, "THETA").reshape(S["z"].size, -1)
    T[S["hF"] <= 0] = np.nan
    d, f = np.full(S["lats"].size, np.nan), np.zeros(S["lats"].size)
    for i, cols in enumerate(S["rows"]):
        if cols.size == 0:
            continue
        di, a = d20_columns(T[:, cols], S["z"]), S["rA"][cols]
        ok = np.isfinite(di)
        f[i] = a[ok].sum() / a.sum()
        if ok.any():
            d[i] = np.sum(di[ok] * a[ok]) / a[ok].sum()
    return d, f


def run():
    S = setup()
    monthly = file_dates(MONTHLY_GLOB)
    months = np.arange(np.datetime64(FIRST), np.datetime64(LAST) + 1)
    D, Fr = np.full((S["lats"].size, months.size), np.nan), np.zeros((S["lats"].size, months.size))
    if all(m in monthly for m in months):
        print(f"monthly-mean THETA: {len(months)} files")
        for j, m in enumerate(months):
            D[:, j], Fr[:, j] = row_values(monthly[m], S)
    else:
        snaps = file_dates(SNAP_GLOB, day01=True)
        need = np.arange(months[0], months[-1] + 2)
        have = [m for m in need if m in snaps]
        print(f"no complete monthly-mean THETA; using {len(have)} snapshots on the 1st of each month")
        V = {m: row_values(snaps[m], S) for m in have}
        for j, m in enumerate(months):
            pair = [V[x] for x in (m, m + 1) if x in V]
            D[:, j] = np.nanmean([p[0] for p in pair], axis=0)
            Fr[:, j] = np.mean([p[1] for p in pair], axis=0)
    mon = (months - months.astype("datetime64[Y]")).astype(int) + 1
    days = ((months + 1).astype("datetime64[D]") - months.astype("datetime64[D]")).astype(float)
    out = pd.DataFrame({"lat": S["lats"]})
    for s, ms in SEASONS.items():
        sel = np.isin(mon, ms)
        w = days[sel] / days[sel].sum()
        frac = Fr[:, sel] @ w
        dd = np.array([np.nansum(D[i, sel] * w) / np.sum(w[np.isfinite(D[i, sel])])
                       if np.isfinite(D[i, sel]).any() else np.nan for i in range(S["lats"].size)])
        out[s] = np.where(frac >= MIN_FRAC, dd, np.nan)
        out[f"{s}_frac"] = frac
    out.to_csv(OUT_CSV, index=False, float_format="%.3f")
    print(f"\nD20 (m), month-length weighted 1992-2017 (NaN: less than {MIN_FRAC:.0%} of the row "
          f"has SST > {T_ISO:g} °C)")
    print(out[["lat"] + list(SEASONS)].round(0).to_string(index=False))
    print(f"saved {OUT_CSV}")
    return out


if __name__ == "__main__":
    d20 = run()
