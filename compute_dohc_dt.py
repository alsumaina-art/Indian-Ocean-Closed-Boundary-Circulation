#!/usr/bin/env python3
"""
compute_dohc_dt.py  -  ocean heat content (OHC) and its tendency dOHC/dt for the closed
                       Indian Ocean control volumes Omega(y0)   (ECCO V4r4, native LLC90)
=========================================================================================
Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

Independent script: it needs only the ECCO files below and the region masks of Omega(y0)
(boundary_faces.npz, key "inside", made by ecco_closed_budget.py so that OHC is computed for
exactly the same water as H_c).

  OHC(y0, t) = rho0 * cp * sum_{Omega(y0)} theta * s* * hFacC * drF * rA        [J], s* = 1 + eta/Depth
               (USE_ETAN = False: fixed cell volumes, s* = 1, THETA only;
                USE_ETAN = True (default): exact ECCO z* form with ETAN snapshots)
  dOHC/dt    = [OHC(t_{m+1}) - OHC(t_m)] / (t_{m+1} - t_m)                    [W -> PW]

  theta      : instantaneous THETA snapshots at 00:00 on the 1st of each month,
               so dOHC/dt of month m covers exactly the averaging interval of the monthly-mean
               fluxes (H_c, TFLUX).  ECCO V4r4 snapshots run 1992-01-02 ... 2017-12-31, so
               January 1992 and December 2017 have no tendency (NaN).
  Constants  : rho0 = 1029 kg m-3, cp = 3994 J kg-1 K-1 (ECCO V4r4 values); theta in degC,
               so OHC is relative to 0 degC.

Outputs (OUTDIR):
  dohc_dt.nc         OHC (lat, snapshot) [J], dOHC_dt (lat, time) [PW], month_seconds
  dohc_dt_summary.csv  1992-2017 mean and s.d. of annual means of dOHC/dt per latitude
  figures/Fig_dOHC_dt.(pdf|png|tiff)
Optional check: if closed_budget.nc is present, <H_c(0) + Q_s> is printed next to <dOHC/dt>.

Run in a notebook cell:
  exec(open("/home/phd/Downloads/compute_dohc_dt.py").read())
  D = run()            # reads the snapshots (a few minutes), then saves and plots
  fig_dohc(D)          # redraw only
"""
import glob
import os
import re
import time as _time

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================
ROOT = "/home/phd/Downloads/ECCO_V4r4_PODAAC"
GRID_GLOB = f"{ROOT}/ECCO_L4_GEOMETRY_LLC0090GRID_V4R4/*.nc"
ETAN_GLOB = f"{ROOT}/ECCO_L4_SSH_LLC0090GRID_SNAPSHOT_V4R4/*.nc"
THETA_GLOB = f"{ROOT}/ECCO_L4_TEMP_SALINITY_LLC0090GRID_SNAPSHOT_V4R4/*.nc"
MASKS = "/home/phd/Downloads/closed_budget_out/boundary_faces.npz"      # key "inside"
BUDGET = "/home/phd/Downloads/closed_budget_out/closed_budget.nc"       # optional check
OUTDIR = "/home/phd/Downloads/closed_budget_out"
LAT_VALS = np.arange(-35, 30, 5)                                        # 35S ... 25N
FIRST_MONTH, LAST_MONTH = "1992-01", "2017-12"
USE_ETAN = True                        # True: z* cell thickness s* = 1 + eta/Depth (exact ECCO form)
RHO0, CP = 1029.0, 3994.0
_T0 = [_time.time()]


def step(msg):
    print(f"\n[{(_time.time() - _T0[0]) / 60:5.1f} min] === {msg}", flush=True)


def lat_label(v):
    return "EQ" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


# =============================================================================
# 1. READING
# =============================================================================
def _read(path, var):
    """One variable from one file as float64, ordered (k, tile, j, i) or (tile, j, i)."""
    try:
        import netCDF4
        with netCDF4.Dataset(path) as nc:
            v = nc.variables[var]
            v.set_auto_mask(False)
            dims = list(v.dimensions)
            a = np.asarray(v[tuple(0 if d == "time" else slice(None) for d in dims)], "f8")
            fill = getattr(v, "_FillValue", None)
    except ImportError:
        import xarray as xr
        with xr.open_dataset(path) as ds:
            da = ds[var]
            if "time" in da.dims:
                da = da.isel(time=0)
            a, dims, fill = da.values.astype("f8"), ["time"] + list(da.dims), None
    dims = [d for d in dims if d != "time"]
    if "tile" not in dims:                                    # 1-D (e.g. drF) or other layout
        return np.nan_to_num(a)
    order = [d for d in ("k",) if d in dims] + ["tile", "j", "i"]
    a = np.transpose(a, [dims.index(d) for d in order])
    if fill is not None:
        a[a == fill] = 0.0
    return np.nan_to_num(a)


_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def month_start_files(pattern):
    """{datetime64[D]: path} for snapshot files dated on day 01 (date read from the file name)."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = _DATE.search(os.path.basename(f))
        if m and m.group(3) == "01":
            out.setdefault(np.datetime64(f"{m.group(1)}-{m.group(2)}-01"), f)
    return out


def load_grid():
    g = sorted(glob.glob(GRID_GLOB))
    if not g:
        raise FileNotFoundError(f"no grid file: {GRID_GLOB}")
    G = {v: _read(g[0], v) for v in ("rA", "Depth", "hFacC", "drF")}
    G["drF"] = np.ravel(G["drF"])
    return G


def load_masks(G):
    F = np.load(MASKS)
    inside = F["inside"].astype(bool)
    lats = F["lats"] if "lats" in F else LAT_VALS
    inside = inside.reshape(len(lats), *G["rA"].shape)
    return np.asarray(lats, float), inside


# =============================================================================
# 2. OHC FOR ONE SNAPSHOT
# =============================================================================
def ohc_snapshot(p_eta, p_theta, G, W):
    """OHC of every region [J] for one THETA snapshot (+ ETAN only if USE_ETAN).
    W: (n_regions, n_columns) = mask * rA over the ocean columns used."""
    cols = G["cols"]
    th = _read(p_theta, "THETA").reshape(G["nk"], -1)[:, cols]
    col = (th * G["hdz"]).sum(0)                                  # sum_k theta hFacC drF  [degC m]
    if USE_ETAN:
        eta = _read(p_eta, "ETAN").ravel()[cols]
        col = col * (1.0 + eta * G["inv_depth"])
    return RHO0 * CP * (W @ col)


# =============================================================================
# 3. DRIVER
# =============================================================================
def run():
    _T0[0] = _time.time()

    step("STEP 1/5  Grid and region masks")
    G = load_grid()
    lats, inside = load_masks(G)
    nk = G["hFacC"].shape[0]
    flat = inside.reshape(lats.size, -1)
    cols = np.flatnonzero(flat.any(0) & (G["Depth"].ravel() > 0))
    depth = G["Depth"].ravel()[cols]
    G.update(nk=nk, cols=cols,
             hdz=G["hFacC"].reshape(nk, -1)[:, cols] * G["drF"][:, None],
             inv_depth=1.0 / depth)
    W = flat[:, cols] * G["rA"].ravel()[cols][None, :]
    vol = W @ (G["hdz"].sum(0))
    print(f"           {lats.size} regions {lat_label(lats[0])} ... {lat_label(lats[-1])}, "
          f"{cols.size} ocean columns")
    for y, a, v in zip(lats, W.sum(1), vol):
        print(f"           {lat_label(y):>4s}: area {a / 1e12:6.2f} x10^6 km2, volume {v / 1e15:6.2f} x10^6 km3")

    step("STEP 2/5  Month-start snapshots" + ("" if USE_ETAN else " (THETA only, ETAN not used)"))
    t_s = month_start_files(THETA_GLOB)
    e_s = month_start_files(ETAN_GLOB) if USE_ETAN else {t: None for t in t_s}
    snaps = sorted(set(e_s) & set(t_s))
    months = np.arange(FIRST_MONTH, np.datetime64(LAST_MONTH, "M") + np.timedelta64(1, "M"),
                       dtype="datetime64[M]")
    starts = months.astype("datetime64[D]")
    ends = (months + np.timedelta64(1, "M")).astype("datetime64[D]")
    ok = np.isin(starts, snaps) & np.isin(ends, snaps)
    print(f"           {len(snaps)} {'ETAN+THETA pairs' if USE_ETAN else 'THETA snapshots'} ({snaps[0]} ... {snaps[-1]}); "
          f"{ok.sum()} of {months.size} months have snapshots at both ends")
    miss = months[~ok]
    if miss.size:
        print(f"           no tendency for: {', '.join(str(m) for m in miss)}")

    step("STEP 3/5  OHC at every snapshot")
    use = sorted({*starts[ok], *ends[ok]})
    OHC = np.zeros((lats.size, len(use)))
    t0 = _time.time()
    for n, t in enumerate(use):
        OHC[:, n] = ohc_snapshot(e_s[t], t_s[t], G, W)
        if (n + 1) % 12 == 0 or n + 1 == len(use):
            el = _time.time() - t0
            print(f"           {n + 1:4d}/{len(use)}  {str(t)}   {el / 60:.1f} min, "
                  f"~{el / (n + 1) * (len(use) - n - 1) / 60:.1f} min left", flush=True)

    step("STEP 4/5  dOHC/dt")
    pos = {t: i for i, t in enumerate(use)}
    secs = ((ends - starts) / np.timedelta64(1, "s")).astype(float)
    dohc = np.full((lats.size, months.size), np.nan)
    for m in np.flatnonzero(ok):
        dohc[:, m] = (OHC[:, pos[ends[m]]] - OHC[:, pos[starts[m]]]) / secs[m] * 1e-15   # PW
    D = dict(lats=lats, months=months, secs=secs, dohc=dohc, ohc=OHC,
             snap_time=np.array(use, dtype="datetime64[D]"), vol=vol)
    summary(D)

    step("STEP 5/5  Save and plot")
    save(D)
    fig_dohc(D)
    print(f"\nTotal {(_time.time() - _T0[0]) / 60:.1f} min")
    return D


# =============================================================================
# 4. STATISTICS, CHECK, OUTPUT
# =============================================================================
def wmean(x, w):
    ok = np.isfinite(x)
    ww = np.where(ok, w, 0.0)
    return (np.where(ok, x, 0.0) * ww).sum(-1) / ww.sum(-1)


def annual_sd(x, months, secs):
    yr = months.astype("datetime64[Y]")
    ann = np.stack([wmean(x[:, yr == y], secs[yr == y]) for y in np.unique(yr)], 1)
    return np.nanstd(ann, axis=1)


def summary(D):
    lats, x, secs = D["lats"], D["dohc"], D["secs"]
    D["mean"] = wmean(x, secs)
    D["sd_ann"] = annual_sd(x, D["months"], secs)
    D["sd_mon"] = np.nanstd(x, axis=1)
    check = _budget_check(D)
    print(f"\n  dOHC/dt [PW], {int(np.isfinite(x[0]).sum())} months   "
          f"(OHC change over the record = mean x duration)")
    head = "   lat |    mean   s.d.(ann)  s.d.(mon) |  OHC change [ZJ]"
    print(head + ("  |  <H_c(0)+Q_s>   diff" if check is not None else ""))
    dur = np.nansum(np.where(np.isfinite(x[0]), D["secs"], 0))
    for i, y in enumerate(lats):
        line = (f"  {lat_label(y):>4s} | {D['mean'][i]:+8.4f}  {D['sd_ann'][i]:8.4f}  {D['sd_mon'][i]:8.4f} |"
                f"  {D['mean'][i] * 1e15 * dur / 1e21:+8.1f}")
        if check is not None:
            line += f"        |  {check[i]:+8.4f}   {check[i] - D['mean'][i]:+8.4f}"
        print(line)
    if check is not None:
        print("  diff = <H_c(0) + Q_s> - <dOHC/dt>: the part of the heat budget not in H_c and TFLUX\n"
              "         (mainly geothermal heating through the seafloor, <= ~0.004 PW).")


def _budget_check(D):
    """<H_c(y0,0) + Q_s> from closed_budget.nc over the same months, if available."""
    if not os.path.exists(BUDGET):
        return None
    try:
        import xarray as xr
        with xr.open_dataset(BUDGET) as b:
            hc = b.H_c.isel(k=0).values
            qs = b.q_surf.values
            tb = b.time.values.astype("datetime64[M]")
            lb = b.lat.values
    except Exception as e:                                    # noqa: BLE001
        print(f"  (budget check skipped: {e})")
        return None
    m_idx = {t: i for i, t in enumerate(D["months"])}
    out = np.full(D["lats"].size, np.nan)
    for i, y in enumerate(D["lats"]):
        j = int(np.argmin(np.abs(lb - y)))
        s = np.full(D["months"].size, np.nan)
        for n, t in enumerate(tb):
            if t in m_idx:
                s[m_idx[t]] = hc[j, n] + qs[j, n]
        s[~np.isfinite(D["dohc"][i])] = np.nan
        out[i] = wmean(s[None], D["secs"])[0]
    return out


def save(D):
    os.makedirs(OUTDIR, exist_ok=True)
    import pandas as pd
    pd.DataFrame({"lat": D["lats"], "dOHC_dt_mean_PW": D["mean"], "sd_annual_PW": D["sd_ann"],
                  "sd_monthly_PW": D["sd_mon"], "volume_m3": D["vol"]}
                 ).to_csv(os.path.join(OUTDIR, "dohc_dt_summary.csv"), index=False, float_format="%.6g")
    try:
        import xarray as xr
        xr.Dataset({"OHC": (("lat", "snapshot"), D["ohc"], {"units": "J", "reference": "0 degC"}),
                    "dOHC_dt": (("lat", "time"), D["dohc"], {"units": "PW"}),
                    "month_seconds": ("time", D["secs"])},
                   coords={"lat": D["lats"], "time": D["months"].astype("datetime64[ns]"),
                           "snapshot": D["snap_time"].astype("datetime64[ns]")},
                   attrs={"author": "Alsumaina K N",
                          "source": "ECCO V4r4 THETA" + (" and ETAN" if USE_ETAN else "") + " snapshots",
                          "method": ("OHC = rho0 cp sum theta s* hFacC drF rA, s* = 1 + eta/Depth"
                                     if USE_ETAN else "OHC = rho0 cp sum theta hFacC drF rA (fixed volume)")
                                    + "; dOHC/dt between month-start snapshots",
                          "rho0": RHO0, "cp": CP}
                   ).to_netcdf(os.path.join(OUTDIR, "dohc_dt.nc"))
        print(f"           saved dohc_dt.nc and dohc_dt_summary.csv in {OUTDIR}")
    except ImportError:
        np.savez(os.path.join(OUTDIR, "dohc_dt.npz"), **{k: v for k, v in D.items() if isinstance(v, np.ndarray)})
        print(f"           saved dohc_dt.npz and dohc_dt_summary.csv in {OUTDIR}")


# =============================================================================
# 5. FIGURE
# =============================================================================
def fig_dohc(D, ts_lats=(-35, -10, 0, 25), name="Fig_dOHC_dt"):
    """(a) OHC anomaly time series [ZJ] for a few regions; (b) 1992-2017 mean dOHC/dt [PW]
    with +-1 s.d. of annual means, values printed."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.linewidth": 1.3, "mathtext.default": "bf", "pdf.fonttype": 42, "ps.fonttype": 42})
    if "mean" not in D:
        summary(D)
    lats = D["lats"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(180 / 25.4, 150 / 25.4),
                               gridspec_kw=dict(height_ratios=[1, 1], hspace=0.38))
    cols = ["#8B0000", "#E66100", "#1F4E9A", "#2E7D32", "#6A3D9A", "#111111"]
    t = D["snap_time"]
    for c, y0 in zip(cols, ts_lats):
        i = int(np.argmin(np.abs(lats - y0)))
        a.plot(t, (D["ohc"][i] - D["ohc"][i].mean()) / 1e21, color=c, lw=1.6, label=lat_label(lats[i]))
    a.axhline(0, color="0.3", lw=0.8, ls="--")
    a.set_ylabel("OHC anomaly (ZJ)")
    a.set_xlabel("Time")
    a.set_title("(a) Heat content of Ω(y$_0$), month-start snapshots", loc="left", fontsize=10)
    a.legend(title="y$_0$", ncol=len(ts_lats), fontsize=8, title_fontsize=8, frameon=False, loc="upper left")
    a.grid(ls=":", color="0.82")

    m, s = D["mean"], D["sd_ann"]
    b.errorbar(lats, m, yerr=s, fmt="^-", color="#1F4E9A", ecolor="#92C5DE", ms=6, lw=2.0, mfc="white",
               mew=1.6, capsize=3, elinewidth=1.2, capthick=1.2, zorder=4, label="dOHC/dt")
    for x, v, top in zip(lats, m, m + s):
        b.annotate(f"{v:+.4f}", (x, top), xytext=(0, 3), textcoords="offset points", rotation=90,
                   ha="center", va="bottom", fontsize=7, color="#1F4E9A")
    b.axhline(0, color="0.3", lw=0.8)
    lo, hi = np.nanmin(m - s), np.nanmax(m + s)
    r = hi - lo
    b.set_ylim(lo - 0.12 * r, hi + 0.55 * r)
    b.set_xticks(lats)
    b.set_xticklabels([lat_label(y) for y in lats])
    b.set_xlim(lats.min() - 3, lats.max() + 3)
    b.set_ylabel("PW")
    b.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    b.set_xlabel("Latitude")
    b.set_title("(b) Heat storage dOHC/dt, 1992–2017 mean (±1 s.d. of annual means)", loc="left", fontsize=10)
    b.grid(ls=":", color="0.82")
    for ax in (a, b):
        ax.tick_params(direction="in", which="both", top=True, right=True, length=3.5, width=1.1)
    d = os.path.join(OUTDIR, "figures")
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, name)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(base + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print(f"           saved {base}.pdf / .png / .tiff")
    plt.show()
    return fig


if __name__ == "__main__":
    run()
