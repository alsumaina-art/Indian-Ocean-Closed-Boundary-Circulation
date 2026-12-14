#!/usr/bin/env python3
"""
budget_closure_final.py  -  final closed-region budget closure (Indian Ocean, ECCO V4r4 LLC90)
==============================================================================================
Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

The IMOC and heat transport (psi_IO, H_c, E-P-R, TFLUX) are NOT recomputed: they are read
from closed_budget.nc (ecco_closed_budget.py). This script adds only what the closure needs:

  VOLUME (IMOC)  [Sv]   residual_V = psi_IO(y0,0) + (E - P - R)
                        no SSH storage term (VOLUME_WITH_SSH = False); set True to add dV/dt
  HEAT           [PW]   residual_H = H_c(y0,0) + TFLUX - dOHC/dt   (+ G_geo if USE_GEOTHERMAL)
                        dOHC/dt : heat-content storage from THETA snapshots at month starts,
                                C = rho0 cp sum_Omega s* theta rA drF hFacC, s* = 1 + eta/Depth
                                (ETAN is used only for the z* cell thickness s*)
                        G_geo : geothermal heating, sum_Omega geothermalFlux * rA
  The volume residual is 0 when the budget closes. Without geothermal heating the heat residual
  equals -G (about 0.004 PW at 35S, 0 at 25N). Mean residuals are printed on the figures.

Run in a notebook cell:
  exec(open("/home/phd/Downloads/budget_closure_final.py").read())
  R = run()                 # storage cached after the first run (rebuild=True to recompute)
  fig_volume(R); fig_heat_3panel(R)
"""
import glob
import os
import re
import time as _time

import numpy as np

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
ROOT = "/home/phd/Downloads/ECCO_V4r4_PODAAC"
OUT = "/home/phd/Downloads/closed_budget_out"
FIG_DIR = os.path.join(OUT, "figures")
GRID_GLOB = f"{ROOT}/ECCO_L4_GEOMETRY_LLC0090GRID_V4R4/*.nc"
ETAN_SNAP_GLOB = f"{ROOT}/ECCO_L4_SSH_LLC0090GRID_SNAPSHOT_V4R4/*.nc"
THETA_SNAP_GLOB = f"{ROOT}/ECCO_L4_TEMP_SALINITY_LLC0090GRID_SNAPSHOT_V4R4/*.nc"
GEO_FILE = f"{ROOT}/geothermalFlux.bin"
USE_GEOTHERMAL = True                                  # True: heat budget = H_c + TFLUX + G - dOHC/dt (exact ECCO)
CACHE = os.path.join(OUT, "closure_final_cache.npz")
OLD_CACHE = os.path.join(OUT, "closure_cache.npz")    # dOHC/dt from ecco_budget_closure_fast, reused
VOLUME_WITH_SSH = False                                # IMOC closure without the SSH storage term
N_WORKERS = 4
RHO0, CP = 1029.0, 3994.0
RCP = RHO0 * CP
_G = {}
_T0 = [None]


def step(msg):
    print(f"\n[{(_time.time() - _T0[0]) / 60:5.1f} min] === {msg}", flush=True)


def info(msg):
    print(f"           {msg}", flush=True)


def lat_label(v):
    return "EQ" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


# =============================================================================
# 1. FILES AND READING
# =============================================================================
_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def month_start_files(pattern):
    """{datetime64[D]: path} for snapshot files dated on day 01 (chosen from the file name)."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = _DATE.search(os.path.basename(f))
        if m and m.group(3) == "01":
            out.setdefault(np.datetime64(f"{m.group(1)}-{m.group(2)}-01"), f)
    return out


def _read(path, var):
    """One variable as (k, n) or (n,), in (k, tile, j, i) order."""
    try:
        import netCDF4
        with netCDF4.Dataset(path) as nc:
            v = nc.variables[var]
            v.set_auto_mask(False)
            dims = list(v.dimensions)
            a = np.asarray(v[tuple(0 if d == "time" else slice(None) for d in dims)], "f8")
            fill = getattr(v, "_FillValue", None)
            dims = [d for d in dims if d != "time"]
    except ImportError:
        import xarray as xr
        with xr.open_dataset(path) as ds:
            da = ds[var].isel(time=0)
            a, dims, fill = da.values.astype("f8"), list(da.dims), None
    order = [d for d in ("k",) if d in dims] + ["tile", "j", "i"]
    a = np.transpose(a, [dims.index(d) for d in order])
    if fill is not None:
        a[a == fill] = 0.0
    a = np.nan_to_num(a)
    return a.reshape(a.shape[0], -1) if a.ndim == 4 else a.ravel()


def _heat_task(paths):
    """Heat content of each region [J] from one ETAN + THETA snapshot pair."""
    p_eta, p_th = paths
    eta = _read(p_eta, "ETAN")[_G["cols"]]
    th = _read(p_th, "THETA")[:, _G["cols"]]
    col = (th * _G["hdz"]).sum(0)                                       # sum theta hFacC drF
    return RCP * (_G["W"] @ (col * (1.0 + eta * _G["inv_depth"])))


def _volume_task(path):
    return _G["W"] @ _read(path, "ETAN")[_G["cols"]]                   # [m3]


def _map(func, items, label):
    t0, n = _time.time(), len(items)
    out = [None] * n

    def bar(d):
        f = d / max(n, 1)
        el = _time.time() - t0
        print(f"\r           [{'#' * int(30 * f):<30s}] {100 * f:5.1f}%  {label} "
              f"({el / 60:.1f} min, ~{(el / f - el) / 60 if f else 0:.1f} min left)   ", end="", flush=True)
    bar(0)
    try:
        if N_WORKERS <= 1:
            raise RuntimeError
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(N_WORKERS, mp_context=mp.get_context("fork")) as ex:
            fut = {ex.submit(func, it): i for i, it in enumerate(items)}
            for d, f in enumerate(as_completed(fut), 1):
                out[fut[f]] = f.result()
                bar(d)
    except Exception:
        for i, it in enumerate(items):
            out[i] = func(it)
            bar(i + 1)
    print()
    return np.array(out)


def read_llc90_bin(path):
    """MITgcm compact LLC90 binary (big-endian float32, 13*90*90) -> (13, 90, 90) tiles."""
    try:
        import ecco_v4_py as ecco
        return np.squeeze(ecco.read_llc_to_tiles(os.path.dirname(path), os.path.basename(path),
                                                 llc=90, nk=1, less_output=True))
    except ImportError:
        n = 90
        c = np.fromfile(path, ">f4").reshape(13 * n, n)
        t = np.zeros((13, n, n))
        for f, r0 in enumerate((0, 3 * n)):                          # faces 1, 2 -> tiles 0-5
            for m in range(3):
                t[3 * f + m] = c[r0 + m * n:r0 + (m + 1) * n]
        t[6] = c[6 * n:7 * n]                                         # face 3 -> tile 6
        for f, r0 in enumerate((7 * n, 10 * n)):                      # faces 4, 5 -> tiles 7-12
            blk = c[r0:r0 + 3 * n].reshape(n, 3 * n)
            for m in range(3):
                t[7 + 3 * f + m] = blk[:, m * n:(m + 1) * n]
        return t


def wmean(x, w):
    ok = np.isfinite(x)
    ww = np.where(ok, w, 0.0)
    return (np.where(ok, x, 0.0) * ww).sum(-1) / ww.sum(-1)


# =============================================================================
# 2. DRIVER
# =============================================================================
def run(rebuild=False):
    import xarray as xr
    _T0[0] = _time.time()

    step("STEP 1/5  IMOC and heat transport from closed_budget.nc (not recomputed)")
    with xr.open_dataset(os.path.join(OUT, "closed_budget.nc")) as ds:
        bud = ds.load()
    lats, tm = bud.lat.values.astype(float), bud.time.values
    psi0 = bud.psi_IO.isel(k=0).values                 # Sv, + = net outflow
    epr = -bud.fw_in.values                            # Sv, E - P - R
    Hc0 = bud.H_c.isel(k=0).values                     # PW, + = into region
    tflux = bud.q_surf.values                          # PW, + = into ocean
    nl = lats.size
    ym = tm.astype("datetime64[M]")
    starts = ym.astype("datetime64[D]")
    ends = (ym + np.timedelta64(1, "M")).astype("datetime64[D]")
    dt = ((ends - starts) / np.timedelta64(1, "s")).astype(float)
    info(f"{nl} regions ({lat_label(lats[0])} ... {lat_label(lats[-1])}), {tm.size} months "
         f"({str(ym[0])} ... {str(ym[-1])})")

    step("STEP 2/5  Grid and region masks")
    F = dict(np.load(os.path.join(OUT, "boundary_faces.npz")))
    with xr.open_dataset(sorted(glob.glob(GRID_GLOB))[0]) as ds:
        grid = ds.load()
    nk = grid.sizes["k"]
    inside = F["inside"].reshape(nl, -1)
    cols = np.flatnonzero(inside.any(0))
    rA = grid.rA.transpose("tile", "j", "i").values.ravel()[cols]
    depth = grid.Depth.transpose("tile", "j", "i").values.ravel()[cols]
    hfac = grid.hFacC.transpose("k", "tile", "j", "i").values.reshape(nk, -1)[:, cols]
    wet = (depth > 0).astype("f8")
    _G.update(cols=cols, W=(inside[:, cols] * rA[None] * wet[None]).astype("f8"),
              hdz=hfac * grid.drF.values[:, None],
              inv_depth=np.where(depth > 0, 1.0 / np.where(depth > 0, depth, 1.0), 0.0))
    area = _G["W"].sum(1)
    info(f"{cols.size} ocean columns; region area {area.min() / 1e12:.1f} ... {area.max() / 1e12:.1f} x 10^6 km2")

    C = {}
    if not rebuild and os.path.exists(CACHE):
        C = dict(np.load(CACHE))
        info(f"cache: {CACHE} ({', '.join(C)})")
    elif not rebuild and os.path.exists(OLD_CACHE):
        old = dict(np.load(OLD_CACHE, allow_pickle=True))
        if "dCdt" in old and str(old.get("_heat_method", "")) == "snapshot" and old["dCdt"].shape == (nl, tm.size):
            C["dCdt"] = old["dCdt"]
            if "dVdt" in old:
                C["dVdt"] = old["dVdt"]
            info(f"storage reused from {OLD_CACHE} (snapshot method)")

    step("STEP 3/5  Heat storage dOHC/dt from THETA + ETAN snapshots at month starts")
    if "dCdt" not in C:
        e_s, t_s = month_start_files(ETAN_SNAP_GLOB), month_start_files(THETA_SNAP_GLOB)
        both = {t: (e_s[t], t_s[t]) for t in set(e_s) & set(t_s)}
        ok = np.array([(a in both) and (b in both) for a, b in zip(starts, ends)])
        info(f"{len(both)} month-start snapshot pairs; {ok.sum()} of {tm.size} months bracketed")
        if not ok.any():
            raise FileNotFoundError(f"no month-start THETA/ETAN snapshots in {THETA_SNAP_GLOB}")
        t_use = sorted({*starts[ok], *ends[ok]})
        X = _map(_heat_task, [both[t] for t in t_use], "THETA") * 1e-15         # 10^15 J
        pos = {t: i for i, t in enumerate(t_use)}
        C["dCdt"] = np.full((nl, tm.size), np.nan)
        for m in np.flatnonzero(ok):
            C["dCdt"][:, m] = (X[pos[ends[m]]] - X[pos[starts[m]]]) / dt[m]       # PW
        np.savez(CACHE, **C)
    else:
        info("from cache")
    if VOLUME_WITH_SSH and "dVdt" not in C:
        e_s = month_start_files(ETAN_SNAP_GLOB)
        ok = np.array([(a in e_s) and (b in e_s) for a, b in zip(starts, ends)])
        t_use = sorted({*starts[ok], *ends[ok]})
        X = _map(_volume_task, [e_s[t] for t in t_use], "ETAN") / 1e6
        pos = {t: i for i, t in enumerate(t_use)}
        C["dVdt"] = np.full((nl, tm.size), np.nan)
        for m in np.flatnonzero(ok):
            C["dVdt"][:, m] = (X[pos[ends[m]]] - X[pos[starts[m]]]) / dt[m]
        np.savez(CACHE, **C)
    miss = ym[~np.isfinite(C["dCdt"][0])]
    if miss.size:
        info(f"months without snapshots at both ends (left out of the heat closure): "
             + ", ".join(str(m) for m in miss))

    step("STEP 4/5  Geothermal heating G = sum geothermalFlux * rA")
    if not USE_GEOTHERMAL:
        geo = np.zeros(nl)
        info("not included (USE_GEOTHERMAL = False): residual = H_c + TFLUX - dOHC/dt")
    elif os.path.exists(GEO_FILE) and os.path.getsize(GEO_FILE) == 13 * 90 * 90 * 4:
        g = read_llc90_bin(GEO_FILE).ravel()[cols]
        geo = _G["W"] @ np.nan_to_num(g) * 1e-15                         # PW
        info(f"mean geothermal flux {np.nansum(g * rA * wet) / np.sum(rA * wet) * 1e3:.1f} mW/m2 "
             f"over the domain columns; G = {geo[0]:.5f} PW ({lat_label(lats[0])}) ... "
             f"{geo[-1]:.5f} PW ({lat_label(lats[-1])})")
    else:
        geo = np.zeros(nl)
        info(f"!! {GEO_FILE} not found or wrong size: G = 0")

    step("STEP 5/5  Closure")
    hm = np.isfinite(C["dCdt"])
    G = np.repeat(geo[:, None], tm.size, 1)
    R = dict(lats=lats, time=tm, dt=dt, psi0=psi0, epr=epr,
             vol_res=psi0 + epr, Hc0=np.where(hm, Hc0, np.nan), tflux=np.where(hm, tflux, np.nan),
             dCdt=C["dCdt"], G=np.where(hm, G, np.nan))
    if VOLUME_WITH_SSH:
        vm = np.isfinite(C["dVdt"])
        R["dVdt"] = C["dVdt"]
        R["vol_res"] = np.where(vm, psi0 + epr + C["dVdt"], np.nan)
    R["heat_res"] = R["Hc0"] + R["tflux"] + R["G"] - R["dCdt"]
    R["heat_res_noG"] = R["Hc0"] + R["tflux"] - R["dCdt"]

    v = {k: wmean(R[k], dt) for k in ("psi0", "epr", "vol_res", "Hc0", "tflux", "dCdt", "G",
                                       "heat_res", "heat_res_noG")}
    R["mean"] = v
    nv, nh = int(np.isfinite(R["vol_res"][0]).sum()), int(hm[0].sum())
    print(f"\n  VOLUME (IMOC) [Sv], {nv} months:  residual = psi(0) + (E-P-R)"
          + (" + dV/dt" if VOLUME_WITH_SSH else ""))
    print("   lat |   psi(0)    E-P-R | residual")
    for i, y in enumerate(lats):
        print(f"  {lat_label(y):>4s} | {v['psi0'][i]:+8.4f} {v['epr'][i]:+8.4f} | {v['vol_res'][i]:+.5f}")
    print(f"\n  HEAT [PW], {nh} months:  residual = H_c(0) + TFLUX + G - dOHC/dt")
    print("   lat |   H_c(0)    TFLUX       G    dOHC/dt | residual | without G")
    for i, y in enumerate(lats):
        print(f"  {lat_label(y):>4s} | {v['Hc0'][i]:+8.4f} {v['tflux'][i]:+8.4f} {v['G'][i]:+7.5f} "
              f"{v['dCdt'][i]:+8.4f} | {v['heat_res'][i]:+.5f} | {v['heat_res_noG'][i]:+.5f}")

    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame({"lat": lats, "n_months_volume": nv, "psi0_Sv": v["psi0"], "EPR_Sv": v["epr"],
                  "vol_residual_Sv": v["vol_res"], "n_months_heat": nh, "Hc0_PW": v["Hc0"],
                  "TFLUX_PW": v["tflux"], "G_geo_PW": v["G"], "dOHCdt_PW": v["dCdt"],
                  "heat_residual_PW": v["heat_res"], "heat_residual_noG_PW": v["heat_res_noG"]}
                 ).to_csv(os.path.join(OUT, "budget_closure_final.csv"), index=False, float_format="%.6f")
    d2 = ("lat", "time")
    keys = ["psi0", "epr", "vol_res", "Hc0", "tflux", "dCdt", "G", "heat_res"] + (["dVdt"] if VOLUME_WITH_SSH else [])
    xr.Dataset({k: (d2, R[k]) for k in keys} | {"month_seconds": ("time", dt)},
               coords={"lat": lats, "time": tm},
               attrs={"units": "volume Sv, heat PW", "author": "Alsumaina K N",
                      "volume_residual": "psi0 + EPR" + (" + dVdt" if VOLUME_WITH_SSH else ""),
                      "heat_residual": "Hc0 + TFLUX + G - dCdt"}
               ).to_netcdf(os.path.join(OUT, "budget_closure_final.nc"))
    info(f"saved budget_closure_final.csv / .nc in {OUT}")
    print(f"\nTotal {(_time.time() - _T0[0]) / 60:.1f} min")
    return R


# =============================================================================
# 3. FIGURES
# =============================================================================
def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11, "font.weight": "bold", "axes.labelweight": "bold",
        "axes.titleweight": "bold", "axes.linewidth": 1.6, "mathtext.default": "bf",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})


def _sd(x, R, annual):
    """s.d. of monthly values, or of annual means when annual=True."""
    if not annual:
        return np.nanstd(x, axis=1)
    yr = R["time"].astype("datetime64[Y]")
    ann = np.stack([wmean(x[:, yr == y], R["dt"][yr == y]) for y in np.unique(yr)], 1)
    return np.nanstd(ann, axis=1)


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    b = os.path.join(FIG_DIR, name)
    fig.savefig(b + ".pdf", bbox_inches="tight")
    fig.savefig(b + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(b + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print(f"saved {b}.pdf / .png / .tiff")


def _residual_row(ax, x, r, color, fmt, title, y=0.905):
    """Mean values printed above each latitude, inside the axes."""
    ax.text(0.005, y + 0.06, title, transform=ax.transAxes, ha="left", va="center",
            fontsize=10, color=color)
    for xi, val in zip(x, r):
        ax.text(xi, y, fmt.format(val), ha="center", va="center", fontsize=9.5, color=color,
                rotation=0, transform=ax.get_xaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color, lw=0.8, alpha=0.95), zorder=8)


def fig_volume(R, band=0.1, name="Fig_IMOC_volume_closure_final"):
    import matplotlib.pyplot as plt
    _style()
    lats, x, v = R["lats"], np.arange(R["lats"].size), R["mean"]
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.axhspan(-band, band, color="#B8DDA0", alpha=0.55, lw=0, label=f"±{band:g} Sv", zorder=0)
    ax.axhline(0, color="0.3", lw=1.1, zorder=1)
    kw = dict(mew=2.2, ms=10, lw=2.6, capsize=5, elinewidth=1.8, capthick=1.8, mfc="white", zorder=4)
    ax.errorbar(x, v["epr"], yerr=_sd(R["epr"], R, False), fmt="s-", color="#111111", ecolor="#4D4D4D",
                mec="#111111", label="E − P − R (oceFWflx)", **kw)
    ax.errorbar(x, v["psi0"], yerr=_sd(R["psi0"], R, False), fmt="o-", color="#8B0000", ecolor="#8B0000",
                mec="#8B0000", label="Closed-boundary surface value, ψ(0)", **kw)
    lab = "Residual, ψ(0) + (E − P − R)"
    if VOLUME_WITH_SSH:
        ax.errorbar(x, wmean(R["dVdt"], R["dt"]), yerr=_sd(R["dVdt"], R, False), fmt="^-",
                    color="#2166AC", ecolor="#2166AC", mec="#2166AC", label="Storage, dV/dt (ETAN)", **kw)
        lab += " + dV/dt"
    ax.plot(x, v["vol_res"], "D--", color="#D95F02", ms=9, lw=2.4, label=lab, zorder=6)
    _residual_row(ax, x, v["vol_res"], "#D95F02", "{:+.4f}", "Mean residual (Sv)")
    ax.set_xticks(x)
    ax.set_xticklabels([lat_label(y) for y in lats])
    ax.set_xlim(-0.5, lats.size - 0.5)
    ax.set_ylim(-1.1, 1.25)
    ax.tick_params(direction="in", top=True, right=True, length=5, width=1.4)
    ax.set_xlabel("Latitude of southern boundary", fontsize=13)
    ax.set_ylabel("Transport (Sv)", fontsize=13)
    ax.grid(ls=":", color="0.6", lw=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=10.5,
              frameon=True, edgecolor="0.2", framealpha=1)
    fig.tight_layout()
    _save(fig, name)
    plt.show()
    return fig


def fig_heat(R, band=0.05, name="Fig_heat_closure_final", show_noG=True):
    import matplotlib.pyplot as plt
    _style()
    lats, v = R["lats"], R["mean"]
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.axhspan(-band, band, color="#A6D9A6", alpha=0.35, lw=1.5, ec="#8FCB8F",
               label=f"Tolerance ±{band:g} PW", zorder=0)
    ax.axhline(0, color="0.3", lw=1.2, ls="--", zorder=1)
    kw = dict(ms=9, lw=3, capsize=6, elinewidth=2, capthick=2, zorder=4)
    ax.errorbar(lats, v["tflux"], yerr=_sd(R["tflux"], R, True), fmt="o-", color="black",
                ecolor="0.5", label="Surface heat flux (TFLUX)", **kw)
    ax.errorbar(lats, v["Hc0"], yerr=_sd(R["Hc0"], R, True), fmt="s-", color="#8B0000",
                ecolor="#D99A9A", label="H$_c$(y$_0$, 0) (closed-boundary heat transport)", **kw)
    ax.errorbar(lats, v["dCdt"], yerr=_sd(R["dCdt"], R, True), fmt="^-", color="#2166AC",
                ecolor="#92C5DE", label="Storage, dOHC/dt (THETA snapshots)", **kw)
    ax.plot(lats, v["G"], "v-", color="#6A3D9A", ms=8, lw=2.4, zorder=5,
            label="Geothermal heating, G")
    if show_noG:
        ax.plot(lats, v["heat_res_noG"], "D:", color="0.55", ms=6, lw=1.8, zorder=5,
                label="Residual without G, H$_c$ + TFLUX − dOHC/dt")
    ax.plot(lats, v["heat_res"], "D-", color="#FF8C00", ms=9, lw=3, zorder=6,
            label="Residual, H$_c$(y$_0$, 0) + TFLUX + G − dOHC/dt")
    _residual_row(ax, lats, v["heat_res"], "#D35400", "{:+.5f}", "Mean residual (PW)", y=0.905)
    _residual_row(ax, lats, v["G"], "#6A3D9A", "{:.5f}", "Geothermal heating G (PW)", y=0.79)
    ax.set_xticks(np.arange(-30, lats.max() + 1, 10))
    ax.set_xticklabels([lat_label(y) for y in np.arange(-30, lats.max() + 1, 10)])
    ax.set_xticks(lats, minor=True)
    ax.set_xlim(lats.min() - 2.5, lats.max() + 2.5)
    lo = min(np.nanmin(v["Hc0"]), np.nanmin(v["tflux"]), -0.2) - 0.15
    hi = max(np.nanmax(v["Hc0"]), np.nanmax(v["tflux"]), 0.2) + 0.55
    ax.set_ylim(lo, hi)
    ax.tick_params(direction="in", which="both", top=True, right=True, length=6, width=1.5, labelsize=13)
    ax.set_xlabel("Latitude of southern boundary", fontsize=15)
    ax.set_ylabel("Heat transport (PW)", fontsize=15)
    ax.grid(ls=":", color="0.75", lw=1.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=11,
              frameon=True, framealpha=1, edgecolor="0.4")
    fig.tight_layout()
    _save(fig, name)
    plt.show()
    return fig


def fig_heat_clean(R, name="Fig_heat_budget_closure_clean"):
    """Two panels: (a) the large terms; (b) geothermal heating and the residual, in TW,
    with the mean residual printed above each latitude."""
    import matplotlib.pyplot as plt
    _style()
    lats, v = R["lats"], R["mean"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(180 / 25.4, 150 / 25.4), sharex=True,
                               gridspec_kw=dict(height_ratios=[2.1, 1], hspace=0.07))
    kw = dict(ms=6.5, lw=2.2, capsize=3.5, elinewidth=1.4, capthick=1.4, mew=1.6, zorder=4)
    a.axhline(0, color="0.25", lw=1.0, zorder=1)
    a.errorbar(lats, v["tflux"], yerr=_sd(R["tflux"], R, True), fmt="o-", color="#111111",
               ecolor="0.55", mfc="white", label="Surface heat flux, TFLUX", **kw)
    a.errorbar(lats, v["Hc0"], yerr=_sd(R["Hc0"], R, True), fmt="s-", color="#8B0000",
               ecolor="#D99A9A", mfc="white", label="Lateral heat transport, H$_c$(y$_0$, 0)", **kw)
    a.errorbar(lats, v["dCdt"], yerr=_sd(R["dCdt"], R, True), fmt="^-", color="#1F4E9A",
               ecolor="#92C5DE", mfc="white", label="Heat storage, dOHC/dt", **kw)
    a.plot(lats, v["heat_res"], "D-", color="#E66100", ms=6, lw=2.4, zorder=6,
           label="Residual, H$_c$ + TFLUX + G − dOHC/dt")
    a.set_ylabel("Heat transport (PW)", fontsize=11)
    a.legend(loc="lower left", fontsize=8.6, ncol=2, frameon=False, handlelength=2.4,
             columnspacing=1.2, borderaxespad=0.3)
    lo = min(np.nanmin(v["Hc0"]), np.nanmin(v["tflux"]), -0.2)
    hi = max(np.nanmax(v["Hc0"]), np.nanmax(v["tflux"]), 0.2)
    a.set_ylim(lo - 0.32 * (hi - lo), hi + 0.12 * (hi - lo))

    tw = 1e3                                                # PW -> TW
    w = 2.0
    b.axhline(0, color="0.25", lw=1.0, zorder=1)
    b.bar(lats, v["G"] * tw, width=w, color="#CDB8E0", ec="#5E3C99", lw=1.2, zorder=2,
          label="Geothermal heating, G")
    b.plot(lats, v["heat_res_noG"] * tw, "o", color="0.45", mfc="white", mew=1.6, ms=6, zorder=4,
           label="Residual without G")
    b.plot(lats, v["heat_res"] * tw, "D", color="#E66100", ms=6.5, zorder=5,
           label="Residual with G (means printed at top)")
    top = max(np.nanmax(np.abs(v["G"])), np.nanmax(np.abs(v["heat_res_noG"]))) * tw
    top = max(top, 0.5)
    b.set_ylim(-1.3 * top, 2.5 * top)
    for x, r in zip(lats, v["heat_res"] * tw):
        b.text(x, 0.9, f"{r:+.3f}", ha="center", va="center", fontsize=7.8, color="#C04F00",
               transform=b.get_xaxis_transform(),
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=7)
    for ax, t in ((a, "(a)"), (b, "(b)")):
        ax.text(-0.115, 1.0, t, transform=ax.transAxes, fontsize=12, va="top", ha="left")
    b.set_ylabel("TW (10$^{-3}$ PW)", fontsize=11)
    b.legend(loc="upper right", bbox_to_anchor=(1.0, 0.84), fontsize=8.2, frameon=False,
             handletextpad=0.5, labelspacing=0.35)
    b.set_xticks(lats)
    b.set_xticklabels([lat_label(y) for y in lats], fontsize=9.5)
    b.set_xlim(lats.min() - 2.6, lats.max() + 2.6)
    b.set_xlabel("Latitude of southern boundary, y$_0$", fontsize=11)
    for ax in (a, b):
        ax.tick_params(direction="in", which="both", top=True, right=True, length=4, width=1.2,
                       labelsize=9.5)
        ax.grid(ls=":", color="0.8", lw=0.8)
    _save(fig, name)
    plt.show()
    return fig


def _label_points(ax, x, y, fmt, color, above=True, fs=6.6, off=7, at=None):
    """Print each value y next to its marker (rotated, above or below); at = other y position."""
    at = y if at is None else at
    for xi, yi, ai in zip(x, y, at):
        if np.isfinite(yi):
            ax.annotate(fmt.format(yi + 0.0 if abs(yi) >= 5e-5 else 0.0), (xi, ai), xytext=(0, off if above else -off),
                        textcoords="offset points", ha="center", va="bottom" if above else "top",
                        rotation=90, fontsize=fs, color=color, zorder=9)


def _pad(ax, lo, hi, below=0.35, above=0.35):
    r = max(hi - lo, 1e-12)
    ax.set_ylim(lo - below * r, hi + above * r)


def fig_heat_4panel(R, name="Fig_heat_budget_4panel"):
    """(a) H_c(y0,0) and TFLUX; (b) dOHC/dt; (c) geothermal G; (d) closure: H_c + TFLUX + G vs
    dOHC/dt and the residual. All panels in PW, values printed in every panel."""
    import matplotlib.pyplot as plt
    _style()
    lats, v, tw = R["lats"], R["mean"], 1.0
    fig, axs = plt.subplots(2, 2, figsize=(180 / 25.4, 150 / 25.4), sharex=True)
    (a, b), (c, d) = axs
    kw = dict(ms=5.5, lw=2.0, capsize=2.5, elinewidth=1.1, capthick=1.1, mew=1.5, mfc="white", zorder=4)

    # (a) lateral and surface heat transport
    a.errorbar(lats, v["tflux"], yerr=_sd(R["tflux"], R, True), fmt="o-", color="#111111",
               ecolor="0.6", label="Q$_s$ (TFLUX, surface)", **kw)
    a.errorbar(lats, v["Hc0"], yerr=_sd(R["Hc0"], R, True), fmt="s-", color="#8B0000",
               ecolor="#D99A9A", label="H$_c$(y$_0$, 0) (lateral)", **kw)
    st, sh = _sd(R["tflux"], R, True), _sd(R["Hc0"], R, True)
    _label_points(a, lats, v["tflux"], "{:+.3f}", "#111111", above=True, off=3, at=v["tflux"] + st)
    _label_points(a, lats, v["Hc0"], "{:+.3f}", "#8B0000", above=False, off=3, at=v["Hc0"] - sh)
    lo = min(np.nanmin(v["Hc0"] - sh), 0)
    hi = max(np.nanmax(v["tflux"] + st), 0)
    _pad(a, lo, hi, 0.45, 0.42)
    a.set_ylabel("PW")
    a.legend(loc="lower right", fontsize=7.6, frameon=False, handlelength=2)

    # (b) storage
    sb = _sd(R["dCdt"], R, True) * tw
    b.errorbar(lats, v["dCdt"] * tw, yerr=sb, fmt="^-", color="#1F4E9A", ecolor="#92C5DE",
               label="dOHC/dt (heat storage)", **kw)
    _label_points(b, lats, v["dCdt"] * tw, "{:+.4f}", "#1F4E9A", above=True, off=3,
                  at=v["dCdt"] * tw + sb)
    _pad(b, np.nanmin(v["dCdt"] * tw - sb), np.nanmax(v["dCdt"] * tw + sb), 0.15, 0.55)
    b.set_ylabel("PW")
    b.legend(loc="lower left", fontsize=7.6, frameon=False, handlelength=2)

    # (c) geothermal heating
    c.bar(lats, v["G"] * tw, width=2.2, color="#CDB8E0", ec="#5E3C99", lw=1.2, zorder=3,
          label="Q$_G$ (geothermal heating)")
    _label_points(c, lats, v["G"] * tw, "{:.4f}", "#5E3C99", above=True, off=5)
    c.set_ylim(0, max(np.nanmax(v["G"]), 1e-4) * 1.55)
    c.set_ylabel("PW")
    c.legend(loc="upper right", fontsize=7.6, frameon=False)

    # (d) closure
    d.plot(lats, v["heat_res"] * tw, "D-", color="#E66100", ms=5.5, lw=2.2, zorder=6,
           label="Residual = H$_c$ + Q$_s$ + Q$_G$ − dOHC/dt")
    lim = max(0.005, 1.2 * np.nanmax(np.abs(v["heat_res"] * tw)))
    d.set_ylim(-lim, lim)
    for x, r in zip(lats, v["heat_res"] * tw):
        d.text(x, 0.885, f"{round(r / tw, 3) + 0.0:.3f}", transform=d.get_xaxis_transform(), ha="center", va="center",
               rotation=90, fontsize=6.6, color="#C04F00", zorder=9)
    d.set_ylabel("PW")
    d.legend(loc="lower left", fontsize=7.2, frameon=False, handlelength=2)

    titles = ["(a) Lateral and surface heat transport", "(b) Heat storage, dOHC/dt",
              "(c) Geothermal heating", "(d) Closure (residual, PW)"]
    for ax, t in zip(axs.flat, titles):
        ax.set_title(t, loc="left", fontsize=9.5, pad=4)
        ax.axhline(0, color="0.3", lw=0.9, zorder=1)
        ax.tick_params(direction="in", which="both", top=True, right=True, length=3.5, width=1.1,
                       labelsize=8)
        ax.grid(ls=":", color="0.82", lw=0.7)
        ax.set_xticks(lats[::2])
        ax.set_xticks(lats, minor=True)
        ax.set_xticklabels([lat_label(y) for y in lats[::2]])
        ax.set_xlim(lats.min() - 3, lats.max() + 3)
    for ax in (b, c, d):
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    for ax in (c, d):
        ax.set_xlabel("Latitude", fontsize=9.5)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    _save(fig, name)
    plt.show()
    return fig


def fig_heat_3panel(R, name="Fig_heat_budget_3panel", dec=4):
    """(a) H_c(y0,0) and TFLUX; (b) dOHC/dt; (c) closure residual H_c + TFLUX - dOHC/dt
    (+ G if USE_GEOTHERMAL). All in PW; values printed in every panel."""
    import matplotlib.pyplot as plt
    _style()
    lats = R["lats"]
    # residual recomputed here from the terms, so an R made earlier (e.g. with G) gives the same plot
    res = R["Hc0"] + R["tflux"] - R["dCdt"]
    if USE_GEOTHERMAL and "G" in R:
        res = res + R["G"]
    v = {k: wmean(R[k], R["dt"]) for k in ("Hc0", "tflux", "dCdt")}
    v["heat_res"] = wmean(res, R["dt"])
    print("heat residual (PW):", " ".join(f"{lat_label(y)} {r:+.4f}" for y, r in zip(lats, v["heat_res"])))
    fig = plt.figure(figsize=(180 / 25.4, 150 / 25.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.32, wspace=0.28)
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])
    kw = dict(ms=5.5, lw=2.0, capsize=2.5, elinewidth=1.1, capthick=1.1, mew=1.5, mfc="white", zorder=4)

    # (a) lateral and surface heat transport
    sa_t, sa_h = _sd(R["tflux"], R, True), _sd(R["Hc0"], R, True)
    a.errorbar(lats, v["tflux"], yerr=sa_t, fmt="o-", color="#111111", ecolor="0.6",
               label="TFLUX (surface)", **kw)
    a.errorbar(lats, v["Hc0"], yerr=sa_h, fmt="s-", color="#8B0000", ecolor="#D99A9A",
               label="H$_c$(y$_0$, 0) (lateral)", **kw)
    _label_points(a, lats, v["tflux"], "{:+.3f}", "#111111", above=True, off=4, at=v["tflux"] + sa_t,
                  fs=7)
    _label_points(a, lats, v["Hc0"], "{:+.3f}", "#8B0000", above=False, off=4, at=v["Hc0"] - sa_h,
                  fs=7)
    _pad(a, min(np.nanmin(v["Hc0"] - sa_h), 0), max(np.nanmax(v["tflux"] + sa_t), 0), 0.38, 0.38)
    a.set_ylabel("PW")
    a.legend(loc="lower left", fontsize=8, frameon=False, handlelength=2)

    # (b) storage
    sb = _sd(R["dCdt"], R, True)
    b.errorbar(lats, v["dCdt"], yerr=sb, fmt="^-", color="#1F4E9A", ecolor="#92C5DE",
               label="dOHC/dt (heat storage)", **kw)
    _label_points(b, lats, v["dCdt"], "{:+.4f}", "#1F4E9A", above=True, off=3, at=v["dCdt"] + sb)
    _pad(b, np.nanmin(v["dCdt"] - sb), np.nanmax(v["dCdt"] + sb), 0.15, 0.55)
    b.set_ylabel("PW")
    b.legend(loc="lower left", fontsize=7.6, frameon=False, handlelength=2)

    # (c) closure residual
    lab = "Residual = H$_c$ + TFLUX" + (" + G" if USE_GEOTHERMAL else "") + " − dOHC/dt"
    c.plot(lats, v["heat_res"], "D-", color="#E66100", ms=5.5, lw=2.2, zorder=6, label=lab)
    lim = max(0.005, 2.2 * np.nanmax(np.abs(v["heat_res"])))
    c.set_ylim(-lim, lim)
    from matplotlib.ticker import MaxNLocator
    c.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5], symmetric=True))
    for x, r in zip(lats, v["heat_res"]):
        c.text(x, 0.885, f"{round(r, dec) + 0.0:+.{dec}f}", transform=c.get_xaxis_transform(),
               ha="center", va="center", rotation=90, fontsize=6.6, color="#C04F00", zorder=9)
    c.set_ylabel("PW")
    c.legend(loc="lower left", fontsize=7.2, frameon=False, handlelength=2)

    titles = {a: "(a) Lateral and surface heat transport", b: "(b) Heat storage, dOHC/dt",
              c: "(c) Closure (residual, PW)"}
    for ax, t in titles.items():
        ax.set_title(t, loc="left", fontsize=9.5, pad=4)
        ax.axhline(0, color="0.3", lw=0.9, zorder=1)
        ax.tick_params(direction="in", which="both", top=True, right=True, length=3.5, width=1.1,
                       labelsize=8)
        ax.grid(ls=":", color="0.82", lw=0.7)
        step_ = 1 if ax is a else 2
        ax.set_xticks(lats[::step_])
        ax.set_xticks(lats, minor=True)
        ax.set_xticklabels([lat_label(y) for y in lats[::step_]])
        ax.set_xlim(lats.min() - 3, lats.max() + 3)
        ax.set_xlabel("Latitude", fontsize=9.5)
    for ax in (b, c):
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    _save(fig, name)
    plt.show()
    return fig


def fig_heat_eq18(R, name="Fig_heat_closure_eq18", show_storage=True):
    """Heat closure as in the text, Eq. (18): <H_c(y0,0)> ~ -<Q_s>.
    (a) H_c(y0,0) and Q_s = TFLUX integrated over A(y0); (b) residual of Eq. (18), H_c + Q_s,
    with the computed storage dOHC/dt for comparison (Eq. 16: H_c + Q_s = dOHC/dt). PW."""
    import matplotlib.pyplot as plt
    _style()
    lats, dt = R["lats"], R["dt"]
    res = R["Hc0"] + R["tflux"]                                   # Eq. (18) residual
    v = {k: wmean(R[k], dt) for k in ("Hc0", "tflux", "dCdt")}
    v["res"] = wmean(res, dt)
    print("Eq. (18) residual <H_c + Q_s> (PW):",
          " ".join(f"{lat_label(y)} {r:+.4f}" for y, r in zip(lats, v["res"])))
    print("storage <dOHC/dt> (PW):            ",
          " ".join(f"{lat_label(y)} {r:+.4f}" for y, r in zip(lats, v["dCdt"])))
    fig, (a, b) = plt.subplots(2, 1, figsize=(180 / 25.4, 160 / 25.4), sharex=True,
                               gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.12))
    kw = dict(ms=6, lw=2.2, capsize=3, elinewidth=1.2, capthick=1.2, mew=1.6, mfc="white", zorder=4)

    # (a) the two terms of Eq. (18)
    st, sh = _sd(R["tflux"], R, True), _sd(R["Hc0"], R, True)
    a.errorbar(lats, v["tflux"], yerr=st, fmt="o-", color="#111111", ecolor="0.6",
               label="Q$_s$ (surface heat flux, TFLUX)", **kw)
    a.errorbar(lats, v["Hc0"], yerr=sh, fmt="s-", color="#8B0000", ecolor="#D99A9A",
               label="H$_c$(y$_0$, 0) (lateral heat transport)", **kw)
    _label_points(a, lats, v["tflux"], "{:+.3f}", "#111111", above=True, off=4, at=v["tflux"] + st, fs=7.2)
    _label_points(a, lats, v["Hc0"], "{:+.3f}", "#8B0000", above=False, off=4, at=v["Hc0"] - sh, fs=7.2)
    _pad(a, min(np.nanmin(v["Hc0"] - sh), 0), max(np.nanmax(v["tflux"] + st), 0), 0.38, 0.38)
    a.set_ylabel("Heat transport (PW)")
    a.legend(loc="upper right", fontsize=8.2, frameon=False, handlelength=2)
    a.set_title("(a) Lateral and surface heat transport", loc="left", fontsize=10, pad=4)

    # (b) residual of Eq. (18)
    b.bar(lats, v["res"], width=2.6, color="#F4B183", ec="#C04F00", lw=1.2, zorder=3,
          label="Residual of Eq. (18), H$_c$ + Q$_s$")
    if show_storage:
        b.plot(lats, v["dCdt"], "^-", color="#1F4E9A", ms=6, lw=2.0, mfc="white", mew=1.6, zorder=5,
               label="Heat storage, dOHC/dt")
    lim = 1.9 * max(np.nanmax(np.abs(v["res"])), np.nanmax(np.abs(v["dCdt"])) if show_storage else 0, 1e-3)
    b.set_ylim(-lim, lim * 0.75)
    for x, r in zip(lats, v["res"]):
        b.text(x, 0.93, f"{r:+.4f}", transform=b.get_xaxis_transform(), ha="center", va="top",
               rotation=90, fontsize=7, color="#C04F00", zorder=9)
    b.set_ylabel("PW")
    b.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    b.legend(loc="lower right", fontsize=8, frameon=False, handlelength=2)
    b.set_title("(b) Closure of Eq. (18) (mean residual printed, PW)", loc="left", fontsize=10, pad=4)

    for ax in (a, b):
        ax.axhline(0, color="0.3", lw=0.9, zorder=1)
        ax.tick_params(direction="in", which="both", top=True, right=True, length=3.5, width=1.1,
                       labelsize=8.5)
        ax.grid(ls=":", color="0.82", lw=0.7)
        ax.set_xticks(lats)
        ax.set_xticklabels([lat_label(y) for y in lats])
        ax.set_xlim(lats.min() - 3, lats.max() + 3)
    b.set_xlabel("Latitude", fontsize=10)
    _save(fig, name)
    plt.show()
    return fig


if __name__ == "__main__":
    R = run()
    fig_volume(R)
    fig_heat_3panel(R)
