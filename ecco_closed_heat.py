#!/usr/bin/env python3
"""
ecco_closed_heat.py  (single-pass)
==================================
Closed-boundary heat transport into the Indian Ocean north of each latitude,
from ECCO V4r4 (native LLC90), on EXACTLY the same boundary faces as the IMOC
(ecco_closed_imoc.py), plus the closed heat budget with the surface heat flux.

Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

What it reuses from the IMOC run (results directory)
  closed_boundary_faces.npz        face indices, +1/-1 weights (+ = into region),
                                   segment labels, interior masks `inside`
  boundary_face_transports.nc      volume transports on the same faces (optional;
                                   used for transport-weighted temperatures)
So the heat boundary is identical to the volume/IMOC boundary: constant-latitude
southern sections (1-degree pieces), np.sign mask clean-up, same ITF segments.

What it computes
  heat_trsp_z(t,k)  heat transport into the region per level (PW)
                    = rho*cp*(ADVx_TH + DFxE_TH) on W faces + (ADVy_TH + DFyE_TH) on S faces
  heat_trsp(t)      full-depth total (PW)
  Hcum(t,k)         heat transport into the region BELOW the top of level k (PW);
                    Hcum(0) = heat_trsp
  q_surf(t)         surface heat flux into the ocean over the region (PW), from TFLUX
  closure           heat_trsp + q_surf = dH/dt (heat-content tendency), ~0 in the
                    26-yr mean; seasonal values are the seasonal storage change
  per segment       Section, B-C, C-D, D-E (ITF), Top/West, and transport-weighted
                    temperatures T = H / (rho cp V) of the ITF and the section

Note on reference temperature: heat transport through ONE section with a net
volume flux depends on the temperature reference (here 0 degC, as in ECCO's
ADVx_TH). Only the closed total is (almost) reference-independent: its net volume
flux is just E-P-R (~0.5 Sv -> < 0.003 PW per degC). Report ITF and section
heat transports as 'temperature transports' or use the effective temperatures.

Notebook usage
--------------
    import sys; sys.path.insert(0, "/home/phd/Downloads")
    import ecco_closed_heat as H
    hds, tflux, grid = H.load_heat()                 # lazy, opens the files
    res = H.run_heat(hds, tflux, grid)               # one pass over the heat-flux files
    H.make_figures(res)                              # journal figures

Requires: numpy, xarray, dask, matplotlib
"""
import glob
import os
import time as _time

import numpy as np
import xarray as xr

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
ROOT = "/home/phd/Downloads/ECCO_V4r4_PODAAC"
HEATFLUX_GLOB = os.path.join(ROOT, "ECCO_L4_OCEAN_3D_TEMPERATURE_FLUX_LLC0090GRID_MONTHLY_V4R4", "*.nc")
TFLUX_GLOB = os.path.join(ROOT, "ECCO_TFLUX", "*.nc")
GRID_FILE_GLOB = os.path.join(ROOT, "ECCO_L4_GEOMETRY_LLC0090GRID_V4R4", "*.nc")
IMOC_DIR = "/home/phd/Downloads/closed_imoc_out"          # IMOC results (faces)
OUTDIR = "/home/phd/Downloads/closed_heat_out"

RHO_CONST = 1029.0          # kg m-3   (ECCO rhoConst)
HEAT_CAPACITY = 3994.0      # J kg-1 K-1 (ECCO HeatCapacity_Cp)
RCP_PW = RHO_CONST * HEAT_CAPACITY * 1e-15     # degC m3 s-1 -> PW
TIME_CHUNK = 12

COMP_NAMES = ["Section", "A-B", "B-C", "C-D", "D-E", "E-F", "F-G", "Top", "West"]
EAST_NAMES = ["A-B", "B-C", "C-D", "D-E", "E-F", "F-G"]
ITF_NAMES = ("B-C", "C-D", "D-E")


# =============================================================================
# PROGRESS MESSAGES
# =============================================================================
_T_START = [None]


def step(msg):
    """Numbered step header with total elapsed time (flushes immediately)."""
    if _T_START[0] is None:
        _T_START[0] = _time.time()
    el = _time.time() - _T_START[0]
    print(f"\n[{int(el // 60):02d}:{int(el % 60):02d}] ===== {msg} =====", flush=True)


def info(msg):
    print(f"        {msg}", flush=True)


def bar(done, total, t0, label=""):
    """One-line progress bar with percent and estimated time left."""
    frac = done / max(total, 1)
    n = int(30 * frac)
    el = _time.time() - t0
    left = el / max(frac, 1e-9) - el if done else float("nan")
    print(f"\r        [{'#' * n}{'.' * (30 - n)}] {100 * frac:5.1f}%  {label}  "
          f"elapsed {el:5.0f} s, left ~{left:5.0f} s   ", end="", flush=True)
    if done >= total:
        print(flush=True)


# =============================================================================
# 1. NUMERICAL CORE (pure numpy)
# =============================================================================

def extract_faces(X, Y, idxW, idxS):
    """X: (nt,nk,tile,j,i_g), Y: (nt,nk,tile,j_g,i) -> (nt,nk,nface)."""
    return (np.nan_to_num(X[:, :, idxW[0], idxW[1], idxW[2]]),
            np.nan_to_num(Y[:, :, idxS[0], idxS[1], idxS[2]]))


def level_sum(HW, HS, wW, wS):
    """Per-level transport into the region (nt, nk) for one set of face weights."""
    return np.einsum("tkf,f->tk", HW, wW) + np.einsum("tkf,f->tk", HS, wS)


def cum_from_bottom(x):
    """Transport into the region below the top of each level (last axis = k)."""
    return np.flip(np.cumsum(np.flip(x, -1), -1), -1)


def comp_weights(F, li, names):
    """Face weights of the boundary components `names` at latitude index li."""
    ids = [COMP_NAMES.index(n) for n in names]
    return (F["wW"][li] * np.isin(F["labW"][li], ids),
            F["wS"][li] * np.isin(F["labS"][li], ids))


# =============================================================================
# 2. LOADING
# =============================================================================

def load_heat(heat_glob=HEATFLUX_GLOB, tflux_glob=TFLUX_GLOB, grid_glob=GRID_FILE_GLOB):
    """Lazy datasets: 3-D heat fluxes, surface TFLUX, grid."""
    _T_START[0] = _time.time()
    step("STEP 1/6  Opening ECCO files")
    files = sorted(glob.glob(heat_glob))
    if not files:
        raise FileNotFoundError(f"no files for {heat_glob}")
    info(f"3-D heat-flux files found: {len(files)}  ({os.path.basename(files[0])} ... "
         f"{os.path.basename(files[-1])})")
    info("opening them lazily (no data read yet; can take 1-3 min for 312 files) ...")
    t0 = _time.time()
    hds = xr.open_mfdataset(files, combine="by_coords", data_vars="minimal", coords="minimal",
                            compat="override", chunks={"time": TIME_CHUNK})
    need = ["ADVx_TH", "ADVy_TH", "DFxE_TH", "DFyE_TH"]
    miss = [v for v in need if v not in hds]
    if miss:
        raise KeyError(f"{miss} not in {heat_glob} (OCEAN_3D_TEMPERATURE_FLUX files)")
    hds = hds[need]
    info(f"heat-flux files opened in {_time.time() - t0:.0f} s: {', '.join(need)}, "
         f"{hds.sizes['time']} months, {hds.sizes['k']} levels")
    tf_files = sorted(glob.glob(tflux_glob))
    info(f"TFLUX files found: {len(tf_files)}")
    tflux = None
    if tf_files:
        t = xr.open_mfdataset(tf_files, combine="by_coords", data_vars="minimal",
                              coords="minimal", compat="override")
        tflux = t["TFLUX"] if "TFLUX" in t else None
    if tflux is None:
        print("  TFLUX not found: the heat closure check will be skipped")
    if tflux is not None:
        info(f"TFLUX opened: {tflux.sizes['time']} months")
    grid = xr.open_dataset(sorted(glob.glob(grid_glob))[0])
    info(f"grid file opened: {os.path.basename(sorted(glob.glob(grid_glob))[0])}")
    info("STEP 1 done. Next: H.run_heat(hds, tflux, grid)")
    return hds, tflux, grid


def load_faces(imoc_dir=IMOC_DIR):
    path = os.path.join(imoc_dir, "closed_boundary_faces.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run ecco_closed_imoc.run_all first "
                                "(it builds the boundary faces used here)")
    step("STEP 2/6  Loading the IMOC boundary faces")
    info(f"file: {path}")
    F = dict(np.load(path))
    info(f"{F['idxW'].shape[1]} W faces + {F['idxS'].shape[1]} S faces, "
         f"{len(F['lats'])} latitudes: {[int(l) for l in F['lats']]}")
    return F


def get_face_heat(hds, F, outdir=OUTDIR, rebuild=False):
    """(time, k, face) heat transports (PW) on the boundary faces; ONE pass, cached."""
    step("STEP 3/6  Heat fluxes on the boundary faces (one pass over the files)")
    path = os.path.join(outdir, "boundary_face_heat.nc")
    if os.path.exists(path) and not rebuild:
        ds = xr.open_dataset(path)
        if ds.sizes["fW"] == F["idxW"].shape[1] and ds.sizes["fS"] == F["idxS"].shape[1]:
            info(f"found saved result, loading it instead of re-reading: {path}")
            out = ds.HW.values, ds.HS.values, ds.time.values
            info(f"loaded: {out[0].shape[0]} months x {out[0].shape[1]} levels")
            return out
        info("saved result does not match the faces: recomputing")
    idxW, idxS = tuple(F["idxW"]), tuple(F["idxS"])
    X = (hds.ADVx_TH + hds.DFxE_TH).transpose("time", "k", "tile", "j", "i_g")
    Y = (hds.ADVy_TH + hds.DFyE_TH).transpose("time", "k", "tile", "j_g", "i")
    nt, nk = hds.sizes["time"], hds.sizes["k"]
    HW = np.empty((nt, nk, len(idxW[0])), "f4")
    HS = np.empty((nt, nk, len(idxS[0])), "f4")
    info(f"reading ADVx_TH+DFxE_TH and ADVy_TH+DFyE_TH, {TIME_CHUNK} months at a time "
         f"({nt} months in total); only the boundary faces are kept")
    t0 = _time.time()
    bar(0, nt, t0, "starting")
    for a in range(0, nt, TIME_CHUNK):
        b = min(a + TIME_CHUNK, nt)
        hw, hs = extract_faces(X.isel(time=slice(a, b)).values, Y.isel(time=slice(a, b)).values,
                               idxW, idxS)
        HW[a:b], HS[a:b] = hw * RCP_PW, hs * RCP_PW
        ym = str(hds.time.values[b - 1])[:7]
        bar(b, nt, t0, f"months {b:3d}/{nt} (up to {ym})")
    tvals = hds.time.values
    info(f"one pass finished in {(_time.time() - t0) / 60:.1f} min; saving for later runs ...")
    os.makedirs(outdir, exist_ok=True)
    xr.Dataset({"HW": (("time", "k", "fW"), HW), "HS": (("time", "k", "fS"), HS)},
               coords={"time": tvals},
               attrs={"units": "PW", "note": "rho*cp*(ADV+DF) heat flux on the boundary faces of "
                                             "closed_boundary_faces.npz (sign: + along +x/+y)"}
               ).to_netcdf(path)
    print(f"  saved {path}")
    return HW, HS, tvals


def surface_heat(tflux, F, grid):
    """TFLUX (W m-2, + into ocean) integrated over each region -> (lat, time) PW."""
    step("STEP 4/6  Surface heat flux (TFLUX) over each closed region")
    if tflux is None:
        info("TFLUX not available: skipped")
        return None
    info(f"reading TFLUX ({tflux.sizes['time']} months, 2-D) ...")
    t0 = _time.time()
    q = tflux.transpose("time", "tile", "j", "i").values.reshape(tflux.sizes["time"], -1)
    info(f"read in {_time.time() - t0:.0f} s; integrating over the {len(F['lats'])} regions")
    W = (F["inside"] * grid.rA.transpose("tile", "j", "i").values[None]).reshape(len(F["lats"]), -1)
    return (np.nan_to_num(q) @ W.T.astype("f8") * 1e-15).T


def level_tops(zc):
    z = np.abs(np.asarray(zc, float))
    zl = np.zeros_like(z)
    for k in range(1, z.size):
        zl[k] = 2 * z[k - 1] - zl[k - 1]
    return zl


# =============================================================================
# 3. DRIVER
# =============================================================================

def run_heat(hds, tflux, grid, imoc_dir=IMOC_DIR, outdir=OUTDIR, rebuild=False):
    os.makedirs(outdir, exist_ok=True)
    T0 = _time.time()
    if _T_START[0] is None:
        _T_START[0] = T0
    F = load_faces(imoc_dir)
    HW, HS, tvals = get_face_heat(hds, F, outdir, rebuild=rebuild)
    Q = surface_heat(tflux, F, grid)
    if Q is not None and Q.shape[1] != HW.shape[0]:
        print(f"  TFLUX has {Q.shape[1]} months vs {HW.shape[0]}: closure check skipped")
        Q = None
    Zl = level_tops(grid.Z.values)

    # optional: volume transports on the same faces (transport-weighted temperatures)
    TWm = TSm = None
    vpath = os.path.join(imoc_dir, "boundary_face_transports.nc")
    if os.path.exists(vpath):
        info("reading IMOC volume transports on the same faces (for ITF/section temperatures)")
        with xr.open_dataset(vpath) as v:
            TWm, TSm = v.TW.mean("time").values, v.TS.mean("time").values
    else:
        info("no boundary_face_transports.nc: effective temperatures skipped")

    step(f"STEP 5/6  Heat transport and budget for {len(F['lats'])} latitudes")

    lats = F["lats"]
    out = dict(lats=lats, time=tvals, Zl=Zl, H_z=[], H=[], Hcum=[], Q=Q, seg={}, itf=None)
    HWm, HSm = HW.mean(0), HS.mean(0)
    print("\n lat0   heat in (PW)  surface Q (PW)  residual=dH/dt  |  section   ITF    T_ITF  T_sec")
    rows = []
    for li, lat0 in enumerate(lats):
        Hz = level_sum(HW, HS, F["wW"][li], F["wS"][li])           # (t, k)
        Ht = Hz.sum(1)
        out["H_z"].append(Hz)
        out["H"].append(Ht)
        out["Hcum"].append(cum_from_bottom(Hz))
        seg = {}
        for name in COMP_NAMES:
            wW, wS = comp_weights(F, li, [name])
            if (wW != 0).any() or (wS != 0).any():
                seg[name] = level_sum(HWm[None], HSm[None], wW, wS)[0]       # time-mean (k)
        wW, wS = comp_weights(F, li, list(ITF_NAMES))
        seg["ITF"] = level_sum(HWm[None], HSm[None], wW, wS)[0]
        for name in ("Section",) + ITF_NAMES:                 # empty region (e.g. 30N): zeros
            seg.setdefault(name, np.zeros(HWm.shape[0]))
        # transport-weighted temperatures (degC)
        Tq = {}
        if TWm is not None:
            for name, ws in (("ITF", list(ITF_NAMES)), ("Section", ["Section"])):
                wW, wS = comp_weights(F, li, ws)
                V = float(TWm.sum(0) @ wW + TSm.sum(0) @ wS)                      # Sv
                Hh = float(HWm.sum(0) @ wW + HSm.sum(0) @ wS)                      # PW
                # only meaningful where a sizeable net volume crosses (>= 1 Sv)
                Tq[name] = Hh / (RCP_PW * V * 1e6) if abs(V) >= 1.0 else np.nan
        seg["T_eff"] = Tq
        out["seg"][float(lat0)] = seg
        q_m = np.nan if Q is None else Q[li].mean()
        rows.append((lat0, Ht.mean(), q_m, Ht.mean() + q_m, seg["Section"].sum(), seg["ITF"].sum(),
                     Tq.get("ITF", np.nan), Tq.get("Section", np.nan)))
        print(f"{lat0:5.0f} {Ht.mean():+13.3f} {q_m:+15.3f} {Ht.mean() + q_m:+15.4f}  |"
              f" {seg['Section'].sum():+7.3f} {seg['ITF'].sum():+6.3f} {Tq.get('ITF', np.nan):6.1f}"
              f" {Tq.get('Section', np.nan):6.1f}")
        xr.Dataset({"heat_trsp_z": (("time", "k"), Hz), "heat_trsp": (("time",), Ht),
                    "heat_cum": (("time", "k"), out["Hcum"][-1]),
                    **({"q_surf": (("time",), Q[li])} if Q is not None else {})},
                   coords={"time": tvals, "Zl": (("k",), Zl)},
                   attrs={"units": "PW", "sign": "+ = into the closed region north of lat0 / into ocean",
                          "lat0": float(lat0)}
                   ).to_netcdf(os.path.join(outdir, f"heat_closed_north_of_{lat0:+05.1f}.nc"))
    info(f"saved heat_closed_north_of_*.nc ({len(lats)} files)")
    for k in ("H_z", "H", "Hcum"):
        out[k] = np.array(out[k])
    # ITF (fixed definition, same for all latitudes south of 15S): from the southernmost latitude
    wW, wS = comp_weights(F, 0, list(ITF_NAMES))
    out["itf"] = level_sum(HW, HS, wW, wS).sum(1)
    with open(os.path.join(outdir, "heat_summary.csv"), "w") as f:
        f.write("lat0,heat_in_PW,q_surf_PW,residual_PW,section_PW,itf_PW,T_itf_degC,T_section_degC\n")
        for r in rows:
            f.write(",".join(f"{v:.5g}" for v in r) + "\n")
    print("\nresidual = heat in + surface flux = heat-content tendency (should be ~0.00x PW in the "
          "26-yr mean)\nT_ITF/T_sec: transport-weighted temperatures; ITF heat relative to the "
          "outflow = rho cp V_ITF (T_ITF - T_sec)")
    info("saved heat_summary.csv")
    info(f"STEP 5 done. Total so far {(_time.time() - _T_START[0]) / 60:.1f} min. "
         f"Outputs in {outdir}")
    info("Next: H.make_figures(res)")
    out["outdir"] = outdir
    return out


# =============================================================================
# 4. JOURNAL FIGURES (same style as imoc_figures.py journal edition)
# =============================================================================
MM = 1 / 25.4
J_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "font.weight": "bold", "axes.labelsize": 10, "axes.labelweight": "bold",
    "axes.titlesize": 10, "axes.titleweight": "bold", "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 1.2,
    "xtick.major.width": 1.1, "ytick.major.width": 1.1, "xtick.major.size": 3.5,
    "ytick.major.size": 3.5, "xtick.direction": "out", "ytick.direction": "out",
    "lines.linewidth": 1.6, "mathtext.default": "bf", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600,
}
GRID = dict(color="0.72", linestyle=":", linewidth=0.7)
BOXJ = dict(boxstyle="round,pad=0.25", fc="white", ec="k", lw=0.8)
LET = "abcdefghijklmnopqrstuvwxyz"
POS_D, NEG_D = "#B2182B", "#2166AC"
H_C, Q_C, RES_C, BAND_C = "#8B0000", "#111111", "#D95F02", "#D9EAD3"
C_SEC, C_I, C_C, C_OTH = "#1F4E79", "#5E3C99", "#4D4D4D", "#999999"
PAL = {"A-B": "#4D4D4D", "B-C": "#8C2D04", "C-D": "#AE017E", "D-E": "#08519C",
       "E-F": "#006D2C", "F-G": "#252525"}
SEG_FIG = {"A-B": "A–B", "B-C": "B–C", "C-D": "C–D", "D-E": "D–E", "E-F": "E–F", "F-G": "F–G"}
SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def _plt():
    import logging
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    return mpl, plt


def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):.0f}°{'S' if v < 0 else 'N'}"


def _save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    for ax in fig.get_axes():
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight("bold")
    base = os.path.join(outdir, name)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    try:
        fig.savefig(base + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    except Exception:
        pass
    print(f"  saved {base}.pdf/.png/.tiff")


def _months(t):
    t = np.asarray(t).astype("datetime64[M]")
    return (t - t.astype("datetime64[Y]")).astype(int) + 1


def _closure_panel(ax, lats, h_m, h_s, q_m, q_s, r_m, band, label_fs=8, rot=0, ms=6.5, lims=None,
                   res_name="Residual = heat in + surface flux (= dH/dt)"):
    ax.axhspan(-band, band, color=BAND_C, lw=0, zorder=0, label=f"±{band:g} PW")
    ax.axhline(0, color="0.35", lw=0.9, zorder=1)
    kw = dict(capsize=3, elinewidth=1.1, capthick=1.1, ms=ms, mew=1.5, lw=1.8, zorder=3)
    ax.errorbar(lats, q_m, yerr=q_s, fmt="s-", color=Q_C, mfc="white", mec=Q_C, ecolor="0.3",
                label="Surface heat flux into ocean (TFLUX)", **kw)
    ax.errorbar(lats, h_m, yerr=h_s, fmt="o-", color=H_C, mfc="white", mec=H_C, ecolor=H_C,
                label="Heat transport into region (closed boundary)", **kw)
    ax.plot(lats, r_m, "D--", color=RES_C, ms=ms * 0.7, lw=1.4, zorder=4, label=res_name)
    if lims is None:
        v = np.r_[h_m + h_s, h_m - h_s, q_m + q_s, q_m - q_s, r_m, band, -band]
        lims = (np.nanmin(v), np.nanmax(v))
    lo, hi = lims
    rng = hi - lo
    ytxt = hi + 0.05 * rng
    ax.set_ylim(lo - 0.06 * rng, ytxt + (0.24 if rot else 0.09) * rng)
    for x, r in zip(lats, r_m):
        if np.isfinite(r):
            ax.text(x, ytxt, f"{r:+.3f}", ha="center", va="bottom", fontsize=label_fs,
                    fontweight="bold", color=RES_C, rotation=rot, zorder=5)
    ax.set_xticks(lats)
    ax.set_xticklabels([lat_label(v) for v in lats])
    ax.set_xlim(lats.min() - 2.5, lats.max() + 2.5)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def fig_heat_closure(res, outdir=None, band=0.05, name="Fig_heat_closure"):
    mpl, plt = _plt()
    outdir = outdir or os.path.join(res["outdir"], "figures")
    if res["Q"] is None:
        print("  no TFLUX: closure figure skipped")
        return None
    lats, H, Q = res["lats"], res["H"], res["Q"]
    with mpl.rc_context(J_RC):
        fig, ax = plt.subplots(figsize=(180 * MM, 118 * MM))
        _closure_panel(ax, lats, H.mean(1), H.std(1), Q.mean(1), Q.std(1), (H + Q).mean(1), band)
        ax.set_xlabel("Latitude")
        ax.set_ylabel("Heat transport (PW)")
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=True, edgecolor="k", fontsize=8.5,
                   bbox_to_anchor=(0.5, 0.0), handlelength=2.8, columnspacing=1.4)
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.25, top=0.97)
        _save(fig, outdir, name)
    t = res["time"]
    print(f"CAPTION: Closed heat budget of the Indian Ocean north of each latitude "
          f"({str(t[0])[:4]}–{str(t[-1])[:4]} mean, ECCO V4r4). Red: heat transport into the region "
          "through the closed boundary (advective + diffusive); black: surface heat flux into the "
          "ocean integrated over the region (TFLUX). Orange: their sum (PW), equal to the mean "
          f"heat-content tendency. Green shading: ±{band:g} PW. Error bars: ±1 standard deviation of "
          "monthly values.")
    return fig


def fig_heat_closure_seasonal(res, outdir=None, band=0.05, name="Fig_heat_closure_seasonal"):
    mpl, plt = _plt()
    outdir = outdir or os.path.join(res["outdir"], "figures")
    if res["Q"] is None:
        return None
    lats, H, Q = res["lats"], res["H"], res["Q"]
    mon = _months(res["time"])
    stats = []
    for s in ("DJF", "MAM", "JJA", "SON"):
        sel = np.isin(mon, SEASON_MONTHS[s])
        stats.append((H[:, sel].mean(1), H[:, sel].std(1), Q[:, sel].mean(1), Q[:, sel].std(1),
                      (H + Q)[:, sel].mean(1)))
    v = np.concatenate([np.r_[a + b, a - b, c + d, c - d, r, band, -band] for a, b, c, d, r in stats])
    lims = (np.nanmin(v), np.nanmax(v))
    with mpl.rc_context(J_RC):
        fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 165 * MM), sharex=True, sharey=True)
        for k, (ax, s, st) in enumerate(zip(axs.flat, ("DJF", "MAM", "JJA", "SON"), stats)):
            _closure_panel(ax, lats, *st, band, label_fs=7, rot=90, ms=5, lims=lims,
                           res_name="Residual = heat in + surface flux = dH/dt")
            ax.set_title(f"({LET[k]})", loc="left")
            ax.set_title(s, loc="center", fontsize=11)
            ax.set_xticks(lats[::2])
            ax.set_xticklabels([lat_label(x) for x in lats[::2]])
        for a in axs[1]:
            a.set_xlabel("Latitude")
        for a in axs[:, 0]:
            a.set_ylabel("Heat transport (PW)")
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=True, edgecolor="k", fontsize=8.5,
                   bbox_to_anchor=(0.5, 0.0), handlelength=2.8, columnspacing=1.4)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.16, top=0.96, wspace=0.07, hspace=0.24)
        _save(fig, outdir, name)
    print("CAPTION: As the annual heat closure but for seasonal means: (a) DJF, (b) MAM, (c) JJA, "
          "(d) SON. The residual is the seasonal heat-content tendency of each closed region.")
    return fig


def fig_heat_profiles(res, outdir=None, ncols=4, z_bot=6000, name="Fig_heat_closed_profiles"):
    """Heat transport into the region below depth z, one panel per latitude."""
    mpl, plt = _plt()
    import matplotlib.ticker as mticker
    outdir = outdir or os.path.join(res["outdir"], "figures")
    lats, Z = res["lats"], res["Zl"]
    pm = res["Hcum"].mean(1)                                          # (lat, k)
    n = len(lats)
    nrows = int(np.ceil(n / ncols))
    with mpl.rc_context(J_RC):
        fig, axs = plt.subplots(nrows, ncols, figsize=(180 * MM, 215 * MM * nrows / 4),
                                sharex=True, sharey=True)
        axs = np.atleast_1d(axs).flatten()
        step = 0.25 if np.nanmax(np.abs(pm)) <= 1 else 0.5
        xmax = step * np.ceil(np.nanmax(np.abs(pm)) / step) + 1e-9
        for i, lat0 in enumerate(lats):
            ax, p = axs[i], pm[i]
            ax.fill_betweenx(Z, p, 0, where=p > 0, color=POS_D, alpha=0.6, lw=0, interpolate=True)
            ax.fill_betweenx(Z, p, 0, where=p < 0, color=NEG_D, alpha=0.6, lw=0, interpolate=True)
            ax.plot(p, Z, color="k", lw=1.6)
            ax.axvline(0, color="k", lw=0.9)
            ax.grid(**GRID)
            ax.set_axisbelow(True)
            ax.set_xlim(-xmax, xmax)
            ax.set_ylim(z_bot, 0)
            ax.text(0.04, 0.04, f"H(0) = {p[0]:+.2f} PW", transform=ax.transAxes, ha="left",
                    va="bottom", fontsize=8, fontweight="bold", bbox=BOXJ, zorder=6)
            ax.set_title(f"({LET[i]})", loc="left", fontsize=10)
            ax.set_title(lat_label(lat0), loc="center", fontsize=10.5)
            if i % ncols == 0:
                ax.set_ylabel("Depth (m)")
        axs[0].yaxis.set_major_locator(mticker.MultipleLocator(1000))
        tk = 2 * step                                   # fewer, shorter tick labels
        axs[0].set_xticks(np.arange(-np.floor(xmax / tk) * tk, xmax + 1e-6, tk))
        axs[0].xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        for col in range(ncols):
            idx = [i for i in range(n) if i % ncols == col]
            if idx:
                axs[max(idx)].tick_params(labelbottom=True)
                axs[max(idx)].set_xlabel("Heat in (PW)")
        for j in range(n, len(axs)):
            axs[j].axis("off")
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.07, top=0.965, wspace=0.12, hspace=0.36)
        _save(fig, outdir, name)
    print("CAPTION: Time-mean heat transport into the closed region north of each latitude below "
          "depth z (PW, cumulative from the bottom; ECCO V4r4). H(0) is the full-depth heat "
          "transport into the region. Red (blue): heat gain (loss) by the boundary flow.")
    return fig


def fig_heat_budget(res, lat0=-35.0, outdir=None, name=None):
    """(a) cumulative heat transport at lat0: section, ITF, closed; (b) heat budget bars."""
    mpl, plt = _plt()
    import matplotlib.ticker as mticker
    outdir = outdir or os.path.join(res["outdir"], "figures")
    li = int(np.argmin(np.abs(res["lats"] - lat0)))
    L = float(res["lats"][li])
    seg = res["seg"][L]
    Z = res["Zl"]
    name = name or f"Fig_heat_budget_{lat_label(L).replace('°', '')}"
    cum = lambda x: cum_from_bottom(np.asarray(x))
    closed = sum(seg[c] for c in COMP_NAMES if c in seg)
    a_sec, a_I, a_c = cum(seg["Section"]), cum(seg["ITF"]), cum(closed)
    q = np.nan if res["Q"] is None else float(res["Q"][li].mean())
    with mpl.rc_context(J_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(180 * MM, 95 * MM),
                                         gridspec_kw=dict(width_ratios=[1, 1.1]))
        ax_a.axvline(0, color="k", lw=0.9)
        ax_a.fill_betweenx(Z, 0, a_c, where=a_c >= 0, color=POS_D, alpha=0.3, lw=0, interpolate=True)
        ax_a.fill_betweenx(Z, 0, a_c, where=a_c < 0, color=NEG_D, alpha=0.3, lw=0, interpolate=True)
        ax_a.plot(a_sec, Z, color=C_SEC, lw=1.8, label=f"Section {lat_label(L)}")
        ax_a.plot(a_I, Z, color=C_I, lw=1.8, ls=(0, (4, 2)), label="ITF (B–C, C–D, D–E)")
        ax_a.plot(a_c, Z, color="k", lw=2.2, label="Closed boundary")
        for p, c in ((a_sec, C_SEC), (a_I, C_I), (a_c, "k")):
            ax_a.plot(p[0], Z[0], "o", ms=5.5, mfc="white", mec=c, mew=1.5, zorder=6, clip_on=False)
        xm = 0.5 * np.ceil(max(np.abs(a_sec).max(), np.abs(a_I).max(), np.abs(a_c).max(), 0.1) * 1.08 / 0.5)
        ax_a.set_xlim(-xm, xm)
        ax_a.set_ylim(6000, 0)
        ax_a.yaxis.set_major_locator(mticker.MultipleLocator(1000))
        ax_a.set_xlabel("Heat transport into region below z (PW)")
        ax_a.set_ylabel("Depth (m)")
        ax_a.set_title(f"(a) {lat_label(L)} heat transport", loc="left")
        ax_a.grid(**GRID)
        ax_a.legend(loc="lower left", frameon=True, framealpha=1, edgecolor="k", fontsize=8)

        segs = [c for c in ITF_NAMES if c in seg and abs(seg[c].sum()) >= 0.001]
        labels = [f"Section {lat_label(L)}"] + [SEG_FIG[s] for s in segs] + ["ITF total"]
        vals = [seg["Section"].sum()] + [seg[s].sum() for s in segs] + [seg["ITF"].sum()]
        cols = [C_SEC] + [PAL[s] for s in segs] + [C_I]
        oth = sum(seg[c].sum() for c in ("A-B", "E-F", "F-G", "Top", "West") if c in seg)
        if abs(oth) >= 0.001:
            labels.append("Other edges"); vals.append(oth); cols.append(C_OTH)
        labels.append("Closed"); vals.append(a_c[0]); cols.append(C_C)
        if np.isfinite(q):
            labels += ["Surface flux", "Resid. (dH/dt)"]; vals += [q, a_c[0] + q]; cols += [Q_C, RES_C]
        x = np.arange(len(vals))
        ax_b.axhline(0, color="k", lw=0.9)
        bars = ax_b.bar(x, vals, color=cols, width=0.66, edgecolor="k", linewidth=0.7, zorder=2)
        for b, v, c in zip(bars, vals, cols):
            ax_b.annotate(f"{v:+.3f}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                          xytext=(0, 3 if v >= 0 else -11), ha="center", fontsize=8,
                          fontweight="bold", color=c)
        top = max(abs(v) for v in vals) * 1.3
        ax_b.set_ylim(-top, top)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(labels, rotation=35, ha="right", rotation_mode="anchor", fontsize=8.5)
        for t, c in zip(ax_b.get_xticklabels(), cols):
            t.set_color(c)
        ax_b.set_ylabel("Heat transport (PW)")
        ax_b.yaxis.set_label_position("right")
        ax_b.yaxis.tick_right()
        ax_b.set_title(f"(b) {lat_label(L)} heat budget", loc="left")
        ax_b.grid(axis="y", **GRID)
        ax_b.set_axisbelow(True)
        Te = seg.get("T_eff", {})
        if "ITF" in Te and "Section" in Te and np.isfinite(Te["ITF"]):
            ax_b.text(0.985, 0.04, f"T(ITF) = {Te['ITF']:.1f} °C\nT(section) = {Te['Section']:.1f} °C",
                      transform=ax_b.transAxes, ha="right", va="bottom", fontsize=8,
                      fontweight="bold", bbox=BOXJ)
        fig.subplots_adjust(left=0.085, right=0.9, bottom=0.27, top=0.93, wspace=0.12)
        _save(fig, outdir, name)
    for lab, v in zip(labels, vals):
        print(f"  {lab:18s} {v:+.4f} PW")
    return fig


def make_figures(res, outdir=None, budget_lats=(-35.0,)):
    outdir = outdir or os.path.join(res["outdir"], "figures")
    step(f"STEP 6/6  Figures -> {outdir}")
    jobs = [("heat closure (annual)", lambda: fig_heat_closure(res, outdir)),
            ("heat closure (seasonal)", lambda: fig_heat_closure_seasonal(res, outdir)),
            ("heat-transport profiles", lambda: fig_heat_profiles(res, outdir))]
    jobs += [(f"heat budget at {lat_label(l)}", (lambda l=l: fig_heat_budget(res, l, outdir)))
             for l in budget_lats]
    figs = []
    for n, (label, job) in enumerate(jobs, 1):
        info(f"figure {n}/{len(jobs)}: {label} ...")
        t0 = _time.time()
        figs.append(job())
        info(f"figure {n}/{len(jobs)} done ({_time.time() - t0:.0f} s)")
    info("ALL STEPS DONE")
    return figs


if __name__ == "__main__":
    h, t, g = load_heat()
    r = run_heat(h, t, g)
    make_figures(r)
