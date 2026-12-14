#!/usr/bin/env python3
"""
ecco_closed_budget.py  -  closed-boundary Indian Ocean overturning and heat transport
====================================================================================
Self-contained: ECCO V4r4 native LLC90 files in, IMOC + heat budget out.
Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

Region Omega(y0): Indian Ocean north of the parallel y0 (y0 = 35°S ... 25°N, every 5°),
bounded by
    the parallel y0 (constant latitude, native-grid face row nearest y0)   "Section"
    the eastern boundary A-B-C-D-E-F-G through the Indonesian passages     "A-B" ... "F-G"
    30°N (constant latitude)                                               "Top"
    20°E (Africa; land)                                                    "West"

Equations (n_in = inward normal, dl along the boundary, z_b = bottom)

  (4)  psi_IO(y0, z) = -  oint  int_{z_b}^{z} u . n_in dz' dl            [Sv]
  (5)  H_c(y0, z)    = rho0 cp  oint  int_{z_b}^{z} T u . n_in dz' dl    [PW]

Discrete form used here
  u . n_in dz' dl   = UVELMASS*dyG*drF (W faces), VVELMASS*dxG*drF (S faces), times +-1
                      (UVELMASS/VVELMASS include partial bottom cells)
  T u . n_in dz' dl = ADVx_TH + DFxE_TH (W), ADVy_TH + DFyE_TH (S), times +-1
                      (model advective flux incl. the small horizontal diffusive flux;
                       T in °C, i.e. T_ref = 0 °C)
  int_{z_b}^{z}     = sum from the bottom level up to level k  -> values at LEVEL TOPS Zl
  rho0 = 1029 kg m-3, cp = 3994 J kg-1 K-1 (ECCO V4r4 constants)

Checks printed / saved
  * section faces lie on one grid row (latitude of that row is saved: lat_row)
  * optional: same faces as ecco_v4_py.vector_calc.get_latitude_masks
  * volume closure: -psi_IO(y0, 0) (net inflow) + surface freshwater flux = 0
  * heat closure  :  H_c(y0, 0) (lateral heat in) + surface heat flux (TFLUX) = 0
  * optional: psi_IO equals ecco_v4_py.calc_section_stf on the same masks
Note: H_c(y0, z) at intermediate z depends on T_ref (net volume below z = -psi_IO); only
H_c(y0, 0) and the split at z_c (where mean psi_IO = 0) are nearly reference-independent.

Notebook use
    import sys; sys.path.insert(0, "/home/phd/Downloads")
    import ecco_closed_budget as B
    res = B.run()                         # everything; cached after the first run
    B.make_figures(res)

Outputs in OUTDIR
    boundary_faces.npz           faces, +-1 weights, segment labels, interior masks
    boundary_face_fluxes.nc      volume (Sv) and heat (PW) on every face (time, k, face)
    closed_budget.nc             psi_IO, H_c, per-level transports, components, surface fluxes
    closed_budget_summary.csv    time means, closures, upper cell (z_m, z_c, H_up, H_dp)
Requires: numpy, xarray, dask, matplotlib, ecco_v4_py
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
GRID_GLOB = os.path.join(ROOT, "ECCO_L4_GEOMETRY_LLC0090GRID_V4R4", "*.nc")
VOL_GLOB = os.path.join(ROOT, "ECCO_MASS_FLUX", "*.nc")                       # UVELMASS, VVELMASS
HEAT_GLOB = os.path.join(ROOT, "ECCO_L4_OCEAN_3D_TEMPERATURE_FLUX_LLC0090GRID_MONTHLY_V4R4",
                         "*.nc")                                               # ADV/DF _TH
FW_GLOB = os.path.join(ROOT, "ECCO_FWFLUX_MONTHLY", "*.nc")                   # oceFWflx
TFLUX_GLOB = os.path.join(ROOT, "ECCO_TFLUX", "*.nc")                         # TFLUX
OUTDIR = "/home/phd/Downloads/closed_budget_out"

RHO0, CP = 1029.0, 3994.0
RCP_PW = RHO0 * CP * 1e-15            # °C m3 s-1 -> PW
WEST_LON, TOP_LAT = 20.0, 30.0
LAT_VALS = np.arange(-35, 30, 5)      # southern edges y0 (30°N would be an empty region)
DPIECE = 1.0                          # length of the boundary pieces (deg)
TIME_CHUNK = 12                       # months per read
UPPER_MAX = 1500.0                    # z_m searched above this depth (m)
CHECK_LATITUDE_MASKS = True           # compare section faces with get_latitude_masks
VERIFY_STF = True                     # compare psi_IO with calc_section_stf (12 months, 1 lat)
# Fast path: reuse face fluxes already saved by the earlier ecco_closed_imoc.py / ecco_closed_heat.py
# runs (same 1-degree pieces and corners -> same faces; checked face by face). Avoids STEP 3.
USE_OLD_CACHES = True
OLD_IMOC_DIR = "/home/phd/Downloads/closed_imoc_out"
OLD_HEAT_DIR = "/home/phd/Downloads/closed_heat_out"

EAST_PTS = {"A": (118.0, -35.0), "B": (127.0, -15.0), "C": (118.0, -10.0), "D": (104.0, -5.0),
            "E": (103.0, 4.0), "F": (99.0, 10.0), "G": (99.0, 30.0)}
EAST_SEGS = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("E", "F"), ("F", "G")]
SEG_NAMES = [f"{a}-{b}" for a, b in EAST_SEGS]
ITF_SEGS = ("B-C", "C-D", "D-E")
COMP_NAMES = ["Section"] + SEG_NAMES + ["Top", "West"]

_T0 = [None]


# =============================================================================
# 1. MESSAGES
# =============================================================================
def step(msg):
    if _T0[0] is None:
        _T0[0] = _time.time()
    print(f"\n[{(_time.time() - _T0[0]) / 60:5.1f} min] === {msg}", flush=True)


def info(msg):
    print(f"           {msg}", flush=True)


def bar(done, total, t0, label=""):
    f = done / max(total, 1)
    el = _time.time() - t0
    eta = el / f - el if f > 0 else 0
    print(f"\r           [{'#' * int(30 * f):<30s}] {100 * f:5.1f}%  {label}  "
          f"(elapsed {el / 60:.1f} min, left ~{eta / 60:.1f} min)   ", end="", flush=True)
    if done >= total:
        print(flush=True)


def lat_label(v):
    return "EQ" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


# =============================================================================
# 2. GEOMETRY (pure numpy)
# =============================================================================
def east_point(lat):
    """Point of the eastern polyline at latitude `lat` and its segment name."""
    for (a, b), name in zip(EAST_SEGS, SEG_NAMES):
        (x1, y1), (x2, y2) = EAST_PTS[a], EAST_PTS[b]
        if min(y1, y2) <= lat <= max(y1, y2) and y1 != y2:
            t = (lat - y1) / (y2 - y1)
            return np.array([x1 + t * (x2 - x1), lat]), name
    raise ValueError(f"latitude {lat} outside the eastern polyline")


def zonal_pieces(lat, lon0, lon1, d=DPIECE):
    """Constant-latitude line as short pieces (each bends < 0.001° from the parallel)."""
    s = d if lon1 > lon0 else -d
    x = np.append(np.arange(lon0, lon1, s), lon1)
    x = x[np.r_[True, np.abs(np.diff(x)) > 1e-9]]
    return [([float(x[i]), float(lat)], [float(x[i + 1]), float(lat)]) for i in range(x.size - 1)]


def east_pieces(lat_lo, lat_hi=TOP_LAT, d=DPIECE):
    """Eastern polyline in pieces of <= d degrees latitude, split at the corners A-G."""
    ys = sorted({p[1] for p in EAST_PTS.values()} | set(np.arange(-35, TOP_LAT + d, d)))
    ys = [float(y) for y in ys if lat_lo - 1e-9 <= y <= lat_hi + 1e-9]
    out = []
    for y1, y2 in zip(ys[:-1], ys[1:]):
        p1, _ = east_point(y1)
        _, seg = east_point(0.5 * (y1 + y2))
        p2, _ = east_point(y2)
        out.append((y1, seg, p1.tolist(), p2.tolist()))
    return out


def west_pieces(lat_lo, lat_hi=TOP_LAT, d=DPIECE):
    ys = np.append(np.arange(lat_hi, lat_lo, -d), lat_lo)
    return [(float(ys[i + 1]), [WEST_LON, float(ys[i])], [WEST_LON, float(ys[i + 1])])
            for i in range(ys.size - 1)]


def region_polygon(y0):
    pE, _ = east_point(y0)
    poly = [(WEST_LON, y0), tuple(pE)]
    poly += [EAST_PTS[k] for k in EAST_PTS if y0 < EAST_PTS[k][1] <= TOP_LAT]
    poly += [(WEST_LON, TOP_LAT), (WEST_LON, y0)]
    return np.array(poly)


def inside_polygon(lon, lat, y0):
    from matplotlib.path import Path
    pts = np.column_stack([np.ravel(lon), np.ravel(lat)])
    return Path(region_polygon(y0)).contains_points(pts).reshape(np.shape(lon))


# =============================================================================
# 3. NUMERICAL CORE (pure numpy)
# =============================================================================
def sgn(a):
    """+1/-1 where non-zero: pieces sharing an end face give +2 -> +1 (kept), +1-1 -> 0."""
    return np.sign(np.nan_to_num(a))


def cum_from_bottom(x):
    """sum_{m >= k} x(m) along the last axis = integral from z_b up to the top of level k."""
    return np.flip(np.cumsum(np.flip(x, -1), -1), -1)


def level_series(AW, AS, wW, wS):
    """oint over the boundary at each level: (t, k, f) x weights -> (t, k)."""
    return np.einsum("tkf,f->tk", AW, wW) + np.einsum("tkf,f->tk", AS, wS)


def interp_at(z, zl, prof):
    """Linear interpolation of a profile given at level tops zl to depth z (bottom -> 0)."""
    return float(np.interp(z, zl, prof)) if np.isfinite(z) else 0.0


def upper_cell(psi_mean, zl, upper_max=UPPER_MAX):
    """z_m: level top of max |psi| above upper_max (surface excluded);
    z_c: first zero crossing of psi below z_m (linear interpolation), NaN = 'bottom'."""
    cand = np.flatnonzero((zl <= upper_max) & (np.arange(zl.size) >= 1))
    k_m = int(cand[np.argmax(np.abs(psi_mean[cand]))])
    s = np.sign(psi_mean[k_m])
    for k in range(k_m, zl.size - 1):
        if np.sign(psi_mean[k + 1]) == -s:
            p1, p2 = psi_mean[k], psi_mean[k + 1]
            return k_m, float(zl[k] + (zl[k + 1] - zl[k]) * p1 / (p1 - p2))
    return k_m, np.nan


# =============================================================================
# 4. LOADING
# =============================================================================
def _open(pattern, need, label, chunks=True):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"{label}: no files match {pattern}")
    ds = xr.open_mfdataset(files, combine="by_coords", data_vars="minimal", coords="minimal",
                           compat="override", **({"chunks": {"time": TIME_CHUNK}} if chunks else {}))
    miss = [v for v in need if v not in ds]
    if miss:
        raise KeyError(f"{label}: {miss} not found in {pattern}")
    info(f"{label}: {len(files)} files, {ds.sizes['time']} months ({', '.join(need)})")
    return ds[need]


def load():
    step("STEP 1/7  Opening ECCO files (lazy)")
    grid = xr.open_dataset(sorted(glob.glob(GRID_GLOB))[0]).load()
    info(f"grid: {os.path.basename(sorted(glob.glob(GRID_GLOB))[0])}")
    vol = _open(VOL_GLOB, ["UVELMASS", "VVELMASS"], "volume fluxes")
    heat = _open(HEAT_GLOB, ["ADVx_TH", "ADVy_TH", "DFxE_TH", "DFyE_TH"], "heat fluxes")
    fw, tf = None, None
    try:
        fw = _open(FW_GLOB, ["oceFWflx"], "surface freshwater flux", chunks=False)["oceFWflx"]
    except (FileNotFoundError, KeyError) as e:
        info(f"(freshwater closure skipped: {e})")
    try:
        tf = _open(TFLUX_GLOB, ["TFLUX"], "surface heat flux", chunks=False)["TFLUX"]
    except (FileNotFoundError, KeyError) as e:
        info(f"(heat closure skipped: {e})")
    return grid, vol, heat, fw, tf


# =============================================================================
# 5. BOUNDARY MASKS -> FACES (built once, cached)
# =============================================================================
def _line(ecco, p1, p2, grid):
    _, mW, mS = ecco.get_section_line_masks(list(p1), list(p2), grid)
    return (mW.transpose("tile", "j", "i_g").values.astype("f8"),
            mS.transpose("tile", "j_g", "i").values.astype("f8"))


def build_faces(grid, lat_vals=LAT_VALS, outdir=OUTDIR, rebuild=False):
    path = os.path.join(outdir, "boundary_faces.npz")
    if os.path.exists(path) and not rebuild:
        F = dict(np.load(path))
        if np.allclose(F["lats"], np.asarray(lat_vals, float)):
            step("STEP 2/7  Boundary faces: loaded from cache")
            info(path)
            return F
    step("STEP 2/7  Building the closed-boundary masks (first run only)")
    import ecco_v4_py as ecco
    shpW = grid.maskW.isel(k=0).transpose("tile", "j", "i_g").shape
    shpS = grid.maskS.isel(k=0).transpose("tile", "j_g", "i").shape
    zW, zS = np.zeros(shpW), np.zeros(shpS)
    t0 = _time.time()

    east = [(y1, seg, *_line(ecco, p1, p2, grid)) for y1, seg, p1, p2 in east_pieces(lat_vals.min())]
    west = [(y1, *_line(ecco, p1, p2, grid)) for y1, p1, p2 in west_pieces(lat_vals.min())]
    topW, topS = zW.copy(), zS.copy()
    for p1, p2 in zonal_pieces(TOP_LAT, EAST_PTS["G"][0], WEST_LON):
        w, s = _line(ecco, p1, p2, grid)
        topW += w
        topS += s
    info(f"eastern, western and top pieces done ({_time.time() - t0:.0f} s)")

    lon = np.where(grid.XC.values < 0, grid.XC.values + 360, grid.XC.values)
    wet = grid.maskC.isel(k=0).values.astype(bool)
    try:
        med = ecco.get_basin_mask("med", grid.maskC.isel(k=0)).values.astype(bool)
    except Exception:
        med = np.zeros_like(wet)

    per = []
    for y0 in lat_vals:
        y0 = float(y0)
        comps = {}
        pE, _ = east_point(y0)
        sW, sS = zW.copy(), zS.copy()
        for p1, p2 in zonal_pieces(y0, WEST_LON, pE[0]):
            w, s = _line(ecco, p1, p2, grid)
            sW += w
            sS += s
        comps["Section"] = (sW, sS)
        for y1, seg, w, s in east:
            if y1 >= y0 - 1e-9:
                W0, S0 = comps.get(seg, (zW.copy(), zS.copy()))
                comps[seg] = (W0 + w, S0 + s)
        comps["Top"] = (topW, topS)
        wW_, wS_ = zW.copy(), zS.copy()
        for y1, w, s in west:
            if y1 >= y0 - 1e-9:
                wW_ += w
                wS_ += s
        comps["West"] = (wW_, wS_)
        combW = sgn(sum(c[0] for c in comps.values()))
        combS = sgn(sum(c[1] for c in comps.values()))
        inside = inside_polygon(lon, grid.YC.values, y0) & wet & ~med
        per.append((combW, combS, comps, inside))
        info(f"closed boundary north of {lat_label(y0):>4s} done ({_time.time() - t0:.0f} s)")

    anyW = np.any([p[0] != 0 for p in per], 0)
    anyS = np.any([p[1] != 0 for p in per], 0)
    idxW, idxS = np.nonzero(anyW), np.nonzero(anyS)

    def labels(comps, comb, idx, which):
        lab = np.full(idx[0].size, -1, int)
        on = comb[idx] != 0
        for c, name in enumerate(COMP_NAMES):
            if name in comps:
                hit = (comps[name][which][idx] != 0) & on & (lab < 0)
                lab[hit] = c
        return lab

    F = dict(lats=np.asarray(lat_vals, float), idxW=np.array(idxW), idxS=np.array(idxS),
             wW=np.array([p[0][idxW] for p in per]), wS=np.array([p[1][idxS] for p in per]),
             labW=np.array([labels(p[2], p[0], idxW, 0) for p in per]),
             labS=np.array([labels(p[2], p[1], idxS, 1) for p in per]),
             inside=np.array([p[3] for p in per]))
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(path, **F)
    info(f"{idxW[0].size} W + {idxS[0].size} S boundary faces; saved {path}")
    return F


def section_rows(F, grid):
    """Latitude of the section faces for every y0 (must be ONE grid row)."""
    YG = grid.YG.values
    ny, nx = YG.shape[1:]
    tW, jW, iW = F["idxW"]
    tS, jS, iS = F["idxS"]
    latW = 0.5 * (YG[tW, jW, iW] + YG[tW, np.minimum(jW + 1, ny - 1), iW])
    latS = 0.5 * (YG[tS, jS, iS] + YG[tS, jS, np.minimum(iS + 1, nx - 1)])
    rows = []
    for li, y0 in enumerate(F["lats"]):
        mW = (F["labW"][li] == 0) & (F["wW"][li] != 0)
        mS = (F["labS"][li] == 0) & (F["wS"][li] != 0)
        l = np.r_[latW[mW], latS[mS]]
        rows.append((float(np.median(l)), float(l.max() - l.min()), int(l.size)))
        info(f"{lat_label(y0):>4s}: section on the face row at {rows[-1][0]:7.2f}° "
             f"(spread {rows[-1][1]:.3f}°, {rows[-1][2]} faces)")
    return np.array(rows)


def check_latitude_masks(F, grid):
    """Optional: compare the section faces with ecco_v4_py.vector_calc.get_latitude_masks."""
    try:
        import ecco_v4_py as ecco
        g = ecco.get_llc_grid(grid)
        lon = np.where(grid.XC.values < 0, grid.XC.values + 360, grid.XC.values)
        for li, y0 in enumerate(F["lats"]):
            lW, lS = ecco.vector_calc.get_latitude_masks(lat_val=float(y0), yc=grid.YC, grid=g)
            pE, _ = east_point(float(y0))
            box = (lon >= WEST_LON) & (lon <= pE[0])
            refW = set(zip(*np.nonzero((np.asarray(lW.values) != 0) & box)))
            refS = set(zip(*np.nonzero((np.asarray(lS.values) != 0) & box)))
            secW = {tuple(f) for f, l, w in zip(F["idxW"].T, F["labW"][li], F["wW"][li]) if l == 0 and w}
            secS = {tuple(f) for f, l, w in zip(F["idxS"].T, F["labS"][li], F["wS"][li]) if l == 0 and w}
            ref, sec = refW | {("S",) + f for f in refS}, secW | {("S",) + f for f in secS}
            info(f"{lat_label(y0):>4s}: {len(ref & sec)} common faces, {len(sec - ref)} only here, "
                 f"{len(ref - sec)} only in get_latitude_masks (end faces may differ by 1-2)")
    except Exception as e:
        info(f"(get_latitude_masks comparison skipped: {e})")


# =============================================================================
# 6. ONE PASS OVER THE 3-D FILES: volume and heat on the boundary faces
# =============================================================================
def face_fluxes(grid, vol, heat, F, outdir=OUTDIR, rebuild=False):
    path = os.path.join(outdir, "boundary_face_fluxes.nc")
    nW, nS = F["idxW"].shape[1], F["idxS"].shape[1]
    if os.path.exists(path) and not rebuild:
        d = xr.open_dataset(path)
        if d.sizes["fW"] == nW and d.sizes["fS"] == nS:
            step("STEP 3/7  Face fluxes: loaded from cache")
            info(path)
            return d.VW.values, d.VS.values, d.HW.values, d.HS.values, d.time.values
    step("STEP 3/7  Volume and heat on the boundary faces (one pass over the 3-D files)")
    tt = np.intersect1d(vol.time.values, heat.time.values)
    info(f"{tt.size} common months ({str(tt[0])[:7]} - {str(tt[-1])[:7]})")
    idxW, idxS = tuple(F["idxW"]), tuple(F["idxS"])
    drF = grid.drF.values
    gW = drF[:, None] * grid.dyG.transpose("tile", "j", "i_g").values[idxW][None]   # (k, fW)
    gS = drF[:, None] * grid.dxG.transpose("tile", "j_g", "i").values[idxS][None]
    U = vol.UVELMASS.sel(time=tt).transpose("time", "k", "tile", "j", "i_g")
    V = vol.VVELMASS.sel(time=tt).transpose("time", "k", "tile", "j_g", "i")
    X = (heat.ADVx_TH + heat.DFxE_TH).sel(time=tt).transpose("time", "k", "tile", "j", "i_g")
    Y = (heat.ADVy_TH + heat.DFyE_TH).sel(time=tt).transpose("time", "k", "tile", "j_g", "i")
    nt, nk = tt.size, drF.size
    VW, VS = np.empty((nt, nk, nW), "f4"), np.empty((nt, nk, nS), "f4")
    HW, HS = np.empty((nt, nk, nW), "f4"), np.empty((nt, nk, nS), "f4")
    pick = lambda a, idx: np.nan_to_num(a[:, :, idx[0], idx[1], idx[2]])
    t0 = _time.time()
    bar(0, nt, t0, "starting")
    for a in range(0, nt, TIME_CHUNK):
        b = min(a + TIME_CHUNK, nt)
        sl = slice(a, b)
        VW[sl] = pick(U.isel(time=sl).values, idxW) * gW[None] / 1e6          # Sv
        VS[sl] = pick(V.isel(time=sl).values, idxS) * gS[None] / 1e6
        HW[sl] = pick(X.isel(time=sl).values, idxW) * RCP_PW                    # PW
        HS[sl] = pick(Y.isel(time=sl).values, idxS) * RCP_PW
        bar(b, nt, t0, f"{str(tt[b - 1])[:7]}")
    xr.Dataset({"VW": (("time", "k", "fW"), VW), "VS": (("time", "k", "fS"), VS),
                "HW": (("time", "k", "fW"), HW), "HS": (("time", "k", "fS"), HS)},
               coords={"time": tt},
               attrs={"VW_VS": "UVELMASS*dyG*drF, VVELMASS*dxG*drF (Sv), +x/+y positive",
                      "HW_HS": "rho0*cp*(ADV_TH+DF_TH) (PW), +x/+y positive, T_ref = 0 degC",
                      "faces": "indices in boundary_faces.npz"}).to_netcdf(path)
    info(f"saved {path}")
    return VW, VS, HW, HS, tt


def import_old_caches(F, outdir=OUTDIR, imoc_dir=OLD_IMOC_DIR, heat_dir=OLD_HEAT_DIR):
    """Build boundary_face_fluxes.nc from the earlier saved face files (no 3-D reads).
    Every new face must exist in the old face list; otherwise nothing is written."""
    f_faces = os.path.join(imoc_dir, "closed_boundary_faces.npz")
    f_vol = os.path.join(imoc_dir, "boundary_face_transports.nc")
    f_heat = os.path.join(heat_dir, "boundary_face_heat.nc")
    if not all(os.path.exists(f) for f in (f_faces, f_vol, f_heat)):
        info("old caches not found: the 3-D files will be read")
        return False
    step("STEP 3/7  Face fluxes from the earlier saved files (fast path, no 3-D reads)")
    O = dict(np.load(f_faces))

    def mapping(new, old):
        pos = {tuple(int(v) for v in f): i for i, f in enumerate(np.asarray(old).T)}
        return np.array([pos.get(tuple(int(v) for v in f), -1) for f in np.asarray(new).T])

    mW, mS = mapping(F["idxW"], O["idxW"]), mapping(F["idxS"], O["idxS"])
    miss = int((mW < 0).sum() + (mS < 0).sum())
    if miss:
        info(f"{miss} faces are not in the old files: the 3-D files will be read instead")
        return False
    info(f"all {mW.size} W + {mS.size} S faces found in the old files")
    with xr.open_dataset(f_vol) as v, xr.open_dataset(f_heat) as h:
        tt = np.intersect1d(v.time.values, h.time.values)
        VW = v.TW.sel(time=tt).transpose("time", "k", ...).values[:, :, mW].astype("f4")
        VS = v.TS.sel(time=tt).transpose("time", "k", ...).values[:, :, mS].astype("f4")
        HW = h.HW.sel(time=tt).transpose("time", "k", ...).values[:, :, mW].astype("f4")
        HS = h.HS.sel(time=tt).transpose("time", "k", ...).values[:, :, mS].astype("f4")
    path = os.path.join(outdir, "boundary_face_fluxes.nc")
    xr.Dataset({"VW": (("time", "k", "fW"), VW), "VS": (("time", "k", "fS"), VS),
                "HW": (("time", "k", "fW"), HW), "HS": (("time", "k", "fS"), HS)},
               coords={"time": tt},
               attrs={"VW_VS": "UVELMASS*dyG*drF, VVELMASS*dxG*drF (Sv), +x/+y positive",
                      "HW_HS": "rho0*cp*(ADV_TH+DF_TH) (PW), +x/+y positive, T_ref = 0 degC",
                      "faces": "indices in boundary_faces.npz",
                      "source": f"copied from {f_vol} and {f_heat}"}).to_netcdf(path)
    info(f"{tt.size} months ({str(tt[0])[:7]} - {str(tt[-1])[:7]}); saved {path}")
    return True


# =============================================================================
# 7. SURFACE FLUXES OVER THE INTERIOR OF EACH REGION
# =============================================================================
def surface_integrals(grid, F, fw, tf, tt):
    step("STEP 4/7  Surface freshwater and heat fluxes over each region")
    W = (F["inside"] * grid.rA.transpose("tile", "j", "i").values[None]).reshape(len(F["lats"]), -1)
    out = {}
    for name, da, fac in [("fw_in", fw, 1.0 / RHO0 / 1e6),      # kg m-2 s-1 -> Sv (+ into ocean)
                          ("q_surf", tf, 1e-15)]:                # W m-2 -> PW      (+ into ocean)
        if da is None or not np.isin(tt, da.time.values).all():
            out[name] = None
            info(f"{name}: not available for all months -> closure skipped")
            continue
        f = da.sel(time=tt).transpose("time", "tile", "j", "i").values.reshape(tt.size, -1)
        out[name] = (np.nan_to_num(f) @ W.T * fac).T                  # (lat, time)
        info(f"{name}: integrated over {len(F['lats'])} regions")
    return out["fw_in"], out["q_surf"]


# =============================================================================
# 8. EQUATIONS (4) AND (5), COMPONENTS, CLOSURES, UPPER CELL
# =============================================================================
def compute(grid, F, VW, VS, HW, HS, tt, fw_in, q_surf, rows):
    step("STEP 5/7  Eq. (4) psi_IO and Eq. (5) H_c for every latitude")
    Zl = np.abs(grid.Zl.values.astype(float))
    nl, nt, nk = len(F["lats"]), tt.size, Zl.size
    out = {k: np.zeros((nl, nt, nk)) for k in ("trsp_z", "psi_IO", "heat_z", "H_c")}
    comp_v = {k: np.zeros((nl, nt)) for k in ("section", "itf", "east", "other")}
    comp_h = {k: np.zeros((nl, nt)) for k in ("section", "itf", "east", "other")}
    groups = {"section": ["Section"], "itf": list(ITF_SEGS), "east": SEG_NAMES, "other": ["Top", "West"]}
    summary = []
    for li, y0 in enumerate(F["lats"]):
        wW, wS = F["wW"][li], F["wS"][li]
        tr = level_series(VW, VS, wW, wS)                      # u.n_in dz dl per level (Sv)
        hz = level_series(HW, HS, wW, wS)                      # T u.n_in ... per level (PW)
        psi = -cum_from_bottom(tr)                             # Eq. (4) at level tops
        Hc = cum_from_bottom(hz)                               # Eq. (5) at level tops
        out["trsp_z"][li], out["psi_IO"][li], out["heat_z"][li], out["H_c"][li] = tr, psi, hz, Hc
        for g, names in groups.items():
            cid = [COMP_NAMES.index(n) for n in names]
            mW, mS = np.isin(F["labW"][li], cid), np.isin(F["labS"][li], cid)
            comp_v[g][li] = level_series(VW, VS, wW * mW, wS * mS).sum(1)
            comp_h[g][li] = level_series(HW, HS, wW * mW, wS * mS).sum(1)
        pm, Hm = psi.mean(0), Hc.mean(0)
        k_m, z_c = upper_cell(pm, Zl)
        H_dp = interp_at(z_c, Zl, Hm)
        fw = np.nan if fw_in is None else fw_in[li].mean()
        q = np.nan if q_surf is None else q_surf[li].mean()
        summary.append(dict(
            lat=y0, lat_row=rows[li, 0], net_in=-pm[0], fw_in=fw, vol_residual=-pm[0] + fw,
            section=comp_v["section"][li].mean(), itf=comp_v["itf"][li].mean(),
            east=comp_v["east"][li].mean(), other=comp_v["other"][li].mean(),
            H_c0=Hm[0], q_surf=q, heat_residual=Hm[0] + q,
            H_section=comp_h["section"][li].mean(), H_itf=comp_h["itf"][li].mean(),
            z_m=Zl[k_m], psi_up=pm[k_m], z_c=z_c, H_up=Hm[0] - H_dp, H_dp=H_dp))
        s = summary[-1]
        info(f"{lat_label(y0):>4s}: net in {s['net_in']:+6.2f} Sv (FW {s['fw_in']:+.2f}, res "
             f"{s['vol_residual']:+.3f}) | H_c(0) {s['H_c0']:+.3f} PW (TFLUX {s['q_surf']:+.3f}, "
             f"res {s['heat_residual']:+.4f}) | z_m {s['z_m']:.0f} m, psi_up {s['psi_up']:+.2f} Sv")
    return dict(lats=F["lats"], lat_row=rows[:, 0], time=tt, Zl=Zl, Z=grid.Z.values,
                fw_in=fw_in, q_surf=q_surf, comp_v=comp_v, comp_h=comp_h, summary=summary, **out)


def verify(grid, vol, F, res, li=0):
    """psi_IO from the faces vs ecco_v4_py.calc_section_stf on the same masks (12 months)."""
    step("STEP 6/7  Verification against ecco_v4_py.calc_section_stf")
    try:
        import ecco_v4_py as ecco
        ds = xr.merge([grid, vol.isel(time=slice(0, 12)).load()], compat="override")
        mW = xr.zeros_like(grid.maskW.isel(k=0).transpose("tile", "j", "i_g"), dtype=float)
        mS = xr.zeros_like(grid.maskS.isel(k=0).transpose("tile", "j_g", "i"), dtype=float)
        aW, aS = mW.values.copy(), mS.values.copy()
        aW[tuple(F["idxW"])], aS[tuple(F["idxS"])] = F["wW"][li], F["wS"][li]
        ref = ecco.calc_section_stf(ds, maskW=mW.copy(data=aW), maskS=mS.copy(data=aS),
                                    section_name="verify").compute()
        d = np.nanmax(np.abs(ref.psi_moc.transpose("time", "k").values - res["psi_IO"][li, :12]))
        info(f"{lat_label(res['lats'][li])}: max |psi_IO - calc_section_stf| = {d:.2e} Sv  "
             f"-> {'OK' if d < 1e-3 else 'CHECK'}")
    except Exception as e:
        info(f"(verification skipped: {e})")


# =============================================================================
# 9. OUTPUT
# =============================================================================
def save(res, outdir=OUTDIR):
    step("STEP 7/7  Saving")
    k = np.arange(res["Zl"].size)
    dims3 = ("lat", "time", "k")
    data = {
        "psi_IO": (dims3, res["psi_IO"], {"units": "Sv", "long_name": "Eq.(4) -oint int_zb^z u.n_in dz dl",
                                          "note": "at level tops Zl; psi_IO(z=0) = -net inflow"}),
        "H_c": (dims3, res["H_c"], {"units": "PW", "long_name": "Eq.(5) rho0 cp oint int_zb^z T u.n_in dz dl",
                                    "note": "at level tops Zl; heat into Omega below z; T_ref = 0 degC"}),
        "trsp_z": (dims3, res["trsp_z"], {"units": "Sv", "long_name": "inflow per level"}),
        "heat_z": (dims3, res["heat_z"], {"units": "PW", "long_name": "heat inflow per level"}),
    }
    for g in res["comp_v"]:
        data[f"V_{g}"] = (("lat", "time"), res["comp_v"][g], {"units": "Sv", "long_name": f"{g} inflow"})
        data[f"H_{g}"] = (("lat", "time"), res["comp_h"][g], {"units": "PW", "long_name": f"{g} heat inflow"})
    for name, units in (("fw_in", "Sv"), ("q_surf", "PW")):
        if res[name] is not None:
            data[name] = (("lat", "time"), res[name], {"units": units, "long_name": f"{name} (+ into ocean)"})
    ds = xr.Dataset(data, coords={"lat": res["lats"], "lat_row": ("lat", res["lat_row"]),
                                  "time": res["time"], "k": k, "Zl": ("k", res["Zl"]),
                                  "Z": ("k", res["Z"])},
                    attrs={"region": "Indian Ocean north of the parallel lat (20E, eastern boundary "
                                     "A-G, 30N); lat_row = latitude of the native-grid face row",
                           "rho0": RHO0, "cp": CP, "ITF": "+".join(ITF_SEGS),
                           "author": "Alsumaina K N, CAS, IIT Delhi"})
    f = os.path.join(outdir, "closed_budget.nc")
    ds.to_netcdf(f)
    info(f"saved {f}")
    keys = list(res["summary"][0])
    f = os.path.join(outdir, "closed_budget_summary.csv")
    with open(f, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for s in res["summary"]:
            fh.write(",".join(f"{s[k]:.5g}" for k in keys) + "\n")
    info(f"saved {f}")
    print("\n  lat   row    net_in   -FW   vol_res |  H_c(0)  -TFLUX  heat_res |  z_m  psi_up    z_c    H_up    H_dp")
    for s in res["summary"]:
        zc = "bottom" if not np.isfinite(s["z_c"]) else f"{s['z_c']:.0f}"
        print(f"  {lat_label(s['lat']):>4s} {s['lat_row']:6.2f} {s['net_in']:+7.2f} {-s['fw_in']:+6.2f} "
              f"{s['vol_residual']:+7.3f} | {s['H_c0']:+7.3f} {-s['q_surf']:+7.3f} {s['heat_residual']:+8.4f} | "
              f"{s['z_m']:4.0f} {s['psi_up']:+7.2f} {zc:>6s} {s['H_up']:+7.3f} {s['H_dp']:+7.3f}")
    print("  net_in = -psi_IO(y0,0); vol_res = net_in + FW_in (should be ~0); heat_res = H_c(y0,0) + TFLUX "
          "(should be ~0);\n  z_m: max |mean psi_IO| above 1500 m; z_c: zero crossing below z_m; "
          "H_dp = H_c(z_c), H_up = H_c(0) - H_c(z_c).")


def run(lat_vals=LAT_VALS, outdir=OUTDIR, rebuild_faces=False, rebuild_fluxes=False):
    _T0[0] = _time.time()
    os.makedirs(outdir, exist_ok=True)
    grid, vol, heat, fw, tf = load()
    F = build_faces(grid, np.asarray(lat_vals, float), outdir, rebuild_faces)
    info("latitude of the section faces (each must lie on ONE grid row):")
    rows = section_rows(F, grid)
    if CHECK_LATITUDE_MASKS:
        info("comparison with ecco_v4_py.vector_calc.get_latitude_masks:")
        check_latitude_masks(F, grid)
    if (USE_OLD_CACHES and not rebuild_fluxes
            and not os.path.exists(os.path.join(outdir, "boundary_face_fluxes.nc"))):
        import_old_caches(F, outdir)
    VW, VS, HW, HS, tt = face_fluxes(grid, vol, heat, F, outdir, rebuild_fluxes)
    fw_in, q_surf = surface_integrals(grid, F, fw, tf, tt)
    res = compute(grid, F, VW, VS, HW, HS, tt, fw_in, q_surf, rows)
    if VERIFY_STF:
        verify(grid, vol, F, res, li=0)
    save(res, outdir)
    print(f"\nTotal time {(_time.time() - _T0[0]) / 60:.1f} min. Outputs in {outdir}")
    return res


# =============================================================================
# 10. FIGURES (journal style, all text bold)
# =============================================================================
def _plt():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.linewidth": 1.0, "mathtext.default": "bf", "pdf.fonttype": 42, "savefig.dpi": 600})
    return plt


def _save(fig, outdir, name):
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "figures", f"{name}.{ext}"), bbox_inches="tight")
    print(f"saved {os.path.join(outdir, 'figures', name)}.pdf/.png")


def make_figures(res, outdir=OUTDIR, zmax=6000):
    plt = _plt()
    lats, Zl = res["lats"], res["Zl"]
    # (1) mean psi_IO and H_c in the latitude-depth plane
    fig, axs = plt.subplots(1, 2, figsize=(180 / 25.4, 80 / 25.4), sharey=True)
    for ax, key, unit, step_, cmap, tag in [(axs[0], "psi_IO", "Sv", 2, "RdBu_r", "(a) ψ$_{IO}$(y$_0$, z), Eq. (4)"),
                                             (axs[1], "H_c", "PW", 0.1, "PuOr_r", "(b) H$_c$(y$_0$, z), Eq. (5)")]:
        m = res[key].mean(1).T                                    # (k, lat)
        lim = np.ceil(np.nanpercentile(np.abs(m), 99) / step_) * step_
        lev = np.arange(-lim, lim + step_ / 2, step_)
        cf = ax.contourf(lats, Zl, m, levels=lev, cmap=cmap, extend="both")
        ax.contour(lats, Zl, m, levels=[0], colors="k", linewidths=1.0)
        cb = fig.colorbar(cf, ax=ax, pad=0.02)
        cb.set_label(unit)
        ax.set_ylim(zmax, 0)
        ax.set_xticks(lats[::2])
        ax.set_xticklabels([lat_label(v) for v in lats[::2]])
        ax.set_xlabel("y$_0$ (southern edge of Ω)")
        ax.set_title(tag, fontsize=9.5, loc="left")
    axs[0].set_ylabel("Depth (m)")
    fig.tight_layout()
    _save(fig, outdir, "Fig_psi_IO_H_c")
    plt.show()
    # (2) volume and heat closures
    S = res["summary"]
    fig, axs = plt.subplots(1, 2, figsize=(180 / 25.4, 70 / 25.4))
    x = np.arange(len(S))
    for ax, a, b, r, unit, la, lb in [
            (axs[0], "net_in", "fw_in", "vol_residual", "Sv", "Net lateral inflow, −ψ$_{IO}$(y$_0$,0)", "Surface FW into ocean"),
            (axs[1], "H_c0", "q_surf", "heat_residual", "PW", "Lateral heat in, H$_c$(y$_0$,0)", "Surface heat flux (TFLUX)")]:
        ax.bar(x - 0.2, [s[a] for s in S], 0.4, color="#B2182B", label=la)
        ax.bar(x + 0.2, [s[b] for s in S], 0.4, color="#2166AC", label=lb)
        ax.plot(x, [s[r] for s in S], "ko-", ms=4, lw=1.2, label="Sum (residual)")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([lat_label(s["lat"]) for s in S], fontsize=7.5, rotation=45)
        ax.set_ylabel(unit)
        ax.legend(frameon=False, fontsize=7)
    axs[0].set_title("(a) Volume closure", loc="left", fontsize=9.5)
    axs[1].set_title("(b) Heat closure", loc="left", fontsize=9.5)
    fig.tight_layout()
    _save(fig, outdir, "Fig_closures")
    plt.show()


if __name__ == "__main__":
    r = run()
    make_figures(r)
