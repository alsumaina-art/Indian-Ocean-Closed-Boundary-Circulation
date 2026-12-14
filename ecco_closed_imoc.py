#!/usr/bin/env python3
"""
ecco_closed_imoc.py  (single-pass version)
==========================================
Closed-boundary Indian Ocean overturning (IMOC) from ECCO V4r4 native LLC90,
with boundary sections that follow constant latitude.

Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

Why "single pass"
-----------------
Every quantity here needs velocities only on the boundary faces (~a few
thousand of the ~210,000 W/S faces). The script therefore
  1. builds all boundary masks (cached to disk after the first run),
  2. reads UVELMASS/VVELMASS ONCE, in time chunks, keeping only the volume
     transport on the union of all boundary faces (time, k, face),
  3. computes every IMOC, segment table, ITF and southern-section series from
     that small array with matrix products (seconds).
The face transports are saved too, so later steps (heat budget, density
binning) never need to re-read the 13 GB of velocity files.

Corrections relative to the original notebook code
--------------------------------------------------
* southern, top and west boundaries are built from 1-degree pieces, so they
  follow constant latitude/longitude (one great circle from 20E,35S to
  118E,35S dips to ~47S at 69E);
* mask clean-up uses np.sign(), so faces marked twice with the same sign by
  neighbouring pieces are kept;
* an interior cell mask from the same polygon is used to close the volume
  budget with the surface freshwater flux;
* the ITF is a fixed set of eastern segments (B-C, C-D, D-E) for every lat0.

Streamfunction convention (identical to ecco_v4_py.calc_section_stf, checked
against your output): trsp_z(k) is the transport into the region at level k,
    psi_moc(k) = - sum_{m >= k} trsp_z(m)     (zero at the bottom)
    psi_moc(0) = - NET inflow
    moc        = max_k psi_moc(k)
`verify=True` repeats one latitude with calc_section_stf for a 12-month chunk.

Notebook usage
--------------
    import sys; sys.path.insert(0, "/home/phd/Downloads")
    import ecco_closed_imoc as C
    ecco_ds, fw_ds = C.load_ecco()            # or your own ecco_ds (grid + UVELMASS/VVELMASS)
    out = C.run_all(ecco_ds, fw_ds)
    stf_by_lat = out["stf_by_lat"]            # same structure as before -> your figure script works

Requires: numpy, xarray, dask, matplotlib, cartopy, ecco_v4_py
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
GRID_FILE_GLOB = os.path.join(ROOT, "ECCO_L4_GEOMETRY_LLC0090GRID_V4R4", "*.nc")
VOLFLUX_GLOB = os.path.join(ROOT, "ECCO_MASS_FLUX", "*.nc")          # UVELMASS, VVELMASS
FWFLUX_GLOB = os.path.join(ROOT, "ECCO_FWFLUX_MONTHLY", "*.nc")      # oceFWflx
OUTDIR = "/home/phd/Downloads/closed_imoc_out"

RHO_CONST = 1029.0          # ECCO V4r4 rhoConst (kg m-3)
WEST_LON = 20.0
TOP_LAT = 30.0
LAT_VALS = np.arange(-35, 31, 5)
DLON = 1.0                  # piece length along zonal boundaries (deg)
DLAT = 1.0                  # piece length along east/west boundaries (deg)
TIME_CHUNK = 12             # months per read (~0.5 GB for U+V)

# Eastern boundary polyline, south -> north (labels as in your transport table)
EAST_PTS = {
    "A": (118.0, -35.0),   # SW Australia
    "B": (127.0, -15.0),   # NW Australia
    "C": (118.0, -10.0),   # Timor Sea / south of Sumba
    "D": (104.0, -5.0),    # south of Sunda Strait
    "E": (103.0, 4.0),     # Malacca Strait
    "F": (99.0, 10.0),     # Andaman Sea / Bay of Bengal east
    "G": (99.0, 30.0),     # north-east corner
}
EAST_SEGS = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("E", "F"), ("F", "G")]
ITF_SEGS = ("B-C", "C-D", "D-E")          # fixed ITF definition
COMP_NAMES = ["Section"] + [f"{a}-{b}" for a, b in EAST_SEGS] + ["Top", "West"]


# =============================================================================
# 1. GEOMETRY (pure numpy)
# =============================================================================

def east_boundary_point(lat):
    for a, b in EAST_SEGS:
        (x1, y1), (x2, y2) = EAST_PTS[a], EAST_PTS[b]
        if min(y1, y2) <= lat <= max(y1, y2) and y1 != y2:
            t = (lat - y1) / (y2 - y1)
            return np.array([x1 + t * (x2 - x1), lat]), f"{a}-{b}"
    raise ValueError(f"latitude {lat} outside the eastern polyline")


def zonal_pieces(lat, lon_start, lon_end, dlon=DLON):
    step = dlon if lon_end > lon_start else -dlon
    lons = np.append(np.arange(lon_start, lon_end, step), lon_end)
    lons = lons[np.r_[True, np.abs(np.diff(lons)) > 1e-9]]
    return [([float(lons[i]), float(lat)], [float(lons[i + 1]), float(lat)])
            for i in range(lons.size - 1)]


def east_pieces(lat_lo, lat_hi=TOP_LAT, dlat=DLAT):
    vert = sorted({EAST_PTS[k][1] for k in EAST_PTS} | set(np.arange(-35, 30 + dlat, dlat)))
    lats = [float(v) for v in vert if lat_lo - 1e-9 <= v <= lat_hi + 1e-9]
    out = []
    for la1, la2 in zip(lats[:-1], lats[1:]):
        p1, _ = east_boundary_point(la1)
        _, seg = east_boundary_point(0.5 * (la1 + la2))
        p2, _ = east_boundary_point(la2)
        out.append(((la1, la2), seg, p1.tolist(), p2.tolist()))
    return out


def west_pieces(lat_lo, lat_hi=TOP_LAT, dlat=DLAT):
    lats = np.append(np.arange(lat_hi, lat_lo, -dlat), lat_lo)
    return [((float(lats[i + 1]), float(lats[i])), [WEST_LON, float(lats[i])],
             [WEST_LON, float(lats[i + 1])]) for i in range(lats.size - 1)]


def region_polygon(lat0):
    pE, _ = east_boundary_point(lat0)
    poly = [(WEST_LON, lat0), tuple(pE)]
    for k in EAST_PTS:
        if lat0 < EAST_PTS[k][1] <= TOP_LAT:
            poly.append(EAST_PTS[k])
    poly += [(WEST_LON, TOP_LAT), (WEST_LON, lat0)]
    return np.array(poly)


def inside_polygon(lon, lat, lat0):
    from matplotlib.path import Path
    pts = np.column_stack([np.ravel(lon), np.ravel(lat)])
    return Path(region_polygon(lat0)).contains_points(pts).reshape(np.shape(lon))


# =============================================================================
# 2. NUMERICAL CORE (pure numpy, tested offline)
# =============================================================================

def sgn(a):
    """Sign mask: +1/-1 where non-zero, 0 elsewhere (faces marked twice kept)."""
    return np.sign(np.nan_to_num(a))


def face_union(masks_W, masks_S):
    """Indices of all faces that are non-zero in any of the masks."""
    anyW = np.zeros_like(masks_W[0], dtype=bool)
    anyS = np.zeros_like(masks_S[0], dtype=bool)
    for m in masks_W:
        anyW |= (m != 0)
    for m in masks_S:
        anyS |= (m != 0)
    return np.nonzero(anyW), np.nonzero(anyS)


def weights_on_faces(mask, idx):
    return np.asarray(mask)[idx].astype("f8")


def first_label(comp_masks, combined, idx):
    """For each union face, index of the first component (COMP_NAMES order)
    that marks it and is non-zero in the combined mask; -1 otherwise."""
    lab = np.full(idx[0].size, -1, dtype=int)
    comb = np.asarray(combined)[idx] != 0
    for c, m in enumerate(comp_masks):
        if m is None:
            continue
        hit = (np.asarray(m)[idx] != 0) & comb & (lab < 0)
        lab[hit] = c
    return lab


def extract_faces(U, V, idxW, idxS, gW, gS):
    """U, V: (nt, nk, tile, j, i). Returns transports (nt, nk, nface) in Sv,
    with gW = dyG*drF and gS = dxG*drF evaluated on the faces (nk, nface)."""
    TW = np.nan_to_num(U[:, :, idxW[0], idxW[1], idxW[2]]) * gW[None] / 1e6
    TS = np.nan_to_num(V[:, :, idxS[0], idxS[1], idxS[2]]) * gS[None] / 1e6
    return TW.astype("f4"), TS.astype("f4")


def stf_from_faces(TW, TS, wW, wS):
    """trsp_z (t,k), psi_moc (t,k), moc (t) for one boundary (weights on faces)."""
    trsp = np.einsum("tkf,f->tk", TW, wW) + np.einsum("tkf,f->tk", TS, wS)
    psi = -np.flip(np.cumsum(np.flip(trsp, axis=1), axis=1), axis=1)
    return trsp, psi, psi.max(axis=1)


# =============================================================================
# 3. LOADING
# =============================================================================

def load_ecco(grid_glob=GRID_FILE_GLOB, vol_glob=VOLFLUX_GLOB, fw_glob=FWFLUX_GLOB):
    grid = xr.open_dataset(sorted(glob.glob(grid_glob))[0])
    vol = xr.open_mfdataset(sorted(glob.glob(vol_glob)), combine="by_coords",
                            data_vars="minimal", coords="minimal", compat="override",
                            chunks={"time": TIME_CHUNK})
    for v in ("UVELMASS", "VVELMASS"):
        if v not in vol:
            raise KeyError(f"{v} not found in {vol_glob}: point VOLFLUX_GLOB to the "
                           "OCEAN_3D_VOLUME_FLUX files")
    ecco_ds = xr.merge([grid, vol[["UVELMASS", "VVELMASS"]]], compat="override")
    fw_files = sorted(glob.glob(fw_glob))
    fw_ds = (xr.open_mfdataset(fw_files, combine="by_coords", data_vars="minimal",
                               coords="minimal", compat="override") if fw_files else None)
    print(f"ecco_ds: {ecco_ds.sizes['time']} months; FW flux files: {len(fw_files)}")
    return ecco_ds, fw_ds


# =============================================================================
# 4. MASKS (built once, cached to disk)
# =============================================================================

def _line(ecco, p1, p2, ecco_ds):
    _, mW, mS = ecco.get_section_line_masks(list(p1), list(p2), ecco_ds)
    return (mW.transpose("tile", "j", "i_g").values.astype("f8"),
            mS.transpose("tile", "j_g", "i").values.astype("f8"))


def build_all_masks(ecco_ds, lat_vals=LAT_VALS):
    """All component masks for every lat0, as numpy arrays (tile, j, i)."""
    import ecco_v4_py as ecco
    shpW = ecco_ds.maskW.isel(k=0).transpose("tile", "j", "i_g").shape
    shpS = ecco_ds.maskS.isel(k=0).transpose("tile", "j_g", "i").shape
    zW, zS = np.zeros(shpW), np.zeros(shpS)
    t0 = _time.time()

    east, west = [], []
    for (la1, la2), seg, p1, p2 in east_pieces(-35.0):
        east.append((la1, seg, *_line(ecco, p1, p2, ecco_ds)))
    for (la1, la2), p1, p2 in west_pieces(-35.0):
        west.append((la1, *_line(ecco, p1, p2, ecco_ds)))
    topW, topS = zW.copy(), zS.copy()
    for p1, p2 in zonal_pieces(TOP_LAT, EAST_PTS["G"][0], WEST_LON):
        w, s = _line(ecco, p1, p2, ecco_ds)
        topW += w
        topS += s
    print(f"  fixed pieces done ({_time.time() - t0:.0f} s)")

    itfW, itfS = zW.copy(), zS.copy()
    for la1, seg, w, s in east:
        if seg in ITF_SEGS:
            itfW += w
            itfS += s

    lon = ecco_ds.XC.values
    lon = np.where(lon < 0, lon + 360, lon)
    wet = ecco_ds.maskC.isel(k=0).values.astype(bool)
    try:
        med = ecco.get_basin_mask("med", ecco_ds.maskC.isel(k=0)).values.astype(bool)
    except Exception:
        med = np.zeros_like(wet)

    per_lat = {}
    for lat0 in lat_vals:
        lat0 = float(lat0)
        comps = {n: None for n in COMP_NAMES}
        pE, _ = east_boundary_point(lat0)
        sW, sS = zW.copy(), zS.copy()
        for p1, p2 in zonal_pieces(lat0, WEST_LON, pE[0]):
            w, s = _line(ecco, p1, p2, ecco_ds)
            sW += w
            sS += s
        comps["Section"] = (sW, sS)
        for la1, seg, w, s in east:
            if la1 >= lat0 - 1e-9:
                W0, S0 = comps[seg] if comps[seg] is not None else (zW.copy(), zS.copy())
                comps[seg] = (W0 + w, S0 + s)
        comps["Top"] = (topW, topS)
        wW, wS = zW.copy(), zS.copy()
        for la1, w, s in west:
            if la1 >= lat0 - 1e-9:
                wW += w
                wS += s
        comps["West"] = (wW, wS)
        combW = sgn(sum(c[0] for c in comps.values() if c is not None))
        combS = sgn(sum(c[1] for c in comps.values() if c is not None))
        inside = inside_polygon(lon, ecco_ds.YC.values, lat0) & wet & ~med
        per_lat[lat0] = dict(maskW=combW, maskS=combS, comps=comps, inside=inside)
        print(f"  masks north of {lat0:+.0f}° ({_time.time() - t0:.0f} s)")
    return per_lat, sgn(itfW), sgn(itfS)


def masks_to_faces(per_lat, itfW, itfS):
    """Compress everything to weights/labels on the union of boundary faces."""
    lats = sorted(per_lat)
    idxW, idxS = face_union([per_lat[l]["maskW"] for l in lats] + [itfW],
                            [per_lat[l]["maskS"] for l in lats] + [itfS])
    F = dict(lats=np.array(lats), idxW=np.array(idxW), idxS=np.array(idxS),
             itf_wW=weights_on_faces(itfW, idxW), itf_wS=weights_on_faces(itfS, idxS))
    F["wW"] = np.array([weights_on_faces(per_lat[l]["maskW"], idxW) for l in lats])
    F["wS"] = np.array([weights_on_faces(per_lat[l]["maskS"], idxS) for l in lats])
    F["labW"] = np.array([first_label([None if c is None else c[0] for c in per_lat[l]["comps"].values()],
                                      per_lat[l]["maskW"], idxW) for l in lats])
    F["labS"] = np.array([first_label([None if c is None else c[1] for c in per_lat[l]["comps"].values()],
                                      per_lat[l]["maskS"], idxS) for l in lats])
    F["inside"] = np.array([per_lat[l]["inside"] for l in lats])
    F["maskW"] = np.array([per_lat[l]["maskW"] for l in lats], dtype="i1")
    F["maskS"] = np.array([per_lat[l]["maskS"] for l in lats], dtype="i1")
    print(f"  union of boundary faces: {len(idxW[0])} W + {len(idxS[0])} S")
    return F


def get_faces(ecco_ds, outdir=OUTDIR, lat_vals=LAT_VALS, rebuild=False):
    """Load cached face definitions or build them (slow part, done once)."""
    path = os.path.join(outdir, "closed_boundary_faces.npz")
    if os.path.exists(path) and not rebuild:
        F = dict(np.load(path))
        if np.allclose(F["lats"], np.asarray(lat_vals, dtype=float)):
            print(f"Loaded boundary faces from {path}")
            return F
    print("Building boundary masks (first run only) ...")
    per_lat, itfW, itfS = build_all_masks(ecco_ds, lat_vals)
    F = masks_to_faces(per_lat, itfW, itfS)
    np.savez_compressed(path, **F)
    print(f"  saved {path}")
    return F


# =============================================================================
# 5. SINGLE PASS OVER THE VELOCITY FILES
# =============================================================================

def get_face_transports(ecco_ds, F, outdir=OUTDIR, rebuild=False):
    """(time, k, face) volume transports on all boundary faces, read once."""
    path = os.path.join(outdir, "boundary_face_transports.nc")
    if os.path.exists(path) and not rebuild:
        ds = xr.open_dataset(path)
        if ds.sizes["fW"] == F["idxW"].shape[1] and ds.sizes["fS"] == F["idxS"].shape[1]:
            print(f"Loaded face transports from {path}")
            return ds.TW.values, ds.TS.values, ds.time.values
    idxW, idxS = tuple(F["idxW"]), tuple(F["idxS"])
    drF = ecco_ds.drF.values
    gW = drF[:, None] * ecco_ds.dyG.transpose("tile", "j", "i_g").values[idxW][None, :]
    gS = drF[:, None] * ecco_ds.dxG.transpose("tile", "j_g", "i").values[idxS][None, :]
    U = ecco_ds.UVELMASS.transpose("time", "k", "tile", "j", "i_g")
    V = ecco_ds.VVELMASS.transpose("time", "k", "tile", "j_g", "i")
    nt = ecco_ds.sizes["time"]
    TW = np.empty((nt, drF.size, len(idxW[0])), "f4")
    TS = np.empty((nt, drF.size, len(idxS[0])), "f4")
    t0 = _time.time()
    for a in range(0, nt, TIME_CHUNK):
        b = min(a + TIME_CHUNK, nt)
        TW[a:b], TS[a:b] = extract_faces(U.isel(time=slice(a, b)).values,
                                         V.isel(time=slice(a, b)).values,
                                         idxW, idxS, gW, gS)
        el = _time.time() - t0
        print(f"  months {a:3d}-{b - 1:3d} of {nt}  ({el:.0f} s, ~{el / b * (nt - b):.0f} s left)")
    tvals = ecco_ds.time.values
    xr.Dataset({"TW": (("time", "k", "fW"), TW), "TS": (("time", "k", "fS"), TS)},
               coords={"time": tvals, "Z": ("k", ecco_ds.Z.values)},
               attrs={"units": "Sv", "note": "UVELMASS*dyG*drF and VVELMASS*dxG*drF on "
                                             "boundary faces; face indices in closed_boundary_faces.npz"}
               ).to_netcdf(path)
    print(f"  saved {path}")
    return TW, TS, tvals


def freshwater_in(fw_ds, F, ecco_ds):
    """Surface freshwater flux into the ocean over each closed region (Sv), (lat, time)."""
    if fw_ds is None:
        return None
    if "oceFWflx" in fw_ds:
        f = fw_ds.oceFWflx                              # kg m-2 s-1, + into ocean
    elif "EXFempmr" in fw_ds:
        f = -fw_ds.EXFempmr * RHO_CONST                 # E-P-R (m/s, + up) -> + into ocean
    else:
        print("  no oceFWflx/EXFempmr found; skipping freshwater check")
        return None
    f = f.transpose("time", "tile", "j", "i").values.reshape(f.sizes["time"], -1)
    W = (F["inside"] * ecco_ds.rA.transpose("tile", "j", "i").values[None]).reshape(len(F["lats"]), -1)
    return (np.nan_to_num(f) @ W.T.astype("f8") / RHO_CONST / 1e6).T      # (lat, time)


# =============================================================================
# 6. DIAGNOSTICS AND OUTPUT
# =============================================================================

def segment_table(lat0, TWm, TSm, wW, wS, labW, labS):
    """Time-mean full-depth transport per boundary segment (each face once)."""
    tW = (TWm.sum(0) * wW)            # per face, Sv
    tS = (TSm.sum(0) * wS)
    print(f"\n=== closed region north of {lat0:+.0f}° ===")
    print(f"{'segment':<10}{'faces':>7}{'transport (Sv, + = in)':>26}")
    for c, name in enumerate(COMP_NAMES):
        nf = int((labW == c).sum() + (labS == c).sum())
        if nf:
            print(f"{name:<10}{nf:>7}{tW[labW == c].sum() + tS[labS == c].sum():>26.3f}")
    net = tW.sum() + tS.sum()
    print(f"{'NET':<10}{'':>7}{net:>26.3f}")
    return net


def to_stf_dataset(trsp, psi, moc, tvals, Z, name):
    k = np.arange(Z.size)
    return xr.Dataset({"trsp_z": (("time", "k"), trsp), "psi_moc": (("time", "k"), psi),
                       "moc": (("time",), moc)},
                      coords={"time": tvals, "k": k, "Z": ("k", Z)},
                      attrs={"name": name, "units": "Sv",
                             "convention": "psi_moc(k) = -sum_{m>=k} trsp_z(m); psi_moc(0) = -NET inflow"})


def verify_with_ecco(ecco_ds, F, lat_index, TW, TS):
    """Compare with ecco_v4_py.calc_section_stf for the first 12 months."""
    import ecco_v4_py as ecco
    shpW = ecco_ds.maskW.isel(k=0).transpose("tile", "j", "i_g")
    shpS = ecco_ds.maskS.isel(k=0).transpose("tile", "j_g", "i")
    mW = xr.zeros_like(shpW, dtype=float).copy(data=F["maskW"][lat_index].astype(float))
    mS = xr.zeros_like(shpS, dtype=float).copy(data=F["maskS"][lat_index].astype(float))
    ref = ecco.calc_section_stf(ecco_ds.isel(time=slice(0, 12)), maskW=mW, maskS=mS,
                                section_name="verify").compute()
    _, psi, _ = stf_from_faces(TW[:12], TS[:12], F["wW"][lat_index], F["wS"][lat_index])
    d = np.nanmax(np.abs(ref.psi_moc.transpose("time", "k").values - psi))
    print(f"\nVerification vs calc_section_stf (lat {F['lats'][lat_index]:+.0f}°, 12 months): "
          f"max |dpsi| = {d:.2e} Sv  -> {'OK' if d < 1e-3 else 'CHECK SIGN/CONVENTION'}")
    return d


def _style():
    import logging
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "font.size": 12, "axes.linewidth": 1.5,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.default": "bf"})
    return plt


def _bold(fig):
    for ax in fig.get_axes():
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight("bold")


def fig_boundary_map(plt, ecco_ds, F, li, outdir):
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    lat0 = F["lats"][li]
    fig = plt.figure(figsize=(10, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([15, 132, -50, 38], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="0.85", zorder=0)
    ax.coastlines(lw=0.7)
    ins = F["inside"][li].astype(bool)
    ax.scatter(ecco_ds.XC.values[ins], ecco_ds.YC.values[ins], s=1.5, c="#85c1e9",
               transform=ccrs.PlateCarree())
    XGW = ecco_ds.XG.values; YCW = ecco_ds.YC.values
    XCS = ecco_ds.XC.values; YGS = ecco_ds.YG.values
    for m, X, Y in [(F["maskW"][li], XGW, YCW), (F["maskS"][li], XCS, YGS)]:
        s = m != 0
        ax.scatter(X[s], Y[s], s=8, c=np.where(m[s] > 0, "#1e8449", "#c0392b"),
                   transform=ccrs.PlateCarree())
    ax.plot([15, 132], [lat0, lat0], "k--", lw=1, transform=ccrs.PlateCarree())
    gl = ax.gridlines(draw_labels=True, lw=0.4, alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"weight": "bold"}
    ax.set_title(f"Closed boundary north of {lat0:+.0f}° (green +1, red -1; dots = interior)")
    fig.savefig(os.path.join(outdir, f"boundary_map_lat{int(lat0):+03d}.png"))
    plt.close(fig)


def fig_imoc(plt, stf_by_lat, outdir):
    lats = sorted(stf_by_lat)
    Z = stf_by_lat[lats[0]].Z.values
    psi = np.array([stf_by_lat[l].psi_moc.mean("time").values for l in lats])
    lim = np.nanpercentile(np.abs(psi), 98)
    fig, ax = plt.subplots(figsize=(9, 6))
    cf = ax.contourf(lats, -Z, psi.T, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r", extend="both")
    cs = ax.contour(lats, -Z, psi.T, levels=np.arange(-30, 31, 2), colors="k", linewidths=0.6)
    ax.clabel(cs, fmt="%d", fontsize=8)
    ax.set_ylim(6000, 0)
    ax.set_xlabel("Southern-boundary latitude (°N)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Closed-boundary IMOC, time mean (Sv)")
    fig.colorbar(cf, ax=ax).set_label("Sv", fontweight="bold")
    _bold(fig)
    fig.savefig(os.path.join(outdir, "imoc_closed_timemean.png"))
    plt.close(fig)


def fig_timeseries(plt, tvals, itf, south, net, fwin, lat0, outdir):
    import pandas as pd
    sm = lambda x: pd.Series(x).rolling(12, center=True).mean().values
    fig, axs = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, constrained_layout=True)
    axs[0].plot(tvals, itf, color="#c0392b", lw=0.8, alpha=0.5)
    axs[0].plot(tvals, sm(itf), color="#c0392b", lw=2.4, label="ITF (B-C + C-D + D-E)")
    axs[0].plot(tvals, -south, color="#2471a3", lw=0.8, alpha=0.5)
    axs[0].plot(tvals, sm(-south), color="#2471a3", lw=2.4,
                label=f"Outflow across {lat0:+.0f}° (sign flipped)")
    axs[0].set_ylabel("Transport (Sv)")
    axs[0].legend(frameon=False)
    axs[0].grid(alpha=0.3)
    axs[1].plot(tvals, sm(net), "k", lw=2.4, label="NET boundary inflow")
    if fwin is not None:
        axs[1].plot(tvals, sm(-fwin), "--", color="#27ae60", lw=2.4, label="-(surface FW into ocean)")
    axs[1].axhline(0, color="0.5", lw=0.8)
    axs[1].set_ylabel("Sv (12-month mean)")
    axs[1].legend(frameon=False)
    axs[1].grid(alpha=0.3)
    fig.suptitle(f"Closed region north of {lat0:+.0f}°", fontweight="bold")
    _bold(fig)
    fig.savefig(os.path.join(outdir, f"timeseries_lat{int(lat0):+03d}.png"))
    plt.close(fig)


# =============================================================================
# 7. DRIVER
# =============================================================================

def run_all(ecco_ds, fw_ds=None, lat_vals=LAT_VALS, outdir=OUTDIR, verify=True,
            map_lats=(-35, -15, 0), rebuild_masks=False, rebuild_transports=False):
    os.makedirs(outdir, exist_ok=True)
    T0 = _time.time()
    F = get_faces(ecco_ds, outdir, lat_vals, rebuild=rebuild_masks)
    TW, TS, tvals = get_face_transports(ecco_ds, F, outdir, rebuild=rebuild_transports)
    Z = ecco_ds.Z.values
    TWm, TSm = TW.mean(0), TS.mean(0)

    itf_trsp, itf_psi, itf_moc = stf_from_faces(TW, TS, F["itf_wW"], F["itf_wS"])
    itf = itf_trsp.sum(1)
    to_stf_dataset(itf_trsp, itf_psi, itf_moc, tvals, Z, "ITF").to_netcdf(
        os.path.join(outdir, "ITF_stf.nc"))
    print(f"\nITF (B-C + C-D + D-E) time mean = {itf.mean():.2f} Sv")

    fwin_all = freshwater_in(fw_ds, F, ecco_ds)
    plt = _style()
    stf_by_lat, rows = {}, []
    for li, lat0 in enumerate(F["lats"]):
        lat0 = float(lat0)
        wW, wS = F["wW"][li], F["wS"][li]
        net_mean = segment_table(lat0, TWm, TSm, wW, wS, F["labW"][li], F["labS"][li])
        trsp, psi, moc = stf_from_faces(TW, TS, wW, wS)
        stf = to_stf_dataset(trsp, psi, moc, tvals, Z, f"IMOC_closed_north_of_{lat0:g}")
        stf_by_lat[lat0] = stf
        stf.to_netcdf(os.path.join(outdir, f"imoc_closed_north_of_{lat0:+05.1f}.nc"))

        sec = F["labW"][li] == 0, F["labS"][li] == 0
        s_trsp, _, _ = stf_from_faces(TW, TS, wW * sec[0], wS * sec[1])
        south = s_trsp.sum(1)
        net = trsp.sum(1)
        fwin = None if fwin_all is None else fwin_all[li]
        fw_mean = np.nan if fwin is None else fwin.mean()
        print(f"NET = {net_mean:+.3f} Sv | -psi(0) = {-psi[:, 0].mean():+.3f} | "
              f"-FW_in = {-fw_mean:+.3f} | closure error = {net_mean + fw_mean:+.3f} Sv")
        rows.append((lat0, net_mean, -fw_mean, south.mean(), moc.mean()))
        xr.Dataset({"itf": ("time", itf), "south": ("time", south), "net": ("time", net),
                    **({"fw_in": ("time", fwin)} if fwin is not None else {}),
                    "trsp_z_south": (("time", "k"), s_trsp)},
                   coords={"time": tvals, "Z": ("k", Z)}).to_netcdf(
            os.path.join(outdir, f"transports_north_of_{lat0:+05.1f}.nc"))
        if lat0 in map_lats:
            fig_boundary_map(plt, ecco_ds, F, li, outdir)
            fig_timeseries(plt, tvals, itf, south, net, fwin, lat0, outdir)

    if verify:
        verify_with_ecco(ecco_ds, F, 0, TW, TS)
    fig_imoc(plt, stf_by_lat, outdir)
    print("\n lat0   NET(Sv)  -FW_in(Sv)  closure  south(Sv)  mean moc(Sv)")
    for lat0, net, mfw, so, mo in rows:
        print(f"{lat0:5.0f} {net:+8.3f} {mfw:+10.3f} {net - mfw:+8.3f} {so:+9.2f} {mo:10.2f}")
    print(f"\nTotal time {(_time.time() - T0) / 60:.1f} min. Outputs in {outdir}")
    return dict(stf_by_lat=stf_by_lat, itf=itf, faces=F, TW=TW, TS=TS, time=tvals, summary=rows)


if __name__ == "__main__":
    ds, fw = load_ecco()
    run_all(ds, fw)
