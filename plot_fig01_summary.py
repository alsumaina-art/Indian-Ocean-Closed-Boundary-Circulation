"""
Combined 3-panel journal figure:
 (a) Study-region map (I–A–B–C–D–E–F–G–H) with ITF pathways and full-depth volume & heat transports
 (b) 3-D layered volume and heat budget block north of 35°S with dashed full-depth meridional slice
 (c) Enlarged meridional slice (0–6000 m, compressed below 1000 m) showing the overturning cells
     (ITF, subtropical gyre cell to about 950 m, STC, CEC, and clockwise equatorial roll).

The time mean uses all 312 months (January 1992 – December 2017), weighted by month length, as
Figs. 6 and 7, so the lateral heat input into the region north of 35°S is H_c(35°S, 0) = +0.005 PW
and the surface heat loss is 0.012 PW (Fig. 7a). The ± values in (a) are one standard deviation of the monthly values over
the same months. Checks are printed.
"""
import glob
import os

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrow, FancyArrowPatch, ConnectionPatch
from matplotlib.lines import Line2D
import matplotlib.transforms as mtransforms
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

# =====================================================
# 0. Files, settings & shared style
# =====================================================
# Same corrected outputs as Figs. 3, 6 and 7 (ecco_closed_budget.py), so every number agrees
BUDGET_DIR = "/home/phd/Downloads/closed_budget_out"
GRID_GLOB = "/home/phd/Downloads/ECCO_V4r4_PODAAC/ECCO_L4_GEOMETRY_LLC0090GRID_V4R4/*.nc"
LAT0 = -35.0
LAYER_Z = [200.0, 3000.0]
Z_BOTTOM_LABEL = 6000
OUT = os.path.join(BUDGET_DIR, "figures", f"Fig_combined_IO_budget_cells_{LAT0:g}")
BUDGET_FILE = "/home/phd/Downloads/closed_budget_out/closed_budget.nc"   # H_c used for Fig. 6
MONTHS = "all"                     # "all" = all 312 months (Jan 1992 – Dec 2017, as Fig. 6) or "closure" (310)
WEIGHT = "days"                    # "days" (month-length weighted, as Figs. 6 and 7) or "equal"
MONTH_FIRST, MONTH_LAST = "1992-02", "2017-11"
HC0_REF = 0.005                    # H_c(35°S, 0) in Figs. 6a and 7a (312 months, weighted), PW, for the check

WEST_LON, TOP_LAT = 20.0, 30.0
EAST = {"A": (118.0, -35.0), "B": (127.0, -15.0), "C": (118.0, -10.0), "D": (104.0, -5.0),
        "E": (103.0, 4.0), "F": (99.0, 10.0), "G": (99.0, 30.0)}
PT = {"I": (WEST_LON, -35.0), **EAST, "H": (WEST_LON, TOP_LAT)}
COMP_NAMES = ["Section", "A-B", "B-C", "C-D", "D-E", "E-F", "F-G", "Top", "West"]
ITF_SEGS = ["B-C", "C-D", "D-E"]
EAST_SEGS = ["A-B", "B-C", "C-D", "D-E", "E-F", "F-G"]
PASSAGES = {"A-B": ("A–B", "W Australia"), "B-C": ("B–C", "Timor/Savu"),
            "C-D": ("C–D", "Lombok/Bali/Sunda"), "D-E": ("D–E", "Malacca"),
            "E-F": ("E–F", ""), "F-G": ("F–G", "")}
RHO_CP_PW = 1029.0 * 3994.0 * 1e-15 * 1e6

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9.5,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.15,
    "mathtext.default": "bf",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

# Unified color palette across panels (a), (b), and (c) (zero orange)
C_IN   = "#D90429"   # bright crimson-red (IMOC into region)
C_OUT  = "#0077B6"   # bright cobalt-blue (IMOC out of region)
C_VERT = "#1B263B"   # deep midnight-navy (IMOC between layers)
C_FW   = "#009E73"   # bright emerald-teal (surface volume flux)
C_HEAT = "#B45309"   # rich warm amber-bronze (heat transport)
ITF_C  = "#5B2C6F"   # deep royal-violet (ITF inflow)
PATH_C = "#8E44AD"   # bright amethyst-purple (ITF pathways)


def east_lon(lat):
    pts = list(EAST.values())
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if min(y1, y2) <= lat <= max(y1, y2) and y1 != y2:
            return x1 + (lat - y1) / (y2 - y1) * (x2 - x1)
    raise ValueError(lat)


def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


def fmt(v, unit, base=2, signed=True):
    a = abs(v)
    nd = base
    if 0 < a < 10 ** (-base):
        nd = min(int(np.ceil(-np.log10(a))) + 1, 6)
    s = f"{v:+.{nd}f}" if signed else f"{a:.{nd}f}"
    return f"{s} {unit}"


def pw(v, signed=True):
    return fmt(v, "PW", 2, signed)


def sv(v, signed=False):
    return fmt(v, "Sv", 1, signed)


def wmean(ts):
    """Month-length weighted mean over the selected months (weights W, set in section 1)."""
    return float(np.sum(np.asarray(ts) * W))


def pm(ts, unit, nd=2):
    sd = ts.std(ddof=1) if np.size(ts) > 1 else 0.0
    return f"{wmean(ts):.{nd}f} ± {sd:.{nd}f} {unit}"


def apm(ts, unit, nd=2):
    sd = ts.std(ddof=1) if np.size(ts) > 1 else 0.0
    return f"{abs(wmean(ts)):.{nd}f} ± {sd:.{nd}f} {unit}"


# =====================================================
# 1. Load faces, transports, heat & grid (single pass)
# =====================================================
F = dict(np.load(os.path.join(BUDGET_DIR, "boundary_faces.npz")))
lat_vals = F["lats"]
li = int(np.argmin(np.abs(lat_vals - LAT0)))
LAT0 = float(lat_vals[li])
wW, wS, labW, labS = F["wW"][li], F["wS"][li], F["labW"][li], F["labS"][li]

with xr.open_dataset(os.path.join(BUDGET_DIR, "boundary_face_fluxes.nc")) as v:
    h = v                                                  # VW, VS (Sv) and HW, HS (PW) in one file
    tt = v.time.values
    if MONTHS == "closure":                                # select by calendar month, as in Fig. 6
        ym_ = tt.astype("datetime64[M]")
        tt = tt[(ym_ >= np.datetime64(MONTH_FIRST)) & (ym_ <= np.datetime64(MONTH_LAST))]
        if tt.size != 310:
            raise ValueError(f"{tt.size} months selected, expected 310 - check the time axis")
    VW_3d = v.VW.sel(time=tt).transpose("time", "k", ...).values.astype(float)   # (time, k, faceW)
    VS_3d = v.VS.sel(time=tt).transpose("time", "k", ...).values.astype(float)   # (time, k, faceS)
    HW_3d = h.HW.sel(time=tt).transpose("time", "k", ...).values.astype(float)
    HS_3d = h.HS.sel(time=tt).transpose("time", "k", ...).values.astype(float)

VW_3d, VS_3d, HW_3d, HS_3d = (np.nan_to_num(a) for a in (VW_3d, VS_3d, HW_3d, HS_3d))
W = (pd.DatetimeIndex(tt.astype("datetime64[M]")).days_in_month.values.astype(float) if WEIGHT == "days"
     else np.ones(len(tt)))
W = W / W.sum()                                         # weights over the selected months, sum to 1
VWm, VSm = np.tensordot(W, VW_3d, axes=(0, 0)), np.tensordot(W, VS_3d, axes=(0, 0))   # (k, face)
HWm, HSm = np.tensordot(W, HW_3d, axes=(0, 0)), np.tensordot(W, HS_3d, axes=(0, 0))
VW_col, VS_col = VW_3d.sum(axis=1), VS_3d.sum(axis=1)   # depth-integrated (time, face)
HW_col, HS_col = HW_3d.sum(axis=1), HS_3d.sum(axis=1)
YRS = f"{pd.Timestamp(tt[0]):%b %Y} – {pd.Timestamp(tt[-1]):%b %Y}"
print(f"{len(tt)} months ({YRS}), weights: {'month length' if WEIGHT == 'days' else 'equal'}, "
      f"region north of {lat_label(LAT0)}")

grid = xr.open_dataset(sorted(glob.glob(GRID_GLOB))[0])
Zl = np.abs(grid["Zl"].values.astype(float))
drF = grid["drF"].values.astype(float)
nk = Zl.size
assert VWm.shape[0] == nk, f"{VWm.shape[0]} levels in transports vs {nk} in grid"


def masks(name):
    c = COMP_NAMES.index(name)
    return (labW == c) & (wW != 0), (labS == c) & (wS != 0)


def series_col(names, AW, AS):
    out = np.zeros(AW.shape[0])
    for n in names:
        mW, mS = masks(n)
        out += AW[:, mW] @ wW[mW] + AS[:, mS] @ wS[mS]
    return out


def prof(names, AW, AS):
    out = np.zeros(nk)
    for n in names:
        mW, mS = masks(n)
        out += AW[:, mW] @ wW[mW] + AS[:, mS] @ wS[mS]
    return out


# Time series for Panel (a)
V_itf, H_itf = series_col(ITF_SEGS, VW_col, VS_col), series_col(ITF_SEGS, HW_col, HS_col)
V_sec, H_sec = series_col(["Section"], VW_col, VS_col), series_col(["Section"], HW_col, HS_col)
others_a = [n for n in COMP_NAMES if n not in ITF_SEGS + ["Section"]]
V_oth, H_oth = series_col(others_a, VW_col, VS_col), series_col(others_a, HW_col, HS_col)
V_net, H_net = V_itf + V_sec + V_oth, H_itf + H_sec + H_oth

# Profiles & layers for Panel (b)
OTHER_B = [n for n in COMP_NAMES if n not in EAST_SEGS + ["Section"]]
prof_sec, prof_itf, prof_oth = (prof(n, VWm, VSm) for n in (["Section"], EAST_SEGS, OTHER_B))
h_sec, h_itf, h_oth = (prof(n, HWm, HSm) for n in (["Section"], EAST_SEGS, OTHER_B))

tot = prof_sec + prof_itf + prof_oth
heat_tot = h_sec + h_itf + h_oth
up = np.flip(np.cumsum(np.flip(tot)))
Hc = np.flip(np.cumsum(np.flip(heat_tot)))
H_lat = float(Hc[0])
FW = float(up[0])

# surface heat flux (TFLUX over the region, + into ocean) and H_c(y0, 0) from closed_budget.nc
Q = None
with xr.open_dataset(os.path.join(BUDGET_DIR, "closed_budget.nc")) as d:
    lb = int(np.argmin(np.abs(d.lat.values - LAT0)))
    if "q_surf" in d:
        Q = float(np.sum(d.q_surf.isel(lat=lb).sel(time=tt).values * W))
    Hc0_file = float(np.sum(d.H_c.isel(lat=lb, k=0).sel(time=tt).values * W))
print(f"check: H_c(y0, 0) from the faces {H_lat:+.4f} PW, from closed_budget.nc {Hc0_file:+.4f} PW "
      f"(Fig. 6a: {HC0_REF:+.3f} PW); surface flux {Q if Q is not None else float('nan'):+.4f} PW")
if abs(H_lat - HC0_REF) > 0.0015:
    print("  WARNING: H_c differs from Fig. 6a - use the same MONTHS/WEIGHT as Fig. 6 (see table below)")

print(f"box: lateral heat input H_c = {H_lat:+.4f} PW, surface flux = "
      f"{Q if Q is not None else float('nan'):+.4f} PW, net inflow = {FW:+.3f} Sv")

# ---- H_c(35°S, 0) in closed_budget.nc for every time-mean option (shows where 0.002 / 0.009 come from) ----
if os.path.exists(BUDGET_FILE):
    with xr.open_dataset(BUDGET_FILE) as d:
        hb = d.H_c.sel(lat=LAT0, method="nearest").isel(k=0).values.astype(float)
        ymb = d.time.values.astype("datetime64[M]")
    days_b = pd.DatetimeIndex(ymb).days_in_month.values.astype(float)
    print(f"H_c({lat_label(LAT0)}, 0) in closed_budget.nc for each option (Fig. 6a: {HC0_REF:+.3f} PW):")
    for mo in ("all", "closure"):
        use = np.ones(ymb.size, bool) if mo == "all" else \
            (ymb >= np.datetime64(MONTH_FIRST)) & (ymb <= np.datetime64(MONTH_LAST))
        for wt in ("equal", "days"):
            ww = np.where(use, days_b if wt == "days" else 1.0, 0.0)
            v_ = np.nansum(hb * ww) / ww.sum()
            flag = "  <- this figure" if (mo, wt) == (MONTHS, WEIGHT) else ""
            print(f"   MONTHS={mo:<8s} WEIGHT={wt:<6s} {v_:+.4f} PW{flag}")
print(f"(a) ITF {wmean(V_itf):+.2f} Sv {wmean(H_itf):+.3f} PW | section {wmean(V_sec):+.2f} Sv "
      f"{wmean(H_sec):+.3f} PW | net {wmean(V_net):+.3f} Sv {wmean(H_net):+.4f} PW")

k_int = sorted({int(np.argmin(np.abs(Zl - z))) for z in LAYER_Z})
edges = [0] + k_int + [nk]
nL = len(edges) - 1
layer_names = {2: ["Upper", "Deep"], 3: ["Upper", "Intermediate", "Deep"],
               4: ["Surface", "Upper", "Intermediate", "Deep"]}.get(nL, [f"Layer {i + 1}" for i in range(nL)])
wet = np.flatnonzero(np.abs(tot) > 0)
bot_depth = float(Zl[wet.max()] + drF[wet.max()]) if wet.size else 6000.0
_nom = [0.0] + [float(z) for z in LAYER_Z] + [float(Z_BOTTOM_LABEL)]

layers = []
for n, (k0, k1) in enumerate(zip(edges[:-1], edges[1:])):
    layers.append(dict(
        name=layer_names[n], z0=_nom[n], z1=_nom[n + 1], z0_model=Zl[k0],
        z1_model=(Zl[k1] if k1 < nk else bot_depth),
        sec=prof_sec[k0:k1].sum(), itf=prof_itf[k0:k1].sum(), oth=prof_oth[k0:k1].sum(),
        w_top=up[k0], h_top=Hc[k0], h_lat=heat_tot[k0:k1].sum(),
        h_sec=h_sec[k0:k1].sum(), h_itf=h_itf[k0:k1].sum(), h_oth=h_oth[k0:k1].sum()))

# =====================================================
# 2. Combined Figure Layout:
#    Top:          Panel (a) Compact Study-region map
#    Bottom-Left:  Panel (b) 3-D Budget Block
#    Bottom-Right: Panel (c) 0–6000 m Overturning Cells
# =====================================================
fig = plt.figure(figsize=(215 / 25.4, 212 / 25.4), facecolor="white")

# Compact top panel (a), cleanly aligned bottom panels (b) & (c)
ax_a = fig.add_axes([0.115, 0.560, 0.805, 0.385], projection=ccrs.PlateCarree())
ax_b = fig.add_axes([0.000, 0.020, 0.600, 0.520])    # panel (b) enlarged
ax_c = fig.add_axes([0.700, 0.150, 0.290, 0.275])    # panel (c) reduced

# =====================================================
# 3. PANEL (a): Study-region map (compact, clean alignments)
# =====================================================
EXTENT = [14, 142, -50, 35]
FS_A = dict(tick=8.8, box=8.8, point=9.6, ocean=10.5, cont=10.0, land=8.2,
            sea=8.2, small=7.2, pointer=7.5, itf=9.2)
pc = ccrs.PlateCarree()


def halo(w=1.8, a=0.92):
    return [pe.Stroke(linewidth=w, foreground="white", alpha=a), pe.Normal()]


def parallel(lat, lon0, lon1, n=200):
    return np.column_stack([np.linspace(lon0, lon1, n), np.full(n, float(lat))])


def smooth_a(pts, n_iter=3):
    p = np.asarray(pts, float)
    for _ in range(n_iter):
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[0], np.column_stack([q, r]).reshape(-1, 2), p[-1]])
    return p


def current_a(ax, pts, color, lw=1.35, ls="-", head=1.8, z=6):
    s = smooth_a(pts)
    d = np.cumsum(np.hypot(*np.diff(s[::-1], axis=0).T))
    k = max(len(s) - 1 - (np.searchsorted(d, head) + 1), 0)
    ax.plot(s[:k + 1, 0], s[:k + 1, 1], color=color, lw=lw, ls=ls,
            solid_capstyle="round", dash_capstyle="round", transform=pc, zorder=z,
            path_effects=halo(lw + 1.3))
    ann = ax.annotate("", xy=s[-1], xytext=s[k],
                      xycoords=pc._as_mpl_transform(ax), textcoords=pc._as_mpl_transform(ax),
                      arrowprops=dict(arrowstyle="-|>", mutation_scale=4.5 * lw + 3.5,
                                      color=color, lw=lw, shrinkA=0, shrinkB=0), zorder=z + 1)
    ann.arrow_patch.set_path_effects(halo(lw + 1.3))


def tag_a(ax, x, y, txt, color, fs=None):
    ax.text(x, y, txt, color=color, fontsize=fs or FS_A["itf"], fontweight="bold", ha="center",
            va="center", transform=pc, zorder=9, path_effects=halo(2.0))


def place_a(ax, x, y, txt, kind="land", fs=None, rot=0):
    ax.text(x, y, txt, fontsize=fs or FS_A["land"], fontweight="bold", rotation=rot,
            ha="center", va="center", color="#2B2B2B" if kind == "land" else "#1F4E79",
            fontstyle="normal" if kind == "land" else "italic",
            transform=pc, zorder=8.5, path_effects=halo(1.8, 0.8))


def pointer_a(ax, txt, target, text_xy, color):
    ax.annotate(txt, xy=target, xytext=text_xy,
                xycoords=pc._as_mpl_transform(ax), textcoords=pc._as_mpl_transform(ax),
                fontsize=FS_A["pointer"], fontweight="bold", color=color, ha="center",
                va="center", zorder=10, path_effects=halo(2.0),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.75, shrinkA=1.5,
                                shrinkB=0.8, connectionstyle="arc3,rad=0.12"))


def block_arrow_a(ax, x, y, dx, dy, color, w=1.7, hw=4.0, hl=3.0):
    ax.add_patch(FancyArrow(
        x, y, dx, dy, width=w, head_width=hw, head_length=hl, length_includes_head=True,
        facecolor=color, edgecolor="white", linewidth=0.9, transform=pc, zorder=10))


def box_a(ax, xy, txt, color, txt_color, ha="center", fs=None):
    ax.text(*xy, txt, fontsize=fs or FS_A["box"], fontweight="bold", color=txt_color, ha=ha,
            va="center", linespacing=1.20, transform=pc, zorder=11,
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=color, lw=1.15, alpha=0.97))


ax_a.set_extent(EXTENT, crs=pc)
ax_a.set_facecolor("#FFFFFF")
ax_a.spines["geo"].set_linewidth(1.2)

south = parallel(LAT0, WEST_LON, east_lon(LAT0))
east_pts = [np.asarray(P, float) for P in EAST.values() if P[1] > LAT0]
top = parallel(TOP_LAT, EAST["G"][0], WEST_LON)
outline = np.vstack([south] + east_pts + [top, [[WEST_LON, LAT0]]])

ax_a.add_patch(Polygon(outline, closed=True, facecolor="#D6EAF8", edgecolor="none",
                       transform=pc, zorder=0.5))
ax_a.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#D5D8DC", zorder=1)
ax_a.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.55, edgecolor="#4D4D4D", zorder=2)

gl = ax_a.gridlines(draw_labels=True, xlocs=np.arange(20, 141, 20), ylocs=np.arange(-40, 31, 10),
                    linewidth=0.35, color="#8C8C8C", alpha=0.7, linestyle=(0, (2, 3)), zorder=1.5,
                    x_inline=False, y_inline=False)
gl.top_labels = gl.right_labels = False
gl.xformatter = LongitudeFormatter(degree_symbol="°")
gl.yformatter = LatitudeFormatter(degree_symbol="°")
gl.xlabel_style = gl.ylabel_style = {"fontsize": FS_A["tick"], "fontweight": "bold", "color": "#111111"}
gl.xpadding = gl.ypadding = 4

for lat in lat_vals:
    if lat == LAT0 or lat >= TOP_LAT:
        continue
    sec = parallel(lat, WEST_LON, east_lon(lat))
    ax_a.plot(sec[:, 0], sec[:, 1], color="#3B5F8F", lw=1.2, solid_capstyle="butt",
              transform=pc, zorder=6.5, path_effects=halo(2.2))

ax_a.plot(np.r_[outline[:, 0], outline[0, 0]], np.r_[outline[:, 1], outline[0, 1]],
          color="#1B2631", lw=1.9, solid_joinstyle="round", transform=pc, zorder=7,
          path_effects=halo(3.2))

PT_LAB_OFF = {"I": (-3.2, -2.5), "A": (0.9, -2.8), "B": (1.2, -2.2), "C": (-0.6, 1.6),
              "D": (-3.4, -1.8), "E": (1.1, 0.4), "F": (-3.6, 0.6), "G": (1.1, 0.7),
              "H": (-3.2, 0.9)}
for name, (x, y) in PT.items():
    ax_a.plot(x, y, "o", ms=4.8, mfc="white", mec="#1B2631", mew=1.2, transform=pc, zorder=8)
    dx, dy = PT_LAB_OFF[name]
    ax_a.text(x + dx, y + dy, name, fontsize=FS_A["point"], fontweight="bold", color="#1B2631",
              transform=pc, zorder=9, path_effects=halo(2.2))

# ITF pathways (electric violet / amethyst)
PATH_LS = (0, (1.4, 1.2))
current_a(ax_a, [(119.5, 4.0), (118.6, 0.0), (117.8, -3.5)], ITF_C)
current_a(ax_a, [(117.6, -4.5), (116.4, -6.8), (115.8, -10.0)], ITF_C)
current_a(ax_a, [(129.0, -3.5), (127.0, -6.0), (125.2, -8.0), (123.2, -10.8)], ITF_C)
current_a(ax_a, [(105.5, -12.6), (97.0, -12.2), (88.0, -11.8)], ITF_C, lw=1.9)
tag_a(ax_a, 97.5, -10.1, "ITF", ITF_C)
current_a(ax_a, [(86.0, -10.4), (72.0, -10.6), (60.0, -11.1), (51.5, -12.4)], PATH_C, lw=1.4, ls=PATH_LS)
current_a(ax_a, [(50.0, -11.6), (46.0, -10.4), (42.2, -9.0)], PATH_C, lw=1.2, ls=PATH_LS)
current_a(ax_a, [(44.5, -13.0), (42.5, -17.5), (38.5, -23.5), (34.0, -28.5),
                 (29.0, -33.0), (23.5, -35.6)], PATH_C, lw=1.4, ls=PATH_LS)
current_a(ax_a, [(52.0, -15.5), (50.6, -22.0), (47.5, -26.8), (40.0, -30.2)], PATH_C, lw=1.2, ls=PATH_LS)
current_a(ax_a, [(21.5, -37.2), (17.5, -36.2), (15.0, -33.5)], PATH_C, lw=1.4, ls=PATH_LS)
tag_a(ax_a, 17.8, -40.8, "Agulhas\nleakage", ITF_C, fs=FS_A["small"])
pointer_a(ax_a, "Makassar Str.", (118.4, -1.0), (109.5, 2.8), ITF_C)
pointer_a(ax_a, "Lombok Str.", (115.8, -8.8), (112.0, -4.0), ITF_C)
pointer_a(ax_a, "Ombai Str.", (125.0, -8.4), (133.5, -1.6), ITF_C)
pointer_a(ax_a, "Timor Pass.", (126.0, -11.0), (135.2, -12.2), ITF_C)

# Full-depth transport arrows inside region
IN_TAIL, IN_VEC, IN_BOX = (121.5, -13.4), (-13.5, -0.8), (106.0, -19.2)
block_arrow_a(ax_a, *IN_TAIL, *IN_VEC, C_IN)
box_a(ax_a, IN_BOX, f"{apm(V_itf, 'Sv', 1)}\n{apm(H_itf, 'PW')}", C_IN, "#7A0000")

OUT_X, OUT_LEN, OUT_BOX = 78.0, 7.5, (81.4, -30.6)
sgn = 1.0 if wmean(V_sec) > 0 else -1.0
y0_a = LAT0 + (0.0 if sgn > 0 else OUT_LEN) + 0.4
block_arrow_a(ax_a, OUT_X, y0_a, 0.0, sgn * OUT_LEN, C_OUT)
box_a(ax_a, OUT_BOX, f"{apm(V_sec, 'Sv', 1)}\n{apm(H_sec, 'PW')}", C_OUT, "#0B1F5C", ha="left")

# Geography labels (cleanly separated)
place_a(ax_a, 27.0, 10.0, "AFRICA", fs=FS_A["cont"])
place_a(ax_a, 133.0, -25.5, "AUSTRALIA", fs=FS_A["cont"])
place_a(ax_a, 80.0, 32.5, "ASIA", fs=FS_A["cont"])
place_a(ax_a, 45.5, 23.0, "Arabia")
place_a(ax_a, 78.0, 21.0, "India")
place_a(ax_a, 46.6, -19.5, "Madagascar", fs=FS_A["small"], rot=70)
place_a(ax_a, 100.4, 0.2, "Sumatra", fs=FS_A["small"], rot=-50)
place_a(ax_a, 110.5, -7.3, "Java", fs=FS_A["small"], rot=-8)
place_a(ax_a, 114.6, 0.8, "Borneo", fs=FS_A["small"])
place_a(ax_a, 121.8, -2.5, "Sulawesi", fs=FS_A["small"], rot=-60)
place_a(ax_a, 138.8, -6.2, "New Guinea", fs=FS_A["small"], rot=-18)
place_a(ax_a, 72.0, -4.0, "INDIAN OCEAN", kind="sea", fs=FS_A["ocean"])
place_a(ax_a, 64.0, 14.5, "Arabian Sea", kind="sea", fs=FS_A["sea"])
place_a(ax_a, 89.0, 14.5, "Bay of Bengal", kind="sea", fs=FS_A["sea"])
place_a(ax_a, 136.5, 9.0, "Pacific Ocean", kind="sea", fs=FS_A["sea"])
place_a(ax_a, 128.5, -5.6, "Banda Sea", kind="sea", fs=FS_A["small"])
place_a(ax_a, 34.0, -46.5, "Southern Ocean", kind="sea", fs=FS_A["sea"])

# (a) placed cleanly outside top-left of map frame so it never collides with point H
ax_a.text(-0.075, 1.035, "(a)", transform=ax_a.transAxes, ha="left", va="bottom",
          fontsize=13.5, fontweight="bold", color="#1B2631")


# =====================================================
# 4. PANEL (b): 3-D Budget Block (bottom-left, zero label collisions)
# =====================================================
ax_b.set_aspect("equal")
ax_b.axis("off")

FS_VAL, FS_NAME, FS_SUB, FS_KEY, FS_MAP = 8.8, 10.4, 8.4, 8.4, 8.0
LON0_B, LON1_B, LAT_N_B = 20.0, 130.0, 30.0
Wd, Hd = 12.8, 7.5
dv = np.array([5.8, 5.3])
h = Hd / nL
band = ["#F0F7FC", "#DCECF8", "#C2DFF3", "#A4CEEC"]
EDGE = "#1F2D3D"
u_in = dv / np.hypot(*dv)

dlat_b = LAT_N_B - LAT0
mapT = mtransforms.Affine2D(np.array([
    [Wd / (LON1_B - LON0_B), dv[0] / dlat_b, -LON0_B * Wd / (LON1_B - LON0_B) - LAT0 * dv[0] / dlat_b],
    [0.0, dv[1] / dlat_b, -LAT0 * dv[1] / dlat_b],
    [0.0, 0.0, 1.0]])) + ax_b.transData


def poly_b(pts, **kw):
    p_ = Polygon(pts, closed=True, **kw)
    ax_b.add_patch(p_)
    return p_


for n in range(nL):
    y0, y1 = -n * h, -(n + 1) * h
    col = band[min(n, len(band) - 1)]
    poly_b([(0, y0), (Wd, y0), (Wd, y1), (0, y1)], fc=col, ec=EDGE, lw=1.1, zorder=1)
    poly_b([(Wd, y0), (Wd + dv[0], y0 + dv[1]), (Wd + dv[0], y1 + dv[1]), (Wd, y1)],
           fc=col, ec=EDGE, lw=1.1, zorder=1)

top_pts = [(0, 0), (Wd, 0), (Wd + dv[0], dv[1]), (dv[0], dv[1])]
poly_b(top_pts, fc="#FFFFFF", ec="none", zorder=2)
clip_b = poly_b(top_pts, fc="none", ec="none", zorder=0)

region_b = np.array([(LON0_B, LAT0)] + [p_ for p_ in EAST.values() if p_[1] > LAT0 or p_[0] > LON0_B]
                    + [(LON0_B, LAT_N_B)])
poly_b(region_b, fc="#C8E6FA", ec="none", transform=mapT, zorder=2.1)

land_b = list(cfeature.LAND.with_scale("50m").geometries())
for g_ in land_b:
    x0_, y0_, x1_, y1_ = g_.bounds
    if x1_ < LON0_B - 5 or x0_ > LON1_B + 5 or y1_ < LAT0 - 5 or y0_ > LAT_N_B + 5:
        continue
    for pg in (g_.geoms if hasattr(g_, "geoms") else [g_]):
        pl = poly_b(np.asarray(pg.exterior.coords), fc="#EAEDED", ec="#2E4053", lw=0.4,
                    transform=mapT, zorder=2.3)
        pl.set_clip_path(clip_b)

for lat in lat_vals:
    if LAT0 < lat < LAT_N_B:
        ax_b.plot([LON0_B, east_lon(lat)], [lat, lat], color="#2E86C1", lw=0.7, alpha=0.85,
                  transform=mapT, zorder=2.5)
ax_b.plot(*np.vstack([region_b, region_b[:1]]).T, color="#1B2631", lw=1.6, transform=mapT, zorder=2.8,
          solid_joinstyle="round")
poly_b(top_pts, fc="none", ec=EDGE, lw=1.1, zorder=3)


def current_b(pts, color, lw=1.3, ls="-"):
    s_ = smooth_a(pts)
    ax_b.plot(s_[:-2, 0], s_[:-2, 1], color=color, lw=lw, ls=ls, transform=mapT, zorder=2.9,
              solid_capstyle="round", dash_capstyle="round")
    ax_b.annotate("", xy=s_[-1], xytext=s_[-3], xycoords=mapT, textcoords=mapT, zorder=2.95,
                  arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=7.5 + 2.5 * lw,
                                  shrinkA=0, shrinkB=0))


current_b([(119.5, 4.0), (118.6, 0.0), (117.8, -3.5)], ITF_C)
current_b([(117.6, -4.5), (116.4, -6.8), (115.8, -10.0)], ITF_C)
current_b([(129.0, -3.5), (127.0, -6.0), (125.2, -8.0), (123.2, -10.8)], ITF_C)
current_b([(113.0, -12.6), (100.0, -12.3), (86.0, -11.8)], ITF_C, lw=1.8)
current_b([(84.0, -11.0), (70.0, -11.3), (56.0, -12.5)], PATH_C, lw=1.3, ls=(0, (1.6, 1.4)))
current_b([(48.0, -15.0), (42.0, -22.0), (34.0, -29.0), (27.0, -34.0)], PATH_C, lw=1.3,
          ls=(0, (1.6, 1.4)))


def mtext_b(lon, lat, txt, fs=FS_MAP, col="#1B2631", style="normal"):
    ax_b.text(lon, lat, txt, transform=mapT, fontsize=fs, fontweight="bold", color=col,
              ha="center", va="center", fontstyle=style, zorder=3.2, path_effects=halo(2.0))


mtext_b(107.0, -8.0, "ITF", fs=FS_MAP + 1.0, col=ITF_C)
mtext_b(29.0, 8.0, "AFRICA")
mtext_b(78.5, 19.0, "INDIA")
mtext_b(123.0, -26.0, "AUSTRALIA")
mtext_b(53.0, 12.0, "AS", col="#0B5394", style="italic")
mtext_b(89.0, 14.0, "BoB", col="#0B5394", style="italic")
mtext_b(78.0, -26.0, "Indian Ocean", fs=FS_MAP + 0.5, col="#0B5394", style="italic")

for lat in (LAT0, 0.0, LAT_N_B):
    x_, y_ = ax_b.transData.inverted().transform(mapT.transform((LON0_B, lat)))
    ax_b.text(x_ - 0.22, y_, lat_label(lat), ha="right", va="center", fontsize=FS_SUB,
              fontweight="bold", color="#1F2D3D")
for lon in (40, 80, 120):
    x_, y_ = ax_b.transData.inverted().transform(mapT.transform((lon, LAT_N_B)))
    ax_b.text(x_, y_ + 0.14, f"{lon}°E", ha="center", va="bottom", fontsize=FS_SUB,
              fontweight="bold", color="#1F2D3D")

Tmax = max(max(abs(L["sec"]), abs(L["itf"]), abs(L["w_top"])) for L in layers)
Hmax = max([abs(H_lat), abs(Q or 0)] + [abs(L[k]) for L in layers for k in ("h_top", "h_sec", "h_itf")] + [1e-6])


def _arrow_b(x, y, dx, dy, w, col, z=5):
    ax_b.add_patch(FancyArrow(x, y, dx, dy, width=w, head_width=1.8 * w + 0.22, head_length=0.50,
                              length_includes_head=True, fc=col, ec="white", lw=0.8, zorder=z))


def varrow_b(x, y, dx, dy, T, col, z=5):
    _arrow_b(x, y, dx, dy, 0.20 + 0.54 * abs(T) / Tmax, col, z)


def harrow_b(x, y, dx, dy, q, z=5):
    _arrow_b(x, y, dx, dy, 0.20 + 0.48 * abs(q) / Hmax, C_HEAT, z)


def lab_b(x, y, txt, col, ha="left", va="center", fs=FS_VAL):
    ax_b.text(x, y, txt, ha=ha, va=va, fontsize=fs, fontweight="bold", color=col, zorder=9,
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=1.05))


def directed_b(x, y, d, L_, T, draw):
    d = np.asarray(d, float)
    s_ = 1.0 if T > 0 else -1.0
    tail = np.array([x, y]) - s_ * d * L_ / 2
    draw(*tail, *(s_ * d * L_), T)


SL = 1.65
XE0, XE1 = Wd + 0.5 * dv[0], Wd + dv[0] + 0.15
for n, L in enumerate(layers):
    yc = -(n + 0.5) * h
    directed_b(1.35, yc, u_in, SL, L["sec"],
               lambda *a: varrow_b(*a[:4], a[4], C_IN if L["sec"] > 0 else C_OUT))
    directed_b(3.00, yc, u_in, SL, L["h_sec"], lambda *a: harrow_b(*a))
    lab_b(4.15, yc + 0.43, sv(L["sec"]), C_IN if L["sec"] > 0 else C_OUT)
    lab_b(4.15, yc - 0.43, pw(L["h_sec"]), C_HEAT)
    if not (abs(L["itf"]) < 1e-9 and abs(L["h_itf"]) < 1e-9):
        ys = yc + (XE0 - Wd) / dv[0] * dv[1]
        for dy_, T, kind, col, txt in [
                (0.42, L["itf"], "v", C_IN if L["itf"] > 0 else C_OUT, sv(L["itf"])),
                (-0.42, L["h_itf"], "h", C_HEAT, pw(L["h_itf"]))]:
            y_ = ys + dy_
            xm, Lx = 0.5 * (XE0 + XE1), XE1 - XE0
            if kind == "v":
                directed_b(xm, y_, (-1, 0), Lx, T, lambda *a: varrow_b(*a[:4], a[4], col))
            else:
                directed_b(xm, y_, (-1, 0), Lx, T, lambda *a: harrow_b(*a))
            lab_b(XE1 + 0.30, y_, txt, col)
    ax_b.text(-0.35, yc + 0.60, L["name"], ha="right", va="center", fontsize=FS_NAME,
              fontweight="bold", color="#1B2631")
    ax_b.text(-0.35, yc, f"{L['z0']:.0f}–{L['z1']:.0f} m", ha="right", va="center",
              fontsize=FS_SUB, fontweight="bold", color="#2C3E50")
    ax_b.text(-0.35, yc - 0.60, f"heat in {pw(L['h_lat'])}", ha="right", va="center",
              fontsize=FS_SUB, fontweight="bold", color=C_HEAT)

# Inter-layer vertical arrows positioned cleanly at right edge of front face (zero overlap)
XT = 11.95
for n, L in enumerate(layers[1:], start=1):
    w, hw, y = L["w_top"], L["h_top"], -n * h
    directed_b(XT, y, (0, 1), 1.42, w, lambda *a: varrow_b(*a[:4], a[4], C_VERT, z=6))
    lab_b(XT - 0.90, y + 0.42, sv(w), C_VERT, ha="right")
    lab_b(XT - 0.90, y - 0.42, f"{'↑' if hw > 0 else '↓'} {pw(hw, signed=False)}", C_HEAT, ha="right")

xs, ys0 = ax_b.transData.inverted().transform(mapT.transform((66.0, 10.0)))
LS = dv[1] + 2.05 - ys0
_arrow_b(xs - 0.36, ys0, 0, LS, 0.30, C_FW, z=7)
Q_show = Q if Q is not None else -H_lat
if Q_show < 0:
    harrow_b(xs + 0.36, ys0, 0, LS, Q_show, z=7)
else:
    harrow_b(xs + 0.36, ys0 + LS, 0, -LS, Q_show, z=7)
ax_b.text(xs - 0.85, dv[1] + 1.72, f"Net inflow {FW:.2f} Sv (≈ E−P−R)", ha="right", va="center",
          fontsize=FS_VAL, fontweight="bold", color=C_FW, zorder=9)
ax_b.text(xs - 0.85, dv[1] + 1.04,
          f"Surface heat {'loss' if Q_show < 0 else 'gain'} {fmt(Q_show, 'PW', 3, signed=False)}",
          ha="right", va="center", fontsize=FS_VAL, fontweight="bold", color=C_HEAT, zorder=9)

ax_b.text(0.5 * Wd, -Hd - 0.36, f"Southern section ({lat_label(LAT0)})", ha="center", va="top",
          fontsize=FS_NAME, fontweight="bold", color="#1B2631")
ax_b.text(Wd + dv[0] + 0.30, -Hd + dv[1] - 0.55, "Eastern boundary\n(ITF passages)", ha="left",
          va="top", fontsize=FS_SUB, fontweight="bold", color="#1F2D3D", linespacing=1.15)

# Spacious 2-row key with zero label collision
key = [(C_IN, "Into region"), (C_OUT, "Out of region"), (C_VERT, "Between layers"),
       (C_FW, "Surface volume flux"), (C_HEAT, "Heat transport (PW, rel. 0 °C)")]
kx0, ky0 = -2.2, -Hd - 1.75
row1_x = [0.0, 6.2, 12.6]
row2_x = [0.0, 8.2]
for i, (c, t) in enumerate(key):
    kx = kx0 + (row1_x[i] if i < 3 else row2_x[i - 3])
    ky = ky0 - (i // 3) * 0.92
    _arrow_b(kx, ky, 0.95, 0, 0.22, c, z=5)
    ax_b.text(kx + 1.20, ky, t, va="center", ha="left", fontsize=FS_KEY, fontweight="bold",
              color="#1B2631")

# Full-depth meridional slice in (b) -> zoomed into Panel (c)
SLICE_LON, SLICE_D = 86.0, Hd
xs0 = (SLICE_LON - LON0_B) / (LON1_B - LON0_B) * Wd
slice_pts = [(xs0, 0), (xs0 + dv[0], dv[1]), (xs0 + dv[0], dv[1] - SLICE_D), (xs0, -SLICE_D)]
poly_b(slice_pts, fc="#FFFFFF", ec="none", alpha=0.35, zorder=4.8)
poly_b(slice_pts, fc="none", ec="#00838F", lw=1.35, ls=(0, (3.5, 2)), zorder=4.9)
ax_b.text(xs0 + dv[0] + 0.35, dv[1] + 0.12, "(c)", ha="left", va="bottom", fontsize=FS_NAME,
          fontweight="bold", color="#00838F", zorder=9)
ax_b.text(-4.5, dv[1] + 2.45, "(b)", ha="left", va="top", fontsize=13.5, fontweight="bold",
          color="#1B2631")

ax_b.set_xlim(-4.7, Wd + dv[0] + 3.8)
ax_b.set_ylim(-Hd - 3.25, dv[1] + 2.65)


# =====================================================
# 5. PANEL (c): 0–6000 m Overturning Cells (bottom-right)
# =====================================================
CL0, CL1 = -35.5, 14.5
Z_KNOTS_M = np.array([0.0, 500.0, 1000.0, 6000.0])
Z_KNOTS_P = np.array([0.0, 0.68,  0.82,   1.00])     # compressed below 1000 m
z_map = lambda z: np.interp(np.asarray(z, float), Z_KNOTS_M, Z_KNOTS_P)
ZMX = 1.0
CDX, CDZ = 1.6, 0.065

C_ITF2  = "#1D4ED8"   # bright royal-cobalt blue (ITF)
C_GYRE  = "#00ACC1"   # luminous cyan-teal (Subtropical gyre cell)
C_STC   = "#E53935"   # bright vermilion-red (Subtropical cell)
C_CEC   = "#7E22CE"   # rich deep violet-purple (Cross-equatorial cell)
C_ROLL  = "#00C853"   # bright emerald-green (Equatorial roll)

CELLS = [
    dict(
        name="CEC",
        color=C_CEC,
        lw=4.4,
        arrows=(0.06, 0.24, 0.45, 0.67, 0.87),
        closed=True,
        pts=[
            (10.0, 34), (5.5, 34), (3.6, 38), (2.6, 70), (1.4, 100),
            (0.0, 104), (-1.4, 100), (-2.6, 70), (-3.6, 38), (-5.5, 34),
            (-15.0, 34), (-25.0, 34), (-29.5, 44), (-30.8, 95),
            (-30.5, 225), (-27.0, 390), (-18.0, 460), (-8.0, 465),
            (2.0, 420), (8.0, 310), (10.5, 165), (10.8, 65), (10.0, 34)
        ],
    ),
    dict(
        name="STC",
        color=C_STC,
        lw=4.1,
        arrows=(0.12, 0.36, 0.62, 0.86),
        closed=True,
        pts=[
            (-5.5, 68), (-15.5, 68), (-25.5, 68), (-27.8, 108),
            (-26.8, 238), (-22.0, 368), (-15.5, 398), (-9.5, 368),
            (-6.2, 245), (-5.2, 120), (-5.5, 68)
        ],
    ),
    # Subtropical gyre cell: extends to just above 1000 m (deepest point ~950 m)
    dict(
        name="gyre",
        color=C_GYRE,
        lw=3.8,
        arrows=(0.15, 0.42, 0.66, 0.88),
        closed=True,
        pts=[
            (-32.2, 34), (-34.2, 34), (-35.2, 110), (-35.2, 480), (-35.0, 800),
            (-34.2, 950), (-33.0, 900), (-32.3, 700), (-32.0, 400), (-32.0, 140),
            (-32.0, 75), (-32.2, 34)
        ],
    ),
    dict(
        name="Roll",
        color=C_ROLL,
        lw=3.5,
        arrows=(0.18, 0.68),
        closed=True,
        pts=[
            (-2.1, 24), (0.0, 18), (2.1, 24), (2.4, 46),
            (2.0, 70), (0.0, 75), (-2.0, 70), (-2.4, 46), (-2.1, 24)
        ],
    ),
    dict(
        name="ITF",
        color=C_ITF2,
        lw=3.9,
        arrows=(0.25, 0.60, 0.96),
        closed=False,
        pts=[(-7.0, 10), (-20.0, 10), (-35.2, 10)],
    ),
]

CLABELS = {
    "gyre": ("Subtropical\ngyre cell", (-31.6, 820), "left", 7.0),
    "CEC":  ("Cross-equatorial cell (CEC)", (-11.5, 575), "center", 7.6),
    "STC":  ("Subtropical cell (STC)", (-16.2, 235), "center", 7.6),
    "Roll": ("Equatorial\nroll", (0.0, 155), "center", 7.3),
    "ITF":  ("ITF", (-6.2, 10), "left", 7.6),
}

CPROC = [
    (-30.5, "Subduction"),
    (-5.8, "Upwelling (STC)"),
    (10.5, "Upwelling\n(Somalia/Oman)"),
]


def csmooth(pts, closed, n_iter=4):
    p_ = np.asarray(pts[:-1] if closed else pts, float)
    for _ in range(n_iter):
        nxt = np.roll(p_, -1, 0) if closed else p_[1:]
        cur = p_ if closed else p_[:-1]
        q_, r_ = 0.75 * cur + 0.25 * nxt, 0.25 * cur + 0.75 * nxt
        mid = np.column_stack([q_, r_]).reshape(-1, 2)
        p_ = mid if closed else np.vstack([p_[0], mid, p_[-1]])
    return np.vstack([p_, p_[:1]]) if closed else p_


def cshade(color, f):
    c_ = np.array(mpl.colors.to_rgb(color))
    return tuple(c_ * (1 + f)) if f < 0 else tuple(c_ + (1 - c_) * f)


def tube_c(axc, c_):
    s_raw = csmooth(c_["pts"], c_["closed"])
    s_ = np.column_stack([s_raw[:, 0], z_map(s_raw[:, 1])])
    lw_, col = c_["lw"], c_["color"]
    axc.plot(s_[:, 0] + 0.30, s_[:, 1] + 0.012, color="black", lw=lw_ + 1.6, alpha=0.10,
             solid_capstyle="round", zorder=4)
    axc.plot(s_[:, 0], s_[:, 1], color=cshade(col, -0.38), lw=lw_ + 1.5,
             solid_capstyle="round", zorder=5)
    axc.plot(s_[:, 0], s_[:, 1], color=col, lw=lw_,
             solid_capstyle="round", zorder=5.1)
    axc.plot(s_[:, 0] - 0.05, s_[:, 1] - 0.004 * lw_, color=cshade(col, 0.58), lw=lw_ * 0.30,
             alpha=0.92, solid_capstyle="round", zorder=5.2)

    d_ = np.r_[0, np.cumsum(np.hypot(np.diff(s_[:, 0]) / (CL1 - CL0), np.diff(s_[:, 1]) / ZMX))]
    for f_ in c_["arrows"]:
        i_ = min(max(int(np.searchsorted(d_, f_ * d_[-1])), 1), len(s_) - 1)
        a_, b_ = s_[i_ - 1], s_[min(i_ + 1, len(s_) - 1)]
        for ms, cc, z_ in [(4.2 * lw_ + 11.5, cshade(col, -0.38), 5.3), (4.2 * lw_ + 5.5, col, 5.4)]:
            axc.add_patch(FancyArrowPatch(a_, b_, arrowstyle="-|>", mutation_scale=ms, color=cc,
                                          lw=0, zorder=z_))


def ctxt(axc, x, z_m, txt, color, fs=8.3, ha="center"):
    axc.text(x, float(z_map(z_m)), txt, color=color, fontsize=fs, fontweight="bold",
             ha=ha, va="center", zorder=9, linespacing=1.05, path_effects=halo(2.8, 1.0))


def lat_fmt(v):
    return "EQ" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


ax_c.set_xlim(CL0 - 0.2, CL1 + CDX + 0.3)
ax_c.set_ylim(ZMX + 0.016, -CDZ - 0.015)
ax_c.axis("off")

grad = np.linspace(0, 1, 256)[:, None]
ax_c.imshow(grad, extent=[CL0, CL1, ZMX, 0], aspect="auto", zorder=0.5, interpolation="bicubic",
            cmap=mpl.colors.LinearSegmentedColormap.from_list("sea", ["#FFFFFF", "#E3F2FD", "#BBDEFB"]))
ax_c.add_patch(Polygon([(CL0, 0), (CL1, 0), (CL1, ZMX), (CL0, ZMX)], closed=True, fc="none",
                       ec="#1F2D3D", lw=1.2, zorder=3))
ax_c.add_patch(Polygon([(CL0, 0), (CL1, 0), (CL1 + CDX, -CDZ), (CL0 + CDX, -CDZ)], closed=True,
                       fc="#B3E5FC", ec="#1F2D3D", lw=1.2, zorder=0.6))
ax_c.add_patch(Polygon([(CL1, 0), (CL1 + CDX, -CDZ), (CL1 + CDX, ZMX - CDZ), (CL1, ZMX)],
                       closed=True, fc="#D6EAF8", ec="#1F2D3D", lw=1.2, zorder=0.6))

for z_if in LAYER_Z:
    yp = float(z_map(z_if))
    ax_c.plot([CL0, CL1], [yp, yp], color="#5499C7", lw=0.85, ls=(0, (5, 3)), alpha=0.85, zorder=1.2)
    ax_c.plot([CL1, CL1 + CDX], [yp, yp - CDZ], color="#5499C7", lw=0.85, ls=(0, (5, 3)), alpha=0.85, zorder=1.2)

ax_c.plot([0, 0], [0, ZMX], color="#5D6D7E", lw=0.95, ls=(0, (4, 3)), zorder=1)

for c_ in CELLS:
    tube_c(ax_c, c_)
for c_ in CELLS:
    txt, (x_, z_m), ha, fs_lbl = CLABELS[c_["name"]]
    ctxt(ax_c, x_, z_m, txt, cshade(c_["color"], -0.22), fs=fs_lbl, ha=ha)

ZTICKS = [0, 100, 200, 300, 500, 1000, 3000, 6000]
for z_ in ZTICKS:
    yp = float(z_map(z_))
    ax_c.plot([CL0 - 0.45, CL0], [yp, yp], color="#1F2D3D", lw=1.0, clip_on=False)
    ax_c.text(CL0 - 0.75, yp, f"{z_} m", ha="right", va="center", fontsize=7.4,
              fontweight="bold", color="#1B2631")

for lat_ in np.arange(-35, CL1 + 0.1, 5):
    ax_c.plot([lat_, lat_], [ZMX, ZMX + 0.016], color="#1F2D3D", lw=1.0, clip_on=False)
    ax_c.text(lat_, ZMX + 0.030, lat_fmt(lat_), ha="center", va="top", fontsize=7.2,
              fontweight="bold", color="#1B2631")

for lat_, txt in CPROC:
    ax_c.text(lat_, ZMX + 0.115, txt, ha="center", va="top", fontsize=7.0, fontweight="bold",
              color="#2E4053", fontstyle="italic", linespacing=1.05, clip_on=False)

# (c) placed cleanly above the depth-tick column so it never touches the zoom lines
ax_c.text(CL0 - 8.2, -CDZ - 0.035, "(c)", ha="left", va="bottom", fontsize=13.5, fontweight="bold",
          color="#1B2631")
ax_c.text(CL1 + CDX, -CDZ - 0.015, "sea surface", ha="right", va="bottom", fontsize=8.2,
          fontweight="bold", color="#2E4053", fontstyle="italic")

cl_h = [Line2D([], [], color=c_["color"], lw=4.5, solid_capstyle="round",
               path_effects=[pe.Stroke(linewidth=5.8, foreground=cshade(c_["color"], -0.38)), pe.Normal()])
        for c_ in CELLS[::-1]]
cl_n = {"ITF": "ITF", "Roll": "Equatorial roll", "gyre": "Subtropical gyre cell",
        "STC": "Subtropical cell (STC)", "CEC": "Cross-equatorial cell (CEC)"}
leg = ax_c.legend(cl_h, [cl_n[c_["name"]] for c_ in CELLS[::-1]], loc="upper center", ncol=3,
                  frameon=False, fontsize=7.4, handlelength=1.3, columnspacing=0.70,
                  bbox_to_anchor=(0.46, -0.24))
for text in leg.get_texts():
    text.set_fontweight("bold")

# Clean dashed zoom lines linking the meridional slice in (b) to Panel (c)
for xy_b, xy_c in [((xs0 + dv[0], dv[1]), (CL0, 0.0)), ((xs0 + dv[0], dv[1] - SLICE_D), (CL0, ZMX))]:
    con = ConnectionPatch(xyA=xy_b, coordsA=ax_b.transData, xyB=xy_c, coordsB=ax_c.transData,
                          color="#00838F", lw=1.05, ls=(0, (4, 3)), zorder=1.5)
    fig.add_artist(con)

# =====================================================
# 6. Save
# =====================================================
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(f"{OUT}.pdf", bbox_inches="tight", pad_inches=0.06)
fig.savefig(f"{OUT}.png", dpi=600, bbox_inches="tight", pad_inches=0.06)
fig.savefig(f"{OUT}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.06,
            pil_kwargs={"compression": "tiff_lzw"})
plt.show()
print(f"saved {OUT}.pdf/.png/.tiff")