"""
Combined seasonal heat-transport figure (one figure, two blocks)

  (a)-(d)  Seasonal cumulative heat transport H_c(y0, z), latitude-depth sections
           (DJF, MAM, JJA, SON)                       = former Fig08_cumulative_heat_transport_seasonal
  (e)-(h)  Seasonal full-depth heat transport H_c(y0, 0) with the annual mean
           (DJF, MAM, JJA, SON)                       = former Fig_seasonal_fulldepth_heat_transport

Nothing in the calculations, colours, levels, curves or legends is changed: sections 2-4 are
copied from plot_seasonal_cumulative_heat.py and plot_seasonal_heat_transport.py.
Only the layout is new, and the panel letters run (a)-(h) so that they are unique.

Data: the outputs of ecco_closed_heat.py
  * `res` from H.run_heat(...) if it is still in this notebook session, otherwise
  * HEAT_DIR/heat_closed_north_of_<lat>.nc  (heat_trsp, heat_trsp_z, Zl, q_surf)
Sign: positive = heat INTO the region north of each latitude.
"""
import glob
import os
import re

import numpy as np
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator, interp1d

try:                                      # oceanographic 'balance' colormap if available
    import cmocean
    CMAP_DIV = cmocean.cm.balance
except ImportError:
    CMAP_DIV = plt.cm.coolwarm

# ==========================================================
# 1. SETTINGS
# ==========================================================
HEAT_DIR = "/home/phd/Downloads/closed_heat_out"      # output folder of ecco_closed_heat.py
OUT = os.path.join(HEAT_DIR, "figures", "Fig_seasonal_heat_transport_combined")
SAVE_PNG = True

# block (a)-(d): cumulative H_c sections (as Fig08)
STEP = 0.08          # colour step (PW)
VMAX = 1.50          # colourbar limit (PW); None = automatic from the data
WHITE_BAND = 0.03    # neutral grey band around 0 (PW)
ZERO_COLOR = "#F0F0F0"
CBAR_TICK = 0.5      # colourbar tick spacing (PW)
WEIGHT = "days"      # "days": month-length weighted means (as the rest of the paper); "equal": simple means
MARK_LAT = -15       # mark the H_c maximum (upper 300 m) at this latitude in panels (a)-(d); None = no marks
MARK_ZMAX = 300.0
MARK_DY = -18        # label offset below the dot (points), so the label sits below the thermocline line
D20_CSV = "/home/phd/Downloads/closed_budget_out/d20_seasonal.csv"   # from compute_d20.py; None = no line

# block (e)-(h): full-depth transport (as Fig_seasonal_fulldepth_heat_transport)
CURVE = "pchip"      # "pchip" (shape-preserving, no overshoot) or "linear"
SHOW_SURFACE = False # True: also draw -(surface heat flux) as a thin line
c_pos = "#D95F02"    # heat into the region
c_neg = "#2B5C8A"    # heat out of the region

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.default": "bf",
    "font.weight": "bold",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.1,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
TITLE_A = 10.8       # title size in Fig08 ("large" at font.size 9)
TITLE_B = 10.5       # title size in Fig_seasonal_fulldepth_heat_transport

# ==========================================================
# 2. DATA -> lat (n), Zl (nk), time (nt), Hlt (n, nt), Hz (n, nt, nk), Qlt (n, nt) or None
# ==========================================================
if ("res" in globals() and isinstance(globals()["res"], dict)
        and "H" in globals()["res"] and "H_z" in globals()["res"]):
    lat = np.asarray(res["lats"], float)
    Zl = np.abs(np.asarray(res["Zl"], float))
    time_vals = np.asarray(res["time"])
    Hlt = np.asarray(res["H"], float)
    Hz = np.asarray(res["H_z"], float)
    Qlt = None if res.get("Q") is None else np.asarray(res["Q"], float)
    print("data: `res` from this session")
else:
    import xarray as xr
    files = sorted(glob.glob(os.path.join(HEAT_DIR, "heat_closed_north_of_*.nc")))
    if not files:
        raise FileNotFoundError(f"no heat_closed_north_of_*.nc in {HEAT_DIR}")
    lat, Hl, Hzl, Ql = [], [], [], []
    for f in files:
        with xr.open_dataset(f) as d:
            lat.append(float(re.search(r"north_of_([+-]?\d+\.\d)", f).group(1)))
            Hl.append(d["heat_trsp"].values)
            Hzl.append(d["heat_trsp_z"].transpose("time", "k").values)
            Ql.append(d["q_surf"].values if "q_surf" in d else np.full(d["heat_trsp"].size, np.nan))
            Zl = np.abs(d["Zl"].values.astype(float))
            time_vals = d["time"].values
    o = np.argsort(lat)
    lat, Hlt, Hz, Qlt = np.array(lat)[o], np.array(Hl)[o], np.array(Hzl)[o], np.array(Ql)[o]
    print(f"data: {len(files)} files from {HEAT_DIR}")

keep = lat < 30                                   # 30°N region is empty by construction
lat, Hlt, Hz = lat[keep], Hlt[keep], Hz[keep]
Qlt = None if Qlt is None else Qlt[keep]

t = np.asarray(time_vals).astype("datetime64[M]")
month = (t - t.astype("datetime64[Y]")).astype(int) + 1

seasons = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}
days = ((t + 1).astype("datetime64[D]") - t.astype("datetime64[D]")).astype(float)


def tmean(x, sel):
    """Time mean of x (..., time) over the months in sel: month-length weighted or simple."""
    w = days[sel] if WEIGHT == "days" else np.ones(int(sel.sum()))
    return np.tensordot(x[..., sel], w / w.sum(), axes=([-1], [0]))
tags_A = ["(a)", "(b)", "(c)", "(d)"]
tags_B = ["(e)", "(f)", "(g)", "(h)"]


def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


lat_tick_vals = [v for v in (-30, -20, -10, 0, 10, 20) if lat.min() <= v <= lat.max()]

# ---------- block A: seasonal cumulative H_c (as Fig08) ----------
heat_seasonal_cum = {}
for season, months in seasons.items():
    hz_season = tmean(np.moveaxis(Hz, 1, -1), np.isin(month, months))  # (lat, k)
    cum_k = np.cumsum(hz_season[:, ::-1], axis=1)[:, ::-1]             # sea floor -> surface
    heat_seasonal_cum[season] = cum_k.T                                # (k, lat)

print("H_c(0) = full-depth heat transport into the region (PW)  [panels a-d]")
print(f"{'lat':>6s}" + "".join(f"{s:>8s}" for s in seasons))
for j, l in enumerate(lat):
    print(f"{lat_label(l):>6s}" + "".join(f"{heat_seasonal_cum[s][0, j]:+8.3f}" for s in seasons))

if VMAX is None:                                      # automatic, rounded up to 0.5 PW
    VMAX = 0.5 * np.ceil(max(np.nanmax(np.abs(v)) for v in heat_seasonal_cum.values()) / 0.5)
    print(f"automatic colour limit: ±{VMAX:g} PW")

control_depths = np.array([0, 50, 100, 200, 500, 1000, 3000, 6000], dtype=float)
control_y = np.array([0, 40, 70, 95, 120, 145, 172, 198], dtype=float)
depth_ticks = np.array([0, 50, 100, 200, 500, 1000, 3000, 6000])


def depth_transform(d):
    return np.interp(np.asarray(d, dtype=float), control_depths, control_y)


depth_fine = np.linspace(0.0, 6000.0, 400)
y_fine = depth_transform(depth_fine)


def interpolate_depth(data2D, depth_orig, depth_new):
    f = interp1d(depth_orig, data2D, axis=0, bounds_error=False, fill_value=np.nan)
    return f(depth_new)


vmax = STEP * np.ceil(VMAX / STEP)
_mult = np.arange(STEP, vmax + 1e-9, STEP)
pos_bounds = np.r_[WHITE_BAND, _mult[_mult > WHITE_BAND + 1e-9]]
boundaries = np.unique(np.r_[-pos_bounds[::-1], pos_bounds])
colors = []
for lo, hi in zip(boundaries[:-1], boundaries[1:]):
    if lo >= -WHITE_BAND - 1e-9 and hi <= WHITE_BAND + 1e-9:
        colors.append(ZERO_COLOR)
    else:
        colors.append(CMAP_DIV(np.clip(((lo + hi) / 2 + vmax) / (2 * vmax), 0, 1)))
cmap_custom = mcolors.ListedColormap(colors)
cmap_custom.set_under(CMAP_DIV(0.0))
cmap_custom.set_over(CMAP_DIV(1.0))
norm = mcolors.BoundaryNorm(boundaries, cmap_custom.N)

# ---------- block B: seasonal full-depth transport (as Fig_seasonal_fulldepth) ----------
annual = tmean(Hlt, np.ones(month.size, bool))                               # (n,)
seasonal = {s: tmean(Hlt, np.isin(month, ms)) for s, ms in seasons.items()}
if Qlt is not None and np.isfinite(Qlt).any():
    seasonalQ = {s: tmean(Qlt, np.isin(month, ms)) for s, ms in seasons.items()}
else:
    seasonalQ = None


def curve(x, y):
    ok = np.isfinite(y)
    xs = np.linspace(x[ok].min(), x[ok].max(), 600)
    if CURVE == "pchip" and ok.sum() > 2:
        return xs, PchipInterpolator(x[ok], y[ok])(xs)
    return xs, np.interp(xs, x[ok], y[ok])


print("Full-depth heat transport into the region north of each latitude "
      "(PW, + = into region)  [panels e-h]")
print(f"{'lat':>6s}" + "".join(f"{s:>9s}" for s in seasons) + f"{'annual':>9s}{'range':>9s}")
for j, l in enumerate(lat):
    vals = [seasonal[s][j] for s in seasons]
    print(f"{lat_label(l):>6s}" + "".join(f"{v:+9.3f}" for v in vals)
          + f"{annual[j]:+9.3f}{max(vals) - min(vals):9.3f}")
if Qlt is not None and np.isfinite(Qlt).any():
    print("closure check (annual): heat in + surface flux = dH/dt, should be ~0.00x PW")
    print("   " + "  ".join(f"{lat_label(l)} {h + q:+.4f}" for l, h, q in
                            zip(lat, annual, Qlt.mean(axis=1))))

xa, ya = curve(lat, annual)

# ==========================================================
# 3. LAYOUT (all positions in mm, from the bottom of the figure)
# ==========================================================
FIG_W, FIG_H = 180.0, 232.0
LEFT, RIGHT = 20.0, 175.0          # outer edges of the panels (e)-(h)
RIGHT_A = 158.0                    # right edge of ALL panels (a)-(h); the colourbar sits to the right of (a)-(d)
WGAP = 5.0                         # gap between the two columns (same in both blocks)
ROW_H = 40.0                       # panel height
fig = plt.figure(figsize=(FIG_W / 25.4, FIG_H / 25.4))


def add(x0, y0, w, h, **kw):
    return fig.add_axes([x0 / FIG_W, y0 / FIG_H, w / FIG_W, h / FIG_H], **kw)


def grid2x2(bottom2, bottom1, wgap, right=RIGHT):
    w = (right - LEFT - wgap) / 2
    a0 = add(LEFT, bottom1, w, ROW_H)
    a1 = add(LEFT + w + wgap, bottom1, w, ROW_H, sharex=a0, sharey=a0)
    a2 = add(LEFT, bottom2, w, ROW_H, sharex=a0, sharey=a0)
    a3 = add(LEFT + w + wgap, bottom2, w, ROW_H, sharex=a0, sharey=a0)
    for a in (a0, a1):
        a.tick_params(labelbottom=False)
    for a in (a1, a3):
        a.tick_params(labelleft=False)
    return [a0, a1, a2, a3]


A_B2, A_B1 = 133.0, 183.0                                   # bottoms of the two rows of (a)-(d)
axA = grid2x2(bottom2=A_B2, bottom1=A_B1, wgap=WGAP, right=RIGHT_A)    # (a)-(d)
axB = grid2x2(bottom2=22.0, bottom1=72.0, wgap=WGAP, right=RIGHT_A)   # (e)-(h), same boxes as (a)-(d)
xc = (LEFT + RIGHT_A) / 2 / FIG_W                           # centre of the panels

# ==========================================================
# 4. BLOCK A: (a)-(d) cumulative heat transport sections
# ==========================================================
for ax, season, letter in zip(axA, seasons, tags_A):
    data = interpolate_depth(heat_seasonal_cum[season], Zl, depth_fine)
    cf = ax.contourf(lat, y_fine, data, levels=boundaries, cmap=cmap_custom, norm=norm,
                     extend="both")
    ax.grid(alpha=0.25, linestyle=":", linewidth=0.5, color="0.5")
    ax.set_yticks(depth_transform(depth_ticks))
    ax.set_yticklabels(depth_ticks)
    ax.set_ylim(depth_transform(6000.0), 0)
    ax.set_xlim(lat.min(), lat.max())
    ax.set_xticks(lat_tick_vals)
    ax.set_xticklabels([lat_label(v) for v in lat_tick_vals])
    ax.set_title(letter, loc="left", pad=5, fontsize=TITLE_A)
    ax.set_title(season, loc="center", pad=5, fontsize=TITLE_A)
    ax.tick_params(top=True, right=True)
    if D20_CSV and os.path.exists(D20_CSV):                    # thermocline depth (20 °C isotherm)
        import pandas as pd
        d20 = pd.read_csv(D20_CSV)
        ok = np.isfinite(d20[season].values)
        ax.plot(d20["lat"].values[ok], depth_transform(d20[season].values[ok]), color="k", lw=1.4,
                ls=(0, (1.5, 1.5)), marker="s", ms=2.8, mfc="k", zorder=9)
    if MARK_LAT is not None:                                   # H_c maximum in the upper MARK_ZMAX m
        j = int(np.argmin(np.abs(lat - MARK_LAT)))
        prof = heat_seasonal_cum[season][:, j]
        k = int(np.argmax(np.where(Zl <= MARK_ZMAX, prof, -np.inf)))
        yk = depth_transform(Zl[k])
        ax.plot(lat[j], yk, "o", ms=5, mfc="white", mec="k", mew=1.1, zorder=10)
        ax.annotate(f"{'−' if prof[k] < 0 else '+'}{abs(prof[k]):.2f} PW, {Zl[k]:.0f} m", (lat[j], yk), xytext=(7, MARK_DY),
                    textcoords="offset points", ha="left", va="top", fontsize=7.3,
                    fontweight="bold", zorder=11,
                    arrowprops=dict(arrowstyle="-", color="k", lw=0.7, shrinkA=0, shrinkB=3),
                    bbox=dict(boxstyle="round,pad=0.2", fc=(1, 1, 1, 0.75), ec=(0, 0, 0, 0.6), lw=0.6))
        print(f"  ({letter[1]}) {season}: H_c max {prof[k]:+.2f} PW at {Zl[k]:.0f} m, "
              f"H_c(0) {prof[0]:+.2f} PW at {lat_label(lat[j])}")

fig.text(xc, 125.0 / FIG_H, r"$\mathbf{Latitude}$", fontsize=9.5, fontweight="bold",
         ha="center", va="center")
fig.text(5.4 / FIG_W, (A_B2 + A_B1 + ROW_H) / 2 / FIG_H, r"$\mathbf{Depth\ (m)}$", fontsize=9.5,
         fontweight="bold", rotation=90, ha="center", va="center")

cax = add(RIGHT_A + 4.0, A_B2 + 4.0, 3.0, A_B1 + ROW_H - A_B2 - 8.0)   # vertical, beside (a)-(d)
cbar = fig.colorbar(cf, cax=cax, orientation="vertical", spacing="proportional",
                    extend="both", extendrect=False)
cbar.set_label(r"$\mathbf{Cumulative\ heat\ transport,\ H_c\ (PW)}$", fontsize=8.5,
               fontweight="bold", labelpad=5)
ticks_to_show = np.arange(-CBAR_TICK * np.floor(vmax / CBAR_TICK),
                          CBAR_TICK * np.floor(vmax / CBAR_TICK) + 1e-9, CBAR_TICK)
cbar.set_ticks(ticks_to_show)
cbar.minorticks_off()
cbar.ax.set_yticklabels([f"{v:.1f}" for v in ticks_to_show], fontsize=8.0, fontweight="bold")
cbar.ax.tick_params(which="minor", size=0)
cbar.ax.tick_params(which="major", length=3, width=1.0, pad=2, left=False, right=True)

# ==========================================================
# 5. BLOCK B: (e)-(h) full-depth heat transport
# ==========================================================
for ax, s, tag in zip(axB, seasons, tags_B):
    y = seasonal[s]
    xs, ys = curve(lat, y)
    ax.fill_between(xs, ys, 0, where=ys >= 0, interpolate=True, color=c_pos, alpha=0.30, lw=0)
    ax.fill_between(xs, ys, 0, where=ys < 0, interpolate=True, color=c_neg, alpha=0.30, lw=0)
    ax.axhline(0, color="0.3", linestyle="--", linewidth=0.8, zorder=2)
    ax.plot(xa, ya, color="0.35", linewidth=1.1, linestyle=(0, (4, 2)), zorder=3)   # annual mean
    if SHOW_SURFACE and seasonalQ is not None:
        xq, yq = curve(lat, -seasonalQ[s])
        ax.plot(xq, yq, color="#1B7837", linewidth=1.0, zorder=3)
    ax.plot(xs, ys, color="black", linewidth=1.5, zorder=4)                          # season
    ax.plot(lat, y, "o", ms=3.5, mfc="white", mec="black", mew=0.9, zorder=5)       # budget latitudes
    ax.set_title(tag, loc="left", pad=6, fontweight="bold", fontsize=TITLE_B)
    ax.set_title(s, loc="center", pad=6, fontweight="bold", fontsize=TITLE_B)
    ax.grid(True, alpha=0.3, linestyle=":", color="0.5")
    ax.set_xlim(lat.min() - 2, lat.max() + 2)
    ax.set_xticks(lat_tick_vals)
    ax.set_xticklabels([lat_label(v) for v in lat_tick_vals])

fig.text(xc, 14.0 / FIG_H, r"$\mathbf{Latitude}$", fontsize=9.5, fontweight="bold",
         ha="center", va="center")
fig.text(5.4 / FIG_W, (22.0 + 112.0) / 2 / FIG_H, r"$\mathbf{Heat\ transport\ (PW)}$",
         fontsize=9.5, fontweight="bold", rotation=90, ha="center", va="center")

handles = [Line2D([], [], color="0.35", lw=1.1, ls=(0, (4, 2)), label="Annual mean"),
           Patch(facecolor=c_pos, alpha=0.30, label="Heat into region"),
           Patch(facecolor=c_neg, alpha=0.30, label="Heat out of region")]
if SHOW_SURFACE and seasonalQ is not None:
    handles.insert(1, Line2D([], [], color="#1B7837", lw=1.0, label="−(surface heat flux)"))
fig.legend(handles=handles, fontsize=8, frameon=False, ncol=len(handles),
           loc="center", bbox_to_anchor=(xc, 5.0 / FIG_H))

for ax in axA + axB + [cax]:                       # bold tick labels everywhere
    for tl in ax.get_xticklabels() + ax.get_yticklabels():
        tl.set_fontweight("bold")

# ==========================================================
# 6. SAVE
# ==========================================================
os.makedirs(os.path.dirname(OUT), exist_ok=True)
plt.savefig(f"{OUT}.pdf", bbox_inches="tight", pad_inches=0.04)
if SAVE_PNG:
    plt.savefig(f"{OUT}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
plt.show()
print(f"saved {OUT}.pdf" + (" and .png" if SAVE_PNG else ""))
