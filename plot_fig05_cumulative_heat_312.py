#!/usr/bin/env python3
"""
plot_fig05_cumulative_heat_312.py  -  Fig. 5: time-mean cumulative heat transport profiles H_c(y0, z)
================================================================================================
Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

Input  : closed_budget.nc (ecco_closed_budget.py): H_c (lat, time, k) [PW] at level tops Zl.
         H_c(y0, z) = net heat transport into Omega(y0) below depth z (Eq. 5); the surface
         value H_c(y0, 0) (the Sigma in each panel) is the full-depth closed-boundary transport.

Time mean (same as the heat-budget closure figure, so all numbers in the paper agree):
  MONTHS = "closure" : the 310 months February 1992 - November 2017 (bracketed by snapshots)
  MONTHS = "all"     : all months in the file (1992-01 ... 2017-12)
  WEIGHT = "days"    : each month weighted by its length (true time mean)  |  "equal"

Run in a notebook cell:
  exec(open("/home/phd/Downloads/plot_fig05_cumulative_heat_312.py").read())
  D = load(); fig06(D)
"""
import os
import string

import numpy as np

# =============================================================================
# SETTINGS
# =============================================================================
BUDGET_FILE = "/home/phd/Downloads/closed_budget_out/closed_budget.nc"
FIG_DIR = "/home/phd/Downloads/closed_budget_out/figures"
MONTHS = "all"                        # "closure" (Feb 1992 - Nov 2017) or "all"
CLOSURE_START, CLOSURE_END = "1992-02", "2017-11"
WEIGHT = "days"                       # "days" (month-length weighted) or "equal"
DEPTH_TICKS = [0, 50, 100, 200, 500, 1000, 3000, 6000]   # equally spaced on the axis
XLIM, XTICKS = 1.25, [-1, -0.5, 0, 0.5, 1]
C_POS, C_NEG = "#E8525A", "#6BA0CB"   # heat into Omega(y0) below z / out of it
NCOLS = 4
ADD_30N = True                        # 30N: Omega(30N) holds no ocean in the domain, so H_c = 0


def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


# =============================================================================
# DATA AND TIME MEAN
# =============================================================================
def load(path=BUDGET_FILE):
    import xarray as xr
    with xr.open_dataset(path) as ds:
        D = dict(lats=ds.lat.values.astype(float), Zl=np.abs(ds.Zl.values.astype(float)),
                 time=ds.time.values, H_c=ds.H_c.transpose("lat", "time", "k").values)
    time_mean(D)
    if ADD_30N and 30.0 not in D["lats"]:
        D["lats"] = np.r_[D["lats"], 30.0]
        D["Hm"] = np.vstack([D["Hm"], np.zeros(D["Zl"].size)])
        print("  30°N   +0.000   (added: Omega(30N) contains no ocean, so H_c = 0 at all depths)")
    return D


def time_mean(D):
    """Mean H_c profile per latitude over the chosen months, with the chosen weights."""
    ym = D["time"].astype("datetime64[M]")
    if MONTHS == "closure":
        use = (ym >= np.datetime64(CLOSURE_START)) & (ym <= np.datetime64(CLOSURE_END))
    else:
        use = np.ones(ym.size, bool)
    days = ((ym + np.timedelta64(1, "M")).astype("datetime64[D]")
            - ym.astype("datetime64[D]")).astype(float)
    w = np.where(use, days if WEIGHT == "days" else 1.0, 0.0)
    D["Hm"] = np.einsum("ltk,t->lk", np.nan_to_num(D["H_c"]), w) / w.sum()
    D["n_months"], D["period"] = int(use.sum()), (str(ym[use][0]), str(ym[use][-1]))
    if MONTHS == "all" and D["n_months"] != 312:
        print(f"WARNING: {D['n_months']} months in the file, not 312 (Jan 1992 - Dec 2017)")
    print(f"time mean over {D['n_months']} months ({D['period'][0]} ... {D['period'][1]}), "
          f"weights: {'month length' if WEIGHT == 'days' else 'equal'}")
    print("  lat    Sigma = H_c(y0, 0) [PW]")
    for y, h in zip(D["lats"], D["Hm"][:, 0]):
        print(f"  {lat_label(y):>5s}   {h:+.3f}")
    return D


# =============================================================================
# FIGURE
# =============================================================================
def _depth_axis(ax):
    """Piecewise-linear depth axis: the ticks in DEPTH_TICKS are equally spaced."""
    t = np.asarray(DEPTH_TICKS, float)
    idx = np.arange(t.size, dtype=float)
    fwd = lambda z: np.interp(z, t, idx)
    inv = lambda s: np.interp(s, idx, t)
    ax.set_yscale("function", functions=(fwd, inv))
    ax.set_ylim(t[-1], 0)
    ax.set_yticks(t)
    ax.set_yticklabels([f"{v:g}" for v in t])


def fig06(D, name="Fig05_cumulative_heat_profiles_312months"):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 9, "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.linewidth": 1.3, "mathtext.default": "bf", "pdf.fonttype": 42, "ps.fonttype": 42})
    lats, Zl, Hm = D["lats"], D["Zl"], D["Hm"]
    n = lats.size
    nrows = int(np.ceil(n / NCOLS))
    fig, axs = plt.subplots(nrows, NCOLS, figsize=(180 / 25.4, 52 * nrows / 25.4),
                            sharex=True, sharey=True)
    axs = axs.ravel()
    for i, y in enumerate(lats):
        ax = axs[i]
        h = Hm[i]
        z = np.r_[Zl, DEPTH_TICKS[-1]]
        hz = np.r_[h, 0.0]                                   # H_c = 0 at the bottom
        ax.fill_betweenx(z, 0, hz, where=hz >= 0, color=C_POS, interpolate=True, lw=0, zorder=2)
        ax.fill_betweenx(z, 0, hz, where=hz < 0, color=C_NEG, interpolate=True, lw=0, zorder=2)
        ax.plot(hz, z, color="black", lw=1.4, zorder=3)
        ax.axvline(0, color="0.35", lw=0.9, ls="--", zorder=1)
        _depth_axis(ax)
        ax.set_xlim(-XLIM, XLIM)
        ax.set_xticks(XTICKS)
        ax.set_xticklabels([f"{v:g}" for v in XTICKS])
        ax.grid(ls=":", color="0.82", lw=0.6)
        ax.tick_params(direction="in", which="both", top=True, right=True, length=4, width=1.1,
                       labelsize=8.5)
        ax.set_title(lat_label(y), fontsize=11)
        ax.text(0.05, 0.92, f"({string.ascii_lowercase[i]})", transform=ax.transAxes,
                ha="left", va="top", fontsize=9.5)
        s = h[0]
        ax.text(0.96, 0.05, f"Σ = {'+' if s >= 0 else '−'}{abs(s):.3f} PW", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", lw=0.8))
        # x tick labels on the lowest panel of each column
        if i + NCOLS < n:
            ax.tick_params(labelbottom=False)
        else:
            ax.tick_params(labelbottom=True)
    for j in range(n, axs.size):
        axs[j].axis("off")
    fig.supxlabel("Cumulative heat transport, H$_c$ (PW)", fontsize=11, fontweight="bold")
    fig.supylabel("Depth (m)", fontsize=11, fontweight="bold")
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    os.makedirs(FIG_DIR, exist_ok=True)
    b = os.path.join(FIG_DIR, name)
    fig.savefig(b + ".pdf", bbox_inches="tight")
    fig.savefig(b + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(b + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print(f"saved {b}.pdf / .png / .tiff")
    plt.show()
    return fig


if __name__ == "__main__":
    fig06(load())
