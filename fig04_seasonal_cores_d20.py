"""
fig04_seasonal_cores_d20.py
===========================
Fig. 4 of the manuscript: marks the cores of the SSTC, CEC, gyre cell and deep cell in each season
and draws the thermocline depth (D20, dotted line),
the figure made by imoc_figures.fig_seasonal(). The figure itself is not changed: same
colours, contours and colour range. Only a dot and a label "−11.3 Sv, 50 m" are added.

The core values are month-length-weighted seasonal means over 1992-2017, the same as in the
text (DJF −11.3 Sv at 20°S, MAM −13.0 Sv at 15°S, JJA −24.3 Sv at 10°S, SON −17.8 Sv at 10°S).

Use in the notebook:
    import sys, importlib; sys.path.insert(0, "/home/phd/Downloads")
    import imoc_figures as P; importlib.reload(P)
    D = "/home/phd/Downloads/closed_imoc_out"
    data = P.load_outputs(D)
    fig = P.fig_seasonal(data, D + "/figures", vmax=30)      # your usual call
    exec(open("/home/phd/Downloads/fig04_seasonal_cores_d20.py").read())
    annotate_sstc_cores(fig, data, D + "/figures", name="Fig04_IMOC_seasonal",
                        d20_csv="/home/phd/Downloads/closed_budget_out/d20_seasonal.csv")
"""
import os

import numpy as np

SSTC_DY = -16        # SSTC label offset (points) when the D20 line is drawn: puts the label below it
SEASONS = {"DJF": [12, 1, 2], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}


def seasonal_weighted(data, months):
    """Month-length-weighted mean of psi (lat, time, k) over the given calendar months."""
    t = np.asarray(data["time"]).astype("datetime64[M]")
    m = (t - t.astype("datetime64[Y]")).astype(int) + 1
    sel = np.isin(m, months)
    days = ((t[sel] + 1).astype("datetime64[D]") - t[sel].astype("datetime64[D]")).astype(float)
    return np.einsum("ltk,t->lk", np.nan_to_num(data["psi"][:, sel, :]), days / days.sum())


def sstc_core(data, months, z_max=300.0, lat_max=25.0):
    """Most negative psi_IO in the upper z_max m (below the surface level), all latitudes <= lat_max."""
    lats = np.asarray(data["lats"], float)
    z = np.abs(np.asarray(data.get("Zl", data["Z"]), float))
    p = seasonal_weighted(data, months)
    ok_z = (z > 0) & (z <= z_max)
    ok_l = lats <= lat_max
    q = np.where(ok_l[:, None] & ok_z[None, :], p, np.inf)
    i, k = np.unravel_index(np.argmin(q), q.shape)
    return lats[i], z[k], p[i, k]


# Cores marked in each panel besides the SSTC: (label kind, latitude, z_min, z_max, "min" or "max")
EXTRA = {
    "DJF": [("CEC", -5, 0, 2000, "max"), ("deep", -35, 1000, 6000, "min")],
    "MAM": [("gyre", -35, 0, 300, "max"), ("deep", -35, 1000, 6000, "min")],
    "JJA": [("gyre", -35, 0, 300, "max"), ("deep", -35, 1000, 6000, "min"), ("deep", -5, 1000, 6000, "min")],
    "SON": [("gyre", -35, 0, 300, "max"), ("deep", -35, 1000, 6000, "min")],
}


def core_at(data, months, lat, z_min, z_max, mode):
    """Extremum of the seasonal-mean psi_IO at one latitude between z_min and z_max (below the surface level)."""
    lats = np.asarray(data["lats"], float)
    z = np.abs(np.asarray(data.get("Zl", data["Z"]), float))
    i = int(np.argmin(np.abs(lats - lat)))
    p = seasonal_weighted(data, months)[i]
    ok = (z > 0) & (z >= z_min) & (z <= z_max)
    k = int(np.argmax(np.where(ok, p, -np.inf)) if mode == "max" else np.argmin(np.where(ok, p, np.inf)))
    return lats[i], z[k], p[k]


def _mark(ax, la, y, v, z, fs, dy=-7):
    ax.plot(la, y, "o", ms=5.5, mfc="white", mec="k", mew=1.2, zorder=10)
    txt = f"{'−' if v < 0 else '+'}{abs(v):.1f} Sv, {z:.0f} m"
    ax.annotate(txt, (la, y), xytext=(7, dy), textcoords="offset points", ha="left", va="top",
                fontsize=fs, fontweight="bold", zorder=11,
                arrowprops=dict(arrowstyle="-", color="k", lw=0.7, shrinkA=0, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.2", fc=(1, 1, 1, 0.75), ec=(0, 0, 0, 0.6), lw=0.6))
    return txt


def add_d20(fig, csv="/home/phd/Downloads/closed_budget_out/d20_seasonal.csv",
            z_break=100.0, z_bot=6000.0, upper_frac=0.1):
    """Dashed line: seasonal thermocline depth (D20, from compute_d20.py) in each panel."""
    import pandas as pd
    t = pd.read_csv(csv)
    to_axis = lambda d: np.interp(d, [0, z_break, z_bot], [0, upper_frac, 1])
    for ax, s in zip(fig.axes[:4], SEASONS):
        ok = np.isfinite(t[s].values)
        ax.plot(t["lat"].values[ok], to_axis(t[s].values[ok]), color="k", lw=1.4, ls=(0, (1.5, 1.5)),
                marker="s", ms=2.8, mfc="k", zorder=9)
        print(f"  D20 {s}: " + ", ".join(f"{la:+.0f}: {v:.0f} m" for la, v in
                                         zip(t["lat"].values[ok], t[s].values[ok])))


def annotate_sstc_cores(fig, data, outdir, name="Fig_IMOC_closed_seasonal",
                        z_break=100.0, z_bot=6000.0, upper_frac=0.1, fs=7.5, save=True, cbar_step=6, mark_all=True,
                        d20_csv=None):
    """Add the SSTC core (dot + value + depth) to each of the four panels of fig_seasonal.
    z_break, z_bot and upper_frac must be the same as in fig_seasonal (defaults are the same).
    cbar_step: colour-bar tick spacing in Sv (6 -> −30, −24, ..., 30); None leaves the colour bar as it is."""
    to_axis = lambda d: np.interp(d, [0, z_break, z_bot], [0, upper_frac, 1])
    panels = fig.axes[:4]                                         # (a)-(d); the colour bar comes after
    print("Cores in each season (month-length weighted 1992-2017):")
    for ax, (s, months) in zip(panels, SEASONS.items()):
        la, z, v = sstc_core(data, months)
        txt = _mark(ax, la, to_axis(z), v, z, fs, dy=SSTC_DY if d20_csv else -7)
        print(f"  {s}: SSTC  {txt} at {abs(la):g}°{'S' if la < 0 else 'N'}")
        for kind, lat0, z0, z1, mode in (EXTRA.get(s, []) if mark_all else []):
            la, z, v = core_at(data, months, lat0, z0, z1, mode)
            txt = _mark(ax, la, to_axis(z), v, z, fs)
            print(f"  {s}: {kind:5s} {txt} at {abs(la):g}°{'S' if la < 0 else 'N'}")
    if d20_csv:
        add_d20(fig, d20_csv, z_break, z_bot, upper_frac)
    if cbar_step:                                                 # colour bar: whole-number ticks, Psi_IO label
        cax = fig.axes[-1]
        lim = max(abs(v) for v in cax.get_ylim())
        ticks = np.arange(-np.floor(lim / cbar_step) * cbar_step, lim + 1e-9, cbar_step)
        cax.set_yticks(ticks)
        cax.set_yticklabels([f"{'−' if v < 0 else ''}{abs(v):g}" for v in ticks], fontweight="bold")
        cax.set_ylabel(r"$\Psi_{IO}$ (Sv)", fontweight="bold", fontsize=10)
    if save:
        os.makedirs(outdir, exist_ok=True)
        base = os.path.join(outdir, name + "_cores")
        fig.savefig(base + ".pdf", bbox_inches="tight")
        fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
        fig.savefig(base + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
        print(f"  saved {base}.pdf / .png / .tiff")
    print("CAPTION addition: White dots mark the cores of the cells discussed in the text, labelled with "
          "their value and depth: the SSTC (most negative Ψ_IO in the upper 300 m, all panels), the CEC "
          "at 5°S (largest Ψ_IO in the upper 2000 m; a), the subtropical gyre cell at 35°S (largest Ψ_IO "
          "in the upper 300 m; b-d) and the deep cell at 35°S and, in JJA, at 5°S (most negative Ψ_IO "
          "below 1000 m)." + (" The dotted black line is the thermocline depth (20 °C isotherm, D20), "
          "averaged along each latitude inside the region." if d20_csv else ""))
    return fig
