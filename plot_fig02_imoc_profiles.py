"""
plot_fig02_imoc_profiles.py
===========================
Fig. 2: time-mean closed-boundary overturning streamfunction Psi_IO(z), one panel per latitude
(ECCO V4r4). Stand-alone version of fig_profiles() in imoc_figures.py: same data, same style,
same values.

Changes from the previous version (labels only, values unchanged):
  * box label  "psi_(0)"  ->  "Psi_IO(0)", the same symbol as the x-axis label Psi_IO (Sv)
  * true minus sign (−) instead of a hyphen (-), and "0.00" instead of "−0.00"

Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

Run in a notebook cell:
    exec(open("/home/phd/Downloads/plot_fig02_imoc_profiles.py").read())

Convention: psi(k) = -sum_{m>=k} trsp_z(m), so Psi_IO(0) = -(net volume transport INTO the
region north of each latitude). psi is defined at the TOP of each model level.
"""
import glob
import os
import re

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# =====================================================================
# SETTINGS
# =====================================================================
RESULTS_DIR = "/home/phd/Downloads/closed_imoc_out"     # output folder of ecco_closed_imoc.py
OUT_DIR = os.path.join(RESULTS_DIR, "figures")
NAME = "Fig_IMOC_closed_profiles"
NCOLS = 4
INCLUDE_EMPTY = True          # True: keep the 30°N panel (empty region), as in the paper
Z_BOT = 6000                  # deepest depth shown (m)
XSTEP = 8                     # x tick spacing (Sv)
WIDTH_MM, HEIGHT_MM = 180, 215
SHOW_CELL = True              # also print the shallow-cell extremum and its depth in every panel
SHALLOW_MAX = 300.0           # search it in the upper 300 m, below the surface level
NO_CELL = 0.05                # |extremum| below this (Sv) is printed as "no shallow cell"
SHOW_DEEP = True              # third line: deep-cell minimum (below DEEP_MIN m) and its depth
DEEP_MIN = 1000.0             # search the deep cell below this depth
DEEP_SHOW = -0.5              # print it only where the deep cell is stronger than 0.5 Sv
WEIGHT = "days"               # "days": month-length weighted 1992-2017 mean (as the rest of the paper)
                              # "equal": simple mean of the monthly values (previous version)
BOX_ALPHA = 0.55              # box transparency: 0 = clear, 1 = opaque white
BOX_FS = 7.3                  # box font size (pt); 3 lines must fit inside the panel

# =====================================================================
# STYLE (journal edition of imoc_figures.py)
# =====================================================================
MM = 1 / 25.4
J_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "font.weight": "bold",
    "axes.labelsize": 10, "axes.labelweight": "bold",
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.1, "ytick.major.width": 1.1,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.top": False, "ytick.right": False,
    "lines.linewidth": 1.6,
    "mathtext.default": "bf", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600,
}
POS_D, NEG_D = "#B2182B", "#2166AC"            # dark red / blue fills
GRID = dict(color="0.72", linestyle=":", linewidth=0.7)
BOXJ = dict(boxstyle="round,pad=0.25", fc=(1, 1, 1, 0.55), ec=(0, 0, 0, 0.8), lw=0.8)
LET = "abcdefghijklmnopqrstuvwxyz"


# =====================================================================
# HELPERS
# =====================================================================
def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):.0f}°{'S' if v < 0 else 'N'}"


def fmt_sv(v, nd=2):
    """nd decimals, true minus sign, and 0.00 instead of −0.00."""
    s = f"{abs(v):.{nd}f}"
    return s if (float(s) == 0 or v > 0) else "−" + s


def level_tops(zc):
    """Depth of the top of each level from the level centres (ECCO: centre = top + drF/2)."""
    z = np.abs(np.asarray(zc, float))
    if z[0] == 0:
        return z
    zl = np.zeros_like(z)
    for k in range(1, z.size):
        zl[k] = 2 * z[k - 1] - zl[k - 1]
    return zl


def bold_ticks(fig):
    for ax in fig.get_axes():
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight("bold")


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    bold_ticks(fig)
    base = os.path.join(outdir, name)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight")
    try:
        fig.savefig(base + ".tiff", dpi=600, bbox_inches="tight",
                    pil_kwargs={"compression": "tiff_lzw"})
    except Exception:
        pass
    print(f"  saved {base}.pdf/.png/.tiff")


def nice_lim(v, step):
    return step * np.ceil(max(v, 1e-9) / step)


# =====================================================================
# DATA (same reader as imoc_figures.load_outputs; only psi is needed)
# =====================================================================
def load_outputs(outdir):
    import xarray as xr
    files = sorted(glob.glob(os.path.join(outdir, "imoc_closed_north_of_*.nc")))
    if not files:
        raise FileNotFoundError(f"no imoc_closed_north_of_*.nc in {outdir}")
    lats, psi = [], []
    for f in files:
        lats.append(float(re.search(r"north_of_([+-]?\d+\.\d)", f).group(1)))
        with xr.open_dataset(f) as s:
            psi.append(s.psi_moc.transpose("time", "k").values)
            Z, tvals = s.Z.values, s.time.values
    o = np.argsort(lats)
    return dict(lats=np.array(lats)[o], Z=np.abs(Z), Zl=level_tops(Z), time=tvals,
                psi=np.array(psi)[o])


def active(data):
    """Latitudes whose closed region is not empty (e.g. drops 30°N)."""
    return np.array([np.nanmax(np.abs(data["psi"][i])) > 1e-6 for i in range(len(data["lats"]))])


# =====================================================================
# FIGURE
# =====================================================================
def fig_profiles(data, outdir=OUT_DIR, ncols=NCOLS, include_empty=INCLUDE_EMPTY, z_bot=Z_BOT,
                 width_mm=WIDTH_MM, height_mm=HEIGHT_MM, xstep=XSTEP, name=NAME):
    with mpl.rc_context(J_RC):
        use = np.ones(len(data["lats"]), bool) if include_empty else active(data)
        lats = data["lats"][use]
        if WEIGHT == "days":                                   # month-length weighted time mean
            tm = np.asarray(data["time"]).astype("datetime64[M]")
            w = ((tm + 1).astype("datetime64[D]") - tm.astype("datetime64[D]")).astype(float)
            w /= w.sum()
            pm = np.einsum("ltk,t->lk", np.nan_to_num(data["psi"][use]), w)
        else:
            pm = np.nanmean(data["psi"][use], axis=1)          # simple time mean, (lat, k)
        box = dict(BOXJ, fc=(1, 1, 1, BOX_ALPHA))
        Z = data.get("Zl", data["Z"])
        n = len(lats)
        nrows = int(np.ceil(n / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(width_mm * MM, height_mm * MM),
                                sharex=True, sharey=True)
        axs = np.atleast_1d(axs).flatten()
        xmax = nice_lim(np.nanmax(np.abs(pm)), xstep)

        print("Psi_IO(0) printed in each panel (Sv):")
        for i, lat0 in enumerate(lats):
            ax, prof = axs[i], pm[i]
            ax.fill_betweenx(Z, prof, 0, where=prof > 0, color=POS_D, alpha=0.6, lw=0, interpolate=True)
            ax.fill_betweenx(Z, prof, 0, where=prof < 0, color=NEG_D, alpha=0.6, lw=0, interpolate=True)
            ax.plot(prof, Z, color="k", lw=1.6)
            ax.axvline(0, color="k", lw=0.9)
            ax.grid(**GRID)
            ax.set_axisbelow(True)
            ax.set_xlim(-xmax, xmax)
            ax.set_ylim(z_bot, 0)
            label = rf"$\Psi_{{IO}}(0)$ = {fmt_sv(prof[0])} Sv"
            shallow = (Z > 0) & (Z <= SHALLOW_MAX)              # upper 300 m, below the surface level
            ks = int(np.nanargmax(np.where(shallow, np.abs(prof), -np.inf)))   # largest |psi_IO|
            if SHOW_CELL:
                if abs(prof[ks]) < NO_CELL:
                    label += "\n" + "no shallow cell"
                else:
                    word = "min" if prof[ks] < 0 else "max"
                    label += "\n" + rf"{word} = {fmt_sv(prof[ks], 1)} Sv at {Z[ks]:.0f} m"
            deep = Z >= DEEP_MIN
            kd = int(np.nanargmin(np.where(deep, prof, np.inf)))           # deep-cell minimum
            ztop = np.nan                                                  # top of the deep cell:
            for j in range(kd, 0, -1):                                     # first sign change above it
                if prof[j] < 0 <= prof[j - 1]:
                    ztop = Z[j] + (Z[j - 1] - Z[j]) * prof[j] / (prof[j] - prof[j - 1])
                    break
            if SHOW_DEEP and prof[kd] <= DEEP_SHOW:
                label += "\n" + rf"deep = {fmt_sv(prof[kd], 1)} Sv at {Z[kd]:.0f} m"
            ax.text(0.04, 0.04, label, transform=ax.transAxes, linespacing=1.3,
                    ha="left", va="bottom", fontsize=BOX_FS, fontweight="bold", bbox=box, zorder=6)
            ax.set_title(f"({LET[i]})", loc="left", fontsize=10)
            ax.set_title(lat_label(lat0), loc="center", fontsize=10.5)
            if i % ncols == 0:
                ax.set_ylabel("Depth (m)")
            print(f"  ({LET[i]}) {lat_label(lat0):>5s}: psi_IO(0) {fmt_sv(prof[0])} Sv, "
                  f"shallow-cell extremum {fmt_sv(prof[ks], 1)} Sv at {Z[ks]:.0f} m, "
                  f"deep min {fmt_sv(prof[kd], 1)} Sv at {Z[kd]:.0f} m, deep-cell top "
                  f"{'none (merges with shallow cell)' if np.isnan(ztop) else f'{ztop:.0f} m'}")

        axs[0].yaxis.set_major_locator(mticker.MultipleLocator(1000))
        axs[0].set_xticks(np.arange(-xmax + xstep, xmax - 1e-9, xstep))
        for col in range(ncols):                               # x labels under the last panel of each column
            idx = [i for i in range(n) if i % ncols == col]
            if idx:
                axs[max(idx)].tick_params(labelbottom=True)
                axs[max(idx)].set_xlabel(r"$\Psi_{IO}$ (Sv)")
        for j in range(n, len(axs)):
            axs[j].axis("off")
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.06, top=0.965, wspace=0.12, hspace=0.36)
        save(fig, outdir, name)

    t = data["time"]
    print(f"CAPTION: Vertical profiles of the time-mean ({str(t[0])[:4]}–{str(t[-1])[:4]}) closed-"
          "boundary Indian Ocean overturning streamfunction Ψ_IO (Sv) from ECCO V4r4 for the region "
          "north of each latitude. Red (blue) shading: positive (negative) values. Ψ_IO(0), printed in "
          "each panel, is the surface value, equal to minus the net volume transport into the region; "
          "the second line gives the largest |Ψ_IO| in the upper 300 m (the shallow cell) and its depth, "
          "and the third line the minimum of the deep cell below 1000 m and its depth.")
    return fig


if __name__ == "__main__":
    data = load_outputs(RESULTS_DIR)
    fig_profiles(data)
    plt.show()
