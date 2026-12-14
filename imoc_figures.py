"""
imoc_figures.py
===============
Journal-quality figures for the closed-region Indian Ocean overturning (IMOC)
computed by ecco_closed_imoc.py (ECCO V4r4).

Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

Style (same for every figure)
  * printed width 180 mm (double column) or 88 mm (single column)
  * Arial, all text bold, 7-9 pt; panel letters top-left
  * vector PDF + 600 dpi PNG and TIFF; no figure title (goes in the caption)

Figures
  1. Fig_IMOC_closed_profiles        time-mean psi(z), one panel per latitude
  2. Fig_IMOC_lat_depth              time-mean psi, latitude-depth section
  3. Fig_IMOC_closed_seasonal        seasonal psi, latitude-depth (DJF/MAM/JJA/SON)
  4. Fig_volume_closure              E-P-R vs psi(0) for every latitude (annual mean)
  5. Fig_volume_closure_seasonal     the same for DJF/MAM/JJA/SON
  6. Fig_volume_closure_by_latitude  monthly climatology of E-P-R and psi(0), 14 panels
  7. Fig_budget_<lat>                overturning, psi(0) budget and ITF segments at one latitude
  8. Fig_ITF_south_transports        ITF inflow and southern outflow, time series

Usage (notebook)
    import sys, importlib; sys.path.insert(0, "/home/phd/Downloads")
    import imoc_figures as P; importlib.reload(P)
    D = "/home/phd/Downloads/closed_imoc_out"
    data = P.load_outputs(D)                       # reads the saved files
    P.make_all(data, D, outdir=D + "/figures")     # all figures
    P.fig_lat0_budget(D, -35, outdir=D + "/figures")   # one-latitude budget figure

psi is defined at the TOP of each model level, so psi profiles are drawn
against level-top depths (0, 10, 20 ... m), i.e. psi(0) sits at the surface.

Volume budget of each closed region (exact in ECCO):
    net inflow + (surface freshwater into ocean) = dV/dt
    => psi(0) + (E - P - R) = -dV/dt
The time mean of dV/dt is ~0, so the annual residual must be ~0; seasonal and
monthly residuals are NOT zero: they equal minus the volume (sea-level) tendency.

Streamfunction convention: psi(k) = -sum_{m>=k} trsp_z(m), so the surface
value psi(0) = -(net volume transport INTO the region north of each latitude).
"""
import glob
import os
import re

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# =====================================================
# 0. Style
# =====================================================
POS_C, NEG_C = "#D6604D", "#4393C3"          # print-friendly red / blue
ITF_C, SOUTH_C, FW_C = "#B2182B", "#2166AC", "#1B7837"
MM = 1 / 25.4

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "mathtext.default": "bf",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600,
})
BOX = dict(boxstyle="round,pad=0.22", fc="white", ec="0.55", lw=0.5, alpha=0.9)


def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):.0f}°{'S' if v < 0 else 'N'}"


def bold_ticks(fig):
    for ax in fig.get_axes():
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight("bold")
        ax.xaxis.get_offset_text().set_fontweight("bold")
        ax.yaxis.get_offset_text().set_fontweight("bold")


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


def running_mean(x, n=12):
    x = np.asarray(x, float)
    k = np.ones(n) / n
    y = np.convolve(x, k, mode="same")
    y[: n // 2] = np.nan
    y[-(n // 2):] = np.nan
    return y


def level_tops(zc):
    """Depth of the top of each level from the level centres (exact for ECCO:
    centre = top + drF/2)."""
    z = np.abs(np.asarray(zc, float))
    if z[0] == 0:
        return z
    zl = np.zeros_like(z)
    for k in range(1, z.size):
        zl[k] = 2 * z[k - 1] - zl[k - 1]
    return zl


def _years(t):
    t = np.asarray(t)
    if np.issubdtype(t.dtype, np.datetime64):
        m = t.astype("datetime64[M]")
        return m.astype("datetime64[Y]").astype(int) + 1970 + \
            ((m - m.astype("datetime64[Y]")).astype(int) + 0.5) / 12
    return t.astype(float)


# =====================================================
# 1. Data
# =====================================================

def load_outputs(outdir):
    """Read the files written by ecco_closed_imoc.run_all into plain numpy arrays."""
    import xarray as xr
    files = sorted(glob.glob(os.path.join(outdir, "imoc_closed_north_of_*.nc")))
    if not files:
        raise FileNotFoundError(f"no imoc_closed_north_of_*.nc in {outdir}")
    lats, psi, net, south, fw = [], [], [], [], []
    for f in files:
        lat0 = float(re.search(r"north_of_([+-]?\d+\.\d)", f).group(1))
        with xr.open_dataset(f) as s:
            psi.append(s.psi_moc.transpose("time", "k").values)
            Z, tvals = s.Z.values, s.time.values
        tf = os.path.join(outdir, f"transports_north_of_{lat0:+05.1f}.nc")
        with xr.open_dataset(tf) as T:
            net.append(T.net.values)
            south.append(T.south.values)
            fw.append(T.fw_in.values if "fw_in" in T else np.full(T.net.size, np.nan))
            itf = T.itf.values
        lats.append(lat0)
    o = np.argsort(lats)
    return dict(lats=np.array(lats)[o], Z=np.abs(Z), Zl=level_tops(Z), time=tvals,
                psi=np.array(psi)[o], net=np.array(net)[o], south=np.array(south)[o],
                fw_in=np.array(fw)[o], itf=itf)


def from_stf_by_lat(stf_by_lat, out=None):
    """Same dict from objects still in memory (stf_by_lat, and run_all's output)."""
    lats = np.array(sorted(stf_by_lat), float)
    psi = np.array([stf_by_lat[l]["psi_moc"].transpose("time", "k").values for l in lats])
    s0 = stf_by_lat[lats[0]]
    d = dict(lats=lats, Z=np.abs(s0["Z"].values), Zl=level_tops(s0["Z"].values),
             time=s0["time"].values, psi=psi,
             net=-psi[:, :, 0], south=None, fw_in=None, itf=None)
    if out is not None:
        d["itf"] = np.asarray(out["itf"])
    return d


def active(data):
    """Latitudes whose closed region is not empty (e.g. drops 30N)."""
    return np.array([np.nanmax(np.abs(data["psi"][i])) > 1e-6 for i in range(len(data["lats"]))])


# =====================================================
# 2. Figures
# =====================================================

def fig_profiles(data, outdir, ncols=4, z_bot=6000, width_mm=180, height_mm=150,
                 name="Fig_IMOC_closed_profiles"):
    """Your original profile figure, unchanged in design."""
    use = active(data)
    lats = data["lats"][use]
    pm = np.nanmean(data["psi"][use], axis=1)                       # (lat, k)
    Z = data.get("Zl", data["Z"])
    n = len(lats)
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(width_mm * MM, height_mm * MM),
                            sharex=True, sharey=True)
    axs = np.atleast_1d(axs).flatten()
    xmax = float(np.ceil(np.nanmax(np.abs(pm))))
    for i, lat0 in enumerate(lats):
        ax, prof = axs[i], pm[i]
        ax.fill_betweenx(Z, prof, 0, where=prof > 0, color=POS_C, alpha=0.55, lw=0, interpolate=True)
        ax.fill_betweenx(Z, prof, 0, where=prof < 0, color=NEG_C, alpha=0.55, lw=0, interpolate=True)
        ax.plot(prof, Z, color="k", lw=1.0)
        ax.axvline(0, color="k", lw=0.6)
        ax.grid(color="0.85", linestyle="--", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_xlim(-xmax, xmax)
        ax.set_ylim(z_bot, 0)
        valid = ~np.isnan(prof)
        surf = prof[valid][np.argmin(Z[valid])]
        ax.text(0.05, 0.06, rf"$\psi_{{(0)}}$ = {surf:.2f} Sv", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=6.5, fontweight="bold", bbox=BOX)
        ax.set_title(f"({'abcdefghijklmnopqrstuvwxyz'[i]})", loc="left")
        ax.set_title(lat_label(lat0), loc="center")
        ax.tick_params(top=False, right=False)
        if i % ncols == 0:
            ax.set_ylabel("Depth (m)")
    axs[0].yaxis.set_major_locator(mticker.MultipleLocator(1000))
    axs[0].xaxis.set_major_locator(mticker.MaxNLocator(5, symmetric=True))
    for col in range(ncols):
        idx = [i for i in range(n) if i % ncols == col]
        if idx:
            axs[max(idx)].tick_params(labelbottom=True)
            axs[max(idx)].set_xlabel(r"$\Psi_{IO}$ (Sv)")
    for j in range(n, len(axs)):
        axs[j].axis("off")
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.075, top=0.96, wspace=0.10, hspace=0.32)
    save(fig, outdir, name)
    t = data["time"]
    print(f"CAPTION: Time-mean ({str(t[0])[:4]}–{str(t[-1])[:4]}) closed-region Indian Ocean "
          "overturning streamfunction (Sv) from ECCO V4r4 for the region north of each latitude. "
          "Red (blue) shading denotes positive (negative) values. ψ(0) is the surface value, "
          "equal to minus the net volume transport into the closed region (net inflow = −ψ(0)).")
    return fig


def fig_lat_depth(data, outdir, z_bot=6000, name="Fig_IMOC_lat_depth"):
    use = active(data)
    lats = data["lats"][use]
    pm = np.nanmean(data["psi"][use], axis=1)
    Z = data.get("Zl", data["Z"])
    lim = float(np.ceil(np.nanmax(np.abs(pm))))
    fig, ax = plt.subplots(figsize=(180 * MM, 85 * MM))
    lev = np.linspace(-lim, lim, 21)
    cf = ax.contourf(lats, Z, pm.T, levels=lev, cmap="RdBu_r", extend="both")
    step = 2 if lim <= 20 else 4
    cs = ax.contour(lats, Z, pm.T, levels=np.arange(-lim, lim + step, step),
                    colors="k", linewidths=0.5)
    ax.clabel(cs, fmt="%d", fontsize=6)
    ax.contour(lats, Z, pm.T, levels=[0], colors="k", linewidths=1.1)
    ax.set_ylim(z_bot, 0)
    ax.set_xticks(lats)
    ax.set_xticklabels([lat_label(v) for v in lats])
    ax.set_xlabel("Southern boundary of the closed region")
    ax.set_ylabel("Depth (m)")
    ax.yaxis.set_major_locator(mticker.MultipleLocator(1000))
    cb = fig.colorbar(cf, ax=ax, pad=0.015, aspect=25)
    cb.set_label(r"$\Psi_{IO}$ (Sv)", fontweight="bold")
    cb.ax.yaxis.set_major_locator(mticker.MaxNLocator(7, symmetric=True))
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    save(fig, outdir, name)
    return fig


def fig_transports(data, outdir, lats_show=(-35.0, -15.0, -10.0), name="Fig_ITF_south_transports"):
    """(a) ITF inflow; (b) outflow across selected southern boundaries; (c) their sum."""
    if data.get("itf") is None or data.get("south") is None:
        print("  transports not available (use load_outputs)")
        return None
    t = _years(data["time"])
    fig, axs = plt.subplots(3, 1, figsize=(180 * MM, 135 * MM), sharex=True)
    ax = axs[0]
    ax.plot(t, data["itf"], color=ITF_C, lw=0.5, alpha=0.4)
    ax.plot(t, running_mean(data["itf"]), color=ITF_C, lw=1.6)
    ax.text(0.01, 0.92, f"ITF inflow, mean {np.nanmean(data['itf']):.1f} Sv",
            transform=ax.transAxes, va="top", fontsize=7, fontweight="bold", bbox=BOX)
    ax.set_ylabel("Sv")
    blues = ["#08306B", "#2171B5", "#6BAED6", "#9ECAE1"]
    for c, l in zip(blues, lats_show):
        k = int(np.argmin(np.abs(data["lats"] - l)))
        y = -data["south"][k]
        axs[1].plot(t, running_mean(y), color=c, lw=1.4,
                    label=f"{lat_label(data['lats'][k])} (mean {np.nanmean(y):.1f} Sv)")
        axs[2].plot(t, running_mean(data["net"][k]), color=c, lw=1.4,
                    label=f"{lat_label(data['lats'][k])}")
    axs[1].set_ylabel("Outflow (Sv)")
    axs[1].legend(frameon=False, ncol=1, loc="center left")
    axs[2].axhline(0, color="0.5", lw=0.6)
    axs[2].set_ylabel("Net inflow (Sv)")
    axs[2].set_xlabel("Year")
    axs[2].legend(frameon=False, ncol=3, loc="upper left")
    for i, ax in enumerate(axs):
        ax.grid(color="0.85", linestyle="--", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_title(f"({'abc'[i]})", loc="left")
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.07, top=0.96, hspace=0.18)
    save(fig, outdir, name)
    print("CAPTION: (a) Indonesian Throughflow volume transport into the Indian Ocean "
          "(sections B–C, C–D, D–E); (b) outflow across the southern boundary of the closed "
          "region at the indicated latitudes; (c) net volume transport into each closed region. "
          "Thin lines monthly, thick lines 12-month running means; ECCO V4r4.")
    return fig


SEASON_MONTHS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def seasonal_means(data, seasons=("DJF", "MAM", "JJA", "SON")):
    """Seasonal-mean psi (season, lat, k) from monthly psi (lat, time, k)."""
    t = np.asarray(data["time"]).astype("datetime64[M]")
    month = (t - t.astype("datetime64[Y]")).astype(int) + 1
    return np.array([np.nanmean(data["psi"][:, np.isin(month, SEASON_MONTHS[s]), :], axis=1)
                     for s in seasons])


def fig_seasonal(data, outdir, seasons=("DJF", "MAM", "JJA", "SON"), width_mm=180,
                 height_mm=125, n_levels=41, ref_depth=1000.0, z_break=100.0, z_bot=6000.0,
                 upper_frac=0.1, depth_ticks=(0, 60, 200, 1000, 2000, 3000, 4000, 5000, 6000),
                 cmap="seismic", name="Fig_IMOC_closed_seasonal"):
    """Seasonal-mean closed-region IMOC (latitude-depth), same design as your
    original script: seismic colours, 41 levels over +-max|psi|, zero contour
    only, upper `z_break` m stretched for DISPLAY (data unchanged)."""
    use = active(data)
    lats = data["lats"][use]
    ps = seasonal_means(data, seasons)[:, use, :]                   # (season, lat, k)
    depth = data.get("Zl", data["Z"])

    def to_axis(d):
        return np.interp(np.asarray(d, float), [0.0, z_break, z_bot], [0.0, upper_frac, 1.0])

    vmax = float(np.ceil(np.nanmax(np.abs(ps))))
    levels = np.linspace(-vmax, vmax, n_levels)
    print(f"Colour range ±{vmax:g} Sv, {n_levels} levels")

    fig, axs = plt.subplots(2, 2, figsize=(width_mm * MM, height_mm * MM),
                            sharex=True, sharey=True, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.02, hspace=0.04)
    LAT2D, Y2D = np.meshgrid(lats, to_axis(depth))                   # (k, lat)
    xt = lats[::2] if lats.size > 8 else lats
    for n, (ax, s) in enumerate(zip(axs.flat, seasons)):
        d = ps[n].T                                                  # (k, lat)
        cf = ax.contourf(LAT2D, Y2D, d, levels=levels, cmap=cmap, extend="both")
        ax.contour(LAT2D, Y2D, d, levels=[0], colors="k", linewidths=1.5)
        ax.axhline(to_axis(ref_depth), color="k", lw=0.7, ls=(0, (4, 3)))
        ax.set_title(f"({'abcd'[n]})", loc="left")
        ax.set_title(s, loc="center")
        ax.set_ylim(1.0, 0.0)
        ax.set_xlim(lats.min(), lats.max())
        ax.set_yticks(to_axis(depth_ticks))
        ax.set_yticklabels([str(v) for v in depth_ticks])
        ax.set_xticks(xt)
        ax.set_xticklabels([lat_label(v) for v in xt])
        ax.tick_params(top=False, right=False)
    for ax in axs[1]:
        ax.set_xlabel("Latitude")
    for ax in axs[:, 0]:
        ax.set_ylabel("Depth (m)")
    cb = fig.colorbar(cf, ax=axs, shrink=0.9, pad=0.02)
    cb.set_label("Stream function (Sv)", fontweight="bold")
    cb.ax.tick_params(width=0.8, length=2.5)
    cb.outline.set_linewidth(0.8)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    save(fig, outdir, name)
    print("CAPTION: Seasonal-mean closed-region Indian Ocean overturning streamfunction (Sv) "
          "from ECCO V4r4 for (a) DJF, (b) MAM, (c) JJA and (d) SON, for the region north of "
          "each latitude. Red (blue) shading denotes positive (negative) values; the thick "
          f"black line is the zero contour. The upper {z_break:g} m is vertically stretched "
          f"for display; the dashed line marks {ref_depth:g} m.")
    return fig


# =====================================================
# 3. Volume closure: E-P-R vs psi(0)
# =====================================================
EPR_C, PSI0_C, RES_C, BAND_C = "#111111", "#8B0000", "#D95F02", "#D9EAD3"
MONTH_LBL = list("JFMAMJJASOND")


def _months(data):
    t = np.asarray(data["time"]).astype("datetime64[M]")
    return (t - t.astype("datetime64[Y]")).astype(int) + 1


def closure_series(data):
    """Monthly psi(0), E-P-R (= -surface freshwater into ocean) and residual, (lat, time)."""
    if data.get("fw_in") is None or not np.isfinite(data["fw_in"]).any():
        raise ValueError("no surface freshwater flux in the outputs (fw_in)")
    psi0 = data["psi"][:, :, 0]
    epr = -data["fw_in"]
    return psi0, epr, psi0 + epr


def _closure_panel(ax, lats, ep_m, ep_s, p0_m, p0_s, r_m, label_fs=6.5, rot=0,
                   band=0.1, legend=True, res_name=r"Residual, $\psi(0)$ + (E − P − R)"):
    ax.axhspan(-band, band, color=BAND_C, lw=0, zorder=0, label=f"±{band:g} Sv")
    ax.axhline(0, color="0.5", lw=0.6, zorder=1)
    kw = dict(capsize=2.5, elinewidth=0.8, capthick=0.8, ms=5, lw=1.2, zorder=3)
    ax.errorbar(lats, ep_m, yerr=ep_s, fmt="s-", color=EPR_C, mfc="white", mec=EPR_C,
                ecolor="0.4", label="E − P − R (oceFWflx)", **kw)
    ax.errorbar(lats, p0_m, yerr=p0_s, fmt="o-", color=PSI0_C, mfc="white", mec=PSI0_C,
                ecolor=PSI0_C, label=r"Closed-boundary surface value, $\psi(0)$", **kw)
    ax.plot(lats, r_m, "D--", color=RES_C, ms=3.5, lw=1.0, zorder=4, label=res_name)
    ymax = max(np.nanmax(np.abs(np.r_[ep_m + ep_s, ep_m - ep_s, p0_m + p0_s, p0_m - p0_s])),
               band) * 1.25
    ax.set_ylim(-ymax, ymax)
    ytxt = band + 0.15 * (ymax - band)
    for x, r in zip(lats, r_m):
        if np.isfinite(r):
            ax.text(x, ytxt, f"{r:+.3f}", ha="center", va="bottom", fontsize=label_fs,
                    fontweight="bold", color=RES_C, rotation=rot, zorder=5)
    ax.set_xticks(lats)
    ax.set_xticklabels([lat_label(v) for v in lats])
    ax.set_xlim(lats.min() - 2.5, lats.max() + 2.5)
    ax.grid(color="0.85", linestyle="--", linewidth=0.4)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="0.7",
                  fontsize=6.5, handlelength=2.6, columnspacing=1.2)


def fig_volume_closure(data, outdir, width_mm=180, height_mm=95, name="Fig_volume_closure"):
    """Annual-mean closure for every latitude (style of the manuscript Figure 3)."""
    lats = data["lats"]
    psi0, epr, res = closure_series(data)
    fig, ax = plt.subplots(figsize=(width_mm * MM, height_mm * MM))
    _closure_panel(ax, lats, np.nanmean(epr, 1), np.nanstd(epr, 1),
                   np.nanmean(psi0, 1), np.nanstd(psi0, 1), np.nanmean(res, 1))
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Transport (Sv)")
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.13, top=0.97)
    save(fig, outdir, name)
    t = data["time"]
    print(f"CAPTION: Volume closure of the closed-boundary overturning ({str(t[0])[:4]}–"
          f"{str(t[-1])[:4]} mean). Net surface freshwater flux E−P−R (black; positive = net "
          "freshwater loss from the ocean) and the surface value of the closed-boundary "
          "overturning streamfunction ψ(0) (red; negative = net inflow) for the region north of "
          "each latitude. Orange: residual ψ(0) + (E−P−R), values in Sv, equal to minus the mean "
          "volume tendency and expected to vanish for a volume-conserving control volume. Green "
          "shading: ±0.1 Sv. Error bars: ±1 standard deviation of the monthly values.")
    return fig


def fig_volume_closure_seasonal(data, outdir, seasons=("DJF", "MAM", "JJA", "SON"),
                                width_mm=180, height_mm=150, name="Fig_volume_closure_seasonal"):
    lats = data["lats"]
    psi0, epr, res = closure_series(data)
    mon = _months(data)
    fig, axs = plt.subplots(2, 2, figsize=(width_mm * MM, height_mm * MM), sharex=True, sharey=True)
    stats = []
    for s in seasons:
        sel = np.isin(mon, SEASON_MONTHS[s])
        stats.append((np.nanmean(epr[:, sel], 1), np.nanstd(epr[:, sel], 1),
                      np.nanmean(psi0[:, sel], 1), np.nanstd(psi0[:, sel], 1),
                      np.nanmean(res[:, sel], 1)))
    for n, (ax, s, st) in enumerate(zip(axs.flat, seasons, stats)):
        _closure_panel(ax, lats, *st, label_fs=5.5, rot=90, legend=False,
                       res_name=r"Residual, $\psi(0)$ + (E − P − R) = −dV/dt")
        ax.set_title(f"({'abcd'[n]})", loc="left")
        ax.set_title(s, loc="center")
        ax.set_xticks(lats[::2])
        ax.set_xticklabels([lat_label(v) for v in lats[::2]])
    ymax = max(abs(a.get_ylim()[1]) for a in axs.flat)
    for a in axs.flat:
        a.set_ylim(-ymax, ymax)
    for a in axs[1]:
        a.set_xlabel("Latitude")
    for a in axs[:, 0]:
        a.set_ylabel("Transport (Sv)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.17, top=0.95, wspace=0.06, hspace=0.25)
    save(fig, outdir, name)
    print("CAPTION: As Fig. (annual closure) but for seasonal means. In seasonal means the "
          "residual ψ(0) + (E−P−R) equals minus the seasonal volume (sea-level) tendency of each "
          "closed region and therefore need not vanish.")
    return fig


def fig_volume_closure_by_latitude(data, outdir, ncols=4, width_mm=180, height_mm=200,
                                   name="Fig_volume_closure_by_latitude"):
    """Monthly climatology (Jan-Dec) of E-P-R, psi(0) and residual for every latitude."""
    lats = data["lats"]
    psi0, epr, res = closure_series(data)
    mon = _months(data)
    clim = lambda X, f: np.array([f(X[:, mon == m], 1) for m in range(1, 13)]).T   # (lat, 12)
    E_m, E_s = clim(epr, np.nanmean), clim(epr, np.nanstd)
    P_m, P_s = clim(psi0, np.nanmean), clim(psi0, np.nanstd)
    R_m = clim(res, np.nanmean)
    n = len(lats)
    nrows = int(np.ceil((n + 1) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(width_mm * MM, height_mm * MM), sharex=True)
    axs = axs.flatten()
    x = np.arange(1, 13)
    kw = dict(capsize=1.5, elinewidth=0.6, capthick=0.6, ms=3, lw=1.0, zorder=3)
    for i, lat0 in enumerate(lats):
        ax = axs[i]
        ax.axhspan(-0.1, 0.1, color=BAND_C, lw=0, zorder=0)
        ax.axhline(0, color="0.5", lw=0.5, zorder=1)
        ax.errorbar(x, E_m[i], yerr=E_s[i], fmt="s-", color=EPR_C, mfc="white", ecolor="0.45", **kw)
        ax.errorbar(x, P_m[i], yerr=P_s[i], fmt="o-", color=PSI0_C, mfc="white", ecolor=PSI0_C, **kw)
        ax.plot(x, R_m[i], "D--", color=RES_C, ms=2.5, lw=0.9, zorder=4)
        lim = max(np.nanmax(np.abs(np.r_[E_m[i] + E_s[i], E_m[i] - E_s[i],
                                          P_m[i] + P_s[i], P_m[i] - P_s[i]])), 0.12) * 1.15
        ax.set_ylim(-lim, lim)
        ax.set_title(f"({'abcdefghijklmnopqrstuvwxyz'[i]})", loc="left", fontsize=7.5)
        ax.set_title(lat_label(lat0), loc="center", fontsize=8)
        ax.text(0.97, 0.05, f"res {np.nanmean(R_m[i]):+.3f}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6, fontweight="bold", color=RES_C)
        ax.grid(color="0.85", linestyle="--", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4, symmetric=True))
        ax.tick_params(labelsize=6.5)
        if i % ncols == 0:
            ax.set_ylabel("Sv")
    for i in range(n, len(axs)):
        axs[i].axis("off")
    for col in range(ncols):
        idx = [i for i in range(n) if i % ncols == col]
        if idx:
            a = axs[max(idx)]
            a.tick_params(labelbottom=True)
            a.set_xticks(x)
            a.set_xticklabels(MONTH_LBL)
            a.set_xlabel("Month")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=EPR_C, marker="s", mfc="white", label="E − P − R"),
               Line2D([], [], color=PSI0_C, marker="o", mfc="white", label=r"$\psi(0)$"),
               Line2D([], [], color=RES_C, marker="D", ls="--", label=r"$\psi(0)$ + (E−P−R) = −dV/dt"),
               Patch(color=BAND_C, label="±0.1 Sv")]
    axs[n].legend(handles=handles, loc="center", frameon=False, fontsize=7)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.06, top=0.96, wspace=0.28, hspace=0.42)
    save(fig, outdir, name)
    print("CAPTION: Monthly climatology of E−P−R (black), the closed-boundary surface value ψ(0) "
          "(red) and their sum (orange; = −dV/dt, the volume tendency) for the region north of "
          "each latitude. Error bars: ±1 standard deviation across years. 'res' gives the "
          "annual-mean residual (Sv).")
    return fig


# =====================================================
# 4. One-latitude budget figure (overturning, psi(0) budget, ITF segments)
# =====================================================
COMP_NAMES = ["Section", "A-B", "B-C", "C-D", "D-E", "E-F", "F-G", "Top", "West"]
EAST_NAMES = ["A-B", "B-C", "C-D", "D-E", "E-F", "F-G"]
ITF_NAMES = ("B-C", "C-D", "D-E")
PAL = {"A-B": "#4D4D4D", "B-C": "#8C2D04", "C-D": "#AE017E", "D-E": "#08519C",
       "E-F": "#006D2C", "F-G": "#252525"}
SEG_FIG = {"A-B": "A–B", "B-C": "B–C (Timor)", "C-D": "C–D (Lombok)",
           "D-E": "D–E (Malacca)", "E-F": "E–F", "F-G": "F–G"}
C_SEC, C_EPR, C_I, C_C, C_RES, C_OTH = "#1F4E79", "#111111", "#5E3C99", "#4D4D4D", "#1A7A3A", "#999999"


def _psi_from_trsp(tr):
    return -np.cumsum(tr[::-1])[::-1]


def segment_profiles_from_arrays(F, TWm, TSm, Zc, lat0, epr=np.nan):
    """Time-mean psi(z) per boundary component at one latitude.
    F: dict from closed_boundary_faces.npz; TWm, TSm: (k, face) time-mean transports."""
    li = int(np.argmin(np.abs(np.asarray(F["lats"]) - lat0)))
    wW, wS, labW, labS = F["wW"][li], F["wS"][li], F["labW"][li], F["labS"][li]

    def psi_of(cs):
        mW = np.isin(labW, [COMP_NAMES.index(c) for c in cs])
        mS = np.isin(labS, [COMP_NAMES.index(c) for c in cs])
        return _psi_from_trsp(TWm @ (wW * mW) + TSm @ (wS * mS))

    present = [c for c in EAST_NAMES
               if ((labW == COMP_NAMES.index(c)).any() or (labS == COMP_NAMES.index(c)).any())]
    prof = {c: psi_of([c]) for c in present}
    a_io = _psi_from_trsp(TWm @ wW + TSm @ wS)
    a_sec = psi_of(["Section"])
    itf_present = [c for c in ITF_NAMES if c in present]
    a_I = psi_of(itf_present) if itf_present else np.zeros_like(a_io)
    oth = psi_of(["Top", "West"])
    C0 = float(a_io[0])
    return dict(lat0=float(F["lats"][li]), a_z=level_tops(Zc), a_io=a_io, a_sec=a_sec, a_I=a_I,
                prof=prof, SEGS=present, SEC0=float(a_sec[0]), I0=float(a_I[0]),
                OTH0=float(oth[0]), C0=C0, EPR=float(epr), RES=C0 + float(epr))


def load_segment_profiles(outdir, lat0):
    """Read closed_boundary_faces.npz + boundary_face_transports.nc (from ecco_closed_imoc)."""
    import xarray as xr
    F = dict(np.load(os.path.join(outdir, "closed_boundary_faces.npz")))
    with xr.open_dataset(os.path.join(outdir, "boundary_face_transports.nc")) as ds:
        TWm = ds.TW.mean("time").values
        TSm = ds.TS.mean("time").values
        Zc = ds.Z.values
    li = int(np.argmin(np.abs(F["lats"] - lat0)))
    tf = os.path.join(outdir, f"transports_north_of_{float(F['lats'][li]):+05.1f}.nc")
    epr = np.nan
    if os.path.exists(tf):
        with xr.open_dataset(tf) as T:
            if "fw_in" in T:
                epr = -float(T.fw_in.mean())
    return segment_profiles_from_arrays(F, TWm, TSm, Zc, lat0, epr)


def fig_lat0_budget_from(seg, outdir, name=None):
    """Your 6-panel figure: (a) overturning at LAT0, (b) psi(0) budget, (c-f) ITF segments."""
    import matplotlib.gridspec as gridspec
    LAT0, a_z, a_io, a_sec, a_I = seg["lat0"], seg["a_z"], seg["a_io"], seg["a_sec"], seg["a_I"]
    prof, SEGS = seg["prof"], seg["SEGS"]
    SEC0, I0, OTH0, EPR, C0, RES = (seg[k] for k in ("SEC0", "I0", "OTH0", "EPR", "C0", "RES"))
    name = name or f"Fig_budget_{lat_label(LAT0).replace('°', '')}"
    fmt = lambda v: f"{v:+.3f}" if abs(v) < 1 else f"{v:+.2f}"
    BOXA = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92)

    def surface_marker(ax, x, y, col):
        ax.plot(x, y, "o", ms=4, mfc="white", mec=col, mew=1.0, zorder=6, clip_on=False)

    fig = plt.figure(figsize=(180 * MM, 160 * MM))
    gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[1.15, 1.0], left=0.075, right=0.92,
                           bottom=0.08, top=0.96, hspace=0.45, wspace=0.12)
    ax_a, ax_b = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4])
    pax = [fig.add_subplot(gs[1, c]) for c in range(4)]

    # (a) overturning profiles
    yz = a_z
    ax_a.axvline(0, color="k", lw=0.7)
    ax_a.fill_betweenx(yz, 0, a_io, where=a_io >= 0, color=POS_C, alpha=0.25, lw=0, interpolate=True)
    ax_a.fill_betweenx(yz, 0, a_io, where=a_io < 0, color=NEG_C, alpha=0.25, lw=0, interpolate=True)
    ax_a.plot(a_sec, yz, color=C_SEC, lw=1.4, label=f"Section {lat_label(LAT0)}")
    ax_a.plot(a_I, yz, color=C_I, lw=1.4, ls=(0, (4, 2)), label="ITF (eastern boundary)")
    ax_a.plot(a_io, yz, color="k", lw=1.7, label="Closed boundary")
    for pr, col in ((a_I, C_I), (a_io, "k"), (a_sec, C_SEC)):
        surface_marker(ax_a, pr[0], yz[0], col)
    xmax = 4 * np.ceil(max(np.nanmax(abs(a_sec)), np.nanmax(abs(a_io)), np.nanmax(abs(a_I)), 1)
                       * 1.05 / 4)
    ax_a.set_xlim(-xmax, xmax)
    ax_a.set_xticks(np.arange(-xmax, xmax + 1, xmax / 2))
    for pr, col, nm, yt in [(a_io, "k", "Closed boundary", 3500), (a_sec, C_SEC, "Section", 4500)]:
        k = int(np.nanargmax(np.abs(pr)))
        ax_a.plot(pr[k], yz[k], "o", color=col, ms=3.8, zorder=5, clip_on=False)
        ax_a.annotate(f"{nm} max {pr[k]:+.1f} Sv at {a_z[k]:.0f} m", xy=(pr[k], yz[k]),
                      xytext=(0.97 * xmax, yt), ha="right", va="center", fontsize=7,
                      fontweight="bold", color=col, bbox=BOXA,
                      arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=0, shrinkB=2))
    ax_a.set_ylim(6000, 0)
    ax_a.set_yticks([0, 1000, 2000, 3000, 4000, 5000, 6000])
    ax_a.set_xlabel("ψ(z) = −(net inflow below z) (Sv)")
    ax_a.set_ylabel("Depth (m)")
    ax_a.set_title(f"(a) {lat_label(LAT0)} overturning", loc="left")
    ax_a.grid(True, ls="--", lw=0.3, alpha=0.5)
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=7, frameon=True,
                framealpha=0.95, edgecolor="0.7")

    # (b) psi(0) budget (segments carrying < 0.005 Sv are left out of the bars)
    SEGS = [c for c in SEGS if abs(float(prof[c][0])) >= 0.005]
    labels = [f"Section\n{lat_label(LAT0)}"] + [SEG_FIG[s].split(" (")[0] for s in SEGS] + ["ITF\ntotal"]
    vals = [SEC0] + [float(prof[s][0]) for s in SEGS] + [I0]
    cols = [C_SEC] + [PAL[s] for s in SEGS] + [C_I]
    if abs(OTH0) >= 0.005:
        labels.append("Other\nedges"); vals.append(OTH0); cols.append(C_OTH)
    if np.isfinite(EPR):
        labels.append("E−P−R"); vals.append(EPR); cols.append(C_EPR)
    labels.append("Closed"); vals.append(C0); cols.append(C_C)
    if np.isfinite(EPR):
        labels.append("Resid."); vals.append(RES); cols.append(C_RES)
    x = np.arange(len(vals))
    nS = len(SEGS)
    ax_b.axhline(0, color="k", lw=0.6, zorder=1)
    bars = ax_b.bar(x, vals, color=cols, width=0.62, zorder=2, edgecolor=cols, linewidth=0.6)
    for b, v, c in zip(bars, vals, cols):
        ax_b.annotate(fmt(v), (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                      xytext=(0, 2.5 if v >= 0 else -9.5), ha="center", fontsize=7,
                      fontweight="bold", color=c, zorder=3)
    top = max(max(abs(v) for v in vals) * 1.30, 0.1)
    for xl in (0.5, 1.5 + nS):
        ax_b.axvline(xl, color="0.55", lw=0.5, ls=":", zorder=0)
    ax_b.text(1 + nS / 2, top * 0.9, "Indonesian Throughflow", ha="center", va="center",
              fontsize=7, fontweight="bold", color=C_I)
    ax_b.set_ylim(-top, top)
    ax_b.set_xlim(-0.6, len(vals) - 0.4)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=7, linespacing=0.95)
    for t, c in zip(ax_b.get_xticklabels(), cols):
        t.set_color(c)
    ax_b.set_ylabel("ψ(0) = −(full-depth net inflow) (Sv)")
    ax_b.yaxis.set_label_position("right")
    ax_b.yaxis.tick_right()
    ax_b.text(0.99, 0.03, "ψ(0) < 0: into region", transform=ax_b.transAxes, ha="right",
              va="bottom", fontsize=7, color="0.35")
    ax_b.set_title(f"(b) {lat_label(LAT0)} volume budget", loc="left")
    ax_b.grid(True, axis="y", ls="--", lw=0.3, alpha=0.5, zorder=0)

    # (c-f) ITF through the three largest segments and in total
    top3 = sorted(SEGS, key=lambda s: -abs(prof[s][0]))[:3]
    top3 = [s for s in EAST_NAMES if s in top3]
    keys = top3 + ["__total__"]
    seg_lo = min([min(np.nanmin(prof[s]), 0.0) for s in top3] + [0.0])
    seg_hi = max([max(np.nanmax(prof[s]), 0.0) for s in top3] + [0.0])
    seg_span = max(seg_hi - seg_lo, 1.0)
    for i, ax in enumerate(pax):
        if i >= len(keys):
            ax.axis("off")
            continue
        key = keys[i]
        if key == "__total__":
            p, col, nm = a_I, C_I, "ITF total"
            lo, hi = min(np.nanmin(p), 0.0), max(np.nanmax(p), 0.0)
            span = max(hi - lo, 1.0)
        else:
            p, col, nm = prof[key], PAL[key], f"ITF {SEG_FIG[key]}"
            lo, hi, span = seg_lo, seg_hi, seg_span
        ax.axvline(0, color="k", lw=0.7)
        ax.fill_betweenx(a_z, 0, p, color=col, alpha=0.18, lw=0)
        ax.plot(p, a_z, color=col, lw=1.7 if key == "__total__" else 1.4)
        surface_marker(ax, p[0], a_z[0], col)
        ax.text(0.06, 0.04, f"ψ(0) = {fmt(p[0])} Sv", transform=ax.transAxes, ha="left",
                va="bottom", fontsize=7, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.6))
        ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
        ax.set_ylim(2000, 0)
        ax.set_yticks([0, 500, 1000, 1500, 2000])
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Depth (m)")
        ax.set_xlabel("ψ(z) (Sv)")
        ax.set_title(f"({chr(99 + i)}) {nm}", loc="left", fontsize=8)
        ax.grid(True, ls="--", lw=0.3, alpha=0.5)

    save(fig, outdir, name)
    for lab, b in zip(labels, bars):
        print(f"  {lab.replace(chr(10), ' '):18s} bar = {b.get_height():+.4f} Sv")
    return fig


def fig_lat0_budget(results_dir, lat0, outdir=None):
    seg = load_segment_profiles(results_dir, lat0)
    return fig_lat0_budget_from(seg, outdir or os.path.join(results_dir, "figures"))


# =====================================================
# 5. All figures
# =====================================================

def make_all(data, results_dir, outdir=None, budget_lats=(-35.0, -15.0, -10.0, 0.0), show=True):
    outdir = outdir or os.path.join(results_dir, "figures")
    figs = [fig_profiles(data, outdir), fig_lat_depth(data, outdir), fig_seasonal(data, outdir),
            fig_volume_closure(data, outdir), fig_volume_closure_seasonal(data, outdir),
            fig_volume_closure_by_latitude(data, outdir), fig_transports(data, outdir)]
    for l in budget_lats:
        try:
            figs.append(fig_lat0_budget(results_dir, l, outdir))
        except Exception as e:
            print(f"  budget figure at {l}: {e}")
    if show:
        plt.show()
    else:
        for f in figs:
            if f is not None:
                plt.close(f)
    return figs


# =====================================================================
# 6. JOURNAL EDITION (overrides the definitions above)
#    Larger, darker, bolder: 180 mm double column, 9-10.5 pt text,
#    1.2 pt axes, 1.6-2.0 pt data lines, dark red/blue fills.
# =====================================================================
VERSION = "journal-3 (2026-11-18)"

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
BOXJ = dict(boxstyle="round,pad=0.25", fc="white", ec="k", lw=0.8)
LET = "abcdefghijklmnopqrstuvwxyz"


def _j():
    return mpl.rc_context(J_RC)


def _nice_lim(v, step):
    return step * np.ceil(max(v, 1e-9) / step)


# ---------------------------------------------------------------------
# Fig. 2: time-mean psi(z), one panel per latitude
# ---------------------------------------------------------------------
def fig_profiles(data, outdir, ncols=4, include_empty=True, z_bot=6000, width_mm=180,
                 height_mm=215, xstep=8, name="Fig_IMOC_closed_profiles"):
    with _j():
        use = np.ones(len(data["lats"]), bool) if include_empty else active(data)
        lats = data["lats"][use]
        pm = np.nanmean(data["psi"][use], axis=1)
        Z = data.get("Zl", data["Z"])
        n = len(lats)
        nrows = int(np.ceil(n / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(width_mm * MM, height_mm * MM),
                                sharex=True, sharey=True)
        axs = np.atleast_1d(axs).flatten()
        xmax = _nice_lim(np.nanmax(np.abs(pm)), xstep)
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
            ax.text(0.04, 0.04, rf"$\psi_{{(0)}}$ = {prof[0]:.2f} Sv", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=8, fontweight="bold", bbox=BOXJ, zorder=6)
            ax.set_title(f"({LET[i]})", loc="left", fontsize=10)
            ax.set_title(lat_label(lat0), loc="center", fontsize=10.5)
            if i % ncols == 0:
                ax.set_ylabel("Depth (m)")
        axs[0].yaxis.set_major_locator(mticker.MultipleLocator(1000))
        axs[0].set_xticks(np.arange(-xmax + xstep, xmax - 1e-9, xstep))
        for col in range(ncols):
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
          "north of each latitude. Red (blue) shading: positive (negative) values. ψ(0) is the surface "
          "value, equal to minus the net volume transport into the region.")
    return fig


# ---------------------------------------------------------------------
# Seasonal psi, latitude-depth
# ---------------------------------------------------------------------
def fig_seasonal(data, outdir, seasons=("DJF", "MAM", "JJA", "SON"), width_mm=180,
                 height_mm=140, n_levels=41, ref_depth=1000.0, z_break=100.0, z_bot=6000.0,
                 upper_frac=0.1, depth_ticks=(0, 50, 100, 1000, 2000, 3000, 4000, 5000, 6000),
                 cmap="seismic", include_empty=False, name="Fig_IMOC_closed_seasonal"):
    with _j():
        use = np.ones(len(data["lats"]), bool) if include_empty else active(data)
        lats = data["lats"][use]
        ps = seasonal_means(data, seasons)[:, use, :]
        depth = data.get("Zl", data["Z"])
        to_axis = lambda d: np.interp(np.asarray(d, float), [0, z_break, z_bot], [0, upper_frac, 1])
        vmax = float(2 * np.ceil(np.nanmax(np.abs(ps)) / 2))
        levels = np.linspace(-vmax, vmax, n_levels)
        fig, axs = plt.subplots(2, 2, figsize=(width_mm * MM, height_mm * MM),
                                sharex=True, sharey=True, constrained_layout=True)
        fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.03, hspace=0.05)
        LAT2D, Y2D = np.meshgrid(lats, to_axis(depth))
        xt = lats[::2] if lats.size > 8 else lats
        for k, (ax, s) in enumerate(zip(axs.flat, seasons)):
            d = ps[k].T
            cf = ax.contourf(LAT2D, Y2D, d, levels=levels, cmap=cmap, extend="both")
            ax.contour(LAT2D, Y2D, d, levels=[0], colors="k", linewidths=2.0)
            ax.axhline(to_axis(ref_depth), color="k", lw=1.0, ls=(0, (4, 3)))
            ax.set_title(f"({LET[k]})", loc="left")
            ax.set_title(s, loc="center", fontsize=11)
            ax.set_ylim(1.0, 0.0)
            ax.set_xlim(lats.min(), lats.max())
            ax.set_yticks(to_axis(depth_ticks))
            ax.set_yticklabels([str(v) for v in depth_ticks])
            ax.set_xticks(xt)
            ax.set_xticklabels([lat_label(v) for v in xt])
        for ax in axs[1]:
            ax.set_xlabel("Latitude")
        for ax in axs[:, 0]:
            ax.set_ylabel("Depth (m)")
        cb = fig.colorbar(cf, ax=axs, shrink=0.92, pad=0.02, aspect=28)
        cb.set_label(r"$\Psi_{IO}$ (Sv)", fontweight="bold", fontsize=10)
        cb.ax.yaxis.set_major_locator(mticker.MaxNLocator(9, integer=True, symmetric=True))
        cb.ax.tick_params(width=1.1, length=3, labelsize=8.5)
        cb.outline.set_linewidth(1.2)
        for t in cb.ax.get_yticklabels():
            t.set_fontweight("bold")
        save(fig, outdir, name)
    print("CAPTION: Seasonal-mean closed-boundary Indian Ocean overturning streamfunction Ψ_IO (Sv) "
          "from ECCO V4r4: (a) DJF, (b) MAM, (c) JJA, (d) SON. Red (blue): positive (negative); thick "
          f"black line: zero contour. The upper {z_break:g} m is stretched for display; "
          f"dashed line: {ref_depth:g} m.")
    return fig


# ---------------------------------------------------------------------
# Surface residual: E-P-R vs psi(0)
# ---------------------------------------------------------------------
def _closure_lims(stats, band=0.1):
    """Common (lo, hi) over a list of (ep_m, ep_s, p0_m, p0_s, r_m)."""
    v = np.concatenate([np.r_[e + es, e - es, p + ps, p - ps, r, band, -band]
                        for e, es, p, ps, r in stats])
    return np.nanmin(v), np.nanmax(v)


def _closure_panel(ax, lats, ep_m, ep_s, p0_m, p0_s, r_m, label_fs=8, rot=0, band=0.1,
                   legend=False, res_name=r"Residual, $\psi(0)$ + (E − P − R)", ms=6.5, lims=None):
    ax.axhspan(-band, band, color=BAND_C, lw=0, zorder=0, label=f"±{band:g} Sv")
    ax.axhline(0, color="0.35", lw=0.9, zorder=1)
    kw = dict(capsize=3, elinewidth=1.1, capthick=1.1, ms=ms, mew=1.5, lw=1.8, zorder=3)
    ax.errorbar(lats, ep_m, yerr=ep_s, fmt="s-", color=EPR_C, mfc="white", mec=EPR_C,
                ecolor="0.3", label="E − P − R (oceFWflx)", **kw)
    ax.errorbar(lats, p0_m, yerr=p0_s, fmt="o-", color=PSI0_C, mfc="white", mec=PSI0_C,
                ecolor=PSI0_C, label=r"Closed-boundary surface value, $\psi(0)$", **kw)
    ax.plot(lats, r_m, "D--", color=RES_C, ms=ms * 0.7, lw=1.4, zorder=4, label=res_name)
    lo, hi = lims if lims is not None else _closure_lims([(ep_m, ep_s, p0_m, p0_s, r_m)], band)
    rng = hi - lo
    ytxt = hi + 0.05 * rng                                   # value strip above all data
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
    if legend:
        ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=1, edgecolor="k",
                  fontsize=8.5, handlelength=2.8, columnspacing=1.4)


def fig_volume_closure(data, outdir, width_mm=180, height_mm=118, name="Fig_volume_closure"):
    with _j():
        lats = data["lats"]
        psi0, epr, res = closure_series(data)
        fig, ax = plt.subplots(figsize=(width_mm * MM, height_mm * MM))
        _closure_panel(ax, lats, np.nanmean(epr, 1), np.nanstd(epr, 1),
                       np.nanmean(psi0, 1), np.nanstd(psi0, 1), np.nanmean(res, 1))
        ax.set_xlabel("Latitude of southern boundary")
        ax.set_ylabel("Transport (Sv)")
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=True, edgecolor="k", fontsize=8.5,
                   bbox_to_anchor=(0.5, 0.0), handlelength=2.8, columnspacing=1.4)
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.25, top=0.97)
        save(fig, outdir, name)
    t = data["time"]
    print(f"CAPTION: Volume closure of the closed-boundary overturning ({str(t[0])[:4]}–{str(t[-1])[:4]} "
          "mean). E−P−R (black; positive = net freshwater loss from the ocean) and the surface value "
          "of the closed-boundary streamfunction ψ(0) (red; negative = net inflow) for the region north "
          "of each latitude. Orange: residual ψ(0) + (E−P−R) (values in Sv), equal to minus the mean "
          "volume tendency. Green shading: ±0.1 Sv. Error bars: ±1 standard deviation of monthly values.")
    return fig


def fig_volume_closure_seasonal(data, outdir, seasons=("DJF", "MAM", "JJA", "SON"),
                                width_mm=180, height_mm=165, name="Fig_volume_closure_seasonal"):
    with _j():
        lats = data["lats"]
        psi0, epr, res = closure_series(data)
        mon = _months(data)
        stats = []
        for s in seasons:
            sel = np.isin(mon, SEASON_MONTHS[s])
            stats.append((np.nanmean(epr[:, sel], 1), np.nanstd(epr[:, sel], 1),
                          np.nanmean(psi0[:, sel], 1), np.nanstd(psi0[:, sel], 1),
                          np.nanmean(res[:, sel], 1)))
        lims = _closure_lims(stats)
        fig, axs = plt.subplots(2, 2, figsize=(width_mm * MM, height_mm * MM), sharex=True, sharey=True)
        for k, (ax, s, st) in enumerate(zip(axs.flat, seasons, stats)):
            _closure_panel(ax, lats, *st, label_fs=7, rot=90, legend=False, ms=5, lims=lims,
                           res_name=r"Residual, $\psi(0)$ + (E − P − R) = −dV/dt")
            ax.set_title(f"({LET[k]})", loc="left")
            ax.set_title(s, loc="center", fontsize=11)
            ax.set_xticks(lats[::2])
            ax.set_xticklabels([lat_label(v) for v in lats[::2]])
        for a in axs[1]:
            a.set_xlabel("Latitude of southern boundary")
        for a in axs[:, 0]:
            a.set_ylabel("Transport (Sv)")
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=True, edgecolor="k", fontsize=8.5,
                   bbox_to_anchor=(0.5, 0.0), handlelength=2.8, columnspacing=1.4)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.16, top=0.96, wspace=0.07, hspace=0.24)
        save(fig, outdir, name)
    print("CAPTION: As the annual closure figure but for seasonal means: (a) DJF, (b) MAM, (c) JJA, "
          "(d) SON. In seasonal means the residual ψ(0) + (E−P−R) equals minus the seasonal volume "
          "(sea-level) tendency of each closed region and need not vanish.")
    return fig


# ---------------------------------------------------------------------
# One-latitude budget figure
# ---------------------------------------------------------------------
def fig_lat0_budget_from(seg, outdir, name=None, width_mm=180, height_mm=185):
    import matplotlib.gridspec as gridspec
    LAT0, a_z, a_io, a_sec, a_I = seg["lat0"], seg["a_z"], seg["a_io"], seg["a_sec"], seg["a_I"]
    prof = seg["prof"]
    SEC0, I0, OTH0, EPR, C0, RES = (seg[k] for k in ("SEC0", "I0", "OTH0", "EPR", "C0", "RES"))
    name = name or f"Fig_budget_{lat_label(LAT0).replace('°', '')}"
    fmt = lambda v: f"{v:+.3f}" if abs(v) < 1 else f"{v:+.2f}"

    def surface_marker(ax, x, y, col):
        ax.plot(x, y, "o", ms=5.5, mfc="white", mec=col, mew=1.5, zorder=6, clip_on=False)

    with _j():
        fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
        gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[1.2, 1.0], left=0.08, right=0.905,
                               bottom=0.07, top=0.965, hspace=0.50, wspace=0.14)
        ax_a, ax_b = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4])
        pax = [fig.add_subplot(gs[1, c]) for c in range(4)]

        # (a) overturning at LAT0
        yz = a_z
        ax_a.axvline(0, color="k", lw=0.9)
        ax_a.fill_betweenx(yz, 0, a_io, where=a_io >= 0, color=POS_D, alpha=0.3, lw=0, interpolate=True)
        ax_a.fill_betweenx(yz, 0, a_io, where=a_io < 0, color=NEG_D, alpha=0.3, lw=0, interpolate=True)
        ax_a.plot(a_sec, yz, color=C_SEC, lw=1.8, label=f"Section {lat_label(LAT0)}")
        ax_a.plot(a_I, yz, color=C_I, lw=1.8, ls=(0, (4, 2)), label="ITF (eastern boundary)")
        ax_a.plot(a_io, yz, color="k", lw=2.2, label="Closed boundary")
        for pr, col in ((a_I, C_I), (a_io, "k"), (a_sec, C_SEC)):
            surface_marker(ax_a, pr[0], yz[0], col)
        amax = max(np.nanmax(np.abs(a_sec)), np.nanmax(np.abs(a_io)), np.nanmax(np.abs(a_I)), 1)
        step = 7 if amax > 14 else (5 if amax > 8 else 2)
        xmax = _nice_lim(amax * 1.05, 2 * step)
        ax_a.set_xlim(-xmax, xmax)
        ax_a.xaxis.set_major_locator(mticker.MultipleLocator(xmax / 2))
        # maxima: markers on the curves, values listed in one box (no crossing leader lines)
        ys = 0.60
        for pr, col, nm in [(a_io, "k", "Closed boundary"), (a_sec, C_SEC, "Section")]:
            k = int(np.nanargmax(np.abs(pr)))
            ax_a.plot(pr[k], yz[k], "o", color=col, ms=6, mec="white", mew=1.0, zorder=7)
            ax_a.text(0.975, ys, f"{nm} max {pr[k]:+.1f} Sv at {a_z[k]:.0f} m",
                      transform=ax_a.transAxes, ha="right", va="center", fontsize=8.5,
                      fontweight="bold", color=col,
                      bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.8))
            ys -= 0.09
        ax_a.set_ylim(6000, 0)
        ax_a.set_yticks([0, 1000, 2000, 3000, 4000, 5000, 6000])
        ax_a.set_xlabel("ψ(z) = −(net inflow below z) (Sv)")
        ax_a.set_ylabel("Depth (m)")
        ax_a.set_title(f"(a) {lat_label(LAT0)} overturning", loc="left")
        ax_a.grid(**GRID)
        ax_a.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=8.5, frameon=True,
                    framealpha=1, edgecolor="k")

        # (b) psi(0) budget
        SEGS = [c for c in seg["SEGS"] if abs(float(prof[c][0])) >= 0.005]
        labels = [f"Section\n{lat_label(LAT0)}"] + [SEG_FIG[s].split(" (")[0] for s in SEGS] + ["ITF\ntotal"]
        vals = [SEC0] + [float(prof[s][0]) for s in SEGS] + [I0]
        cols = [C_SEC] + [PAL[s] for s in SEGS] + [C_I]
        if abs(OTH0) >= 0.005:
            labels.append("Other\nedges"); vals.append(OTH0); cols.append(C_OTH)
        if np.isfinite(EPR):
            labels.append("E−P−R"); vals.append(EPR); cols.append(C_EPR)
        labels.append("Closed"); vals.append(C0); cols.append(C_C)
        if np.isfinite(EPR):
            labels.append("Resid."); vals.append(RES); cols.append(C_RES)
        x = np.arange(len(vals))
        nS = len(SEGS)
        ax_b.axhline(0, color="k", lw=0.9, zorder=1)
        bars = ax_b.bar(x, vals, color=cols, width=0.66, zorder=2, edgecolor="k", linewidth=0.7)
        for b, v, c in zip(bars, vals, cols):
            ax_b.annotate(fmt(v), (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                          xytext=(0, 3 if v >= 0 else -11), ha="center", fontsize=8,
                          fontweight="bold", color=c, zorder=3)
        top = max(max(abs(v) for v in vals) * 1.32, 0.1)
        for xl in (0.5, 1.5 + nS):
            ax_b.axvline(xl, color="0.45", lw=0.8, ls=":", zorder=0)
        ax_b.text(1 + nS / 2, top * 0.88, "Indonesian Throughflow", ha="center", va="center",
                  fontsize=8.5, fontweight="bold", color=C_I)
        ax_b.set_ylim(-top, top)
        ax_b.set_xlim(-0.6, len(vals) - 0.4)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels([l.replace("\n", " ") for l in labels], fontsize=8.5,
                             rotation=35, ha="right", rotation_mode="anchor")
        for t, c in zip(ax_b.get_xticklabels(), cols):
            t.set_color(c)
        ax_b.set_ylabel("ψ(0) = −(full-depth net inflow) (Sv)")
        ax_b.yaxis.set_label_position("right")
        ax_b.yaxis.tick_right()
        ax_b.text(0.985, 0.03, "ψ(0) < 0: into region", transform=ax_b.transAxes, ha="right",
                  va="bottom", fontsize=8, fontweight="bold", color="0.25")
        ax_b.set_title(f"(b) {lat_label(LAT0)} volume budget", loc="left")
        ax_b.grid(axis="y", **GRID)
        ax_b.set_axisbelow(True)

        # (c-f) ITF segments and total
        top3 = sorted(SEGS, key=lambda s: -abs(prof[s][0]))[:3]
        top3 = [s for s in EAST_NAMES if s in top3]
        keys = top3 + ["__total__"]
        seg_lo = min([min(np.nanmin(prof[s]), 0.0) for s in top3] + [0.0])
        seg_hi = max([max(np.nanmax(prof[s]), 0.0) for s in top3] + [0.0])
        seg_span = max(seg_hi - seg_lo, 1.0)
        for i, ax in enumerate(pax):
            if i >= len(keys):
                ax.axis("off")
                continue
            key = keys[i]
            if key == "__total__":
                p, col, nm = a_I, C_I, "ITF total"
                lo, hi = min(np.nanmin(p), 0.0), max(np.nanmax(p), 0.0)
                span = max(hi - lo, 1.0)
            else:
                p, col, nm = prof[key], PAL[key], f"ITF {SEG_FIG[key]}"
                lo, hi, span = seg_lo, seg_hi, seg_span
            ax.axvline(0, color="k", lw=0.9)
            ax.fill_betweenx(a_z, 0, p, color=col, alpha=0.25, lw=0)
            ax.plot(p, a_z, color=col, lw=2.0)
            surface_marker(ax, p[0], a_z[0], col)
            ax.text(0.06, 0.04, f"ψ(0) = {fmt(p[0])} Sv", transform=ax.transAxes, ha="left",
                    va="bottom", fontsize=8.5, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.9))
            ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
            ax.set_ylim(2000, 0)
            ax.set_yticks([0, 500, 1000, 1500, 2000])
            if i:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("Depth (m)")
            ax.set_xlabel("ψ(z) (Sv)")
            ax.set_title(f"({chr(99 + i)}) {nm}", loc="left", fontsize=9.5)
            ax.grid(**GRID)
        save(fig, outdir, name)
    for lab, b in zip(labels, bars):
        print(f"  {lab.replace(chr(10), ' '):18s} bar = {b.get_height():+.4f} Sv")
    return fig


def make_journal(data, results_dir, outdir=None, budget_lats=(-35.0,), show=True):
    """The five manuscript figures."""
    outdir = outdir or os.path.join(results_dir, "figures")
    figs = [fig_profiles(data, outdir), fig_seasonal(data, outdir),
            fig_volume_closure(data, outdir), fig_volume_closure_seasonal(data, outdir)]
    for l in budget_lats:
        figs.append(fig_lat0_budget(results_dir, l, outdir))
    if show:
        plt.show()
    return figs
