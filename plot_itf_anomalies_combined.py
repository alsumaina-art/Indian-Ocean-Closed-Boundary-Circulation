"""
Combined figure: anomalies of H_c and psi_IO at eight latitudes (top, rows of 3, 3 and 2; the row of
2 is centred) + ITF inflow, psi_IO and H_c anomalies at 35°S (bottom).

  top panel      = Fig_ITF_psi_Hc_timeseries_35S   (fig_timeseries in plot_itf_psi_hc_timeseries.py)
  lower panels   = Fig10_anomalies_Hup_psi_zm      (H_c of the upper cell and psi_IO(z_m), anomalies)

Nothing is recomputed in a new way. Every series, the upper-cell depths z_m and z_c, the anomaly
(mean seasonal cycle removed), the 12-month running mean and the correlations come from the
functions of YOUR plot_itf_psi_hc_timeseries.py, which this script loads (ITF_SCRIPT).
The lower panels use the same plotting as Fig. 10 (thin = monthly anomalies, thick = 12-month
running means, both axes symmetric about zero, r = correlation of the running means).
The printed r values must equal those in your original figures:
    top: 0.73, 0.79, 0.98    lower: 0.98, 0.98, 0.90, 0.81, 0.76, 0.91, 0.81, 0.35

Run in a notebook cell:
    exec(open("/home/phd/Downloads/plot_itf_anomalies_combined.py").read())
"""
import os
import string

import numpy as np
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

# =============================================================================
# SETTINGS
# =============================================================================
ITF_SCRIPT = "/home/phd/Downloads/plot_itf_psi_hc_timeseries.py"   # your script (functions only)
LAT_TARGETS = [-35, -30, -20, -10, 0, 10, 20, 25]
WINDOW = 12                    # months, centred running mean (as Fig. 10)
ITF_LABEL = "(i)"              # latitude panels (top) = (a)-(h), ITF panel (bottom) = (i)
OUT_NAME = "Fig_ITF_timeseries_and_anomalies_combined"

C_ITF, C_PSI, C_HC = "#B2182B", "#F07F2A", "#1F4E79"     # top panel (as fig_timeseries)
C_H, C_I = "#1f4e79", "#e8702a"                           # lower panels (as Fig. 10)

mpl.rcParams.update({                                      # Fig. 10 style; top panel sizes set below
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8, "font.weight": "bold",
    "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "mathtext.default": "bf", "pdf.fonttype": 42, "ps.fonttype": 42,
})


# =============================================================================
# 1. DATA (all definitions from your plot_itf_psi_hc_timeseries.py)
# =============================================================================
def load_itf_module(path=ITF_SCRIPT):
    """Load the functions and settings of your script without running its figure."""
    ns = {"__name__": "itf_module", "__file__": path}
    exec(compile(open(path).read(), path, "exec"), ns)
    return ns


def anomaly(t, y):
    """Mean seasonal cycle removed (as Fig. 10)."""
    t = np.asarray(t).astype("datetime64[M]")
    m = (t - t.astype("datetime64[Y]")).astype(int) + 1
    y = np.asarray(y, float).copy()
    for mm in range(1, 13):
        s = m == mm
        if s.any():
            y[s] -= np.nanmean(y[s])
    return y


def running_mean(y, n=WINDOW):
    """Centred running mean, window [i-6, i+5], NaN where incomplete (as Fig. 10)."""
    out, h = np.full(y.size, np.nan), n // 2
    for i in range(y.size):
        a, b = i - h, i - h + n
        if a >= 0 and b <= y.size:
            out[i] = np.mean(y[a:b])
    return out


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 2 else np.nan


def load_lat_series(M):
    """H_c of the upper cell and psi_IO(z_m) at each latitude, with the same z_m, z_c and
    layer switch (LAYER / HC_MODE / PSI_DEPTH / PSI_SIGN) as your ITF script."""
    import xarray as xr
    out = []
    with xr.open_dataset(os.path.join(M["OUT"], "closed_budget.nc")) as ds:
        for la in LAT_TARGETS:
            b = ds.sel(lat=la, method="nearest").load()
            zl = np.abs(b.Zl.values.astype(float))
            psi = b.psi_IO.transpose("time", "k").values
            hc = b.H_c.transpose("time", "k").values
            k_m, z_c = M["upper_cell"](psi.mean(0), zl)
            k_psi = k_m if M["PSI_DEPTH"] is None else int(np.argmin(np.abs(zl - M["PSI_DEPTH"])))
            hc_zc = np.array([M["interp_at"](z_c, zl, h) for h in hc])
            h = {"up": hc[:, 0] - hc_zc, "zm": hc[:, 0] - hc[:, k_m],
                 "deep": hc_zc, "total": hc[:, 0]}[M["HC_MODE"]]
            i = M["PSI_SIGN"] * psi[:, k_psi]
            t = b.time.values
            h_an, i_an = anomaly(t, h), anomaly(t, i)
            out.append(dict(lat=float(b.lat), t=t.astype("datetime64[M]").astype("datetime64[D]"),
                            h=h_an, i=i_an, hr=running_mean(h_an), ir=running_mean(i_an)))
    return out


def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


# =============================================================================
# 2. FIGURE (positions in mm from the bottom of the figure)
# =============================================================================
FIG_W, FIG_H = 180.0, 206.0
PW_, PG_ = 42.0, 15.5            # latitude panels: axes width and gap (gap holds the tick values)
RH, RG = 32.0, 6.0               # latitude panels: axes height and gap between rows
X0 = 14.0                        # left edge of the first column
X1 = X0 + 3 * PW_ + 2 * PG_      # right edge of the third column
XC = (X0 + X1) / 2               # centre of the panel block
ROW_Y = [92.0 + 2 * (RH + RG), 92.0 + (RH + RG), 92.0]     # bottoms of rows 1, 2, 3 (top block)
LEG_Y = 79.0                     # legend of the latitude panels
TOP_Y, TOP_H = 27.0, 42.0        # ITF panel (bottom of the figure): axes bottom and height
TOP_X0, TOP_X1 = X0, X1          # ITF panel spans exactly the same width as the panels above


def _add(fig, x0, y0, w, h):
    return fig.add_axes([x0 / FIG_W, y0 / FIG_H, w / FIG_W, h / FIG_H])


def panel_positions():
    """3, 3, 2 panels; the row of 2 is centred under the rows of 3."""
    pos = []
    for row, n in zip(ROW_Y, (3, 3, 2)):
        start = XC - (n * PW_ + (n - 1) * PG_) / 2
        pos += [(start + j * (PW_ + PG_), row) for j in range(n)]
    return pos


def draw_top(fig, S):
    """Same drawing as fig_timeseries() in plot_itf_psi_hc_timeseries.py."""
    SV_PER_PW = S["SV_PER_PW"]
    t = S["time"].astype("datetime64[D]")
    lab = "EQ" if S["lat"] == 0 else f"{abs(S['lat']):g}°{'S' if S['lat'] < 0 else 'N'}"
    ax = _add(fig, TOP_X0, TOP_Y, TOP_X1 - TOP_X0, TOP_H)
    ax2 = ax.twinx()
    ax.axhline(0, color="0.35", lw=1.0, ls="--", zorder=1)
    l1, = ax.plot(t, S["itf"], color=C_ITF, lw=2.0, zorder=4, label="ITF inflow")
    l2, = ax.plot(t, S["psi"], color=C_PSI, lw=2.0, zorder=3, label=f"Ψ$_{{IO}}$ at {lab}")
    l3, = ax2.plot(t, S["hc"], color=C_HC, lw=2.2, zorder=5, label=f"H$_c$ at {lab}")
    sv = np.ceil(np.nanmax(np.abs(np.r_[S["itf"], S["psi"], S["hc"] * SV_PER_PW])) * 1.12)
    ax.set_ylim(-sv, sv)
    ax2.set_ylim(-sv / SV_PER_PW, sv / SV_PER_PW)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_ylabel("Volume transport anomaly (Sv)", fontsize=10)
    ax2.set_ylabel("Heat transport anomaly (PW)", fontsize=10, color=C_HC)
    ax2.tick_params(axis="y", colors=C_HC)
    ax2.spines["right"].set_color(C_HC)
    ax.set_xlabel("Time", fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(4, month=1, day=1))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(np.datetime64("1991-10-01"), np.datetime64("2018-03-01"))
    for a in (ax, ax2):
        a.tick_params(direction="in", which="both", length=4, width=1.2, labelsize=9)
        for s in a.spines.values():
            s.set_linewidth(1.4)
    ax2.spines["right"].set_color(C_HC)
    ax.tick_params(top=True, which="both")
    ax.grid(ls="--", color="0.88", lw=0.8)
    r = S["r"]
    txt = (f"r(ITF, Ψ$_{{IO}}$) = {r['ITF, psi']:.2f}\nr(ITF, H$_c$) = {r['ITF, Hc']:.2f}\n"
           f"r(Ψ$_{{IO}}$, H$_c$) = {r['psi, Hc']:.2f}")
    ax.text(0.47, 0.04, txt, transform=ax.transAxes, fontsize=8, va="bottom", ha="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.4", lw=0.9))
    ax.legend(handles=[l1, l2, l3], loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3,
              frameon=False, fontsize=9, handlelength=2.0, columnspacing=2.0)
    if ITF_LABEL:
        ax.set_title(ITF_LABEL, loc="left", fontsize=10, pad=5)
    for tl in ax.get_xticklabels() + ax.get_yticklabels() + ax2.get_yticklabels():
        tl.set_fontweight("bold")
    return ax


def draw_lat_panels(fig, series):
    """Same drawing as Fig. 10 (one panel per latitude, dual y-axis)."""
    letters = string.ascii_lowercase                 # (a)-(h)
    pos = panel_positions()
    for n, (S, (x, y)) in enumerate(zip(series, pos)):
        t, h, hr, i, ir = S["t"], S["h"], S["hr"], S["i"], S["ir"]
        ax1 = _add(fig, x, y, PW_, RH)
        ax1.plot(t, h, color=C_H, lw=0.6, alpha=0.35)
        l1, = ax1.plot(t, hr, color=C_H, lw=1.5, label=r"$H_c$ anomaly")
        ax1.axhline(0, color="black", lw=0.7, ls="--", alpha=0.6)
        first, last = n in (0, 3, 6), n in (2, 5, 7)        # outer left / outer right panels
        if first:
            ax1.set_ylabel("PW", color=C_H)
        ax1.tick_params(axis="y", labelcolor=C_H)
        ax2 = ax1.twinx()
        ax2.plot(t, i, color=C_I, lw=0.6, alpha=0.35)
        l2, = ax2.plot(t, ir, color=C_I, lw=1.5, label=r"$\Psi_{IO}$ anomaly")
        if last:
            ax2.set_ylabel("Sv", color=C_I)
        ax2.tick_params(axis="y", labelcolor=C_I)
        ymax_h = max(float(np.nanmax(np.abs(h))), 1e-6) * 1.05
        ymax_i = max(float(np.nanmax(np.abs(i))), 1e-6) * 1.05
        ax1.set_ylim(-ymax_h, ymax_h)
        ax2.set_ylim(-ymax_i, ymax_i)
        ax1.grid(alpha=0.25, linestyle="--")
        ax1.set_title(f"({letters[n]})", loc="left")
        ax1.set_title(lat_label(S["lat"]), loc="center")
        ax1.xaxis.set_major_locator(mdates.YearLocator(8, month=1, day=1))   # 1992, 2000, 2008, 2016
        ax1.xaxis.set_minor_locator(mdates.YearLocator(4, month=1, day=1))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax1.tick_params(axis="x", labelsize=7.0)
        blank = mpl.lines.Line2D([], [], color="none")
        ax2.legend([blank], [f"r = {corr(hr, ir):.2f}"], fontsize=7, frameon=True, framealpha=0.9,
                   loc="upper right", handlelength=0, handletextpad=0, borderpad=0.3)
        if y == ROW_Y[-1]:                                  # years only on the bottom row
            ax1.set_xlabel("Time")
        else:
            ax1.tick_params(axis="x", labelbottom=False)
        for a in (ax1, ax2):
            for tl in a.get_xticklabels() + a.get_yticklabels():
                tl.set_fontweight("bold")
    fig.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="center", ncol=2, frameon=False,
               fontsize=8.5, bbox_to_anchor=(XC / FIG_W, LEG_Y / FIG_H), handlelength=2.5)


def make_figure(S_top, series, out_dir):
    fig = plt.figure(figsize=(FIG_W / 25.4, FIG_H / 25.4))
    draw_top(fig, S_top)
    draw_lat_panels(fig, series)
    os.makedirs(out_dir, exist_ok=True)
    b = os.path.join(out_dir, OUT_NAME)
    fig.savefig(b + ".pdf", bbox_inches="tight")
    fig.savefig(b + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(b + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print(f"saved {b}.pdf / .png / .tiff")
    plt.show()
    return fig


def run():
    M = load_itf_module()
    S_top = M["load_series"]()                       # top panel, exactly as your ITF figure
    S_top["SV_PER_PW"] = M["SV_PER_PW"]
    series = load_lat_series(M)
    print("\ncheck against the original figures")
    print("  top  : r(ITF, psi) = %.2f, r(ITF, Hc) = %.2f, r(psi, Hc) = %.2f   (original 0.73, 0.79, 0.98)"
          % (S_top["r"]["ITF, psi"], S_top["r"]["ITF, Hc"], S_top["r"]["psi, Hc"]))
    print("  lower: " + ", ".join(f"{lat_label(S['lat'])} {corr(S['hr'], S['ir']):.2f}" for S in series)
          + "\n         (original 0.98, 0.98, 0.90, 0.81, 0.76, 0.91, 0.81, 0.35)")
    return make_figure(S_top, series, M["FIG_DIR"])


if __name__ == "__main__":
    run()
