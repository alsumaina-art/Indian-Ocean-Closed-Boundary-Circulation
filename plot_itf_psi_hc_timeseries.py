#!/usr/bin/env python3
"""
plot_itf_psi_hc_timeseries.py  -  ITF inflow, psi_IO and H_c anomalies at 35S (ECCO V4r4)
==========================================================================================
Author : Alsumaina K N, Centre for Atmospheric Sciences, IIT Delhi

Input  : closed_budget.nc from ecco_closed_budget.py (nothing is recomputed)
           V_itf  (lat, time)     ITF inflow B-C + C-D + D-E                         [Sv]
           psi_IO (lat, time, k)  closed-boundary overturning, Eq. (4)               [Sv]
           H_c    (lat, time, k)  closed-boundary heat transport, Eq. (5); k=0 total  [PW]
Series : the same upper-cell definitions as ecco_closed_budget.py (closed_budget_summary.csv):
         z_m  = level top of max |time-mean psi_IO| above 1500 m (surface excluded)
         z_c  = first zero crossing of the time-mean psi_IO below z_m (linear interpolation);
                no crossing -> the whole column is the upper cell (H_dp = 0)
         LAYER = "cell" (default) - every series describes the upper cell, surface to z_c:
           ITF(0-z_c)  = ITF inflow (B-C + C-D + D-E) summed from the surface to z_c     [Sv]
           psi_IO(z_m) = upper-cell strength (the maximum of psi_IO inside 0-z_c)       [Sv]
           H_up        = H_c(0) - H_c(z_c), heat transport of the upper cell            [PW]
         LAYER = "inflow" - every series uses the inflow layer, surface to z_m:
           ITF(0-z_m), psi_IO(z_m), H_c(0) - H_c(z_m)  (the last depends on T_ref = 0 degC,
           because the layer carries a net volume transport psi_IO(z_m))
         Per-level ITF comes from boundary_face_fluxes.nc + boundary_faces.npz.
         z_m and z_c are fixed from the time mean, as in the summary table, and applied every month.
Anomaly: mean seasonal cycle removed, then a centred 12-month running mean.
Output : Fig_ITF_psi_Hc_timeseries.pdf/.png/.tiff (600 dpi) and a CSV of the plotted series;
         correlations at zero lag and at the best lag (|lag| <= 12 months) are printed.

Run in a notebook cell:
  exec(open("/home/phd/Downloads/plot_itf_psi_hc_timeseries.py").read())
  S = load_series(); fig_timeseries(S)
  TS = load_series(); fig11(TS)          # Fig. 11: (a) time series, (b) lag correlation, (c) regression
Fig. 11c legend: regression line (slope, r) and 95 % confidence interval (shaded); the numerical
         95 % range of the slope is printed in the notebook output only.
"""
import os

import numpy as np

# =============================================================================
# CONFIGURATION
# =============================================================================
OUT = "/home/phd/Downloads/closed_budget_out"
FIG_DIR = os.path.join(OUT, "figures")
LAT0 = -35.0              # southern boundary y0
UPPER_MAX = 1500.0        # z_m searched above this depth (m)
PSI_DEPTH = None          # None -> z_m (default); or a depth in m to use psi_IO at that level
LAYER = "cell"            # one switch for a consistent layer:
#   "cell"  : upper cell 0-z_c  -> ITF(0-z_c), psi_IO(z_m) = cell strength, H_up = H_c(0)-H_c(z_c)
#   "inflow": inflow layer 0-z_m -> ITF(0-z_m), psi_IO(z_m),                 H_c(0)-H_c(z_m)
ITF_MODE = {"cell": "zc", "inflow": "zm"}[LAYER]
HC_MODE = {"cell": "up", "inflow": "zm"}[LAYER]
PSI_SIGN = +1             # set -1 to plot -psi_IO (e.g. if you define the upper cell as positive)
SMOOTH = 12               # running-mean window (months); 1 = no smoothing
REMOVE_SEASONAL = True
SV_PER_PW = 10.0          # left/right axis ratio (Sv per PW); zero lines are aligned


def lat_label(v):
    return "EQ" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


# =============================================================================
# 1. SERIES
# =============================================================================
def _anomaly(x, months):
    x = np.asarray(x, float).copy()
    if REMOVE_SEASONAL:
        for m in range(1, 13):
            sel = months == m
            x[sel] -= np.nanmean(x[sel])
    else:
        x -= np.nanmean(x)
    if SMOOTH > 1:                            # same running mean as Fig. 10: window [i-6, i+5]
        y, h = np.full(x.size, np.nan), SMOOTH // 2
        for i in range(x.size):
            a, b = i - h, i - h + SMOOTH
            if a >= 0 and b <= x.size:
                y[i] = np.mean(x[a:b])
        x = y
    return x


def interp_at(z, zl, prof):
    """Same as ecco_closed_budget.py: profile at level tops zl -> depth z (NaN z -> 0)."""
    return float(np.interp(z, zl, prof)) if np.isfinite(z) else 0.0


def upper_cell(psi_mean, zl, upper_max=UPPER_MAX):
    """Same as ecco_closed_budget.py. z_m: level top of max |psi| above upper_max (surface
    excluded); z_c: first zero crossing of psi below z_m (linear interpolation), NaN = bottom."""
    cand = np.flatnonzero((zl <= upper_max) & (np.arange(zl.size) >= 1))
    k_m = int(cand[np.argmax(np.abs(psi_mean[cand]))])
    s = np.sign(psi_mean[k_m])
    for k in range(k_m, zl.size - 1):
        if np.sign(psi_mean[k + 1]) == -s:
            p1, p2 = psi_mean[k], psi_mean[k + 1]
            return k_m, float(zl[k] + (zl[k + 1] - zl[k]) * p1 / (p1 - p2))
    return k_m, np.nan


def _check_summary(y0, z_m, z_c, psi_up, h_up, h_dp):
    """Compare with closed_budget_summary.csv (same definitions -> should agree)."""
    f = os.path.join(OUT, "closed_budget_summary.csv")
    if not os.path.exists(f):
        return
    import pandas as pd
    t = pd.read_csv(f)
    col = "lat" if "lat" in t else t.columns[0]
    r = t.iloc[int(np.argmin(np.abs(t[col].values - y0)))]
    print("consistency with closed_budget_summary.csv:")
    for name, mine in (("z_m", z_m), ("z_c", z_c), ("psi_up", psi_up), ("H_up", h_up), ("H_dp", h_dp)):
        if name in r:
            ok = (np.isnan(mine) and np.isnan(r[name])) or abs(mine - r[name]) < 1e-3 * max(1, abs(mine))
            print(f"   {name:6s} here {mine:+10.4f}   summary {float(r[name]):+10.4f}   {'OK' if ok else 'DIFFERENT'}")


# boundary-segment labels as in ecco_closed_budget.py: COMP_NAMES =
# ["Section", "A-B", "B-C", "C-D", "D-E", "E-F", "F-G", "Top", "West"]  ->  ITF = B-C, C-D, D-E
ITF_IDS = (2, 3, 4)


def itf_levels(y0, v_itf_total):
    """ITF inflow per level (t, k) [Sv] from boundary_face_fluxes.nc + boundary_faces.npz,
    summed exactly as ecco_closed_budget.py does for V_itf; checked against V_itf."""
    import xarray as xr
    F = np.load(os.path.join(OUT, "boundary_faces.npz"))
    li = int(np.argmin(np.abs(F["lats"] - y0)))
    mW = np.isin(F["labW"][li], ITF_IDS)
    mS = np.isin(F["labS"][li], ITF_IDS)
    with xr.open_dataset(os.path.join(OUT, "boundary_face_fluxes.nc")) as fl:
        VW = fl.VW.transpose("time", "k", "fW").values
        VS = fl.VS.transpose("time", "k", "fS").values
    lev = (np.einsum("tkf,f->tk", VW, F["wW"][li] * mW)
           + np.einsum("tkf,f->tk", VS, F["wS"][li] * mS))
    err = np.nanmax(np.abs(lev.sum(1) - v_itf_total))
    print(f"ITF per level: full-depth sum vs V_itf in closed_budget.nc, max |diff| = {err:.2e} Sv "
          f"{'OK' if err < 1e-3 else 'CHECK ITF_IDS'}")
    return lev


def load_series(path=None):
    import xarray as xr
    path = path or os.path.join(OUT, "closed_budget.nc")
    with xr.open_dataset(path) as ds:
        b = ds.sel(lat=LAT0, method="nearest").load()
    y0 = float(b.lat)
    zl = np.abs(b.Zl.values.astype(float))
    psi = b.psi_IO.transpose("time", "k").values
    hc = b.H_c.transpose("time", "k").values
    k_m, z_c = upper_cell(psi.mean(0), zl)
    k_psi = k_m if PSI_DEPTH is None else int(np.argmin(np.abs(zl - PSI_DEPTH)))
    hc_zc = np.array([interp_at(z_c, zl, h) for h in hc])          # H_c(y0, z_c, t)
    hc_series = {"up": hc[:, 0] - hc_zc, "zm": hc[:, 0] - hc[:, k_m],
                 "deep": hc_zc, "total": hc[:, 0]}[HC_MODE]
    time = b.time.values
    months = time.astype("datetime64[M]").astype(int) % 12 + 1
    itf_k = itf_levels(y0, b.V_itf.values)                            # (t, k) ITF inflow per level
    itf_cum = np.cumsum(itf_k, axis=1)                                 # inflow from 0 to level bottom
    itf_top = lambda z: np.array([np.interp(z, zl, np.r_[0.0, c][:zl.size]) for c in itf_cum])
    itf_series = {"zm": itf_top(zl[k_m]),
                  "zc": itf_top(z_c) if np.isfinite(z_c) else itf_k.sum(1),
                  "total": itf_k.sum(1)}[ITF_MODE]
    raw = dict(itf=itf_series, psi=PSI_SIGN * psi[:, k_psi], hc=hc_series)
    S = dict(time=time, lat=y0, z_m=zl[k_m], z_c=z_c, z_psi=zl[k_psi], raw=raw,
             **{k: _anomaly(v, months) for k, v in raw.items()})
    zc_txt = "bottom (no crossing)" if not np.isfinite(z_c) else f"{z_c:.0f} m"
    print(f"y0 = {lat_label(y0)};  z_m = {zl[k_m]:.0f} m (psi_IO level k = {k_psi}), z_c = {zc_txt}")
    print(f"ITF ({ITF_MODE}) mean {raw['itf'].mean():+.2f} Sv of full-depth {itf_k.sum(1).mean():+.2f} Sv")
    print(f"time means: ITF {raw['itf'].mean():+.2f} Sv | psi_IO(z_m) {psi[:, k_m].mean():+.2f} Sv | "
          f"H_c(0) {hc[:, 0].mean():+.3f}, H_up {(hc[:, 0] - hc_zc).mean():+.3f}, "
          f"H_dp {hc_zc.mean():+.3f}, H(0-z_m) {(hc[:, 0] - hc[:, k_m]).mean():+.3f} PW  "
          f"-> LAYER = {LAYER}: ITF {ITF_MODE}, heat {HC_MODE}")
    _check_summary(y0, zl[k_m], z_c, psi[:, k_m].mean(), (hc[:, 0] - hc_zc).mean(), hc_zc.mean())
    print(f"anomaly s.d.: ITF {np.nanstd(S['itf']):.2f} Sv, psi_IO {np.nanstd(S['psi']):.2f} Sv, "
          f"{HC_MODE} {np.nanstd(S['hc']):.3f} PW")
    S["r"] = correlations(S)
    _save_csv(S)
    return S


def _corr(a, b, lag=0):
    """r(a(t), b(t+lag)) over common finite months."""
    if lag > 0:
        a, b = a[:-lag], b[lag:]
    elif lag < 0:
        a, b = a[-lag:], b[:lag]
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


def correlations(S, maxlag=12):
    pairs = {"ITF, psi": ("itf", "psi"), "ITF, Hc": ("itf", "hc"), "psi, Hc": ("psi", "hc")}
    r = {}
    print("\ncorrelations (smoothed anomalies; lag > 0: second series lags)")
    for name, (a, b) in pairs.items():
        r0 = _corr(S[a], S[b])
        lags = np.arange(-maxlag, maxlag + 1)
        rl = np.array([_corr(S[a], S[b], L) for L in lags])
        best = lags[np.nanargmax(np.abs(rl))]
        r[name] = r0
        print(f"  r({name:8s}) = {r0:+.2f}   best lag {best:+3d} months: r = {rl[lags == best][0]:+.2f}")
    print("  note: 12-month smoothing leaves ~1 independent value per year; judge significance with "
          "~26 degrees of freedom.")
    return r


def _save_csv(S):
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, f"timeseries_ITF_psi_Hc_{abs(int(S['lat']))}{'S' if S['lat'] < 0 else 'N'}.csv")
    h = {"up": "H_up", "zm": "H_0_zm", "deep": "H_dp", "total": "Hc0"}[HC_MODE]
    pd.DataFrame({"time": S["time"], f"ITF_{ITF_MODE}_Sv": S["raw"]["itf"], "psi_IO_zm_Sv": S["raw"]["psi"],
                  f"{h}_PW": S["raw"]["hc"], "ITF_anom_Sv": S["itf"], "psi_IO_zm_anom_Sv": S["psi"],
                  f"{h}_anom_PW": S["hc"]}).to_csv(f, index=False, float_format="%.5f")
    print(f"saved {f}")


# =============================================================================
# 2. FIGURE
# =============================================================================
def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10, "font.weight": "bold", "axes.labelweight": "bold",
        "axes.titleweight": "bold", "axes.linewidth": 1.4, "mathtext.default": "bf",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})


def fig_timeseries(S, name=None):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    _style()
    c_itf, c_psi, c_hc = "#B2182B", "#F07F2A", "#1F4E79"
    t = S["time"].astype("datetime64[D]")
    lab = lat_label(S["lat"])
    fig, ax = plt.subplots(figsize=(180 / 25.4, 80 / 25.4))
    ax2 = ax.twinx()
    ax.axhline(0, color="0.35", lw=1.0, ls="--", zorder=1)
    itf_lab = "ITF inflow"
    psi_lab = f"Ψ$_{{IO}}$ at {lab}"
    l1, = ax.plot(t, S["itf"], color=c_itf, lw=2.0, zorder=4, label=itf_lab)
    l2, = ax.plot(t, S["psi"], color=c_psi, lw=2.0, zorder=3, label=psi_lab)
    hname = "H$_c$"
    h_lab = f"{hname} at {lab}"
    l3, = ax2.plot(t, S["hc"], color=c_hc, lw=2.2, zorder=5, label=h_lab)

    sv = np.nanmax(np.abs(np.r_[S["itf"], S["psi"], S["hc"] * SV_PER_PW]))
    sv = np.ceil(sv * 1.12)
    ax.set_ylim(-sv, sv)
    ax2.set_ylim(-sv / SV_PER_PW, sv / SV_PER_PW)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    ax.set_ylabel("Volume transport anomaly (Sv)", fontsize=10)
    ax2.set_ylabel("Heat transport anomaly (PW)", fontsize=10, color=c_hc)
    ax2.tick_params(axis="y", colors=c_hc)
    ax2.spines["right"].set_color(c_hc)
    ax.set_xlabel("Time", fontsize=10)
    ax.xaxis.set_major_locator(mdates.YearLocator(4, month=1, day=1))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(np.datetime64("1991-10-01"), np.datetime64("2018-03-01"))
    for a in (ax, ax2):
        a.tick_params(direction="in", which="both", length=4, width=1.2, labelsize=9)
    ax.tick_params(top=True, which="both")
    ax.grid(ls="--", color="0.88", lw=0.8)

    r = S["r"]
    txt = (f"r(ITF, Ψ$_{{IO}}$) = {r['ITF, psi']:.2f}\nr(ITF, {hname}) = {r['ITF, Hc']:.2f}\n"
           f"r(Ψ$_{{IO}}$, {hname}) = {r['psi, Hc']:.2f}")
    ax.text(0.012, 0.04, txt, transform=ax.transAxes, fontsize=8, va="bottom", ha="left", zorder=10,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.4", lw=0.9))
    ax.legend(handles=[l1, l2, l3], loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              frameon=False, fontsize=9, handlelength=2.0, columnspacing=2.0)
    fig.tight_layout()
    name = name or f"Fig_ITF_psi_Hc_timeseries_{abs(int(S['lat']))}{'S' if S['lat'] < 0 else 'N'}"
    os.makedirs(FIG_DIR, exist_ok=True)
    b = os.path.join(FIG_DIR, name)
    fig.savefig(b + ".pdf", bbox_inches="tight")
    fig.savefig(b + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(b + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print(f"saved {b}.pdf / .png / .tiff")
    plt.show()
    return fig


# =============================================================================
# 3. FIG. 11 WITH LAG CORRELATION AND REGRESSION PANELS
# =============================================================================
R95, R99 = 0.39, 0.50       # |r| for 95 % and 99 % significance with N_eff = 26 (Section 2.5)
N_EFF = 26


def _regression(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    b, a = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    se = abs(b) * np.sqrt((1 - r ** 2) / (r ** 2 * (N_EFF - 2)))
    try:
        from scipy import stats
        t = stats.t.ppf(0.975, N_EFF - 2)
    except ImportError:
        t = 2.064
    return b, a, r, b - t * se, b + t * se


def fig11(S, maxlag=24, name=None):
    """(a) anomalies of ITF, psi_IO and H_c at y0 (as fig_timeseries);
    (b) lag correlations (positive lag: ITF / psi_IO leads); (c) H_c against ITF with regression."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    _style()
    c_itf, c_psi, c_hc = "#B2182B", "#F07F2A", "#1F4E79"
    lab = lat_label(S["lat"])
    t = S["time"].astype("datetime64[D]")
    fig = plt.figure(figsize=(180 / 25.4, 150 / 25.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.42, wspace=0.32)
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1])

    # (a) time series
    a2 = a.twinx()
    a.axhline(0, color="0.35", lw=1.0, ls="--", zorder=1)
    l1, = a.plot(t, S["itf"], color=c_itf, lw=1.9, zorder=4, label="ITF inflow")
    l2, = a.plot(t, S["psi"], color=c_psi, lw=1.9, zorder=3, label=f"Ψ$_{{IO}}$ at {lab}")
    l3, = a2.plot(t, S["hc"], color=c_hc, lw=2.1, zorder=5, label=f"H$_c$ at {lab}")
    sv = np.ceil(np.nanmax(np.abs(np.r_[S["itf"], S["psi"], S["hc"] * SV_PER_PW])) * 1.12)
    a.set_ylim(-sv, sv)
    a2.set_ylim(-sv / SV_PER_PW, sv / SV_PER_PW)
    a.set_zorder(a2.get_zorder() + 1)
    a.patch.set_visible(False)
    a.set_ylabel("Volume transport\nanomaly (Sv)", fontsize=9.5)
    a2.set_ylabel("Heat transport\nanomaly (PW)", fontsize=9.5, color=c_hc)
    a2.tick_params(axis="y", colors=c_hc)
    a2.spines["right"].set_color(c_hc)
    a.xaxis.set_major_locator(mdates.YearLocator(4, month=1, day=1))
    a.xaxis.set_minor_locator(mdates.YearLocator(1))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.set_xlim(np.datetime64("1991-10-01"), np.datetime64("2018-03-01"))
    a.set_xlabel("Time", fontsize=9.5)
    a.grid(ls="--", color="0.88", lw=0.8)
    r = S["r"]
    a.text(0.012, 0.04, f"r(ITF, Ψ$_{{IO}}$) = {r['ITF, psi']:.2f}\nr(ITF, H$_c$) = {r['ITF, Hc']:.2f}\n"
           f"r(Ψ$_{{IO}}$, H$_c$) = {r['psi, Hc']:.2f}", transform=a.transAxes, fontsize=7.5,
           va="bottom", ha="left", zorder=10, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.4", lw=0.8))
    a.legend(handles=[l1, l2, l3], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
             fontsize=8.5, handlelength=1.8, columnspacing=1.8)
    a.set_title("(a)", loc="left", fontsize=10, pad=16)

    # (b) lag correlation
    lags = np.arange(-maxlag, maxlag + 1)
    pairs = [("itf", "psi", c_psi, "-", "ITF – Ψ$_{IO}$"), ("itf", "hc", c_hc, "-", "ITF – H$_c$"),
             ("psi", "hc", "0.3", "--", "Ψ$_{IO}$ – H$_c$")]
    b.axhspan(-R95, R95, color="0.9", lw=0, zorder=0, label="|r| < 0.39 (not significant, 95 %)")
    for p_, q_, col, ls, labl in pairs:
        rl = np.array([_corr(S[p_], S[q_], L) for L in lags])
        k = np.nanargmax(rl)
        b.plot(lags, rl, color=col, ls=ls, lw=2.0, label=labl, zorder=3)
        b.plot(lags[k], rl[k], "o", color=col, ms=5, mec="black", mew=0.7, zorder=4)
        print(f"  lag correlation {labl:22s}: max r = {rl[k]:+.2f} at lag {lags[k]:+d} months, "
              f"r(0) = {rl[lags == 0][0]:+.2f}")
    b.axhline(R99, color="0.5", lw=0.8, ls=":")
    b.axhline(-R99, color="0.5", lw=0.8, ls=":")
    b.axvline(0, color="0.35", lw=0.9, ls="--")
    b.set_xlim(-maxlag, maxlag)
    b.set_ylim(-0.6, 1.05)
    b.set_xticks(np.arange(-maxlag, maxlag + 1, 6))
    b.set_xlabel("Lag (months; > 0: first series leads)", fontsize=9)
    b.set_ylabel("Correlation", fontsize=9.5)
    b.legend(loc="lower center", fontsize=6.8, frameon=False, handlelength=1.8, ncol=1)
    b.grid(ls=":", color="0.85", lw=0.7)
    b.set_title("(b)", loc="left", fontsize=10)

    # (c) regression of H_c on ITF
    x, y = S["itf"], S["hc"]
    sl, ic, rr, lo, hi = _regression(x, y)
    yrs = S["time"].astype("datetime64[Y]").astype(int) + 1970
    sc = c.scatter(x, y, c=yrs, cmap="viridis", s=7, lw=0, zorder=3)
    xx = np.linspace(np.nanmin(x), np.nanmax(x), 50)
    ok = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[ok].mean(), y[ok].mean()            # least-squares line passes through the means
    y_lo, y_hi = ym + lo * (xx - xm), ym + hi * (xx - xm)
    c.fill_between(xx, np.minimum(y_lo, y_hi), np.maximum(y_lo, y_hi), color="0.6", alpha=0.35,
                   lw=0, zorder=2, label="95 % confidence interval")
    c.plot(xx, sl * xx + ic, color="black", lw=1.8, zorder=4,
           label=f"{sl:.3f} PW Sv$^{{-1}}$, r = {rr:.2f}")
    c.axhline(0, color="0.5", lw=0.7)
    c.axvline(0, color="0.5", lw=0.7)
    c.legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.9, edgecolor="0.4",
             handlelength=1.6)
    cb = fig.colorbar(sc, ax=c, pad=0.02, fraction=0.06)
    cb.set_label("Year", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    c.set_xlabel("ITF inflow anomaly (Sv)", fontsize=9)
    c.set_ylabel(f"H$_c$ anomaly at {lab} (PW)", fontsize=9)
    c.grid(ls=":", color="0.85", lw=0.7)
    c.set_title("(c)", loc="left", fontsize=10)
    print(f"  regression H_c on ITF: {sl:.3f} PW/Sv (95 % {lo:.3f}-{hi:.3f}), r = {rr:.2f}, N_eff = {N_EFF}")

    for ax in (a, b, c):
        ax.tick_params(direction="in", which="both", top=True, right=ax is not a, length=3.5, width=1.1,
                       labelsize=8.5)
    a2.tick_params(direction="in", length=3.5, width=1.1, labelsize=8.5)
    name = name or f"Fig11_ITF_psi_Hc_{abs(int(S['lat']))}{'S' if S['lat'] < 0 else 'N'}_lag_regression"
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out + ".pdf", bbox_inches="tight")
    fig.savefig(out + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(out + ".tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print(f"saved {out}.pdf / .png / .tiff")
    plt.show()
    return fig


if __name__ == "__main__":
    fig_timeseries(load_series())