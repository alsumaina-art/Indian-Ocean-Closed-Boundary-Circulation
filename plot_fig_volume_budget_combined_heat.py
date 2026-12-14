"""
Combined volume-budget figure: the volume-closure figure as panel (a) and the 35°S budget
figure as panels (b)–(g). Values, legends and labels are the same as in the two separate
figures; only the panel letters change ((a)–(f) of the 35°S figure become (b)–(g)).

  (a)     E − P − R, closed-boundary surface value psi(0) and residual at every latitude
  (b)     35°S overturning: section, ITF (eastern boundary), closed boundary
  (c)     35°S volume budget
  (d–g)   ITF B–C, C–D, D–E and ITF total, upper 2000 m

Inputs (from ecco_closed_budget.py):
    closed_budget_out/closed_budget.nc          psi_IO, fw_in (lat, time, k)
    closed_budget_out/boundary_faces.npz        faces, ±1 weights, segment labels
    closed_budget_out/boundary_face_fluxes.nc   volume on every face (time, k, face)

Notebook:   D = load();  fig_volume_budget(D)
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# =====================================================
# 0. Settings
# =====================================================
OUT = "/home/phd/Downloads/closed_budget_out"
FIG_DIR = os.path.join(OUT, "figures")
FIG_NAME = "Fig_volume_budget_combined_heat"
LAT0 = -35.0
BAND = 0.1                         # shaded band in panel (a), Sv
SAVE_TIFF = True

COMP_NAMES = ["Section", "A-B", "B-C", "C-D", "D-E", "E-F", "F-G", "Top", "West"]
ITF_SEGS = ["B-C", "C-D", "D-E"]
SEG_TITLE = {"B-C": "ITF B–C (Timor)", "C-D": "ITF C–D (Lombok)", "D-E": "ITF D–E (Malacca)"}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "font.weight": "bold", "axes.labelweight": "bold",
    "axes.titleweight": "bold", "axes.linewidth": 1.2, "xtick.major.width": 1.1,
    "ytick.major.width": 1.1, "xtick.direction": "out", "ytick.direction": "out",
    "mathtext.default": "bf", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})

C_EPR, C_PSI0, C_RES = "#111111", "#8B0000", "#D95F02"
C_SEC, C_ITF, C_CLOSED = "#1F4E79", "#5E3C99", "#000000"
C_SEG = {"B-C": "#8C2D04", "C-D": "#AE017E", "D-E": "#08519C"}
GRID = dict(color="0.6", lw=0.6, ls=":")
SHOW_HEAT = True                   # panel (c): also print the heat transport of each component (PW)
C_HEAT = "#B35806"                 # colour of the heat labels
RHO0_CP = 1029.0 * 3994.0          # J m-3 K-1


# =====================================================
# 1. Data (same calculations as the two separate figures)
# =====================================================
def load(out=OUT):
    import xarray as xr
    import pandas as pd
    with xr.open_dataset(os.path.join(out, "closed_budget.nc")) as ds:
        D = dict(lats=ds.lat.values.astype(float), Zl=ds.Zl.values.astype(float),
                 time=pd.DatetimeIndex(ds.time.values),
                 psi=ds.psi_IO.values, fw_in=ds.fw_in.values)
    D["out"] = out
    print(f"loaded closed_budget.nc: {D['lats'].size} latitudes, {D['time'].size} months "
          f"({D['time'][0]:%b %Y} – {D['time'][-1]:%b %Y})")
    return D


def component_profiles(D, lat0=LAT0):
    """Time-mean psi(z) = −(net inflow below z) of each boundary component at y0 = lat0."""
    import xarray as xr
    F = dict(np.load(os.path.join(D["out"], "boundary_faces.npz")))
    li = int(np.argmin(np.abs(F["lats"] - lat0)))
    with xr.open_dataset(os.path.join(D["out"], "boundary_face_fluxes.nc")) as f:
        VW = np.nan_to_num(f.VW.mean("time").values)                         # (k, face) Sv
        VS = np.nan_to_num(f.VS.mean("time").values)
    wW, wS, lW, lS = F["wW"][li], F["wS"][li], F["labW"][li], F["labS"][li]

    def psi_of(names):
        ids = [COMP_NAMES.index(n) for n in names]
        mW, mS = np.isin(lW, ids) & (wW != 0), np.isin(lS, ids) & (wS != 0)
        inflow = VW[:, mW] @ wW[mW] + VS[:, mS] @ wS[mS]
        return -np.flip(np.cumsum(np.flip(inflow)))

    P = {n: psi_of([n]) for n in ["Section"] + ITF_SEGS}
    P["ITF"] = psi_of(ITF_SEGS)
    P["Other"] = psi_of([n for n in COMP_NAMES if n not in ["Section"] + ITF_SEGS])
    P["Closed"] = psi_of(COMP_NAMES)
    return P


def component_heat(D, lat0=LAT0):
    """Time-mean heat transport INTO the region (PW, relative to 0 degC) through each boundary
    component at y0 = lat0, from the same faces and weights as component_profiles().
    312 months, month-length weighted (as H_c in the rest of the paper)."""
    import xarray as xr
    import pandas as pd
    F = dict(np.load(os.path.join(D["out"], "boundary_faces.npz")))
    li = int(np.argmin(np.abs(F["lats"] - lat0)))
    with xr.open_dataset(os.path.join(D["out"], "boundary_face_fluxes.nc")) as f:
        t = pd.DatetimeIndex(f.time.values.astype("datetime64[M]"))
        w = t.days_in_month.values.astype(float)
        w /= w.sum()
        HW = np.nan_to_num(f.HW.transpose("time", "k", ...).values)       # (time, k, west faces)
        HS = np.nan_to_num(f.HS.transpose("time", "k", ...).values)       # (time, k, south faces)
        units = f.HW.attrs.get("units", "?")
    HW = np.tensordot(w, HW, axes=(0, 0)).sum(0)              # (face,) full depth, time mean
    HS = np.tensordot(w, HS, axes=(0, 0)).sum(0)
    wW, wS, lW, lS = F["wW"][li], F["wS"][li], F["labW"][li], F["labS"][li]

    def heat_of(names):
        ids = [COMP_NAMES.index(n) for n in names]
        mW, mS = np.isin(lW, ids) & (wW != 0), np.isin(lS, ids) & (wS != 0)
        return HW[mW] @ wW[mW] + HS[mS] @ wS[mS]

    H = {n: heat_of([n]) for n in ["Section"] + ITF_SEGS}
    H["ITF"] = heat_of(ITF_SEGS)
    H["Closed"] = heat_of(COMP_NAMES)
    raw = abs(H["ITF"])                                       # bring to PW whatever the file units
    scale = 1e-15 if raw > 1e12 else (RHO0_CP * 1e-15 if raw > 1e3 else 1.0)
    H = {k: v * scale for k, v in H.items()}
    print(f"heat transport into the region at {lat0:+.0f} (PW, rel. 0 degC; file units '{units}', "
          f"scale {scale:.3g}):")
    for k, v in H.items():
        print(f"   {k:8s} {v:+.3f} PW")
    print("   check: ITF should be about +1.26 PW, Section about -1.25 PW, Closed = H_c(35S, 0) = +0.005 PW")
    return H


def closure_stats(D):
    """Mean and standard deviation of the monthly values at every latitude."""
    p0 = D["psi"][:, :, 0]                       # psi_IO(y0, 0) = −net inflow (lat, time)
    epr = -D["fw_in"]                            # E − P − R (lat, time)
    res = p0 + epr
    return dict(epr=(epr.mean(1), epr.std(1)), psi0=(p0.mean(1), p0.std(1)), res=res.mean(1))


# =====================================================
# 2. Helpers
# =====================================================
def lat_label(v):
    return "0°" if v == 0 else f"{abs(v):g}°{'S' if v < 0 else 'N'}"


def fmt(v):
    """+14.90, -10.15, -0.286, +0.514, -0.002 (as in the separate figure)."""
    s = f"{v:+.2f}" if abs(v) >= 1 else f"{v:+.3f}"
    return s.replace("−", "-")


def _max_upper(psi, Zl, zmax=1500.0):
    k = np.flatnonzero(Zl <= zmax)
    i = k[np.argmax(np.abs(psi[k]))]
    return psi[i], Zl[i]


def save(fig, name=FIG_NAME):
    os.makedirs(FIG_DIR, exist_ok=True)
    base = os.path.join(FIG_DIR, name)
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.png", dpi=600, bbox_inches="tight")
    if SAVE_TIFF:
        fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    print(f"saved {base}.pdf/.png{'/.tiff' if SAVE_TIFF else ''}")


# =====================================================
# 3. Figure
# =====================================================
def fig_volume_budget(D, lat0=LAT0, name=FIG_NAME):
    S = closure_stats(D)
    P = component_profiles(D, lat0)
    li = int(np.argmin(np.abs(D["lats"] - lat0)))
    epr0 = -D["fw_in"][li].mean()                                             # E − P − R (Sv)
    H = component_heat(D, lat0) if SHOW_HEAT else None
    return draw(S, P, epr0, D["lats"], D["Zl"], D["lats"][li], name, H)


def draw(S, P, epr0, lats, Zl, lat, name=FIG_NAME, H=None):
    L = lat_label(lat)
    fig = plt.figure(figsize=(180 / 25.4, 240 / 25.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.95, 1.05, 0.95], hspace=0.45, wspace=0.30,
                          left=0.09, right=0.91, top=0.98, bottom=0.05)

    # ---------- (a) volume closure at every latitude ----------
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(lats.size)
    (me, se), (mp, sp), mr = S["epr"], S["psi0"], S["res"]
    h_band = ax.axhspan(-BAND, BAND, color="#D9EAD3", lw=0)
    ax.axhline(0, color="0.35", lw=0.8)
    h_epr = ax.errorbar(x, me, yerr=se, fmt="s-", color=C_EPR, mfc="white", mew=1.6, ms=6, lw=1.6,
                        capsize=3, elinewidth=1.0, ecolor="0.3", zorder=4)
    h_p0 = ax.errorbar(x, mp, yerr=sp, fmt="o-", color=C_PSI0, mfc="white", mew=1.6, ms=6.5, lw=1.6,
                       capsize=3, elinewidth=1.0, zorder=4)
    h_res, = ax.plot(x, mr, "D--", color=C_RES, ms=5, lw=1.3, zorder=5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks(np.arange(-1.0, 1.01, 0.25))
    for xi, r in zip(x, mr):
        ax.text(xi, 0.97, fmt(r), ha="center", va="top", fontsize=7.2, color=C_RES)
    ax.set_xticks(x)
    ax.set_xticklabels([lat_label(v) for v in lats])
    ax.set_xlim(-0.5, lats.size - 0.5)
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Transport (Sv)")
    ax.grid(**GRID)
    ax.legend([h_band, h_res, h_epr, h_p0],
              ["±0.1 Sv", "Residual, ψ(0) + (E − P − R)", "E − P − R (oceFWflx)",
               "Closed-boundary surface value, ψ(0)"],
              loc="lower right", ncol=2, fontsize=7.2, frameon=True, framealpha=1.0,
              edgecolor="0.2", columnspacing=1.5, handlelength=2.2, borderpad=0.5)
    ax.set_title("(a)", loc="left", fontsize=10)

    # ---------- (b) overturning at lat0 ----------
    ax = fig.add_subplot(gs[1, :2])
    pc = P["Closed"]
    ax.fill_betweenx(Zl, 0, pc, where=pc >= 0, color="#E6A5A0", alpha=0.75, lw=0)
    ax.fill_betweenx(Zl, 0, pc, where=pc < 0, color="#B9CFE4", alpha=0.95, lw=0)
    ax.plot(P["Section"], Zl, color=C_SEC, lw=1.8, label=f"Section {L}")
    ax.plot(P["ITF"], Zl, color=C_ITF, lw=1.8, ls="--", label="ITF (eastern boundary)")
    ax.plot(pc, Zl, color=C_CLOSED, lw=2.6, label="Closed boundary")
    for key, col in (("Section", C_SEC), ("ITF", C_ITF), ("Closed", C_CLOSED)):
        ax.plot(P[key][0], 0, "o", mfc="white", mec=col, mew=1.8, ms=6, zorder=6, clip_on=False)
    vc, zc = _max_upper(pc, Zl)
    vs, zs = _max_upper(P["Section"], Zl)
    ax.plot(vc, zc, "ko", ms=5, zorder=6)
    ax.plot(vs, zs, "o", color=C_SEC, ms=5, zorder=6)
    ax.text(0.98, 0.60, f"Closed boundary max {vc:+.1f} Sv at {zc:.0f} m", transform=ax.transAxes,
            ha="right", va="center", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=0.9))
    ax.text(0.98, 0.51, f"Section max {vs:+.1f} Sv at {zs:.0f} m", transform=ax.transAxes,
            ha="right", va="center", fontsize=7.2, color=C_SEC,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_SEC, lw=0.9))
    ax.axvline(0, color="0.3", lw=0.9)
    ax.set_ylim(6000, 0)
    ax.set_xlim(-28, 28)
    ax.set_xticks([-28, -14, 0, 14, 28])
    ax.set_xticklabels(["−28", "−14", "0", "14", "28"])
    ax.set_xlabel("ψ(z) = −(net inflow below z) (Sv)")
    ax.set_ylabel("Depth (m)")
    ax.grid(**GRID)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True, edgecolor="0.2")
    ax.set_title(f"(b) {L} overturning", loc="left", fontsize=10)

    # ---------- (c) full-depth volume budget at lat0 ----------
    ax = fig.add_subplot(gs[1, 2:])
    items = [(f"Section {L}", P["Section"][0], C_SEC)]
    items += [(s.replace("-", "–"), P[s][0], C_SEG[s]) for s in ITF_SEGS]
    items += [("ITF total", P["ITF"][0], C_ITF)]
    if abs(P["Other"][0]) >= 0.005:
        items += [("Other", P["Other"][0], "0.65")]
    items += [("E–P–R", epr0, "k"), ("Closed", pc[0], "0.45"), ("Resid.", pc[0] + epr0, "#1B7837")]
    xb = np.arange(len(items))
    vals = np.array([v for _, v, _ in items])
    ax.bar(xb, vals, 0.62, color=[c for _, _, c in items], edgecolor="black", lw=0.8)
    for xi, (_, v, c) in zip(xb, items):
        big = abs(v) >= 1
        y = v + (0.5 if v >= 0 else -0.5) if big else (v + 0.6 if v >= 0 else v - 0.6)
        ax.text(xi, y, fmt(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=7.4, color=c)
    if H is not None:                                         # heat transport of each component
        hkey = {f"Section {L}": "Section", "B–C": "B-C", "C–D": "C-D", "D–E": "D-E",
                "ITF total": "ITF", "Closed": "Closed"}
        for xi, (lab, v, _) in zip(xb, items):
            if lab not in hkey:
                continue
            h = H[hkey[lab]]
            txt = f"{'+' if h >= 0 else '−'}{abs(h):.3f} PW" if abs(h) < 0.1 else \
                  f"{'+' if h >= 0 else '−'}{abs(h):.2f} PW"
            y = -1.0 if v >= 0 else 1.0                       # on the empty side of the zero line
            ax.text(xi, y, txt, rotation=90, ha="center", va="top" if v >= 0 else "bottom",
                    fontsize=7.2, color=C_HEAT, fontweight="bold")
        ax.text(0.02, 0.04, "PW: heat into region (rel. 0 °C)", transform=ax.transAxes,
                ha="left", fontsize=7.2, color=C_HEAT)
    ax.axhline(0, color="k", lw=1.0)
    i0, i1 = 1, 1 + len(ITF_SEGS)
    for xv in (i0 - 0.5, i1 + 0.5):
        ax.axvline(xv, color="0.4", lw=0.8, ls=":")
    ax.text(0.5 * (i0 + i1), 18.6, "Indonesian Throughflow", ha="center", fontsize=7.8, color=C_ITF)
    ax.set_xticks(xb)
    ax.set_xticklabels([lab for lab, _, _ in items], fontsize=7.8, rotation=35, ha="right",
                       rotation_mode="anchor")
    for t, (_, _, c) in zip(ax.get_xticklabels(), items):
        t.set_color(c)
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(-20.5, 20.5)
    ax.set_yticks(np.arange(-20, 21, 5))
    ax.set_yticklabels([f"{v:d}".replace("-", "−") for v in np.arange(-20, 21, 5)])
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel("ψ(0) = −(full-depth net inflow) (Sv)")
    ax.text(0.98, 0.80 if H is not None else 0.04, "ψ(0) < 0: into region", transform=ax.transAxes, ha="right", fontsize=7.4,
            color="0.35")
    ax.grid(**GRID)
    ax.set_title(f"(c) {L} volume and heat budget" if H is not None else f"(c) {L} volume budget",
                 loc="left", fontsize=10)

    # ---------- (d–g) ITF segments and total, upper 2000 m ----------
    keys = ITF_SEGS + ["ITF"]
    for j, k in enumerate(keys):
        ax = fig.add_subplot(gs[2, j])
        col = C_SEG.get(k, C_ITF)
        p = P[k]
        ax.fill_betweenx(Zl, 0, p, color=col, alpha=0.25, lw=0)
        ax.plot(p, Zl, color=col, lw=2.0)
        ax.plot(p[0], 0, "o", mfc="white", mec=col, mew=1.8, ms=6, clip_on=False, zorder=6)
        ax.axvline(0, color="0.2", lw=1.0)
        ax.set_ylim(2000, 0)
        ax.set_yticks([0, 500, 1000, 1500, 2000])
        if k == "ITF":
            ax.set_xlim(-18, 1.5)
            ax.set_xticks([-16, -8, 0])
            ax.set_xticklabels(["−16", "−8", "0"])
        else:
            ax.set_xlim(-11.5, 1.2)
            ax.set_xticks([-10, -5, 0])
            ax.set_xticklabels(["−10", "−5", "0"])
        ax.grid(**GRID)
        ax.set_xlabel("ψ(z) (Sv)")
        if j == 0:
            ax.set_ylabel("Depth (m)")
        else:
            ax.set_yticklabels([])
        lab = f"ψ(0) = {fmt(p[0])} Sv"
        if H is not None:                                     # heat into region, rel. 0 degC
            h = H[k]
            lab += "\n" + (f"H = {'+' if h >= 0 else '−'}{abs(h):.3f} PW" if abs(h) < 0.1
                           else f"H = {'+' if h >= 0 else '−'}{abs(h):.2f} PW")
        ax.text(0.05, 0.05, lab, transform=ax.transAxes, fontsize=7.4, linespacing=1.35,
                color=col, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1.0))
        ax.set_title(f"({'defg'[j]}) {SEG_TITLE.get(k, 'ITF total')}", loc="left", fontsize=9)

    save(fig, name)
    plt.show()
    return fig


if __name__ == "__main__":
    D = load()
    fig_volume_budget(D)
