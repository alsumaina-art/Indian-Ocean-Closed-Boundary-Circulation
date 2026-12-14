Closed-boundary Indian Ocean Overturning Circulation and heat transport - analysis code
Alsumaina K N, Saurabh Rathore, Jan Zika
Manuscript: "A Volume-Conserving Framework for the Indian Ocean Overturning Circulation and Heat Transport"
            (submitted to JGR: Oceans)

DATA (not included; public)
ECCO Version 4 Release 4, native LLC90 grid, from NASA PO.DAAC (DOIs in the manuscript):
  3D volume fluxes (UVELMASS, VVELMASS), 3D potential temperature fluxes (ADVx/y_TH, DFxE/yE_TH),
  surface heat flux (TFLUX), surface freshwater flux (oceFWflx), THETA and ETAN snapshots,
  grid geometry, and the input file geothermalFlux.bin.
Set ROOT / *_GLOB / OUTDIR at the top of each script to your own folders.

RUN ORDER
Computation
 1. ecco_closed_imoc.py       boundary masks (1-degree pieces along constant latitude) and
                              psi_IO for each control volume    -> closed_imoc_out/
 2. ecco_closed_heat.py       H_c on exactly the same boundary faces -> closed_heat_out/
 3. ecco_closed_budget.py     combined psi_IO, H_c, E-P-R, TFLUX, ITF passages
                              (reuses the face fluxes of 1-2)   -> closed_budget_out/closed_budget.nc
 4. compute_dohc_dt.py        OHC and dOHC/dt from THETA/ETAN snapshots (310 months)
 5. budget_closure_final.py   volume and heat budget residuals
 6. compute_d20.py            20 degC isotherm depth -> closed_budget_out/d20_seasonal.csv

Figures (manuscript numbering)
 Fig. 1  plot_fig01_summary.py
 Fig. 2  plot_fig02_imoc_profiles.py                (reads closed_imoc_out)
 Fig. 3  plot_fig_volume_budget_combined_heat.py    (reads closed_budget_out)
 Fig. 4  imoc_figures.py -> fig_seasonal(), then fig04_seasonal_cores_d20.py
 Fig. 5  plot_fig05_cumulative_heat_312.py
 Fig. 6  budget_closure_final.py
 Fig. 7  plot_seasonal_heat_combined.py             (reads closed_heat_out + d20_seasonal.csv)
 Fig. 8  plot_itf_anomalies_combined.py             (needs plot_itf_psi_hc_timeseries.py)

Time means: 312 months (Jan 1992 - Dec 2017), month-length weighted; heat budget (Fig. 6):
310 months (Feb 1992 - Nov 2017) bracketed by the month-start snapshots.
