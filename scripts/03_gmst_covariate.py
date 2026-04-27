# -*- coding: utf-8 -*-
"""
03_gmst_covariate.py
Compute yearly GMST anomalies (CF and F) from MRI-ESM2 tas,
save NetCDF + diagnostic plot.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from config import RAW, CACHE, RESULTS, BASELINE


def main():

    # --------------------------------------------------
    # 1) Load monthly TAS (global)
    # --------------------------------------------------
    print("Loading monthly TAS...")

    ds_tas_CF = xr.open_mfdataset(
        RAW["tas_CF"], combine="by_coords"
    )
    ds_tas_F = xr.open_mfdataset(
        RAW["tas_F"], combine="by_coords"
    )

    tas_CF = ds_tas_CF["tas"]
    tas_F  = ds_tas_F["tas"]

    # --------------------------------------------------
    # 2) Latitude weights & global mean
    # --------------------------------------------------
    print("Computing area-weighted GMST...")

    weights = np.cos(np.deg2rad(tas_CF.lat))
    weights.name = "weights"

    gmst_CF = tas_CF.weighted(weights).mean(("lat", "lon"))
    gmst_F  = tas_F.weighted(weights).mean(("lat", "lon"))

    # --------------------------------------------------
    # 3) Yearly means
    # --------------------------------------------------
    gmst_yearly_CF = gmst_CF.resample(time="YS").mean()
    gmst_yearly_F  = (
        gmst_F
        .resample(time="YS").mean()
        .sel(time=slice(None, "2020-12-31"))  # IMPORTANT
    )

    # --------------------------------------------------
    # 4) Baseline (1850–1949)
    # --------------------------------------------------
    print("Applying baseline:", BASELINE)

    baseline_CF = gmst_yearly_CF.sel(
        time=slice(BASELINE[0], BASELINE[1])
    ).mean()

    baseline_F = gmst_yearly_F.sel(
        time=slice(BASELINE[0], BASELINE[1])
    ).mean()

    gmst_anom_CF = gmst_yearly_CF - baseline_CF
    gmst_anom_F  = gmst_yearly_F  - baseline_F

    gmst_anom_CF.name = "gmst_anom_CF"
    gmst_anom_F.name  = "gmst_anom_F"

    # --------------------------------------------------
    # 5) Save NetCDF
    # --------------------------------------------------
    CACHE["covariates"].mkdir(parents=True, exist_ok=True)

    out_nc = CACHE["covariates"] / "gmst_yearly_anomalies.nc"

    ds_out = xr.Dataset(
        {
            "gmst_anom_CF": gmst_anom_CF,
            "gmst_anom_F":  gmst_anom_F,
        },
        attrs={
            "description": "Yearly GMST anomalies (MRI-ESM2)",
            "baseline": f"{BASELINE[0]}–{BASELINE[1]}",
            "units": "degC",
        }
    )

    if out_nc.exists():
        out_nc.unlink()

    ds_out.to_netcdf(out_nc)
    print("Saved:", out_nc)

    # --------------------------------------------------
    # 6) Diagnostic plot
    # --------------------------------------------------
    RESULTS["plots"].mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))

    plt.plot(
        gmst_anom_F.time,
        gmst_anom_F.values,
        color="black",
        linewidth=1.8,
        label="Factual (F)",
    )

    plt.plot(
        gmst_anom_CF.time,
        gmst_anom_CF.values,
        color="blue",
        linewidth=1.8,
        linestyle="--",
        label="Counterfactual (CF)",
    )

    plt.axhline(0, color="red", linestyle=":", linewidth=1.2)

    plt.title("Yearly GMST Anomalies (MRI-ESM2)")
    plt.xlabel("Year")
    plt.ylabel("Temperature anomaly (°C)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()


    out_pdf = RESULTS["plots"] / "gmst_yearly_anomalies_CF_vs_F.pdf"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.show()

    print("Saved plot:", out_pdf)


if __name__ == "__main__":
    main()
