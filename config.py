# -*- coding: utf-8 -*-
"""
Created on Mon Feb  9 09:24:49 2026

@author: kgasser
"""

# C:/Project1/MRI/config.py
from pathlib import Path

ROOT = Path(r"C:/Project1/MRI")

# Raw input paths (your existing data locations)
RAW = {
    "tasmax_CF": r"C:/DATA/MRI_ESM2/Hist_nat/tasmax_day_MRI-ESM2-0_hist-nat_r1i1p1f1_gn_*.nc",
    "tasmax_F":  r"C:/DATA/MRI_ESM2/Hist/tasmax_day_MRI-ESM2-0_*.nc",
    "sftlf":     r"C:/DATA/MRI_ESM2/sftlf_fx_MRI-ESM2-0_historical_r2i1p1f1_gn.nc",
    "shp_europe": r"C:/DATA/ne_110m_admin_0_countries/ne_110m_admin_0_countries.shp",
    "tas_CF":    r"C:/DATA/MRI_ESM2/Hist_nat_tas/tas_Amon_MRI-ESM2-0_hist-nat_r1i1p1f1_gn_*.nc",
    "tas_F":     r"C:/DATA/MRI_ESM2/Hist_tas/tas_Amon_MRI-ESM2-0_*.nc",
}

# Project folders
CACHE = {
    "anoms": ROOT / "cache" / "anomalies",
    "masks": ROOT / "cache" / "masks",
    "threshold": ROOT / "cache" / "threshold",
    "grids": ROOT / "cache" / "grids",
    "covariates": ROOT / "cache/covariates",   # <-- ADD THIS
}

RESULTS = {
    "clustering": ROOT / "results" / "clustering",
    "gev": ROOT / "results" / "gev",
    "bsqr": ROOT / "results" / "bsqr",
    "plots": ROOT / "results" / "plots",
}

# Parameters
LAND_FRAC_MIN = 50
EU_BBOX = dict(lat_min=35, lat_max=72, lon_min=-10, lon_max=40)
BASELINE = ("1850", "1949")
MONTHS_JJA = (6, 7, 8)
Q_THRESHOLD = 0.95

CHUNKS = {"time": 500}
