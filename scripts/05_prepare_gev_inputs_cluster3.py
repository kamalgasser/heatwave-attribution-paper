# -*- coding: utf-8 -*-
"""
05_prepare_gev_inputs_cluster3.py
Prepare inputs for Spatial Bayesian GEV (PyMC) for cluster 3.
Run in: prep env

Inputs:
- cache/anomalies/anomalies_jja_CF_land_clustered.zarr
- cache/anomalies/anomalies_jja_F_land_clustered.zarr
- cache/covariates/gmst_yearly_anomalies.nc

Outputs:
- results/gev/inputs/bayesian_GEV_input_cluster3_CF.pkl
- results/gev/inputs/bayesian_GEV_input_cluster3_F.pkl
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import xarray as xr
import pickle
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from config import RESULTS

CLUSTER_ID = 3
DAYS_JJA = 92


def as_dataarray(obj):
    """If obj is a Dataset, return its first data variable as DataArray."""
    if isinstance(obj, xr.Dataset):
        return next(iter(obj.data_vars.values()))
    return obj


def build_kings_adjacency_custom(xr_subset):
    """
    Build king-move adjacency using lon/lat coords attached to gridcell dimension.
    xr_subset must be a DataArray with coords lon, lat along gridcell.
    """
    lons = xr_subset["lon"].values
    lats = xr_subset["lat"].values
    ns = len(lons)

    lon_res = np.min(np.diff(np.sort(np.unique(lons))))
    lat_res = np.min(np.diff(np.sort(np.unique(lats))))
    print(f"Detected Resolution: Lon={lon_res:.4f}, Lat={lat_res:.4f}")

    lon_idx = np.round((lons - lons.min()) / lon_res).astype(int)
    lat_idx = np.round((lats - lats.min()) / lat_res).astype(int)

    pos_to_idx = {(lo, la): i for i, (lo, la) in enumerate(zip(lon_idx, lat_idx))}

    W = np.zeros((ns, ns), dtype=int)
    offsets = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]

    for (lo, la), i in pos_to_idx.items():
        for d_lo, d_la in offsets:
            nb = (lo + d_lo, la + d_la)
            if nb in pos_to_idx:
                j = pos_to_idx[nb]
                W[i, j] = 1

    print(f"Adjacency built for {ns} cells. Avg neighbors={W.sum(axis=1).mean():.2f}")
    return W


def bridge_if_disconnected(W, lons, lats):
    n_components, labels_cc = connected_components(csgraph=sp.csr_matrix(W), directed=False)
    if n_components <= 1:
        print("Adjacency is connected.")
        return W

    print(f"Bridging {n_components} components (bridge comp0 <-> comp1)...")
    comp0 = np.where(labels_cc == 0)[0]
    comp1 = np.where(labels_cc == 1)[0]

    coords = np.column_stack((lons, lats))
    dists = cdist(coords[comp0], coords[comp1])
    ii, jj = np.unravel_index(np.argmin(dists), dists.shape)

    i0 = comp0[ii]
    j0 = comp1[jj]
    W[i0, j0] = 1
    W[j0, i0] = 1
    print("Bridge successful.")
    return W


def annual_max_from_daily(Y_time_space, days_per_summer=DAYS_JJA):
    Y_time_space = np.asarray(Y_time_space)
    if Y_time_space.ndim != 2:
        raise ValueError(f"Expected 2D array (time, space), got shape {Y_time_space.shape}")

    T, S = Y_time_space.shape
    if T % days_per_summer != 0:
        raise ValueError(f"time length {T} not divisible by {days_per_summer}")

    n_years = T // days_per_summer
    return Y_time_space.reshape(n_years, days_per_summer, S).max(axis=1)


def main():
    out_inputs = RESULTS["gev"] / "inputs"
    out_inputs.mkdir(parents=True, exist_ok=True)

    print("Loading clustered anomalies (CF/F)...")
    Y_land_CF = as_dataarray(xr.open_zarr("cache/anomalies/anomalies_jja_CF_land_clustered.zarr"))
    Y_land_F  = as_dataarray(xr.open_zarr("cache/anomalies/anomalies_jja_F_land_clustered.zarr"))

    # Quick check
    print("CF dims:", Y_land_CF.dims, "shape:", Y_land_CF.shape)
    print("F  dims:", Y_land_F.dims,  "shape:", Y_land_F.shape)

    print(f"Selecting cluster {CLUSTER_ID}...")
    mask_CF = (Y_land_CF["cluster_id"] == CLUSTER_ID).compute()
    mask_F  = (Y_land_F["cluster_id"]  == CLUSTER_ID).compute()

    Yc_CF = Y_land_CF.isel(gridcell=mask_CF)  # DataArray (time, gridcell)
    Yc_F  = Y_land_F.isel(gridcell=mask_F)

    Y_CF = np.asarray(Yc_CF.values)  # (T, S)
    Y_F  = np.asarray(Yc_F.values)

    print("Computing annual JJA maxima...")
    Mn_CF = annual_max_from_daily(Y_CF, DAYS_JJA)
    Mn_F  = annual_max_from_daily(Y_F,  DAYS_JJA)

    print("Loading GMST yearly anomalies...")
    gmst_ds = xr.open_dataset("cache/covariates/gmst_yearly_anomalies.nc")
    gmst_CF = gmst_ds["gmst_anom_CF"].values
    gmst_F  = gmst_ds["gmst_anom_F"].values

    print("Building adjacency (from F subset grid)...")
    W = build_kings_adjacency_custom(Yc_F)
    lons = np.asarray(Yc_F["lon"].values, dtype=float)
    lats = np.asarray(Yc_F["lat"].values, dtype=float)
    W = bridge_if_disconnected(W, lons, lats)

    CF_data = dict(annual_max=Mn_CF, gmst=gmst_CF, W=W, lons=lons, lats=lats)
    F_data  = dict(annual_max=Mn_F,  gmst=gmst_F,  W=W, lons=lons, lats=lats)

    out_cf = out_inputs / f"bayesian_GEV_input_cluster{CLUSTER_ID}_CF.pkl"
    out_f  = out_inputs / f"bayesian_GEV_input_cluster{CLUSTER_ID}_F.pkl"

    with open(out_cf, "wb") as f:
        pickle.dump(CF_data, f)
    with open(out_f, "wb") as f:
        pickle.dump(F_data, f)

    print("Saved:")
    print(" -", out_cf)
    print(" -", out_f)


if __name__ == "__main__":
    main()
