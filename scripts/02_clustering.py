# -*- coding: utf-8 -*-
"""
02_clustering.py
- Load cached CF JJA anomalies
- Stack to land gridcells
- Uniform transform via ranks
- Extremal dependence distance (chi-based)
- Choose k via silhouette with restarts
- Run FasterPAM (k-medoids)
- Save clusters to results/clustering/clusters.nc
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import xarray as xr
import pandas as pd

import kmedoids
from scipy.stats import rankdata
from sklearn.metrics import silhouette_score

from config import ROOT, CACHE, RESULTS, CHUNKS


# ----------------------------
# Core functions (from your code)
# ----------------------------
def compute_extremal_distance_matrix(U_land, u=0.8):
    """
    U_land: (nt, ns) uniform pseudo-observations
    returns: (ns, ns) distance matrix
    """
    nt, ns = U_land.shape
    exceed = (U_land > u).astype(np.float32)  # (nt, ns)

    # joint exceedances: (ns, nt) @ (nt, ns) -> (ns, ns)
    joint = exceed.T @ exceed

    denom = nt * (1.0 - u)
    chi = joint / denom
    chi = np.clip(chi, 0.0, 1.0)

    dist = (1.0 - chi) / (2.0 * (3.0 - chi))
    np.fill_diagonal(dist, 0.0)
    return dist


def silhouette_profile_with_restarts(dist_matrix, k_range=range(2, 16), n_restarts=10, eps=0.01):
    """
    Run FasterPAM repeatedly per k and compute silhouette distribution.
    Pick smallest k within eps of best median silhouette.
    """
    all_scores = {k: [] for k in k_range}

    for k in k_range:
        for _ in range(n_restarts):
            res = kmedoids.fasterpam(dist_matrix, k)
            labels = res.labels
            s = silhouette_score(dist_matrix, labels, metric="precomputed")
            all_scores[k].append(float(s))

    med = np.array([np.median(all_scores[k]) for k in k_range])
    best_med = med.max()
    stable_candidates = [k for k, m in zip(k_range, med) if (best_med - m) <= eps]
    best_k_stable = min(stable_candidates)

    summary = pd.DataFrame({
        "k": list(k_range),
        "sil_median": med,
        "sil_q25": [np.quantile(all_scores[k], 0.25) for k in k_range],
        "sil_q75": [np.quantile(all_scores[k], 0.75) for k in k_range],
    })

    return best_k_stable, all_scores, summary


def run_clustering(dist_matrix, k):
    res = kmedoids.fasterpam(dist_matrix, k)
    return res.labels, res.medoids


# ----------------------------
# I/O helpers
# ----------------------------
def open_anomalies_cf():
    # If you ever switch to NetCDF, change this to xr.open_dataset(...)[var]
    path = CACHE["anoms"] / "anomalies_jja_CF.zarr"
    if not path.exists():
        raise FileNotFoundError(f"Missing cached anomalies: {path}")
    da = xr.open_zarr(path)
    # Some xarray versions open_zarr returns Dataset; handle both
    if isinstance(da, xr.Dataset):
        # try common variable name if needed; for your script it's a DataArray saved from tasmax
        # If it fails, print(da) and we adjust.
        if "tasmax" in da:
            da = da["tasmax"]
        else:
            # take first variable
            da = next(iter(da.data_vars.values()))
    return da


def save_outputs(cluster_da, medoids, k, sil_summary):
    RESULTS["clustering"].mkdir(parents=True, exist_ok=True)

    # save clusters
    out_nc = RESULTS["clustering"] / "clusters.nc"
    cluster_da.reset_index("gridcell").to_netcdf(out_nc)

    # save medoids + summary
    out_medoids = RESULTS["clustering"] / "medoids.npy"
    np.save(out_medoids, np.asarray(medoids, dtype=int))

    out_sil = RESULTS["clustering"] / "silhouette_summary.csv"
    sil_summary.to_csv(out_sil, index=False)

    meta_txt = RESULTS["clustering"] / "clustering_meta.txt"
    meta_txt.write_text(
        f"u=0.8\nchosen_k={k}\nclusters_file={out_nc}\nmedoids_file={out_medoids}\n"
    )

    print("Saved:")
    print(" -", out_nc)
    print(" -", out_medoids)
    print(" -", out_sil)
    print(" -", meta_txt)


# ----------------------------
# Main
# ----------------------------
def main():
    print("Loading CF anomalies (JJA) from cache...")
    anom_cf = open_anomalies_cf()
    print(anom_cf)

    print("Stacking to gridcell and dropping NaNs...")
    stacked = anom_cf.stack(gridcell=("lat", "lon"))
    Y_land_xr = stacked.dropna("gridcell", how="all")  # time x gridcell

    # Pull numpy (this can be big; but for Europe JJA it should be manageable)
    Y = Y_land_xr.values  # (nt, ns)
    nt, ns = Y.shape
    print(f"Y shape: nt={nt}, ns={ns}")

    print("Uniform transform via ranks (column-wise)...")
    ranks = np.apply_along_axis(rankdata, 0, Y, method="average")
    U = ranks / float(nt)

    print("Computing extremal distance matrix (u=0.8)...")
    dist = compute_extremal_distance_matrix(U, u=0.8)
    print("Distance matrix shape:", dist.shape)

    print("Choosing k via silhouette with restarts...")
    best_k, all_scores, sil_summary = silhouette_profile_with_restarts(
        dist, k_range=range(2, 16), n_restarts=10, eps=0.01
    )
    print("Chosen k:", best_k)
    print(sil_summary.sort_values("sil_median", ascending=False).head(5).to_string(index=False))

    print("Running FasterPAM with chosen k...")
    labels, medoids = run_clustering(dist, best_k)

    # Build cluster DataArray on the same gridcell index
    cluster_da = xr.DataArray(
        labels.astype(np.int16),
        coords=[Y_land_xr.gridcell],
        dims=["gridcell"],
        name="cluster_id",
    ).set_index(gridcell=["lat", "lon"])

    # Add basic attrs
    cluster_da.attrs["description"] = "Extremal dependence clusters (FasterPAM on chi-distance)"
    cluster_da.attrs["u_threshold"] = 0.8
    cluster_da.attrs["k"] = int(best_k)

    # Print summary
    unique, counts = np.unique(labels, return_counts=True)
    summary_df = pd.DataFrame({"cluster_id": unique, "n_cells": counts})
    print("Cluster sizes:")
    print(summary_df.to_string(index=False))

    save_outputs(cluster_da, medoids, best_k, sil_summary)


if __name__ == "__main__":
    main()
