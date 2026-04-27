# -*- coding: utf-8 -*-
"""
04_make_bsqr_input_cluster3.py

Build BSQR input NetCDF for a given cluster using cached artifacts:
Inputs:
- cache/anomalies/anomalies_jja_CF_land_clustered.zarr
- cache/anomalies/anomalies_jja_F_land_clustered.zarr
- cache/covariates/gmst_yearly_anomalies.nc

Output:
- C:/Project1/MRI/results/bsqr/bsqr_input_cluster3.nc

Notes:
- Y dims saved as (space, time)
- X dims saved as (space, feature, time)
- lon/lat saved as EPSG:3035 projected coords min-max scaled to [0,1]
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import xarray as xr
import geopandas as gpd

from config import RESULTS


# -----------------------
# Settings
# -----------------------
CLUSTER_ID = 3
GMST_MAX = 4.0  # fixed bound used for min-max scaling


# -----------------------
# Helpers
# -----------------------
def as_dataarray(obj: xr.Dataset | xr.DataArray) -> xr.DataArray:
    """If obj is a Dataset, return its first data variable as a DataArray."""
    if isinstance(obj, xr.Dataset):
        return next(iter(obj.data_vars.values()))
    return obj


def build_X_BSQR(daily_time, gmst_yearly_anom, ns, gmst_min, gmst_max, clip=True):
    """
    Min–max GMST scaling with fixed bounds.
    Returns:
      X: (nt, 2, ns)  where 2 = [intercept, gmst_scaled]
      gmst_daily: (nt,)
    """
    years = gmst_yearly_anom.time.dt.year.values.astype(int)
    vals = gmst_yearly_anom.values.astype(float)

    gmst_u = (vals - gmst_min) / (gmst_max - gmst_min)
    if clip:
        gmst_u = np.clip(gmst_u, 0.0, 1.0)

    year_to_val = dict(zip(years, gmst_u))

    daily_years = xr.DataArray(daily_time).dt.year.values.astype(int)
    gmst_daily = np.array([year_to_val.get(y, np.nan) for y in daily_years], dtype=float)

    if np.isnan(gmst_daily).any():
        missing = np.unique(daily_years[np.isnan(gmst_daily)])
        raise ValueError(f"Missing GMST years in daily mapping: {missing}")

    nt = gmst_daily.shape[0]

    X = np.empty((nt, 2, ns), dtype=float)
    X[:, 0, :] = 1.0
    X[:, 1, :] = gmst_daily[:, None]
    return X, gmst_daily


def project_to_epsg3035_and_scale(lat, lon):
    """
    Project WGS84 (lon, lat) -> EPSG:3035 and min-max scale to [0,1].
    Returns:
      lon_scaled, lat_scaled (both length ns)
    """
    gdf = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(lon, lat),
        crs="EPSG:4326"
    ).to_crs(epsg=3035)

    east_km = gdf.geometry.x.values / 1000.0
    north_km = gdf.geometry.y.values / 1000.0

    lon_scaled = (east_km - east_km.min()) / (east_km.max() - east_km.min())
    lat_scaled = (north_km - north_km.min()) / (north_km.max() - north_km.min())

    return lon_scaled.astype(float), lat_scaled.astype(float)


def main():
    RESULTS["bsqr"].mkdir(parents=True, exist_ok=True)

    # -----------------------
    # 1) Load clustered anomalies (CF & F) as DataArray
    # -----------------------
    print("Loading clustered land-only anomalies...")
    Y_land_CF = as_dataarray(xr.open_zarr("cache/anomalies/anomalies_jja_CF_land_clustered.zarr"))
    Y_land_F  = as_dataarray(xr.open_zarr("cache/anomalies/anomalies_jja_F_land_clustered.zarr"))

    # Expect dims: time, gridcell
    if not ("time" in Y_land_CF.dims and "gridcell" in Y_land_CF.dims):
        raise ValueError(f"Unexpected dims for CF anomalies: {Y_land_CF.dims}")
    if not ("time" in Y_land_F.dims and "gridcell" in Y_land_F.dims):
        raise ValueError(f"Unexpected dims for F anomalies: {Y_land_F.dims}")

    # -----------------------
    # 2) Select cluster using a computed boolean mask (Dask-safe)
    # -----------------------
    print(f"Selecting cluster {CLUSTER_ID}...")
    mask_CF = (Y_land_CF.cluster_id == CLUSTER_ID).compute()
    mask_F  = (Y_land_F.cluster_id  == CLUSTER_ID).compute()

    Yc_CF = Y_land_CF.isel(gridcell=mask_CF)
    Yc_F  = Y_land_F.isel(gridcell=mask_F)

    # Numpy arrays (time-major)
    Y_CF = np.asarray(Yc_CF.values)  # (T, S)
    Y_F  = np.asarray(Yc_F.values)

    if Y_CF.ndim != 2:
        raise ValueError(f"Expected Y_CF to be 2D (time, space), got shape {Y_CF.shape}")
    if Y_F.ndim != 2:
        raise ValueError(f"Expected Y_F to be 2D (time, space), got shape {Y_F.shape}")

    T, S = Y_CF.shape
    print(f"Cluster {CLUSTER_ID}: T={T}, S={S}")

    # -----------------------
    # 3) Load yearly GMST anomalies (from cached NetCDF)
    # -----------------------
    print("Loading GMST yearly anomalies...")
    gmst_ds = xr.open_dataset("cache/covariates/gmst_yearly_anomalies.nc")
    gmst_CF = gmst_ds["gmst_anom_CF"]
    gmst_F  = gmst_ds["gmst_anom_F"]

    gmst_min = float(min(gmst_CF.min().values, gmst_F.min().values))
    gmst_max = float(GMST_MAX)

    # -----------------------
    # 4) Build X matrices
    # -----------------------
    print("Building X (intercept + GMST scaled)...")
    X_CF, gmst_daily_CF = build_X_BSQR(
        daily_time=Yc_CF.time,
        gmst_yearly_anom=gmst_CF,
        ns=S,
        gmst_min=gmst_min,
        gmst_max=gmst_max
    )

    X_F, gmst_daily_F = build_X_BSQR(
        daily_time=Yc_F.time,
        gmst_yearly_anom=gmst_F,
        ns=S,
        gmst_min=gmst_min,
        gmst_max=gmst_max
    )

    # -----------------------
    # 5) Spatial coordinates (project + scale)
    # -----------------------
    print("Projecting coordinates to EPSG:3035 and scaling to [0,1]...")
    lat = np.asarray(Yc_CF["lat"].values, dtype=float)
    lon = np.asarray(Yc_CF["lon"].values, dtype=float)
    lon_scaled, lat_scaled = project_to_epsg3035_and_scale(lat=lat, lon=lon)

    # -----------------------
    # 6) Build output dataset for R (space-major)
    # -----------------------
    print("Writing NetCDF for R...")

    # Convert to (space, time) and (space, feature, time)
    Y_CF_sT = Y_CF.T
    Y_F_sT  = Y_F.T
    X_CF_sfT = np.transpose(X_CF, (2, 1, 0))
    X_F_sfT  = np.transpose(X_F,  (2, 1, 0))

    ds_out = xr.Dataset(
        data_vars=dict(
            Y_CF=(("space", "time"), Y_CF_sT),
            Y_F =(("space", "time"), Y_F_sT),
            X_CF=(("space", "feature", "time"), X_CF_sfT),
            X_F =(("space", "feature", "time"), X_F_sfT),
            gmst_daily_CF=(("time",), gmst_daily_CF),
            gmst_daily_F =(("time",), gmst_daily_F),
        ),
        coords=dict(
            space=np.arange(S, dtype=int),
            time=Yc_CF.time.values,  # keep datetime for easier R handling
            feature=np.array(["intercept", "gmst_scaled"], dtype="U"),
            lon=(("space",), lon_scaled),
            lat=(("space",), lat_scaled),
        ),
        attrs=dict(
            title="BSQR inputs (cluster-specific)",
            cluster_id=int(CLUSTER_ID),
            gmst_min=float(gmst_min),
            gmst_max=float(gmst_max),
            notes="Y: (space,time). X: (space,feature,time). lon/lat are EPSG:3035 projected and min-max scaled to [0,1]."
        )
    )

    out_path = RESULTS["bsqr"] / f"bsqr_input_cluster{CLUSTER_ID}.nc"
    if out_path.exists():
        out_path.unlink()

    ds_out.to_netcdf(out_path)
    print("Wrote:", out_path)


if __name__ == "__main__":
    main()
