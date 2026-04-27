# -*- coding: utf-8 -*-
"""
Created on Mon Feb  9 09:27:14 2026

@author: kgasser
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# C:/Project1/MRI/scripts/01_preprocess.py
import numpy as np
import xarray as xr
import geopandas as gpd
from shapely.vectorized import contains

from config import RAW, CACHE, LAND_FRAC_MIN, EU_BBOX, BASELINE, MONTHS_JJA, Q_THRESHOLD, CHUNKS


def ensure_dirs():
    for p in CACHE.values():
        p.mkdir(parents=True, exist_ok=True)


def to_lon180(da):
    return da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon")


def load_tasmax():
    ds_cf = xr.open_mfdataset(RAW["tasmax_CF"], combine="by_coords", parallel=True, chunks=CHUNKS)
    ds_f  = xr.open_mfdataset(RAW["tasmax_F"],  combine="by_coords", parallel=True, chunks=CHUNKS)
    return ds_cf["tasmax"], ds_f["tasmax"]


def apply_land_mask(tasmax_cf, tasmax_f):
    sftlf = xr.open_dataset(RAW["sftlf"])["sftlf"]
    sftlf = sftlf.interp(lat=tasmax_cf.lat, lon=tasmax_cf.lon, method="nearest")
    return tasmax_cf.where(sftlf >= LAND_FRAC_MIN), tasmax_f.where(sftlf >= LAND_FRAC_MIN)


def bbox_select(da):
    return da.sel(
        lat=slice(EU_BBOX["lat_min"], EU_BBOX["lat_max"]),
        lon=slice(EU_BBOX["lon_min"], EU_BBOX["lon_max"]),
    )


def build_or_load_europe_mask(lat, lon):
    mask_path = CACHE["masks"] / "europe_mask.nc"
    if mask_path.exists():
        return xr.open_dataarray(mask_path)

    europe = gpd.read_file(RAW["shp_europe"])
    europe_geom = europe.loc[europe["CONTINENT"] == "Europe"].unary_union

    lon2d, lat2d = np.meshgrid(lon.values, lat.values)
    mask = contains(europe_geom, lon2d, lat2d)

    mask_da = xr.DataArray(mask, coords=[lat, lon], dims=("lat", "lon"), name="europe_mask")
    mask_da.to_netcdf(mask_path)
    return mask_da


def daily_anomalies_jja(tasmax):
    clim = tasmax.sel(time=slice(BASELINE[0], BASELINE[1])).groupby("time.dayofyear").mean("time")
    anom = (tasmax.groupby("time.dayofyear") - clim).drop_vars("dayofyear")
    return anom.sel(time=anom.time.dt.month.isin(MONTHS_JJA))


def main():
    ensure_dirs()

    tasmax_cf, tasmax_f = load_tasmax()
    tasmax_cf, tasmax_f = apply_land_mask(tasmax_cf, tasmax_f)

    tasmax_cf = bbox_select(to_lon180(tasmax_cf))
    tasmax_f  = bbox_select(to_lon180(tasmax_f))

    mask_da = build_or_load_europe_mask(tasmax_cf.lat, tasmax_cf.lon)
    tasmax_cf = tasmax_cf.where(mask_da)
    tasmax_f  = tasmax_f.where(mask_da)
    tasmax_f = tasmax_f.sel(time=slice(None, "2020-12-31"))


    anom_jja_cf = daily_anomalies_jja(tasmax_cf)
    anom_jja_f  = daily_anomalies_jja(tasmax_f)

    # Cache anomalies (Zarr is best with dask)
    out_cf = CACHE["anoms"] / "anomalies_jja_CF.zarr"
    out_f  = CACHE["anoms"] / "anomalies_jja_F.zarr"
    anom_jja_cf.to_zarr(out_cf, mode="w")
    anom_jja_f.to_zarr(out_f, mode="w")

    # Empirical threshold from CF
    T95_cf = anom_jja_cf.quantile(Q_THRESHOLD, dim="time", skipna=True)
    if "quantile" in T95_cf.dims:
        T95_cf = T95_cf.squeeze("quantile", drop=True)
    T95_cf.name = "T95_CF"

    t95_path = CACHE["threshold"] / "T95_CF.nc"
    if t95_path.exists():
        t95_path.unlink()
    T95_cf.to_netcdf(t95_path)

    print("Saved:")
    print(" -", out_cf)
    print(" -", out_f)
    print(" -", CACHE["masks"] / "europe_mask.nc")
    print(" -", CACHE["threshold"] / "T95_CF.nc")


if __name__ == "__main__":
    main()
