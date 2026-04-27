# -*- coding: utf-8 -*-
"""
03_make_area_grid_land_clustered_nc.py

Creates ONE geometry object:
  area_grid(gridcell) in m^2
with coords:
  lat(gridcell), lon(gridcell), cluster_id(gridcell)

Inputs:
- cache/anomalies/anomalies_jja_F.zarr
- cache/anomalies/anomalies_jja_F_land_clustered.zarr

Output:
- cache/geometry/area_grid_land_clustered.nc   (DataArray NetCDF)

Usage:
    import xarray as xr
    import numpy as np

    def as_dataarray(obj):
        if isinstance(obj, xr.Dataset):
            return next(iter(obj.data_vars.values()))
        return obj

    Y_land_F = as_dataarray(xr.open_zarr("cache/anomalies/anomalies_jja_F_land_clustered.zarr"))
    area_grid = xr.open_dataarray("cache/geometry/area_grid_land_clustered.nc")

    mask = (Y_land_F["cluster_id"] == CLUSTER_ID).compute()
    Yc_F = Y_land_F.isel(gridcell=mask)
    Y_F  = np.asarray(Yc_F.values)

    A_F  = area_grid.isel(gridcell=mask).values
"""

from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd


def as_dataarray(obj):
    if isinstance(obj, xr.Dataset):
        return next(iter(obj.data_vars.values()))
    return obj


def bounds_from_centers_1d(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("Need 1D coordinate with at least 2 points to infer bounds.")
    mid = (x[1:] + x[:-1]) / 2.0
    first = x[0] - (mid[0] - x[0])
    last  = x[-1] + (x[-1] - mid[-1])
    return np.concatenate(([first], mid, [last]))


def cell_area_latlon(lat_centers_deg, lon_centers_deg, R=6_371_000.0):
    """
    Compute cell area (m^2) for a rectilinear 1D lat/lon grid on a sphere.
    Returns DataArray area(lat, lon).
    """
    lat = np.asarray(lat_centers_deg, dtype=float)
    lon = np.asarray(lon_centers_deg, dtype=float)

    lat_b = np.deg2rad(bounds_from_centers_1d(lat))
    lon_b = np.deg2rad(bounds_from_centers_1d(lon))

    dlon = lon_b[1:] - lon_b[:-1]                         # (lon,)
    sin_dlat = np.sin(lat_b[1:]) - np.sin(lat_b[:-1])     # (lat,)

    area = (R**2) * sin_dlat[:, None] * dlon[None, :]     # (lat, lon)

    return xr.DataArray(
        area,
        dims=("lat", "lon"),
        coords={"lat": lat_centers_deg, "lon": lon_centers_deg},
        name="cell_area_2d",
        attrs={"units": "m2"},
    )


def ensure_plain_gridcell_index(da):
    idx = da.indexes.get("gridcell", None)
    if idx is not None and isinstance(idx, pd.MultiIndex):
        da = da.reset_index("gridcell")
    return da


def main():
    in_full = "cache/anomalies/anomalies_jja_F.zarr"
    in_land = "cache/anomalies/anomalies_jja_F_land_clustered.zarr"
    out_nc = Path("cache/geometry/area_grid_land_clustered.nc")
    out_nc.parent.mkdir(parents=True, exist_ok=True)

    dec = 6

    print("Load full grid (lat/lon axes)...")
    full = as_dataarray(xr.open_zarr(in_full))  # dims: time, lat, lon

    print("Compute 2D cell areas on full grid...")
    area2d = cell_area_latlon(full["lat"].values, full["lon"].values)
    area2d = area2d.assign_coords(
        lat=np.round(area2d["lat"].values, dec),
        lon=np.round(area2d["lon"].values, dec),
    )

    print("Load land+clustered (gridcell list + cluster_id)...")
    Y_land = ensure_plain_gridcell_index(as_dataarray(xr.open_zarr(in_land)))
    lat_gc = np.round(Y_land["lat"].values, dec)
    lon_gc = np.round(Y_land["lon"].values, dec)

    print("Select land points from 2D area...")
    area_stacked = area2d.stack(points=("lat", "lon"))
    gc_index = pd.MultiIndex.from_arrays([lat_gc, lon_gc], names=("lat", "lon"))

    area_land = area_stacked.sel(points=gc_index).rename({"points": "gridcell"})
    area_land.name = "area_grid"
    area_land.attrs["units"] = "m2"

    # Flatten MultiIndex so lat/lon are normal coords in the result
    area_land = ensure_plain_gridcell_index(area_land)

    # Attach cluster_id coordinate (aligned with gridcell order)
    area_land = area_land.assign_coords(
        cluster_id=("gridcell", Y_land["cluster_id"].values)
    )

    print("Write NetCDF:", out_nc)
    if out_nc.exists():
        out_nc.unlink()
    area_land.to_netcdf(out_nc)

    print("Done.")
    print("Area min/max (m^2):", float(area_land.min()), float(area_land.max()))
    print("Unique clusters:", sorted(set(area_land["cluster_id"].values.tolist())))


if __name__ == "__main__":
    main()