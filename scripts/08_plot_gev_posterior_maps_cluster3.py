# -*- coding: utf-8 -*-
"""
08_plot_gev_posterior_maps_cluster3_grid.py

Gridded (lat,lon) maps of posterior mean for Cluster 3 GEV parameters
(no cartopy). Borders from GeoPandas, like the threshold sanity plot.

Outputs:
C:/Project1/MRI/results/gev/plots/maps_grid/
"""

import pickle
import numpy as np
import arviz as az
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path
import geopandas as gpd
from matplotlib.colors import TwoSlopeNorm

# =======================
# SETTINGS
# =======================
CLUSTER_ID = 3
PAD_DEG = 1.0

# Use the same world files you already saved
WORLDS = {
    "F": {
        "posterior_nc": r"C:/Project1/MRI/results/gev/posterior/spatial_gev_cluster3_F.nc",
        "input_pkl":    r"C:/Project1/MRI/results/gev/inputs/bayesian_GEV_input_cluster3_F.pkl",
        "tag":          "Factual",
    },
    "CF": {
        "posterior_nc": r"C:/Project1/MRI/results/gev/posterior/spatial_gev_cluster3_CF.nc",
        "input_pkl":    r"C:/Project1/MRI/results/gev/inputs/bayesian_GEV_input_cluster3_CF.pkl",
        "tag":          "Counterfactual",
    },
}

PARAMS = ["mu0_s", "mu1_s", "sig0_s", "sig1_s", "xi_s"]

PRETTY = {
    "mu0_s":  r"$\mu_0\;[^\circ\mathrm{C}]$",
    "mu1_s":  r"$\mu_1$",
    "sig0_s": r"$\sigma_0\;[^\circ\mathrm{C}]$",
    "sig1_s": r"$\sigma_1$",
    "xi_s":   r"$\xi$",
}

OUT_DIR = Path(r"C:/Project1/MRI/results/gev/plots/maps_grid")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Countries shapefile (same one you used earlier)
SHP_WORLD = r"C:/DATA/ne_110m_admin_0_countries/ne_110m_admin_0_countries.shp"


# =======================
# HELPERS
# =======================
def load_cluster_coords(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    lons = np.asarray(data["lons"], dtype=float)
    lats = np.asarray(data["lats"], dtype=float)
    return lons, lats

def posterior_mean_station(idata, var):
    da = idata.posterior[var].mean(dim=("chain", "draw"))
    return np.asarray(da.values).reshape(-1)

def make_grid_field(lons, lats, values, name):
    """
    Build a lat/lon gridded DataArray (NaN outside cluster),
    by inserting each station value at its (lat,lon) grid point.
    """
    ulon = np.sort(np.unique(lons))
    ulat = np.sort(np.unique(lats))

    grid = np.full((ulat.size, ulon.size), np.nan, dtype=float)

    lon_to_j = {v: j for j, v in enumerate(ulon)}
    lat_to_i = {v: i for i, v in enumerate(ulat)}

    for lo, la, val in zip(lons, lats, values):
        i = lat_to_i.get(la, None)
        j = lon_to_j.get(lo, None)
        if i is not None and j is not None:
            grid[i, j] = val

    da = xr.DataArray(
        grid,
        coords={"lat": ulat, "lon": ulon},
        dims=("lat", "lon"),
        name=name
    )
    return da

def bbox_extent(lons, lats, pad=1.0):
    lon_min = float(np.nanmin(lons)) - pad
    lon_max = float(np.nanmax(lons)) + pad
    lat_min = float(np.nanmin(lats)) - pad
    lat_max = float(np.nanmax(lats)) + pad
    return lon_min, lon_max, lat_min, lat_max


def main():
    # Load borders once
    world = gpd.read_file(SHP_WORLD)

    for world_key, cfg in WORLDS.items():
        print(f"\nLoading posterior: {world_key}")
        idata = az.from_netcdf(cfg["posterior_nc"])

        print(f"Loading cluster coords from pickle: {world_key}")
        lons, lats = load_cluster_coords(cfg["input_pkl"])

        # sanity check
        n_station = int(idata.posterior[PARAMS[0]].sizes["station"])
        if len(lons) != n_station:
            raise ValueError(f"Mismatch: posterior stations={n_station}, coords={len(lons)}")

        lon_min, lon_max, lat_min, lat_max = bbox_extent(lons, lats, pad=PAD_DEG)

        # subset borders to the bbox (faster + cleaner)
        world_sub = world.cx[lon_min:lon_max, lat_min:lat_max]

        for var in PARAMS:
            print(f"  Plotting {var} ({world_key})")

            vals = posterior_mean_station(idata, var)

            # model stores log(sigma_0) convert to sigma_0 for plotting
            if var == "sig0_s":
                vals = np.exp(vals)
            
            field = make_grid_field(lons, lats, vals, name=f"{var}_postmean")
            
            # crop field to bbox
            field_sub = field.sel(
                lon=slice(lon_min, lon_max),
                lat=slice(lat_min, lat_max)
            )
            
            vabs = np.nanmax(np.abs(field_sub.values))
            norm = TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            
            im = field_sub.plot(
                ax=ax,
                cmap="RdBu_r",
                norm=norm,
                add_colorbar=True,
                cbar_kwargs={"label": PRETTY[var]},
                rasterized=True
            )

            # borders on top
            world_sub.boundary.plot(ax=ax, linewidth=0.8, color="black")

            ax.set_title(
                rf"Cluster {CLUSTER_ID} posterior mean {PRETTY[var]} ({cfg['tag']})",
                fontsize=18
            )
            ax.set_xlabel("Longitude",fontsize=18)
            ax.set_ylabel("Latitude",fontsize=18)

            plt.tight_layout()
            plt.legend(fontsize=18)
            out_pdf = OUT_DIR / f"map_postmean_{var}_cluster{CLUSTER_ID}_{world_key}.pdf"
            plt.savefig(out_pdf, bbox_inches="tight")
            plt.close()
            print("    Saved:", out_pdf)

    print("\nDone. Maps saved in:", OUT_DIR)


if __name__ == "__main__":
    main()
