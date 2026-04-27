# -*- coding: utf-8 -*-
"""
11_threshold_map.py

Saves PDFs to: C:/Project1/MRI/results/plots

(0) Threshold map: T95_CF (cluster 3 only, tight extent)
(1) Quantile map: tau_CF(GMST=0) with tight extent, color scale close to 0.95
(2) Difference maps (4 PDFs): Delta tau = tau_F(GMST=g) - tau_CF(GMST=0), g=1..4
    Color: more negative -> darker red (no blue)

Changes vs previous:
- EXTENT is computed from the *non-NaN data* (tight box), not Europe.
- Color scales are "smaller" (tighter):
    tau map: [0.9, 1.0]
    delta tau: [-0.3, 0.0]
- Colorbar ticks formatted to 1 decimal
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import binom

import cartopy.crs as ccrs
import cartopy.feature as cfeature


# =============================================================================
# PATHS / SETTINGS
# =============================================================================
T95_PATH     = Path(r"C:/Project1/MRI/cache/threshold/T95_CF.nc")
CLUSTER_PATH = Path(r"C:/Project1/MRI/results/clustering/european_station_clusters.nc")
BSQR_IN_PATH = Path(r"C:/Project1/MRI/results/bsqr/bsqr_input_cluster3.nc")
POST_CF_PATH = Path(r"C:/Project1/Results/MRI/BSQR_posterior_CF_c3.nc")
POST_F_PATH  = Path(r"C:/Project1/Results/MRI/BSQR_posterior_F_c3.nc")

PLOTS_DIR    = Path(r"C:/Project1/MRI/results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_ID   = 3
GMST_LIST    = [1.0, 2.0, 3.0, 4.0]

# Tight color scales (edit if you want)
TAU_VMIN, TAU_VMAX     = 0.9, 1.0
DTAU_VMIN, DTAU_VMAX   = 0, 0.8

PAD_DEG = 0.5          # small pad around tight data box
DPI     = 300


# =============================================================================
# Helpers (Bernstein basis + inversion)
# =============================================================================
def diff_matrix(n_knots: int) -> np.ndarray:
    D = np.eye(n_knots)
    D[np.tril_indices(n_knots, -1)] = 1.0
    return D

def make_B(u: np.ndarray, n_knots: int) -> np.ndarray:
    k = np.arange(n_knots)
    deg = n_knots - 1
    return binom.pmf(k[None, :], deg, u[:, None])

def enforce_monotone(q: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    qq = np.maximum.accumulate(q)
    if np.allclose(qq[0], qq[-1]):
        qq = qq + eps * np.arange(qq.size)
    return qq

def gmst_to_scaled(gmst_val: float, gmst_min: float, gmst_max: float) -> float:
    gs = (gmst_val - gmst_min) / (gmst_max - gmst_min)
    return float(np.clip(gs, 0.0, 1.0))

def compute_tau_map_at_threshold(
    T95_vec: xr.DataArray,
    delta_mn: np.ndarray,       # (site, npk) posterior mean
    gmst_scaled: float,
    p: int,
    n_knots: int,
    tau_grid: np.ndarray,
    B_T: np.ndarray
) -> xr.DataArray:
    ns = T95_vec.sizes["space"]
    tau_hat = np.full(ns, np.nan, dtype=float)
    x_vec = np.array([1.0, gmst_scaled], dtype=float)  # p=2

    for s in range(ns):
        d_s = delta_mn[s, :].reshape(p, n_knots)
        beta_curves = d_s @ B_T
        q_curve = x_vec @ beta_curves
        q_curve = enforce_monotone(q_curve)

        y0 = float(T95_vec.values[s])
        tau_hat[s] = np.interp(y0, q_curve, tau_grid, left=0.0, right=1.0)

    return xr.DataArray(
        tau_hat,
        dims=("space",),
        coords={"space": T95_vec["space"]},
        name="tau"
    ).unstack("space").sortby("lat").sortby("lon")


# =============================================================================
# Plot helpers
# =============================================================================
def tight_extent_from_data(da2d: xr.DataArray, pad_deg: float = 0.5):
    """Compute a tight map extent from non-NaN values of a (lat,lon) DataArray."""
    vals = da2d.values
    ok = np.isfinite(vals)
    if not np.any(ok):
        # fallback: full coord extent
        lat_min, lat_max = float(da2d.lat.min()), float(da2d.lat.max())
        lon_min, lon_max = float(da2d.lon.min()), float(da2d.lon.max())
    else:
        ii, jj = np.where(ok)
        lat = da2d["lat"].values
        lon = da2d["lon"].values
        lat_min, lat_max = float(lat[ii.min()]), float(lat[ii.max()])
        lon_min, lon_max = float(lon[jj.min()]), float(lon[jj.max()])

    return [lon_min - pad_deg, lon_max + pad_deg, lat_min - pad_deg, lat_max + pad_deg]

def plot_map_pdf(
    da2d: xr.DataArray,
    outfile: Path,
    title: str,
    cbar_label: str,
    cmap: str,
    vmin=None,
    vmax=None,
    fmt="%.1f",
    pad_deg: float = 0.5,
):
    extent = tight_extent_from_data(da2d, pad_deg=pad_deg)

    fig = plt.figure(figsize=(7.2, 6.0))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    m = ax.pcolormesh(
        da2d["lon"].values,
        da2d["lat"].values,
        da2d.values,
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        transform=ccrs.PlateCarree(),
    )

    ax.add_feature(cfeature.BORDERS, linewidth=0.7)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7)
    
    cbar = plt.colorbar(
    m,
    ax=ax,
    orientation="horizontal",
    pad=0.08,        # distance from plot
    fraction=0.05,   # thickness of colorbar
    format=fmt,
    )
    if (vmin is not None) and (vmax is not None):
        cbar.set_ticks(np.arange(vmin, vmax + 1e-9, 0.1))

    cbar.set_label(cbar_label,fontsize=20)

    ax.set_title(title,fontsize=20)
    ax.set_xlabel("lon",fontsize=20)
    ax.set_ylabel("lat",fontsize=20)

    plt.tight_layout()
    fig.savefig(outfile, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", outfile)


# =============================================================================
# 1) Load cluster mask (full) then build T95 cluster-only box
# =============================================================================
print("Loading cluster map:", CLUSTER_PATH)
cluster_da = xr.open_dataarray(CLUSTER_PATH)
cluster_mi = cluster_da.set_index(gridcell=["lat", "lon"])
mask2d = (cluster_mi == CLUSTER_ID).unstack("gridcell")

print("Loading T95 threshold:", T95_PATH)
T95 = xr.open_dataarray(T95_PATH)

# Apply cluster mask first
T95_c3 = T95.where(mask2d)

# Find tight bounding box from threshold non-NaN values (this is your true data support)
ok = np.isfinite(T95_c3.values)
ii, jj = np.where(ok)
lat_vals = T95_c3["lat"].values
lon_vals = T95_c3["lon"].values
lat_min, lat_max = lat_vals[ii.min()], lat_vals[ii.max()]
lon_min, lon_max = lon_vals[jj.min()], lon_vals[jj.max()]

# Crop to that tight box and keep only cluster points inside
T95_c3_box = (
    T95_c3
    .sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))
    .where(mask2d.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max)))
    .sortby("lat").sortby("lon")
)

T95_vec = T95_c3_box.stack(space=("lat", "lon")).dropna("space")
ns = T95_vec.sizes["space"]
print("Valid cluster cells:", ns)

# =============================================================================
# 2) GMST scaling from BSQR input attrs
# =============================================================================
ds_in = xr.open_dataset(BSQR_IN_PATH)
gmst_min_attr = float(ds_in.attrs["gmst_min"])
gmst_max_attr = float(ds_in.attrs["gmst_max"])
print("gmst_min/max:", gmst_min_attr, gmst_max_attr)

# =============================================================================
# 3) Load posteriors (means)
# =============================================================================
postCF = xr.open_dataset(POST_CF_PATH)
postF  = xr.open_dataset(POST_F_PATH)

delta_keep_CF = postCF["delta_keep"].values
delta_keep_F  = postF["delta_keep"].values

if delta_keep_CF.ndim != 3 or delta_keep_F.ndim != 3:
    raise ValueError("delta_keep must be 3D. Expected (site, npk, draw).")

site, npk, ndraw = delta_keep_CF.shape
p = 2
if npk % p != 0:
    raise ValueError(f"npk={npk} not divisible by p={p}")
n_knots = npk // p

delta_mn_CF = delta_keep_CF.mean(axis=2)
delta_mn_F  = delta_keep_F.mean(axis=2)

if site != ns:
    print("WARNING: site != ns. Check alignment between posterior sites and T95_vec.")
    print("site:", site, "ns:", ns)

# =============================================================================
# 4) Precompute Bernstein basis
# =============================================================================
tau_grid = np.linspace(0.0001, 1.0, 1000)
D = diff_matrix(n_knots)
B = make_B(tau_grid, n_knots) @ D
B_T = B.T

# =============================================================================
# 5) Baseline: tau_CF(GMST=0)
# =============================================================================
gmst0_scaled = gmst_to_scaled(0.0, gmst_min_attr, gmst_max_attr)
tau_cf0_map = compute_tau_map_at_threshold(
    T95_vec=T95_vec,
    delta_mn=delta_mn_CF,
    gmst_scaled=gmst0_scaled,
    p=p, n_knots=n_knots,
    tau_grid=tau_grid,
    B_T=B_T
)

# =============================================================================
# 6) Save Plot 0: Threshold field (tight extent)
# =============================================================================
plot_map_pdf(
    da2d=T95_c3_box,
    outfile=PLOTS_DIR / f"cluster{CLUSTER_ID}_T95_CF_threshold.pdf",
    # title=f"Cluster {CLUSTER_ID}: Counterfactual threshold field $T^{{\\mathrm{{CF}}}}_{{0.95}}(\\mathbf{{s}})$",
    title="",
    cbar_label=r"$\vartheta_{\mathbf{s}}^{\mathrm{thres}}$ (°C anomaly)",
    cmap="inferno",
    vmin=None, vmax=None,
    fmt="%.1f",
    pad_deg=PAD_DEG,
)

# =============================================================================
# 7) Save Plot 1: tau_CF(GMST=0) with tighter scale
# =============================================================================
plot_map_pdf(
    da2d=tau_cf0_map,
    outfile=PLOTS_DIR / f"cluster{CLUSTER_ID}_tau_CF_GMST0.pdf",
    # title = (
    #     f"Cluster {CLUSTER_ID}: "
    #     r"Quantile position of threshold "
    #     r"$\vartheta_{\mathbf{s}}^{\mathrm{thres}}$ "
    #     r"at GMST = 0°C (CF fit)"
    # ),
    title="",
    # cbar_label=r"$q^{-1}_{\mathrm{CF}}(\vartheta_{\mathbf{s}}^{\mathrm{thres}} |\ \mathbf{s},\mathrm{GMST}=0)$",
    cbar_label="",
    cmap="Spectral_r",
    vmin=TAU_VMIN, vmax=TAU_VMAX,
    fmt="%.1f",
    pad_deg=PAD_DEG,
)

# =============================================================================
# 8) Save difference plots for GMST = 1,2,3,4 with tighter scale and tight extent
# =============================================================================
for g in GMST_LIST:
    gmstg_scaled = gmst_to_scaled(float(g), gmst_min_attr, gmst_max_attr)

    tau_f_map = compute_tau_map_at_threshold(
        T95_vec=T95_vec,
        delta_mn=delta_mn_F,
        gmst_scaled=gmstg_scaled,
        p=p, n_knots=n_knots,
        tau_grid=tau_grid,
        B_T=B_T
    )

    dtau_map = (tau_cf0_map - tau_f_map).rename("delta_exceed")

    cbar_label = (
        r"$\Delta(1-\tau(\mathbf{s}))="
        r"(1-q^{-1}_{\mathrm{F}}(\vartheta_{\mathbf{s}}^{\mathrm{thres}} |\ \mathbf{s},\mathrm{GMST})="
        + str(int(g))
        + r")-(1-q^{-1}_{\mathrm{CF}}(\vartheta_{\mathbf{s}}^{\mathrm{thres}} |\ \mathbf{s},\mathrm{GMST}=0))$"
    )

    plot_map_pdf(
        da2d=dtau_map,
        outfile=PLOTS_DIR / f"cluster{CLUSTER_ID}_delta_tau_F_GMST{int(g)}_minus_CF_GMST0.pdf",
        # title = (
        #     r"Shift in quantile position of the counterfactual threshold "
        #     r"$\vartheta_{\mathbf{s}}^{\mathrm{thres}}$ "
        # ),
        title ="",
        cbar_label="",
        cmap="Reds",
        vmin=DTAU_VMIN, vmax=DTAU_VMAX,
        fmt="%.1f",
        pad_deg=PAD_DEG,
    )

print("Done.")
