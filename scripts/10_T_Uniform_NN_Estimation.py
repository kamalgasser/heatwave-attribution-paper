import numpy as np
import xarray as xr
from pathlib import Path
from scipy.stats import binom
from models.Spatialstatistics import SpatialStatistics
# ---------------------------
# PATHS (edit if needed)
# ---------------------------
BSQR_INPUT_NC = Path(r"C:/Project1/MRI/results/bsqr/bsqr_input_cluster3.nc")
POST_CF_NC    = Path(r"C:/Project1/Results/MRI/BSQR_posterior_CF_c3.nc")
POST_F_NC     = Path(r"C:/Project1/Results/MRI/BSQR_posterior_F_c3.nc")

OUT_DIR = Path(r"C:/Project1/MRI/cache/uniform")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CF_ZARR = OUT_DIR / "U_CF_c3.zarr"
OUT_F_ZARR  = OUT_DIR / "U_F_c3.zarr"

# ---------------------------
# Utilities: Bernstein basis + diff matrix
# ---------------------------
def diff_matrix(n_knots: int) -> np.ndarray:
    # lower-triangular of ones (your "diff_matrix")
    D = np.eye(n_knots)
    D[np.tril_indices(n_knots, -1)] = 1.0
    return D

def make_B(u: np.ndarray, n_knots: int) -> np.ndarray:
    # Bernstein basis of degree (n_knots-1): shape (len(u), n_knots)
    k = np.arange(n_knots)
    deg = n_knots - 1
    return binom.pmf(k[None, :], deg, u[:, None])

def enforce_monotone(q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    # ensure nondecreasing curve for interpolation stability
    # (tiny eps avoids flat segments causing issues with np.interp for extremes)
    qq = np.maximum.accumulate(q)
    # if completely flat (rare), add tiny ramp
    if not np.isfinite(qq).all() or np.allclose(qq[0], qq[-1]):
        qq = qq + eps * np.arange(qq.size)
    return qq

# ---------------------------
# Core: BSQR posterior mean -> U(0,1)
# ---------------------------
def bsqr_uniform_transform(Y_time_space: np.ndarray,
                           X_time_feat_space: np.ndarray,
                           delta_keep: np.ndarray,
                           tau_grid: np.ndarray) -> np.ndarray:
    """
    Y: (nt, ns)
    X: (nt, p, ns)
    delta_keep: (draw, npk, ns) where npk = p*n_knots
    tau_grid: (n_grid,)
    """
    nt, ns = Y_time_space.shape
    _, p, ns2 = X_time_feat_space.shape
    assert ns == ns2, "Y and X space mismatch"

    # posterior mean of delta
    delta_mn = delta_keep.mean(axis=0)  # (npk, ns)

    npk = delta_mn.shape[0]
    if npk % p != 0:
        raise ValueError(f"npk={npk} not divisible by p={p}. Cannot infer n_knots.")
    n_knots = npk // p

    D = diff_matrix(n_knots)
    B0 = make_B(tau_grid, n_knots) @ D           # (n_grid, n_knots)
    B_basis_T = B0.T                              # (n_knots, n_grid)

    U = np.empty_like(Y_time_space, dtype=np.float32)

    # loop stations (cluster size ~113, ok)
    for s in range(ns):
        d_s = delta_mn[:, s].reshape(p, n_knots)  # (p, n_knots)
        beta_curves = d_s @ B_basis_T             # (p, n_grid)

        x_s = X_time_feat_space[:, :, s]          # (nt, p)
        y_s = Y_time_space[:, s]                  # (nt,)

        # time loop (can be optimized later; keep simple now)
        for t in range(nt):
            q_curve = x_s[t, :] @ beta_curves     # (n_grid,)
            q_curve = enforce_monotone(q_curve)
            U[t, s] = np.interp(y_s[t], q_curve, tau_grid, left=0.0, right=1.0)

    return U

# ---------------------------
# 1) Load BSQR input for cluster 3 (already aligned)
# ---------------------------
ds_in = xr.open_dataset(BSQR_INPUT_NC)

# Convert to Python shapes: Y (time,space), X (time,feature,space)
Y_CF = ds_in["Y_CF"].transpose("time", "space").values
Y_F  = ds_in["Y_F"].transpose("time", "space").values

X_CF = ds_in["X_CF"].transpose("time", "feature", "space").values
X_F  = ds_in["X_F"].transpose("time", "feature", "space").values

time = ds_in["time"].values
lon  = ds_in["lon"].values
lat  = ds_in["lat"].values

print("Loaded BSQR input:")
print("Y_CF:", Y_CF.shape, "X_CF:", X_CF.shape)
print("Y_F :", Y_F.shape,  "X_F :", X_F.shape)

# ---------------------------
# 2) Load BSQR posteriors from R NetCDF
# ---------------------------
post_cf = xr.open_dataset(POST_CF_NC)
post_f  = xr.open_dataset(POST_F_NC)

# Extract delta_keep as numpy
# expected dims: (draw, npk, site)
delta_keep_cf = post_cf["delta_keep"].values
delta_keep_f  = post_f["delta_keep"].values

print("Posterior loaded:")
print("delta_keep_cf:", delta_keep_cf.shape)
print("delta_keep_f :", delta_keep_f.shape)

# ---------------------------
# 3) Transform to Uniform
# ---------------------------
tau_grid = np.linspace(0.0000, 1, 1000)

print("Transforming CF -> U(0,1)...")
U_CF = bsqr_uniform_transform(Y_CF, X_CF, delta_keep_cf, tau_grid)

print("Transforming F  -> U(0,1)...")
U_F  = bsqr_uniform_transform(Y_F,  X_F,  delta_keep_f,  tau_grid)

print("U_CF:", U_CF.shape, "range:", float(np.nanmin(U_CF)), "->", float(np.nanmax(U_CF)))
print("U_F :", U_F.shape,  "range:", float(np.nanmin(U_F)),  "->", float(np.nanmax(U_F)))

import matplotlib.pyplot as plt
from pathlib import Path

# Directory where you want to save them
out_dir = Path("C:/Project1/MRI/results/plots")
out_dir.mkdir(parents=True, exist_ok=True)

# ---- CF histogram ----
plt.figure(figsize=(7, 4))
plt.hist(
    U_CF[np.isfinite(U_CF)].ravel(),
    bins=50,
    range=(0, 1),
    density=True,
    edgecolor="black",
    alpha=0.75
)
plt.axhline(1.0, linestyle="--", linewidth=2, label="Uniform(0,1) density = 1")
plt.title("CF: Histogram of U (should be ~Uniform(0,1))")
plt.xlabel("U")
plt.ylabel("Density")
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

cf_path = out_dir / "uniform_check_CF_cluster3.pdf"
plt.savefig(cf_path, format="pdf", bbox_inches="tight")
plt.close()

# ---- F histogram ----
plt.figure(figsize=(7, 4))
plt.hist(
    U_F[np.isfinite(U_F)].ravel(),
    bins=50,
    range=(0, 1),
    density=True,
    edgecolor="black",
    alpha=0.75
)
plt.axhline(1.0, linestyle="--", linewidth=2, label="Uniform(0,1) density = 1")
plt.title("F: Histogram of U (should be ~Uniform(0,1))")
plt.xlabel("U")
plt.ylabel("Density")
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

f_path = out_dir / "uniform_check_F_cluster3.pdf"
plt.savefig(f_path, format="pdf", bbox_inches="tight")
plt.close()

print("Saved:")
print(" -", cf_path)
print(" -", f_path)


import numpy as np
import xarray as xr
from pathlib import Path
import shutil

from models.SpatialGridClass import SpatialGrid

# ===========================
# CONFIG
# ===========================
CLUSTER_ID = 3

# Inputs (clustered anomalies hold TRUE lat/lon degrees for gridcells)
ANOMS_CF_CLUSTERED = Path(r"C:/Project1/MRI/cache/anomalies/anomalies_jja_CF_land_clustered.zarr")
ANOMS_F_CLUSTERED  = Path(r"C:/Project1/MRI/cache/anomalies/anomalies_jja_F_land_clustered.zarr")

# BSQR input only for time/space ids + scaled coords
BSQR_INPUT_NC = Path(r"C:/Project1/MRI/results/bsqr/bsqr_input_cluster3.nc")

# Cluster map (full Europe grid)
CLUSTER_PATH = Path(r"C:/Project1/MRI/results/clustering/european_station_clusters.nc")

# Outputs
OUT_DIR = Path(r"C:/Project1/MRI/cache/uniform")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CF_ZARR = OUT_DIR / "U_CF_c3.zarr"
OUT_F_ZARR  = OUT_DIR / "U_F_c3.zarr"

# EXPECTED: U_CF and U_F already exist in memory as numpy arrays (nt, ns)
# If you want to load them from elsewhere, do it before this script block.
# Example:
# U_CF = ...
# U_F  = ...

# ===========================
# HELPERS
# ===========================
def as_dataarray(obj):
    """If open_zarr returns a Dataset, take its first data variable."""
    if isinstance(obj, xr.Dataset):
        return next(iter(obj.data_vars.values()))
    return obj

def overwrite_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)

def build_u_cube(U_da: xr.DataArray) -> xr.DataArray:
    """
    U_da dims: (time, space) with coords lat(space), lon(space)
    -> returns cube dims: (time, lat, lon)
    """
    U_mi = (
        U_da
        .set_index(space=["lat", "lon"])     # MultiIndex on space
        .rename({"space": "gridcell"})       # rename dim
    )
    return U_mi.unstack("gridcell")          # (time, lat, lon)

# ===========================
# 1) Load clustered anomalies and extract TRUE lat/lon degrees for cluster 3
# ===========================
print("Loading clustered anomalies (CF/F)...")
anom_cf = as_dataarray(xr.open_zarr(ANOMS_CF_CLUSTERED))
anom_f  = as_dataarray(xr.open_zarr(ANOMS_F_CLUSTERED))

print("Selecting cluster cells (compute boolean mask first)...")
mask_cf = (anom_cf["cluster_id"] == CLUSTER_ID).compute()
mask_f  = (anom_f["cluster_id"] == CLUSTER_ID).compute()

Yc_cf = anom_cf.where(mask_cf, drop=True)   # dims: time, gridcell  (+ lat/lon coords on gridcell)
Yc_f  = anom_f.where(mask_f,  drop=True)

lat_deg_cf = np.asarray(Yc_cf["lat"].values)
lon_deg_cf = np.asarray(Yc_cf["lon"].values)
lat_deg_f  = np.asarray(Yc_f["lat"].values)
lon_deg_f  = np.asarray(Yc_f["lon"].values)

# ===========================
# 2) Load BSQR input only to keep same time/space ids + scaled coords
# ===========================
print("Loading BSQR input (time/space ids + scaled coords)...")
ds_in = xr.open_dataset(BSQR_INPUT_NC)

time_val = ds_in["time"].values
space_id = ds_in["space"].values

x_scaled = ds_in["lon"].values  # scaled coords used in BSQR, not degrees
y_scaled = ds_in["lat"].values

# ===========================
# 3) Sanity checks
# ===========================
print("Sanity checks...")
assert "U_CF" in globals() and "U_F" in globals(), "U_CF and U_F must exist as numpy arrays before this block."

assert U_CF.ndim == 2 and U_F.ndim == 2, "U_CF and U_F must be 2D arrays (time, space)."
assert U_CF.shape[0] == len(time_val), "U_CF time != BSQR time"
assert U_F.shape[0]  == len(time_val), "U_F time != BSQR time"

assert U_CF.shape[1] == lat_deg_cf.shape[0], "U_CF space != CF cluster3 gridcells"
assert U_F.shape[1]  == lat_deg_f.shape[0],  "U_F space != F  cluster3 gridcells"
assert lat_deg_cf.shape[0] == lat_deg_f.shape[0], "CF and F cluster sizes differ (unexpected)"

assert len(space_id) == U_CF.shape[1] == U_F.shape[1], "BSQR space ids mismatch U space"
assert len(x_scaled) == len(space_id) and len(y_scaled) == len(space_id), "scaled coords mismatch"

# ===========================
# 4) Save as Zarr (time, space) with TRUE lon/lat degrees + scaled coords
# ===========================
print("Building U DataArrays (with TRUE lon/lat degrees from clustered anomalies)...")
U_CF_da = xr.DataArray(
    U_CF.astype(np.float32),
    dims=("time", "space"),
    coords={
        "time": time_val,
        "space": space_id,
        "x_scaled": ("space", x_scaled),
        "y_scaled": ("space", y_scaled),
        "lat": ("space", lat_deg_cf),
        "lon": ("space", lon_deg_cf),
    },
    name="U_CF_c3",
)

U_F_da = xr.DataArray(
    U_F.astype(np.float32),
    dims=("time", "space"),
    coords={
        "time": time_val,
        "space": space_id,
        "x_scaled": ("space", x_scaled),
        "y_scaled": ("space", y_scaled),
        "lat": ("space", lat_deg_f),
        "lon": ("space", lon_deg_f),
    },
    name="U_F_c3",
)

print("Writing Zarr...")
overwrite_dir(OUT_CF_ZARR)
overwrite_dir(OUT_F_ZARR)
U_CF_da.to_zarr(OUT_CF_ZARR, mode="w")
U_F_da.to_zarr(OUT_F_ZARR, mode="w")

print("Saved:")
print(" -", OUT_CF_ZARR)
print(" -", OUT_F_ZARR)

# ===========================
# 5) Alignment check vs cluster_da (should yield common = 113)
# ===========================
print("Alignment check vs cluster_da...")
cluster_da = xr.open_dataarray(CLUSTER_PATH)              # dim: gridcell, coords lat/lon on gridcell
cluster_mi = cluster_da.set_index(gridcell=["lat", "lon"])
C_index = cluster_mi.indexes["gridcell"]

U_index = (
    xr.DataArray(
        np.arange(U_CF_da.sizes["space"]),
        dims=("space",),
        coords={
            "space": U_CF_da["space"].values,
            "lat": ("space", U_CF_da["lat"].values),
            "lon": ("space", U_CF_da["lon"].values),
        },
    )
    .set_index(space=["lat", "lon"])
    .indexes["space"]
)

common = C_index.intersection(U_index)
print("Common (lat,lon) points:", len(common))
print("U size:", len(U_index), "| cluster gridcell size:", len(C_index))
if len(common) == 0:
    raise RuntimeError("No common points between U and cluster_da: coord mismatch (lat/lon degrees).")

# ===========================
# 6) Reconstruct cubes + mask + minimal box
# ===========================
print("Reconstructing cubes (time,lat,lon)...")
U_cube_CF = build_u_cube(U_CF_da).transpose("lat","lon","time").values  # (time,lat,lon)
U_cube_F  = build_u_cube(U_F_da).transpose("lat","lon","time").values

out_dir = Path(r"C:/Project1/MRI/cache/uniform")
out_dir.mkdir(parents=True, exist_ok=True)

np.save(out_dir / "U_cube_CF_c3.npy", U_cube_CF.astype(np.float32))
np.save(out_dir / "U_cube_F_c3.npy",  U_cube_F.astype(np.float32))

import sys
from pathlib import Path
import numpy as np
import xarray as xr
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.SpatialGridClass import SpatialGrid
from models.Spatialstatistics import SpatialStatistics
from models.utils import process_stats  # MUST be the SAME as used in training
from models.Zgenerator import DataGenerator
# -------------------------
# USER SETTINGS
# -------------------------
CLUSTER_ID = 3

MODEL_PATH = Path(r"C:/Project1/MRI/results/BayesEstimator/model/BayesEstimator_C3_hw_poisson.keras")

OUT_DIR = Path(r"C:/Project1/MRI/results/BayesEstimator/predictions")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- constants (match your generator) ---
EXT_QS = [0.9, 0.95, 0.99]
BIN_WIDTH = 100
LAG_MAX = 10
MAD_CUTOFF = 1000
MAD_WIDTH = 100
IQR_LAG = 0  # your generator used iqr_lag=0


def compute_nn_inputs_numpy(grid, U_cube_latlonT: np.ndarray):
    """
    Build NN inputs EXACTLY like your generate_single_sample version.

    Inputs
    ------
    grid : SpatialGrid
    U_cube_latlonT : np.ndarray
        Shape (lat, lon, time) float32/float64

    Returns
    -------
    X : list of numpy arrays with batch dim
        [ext_input, mad_input, spred_input, atdf_input, iqr_input]
    """
    # ensure float32
    U_cube = np.asarray(U_cube_latlonT, dtype=np.float32)

    stats = SpatialStatistics(grid, U_cube)

    # ---- Extremogram (multi-q) + iqr0 from q=0.95
    ext_results = []
    iqr0 = None

    for q_val in EXT_QS:
        if q_val == 0.95:
            res = stats.extremogram(
                q=q_val,
                bin_width=BIN_WIDTH,
                plot=False,
                return_iqr=True,
                iqr_lag=IQR_LAG
            )
            ext_results.append(res["extremogram_by_dist"])  # expect (11,21)
            iqr0 = res["iqr_by_dist"]                       # expect (11,21) or (11,21,?) depending on your class
        else:
            res = stats.extremogram(q=q_val, bin_width=BIN_WIDTH, plot=False)
            ext_results.append(res["extremogram_by_dist"])

    if iqr0 is None:
        raise RuntimeError("iqr0 was not produced. Check extremogram(return_iqr=True) for q=0.95.")

    # Stack along last axis -> (11, 21, 3)
    ext_grid = np.stack(ext_results, axis=-1)

    # ---- Other statistics
    atdf = stats.atdf(threshold_quantile=0.95, lag_max=LAG_MAX)             # (11,)
    mad_map = stats.madogram(cutoff=MAD_CUTOFF, width=MAD_WIDTH)            # (21,21)
    spread = stats.spread_extremogram(q=0.95, lag=0, bin_width=BIN_WIDTH, plot=False)["quantiles"]  # (21,3)

    # ---- Apply same transforms as training
    ext_input  = process_stats(ext_grid).astype(np.float32)                 # (11,21,3)  (NO channel added in your generator)
    mad_input  = process_stats(mad_map)[..., np.newaxis].astype(np.float32) # (21,21,1)
    spred_input = process_stats(spread)[..., np.newaxis].astype(np.float32) # (21,3,1)
    iqr_input  = process_stats(iqr0)[..., np.newaxis].astype(np.float32)    # (...,1)
    atdf_input = process_stats(atdf).astype(np.float32)                     # (11,)

    # ---- Add batch dim for Keras
    X = [
        ext_input[np.newaxis, ...],        # (1, 11, 21, 3)
        mad_input[np.newaxis, ...],        # (1, 21, 21, 1)
        spred_input[np.newaxis, ...],      # (1, 21, 3, 1)
        atdf_input[np.newaxis, ...],       # (1, 11)
        iqr_input[np.newaxis, ...],        # (1, ..., 1)
    ]
    return X

def predict_params(model, X):
    y_pred = model.predict(X, verbose=0)
    return y_pred.squeeze()

# -------------------------
# MAIN
# -------------------------
U_F=np.load("C:/Project1/MRI/cache/uniform/U_cube_F_c3.npy")

print("Building grid...")
grid = SpatialGrid(cluster_da, cluster_id=CLUSTER_ID)

print("Loading trained NN model...")
model_1 = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Computing stats + predicting CF...")
stats = SpatialStatistics(grid,U_F)
stats.extremogram(q=0.95, bin_width=BIN_WIDTH, plot=True,lag_plot=0)

X_input=compute_nn_inputs_numpy(grid,U_F)
y_pred=model_1.predict(X_input)
y_pred_sig = sigmoid(y_pred)
y_pred_true = np.zeros_like(y_pred_sig, dtype=np.float64)

for j in range(8):
    y_pred_true[:, j] = th_min[j] + (th_max[j] - th_min[j]) * y_pred_sig[:, j]

y_pred_true=y_pred_true.squeeze()

spatial_kwargs_fixed = {
    "anisotropic": True,
    "aniso_ratio": y_pred_true[4],
    "aniso_angle": y_pred_true[3],
    "nonstationary": False,
    "lambda_": None
}

gen = DataGenerator(
    grid=grid,
    delta=y_pred_true[0],
    theta1=y_pred_true[1],
    theta2=y_pred_true[2],
    nu=0.8,
    R_model="poisson_heatwave",
    phi=None,
    burnin=300,
    Nyears=171,
    spatial_kwargs=spatial_kwargs_fixed,
    lam_hw=y_pred_true[5],
    rho_s_hw=y_pred_true[6],
    rho_t_hw=y_pred_true[7],
    kernel_s_hw="exponential",
    kernel_t_hw="exponential",
    tmax_hw=None
).generate()


gen.plot_extremogram(
    q=0.99,
    lag=3,
    U_cube2=U_F,
    label1="Simulated data",
    label2="MRI-ESM2",
    color1="blue",
    color2="red",
    save_path="C:/Project1/MRI/results/plots/extremogram_cluster3_lag3.pdf"
)

# bounds
th_min = np.array([0.0,   50.0,  1.0,   0.0,  1.0,  0,   10, 0.1])
th_max = np.array([1.0, 1000.0, 30.0, np.pi,    5,  5,  400,  15])

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


X_f = compute_nn_inputs_numpy(grid, U_F)
pred_f_logit = predict_params(model_1, X_f)
pred_f_true = np.zeros_like(pred_f_logit)
pred_f_sig = sigmoid(pred_f_logit)

# === Inverse min–max
for j in range(8):
    pred_f_true[j] = th_min[j] + (th_max[j] - th_min[j]) * pred_f_sig[j]


### Bootstrap replicate:
import numpy as np
import pandas as pd

# -----------------------
# SETTINGS
# -----------------------
N_BOOT = 100          # number of bootstrap replicates (change)
NYEARS = 171
EXT_QS = [0.9, 0.95, 0.99]
BIN_WIDTH = 100
LAG_MAX = 10
MAD_CUTOFF = 1000
MAD_WIDTH = 100
IQR_LAG = 0

param_names = ["delta", "theta", "kappa", "omega", "eta","lambda","rho_s","rho_t"]


# -----------------------
# helper: inverse min-max from NN logit outputs (shape (6,))
# -----------------------
def inv_minmax_from_logit(pred_logit_1d, th_min, th_max):
    pred_sig = sigmoid(pred_logit_1d)
    out = np.zeros_like(pred_sig, dtype=float)
    for j in range(8):
        out[j] = th_min[j] + (th_max[j] - th_min[j]) * pred_sig[j]
    return out


# -----------------------
#compute NN inputs from a generated U_cube (lat,lon,time)
# -----------------------
def compute_nn_inputs_from_Ucube(grid, U_cube_latlonT):
    stats = SpatialStatistics(grid, U_cube_latlonT.astype(np.float32))

    ext_results = []
    iqr0 = None
    for q_val in EXT_QS:
        if q_val == 0.95:
            res = stats.extremogram(
                q=q_val, bin_width=BIN_WIDTH, plot=False,
                return_iqr=True, iqr_lag=IQR_LAG
            )
            ext_results.append(res["extremogram_by_dist"])  # (11,21)
            iqr0 = res["iqr_by_dist"]
        else:
            res = stats.extremogram(q=q_val, bin_width=BIN_WIDTH, plot=False)
            ext_results.append(res["extremogram_by_dist"])

    if iqr0 is None:
        raise RuntimeError("iqr0 not produced (q=0.95 extremogram).")

    # stack along last axis -> (11,21,3)
    ext_grid = np.stack(ext_results, axis=-1)
    ext_input = process_stats(ext_grid).astype(np.float32)  # (11,21,3)

    atdf = stats.atdf(threshold_quantile=0.95, lag_max=LAG_MAX)
    atdf_input = process_stats(atdf).astype(np.float32)     # (11,)

    mad_map = stats.madogram(cutoff=MAD_CUTOFF, width=MAD_WIDTH)
    mad_input = process_stats(mad_map)[..., np.newaxis].astype(np.float32)  # (21,21,1)

    spread = stats.spread_extremogram(q=0.95, lag=0, bin_width=BIN_WIDTH, plot=False)["quantiles"]
    spred_input = process_stats(spread)[..., np.newaxis].astype(np.float32) # (21,3,1)

    iqr_input = process_stats(iqr0)[..., np.newaxis].astype(np.float32)

    # add batch dimension for keras
    X = [
        ext_input[np.newaxis, ...],     # (1,11,21,3)
        mad_input[np.newaxis, ...],     # (1,21,21,1)
        spred_input[np.newaxis, ...],   # (1,21,3,1)
        atdf_input[np.newaxis, ...],    # (1,11)
        iqr_input[np.newaxis, ...],     # (1,...,1)
    ]
    return X


# -----------------------
# TRUE params (from your first NN pass on real data)
# pred_cf_true = [delta, theta1, theta2, nu, lambda, omega]  (example)
# -----------------------
true_f = np.asarray(pred_f_true, dtype=float).copy()

# If you also have angle/ratio etc, set them here:
spatial_kwargs_fixed = {
    "anisotropic": True,
    "aniso_ratio": true_f[4],
    "aniso_angle": true_f[3],
    "nonstationary": False,
    "lambda_": None
}

# -----------------------
# BOOTSTRAP
# -----------------------
from models.Zgenerator import DataGenerator
rows = []

for b in range(N_BOOT):
    print(f"[BOOT {b+1}/{N_BOOT}] generating...")

    rng = np.random.default_rng(10_000 + b)  # reproducible

    dg = DataGenerator(
        grid=grid,
        delta=float(true_f[0]),
        theta1=float(true_f[1]),
        theta2=float(true_f[2]),
        nu=0.8,
        Nyears=NYEARS,
        spatial_kwargs=spatial_kwargs_fixed,
        R_model="poisson_heatwave",
        rng=rng,
        lam_hw=true_f[5],
        rho_s_hw=true_f[6],
        rho_t_hw=true_f[7]
    ).generate()

    # U_cube is (lat, lon, time) already in your class
    U_sim = dg.U_cube

    # compute summary stats -> NN inputs
    Xb = compute_nn_inputs_from_Ucube(grid, U_sim)

    # predict params (logit space) -> invert minmax
    pred_logit = predict_params(model_1, Xb)        # should return shape (6,) or (1,6)
    pred_logit = np.asarray(pred_logit).reshape(-1)
    est_params = inv_minmax_from_logit(pred_logit, th_min, th_max)

    row = {"boot": b, "world": "CF"}
    for j, nm in enumerate(param_names):
        row[f"true_{nm}"] = float(true_f[j])
        row[f"est_{nm}"]  = float(est_params[j])
    rows.append(row)

df_boot = pd.DataFrame(rows)

print(df_boot.head())
print("Done. df_boot shape:", df_boot.shape)


for nm in param_names:
    est = df_boot[f"est_{nm}"].to_numpy()
    true_val = float(df_boot[f"true_{nm}"].iloc[0])  # constant across bootstraps

    fig, ax = plt.subplots(figsize=(4.5, 6))

    ax.boxplot(
        est,
        vert=True,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
    )

    # star at the true value (x=1 because only one box)
    ax.plot(
        1, true_val,
        marker="*",
        markersize=18,
        markerfacecolor="red",
        markeredgecolor="black",
        markeredgewidth=1.5,
        zorder=10
    )

    ax.set_xticks([1])
    ax.set_xticklabels([nm], rotation=0)
    ax.set_ylabel(nm)
    ax.set_title(f"Bootstrap distribution of {nm}")

    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()


    plt.show()

 

