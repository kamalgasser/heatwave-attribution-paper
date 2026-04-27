# -*- coding: utf-8 -*-
"""
Script: 10_bsqr_uniform_nn_bootstrap_cluster3.py

Goal
----
1) Load BSQR input for cluster 3
2) Load BSQR posterior outputs from R
3) Transform CF and F anomalies to Uniform(0,1)
4) Save uniform-scale outputs in a coherent project location
5) Load the trained neural network
6) Build NN summary-statistic inputs from the uniform cubes
7) Estimate parameters for CF and F
8) Save fitted parameters for later reuse
9) Run a parametric bootstrap for CF and F (default: 1000 each)
10) Save bootstrap results in a table
11) Produce one plot per parameter with:
      - one boxplot for CF
      - one boxplot for F
      - stars at the fitted parameter values

Notes
-----
- This script assumes the custom classes/functions below already exist and work:
    models.SpatialGridClass.SpatialGrid
    models.Spatialstatistics.SpatialStatistics
    models.utils.process_stats
    models.Zgenerator.DataGenerator
- Paths follow the locations given in the draft script.
"""

from __future__ import annotations

import sys
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
import matplotlib.pyplot as plt

from scipy.stats import binom

# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.SpatialGridClass import SpatialGrid
from models.Spatialstatistics import SpatialStatistics
from models.utils import process_stats
from models.Zgenerator import DataGenerator

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
CLUSTER_ID = 3
N_BOOT = 1000
NYEARS = 171
TAU_GRID_SIZE = 1000

EXT_QS = [0.9, 0.95, 0.99]
BIN_WIDTH = 100
LAG_MAX = 10
MAD_CUTOFF = 1000
MAD_WIDTH = 100
IQR_LAG = 0

PARAM_NAMES = ["delta", "theta", "kappa", "omega", "eta", "lambda", "rho_s", "rho_t"]

# Inverse min-max bounds for NN outputs
TH_MIN = np.array([0.0,   50.0,  1.0,   0.0,  1.0,   0.0,  10.0,  0.1], dtype=float)
TH_MAX = np.array([1.0, 1000.0, 30.0, np.pi,  5.0,   5.0, 400.0, 15.0], dtype=float)

# ---------------------------------------------------------------------
# Input paths (kept as in your draft)
# ---------------------------------------------------------------------
BSQR_INPUT_NC = Path(r"C:/Project1/MRI/results/bsqr/bsqr_input_cluster3.nc")
POST_CF_NC = Path(r"C:/Project1/Results/MRI/BSQR_posterior_CF_c3.nc")
POST_F_NC = Path(r"C:/Project1/Results/MRI/BSQR_posterior_F_c3.nc")

ANOMS_CF_CLUSTERED = Path(r"C:/Project1/MRI/cache/anomalies/anomalies_jja_CF_land_clustered.zarr")
ANOMS_F_CLUSTERED = Path(r"C:/Project1/MRI/cache/anomalies/anomalies_jja_F_land_clustered.zarr")
CLUSTER_PATH = Path(r"C:/Project1/MRI/results/clustering/european_station_clusters.nc")

MODEL_PATH = Path(r"C:/Project1/MRI/results/BayesEstimator/model/BayesEstimator_C3_hw_poisson.keras")

# ---------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------
UNIFORM_DIR = Path(r"C:/Project1/MRI/cache/uniform")
UNIFORM_DIR.mkdir(parents=True, exist_ok=True)

OUT_CF_ZARR = UNIFORM_DIR / "U_CF_c3.zarr"
OUT_F_ZARR = UNIFORM_DIR / "U_F_c3.zarr"
OUT_CF_CUBE_NPY = UNIFORM_DIR / "U_cube_CF_c3.npy"
OUT_F_CUBE_NPY = UNIFORM_DIR / "U_cube_F_c3.npy"

PRED_DIR = Path(r"C:/Project1/MRI/results/BayesEstimator/predictions")
PRED_DIR.mkdir(parents=True, exist_ok=True)

BOOT_DIR = Path(r"C:/Project1/MRI/results/BayesEstimator/bootstrap")
BOOT_DIR.mkdir(parents=True, exist_ok=True)

PLOT_DIR = Path(r"C:/Project1/MRI/results/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BOOT_PLOT_DIR = Path(r"C:/Project1/MRI/results/plots/plots_neural_bayes_bootstrap/cluster3")
BOOT_PLOT_DIR.mkdir(parents=True, exist_ok=True)

FITTED_PARAMS_CSV = PRED_DIR / "fitted_params_cluster3_CF_F.csv"
FITTED_PARAMS_NC = PRED_DIR / "fitted_params_cluster3_CF_F.nc"

BOOT_TABLE_CSV = BOOT_DIR / "bootstrap_params_cluster3_CF_F.csv"
BOOT_SUMMARY_CSV = BOOT_DIR / "bootstrap_summary_cluster3_CF_F.csv"

UNIFORM_CHECK_CF_PDF = PLOT_DIR / "uniform_check_CF_cluster3.pdf"
UNIFORM_CHECK_F_PDF = PLOT_DIR / "uniform_check_F_cluster3.pdf"

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[INFO] {msg}")


def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path}")


def overwrite_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def as_dataarray(obj: xr.Dataset | xr.DataArray) -> xr.DataArray:
    """If open_zarr returns a Dataset, take its first data variable."""
    if isinstance(obj, xr.Dataset):
        return next(iter(obj.data_vars.values()))
    return obj


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def inv_minmax_from_logit(pred_logit_1d: np.ndarray,
                          th_min: np.ndarray,
                          th_max: np.ndarray) -> np.ndarray:
    pred_sig = sigmoid(pred_logit_1d)
    out = np.zeros_like(pred_sig, dtype=float)
    for j in range(len(pred_sig)):
        out[j] = th_min[j] + (th_max[j] - th_min[j]) * pred_sig[j]
    return out


# ---------------------------------------------------------------------
# BSQR utilities
# ---------------------------------------------------------------------
def diff_matrix(n_knots: int) -> np.ndarray:
    """
    Lower-triangular matrix of ones.
    This matches the transformation used in the BSQR workflow.
    """
    D = np.eye(n_knots)
    D[np.tril_indices(n_knots, -1)] = 1.0
    return D


def make_B(u: np.ndarray, n_knots: int) -> np.ndarray:
    """
    Bernstein basis of degree (n_knots - 1).

    Returns
    -------
    ndarray of shape (len(u), n_knots)
    """
    k = np.arange(n_knots)
    deg = n_knots - 1
    return binom.pmf(k[None, :], deg, u[:, None])


def enforce_monotone(q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Ensure the quantile curve is nondecreasing for stable interpolation.
    """
    qq = np.maximum.accumulate(q)
    if (not np.isfinite(qq).all()) or np.allclose(qq[0], qq[-1]):
        qq = qq + eps * np.arange(qq.size)
    return qq


def bsqr_uniform_transform(
    Y_time_space: np.ndarray,
    X_time_feat_space: np.ndarray,
    delta_keep: np.ndarray,
    tau_grid: np.ndarray,
) -> np.ndarray:
    """
    Transform Y into U(0,1) using the posterior mean BSQR fit.

    Parameters
    ----------
    Y_time_space : ndarray
        Shape (nt, ns)
    X_time_feat_space : ndarray
        Shape (nt, p, ns)
    delta_keep : ndarray
        Shape (draw, npk, ns), where npk = p * n_knots
    tau_grid : ndarray
        Shape (n_grid,)

    Returns
    -------
    U : ndarray
        Shape (nt, ns)
    """
    nt, ns = Y_time_space.shape
    _, p, ns2 = X_time_feat_space.shape
    if ns != ns2:
        raise ValueError("Y and X space mismatch.")

    delta_mn = delta_keep.mean(axis=0)  # (npk, ns)
    npk = delta_mn.shape[0]

    if npk % p != 0:
        raise ValueError(f"npk={npk} is not divisible by p={p}; cannot infer n_knots.")

    n_knots = npk // p
    D = diff_matrix(n_knots)
    B0 = make_B(tau_grid, n_knots) @ D           # (n_grid, n_knots)
    B_basis_T = B0.T                              # (n_knots, n_grid)

    U = np.empty_like(Y_time_space, dtype=np.float32)

    for s in range(ns):
        d_s = delta_mn[:, s].reshape(p, n_knots)  # (p, n_knots)
        beta_curves = d_s @ B_basis_T             # (p, n_grid)

        x_s = X_time_feat_space[:, :, s]          # (nt, p)
        y_s = Y_time_space[:, s]                  # (nt,)

        for t in range(nt):
            q_curve = x_s[t, :] @ beta_curves     # (n_grid,)
            q_curve = enforce_monotone(q_curve)
            U[t, s] = np.interp(y_s[t], q_curve, tau_grid, left=0.0, right=1.0)

    return U


# ---------------------------------------------------------------------
# Uniform save utilities
# ---------------------------------------------------------------------
def build_u_cube(U_da: xr.DataArray) -> xr.DataArray:
    """
    U_da dims: (time, space) with coords lat(space), lon(space)
    Returns cube dims: (lat, lon, time)
    """
    U_mi = (
        U_da
        .set_index(space=["lat", "lon"])
        .rename({"space": "gridcell"})
    )
    return U_mi.unstack("gridcell").transpose("lat", "lon", "time")


def save_uniform_histogram(U: np.ndarray, out_path: Path, world_label: str) -> None:
    plt.figure(figsize=(7, 4))
    plt.hist(
        U[np.isfinite(U)].ravel(),
        bins=50,
        range=(0, 1),
        density=True,
        edgecolor="black",
        alpha=0.75,
    )
    plt.axhline(1.0, linestyle="--", linewidth=2, label="Uniform(0,1) density = 1")
    plt.title(f"{world_label}: Histogram of U")
    plt.xlabel("U")
    plt.ylabel("Density")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------
# NN input construction
# ---------------------------------------------------------------------
def compute_nn_inputs_from_Ucube(grid: SpatialGrid,
                                 U_cube_latlonT: np.ndarray) -> List[np.ndarray]:
    """
    Build NN inputs exactly in the style of the training pipeline.

    Parameters
    ----------
    grid : SpatialGrid
    U_cube_latlonT : ndarray
        Shape (lat, lon, time)

    Returns
    -------
    list of numpy arrays with batch dim
    """
    U_cube = np.asarray(U_cube_latlonT, dtype=np.float32)
    stats = SpatialStatistics(grid, U_cube)

    ext_results = []
    iqr0 = None

    for q_val in EXT_QS:
        if q_val == 0.95:
            res = stats.extremogram(
                q=q_val,
                bin_width=BIN_WIDTH,
                plot=False,
                return_iqr=True,
                iqr_lag=IQR_LAG,
            )
            ext_results.append(res["extremogram_by_dist"])
            iqr0 = res["iqr_by_dist"]
        else:
            res = stats.extremogram(q=q_val, bin_width=BIN_WIDTH, plot=False)
            ext_results.append(res["extremogram_by_dist"])

    if iqr0 is None:
        raise RuntimeError("iqr0 was not produced by extremogram(q=0.95, return_iqr=True).")

    ext_grid = np.stack(ext_results, axis=-1)  # (11, 21, 3)
    atdf = stats.atdf(threshold_quantile=0.95, lag_max=LAG_MAX)
    mad_map = stats.madogram(cutoff=MAD_CUTOFF, width=MAD_WIDTH)
    spread = stats.spread_extremogram(
        q=0.95, lag=0, bin_width=BIN_WIDTH, plot=False
    )["quantiles"]

    ext_input = process_stats(ext_grid).astype(np.float32)
    mad_input = process_stats(mad_map)[..., np.newaxis].astype(np.float32)
    spred_input = process_stats(spread)[..., np.newaxis].astype(np.float32)
    iqr_input = process_stats(iqr0)[..., np.newaxis].astype(np.float32)
    atdf_input = process_stats(atdf).astype(np.float32)

    X = [
        ext_input[np.newaxis, ...],
        mad_input[np.newaxis, ...],
        spred_input[np.newaxis, ...],
        atdf_input[np.newaxis, ...],
        iqr_input[np.newaxis, ...],
    ]
    return X


def predict_params(model: tf.keras.Model, X: List[np.ndarray]) -> np.ndarray:
    y_pred = model.predict(X, verbose=0)
    return np.asarray(y_pred).reshape(-1)


# ---------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------
def load_bsqr_inputs() -> Dict[str, np.ndarray]:
    ensure_exists(BSQR_INPUT_NC)

    ds_in = ds_in = xr.open_dataset(BSQR_INPUT_NC, engine="h5netcdf")

    out = {
        "Y_CF": ds_in["Y_CF"].transpose("time", "space").values,
        "Y_F": ds_in["Y_F"].transpose("time", "space").values,
        "X_CF": ds_in["X_CF"].transpose("time", "feature", "space").values,
        "X_F": ds_in["X_F"].transpose("time", "feature", "space").values,
        "time": ds_in["time"].values,
        "space": ds_in["space"].values,
        "x_scaled": ds_in["lon"].values,
        "y_scaled": ds_in["lat"].values,
    }

    return out


def load_bsqr_posteriors() -> Dict[str, np.ndarray]:
    ensure_exists(POST_CF_NC)
    ensure_exists(POST_F_NC)

    post_cf = xr.open_dataset(POST_CF_NC, engine="scipy")
    post_f = xr.open_dataset(POST_F_NC, engine="scipy")

    out = {
        "delta_keep_cf": post_cf["delta_keep"].values,
        "delta_keep_f": post_f["delta_keep"].values,
    }
    return out


def load_clustered_latlon_for_cluster3() -> Dict[str, np.ndarray]:
    ensure_exists(ANOMS_CF_CLUSTERED)
    ensure_exists(ANOMS_F_CLUSTERED)

    anom_cf = as_dataarray(xr.open_zarr(ANOMS_CF_CLUSTERED))
    anom_f = as_dataarray(xr.open_zarr(ANOMS_F_CLUSTERED))

    mask_cf = (anom_cf["cluster_id"] == CLUSTER_ID).compute()
    mask_f = (anom_f["cluster_id"] == CLUSTER_ID).compute()

    Yc_cf = anom_cf.where(mask_cf, drop=True)
    Yc_f = anom_f.where(mask_f, drop=True)

    out = {
        "lat_deg_cf": np.asarray(Yc_cf["lat"].values),
        "lon_deg_cf": np.asarray(Yc_cf["lon"].values),
        "lat_deg_f": np.asarray(Yc_f["lat"].values),
        "lon_deg_f": np.asarray(Yc_f["lon"].values),
    }
    return out


def save_uniform_outputs(U_CF: np.ndarray,
                         U_F: np.ndarray,
                         bsqr_info: Dict[str, np.ndarray],
                         latlon_info: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Save both time-space Zarr and lat-lon-time cube NPY outputs.
    Returns the two cubes (lat, lon, time).
    """
    time_val = bsqr_info["time"]
    space_id = bsqr_info["space"]
    x_scaled = bsqr_info["x_scaled"]
    y_scaled = bsqr_info["y_scaled"]

    lat_deg_cf = latlon_info["lat_deg_cf"]
    lon_deg_cf = latlon_info["lon_deg_cf"]
    lat_deg_f = latlon_info["lat_deg_f"]
    lon_deg_f = latlon_info["lon_deg_f"]

    if U_CF.shape[0] != len(time_val):
        raise ValueError("U_CF time dimension does not match BSQR input time.")
    if U_F.shape[0] != len(time_val):
        raise ValueError("U_F time dimension does not match BSQR input time.")
    if U_CF.shape[1] != len(space_id):
        raise ValueError("U_CF space dimension does not match BSQR input space.")
    if U_F.shape[1] != len(space_id):
        raise ValueError("U_F space dimension does not match BSQR input space.")
    if len(lat_deg_cf) != U_CF.shape[1]:
        raise ValueError("CF cluster lat/lon size does not match U_CF.")
    if len(lat_deg_f) != U_F.shape[1]:
        raise ValueError("F cluster lat/lon size does not match U_F.")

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

    overwrite_dir(OUT_CF_ZARR)
    overwrite_dir(OUT_F_ZARR)

    U_CF_da.to_zarr(OUT_CF_ZARR, mode="w")
    U_F_da.to_zarr(OUT_F_ZARR, mode="w")

    U_cube_CF = build_u_cube(U_CF_da).values.astype(np.float32)  # (lat, lon, time)
    U_cube_F = build_u_cube(U_F_da).values.astype(np.float32)    # (lat, lon, time)

    np.save(OUT_CF_CUBE_NPY, U_cube_CF)
    np.save(OUT_F_CUBE_NPY, U_cube_F)

    return U_cube_CF, U_cube_F


def build_grid() -> SpatialGrid:
    ensure_exists(CLUSTER_PATH)
    cluster_da = xr.open_dataarray(CLUSTER_PATH)
    grid = SpatialGrid(cluster_da, cluster_id=CLUSTER_ID)
    return grid


# ---------------------------------------------------------------------
# Fitted parameter save helpers
# ---------------------------------------------------------------------
def save_fitted_params(pred_cf_true: np.ndarray, pred_f_true: np.ndarray) -> pd.DataFrame:
    rows = []
    for world, vals in [("CF", pred_cf_true), ("F", pred_f_true)]:
        row = {"world": world}
        for j, name in enumerate(PARAM_NAMES):
            row[name] = float(vals[j])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(FITTED_PARAMS_CSV, index=False)

    ds = xr.Dataset(
        data_vars={
            "param_value": (("world", "parameter"), np.vstack([pred_cf_true, pred_f_true])),
        },
        coords={
            "world": ["CF", "F"],
            "parameter": PARAM_NAMES,
        },
    )
    ds.to_netcdf(FITTED_PARAMS_NC)

    return df


# ---------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------
def world_to_generator_kwargs(true_params: np.ndarray) -> Dict[str, float]:
    """
    Map fitted parameter vector to DataGenerator arguments.

    Mapping used here:
        0 -> delta
        1 -> theta1
        2 -> theta2
        3 -> anisotropy angle
        4 -> anisotropy ratio
        5 -> lam_hw
        6 -> rho_s_hw
        7 -> rho_t_hw
    """
    return {
        "delta": float(true_params[0]),
        "theta1": float(true_params[1]),
        "theta2": float(true_params[2]),
        "aniso_angle": float(true_params[3]),
        "aniso_ratio": float(true_params[4]),
        "lam_hw": float(true_params[5]),
        "rho_s_hw": float(true_params[6]),
        "rho_t_hw": float(true_params[7]),
    }


def run_bootstrap_for_world(world: str,
                            true_params: np.ndarray,
                            grid: SpatialGrid,
                            model: tf.keras.Model,
                            n_boot: int) -> pd.DataFrame:
    """
    Run parametric bootstrap for one world.
    """
    gen_kwargs = world_to_generator_kwargs(true_params)

    spatial_kwargs_fixed = {
        "anisotropic": True,
        "aniso_ratio": gen_kwargs["aniso_ratio"],
        "aniso_angle": gen_kwargs["aniso_angle"],
        "nonstationary": False,
        "lambda_": None,
    }

    rows = []

    for b in range(n_boot):
        log(f"[{world}] bootstrap {b + 1}/{n_boot}")

        rng = np.random.default_rng(10_000 + b if world == "CF" else 20_000 + b)

        dg = DataGenerator(
            grid=grid,
            delta=gen_kwargs["delta"],
            theta1=gen_kwargs["theta1"],
            theta2=gen_kwargs["theta2"],
            nu=0.8,
            R_model="poisson_heatwave",
            phi=None,
            burnin=300,
            Nyears=NYEARS,
            spatial_kwargs=spatial_kwargs_fixed,
            rng=rng,
            lam_hw=gen_kwargs["lam_hw"],
            rho_s_hw=gen_kwargs["rho_s_hw"],
            rho_t_hw=gen_kwargs["rho_t_hw"],
            kernel_s_hw="exponential",
            kernel_t_hw="exponential",
            tmax_hw=None,
        ).generate()

        U_sim = dg.U_cube  # expected shape: (lat, lon, time)
        X_boot = compute_nn_inputs_from_Ucube(grid, U_sim)
        pred_logit = predict_params(model, X_boot)
        est_params = inv_minmax_from_logit(pred_logit, TH_MIN, TH_MAX)

        row = {"boot": b, "world": world}
        for j, nm in enumerate(PARAM_NAMES):
            row[f"true_{nm}"] = float(true_params[j])
            row[f"est_{nm}"] = float(est_params[j])
        rows.append(row)

    return pd.DataFrame(rows)


def save_bootstrap_outputs(df_boot: pd.DataFrame) -> pd.DataFrame:
    df_boot.to_csv(BOOT_TABLE_CSV, index=False)

    summary_rows = []
    for world in ["CF", "F"]:
        dfw = df_boot[df_boot["world"] == world].copy()
        for nm in PARAM_NAMES:
            vals = dfw[f"est_{nm}"].to_numpy()
            summary_rows.append({
                "world": world,
                "parameter": nm,
                "n": len(vals),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "q025": float(np.quantile(vals, 0.025)),
                "q050": float(np.quantile(vals, 0.50)),
                "q975": float(np.quantile(vals, 0.975)),
                "true_value": float(dfw[f"true_{nm}"].iloc[0]),
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(BOOT_SUMMARY_CSV, index=False)
    return df_summary


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------
def plot_bootstrap_boxplots(df_boot: pd.DataFrame,
                            pred_cf_true: np.ndarray,
                            pred_f_true: np.ndarray) -> None:
    """
    One figure per parameter:
      - boxplot 1 = CF
      - boxplot 2 = F
      - star at fitted CF value
      - star at fitted F value
    """
    for j, nm in enumerate(PARAM_NAMES):
        est_cf = df_boot.loc[df_boot["world"] == "CF", f"est_{nm}"].to_numpy()
        est_f = df_boot.loc[df_boot["world"] == "F", f"est_{nm}"].to_numpy()

        fig, ax = plt.subplots(figsize=(5.5, 6.0))

        bp = ax.boxplot(
            [est_cf, est_f],
            positions=[1, 2],
            widths=0.55,
            patch_artist=True,
            showfliers=False,
        )

        for patch in bp["boxes"]:
            patch.set_alpha(0.6)

        ax.plot(
            1, float(pred_cf_true[j]),
            marker="*",
            markersize=18,
            markerfacecolor="red",
            markeredgecolor="black",
            markeredgewidth=1.2,
            zorder=10,
        )
        ax.plot(
            2, float(pred_f_true[j]),
            marker="*",
            markersize=18,
            markerfacecolor="red",
            markeredgecolor="black",
            markeredgewidth=1.2,
            zorder=10,
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["CF", "F"])
        ax.set_ylabel(nm)
        ax.set_title(f"Bootstrap distribution of {nm}")
        ax.grid(alpha=0.25, axis="y")
        fig.tight_layout()

        out_path = BOOT_PLOT_DIR / f"bootstrap_boxplot_{nm}_cluster3.pdf"
        fig.savefig(out_path, format="pdf", bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    log("Checking required inputs...")
    for p in [
        BSQR_INPUT_NC,
        POST_CF_NC,
        POST_F_NC,
        ANOMS_CF_CLUSTERED,
        ANOMS_F_CLUSTERED,
        CLUSTER_PATH,
        MODEL_PATH,
    ]:
        ensure_exists(p)

    # -------------------------------------------------------------
    # 1) Load BSQR-aligned inputs
    # -------------------------------------------------------------
    log("Loading BSQR input...")
    bsqr_info = load_bsqr_inputs()
    Y_CF = bsqr_info["Y_CF"]
    Y_F = bsqr_info["Y_F"]
    X_CF = bsqr_info["X_CF"]
    X_F = bsqr_info["X_F"]

    log(f"Y_CF shape: {Y_CF.shape}")
    log(f"X_CF shape: {X_CF.shape}")
    log(f"Y_F shape:  {Y_F.shape}")
    log(f"X_F shape:  {X_F.shape}")

    # -------------------------------------------------------------
    # 2) Load BSQR posterior outputs
    # -------------------------------------------------------------
    log("Loading BSQR posterior outputs...")
    post = load_bsqr_posteriors()
    delta_keep_cf = post["delta_keep_cf"]
    delta_keep_f = post["delta_keep_f"]

    log(f"delta_keep_cf shape: {delta_keep_cf.shape}")
    log(f"delta_keep_f shape:  {delta_keep_f.shape}")

    # -------------------------------------------------------------
    # 3) Transform to U(0,1)
    # -------------------------------------------------------------
    tau_grid = np.linspace(0.0, 1.0, TAU_GRID_SIZE)

    log("Transforming CF to U(0,1)...")
    U_CF = bsqr_uniform_transform(Y_CF, X_CF, delta_keep_cf, tau_grid)

    log("Transforming F to U(0,1)...")
    U_F = bsqr_uniform_transform(Y_F, X_F, delta_keep_f, tau_grid)

    log(f"U_CF range: {float(np.nanmin(U_CF)):.4f} -> {float(np.nanmax(U_CF)):.4f}")
    log(f"U_F  range: {float(np.nanmin(U_F)):.4f} -> {float(np.nanmax(U_F)):.4f}")

    # -------------------------------------------------------------
    # 4) Save uniform histograms
    # -------------------------------------------------------------
    log("Saving uniform diagnostic histograms...")
    save_uniform_histogram(U_CF, UNIFORM_CHECK_CF_PDF, "CF")
    save_uniform_histogram(U_F, UNIFORM_CHECK_F_PDF, "F")

    # -------------------------------------------------------------
    # 5) Save uniform outputs coherently
    # -------------------------------------------------------------
    log("Loading true cluster lat/lon coordinates for cluster 3...")
    latlon_info = load_clustered_latlon_for_cluster3()

    log("Saving uniform outputs (Zarr + NPY cubes)...")
    U_cube_CF, U_cube_F = save_uniform_outputs(U_CF, U_F, bsqr_info, latlon_info)

    # -------------------------------------------------------------
    # 6) Build grid and load NN model
    # -------------------------------------------------------------
    log("Building grid...")
    grid = build_grid()

    log("Loading trained neural network...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # -------------------------------------------------------------
    # 7) Predict parameters on observed CF/F uniform cubes
    # -------------------------------------------------------------
    log("Computing NN inputs for CF...")
    X_cf_nn = compute_nn_inputs_from_Ucube(grid, U_cube_CF)
    pred_cf_logit = predict_params(model, X_cf_nn)
    pred_cf_true = inv_minmax_from_logit(pred_cf_logit, TH_MIN, TH_MAX)

    log("Computing NN inputs for F...")
    X_f_nn = compute_nn_inputs_from_Ucube(grid, U_cube_F)
    pred_f_logit = predict_params(model, X_f_nn)
    pred_f_true = inv_minmax_from_logit(pred_f_logit, TH_MIN, TH_MAX)

    log("Saving fitted parameters...")
    df_fitted = save_fitted_params(pred_cf_true, pred_f_true)
    log(f"Saved fitted parameter table: {FITTED_PARAMS_CSV}")
    log(f"\n{df_fitted}")

    # -------------------------------------------------------------
    # 8) Parametric bootstrap
    # -------------------------------------------------------------
    log(f"Running parametric bootstrap with {N_BOOT} replicates for CF...")
    df_boot_cf = run_bootstrap_for_world(
        world="CF",
        true_params=pred_cf_true,
        grid=grid,
        model=model,
        n_boot=N_BOOT,
    )

    log(f"Running parametric bootstrap with {N_BOOT} replicates for F...")
    df_boot_f = run_bootstrap_for_world(
        world="F",
        true_params=pred_f_true,
        grid=grid,
        model=model,
        n_boot=N_BOOT,
    )

    df_boot = pd.concat([df_boot_cf, df_boot_f], axis=0, ignore_index=True)

    # -------------------------------------------------------------
    # 9) Save bootstrap tables
    # -------------------------------------------------------------
    log("Saving bootstrap tables...")
    df_summary = save_bootstrap_outputs(df_boot)

    log(f"Saved bootstrap table:   {BOOT_TABLE_CSV}")
    log(f"Saved bootstrap summary: {BOOT_SUMMARY_CSV}")
    log(f"Bootstrap rows: {len(df_boot)}")
    log(f"\n{df_summary.head()}")

    # -------------------------------------------------------------
    # 10) Plot bootstrap distributions
    # -------------------------------------------------------------
    log("Saving bootstrap boxplots...")
    plot_bootstrap_boxplots(df_boot, pred_cf_true, pred_f_true)

    log("Done.")
    log(f"Uniform Zarr CF: {OUT_CF_ZARR}")
    log(f"Uniform Zarr F:  {OUT_F_ZARR}")
    log(f"Uniform cube CF: {OUT_CF_CUBE_NPY}")
    log(f"Uniform cube F:  {OUT_F_CUBE_NPY}")
    log(f"Prediction CSV:  {FITTED_PARAMS_CSV}")
    log(f"Bootstrap CSV:   {BOOT_TABLE_CSV}")
    log(f"Bootstrap plots: {BOOT_PLOT_DIR}")


if __name__ == "__main__":
    main()