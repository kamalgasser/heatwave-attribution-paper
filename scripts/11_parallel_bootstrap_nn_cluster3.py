# -*- coding: utf-8 -*-
"""
Script: 11_parallel_bootstrap_nn_cluster3.py

Goal
----
Bootstrap-only script for Cluster 3.

This script:
1) loads the fitted CF/F parameters from:
      results/BayesEstimator/predictions/fitted_params_cluster3_CF_F.csv
2) loads the trained neural network
3) loads the cluster grid
4) runs a parametric bootstrap for CF and F
5) saves all bootstrap estimates
6) saves a bootstrap summary table
7) saves one boxplot per parameter with:
      - one CF boxplot
      - one F boxplot
      - stars at the fitted parameter values

Parallelization
---------------
Bootstrap replicates are parallelized with ProcessPoolExecutor.
Each worker:
- rebuilds the grid,
- loads the NN model,
- simulates one replicate,
- recomputes the summary statistics,
- predicts the parameter vector,
- returns one row.

Notes
-----
- This script assumes the following custom objects already exist and work:
    models.SpatialGridClass.SpatialGrid
    models.Spatialstatistics.SpatialStatistics
    models.utils.process_stats
    models.Zgenerator.DataGenerator

- Because TensorFlow + GPU + multiprocessing can be fragile, the default is:
    USE_GPU = False
  inside the workers.
  This makes the bootstrap robust and parallel on CPU.

- If you want to try GPU inference in each worker, set USE_GPU = True,
  but that is usually less stable and may not be faster.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import xarray as xr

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
MAX_WORKERS = 12
USE_GPU = False

EXT_QS = [0.9, 0.95, 0.99]
BIN_WIDTH = 100
LAG_MAX = 10
MAD_CUTOFF = 1000
MAD_WIDTH = 100
IQR_LAG = 0

PARAM_NAMES = ["delta", "theta", "kappa", "omega", "eta", "lambda", "rho_s", "rho_t"]

TH_MIN = np.array([0.0, 50.0, 1.0, 0.0, 1.0, 0.0, 10.0, 0.1], dtype=float)
TH_MAX = np.array([1.0, 1000.0, 30.0, np.pi, 5.0, 5.0, 400.0, 15.0], dtype=float)

# ---------------------------------------------------------------------
# Input paths
# ---------------------------------------------------------------------
CLUSTER_PATH = Path(r"C:/Project1/MRI/results/clustering/european_station_clusters.nc")
MODEL_PATH = Path(r"C:/Project1/MRI/results/BayesEstimator/model/BayesEstimator_C3_hw_poisson.keras")
FITTED_PARAMS_CSV = Path(r"C:/Project1/MRI/results/BayesEstimator/predictions/fitted_params_cluster3_CF_F.csv")

# ---------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------
BOOT_DIR = Path(r"C:/Project1/MRI/results/BayesEstimator/bootstrap")
BOOT_DIR.mkdir(parents=True, exist_ok=True)

BOOT_PLOT_DIR = Path(r"C:/Project1/MRI/results/plots/plots_neural_bayes_bootstrap/cluster3")
BOOT_PLOT_DIR.mkdir(parents=True, exist_ok=True)

BOOT_TABLE_CSV = BOOT_DIR / "bootstrap_params_cluster3_CF_F.csv"
BOOT_SUMMARY_CSV = BOOT_DIR / "bootstrap_summary_cluster3_CF_F.csv"

# optional chunk/checkpoint outputs
BOOT_CF_CSV = BOOT_DIR / "bootstrap_params_cluster3_CF.csv"
BOOT_F_CSV = BOOT_DIR / "bootstrap_params_cluster3_F.csv"

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path}")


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


def build_grid() -> SpatialGrid:
    cluster_da = xr.open_dataarray(CLUSTER_PATH)
    return SpatialGrid(cluster_da, cluster_id=CLUSTER_ID)


def predict_params(model: tf.keras.Model, X: List[np.ndarray]) -> np.ndarray:
    y_pred = model.predict(X, verbose=0)
    return np.asarray(y_pred).reshape(-1)


# ---------------------------------------------------------------------
# NN input construction
# ---------------------------------------------------------------------
def compute_nn_inputs_from_Ucube(grid: SpatialGrid,
                                 U_cube_latlonT: np.ndarray) -> List[np.ndarray]:
    """
    Build NN inputs exactly in the style of the training pipeline.
    U_cube_latlonT shape: (lat, lon, time)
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

    ext_grid = np.stack(ext_results, axis=-1)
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

    return [
        ext_input[np.newaxis, ...],
        mad_input[np.newaxis, ...],
        spred_input[np.newaxis, ...],
        atdf_input[np.newaxis, ...],
        iqr_input[np.newaxis, ...],
    ]


# ---------------------------------------------------------------------
# Parameter loading
# ---------------------------------------------------------------------
def load_fitted_params() -> Tuple[np.ndarray, np.ndarray]:
    ensure_exists(FITTED_PARAMS_CSV)
    df = pd.read_csv(FITTED_PARAMS_CSV)

    required_cols = {"world", *PARAM_NAMES}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in fitted parameter file: {missing}")

    df_cf = df[df["world"] == "CF"]
    df_f = df[df["world"] == "F"]

    if len(df_cf) != 1 or len(df_f) != 1:
        raise ValueError("Expected exactly one CF row and one F row in fitted_params_cluster3_CF_F.csv")

    pred_cf_true = df_cf[PARAM_NAMES].iloc[0].to_numpy(dtype=float)
    pred_f_true = df_f[PARAM_NAMES].iloc[0].to_numpy(dtype=float)

    return pred_cf_true, pred_f_true


# ---------------------------------------------------------------------
# Bootstrap worker
# ---------------------------------------------------------------------
def world_to_generator_kwargs(true_params: np.ndarray) -> Dict[str, float]:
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


def bootstrap_worker(args: Tuple[str, int, np.ndarray]) -> Dict[str, float]:
    """
    One bootstrap replicate.
    Runs in a separate process.
    """
    world, boot_idx, true_params = args

    if not USE_GPU:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    # local imports/config in worker process
    import tensorflow as tf  # noqa: F401

    grid = build_grid()
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    gen_kwargs = world_to_generator_kwargs(true_params)

    spatial_kwargs_fixed = {
        "anisotropic": True,
        "aniso_ratio": gen_kwargs["aniso_ratio"],
        "aniso_angle": gen_kwargs["aniso_angle"],
        "nonstationary": False,
        "lambda_": None,
    }

    rng_seed = 10_000 + boot_idx if world == "CF" else 20_000 + boot_idx
    rng = np.random.default_rng(rng_seed)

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

    row = {"boot": int(boot_idx), "world": world}
    for j, nm in enumerate(PARAM_NAMES):
        row[f"true_{nm}"] = float(true_params[j])
        row[f"est_{nm}"] = float(est_params[j])

    return row


# ---------------------------------------------------------------------
# Parallel bootstrap
# ---------------------------------------------------------------------
def run_bootstrap_parallel(world: str,
                           true_params: np.ndarray,
                           n_boot: int,
                           max_workers: int) -> pd.DataFrame:
    """
    Parallel parametric bootstrap for one world.
    """
    log(f"Launching parallel bootstrap for {world}: n_boot={n_boot}, max_workers={max_workers}")

    tasks = [(world, b, true_params) for b in range(n_boot)]
    rows = []

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(bootstrap_worker, task): task[1] for task in tasks}

        completed = 0
        for fut in as_completed(futures):
            boot_idx = futures[fut]
            row = fut.result()
            rows.append(row)
            completed += 1

            if completed % 10 == 0 or completed == n_boot:
                log(f"[{world}] completed {completed}/{n_boot} replicates")

    df = pd.DataFrame(rows).sort_values("boot").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------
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


def plot_bootstrap_boxplots(df_boot: pd.DataFrame,
                            pred_cf_true: np.ndarray,
                            pred_f_true: np.ndarray) -> None:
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
    for p in [CLUSTER_PATH, MODEL_PATH, FITTED_PARAMS_CSV]:
        ensure_exists(p)

    log("Loading fitted parameters from observed CF/F data...")
    pred_cf_true, pred_f_true = load_fitted_params()

    log("Loaded fitted parameter vectors:")
    log(f"CF: {pred_cf_true}")
    log(f"F : {pred_f_true}")

    # world-by-world bootstrap
    df_boot_cf = run_bootstrap_parallel(
        world="CF",
        true_params=pred_cf_true,
        n_boot=N_BOOT,
        max_workers=MAX_WORKERS,
    )
    df_boot_cf.to_csv(BOOT_CF_CSV, index=False)
    log(f"Saved CF bootstrap rows to {BOOT_CF_CSV}")

    df_boot_f = run_bootstrap_parallel(
        world="F",
        true_params=pred_f_true,
        n_boot=N_BOOT,
        max_workers=MAX_WORKERS,
    )
    df_boot_f.to_csv(BOOT_F_CSV, index=False)
    log(f"Saved F bootstrap rows to {BOOT_F_CSV}")

    df_boot = pd.concat([df_boot_cf, df_boot_f], axis=0, ignore_index=True)

    log("Saving combined bootstrap outputs...")
    df_summary = save_bootstrap_outputs(df_boot)

    log(f"Saved bootstrap table:   {BOOT_TABLE_CSV}")
    log(f"Saved bootstrap summary: {BOOT_SUMMARY_CSV}")
    log(f"Bootstrap rows: {len(df_boot)}")
    log(f"\n{df_summary.head()}")

    log("Saving bootstrap boxplots...")
    plot_bootstrap_boxplots(df_boot, pred_cf_true, pred_f_true)

    log("Done.")
    log(f"Bootstrap CSV (CF): {BOOT_CF_CSV}")
    log(f"Bootstrap CSV (F):  {BOOT_F_CSV}")
    log(f"Bootstrap CSV all:  {BOOT_TABLE_CSV}")
    log(f"Bootstrap plots:    {BOOT_PLOT_DIR}")


if __name__ == "__main__":
    main()