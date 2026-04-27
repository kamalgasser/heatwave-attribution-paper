# -*- coding: utf-8 -*-
"""
Cluster-ready version of 13_parallel_empirical_return_levels_cluster3_cluster.py
"""

from __future__ import annotations

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import sys
import pickle

import numpy as np
import pandas as pd
import xarray as xr

# ---------------------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------------------
def parse_args() -> dict:
    parser = argparse.ArgumentParser(description="Run aligned uncertainty propagation on cluster.")
    parser.add_argument("--project-root", type=str, required=True,
                        help="Root path of the MRI project on the cluster")
    parser.add_argument("--world", type=str, required=True, choices=["F", "CF"],
                        help="World: F or CF")
    parser.add_argument("--n-draw", type=int, required=True,
                        help="Number of aligned draws to run")
    parser.add_argument("--gmst-raw", type=float, required=True,
                        help="GMST raw value")
    parser.add_argument("--cluster-id", type=int, required=True,
                        help="Cluster ID")
    parser.add_argument("--max-workers", type=int, default=4,
                        help="Number of worker processes")
    args = parser.parse_args()

    if args.n_draw <= 0:
        raise ValueError("--n-draw must be > 0")

    return {
        "PROJECT_ROOT": args.project_root,
        "WORLD": args.world,
        "n_DRAW": args.n_draw,
        "GMST_RAW": args.gmst_raw,
        "CLUSTER_ID": args.cluster_id,
        "MAX_WORKERS": args.max_workers,
    }


# ---------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------
N_CHUNKS = 10
NYEARS_PER_CHUNK = 1000
BURNIN = 300
YEAR_LENGTH = 92
AREA_THRESHOLD_KM2 = 40000.0

Z_I_GRID = np.arange(3.0, 20.0 + 1e-9, 0.2)
Z_D_GRID = np.arange(3, 30)

PARAM_NAMES = ["delta", "theta", "kappa", "omega", "eta", "lambda", "rho_s", "rho_t"]

STATIC = {}


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def gmst_to_scaled(gmst_raw: float, gmst_min: float, gmst_max: float) -> float:
    return (gmst_raw - gmst_min) / (gmst_max - gmst_min)


def build_constant_X_time(n_time: int, gmst_scaled: float) -> np.ndarray:
    return np.column_stack([
        np.ones(n_time, dtype=float),
        np.full(n_time, gmst_scaled, dtype=float),
    ])


def extract_gev_draw_xr(ds: xr.Dataset, var_name: str, draw_idx: int) -> np.ndarray:
    da = ds[var_name]

    if "chain" not in da.dims or "draw" not in da.dims:
        raise ValueError(f"{var_name} must have 'chain' and 'draw' dims. Got {da.dims}")

    da = da.stack(sample=("chain", "draw")).transpose(..., "sample")
    n_samp = da.sizes["sample"]

    if draw_idx >= n_samp:
        raise IndexError(f"DRAW_IDX={draw_idx} but only {n_samp} posterior samples for {var_name}")

    return np.asarray(da.isel(sample=draw_idx).values)


def extract_bsqr_draw(post_bsqr: xr.Dataset, draw_idx: int) -> np.ndarray:
    delta_keep = np.asarray(post_bsqr["delta_keep"].values)

    if delta_keep.ndim != 3:
        raise ValueError(f"Expected delta_keep to have 3 dims, got shape {delta_keep.shape}")

    n_site, npk, n_draw = delta_keep.shape
    if draw_idx >= n_draw:
        raise IndexError(f"DRAW_IDX={draw_idx} but only {n_draw} BSQR posterior draws")

    return delta_keep[:, :, draw_idx]


def extract_bootstrap_row(df_boot: pd.DataFrame, world: str, draw_idx: int) -> pd.Series:
    dfw = df_boot[df_boot["world"] == world].sort_values("boot").reset_index(drop=True)
    if draw_idx >= len(dfw):
        raise IndexError(f"DRAW_IDX={draw_idx} but only {len(dfw)} bootstrap rows for world={world}")
    return dfw.iloc[draw_idx]


# ---------------------------------------------------------------------
# STATIC LOAD
# ---------------------------------------------------------------------
def init_static_objects(config: dict) -> dict:
    project_root = Path(config["PROJECT_ROOT"])
    world = config["WORLD"]
    cluster_id = config["CLUSTER_ID"]

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from models.SpatialGridClass import SpatialGrid
    from models.Zgenerator import DataGenerator
    from models.backtransform import uniform_cube_to_real_cube
    from models.regional_return_levels import compute_regional_return_levels

    cluster_path = project_root / "results" / "clustering" / "european_station_clusters.nc"
    t95_path = project_root / "cache" / "threshold" / "T95_CF_c3.npy"
    boot_table = project_root / "results" / "BayesEstimator" / "bootstrap" / "bootstrap_params_cluster3_CF_F.csv"
    gev_post_path = project_root / "results" / "gev" / "posterior" / f"spatial_gev_cluster3_{world}.nc"
    bsqr_post_path = project_root / "results" / "bsqr" / f"BSQR_posterior_{world}_c3.nc"
    bsqr_input_path = project_root / "results" / "bsqr" / "bsqr_input_cluster3.nc"
    area_grid_path = project_root / "cache" / "geometry" / "area_grid_land_clustered.nc"

    for p in [cluster_path, t95_path, boot_table, gev_post_path, bsqr_post_path, bsqr_input_path, area_grid_path]:
        ensure_exists(p)

    cluster_da = xr.open_dataarray(cluster_path)
    full_mask_c3 = cluster_da.values == cluster_id

    grid = SpatialGrid(cluster_da, cluster_id=cluster_id)
    membership_mask = grid.membership_mask

    t95_c3 = np.load(t95_path)
    t95_flat = t95_c3.reshape(-1)[membership_mask.ravel()]
    if np.any(~np.isfinite(t95_flat)):
        raise ValueError("Some active threshold values are missing in T95_flat")

    area_grid = xr.open_dataarray(area_grid_path)
    A_c3 = area_grid.isel(gridcell=full_mask_c3).values

    n_lat, n_lon = membership_mask.shape
    A_2d = np.full((n_lat, n_lon), np.nan, dtype=float)
    A_2d.ravel()[membership_mask.ravel()] = A_c3
    A_2d = A_2d / 1e6
    A_2d = np.where(membership_mask, A_2d, 0.0)

    ds_bsqr_input = xr.open_dataset(bsqr_input_path)
    gmst_min = float(ds_bsqr_input.attrs["gmst_min"])
    gmst_max = float(ds_bsqr_input.attrs["gmst_max"])

    df_boot = pd.read_csv(boot_table)

    ds_gev = xr.open_dataset(gev_post_path, group="posterior", engine="netcdf4")
    post_bsqr = xr.open_dataset(bsqr_post_path, engine="scipy")

    return {
        "SpatialGrid": SpatialGrid,
        "DataGenerator": DataGenerator,
        "uniform_cube_to_real_cube": uniform_cube_to_real_cube,
        "compute_regional_return_levels": compute_regional_return_levels,
        "cluster_da": cluster_da,
        "grid": grid,
        "membership_mask": membership_mask,
        "T95_c3": t95_c3,
        "T95_flat": t95_flat,
        "A_2d": A_2d,
        "gmst_min": gmst_min,
        "gmst_max": gmst_max,
        "df_boot": df_boot,
        "ds_gev": ds_gev,
        "post_bsqr": post_bsqr,
    }


def load_static_for_worker(config: dict) -> None:
    global STATIC
    if STATIC:
        return
    STATIC = init_static_objects(config)


# ---------------------------------------------------------------------
# ONE DRAW
# ---------------------------------------------------------------------
def run_one_draw(draw_idx: int, config: dict) -> dict:
    load_static_for_worker(config)

    world = config["WORLD"]
    gmst_raw = config["GMST_RAW"]

    DataGenerator = STATIC["DataGenerator"]
    uniform_cube_to_real_cube = STATIC["uniform_cube_to_real_cube"]
    compute_regional_return_levels = STATIC["compute_regional_return_levels"]

    grid = STATIC["grid"]
    membership_mask = STATIC["membership_mask"]
    T95_c3 = STATIC["T95_c3"]
    T95_flat = STATIC["T95_flat"]
    A_2d = STATIC["A_2d"]
    gmst_min = STATIC["gmst_min"]
    gmst_max = STATIC["gmst_max"]
    df_boot = STATIC["df_boot"]
    ds_gev = STATIC["ds_gev"]
    post_bsqr = STATIC["post_bsqr"]

    boot_row = extract_bootstrap_row(df_boot, world, draw_idx)
    theta_boot = np.array([boot_row[f"est_{p}"] for p in PARAM_NAMES], dtype=float)

    delta = theta_boot[0]
    theta1 = theta_boot[1]
    theta2 = theta_boot[2]
    aniso_angle = theta_boot[3]
    aniso_ratio = theta_boot[4]
    lam_hw = theta_boot[5]
    rho_s_hw = theta_boot[6]
    rho_t_hw = theta_boot[7]

    mu0_s = extract_gev_draw_xr(ds_gev, "mu0_s", draw_idx)
    mu1_s = extract_gev_draw_xr(ds_gev, "mu1_s", draw_idx)
    sig0_s = extract_gev_draw_xr(ds_gev, "sig0_s", draw_idx)
    sig1_s = extract_gev_draw_xr(ds_gev, "sig1_s", draw_idx)
    xi_s = extract_gev_draw_xr(ds_gev, "xi_s", draw_idx)

    delta_mean_bsqr = extract_bsqr_draw(post_bsqr, draw_idx)

    gmst_scaled = gmst_to_scaled(gmst_raw, gmst_min=gmst_min, gmst_max=gmst_max)

    spatial_kwargs_fixed = {
        "anisotropic": True,
        "aniso_ratio": float(aniso_ratio),
        "aniso_angle": float(aniso_angle),
        "nonstationary": False,
        "lambda_": None,
    }

    pI_chunks = []
    pD_chunks = []

    for chunk_idx in range(N_CHUNKS):
        rng_seed = (
            10_000_000 + 1000 * draw_idx + chunk_idx
            if world == "CF"
            else 20_000_000 + 1000 * draw_idx + chunk_idx
        )
        rng = np.random.default_rng(rng_seed)

        dg = DataGenerator(
            grid=grid,
            delta=float(delta),
            theta1=float(theta1),
            theta2=float(theta2),
            nu=0.8,
            R_model="poisson_heatwave",
            phi=None,
            burnin=BURNIN,
            Nyears=NYEARS_PER_CHUNK,
            spatial_kwargs=spatial_kwargs_fixed,
            rng=rng,
            lam_hw=float(lam_hw),
            rho_s_hw=float(rho_s_hw),
            rho_t_hw=float(rho_t_hw),
            kernel_s_hw="exponential",
            kernel_t_hw="exponential",
            tmax_hw=None,
        ).generate()

        U_sim = dg.U_cube
        n_time = U_sim.shape[2]
        X_time = build_constant_X_time(n_time=n_time, gmst_scaled=gmst_scaled)

        Y_sim = uniform_cube_to_real_cube(
            U_cube=U_sim,
            membership_mask=membership_mask,
            delta_mean_bsqr=delta_mean_bsqr,
            X_time=X_time,
            method="bsqr_gev",
            T_thresh=T95_flat,
            mu0_s=mu0_s,
            mu1_s=mu1_s,
            sig0_s=sig0_s,
            sig1_s=sig1_s,
            xi_s=xi_s,
            year_length=YEAR_LENGTH,
        )

        results = compute_regional_return_levels(
            Y_sim=Y_sim,
            T95_c3=T95_c3,
            A_2d=A_2d,
            days_per_year=YEAR_LENGTH,
            area_threshold_km2=AREA_THRESHOLD_KM2,
            z_I=Z_I_GRID,
            z_D=Z_D_GRID,
        )

        pI_chunks.append(np.asarray(results["intensity_exceedance_probability"], dtype=float))
        pD_chunks.append(np.asarray(results["duration_exceedance_probability"], dtype=float))

    p_I_avg = np.mean(np.stack(pI_chunks, axis=0), axis=0)
    p_D_avg = np.mean(np.stack(pD_chunks, axis=0), axis=0)

    return {
        "draw_idx": draw_idx,
        "p_I": p_I_avg,
        "p_D": p_D_avg,
        "gmst_scaled": gmst_scaled,
    }


# ---------------------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------------------
def build_output_dataset(results_list: list[dict], config: dict) -> xr.Dataset:
    results_list = sorted(results_list, key=lambda x: x["draw_idx"])

    draw_idx = np.array([r["draw_idx"] for r in results_list], dtype=int)
    p_I = np.stack([r["p_I"] for r in results_list], axis=0)
    p_D = np.stack([r["p_D"] for r in results_list], axis=0)

    gmst_scaled_unique = float(results_list[0]["gmst_scaled"])

    ds_out = xr.Dataset(
        data_vars={
            "p_I": (("draw_idx", "z_I"), p_I),
            "p_D": (("draw_idx", "z_D"), p_D),
        },
        coords={
            "draw_idx": draw_idx,
            "z_I": Z_I_GRID,
            "z_D": Z_D_GRID,
        },
        attrs={
            "world": config["WORLD"],
            "gmst_raw": float(config["GMST_RAW"]),
            "gmst_scaled": float(gmst_scaled_unique),
            "cluster_id": int(config["CLUSTER_ID"]),
            "n_draw": int(config["n_DRAW"]),
            "n_chunks": int(N_CHUNKS),
            "nyears_per_chunk": int(NYEARS_PER_CHUNK),
            "year_length": int(YEAR_LENGTH),
            "area_threshold_km2": float(AREA_THRESHOLD_KM2),
            "notes": "Aligned draws. p_I and p_D are averaged across 10 chunks of 1000 simulated years.",
        },
    )
    return ds_out


def main() -> None:
    config = parse_args()
    project_root = Path(config["PROJECT_ROOT"])

    out_dir = project_root / "results" / "return_levels" / f"cluster{config['CLUSTER_ID']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_nc = out_dir / (
        f"empirical_return_levels_{config['WORLD']}"
        f"_gmst{str(config['GMST_RAW']).replace('.', 'p')}"
        f"_cluster{config['CLUSTER_ID']}"
        f"_ndraw{config['n_DRAW']}.nc"
    )

    out_pkl = out_dir / (
        f"empirical_return_levels_{config['WORLD']}"
        f"_gmst{str(config['GMST_RAW']).replace('.', 'p')}"
        f"_cluster{config['CLUSTER_ID']}"
        f"_ndraw{config['n_DRAW']}.pkl"
    )

    log("Loading static objects for validation...")
    static_preview = init_static_objects(config)

    n_gev = static_preview["ds_gev"].sizes["chain"] * static_preview["ds_gev"].sizes["draw"]
    n_bsqr = static_preview["post_bsqr"]["delta_keep"].shape[2]
    n_boot = len(static_preview["df_boot"][static_preview["df_boot"]["world"] == config["WORLD"]])

    n_max = min(n_gev, n_bsqr, n_boot)
    log(f"Available aligned draws: GEV={n_gev}, BSQR={n_bsqr}, bootstrap={n_boot}, usable={n_max}")

    if config["n_DRAW"] > n_max:
        raise ValueError(f"Requested n_DRAW={config['n_DRAW']} but only {n_max} aligned draws are available.")

    global STATIC
    STATIC = {}

    draw_indices = list(range(config["n_DRAW"]))
    results_list = []

    log(
        f"Starting parallel run: world={config['WORLD']}, "
        f"gmst_raw={config['GMST_RAW']}, cluster={config['CLUSTER_ID']}, "
        f"n_DRAW={config['n_DRAW']}, workers={config['MAX_WORKERS']}"
    )

    with ProcessPoolExecutor(max_workers=config["MAX_WORKERS"]) as ex:
        futures = {ex.submit(run_one_draw, draw_idx, config): draw_idx for draw_idx in draw_indices}

        completed = 0
        for fut in as_completed(futures):
            draw_idx = futures[fut]
            res = fut.result()
            results_list.append(res)
            completed += 1
            log(f"Completed draw {draw_idx} ({completed}/{config['n_DRAW']})")

    ds_out = build_output_dataset(results_list, config)

    log(f"Saving dataset to: {out_nc}")
    ds_out.to_netcdf(out_nc, engine="netcdf4")

    log(f"Saving pickle copy to: {out_pkl}")
    with open(out_pkl, "wb") as f:
        pickle.dump(ds_out, f)

    log("Done.")
    print(ds_out)


if __name__ == "__main__":
    main()