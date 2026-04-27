# -*- coding: utf-8 -*-
"""
06_fit_spatial_gev_cluster3.py
Fit Spatial Bayesian GEV (PyMC) for cluster 3 and save posterior + plots.
Run in: pymc_env

Inputs:
- results/gev/inputs/bayesian_GEV_input_cluster3_CF.pkl
- results/gev/inputs/bayesian_GEV_input_cluster3_F.pkl

Outputs:
- results/gev/posterior/spatial_gev_cluster3_CF.nc
- results/gev/posterior/spatial_gev_cluster3_F.nc
- results/gev/plots/*.pdf
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pickle
import numpy as np
import matplotlib.pyplot as plt
import arviz as az

from config import RESULTS
from models.bayesian_GEV_OOP import SpatialGEVModel



# -----------------------
# Settings
# -----------------------
CLUSTER_ID = 3
DRAWS = 1000
TUNE = 1000
CHAINS = 4
GMST_MAX = 4.0

# Retry logic
MAX_RETRIES = 8
SEED_START_CF = 49
SEED_START_F = 50
SEED_STEP = 17  # change seed deterministically each retry


# -----------------------
# Helpers
# -----------------------
def rescale_gmst_inplace(CF_data, F_data, gmst_max=GMST_MAX):
    gmst_cf = np.asarray(CF_data["gmst"], dtype=float)
    gmst_f  = np.asarray(F_data["gmst"], dtype=float)

    min_gmst = float(min(gmst_cf.min(), gmst_f.min()))
    max_gmst = float(gmst_max)

    CF_data["gmst"] = (gmst_cf - min_gmst) / (max_gmst - min_gmst)
    F_data["gmst"]  = (gmst_f  - min_gmst) / (max_gmst - min_gmst)

    return min_gmst, max_gmst


def fit_with_retries(data_dict, tag, seed_start):
    """
    Fit the SpatialGEVModel with automatic retries if sampling/initialization fails.
    Returns: (model, used_seed)
    """
    last_err = None

    for attempt in range(MAX_RETRIES):
        seed = int(seed_start + attempt * SEED_STEP)
        print(f"\n[{tag}] Fit attempt {attempt+1}/{MAX_RETRIES} with random_seed={seed}")

        try:
            model = SpatialGEVModel(data_dict)
            model.build_model()

            # Fit may fail due to bad init / divergences / numerical issues
            model.fit(draws=DRAWS, tune=TUNE, chains=CHAINS, random_seed=seed)

            print(f"[{tag}] ✅ Fit succeeded with random_seed={seed}")
            return model, seed

        except Exception as e:
            last_err = e
            print(f"[{tag}] ❌ Fit failed with random_seed={seed}")
            print(f"[{tag}] Error: {repr(e)}")
            print(f"[{tag}] Retrying with a new seed...")

    # If all retries fail
    raise RuntimeError(f"[{tag}] All retries failed. Last error was: {repr(last_err)}")


def save_trace_and_ppc(model, tag, out_plots):
    # Trace plot (your method)
    model.plot_trace(var_names=[
        "mu0_global","mu1_global",
        "sig0_global","sig1_global",
        "xi_global",
        "s_mu0","s_mu1",
        "s_sig0","s_sig1","s_xi"
    ])
    trace_pdf = out_plots / f"trace_plot_GEV_{tag}.pdf"
    plt.savefig(trace_pdf, bbox_inches="tight")
    plt.close()
    print(f"[{tag}] Saved:", trace_pdf)

    # QQ/PPC plot (your method)
    model.plot_qq_ppc()
    qq_pdf = out_plots / f"qq_ppc_GEV_{tag}.pdf"
    plt.savefig(qq_pdf, bbox_inches="tight")
    plt.close()
    print(f"[{tag}] Saved:", qq_pdf)


def save_forest_plots(trace, tag, out_plots):
    """
    Forest plots per spatial parameter. We try each var_name and skip if missing.
    """
    per_param = ["mu0_s", "mu1_s", "sig0_s", "sig1_s", "xi_s"]

    for v in per_param:
        try:
            az.plot_forest(
                trace,
                var_names=[v],
                combined=True,
                hdi_prob=0.95,
                figsize=(12, 10),
            )
            plt.title(f"Posterior distributions of {v} by cell ({tag})")
            out_pdf = out_plots / f"forest_{v}_{tag}.pdf"
            plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
            plt.close()
            print(f"[{tag}] Saved:", out_pdf)
        except Exception as e:
            print(f"[{tag}] Skipping forest for {v}: {repr(e)}")


def main():
    # Output folders
    out_post = RESULTS["gev"] / "posterior"
    out_plots = RESULTS["gev"] / "plots"
    out_post.mkdir(parents=True, exist_ok=True)
    out_plots.mkdir(parents=True, exist_ok=True)

    # Input files
    in_cf = RESULTS["gev"] / "inputs" / f"bayesian_GEV_input_cluster{CLUSTER_ID}_CF.pkl"
    in_f  = RESULTS["gev"] / "inputs" / f"bayesian_GEV_input_cluster{CLUSTER_ID}_F.pkl"

    print("Loading prepared GEV inputs...")
    with open(in_cf, "rb") as f:
        CF_data = pickle.load(f)
    with open(in_f, "rb") as f:
        F_data = pickle.load(f)

    print("Rescaling GMST (shared min, fixed max)...")
    gmst_min, gmst_max = rescale_gmst_inplace(CF_data, F_data, gmst_max=GMST_MAX)
    print(f"GMST scaling used: min={gmst_min:.4f}, max={gmst_max:.4f}")

    # ---- Fit CF ----
    model_CF, seed_cf = fit_with_retries(CF_data, tag="CF", seed_start=SEED_START_CF)
    out_cf_nc = out_post / f"spatial_gev_cluster{CLUSTER_ID}_CF.nc"
    if out_cf_nc.exists():
        out_cf_nc.unlink()
    model_CF.save_results(str(out_cf_nc))
    print("[CF] Saved posterior:", out_cf_nc)

    save_trace_and_ppc(model_CF, tag="CF", out_plots=out_plots)
    save_forest_plots(model_CF.trace, tag="CF", out_plots=out_plots)

    # ---- Fit F ----
    model_F, seed_f = fit_with_retries(F_data, tag="F", seed_start=SEED_START_F)
    out_f_nc = out_post / f"spatial_gev_cluster{CLUSTER_ID}_F.nc"
    if out_f_nc.exists():
        out_f_nc.unlink()
    model_F.save_results(str(out_f_nc))
    print("[F] Saved posterior:", out_f_nc)

    save_trace_and_ppc(model_F, tag="F", out_plots=out_plots)
    save_forest_plots(model_F.trace, tag="F", out_plots=out_plots)

    # Run info for reproducibility
    runinfo = out_plots / f"runinfo_GEV_cluster{CLUSTER_ID}.txt"
    runinfo.write_text(
        f"cluster_id={CLUSTER_ID}\n"
        f"draws={DRAWS}\n"
        f"tune={TUNE}\n"
        f"chains={CHAINS}\n"
        f"gmst_min={gmst_min}\n"
        f"gmst_max={gmst_max}\n"
        f"seed_used_CF={seed_cf}\n"
        f"seed_used_F={seed_f}\n"
        f"max_retries={MAX_RETRIES}\n"
        f"seed_step={SEED_STEP}\n"
    )
    print("Saved runinfo:", runinfo)

    print("\nAll done.")


if __name__ == "__main__":
    main()
