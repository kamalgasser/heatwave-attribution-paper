# -*- coding: utf-8 -*-
"""
07_plot_gev_caterpillars.py

Create clean matplotlib caterpillar plots for station-level posterior parameters
(mu0_s, mu1_s, sig0_s, sig1_s, xi_s) for both worlds (F and CF), Cluster 3.

Run in: pymc_env
Outputs: C:/Project1/MRI/results/gev/plots/*.pdf
"""

import numpy as np
import arviz as az
import matplotlib.pyplot as plt
from pathlib import Path


# =======================
# SETTINGS
# =======================
CLUSTER_ID = 3
HDI_PROB = 0.95

WORLDS = {
    "F":  r"C:/Project1/MRI/results/gev/posterior/spatial_gev_cluster3_F.nc",
    "CF": r"C:/Project1/MRI/results/gev/posterior/spatial_gev_cluster3_CF.nc",
}

PARAMS = ["mu0_s", "mu1_s", "sig0_s", "sig1_s", "xi_s"]

PRETTY = {
    "mu0_s":  r"$\mu_0\;[^\circ\mathrm{C}]$",
    "mu1_s":  r"$\mu_1$",
    "sig0_s": r"$\sigma_0$",
    "sig1_s": r"$\sigma_1\;[^\circ\mathrm{C}^{-1}]$",
    "xi_s":   r"$\xi$",
}

OUT_DIR = Path(r"C:/Project1/MRI/results/gev/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =======================
# Caterpillar plot
# =======================
def caterpillar_plot(idata, var, world_tag, out_pdf, hdi_prob=0.95):
    """
    Matplotlib caterpillar plot:
      - stations ordered by posterior mean
      - no station index labels
      - y-axis label is 'Station'
      - title uses Greek symbols
    """

    if var not in idata.posterior:
        raise KeyError(
            f"{var} not found in posterior. Available: {list(idata.posterior.data_vars)}"
        )

    da = idata.posterior[var]  # dims: chain, draw, station

    # stack chain+draw -> sample
    samples = da.stack(sample=("chain", "draw")).values

    # ensure shape (sample, station)
    if samples.shape[0] == da.sizes["station"]:
        samples = samples.T

    n_station = samples.shape[1]

    # posterior mean
    mean = samples.mean(axis=0)

    # HDI per station
    hdi = np.asarray(az.hdi(samples, hdi_prob=hdi_prob))
    if hdi.shape[0] == 2:
        hdi = hdi.T

    lo = hdi[:, 0]
    hi = hdi[:, 1]


    # keep original station order (NO sorting)
    mean_o = mean
    lo_o = lo
    hi_o = hi
    
    y = np.arange(n_station)


    # figure size: scales with number of stations
    fig_h = max(6, 0.08 * n_station + 2)
    fig, ax = plt.subplots(figsize=(10, fig_h))

    ax.hlines(y, lo_o, hi_o, color="black", linewidth=1.1)
    ax.plot(mean_o, y, "o", color="tab:blue", markersize=3)

    ax.set_yticks([])          # no station labels
    ax.invert_yaxis()

    ax.set_xlabel(
        f"{PRETTY[var]} (posterior mean with {int(hdi_prob*100)}% credible interval)",
        fontsize=11,
    )
    ax.set_ylabel("Grid cell", fontsize=11)

    ax.set_title(
        rf"Grid cell posterior for {PRETTY[var]} (Cluster {CLUSTER_ID}, {world_tag})",
        fontsize=14,
        pad=18,
    )

    ax.grid(True, axis="x", alpha=0.3)
    ax.tick_params(axis="x", labelsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()

    print("Saved:", out_pdf)


def main():
    for world_tag, path in WORLDS.items():
        print(f"\nLoading posterior for {world_tag}: {path}")
        idata = az.from_netcdf(path)

        for var in PARAMS:
            out_pdf = OUT_DIR / f"caterpillar_{var}_cluster{CLUSTER_ID}_{world_tag}.pdf"
            caterpillar_plot(
                idata=idata,
                var=var,
                world_tag=world_tag,
                out_pdf=out_pdf,
                hdi_prob=HDI_PROB,
            )

    print("\nAll caterpillar plots saved in:", OUT_DIR)


if __name__ == "__main__":
    main()
