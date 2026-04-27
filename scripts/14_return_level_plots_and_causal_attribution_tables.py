# -*- coding: utf-8 -*-
"""
Create return-level plots and causal attribution tables for cluster 3.
"""
# -*- coding: utf-8 -*-
"""
Create return-level plots and causal attribution tables for cluster 3.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import xarray as xr


# =============================================================================
# Paths and configuration
# =============================================================================

RETURN_LEVEL_DIR = Path(r"C:/Project1/MRI/results/return_levels/cluster3")
PLOT_DIR = Path(r"C:/Project1/MRI/results/plots")

PLOT_DIR.mkdir(parents=True, exist_ok=True)
RETURN_LEVEL_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "CF GMST anomalies = 0°C": RETURN_LEVEL_DIR / "empirical_return_levels_CF_gmst0p0_cluster3_ndraw1000.nc",
    "F GMST anomalies = +1°C": RETURN_LEVEL_DIR / "empirical_return_levels_F_gmst1p0_cluster3_ndraw1000.nc",
    "F GMST anomalies = +2°C": RETURN_LEVEL_DIR / "empirical_return_levels_F_gmst2p0_cluster3_ndraw1000.nc",
    "F GMST anomalies = +3°C": RETURN_LEVEL_DIR / "empirical_return_levels_F_gmst3p0_cluster3_ndraw1000.nc",
}

COLORS = {
    "CF GMST anomalies = 0°C": "#0072B2",
    "F GMST anomalies = +1°C": "#E69F00",
    "F GMST anomalies = +2°C": "#D55E00",
    "F GMST anomalies = +3°C": "#CC79A7",
}

SCENARIO_NAMES = [
    "CF GMST anomalies = 0°C",
    "F GMST anomalies = +1°C",
    "F GMST anomalies = +2°C",
    "F GMST anomalies = +3°C",
]

Z_SUBSET_D = [4, 6, 8]
Z_SUBSET_I = [10, 12, 14]

RP_MAX_PLOT = 1000
CI_LEVEL_LOW = 2.5
CI_LEVEL_HIGH = 97.5
DIGITS = 3

INTENSITY_Z_MIN_PLOT = 8.0


# =============================================================================
# IO helpers
# =============================================================================

def load_datasets(file_dict):
    """Open and fully load all datasets into memory."""
    datasets = {}
    for label, path in file_dict.items():
        ds = xr.open_dataset(path).load()
        datasets[label] = ds
    return datasets


def close_datasets(datasets):
    """Close all opened xarray datasets."""
    for ds in datasets.values():
        ds.close()


# =============================================================================
# Return-level computation
# =============================================================================

def compute_return_level_curve(
    ds,
    p_var="p_I",
    z_var="z_I",
    rp_max_plot=100,
):
    """
    Compute median and 90% interval return-level curve from empirical exceedance
    probabilities stored as (draw_idx, z_var), without monotonicity enforcement.

    Estimand:
        for each draw, construct z(rp),
        then summarize across draws.

    Notes
    -----
    - No monotone correction is applied to p(z), rp(z), or the final summaries.
    - For interpolation only, points are sorted by return period.
    - Exact duplicate rp values are removed after sorting so np.interp can run.
    """
    p_all = np.asarray(ds[p_var].values, dtype=float)   # (n_draw, n_z)
    z_all = np.asarray(ds[z_var].values, dtype=float)   # (n_z,)

    if p_all.ndim != 2:
        raise ValueError(f"{p_var} must be 2D, got shape {p_all.shape}")
    if p_all.shape[1] != z_all.size:
        raise ValueError(
            f"Mismatch: {p_var}.shape={p_all.shape}, but len({z_var})={z_all.size}"
        )

    curves = []

    for i in range(p_all.shape[0]):
        p = p_all[i].copy()

        mask = np.isfinite(p) & np.isfinite(z_all) & (p > 0) & (p <= 1)
        if mask.sum() < 2:
            continue

        z = z_all[mask]
        p = p[mask]

        # Start from increasing z order
        order_z = np.argsort(z)
        z = z[order_z]
        p = p[order_z]
        
        # Enforce non-increasing exceedance probability with threshold
        p = np.minimum.accumulate(p)

        # Raw return periods, no monotonicity enforcement
        rp = 1.0 / p

        # Sort by return period for interpolation
        order_rp = np.argsort(rp)
        rp = rp[order_rp]
        z = z[order_rp]

        # Remove exact duplicate rp values so np.interp gets a strictly increasing x
        keep = np.concatenate(([True], np.diff(rp) > 0))
        rp = rp[keep]
        z = z[keep]

        if rp.size < 2:
            continue

        curves.append((rp, z))

    if not curves:
        raise ValueError(f"No valid curves could be computed for {p_var} / {z_var}.")

    rp_min = min(rp.min() for rp, _ in curves)
    rp_max_data = max(rp.max() for rp, _ in curves)
    rp_max = min(rp_max_plot, rp_max_data)

    if rp_min >= rp_max:
        raise ValueError(
            f"Invalid return-period range: rp_min={rp_min}, rp_max={rp_max}"
        )

    rp_grid = np.logspace(np.log10(rp_min), np.log10(rp_max), 200)
    z_interp = np.full((len(curves), rp_grid.size), np.nan, dtype=float)

    for j, (rp, z) in enumerate(curves):
        valid = (rp_grid >= rp.min()) & (rp_grid <= rp.max())
        z_interp[j, valid] = np.interp(rp_grid[valid], rp, z)

    z_med = np.nanmedian(z_interp, axis=0)
    z_low = np.nanpercentile(z_interp, 2.5, axis=0)
    z_high = np.nanpercentile(z_interp, 97.5, axis=0)
    
    # z_med = np.maximum.accumulate(z_med)
    # z_low = np.maximum.accumulate(z_low)
    # z_high = np.maximum.accumulate(z_high)


    return rp_grid, z_med, z_low, z_high


def duration_monotonicity_report(ds, p_var="p_D", z_var="z_D"):
    """
    Diagnostic for raw duration curves:
    reports how often p(z) is non-monotone before any correction.
    """
    p_all = np.asarray(ds[p_var].values, dtype=float)
    z_all = np.asarray(ds[z_var].values, dtype=float)

    n_draw = p_all.shape[0]
    n_nonmonotone = 0
    total_upward_steps = 0

    for i in range(n_draw):
        p = p_all[i]
        mask = np.isfinite(p) & np.isfinite(z_all) & (p > 0) & (p <= 1)
        if mask.sum() < 2:
            continue

        z = z_all[mask]
        p = p[mask]

        order = np.argsort(z)
        p = p[order]

        upward = np.diff(p) > 0
        total_upward_steps += int(np.sum(upward))
        if np.any(upward):
            n_nonmonotone += 1

    return {
        "n_draw": n_draw,
        "n_nonmonotone_draw": n_nonmonotone,
        "fraction_nonmonotone_draw": n_nonmonotone / n_draw if n_draw else np.nan,
        "total_upward_steps": total_upward_steps,
    }


# =============================================================================
# Plotting
# =============================================================================

def format_log_xaxis(ax, rp_max_plot):
    """Journal-style log x-axis with readable major and minor ticks."""
    ax.set_xscale("log")
    ax.set_xlim(1, rp_max_plot)

    major_ticks = [1, 2, 5, 10, 20, 50, 100,200,500,1000]
    ax.set_xticks([t for t in major_ticks if t <= rp_max_plot])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())

    ax.xaxis.set_minor_locator(
        mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1)
    )
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    ax.tick_params(axis="x", which="major", length=6, width=1)
    ax.tick_params(axis="x", which="minor", length=3, width=0.8)


def make_return_level_plot(
    datasets,
    p_var,
    z_var,
    ylabel,
    output_pdf,
    rp_max_plot=100,
    z_min_plot=None,
):
    """
    Create and save a return-level plot.

    - intensity: smooth line + ribbon
    - duration: step curve + step ribbon
    """
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    is_duration = (p_var == "p_D") or (z_var == "z_D")

    for label in SCENARIO_NAMES:
        ds = datasets[label]
        color = COLORS[label]

        rp, z_med, z_low, z_high = compute_return_level_curve(
            ds=ds,
            p_var=p_var,
            z_var=z_var,
            rp_max_plot=rp_max_plot,
        )

        if z_min_plot is not None:
            mask = z_med >= z_min_plot
            if mask.sum() < 2:
                continue
            rp = rp[mask]
            z_med = z_med[mask]
            z_low = z_low[mask]
            z_high = z_high[mask]

        if is_duration:
            ax.plot(rp, z_med, color=color, lw=2.2, label=label)
            # ax.step(rp, z_med, where="post", color=color, lw=2.2, label=label)
            ax.fill_between(
                rp, z_low, z_high,
                # step="post",
                color=color,
                alpha=0.18,
                linewidth=0,
            )
        else:
            ax.plot(rp, z_med, color=color, lw=2.2, label=label)
            ax.fill_between(
                rp, z_low, z_high,
                color=color,
                alpha=0.18,
                linewidth=0,
            )

    format_log_xaxis(ax, rp_max_plot=rp_max_plot)
    ax.set_xlabel("Return period (year)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Metric computation
# =============================================================================

def compute_metrics_per_draw(p0, p1):
    """
    Compute PN, PS, PNS, AR draw-by-draw.
    """
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        pn = np.maximum(1.0 - p0 / p1, 0.0)
        ps = np.maximum(1.0 - (1.0 - p0) / (1.0 - p1), 0.0)
        pns = np.maximum(p1 - p0, 0.0)
        ar = (p0 - p1) / p1

    pn[~np.isfinite(pn)] = np.nan
    ps[~np.isfinite(ps)] = np.nan
    pns[~np.isfinite(pns)] = np.nan
    ar[~np.isfinite(ar)] = np.nan

    return {"PN": pn, "PS": ps, "PNS": pns, "AR": ar}


def summarize(x, low=2.5, high=97.5):
    """Median and credible interval."""
    x = np.asarray(x, dtype=float)
    return np.nanmedian(x), np.nanpercentile(x, low), np.nanpercentile(x, high)


def fmt_summary(x, digits=3, low=2.5, high=97.5):
    """Format as median [low, high]."""
    med, lo, hi = summarize(x, low=low, high=high)
    if np.isnan(med):
        return "nan"
    return f"{med:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def get_probs_at_z(ds, z_values, p_var="p_I", z_var="z_I", tol=1e-6):
    """
    Select probabilities at existing z values, without interpolation.
    Matches float coordinates using a tolerance.
    """
    z_available = np.asarray(ds[z_var].values, dtype=float)
    matched_coords = []

    for z in z_values:
        idx = np.where(np.isclose(z_available, float(z), atol=tol, rtol=0))[0]
        if len(idx) == 0:
            raise ValueError(
                f"Requested {z_var}={z} not found in dataset within tolerance {tol}.\n"
                f"Available values are: {z_available}"
            )
        matched_coords.append(z_available[idx[0]])

    out = ds[p_var].sel({z_var: matched_coords})
    out = out.rename({z_var: "z_target"})
    out = out.assign_coords(z_target=z_values)
    return out


def build_metric_table(ds_cf, scenario_datasets, z_values, p_var="p_I", z_var="z_I", digits=3):
    """
    Build table of p0, p1, PN, PS, PNS, AR for selected z values.
    Metrics are computed draw-by-draw, then summarized.
    """
    p0_da = get_probs_at_z(ds_cf, z_values, p_var=p_var, z_var=z_var)

    rows = []

    for scenario_name, ds_f in scenario_datasets.items():
        p1_da = get_probs_at_z(ds_f, z_values, p_var=p_var, z_var=z_var)

        for z in z_values:
            p0 = p0_da.sel(z_target=z).values
            p1 = p1_da.sel(z_target=z).values

            metrics = compute_metrics_per_draw(p0, p1)

            rows.append({
                "scenario": scenario_name,
                "z": float(z),
                "p0": fmt_summary(p0, digits=digits, low=CI_LEVEL_LOW, high=CI_LEVEL_HIGH),
                "p1": fmt_summary(p1, digits=digits, low=CI_LEVEL_LOW, high=CI_LEVEL_HIGH),
                "PN": fmt_summary(metrics["PN"], digits=digits, low=CI_LEVEL_LOW, high=CI_LEVEL_HIGH),
                "PS": fmt_summary(metrics["PS"], digits=digits, low=CI_LEVEL_LOW, high=CI_LEVEL_HIGH),
                "PNS": fmt_summary(metrics["PNS"], digits=digits, low=CI_LEVEL_LOW, high=CI_LEVEL_HIGH),
                "AR": fmt_summary(metrics["AR"], digits=digits, low=CI_LEVEL_LOW, high=CI_LEVEL_HIGH),
            })

    return pd.DataFrame(rows)


def save_table_outputs(df, stem, output_dir):
    """
    Save table in CSV and Markdown formats.
    """
    csv_path = output_dir / f"{stem}.csv"
    md_path = output_dir / f"{stem}.md"

    df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))

    return csv_path, md_path


# =============================================================================
# Main
# =============================================================================

def main():
    datasets = load_datasets(FILES)

    try:
        print("\nDuration raw non-monotonicity diagnostics:")
        for label in SCENARIO_NAMES:
            rep = duration_monotonicity_report(datasets[label], p_var="p_D", z_var="z_D")
            print(
                f"  - {label}: "
                f"{rep['n_nonmonotone_draw']}/{rep['n_draw']} non-monotone draws "
                f"({rep['fraction_nonmonotone_draw']:.1%}), "
                f"total upward steps = {rep['total_upward_steps']}"
            )

        # --- plots ---
        make_return_level_plot(
            datasets=datasets,
            p_var="p_I",
            z_var="z_I",
            ylabel="Return level (°C anomalies)",
            output_pdf=PLOT_DIR / "cluster3_return_level_intensity.pdf",
            rp_max_plot=RP_MAX_PLOT,
            z_min_plot=INTENSITY_Z_MIN_PLOT,
        )

        make_return_level_plot(
            datasets=datasets,
            p_var="p_D",
            z_var="z_D",
            ylabel="Return level (day)",
            output_pdf=PLOT_DIR / "cluster3_return_level_duration.pdf",
            rp_max_plot=RP_MAX_PLOT,
            z_min_plot=None,
        )

        # --- tables ---
        ds_cf = datasets["CF GMST anomalies = 0°C"]
        scenario_datasets = {
            "GMST +1°C": datasets["F GMST anomalies = +1°C"],
            "GMST +2°C": datasets["F GMST anomalies = +2°C"],
            "GMST +3°C": datasets["F GMST anomalies = +3°C"],
        }

        df_D = build_metric_table(
            ds_cf=ds_cf,
            scenario_datasets=scenario_datasets,
            z_values=Z_SUBSET_D,
            p_var="p_D",
            z_var="z_D",
            digits=DIGITS,
        )

        df_I = build_metric_table(
            ds_cf=ds_cf,
            scenario_datasets=scenario_datasets,
            z_values=Z_SUBSET_I,
            p_var="p_I",
            z_var="z_I",
            digits=DIGITS,
        )

        save_table_outputs(df_D, "cluster3_metrics_duration", RETURN_LEVEL_DIR)
        save_table_outputs(df_I, "cluster3_metrics_intensity", RETURN_LEVEL_DIR)

        print("\nSaved files:")
        print(f"  - {PLOT_DIR / 'cluster3_return_level_intensity.pdf'}")
        print(f"  - {PLOT_DIR / 'cluster3_return_level_duration.pdf'}")
        print(f"  - {RETURN_LEVEL_DIR / 'cluster3_metrics_duration.csv'}")
        print(f"  - {RETURN_LEVEL_DIR / 'cluster3_metrics_duration.md'}")
        print(f"  - {RETURN_LEVEL_DIR / 'cluster3_metrics_intensity.csv'}")
        print(f"  - {RETURN_LEVEL_DIR / 'cluster3_metrics_intensity.md'}")

        print("\nDuration table:")
        print(df_D.to_markdown(index=False))

        print("\nIntensity table:")
        print(df_I.to_markdown(index=False))

    finally:
        close_datasets(datasets)


if __name__ == "__main__":
    main()