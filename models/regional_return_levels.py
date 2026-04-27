# -*- coding: utf-8 -*-
"""
Reusable regional empirical return-level utilities.

This module contains only reusable functions.
It does NOT contain:
- hard-coded paths
- file loading
- script-level execution blocks
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt


def exceedance_cube(X: np.ndarray, T95: np.ndarray) -> np.ndarray:
    """
    Compute the cellwise exceedance indicator.

    Parameters
    ----------
    X : np.ndarray
        Simulated anomaly cube with shape (I, J, T)

    T95 : np.ndarray
        Threshold field with shape (I, J)

    Returns
    -------
    E : np.ndarray of bool
        Exceedance indicator with shape (I, J, T)
    """
    X = np.asarray(X)
    T95 = np.asarray(T95)

    if X.ndim != 3:
        raise ValueError(f"X must be a 3D array with shape (I, J, T). Got {X.shape}")

    n_lat, n_lon, _ = X.shape

    if T95.shape != (n_lat, n_lon):
        raise ValueError(f"T95 must have shape {(n_lat, n_lon)}. Got {T95.shape}")

    E = X >= T95[:, :, None]
    return E


def heatwave_day_indicator_cube(E: np.ndarray, days_per_year: int = 92) -> np.ndarray:
    """
    Compute the cell-level heatwave-day indicator using the 3-day persistence rule.

    Parameters
    ----------
    E : np.ndarray of bool
        Exceedance indicator with shape (I, J, T)

    days_per_year : int
        Number of days in one seasonal block.

    Returns
    -------
    H : np.ndarray of bool
        Cell-level heatwave indicator with shape (I, J, T)
    """
    E = np.asarray(E)

    if E.ndim != 3:
        raise ValueError(f"E must be a 3D array with shape (I, J, T). Got {E.shape}")

    _, _, n_time = E.shape

    if n_time % days_per_year != 0:
        raise ValueError(
            f"The time dimension T={n_time} must be divisible by days_per_year={days_per_year}."
        )

    n_years = n_time // days_per_year
    H = np.zeros_like(E, dtype=bool)

    for year_index in range(n_years):
        global_start = year_index * days_per_year
        global_end = (year_index + 1) * days_per_year

        E_this_year = E[:, :, global_start:global_end]
        H_this_year = np.zeros_like(E_this_year, dtype=bool)

        H_this_year[:, :, 2:] = (
            E_this_year[:, :, 2:]
            & E_this_year[:, :, 1:-1]
            & E_this_year[:, :, :-2]
        )

        H[:, :, global_start:global_end] = H_this_year

    return H


def daily_affected_area_cube(H: np.ndarray, A_km2: np.ndarray) -> np.ndarray:
    """
    Compute the daily total affected area.

    Parameters
    ----------
    H : np.ndarray of bool
        Cell-level heatwave indicator with shape (I, J, T)

    A_km2 : np.ndarray
        Grid-cell area in km², shape (I, J)

    Returns
    -------
    S : np.ndarray
        Daily affected area, shape (T,)
    """
    H = np.asarray(H)
    A_km2 = np.asarray(A_km2, dtype=float)

    if H.ndim != 3:
        raise ValueError(f"H must be a 3D array with shape (I, J, T). Got {H.shape}")

    n_lat, n_lon, _ = H.shape

    if A_km2.shape != (n_lat, n_lon):
        raise ValueError(f"A_km2 must have shape {(n_lat, n_lon)}. Got {A_km2.shape}")

    area_without_nan = np.where(np.isfinite(A_km2), A_km2, 0.0)
    affected_area_by_cell_and_day = H.astype(float) * area_without_nan[:, :, None]
    daily_total_area = affected_area_by_cell_and_day.sum(axis=(0, 1))

    return daily_total_area


def regional_heatwave_day_indicator(
    S_km2: np.ndarray,
    area_threshold_km2: float = 40000.0,
) -> np.ndarray:
    """
    Convert daily affected area into a 1D regional indicator.

    Parameters
    ----------
    S_km2 : np.ndarray
        Daily affected area, shape (T,)

    area_threshold_km2 : float
        Threshold on daily affected area

    Returns
    -------
    R : np.ndarray of bool
        Regional heatwave day indicator, shape (T,)
    """
    S_km2 = np.asarray(S_km2, dtype=float)

    if S_km2.ndim != 1:
        raise ValueError(f"S_km2 must be a 1D array with shape (T,). Got {S_km2.shape}")

    if not np.all(np.isfinite(S_km2)):
        raise ValueError("S_km2 contains non-finite values.")

    R = S_km2 >= area_threshold_km2
    return R


def extract_regional_episodes(R: np.ndarray, days_per_year: int = 92) -> List[Dict[str, int]]:
    """
    Extract regional heatwave episodes from the 1D boolean series R.

    Parameters
    ----------
    R : np.ndarray of bool
        Regional heatwave-day indicator, shape (T,)

    days_per_year : int
        Number of seasonal days per year

    Returns
    -------
    episodes : list of dict
        Each dict contains:
            - "year"
            - "start_day"
            - "end_day"
            - "duration"
    """
    R = np.asarray(R)

    if R.ndim != 1:
        raise ValueError(f"R must be a 1D array with shape (T,). Got {R.shape}")

    n_time = R.size

    if n_time % days_per_year != 0:
        raise ValueError(
            f"The time dimension T={n_time} must be divisible by days_per_year={days_per_year}."
        )

    n_years = n_time // days_per_year
    episodes: List[Dict[str, int]] = []

    for year_index in range(n_years):
        global_start = year_index * days_per_year
        global_end = (year_index + 1) * days_per_year
        R_this_year = R[global_start:global_end]

        local_day = 0
        while local_day < days_per_year:
            if not R_this_year[local_day]:
                local_day += 1
                continue

            start_day = local_day

            while (local_day + 1 < days_per_year) and R_this_year[local_day + 1]:
                local_day += 1

            end_day = local_day
            duration = end_day - start_day + 1

            episodes.append(
                {
                    "year": year_index,
                    "start_day": start_day,
                    "end_day": end_day,
                    "duration": duration,
                }
            )

            local_day += 1

    return episodes


def compute_episode_max_intensity(
    X: np.ndarray,
    H: np.ndarray,
    episodes: List[Dict[str, int]],
    days_per_year: int = 92,
) -> np.ndarray:
    """
    Compute one maximum intensity value for each regional episode.

    Parameters
    ----------
    X : np.ndarray
        Simulated anomaly cube, shape (I, J, T)

    H : np.ndarray of bool
        Cell-level heatwave indicator, shape (I, J, T)

    episodes : list of dict
        Output of extract_regional_episodes()

    days_per_year : int
        Number of seasonal days per year

    Returns
    -------
    episode_intensity : np.ndarray
        Array of shape (n_episodes,)
    """
    X = np.asarray(X, dtype=float)
    H = np.asarray(H, dtype=bool)

    if X.shape != H.shape:
        raise ValueError(f"X and H must have the same shape. Got X={X.shape}, H={H.shape}")

    if X.ndim != 3:
        raise ValueError(f"X must be a 3D array with shape (I, J, T). Got {X.shape}")

    _, _, n_time = X.shape

    if n_time % days_per_year != 0:
        raise ValueError(
            f"The time dimension T={n_time} must be divisible by days_per_year={days_per_year}."
        )

    n_years = n_time // days_per_year
    episode_intensity = np.full(len(episodes), np.nan, dtype=float)

    for episode_index, episode in enumerate(episodes):
        year_index = int(episode["year"])
        start_day = int(episode["start_day"])
        end_day = int(episode["end_day"])

        if not (0 <= year_index < n_years):
            raise ValueError(f"Episode {episode_index}: invalid year index {year_index}")

        if not (0 <= start_day <= end_day < days_per_year):
            raise ValueError(
                f"Episode {episode_index}: invalid start/end days ({start_day}, {end_day})"
            )

        global_start = year_index * days_per_year + start_day
        global_end = year_index * days_per_year + end_day

        X_window = X[:, :, global_start:global_end + 1]
        H_window = H[:, :, global_start:global_end + 1]

        X_window_only_heatwave_cells = np.where(H_window, X_window, np.nan)
        episode_intensity[episode_index] = np.nanmax(X_window_only_heatwave_cells)

    return episode_intensity


def yearly_exceedance_prob_and_rp_vectors(
    episodes: List[Dict[str, int]],
    episode_Imax: np.ndarray,
    n_years: int,
    z_I: np.ndarray,
    z_D: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute yearly exceedance probabilities and return periods for:
    - intensity thresholds z_I
    - duration thresholds z_D
    """
    episode_Imax = np.asarray(episode_Imax, dtype=float)
    z_I = np.asarray(z_I, dtype=float)
    z_D = np.asarray(z_D)

    n_episodes = len(episodes)

    if episode_Imax.shape != (n_episodes,):
        raise ValueError(
            f"episode_Imax must have shape ({n_episodes},). Got {episode_Imax.shape}"
        )

    episode_year = np.array([ep["year"] for ep in episodes], dtype=int)
    episode_duration = np.array([ep["duration"] for ep in episodes], dtype=int)

    B_I = np.zeros((n_years, len(z_I)), dtype=bool)

    for episode_index in range(n_episodes):
        this_year = episode_year[episode_index]
        this_intensity = episode_Imax[episode_index]

        for threshold_index, intensity_threshold in enumerate(z_I):
            if this_intensity >= intensity_threshold:
                B_I[this_year, threshold_index] = True

    p_I = B_I.mean(axis=0)

    RP_I = np.full(len(z_I), np.inf, dtype=float)
    positive_mask_I = p_I > 0.0
    RP_I[positive_mask_I] = 1.0 / p_I[positive_mask_I]

    B_D = np.zeros((n_years, len(z_D)), dtype=bool)

    for episode_index in range(n_episodes):
        this_year = episode_year[episode_index]
        this_duration = episode_duration[episode_index]

        for threshold_index, duration_threshold in enumerate(z_D):
            if this_duration >= duration_threshold:
                B_D[this_year, threshold_index] = True

    p_D = B_D.mean(axis=0)

    RP_D = np.full(len(z_D), np.inf, dtype=float)
    positive_mask_D = p_D > 0.0
    RP_D[positive_mask_D] = 1.0 / p_D[positive_mask_D]

    return {
        "z_I": z_I,
        "B_I": B_I,
        "p_I": p_I,
        "RP_I": RP_I,
        "z_D": z_D,
        "B_D": B_D,
        "p_D": p_D,
        "RP_D": RP_D,
    }


def compute_regional_return_levels(
    Y_sim: np.ndarray,
    T95_c3: np.ndarray,
    A_2d: np.ndarray,
    *,
    days_per_year: int = 92,
    alpha: float = 0.6,
    z_I: Optional[np.ndarray] = None,
    z_D: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Full workflow from simulated anomaly cube to empirical return levels.

    Parameters
    ----------
    Y_sim : np.ndarray
        Simulated anomaly cube, shape (I, J, T)

    T95_c3 : np.ndarray
        Cellwise threshold, shape (I, J)

    A_2d : np.ndarray
        Grid-cell area in km², shape (I, J)

    days_per_year : int, default=92
        Number of seasonal days per year

    alpha : float, default=0.6
        Fraction of the total domain area required to declare a regional heatwave
        day. For example, alpha=0.6 means at least 60% of the domain area must
        be under heatwave conditions.

    z_I : np.ndarray, optional
        Intensity thresholds. If None, a default grid is used.

    z_D : np.ndarray, optional
        Duration thresholds. If None, a default grid is used.

    Returns
    -------
    results : dict
        Dictionary containing intermediate objects and final outputs
    """
    Y_sim = np.asarray(Y_sim, dtype=float)
    T95_c3 = np.asarray(T95_c3, dtype=float)
    A_2d = np.asarray(A_2d, dtype=float)

    if z_I is None:
        z_I = np.arange(3.0, 14.0 + 1e-9, 0.2)

    if z_D is None:
        z_D = np.arange(3, 15)

    if Y_sim.ndim != 3:
        raise ValueError(f"Y_sim must be a 3D array with shape (I, J, T). Got {Y_sim.shape}")

    n_lat, n_lon, n_time = Y_sim.shape

    if T95_c3.shape != (n_lat, n_lon):
        raise ValueError(f"T95_c3 must have shape {(n_lat, n_lon)}. Got {T95_c3.shape}")

    if A_2d.shape != (n_lat, n_lon):
        raise ValueError(f"A_2d must have shape {(n_lat, n_lon)}. Got {A_2d.shape}")

    if n_time % days_per_year != 0:
        raise ValueError(
            f"The time dimension T={n_time} must be divisible by days_per_year={days_per_year}."
        )

    n_years = n_time // days_per_year

    E = exceedance_cube(Y_sim, T95_c3)
    H = heatwave_day_indicator_cube(E, days_per_year=days_per_year)
    S_km2 = daily_affected_area_cube(H, A_2d)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be between 0 and 1. Got {alpha}")
    domain_area_km2 = np.where(np.isfinite(A_2d), A_2d, 0.0).sum()
    area_threshold_km2 = alpha * domain_area_km2

    R = regional_heatwave_day_indicator(
        S_km2,
        area_threshold_km2=area_threshold_km2,
    )
    episodes = extract_regional_episodes(R, days_per_year=days_per_year)
    episode_Imax = compute_episode_max_intensity(
        Y_sim,
        H,
        episodes,
        days_per_year=days_per_year,
    )

    return_stats = yearly_exceedance_prob_and_rp_vectors(
        episodes=episodes,
        episode_Imax=episode_Imax,
        n_years=n_years,
        z_I=z_I,
        z_D=z_D,
    )

    results = {
        "n_years": n_years,
        "E": E,
        "H": H,
        "S_km2": S_km2,
        "alpha": alpha,
        "area_threshold_km2": area_threshold_km2,
        "domain_area_km2": domain_area_km2,
        "R": R,
        "episodes": episodes,
        "episode_Imax": episode_Imax,
        "intensity_return_period": return_stats["RP_I"],
        "intensity_return_level": return_stats["z_I"],
        "intensity_exceedance_probability": return_stats["p_I"],
        "duration_return_period": return_stats["RP_D"],
        "duration_return_level": return_stats["z_D"],
        "duration_exceedance_probability": return_stats["p_D"],
        "raw_return_stats": return_stats,
    }

    return results


def plot_return_level_curve(
    return_period: np.ndarray,
    return_level: np.ndarray,
    *,
    title: str = "Return level curve",
    xlabel: str = "Return period (years)",
    ylabel: str = "Return level",
    logx: bool = True,
    marker: str = "o",
    linewidth: float = 1.5,
):
    """
    Plot a return-level curve.
    """
    x = np.asarray(return_period, dtype=float)
    y = np.asarray(return_level, dtype=float)

    if x.shape != y.shape:
        raise ValueError(
            f"return_period and return_level must have same shape. Got {x.shape} and {y.shape}"
        )

    valid_mask = np.isfinite(x) & np.isfinite(y)
    x_valid = x[valid_mask]
    y_valid = y[valid_mask]

    if x_valid.size == 0:
        raise ValueError("No finite points available for plotting.")

    order = np.argsort(x_valid)
    x_valid = x_valid[order]
    y_valid = y_valid[order]

    plt.figure()
    plt.plot(x_valid, y_valid, marker=marker, linewidth=linewidth)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    if logx:
        plt.xscale("log")

    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()


__all__ = [
    "exceedance_cube",
    "heatwave_day_indicator_cube",
    "daily_affected_area_cube",
    "regional_heatwave_day_indicator",
    "extract_regional_episodes",
    "compute_episode_max_intensity",
    "yearly_exceedance_prob_and_rp_vectors",
    "compute_regional_return_levels",
    "plot_return_level_curve",
]