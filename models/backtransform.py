# -*- coding: utf-8 -*-
"""
Reusable BSQR / hybrid BSQR+GEV backtransformation utilities.

This module contains only reusable functions.
It does NOT contain:
- hard-coded paths
- file loading
- plotting
- script-level execution blocks
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom


def diff_matrix(n_knots: int) -> np.ndarray:
    """
    Lower-triangular cumulative-difference matrix.

    Parameters
    ----------
    n_knots : int

    Returns
    -------
    D : ndarray of shape (n_knots, n_knots)
    """
    D = np.eye(n_knots, dtype=float)
    D[np.tril_indices(n_knots, -1)] = 1.0
    return D


def make_bernstein_basis(u: np.ndarray, n_knots: int) -> np.ndarray:
    """
    Raw Bernstein basis.

    Parameters
    ----------
    u : ndarray of shape (n_obs,)
    n_knots : int

    Returns
    -------
    B_raw : ndarray of shape (n_obs, n_knots)
    """
    u = np.asarray(u, dtype=float)
    degree = n_knots - 1
    k = np.arange(n_knots)
    return binom.pmf(k[None, :], degree, u[:, None])


def make_monotone_bernstein_basis(u: np.ndarray, n_knots: int) -> np.ndarray:
    """
    Monotone Bernstein design matrix.

    Parameters
    ----------
    u : ndarray of shape (n_obs,)
    n_knots : int

    Returns
    -------
    B : ndarray of shape (n_obs, n_knots)
    """
    return make_bernstein_basis(u, n_knots) @ diff_matrix(n_knots)


def infer_model_dimensions(delta_mean: np.ndarray, p: int = 2) -> tuple[int, int, int]:
    """
    Infer BSQR dimensions from coefficient array.

    Parameters
    ----------
    delta_mean : ndarray of shape (n_site, npk)
    p : int, default=2

    Returns
    -------
    n_site : int
    npk : int
    n_knots : int
    """
    if delta_mean.ndim != 2:
        raise ValueError("delta_mean must have shape (n_site, npk).")

    n_site, npk = delta_mean.shape
    if npk % p != 0:
        raise ValueError(f"npk={npk} is not divisible by p={p}.")

    n_knots = npk // p
    return n_site, npk, n_knots


def cube_to_active_matrix(U_cube: np.ndarray, membership_mask: np.ndarray) -> np.ndarray:
    """
    Extract active-cell series from a cube.

    Parameters
    ----------
    U_cube : ndarray of shape (n_lat, n_lon, n_time)
    membership_mask : ndarray of shape (n_lat, n_lon)

    Returns
    -------
    U_active : ndarray of shape (n_time, n_site)
    """
    U_cube = np.asarray(U_cube)
    membership_mask = np.asarray(membership_mask, dtype=bool)

    if U_cube.ndim != 3:
        raise ValueError(f"U_cube must have shape (n_lat, n_lon, n_time). Got {U_cube.shape}")
    if membership_mask.shape != U_cube.shape[:2]:
        raise ValueError(
            f"membership_mask must have shape {U_cube.shape[:2]}. Got {membership_mask.shape}"
        )

    n_lat, n_lon, n_time = U_cube.shape
    U_time_first = np.transpose(U_cube, (2, 0, 1))           # (n_time, n_lat, n_lon)
    U_full_flat = U_time_first.reshape(n_time, n_lat * n_lon)

    return U_full_flat[:, membership_mask.ravel()]           # (n_time, n_site)


def active_matrix_to_cube(
    Y_active: np.ndarray,
    membership_mask: np.ndarray,
    fill_value: float = np.nan,
) -> np.ndarray:
    """
    Expand active-cell matrix back to full cube.

    Parameters
    ----------
    Y_active : ndarray of shape (n_time, n_site)
    membership_mask : ndarray of shape (n_lat, n_lon)
    fill_value : float

    Returns
    -------
    Y_cube : ndarray of shape (n_lat, n_lon, n_time)
    """
    Y_active = np.asarray(Y_active, dtype=float)
    membership_mask = np.asarray(membership_mask, dtype=bool)

    if Y_active.ndim != 2:
        raise ValueError(f"Y_active must have shape (n_time, n_site). Got {Y_active.shape}")

    n_time, n_site = Y_active.shape
    n_lat, n_lon = membership_mask.shape

    if membership_mask.sum() != n_site:
        raise ValueError(
            f"membership_mask has {membership_mask.sum()} active cells but Y_active has {n_site} sites."
        )

    full = np.full((n_time, n_lat * n_lon), fill_value, dtype=float)
    full[:, membership_mask.ravel()] = Y_active

    full_3d = full.reshape(n_time, n_lat, n_lon)             # (n_time, n_lat, n_lon)
    return np.transpose(full_3d, (1, 2, 0))                  # (n_lat, n_lon, n_time)


def evaluate_bsqr_site_quantiles(
    u_site: np.ndarray,
    X: np.ndarray,
    delta_site_mean: np.ndarray,
    n_knots: int,
    clip_u: tuple[float, float] = (1e-6, 1.0 - 1e-12),
) -> np.ndarray:
    """
    Evaluate BSQR quantile function at one site.

    Parameters
    ----------
    u_site : ndarray of shape (n_time,)
    X : ndarray of shape (n_time, p)
    delta_site_mean : ndarray of shape (p*n_knots,)
    n_knots : int
    clip_u : tuple(float, float)

    Returns
    -------
    y_site : ndarray of shape (n_time,)
    """
    u_site = np.asarray(u_site, dtype=float)
    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError(f"X must have shape (n_time, p). Got {X.shape}")
    if u_site.ndim != 1:
        raise ValueError(f"u_site must have shape (n_time,). Got {u_site.shape}")
    if X.shape[0] != u_site.shape[0]:
        raise ValueError("u_site and X must have the same number of time steps.")

    n_time = u_site.shape[0]
    p = X.shape[1]

    if delta_site_mean.shape[0] != p * n_knots:
        raise ValueError(
            f"delta_site_mean has length {delta_site_mean.shape[0]} but expected {p*n_knots}."
        )

    beta_site = delta_site_mean.reshape(p, n_knots)          # (p, n_knots)
    y_site = np.full(n_time, np.nan, dtype=float)

    finite = np.isfinite(u_site)
    if not np.any(finite):
        return y_site

    u_eval = u_site.copy()
    u_eval[finite] = np.clip(u_eval[finite], clip_u[0], clip_u[1])

    B_u = make_monotone_bernstein_basis(u_eval[finite], n_knots=n_knots)  # (n_finite, n_knots)
    beta_at_u = B_u @ beta_site.T                                          # (n_finite, p)

    y_site[finite] = np.sum(X[finite] * beta_at_u, axis=1)
    return y_site


def evaluate_bsqr_all_sites(
    U_active: np.ndarray,
    X: np.ndarray,
    delta_mean: np.ndarray,
    p: int = 2,
    clip_u: tuple[float, float] = (1e-6, 1.0 - 1e-12),
) -> np.ndarray:
    """
    Evaluate BSQR quantile function for all sites.

    Parameters
    ----------
    U_active : ndarray of shape (n_time, n_site)
    X : ndarray of shape (n_time, p)
    delta_mean : ndarray of shape (n_site, npk)

    Returns
    -------
    Y_active : ndarray of shape (n_time, n_site)
    """
    U_active = np.asarray(U_active, dtype=float)
    X = np.asarray(X, dtype=float)
    delta_mean = np.asarray(delta_mean, dtype=float)

    if U_active.ndim != 2:
        raise ValueError(f"U_active must have shape (n_time, n_site). Got {U_active.shape}")
    if X.ndim != 2:
        raise ValueError(f"X must have shape (n_time, p). Got {X.shape}")

    n_time, n_site = U_active.shape
    if X.shape[0] != n_time:
        raise ValueError("U_active and X must have the same number of time steps.")

    n_site2, _, n_knots = infer_model_dimensions(delta_mean, p=p)
    if n_site != n_site2:
        raise ValueError(f"Mismatch: U_active has {n_site} sites, delta_mean has {n_site2} sites.")

    Y_active = np.full((n_time, n_site), np.nan, dtype=float)

    for s in range(n_site):
        Y_active[:, s] = evaluate_bsqr_site_quantiles(
            u_site=U_active[:, s],
            X=X,
            delta_site_mean=delta_mean[s, :],
            n_knots=n_knots,
            clip_u=clip_u,
        )

    return Y_active


def compute_tau_station_year(
    T_thresh: np.ndarray,
    delta_mean_bsqr: np.ndarray,
    X_year: np.ndarray,
    *,
    p: int = 2,
    tau_grid: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute tau_sy = q^{-1}(T_thresh[s] | X_year[y], s).

    Parameters
    ----------
    T_thresh : ndarray of shape (n_site,)
        Fixed threshold at each station on the real scale.

    delta_mean_bsqr : ndarray of shape (n_site, npk)
        Posterior mean BSQR coefficients.

    X_year : ndarray of shape (n_year, p)
        Yearly covariate matrix.

    p : int, default=2
        Number of BSQR covariates.

    tau_grid : ndarray, optional
        Grid of quantile levels used for inversion.

    Returns
    -------
    tau_sy : ndarray of shape (n_site, n_year)
        Threshold quantile level for each station and year.
    """
    T_thresh = np.asarray(T_thresh, dtype=float)
    X_year = np.asarray(X_year, dtype=float)
    delta_mean_bsqr = np.asarray(delta_mean_bsqr, dtype=float)

    n_site, _, n_knots = infer_model_dimensions(delta_mean_bsqr, p=p)
    n_year = X_year.shape[0]

    if T_thresh.shape != (n_site,):
        raise ValueError(f"T_thresh must have shape ({n_site},), got {T_thresh.shape}")
    if X_year.ndim != 2 or X_year.shape[1] != p:
        raise ValueError(f"X_year must have shape (n_year, {p}), got {X_year.shape}")

    if tau_grid is None:
        tau_grid = np.linspace(1e-4, 1.0 - 1e-6, 2000)

    B_grid = make_monotone_bernstein_basis(tau_grid, n_knots=n_knots)  # (n_tau, n_knots)
    B_grid_T = B_grid.T                                                 # (n_knots, n_tau)

    tau_sy = np.full((n_site, n_year), np.nan, dtype=float)

    for s in range(n_site):
        d_s = delta_mean_bsqr[s, :].reshape(p, n_knots)
        beta_curves = d_s @ B_grid_T                                    # (p, n_tau)

        for y in range(n_year):
            x_vec = X_year[y, :]
            q_curve = x_vec @ beta_curves

            q_curve = np.maximum.accumulate(q_curve)
            if np.allclose(q_curve[0], q_curve[-1]):
                q_curve = q_curve + 1e-10 * np.arange(q_curve.size)

            tau_sy[s, y] = np.interp(
                T_thresh[s],
                q_curve,
                tau_grid,
                left=0.0,
                right=1.0,
            )

    return tau_sy


def compute_tau_station_year_posterior(
    T_thresh: np.ndarray,
    delta_keep_bsqr: np.ndarray,
    X_year: np.ndarray,
    *,
    p: int = 2,
    tau_grid: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute tau_{s,y}^{(m)} = q^{-1}(T_thresh[s] | X_year[y], s, draw=m)
    for all posterior draws.

    Parameters
    ----------
    T_thresh : ndarray of shape (n_site,)
        Fixed threshold at each station on the real scale.

    delta_keep_bsqr : ndarray of shape (n_site, npk, n_draw)
        BSQR posterior samples.

    X_year : ndarray of shape (n_year, p)
        Yearly covariate design matrix.

    p : int, default=2
        Number of BSQR covariates.

    tau_grid : ndarray, optional
        Grid of quantile levels used for inversion.

    Returns
    -------
    tau_syd : ndarray of shape (n_site, n_year, n_draw)
        Posterior samples of the dynamic threshold quantile.
    """
    T_thresh = np.asarray(T_thresh, dtype=float)
    X_year = np.asarray(X_year, dtype=float)
    delta_keep_bsqr = np.asarray(delta_keep_bsqr, dtype=float)

    if delta_keep_bsqr.ndim != 3:
        raise ValueError("delta_keep_bsqr must have shape (n_site, npk, n_draw).")

    n_site, npk, n_draw = delta_keep_bsqr.shape
    n_year = X_year.shape[0]

    if T_thresh.shape != (n_site,):
        raise ValueError(f"T_thresh must have shape ({n_site},), got {T_thresh.shape}")
    if X_year.ndim != 2 or X_year.shape[1] != p:
        raise ValueError(f"X_year must have shape (n_year, {p}), got {X_year.shape}")
    if npk % p != 0:
        raise ValueError(f"npk={npk} is not divisible by p={p}")

    n_knots = npk // p

    if tau_grid is None:
        tau_grid = np.linspace(1e-4, 1.0 - 1e-6, 2000)

    B_grid = make_monotone_bernstein_basis(tau_grid, n_knots=n_knots)
    B_grid_T = B_grid.T

    tau_syd = np.full((n_site, n_year, n_draw), np.nan, dtype=float)

    for s in range(n_site):
        for m in range(n_draw):
            d_sm = delta_keep_bsqr[s, :, m].reshape(p, n_knots)
            beta_curves = d_sm @ B_grid_T

            for y in range(n_year):
                x_vec = X_year[y, :]
                q_curve = x_vec @ beta_curves

                q_curve = np.maximum.accumulate(q_curve)
                if np.allclose(q_curve[0], q_curve[-1]):
                    q_curve = q_curve + 1e-10 * np.arange(q_curve.size)

                tau_syd[s, y, m] = np.interp(
                    T_thresh[s],
                    q_curve,
                    tau_grid,
                    left=0.0,
                    right=1.0,
                )

    return tau_syd


def uniform_cube_to_real_cube(
    U_cube: np.ndarray,
    membership_mask: np.ndarray,
    delta_mean_bsqr: np.ndarray,
    X_time: np.ndarray,
    *,
    method: str = "bsqr",
    T_thresh: np.ndarray | None = None,
    mu0_s: np.ndarray | None = None,
    mu1_s: np.ndarray | None = None,
    sig0_s: np.ndarray | None = None,
    sig1_s: np.ndarray | None = None,
    xi_s: np.ndarray | None = None,
    year_length: int | None = None,
    p: int = 2,
    clip_u: tuple[float, float] = (1e-6, 1.0 - 1e-12),
    fill_value: float = np.nan,
    return_intermediate: bool = False,
) -> np.ndarray | dict:
    """
    Back-transform U_cube to the real scale.

    Modes
    -----
    method="bsqr"
        Use BSQR for all values.

    method="bsqr_gev"
        Use BSQR below tau and GEV tail above tau.

    Parameters
    ----------
    U_cube : ndarray of shape (n_lat, n_lon, n_time)
    membership_mask : ndarray of shape (n_lat, n_lon)
    delta_mean_bsqr : ndarray of shape (n_site, npk)
        BSQR coefficients, typically one posterior draw or posterior mean.
    X_time : ndarray of shape (n_time, p)
        Time-varying BSQR covariate matrix.
    method : {"bsqr", "bsqr_gev"}
    T_thresh : ndarray of shape (n_site,), optional
    mu0_s, mu1_s, sig0_s, sig1_s, xi_s : ndarray of shape (n_site,), optional
        GEV parameters at the active sites.
    year_length : int, optional
        Number of daily steps per year.
    p : int
    clip_u : tuple(float, float)
    fill_value : float
    return_intermediate : bool

    Returns
    -------
    Y_cube : ndarray of shape (n_lat, n_lon, n_time)
    """
    U_active = cube_to_active_matrix(U_cube, membership_mask)        # (n_time, n_site)
    n_time, n_site = U_active.shape

    X_time = np.asarray(X_time, dtype=float)
    if X_time.shape[0] != n_time:
        raise ValueError(f"X_time must have shape ({n_time}, p), got {X_time.shape}.")

    Y_active_bsqr = evaluate_bsqr_all_sites(
        U_active=U_active,
        X=X_time,
        delta_mean=delta_mean_bsqr,
        p=p,
        clip_u=clip_u,
    )

    Y_active = Y_active_bsqr.copy()

    if method == "bsqr":
        pass

    elif method == "bsqr_gev":
        required = {
            "T_thresh": T_thresh,
            "mu0_s": mu0_s,
            "mu1_s": mu1_s,
            "sig0_s": sig0_s,
            "sig1_s": sig1_s,
            "xi_s": xi_s,
            "year_length": year_length,
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            raise ValueError(f"method='bsqr_gev' requires: {missing}")

        T_thresh = np.asarray(T_thresh, dtype=float)
        mu0_s = np.asarray(mu0_s, dtype=float)
        mu1_s = np.asarray(mu1_s, dtype=float)
        sig0_s = np.asarray(sig0_s, dtype=float)
        sig1_s = np.asarray(sig1_s, dtype=float)
        xi_s = np.asarray(xi_s, dtype=float)

        for name, arr in {
            "T_thresh": T_thresh,
            "mu0_s": mu0_s,
            "mu1_s": mu1_s,
            "sig0_s": sig0_s,
            "sig1_s": sig1_s,
            "xi_s": xi_s,
        }.items():
            if arr.shape != (n_site,):
                raise ValueError(f"{name} must have shape ({n_site},), got {arr.shape}")

        year_length = int(year_length)
        if n_time % year_length != 0:
            raise ValueError(f"n_time={n_time} must be divisible by year_length={year_length}.")

        gmst_year_scaled = X_time[:, 1].reshape(-1, year_length)[:, 0]

        X_year = np.column_stack([
            np.ones_like(gmst_year_scaled),
            gmst_year_scaled,
        ])

        tau_sy = compute_tau_station_year(
            T_thresh=T_thresh,
            delta_mean_bsqr=delta_mean_bsqr,
            X_year=X_year,
            p=p,
        )

        tau_st = np.repeat(tau_sy, year_length, axis=1)

        mu_sy = mu0_s[:, None] + mu1_s[:, None] * gmst_year_scaled[None, :]
        sig_sy = np.exp(sig0_s[:, None] + sig1_s[:, None] * gmst_year_scaled[None, :])

        sigma_tilde_sy = sig_sy + xi_s[:, None] * (T_thresh[:, None] - mu_sy)
        if np.any(sigma_tilde_sy <= 0):
            raise ValueError("Some sigma_tilde values are <= 0.")

        sigma_tilde_st = np.repeat(sigma_tilde_sy, year_length, axis=1)
        xi_st = xi_s[:, None]

        U_st = U_active.T
        Y_st = Y_active.T

        tail_mask = U_st >= tau_st

        ratio = (1.0 - U_st) / (1.0 - tau_st)
        ratio = np.clip(ratio, 1e-15, None)

        xi_zero_mask = np.isclose(xi_st, 0.0, atol=1e-12)
        xi_nonzero_mask = ~xi_zero_mask

        gev_nonzero = (
            T_thresh[:, None]
            + (sigma_tilde_st / xi_st) * (ratio ** (-xi_st) - 1.0)
        )
        gev_zero = T_thresh[:, None] - sigma_tilde_st * np.log(ratio)

        replace_nonzero = tail_mask & xi_nonzero_mask
        replace_zero = tail_mask & xi_zero_mask

        Y_st[replace_nonzero] = gev_nonzero[replace_nonzero]
        Y_st[replace_zero] = gev_zero[replace_zero]

        Y_active = Y_st.T

    else:
        raise ValueError("method must be 'bsqr' or 'bsqr_gev'.")

    Y_cube = active_matrix_to_cube(
        Y_active=Y_active,
        membership_mask=membership_mask,
        fill_value=fill_value,
    )

    if return_intermediate:
        out = {
            "Y_cube": Y_cube,
            "Y_active": Y_active,
            "Y_active_bsqr": Y_active_bsqr,
            "U_active": U_active,
            "X_time": X_time,
        }
        if method == "bsqr_gev":
            out.update({
                "gmst_year_scaled": gmst_year_scaled,
                "X_year": X_year,
                "tau_sy": tau_sy,
                "tau_st": tau_st,
                "mu_sy": mu_sy,
                "sig_sy": sig_sy,
                "sigma_tilde_sy": sigma_tilde_sy,
                "sigma_tilde_st": sigma_tilde_st,
                "tail_mask": tail_mask,
            })
        return out

    return Y_cube



__all__ = [
    "diff_matrix",
    "make_bernstein_basis",
    "make_monotone_bernstein_basis",
    "infer_model_dimensions",
    "cube_to_active_matrix",
    "active_matrix_to_cube",
    "evaluate_bsqr_site_quantiles",
    "evaluate_bsqr_all_sites",
    "compute_tau_station_year",
    "compute_tau_station_year_posterior",
    "uniform_cube_to_real_cube"
]