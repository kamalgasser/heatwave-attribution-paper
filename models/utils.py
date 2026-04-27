# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 12:50:01 2026

@author: kgasser
"""

# -*- coding: utf-8 -*-
"""
Utility functions for spatial/temporal covariance and Kronecker GP generation.
"""

import numpy as np
import warnings
from scipy.linalg import cholesky
from scipy.stats import norm
from sklearn.gaussian_process.kernels import Matern

def compute_spatial_covariance(
    coords,
    theta1,
    kernel="rq",
    *,
    nonstationary=False,
    lambda_=None,
    anisotropic=False,
    aniso_ratio=1.0,
    aniso_angle=0.0,
    check_pd=True,
    jitter=1e-6,
    random_state=None
):
    """
    Compute spatial covariance matrix.
    """
    rng = np.random.default_rng(random_state)
    coords = np.asarray(coords, dtype=float)
    n, d = coords.shape
    coords = coords - coords.mean(axis=0, keepdims=True)

    # anisotropic transform
    if anisotropic:
        rotation = np.array([
            [np.cos(aniso_angle), -np.sin(aniso_angle)],
            [np.sin(aniso_angle),  np.cos(aniso_angle)]
        ])
        scaling = np.diag([1.0, aniso_ratio])
        coords_eff = coords @ (scaling @ rotation).T
    else:
        coords_eff = coords

    if nonstationary:
        if lambda_ is None:
            raise ValueError("lambda_ must be set if nonstationary")
        shape = theta1 / lambda_
        alpha_vals = rng.gamma(shape=shape, scale=lambda_, size=n)
    else:
        ell = float(theta1)

    def base_corr(h, ell_ij):
        return np.exp(-h / ell_ij) if kernel=="exp" else 1.0 / (1.0 + (h / ell_ij)**2)

    K = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            h = np.linalg.norm(coords_eff[i]-coords_eff[j])
            if nonstationary:
                ai, aj = alpha_vals[i], alpha_vals[j]
                aij = 0.5*(ai+aj)
                scale = (2*np.sqrt(ai*aj)/(ai+aj))**d
                rho = scale*base_corr(h, aij)
            else:
                rho = base_corr(h, ell)
            K[i,j] = rho
            K[j,i] = rho

    K[np.diag_indices_from(K)] += jitter
    if check_pd:
        try:
            cholesky(K)
        except np.linalg.LinAlgError:
            warnings.warn("Covariance not PD. Eigenvalue correction applied.")
            eigvals, eigvecs = np.linalg.eigh((K + K.T)/2)
            eigvals = np.maximum(eigvals, jitter)
            K = eigvecs @ (eigvals[:, None]*eigvecs.T)
            K[np.diag_indices_from(K)] += jitter
    return K


def compute_temporal_covariance(lags, theta2, nu=0.4, nugget=1e-4):
    dists = np.abs(np.subtract.outer(lags, lags))
    matern = Matern(length_scale=theta2, nu=nu)
    cov_matrix = matern(dists) + np.eye(len(lags))*nugget
    return cov_matrix


def generate_gaussian_process_kronecker(
    coordinates,
    lags,
    theta1,
    theta2,
    nu,
    N,
    *,
    spatial_kwargs=None,
    rng=None
):
    """
    Generate spatio-temporal GP using Kronecker covariance.
    Returns (N*n_lags, n_stations) array.
    """
    rng = rng or np.random.default_rng()
    spatial_kwargs = spatial_kwargs or {}

    C_s = compute_spatial_covariance(coordinates, theta1, **spatial_kwargs)
    C_t = compute_temporal_covariance(lags, theta2, nu=nu)

    L_s = cholesky(C_s).T
    L_t = cholesky(C_t).T

    n_stations = coordinates.shape[0]
    n_lags = len(lags)
    results = np.zeros((N*n_lags, n_stations))

    for r in range(N):
        Z = rng.normal(size=(n_lags, n_stations))
        results[r*n_lags:(r+1)*n_lags,:] = L_t @ Z @ L_s.T

    return results

def process_stats(data):
    """Clean NaNs, add epsilon, and take log."""
    eps = 1e-8
    data = np.nan_to_num(data, nan=0.0)
    return np.log(np.abs(data) + eps)

def active_DT_to_cube(grid, U_DT: np.ndarray) -> np.ndarray:
    """
    Convert U_DT (D, n_active) -> cube (n_lat, n_lon, D) using grid.membership_mask.

    Outside the mask: NaN.
    """
    mask = grid.membership_mask
    n_lat, n_lon = mask.shape
    D, n_active = U_DT.shape

    if n_active != int(mask.sum()):
        raise ValueError(f"U_DT has n_active={n_active}, but mask.sum()={int(mask.sum())}")

    # allocate cube and fill only active cells for all days at once
    cube = np.full((n_lat, n_lon, D), np.nan, dtype=float)
    cube.reshape(n_lat * n_lon, D)[mask.ravel(), :] = U_DT.T  # (n_active, D)

    return cube
