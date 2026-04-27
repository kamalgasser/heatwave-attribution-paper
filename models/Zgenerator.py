# -*- coding: utf-8 -*-
"""
Created on Fri Jan  2 12:31:53 2026

@author: kgasser

Optimized spatio-temporal generator with 3 options for R(t):
  - iid_pareto
  - ar1_gaussian_pareto
  - poisson_heatwave

Main optimization
-----------------
The main speedup is in the poisson_heatwave PIT:
  - cache spatial/temporal PIT quantities that do not depend on the realized Rstar
  - use a Numba-accelerated PIT core
  - handle anisotropy consistently in BOTH:
      * poisson heatwave simulation
      * poisson heatwave PIT

Added diagnostic
----------------
A new method `plot_U_histogram(...)` is included to check whether the final
U_cube looks Uniform(0,1).
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.stats import norm
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.special import gamma, kv

from models.SpatialGridClass import SpatialGrid
from models.utils import generate_gaussian_process_kronecker


# ---------------------------------------------------------------------
# Optional Numba acceleration
# ---------------------------------------------------------------------
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper


# ---------------------------------------------------------------------
# Numba helpers for the optimized PIT
# ---------------------------------------------------------------------
@njit(cache=True)
def _upper_bound_right(sorted_arr: np.ndarray, x: float) -> int:
    """
    Numba-compatible equivalent of:
        np.searchsorted(sorted_arr, x, side="right")
    """
    lo = 0
    hi = sorted_arr.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if x < sorted_arr[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


@njit(cache=True)
def _pit_core_numba(
    Rstar_DT: np.ndarray,      # (D, n_active)
    lam: float,
    a_sorted: np.ndarray,      # (n_active, n_active)
    a_cumsum: np.ndarray,      # (n_active, n_active)
    F0_d: np.ndarray,          # (D,)
    bd_pos_padded: np.ndarray, # (D, max_npos)
    bd_pos_count: np.ndarray,  # (D,)
    t_zero_count: np.ndarray,  # (D,)
    denom: float,
    zero_jitter: np.ndarray,   # (D, n_active)
) -> np.ndarray:
    """
    Numba-accelerated PIT core.

    This computes the same PIT logic as the original version, but using
    precomputed/cached kernel structures.
    """
    D, n_active = Rstar_DT.shape
    U_DT = np.empty((D, n_active), dtype=np.float64)

    for i in range(n_active):
        ai = a_sorted[i]
        ai_cs = a_cumsum[i]

        for d in range(D):
            x = Rstar_DT[d, i]

            if x < 0.0:
                U_DT[d, i] = 0.0
                continue

            if x == 0.0:
                U_DT[d, i] = zero_jitter[d, i] * F0_d[d]
                continue

            m_d = float(t_zero_count[d] * n_active)
            s_d = 0.0

            cnt = bd_pos_count[d]
            for j in range(cnt):
                bdv = bd_pos_padded[d, j]
                y = x / bdv

                idx = _upper_bound_right(ai, y)
                m_d += idx

                if idx > 0:
                    s_d += bdv * ai_cs[idx - 1]

            pS = (m_d - s_d / x) / denom

            if pS < 0.0:
                pS = 0.0
            elif pS > 1.0:
                pS = 1.0

            F = np.exp(-lam * (1.0 - pS))

            if F < 1e-15:
                F = 1e-15
            elif F > 1.0 - 1e-15:
                F = 1.0 - 1e-15

            U_DT[d, i] = F

    return U_DT


class DataGenerator:
    """
    Spatio-temporal data generator for the model
        Z(t, s) = R(t, s)^delta * W(t, s)^(1-delta)

    where:
      - W is a spatio-temporal Gaussian process transformed to unit-Pareto
      - R is a "common factor" (iid Pareto or AR(1)-Gaussian->Pareto),
      OR a spatially varying Poisson heatwave factor defined on active cells,
      with configurable spatial and temporal kernels.

    Output:
      - Z_cube: (n_lat, n_lon, n_days) with NaN outside cluster
      - U_cube: copula-scale version of Z_cube
      - Z_flat: (n_days, n_lat*n_lon) before masking/reshaping
      - R:      the R used (shape depends on R_model)
    """

    def __init__(
        self,
        grid: SpatialGrid,
        delta: float,
        theta1: float,
        theta2: float,
        Nyears: int,
        nu: float = 0.8,
        lags: np.ndarray | None = None,
        spatial_kwargs: dict = {
            "anisotropic": False,
            "aniso_ratio": None,
            "aniso_angle": None,
            "nonstationary": False,
            "lambda_": None
        },
        rng: np.random.Generator | None = None,
        # R process config
        R_model: str = "iid_pareto",
        phi: float | None = None,
        burnin: int = 200,
        # Poisson heatwave params
        lam_hw: float | None = None,
        rho_s_hw: float | None = None,
        rho_t_hw: float | None = None,
        kernel_s_hw: str = "exponential",
        kernel_t_hw: str = "exponential",
        tmax_hw: int | None = None,
    ):
        self.grid = grid
        self.delta = float(delta)
        self.theta1 = float(theta1)
        self.theta2 = float(theta2)
        self.nu = float(nu)
        self.Nyears = int(Nyears)

        self.lags = np.asarray(lags) if lags is not None else np.arange(0, 92)
        self.spatial_kwargs = spatial_kwargs or {}
        self.rng = rng or np.random.default_rng()

        self.R_model = str(R_model)
        self.phi = phi
        self.burnin = int(burnin)

        self.lam_hw = lam_hw
        self.rho_s_hw = rho_s_hw
        self.rho_t_hw = rho_t_hw
        self.kernel_s_hw = str(kernel_s_hw)
        self.kernel_t_hw = str(kernel_t_hw)
        self.tmax_hw = tmax_hw

        # Results (filled after generate())
        self.Z_cube: np.ndarray | None = None
        self.U_cube: np.ndarray | None = None
        self.Z_flat: np.ndarray | None = None
        self.R: np.ndarray | None = None

        # Cache for PIT structures used by the optimized poisson heatwave branch
        self._pit_cache: dict[tuple, dict] = {}

    def _kernel(self, h, rho: float, kind: str) -> np.ndarray:
        """
        Evaluate a kernel K(h; rho) for nonnegative distances/lags h.

        Supported kernels
        -----------------
        - "exponential": exp(-h / rho)
        - "gaussian":    exp(-h^2 / (2 rho^2))
        - "cauchy":      1 / (1 + (h / rho)^2)
        - "matern":      Matérn kernel with fixed nu = 0.8
        """
        if rho <= 0:
            raise ValueError("rho must be > 0.")

        kind = str(kind).lower()
        h = np.asarray(h, dtype=float)

        if np.any(h < 0):
            raise ValueError("Kernel input h must be nonnegative.")

        if kind == "exponential":
            return np.exp(-h / rho)

        if kind == "gaussian":
            return np.exp(-(h ** 2) / (2.0 * rho ** 2))

        if kind == "cauchy":
            return 1.0 / (1.0 + (h / rho) ** 2)

        if kind == "matern":
            nu = 0.8
            x = h / rho
            out = np.empty_like(x, dtype=float)

            zero = (x == 0.0)
            pos = ~zero

            out[zero] = 1.0
            if np.any(pos):
                xp = x[pos]
                coef = (2.0 ** (1.0 - nu)) / gamma(nu)
                out[pos] = coef * (xp ** nu) * kv(nu, xp)

            return out

        raise ValueError(
            f"Unknown kernel kind='{kind}'. "
            "Supported kernels are: 'exponential', 'gaussian', 'cauchy', 'matern'."
        )

    # ---------------------------------------------------------------------
    # Distance matrix used consistently by poisson simulation and PIT
    # ---------------------------------------------------------------------
    def _get_poisson_distance_matrix(self) -> np.ndarray:
        """
        Return the distance matrix used for the poisson_heatwave branch.

        If anisotropy is enabled, the same anisotropic distance matrix is used
        both in Rstar simulation and in the PIT.
        """
        hw_anisotropic = self.spatial_kwargs.get("anisotropic", False)
        hw_aniso_ratio = self.spatial_kwargs.get("aniso_ratio", None)
        hw_aniso_angle = self.spatial_kwargs.get("aniso_angle", None)

        if hw_anisotropic:
            return self.grid.distance_matrix_anisotropic(hw_aniso_ratio, hw_aniso_angle)
        return self.grid.distance_matrix

    # ---------------------------------------------------------------------
    # Poisson heatwave model: simulate R*(d,i) over days and active cells
    # ---------------------------------------------------------------------
    def _simulate_poisson_heatwave_Rstar(
        self,
        D: int,
        lam: float,
        rho_s: float,
        rho_t: float,
        *,
        tmax: int | None = None,
        return_event_info: bool = False,
    ):
        """
        Simulate an episode-based seasonal field R*(d,i) over:
          - days d = 0..D-1
          - active cells i = 0..n_active-1

        Episodes:
          - K ~ Poisson(lam)
          - center C_k uniform over active locations
          - peak day T_k uniform over {0,...,D-1}
          - severity A_k ~ Pareto(1)

        Aggregation:
            R*(d,i) = max_k contribution_k(d,i)
        """
        if D <= 0:
            raise ValueError("D must be positive.")
        if lam < 0:
            raise ValueError("lam must be >= 0.")
        if rho_s <= 0 or rho_t <= 0:
            raise ValueError("rho_s and rho_t must be > 0.")

        dist = self._get_poisson_distance_matrix()
        n_active = dist.shape[0]

        # Number of episodes (typically small, ~lam)
        K = int(self.rng.poisson(lam))

        # Output Rstar[d, i]
        Rstar = np.zeros((D, n_active), dtype=float)

        if K == 0:
            if return_event_info:
                info = {
                    "K": 0,
                    "centers": np.array([], dtype=int),
                    "peak_days": np.array([], dtype=int),
                    "A": np.array([], dtype=float),
                }
                return Rstar, info
            return Rstar

        # Sample episode centers and peak days
        centers = self.rng.integers(0, n_active, size=K)
        peak_days = self.rng.integers(0, D, size=K)

        # Severities A_k ~ Pareto(1)
        Uu = self.rng.uniform(0.0, 1.0, size=K)
        A = 1.0 / (1.0 - Uu)

        days = np.arange(D, dtype=float)

        # Loop over episodes
        for k in range(K):
            c = int(centers[k])
            tk = int(peak_days[k])
            ak = float(A[k])

            spatial_weight = self._kernel(dist[:, c], rho_s, self.kernel_s_hw)
            lag = np.abs(days - tk)
            temporal_weight = self._kernel(lag, rho_t, self.kernel_t_hw)

            if tmax is not None:
                tmax_local = int(tmax)
                if tmax_local < 0:
                    raise ValueError("tmax must be >= 0 (or None).")
                temporal_weight = temporal_weight * (lag <= tmax_local)

            contrib = ak * np.outer(temporal_weight, spatial_weight)
            Rstar = np.maximum(Rstar, contrib)

        if return_event_info:
            info = {"K": K, "centers": centers, "peak_days": peak_days, "A": A}
            return Rstar, info

        return Rstar

    # ---------------------------------------------------------------------
    # Optimized/cached PIT setup for R*(d,i)
    # ---------------------------------------------------------------------
    def _get_pit_cache(
        self,
        *,
        D: int,
        lam: float,
        rho_s: float,
        rho_t: float,
        tmax: int | None = None,
    ) -> dict:
        """
        Build and cache all PIT quantities that do NOT depend on the realized Rstar_DT.

        This is the main speed optimization for poisson_heatwave.
        """
        key = (
            int(D),
            float(lam),
            float(rho_s),
            float(rho_t),
            str(self.kernel_s_hw).lower(),
            str(self.kernel_t_hw).lower(),
            None if tmax is None else int(tmax),
            bool(self.spatial_kwargs.get("anisotropic", False)),
            self.spatial_kwargs.get("aniso_ratio", None),
            self.spatial_kwargs.get("aniso_angle", None),
        )

        if key in self._pit_cache:
            return self._pit_cache[key]

        dist = self._get_poisson_distance_matrix()
        n_active = dist.shape[0]

        # Spatial weights a[i,c] = K_s(dist(i,c); rho_s)
        a = self._kernel(dist, rho_s, self.kernel_s_hw)
        a_sorted = np.sort(a, axis=1)
        a_cumsum = np.cumsum(a_sorted, axis=1)

        # Temporal weights b[d,t] = K_t(|d-t|; rho_t) * 1{|d-t|<=tmax}
        days = np.arange(D, dtype=float)
        day_dist = np.abs(np.subtract.outer(days, days))
        b = self._kernel(day_dist, rho_t, self.kernel_t_hw)

        if tmax is not None:
            tmax_local = int(tmax)
            if tmax_local < 0:
                raise ValueError("tmax must be >= 0 (or None).")
            b = b * (day_dist <= tmax_local)

        # day-dependent atom at 0
        w_d = (b > 0).sum(axis=1).astype(float)
        F0_d = np.exp(-lam * (w_d / float(D)))

        # Pack positive temporal weights in padded format for Numba
        bd_pos_count = np.sum(b > 0, axis=1).astype(np.int64)
        max_npos = int(bd_pos_count.max()) if D > 0 else 0
        bd_pos_padded = np.zeros((D, max_npos), dtype=float)
        t_zero_count = np.empty(D, dtype=np.int64)

        for d in range(D):
            bd_pos = b[d, b[d, :] > 0]
            bd_pos_padded[d, :bd_pos.size] = bd_pos
            t_zero_count[d] = D - bd_pos.size

        denom = float(n_active * D)

        cache = {
            "a_sorted": a_sorted,
            "a_cumsum": a_cumsum,
            "F0_d": F0_d,
            "bd_pos_padded": bd_pos_padded,
            "bd_pos_count": bd_pos_count,
            "t_zero_count": t_zero_count,
            "denom": denom,
            "n_active": n_active,
        }

        self._pit_cache[key] = cache
        return cache

    # ---------------------------------------------------------------------
    # Optimized PIT transform for R*(d,i)
    # ---------------------------------------------------------------------
    def _pit_Rstar(
        self,
        Rstar_DT: np.ndarray,
        *,
        lam: float,
        rho_s: float,
        rho_t: float,
        tmax: int | None = None,
    ) -> np.ndarray:
        """
        Optimized PIT transform for R*(d,i).

        Same mathematical logic as the original version, but with:
          - cached invariant structures
          - Numba-accelerated numeric core
          - anisotropy handled consistently if enabled
        """
        D, n2 = Rstar_DT.shape

        if D <= 0:
            raise ValueError("D must be positive.")
        if lam < 0 or rho_s <= 0 or rho_t <= 0:
            raise ValueError("Invalid parameters: require lam>=0 and rho_s,rho_t>0.")
        if tmax is not None:
            tmax_local = int(tmax)
            if tmax_local < 0:
                raise ValueError("tmax must be >= 0 (or None).")

        cache = self._get_pit_cache(
            D=D,
            lam=lam,
            rho_s=rho_s,
            rho_t=rho_t,
            tmax=tmax,
        )

        if n2 != cache["n_active"]:
            raise ValueError("Rstar_DT second dimension must match PIT distance-matrix size.")

        # Used only for x == 0
        zero_jitter = self.rng.uniform(0.0, 1.0, size=Rstar_DT.shape)

        U_DT = _pit_core_numba(
            Rstar_DT=Rstar_DT.astype(np.float64, copy=False),
            lam=float(lam),
            a_sorted=cache["a_sorted"],
            a_cumsum=cache["a_cumsum"],
            F0_d=cache["F0_d"],
            bd_pos_padded=cache["bd_pos_padded"],
            bd_pos_count=cache["bd_pos_count"],
            t_zero_count=cache["t_zero_count"],
            denom=float(cache["denom"]),
            zero_jitter=zero_jitter.astype(np.float64, copy=False),
        )

        return U_DT

    # ---------------------------------------------------------------------
    # Expand active-cell arrays to the full bounding grid ordering
    # ---------------------------------------------------------------------
    def _expand_active_to_full(
        self,
        X_active: np.ndarray,
        *,
        fill_value: float = 1.0
    ) -> np.ndarray:
        """
        Expand array defined on active cells to the full bounding grid.
        """
        mask = self.grid.membership_mask
        n_lat, n_lon = mask.shape
        n_days, n_active = X_active.shape

        if n_active != int(mask.sum()):
            raise ValueError("X_active second dim must equal number of active cells.")

        X_full = np.full((n_days, n_lat * n_lon), fill_value, dtype=float)
        X_full[:, mask.ravel()] = X_active
        return X_full

    # ---------------------------------------------------------------------
    # R(t) / R(t,s) simulation (3 models)
    # ---------------------------------------------------------------------
    def _simulate_R(self, n_days: int) -> np.ndarray:
        """
        Simulate R.
        """
        if self.R_model == "iid_pareto":
            U = self.rng.uniform(0.0, 1.0, size=(n_days, 1))
            return 1.0 / (1.0 - U)

        if self.R_model == "ar1_gaussian_pareto":
            if self.phi is None:
                raise ValueError("phi must be provided when R_model='ar1_gaussian_pareto'")
            if not (-1.0 < float(self.phi) < 1.0):
                raise ValueError(f"phi must satisfy |phi|<1. Got phi={self.phi}")

            # Keep original AR(1) implementation unchanged
            ar = np.array([1.0, -float(self.phi)])
            ma = np.array([1.0])
            arma = ArmaProcess(ar, ma)

            scale = float(np.sqrt(1.0 - float(self.phi) ** 2))

            X = arma.generate_sample(
                nsample=n_days,
                scale=scale,
                burnin=int(self.burnin),
                distrvs=self.rng.standard_normal,
            )

            U = norm.cdf(X).reshape(n_days, 1)
            return 1.0 / (1.0 - U)

        if self.R_model == "poisson_heatwave":
            if self.lam_hw is None or self.rho_s_hw is None or self.rho_t_hw is None:
                raise ValueError(
                    "For R_model='poisson_heatwave', you must provide lam_hw, rho_s_hw, rho_t_hw."
                )

            D = int(len(self.lags))
            if n_days % D != 0:
                raise ValueError("n_days must be divisible by D=len(lags) for poisson_heatwave.")

            Nyears = n_days // D
            n_active = int(self.grid.membership_mask.sum())

            # Build R on active cells for all years
            R_active_all = np.empty((n_days, n_active), dtype=float)

            # Warm up/cache PIT structures once
            self._get_pit_cache(
                D=D,
                lam=float(self.lam_hw),
                rho_s=float(self.rho_s_hw),
                rho_t=float(self.rho_t_hw),
                tmax=self.tmax_hw,
            )

            for y in range(Nyears):
                Rstar_DT = self._simulate_poisson_heatwave_Rstar(
                    D=D,
                    lam=float(self.lam_hw),
                    rho_s=float(self.rho_s_hw),
                    rho_t=float(self.rho_t_hw),
                    tmax=self.tmax_hw,
                )

                U_DT = self._pit_Rstar(
                    Rstar_DT,
                    lam=float(self.lam_hw),
                    rho_s=float(self.rho_s_hw),
                    rho_t=float(self.rho_t_hw),
                    tmax=self.tmax_hw,
                )

                U_DT = np.clip(U_DT, 0.0, 1.0 - 1e-15)
                R_DT = 1.0 / (1.0 - U_DT)

                R_active_all[y * D:(y + 1) * D, :] = R_DT

            return self._expand_active_to_full(R_active_all, fill_value=1.0)

        raise ValueError(
            f"Unknown R_model='{self.R_model}'. "
            "Use 'iid_pareto', 'ar1_gaussian_pareto', or 'poisson_heatwave'."
        )

    # ---------------------------------------------------------------------
    # Main generator
    # ---------------------------------------------------------------------
    def generate(self):
        """
        Generate:
          - W_gauss using Kronecker structure
          - W = unit-Pareto transform of W_gauss
          - R according to R_model
          - Z = (R^delta) * (W^(1-delta))
          - Z_cube and U_cube
        """
        n_days = len(self.lags) * self.Nyears
        mask = self.grid.membership_mask
        n_lat, n_lon = mask.shape

        # 1) Gaussian GP with Kronecker covariance
        W_gauss = generate_gaussian_process_kronecker(
            self.grid.coords_projected,
            self.lags,
            self.theta1,
            self.theta2,
            self.nu,
            self.Nyears,
            spatial_kwargs=self.spatial_kwargs,
            rng=self.rng,
        )

        # 2) Transform to unit-Pareto
        W = 1.0 / (1.0 - norm.cdf(W_gauss))

        # 3) Simulate R
        R = self._simulate_R(n_days)
        self.R = R

        # 4) Combine
        Z_flat = (R ** self.delta) * (W ** (1.0 - self.delta))

        # 5) Reshape into cube and mask outside cluster
        Z_cube_temp = Z_flat.reshape(n_days, n_lat, n_lon)
        Z_cube = Z_cube_temp.transpose(1, 2, 0)
        Z_cube[~mask] = np.nan

        # 6) Transform to copula scale U
        U_cube = np.full(Z_cube.shape, np.nan)
        valid = ~np.isnan(Z_cube)
        z_vals = Z_cube[valid]

        if np.isclose(self.delta, 0.5, atol=1e-5):
            U_vals = 1.0 - (z_vals ** -2) * (2.0 * np.log(z_vals) + 1.0)
        elif np.isclose(self.delta, 0.0, atol=1e-7) or np.isclose(self.delta, 1.0, atol=1e-7):
            U_vals = 1.0 - 1.0 / z_vals
        else:
            denom = 2.0 * self.delta - 1.0
            term1 = (self.delta / denom) * (z_vals ** (-1.0 / self.delta))
            term2 = ((1.0 - self.delta) / denom) * (z_vals ** (-1.0 / (1.0 - self.delta)))
            U_vals = 1.0 - (term1 - term2)

        U_cube[valid] = np.clip(U_vals, 0.0, 1.0)

        self.Z_cube = Z_cube
        self.U_cube = U_cube
        self.Z_flat = Z_flat

        return self

    # ---------------------------------------------------------------------
    # Convenience methods
    # ---------------------------------------------------------------------
    def mean(self):
        if self.Z_cube is None:
            raise RuntimeError("Call .generate() first.")
        return np.nanmean(self.Z_cube)

    def max(self):
        if self.Z_cube is None:
            raise RuntimeError("Call .generate() first.")
        return np.nanmax(self.Z_cube)

    def plot_day(self, day_idx: int = 0, use_Z: bool = True):
        """
        Plot one day as a 2D field using projected coordinates (km).
        """
        if self.Z_cube is None or self.U_cube is None:
            raise RuntimeError("Call .generate() first.")

        cube = self.Z_cube if use_Z else self.U_cube
        field = cube[:, :, day_idx]

        mask = self.grid.membership_mask
        n_lat, n_lon = mask.shape

        coords_flat = self.grid.coords_projected
        X = coords_flat[:, 0].reshape(n_lat, n_lon)
        Y = coords_flat[:, 1].reshape(n_lat, n_lon)

        field2d = field.copy()
        field2d[~mask] = np.nan

        plt.figure(figsize=(10, 8))
        plt.pcolormesh(X, Y, field2d, shading="auto", cmap="YlOrRd")
        plt.colorbar(label="Intensity")
        plt.title(f"Simulation Field: Day {day_idx}")
        plt.xlabel("East (km)")
        plt.ylabel("North (km)")
        plt.grid(alpha=0.2, linestyle="--")
        plt.show()

    def plot_U_histogram(
        self,
        bins: int = 50,
        density: bool = True,
        figsize: tuple[float, float] = (7, 4),
        show_target_line: bool = True,
        print_summary: bool = True,
    ):
        """
        Plot the histogram of final U_cube values to check whether they look Uniform(0,1).

        This uses only valid entries (inside the cluster).
        """
        if self.U_cube is None:
            raise RuntimeError("Call .generate() first.")

        U_vals = self.U_cube[np.isfinite(self.U_cube)]

        plt.figure(figsize=figsize)
        plt.hist(U_vals, bins=bins, density=density, alpha=0.75, edgecolor="black")

        if density and show_target_line:
            plt.axhline(1.0, color="red", linestyle="--", linewidth=2, label="Uniform density = 1")
            plt.legend()

        plt.xlabel("U")
        plt.ylabel("Density" if density else "Count")
        plt.title("Histogram of final U_cube values")
        plt.grid(alpha=0.25, linestyle="--")
        plt.show()

        if print_summary:
            print(f"n = {U_vals.size}")
            print(f"mean(U)     = {np.mean(U_vals):.6f}   (target: 0.5)")
            print(f"var(U)      = {np.var(U_vals):.6f}   (target: {1/12:.6f})")
            print(f"P(U < 0.05) = {np.mean(U_vals < 0.05):.6f}   (target: 0.05)")
            print(f"P(U > 0.95) = {np.mean(U_vals > 0.95):.6f}   (target: 0.05)")

    def to_gif(
        self,
        gif_path: str,
        *,
        which: str = "Z",
        interval: int = 200,
        vmin=None,
        vmax=None,
        cmap: str = "YlOrRd",
        title_prefix: str | None = None,
        coord_system: str = "latlon",
        quantile_clip: tuple[float, float] = (0.01, 0.99),
        fps: int | None = None,
    ):
        """
        Create an animation of the simulated field and save it as a GIF.
        """
        if self.Z_cube is None or self.U_cube is None:
            raise RuntimeError("Call .generate() first.")

        which = which.upper()
        if which not in ("Z", "U"):
            raise ValueError("which must be 'Z' or 'U'.")

        cube = self.Z_cube if which == "Z" else self.U_cube

        mask = self.grid.membership_mask
        n_lat, n_lon = mask.shape
        D = cube.shape[2]

        if coord_system == "latlon":
            lats = self.grid.lats
            lons = self.grid.lons
            X, Y = np.meshgrid(lons, lats)
            xlabel, ylabel = "Longitude", "Latitude"
        elif coord_system == "projected":
            coords_flat = self.grid.coords_projected
            X = coords_flat[:, 0].reshape(n_lat, n_lon)
            Y = coords_flat[:, 1].reshape(n_lat, n_lon)
            xlabel, ylabel = "East (km)", "North (km)"
        else:
            raise ValueError("coord_system must be 'latlon' or 'projected'.")

        vals = cube[mask, :].ravel()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            vals = np.array([0.0, 1.0])

        if vmin is None or vmax is None:
            qlo, qhi = quantile_clip
            vmin_q = float(np.quantile(vals, qlo))
            vmax_q = float(np.quantile(vals, qhi))
            if not np.isfinite(vmin_q) or not np.isfinite(vmax_q) or vmin_q >= vmax_q:
                vmin_q, vmax_q = float(np.nanmin(vals)), float(np.nanmax(vals))
            if vmin is None:
                vmin = vmin_q
            if vmax is None:
                vmax = vmax_q

        if title_prefix is None:
            title_prefix = which

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        pcm = ax.pcolormesh(X, Y, cube[:, :, 0], shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(pcm, ax=ax, label="Intensity")
        title = ax.set_title(f"{title_prefix} — day 1 / {D}")

        def update(frame: int):
            pcm.set_array(cube[:, :, frame].ravel())
            title.set_text(f"{title_prefix} — day {frame + 1} / {D}")
            return (pcm, title)

        anim = FuncAnimation(fig, update, frames=D, interval=interval, blit=False)

        out_dir = os.path.dirname(os.path.abspath(gif_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        if fps is None:
            fps = max(1, int(round(1000 / interval)))

        anim.save(gif_path, writer="pillow", fps=fps)
        plt.close(fig)

        print(f"Saved GIF to: {gif_path}")
        return gif_path
    
    def _moving_average_smooth(self, x, y, window=15):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
    
        ok = np.isfinite(x) & np.isfinite(y)
        x = x[ok]
        y = y[ok]
    
        if x.size < window:
            return x, y  # not enough points
    
        order = np.argsort(x)
        xs = x[order]
        ys = y[order]
    
        kernel = np.ones(int(window)) / float(window)
        ys_smooth = np.convolve(ys, kernel, mode='same')
    
        return xs, ys_smooth

    def extremogram_pairwise(
        self,
        q: float = 0.95,
        lag: int = 0,
        N: int = 92,
        *,
        U_cube: np.ndarray | None = None,
        clip01: bool = True,
        set_diag_one: bool = True,
    ) -> np.ndarray:
        """
        Compute pairwise extremogram matrix for ONE fixed lag:

            chi_ij(lag) = P(U_{t+lag}(j) > q | U_t(i) > q)
        """
        lag = int(lag)
        if lag < 0:
            raise ValueError("lag must be >= 0")
        cube = self.U_cube if U_cube is None else U_cube

        mask_2d = self.grid.membership_mask
        valid_indices = np.argwhere(mask_2d)
        db = np.array([cube[i, j, :] for i, j in valid_indices]).T
        T, S = db.shape

        exceed = (db > q).astype(float)

        sum_joint = np.zeros((S, S), dtype=float)
        sum_marg = np.zeros(S, dtype=float)

        for start in range(0, T, int(N)):
            end = min(start + int(N), T)
            block_len = end - start
            if block_len <= lag:
                continue

            ex_1 = exceed[start:end - lag, :]
            ex_2 = exceed[start + lag:end, :]

            sum_joint += ex_1.T @ ex_2
            sum_marg += ex_1.sum(axis=0)

        denom = np.where(sum_marg == 0.0, np.nan, sum_marg)
        chi = sum_joint / denom[:, None]

        if set_diag_one and lag == 0:
            np.fill_diagonal(chi, 1.0)

        if clip01:
            np.clip(chi, 0.0, 1.0, out=chi)

        return chi

    def plot_extremogram(
        self,
        q: float = 0.95,
        lag: int = 0,
        N: int = 92,
        *,
        title: str | None = None,
        exclude_diagonal: bool = True,
        alpha: float = 0.15,
        s: float = 2.0,
        max_pairs: int | None = None,
        rng: np.random.Generator | None = None,
        return_data: bool = False,
        U_cube2: np.ndarray | None = None,
        label1: str = "cube1",
        label2: str = "cube2",
        color1: str = "grey",
        color2: str = "tab:orange",
        legend: bool = True,
        smooth: bool = True,
        smooth_method: str = "lowess",
        smooth_frac: float = 0.15,
        smooth_it: int = 0,
        smooth_n: int = 250,
        smooth_linewidth: float = 2.0,
        save_path: str | None = None,
    ):
        """
        Scatter plot of extremogram vs distance for one fixed lag.
        """
        rng = rng or np.random.default_rng()

        def _dist_chi_vectors(chi: np.ndarray):
            # dist = self._get_poisson_distance_matrix() if self.spatial_kwargs.get("anisotropic", False) else self.grid.distance_matrix
            dist = self.grid.distance_matrix
            S = dist.shape[0]

            dist_vec = dist.ravel()
            chi_vec = chi.ravel()

            ok = np.isfinite(dist_vec) & np.isfinite(chi_vec)

            if exclude_diagonal:
                diag = np.ones(S * S, dtype=bool)
                diag[np.arange(S) * (S + 1)] = False
                ok &= diag

            dist_vec = dist_vec[ok]
            chi_vec = chi_vec[ok]

            if max_pairs is not None and dist_vec.size > int(max_pairs):
                idx = rng.choice(dist_vec.size, size=int(max_pairs), replace=False)
                dist_vec = dist_vec[idx]
                chi_vec = chi_vec[idx]

            return dist_vec, chi_vec

        def _smooth_curve(x: np.ndarray, y: np.ndarray):
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
        
            ok = np.isfinite(x) & np.isfinite(y)
            x = x[ok]
            y = y[ok]
            if x.size < 10:
                return None, None
        
            # sort once
            order = np.argsort(x)
            xs = x[order]
            ys = y[order]
        
            if smooth_method.lower() == "lowess":
                sm = lowess(ys, xs, frac=float(smooth_frac), it=int(smooth_it), return_sorted=True)
                return sm[:, 0], sm[:, 1]
        
            elif smooth_method.lower() == "moving_average":
                return self._moving_average_smooth(xs, ys, window=100)
        
            else:
                raise ValueError("smooth_method must be 'lowess' or 'moving_average'")

        chi1 = self.extremogram_pairwise(q=q, lag=lag, N=N, U_cube=None)
        dist1, y1 = _dist_chi_vectors(chi1)

        if U_cube2 is not None:
            chi2 = self.extremogram_pairwise(q=q, lag=lag, N=N, U_cube=U_cube2)
            dist2, y2 = _dist_chi_vectors(chi2)
        else:
            chi2 = None
            dist2 = y2 = None

        fig = plt.figure(figsize=(10, 6))
        plt.scatter(dist1, y1, alpha=float(alpha), s=float(s), color=color1, label=label1)

        if U_cube2 is not None:
            plt.scatter(dist2, y2, alpha=float(alpha), s=float(s), color=color2, label=label2)

        if smooth:
            xs1, ys1 = _smooth_curve(dist1, y1)
            if xs1 is not None:
                plt.plot(xs1, ys1, color=color1, linewidth=float(smooth_linewidth), label=f"{label1} (smooth)")

            if U_cube2 is not None:
                xs2, ys2 = _smooth_curve(dist2, y2)
                if xs2 is not None:
                    plt.plot(xs2, ys2, color=color2, linewidth=float(smooth_linewidth), label=f"{label2} (smooth)")

        plt.ylim(0, 1.05)
        plt.xlabel("Distance (km)")
        plt.ylabel(rf"Extremogram $\chi_{{i,j}}$ (lag={int(lag)})")

        if title is None:
            title = f"Pairwise Extremogram Scatter (q={q}, lag={int(lag)})"
        if title != "":
            plt.title(title)

        plt.grid(True, linestyle="--", alpha=0.4)

        if legend and (U_cube2 is not None or smooth):
            plt.legend()

        if save_path is not None:
            out_dir = os.path.dirname(os.path.abspath(save_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            fig.savefig(save_path, format="pdf", bbox_inches="tight")

        plt.show()

        if return_data:
            if U_cube2 is None:
                return dist1, y1, chi1
            return (dist1, y1, chi1), (dist2, y2, chi2)