# -*- coding: utf-8 -*-
"""
Spatial statistics class for extreme value analysis.

Wraps a SpatialGrid and a U_cube to compute extremogram, madogram, and ATDF.
"""

import numpy as np
from numba import njit
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

class SpatialStatistics:
    def __init__(self, grid, U_cube):
        """
        Parameters
        ----------
        grid : SpatialGrid
            Grid object with coordinates, membership mask, and distance matrix.
        U_cube : ndarray
            Data cube (lat, lon, time) on copula scale [0,1].
        """
        self.grid = grid
        self.U_cube = U_cube

    # --------------------------
    # ATDF
    # --------------------------
    def atdf(self, threshold_quantile=0.95, lag_max=10, days_per_year=92):
        mask_flat = self.grid.membership_mask.ravel()
        U_flat_all = self.U_cube.reshape(self.U_cube.shape[0]*self.U_cube.shape[1],
                                        self.U_cube.shape[2]).T
        U_flat = U_flat_all[:, mask_flat]

        n_rows, n_cols = U_flat.shape
        n_years = n_rows // days_per_year
        denominator = 1.0 - threshold_quantile
        atdf_all = np.zeros((lag_max + 1, n_cols), dtype=np.float64)

        for col in range(n_cols):
            exceedance = (U_flat[:, col] > threshold_quantile).astype(np.float64)
            numerators = np.zeros(lag_max + 1)
            for h in range(lag_max + 1):
                shifted = np.zeros(n_rows)
                if h == 0:
                    shifted[:] = exceedance
                else:
                    shifted[: n_rows - h] = exceedance[h:]
                    shifted[n_rows - h :] = 0.0
                    for y in range(n_years):
                        year_end = (y + 1) * days_per_year
                        shifted[year_end - h : year_end] = 0.0
                numerators[h] = np.sum(exceedance * shifted) / n_rows
            atdf_all[:, col] = numerators / denominator

        return np.mean(atdf_all, axis=1)
    
    def atdf_curvature(self, threshold_quantile=0.95, lag_max=10, days_per_year=92,
                   normalize=False, eps=1e-8):
        """
        Curvature (second finite difference) of the ATDF at small lags.
    
        Computes ATDF theta(h) = P(U_{t+h} > q | U_t > q) (averaged over space),
        then returns the curvature vector:
            curv(h) = theta(h) - 2*theta(h+1) + theta(h+2),  for h = 0..lag_max-2
    
        Parameters
        ----------
        threshold_quantile : float
            Exceedance threshold q on copula scale.
        lag_max : int
            Maximum lag used for ATDF (inclusive). Curvature length will be lag_max-1.
        days_per_year : int
            Block length used inside atdf() to avoid year wrap-around.
        normalize : bool
            If True, return curvature normalized by theta(0) to reduce scale effects:
                curv_norm = curv / (theta(0) + eps)
        eps : float
            Small constant for numerical stability in normalization.
    
        Returns
        -------
        curv : np.ndarray
            Curvature vector of length (lag_max - 1), corresponding to h=0..lag_max-2.
        theta : np.ndarray
            The ATDF values of length (lag_max + 1).
        """
        theta = self.atdf(threshold_quantile=threshold_quantile,
                          lag_max=lag_max,
                          days_per_year=days_per_year)
    
        # second difference: length = (lag_max + 1) - 2 = lag_max - 1
        curv = theta[:-2] - 2.0 * theta[1:-1] + theta[2:]
    
        if normalize:
            curv = curv / (theta[0] + eps) 
        return curv, theta
 

    # --------------------------
    # Madogram
    # --------------------------
    @staticmethod
    @njit
    def _madogram_numba_per_time(U_thresh, ix, iy, bin_flat, n_bins, out_time):
        T = U_thresh.shape[0]
        n_pairs = ix.shape[0]
        n_cells = n_bins * n_bins
        for t in range(T):
            sum_t = np.zeros(n_cells, dtype=np.float32)
            cnt_t = np.zeros(n_cells, dtype=np.float32)
            for k in range(n_pairs):
                v1 = U_thresh[t, ix[k]]
                v2 = U_thresh[t, iy[k]]
                if not np.isnan(v1) and not np.isnan(v2):
                    b = bin_flat[k]
                    sum_t[b] += 0.5 * abs(v1 - v2)
                    cnt_t[b] += 1.0
            for b in range(n_cells):
                if cnt_t[b] > 0:
                    out_time[b] += sum_t[b] / cnt_t[b]

    def madogram(self, cutoff=1000.0, width=100.0, threshold_quantile=0.95):
        mask_flat = self.grid.membership_mask.ravel()
        U_flat_all = self.U_cube.reshape(self.U_cube.shape[0]*self.U_cube.shape[1],
                                        self.U_cube.shape[2]).T
        U_flat = U_flat_all[:, mask_flat]
        coords = self.grid.coords_projected[mask_flat]

        T = U_flat.shape[0]
        threshold = np.quantile(U_flat, threshold_quantile)
        U_thresh = np.where(U_flat >= threshold, U_flat, np.nan).astype(np.float32)

        dx = coords[:, 0][None, :] - coords[:, 0][:, None]
        dy = coords[:, 1][None, :] - coords[:, 1][:, None]
        n_bins = int(np.ceil(2 * cutoff / width)) + 1

        bin_x = np.floor((dx + cutoff + width / 2) / width).astype(np.int32)
        bin_y = np.floor((dy + cutoff + width / 2) / width).astype(np.int32)
        valid = (bin_x >= 0) & (bin_x < n_bins) & (bin_y >= 0) & (bin_y < n_bins)
        ix, iy = np.where(valid)
        bin_flat = (bin_y[ix, iy] * n_bins + bin_x[ix, iy]).astype(np.int32)
        out_time = np.zeros(n_bins * n_bins, dtype=np.float32)

        self._madogram_numba_per_time(U_thresh, ix.astype(np.int32), iy.astype(np.int32),
                                      bin_flat, n_bins, out_time)

        return (out_time / T).reshape(n_bins, n_bins)

    def extremogram(
        self,
        q=0.95,
        lag_day=None,
        N=92,
        bin_width=100,
        plot=False,
        lag_plot=0,
        # --- options kept as in your version ---
        return_iqr=False,
        iqr_lag=0,
        iqr_quantiles=(0.025, 0.975),
        return_cv=False,
        cv_lag=0,
        cv_eps=1e-6,
    ):
        """
        Empirical spatial extremogram χ(h; q) binned by distance.
    
        Definition used (empirical conditional probability, NOT symmetrized):
            χ_ij(h) = P(U_{t+h}(j) > q  |  U_t(i) > q)
    
        Key properties:
          - Values should lie in [0, 1] up to numerical eps.
          - No symmetrization is applied.
          - Block length N is used to avoid year wrap-around (same as before).
    
        Returns
        -------
        dict with keys:
          - "extremogram_by_dist": (n_lags, nbins) mean χ in each distance bin
          - "distance_bin_centers": (nbins,)
          - "lag_day": (n_lags,)
          - if return_iqr:
              "iqr_by_dist": (nbins,) spread in each distance bin for lag=iqr_lag
              "iqr_lag": int
              "iqr_quantiles": np.ndarray shape (2,)
          - if return_cv:
              "cv_by_dist": (nbins,) coefficient of variation in each bin for lag=cv_lag
              "cv_lag": int
              "cv_eps": float
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.ndimage import gaussian_filter1d
    
        # --- extract valid space-time series (unchanged pattern) ---
        mask_2d = self.grid.membership_mask
        valid_indices = np.argwhere(mask_2d)
        db = np.array([self.U_cube[i, j, :] for i, j in valid_indices]).T  # (T, S)
        T, S = db.shape
    
        lag_day = np.asarray(lag_day if lag_day is not None else np.arange(11), dtype=int)
        n_lags = lag_day.size
    
        # Exceedances using global copula threshold q (same as your original function)
        exceed = (db > q).astype(float)  # (T, S)
    
        # --- expensive part: build extremogram matrices once (MODIFIED) ---
        # Now: empirical conditional probability by ROW i, no symmetrization
        avg_extremogram_matrix = np.full((n_lags, S, S), np.nan, dtype=float)
    
        for il, lag in enumerate(lag_day):
            sum_joint = np.zeros((S, S), dtype=float)  # joint exceedance counts
            sum_marg = np.zeros(S, dtype=float)        # conditioning exceedance counts per i
    
            for start in range(0, T, N):
                end = min(start + N, T)
                block_len = end - start
                if block_len <= lag:
                    continue
    
                ex_1 = exceed[start:end - lag, :]   # (block_len-lag, S) = indicator at time t
                ex_2 = exceed[start + lag:end, :]   # (block_len-lag, S) = indicator at time t+lag
    
                sum_joint += ex_1.T @ ex_2          # (S,S): counts of (i at t) AND (j at t+lag)
                sum_marg += ex_1.sum(axis=0)        # (S,):  counts of (i at t)
    
            # Empirical conditional probability:
            # chi_ij = sum_joint_ij / sum_marg_i
            denom = np.where(sum_marg == 0.0, np.nan, sum_marg)  # (S,)
            avg_extremogram_matrix[il] = sum_joint / denom[:, None]
    
            # For lag=0, enforce chi_ii(0)=1 (optional but standard)
            if lag == 0:
                np.fill_diagonal(avg_extremogram_matrix[il], 1.0)
    
            # Numerical safety (optional)
            np.clip(avg_extremogram_matrix[il], 0.0, 1.0, out=avg_extremogram_matrix[il])
    
        # --- distance binning set-up (kept as before) ---
        dist_matrix = self.grid.distance_matrix  # (S,S) for active cells
        maxd = np.nanmax(dist_matrix)
        distance_bins = np.arange(0.0, maxd + bin_width, bin_width)
        bin_centers = (distance_bins[:-1] + distance_bins[1:]) / 2.0
        nbins = len(bin_centers)
    
        flat_dist = dist_matrix.ravel()
        bin_idx = np.digitize(flat_dist, bins=distance_bins, right=False)
    
        extremogram_by_dist = np.full((n_lags, nbins), np.nan, dtype=float)
    
        if return_iqr:
            iqr_by_dist = np.full((nbins,), np.nan, dtype=float)
            qlo, qhi = iqr_quantiles
            qlo = float(qlo)
            qhi = float(qhi)
        else:
            iqr_by_dist = None
    
        cv_by_dist = np.full((nbins,), np.nan) if return_cv else None
    
        # --- cheap part: compute summaries from avg_extremogram_matrix (kept as before) ---
        for il in range(n_lags):
            flat_ext = avg_extremogram_matrix[il].ravel()
    
            for b in range(1, nbins + 1):
                mask_bin = (bin_idx == b)
                if not np.any(mask_bin):
                    continue
    
                vals = flat_ext[mask_bin]
                vals = vals[~np.isnan(vals)]
                if vals.size == 0:
                    continue
    
                mu = float(np.mean(vals))
                extremogram_by_dist[il, b - 1] = mu
    
                if return_iqr and lag_day[il] == iqr_lag:
                    lo, hi = np.quantile(vals, [qlo, qhi])
                    iqr_by_dist[b - 1] = float(hi - lo)
    
                if return_cv and lag_day[il] == cv_lag:
                    sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
                    cv_by_dist[b - 1] = sd / (mu + cv_eps)
    
        # --- optional plot (kept as before, now uses empirical chi values) ---
        if plot:
            lag_idx_to_plot = int(lag_plot)
            dist_plot = dist_matrix.ravel()
            ext_plot = avg_extremogram_matrix[lag_idx_to_plot].ravel()
            plot_mask = ~np.isnan(ext_plot)
    
            plt.figure(figsize=(10, 6))
            plt.scatter(dist_plot[plot_mask], ext_plot[plot_mask],
                        alpha=0.15, s=2, color='grey')
    
            binned_vals = extremogram_by_dist[lag_idx_to_plot]
            valid_bins = ~np.isnan(binned_vals)
            if np.any(valid_bins):
                smoothed_vals = gaussian_filter1d(binned_vals[valid_bins], sigma=1.0)
                plt.plot(bin_centers[valid_bins], smoothed_vals,
                         color='red', linewidth=2.5)
    
            plt.ylim(0, 1.05)
            plt.axhline(y=1.0, color='black', linestyle=':', alpha=0.3)
            plt.xlabel("Distance (km)")
            plt.ylabel(f"Extremogram χ (Lag {lag_day[lag_idx_to_plot]})")
            plt.title(f"Spatial Decay of Extremal Dependence (q={q}, Lag={lag_day[lag_idx_to_plot]})")
            plt.grid(True, linestyle='--', alpha=0.4)
            plt.show()
    
        out = {
            "extremogram_by_dist": extremogram_by_dist,
            "distance_bin_centers": bin_centers,
            "lag_day": lag_day,
        }
    
        if return_iqr:
            out.update({
                "iqr_by_dist": iqr_by_dist,
                "iqr_lag": int(iqr_lag),
                "iqr_quantiles": np.array([qlo, qhi], dtype=float),
            })
    
        if return_cv:
            out.update({
                "cv_by_dist": cv_by_dist,
                "cv_lag": int(cv_lag),
                "cv_eps": float(cv_eps),
            })
    
        return out

    # # --------------------------
    # # Extremogram
    # # --------------------------
    # def extremogram(
    #     self,
    #     q=0.95,
    #     lag_day=None,
    #     N=92,
    #     bin_width=100,
    #     plot=False,
    #     lag_plot=0,
    #     # --- new options ---
    #     return_iqr=False,
    #     iqr_lag=0,
    #     iqr_quantiles=(0.025, 0.975),
    #     return_cv=False,
    #     cv_lag=0,
    #     cv_eps=1e-6
    # ):
    #     """
    #     Compute spatial extremogram χ(h; q) and bin it by distance.
    
    #     This function computes the expensive extremogram matrices once (for all lags),
    #     then can return multiple distance-binned summaries from those same matrices:
    #       - mean extremogram by distance (for each lag)
    #       - optional IQR spread by distance for a chosen lag (default h=0)
    
    #     Parameters
    #     ----------
    #     q : float
    #         Exceedance threshold on the copula scale (since U_cube is Uniform[0,1]).
    #     lag_day : array-like of int, optional
    #         Lags to compute. Defaults to np.arange(11).
    #     N : int
    #         Block size (days per year). Used for blockwise accumulation.
    #     bin_width : float
    #         Distance bin width in km.
    #     plot : bool
    #         If True, plots the scatter and binned mean curve for lag_plot.
    #     lag_plot : int
    #         Index (not value) of lag to plot.
    #     return_iqr : bool
    #         If True, also compute an IQR-by-distance curve for lag = iqr_lag.
    #     iqr_lag : int
    #         Which lag (in days) to use for the IQR computation.
    #     iqr_quantiles : tuple(float, float)
    #         Quantiles used for IQR. Default (0.25, 0.75).
    
    #     Returns
    #     -------
    #     dict with keys:
    #       - "extremogram_by_dist": (n_lags, nbins) mean χ in each distance bin
    #       - "distance_bin_centers": (nbins,)
    #       - "lag_day": (n_lags,)
    #       - if return_iqr:
    #           "iqr_by_dist": (nbins,) IQR(χ) in each distance bin for lag=iqr_lag
    #           "iqr_lag": int
    #           "iqr_quantiles": np.ndarray shape (2,)
    #     """
    #     import numpy as np
    #     import matplotlib.pyplot as plt
    #     from scipy.ndimage import gaussian_filter1d
    
    #     # --- extract valid space-time series ---
    #     mask_2d = self.grid.membership_mask
    #     valid_indices = np.argwhere(mask_2d)
    #     db = np.array([self.U_cube[i, j, :] for i, j in valid_indices]).T  # (T, S)
    #     T, S = db.shape
    
    #     lag_day = np.asarray(lag_day if lag_day is not None else np.arange(11), dtype=int)
    #     n_lags = lag_day.size
    
    #     exceed = (db > q).astype(float)
    #     p_exceed = 1.0 - q
    
    #     # --- expensive part: build extremogram matrices once ---
    #     avg_extremogram_matrix = np.zeros((n_lags, S, S), dtype=float)
    
    #     for il, lag in enumerate(lag_day):
    #         sum_joint = np.zeros((S, S), dtype=float)
    #         n_blocks_count = 0
    
    #         for start in range(0, T, N):
    #             end = min(start + N, T)
    #             block_len = end - start
    #             if block_len <= lag:
    #                 continue
    
    #             ex_1 = exceed[start:end - lag, :]
    #             ex_2 = exceed[start + lag:end, :]
    #             sum_joint += ex_1.T @ ex_2
    #             n_blocks_count += 1
    
    #         # symmetrize
    #         sum_joint = 0.5 * (sum_joint + sum_joint.T)
    
    #         theoretical_denom = n_blocks_count * (N - lag) * p_exceed
    #         if theoretical_denom > 0:
    #             avg_extremogram_matrix[il] = sum_joint / theoretical_denom
    #             if lag == 0:
    #                 np.fill_diagonal(avg_extremogram_matrix[il], 1.0)
    #         else:
    #             avg_extremogram_matrix[il] = np.nan
    
    #     # --- distance binning set-up (done once) ---
    #     dist_matrix = self.grid.distance_matrix
    #     maxd = np.nanmax(dist_matrix)
    #     distance_bins = np.arange(0.0, maxd + bin_width, bin_width)
    #     bin_centers = (distance_bins[:-1] + distance_bins[1:]) / 2.0
    #     nbins = len(bin_centers)
    
    #     flat_dist = dist_matrix.ravel()
    #     bin_idx = np.digitize(flat_dist, bins=distance_bins, right=False)
    
    #     # outputs
    #     extremogram_by_dist = np.full((n_lags, nbins), np.nan, dtype=float)
    
    #     if return_iqr:
    #         iqr_by_dist = np.full((nbins,), np.nan, dtype=float)
    #         qlo, qhi = iqr_quantiles
    #         qlo = float(qlo)
    #         qhi = float(qhi)
    #     else:
    #         iqr_by_dist = None
        
    #     cv_by_dist = np.full((nbins,), np.nan) if return_cv else None

            
    #     # --- cheap part: compute summaries from avg_extremogram_matrix ---
    #     for il in range(n_lags):
    #         flat_ext = avg_extremogram_matrix[il].ravel()
    
    #         for b in range(1, nbins + 1):
    #             mask = (bin_idx == b)
    #             if not np.any(mask):
    #                 continue
    
    #             vals = flat_ext[mask]
    #             vals = vals[~np.isnan(vals)]
    #             if vals.size == 0:
    #                 continue
    
    #             # mean χ by distance (for every lag)
    #             # mean χ (needed for both output and CV)
    #             mu = np.mean(vals)
    #             extremogram_by_dist[il, b-1] = mu
            
    
    #             # IQR only for chosen lag (typically 0)
    #             if return_iqr and lag_day[il] == iqr_lag:
    #                 lo, hi = np.quantile(vals, [qlo, qhi])
    #                 iqr_by_dist[b - 1] = hi - lo
                
    #             # NEW: CV (lag 0 only)
    #             if return_cv and lag_day[il] == cv_lag:
    #                 sd = np.std(vals, ddof=1) if vals.size > 1 else 0.0
    #                 cv_by_dist[b-1] = sd / (mu + cv_eps)
    
    #     # --- optional plot (same as before, uses mean curve) ---
    #     if plot:
    #         lag_idx_to_plot = lag_plot
    #         dist_plot = dist_matrix.ravel()
    #         ext_plot = avg_extremogram_matrix[lag_idx_to_plot].ravel()
    #         plot_mask = ~np.isnan(ext_plot)
    
    #         plt.figure(figsize=(10, 6))
    #         plt.scatter(dist_plot[plot_mask], ext_plot[plot_mask], alpha=0.15, s=2, color='grey')
    
    #         binned_vals = extremogram_by_dist[lag_idx_to_plot]
    #         valid_bins = ~np.isnan(binned_vals)
    #         if np.any(valid_bins):
    #             smoothed_vals = gaussian_filter1d(binned_vals[valid_bins], sigma=1.0)
    #             plt.plot(bin_centers[valid_bins], smoothed_vals, color='red', linewidth=2.5)
    
    #         plt.ylim(0, 1.05)
    #         plt.axhline(y=1.0, color='black', linestyle=':', alpha=0.3)
    #         plt.xlabel("Distance (km)")
    #         plt.ylabel(f"Extremogram χ (Lag {lag_day[lag_idx_to_plot]})")
    #         plt.title(f"Spatial Decay of Extremal Dependence (q={q}, Lag={lag_day[lag_idx_to_plot]})")
    #         plt.grid(True, linestyle='--', alpha=0.4)
    #         plt.show()
    
    #     out = {
    #         "extremogram_by_dist": extremogram_by_dist,
    #         "distance_bin_centers": bin_centers,
    #         "lag_day": lag_day,
    #     }
    
    #     if return_iqr:
    #         out.update({
    #             "iqr_by_dist": iqr_by_dist,
    #             "iqr_lag": int(iqr_lag),
    #             "iqr_quantiles": np.array([qlo, qhi], dtype=float),
    #         })
            
    #     if return_cv:
    #         out.update({
    #             "cv_by_dist":cv_by_dist,
    #             "cv_lag": int(cv_lag),
    #             "cv_eps": float(cv_eps)
    #             })


    
    #     return out

    def spread_extremogram(self, q=0.95, lag=0, N=92, bin_width=100, plot=True):
            """
            Computes the distribution (0.1, 0.5, 0.9 quantiles) of the extremogram 
            over distance bins for a specific lag. Matches R 'by_quantile' logic.
            """
            mask_2d = self.grid.membership_mask
            valid_indices = np.argwhere(mask_2d)
            # Extract time series for valid spatial points: (Time, Space)
            db = np.array([self.U_cube[i, j, :] for i, j in valid_indices]).T
            T, S = db.shape
            
            # 1. Compute marginal thresholds and exceedances
            q_thresholds = np.quantile(db, q, axis=0)
            exceed = (db > q_thresholds).astype(float)
    
            # 2. Accumulate joint and marginal exceedances across blocks (Years)
            sum_joint = np.zeros((S, S))
            sum_marginal = np.zeros(S)
            
            for start in range(0, T, N):
                end = min(start + N, T)
                if (end - start) <= lag:
                    continue
                
                ex_1 = exceed[start : end - lag, :]
                ex_2 = exceed[start + lag : end, :]
                
                sum_joint += (ex_1.T @ ex_2)
                sum_marginal += ex_1.sum(axis=0)
    
            # 3. Compute Extremogram Matrix: rho = P(A_s2 | A_s1)
            # Avoid division by zero for locations with no exceedances
            denom = np.where(sum_marginal == 0, np.nan, sum_marginal)
            avg_ext_matrix = sum_joint / denom[:, np.newaxis]
            
            if lag == 0:
                np.fill_diagonal(avg_ext_matrix, 1.0)
    
            # 4. Binning by Distance
            dist_matrix = self.grid.distance_matrix # Shape (S, S)
            maxd = np.nanmax(dist_matrix)
            distance_bins = np.arange(0.0, maxd + bin_width, bin_width)
            bin_centers = (distance_bins[:-1] + distance_bins[1:]) / 2.0
            nbins = len(bin_centers)
            
            flat_dist = dist_matrix.ravel()
            flat_ext = avg_ext_matrix.ravel()
            bin_idx = np.digitize(flat_dist, bins=distance_bins)
            
            # 5. Compute Quantiles per Bin
            # quantile_matrix: [Bin, [Q10, Q50, Q90]]
            quantile_matrix = np.full((nbins, 3), np.nan)
            
            for b in range(1, nbins + 1):
                mask = (bin_idx == b)
                vals = flat_ext[mask]
                vals = vals[~np.isnan(vals)]
                if vals.size > 0:
                    quantile_matrix[b-1, :] = np.quantile(vals, [0.1, 0.5, 0.9])
            
            if plot:
                self._plot_spread(bin_centers, quantile_matrix, q, lag)
    
            return {
                "distance": bin_centers,
                "quantiles": quantile_matrix, # Columns: 0.1, 0.5, 0.9
                "labels": ["Q10", "Q50", "Q90"]
            }
        
    def _plot_spread(self, bin_centers, quantile_matrix, q, lag):
            """Helper to visualize the extremal spread with distinct lines."""
            plt.figure(figsize=(10, 6))
            
            # Mask NaNs for plotting
            valid = ~np.isnan(quantile_matrix[:, 1])
            x = bin_centers[valid]
            q10 = quantile_matrix[valid, 0]
            q50 = quantile_matrix[valid, 1]
            q90 = quantile_matrix[valid, 2]
    
            # Plot three individual lines
            plt.plot(x, q90, color='blue', linestyle='--', lw=1.5, label='Q90 (90th percentile)')
            plt.plot(x, q50, color='black', linestyle='-',  lw=2.5, label='Q50 (Median)')
            plt.plot(x, q10, color='red',  linestyle='--', lw=1.5, label='Q10 (10th percentile)')
            
            # Formatting
            plt.ylim(0, 1.05)
            plt.xlabel("Distance (km)")
            plt.ylabel(r"Extremogram $\chi$ (Lag " + str(lag) + ")")
            plt.title(f"Extremal Dependence Quantiles over Distance (q={q}, Lag={lag})")
            plt.legend(loc='upper right')
            plt.grid(True, linestyle=':', alpha=0.6)
            
            # Add a horizontal line at the threshold level (theoretical independence)
            plt.axhline(y=1-q, color='gray', linestyle='-.', alpha=0.5, label='Random level (1-q)')
            
            plt.show()
