# -*- coding: utf-8 -*-
"""
Created on Mon Dec 29 06:55:25 2025

@author: kgasser
"""
import pymc as pm
import pymc_extras.distributions as pmx
import pytensor.tensor as pt
import numpy as np
import arviz as az
import matplotlib.pyplot as plt
from typing import Dict, Any

class SpatialGEVModel:
    def __init__(self, data: Dict[str, Any]):
        """Initialize with data dictionary from pickle."""
        self.M_n = data["annual_max"]
        self.gmst = data["gmst"]
        self.W = data["W"]
        self.lons = data["lons"]
        self.lats = data["lats"]
        
        self.n_years, self.n_stations = self.M_n.shape
        self.trace = None
        self.model = None
        
        self._prepare_data()

    def _prepare_data(self):
        """Handle flattening and masking of data."""
        # Flatten COLUMN-FIRST ('F') to group by station correctly
        M_n_flat = self.M_n.flatten(order='F') 
        station_idx = np.repeat(np.arange(self.n_stations), self.n_years)
        gmst_flat = np.tile(self.gmst, self.n_stations)

        mask = ~np.isnan(M_n_flat)
        self.M_n_clean = M_n_flat[mask]
        self.station_idx_clean = station_idx[mask]
        self.gmst_clean = gmst_flat[mask]
        
        self.mean_val = np.nanmean(self.M_n_clean)
        self.std_val = np.nanstd(self.M_n_clean)

    def build_model(self):
        """Define the PyMC model structure."""
        with pm.Model(coords={"station": np.arange(self.n_stations)}) as self.model:
            # --- Hyper-priors (Smoothing Scales) ---
            s_mu0 = pm.HalfNormal("s_mu0", sigma=self.mean_val * 0.1)
            s_mu1 = pm.HalfNormal("s_mu1", sigma=1.0)
            s_sig0 = pm.HalfNormal("s_sig0", sigma=0.5)
            s_sig1 = pm.HalfNormal("s_sig1", sigma=0.5)
            s_xi = pm.HalfNormal("s_xi", 0.1)

            # --- Global Hyper-parameters ---
            mu0_g = pm.Normal("mu0_global", mu=self.mean_val, sigma=self.std_val)
            mu1_g = pm.Normal("mu1_global", mu=0.0, sigma=2.0)
            sig0_g = pm.Normal("sig0_global", mu=np.log(self.std_val), sigma=1.0)
            sig1_g = pm.Normal("sig1_global", mu=0.0, sigma=1.0)
            xi_g = pm.TruncatedNormal("xi_global", mu=0.0, sigma=0.1, lower=-0.4, upper=0.4)

            # --- ICAR Random Effects ---
            mu0_raw = pm.ICAR("mu0_raw", W=self.W, dims="station")
            mu1_raw = pm.ICAR("mu1_raw", W=self.W, dims="station")
            sig0_raw = pm.ICAR("sig0_raw", W=self.W, dims="station")
            sig1_raw = pm.ICAR("sig1_raw", W=self.W, dims="station")
            xi_raw = pm.ICAR("xi_raw", W=self.W, dims="station")

            # --- Station-Specific Parameters ---
            mu0_s = pm.Deterministic("mu0_s", mu0_g + mu0_raw * s_mu0, dims="station")
            mu1_s = pm.Deterministic("mu1_s", mu1_g + mu1_raw * s_mu1, dims="station")
            sig0_s = pm.Deterministic("sig0_s", sig0_g + sig0_raw * s_sig0, dims="station")
            sig1_s = pm.Deterministic("sig1_s", sig1_g + sig1_raw * s_sig1, dims="station")
            xi_s = pm.Deterministic("xi_s", xi_g + xi_raw * s_xi, dims="station")

            # --- Likelihood Parameters ---
            idx = self.station_idx_clean
            mu_p = mu0_s[idx] + mu1_s[idx] * self.gmst_clean
            sig_p = pt.exp(sig0_s[idx] + sig1_s[idx] * self.gmst_clean)
            xi_p = xi_s[idx]

            pmx.GenExtreme("gev", mu=mu_p, sigma=sig_p, xi=xi_p, observed=self.M_n_clean)
        
        return self.model

    def fit(self, draws=1000, tune=1000, chains=4, random_seed=49):
        """Execute sampling."""
        if self.model is None:
            self.build_model()
            
        with self.model:
            self.trace = pm.sample(
                draws=draws, tune=tune, chains=chains, 
                target_accept=0.95, init="jitter+adapt_diag", 
                random_seed=random_seed
            )
        return self.trace

    def save_results(self, filename="spatial_gev_results.nc"):
        az.to_netcdf(self.trace, filename)

    # --- Plotting Methods ---

    def plot_spatial_param(self, var_name="mu0_s", cmap="viridis"):
        """Generate a 2D spatial heatmap for a specific parameter."""
        means = self.trace.posterior[var_name].mean(dim=["chain", "draw"]).values
        
        unique_lons = np.sort(np.unique(self.lons))
        unique_lats = np.sort(np.unique(self.lats))
        grid = np.full((len(unique_lats), len(unique_lons)), np.nan)

        for i in range(len(self.lons)):
            lon_idx = np.where(unique_lons == self.lons[i])[0][0]
            lat_idx = np.where(unique_lats == self.lats[i])[0][0]
            grid[lat_idx, lon_idx] = means[i]

        plt.figure(figsize=(12, 7))
        plt.pcolormesh(unique_lons, unique_lats, grid, cmap=cmap, shading='auto')
        plt.colorbar(label=f"Posterior Mean of {var_name}")
        plt.title(f"Spatial Distribution of {var_name}")
        plt.show()

    # def plot_qq(self):
    #     """Global Bayesian Q-Q Plot with uncertainty bands."""
    #     n_subs = 1000
    #     post_stacked = az.extract(self.trace, num_samples=n_subs)
    #     plt.figure(figsize=(8, 8))

    #     for s in range(n_subs):
    #         resids = []
    #         m0, m1 = post_stacked["mu0_s"].isel(sample=s).values, post_stacked["mu1_s"].isel(sample=s).values
    #         s0, s1 = post_stacked["sig0_s"].isel(sample=s).values, post_stacked["sig1_s"].isel(sample=s).values
    #         xi = post_stacked["xi_s"].isel(sample=s).values

    #         for i in range(self.n_stations):
    #             mask = ~np.isnan(self.M_n[:, i])
    #             y, g = self.M_n[mask, i], self.gmst[mask]
    #             mut = m0[i] + m1[i] * g
    #             sigt = np.exp(s0[i] + s1[i] * g)
    #             resids.extend((1/xi[i]) * np.log1p(xi[i] * (y - mut) / sigt))

    #         resids = np.sort(resids)
    #         t_q = -np.log(-np.log(np.arange(1, len(resids)+1)/(len(resids)+1)))
    #         plt.plot(t_q, resids, color='teal', alpha=0.1, lw=0.8)
    #     max_q = t_q.max()
    #     plt.plot([0, max_q], [0, max_q], 'r--', label='1:1 Line')
    #     plt.title("Bayesian Q-Q Plot (Standardized Residuals)")
    #     plt.show()
    def plot_qq(self, n_subs=200, hdi=0.95):
        """Bayesian Q-Q Plot with 95% credible interval band."""
        post_stacked = az.extract(self.trace, num_samples=n_subs)
    
        all_resids = []
    
        for s in range(n_subs):
            resids = []
            m0 = post_stacked["mu0_s"].isel(sample=s).values
            m1 = post_stacked["mu1_s"].isel(sample=s).values
            s0 = post_stacked["sig0_s"].isel(sample=s).values
            s1 = post_stacked["sig1_s"].isel(sample=s).values
            xi = post_stacked["xi_s"].isel(sample=s).values
    
            for i in range(self.n_stations):
                mask = ~np.isnan(self.M_n[:, i])
                y, g = self.M_n[mask, i], self.gmst[mask]
                mut = m0[i] + m1[i] * g
                sigt = np.exp(s0[i] + s1[i] * g)
    
                # same residual transform you already use
                resids.extend((1 / xi[i]) * np.log1p(xi[i] * (y - mut) / sigt))
    
            resids = np.sort(np.asarray(resids))
            all_resids.append(resids)
    
        all_resids = np.vstack(all_resids)  # shape: (n_subs, N)
    
        # theoretical Gumbel quantiles (same N for all)
        N = all_resids.shape[1]
        t_q = -np.log(-np.log(np.arange(1, N + 1) / (N + 1)))
    
        # 95% credible interval across posterior draws
        alpha = (1.0 - hdi) / 2.0
        lo = np.quantile(all_resids, alpha, axis=0)
        med = np.quantile(all_resids, 0.5, axis=0)
        hi = np.quantile(all_resids, 1.0 - alpha, axis=0)
    
        plt.figure(figsize=(8, 8))
        plt.fill_between(t_q, lo, hi, alpha=0.25, label=f"{int(hdi*100)}% credible interval")
        plt.plot(t_q, med, lw=2, label="Posterior median")
    
        # 1:1 line spanning the full range
        max_q = t_q.max()
        plt.plot([0, max_q], [0, max_q], "r--", label="1:1 Line")
    
        plt.title("Bayesian Q-Q Plot (Standardized Residuals)")
        plt.xlabel("Theoretical Gumbel Quantiles")
        plt.ylabel("Residual Quantiles")
        plt.legend()
        plt.grid(True, alpha=0.2)
        plt.show()
    def plot_qq_ppc(self, n_subs=200, hdi=0.95, random_seed=123,show=True):
        """
        Posterior predictive Q-Q envelope:
        simulate y_rep from the fitted model, compute residual QQ curves,
        then plot median + 95% envelope against the 1:1 line.
        """
        rng = np.random.default_rng(random_seed)
        post = az.extract(self.trace, num_samples=n_subs)
    
        # observed residuals (one curve) using posterior median parameters
        m0 = self.trace.posterior["mu0_s"].mean(dim=["chain","draw"]).values
        m1 = self.trace.posterior["mu1_s"].mean(dim=["chain","draw"]).values
        s0 = self.trace.posterior["sig0_s"].mean(dim=["chain","draw"]).values
        s1 = self.trace.posterior["sig1_s"].mean(dim=["chain","draw"]).values
        xi = self.trace.posterior["xi_s"].mean(dim=["chain","draw"]).values
    
        res_obs = []
        for i in range(self.n_stations):
            mask = ~np.isnan(self.M_n[:, i])
            y, g = self.M_n[mask, i], self.gmst[mask]
            mut = m0[i] + m1[i] * g
            sigt = np.exp(s0[i] + s1[i] * g)
            # xi->0 stability
            if np.abs(xi[i]) < 1e-6:
                res_obs.extend((y - mut) / sigt)
            else:
                res_obs.extend((1/xi[i]) * np.log1p(xi[i] * (y - mut) / sigt))
        res_obs = np.sort(np.asarray(res_obs))
        N = res_obs.size
        t_q = -np.log(-np.log(np.arange(1, N + 1) / (N + 1)))
    
        # posterior predictive QQ curves
        all_rep = []
    
        for s in range(n_subs):
            m0 = post["mu0_s"].isel(sample=s).values
            m1 = post["mu1_s"].isel(sample=s).values
            s0 = post["sig0_s"].isel(sample=s).values
            s1 = post["sig1_s"].isel(sample=s).values
            xi = post["xi_s"].isel(sample=s).values
    
            res_rep = []
            for i in range(self.n_stations):
                mask = ~np.isnan(self.M_n[:, i])
                g = self.gmst[mask]
                mut = m0[i] + m1[i] * g
                sigt = np.exp(s0[i] + s1[i] * g)
    
                # --- simulate replicated data from GEV ---
                # Use pmx.GenExtreme RNG via inverse CDF manually:
                u = rng.uniform(size=mut.size)
    
                # xi ~ 0 => Gumbel
                if np.abs(xi[i]) < 1e-6:
                    y_rep = mut - sigt * np.log(-np.log(u))
                    res_rep.extend((y_rep - mut) / sigt)
                else:
                    y_rep = mut + (sigt/xi[i]) * ( (-np.log(u))**(-xi[i]) - 1.0 )
                    res_rep.extend((1/xi[i]) * np.log1p(xi[i] * (y_rep - mut) / sigt))
    
            res_rep = np.sort(np.asarray(res_rep))
    
            # make sure same length as observed (should match, but safe)
            if res_rep.size != N:
                m = min(res_rep.size, N)
                res_rep = res_rep[:m]
            all_rep.append(res_rep)
    
        all_rep = np.vstack(all_rep)
    
        alpha = (1.0 - hdi) / 2.0
        lo = np.quantile(all_rep, alpha, axis=0)
        med = np.quantile(all_rep, 0.5, axis=0)
        hi = np.quantile(all_rep, 1.0 - alpha, axis=0)
    
        plt.figure(figsize=(8, 8))
        plt.fill_between(t_q, lo, hi, alpha=0.25, label=f"{int(hdi*100)}% PPC envelope")
        plt.plot(t_q, med, lw=2, label="Replicated median")
        plt.scatter(
            t_q, res_obs,
            color="black",
            s=12,
            alpha=0.8,
            label="Observed (posterior mean standardization)"
        )
        max_q = t_q.max()
        plt.plot([0, max_q], [0, max_q], "r--", label="1:1 Line")
        plt.title("Posterior Predictive Q-Q Plot (Standardized Residuals)")
        plt.xlabel("Theoretical Gumbel Quantiles")
        plt.ylabel("Residual Quantiles")
        plt.legend()
        plt.grid(True, alpha=0.2)
        if show:
            plt.show()




    def summary(self):
        """Display summary statistics for global and smoothing parameters."""
        params = ["mu0_global", "mu1_global", "sig0_global", "xi_global", 
                  "s_mu0", "s_mu1", "s_sig0", "s_xi"]
        return az.summary(self.trace, var_names=params)[["mean", "sd", "hdi_3%", "hdi_97%", "r_hat"]]
    
    def plot_trace(self, var_names=None,show=True):
        """General MCMC convergence plots."""
        if var_names is None:
            var_names = ["mu0_global", "mu1_global", "sig0_global", "sig1_global", 
                         "s_mu0", "s_mu1", "s_sig0", "s_sig1", "s_xi"]
        az.plot_trace(self.trace, var_names=var_names, compact=True)
        plt.tight_layout()
        if show:
            plt.show()
        
    def plot_global_trend(self, param="mu1_global", color='forestgreen'):
        """
        Plots the posterior density for the specified global trend.
        param: 'mu1_global' or 'sig1_global'
        """
        var_name = f"{param}_global"
        plt.figure(figsize=(8, 5))
        az.plot_posterior(self.trace, var_names=[var_name], hdi_prob=0.95, color=color)
        
        label = "Location ($\mu$)" if param == "mu1" else "Log-Scale ($\sigma$)"
        plt.title(f"Global Warming Impact on {label}\n(Average across all stations)")
        plt.show()
        
    def get_posterior_samples(self, var_name, flatten=True):
        """
        Directly access raw posterior draws for any variable.
        Returns a numpy array.
        """
        samples = self.trace.posterior[var_name]
        if flatten:
            # Combines chains and draws into one dimension
            return samples.values.reshape(-1, *samples.shape[2:])
        return samples.values