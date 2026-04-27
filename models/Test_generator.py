import xarray as xr
import numpy as np

from models.SpatialGridClass import SpatialGrid
from models.Zgenerator import DataGenerator  # adjust import to your file/module

# ------------------------
# 1) Load clustering file
# ------------------------
cluster_path = r"C:/Project1/MRI/results/clustering/european_station_clusters.nc"
ds = xr.open_dataset(cluster_path)

print(ds)  # inspect variables

# Pick the variable that contains cluster labels.
# Option A (recommended): set it explicitly once you know the variable name:
# cluster_da = ds["clusters"]

# Option B: auto-pick the first data_var (works if file is simple)
var_name = list(ds.data_vars)[0]
cluster_da = ds[var_name]
print(f"[info] using cluster variable: {var_name!r}")
print(cluster_da)

# ------------------------
# 2) Build grid for cluster 3
# ------------------------
cluster_id = 3
grid = SpatialGrid(cluster_da=cluster_da, cluster_id=cluster_id, crs_target=3035)

# Force-build core properties (and print shapes)
mask = grid.membership_mask
print("[grid] mask shape:", mask.shape, "n_active:", int(mask.sum()))
print("[grid] coords_projected shape:", grid.coords_projected.shape)
print("[grid] distance_matrix shape:", grid.distance_matrix.shape)

# ------------------------
# 3) Build generator + run
# ------------------------
spatial_params = {
    "anisotropic": True,
    "aniso_ratio": 2,
    "aniso_angle": np.pi/4,
    "nonstationary": False,
    "lambda_": None
}
# Example parameters 
gen = DataGenerator(
    grid=grid,
    delta=0.4,
    theta1=800.0,
    theta2=20.0,
    nu=0.8,
    Nyears=171,                         # start small for a quick test
    lags=np.arange(0, 92),
    spatial_kwargs=spatial_params,
    R_model="poisson_heatwave",
    phi=0.8,         # test the new R
    lam_hw=2,
    rho_s_hw=20,
    rho_t_hw=0.2,
    tmax_hw=None,
    rng=np.random.default_rng(0),
)

gen.generate()

print("[gen] Z_cube:", gen.Z_cube.shape, "U_cube:", gen.U_cube.shape)
print("[gen] Z_flat:", gen.Z_flat.shape)
print("[gen] R shape:", None if gen.R is None else gen.R.shape)
print("[gen] Z mean:", gen.mean(), "Z max:", gen.max())

# ------------------------
# 4) Quick sanity checks
# ------------------------
# Check that outside-mask is NaN
outside_nan_fraction = np.mean(np.isnan(gen.Z_cube[~mask]))
print("[check] outside mask NaN fraction:", outside_nan_fraction)

# Check U in [0,1] on valid cells
u_valid = gen.U_cube[mask]
u_valid = u_valid[np.isfinite(u_valid)]
print("[check] U range on valid:", float(u_valid.min()), float(u_valid.max()))

# ------------------------
# 5) Plot a day and save a GIF (optional)
# ------------------------
gen.plot_day(day_idx=0, use_Z=True)
gen.plot_day(day_idx=0, use_Z=False)

# GIF for first 92 days (or full n_days if Nyears>1; your method animates all)
gif_out = r"C:/Project1/MRI/cache/test_cluster3_poissonheatwave_Z_Thresholded.gif"
gen.to_gif(gif_out, which="U", coord_system="latlon", interval=300, cmap="YlOrRd")
print("[done] GIF:", gif_out)

# Look at the extremogram
from models.Spatialstatistics import SpatialStatistics

stats = SpatialStatistics(grid, gen.U_cube)
stats.extremogram(q=0.95, bin_width=100, plot=True,lag_plot=0)


gen.plot_extremogram(
    q=0.95, lag=0,
    U_cube2=cube_F,
    label1="sim data", label2="MRI-2 Factual",
    color1="orange", color2="tab:blue"
)

gen = DataGenerator(
    grid=grid,
    delta=0.99999,
    theta1=800.0,
    theta2=20.0,
    nu=0.8,
    Nyears=100,                         # start small for a quick test
    lags=np.arange(0, 92),
    spatial_kwargs=spatial_params,
    R_model="poisson_heatwave",
    phi=0.8,         # test the new R
    lam_hw=2,
    rho_s_hw=20,
    rho_t_hw=0.2,
    tmax_hw=None
)

U_store = []

from tqdm import tqdm

n_sim = 100 
for i in tqdm(range(n_sim), desc="Simulations"):

    gen.generate()

    U = gen.U_cube
    U_vals = U[~np.isnan(U)]   # remove mask

    U_store.append(U_vals)

# concatenate everything
U_all = np.concatenate(U_store)


plt.figure(figsize=(6,4))

plt.hist(U_all, bins=100, density=True, alpha=0.7)
plt.axhline(1.0, color="red", linestyle="--", label="Uniform density")

plt.xlabel("U")
plt.ylabel("Density")
plt.title("Histogram of pooled U values")
plt.legend()
plt.show()
