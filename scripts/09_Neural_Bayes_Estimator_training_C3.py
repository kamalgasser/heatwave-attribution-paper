# -*- coding: utf-8 -*-
"""
Created on Mon Jan  5 04:53:46 2026
@author: kgasser
"""

import os
import math
import pickle
import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, MaxPooling2D, Flatten,
    Dense, Dropout, concatenate, Lambda, Conv1D, GlobalAveragePooling1D,
    Reshape, Activation
)
from tensorflow.keras.models import Model

# -----------------------
# Paths + split sizes
# -----------------------
path = r"C:\Users\kgasser\training_data_mri\MRI_data_cluster_3.h5"

n_total_use = 501000
n_train     = 499000
n_val       = 1000

# Output/save directory
save_dir = r"C:/Project1/MRI/results/BayesEstimator/model"
os.makedirs(save_dir, exist_ok=True)

# -----------------------
# GPU config
# -----------------------
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print(f"Using GPU: {[device.name for device in physical_devices]}")
    except RuntimeError as e:
        print(f"Error setting GPU memory growth: {e}")
else:
    print("No GPU detected, using CPU.")

# -----------------------
# Model
# -----------------------
eps = 1e-6
a_val = float(np.log(eps / (1 - eps)))
b_val = float(np.log((1 - eps) / eps))

def build_model(
    grid_input_shape,
    vario_map_input_shape,
    spread_extrem_input_shape,
    atdf_input_shape,
    iqr_input_shape,
    output_dim=6,
    # a=a_val,
    # b=b_val
):
    # === Branch 1
    grid_input = Input(shape=grid_input_shape, name="grid_input")
    x1 = Conv2D(128, (3, 3), padding="same", activation="relu")(grid_input)
    x1 = BatchNormalization()(x1)
    x1 = MaxPooling2D((2, 2))(x1)

    x1 = Conv2D(64, (3, 3), padding="same", activation="relu")(x1)
    x1 = BatchNormalization()(x1)
    x1 = MaxPooling2D((2, 2))(x1)

    x1 = Conv2D(32, (3, 3), padding="same", activation="relu")(x1)
    x1 = BatchNormalization()(x1)
    x1 = Flatten()(x1)

    # === Branch 2
    vario_map_input = Input(shape=vario_map_input_shape, name="vario_map_input")
    x2 = Conv2D(64, 3, padding="same", activation="relu")(vario_map_input)
    x2 = BatchNormalization()(x2)
    x2 = MaxPooling2D()(x2)
    x2 = Flatten()(x2)

    # === Branch 3
    spread_extrem_input = Input(shape=spread_extrem_input_shape, name="spread_extrem_input")
    x3 = Conv2D(64, 3, padding="same", activation="relu")(spread_extrem_input)
    x3 = BatchNormalization()(x3)
    x3 = MaxPooling2D()(x3)
    x3 = Flatten()(x3)

    # === Branch 4
    atdf_input = Input(shape=atdf_input_shape, name="atdf_input")  # (11,)
    atdf_seq = Reshape((atdf_input_shape[0], 1), name="atdf_seq")(atdf_input)  # (11, 1)

    x4 = Conv1D(32, kernel_size=3, padding="same", name="atdf_conv1")(atdf_seq)
    x4 = BatchNormalization(name="atdf_bn1")(x4)
    x4 = Activation("relu", name="atdf_relu1")(x4)
    x4 = Conv1D(32, kernel_size=3, padding="same", name="atdf_conv2")(x4)
    x4 = BatchNormalization(name="atdf_bn2")(x4)
    x4 = Activation("relu", name="atdf_relu2")(x4)
    x4 = GlobalAveragePooling1D(name="atdf_gap")(x4)

    # === Branch 5
    iqr_input = Input(shape=iqr_input_shape, name="iqr_input")  # (21, 1) or similar

    x5 = Conv1D(32, kernel_size=3, padding="same", name="iqr_conv1")(iqr_input)
    x5 = BatchNormalization(name="iqr_bn1")(x5)
    x5 = Activation("relu", name="iqr_relu1")(x5)

    x5 = Conv1D(32, kernel_size=3, padding="same", dilation_rate=2, name="iqr_conv_dil2")(x5)
    x5 = BatchNormalization(name="iqr_bn2")(x5)
    x5 = Activation("relu", name="iqr_relu2")(x5)

    x5 = GlobalAveragePooling1D(name="iqr_gap")(x5)

    merged = concatenate([x1, x2, x3, x4, x5])

    x = Dense(256, activation="relu")(merged)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dense(64, activation="relu")(x)

    # bounded logit-delta head in [a,b]
    # theta_logit_eps_raw = Dense(1, activation="linear", name="theta_logit_eps_raw")(x)
    # u01 = Activation("sigmoid", name="u01")(theta_logit_eps_raw)
    # theta_logit_eps_hat = Lambda(lambda u: a + (b - a) * u, name="theta_logit_eps_hat")(u01)

    # others_out = Dense(output_dim - 1, activation="linear", name="others")(x)
    # output = concatenate([theta_logit_eps_hat, others_out], name="params_out")
    output = Dense(output_dim, activation="linear", name="params_out")(x)

    return Model(
        inputs=[grid_input, vario_map_input, spread_extrem_input, atdf_input, iqr_input],
        outputs=output
    )

# -----------------------
# Custom loss
# -----------------------
EPS = 1e-6
DELTA0 = 0.1
ALPHA = 1.5
TAU_Z = 0.5
OTHER_W = 1.0

delta0_clipped = float(np.clip(DELTA0, EPS, 1.0 - EPS))
Z0 = float(np.log(delta0_clipped / (1.0 - delta0_clipped)))  # logit(delta0)

def loss_weighted_mae_logitdelta(y_true, y_pred):
    z_true = y_true[:, 0]
    z_pred = y_pred[:, 0]

    z0 = tf.cast(Z0, y_true.dtype)
    alpha = tf.cast(ALPHA, y_true.dtype)
    tau_z = tf.cast(TAU_Z, y_true.dtype)

    w = 1.0 + alpha * tf.sigmoid((z0 - z_true) / tau_z)
    w = w / (tf.reduce_mean(w) + 1e-8)  # normalize to mean(w)=1

    mae_delta = w * tf.abs(z_pred - z_true)
    mae_others = tf.reduce_mean(tf.abs(y_pred[:, 1:] - y_true[:, 1:]), axis=-1)

    return tf.reduce_mean(mae_delta + tf.cast(OTHER_W, y_true.dtype) * mae_others)

# -----------------------
# Figure out how much data we can use, and shapes
# -----------------------
with h5py.File(path, "r") as f:
    N_file = f["targets"].shape[0]
    N_use = min(N_file, n_total_use)

if N_use < (n_train + n_val):
    raise ValueError(
        f"Not enough samples: requested train+val={n_train+n_val}, "
        f"but only N_use={N_use} available (file has {N_file})."
    )

holdout = max(0, N_use - (n_train + n_val))
print(f"N_file={N_file} | N_use={N_use}")
print(f"Train={n_train} | Val={n_val} | Holdout={holdout}")

# get shapes (cheap)
with h5py.File(path, "r") as f:
    grid_shape   = f["grid_input"].shape[1:]
    vario_shape  = f["vario_map_input"].shape[1:]
    spread_shape = f["spread_extrem_input"].shape[1:]
    atdf_shape   = f["atdf_input"].shape[1:]
    iqr_shape    = f["iqr_input"].shape[1:]
    y_shape      = f["targets"].shape[1:]

print("=== HDF5 dataset shapes ===")
with h5py.File(path, "r") as f:
    for key in f.keys():
        print(f"{key:20s} -> {f[key].shape}")

# -----------------------
# Build + compile
# -----------------------
model = build_model(
    grid_input_shape=grid_shape,
    vario_map_input_shape=vario_shape,
    spread_extrem_input_shape=spread_shape,
    atdf_input_shape=atdf_shape,
    iqr_input_shape=iqr_shape,
    output_dim=8
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    # loss=loss_weighted_mae_logitdelta,
    loss='mse',
    metrics=[tf.keras.metrics.MeanSquaredError(name="mse")]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(save_dir, "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=10,
        min_lr=1e-6
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    ),
]

# -----------------------
# Streaming HDF5 -> tf.data
# -----------------------
BATCH = 256
AUTOTUNE = tf.data.AUTOTUNE

def h5_batch_generator(path, start, stop, batch_size):
    # IMPORTANT: open file INSIDE generator so each worker/thread has its own handle
    with h5py.File(path, "r") as f:
        i = start
        while i < stop:
            j = min(i + batch_size, stop)
            Xg  = f["grid_input"][i:j].astype(np.float32)
            Xm  = f["vario_map_input"][i:j].astype(np.float32)
            Xs  = f["spread_extrem_input"][i:j].astype(np.float32)
            Xa  = f["atdf_input"][i:j].astype(np.float32)
            Xiq = f["iqr_input"][i:j].astype(np.float32)
            y   = f["targets"][i:j].astype(np.float32)
            yield (Xg, Xm, Xs, Xa, Xiq), y
            i = j

output_signature = (
    (
        tf.TensorSpec(shape=(None,) + grid_shape,   dtype=tf.float32),
        tf.TensorSpec(shape=(None,) + vario_shape,  dtype=tf.float32),
        tf.TensorSpec(shape=(None,) + spread_shape, dtype=tf.float32),
        tf.TensorSpec(shape=(None,) + atdf_shape,   dtype=tf.float32),
        tf.TensorSpec(shape=(None,) + iqr_shape,    dtype=tf.float32),
    ),
    tf.TensorSpec(shape=(None,) + y_shape, dtype=tf.float32),
)

train_ds = tf.data.Dataset.from_generator(
    lambda: h5_batch_generator(path, 0, n_train, BATCH),
    output_signature=output_signature
).repeat().prefetch(AUTOTUNE)

val_ds = tf.data.Dataset.from_generator(
    lambda: h5_batch_generator(path, n_train, n_train + n_val, BATCH),
    output_signature=output_signature
).repeat().prefetch(AUTOTUNE)

steps_per_epoch = math.ceil(n_train / BATCH)
val_steps       = math.ceil(n_val / BATCH)

# -----------------------
# Train (ONE training call)
# -----------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    steps_per_epoch=steps_per_epoch,
    validation_steps=val_steps,
    epochs=200,
    callbacks=callbacks,
    verbose=1
)

# -----------------------
# Save model + history
# -----------------------
model.save(os.path.join(save_dir, "BayesEstimator_C3.keras"))

with open(os.path.join(save_dir, "training_history_C3.pkl"), "wb") as f:
    pickle.dump(history.history, f)

history_df = pd.DataFrame(history.history)
history_df.to_csv(os.path.join(save_dir, "training_history_C3.csv"), index=False)

# -----------------------
# Plot training curves
# -----------------------
plt.figure(figsize=(8,5))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# Holdout plots (ALL colored by true δ) + save as PDF with _C3
# Omega: overlay orange where true η < 1.5
# ============================================================
# save_plot = r"C:/Project1/MRI/results/plots/plots_neural_bayes_training/poisson_model"

# plots_dir = os.path.join(save_dir, "plots")
plots_dir=r"C:/Project1/MRI/results/plots/plots_neural_bayes_training/poisson_model"
os.makedirs(plots_dir, exist_ok=True)

ho_start = n_train + n_val
ho_stop  = n_train + n_val + holdout

if holdout <= 0:
    print("No holdout samples available to plot.")
else:
    # ---- Load holdout
    with h5py.File(path, "r") as f:
        Xg_ho  = f["grid_input"][ho_start:ho_stop].astype(np.float32)
        Xm_ho  = f["vario_map_input"][ho_start:ho_stop].astype(np.float32)
        Xs_ho  = f["spread_extrem_input"][ho_start:ho_stop].astype(np.float32)
        Xa_ho  = f["atdf_input"][ho_start:ho_stop].astype(np.float32)
        Xiq_ho = f["iqr_input"][ho_start:ho_stop].astype(np.float32)
        y_ho   = f["targets"][ho_start:ho_stop].astype(np.float32)

    # ---- Predict on holdout (logit space)
    y_pred = model.predict([Xg_ho, Xm_ho, Xs_ho, Xa_ho, Xiq_ho], verbose=0)

    # ---- Inverse transform
    # [delta, theta1, theta2, aniso_angle, aniso_ratio,lam_p,rho_s,rho_t]
    th_min = np.array([0.0,   50.0,  1.0,   0.0,  1.0,  0,   10, 0.1])
    th_max = np.array([1.0, 1000.0, 30.0, np.pi,    5,  5,  400,  15])
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    y_pred_sig = sigmoid(y_pred)
    y_true_sig = sigmoid(y_ho)

    y_pred_true = np.zeros_like(y_pred_sig, dtype=np.float64)
    y_true_true = np.zeros_like(y_true_sig, dtype=np.float64)

    for j in range(8):
        y_pred_true[:, j] = th_min[j] + (th_max[j] - th_min[j]) * y_pred_sig[:, j]
        y_true_true[:, j] = th_min[j] + (th_max[j] - th_min[j]) * y_true_sig[:, j]

    param_names = ["delta", "theta", "kappa", "omega", "eta","lambda","rho_s","rho_t"]

    # ---- Masks based on TRUE delta
    delta_true = y_true_true[:, 0]
    mask_low  = delta_true < 0.15
    mask_high = delta_true > 0.9
    mask_mid  = ~(mask_low | mask_high)

    # ---- Mask based on TRUE eta for omega overlay
    eta_true = y_true_true[:, 4]
    mask_eta_low = eta_true < 1.5

    def save_current_fig_pdf(filename_base: str):
        pdf_path = os.path.join(plots_dir, f"{filename_base}_C3_poisson.pdf")
        plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
        print(f"Saved: {pdf_path}")

    # ---- Plot all params with delta coloring
    for j in range(8):
        pname = param_names[j]

        plt.figure(figsize=(15, 5))

        # mid (blue)
        plt.scatter(
            y_true_true[mask_mid, j],
            y_pred_true[mask_mid, j],
            s=12, alpha=0.65,
            color="blue",
            label="0.1 ≤ δ ≤ 0.9"
        )

        # low-delta (red)
        plt.scatter(
            y_true_true[mask_low, j],
            y_pred_true[mask_low, j],
            s=14, alpha=0.75,
            color="red",
            label="δ < 0.1"
        )

        # high-delta (green)
        plt.scatter(
            y_true_true[mask_high, j],
            y_pred_true[mask_high, j],
            s=14, alpha=0.75,
            color="green",
            label="δ > 0.9"
        )

        # y=x line
        lo, hi = th_min[j], th_max[j]
        plt.plot([lo, hi], [lo, hi], "k--", linewidth=1)

        # overlay for omega: orange where TRUE eta < 1.5
        if pname == "omega":
            plt.scatter(
                y_true_true[mask_eta_low, j],
                y_pred_true[mask_eta_low, j],
                s=22, alpha=0.9,
                color="orange",
                label="η < 1.5",
                zorder=5
            )

        plt.xlabel(f"True {pname}")
        plt.ylabel(f"Predicted {pname}")
        plt.title(f"{pname}: True vs Predicted (holdout, colored by true δ)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        # Save to PDF
        save_current_fig_pdf(f"holdout_true_vs_pred_{pname}")

        plt.show()


# ---- Plot all params as boxplots of (pred - true) with delta-colored points in background
for j in range(8):
    pname = param_names[j]

    # residuals
    err = (y_pred_true[:, j] - y_true_true[:, j]).astype(np.float64)

    plt.figure(figsize=(5, 6))

    # ---- Background scatter (jitter around x=0)
    rng = np.random.default_rng(0)
    x0_mid  = rng.normal(loc=0.0, scale=0.04, size=mask_mid.sum())
    x0_low  = rng.normal(loc=0.0, scale=0.04, size=mask_low.sum())
    x0_high = rng.normal(loc=0.0, scale=0.04, size=mask_high.sum())

    # draw points first (so they stay in the background)
    plt.scatter(
        x0_mid, err[mask_mid],
        s=12, alpha=0.35, color="blue",
        label="0.1 ≤ δ ≤ 0.9", zorder=1
    )
    plt.scatter(
        x0_low, err[mask_low],
        s=14, alpha=0.45, color="red",
        label="δ < 0.1", zorder=1
    )
    plt.scatter(
        x0_high, err[mask_high],
        s=14, alpha=0.45, color="green",
        label="δ > 0.9", zorder=1
    )

    # optional overlay for omega: orange where TRUE eta < 1.5
    if pname == "omega":
        x0_eta = rng.normal(loc=0.0, scale=0.03, size=mask_eta_low.sum())
        plt.scatter(
            x0_eta, err[mask_eta_low],
            s=22, alpha=0.75, color="orange",
            label="η < 1.5", zorder=2
        )

    # ---- Boxplot on top
    bp = plt.boxplot(
        err,
        positions=[0],
        widths=0.30,
        vert=True,
        showfliers=False,   # keep plot clean; points already shown
        patch_artist=True
    )
    # (optional) light fill for the box so points remain visible
    for box in bp["boxes"]:
        box.set_alpha(0.35)

    # ---- Reference line at 0 error
    plt.axhline(0.0, color="k", linestyle="--", linewidth=1)

    plt.xticks([0], [pname])
    plt.ylabel("Predicted − True")
    plt.title(f"{pname}: error distribution on holdout (colored by true δ)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    save_current_fig_pdf(f"holdout_error_box_{pname}")
    plt.show()
    
    
    
# ---- Plot all params as boxplots of (pred - true) with fliers colored by true δ
for j in range(8):
    pname = param_names[j]

    # residuals
    err = (y_pred_true[:, j] - y_true_true[:, j]).astype(np.float64)

    plt.figure(figsize=(5, 6))

    # ---- Boxplot (hide default fliers; we'll draw them ourselves)
    bp = plt.boxplot(
        err,
        positions=[0],
        widths=0.30,
        vert=True,
        showfliers=False,
        patch_artist=True
    )
    for box in bp["boxes"]:
        box.set_alpha(0.35)

    # ---- Compute fliers via Tukey rule (same definition boxplot uses)
    q1 = np.percentile(err, 25)
    q3 = np.percentile(err, 75)
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    mask_fliers = (err < lo) | (err > hi)

    # ---- Plot fliers, colored by δ category
    # (tiny x-jitter so multiple fliers don't overlap perfectly)
    rng = np.random.default_rng(0)
    xj = rng.normal(loc=0.0, scale=0.015, size=mask_fliers.sum())
    err_f = err[mask_fliers]

    # apply delta masks but only among fliers
    f_low  = mask_fliers & mask_low
    f_mid  = mask_fliers & mask_mid
    f_high = mask_fliers & mask_high

    # helper to get matching jitter slice for each boolean mask
    # easiest: make jitter for all samples, then index it
    x_all = rng.normal(loc=0.0, scale=0.015, size=err.shape[0])

    plt.scatter(x_all[f_mid],  err[f_mid],  s=28, alpha=0.85, color="blue",  label="0.1 ≤ δ ≤ 0.9", zorder=5)
    plt.scatter(x_all[f_low],  err[f_low],  s=28, alpha=0.90, color="red",   label="δ < 0.1",      zorder=5)
    plt.scatter(x_all[f_high], err[f_high], s=28, alpha=0.90, color="green", label="δ > 0.9",      zorder=5)

    # optional: omega overlay for fliers where TRUE eta < 1.5 (on top)
    if pname == "omega":
        f_eta = mask_fliers & mask_eta_low
        plt.scatter(x_all[f_eta], err[f_eta], s=40, alpha=0.95, color="orange", label="η < 1.5", zorder=6)

    # ---- Reference line at 0 error
    plt.axhline(0.0, color="k", linestyle="--", linewidth=1)

    plt.xticks([0], [pname])
    plt.xlim(-0.25, 0.25)
    plt.ylabel("Predicted − True")
    plt.title(f"{pname}: error distribution on holdout\n(fliers colored by true δ)")
    plt.grid(True, axis="y", alpha=0.3)

    # only show legend entries that exist
    if (f_low.any() or f_mid.any() or f_high.any() or (pname == "omega" and (mask_fliers & mask_eta_low).any())):
        plt.legend()

    plt.tight_layout()
    save_current_fig_pdf(f"holdout_error_box_{pname}")
    plt.show()