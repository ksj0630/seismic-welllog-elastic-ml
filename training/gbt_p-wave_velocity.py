#!/usr/bin/env python
# coding: utf-8
"""
File    : gbt_p-wave_velocity.py
Purpose : Train a gradient boosting tree (GBT) model that predicts P-wave velocity and apply it to the test well.
Input   : train_file, apply_file (text; columns 0, 1, 3, 6 = depth, initial P-wave velocity, seismic, P-wave velocity)
Output  : model_dir/gbr_model.pkl
          result_dir/*.txt (true and predicted values), result_dir/*.png (QC figures)
Process : 1) load data  2) train  3) save and reload the model  4) predict  5) save values and figures
Folders : data folders, ../06.model_save_folder and ../05.result sit next to the code folder;
          change the paths in section 1 to your own folders.
"""
import os
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor

# ============================================================
# 1) Settings
# ============================================================
model_dir = "../06.model_save_folder/114.code"
result_dir = "../05.result/114.code"
train_file = "../04.merge_data/00.GBT_merge_1A_5_11T2_14_15A.txt"
apply_file = "../01.GBT_whole_data/12.new_process_4_GBT_whole.txt"
model_file = os.path.join(model_dir, "gbr_model.pkl")

n_estimators = 25000
learning_rate = 1e-4
max_depth = 25
min_samples_split = 5
min_samples_leaf = 7
subsample = 0.8
random_state = 42


def format_hms(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


start_time = time.time()
os.makedirs(model_dir, exist_ok=True)
os.makedirs(result_dir, exist_ok=True)

# ============================================================
# 2) Load data
# ============================================================
# columns: 0 = depth (TVD), 1 = initial (low-resolution) P-wave velocity, 3 = seismic, 6 = P-wave velocity
train_data = np.loadtxt(train_file)
apply_data = np.loadtxt(apply_file)
x_train = train_data[:, [0, 1, 3]]
y_train = train_data[:, 6]
x_test = apply_data[:, [0, 1, 3]]
y_test = apply_data[:, 6]
depth_km = apply_data[:, 0]
initial_vp = apply_data[:, 1]
print(f"[CHECK] x_train shape = {x_train.shape}, y_train shape = {y_train.shape}")
print(f"[CHECK] x_test shape = {x_test.shape}, y_test shape = {y_test.shape}")

# ============================================================
# 3) Train
# ============================================================
train_start_time = time.time()
gbt_model = GradientBoostingRegressor(loss="absolute_error", n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                                      min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf, subsample=subsample, random_state=random_state)
gbt_model.fit(x_train, y_train)
condition_time = time.time() - train_start_time
print(f"[INFO] training condition_time = {format_hms(condition_time)}")

# the model is reloaded so that the prediction uses exactly the saved file
joblib.dump(gbt_model, model_file)
print(f"[SAVE] {model_file}")
gbt_model = joblib.load(model_file)

# ============================================================
# 4) Predict
# ============================================================
pred_train = gbt_model.predict(x_train)
pred_test = gbt_model.predict(x_test)
print(f"[INFO] MSE (train) = {np.mean((y_train - pred_train) ** 2):.6f}")
print(f"[INFO] MSE (test) = {np.mean((y_test - pred_test) ** 2):.6f}")

# ============================================================
# 5) Save values and figures
# ============================================================
np.savetxt(os.path.join(result_dir, "20.merge_true.txt"), y_train)
np.savetxt(os.path.join(result_dir, "21.merge_pred.txt"), pred_train)
np.savetxt(os.path.join(result_dir, "22.F4_true.txt"), y_test)
np.savetxt(os.path.join(result_dir, "23.F4_pred.txt"), pred_test)
np.savetxt(os.path.join(result_dir, "24.F4_init.txt"), initial_vp)

plt.figure(figsize=(20, 2))
plt.plot(y_train, label="True", linewidth=1.0, color="black")
plt.plot(pred_train, label="Pred", linewidth=1.0, color="red")
plt.legend()
plt.grid(linestyle=":")
plt.savefig(os.path.join(result_dir, "114.merge_code.png"))
plt.close()

plt.figure(figsize=(20, 2))
plt.plot(depth_km, y_test, label="True", linewidth=1.0, color="black")
plt.plot(depth_km, pred_test, label="Pred", linewidth=1.0, color="red")
plt.plot(depth_km, initial_vp, label="Initial", linewidth=1.0, linestyle="dashed", color="blue")
plt.legend()
plt.xlim([depth_km[0], depth_km[-1]])
plt.ylim([1.0, 5.75])
plt.xlabel("Depth (km)")
plt.ylabel("P-wave velocity (km/s)")
plt.grid(linestyle=":")
plt.savefig(os.path.join(result_dir, "114.code.png"))
plt.close()
print(f"[SAVE] {result_dir}")
total_time = time.time() - start_time
print(f"[DONE] total_time = {format_hms(total_time)}")
