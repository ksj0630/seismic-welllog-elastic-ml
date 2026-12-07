#!/usr/bin/env python
# coding: utf-8
"""
File    : 1dcnn_p-wave_velocity.py
Purpose : Train a 1D-CNN model that predicts P-wave velocity and apply it to the test well.
Input   : x_train_file, x_apply_file (npy; shape = (n_sample, n_depth, n_channel))
          y_train_file, y_apply_file (npy; shape = (n_sample, n_depth); the value at the window centre is the target)
          well_file (text; columns 0, 1 = depth and initial P-wave velocity of the test well)
Output  : model_dir/model_*.hdf5, best_model.hdf5, model_log.csv
          result_dir/*.txt (true and predicted values), result_dir/*.png (QC figures)
Process : 1) load data  2) train  3) predict  4) save values and figures
Folders : data folders, ../06.model_save_folder and ../05.result sit next to the code folder;
          change the paths in section 1 to your own folders.
"""
import os
import re
import glob
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint
from sklearn.model_selection import train_test_split

# ============================================================
# 1) Settings
# ============================================================
model_dir = "../06.model_save_folder/87.code"
result_dir = "../05.result/87.code"
x_train_file = "../13.1DCNN_input_from_prof/training/x_train.npy"
y_train_file = "../13.1DCNN_input_from_prof/training/y_train.npy"
x_apply_file = "../13.1DCNN_input_from_prof/training/x_test.npy"
y_apply_file = "../13.1DCNN_input_from_prof/training/y_test.npy"
well_file = "../01.GBT_whole_data/12.new_process_4_GBT_whole.txt"

epochs = 835  # epoch of the selected model
batch_size = 128
learning_rate = 1e-4
kernel_size = 7
split_shuffle = True


def format_hms(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def find_last_checkpoint(model_dir):
    # training resumes from the last saved epoch when checkpoints already exist
    last_epoch = 0
    for checkpoint_file in glob.glob(os.path.join(model_dir, "model_*.hdf5")):
        match = re.findall(r".*model_(\d+)\.hdf5$", checkpoint_file)
        if match:
            last_epoch = max(last_epoch, int(match[0]))
    return last_epoch


def conv_block(x, n_filter):
    for _ in range(2):
        x = layers.Conv1D(n_filter, kernel_size, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU()(x)
    return layers.Dropout(0.3)(x)


def build_model(n_depth, n_channel):
    inputs = layers.Input(shape=(n_depth, n_channel))
    x = conv_block(inputs, 64)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = conv_block(x, 128)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = conv_block(x, 256)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="leaky_relu")(x)
    x = layers.Dense(64, activation="leaky_relu")(x)
    x = layers.Dense(32, activation="leaky_relu")(x)
    x = layers.Dense(16, activation="leaky_relu")(x)
    outputs = layers.Dense(1, activation="leaky_relu")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(loss="mae", optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate))
    return model


start_time = time.time()
os.makedirs(model_dir, exist_ok=True)
os.makedirs(result_dir, exist_ok=True)

# ============================================================
# 2) Load data
# ============================================================
# 10 % of the training samples are held out as test samples; the apply data are the test well
x_all = np.load(x_train_file)
y_all = np.load(y_train_file)
centre_index = x_all.shape[1] // 2
x_train, x_test, y_train, y_test = train_test_split(x_all, y_all[:, centre_index], test_size=0.1, random_state=42, shuffle=split_shuffle)
x_apply = np.load(x_apply_file)
y_apply = np.load(y_apply_file)[:, centre_index]
well_data = np.loadtxt(well_file)
depth_km = well_data[:, 0]
initial_vp = well_data[:, 1]
print(f"[CHECK] x_train shape = {x_train.shape} (n_sample, n_depth, n_channel), y_train shape = {y_train.shape}")
print(f"[CHECK] x_test shape = {x_test.shape}, x_apply shape = {x_apply.shape}")

# ============================================================
# 3) Train
# ============================================================
model = build_model(x_train.shape[1], x_train.shape[2])
model.summary()
last_epoch = min(find_last_checkpoint(model_dir), epochs)
if last_epoch > 0:
    print(f"[INFO] resume from epoch {last_epoch:03d}")
    model = tf.keras.models.load_model(os.path.join(model_dir, f"model_{last_epoch:03d}.hdf5"), compile=False)
    model.compile(loss="mae", optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate))

save_every_epoch = ModelCheckpoint(os.path.join(model_dir, "model_{epoch:03d}.hdf5"), verbose=1, save_weights_only=False, save_freq="epoch")
save_best = ModelCheckpoint(os.path.join(model_dir, "best_model.hdf5"), verbose=0, monitor="val_loss", save_best_only=True, mode="min", save_weights_only=False)
csv_logger = CSVLogger(os.path.join(model_dir, "model_log.csv"), append=True, separator=",")

train_start_time = time.time()
model.fit(x_train, y_train, epochs=epochs, initial_epoch=last_epoch, batch_size=batch_size, validation_split=0.1, callbacks=[save_every_epoch, save_best, csv_logger])
condition_time = time.time() - train_start_time
print(f"[INFO] training condition_time = {format_hms(condition_time)}")

# ============================================================
# 4) Predict
# ============================================================
pred_test = model.predict(x_test)
pred_apply = model.predict(x_apply)

# ============================================================
# 5) Save values and figures
# ============================================================
window_depth_km = x_apply[:, centre_index, 0]
np.savetxt(os.path.join(result_dir, "20.merge_true.txt"), y_test)
np.savetxt(os.path.join(result_dir, "21.merge_pred.txt"), pred_test)
np.savetxt(os.path.join(result_dir, "22.F4_true.txt"), y_apply)
np.savetxt(os.path.join(result_dir, "23.F4_pred.txt"), pred_apply)
np.savetxt(os.path.join(result_dir, "87.pred_dtc.txt"), np.column_stack([window_depth_km, y_apply, pred_apply.squeeze()]), delimiter=" ")

plt.figure(figsize=(20, 2))
plt.plot(y_test, label="True", linewidth=1.0, color="black")
plt.plot(pred_test, label="Pred", linewidth=1.0, color="red")
plt.legend()
plt.grid(linestyle=":")
plt.savefig(os.path.join(result_dir, "87.merge_pred.png"))
plt.close()

plt.figure(figsize=(20, 2))
# the windows start 10 samples below the top of the test well and end 10 samples above its base
plt.plot(depth_km[10:-10], y_apply, label="True", linewidth=1.0, color="black")
plt.plot(depth_km[10:-10], pred_apply, label="Pred", linewidth=1.0, color="red")
plt.plot(depth_km[10:-10], initial_vp[10:-10], label="Initial", linewidth=1.0, linestyle="dashed", color="blue")
plt.legend()
plt.xlim([depth_km[10], depth_km[-10]])
plt.ylim([1, 5.75])
plt.xlabel("Depth (km)")
plt.ylabel("P-wave velocity (km/s)")
plt.grid(linestyle=":")
plt.savefig(os.path.join(result_dir, "87.pred.png"))
plt.close()
print(f"[SAVE] {result_dir}")
total_time = time.time() - start_time
print(f"[DONE] total_time = {format_hms(total_time)}")
