#!/usr/bin/env python
# coding: utf-8
"""
File    : lstm_p-wave_velocity.py
Purpose : Train an LSTM model with multi-head attention that predicts P-wave velocity and apply it to the test well.
Input   : train_file, apply_file (text; columns 0, 1, 3, 6 = depth, initial P-wave velocity, seismic, P-wave velocity; 20 rows per sample)
          well_file (text; columns 0, 1 = depth and initial P-wave velocity of the test well)
Output  : model_dir/model_*.hdf5, best_model.hdf5, model_log.csv
          result_dir/*.txt (true and predicted values), result_dir/*.png (QC figures)
Process : 1) load data  2) build sequences  3) train  4) predict  5) save values and figures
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
from tensorflow.keras import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, MultiHeadAttention
from tensorflow.keras.callbacks import CSVLogger, ModelCheckpoint

# ============================================================
# 1) Settings
# ============================================================
model_dir = "../06.model_save_folder/73.code"
result_dir = "../05.result/73.code"
train_file = "../04.merge_data/01.X_train_1A_5_11T2_14_15A.txt"
apply_file = "../02.X_train/03.4_X_train_index+10.txt"
well_file = "../01.GBT_whole_data/12.new_process_4_GBT_whole.txt"

sequence_length = 20
epochs = 569  # epoch of the selected (best) model
batch_size = 128
learning_rate = 1e-4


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


def make_sequences(x, y):
    # the input files already hold one window of sequence_length rows per target sample,
    # so the windows do not overlap; the target is the value at the window centre
    x_sequence = []
    y_centre = []
    for i in range(0, len(x) - sequence_length + 1, sequence_length):
        x_sequence.append(x[i:i + sequence_length])
        y_centre.append(y[i + sequence_length // 2])
    return np.asarray(x_sequence), np.asarray(y_centre)


def build_model():
    inputs = Input(shape=(sequence_length, 3))
    attention = MultiHeadAttention(num_heads=2, key_dim=3)(inputs, inputs, inputs)
    x = LSTM(128, activation="leaky_relu", return_sequences=True)(attention)
    x = Dropout(0.2)(x)
    x = LSTM(64, activation="leaky_relu", return_sequences=False)(x)
    x = Dropout(0.2)(x)
    x = Dense(32)(x)
    x = Dense(16)(x)
    outputs = Dense(1)(x)
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(loss="mae", optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate))
    return model


start_time = time.time()
os.makedirs(model_dir, exist_ok=True)
os.makedirs(result_dir, exist_ok=True)

# ============================================================
# 2) Load data and build sequences
# ============================================================
# columns: 0 = depth (TVD), 1 = initial (low-resolution) P-wave velocity, 3 = seismic, 6 = P-wave velocity
train_data = np.loadtxt(train_file)
apply_data = np.loadtxt(apply_file)
x_train = train_data[:, [0, 1, 3]]
y_train = train_data[:, 6]
x_apply = apply_data[:, [0, 1, 3]]
y_apply = apply_data[:, 6]
well_data = np.loadtxt(well_file)
depth_km = well_data[:, 0]
initial_vp = well_data[:, 1]

x_train_sequence, y_train_centre = make_sequences(x_train, y_train)
x_apply_sequence, y_apply_centre = make_sequences(x_apply, y_apply)
print(f"[CHECK] x_train_sequence shape = {x_train_sequence.shape} (n_sample, sequence_length, n_feature), y_train_centre shape = {y_train_centre.shape}")
print(f"[CHECK] x_apply_sequence shape = {x_apply_sequence.shape}, y_apply_centre shape = {y_apply_centre.shape}")

# ============================================================
# 3) Train
# ============================================================
model = build_model()
model.summary()
last_epoch = min(find_last_checkpoint(model_dir), epochs)
if last_epoch > 0:
    print(f"[INFO] resume from epoch {last_epoch:03d}")
    model = tf.keras.models.load_model(os.path.join(model_dir, f"model_{last_epoch:03d}.hdf5"), compile=False)
    model.compile(loss="mae", optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate))

save_every_epoch = ModelCheckpoint(os.path.join(model_dir, "model_{epoch:03d}.hdf5"), verbose=1, save_weights_only=False, save_freq="epoch")
save_best = ModelCheckpoint(os.path.join(model_dir, "best_model.hdf5"), verbose=0, monitor="val_loss", save_best_only=True, mode="min", save_weights_only=False)
csv_logger = CSVLogger(os.path.join(model_dir, "model_log.csv"), append=True, separator=",")

# the test-well sequences are used as the validation data that select best_model.hdf5
train_start_time = time.time()
model.fit(x_train_sequence, y_train_centre, validation_data=(x_apply_sequence, y_apply_centre), epochs=epochs, batch_size=batch_size, shuffle=True, verbose=1, initial_epoch=last_epoch, callbacks=[save_every_epoch, save_best, csv_logger])
condition_time = time.time() - train_start_time
print(f"[INFO] training condition_time = {format_hms(condition_time)}")

# ============================================================
# 4) Predict
# ============================================================
pred_train = model.predict(x_train_sequence)
pred_apply = model.predict(x_apply_sequence)

# ============================================================
# 5) Save values and figures
# ============================================================
np.savetxt(os.path.join(result_dir, "20.merge_true.txt"), y_train_centre)
np.savetxt(os.path.join(result_dir, "21.merge_pred.txt"), pred_train)
np.savetxt(os.path.join(result_dir, "22.F4_true.txt"), y_apply_centre)
np.savetxt(os.path.join(result_dir, "23.F4_pred.txt"), pred_apply)
np.savetxt(os.path.join(result_dir, "24.F4_init.txt"), x_apply[:, 1])

plt.figure(figsize=(20, 2))
plt.plot(y_train_centre, label="True", linewidth=1.0, color="black")
plt.plot(pred_train, label="Pred", linewidth=1.0, color="red")
plt.legend()
plt.grid(linestyle=":")
plt.savefig(os.path.join(result_dir, "73.merge_code.png"))
plt.close()

# the windows start 10 samples below the top of the test well and end 10 samples above its base
plt.figure(figsize=(20, 2))
plt.plot(depth_km[10:-10], y_apply_centre, label="True", linewidth=1.0, color="black")
plt.plot(depth_km[10:-10], pred_apply, label="Pred", linewidth=1.0, color="red")
plt.plot(depth_km[10:-10], initial_vp[10:-10], label="Initial", linewidth=1.0, linestyle="dashed", color="blue")
plt.legend()
plt.xlim([depth_km[10], depth_km[-10]])
plt.ylim([1.75, 5.75])
plt.xlabel("Depth (km)")
plt.ylabel("P-wave velocity (km/s)")
plt.grid(linestyle=":")
plt.savefig(os.path.join(result_dir, "73.code.png"))
plt.close()
print(f"[SAVE] {result_dir}")
total_time = time.time() - start_time
print(f"[DONE] total_time = {format_hms(total_time)}")
