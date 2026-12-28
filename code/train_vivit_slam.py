r"""
Fine-tune a pretrained ViViT on the SLAM dataset (surgical laparoscopic motion
classification, 7 classes, 4,097 clips, 34 patients, CC BY 4.0, figshare 28104782 v3).


Splits: patient_split = False -> official SLAM CSVs (clip-level, leaky: all 34 patients and
310/316 base videos shared between train and test — verified 2026-12-09, see
knowledge/experiments/). 

patient_split = True -> class-stratified patient split: a seeded random search over patient
partitions keeps the class shares of val/test close to the whole dataset (test_fraction /
val_fraction are clip shares), zero patient overlap asserted.

Augmentation: use_augmentation = True applies one random flip / rotation / scale / translation /
brightness / contrast / saturation draw per clip (shared by all frames), on GPU, train only.

Frames: use_precomputed_frames = True reads the single memmap data/slam/frames16f32/all.npy
(one-time CPU extraction via code/preprocess_slam_frames.py) so training is GPU-bound;
False decodes mp4 per epoch with cv2 (slow, workers=0 on Windows).

All artifacts (plots / weights / run_metadata / overlays) go ONLY into the mlflow run's
artifact store under mlflow/<experiment>/<run_id>/artifacts/


"""

#%% 1) Imports

import os
import atexit
import csv
import json
import math
import random
import shutil
import time
import pathlib
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix)
import mlflow

from transformers import AutoConfig, VivitForVideoClassification, get_cosine_schedule_with_warmup


#%% 2) Settings

# Reproducibility
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

# TF32 tensor cores for matmuls/convs (measured speedup on RTX 4060)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# allocator guard against fragmentation over long runs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Paths
repo_root    = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if "__file__" in globals() else os.getcwd()
clips_dir    = os.path.join(repo_root, "data", "slam", "clips")
frames_dir   = os.path.join(repo_root, "data", "slam", "frames16f32")   # v2 memmap store
csv_dir      = os.path.join(repo_root, "data", "slam", "extracted")
dataset_name = "slam_figshare_28104782_v3"



# ----Data splitting (patient_split=False -> official CSVs used as-is, verified 2,864/611/622)
patient_split       = True    # False = official SLAM CSVs (2,864/611/622); True = class-stratified patient split
test_fraction       = 0.14    # target share of CLIPS in test (patients are never split)
val_fraction        = 0.14    # target share of CLIPS in val
split_tol           = 0.02    # accepted deviation from the target clip shares
max_eval_share      = 0.10    # patients above this clip share (P474 = 23 %) stay in train
split_trials        = 20000   # random patient partitions tried; the best class balance is kept
k_folds             = 5      # used only when run_optional_cv = True
run_optional_cv     = False



# ----Model and optimization
model_weights = "google/vivit-b-16x2-kinetics400"   # ViViT-B factorised encoder, K400 head -> 7 classes
num_labels    = 7

optimizer    = "adamw"
lr           = 5e-5
warmup_ratio = 0.10
cos_lr       = True

epochs      = 84             # 84 x ~430 s (patient split = 359 steps at batch 8, measured 1.06 s/step + val) = ~10.0 h, inside 9-11 h
batch       = 8              # measured: batch 8 + bf16 + grad ckpt -> 2.73 GB peak VRAM (ViViT), well under 7 GB
patience    = 84             # >= epochs: full budget is used, no early stop
best_min_epoch = 40          # no best.pt saving before this epoch
use_bf16    = True           # autocast bf16: 2.5x faster than fp32 on RTX 4060 (measured 726 -> 287 ms/step)



# ----Regularization
weight_decay     = 0.001
dropout          = 0.3   # classifier-head dropout only; encoder dropout stays at the pretrained value (0.0)
label_smooth     = 0    # no label smoothing
use_class_weights = False  # plain CE: patient-wise train max/min class ratio is 5.39 — moderate, not serious imbalance
grad_clip        = 2.0


# ----Frames / pre-processing
use_precomputed_frames = True   # True: read frames16f32/all.npy memmap; False: cv2-decode mp4 per epoch
num_frames  = 16                # 16 to reuse the existing frame cache (ViViT native is 32)
image_size  = 224



# ----Augmentation (train only; one random draw per clip, shared by all frames; names follow the YOLO example codes)
use_augmentation = True
fliplr      = 0.5    # horizontal flip probability
degrees     = 20     # rotation, +- degrees
translate   = 0.10   # shift, +- fraction of image size
scale       = 0.10   # zoom, +- fraction (0.9-1.1)
hsv_s       = 0.20   # saturation jitter
hsv_v       = 0.20   # brightness jitter
contrast    = 0.20   # contrast jitter




# Device
device = "cuda:0" if torch.cuda.is_available() else "cpu"

# workers=0: disables DataLoader multiprocessing, reduces Windows spawn issues
workers = 0



# ----Pilot caps (0 = full epoch / full split)
pilot_max_train_steps = 0
pilot_max_val_steps   = 0
pilot_max_test_steps  = 0



# ----ImageNet normalization, same as the VideoMAE pretraining processor
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)



# local MLflow tracking (same design as prototype_model_coco-obb.py)
_mlflow_dir         = os.path.join(repo_root, "mlflow")
mlflow_tracking_uri = pathlib.Path(_mlflow_dir).as_uri()
mlflow_experiment   = "ViViT-SLAM"

os.environ["MLFLOW_TRACKING_URI"]    = mlflow_tracking_uri
os.environ["MLFLOW_EXPERIMENT_NAME"] = mlflow_experiment

print("CUDA available :", torch.cuda.is_available())
print("CUDA device    :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")
print("Device assigned:", device)
print(f"workers        : {workers}  (main-process loading)")
print(f"MLflow store   : {_mlflow_dir}")



#%% 3) Dataset import: SLAM CSVs + class names

train_csv = pd.read_csv(os.path.join(csv_dir, "train.csv"))
val_csv   = pd.read_csv(os.path.join(csv_dir, "val.csv"))
test_csv  = pd.read_csv(os.path.join(csv_dir, "test.csv"))
df_all    = pd.concat([train_csv, val_csv, test_csv], ignore_index=True)

class_names = sorted(df_all["label"].unique())
label2idx   = {name: i for i, name in enumerate(class_names)}
num_classes = len(class_names)

print("\nClasses (id -> name):")
for i, name in enumerate(class_names):
    print(f"  {i}: {name}")
print("official split sizes: train", len(train_csv), "val", len(val_csv), "test", len(test_csv))
print("patients:", df_all["Patient"].nunique(), "| clips:", len(df_all))



#%% 4) Error checking

missing = [fp for fp in df_all["file_path"]
           if not os.path.isfile(os.path.join(clips_dir, fp))]
print("- missing clip files:", len(missing))
assert len(missing) == 0, f"missing clips, e.g. {missing[:3]}"

if use_precomputed_frames:
    assert os.path.isfile(os.path.join(frames_dir, "all.npy")), "run code/preprocess_slam_frames.py first"
    assert os.path.isfile(os.path.join(frames_dir, "index.csv")), "run code/preprocess_slam_frames.py first"

bad_label = int((~df_all["label"].isin(class_names)).sum())
print("- out-of-range labels:", bad_label)
assert bad_label == 0



#%% 5) Split: official CSVs or class-stratified patient-wise split + manifest

def make_splits():
    if not patient_split:
        return train_csv.reset_index(drop=True), val_csv.reset_index(drop=True), test_csv.reset_index(drop=True)
    # sklearn's StratifiedGroupKFold was tried: P474 (23 % of clips) forces 2-4-patient folds, so a seeded random search is used
    counts = pd.crosstab(df_all["Patient"], df_all["label"])
    n = len(df_all)
    size = counts.sum(axis=1)
    eligible = size.index[size <= max_eval_share * n].values
    global_share = counts.sum(axis=0).values / n
    rng = np.random.default_rng(seed)
    best_score, best = np.inf, None
    for _ in range(split_trials):
        perm = rng.permutation(eligible)
        cum = np.cumsum(size[perm].values)
        n_te = np.searchsorted(cum, test_fraction * n) + 1
        n_end = np.searchsorted(cum, cum[n_te - 1] + val_fraction * n) + 1
        te, va = perm[:n_te], perm[n_te:n_end]
        c_te, c_va = counts.loc[te].sum(axis=0), counts.loc[va].sum(axis=0)
        ok = (abs(c_te.sum() / n - test_fraction) <= split_tol and abs(c_va.sum() / n - val_fraction) <= split_tol
              and len(te) >= 6 and len(va) >= 4 and (c_te > 0).all() and (c_va > 0).all())
        if not ok:
            continue
        score = (abs(c_te.values / c_te.sum() - global_share).sum()
                 + abs(c_va.values / c_va.sum() - global_share).sum())   # class-share distance to the full dataset
        if score < best_score:
            best_score, best = score, (te, va)
    assert best is not None, "no valid patient partition found; relax split_tol / max_eval_share"
    te, va = best
    return (df_all[~df_all["Patient"].isin(np.concatenate([te, va]))].reset_index(drop=True),
            df_all[df_all["Patient"].isin(va)].reset_index(drop=True),
            df_all[df_all["Patient"].isin(te)].reset_index(drop=True))

train_df, val_df, test_df = make_splits()

print("\nFinal split sizes")
print("- train size :", len(train_df))
print("- val size   :", len(val_df))
print("- test size  :", len(test_df))
if patient_split:
    tr_p, va_p, te_p = set(train_df["Patient"]), set(val_df["Patient"]), set(test_df["Patient"])
    print(f"- patients   : train {len(tr_p)} / val {len(va_p)} / test {len(te_p)}")
    assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p), "DATA LEAKAGE across patients"
    print("- patient-wise split OK: zero patient overlap between splits")



#%% 6) Pre-processing + Dataset + DataLoader

def read_clip_frames(path):
    """cv2 decode, uniform num_frames sampling, resize, normalize -> (T, C, H, W) float32."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(np.linspace(0, max(n - 1, 0), num_frames).round().astype(int).tolist())
    frames = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(frame, (image_size, image_size)))
        i += 1
    cap.release()
    while len(frames) < num_frames:
        frames.append(frames[-1] if frames else np.zeros((image_size, image_size, 3), np.uint8))
    arr = np.stack(frames[:num_frames]).astype(np.float32) / 255.0   # (T, H, W, C)
    arr = (arr - MEAN) / STD
    return arr.transpose(0, 3, 1, 2)                                 # (T, C, H, W)


if use_precomputed_frames:
    # one memmap for all clips, row order = frames16f32/index.csv; avoids per-file opens
    FRAMES_MM = np.load(os.path.join(frames_dir, "all.npy"), mmap_mode="r")
    _index_df = pd.read_csv(os.path.join(frames_dir, "index.csv"), index_col=0)
    assert list(_index_df["file_path"]) == list(df_all["file_path"]), "memmap index order != df_all order"
    ROW_OF = {fp: i for i, fp in enumerate(_index_df["file_path"])}   # O(1) lookup in Dataset
    print("- precomputed memmap:", FRAMES_MM.shape, FRAMES_MM.dtype, f"{os.path.getsize(os.path.join(frames_dir,'all.npy'))/1e9:.1f} GB")
    assert FRAMES_MM.shape == (len(df_all), num_frames, 3, image_size, image_size)


class SLAMDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        if use_precomputed_frames:
            pixels = np.array(FRAMES_MM[ROW_OF[row["file_path"]]])   # (T, C, H, W) float32 copy
        else:
            pixels = read_clip_frames(os.path.join(clips_dir, row["file_path"]))
        return {"pixel_values": torch.from_numpy(pixels), "label": label2idx[row["label"]]}


train_loader = DataLoader(SLAMDataset(train_df), batch_size=batch, shuffle=True,
                          num_workers=workers, pin_memory=True)
val_loader   = DataLoader(SLAMDataset(val_df),   batch_size=batch, shuffle=False,
                          num_workers=workers, pin_memory=True)
test_loader  = DataLoader(SLAMDataset(test_df),  batch_size=batch, shuffle=False,
                          num_workers=workers, pin_memory=True)

counts = train_df["label"].value_counts()
class_weights = torch.tensor([len(train_df) / (num_classes * counts[name]) for name in class_names],
                             dtype=torch.float32).to(device)
print("- class weights:", dict(zip(class_names, class_weights.cpu().numpy().round(3))))


# GPU clip augmentation: ONE random draw per clip, applied identically to all frames (keeps motion consistent).
MEAN_T = torch.tensor(MEAN, device=device).view(1, 1, 3, 1, 1)
STD_T  = torch.tensor(STD,  device=device).view(1, 1, 3, 1, 1)

def augment_clips(x):
    """x: (B, T, C, H, W) normalized float32 on GPU -> same shape, flip/affine + brightness/contrast/saturation."""
    B, T, C, H, W = x.shape
    u = lambda: (torch.rand(B, device=x.device) * 2 - 1)                  # uniform in [-1, 1], one value per clip
    flip = 1 - 2 * (torch.rand(B, device=x.device) < fliplr).float()      # -1 = horizontal flip
    ang  = u() * degrees * math.pi / 180
    zoom = 1 + u() * scale
    cos, sin = torch.cos(ang) / zoom, torch.sin(ang) / zoom
    theta = torch.stack([torch.stack([cos * flip, -sin, u() * translate * 2], dim=1),
                         torch.stack([sin * flip,  cos, u() * translate * 2], dim=1)], dim=1)   # (B, 2, 3)
    grid = F.affine_grid(theta, (B, T * C, H, W), align_corners=False)
    x = F.grid_sample(x.reshape(B, T * C, H, W), grid, padding_mode="zeros",
                      align_corners=False).reshape(B, T, C, H, W)         # zero = mean colour after normalization
    rgb = x * STD_T + MEAN_T                                              # back to [0, 1] for colour jitter
    rgb = rgb * (1 + u() * hsv_v).view(B, 1, 1, 1, 1)                     # brightness
    mu = rgb.mean(dim=(1, 2, 3, 4), keepdim=True)
    rgb = (rgb - mu) * (1 + u() * contrast).view(B, 1, 1, 1, 1) + mu      # contrast
    gray = rgb.mean(dim=2, keepdim=True)
    rgb = (rgb - gray) * (1 + u() * hsv_s).view(B, 1, 1, 1, 1) + gray     # saturation
    return (rgb.clamp(0, 1) - MEAN_T) / STD_T




#%% 7) Model definition: pretrained ViViT, K400 head replaced by 7-class head

config = AutoConfig.from_pretrained(model_weights)
config.num_labels = num_labels
config.num_frames = num_frames   # 16 to match the frame cache (checkpoint native is 32; pos-embeds dropped by the shape filter below)

def load_vivit_model():
    """Load the ViViT checkpoint. The official google/vivit-b-16x2-kinetics400 repo ships only
    pytorch_model.bin, which transformers 4.57.3 refuses on torch 2.5.1 (CVE-2025-32434 guard),
    so fall back to a manual weights_only load with shape filtering (= ignore_mismatched_sizes)."""
    try:
        return VivitForVideoClassification.from_pretrained(
            model_weights, config=config, ignore_mismatched_sizes=True)
    except ValueError:
        from huggingface_hub import hf_hub_download
        bin_path = hf_hub_download(model_weights, "pytorch_model.bin")
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        mdl = VivitForVideoClassification(config)
        own = mdl.state_dict()
        state_dict = {k: v for k, v in state_dict.items()   # drop mismatched shapes (K400 head, 32-frame pos-embeds)
                      if k in own and own[k].shape == v.shape}
        mdl.load_state_dict(state_dict, strict=False)
        return mdl

model = load_vivit_model()
model.classifier = nn.Sequential(nn.Dropout(dropout), model.classifier)   # head dropout; HF head has none
model.gradient_checkpointing_enable()     # keep activations small within the VRAM budget
model.to(device)
n_params = sum(p.numel() for p in model.parameters())
_model_arch = "vivit-b-16x2"
print(f"model loaded: {model_weights} | {n_params/1e6:.1f}M params | grad checkpointing on | dropout {dropout}")




# ONE criterion for train + val + test, so the reported losses are comparable.

criterion = nn.CrossEntropyLoss(weight=class_weights if use_class_weights else None,
                                label_smoothing=label_smooth)
optimizer_torch = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

steps_per_epoch = len(train_loader)
if pilot_max_train_steps > 0:
    steps_per_epoch = min(steps_per_epoch, pilot_max_train_steps)
num_training_steps = epochs * steps_per_epoch
scheduler = get_cosine_schedule_with_warmup(
    optimizer_torch, num_warmup_steps=int(warmup_ratio * num_training_steps),
    num_training_steps=num_training_steps) if cos_lr else None



#%% 8) MLflow run  + training loop


mlflow.set_tracking_uri(mlflow_tracking_uri)
mlflow.set_experiment(mlflow_experiment)

run_id   = time.strftime("%Y%m%d_%H%M%S")

manual_mlflow_run_started = False
plots_dir = weights_dir = run_metadata_dir = None

def cleanup_transient_run():
    if manual_mlflow_run_started and mlflow.active_run():
        mlflow.end_run(status="FAILED")

atexit.register(cleanup_transient_run)

epoch_log: List[Dict] = []

def evaluate(loader, max_steps=0, mdl=None):
    mdl = mdl if mdl is not None else model
    mdl.eval()
    y_true, y_pred = [], []
    running = 0.0
    n_batches = 0
    with torch.no_grad():
        for b in loader:
            pixels = b["pixel_values"].to(device)
            labels = b["label"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = mdl(pixel_values=pixels)
            running += criterion(out.logits.float(), labels).item()
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(out.logits.argmax(dim=1).cpu().numpy())
            n_batches += 1
            if max_steps > 0 and n_batches >= max_steps:
                break
    return (running / max(n_batches, 1), accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="weighted", zero_division=0), y_true, y_pred)


_script_name  = os.path.splitext(os.path.basename(__file__))[0] if "__file__" in globals() else "script"
_source_script = os.path.abspath(__file__) if "__file__" in globals() else _script_name
_run_timestamp = time.strftime("%Y-%m-%d_%H-%M")
_run_name = f"{_run_timestamp}__{_model_arch}__patient_split={patient_split}"

mlflow.start_run(run_name=_run_name,
                 description=f"dataset={dataset_name} | model={_model_arch} | split={'patient' if patient_split else 'official'} | timestamp={time.strftime('%Y-%m-%d %H:%M:%S')}",
                 log_system_metrics=False)
manual_mlflow_run_started = True
_active_run = mlflow.active_run()
_run_artifacts_root = os.path.join(_mlflow_dir, _active_run.info.experiment_id, _active_run.info.run_id, "artifacts")
plots_dir        = os.path.join(_run_artifacts_root, "plots")
weights_dir      = os.path.join(_run_artifacts_root, "weights")
run_metadata_dir = os.path.join(_run_artifacts_root, "run_metadata")
run_overlay_dir  = os.path.join(_run_artifacts_root, "overlays")   # all artifacts stay inside the mlflow run store
for d in [plots_dir, weights_dir, run_metadata_dir, run_overlay_dir]:
    os.makedirs(d, exist_ok=True)

mlflow.set_tags({
    "project_name": mlflow_experiment,
    "dataset_name": dataset_name,
    "model_architecture": _model_arch,
    "source_script": _source_script,
    "split": "patient" if patient_split else "official",
    "run_kind": "train_eval",
    "mlflow.source.name": _source_script,
})

try:
    _dataset_stub = mlflow.data.from_numpy(
        features=np.array([[len(df_all), df_all["Patient"].nunique(), num_classes]], dtype=np.float32),
        source=os.path.join(csv_dir, "train.csv"),
        name=dataset_name)
    mlflow.log_input(_dataset_stub, context="training")
except Exception as exc:
    print(f"WARNING: MLflow dataset logging failed: {exc}")

# Dataset parameters
mlflow.log_params({
    "dataset_name": dataset_name,
    "patient_split": patient_split,
    "test_fraction": test_fraction,
    "val_fraction": val_fraction,
    "split_tol": split_tol,
    "max_eval_share": max_eval_share,
    "split_trials": split_trials,
    "use_augmentation": use_augmentation,
    "fliplr": fliplr,
    "degrees": degrees,
    "translate": translate,
    "scale": scale,
    "hsv_s": hsv_s,
    "hsv_v": hsv_v,
    "contrast": contrast,
    "train_size": len(train_df),
    "val_size": len(val_df),
    "test_size": len(test_df),
    "num_clips": len(df_all),
    "num_patients": int(df_all["Patient"].nunique()),
    "num_classes": num_classes,
    "use_precomputed_frames": use_precomputed_frames,
    "num_frames": num_frames,
    "image_size": image_size,
    "seed": seed,
    "workers": workers,
    "device": device,
})

# Model and training hyperparameters — all read from variables, never hardcoded
mlflow.log_params({
    "model_weights": model_weights,
    "num_labels": num_labels,
    "epochs": epochs,
    "batch": batch,
    "optimizer": optimizer,
    "lr": lr,
    "warmup_ratio": warmup_ratio,
    "cos_lr": cos_lr,
    "patience": patience,
    "best_min_epoch": best_min_epoch,
    "weight_decay": weight_decay,
    "dropout": dropout,
    "label_smooth": label_smooth,
    "use_class_weights": use_class_weights,
    "grad_clip": grad_clip,
    "use_bf16": use_bf16,
    "pilot_max_train_steps": pilot_max_train_steps,
    "pilot_max_val_steps": pilot_max_val_steps,
    "pilot_max_test_steps": pilot_max_test_steps,
    "num_params_M": round(n_params / 1e6, 1),
})

_run_config = {
    "run_name": _run_name,
    "source_script": _source_script,
    "dataset": {"name": dataset_name, "clips": len(df_all), "patients": int(df_all["Patient"].nunique()),
                "num_classes": num_classes, "class_names": class_names},
    "splits": {"patient_split": patient_split, "test_fraction": test_fraction, "val_fraction": val_fraction,
               "train": len(train_df), "val": len(val_df), "test": len(test_df), "k_folds": k_folds},
    "model": {"weights": model_weights, "arch": _model_arch, "num_params_M": round(n_params / 1e6, 1),
              "num_frames": num_frames, "image_size": image_size, "dropout": dropout},
    "training": {"optimizer": optimizer, "lr": lr, "warmup_ratio": warmup_ratio, "cos_lr": cos_lr,
                 "epochs": epochs, "batch": batch, "patience": patience, "best_min_epoch": best_min_epoch,
                 "weight_decay": weight_decay,
                 "label_smooth": label_smooth, "use_class_weights": use_class_weights,
                 "grad_clip": grad_clip, "seed": seed, "device": device},
    "augmentation": {"use_augmentation": use_augmentation, "fliplr": fliplr, "degrees": degrees,
                     "translate": translate, "scale": scale, "hsv_s": hsv_s, "hsv_v": hsv_v,
                     "contrast": contrast},
}
with open(os.path.join(run_metadata_dir, "run_config.json"), "w") as f:
    json.dump(_run_config, f, indent=2)

with open(os.path.join(run_metadata_dir, "split_manifest.json"), "w") as f:
    json.dump({"train": train_df["file_path"].tolist(),
               "val": val_df["file_path"].tolist(),
               "test": test_df["file_path"].tolist()}, f, indent=2)

best_val_acc = -1.0
best_epoch = 0
step_times = []

for epoch in range(epochs):
    model.train()
    t0 = time.time()
    running = 0.0
    n_batches = 0
    for b in train_loader:
        ts = time.time()
        pixels = b["pixel_values"].to(device)
        if use_augmentation:
            pixels = augment_clips(pixels)
        labels = b["label"].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(pixel_values=pixels)          # no labels= -> no internal loss
        loss = criterion(out.logits.float(), labels)  # same criterion as val/test
        optimizer_torch.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer_torch.step()
        if scheduler is not None:
            scheduler.step()
        torch.cuda.synchronize()          # honest step time (GPU work is async otherwise)
        step_times.append(time.time() - ts)
        running += loss.item()
        n_batches += 1
        if pilot_max_train_steps > 0 and n_batches >= pilot_max_train_steps:
            break
    epoch_sec = time.time() - t0
    train_loss = running / max(n_batches, 1)

    val_cap = pilot_max_val_steps if epoch < epochs - 1 else 0
    val_loss, val_acc, val_f1, _, _ = evaluate(val_loader, max_steps=val_cap)

    epoch_log.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
                      "val_acc": val_acc, "val_f1_weighted": val_f1, "epoch_sec": epoch_sec,
                      "avg_step_sec": float(np.mean(step_times))})
    mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc,
                        "val_f1_weighted": val_f1, "epoch_sec": epoch_sec,
                        "avg_step_sec": float(np.mean(step_times))}, step=epoch + 1)

    avg_step = float(np.mean(step_times))
    eta_h = (epochs - epoch - 1) * epoch_sec / 3600   # epoch_sec is the honest wall time (incl. data loading)
    print(f"  [Epoch {epoch+1:>3}/{epochs}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
          f"val_acc={val_acc*100:.2f}% val_f1={val_f1*100:.2f}% | epoch {epoch_sec:.1f}s "
          f"step {avg_step:.3f}s | VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB | ETA {eta_h:.1f} h",
          flush=True)

    if val_acc > best_val_acc and epoch + 1 >= best_min_epoch:
        best_val_acc = val_acc
        best_epoch = epoch + 1
        torch.save(model.state_dict(), os.path.join(weights_dir, "best.pt"))
    elif epoch + 1 - best_epoch >= patience:
        print(f"Early stopping: no val_acc improvement for {patience} epochs (best {best_val_acc*100:.2f}% @ epoch {best_epoch})")
        mlflow.log_param("stopped_epoch", epoch + 1)
        break

torch.save(model.state_dict(), os.path.join(weights_dir, "final.pt"))   # end-of-training weights, independent of best.pt

with open(os.path.join(run_metadata_dir, "epoch_metrics.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(epoch_log[0].keys()))
    writer.writeheader()
    writer.writerows(epoch_log)

mlflow.log_metrics({"best_val_acc": best_val_acc, "best_epoch": best_epoch,
                    "vram_max_GB": torch.cuda.max_memory_allocated() / 1e9,
                    "avg_step_sec": float(np.mean(step_times)),
                    "est_full_epoch_min": float(np.mean(step_times)) * len(train_loader) / 60})



# training curves: loss + val metrics per epoch 
ep = [r["epoch"] for r in epoch_log]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ep, [r["train_loss"] for r in epoch_log], label="train loss")
ax.plot(ep, [r["val_loss"] for r in epoch_log], label="val loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (plain CE)"); ax.legend()
ax.set_title("Loss per epoch — train vs val (same criterion)")
plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "curve_loss_train_vs_val.png"), dpi=120); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ep, [r["val_acc"] * 100 for r in epoch_log], label="val acc %", color="steelblue")
ax.plot(ep, [r["val_f1_weighted"] * 100 for r in epoch_log], label="val F1w %", color="darkorange")
ax.axhline(best_val_acc * 100, color="tomato", linestyle=":", label=f"best val acc {best_val_acc*100:.2f}% @ ep {best_epoch}")
ax.set_xlabel("Epoch"); ax.set_ylabel("Value (%)"); ax.legend()
ax.set_title("Validation accuracy / F1 per epoch")
plt.tight_layout(); plt.savefig(os.path.join(plots_dir, "curve_val_acc_f1.png"), dpi=120); plt.close(fig)



#%% 9) Final test evaluation + GT-vs-prediction outputs


# reload best checkpoint
best_pt = os.path.join(weights_dir, "best.pt")
if os.path.isfile(best_pt):
    model.load_state_dict(torch.load(best_pt, map_location=device))
    print(f"\nReloaded best weights from epoch {best_epoch} (val_acc {best_val_acc*100:.2f}%)")
# note: files under _run_artifacts_root are already inside the mlflow artifact store,
# so no log_artifact calls are needed for them (src==dst would raise WinError 32)

test_loss, test_acc, test_f1, y_true, y_pred = evaluate(test_loader, max_steps=pilot_max_test_steps)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
print(f"\nFINAL TEST | loss {test_loss:.4f} | acc {test_acc*100:.2f}% | F1w {test_f1*100:.2f}% "
      f"| Pw {prec*100:.2f}% | Rw {rec*100:.2f}%")
mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc, "test_f1_weighted": test_f1,
                    "test_precision_weighted": prec, "test_recall_weighted": rec,
                    "best_val_acc": best_val_acc, "best_epoch": best_epoch})



cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(num_classes)); ax.set_yticks(range(num_classes))
ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
for i in range(num_classes):
    for j in range(num_classes):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
ax.set_title(f"SLAM test confusion matrix | split={'patient' if patient_split else 'official'} | acc {test_acc*100:.2f}%")
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "confusion_matrix_test.png"), dpi=120)
plt.close(fig)

per_class = pd.DataFrame({
    "class": class_names,
    "support": [int((np.array(y_true) == k).sum()) for k in range(num_classes)],
    "precision": precision_score(y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0),
    "recall": recall_score(y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0),
    "f1": f1_score(y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0),
})
per_class.to_csv(os.path.join(run_metadata_dir, "per_class_test.csv"), index=False)

n_eval = len(y_pred)   # < len(test_df) when pilot_max_test_steps caps the eval
pred_df = test_df[["Patient", "file_path", "label"]].iloc[:n_eval].copy()
pred_df["pred"] = [class_names[p] for p in y_pred]
pred_df["correct"] = pred_df["label"] == pred_df["pred"]
pred_df.to_csv(os.path.join(run_metadata_dir, "gt_vs_pred_test.csv"), index=False)


# GT vs prediction overlays: middle frame of 8 test clips, GT (green) vs pred (red) text
n_overlay = 8
for n, i in enumerate(np.linspace(0, n_eval - 1, n_overlay).round().astype(int)):
    row = test_df.iloc[i]
    if use_precomputed_frames:
        frame = np.array(FRAMES_MM[ROW_OF[row["file_path"]]])[num_frames // 2]   # (C, H, W) float32 normalized
        frame = ((frame.transpose(1, 2, 0) * STD + MEAN) * 255).clip(0, 255).astype(np.uint8)  # back to RGB uint8
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    else:
        cap = cv2.VideoCapture(os.path.join(clips_dir, row["file_path"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, num_frames // 2)
        ok, img = cap.read()
        cap.release()
        if not ok:
            img = np.zeros((image_size, image_size, 3), np.uint8)
    pred = class_names[y_pred[i]]
    ok = row["label"] == pred
    cv2.putText(img, f"GT:{row['label']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    cv2.putText(img, f"PRED:{pred} {'OK' if ok else 'MISS'}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 200, 0) if ok else (0, 0, 200), 2)
    cv2.imwrite(os.path.join(run_overlay_dir, f"{n:02d}_{os.path.basename(row['file_path']).replace('.mp4', '.png')}"), img)
print(f"Done. {n_overlay} GT-vs-pred overlays saved to: {run_overlay_dir}")

# plots/weights/run_metadata dirs live inside the mlflow artifact store already 


#%% 10) Optional PATIENT-wise K-fold CV (run_optional_cv = True)

# Folds are split by PATIENT, never by clip: a patient must not appear on both sides,



def patient_kfold(patients, k, seed_value):
    rng = random.Random(seed_value)
    patients = sorted(set(patients))
    rng.shuffle(patients)
    folds: List[List] = [[] for _ in range(k)]
    for j, p in enumerate(patients):
        folds[j % k].append(p)
    return folds

if run_optional_cv:
    patient_folds = patient_kfold(train_df["Patient"], k_folds, seed)
    cv_scores = []
    for fold_id, val_patients in enumerate(patient_folds, start=1):
        val_mask = train_df["Patient"].isin(val_patients)
        tr_idx = list(train_df.index[~val_mask])
        val_idx = list(train_df.index[val_mask])
        assert not set(train_df.iloc[tr_idx]["Patient"]) & set(val_patients), "patient leakage in fold"
        f_tr = DataLoader(SLAMDataset(train_df.iloc[tr_idx]), batch_size=batch, shuffle=True, num_workers=workers)
        f_va = DataLoader(SLAMDataset(train_df.iloc[val_idx]), batch_size=batch, shuffle=False, num_workers=workers)
        m = load_vivit_model()
        m.classifier = nn.Sequential(nn.Dropout(dropout), m.classifier)
        m.gradient_checkpointing_enable(); m.to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            m.train()
            for b in f_tr:
                pix = b["pixel_values"].to(device)
                if use_augmentation:
                    pix = augment_clips(pix)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = m(pixel_values=pix)
                loss = criterion(out.logits.float(), b["label"].to(device))
                opt.zero_grad(); loss.backward(); opt.step()
        _, acc, _, _, _ = evaluate(f_va, mdl=m)
        cv_scores.append(acc)
        print(f"Fold {fold_id}/{k_folds} | val patients {sorted(val_patients)} | val_acc {acc*100:.2f}%")
        mlflow.log_metric(f"cv_fold_{fold_id:02d}_val_acc", acc, step=fold_id)
    vals = [v for v in cv_scores if math.isfinite(v)]
    mean = sum(vals) / len(vals)
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / max(1, len(vals)))
    print(f"\nCV (patient-wise) val_acc summary: mean={mean*100:.2f}%  std={std*100:.2f}%")
    mlflow.log_metrics({"cv_acc_mean": mean, "cv_acc_std": std})
else:
    print("\nSkipping optional CV (run_optional_cv=False).")

if manual_mlflow_run_started and mlflow.active_run():
    mlflow.end_run()

print("artifacts:", _run_artifacts_root)
