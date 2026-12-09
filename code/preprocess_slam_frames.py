r"""
One-time SLAM frame pre-extraction, v2: single memory-mapped float32 array.

Why v2: v1 stored one .npy per clip; the training DataLoader (workers=0 on Windows)
opened + decoded + normalized 4 files per batch in the main process, which made
epochs CPU-bound (15.4 min/epoch wall vs 0.086 s GPU step). v2 decodes each clip once,
normalizes to ImageNet stats, transposes to (T, C, H, W) float32, and writes ONE
memmap file data/slam/frames16f32/all.npy of shape (4097, 16, 3, 224, 224) in df_all
row order. The Dataset then reads 9.6 MB slices from the memmap — no per-file open,
no per-epoch normalization math.

Run:  "C:\ProgramData\anaconda3\python.exe" code/preprocess_slam_frames.py
"""

#%% 1) Imports + settings

import os
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

REPO_ROOT  = Path(__file__).resolve().parent.parent
CLIPS_ROOT = REPO_ROOT / "data" / "slam" / "clips"
CSV_DIR    = REPO_ROOT / "data" / "slam" / "extracted"
OUT_DIR    = REPO_ROOT / "data" / "slam" / "frames16f32"
OUT_NPY    = OUT_DIR / "all.npy"

num_frames = 16
image_size = 224
workers    = 8

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


#%% 2) Worker: decode one clip -> normalized (T, C, H, W) float32 (top-level for Windows spawn)

def extract_clip(file_path):
    cap = cv2.VideoCapture(str(CLIPS_ROOT / file_path))
    if not cap.isOpened():
        raise RuntimeError(f"UNREADABLE CLIP (cannot open): {file_path}")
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
    if not frames:
        raise RuntimeError(f"UNREADABLE CLIP (0 frames decoded): {file_path}")
    # short clips: padding by repeating the last frame is fine; all-black is never produced silently
    while len(frames) < num_frames:
        frames.append(frames[-1])
    arr = np.stack(frames[:num_frames]).astype(np.float32) / 255.0   # (T, H, W, C)
    arr = (arr - MEAN) / STD
    return arr.transpose(0, 3, 1, 2).astype(np.float32)              # (T, C, H, W)


def check_clip_decodes(file_path):
    """Verification pass: a clip must open and decode at least one real (non-black) frame."""
    cap = cv2.VideoCapture(str(CLIPS_ROOT / file_path))
    if not cap.isOpened():
        return file_path, 0, "cannot open"
    ok_count, first_nonblack = 0, False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ok_count += 1
        if frame.mean() > 1.0:
            first_nonblack = True
    cap.release()
    status = "ok" if (ok_count > 0 and first_nonblack) else "DECODE FAILURE"
    return file_path, ok_count, status


#%% 3) Main (guard required for ProcessPoolExecutor on Windows)

if __name__ == "__main__":
    df = pd.concat([pd.read_csv(CSV_DIR / f"{s}.csv") for s in ["train", "val", "test"]],
                   ignore_index=True).reset_index(drop=True)

    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        # decode check only: every listed clip must decode >=1 non-black frame
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        report = os.path.join(OUT_DIR, "decode_report.csv")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(check_clip_decodes, df["file_path"], chunksize=8))
        pd.DataFrame(rows, columns=["file_path", "n_frames_decoded", "status"]).to_csv(report, index=False)
        bad = [r for r in rows if r[2] != "ok"]
        print(f"verify: {len(rows)} clips checked, {len(bad)} decode failures -> {report}")
        for r in bad[:20]:
            print("  FAIL:", r)
        sys.exit(0 if not bad else 1)

    n = len(df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(str(OUT_NPY), mode="w+", dtype=np.float32,
                                   shape=(n, num_frames, 3, image_size, image_size))
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, arr in zip(range(n), pool.map(extract_clip, df["file_path"], chunksize=8)):
            mm[i] = arr
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{n}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    mm.flush()
    del mm
    # row order manifest: row i <-> df row i
    df[["Patient", "file_path", "label"]].to_csv(OUT_DIR / "index.csv", index=True)
    print(f"DONE: {OUT_NPY} shape (n, {num_frames}, 3, {image_size}, {image_size}) float32, "
          f"{OUT_NPY.stat().st_size/1e9:.1f} GB, {(time.time()-t0)/60:.1f} min; index at {OUT_DIR/'index.csv'}")
