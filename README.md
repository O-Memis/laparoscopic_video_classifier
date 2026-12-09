# Video-Based Learning for Surgical Action Recognition

This research project fine-tunes VideoMAE, a video transformer, to classify short
laparoscopic surgery clips. It uses the [SLAM dataset](https://doi.org/10.6084/m9.figshare.28104782.v3),
which contains 4,097 clips from 34 patients and seven action categories.

<br>

**Status:** experimental research, not a clinical tool. 

<br><br>

## How it works

1. Read the SLAM labels and video clips.
2. Sample 16 frames from each clip and resize them to 224 x 224 pixels.
3. Fine-tune a [VideoMAE model pretrained on Kinetics-400](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics).
4. Evaluate on held-out clips and save metrics, predictions, and weights with MLflow.

<br>

The default script splits data by patient. This matters because clips from the
same patient can look similar: sharing them between training and testing can
make a model appear more accurate than it is on new patients.

<br><br>

## Preliminary results

| Experiment | Test accuracy | Weighted F1 | Important limitation |
|---|---:|---:|---|
| Three-epoch pilot, supplied SLAM split | 95.98% | 96.05% | All 34 patients appear in every split; this is not an unseen-patient result. |
| Patient-wise run | 63.79% | 64.08% | One run; seven test patients. |

<br>

The patient-wise run used 21 training, six validation, and seven test patients. <br>
It is a preliminary result, not a clinical validation. The dataset paper reports
ViViT results on its supplied split; they cannot be directly compared with a
patient-wise result. The current script's default split and settings have since
changed, so running it will not reproduce that earlier run exactly.

<br><br>

## Files

```text
code/
  preprocess_slam_frames.py  Prepare a frame cache.
  train_videomae_slam.py     Train and evaluate VideoMAE.
```
<br>

Datasets, cached frames, trained weights, and MLflow runs are not included in
the repository. They must be obtained or generated separately.

<br><br>

## Setup

The scripts were developed on Windows with Python from Anaconda, an NVIDIA
RTX 4060 GPU, and CUDA-enabled PyTorch. The current training script assumes a
CUDA GPU and defaults to bfloat16; CPU-only execution is not supported reliably.
Use a GPU that supports bfloat16, or review the script settings before running. <br>

The observed environment includes PyTorch 2.5.1 with CUDA 12.1, Transformers
4.57.3, NumPy 1.26.4, pandas 2.3.3, OpenCV 4.10.0, scikit-learn 1.4.2,
Matplotlib 3.8.4, and MLflow 3.12.0. There is no dependency lock file yet.
Install a compatible PyTorch build using the
[official instructions](https://pytorch.org/get-started/locally/), then install
the remaining packages in your chosen Python environment, for example:

```powershell
python -m pip install "transformers==4.57.3" "numpy==1.26.4" "pandas==2.3.3" "opencv-python==4.10.0.84" "scikit-learn==1.4.2" "matplotlib==3.8.4" "mlflow==3.12.0"
```

No packages are installed automatically by the repository.

<br><br>

### Prepare the data

Download SLAM version 3 from [Figshare](https://doi.org/10.6084/m9.figshare.28104782.v3). <br>
The release is approximately 6.25 GB before extraction. It contains CSV files
and RAR archives; use a RAR-compatible extractor to unpack the patient folders.
Arranged files as follows:

```text
data/
  slam/
    extracted/
      train.csv
      val.csv
      test.csv
    clips/
      058/
        Clip_P058_...mp4
      ... other patient folders ...
```

Each `file_path` in the CSV must resolve relative to `data/slam/clips/`. Review
the dataset's current usage terms before downloading or sharing it. Figshare's
version 3 API did not provide a license value when checked; the
[dataset paper](https://doi.org/10.1038/s41597-025-05093-7) has its own terms.

<br><br>

### Prepare the frame cache

From the project root:

```powershell
python code\preprocess_slam_frames.py
```

<br>

The default training setup requires this step. It creates a roughly **39.5 GB**
frame array plus an index under `data/slam/frames16f32/`; allow additional space
for extracted videos and model artifacts. **Running it again overwrites the
existing cache.** A failed decode can currently produce blank frames, so inspect
the data and logs before relying on the cache.

<br><br>

### Train

Review the settings at the top of `code/train_videomae_slam.py`, then run:

```powershell
python code\train_videomae_slam.py
```

<br>

The first run may download the pretrained model from Hugging Face. Training can
take several hours and writes checkpoints and results to the local `mlflow/`
directory. The script selects the checkpoint with the best validation accuracy.
To view runs after one exists:

```powershell
mlflow ui --backend-store-uri .\mlflow
```

<br>

Open the address printed by MLflow in a browser.

<br><br>

## Sources and licenses

- Ye et al., [A Comprehensive Video Dataset for Surgical Laparoscopic Action Analysis](https://doi.org/10.1038/s41597-025-05093-7).
- Tong et al., [VideoMAE](https://arxiv.org/abs/2203.12602).
- The pretrained [model card](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics)
  lists CC BY-NC 4.0. Dataset, model, and article terms are separate; check each
  before reuse, especially for commercial purposes.
- No license for this repository's own code has been specified yet.
