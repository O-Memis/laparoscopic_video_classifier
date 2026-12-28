# Video-Based Learning for Surgical Action Recognition

This research project fine-tunes VideoMAE, a video transformer, to classify short
**laparoscopic surgery clips**. It uses the [SLAM dataset](https://doi.org/10.6084/m9.figshare.28104782.v3),
which contains 4,097 clips from 34 patients and seven action categories.


<br><br>

## How it works

1. Read the SLAM labels and video clips.
2. Sample 16 frames from each clip and resize them to 224 x 224 pixels.
3. Fine-tune a [VideoMAE model pretrained on Kinetics-400](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics).
   Training clips are augmented on the GPU (flip, rotation, zoom, shift, brightness,
   contrast, saturation); one random draw is applied to all frames of a clip.
4. Evaluate on held-out clips and save metrics, predictions, and weights with MLflow.

<br>

The default script splits data by patient, and the patients are assigned to the
splits so that the class shares of validation and test stay close to those of the
whole dataset (about 70/14/16 % of the clips). This matters because clips from the
same patient can look similar: sharing them between training and testing can
make a model appear more accurate than it is on new patients.

<br><br>

## Experiment results

**VideoMAE-Base** — a video transformer with a Base-size
encoder (~86M parameters) that was **pretrained on Kinetics-400**, a large dataset
of short videos labeled with 400 human action classes. The pretrained model is
fine-tuned on SLAM's 7 surgical action classes. <br>

| Model | Split | Hyperparameters | Test metrics | Note |
|---|---|---|---|---|
| ViViT (dataset paper) | splitting by the supplied CSV file, clip-level | lr 7e-5, 16 frames, 768^2 | accuracy 85.90% | data leakage: all 34 patients in every split |
| VideoMAE-Base (pretrained on Kinetics-400) | supplied CSV, clip-level | lr 5e-5, batch 4, plain CE, GPU augmentation, head dropout 0.3, 80 ep | **accuracy 97.43%, F1-weighted 97.38%** | improves the paper's 85.90% in a leaky split |
| VideoMAE-Base (pretrained on Kinetics-400) | patient 21/6/7 | lr 2e-4, batch 4, weighted CE + smooth 0.1 | accuracy 63.79%, F1-weighted 64.08% | early-stopped ep 17 |
| VideoMAE-Base (pretrained on Kinetics-400) | patient 22/5/7 | lr 5e-5, batch 4, weighted CE + smooth 0.1, 90 ep | accuracy 62.76%, F1-weighted 62.51% | |
| VideoMAE-Base (pretrained on Kinetics-400) | patient 22/5/7 | lr 1e-4, batch 4, plain CE, 100 ep | accuracy 58.97%, F1-weighted 59.24% | |
| VideoMAE-Base (pretrained on Kinetics-400) | patient 22/5/7 | lr 5e-5, batch 4, plain CE, 90 ep | accuracy 58.62%, F1-weighted 58.73% | |
| VideoMAE-Base (pretrained on Kinetics-400) | patient 20/6/8, stratified | lr 5e-5, batch 4, plain CE, GPU augmentation, head dropout 0.3, 90 ep | accuracy 72.91%, F1-weighted 72.43% | |
| ViViT-Base (pretrained on Kinetics-400) | patient 20/6/8, stratified | lr 5e-5, batch 4, plain CE, GPU augmentation, head dropout 0.3, 78 ep | **accuracy 75.70%, F1-weighted 75.64%** | best patient-wise result so far |
| ViViT-Base (pretrained on Kinetics-400) | patient 20/6/8, stratified | lr 5e-5, batch 8, plain CE, GPU augmentation, head dropout 0.3, 84 ep | accuracy 73.37%, F1-weighted 73.21% | batch-size follow-up; within noise of batch 4 |
| VideoMAE V2-Base (pretrained on UnlabeledHybrid-1M) | patient 20/6/8, stratified | lr 5e-5, batch 4, plain CE, GPU augmentation, head dropout 0.3, 48 ep | accuracy 73.53%, F1-weighted 73.40% | custom modeling code from OpenGVLab/VideoMAEv2 |


<br>

Patient-wise runs use disjoint patient groups. Bootstrap 95% intervals span roughly
39-85% (only 7-8 test patients per run). 

<br><br>

## Split protocol and comparability with the dataset paper

The dataset paper reports a ViViT test accuracy of 85.90% on the supplied split.
The following points were verified from the dataset files, the paper, and the
authors' public code (checked 2026-12-16): <br>

- The supplied split is clip-level (70/15/15 %) and stratified by class. All 34
  patients appear in train, validation, and test.
- Clips are consecutive 30-frame chunks (`_partN`) of the same action segment.
  For 95.5% of the test clips, a neighbouring chunk of the same segment is present
  in train or validation; 87% of the segments span more than one split, and 99% of
  the test videos also occur in train.
- The paper's per-class test accuracies correspond to the 622 clips of the
  supplied `test.csv`. The reference ViViT is a small model trained from scratch
  (dimension 192, depth 4), with per-frame augmentation.
- Among the 21 works citing the dataset paper (OpenAlex, 2026-12-16), no
  patient-wise SLAM benchmark was found. For some of them only the abstract or
  README could be checked. <br>

Therefore, 85.90% (and the 95.98% pilot above) cannot be compared with the
patient-wise results; both measure partly the recognition of near-duplicate clips
from the same recordings.

<br><br>

## Future implementations

- Higher input resolution (the 224 x 224 cache would have to be regenerated).
- Freezing the first transformer blocks and fine-tuning only the remaining ones
  (gradient checkpointing must then use `use_reentrant=False`).
- Reporting patient-wise cross-validation (mean and standard deviation) instead of
  a single seven-patient test split.
- Reducing the influence of patient 474, who provides 23% of all clips.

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

### Prepare the frame cache (optional)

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
directory (single experiment `VideoMAE-SLAM`; all runs, including the ViViT ones,
live in its one folder). The script selects the checkpoint with the best validation accuracy.
For the VideoMAE V2 run, the official model code is kept locally as
`code/model_videomaev2.py` (renamed from `modeling_videomaev2.py`).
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

