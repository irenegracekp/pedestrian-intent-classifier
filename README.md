# Pedestrian Crossing Intention Classifier

A binary classifier that predicts whether a pedestrian will **cross the street** or **wait** from a sequence of video frames. Built with a frozen ResNet-18 backbone for spatial feature extraction and an LSTM for temporal reasoning.

![Architecture](https://img.shields.io/badge/architecture-ResNet--18%20%2B%20LSTM-blue)
![Dataset](https://img.shields.io/badge/dataset-JAAD-green)
![Python](https://img.shields.io/badge/python-3.8%2B-yellow)

## How It Works

```
10-frame pedestrian clip (cropped from driving video)
    → ResNet-18 extracts 512-dim features per frame
    → LSTM (128 hidden) processes the temporal sequence
    → Binary classifier outputs: cross or wait
```

The model sees **cropped pedestrian regions** (not full frames), using bounding box annotations from the dataset. It learns to read body language cues — posture, orientation, movement patterns — across 10 frames (~1 second of video at 10fps effective rate).

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 80.1% |
| Test Precision | 63.4% |
| Test Recall | 33.0% |
| Test F1 | 43.4% |
| Best Val Accuracy | 83.75% |

The model is conservative — it's very accurate at predicting "wait" (94%) but more cautious about predicting "cross", which is arguably the safer behavior for an autonomous driving application.

## Dataset

Uses the [JAAD dataset](https://github.com/ykotseruba/JAAD) — 346 driving videos with 686 behavior-annotated pedestrians. Each pedestrian has:
- Bounding boxes per frame
- Crossing behavior labels (crossing / not-crossing)
- Decision points (when the pedestrian decides to cross)

The `intention` sequence type truncates tracks at the decision point, so the model only sees frames **before** the pedestrian visibly starts crossing — making this a true prediction task.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up JAAD dataset

```bash
# Clone JAAD repo
git clone https://github.com/ykotseruba/JAAD.git

# Download video clips (~3.1GB)
cd JAAD
wget http://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip
unzip JAAD_clips.zip
rm JAAD_clips.zip
cd ..

# Extract frames (takes a while)
python -c "
import sys; sys.path.insert(0, 'JAAD')
from jaad_data import JAAD
imdb = JAAD(data_path='JAAD')
imdb.extract_and_save_images()
"
```

### 3. Train

```bash
python train.py
```

Training runs for 30 epochs with early checkpoint saving based on validation accuracy. On CPU this takes several hours; on GPU it's much faster.

### 4. Evaluate

```bash
python evaluate.py
```

### 5. Visualize predictions

```bash
python visualize.py
```

Generates PNG strips and animated GIFs in `visualizations/` showing pedestrian sequences with bounding boxes and model predictions.

## Project Structure

```
pedestrian_classier/
    config.py          # Hyperparameters and paths
    model.py           # ResNet-18 + LSTM architecture
    dataset.py         # JAAD dataset wrapper
    train.py           # Training loop with validation
    evaluate.py        # Test metrics and single-clip inference
    visualize.py       # Prediction visualizations
    requirements.txt   # Dependencies
    JAAD/              # JAAD dataset (not tracked in git)
```

## Architecture Details

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Backbone | ResNet-18 (frozen) | 512-dim output fits LSTM naturally, clean layer surgery |
| Temporal model | LSTM (hidden=128, 1 layer) | Sufficient for 10-step sequences |
| Sequence length | 10 frames | ~1 second of video at effective 10fps |
| Frame stride | 3 (30fps → 10fps) | Captures motion without redundancy |
| Loss | BCEWithLogitsLoss | With pos_weight for class imbalance |
| Optimizer | Adam (lr=1e-3) | With ReduceLROnPlateau scheduler |
| Gradient clipping | max_norm=1.0 | Prevents LSTM exploding gradients |

## References

- A. Rasouli, I. Kotseruba, J.K. Tsotsos. "Are They Going to Cross? A Benchmark Dataset and Baseline for Pedestrian Crosswalk Behavior." ICCV Workshop, 2017.
- JAAD Dataset: https://github.com/ykotseruba/JAAD
