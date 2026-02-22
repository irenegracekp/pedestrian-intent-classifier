import os
import torch

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
JAAD_PATH = os.path.join(PROJECT_ROOT, "JAAD")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

# Model
SEQ_LEN = 10
HIDDEN_SIZE = 128
NUM_LSTM_LAYERS = 1
DROPOUT = 0.3
FREEZE_BACKBONE = True

# Training
BATCH_SIZE = 8
NUM_EPOCHS = 30
LR = 1e-3
GRAD_CLIP_MAX_NORM = 1.0
NUM_WORKERS = 2
PIN_MEMORY = True

# Frame sampling
FSTRIDE = 3  # 30fps -> ~10fps effective rate

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Input size
IMAGE_SIZE = 224

# LR scheduler
LR_PATIENCE = 5
