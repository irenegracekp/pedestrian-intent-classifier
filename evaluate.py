import argparse
import os

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from PIL import Image

from config import (
    BATCH_SIZE, DEVICE, CHECKPOINT_DIR, NUM_WORKERS, PIN_MEMORY,
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, SEQ_LEN,
)
from model import PedestrianIntentionNet
from dataset import JAADIntentionDataset


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)
            logits = model(frames)
            probs = torch.sigmoid(logits).squeeze(1)
            preds = (probs >= 0.5).long()

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.long().tolist())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion_matrix": cm}


def predict_single_clip(model, clip_dir, device):
    """Run inference on a directory of frame images."""
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # Load frames sorted by filename
    frame_files = sorted([
        f for f in os.listdir(clip_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    if len(frame_files) < SEQ_LEN:
        raise ValueError(f"Need at least {SEQ_LEN} frames, found {len(frame_files)}")

    # Take the last SEQ_LEN frames
    frame_files = frame_files[-SEQ_LEN:]
    frames = []
    for fname in frame_files:
        img = Image.open(os.path.join(clip_dir, fname)).convert("RGB")
        frames.append(transform(img))

    clip = torch.stack(frames, dim=0).unsqueeze(0).to(device)  # (1, T, 3, H, W)

    model.eval()
    with torch.no_grad():
        logit = model(clip)
        prob = torch.sigmoid(logit).item()

    label = 1 if prob >= 0.5 else 0
    label_str = "cross" if label == 1 else "wait"
    print(f"Prediction: {label_str} (confidence: {prob:.4f})")
    return label, prob


def main():
    parser = argparse.ArgumentParser(description="Evaluate pedestrian intention classifier")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(CHECKPOINT_DIR, "best.pt"),
                        help="Path to model checkpoint")
    parser.add_argument("--clip_dir", type=str, default=None,
                        help="Directory of frame images for single-clip inference")
    args = parser.parse_args()

    # Load model
    model = PedestrianIntentionNet().to(DEVICE)
    checkpoint = torch.load(args.checkpoint, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from {args.checkpoint} (epoch {checkpoint['epoch']}, val_acc={checkpoint['val_acc']:.4f})")

    if args.clip_dir:
        predict_single_clip(model, args.clip_dir, DEVICE)
    else:
        test_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        test_dataset = JAADIntentionDataset(split="test", transform=test_transform)
        test_loader = DataLoader(
            test_dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        )
        print(f"Test samples: {len(test_dataset)}")
        evaluate(model, test_loader, DEVICE)


if __name__ == "__main__":
    main()
