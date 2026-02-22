import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from config import (
    BATCH_SIZE, NUM_EPOCHS, LR, DEVICE, CHECKPOINT_DIR,
    NUM_WORKERS, PIN_MEMORY, GRAD_CLIP_MAX_NORM, LR_PATIENCE,
    IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
)
from model import PedestrianIntentionNet
from dataset import JAADIntentionDataset


def get_transforms(train=True):
    t = []
    t.append(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)))
    if train:
        t.append(transforms.RandomHorizontalFlip())
        t.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return transforms.Compose(t)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for frames, labels in loader:
        frames = frames.to(device)
        labels = labels.to(device).unsqueeze(1)  # (B, 1)

        optimizer.zero_grad()
        logits = model(frames)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_MAX_NORM)
        optimizer.step()

        total_loss += loss.item() * frames.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)
            labels = labels.to(device).unsqueeze(1)

            logits = model(frames)
            loss = criterion(logits, labels)

            total_loss += loss.item() * frames.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Datasets
    train_dataset = JAADIntentionDataset(split="train", transform=get_transforms(train=True))
    val_dataset = JAADIntentionDataset(split="val", transform=get_transforms(train=False))

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
    )

    # Model
    model = PedestrianIntentionNet().to(DEVICE)

    # Class imbalance: JAAD has ~495 cross vs ~191 wait
    pos_weight = torch.tensor([191.0 / 495.0]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=LR_PATIENCE,
    )

    best_val_acc = 0.0
    best_path = os.path.join(CHECKPOINT_DIR, "best.pt")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_acc)

        print(
            f"Epoch {epoch}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
            }, best_path)
            print(f"  -> Saved best model (val_acc={val_acc:.4f})")

    print(f"Training complete. Best val accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
