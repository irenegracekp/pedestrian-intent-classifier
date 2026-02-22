"""Visualize model predictions on pedestrian sequences."""
import os
import sys
import random

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from config import (
    JAAD_PATH, SEQ_LEN, FSTRIDE, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    DEVICE, CHECKPOINT_DIR,
)
from model import PedestrianIntentionNet


def load_model(checkpoint_path=None):
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "best.pt")
    model = PedestrianIntentionNet().to(DEVICE)
    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def get_samples(split="test", max_samples=10):
    """Load raw sample data (paths, bboxes, labels) from JAAD."""
    sys.path.insert(0, JAAD_PATH)
    from jaad_data import JAAD

    imdb = JAAD(data_path=JAAD_PATH)
    data = imdb.generate_data_trajectory_sequence(
        split, seq_type="intention", fstride=FSTRIDE,
    )

    samples = []
    for i in range(len(data["image"])):
        image_paths = data["image"][i]
        bboxes = data["bbox"][i]
        label = data["intent"][i][0][0]
        if label not in (0, 1):
            continue
        n = len(image_paths)
        if n < SEQ_LEN:
            continue
        start = n - SEQ_LEN
        samples.append({
            "image_paths": image_paths[start:],
            "bboxes": bboxes[start:],
            "label": int(label),
        })
    return samples


def predict_sample(model, sample):
    """Run model on a single sample, return prediction and confidence."""
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    frames = []
    for img_path, bbox in zip(sample["image_paths"], sample["bboxes"]):
        img = Image.open(img_path).convert("RGB")
        x1, y1, x2, y2 = [int(c) for c in bbox]
        w, h = img.size
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = img.crop((x1, y1, x2, y2))
        frames.append(transform(crop))

    clip = torch.stack(frames).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logit = model(clip)
        prob = torch.sigmoid(logit).item()

    pred = 1 if prob >= 0.5 else 0
    return pred, prob


def draw_sequence_strip(sample, pred, prob, out_path):
    """Draw a horizontal strip: full frames with bbox + cropped pedestrian below."""
    paths = sample["image_paths"]
    bboxes = sample["bboxes"]
    label = sample["label"]

    # Use frames at indices 0, 3, 6, 9 (4 frames spread across the 10)
    indices = [0, 3, 6, 9]
    thumb_w, thumb_h = 320, 180  # full frame thumbnails
    crop_h = 150  # cropped pedestrian height
    padding = 10
    n = len(indices)

    total_w = n * thumb_w + (n + 1) * padding
    total_h = padding + thumb_h + padding + crop_h + padding + 40  # 40 for text

    canvas = Image.new("RGB", (total_w, total_h), (30, 30, 30))
    draw = ImageDraw.Draw(canvas)

    for j, idx in enumerate(indices):
        x_off = padding + j * (thumb_w + padding)

        # Draw full frame with bbox
        img = Image.open(paths[idx]).convert("RGB")
        bbox = bboxes[idx]
        bx1, by1, bx2, by2 = [int(c) for c in bbox]

        img_draw = ImageDraw.Draw(img)
        color = (0, 255, 0) if label == 1 else (255, 100, 100)
        for t in range(3):  # thick bbox
            img_draw.rectangle([bx1 - t, by1 - t, bx2 + t, by2 + t], outline=color)

        thumb = img.resize((thumb_w, thumb_h))
        canvas.paste(thumb, (x_off, padding))

        # Draw frame number
        draw.text((x_off + 5, padding + 3), f"t={idx}", fill=(255, 255, 255))

        # Draw cropped pedestrian below
        orig = Image.open(paths[idx]).convert("RGB")
        w, h = orig.size
        bx1c = max(0, bx1)
        by1c = max(0, by1)
        bx2c = min(w, bx2)
        by2c = min(h, by2)
        crop = orig.crop((bx1c, by1c, bx2c, by2c))
        # Resize keeping aspect ratio to fit crop_h
        cw, ch = crop.size
        if ch > 0:
            ratio = crop_h / ch
            crop = crop.resize((max(1, int(cw * ratio)), crop_h))
        # Center the crop in its slot
        crop_x = x_off + (thumb_w - crop.size[0]) // 2
        crop_y = padding + thumb_h + padding
        canvas.paste(crop, (crop_x, crop_y))

    # Draw prediction text at bottom
    gt_str = "CROSS" if label == 1 else "WAIT"
    pred_str = "CROSS" if pred == 1 else "WAIT"
    correct = pred == label

    text_y = total_h - 35
    gt_color = (0, 255, 0) if label == 1 else (255, 100, 100)
    pred_color = (0, 255, 0) if correct else (255, 50, 50)

    draw.text((padding, text_y), f"Ground Truth: {gt_str}", fill=gt_color)
    draw.text((padding + 250, text_y),
              f"Prediction: {pred_str} ({prob:.1%})",
              fill=pred_color)
    status = "CORRECT" if correct else "WRONG"
    draw.text((padding + 550, text_y), status,
              fill=(0, 255, 0) if correct else (255, 50, 50))

    # Video name
    vid = paths[0].split("/")[-2]
    draw.text((total_w - 150, text_y), vid, fill=(180, 180, 180))

    canvas.save(out_path)
    return canvas


def make_gif(sample, pred, prob, out_path):
    """Create an animated GIF of the full 10-frame sequence with bbox overlay."""
    paths = sample["image_paths"]
    bboxes = sample["bboxes"]
    label = sample["label"]
    thumb_w, thumb_h = 480, 270

    frames_gif = []
    for idx in range(len(paths)):
        img = Image.open(paths[idx]).convert("RGB")
        bbox = bboxes[idx]
        bx1, by1, bx2, by2 = [int(c) for c in bbox]

        img_draw = ImageDraw.Draw(img)
        color = (0, 255, 0) if label == 1 else (255, 100, 100)
        for t in range(4):
            img_draw.rectangle([bx1 - t, by1 - t, bx2 + t, by2 + t], outline=color)

        # Add text overlay
        gt_str = "CROSS" if label == 1 else "WAIT"
        pred_str = "CROSS" if pred == 1 else "WAIT"
        img_draw.rectangle([0, 0, 400, 60], fill=(0, 0, 0, 180))
        img_draw.text((10, 5), f"GT: {gt_str}  Pred: {pred_str} ({prob:.1%})",
                       fill=(255, 255, 255))
        img_draw.text((10, 30), f"Frame {idx + 1}/{len(paths)}",
                       fill=(200, 200, 200))

        thumb = img.resize((thumb_w, thumb_h))
        frames_gif.append(thumb)

    frames_gif[0].save(
        out_path, save_all=True, append_images=frames_gif[1:],
        duration=300, loop=0,
    )


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "visualizations")
    os.makedirs(out_dir, exist_ok=True)

    model = load_model()
    samples = get_samples("test")
    random.seed(42)
    random.shuffle(samples)

    # Pick a mix: some cross, some wait
    cross_samples = [s for s in samples if s["label"] == 1]
    wait_samples = [s for s in samples if s["label"] == 0]
    selected = cross_samples[:4] + wait_samples[:4]

    print(f"Generating visualizations for {len(selected)} samples...")

    for i, sample in enumerate(selected):
        pred, prob = predict_sample(model, sample)
        gt = "cross" if sample["label"] == 1 else "wait"
        pr = "cross" if pred == 1 else "wait"
        correct = "ok" if pred == sample["label"] else "wrong"

        # Strip image
        strip_path = os.path.join(out_dir, f"{i:02d}_{gt}_pred{pr}_{correct}.png")
        draw_sequence_strip(sample, pred, prob, strip_path)
        print(f"  [{i}] GT={gt} Pred={pr}({prob:.1%}) {correct} -> {strip_path}")

        # Animated GIF
        gif_path = os.path.join(out_dir, f"{i:02d}_{gt}_pred{pr}_{correct}.gif")
        make_gif(sample, pred, prob, gif_path)

    print(f"\nDone! Visualizations saved to {out_dir}/")


if __name__ == "__main__":
    main()
