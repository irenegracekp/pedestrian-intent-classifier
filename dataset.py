import os
import sys

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from config import JAAD_PATH, SEQ_LEN, FSTRIDE, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


class JAADIntentionDataset(Dataset):
    def __init__(self, jaad_path=JAAD_PATH, split="train", seq_len=SEQ_LEN, transform=None):
        self.seq_len = seq_len
        self.transform = transform or self._default_transform()

        # Import JAAD API
        sys.path.insert(0, jaad_path)
        from jaad_data import JAAD

        imdb = JAAD(data_path=jaad_path)

        # Generate intention-labeled trajectory sequences
        # Returns dict: {'image': [[paths], ...], 'bbox': [[boxes], ...],
        #                'intent': [[[label], ...], ...], ...}
        data = imdb.generate_data_trajectory_sequence(
            split, seq_type="intention", fstride=FSTRIDE,
        )

        self.samples = []
        num_tracks = len(data["image"])
        for i in range(num_tracks):
            image_paths = data["image"][i]
            bboxes = data["bbox"][i]
            # intent is [[label], [label], ...] per track — same label repeated
            label = data["intent"][i][0][0]

            # Skip ambiguous labels (-1)
            if label not in (0, 1):
                continue

            # Need at least seq_len frames
            n_frames = len(image_paths)
            if n_frames < seq_len:
                continue

            # Take the last seq_len frames of the sequence
            start = n_frames - seq_len
            selected_paths = image_paths[start:]

            # Skip if any frame images are missing (partial extraction)
            if not all(os.path.exists(p) for p in selected_paths):
                continue

            self.samples.append((
                selected_paths,
                bboxes[start:],
                float(label),
            ))

    def _default_transform(self):
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_paths, bboxes, label = self.samples[idx]
        frames = []

        for img_path, bbox in zip(image_paths, bboxes):
            img = Image.open(img_path).convert("RGB")

            # Crop pedestrian region using bbox [x1, y1, x2, y2]
            x1, y1, x2, y2 = [int(c) for c in bbox]
            # Clamp to image bounds
            w, h = img.size
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            crop = img.crop((x1, y1, x2, y2))

            frame = self.transform(crop)
            frames.append(frame)

        frames = torch.stack(frames, dim=0)  # (T, 3, 224, 224)
        label = torch.tensor(label, dtype=torch.float32)
        return frames, label
