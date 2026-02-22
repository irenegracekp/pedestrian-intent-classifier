import torch
import torch.nn as nn
import torchvision.models as models

from config import HIDDEN_SIZE, NUM_LSTM_LAYERS, DROPOUT, FREEZE_BACKBONE


class PedestrianIntentionNet(nn.Module):
    def __init__(
        self,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LSTM_LAYERS,
        dropout=DROPOUT,
        freeze_backbone=FREEZE_BACKBONE,
    ):
        super().__init__()

        # ResNet-18 backbone without the final fc layer
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_dim = 512

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.freeze_backbone = freeze_backbone

        # Temporal model
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # Classifier head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)

        # Extract features
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(x)  # (B*T, 512, 1, 1)
        else:
            features = self.backbone(x)

        features = features.squeeze(-1).squeeze(-1)  # (B*T, 512)
        features = features.reshape(B, T, self.feature_dim)  # (B, T, 512)

        # Temporal reasoning
        lstm_out, _ = self.lstm(features)  # (B, T, hidden_size)
        last_timestep = lstm_out[:, -1, :]  # (B, hidden_size)

        # Classify
        out = self.dropout(last_timestep)
        logit = self.classifier(out)  # (B, 1)
        return logit


if __name__ == "__main__":
    model = PedestrianIntentionNet()
    x = torch.randn(2, 10, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 1), f"Expected (2, 1), got {out.shape}"
    print(f"Shape test passed: input {x.shape} -> output {out.shape}")
