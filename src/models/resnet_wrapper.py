import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNet18Digits(nn.Module):

    def __init__(self, size=224, pretrained=True):
        super().__init__()
        self.size = size
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(512, 10)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.set_stage(1)

    def set_stage(self, stage):

        self.trainable = {"fc"} if stage == 1 else {"layer4", "fc"}
        for name, child in self.backbone.named_children():
            for p in child.parameters():
                p.requires_grad = name in self.trainable
        self.train(self.training)          

    def train(self, mode=True):
        super().train(mode)

        if mode:
            for name, child in self.backbone.named_children():
                if name not in self.trainable:
                    child.eval()
        return self

    def forward(self, x):                 
        x = F.interpolate(x, size=(self.size, self.size),
                            mode="bilinear", align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.backbone(x)


class ResNetWrapper:


    def __init__(self, weights_path=None, size=224, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ResNet18Digits(size=size, pretrained=weights_path is None).to(self.device)
        if weights_path:
            state = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def predict_proba(self, batch):
        x = torch.from_numpy(np.asarray(batch, dtype=np.float32))
        x = x.unsqueeze(1).to(self.device)
        return torch.softmax(self.model(x), dim=1).cpu().numpy()

    def __call__(self, batch):
        return self.predict_proba(batch).argmax(axis=1).tolist()