import numpy as np
import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 28, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(28, 64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.linear2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.dropout(x) 
        x = self.relu3(self.linear1(x))
        return self.linear2(x)


class CustomCNNWrapper:
    def __init__(self, weights_path=None, device="cuda"):
        self.device = device
        self.model = CNN().to(self.device)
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