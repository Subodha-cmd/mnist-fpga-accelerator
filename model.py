import torch
from torch import nn
from torch.nn import functional as F


class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 3, kernel_size=5)
        self.conv2 = nn.Conv2d(3, 3, kernel_size=5)
        self.fc = nn.Linear(48, 10)

    def forward(self, x):
        # [N, 1, 28, 28] -> [N, 3, 24, 24]
        x = self.conv1(x)

        # -> [N, 3, 12, 12]
        x = F.relu(F.max_pool2d(x, 2))

        # -> [N, 3, 8, 8]
        x = self.conv2(x)

        # -> [N, 3, 4, 4]
        x = F.relu(F.max_pool2d(x, 2))

        # Channel-first flattening: 3 * 4 * 4 = 48
        x = torch.flatten(x, 1)

        # Ten raw class scores.
        return self.fc(x)