"""Five mutually exclusive age bands with the paper's weight-tied trunk."""
from torch import nn
from torch.nn import functional as F

from agelens.age_mlp import AgeMLP
from agelens.multi_age import COMMON_THRESHOLDS


class SharedTrunk(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.bias2 = nn.Parameter(linear.bias.detach().clone())

    def forward(self, features):
        hidden = self.linear(features).relu()
        return F.linear(hidden, self.linear.weight, self.bias2).relu()


class BandMLP(AgeMLP):
    def __init__(self):
        super().__init__((512, 512, 512), 102)
        self.trunk = SharedTrunk(self.trunk[0])
        self.band_head = nn.Linear(512, len(COMMON_THRESHOLDS) + 1)

    def joint_logits(self, x):
        hidden = self.trunk(x)
        return self.age_head(hidden), self.band_head(hidden)
