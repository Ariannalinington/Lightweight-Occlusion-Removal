# network/discriminator.py
# -*- coding: utf-8 -*-
"""
RED Discriminator with Hinge Loss.
Utilizzato in PEPSI++ come discriminatore per la loss avversaria.
Implementa un discriminatore convoluzionale con spectral normalization.
"""

import torch.nn as nn
from torch.nn.utils import spectral_norm as SN

__all__ = ["REDDiscriminatorHinge"]

class REDDiscriminatorHinge(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        def block(cin, cout, k=5, s=2, p=2):
            return nn.Sequential(
                SN(nn.Conv2d(cin, cout, k, s, p)),
                nn.LeakyReLU(0.2, inplace=True),
            )
        self.net = nn.Sequential(
            block(in_channels, 64),
            block(64, 128),
            block(128, 256),
            block(256, 512),
            SN(nn.Conv2d(512, 1, kernel_size=5, stride=1, padding=2))
        )

    def forward(self, x):
        return self.net(x)   