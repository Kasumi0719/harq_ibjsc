"""
信道模型: AWGN / 瑞利衰落
"""
import torch
import torch.nn as nn
import numpy as np


class AWGNChannel(nn.Module):
    def __init__(self, snr_db=0.0):
        super().__init__()
        self.snr_db = snr_db

    def set_snr(self, snr_db):
        self.snr_db = snr_db

    def forward(self, x):
        snr_lin = 10 ** (self.snr_db / 10)
        noise_power = 1.0 / snr_lin
        noise = torch.sqrt(torch.tensor(noise_power / 2, device=x.device)) * torch.randn_like(x)
        return x + noise


class RayleighChannel(nn.Module):
    def __init__(self, snr_db=0.0):
        super().__init__()
        self.snr_db = snr_db

    def set_snr(self, snr_db):
        self.snr_db = snr_db

    def forward(self, x):
        h_r = torch.randn(x.shape[0], x.shape[1], device=x.device) / np.sqrt(2)
        h_i = torch.randn(x.shape[0], x.shape[1], device=x.device) / np.sqrt(2)
        h = torch.complex(h_r, h_i)
        faded = h * x
        snr_lin = 10 ** (self.snr_db / 10)
        noise_power = 1.0 / snr_lin
        noise = torch.complex(
            torch.randn_like(x.real) * np.sqrt(noise_power / 2),
            torch.randn_like(x.imag) * np.sqrt(noise_power / 2),
        )
        return faded + noise


class ChannelModel(nn.Module):
    def __init__(self, channel_type="awgn", snr_db=0.0):
        super().__init__()
        if channel_type == "awgn":
            self.channel = AWGNChannel(snr_db)
        elif channel_type == "rayleigh":
            self.channel = RayleighChannel(snr_db)
        else:
            raise ValueError(f"Unknown channel: {channel_type}")

    def set_snr(self, snr_db):
        self.channel.set_snr(snr_db)

    def forward(self, x):
        return self.channel(x)
