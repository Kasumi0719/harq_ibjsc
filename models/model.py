"""
HARQ-IBJSC 网络结构
E_phi1/D_theta1: 初传链路编解码器
E_phi2/D_theta2: 重传链路编解码器
E_gamma: 互信息估计器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class JSCCEncoder(nn.Module):
    """Deep JSCC 编码器: 图像 -> 复数信道符号

    128x256 -> 64x128 -> 32x64 -> 16x32 -> 8x16 -> flatten -> k 复数符号
    """

    def __init__(self, cfg):
        super().__init__()
        self.channel_dim = cfg.channel_dim
        bc = cfg.enc_base_channels
        btc = cfg.enc_bottleneck_channels

        self.net = nn.Sequential(
            nn.Conv2d(cfg.in_channels, bc, 3, stride=2, padding=1),
            nn.BatchNorm2d(bc), nn.ReLU(True),
            nn.Conv2d(bc, bc * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(bc * 2), nn.ReLU(True),
            nn.Conv2d(bc * 2, bc * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(bc * 4), nn.ReLU(True),
            nn.Conv2d(bc * 4, btc, 3, stride=2, padding=1),
            nn.BatchNorm2d(btc), nn.ReLU(True),
        )
        # 8x16xbtc -> flatten -> k*2 (real+imag)
        h_out, w_out = cfg.image_h // 16, cfg.image_w // 16
        self.fc = nn.Linear(h_out * w_out * btc, cfg.channel_dim * 2)

    def forward(self, x):
        f = self.net(x)
        f = f.flatten(1)
        out = self.fc(f)
        z = torch.complex(out[:, :self.channel_dim], out[:, self.channel_dim:])
        # 功率归一化
        power = torch.mean(torch.abs(z) ** 2, dim=1, keepdim=True)
        z = z / torch.sqrt(power + 1e-8)
        return z


class JSCCDecoder(nn.Module):
    """Deep JSCC 解码器: 信道符号 -> 图像

    单链路: k 复数符号 -> 图像
    双链路: 拼接 ẑ1+ẑ2 -> 图像
    """

    def __init__(self, cfg, dual_link=False):
        super().__init__()
        bc = cfg.enc_base_channels
        btc = cfg.enc_bottleneck_channels
        in_k = cfg.channel_dim * 2 if dual_link else cfg.channel_dim

        h_out, w_out = cfg.image_h // 16, cfg.image_w // 16
        self.fc = nn.Linear(in_k, h_out * w_out * btc)
        self.h_out, self.w_out = h_out, w_out
        self.btc = btc

        self.net = nn.Sequential(
            nn.ConvTranspose2d(btc, bc * 4, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc * 4), nn.ReLU(True),
            nn.ConvTranspose2d(bc * 4, bc * 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc * 2), nn.ReLU(True),
            nn.ConvTranspose2d(bc * 2, bc, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc), nn.ReLU(True),
            nn.ConvTranspose2d(bc, bc, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc), nn.ReLU(True),
            nn.Conv2d(bc, cfg.in_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, *z_inputs):
        z_cat = torch.cat(z_inputs, dim=1)
        f = self.fc(z_cat).view(-1, self.btc, self.h_out, self.w_out)
        return self.net(f)


class MI_ESTIMATOR(nn.Module):
    """互信息估计器 E_gamma: (ẑ1, z2) -> x_recon

    用于 vCLUB 上界估计 I(x; ẑ1, z2)
    """

    def __init__(self, cfg):
        super().__init__()
        bc = cfg.enc_base_channels
        btc = cfg.enc_bottleneck_channels
        in_k = cfg.channel_dim * 2  # ẑ1 + z2 拼接

        h_out, w_out = cfg.image_h // 16, cfg.image_w // 16
        self.fc = nn.Linear(in_k, h_out * w_out * btc)
        self.h_out, self.w_out = h_out, w_out
        self.btc = btc

        self.net = nn.Sequential(
            nn.ConvTranspose2d(btc, bc * 4, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc * 4), nn.ReLU(True),
            nn.ConvTranspose2d(bc * 4, bc * 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc * 2), nn.ReLU(True),
            nn.ConvTranspose2d(bc * 2, bc, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc), nn.ReLU(True),
            nn.ConvTranspose2d(bc, bc, 4, stride=2, padding=1),
            nn.BatchNorm2d(bc), nn.ReLU(True),
            nn.Conv2d(bc, cfg.in_channels, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z_hat1, z2):
        f = torch.cat([z_hat1, z2], dim=1)
        f = self.fc(f).view(-1, self.btc, self.h_out, self.w_out)
        return self.net(f)


class HARQIBJSC(nn.Module):
    """HARQ-IBJSC 完整系统封装"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder1 = JSCCEncoder(cfg)
        self.decoder1 = JSCCDecoder(cfg, dual_link=False)
        self.encoder2 = JSCCEncoder(cfg)
        self.decoder2 = JSCCDecoder(cfg, dual_link=True)
        self.estimator = MI_ESTIMATOR(cfg)

    def tl_forward(self, x, channel, snr_db=None):
        """初传链路: x -> z1 -> ẑ1 -> x̂1"""
        z1 = self.encoder1(x)
        if snr_db is not None:
            channel.set_snr(snr_db)
        z_hat1 = channel(z1)
        x_hat1 = self.decoder1(z_hat1)
        return {'z1': z1, 'z_hat1': z_hat1, 'x_hat1': x_hat1}

    def rl_forward(self, x, channel, snr_db=None):
        """重传链路: x -> z2, 拼接 ẑ1+ẑ2 -> x̂2"""
        z1 = self.encoder1(x)
        if snr_db is not None:
            channel.set_snr(snr_db)
        z_hat1 = channel(z1)
        z2 = self.encoder2(x)
        z_hat2 = channel(z2)
        x_hat2 = self.decoder2(z_hat1, z_hat2)
        return {'z1': z1, 'z_hat1': z_hat1, 'z2': z2,
                'z_hat2': z_hat2, 'x_hat2': x_hat2}
