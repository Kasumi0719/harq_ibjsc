"""
HARQ-IBJSC 损失函数
IB 优化目标的可微变分形式
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconstructionLoss(nn.Module):
    """MSE 重建损失"""

    def forward(self, x, x_hat):
        return F.mse_loss(x_hat, x)


class VCLUBUpperBound(nn.Module):
    """vCLUB 互信息上界 I(x; ẑ1, z2)

    用估计器 E_gamma(ẑ1, z2) -> x_hat 来近似:
    I_vUP = (1/N) sum_i ||E(ẑ1_i, z2_i) - x_i||^2       (正样本)
          - (1/N^2) sum_i sum_j ||E(ẑ1_i, z2_i) - x_j||^2 (负样本)

    正样本项: 鼓励 z2 包含与 x 相关的特征
    负样本项: 惩罚跨链路共有冗余
    """

    def forward(self, x, z_hat1, z2, estimator):
        B = x.shape[0]
        # 正样本: 匹配对
        x_hat_pos = estimator(z_hat1, z2)
        loss_pos = F.mse_loss(x_hat_pos, x, reduction='mean')

        # 负样本: batch 内循环移位
        idx_shift = torch.arange(B, device=x.device)
        idx_shift = (idx_shift + 1) % B
        x_hat_neg = estimator(z_hat1, z2[idx_shift])
        loss_neg = F.mse_loss(x_hat_neg, x, reduction='mean')

        return loss_pos - loss_neg


class EstimatorLoss(nn.Module):
    """估计器 E_gamma 训练损失: MSE 重建"""

    def forward(self, x, x_hat):
        return F.mse_loss(x_hat, x)
