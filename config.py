"""
HARQ-IBJSC 系统配置
基于 IB 理论的单一知识增强 HARQ-JSCC
"""
from dataclasses import dataclass


@dataclass
class CityscapesConfig:
    image_h: int = 128
    image_w: int = 256
    in_channels: int = 3
    dataset_name: str = "cityscapes"

    # 信道参数
    channel_dim: int = 128         # k, 复数信道符号数
    snr_db: float = 0.0
    channel_type: str = "awgn"

    # 编码器/解码器
    enc_base_channels: int = 64
    enc_bottleneck_channels: int = 512

    # IB 超参数
    beta: float = 0.001            # 条件互信息权重

    # 训练参数
    batch_size: int = 12
    epochs_phase1: int = 50        # TL 预训练
    epochs_phase2: int = 50        # D_theta2 + E_gamma 联合训练
    epochs_phase3: int = 50        # E_phi2 去冗余
    lr: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 4

    # 路径
    data_root: str = "./data/cityscapes"
    checkpoint_dir: str = "./checkpoints_harq"
    log_dir: str = "./logs_harq"


@dataclass
class KittiConfig:
    image_h: int = 128
    image_w: int = 256
    in_channels: int = 3
    dataset_name: str = "kitti"

    channel_dim: int = 128
    snr_db: float = 0.0
    channel_type: str = "awgn"

    enc_base_channels: int = 64
    enc_bottleneck_channels: int = 512

    beta: float = 0.001

    batch_size: int = 12
    epochs_phase1: int = 50
    epochs_phase2: int = 50
    epochs_phase3: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 4

    data_root: str = "./data/kitti"
    checkpoint_dir: str = "./checkpoints_harq_kitti"
    log_dir: str = "./logs_harq_kitti"


def get_config(dataset="cityscapes"):
    if dataset == "cityscapes":
        return CityscapesConfig()
    elif dataset == "kitti":
        return KittiConfig()
    raise ValueError(f"Unknown dataset: {dataset}")
