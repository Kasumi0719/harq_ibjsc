"""
HARQ-IBJSC 三阶段训练
  Phase 1: TL 预训练 E_phi1 + D_theta1 (MSE)
  Phase 2: 联合训练 D_theta2 + E_gamma (固定 E_phi1, E_phi2)
  Phase 3: 训练 E_phi2 (vCLUB 去冗余, 固定 D_theta2, E_gamma)
"""
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os, argparse, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from harq_ibjsc.config import get_config
from harq_ibjsc.models.model import HARQIBJSC
from harq_ibjsc.models.channel import ChannelModel
from harq_ibjsc.training.losses import ReconstructionLoss, VCLUBUpperBound, EstimatorLoss
from harq_ibjsc.utils.dataset import get_dataloaders


class HARQIBJSCTrainer:
    def __init__(self, config):
        self.cfg = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        os.makedirs(config.checkpoint_dir, exist_ok=True)
        os.makedirs(config.log_dir, exist_ok=True)

        self.model = HARQIBJSC(config).to(self.device)
        self.channel = ChannelModel(config.channel_type, config.snr_db).to(self.device)

        self.criterion_recon = ReconstructionLoss()
        self.criterion_vclub = VCLUBUpperBound()
        self.criterion_est = EstimatorLoss()

        self.train_loader, self.test_loader = get_dataloaders(
            dataset_name=config.dataset_name,
            data_root=config.data_root,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )

        self.writer = SummaryWriter(os.path.join(config.log_dir, 'harq_ibjsc'))
        self.best_psnr = 0.0

    # ---- Phase 1: TL 预训练 ----
    def train_phase1(self, epoch):
        self.model.encoder1.train()
        self.model.decoder1.train()
        opt = optim.Adam(
            list(self.model.encoder1.parameters()) + list(self.model.decoder1.parameters()),
            lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        total_loss, n = 0, 0
        for batch_idx, images in enumerate(self.train_loader):
            images = images.to(self.device)
            res = self.model.tl_forward(images, self.channel)
            loss = self.criterion_recon(images, res['x_hat1'])

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            n += 1
            if (batch_idx + 1) % 50 == 0:
                print(f"  P1 [{epoch+1}][{batch_idx+1}/{len(self.train_loader)}] "
                      f"loss={loss.item():.4f}")

        print(f"  P1 avg: {total_loss/n:.4f}")

    # ---- Phase 2: D_theta2 + E_gamma 联合训练 ----
    def train_phase2(self, epoch):
        self.model.encoder1.eval()
        self.model.encoder2.eval()
        self.model.decoder2.train()
        self.model.estimator.train()

        opt_dec = optim.Adam(self.model.decoder2.parameters(),
                             lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        opt_est = optim.Adam(self.model.estimator.parameters(),
                             lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        stats = {'recon': 0, 'est': 0, 'n': 0}
        for batch_idx, images in enumerate(self.train_loader):
            images = images.to(self.device)

            with torch.no_grad():
                z1 = self.model.encoder1(images)
                z_hat1 = self.channel(z1)
                z2 = self.model.encoder2(images)

            # 更新 D_theta2
            z_hat2 = self.channel(z2)
            x_hat2 = self.model.decoder2(z_hat1, z_hat2)
            loss_dec = self.criterion_recon(images, x_hat2)
            opt_dec.zero_grad()
            loss_dec.backward()
            opt_dec.step()

            # 更新 E_gamma (用 ẑ1 和 z2 重建 x)
            x_est = self.model.estimator(z_hat1, z2)
            loss_est = self.criterion_est(images, x_est)
            opt_est.zero_grad()
            loss_est.backward()
            opt_est.step()

            stats['recon'] += loss_dec.item()
            stats['est'] += loss_est.item()
            stats['n'] += 1

            if (batch_idx + 1) % 50 == 0:
                print(f"  P2 [{epoch+1}][{batch_idx+1}/{len(self.train_loader)}] "
                      f"dec={loss_dec.item():.4f} est={loss_est.item():.4f}")

        n = stats['n']
        print(f"  P2 avg: recon={stats['recon']/n:.4f} est={stats['est']/n:.4f}")

    # ---- Phase 3: E_phi2 去冗余训练 ----
    def train_phase3(self, epoch):
        self.model.encoder1.eval()
        self.model.decoder2.eval()
        self.model.estimator.eval()
        self.model.encoder2.train()

        opt_enc2 = optim.Adam(self.model.encoder2.parameters(),
                              lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        stats = {'total': 0, 'recon': 0, 'vclub': 0, 'n': 0}
        for batch_idx, images in enumerate(self.train_loader):
            images = images.to(self.device)

            with torch.no_grad():
                z1 = self.model.encoder1(images)
                z_hat1 = self.channel(z1)

            z2 = self.model.encoder2(images)
            z_hat2 = self.channel(z2)
            x_hat2 = self.model.decoder2(z_hat1, z_hat2)

            # 重建损失
            loss_recon = self.criterion_recon(images, x_hat2)
            # vCLUB 上界 (条件互信息)
            loss_vclub = self.criterion_vclub(images, z_hat1, z2, self.model.estimator)
            # IB 目标: min L_recon - beta * L_vclub
            loss = loss_recon - self.cfg.beta * loss_vclub

            opt_enc2.zero_grad()
            loss.backward()
            opt_enc2.step()

            stats['total'] += loss.item()
            stats['recon'] += loss_recon.item()
            stats['vclub'] += loss_vclub.item()
            stats['n'] += 1

            if (batch_idx + 1) % 50 == 0:
                print(f"  P3 [{epoch+1}][{batch_idx+1}/{len(self.train_loader)}] "
                      f"loss={loss.item():.4f} recon={loss_recon.item():.4f} "
                      f"vclub={loss_vclub.item():.4f}")

        n = stats['n']
        print(f"  P3 avg: total={stats['total']/n:.4f} recon={stats['recon']/n:.4f} "
              f"vclub={stats['vclub']/n:.4f}")

    # ---- 验证 ----
    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        total_psnr, total_n = 0, 0

        for images in self.test_loader:
            images = images.to(self.device)
            res = self.model.rl_forward(images, self.channel)
            mse = torch.mean((images - res['x_hat2']) ** 2)
            total_psnr += 10 * torch.log10(1.0 / (mse + 1e-10)).item() * images.size(0)
            total_n += images.size(0)

        psnr = total_psnr / total_n
        self.writer.add_scalar('val/psnr', psnr, epoch)
        print(f"  Val [{epoch+1}]: psnr={psnr:.2f}dB")

        if psnr > self.best_psnr:
            self.best_psnr = psnr
            self.save_checkpoint('model_best.pth')
            print(f"  >> new best psnr={psnr:.2f}dB")

    def save_checkpoint(self, filename):
        path = os.path.join(self.cfg.checkpoint_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.cfg,
            'best_psnr': self.best_psnr,
        }, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.best_psnr = ckpt['best_psnr']
        print(f"Loaded: {path}")

    def train(self):
        print(f"[HARQ-IBJSC] device={self.device} dataset={self.cfg.dataset_name} "
              f"ch={self.cfg.channel_type} snr={self.cfg.snr_db}dB beta={self.cfg.beta}")

        # Phase 1: TL 预训练
        print("--- Phase 1: TL 预训练 E_phi1 + D_theta1 ---")
        for epoch in range(self.cfg.epochs_phase1):
            self.train_phase1(epoch)
            if (epoch + 1) % 10 == 0:
                self.validate(epoch)
        # 冻结 TL
        for p in self.model.encoder1.parameters():
            p.requires_grad = False
        for p in self.model.decoder1.parameters():
            p.requires_grad = False

        # Phase 2: D_theta2 + E_gamma 联合训练
        print("--- Phase 2: D_theta2 + E_gamma 联合训练 ---")
        for epoch in range(self.cfg.epochs_phase2):
            self.train_phase2(epoch)
            if (epoch + 1) % 10 == 0:
                self.validate(epoch + self.cfg.epochs_phase1)

        # Phase 3: E_phi2 去冗余
        print("--- Phase 3: E_phi2 去冗余训练 ---")
        for epoch in range(self.cfg.epochs_phase3):
            self.train_phase3(epoch)
            if (epoch + 1) % 10 == 0:
                self.validate(epoch + self.cfg.epochs_phase1 + self.cfg.epochs_phase2)

        self.save_checkpoint('model_final.pth')
        print(f"[HARQ-IBJSC] Done. best_psnr={self.best_psnr:.2f}dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cityscapes',
                        choices=['cityscapes', 'kitti'])
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--snr', type=float, default=None)
    args = parser.parse_args()

    config = get_config(args.dataset)
    if args.snr is not None:
        config.snr_db = args.snr

    trainer = HARQIBJSCTrainer(config)
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)
    trainer.train()
