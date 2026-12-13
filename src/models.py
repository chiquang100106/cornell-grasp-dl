"""Cài đặt 2 kiến trúc Deep Learning (GGCNN và GRConvNet) và hàm loss dùng chung
cho bài toán Robotic Grasp Detection (đầu vào RGB 3 kênh, kích thước 300x300).

Theo đặc tả kỹ thuật trong notes.md:
- Input: (B, 3, 300, 300)
- Output: tuple 4 tensor (q, cos, sin, width), mỗi tensor có shape (B, 1, 300, 300)
- Loss: tổng SmoothL1Loss trên cả 4 nhánh.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GGCNN(nn.Module):
    """Generative Grasping CNN (Morrison et al., RSS 2018) cho đầu vào RGB 3 kênh (~67.6K params).

    Encoder nén 1/12 (300 -> 100 -> 50 -> 25), Decoder giải nén đối xứng về 301x301,
    sau đó 4 lớp Conv2d(32 -> 1, k=2) xuất ra 4 bản đồ 300x300.
    """

    def __init__(self, input_channels: int = 3) -> None:
        super().__init__()
        filter_sizes = [32, 16, 8, 8, 16, 32]
        kernel_sizes = [9, 5, 3, 3, 5, 9]
        strides = [3, 2, 2, 2, 2, 3]

        # Encoder: 300 -> 100 -> 50 -> 25
        self.conv1 = nn.Conv2d(
            input_channels, filter_sizes[0], kernel_sizes[0], stride=strides[0], padding=3
        )
        self.conv2 = nn.Conv2d(
            filter_sizes[0], filter_sizes[1], kernel_sizes[1], stride=strides[1], padding=2
        )
        self.conv3 = nn.Conv2d(
            filter_sizes[1], filter_sizes[2], kernel_sizes[2], stride=strides[2], padding=1
        )

        # Decoder: 25 -> 50 -> 100 -> 301
        self.convt1 = nn.ConvTranspose2d(
            filter_sizes[2],
            filter_sizes[3],
            kernel_sizes[3],
            stride=strides[3],
            padding=1,
            output_padding=1,
        )
        self.convt2 = nn.ConvTranspose2d(
            filter_sizes[3],
            filter_sizes[4],
            kernel_sizes[4],
            stride=strides[4],
            padding=2,
            output_padding=1,
        )
        self.convt3 = nn.ConvTranspose2d(
            filter_sizes[4],
            filter_sizes[5],
            kernel_sizes[5],
            stride=strides[5],
            padding=3,
            output_padding=1,
        )

        # 4 Output Heads: 301 -> 300
        self.pos_output = nn.Conv2d(filter_sizes[5], 1, kernel_size=2)
        self.cos_output = nn.Conv2d(filter_sizes[5], 1, kernel_size=2)
        self.sin_output = nn.Conv2d(filter_sizes[5], 1, kernel_size=2)
        self.width_output = nn.Conv2d(filter_sizes[5], 1, kernel_size=2)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.convt1(x))
        x = F.relu(self.convt2(x))
        x = F.relu(self.convt3(x))

        q_out = self.pos_output(x)
        cos_out = self.cos_output(x)
        sin_out = self.sin_output(x)
        width_out = self.width_output(x)
        return q_out, cos_out, sin_out, width_out


class ResidualBlock(nn.Module):
    """Khối Residual chuẩn cho GR-ConvNet: Conv3x3 + BN + ReLU + Conv3x3 + BN + skip."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return x + out


class GRConvNet(nn.Module):
    """Generative Residual Convolutional Neural Network (Kumra et al., IROS 2020) (~1.9M params).

    Encoder 3 tầng (nén 1/4: 300 -> 300 -> 150 -> 75), Bottleneck gồm 5 Residual Blocks
    ở độ phân giải 75x75 (128 kênh), Decoder 3 tầng giải nén về 301x301, và 4 Heads k=2 -> 300x300.
    """

    def __init__(
        self,
        input_channels: int = 3,
        channel_size: int = 32,
        dropout: bool = False,
        prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.dropout = dropout

        # Encoder: 300 -> 300 -> 150 -> 75
        self.conv1 = nn.Conv2d(input_channels, channel_size, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(channel_size)

        self.conv2 = nn.Conv2d(channel_size, channel_size * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(channel_size * 2)

        self.conv3 = nn.Conv2d(
            channel_size * 2, channel_size * 4, kernel_size=4, stride=2, padding=1
        )
        self.bn3 = nn.BatchNorm2d(channel_size * 4)

        # Bottleneck: 5 Residual Blocks (128 channels, 75x75)
        self.res1 = ResidualBlock(channel_size * 4)
        self.res2 = ResidualBlock(channel_size * 4)
        self.res3 = ResidualBlock(channel_size * 4)
        self.res4 = ResidualBlock(channel_size * 4)
        self.res5 = ResidualBlock(channel_size * 4)

        # Decoder: 75 -> 150 -> 301 -> 301
        self.conv4 = nn.ConvTranspose2d(
            channel_size * 4,
            channel_size * 2,
            kernel_size=4,
            stride=2,
            padding=1,
            output_padding=0,
        )
        self.bn4 = nn.BatchNorm2d(channel_size * 2)

        self.conv5 = nn.ConvTranspose2d(
            channel_size * 2,
            channel_size,
            kernel_size=4,
            stride=2,
            padding=1,
            output_padding=1,
        )
        self.bn5 = nn.BatchNorm2d(channel_size)

        self.conv6 = nn.ConvTranspose2d(
            channel_size, channel_size, kernel_size=9, stride=1, padding=4
        )

        # 4 Output Heads: 301 -> 300
        self.pos_output = nn.Conv2d(channel_size, 1, kernel_size=2)
        self.cos_output = nn.Conv2d(channel_size, 1, kernel_size=2)
        self.sin_output = nn.Conv2d(channel_size, 1, kernel_size=2)
        self.width_output = nn.Conv2d(channel_size, 1, kernel_size=2)

        self.dropout_pos = nn.Dropout(p=prob)
        self.dropout_cos = nn.Dropout(p=prob)
        self.dropout_sin = nn.Dropout(p=prob)
        self.dropout_wid = nn.Dropout(p=prob)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        x = self.res5(x)

        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.conv6(x)

        if self.dropout:
            q_out = self.pos_output(self.dropout_pos(x))
            cos_out = self.cos_output(self.dropout_cos(x))
            sin_out = self.sin_output(self.dropout_sin(x))
            width_out = self.width_output(self.dropout_wid(x))
        else:
            q_out = self.pos_output(x)
            cos_out = self.cos_output(x)
            sin_out = self.sin_output(x)
            width_out = self.width_output(x)

        return q_out, cos_out, sin_out, width_out


def compute_loss(
    preds: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Hàm loss dùng chung cho cả GGCNN và GRConvNet: tổng SmoothL1Loss của 4 nhánh.

    Args:
        preds: Tuple (q_pred, cos_pred, sin_pred, width_pred).
        targets: Tuple (q_gt, cos_gt, sin_gt, width_gt).

    Returns:
        (total_loss, loss_dict) với total_loss là scalar Tensor có gradient,
        và loss_dict chứa giá trị float của từng nhánh (q, cos, sin, width, total).
    """
    q_pred, cos_pred, sin_pred, w_pred = preds
    q_gt, cos_gt, sin_gt, w_gt = targets

    loss_q = F.smooth_l1_loss(q_pred, q_gt)
    loss_cos = F.smooth_l1_loss(cos_pred, cos_gt)
    loss_sin = F.smooth_l1_loss(sin_pred, sin_gt)
    loss_w = F.smooth_l1_loss(w_pred, w_gt)

    total_loss = loss_q + loss_cos + loss_sin + loss_w
    loss_dict = {
        "q": float(loss_q.item()),
        "cos": float(loss_cos.item()),
        "sin": float(loss_sin.item()),
        "width": float(loss_w.item()),
        "total": float(total_loss.item()),
    }
    return total_loss, loss_dict


def count_trainable_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số có thể huấn luyện (trainable parameters) của mô hình."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    device = torch.device("cpu")
    dummy_x = torch.randn(2, 3, 300, 300, device=device)
    dummy_targets = tuple(torch.randn(2, 1, 300, 300, device=device) for _ in range(4))

    print("=" * 68)
    print("KIỂM THỬ FORWARD PASS & LOSS TRÊN CPU — Input shape:", tuple(dummy_x.shape))
    print("=" * 68)

    for name, model in [("GGCNN", GGCNN()), ("GRConvNet", GRConvNet())]:
        model.to(device)
        preds = model(dummy_x)
        total_loss, loss_dict = compute_loss(preds, dummy_targets)
        total_loss.backward()

        n_params = count_trainable_parameters(model)
        shapes = [tuple(t.shape) for t in preds]
        assert all(s == (2, 1, 300, 300) for s in shapes), f"Sai shape ở {name}: {shapes}"

        print(f"\n[{name}]")
        print(f"  - Trainable parameters : {n_params:,} ({n_params / 1e6:.4f}M)")
        print(f"  - Output shapes        : q={shapes[0]}, cos={shapes[1]}, sin={shapes[2]}, width={shapes[3]}")
        print(
            f"  - Dummy SmoothL1Loss   : total={loss_dict['total']:.4f} "
            f"(q={loss_dict['q']:.4f}, cos={loss_dict['cos']:.4f}, "
            f"sin={loss_dict['sin']:.4f}, w={loss_dict['width']:.4f})"
        )

    print("\n" + "=" * 68)
    print("Tất cả kiểm tra forward + backward pass đều PASSED!")
    print("=" * 68)
