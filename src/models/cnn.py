"""路线 B：基于 PyTorch 的卷积神经网络架构（BaselineCNN / ImprovedCNN / MiniResNet）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import NUM_CLASSES


class BaselineCNN(nn.Module):
    """基础 3 层卷积神经网络（无 BatchNorm、无 Dropout，作为深度学习入门基线）。"""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8x8 -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ImprovedCNN(nn.Module):
    """改进 VGG 风格卷积神经网络：支持开关 BatchNorm 与 Dropout 以便进行消融实验。"""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        use_bn: bool = True,
        use_dropout: bool = True,
    ) -> None:
        super().__init__()
        self.use_bn = use_bn
        self.use_dropout = use_dropout

        def conv_block(in_ch: int, out_ch: int, drop_p: float) -> nn.Sequential:
            layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn)]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))

            layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))

            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            if use_dropout:
                layers.append(nn.Dropout2d(p=drop_p))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            conv_block(3, 64, drop_p=0.1),      # 32 -> 16
            conv_block(64, 128, drop_p=0.2),    # 16 -> 8
            conv_block(128, 256, drop_p=0.3),   # 8 -> 4
        )
        head = [
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        ]
        if use_dropout:
            head.append(nn.Dropout(p=0.4))
        head.append(nn.Linear(256, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class BasicResidualBlock(nn.Module):
    """CIFAR-10 基础残差块（参考 He et al., 2016 ResNet 思想）。"""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut: nn.Module
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out, inplace=True)


class MiniResNet(nn.Module):
    """面向 32x32 彩色图像定制的轻量级残差网络（3 个残差阶段，通道 32 -> 64 -> 128）。"""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        # CIFAR-10 分辨率较低，采用 3x3 stride=1 初始卷积而非 ImageNet 的 7x7 + MaxPool
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_stage(32, 32, num_blocks=2, stride=1)    # 32x32
        self.layer2 = self._make_stage(32, 64, num_blocks=2, stride=2)    # 16x16
        self.layer3 = self._make_stage(64, 128, num_blocks=2, stride=2)   # 8x8
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        blocks = [BasicResidualBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            blocks.append(BasicResidualBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数总数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_cnn_model(name: str, num_classes: int = NUM_CLASSES, **kwargs) -> nn.Module:
    """按名称构建 CNN 模型。"""
    name_lower = name.lower()
    if name_lower == "baseline":
        return BaselineCNN(num_classes=num_classes)
    if name_lower == "improved":
        return ImprovedCNN(num_classes=num_classes, **kwargs)
    if name_lower == "miniresnet":
        return MiniResNet(num_classes=num_classes)
    raise ValueError(f"Unknown CNN model name: {name}")
