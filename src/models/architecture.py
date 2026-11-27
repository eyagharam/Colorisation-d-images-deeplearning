"""U-Net generator and conditional PatchGAN discriminator (L -> ab, CIELAB).

All tensors use BCHW and the range [-1, 1]. The generator is intentionally
smaller than the original 8-level pix2pix U-Net to suit local hardware.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm


class Down(nn.Sequential):
    def __init__(self, inp: int, out: int, use_norm: bool = True):
        layers = [nn.Conv2d(inp, out, 4, stride=2, padding=1, bias=not use_norm)]
        if use_norm:
            layers += [nn.BatchNorm2d(out)]
        layers += [nn.LeakyReLU(0.2, inplace=True)]
        super().__init__(*layers)


class Up(nn.Sequential):
    def __init__(self, inp: int, out: int, dropout: bool = False):
        layers = [nn.ConvTranspose2d(inp, out, 4, stride=2, padding=1, bias=False),
                  nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
        if dropout:
            layers.append(nn.Dropout(0.5))
        super().__init__(*layers)


class UNetGenerator(nn.Module):
    """Five downsampling stages; input H,W must be multiples of 32 and >=64."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        b = base_channels
        self.downs = nn.ModuleList([
            Down(1, b, False), Down(b, b * 2), Down(b * 2, b * 4),
            Down(b * 4, b * 8), Down(b * 8, b * 8),
        ])
        self.ups = nn.ModuleList([
            Up(b * 8, b * 8, True), Up(b * 16, b * 4, True),
            Up(b * 8, b * 2), Up(b * 4, b),
        ])
        self.final = nn.Sequential(nn.ConvTranspose2d(b * 2, 2, 4, 2, 1), nn.Tanh())

    def forward(self, l: torch.Tensor) -> torch.Tensor:
        if l.ndim != 4 or l.shape[1] != 1:
            raise ValueError('Expected input BCHW with 1 channel (L)')
        if min(l.shape[-2:]) < 64 or any(s % 32 for s in l.shape[-2:]):
            raise ValueError('Spatial dimensions must be multiples of 32, >=64')
        x = l
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            x = torch.cat([up(x), skip], dim=1)
        return self.final(x)


def build_generator(config, initialize_pretrained=False):
    """Architecture factory; loading a complete checkpoint never fetches encoder weights."""
    architecture = config.get('generator_arch', 'unet')
    if architecture == 'unet':
        return UNetGenerator(int(config['base_channels']))
    if architecture == 'resnet18_unet':
        from src.models.resnet_colorizer import ResNet18Colorizer
        return ResNet18Colorizer(
            base_channels=int(config['base_channels']),
            freeze_encoder=config.get('freeze_encoder', True),
            pretrained=initialize_pretrained and config.get('pretrained_encoder', False),
            weights_path=config.get('encoder_weights'), output_init=config.get('output_init', 'default'))
    raise ValueError(f'Unknown generator_arch: {architecture}')


class PatchDiscriminator(nn.Module):
    """70x70-style conditional PatchGAN; concatenate 1 L + 2 ab channels."""

    def __init__(self, base_channels: int = 32, spectral: bool = False):
        super().__init__()
        b = base_channels
        def conv(inp, out, stride):
            layer = nn.Conv2d(inp, out, 4, stride=stride, padding=1)
            return spectral_norm(layer) if spectral else layer
        self.net = nn.Sequential(
            conv(3, b, 2), nn.LeakyReLU(0.2, inplace=True),
            conv(b, b * 2, 2), nn.BatchNorm2d(b * 2), nn.LeakyReLU(0.2, inplace=True),
            conv(b * 2, b * 4, 2), nn.BatchNorm2d(b * 4), nn.LeakyReLU(0.2, inplace=True),
            conv(b * 4, b * 8, 1), nn.BatchNorm2d(b * 8), nn.LeakyReLU(0.2, inplace=True),
            conv(b * 8, 1, 1),
        )

    def forward(self, l: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([l, ab], dim=1))
