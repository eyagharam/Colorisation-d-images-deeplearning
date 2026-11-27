"""ResNet18 encoder with U-Net skips, normalized Lab L -> ab; optional frozen encoder."""
import torch
from torch import nn

from src.models.architecture import Up
from src.ops.encoder_weights import verify_weights


def lightness_to_encoder_rgb(l, mean=None, std=None):
    """Lab L -> neutral sRGB, then ImageNet normalization (not direct repetition of Lab L)."""
    lightness = (l + 1.0) * 50.0
    y = torch.where(lightness > 8.0, ((lightness + 16.0) / 116.0) ** 3,
                    lightness / (24389.0 / 27.0))
    # Clamp the unused fractional-power branch to keep black-pixel gradients finite.
    gray = torch.where(y > 0.0031308, 1.055 * y.clamp_min(1e-8).pow(1.0 / 2.4) - 0.055,
                       12.92 * y).clamp(0, 1)
    rgb = gray.repeat(1, 3, 1, 1)
    if mean is None:
        mean = l.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    if std is None:
        std = l.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (rgb - mean) / std


class ResNet18Colorizer(nn.Module):
    def __init__(self, base_channels=16, freeze_encoder=True, pretrained=False, weights_path=None,
                 output_init='default'):
        super().__init__()
        if output_init not in {'default', 'neutral'}:
            raise ValueError('output_init must be default or neutral')
        # Lazy optional dependency: original U-Net tests/inference need no torchvision.
        from torchvision.models import resnet18
        self.encoder = resnet18(weights=None)
        self.encoder_initialization = None
        if pretrained:
            if weights_path is None:
                raise ValueError('Configure encoder_weights for the cached official weights')
            path, digest = verify_weights(weights_path)
            self.encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            self.encoder_initialization = {'kind': 'imagenet_resnet18_encoder_only',
                                           'checkpoint': str(path), 'sha256': digest}
        self.encoder.fc = nn.Identity()  # The classification head is not used for colorization.
        self.register_buffer('encoder_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('encoder_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.freeze_encoder = bool(freeze_encoder)
        self.encoder.requires_grad_(not self.freeze_encoder)
        b = int(base_channels)
        self.ups = nn.ModuleList([Up(512, b * 8), Up(b * 8 + 256, b * 4),
                                 Up(b * 4 + 128, b * 2), Up(b * 2 + 64, b)])
        self.final = nn.Sequential(nn.ConvTranspose2d(b + 64, 2, 4, 2, 1), nn.Tanh())
        if output_init == 'neutral':
            # Start at the grayscale baseline; later updates may learn nonzero ab.
            nn.init.zeros_(self.final[0].weight)
            nn.init.zeros_(self.final[0].bias)
        if self.freeze_encoder:
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            # Freeze running means/variances as well as gradients.
            self.encoder.eval()
        return self

    def _features(self, x):
        e = self.encoder
        f0 = e.relu(e.bn1(e.conv1(x)))
        f1 = e.layer1(e.maxpool(f0))
        f2 = e.layer2(f1)
        f3 = e.layer3(f2)
        f4 = e.layer4(f3)
        return [f0, f1, f2, f3, f4]

    def forward(self, l):
        if l.ndim != 4 or l.shape[1] != 1:
            raise ValueError('Expected input BCHW with 1 channel (L)')
        if min(l.shape[-2:]) < 64 or any(size % 32 for size in l.shape[-2:]):
            raise ValueError('Spatial dimensions must be multiples of 32, >=64')
        x = lightness_to_encoder_rgb(l, self.encoder_mean, self.encoder_std)
        if self.freeze_encoder:
            with torch.no_grad():
                features = self._features(x)
        else:
            features = self._features(x)
        x = features[-1]
        for up, skip in zip(self.ups, reversed(features[:-1])):
            x = torch.cat([up(x), skip], dim=1)
        return self.final(x)
