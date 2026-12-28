"""DepthSplat-style cost-volume regularizer from CityGSMVS."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class DepthSplatFeatureReg(nn.Module):
    """2-D U-Net that treats the depth-sample dimension as channels."""

    def __init__(self, in_channels=1, num_depth_samples=8, feature_dim=24, base_channels=16):
        super().__init__()
        self.depth_samples = num_depth_samples
        self.vol_pre_conv = nn.Conv3d(in_channels, 1, 1, bias=False) if in_channels > 1 else nn.Identity()
        self.feat_adapter = nn.Sequential(
            nn.Conv2d(feature_dim, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.enc0 = self._block(num_depth_samples + 16, base_channels)
        self.enc1 = self._block(base_channels, base_channels * 2, stride=2)
        self.enc2 = self._block(base_channels * 2, base_channels * 4, stride=2)
        self.bottleneck = self._block(base_channels * 4, base_channels * 4)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = self._block(base_channels * 6, base_channels * 2)
        self.up0 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec0 = self._block(base_channels * 3, base_channels)
        self.final_conv = nn.Conv2d(base_channels, num_depth_samples, kernel_size=3, padding=1)

    @staticmethod
    def _block(in_channels, out_channels, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, cost_volume, guidance_feature, depth_samples, valid_depth_samples=None):
        height, width = cost_volume.shape[-2:]
        if isinstance(self.vol_pre_conv, nn.Conv3d):
            cost_volume = self.vol_pre_conv(cost_volume)
        volume = cost_volume.squeeze(1)
        volume = (volume - volume.mean(dim=1, keepdim=True)) / (volume.std(dim=1, keepdim=True) + 1e-6)
        guidance = (guidance_feature - guidance_feature.mean(dim=1, keepdim=True)) / (
            guidance_feature.std(dim=1, keepdim=True) + 1e-6
        )
        if guidance.shape[-2:] != (height, width):
            guidance = F.interpolate(guidance, size=(height, width), mode="bilinear", align_corners=False)
        x = torch.cat((volume, self.feat_adapter(guidance)), dim=1)
        e0 = checkpoint(self.enc0, x, use_reentrant=False)
        e1 = checkpoint(self.enc1, e0, use_reentrant=False)
        e2 = checkpoint(self.enc2, e1, use_reentrant=False)
        bottleneck = self.bottleneck(e2)
        d1 = self.up1(bottleneck)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear")
        d1 = self.dec1(torch.cat((d1, e1), dim=1))
        d0 = self.up0(d1)
        if d0.shape[-2:] != e0.shape[-2:]:
            d0 = F.interpolate(d0, size=e0.shape[-2:], mode="bilinear")
        logits = volume + self.final_conv(self.dec0(torch.cat((d0, e0), dim=1)))
        if valid_depth_samples is not None:
            logits = logits.masked_fill(~valid_depth_samples, -1e4)
        probability = F.softmax(logits, dim=1)
        refined_depth = torch.sum(probability * depth_samples, dim=1)
        return refined_depth, refined_depth
