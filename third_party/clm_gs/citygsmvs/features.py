"""On-disk MASt3R pair-feature format used by the CLM-GS port."""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path

import torch


def quantize_int16(features: torch.Tensor):
    """Quantize one pair with the same affine int16 scheme as CityGSMVS."""
    features = features.float().cpu()
    minimum, maximum = features.min(), features.max()
    scale = (maximum - minimum) / 65535.0
    if scale.item() == 0:
        scale = torch.ones_like(scale)
    zero_point = -32768.0 - minimum / scale
    quantized = torch.clamp(torch.round(features / scale + zero_point), -32768, 32767).to(torch.int16)
    return quantized, scale.float(), zero_point.float()


def dequantize_int16(quantized: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor):
    return (quantized.float() - zero_point.float()) * scale.float()


class PairFeatureStore:
    """Small LRU reader for independently stored, quantized pair features."""

    def __init__(self, root: str, cache_size: int = 8):
        self.root = Path(root).expanduser().resolve() if root else None
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.entries = {}
        self.feature_dim = None
        if self.root is not None:
            manifest = self.root / "index.json"
            if manifest.is_file():
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                self.entries = payload.get("pairs", payload)
                self.feature_dim = payload.get("feature_dim")

    @property
    def available(self):
        return self.root is not None and bool(self.entries)

    def get(self, reference_name: str, source_name: str):
        if reference_name in self.cache:
            value = self.cache.pop(reference_name)
            self.cache[reference_name] = value
            if value[2] != source_name:
                raise RuntimeError(
                    f"Feature pair mismatch for {reference_name}: cached source is {value[2]}, requested {source_name}."
                )
            return value[:2]
        if not self.available or reference_name not in self.entries:
            raise FileNotFoundError(
                f"No MASt3R feature entry for '{reference_name}' in {self.root}. "
                "Run tools/extract_mast3r_features.py before the cost-volume stage."
            )
        entry = self.entries[reference_name]
        entry_source = entry["source_name"]
        if entry_source != source_name:
            raise RuntimeError(
                f"Feature pair mismatch for {reference_name}: manifest source is {entry_source}, nearest source is {source_name}."
            )
        payload = torch.load(self.root / entry["file"], map_location="cpu", weights_only=True)
        concatenated = dequantize_int16(payload["features"], payload["scale"], payload["zero_point"])
        if self.feature_dim is not None and concatenated.shape[-1] != int(self.feature_dim):
            raise RuntimeError(
                f"Feature payload dimension mismatch for {reference_name}: "
                f"payload={concatenated.shape[-1]}, manifest={self.feature_dim}."
            )
        split = int(payload["reference_height"])
        if not 0 < split < concatenated.shape[0]:
            raise RuntimeError(
                f"Invalid reference_height={split} in feature payload for {reference_name}."
            )
        value = (concatenated[:split].contiguous(), concatenated[split:].contiguous(), entry_source)
        self.cache[reference_name] = value
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return value[:2]
