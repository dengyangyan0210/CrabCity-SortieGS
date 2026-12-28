"""Camera-pair, grayscale, and monocular-depth data management."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from scene.cameras import Camera
from utils.graphics_utils import getWorld2View2

from .features import PairFeatureStore
from .schedule import cost_volume_active, geometric_multiview_active, mono_depth_active


@dataclass
class PairContext:
    reference_name: str
    cost_camera: Camera | None
    ncc_camera: Camera | None
    reference_feature: torch.Tensor | None
    source_feature: torch.Tensor | None
    reference_gray: torch.Tensor | None
    ncc_gray: torch.Tensor | None
    mono_inverse_depth: torch.Tensor | None
    depth_mask: torch.Tensor | None


class CityGSMVSData:
    def __init__(self, camera_infos, args):
        self.args = args
        self.camera_infos = list(camera_infos)
        self.info_by_name = {camera.image_name: camera for camera in self.camera_infos}
        (
            self.gray_cache_capacity,
            self.gray_cache_storage,
        ) = self._gray_cache_configuration(args, len(self.info_by_name))
        self.nearest = self._load_or_create_pairs()
        self.feature_store = PairFeatureStore(args.citygsmvs_feature_dir, args.citygsmvs_feature_cache_size)
        if (
            self.feature_store.feature_dim is not None
            and int(self.feature_store.feature_dim) != args.citygsmvs_feature_dim
        ):
            raise ValueError(
                "MASt3R feature dimension mismatch: "
                f"manifest={self.feature_store.feature_dim}, "
                f"--citygsmvs_feature_dim={args.citygsmvs_feature_dim}."
            )
        self.external_depth_params = self._load_external_depth_params()
        positive_scale_values = []
        # ``camera_infos`` is the active training split.  Do not let held-out
        # validation scales influence the median used for depth-target gating.
        for info in self.camera_infos:
            params = self._depth_params(info)
            try:
                scale = float(params.get("scale", 0.0))
            except (AttributeError, TypeError, ValueError):
                continue
            if np.isfinite(scale) and scale > 0:
                positive_scale_values.append(scale)
        positive_scales = np.asarray(positive_scale_values, dtype=np.float64)
        self.external_depth_scale_median = (
            float(np.median(positive_scales)) if positive_scales.size else None
        )
        self.invalid_depth_names = set()
        for info in self.camera_infos:
            params = self._depth_params(info)
            if params is not None and not self._valid_depth_params(params):
                self.invalid_depth_names.add(info.image_name)
        if self.invalid_depth_names:
            examples = sorted(self.invalid_depth_names)[:5]
            print(
                f"[CityGSMVS] disabled mono/cost depth targets for "
                f"{len(self.invalid_depth_names)} scale outlier(s); examples={examples}"
            )
        self.camera_cache = OrderedDict()
        self.gray_cache = OrderedDict()
        self.depth_cache = OrderedDict()

    @staticmethod
    def _gray_cache_configuration(args, active_camera_count):
        requested_size = args.citygsmvs_gray_cache_size
        if isinstance(requested_size, bool) or not isinstance(
            requested_size, (int, np.integer)
        ):
            raise ValueError(
                "--citygsmvs_gray_cache_size must be -1 or a non-negative integer"
            )
        requested_size = int(requested_size)
        if requested_size < -1:
            raise ValueError(
                "--citygsmvs_gray_cache_size must be -1 or a non-negative integer"
            )

        storage = args.citygsmvs_gray_cache_storage
        if storage not in {"float32", "uint8"}:
            raise ValueError(
                "--citygsmvs_gray_cache_storage must be float32 or uint8"
            )

        if requested_size == -1:
            capacity = int(active_camera_count)
        elif requested_size == 0:
            capacity = int(args.citygsmvs_camera_cache_size) * 2
        else:
            capacity = requested_size
        if capacity <= 0 and active_camera_count > 0:
            raise ValueError(
                "Resolved CityGSMVS gray-cache capacity must be positive"
            )
        return capacity, storage

    def _load_or_create_pairs(self):
        pair_path = self.args.citygsmvs_pair_file or os.path.join(self.args.model_path, "multi_view.json")
        pair_path = os.path.abspath(os.path.expanduser(pair_path))
        if os.path.isfile(pair_path) and not self.args.citygsmvs_rebuild_pairs:
            pairs = {}
            with open(pair_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        item = json.loads(line)
                        pairs[item["ref_name"]] = item["nearest_name"]
            training_names = set(self.info_by_name)
            extra_references = sorted(set(pairs) - training_names)
            missing_references = sorted(training_names - set(pairs))
            invalid_neighbours = {
                reference: [name for name in neighbours if name not in training_names]
                for reference, neighbours in pairs.items()
                if reference in training_names
                and any(name not in training_names for name in neighbours)
            }
            empty_references = sorted(
                reference
                for reference in training_names
                if reference in pairs and not pairs[reference]
            )
            if (
                extra_references
                or missing_references
                or invalid_neighbours
                or empty_references
            ):
                invalid_examples = list(invalid_neighbours.items())[:3]
                raise ValueError(
                    "CityGSMVS pair file does not match the active training split: "
                    f"extra_references={len(extra_references)}, "
                    f"missing_references={len(missing_references)}, "
                    f"references_with_non_train_neighbours={len(invalid_neighbours)}, "
                    f"empty_references={len(empty_references)}; "
                    f"examples={invalid_examples}. Rebuild pairs and MASt3R "
                    "features with the same train/validation split."
                )
            return pairs

        centres, rays = [], []
        for camera in self.camera_infos:
            world_to_camera = getWorld2View2(camera.R, camera.T)
            centres.append(np.linalg.inv(world_to_camera)[:3, 3])
            centre_ray = np.array([0.0, 0.0, 1.0], dtype=np.float32) @ np.asarray(camera.R).T
            rays.append(centre_ray / np.linalg.norm(centre_ray))
        centres, rays = np.stack(centres), np.stack(rays)
        distances = np.linalg.norm(centres[:, None] - centres[None], axis=-1)
        angles = np.degrees(np.arccos(np.clip((rays[:, None] * rays[None]).sum(-1), -1.0, 1.0)))
        pairs = {}
        os.makedirs(os.path.dirname(pair_path), exist_ok=True)
        with open(pair_path, "w", encoding="utf-8") as handle:
            for index, camera in enumerate(self.camera_infos):
                order = np.lexsort((angles[index], distances[index]))
                valid = (
                    (angles[index][order] < self.args.citygsmvs_multi_view_max_angle)
                    & (distances[index][order] > self.args.citygsmvs_multi_view_min_distance)
                    & (distances[index][order] < self.args.citygsmvs_multi_view_max_distance)
                )
                names = [self.camera_infos[i].image_name for i in order[valid][: self.args.citygsmvs_multi_view_num]]
                pairs[camera.image_name] = names
                handle.write(json.dumps({"ref_name": camera.image_name, "nearest_name": names}, separators=(",", ":")) + "\n")
        return pairs

    @staticmethod
    def _lru_put(cache, key, value, capacity):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > capacity:
            cache.popitem(last=False)

    def _load_camera(self, name):
        if name in self.camera_cache:
            camera = self.camera_cache.pop(name)
            self.camera_cache[name] = camera
            return camera
        info = self.info_by_name[name]
        height, width = self.args.citygsmvs_image_height, self.args.citygsmvs_image_width
        raw_path = os.path.join(
            self.args.decode_dataset_path,
            "dataset_raw",
            info.image_name.lstrip("/") + ".raw",
        )
        raw = np.fromfile(raw_path, dtype=np.uint8)
        channels = raw.size // (height * width)
        image = torch.from_numpy(raw.reshape(height, width, channels).copy()).permute(2, 0, 1)[:3].contiguous()
        camera = Camera(
            colmap_id=info.uid,
            R=info.R,
            T=info.T,
            FoVx=info.FovX,
            FoVy=info.FovY,
            image=image,
            gt_alpha_mask=None,
            image_name=info.image_name,
            uid=info.uid,
            fx=info.fx,
            fy=info.fy,
            cx=info.cx,
            cy=info.cy,
            image_path=info.image_path,
            depth_params=info.depth_params,
            offload=True,
        )
        self._lru_put(self.camera_cache, name, camera, self.args.citygsmvs_camera_cache_size)
        return camera

    def _gray(self, camera):
        name = camera.image_name
        if name in self.gray_cache:
            cached = self.gray_cache.pop(name)
            self.gray_cache[name] = cached
        else:
            # Match the source path: PIL converts the original image to L mode
            # before applying the same resize used for the RGB training image.
            if camera.image_path and os.path.isfile(camera.image_path):
                with Image.open(camera.image_path) as image:
                    gray_image = image.convert("L").resize(
                        (self.args.citygsmvs_image_width, self.args.citygsmvs_image_height)
                    )
                    gray_uint8 = torch.from_numpy(np.asarray(gray_image).copy())
                    if self.gray_cache_storage == "uint8":
                        cached = gray_uint8
                    else:
                        cached = gray_uint8.float().unsqueeze(0) / 255.0
            else:
                image = camera.original_image_backup.float() / 255.0
                # The fallback historically produces non-quantized float32.
                # Preserve it even when the ordinary PIL cache uses uint8.
                cached = (
                    0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]
                ).unsqueeze(0)
            self._lru_put(
                self.gray_cache,
                name,
                cached,
                self.gray_cache_capacity,
            )
        if cached.dtype == torch.uint8:
            # This is deliberately the same CPU conversion and division used
            # by the historical miss path, so uint8 hits are bit-identical.
            return cached.float().unsqueeze(0) / 255.0
        return cached

    def _companion_bases(self, image_path, directory):
        """Return companion-file bases while preserving nested image paths."""
        image_path = Path(image_path).expanduser().resolve()
        source_root = Path(self.args.source_path).expanduser().resolve()
        candidates = []
        directory_path = Path(directory).expanduser()
        companion_root = directory_path if directory_path.is_absolute() else source_root / directory_path

        # Prefer the configured image tree because it preserves nested paths.
        configured_images = Path(self.args.images)
        try:
            relative = image_path.relative_to(source_root / configured_images)
            candidates.append(companion_root / relative)
        except ValueError:
            pass

        # CityGSMVS datasets conventionally use rgbs/, while MatrixCity and
        # ordinary COLMAP datasets commonly use images/.
        if not directory_path.is_absolute():
            image_directory_names = ["rgbs", configured_images.name, "images"]
            parts = list(image_path.parts)
            for image_directory in image_directory_names:
                for index in range(len(parts) - 2, -1, -1):
                    if parts[index] == image_directory:
                        replaced = parts.copy()
                        replaced[index] = str(directory_path)
                        candidates.append(Path(*replaced))
                        break

        candidates.append(companion_root / image_path.name)
        return list(dict.fromkeys(candidates))

    def _companion_path(self, image_path, directory):
        """Resolve a depth/mask PNG without ever falling back to the RGB file."""
        candidates = [candidate.with_suffix(".png") for candidate in self._companion_bases(image_path, directory)]
        for candidate in dict.fromkeys(candidates):
            if candidate.is_file():
                return candidate
        return candidates[0]

    def _inverse_depth_path(self, image_path):
        """Resolve legacy PNG or GauUv2/CityGaussian ``*.npy`` inverse depth."""
        bases = self._companion_bases(image_path, self.args.citygsmvs_depth_dir)
        candidates = [candidate.with_suffix(".png") for candidate in bases]
        # GauUv2 stores ``image.JPG.npy``; also accept the more common
        # ``image.npy`` spelling for other precomputed inverse-depth datasets.
        candidates.extend(Path(f"{candidate}.npy") for candidate in bases)
        candidates.extend(candidate.with_suffix(".npy") for candidate in bases)
        for candidate in dict.fromkeys(candidates):
            if candidate.is_file():
                return candidate
        return candidates[0]

    def _load_external_depth_params(self):
        configured = self.args.citygsmvs_depth_scale_file
        if not configured:
            return {}
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = Path(self.args.source_path).expanduser() / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CityGSMVS depth scale file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"CityGSMVS depth scale file must contain a JSON object: {path}")
        return payload

    def _depth_params(self, info):
        params = getattr(info, "depth_params", None)
        if params is not None:
            return params
        image_path = Path(info.image_path)
        keys = (image_path.name, image_path.stem, info.image_name)
        for key in keys:
            if key in self.external_depth_params:
                return self.external_depth_params[key]
        return None

    def _valid_depth_params(self, params):
        try:
            scale = float(params.get("scale", 0.0))
            offset = float(params.get("offset", 0.0))
        except (AttributeError, TypeError, ValueError):
            return False
        if not np.isfinite(scale) or not np.isfinite(offset) or scale <= 0:
            return False
        median = self.external_depth_scale_median
        if median is None:
            return True
        ratio = scale / median
        return (
            ratio >= float(self.args.citygsmvs_depth_scale_min_ratio)
            and ratio <= float(self.args.citygsmvs_depth_scale_max_ratio)
        )

    def _depth(self, reference_name):
        if reference_name in self.depth_cache:
            value = self.depth_cache.pop(reference_name)
            self.depth_cache[reference_name] = value
            return value
        info = self.info_by_name[reference_name]
        if reference_name in getattr(self, "invalid_depth_names", set()):
            value = (None, None)
            self._lru_put(
                self.depth_cache,
                reference_name,
                value,
                self.args.citygsmvs_depth_cache_size,
            )
            return value
        depth_path = self._inverse_depth_path(info.image_path)
        mask_path = self._companion_path(info.image_path, "mask")
        if not depth_path.is_file():
            value = (None, None)
        else:
            if depth_path.suffix.lower() == ".npy":
                depth_np = np.load(depth_path, allow_pickle=False).astype(np.float32, copy=False)
            else:
                depth_np = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if depth_np is None:
                    raise RuntimeError(f"Failed to read inverse-depth image: {depth_path}")
                depth_np = depth_np.astype(np.float32) / 65536.0
            if not np.isfinite(depth_np).all():
                raise RuntimeError(f"Inverse-depth input contains non-finite values: {depth_path}")
            depth_np = cv2.resize(
                depth_np,
                (self.args.citygsmvs_image_width, self.args.citygsmvs_image_height),
            )
            if depth_np.ndim == 3:
                depth_np = depth_np[..., 0]
            depth = torch.from_numpy(depth_np.copy())[None]
            params = self._depth_params(info)
            if params is not None and params.get("scale", 0) > 0:
                depth = depth * float(params["scale"]) + float(params["offset"])
            mask = None
            if mask_path.is_file():
                mask_np = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if mask_np is None:
                    raise RuntimeError(f"Failed to read depth mask: {mask_path}")
                if mask_np.ndim == 3:
                    mask_np = np.any(mask_np != 0, axis=-1)
                else:
                    mask_np = mask_np != 0
                mask_np = cv2.resize(
                    mask_np.astype(np.uint8),
                    (self.args.citygsmvs_image_width, self.args.citygsmvs_image_height),
                    interpolation=cv2.INTER_NEAREST,
                )
                mask = torch.from_numpy(mask_np.copy()).bool().unsqueeze(0)
            value = (depth.contiguous(), mask)
        self._lru_put(self.depth_cache, reference_name, value, self.args.citygsmvs_depth_cache_size)
        return value

    @staticmethod
    def _to_gpu(camera):
        camera.world_view_transform = camera.world_view_transform.cuda(non_blocking=True)
        camera.full_proj_transform = camera.full_proj_transform.cuda(non_blocking=True)
        camera.K = camera.create_k_on_gpu()
        camera.camtoworlds = torch.inverse(camera.world_view_transform.transpose(0, 1)).unsqueeze(0)
        return camera

    def prepare_pruning_view(self, reference_name):
        """Load one reference/source pair without consulting the loss schedule.

        The 30k pruning event lies exactly on the cost-volume stage boundary,
        so routing this through :meth:`prepare_batch` would silently omit the
        source camera and MASt3R features.  Importance pruning is an inference
        pass over the already-trained regularizer and therefore has its own
        explicit data path.
        """
        if reference_name not in self.info_by_name:
            raise KeyError(f"Unknown CityGSMVS pruning camera: {reference_name}")
        neighbours = self.nearest.get(reference_name, [])
        if not neighbours:
            raise RuntimeError(
                f"CityGSMVS pruning needs at least one source view for "
                f"'{reference_name}'."
            )
        source_name = neighbours[0]
        reference = self._to_gpu(self._load_camera(reference_name))
        source = self._to_gpu(self._load_camera(source_name))
        reference_feature, source_feature = self.feature_store.get(
            reference_name, source_name
        )
        return reference, PairContext(
            reference_name=reference_name,
            cost_camera=source,
            ncc_camera=None,
            reference_feature=reference_feature,
            source_feature=source_feature,
            reference_gray=None,
            ncc_gray=None,
            mono_inverse_depth=None,
            depth_mask=None,
        )

    def prepare_pruning_camera(self, reference_name):
        """Load only the reference camera for cached-depth diagnostics.

        Unlike :meth:`prepare_pruning_view`, this path deliberately does not
        select or decode a source camera and does not access MASt3R features.
        """
        if reference_name not in self.info_by_name:
            raise KeyError(f"Unknown CityGSMVS pruning camera: {reference_name}")
        return self._to_gpu(self._load_camera(reference_name))

    def prepare_batch(self, references, iteration, active_names=None):
        contexts = {}
        cost_active = cost_volume_active(self.args, iteration)
        ncc_active = geometric_multiview_active(self.args, iteration)
        mono_active = mono_depth_active(self.args, iteration)
        depth_active = mono_active or cost_active
        for reference in references:
            auxiliary_active = active_names is None or reference.image_name in active_names
            names = self.nearest.get(reference.image_name, [])
            cost_name = (
                names[0]
                if (
                    auxiliary_active
                    and names
                    and cost_active
                )
                else None
            )
            # The active train_internal.py path in the source uses nearest_id[0]
            # for both the rendered NCC neighbour and the MASt3R cost source.
            ncc_name = names[0] if auxiliary_active and names and ncc_active else None
            cost_camera = self._to_gpu(self._load_camera(cost_name)) if cost_name else None
            ncc_camera = self._to_gpu(self._load_camera(ncc_name)) if ncc_name else None
            reference_feature = source_feature = None
            if cost_name is not None:
                reference_feature, source_feature = self.feature_store.get(reference.image_name, cost_name)
            mono_depth, depth_mask = (
                self._depth(reference.image_name)
                if auxiliary_active and depth_active
                else (None, None)
            )
            contexts[reference.image_name] = PairContext(
                reference_name=reference.image_name,
                cost_camera=cost_camera,
                ncc_camera=ncc_camera,
                reference_feature=reference_feature,
                source_feature=source_feature,
                reference_gray=(
                    self._gray(reference).cuda(non_blocking=True)
                    if auxiliary_active and ncc_active
                    else None
                ),
                ncc_gray=self._gray(ncc_camera).cuda(non_blocking=True) if ncc_camera is not None else None,
                mono_inverse_depth=mono_depth.cuda(non_blocking=True) if mono_depth is not None else None,
                depth_mask=depth_mask.cuda(non_blocking=True) if depth_mask is not None else None,
            )
        return contexts
