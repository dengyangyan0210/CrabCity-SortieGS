#!/usr/bin/env python3
"""Publish the archived MLP release and shared inputs to the manually gated repositories."""
from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import socket
import sys
import tarfile
import tempfile
import time

# Disable Rust hf_xet HTTP/2 uploader before importing huggingface_hub:
# local HTTP/1.1 proxies (e.g. 127.0.0.1:7890) deadlock Xet HTTP/2 chunk streams,
# whereas standard HTTP/1.1 multipart S3 LFS works reliably.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def install_resilient_hf_http_and_parallel_s3(max_part_workers: int = 6) -> None:
    """1. Configure `huggingface_hub` HTTP sessions with `Connection: close` + `POST` retry so
          local Clash proxy idle timeouts (>60s during direct S3 upload) never break `/api/complete_multipart`.
       2. Parallelize S3 presigned multipart PUT chunks using streaming `SliceFileObj` (`max_part_workers` streams)
          so socket writes stream in 64 KB chunks without blocking `ssl.sendall`.
    """
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from huggingface_hub import configure_http_backend
    import huggingface_hub.lfs as hf_lfs

    def _factory() -> requests.Session:
        s = requests.Session()
        s.headers["Connection"] = "close"
        retry = Retry(
            total=8,
            connect=8,
            read=8,
            status=8,
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=None,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        return s

    configure_http_backend(backend_factory=_factory)

    if hasattr(hf_lfs, "_upload_parts_iteratively"):
        def _parallel_upload_parts(operation, sorted_parts_urls: list[str], chunk_size: int) -> list[dict]:
            n_parts = len(sorted_parts_urls)
            total_size = os.path.getsize(operation.path_or_fileobj)
            headers_out: list[dict | None] = [None] * n_parts

            def _put_part(part_idx: int, part_url: str) -> dict:
                offset = part_idx * chunk_size
                read_limit = min(chunk_size, total_size - offset)
                for attempt in range(1, 6):
                    try:
                        with operation.as_file() as fileobj:
                            with hf_lfs.SliceFileObj(fileobj, seek_from=offset, read_limit=read_limit) as slice_obj:
                                resp = hf_lfs.get_session().put(part_url, data=slice_obj, timeout=(20, 600))
                                hf_lfs.hf_raise_for_status(resp)
                                etag = resp.headers.get("etag")
                                if not etag:
                                    raise RuntimeError(f"Missing ETag for part {part_idx + 1}")
                                return {"partNumber": part_idx + 1, "etag": etag}
                    except Exception:
                        if attempt == 5:
                            raise
                        time.sleep(3 * attempt)
                raise RuntimeError("unreachable")

            done = 0
            bytes_done = 0
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(max_part_workers, max(n_parts, 1))) as ex:
                fut_map = {ex.submit(_put_part, i, u): i for i, u in enumerate(sorted_parts_urls)}
                for fut in as_completed(fut_map):
                    idx = fut_map[fut]
                    headers_out[idx] = fut.result()
                    done += 1
                    part_sz = min(chunk_size, total_size - idx * chunk_size)
                    bytes_done += max(0, part_sz)
                    dt = max(time.perf_counter() - t0, 1e-3)
                    mib_done = bytes_done / (1024 * 1024)
                    mib_tot = total_size / (1024 * 1024)
                    speed = mib_done / dt
                    eta_s = max(0.0, (mib_tot - mib_done) / max(speed, 1e-3))
                    print(
                        f"    [S3-Multipart] {done:3d}/{n_parts} parts ({mib_done:6.1f}/{mib_tot:6.1f} MiB) | "
                        f"Speed: {speed:5.2f} MiB/s | Elapsed: {dt:5.1f}s | ETA: {eta_s:5.0f}s",
                        flush=True,
                    )
            return [h for h in headers_out if h is not None]

        hf_lfs._upload_parts_iteratively = _parallel_upload_parts

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from release_files import (
    ARCHIVE_MANIFEST, CHECKPOINTS, CONFIG, LOCAL_CKPT_SLUGS, SCENES, scene_inputs, sha256_file,
)


def auto_configure_proxy(proxy_arg: str | None, direct_s3: bool = True) -> str | None:
    if direct_s3:
        no_px = "127.0.0.1,localhost,.amazonaws.com,amazonaws.com,.cloudflarestorage.com,cloudflarestorage.com"
        os.environ["NO_PROXY"] = no_px
        os.environ["no_proxy"] = no_px
    if proxy_arg == "none":
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ.pop(k, None)
        return None
    if proxy_arg:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[k] = proxy_arg
        return proxy_arg
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    # Auto-detect local Clash/Mihomo HTTP proxy on 127.0.0.1:7890 if open
    try:
        with socket.create_connection(("127.0.0.1", 7890), timeout=0.5):
            px = "http://127.0.0.1:7890"
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = px
            return px
    except OSError:
        return None


def fmt_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def dir_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def with_retries(desc: str, fn, max_attempts: int = 5):
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as e:
            if attempt >= max_attempts:
                raise
            wait_s = min(60, 5 * (2 ** (attempt - 1)))
            print(f"  [WARN] {desc} failed (attempt {attempt}/{max_attempts}): {e} -> retrying in {wait_s}s ...", flush=True)
            time.sleep(wait_s)


def resolve_lidar_ply(scene_dir: Path, scene: str, mode: str) -> tuple[Path, Path | None]:
    if mode == "eval_035m":
        gt_dir = scene_dir / "generated/citygs_mvs_citygsv2/gt035_sfm"
        return gt_dir / "gt_ds.ply", gt_dir / "crop.json"
    return scene_dir / f"{scene}_GT.ply", scene_dir / "generated/citygs_mvs_citygsv2/gt035_sfm/crop.json"


def collect_scene_plan(local_ssd_root: Path, workspace_masks_root: Path | None, scene: str, lidar_mode: str) -> dict:
    sdir = local_ssd_root / scene
    init_slug, row4_slug = LOCAL_CKPT_SLUGS[scene]

    aligned_dir = sdir / "dataset/aligned_source/sparse/0"
    images_dir = sdir / "dataset/images_4"
    man_base = sdir / "manifests/base_gauu_ratio01"
    man_upd = sdir / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    lidar_ply, full_crop_json = resolve_lidar_ply(sdir, scene, lidar_mode)
    roi_crop_json = REPO_ROOT / f"configs/update_roi_crops/{scene}_update_roi_crop.json"

    mask_dir = None
    if workspace_masks_root is not None:
        cand = workspace_masks_root / f"{scene}_tol0p1_min3_base_shared/masks"
        if cand.is_dir():
            mask_dir = cand

    init_ckpt_dir = sdir / "outputs" / init_slug / "saved_tensors_pre_mutation/iteration_99997"
    row4_dir = sdir / "outputs/runs_30000_combine" / row4_slug
    row4_ckpt_dir = row4_dir / "saved_tensors_pre_mutation/iteration_29997"
    row4_pyr = row4_dir / "chrono_solar_pyramid.pt"
    row4_stats = row4_dir / "chrono_mm_stats.json"

    return {
        "scene": scene,
        "aligned_dir": aligned_dir,
        "images_dir": images_dir,
        "man_base": man_base,
        "man_upd": man_upd,
        "lidar_ply": lidar_ply,
        "full_crop_json": full_crop_json,
        "roi_crop_json": roi_crop_json,
        "mask_dir": mask_dir,
        "init_ckpt_dir": init_ckpt_dir,
        "row4_ckpt_dir": row4_ckpt_dir,
        "row4_pyr": row4_pyr,
        "gate": row4_dir.parent / "combine_row3b_nsp_v2_stitch_b/plasticity_net.pt",
        "row4_stats": row4_stats,
    }


def audit_plans(plans: list[dict], target: str) -> None:
    tot_ds = 0
    tot_ckpt = 0
    missing = []
    print("=" * 92, flush=True)
    print(f"[HuggingFace Upload Plan] target={target} | LiDAR GT = .ply ONLY (0 raw .las / 0 depth cache)", flush=True)
    print("=" * 92, flush=True)
    for pl in plans:
        sc = pl["scene"]
        b_ds = (
            dir_bytes(pl["aligned_dir"])
            + dir_bytes(pl["images_dir"])
            + dir_bytes(pl["lidar_ply"])
            + dir_bytes(pl["man_base"])
            + dir_bytes(pl["man_upd"])
            + (dir_bytes(pl["mask_dir"]) if pl["mask_dir"] else 0)
        )
        b_ck = (
            dir_bytes(pl["init_ckpt_dir"])
            + dir_bytes(pl["row4_ckpt_dir"])
            + dir_bytes(pl["row4_pyr"])
            + dir_bytes(pl["row4_stats"])
        )
        tot_ds += b_ds
        tot_ckpt += b_ck

        if target in ("all", "dataset"):
            for k in ("aligned_dir", "images_dir", "man_base", "man_upd", "lidar_ply", "roi_crop_json"):
                if not pl[k].exists():
                    missing.append(f"{sc}:{k} -> {pl[k]}")
        if target in ("all", "checkpoints"):
            for k in ("init_ckpt_dir", "row4_ckpt_dir", "row4_pyr", "gate"):
                if not pl[k].exists():
                    missing.append(f"{sc}:{k} -> {pl[k]}")

        print(
            f"  {sc:19s} | Dataset={fmt_gib(b_ds):>9s} (LiDAR .ply={fmt_gib(dir_bytes(pl['lidar_ply'])):>8s}) "
            f"| Checkpoints (Init+30k)={fmt_gib(b_ck):>9s}",
            flush=True,
        )
    print("-" * 92, flush=True)
    print(f"  TOTAL (selected scenes) | Dataset={fmt_gib(tot_ds)} | Checkpoints={fmt_gib(tot_ckpt)}", flush=True)
    print("=" * 92, flush=True)
    if missing:
        raise FileNotFoundError("Missing required files:\n  " + "\n  ".join(missing))


def release_card(kind):
    if kind == "dataset":
        path = REPO_ROOT / "docs/DATASET_AND_CHECKPOINTS.md"
        metadata = ('pretty_name: "CrabCity: Multi-Sortie Aerial-LiDAR Dataset for Continual 3D Gaussian Splatting"\n'
                    'task_categories:\n  - image-to-3d\n')
    else:
        path = REPO_ROOT / "README.md"
        metadata = "library_name: pytorch\n"
    text = path.read_text(encoding="utf-8")
    project = "https://github.com/dengyangyan0210/CrabCity-ContinualGS/blob/main/"
    for prefix in ("configs/", "docs/", "continual_gs/", "third_party/", "LICENSE"):
        text = text.replace("](" + prefix, "](" + project + prefix)
    tags = "tags:\n  - 3d-gaussian-splatting\n  - continual-learning\n  - uav\n  - remote-sensing\n"
    if kind == "dataset":
        tags += "  - lidar\n"
    return ("---\nlicense: mit\n" + metadata + tags + "---\n\n" + text).encode()


def remote_files(api, repo_id, kind, private):
    if private:
        api.create_repo(repo_id=repo_id, repo_type=kind, private=True, exist_ok=True)
    info = api.repo_info(repo_id, repo_type=kind, files_metadata=True)
    if not info.private and info.gated != "manual":
        raise ValueError(f"Enable manual access approval on {repo_id} before publishing")
    return info.sha, {f.rfilename: f for f in info.siblings}


def release_metadata(kind):
    from huggingface_hub import CommitOperationAdd
    hashes = "checkpoint_sha256.json" if kind == "model" else "training_inputs_sha256.json"
    return [CommitOperationAdd("README.md", release_card(kind)),
            CommitOperationAdd("crabcity_benchmark_manifest.json", ARCHIVE_MANIFEST),
            CommitOperationAdd(hashes, CONFIG / hashes)]


def changed_files(paths, existing, expected):
    """Check local content first. A matching remote path alone never verifies a checkpoint."""
    from huggingface_hub import CommitOperationAdd
    for name, path in paths.items():
        old = existing.get(name)
        if name in expected and old and old.lfs and old.lfs.sha256 == expected[name]:
            continue
        op = CommitOperationAdd(name, path)
        if name in expected and op.upload_info.sha256.hex() != expected[name]:
            raise ValueError(f"Local file does not match the release: {path}")
        if old and not old.lfs and old.size == path.stat().st_size:
            data = path.read_bytes()
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == old.blob_id:
                continue
        yield op


def upload_checkpoint_scenes(api, plans, repo_id, private):
    parent, existing = remote_files(api, repo_id, "model", private)
    paths = {}
    for pl in plans:
        sc = pl["scene"]
        for name in CHECKPOINTS:
            if name.startswith(sc + "/initial_100k/"):
                paths[name] = pl["init_ckpt_dir"] / Path(name).name
            elif name == sc + "/continual_30k/plasticity_net.pt":
                paths[name] = pl["gate"]
            elif name.startswith(sc + "/continual_30k/"):
                paths[name] = pl["row4_pyr"].parent / name.split("/", 2)[2]
        paths[f"{sc}/initial_100k/iteration_99997/snapshot.json"] = pl["init_ckpt_dir"] / "snapshot.json"
        paths[f"{sc}/continual_30k/chrono_mm_stats.json"] = pl["row4_stats"]
    operations = list(changed_files(paths, existing, CHECKPOINTS))
    verify_coverage(existing, paths, CHECKPOINTS)
    return api.create_commit(repo_id=repo_id, repo_type="model", parent_commit=parent,
                             operations=operations + release_metadata("model"),
                             commit_message="Publish verified 8-D Bi-Dir NSP-Net checkpoints and metrics")


def verify_coverage(existing, paths, expected, download=None):
    for name, digest in expected.items():
        if name not in paths:
            item = existing.get(name)
            if item and item.lfs and item.lfs.sha256 == digest:
                continue
            if item and not item.lfs and download and sha256_file(download(name)) == digest:
                continue
            raise ValueError(f"Include the scene with missing or stale release data: {name}")


def upload_dataset_scenes(api, plans, repo_id, private, temp_dir, lidar_mode, inputs_root):
    from huggingface_hub import CommitOperationAdd
    parent, existing = remote_files(api, repo_id, "dataset", private)
    def download(name):
        return api.hf_hub_download(repo_id, name, revision=parent, repo_type="dataset")

    selected = {pl["scene"]: pl["man_upd"] / "update_eval.txt" for pl in plans}
    inputs = {}
    for scene in SCENES:
        split = selected.get(scene) or download(
            f"{scene}/manifests/update_gauu_ratio01_citygsmvs_100k_v2/update_eval.txt")
        inputs.update(scene_inputs(scene, split))
    paths = {k: inputs_root / k for k in inputs if k.split("/")[0] in selected}
    verify_coverage(existing, paths, inputs, download)
    operations = list(changed_files(paths, existing, inputs))
    temp_dir.mkdir(parents=True, exist_ok=True)
    for pl in plans:
        sc = pl["scene"]
        for key, base in (("aligned_dir", "dataset/aligned_source/sparse/0"),
                          ("man_base", "manifests/base_gauu_ratio01"),
                          ("man_upd", "manifests/update_gauu_ratio01_citygsmvs_100k_v2")):
            for f in sorted(pl[key].iterdir()):
                name = f"{sc}/{base}/{f.name}"
                if f.is_file() and not f.name.startswith(".") and name not in existing:
                    operations.append(CommitOperationAdd(name, f))
        ply = f"{sc}_lidar_gt_035m_sfm.ply" if lidar_mode == "eval_035m" else f"{sc}_GT.ply"
        for key, leaf in (("full_crop_json", "full_scene_crop.json"), ("roi_crop_json", "update_roi_crop.json"),
                          ("lidar_ply", ply)):
            name = f"{sc}/lidar_gt/{leaf}"
            if name not in existing:
                operations.append(CommitOperationAdd(name, pl[key]))
        tar_name = f"{sc}/dataset/{sc}_images_4.tar"
        if tar_name not in existing:
            with tempfile.TemporaryDirectory(dir=temp_dir) as scratch:
                archive = Path(scratch) / f"{sc}_images_4.tar"
                with tarfile.open(archive, "w") as tf:
                    tf.add(pl["images_dir"], arcname="images_4")
                op = CommitOperationAdd(tar_name, archive)
                api.preupload_lfs_files(repo_id, repo_type="dataset", additions=[op])
                operations.append(op)
    return api.create_commit(repo_id=repo_id, repo_type="dataset", parent_commit=parent,
                             operations=operations + release_metadata("dataset"),
                             commit_message="Publish training inputs and evaluation masks for the 8-D release")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("all", "dataset", "checkpoints"), default="all")
    p.add_argument("--local-ssd-root", type=Path, default=Path(os.environ.get("CRABCITY_ROOT", "./data/CrabCity")))
    p.add_argument("--masks-root", type=Path, default=None, help="Optional decoupled coverage masks root")
    p.add_argument("--hf-dataset-repo", default="yangyan0210/CrabCity-ContinualGS")
    p.add_argument("--hf-models-repo", default="yangyan0210/CrabCity-ContinualGS-Checkpoints")
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face Write Token (or cached login)")
    p.add_argument("--proxy", default=None, help="Optional HTTP proxy URL (auto-detects http://127.0.0.1:7890 if open)")
    p.add_argument(
        "--lidar-ply-mode",
        choices=("eval_035m", "full_merged"),
        default="eval_035m",
        help="`eval_035m` uploads pre-aligned 0.35m .ply (4.69 GiB total); `full_merged` uploads dense merged .ply",
    )
    p.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    p.add_argument("--temp-dir", type=Path, default=Path(tempfile.gettempdir()) / "crabcity_hf_upload")
    p.add_argument("--log-file", type=Path, default=None, help="Optional file path to mirror stdout progress logs")
    p.add_argument("--private", action="store_true", help="Create private HF repos instead of public")
    p.add_argument("--dry-run", action="store_true", help="Verify all local files and print exact upload sizes without network access")
    p.add_argument("--release-inputs-root", type=Path, help="Prepared scene training/ and coverage_masks/ directories")
    args = p.parse_args()

    if args.log_file is not None:
        import sys
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        _lf = args.log_file.open("a", encoding="utf-8", buffering=1)
        class _Tee:
            def __init__(self, a, b):
                self.a, self.b = a, b
            def write(self, s):
                self.a.write(s)
                self.b.write(s)
                return len(s)
            def flush(self):
                self.a.flush()
                self.b.flush()
        sys.stdout = _Tee(sys.stdout, _lf)
        sys.stderr = _Tee(sys.stderr, _lf)

    plans = [collect_scene_plan(args.local_ssd_root, args.masks_root, sc, args.lidar_ply_mode) for sc in args.scenes]
    audit_plans(plans, args.target)

    if args.dry_run:
        print("[DRY-RUN OK] Source paths checked.", flush=True)
        return 0

    px = auto_configure_proxy(args.proxy)
    print(f"[Network] HTTP proxy configured: {bool(px)}", flush=True)
    install_resilient_hf_http_and_parallel_s3(max_part_workers=6)

    from huggingface_hub import HfApi
    api = HfApi(token=args.token)
    who = with_retries("whoami", lambda: api.whoami())
    print(f"[Authenticated] Logged into Hugging Face Hub as: {who.get('name')}", flush=True)

    if args.target in ("all", "dataset"):
        upload_dataset_scenes(api, plans, args.hf_dataset_repo, args.private, args.temp_dir, args.lidar_ply_mode, args.release_inputs_root or args.local_ssd_root)
    if args.target in ("all", "checkpoints"):
        upload_checkpoint_scenes(api, plans, args.hf_models_repo, args.private)

    print("\n[ALL UPLOADS COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
