"""Shared inputs and archived 8-D MLP weights hosted on the Hub."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
ARCHIVE_MANIFEST = CONFIG / "archived_mlp_manifest.json"
BENCHMARK = json.loads(ARCHIVE_MANIFEST.read_text())
CHECKPOINTS = json.loads((CONFIG / "checkpoint_sha256.json").read_text())
INPUT_INDEX = json.loads((CONFIG / "training_inputs_sha256.json").read_text())
SCENES = [s["name"] for s in BENCHMARK["scenes"]]
LOCAL_CKPT_SLUGS = {
    sc: ("citygs_mvs_gymnasium_100k_scratch_v2" if sc == "Gymnasium"
         else f"citygs_mvs_{sc.lower()}_100k_pipeline_v1", "combine_row4_nsp_v2_stitch_b_chrono")
    for sc in SCENES
}


def scene_inputs(scene, update_eval):
    """Match mask hashes in split order so the public index omits capture filenames."""
    paths = {k: v for k, v in INPUT_INDEX["training"].items() if k.startswith(scene + "/")}
    names = Path(update_eval).read_text().splitlines()
    masks = [f"{scene}/coverage_masks/masks/{Path(n).stem}.npz" for n in names]
    if len(set(masks)) != len(masks):
        raise ValueError(f"Duplicate UPDATE evaluation stem for {scene}")
    paths.update(zip(masks, INPUT_INDEX["masks_in_update_eval_order"][scene], strict=True))
    return paths


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_files(root, scene, expected):
    failures = []
    for name, digest in expected.items():
        if name.startswith(scene + "/"):
            path = root / name
            if not path.is_file():
                failures.append(f"missing {path}")
            elif sha256_file(path) != digest:
                failures.append(f"SHA-256 mismatch for {path}")
    return failures
