#
# Copyright (C) 2023, Inria GRAPHDECO research group
# Copyright (C) 2025, New York University
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE file.
#
# Original 3D Gaussian Splatting code from:
# https://github.com/graphdeco-inria/gaussian-splatting
#
# CLM-GS modifications by NYU Systems Group
# https://github.com/nyu-systems/CLM-GS
#

import os
import sys
import glob
from PIL import Image
from typing import NamedTuple
from scene.colmap_loader import (
    read_extrinsics_text,
    read_intrinsics_text,
    qvec2rotmat,
    read_extrinsics_binary,
    read_intrinsics_binary,
    read_points3D_binary,
    read_points3D_text,
)
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import utils.general_utils as utils
from tqdm import tqdm
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from utils.graphics_utils import BasicPointCloud
from utils.dataset_splits import citygs_split_indices_from_names
import torch


class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_path: str
    image_name: str
    fx: float
    fy: float
    cx: float
    cy: float
    depth_params: dict | None
    width: int
    height: int


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}


def readColmapCameras(
    cam_extrinsics,
    cam_intrinsics,
    images_folder,
    depths_params=None,
    camera_keys=None,
):
    args = utils.get_args()
    cam_infos = []
    utils.print_rank_0("Loading cameras from disk...")
    if camera_keys is None:
        camera_keys = cam_extrinsics
    for idx, key in tqdm(
        enumerate(camera_keys),
        total=len(cam_extrinsics),
    ):

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        calibration_height = intr.height
        calibration_width = intr.width
        height = calibration_height
        width = calibration_width

        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model == "SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = focal_length_x
            principal_x, principal_y = intr.params[1], intr.params[2]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            principal_x, principal_y = intr.params[2], intr.params[3]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model == "OPENCV":
            # we're ignoring the 4 distortion
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            principal_x, principal_y = intr.params[2], intr.params[3]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert (
                False
            ), "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(
            image_path
        )  # this is a lazy load, the image is not loaded yet
        width, height = image.size
        scale_x, scale_y = width / calibration_width, height / calibration_height
        focal_length_x *= scale_x
        focal_length_y *= scale_y
        principal_x *= scale_x
        principal_y *= scale_y
        depth_params = depths_params.get(image_name) if depths_params is not None else None

        cam_info = CameraInfo(
            uid=uid,
            R=R,
            T=T,
            FovY=FovY,
            FovX=FovX,
            image=None,
            image_path=image_path,
            image_name=image_name,
            fx=float(focal_length_x),
            fy=float(focal_length_y),
            cx=float(principal_x),
            cy=float(principal_y),
            depth_params=depth_params,
            width=width,
            height=height,
        )

        # release memory
        image.close()
        image = None

        cam_infos.append(cam_info)
    return cam_infos


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata["vertex"]
    positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
    try:
        colors = (
            np.vstack([vertices["red"], vertices["green"], vertices["blue"]]).T / 255.0
        )
    except:
        colors = np.random.rand(positions.shape[0], positions.shape[1])
    try:
        normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
    except:
        normals = np.random.rand(positions.shape[0], positions.shape[1])
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]

    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, "vertex")
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def readColmapSceneInfo(
    path,
    images,
    eval,
    llffhold=10,
    split_mode="auto",
    eval_image_select_mode="step",
    eval_ratio=0.01,
    eval_image_list="",
):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except:
        cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    reading_dir = "images" if images == None else images
    depths_params = None
    depth_params_path = os.path.join(path, "sparse/0", "depth_params.json")
    if os.path.isfile(depth_params_path):
        with open(depth_params_path, "r", encoding="utf-8") as handle:
            depths_params = json.load(handle)
        positive_scales = [value["scale"] for value in depths_params.values() if value.get("scale", 0) > 0]
        median_scale = float(np.median(positive_scales)) if positive_scales else 0.0
        for value in depths_params.values():
            value["med_scale"] = median_scale
    citygs_compatible_split = split_mode != "auto"
    camera_keys = sorted(cam_extrinsics) if citygs_compatible_split else None
    cam_infos_unsorted = readColmapCameras(
        cam_extrinsics=cam_extrinsics,
        cam_intrinsics=cam_intrinsics,
        images_folder=os.path.join(path, reading_dir),
        depths_params=depths_params,
        camera_keys=camera_keys,
    )
    # CityGaussianV2 applies its split after ordering by COLMAP image id. Keep
    # the original filename ordering only for CLM-GS's legacy auto mode.
    cam_infos = (
        cam_infos_unsorted
        if citygs_compatible_split
        else sorted(cam_infos_unsorted.copy(), key=lambda x: x.image_name)
    )

    if citygs_compatible_split:
        train_indices, test_indices = citygs_split_indices_from_names(
            [camera.image_name for camera in cam_infos],
            split_mode=split_mode,
            eval_image_select_mode=eval_image_select_mode,
            eval_step=llffhold,
            eval_ratio=eval_ratio,
            eval_image_list=eval_image_list,
            source_path=path,
        )
        train_cam_infos = [cam_infos[index] for index in train_indices]
        # Reconstruction mode trains on every image. Its sampled validation
        # subset is intentionally not exposed because args.eval is disabled.
        test_cam_infos = (
            [cam_infos[index] for index in test_indices]
            if split_mode == "experiment"
            else []
        )
        utils.print_rank_0(
            "COLMAP split: "
            f"mode={split_mode}, eval_select={eval_image_select_mode}, "
            f"eval_ratio={eval_ratio}, eval_image_list={eval_image_list or '-'}, "
            "order=colmap_image_id, "
            f"all={len(cam_infos)}, train={len(train_cam_infos)}, "
            f"val={len(test_cam_infos)}"
        )
    elif eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    args = utils.get_args()
    if args.dense_ply_file == "":
        ply_path = os.path.join(path, "sparse/0/points3D.ply")
    else:
        ply_path = args.dense_ply_file
    bin_path = os.path.join(path, "sparse/0/points3D.bin")
    txt_path = os.path.join(path, "sparse/0/points3D.txt")
    if not os.path.exists(ply_path):
        print(
            "Converting point3d.bin to .ply, will happen only the first time you open the scene."
        )
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    if args.load_pt_path != "":
        pcd = None
    else:
        try:
            pcd = fetchPly(ply_path)
        except:
            pcd = None

    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
    )
    return scene_info


def readCamerasFromTransformsCity(
    path,
    transformsfile,
    random_background,
    white_background,
    extension=".png",
    undistorted=False,
    is_debug=False,
    mode="train",
):
    args = utils.get_args()
    cam_infos = []
    if undistorted:
        print("Undistortion the images!!!")
        # TODO: Support undistortion here. Please refer to octree-gs implementation.

    if args.matrixcity_ocean_mask:
        transforms_ocean_json_path = os.path.join(
            path, transformsfile.replace(".json", "_ocean_info.json")
        )

        print(f"Loading ocean info from {transforms_ocean_json_path}")
        with open(transforms_ocean_json_path, "r") as ocean_json_file:
            transforms_ocean = json.load(ocean_json_file)

        print(f"Loading original transforms from {os.path.join(path, transformsfile)}")
        with open(os.path.join(path, transformsfile)) as json_file:
            transforms = json.load(json_file)

        transforms_frames = transforms["frames"]
        transforms_ocean_frames = transforms_ocean["frames"]
        assert len(transforms_frames) == len(
            transforms_ocean_frames
        ), "Ocean info does not match the original frames"

        new_frames = []
        for i in range(len(transforms_frames)):
            # assert transforms_frames[i]["file_path"] suffix is transforms_ocean_frames[i]["file_name"]
            assert (
                transforms_frames[i]["file_name"][
                    -len(transforms_ocean_frames[i]["file_name"]) :
                ]
                == transforms_ocean_frames[i]["file_name"]
            ), f"Ocean info does not match the original frames at index {i}. Filename: {transforms_frames[i]['file_path']} vs {transforms_ocean_frames[i]['file_name']}"
            if not transforms_ocean_frames[i]["is_ocean"]:
                new_frames.append(transforms_frames[i])
        transforms["frames"] = new_frames

    else:
        with open(os.path.join(path, transformsfile)) as json_file:
            transforms = json.load(json_file)

    # contents = json.load(json_file)
    try:
        fovx = transforms["camera_angle_x"]
    except:
        fovx = None

    frames = transforms["frames"]
    # check if filename already contain postfix
    # if frames[0]["file_name"].split(".")[-1] in ["jpg", "jpeg", "JPG", "png"]:
    #     extension = ""

    c2ws = np.array([frame["transform_matrix"] for frame in frames])

    Ts = c2ws[:, :3, 3]

    ct = 0

    progress_bar = tqdm(frames, desc="Loading dataset")

    for idx, frame in enumerate(frames):
        # cam_name = os.path.join(path, frame["file_path"] + extension)
        cam_name = frame["file_name"]
        cam_path = os.path.join(path, "../..", mode, cam_name)
        if not os.path.exists(cam_path):
            print(f"File {cam_path} not found, skipping...")
            continue
        # NeRF 'transform_matrix' is a camera-to-world transform
        c2w = np.array(frame["transform_matrix"])

        if idx % 10 == 0:
            progress_bar.set_postfix({"num": f"{ct}/{len(frames)}"})
            progress_bar.update(10)
        if idx == len(frames) - 1:
            progress_bar.close()

        ct += 1
        # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
        c2w[:3, 1:3] *= -1

        # get the world-to-camera transform and set R, T
        w2c = np.linalg.inv(c2w)

        R = np.transpose(
            w2c[:3, :3]
        )  # R is stored transposed due to 'glm' in CUDA code
        T = w2c[:3, 3]

        image_path = cam_path
        image_name = cam_name[-17:]  # Path(cam_name).stem
        image = Image.open(image_path)

        if fovx is not None:
            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy
            FovX = fovx
            fx = fov2focal(FovX, image.size[0])
            fy = fov2focal(FovY, image.size[1])
        else:
            # given focal in pixel unit
            fx, fy = float(frame["fl_x"]), float(frame["fl_y"])
            FovY = focal2fov(fy, image.size[1])
            FovX = focal2fov(fx, image.size[0])

        cam_infos.append(
            CameraInfo(
                uid=idx,
                R=R,
                T=T,
                FovY=FovY,
                FovX=FovX,
                image=None,
                image_path=image_path,
                image_name=image_name,
                fx=float(fx),
                fy=float(fy),
                cx=float(frame.get("cx", image.size[0] / 2.0)),
                cy=float(frame.get("cy", image.size[1] / 2.0)),
                depth_params=None,
                width=image.size[0],
                height=image.size[1],
            )
        )

        # release memory
        image.close()
        image = None

        if is_debug and idx > 50:
            break

    return cam_infos


def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(
                w2c[:3, :3]
            )  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (
                1 - norm_data[:, :, 3:4]
            )
            image = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy
            FovX = fovx
            fx = fov2focal(FovX, image.size[0])
            fy = fov2focal(FovY, image.size[1])

            cam_infos.append(
                CameraInfo(
                    uid=idx,
                    R=R,
                    T=T,
                    FovY=FovY,
                    FovX=FovX,
                    image=image,
                    image_path=image_path,
                    image_name=image_name,
                    fx=float(fx),
                    fy=float(fy),
                    cx=float(image.size[0] / 2.0),
                    cy=float(image.size[1] / 2.0),
                    depth_params=None,
                    width=image.size[0],
                    height=image.size[1],
                )
            )

    return cam_infos


def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(
        path, "transforms_train.json", white_background, extension
    )
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(
        path, "transforms_test.json", white_background, extension
    )

    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")

        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(
            points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3))
        )

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
    )
    return scene_info


def readCityInfo(
    path,
    random_background,
    white_background,
    extension=".tif",
    llffhold=8,
    undistorted=False,
):
    args = utils.get_args()

    train_json_path = os.path.join(path, f"transforms_train.json")
    test_json_path = os.path.join(path, f"transforms_test.json")
    print(
        "Reading Training Transforms from {} {}".format(train_json_path, test_json_path)
    )

    train_cam_infos = readCamerasFromTransformsCity(
        path,
        train_json_path,
        random_background,
        white_background,
        extension,
        undistorted,
        mode="train",
    )

    if args.eval:
        test_cam_infos = readCamerasFromTransformsCity(
            path,
            test_json_path,
            random_background,
            white_background,
            extension,
            undistorted,
            mode="test",
        )
    else:
        test_cam_infos = []
    print("Load Cameras(train, test): ", len(train_cam_infos), len(test_cam_infos))

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = glob.glob(os.path.join(path, "*.ply"))[0]
    if os.path.exists(ply_path):
        try:
            pcd = fetchPly(ply_path)
        except:
            raise ValueError("must have tiepoints!")
    else:
        assert False, "No ply file found!"

    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
    )
    return scene_info


sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender": readNerfSyntheticInfo,
    "City": readCityInfo,
}
