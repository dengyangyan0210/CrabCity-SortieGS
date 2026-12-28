#pragma once

#include <torch/extension.h>

#include <tuple>

std::tuple<torch::Tensor, torch::Tensor> rasterize_depth_importance_cuda(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &opacities,
    const torch::Tensor &depths,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    const torch::Tensor &refined_depth,
    int64_t image_width,
    int64_t image_height,
    int64_t tile_size,
    double fx,
    double fy,
    double baseline,
    double sigma_pixel_scale,
    double radius_pixel_scale);
