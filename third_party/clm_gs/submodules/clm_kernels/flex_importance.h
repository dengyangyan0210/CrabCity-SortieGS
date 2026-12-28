#pragma once

#include <torch/extension.h>

#include <tuple>

std::tuple<torch::Tensor, torch::Tensor> rasterize_flex_importance_cuda(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &opacities,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    int64_t image_width,
    int64_t image_height,
    int64_t tile_size);
