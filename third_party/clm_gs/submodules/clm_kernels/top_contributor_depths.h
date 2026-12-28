#pragma once

#include <torch/extension.h>

torch::Tensor rasterize_top_contributor_depths_cuda(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &opacities,
    const torch::Tensor &depths,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    int64_t image_width,
    int64_t image_height,
    int64_t tile_size,
    int64_t top_k);
