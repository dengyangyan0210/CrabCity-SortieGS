#include "flex_importance.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace {

struct ProjectedGaussian {
    float4 conic_opacity;
    float2 mean;
    int32_t gaussian_id;
};

// This traversal reproduces the local FlexGaussian/LightGS counter rather
// than gsplat's color accumulation score.  Every accepted, non-terminal
// Gaussian/pixel contribution adds the Gaussian's activated opacity; the
// volume factor from FlexGaussian is applied once on the Python side after
// summing all training views.
__global__ void rasterize_flex_importance_kernel(
    const uint32_t gaussian_count,
    const uint32_t intersection_count,
    const float2 *__restrict__ means2d,
    const float3 *__restrict__ conics,
    const float *__restrict__ opacities,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_width,
    float *__restrict__ importance,
    int32_t *__restrict__ contributor_count) {
    const uint32_t tile_y = blockIdx.y;
    const uint32_t tile_x = blockIdx.z;
    const uint32_t pixel_y = tile_y * blockDim.y + threadIdx.y;
    const uint32_t pixel_x = tile_x * blockDim.x + threadIdx.x;
    const uint32_t thread_rank = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t block_size = blockDim.x * blockDim.y;
    const bool inside = pixel_x < image_width && pixel_y < image_height;

    const uint32_t tile_id = tile_y * tile_width + tile_x;
    const int32_t intersection_start = tile_offsets[tile_id];
    const int32_t intersection_end =
        tile_id + 1 == gridDim.y * gridDim.z
            ? static_cast<int32_t>(intersection_count)
            : tile_offsets[tile_id + 1];
    if (intersection_start < 0 || intersection_end < intersection_start ||
        static_cast<uint32_t>(intersection_end) > intersection_count) {
        return;
    }

    extern __shared__ ProjectedGaussian batch[];
    bool done = !inside;
    float transmittance = 1.0f;
    const uint32_t intersection_range =
        static_cast<uint32_t>(intersection_end - intersection_start);
    const uint32_t batch_count =
        (intersection_range + block_size - 1) / block_size;

    for (uint32_t batch_index = 0; batch_index < batch_count; ++batch_index) {
        if (__syncthreads_count(done) == block_size) {
            break;
        }
        const int32_t batch_start =
            intersection_start + static_cast<int32_t>(batch_index * block_size);
        const int32_t intersection_index =
            batch_start + static_cast<int32_t>(thread_rank);
        if (intersection_index >= 0 && intersection_index < intersection_end &&
            static_cast<uint32_t>(intersection_index) < intersection_count) {
            const int32_t flattened_id = flatten_ids[intersection_index];
            if (flattened_id >= 0 &&
                flattened_id < static_cast<int32_t>(gaussian_count)) {
                const float2 mean = means2d[flattened_id];
                const float3 conic = conics[flattened_id];
                batch[thread_rank] = {
                    make_float4(
                        conic.x, conic.y, conic.z, opacities[flattened_id]),
                    mean,
                    flattened_id,
                };
            } else {
                batch[thread_rank] = {
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                    make_float2(0.0f, 0.0f),
                    -1,
                };
            }
        }
        __syncthreads();

        const uint32_t remaining =
            static_cast<uint32_t>(intersection_end - batch_start);
        const uint32_t current_batch_size = min(block_size, remaining);
        for (uint32_t item = 0; item < current_batch_size && !done; ++item) {
            const ProjectedGaussian gaussian = batch[item];
            const float delta_x =
                gaussian.mean.x - (static_cast<float>(pixel_x) + 0.5f);
            const float delta_y =
                gaussian.mean.y - (static_cast<float>(pixel_y) + 0.5f);
            const float power =
                -0.5f *
                    (gaussian.conic_opacity.x * delta_x * delta_x +
                     gaussian.conic_opacity.z * delta_y * delta_y) -
                gaussian.conic_opacity.y * delta_x * delta_y;
            if (power > 0.0f) {
                continue;
            }
            const float alpha = fminf(
                0.99f, gaussian.conic_opacity.w * __expf(power));
            if (alpha < 1.0f / 255.0f) {
                continue;
            }
            const float next_transmittance =
                transmittance * (1.0f - alpha);
            // Match the local LightGS forward_counter exactly: the contributor
            // that terminates the ray is not counted.
            if (next_transmittance < 1.0e-4f) {
                done = true;
                continue;
            }
            if (gaussian.gaussian_id >= 0) {
                atomicAdd(
                    importance + gaussian.gaussian_id,
                    gaussian.conic_opacity.w);
                atomicAdd(
                    contributor_count + gaussian.gaussian_id,
                    static_cast<int32_t>(1));
            }
            transmittance = next_transmittance;
        }
    }
}

void check_cuda_float_tensor(const torch::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        tensor.scalar_type() == torch::kFloat32, name, " must be float32");
}

void check_cuda_int_tensor(const torch::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(
        tensor.scalar_type() == torch::kInt32, name, " must be int32");
}

void check_tile_offsets(
    const torch::Tensor &tile_offsets, int64_t intersection_count) {
    const torch::Tensor offsets_cpu = tile_offsets.cpu();
    const int64_t offset_count = offsets_cpu.numel();
    TORCH_CHECK(offset_count > 0, "tile_offsets must not be empty");
    const int32_t *offsets = offsets_cpu.data_ptr<int32_t>();
    TORCH_CHECK(
        offsets[0] == 0,
        "tile_offsets first entry must be zero, got ",
        offsets[0]);
    int32_t previous = offsets[0];
    for (int64_t index = 0; index < offset_count; ++index) {
        const int32_t value = offsets[index];
        TORCH_CHECK(
            value >= 0 && static_cast<int64_t>(value) <= intersection_count,
            "tile_offsets entry ",
            index,
            " is outside [0, flatten_ids.numel()]");
        if (index > 0) {
            TORCH_CHECK(
                value >= previous,
                "tile_offsets must be monotonically non-decreasing");
        }
        previous = value;
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> rasterize_flex_importance_cuda(
    const torch::Tensor &means2d,
    const torch::Tensor &conics,
    const torch::Tensor &opacities,
    const torch::Tensor &tile_offsets,
    const torch::Tensor &flatten_ids,
    int64_t image_width,
    int64_t image_height,
    int64_t tile_size) {
    check_cuda_float_tensor(means2d, "means2d");
    check_cuda_float_tensor(conics, "conics");
    check_cuda_float_tensor(opacities, "opacities");
    check_cuda_int_tensor(tile_offsets, "tile_offsets");
    check_cuda_int_tensor(flatten_ids, "flatten_ids");

    TORCH_CHECK(
        means2d.dim() == 3 && means2d.size(0) == 1 && means2d.size(2) == 2,
        "means2d must have shape [1, N, 2]");
    const int64_t gaussian_count = means2d.size(1);
    TORCH_CHECK(
        conics.sizes() == torch::IntArrayRef({1, gaussian_count, 3}),
        "conics must have shape [1, N, 3]");
    TORCH_CHECK(
        opacities.sizes() == torch::IntArrayRef({1, gaussian_count}),
        "opacities must have shape [1, N]");
    TORCH_CHECK(
        tile_offsets.dim() == 3 && tile_offsets.size(0) == 1,
        "tile_offsets must have shape [1, tile_height, tile_width]");
    TORCH_CHECK(
        flatten_ids.dim() == 1, "flatten_ids must be one-dimensional");
    TORCH_CHECK(
        conics.device() == means2d.device() &&
            opacities.device() == means2d.device() &&
            tile_offsets.device() == means2d.device() &&
            flatten_ids.device() == means2d.device(),
        "all inputs must be on the same CUDA device");
    TORCH_CHECK(
        image_width > 0 && image_height > 0,
        "image dimensions must be positive");
    TORCH_CHECK(
        tile_size > 0 && tile_size * tile_size <= 1024,
        "tile_size must define at most 1024 threads per block");
    const int64_t expected_tile_height =
        (image_height + tile_size - 1) / tile_size;
    const int64_t expected_tile_width =
        (image_width + tile_size - 1) / tile_size;
    TORCH_CHECK(
        tile_offsets.size(1) == expected_tile_height &&
            tile_offsets.size(2) == expected_tile_width,
        "tile_offsets grid must equal ceil(image size / tile_size)");
    TORCH_CHECK(
        expected_tile_height <= 65535 && expected_tile_width <= 65535,
        "tile grid exceeds CUDA y/z launch limits");
    TORCH_CHECK(
        gaussian_count <= std::numeric_limits<int32_t>::max() &&
            flatten_ids.numel() <= std::numeric_limits<int32_t>::max(),
        "input is too large for gsplat-compatible indexing");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(means2d));
    check_tile_offsets(tile_offsets, flatten_ids.numel());

    torch::Tensor importance = torch::zeros({gaussian_count}, means2d.options());
    torch::Tensor contributor_count = torch::zeros(
        {gaussian_count}, means2d.options().dtype(torch::kInt32));
    const uint32_t tile_height = static_cast<uint32_t>(tile_offsets.size(1));
    const uint32_t tile_width = static_cast<uint32_t>(tile_offsets.size(2));
    const dim3 threads(
        static_cast<uint32_t>(tile_size),
        static_cast<uint32_t>(tile_size),
        1);
    const dim3 blocks(1, tile_height, tile_width);
    const size_t shared_memory =
        static_cast<size_t>(tile_size * tile_size) * sizeof(ProjectedGaussian);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    rasterize_flex_importance_kernel<<<
        blocks, threads, shared_memory, stream>>>(
        static_cast<uint32_t>(gaussian_count),
        static_cast<uint32_t>(flatten_ids.numel()),
        reinterpret_cast<const float2 *>(means2d.data_ptr<float>()),
        reinterpret_cast<const float3 *>(conics.data_ptr<float>()),
        opacities.data_ptr<float>(),
        tile_offsets.data_ptr<int32_t>(),
        flatten_ids.data_ptr<int32_t>(),
        static_cast<uint32_t>(image_width),
        static_cast<uint32_t>(image_height),
        tile_width,
        importance.data_ptr<float>(),
        contributor_count.data_ptr<int32_t>());
    const cudaError_t error = cudaGetLastError();
    TORCH_CHECK(
        error == cudaSuccess,
        "FlexGaussian importance rasterization failed: ",
        cudaGetErrorString(error));
    return std::make_tuple(importance, contributor_count);
}
