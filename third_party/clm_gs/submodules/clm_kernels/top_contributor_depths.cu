#include "top_contributor_depths.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace {

constexpr int kMaxTopContributors = 8;

struct ProjectedGaussian {
    float4 conic_opacity;
    float2 mean;
    float depth;
};

__global__ void rasterize_top_contributor_depths_kernel(
    const uint32_t camera_count,
    const uint32_t intersection_count,
    const float2 *__restrict__ means2d,
    const float3 *__restrict__ conics,
    const float *__restrict__ opacities,
    const float *__restrict__ depths,
    const uint32_t image_width,
    const uint32_t image_height,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const int32_t *__restrict__ tile_offsets,
    const int32_t *__restrict__ flatten_ids,
    const uint32_t top_k,
    float *__restrict__ output) {
    const uint32_t camera_id = blockIdx.x;
    const uint32_t tile_y = blockIdx.y;
    const uint32_t tile_x = blockIdx.z;
    const uint32_t pixel_y = tile_y * blockDim.y + threadIdx.y;
    const uint32_t pixel_x = tile_x * blockDim.x + threadIdx.x;
    const uint32_t thread_rank = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t block_size = blockDim.x * blockDim.y;

    const bool inside = pixel_x < image_width && pixel_y < image_height;
    bool done = !inside;

    const uint32_t tiles_per_camera = tile_width * tile_height;
    const uint32_t tile_id = tile_y * tile_width + tile_x;
    const uint32_t global_tile_id = camera_id * tiles_per_camera + tile_id;
    const int32_t intersection_start = tile_offsets[global_tile_id];
    const int32_t intersection_end =
        global_tile_id + 1 == camera_count * tiles_per_camera
            ? static_cast<int32_t>(intersection_count)
            : tile_offsets[global_tile_id + 1];

    extern __shared__ ProjectedGaussian batch[];

    float top_weights[kMaxTopContributors];
    float top_depths[kMaxTopContributors];
#pragma unroll
    for (int k = 0; k < kMaxTopContributors; ++k) {
        top_weights[k] = -1.0f;
        top_depths[k] = -1.0f;
    }
    int selected_count = 0;
    float transmittance = 1.0f;

    const uint32_t batch_count = static_cast<uint32_t>(
        (intersection_end - intersection_start + static_cast<int32_t>(block_size) - 1) /
        static_cast<int32_t>(block_size));

    for (uint32_t batch_index = 0; batch_index < batch_count; ++batch_index) {
        if (__syncthreads_count(done) == block_size) {
            break;
        }

        const int32_t batch_start =
            intersection_start + static_cast<int32_t>(batch_index * block_size);
        const int32_t intersection_index = batch_start + static_cast<int32_t>(thread_rank);
        if (intersection_index < intersection_end) {
            const int32_t flattened_id = flatten_ids[intersection_index];
            const float2 mean = means2d[flattened_id];
            const float3 conic = conics[flattened_id];
            batch[thread_rank] = {
                make_float4(conic.x, conic.y, conic.z, opacities[flattened_id]),
                mean,
                depths[flattened_id],
            };
        }
        __syncthreads();

        const uint32_t current_batch_size = static_cast<uint32_t>(
            min(static_cast<int32_t>(block_size), intersection_end - batch_start));
        for (uint32_t item = 0; item < current_batch_size && !done; ++item) {
            const ProjectedGaussian gaussian = batch[item];
            const float delta_x = gaussian.mean.x - (static_cast<float>(pixel_x) + 0.5f);
            const float delta_y = gaussian.mean.y - (static_cast<float>(pixel_y) + 0.5f);
            const float sigma =
                0.5f * (gaussian.conic_opacity.x * delta_x * delta_x +
                        gaussian.conic_opacity.z * delta_y * delta_y) +
                gaussian.conic_opacity.y * delta_x * delta_y;
            const float alpha = fminf(0.999f, gaussian.conic_opacity.w * __expf(-sigma));

            // Match gsplat's forward rasterizer exactly: rejected and terminal
            // Gaussians are not contributors, and the terminal one is exclusive.
            if (sigma < 0.0f || alpha < 1.0f / 255.0f) {
                continue;
            }
            const float next_transmittance = transmittance * (1.0f - alpha);
            if (next_transmittance <= 1.0e-4f) {
                done = true;
                break;
            }

            const float weight = alpha * transmittance;

            // Keep a stable, descending top-k in registers. Strict comparison
            // preserves front-to-back order when two contributors have equal weight.
            int insert_at = selected_count < static_cast<int>(top_k)
                ? selected_count
                : static_cast<int>(top_k);
            for (int k = 0; k < selected_count; ++k) {
                if (weight > top_weights[k]) {
                    insert_at = k;
                    break;
                }
            }
            if (insert_at < static_cast<int>(top_k)) {
                const int last = selected_count < static_cast<int>(top_k)
                    ? selected_count
                    : static_cast<int>(top_k) - 1;
                for (int k = last; k > insert_at; --k) {
                    top_weights[k] = top_weights[k - 1];
                    top_depths[k] = top_depths[k - 1];
                }
                top_weights[insert_at] = weight;
                top_depths[insert_at] = gaussian.depth;
                if (selected_count < static_cast<int>(top_k)) {
                    ++selected_count;
                }
            }
            transmittance = next_transmittance;
        }
    }

    if (inside) {
        const uint64_t pixels_per_camera =
            static_cast<uint64_t>(image_height) * image_width;
        const uint64_t pixel_id = static_cast<uint64_t>(pixel_y) * image_width + pixel_x;
        for (uint32_t k = 0; k < top_k; ++k) {
            if (top_depths[k] > 0.0f) {
                const uint64_t output_index =
                    (static_cast<uint64_t>(camera_id) * top_k + k) * pixels_per_camera +
                    pixel_id;
                output[output_index] = top_depths[k];
            }
        }
    }
}

void check_cuda_float_tensor(const torch::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.scalar_type() == torch::kFloat32, name, " must be float32");
}

void check_cuda_int_tensor(const torch::Tensor &tensor, const char *name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
}

}  // namespace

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
    int64_t top_k) {
    check_cuda_float_tensor(means2d, "means2d");
    check_cuda_float_tensor(conics, "conics");
    check_cuda_float_tensor(opacities, "opacities");
    check_cuda_float_tensor(depths, "depths");
    check_cuda_int_tensor(tile_offsets, "tile_offsets");
    check_cuda_int_tensor(flatten_ids, "flatten_ids");

    TORCH_CHECK(means2d.dim() == 3 && means2d.size(2) == 2, "means2d must have shape [C, N, 2]");
    const int64_t camera_count = means2d.size(0);
    const int64_t gaussian_count = means2d.size(1);
    TORCH_CHECK(conics.sizes() == torch::IntArrayRef({camera_count, gaussian_count, 3}),
                "conics must have shape [C, N, 3]");
    TORCH_CHECK(opacities.sizes() == torch::IntArrayRef({camera_count, gaussian_count}),
                "opacities must have shape [C, N]");
    TORCH_CHECK(depths.sizes() == torch::IntArrayRef({camera_count, gaussian_count}),
                "depths must have shape [C, N]");
    TORCH_CHECK(tile_offsets.dim() == 3 && tile_offsets.size(0) == camera_count,
                "tile_offsets must have shape [C, tile_height, tile_width]");
    TORCH_CHECK(flatten_ids.dim() == 1, "flatten_ids must be one-dimensional");
    TORCH_CHECK(conics.device() == means2d.device() &&
                    opacities.device() == means2d.device() &&
                    depths.device() == means2d.device() &&
                    tile_offsets.device() == means2d.device() &&
                    flatten_ids.device() == means2d.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(image_width > 0 && image_height > 0, "image dimensions must be positive");
    TORCH_CHECK(tile_size > 0 && tile_size * tile_size <= 1024,
                "tile_size must define at most 1024 threads per block");
    TORCH_CHECK(top_k > 0 && top_k <= kMaxTopContributors,
                "top_k must be in [1, ", kMaxTopContributors, "]");
    TORCH_CHECK(tile_offsets.size(1) * tile_size >= image_height &&
                    tile_offsets.size(2) * tile_size >= image_width,
                "tile grid does not cover the requested image");
    TORCH_CHECK(image_width <= std::numeric_limits<uint32_t>::max() &&
                    image_height <= std::numeric_limits<uint32_t>::max() &&
                    camera_count <= std::numeric_limits<uint32_t>::max() &&
                    camera_count * gaussian_count <= std::numeric_limits<int32_t>::max() &&
                    flatten_ids.numel() <= std::numeric_limits<int32_t>::max(),
                "input is too large for gsplat-compatible indexing");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(means2d));
    torch::Tensor output = torch::full(
        {camera_count, top_k, image_height, image_width},
        -1.0f,
        means2d.options());

    const uint32_t tile_height = static_cast<uint32_t>(tile_offsets.size(1));
    const uint32_t tile_width = static_cast<uint32_t>(tile_offsets.size(2));
    const dim3 threads(static_cast<uint32_t>(tile_size), static_cast<uint32_t>(tile_size), 1);
    const dim3 blocks(
        static_cast<uint32_t>(camera_count), tile_height, tile_width);
    const size_t shared_memory =
        static_cast<size_t>(tile_size * tile_size) * sizeof(ProjectedGaussian);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    rasterize_top_contributor_depths_kernel<<<blocks, threads, shared_memory, stream>>>(
        static_cast<uint32_t>(camera_count),
        static_cast<uint32_t>(flatten_ids.numel()),
        reinterpret_cast<const float2 *>(means2d.data_ptr<float>()),
        reinterpret_cast<const float3 *>(conics.data_ptr<float>()),
        opacities.data_ptr<float>(),
        depths.data_ptr<float>(),
        static_cast<uint32_t>(image_width),
        static_cast<uint32_t>(image_height),
        tile_width,
        tile_height,
        tile_offsets.data_ptr<int32_t>(),
        flatten_ids.data_ptr<int32_t>(),
        static_cast<uint32_t>(top_k),
        output.data_ptr<float>());

    const cudaError_t error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "top-contributor rasterization failed: ", cudaGetErrorString(error));
    return output;
}
