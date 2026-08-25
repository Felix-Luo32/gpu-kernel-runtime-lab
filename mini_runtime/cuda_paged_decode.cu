#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void paged_decode_kernel(
    const float* __restrict__ q,
    const float* __restrict__ pool,
    const int64_t* __restrict__ table,
    const int64_t* __restrict__ lens,
    float* __restrict__ out,
    int B, int H, int KV, int D, int BLOCK, int MAX_BLOCKS) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh - b * H;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    int seq = static_cast<int>(lens[b]);
    if (seq <= 0) { out[(b * H + h) * D + d] = 0.0f; return; }
    int group = H / KV;
    int kvh = h / group;
    float scale = rsqrtf(static_cast<float>(D));
    float max_score = -1.0e30f;
    for (int t = 0; t < seq; ++t) {
        int page_slot = t / BLOCK;
        int offset = t - page_slot * BLOCK;
        int phys = static_cast<int>(table[b * MAX_BLOCKS + page_slot]);
        float dot = 0.0f;
        for (int d2 = 0; d2 < D; ++d2) {
            int64_t qi = (static_cast<int64_t>(b) * H + h) * D + d2;
            int64_t ki = ((((static_cast<int64_t>(phys) * 2) * KV + kvh) * BLOCK + offset) * D + d2);
            dot += q[qi] * pool[ki];
        }
        max_score = fmaxf(max_score, dot * scale);
    }
    float denom = 0.0f;
    for (int t = 0; t < seq; ++t) {
        int page_slot = t / BLOCK;
        int offset = t - page_slot * BLOCK;
        int phys = static_cast<int>(table[b * MAX_BLOCKS + page_slot]);
        float dot = 0.0f;
        for (int d2 = 0; d2 < D; ++d2) {
            int64_t qi = (static_cast<int64_t>(b) * H + h) * D + d2;
            int64_t ki = ((((static_cast<int64_t>(phys) * 2) * KV + kvh) * BLOCK + offset) * D + d2);
            dot += q[qi] * pool[ki];
        }
        denom += expf(dot * scale - max_score);
    }
    float value = 0.0f;
    for (int t = 0; t < seq; ++t) {
        int page_slot = t / BLOCK;
        int offset = t - page_slot * BLOCK;
        int phys = static_cast<int>(table[b * MAX_BLOCKS + page_slot]);
        float dot = 0.0f;
        for (int d2 = 0; d2 < D; ++d2) {
            int64_t qi = (static_cast<int64_t>(b) * H + h) * D + d2;
            int64_t ki = ((((static_cast<int64_t>(phys) * 2) * KV + kvh) * BLOCK + offset) * D + d2);
            dot += q[qi] * pool[ki];
        }
        float weight = expf(dot * scale - max_score) / denom;
        int64_t vi = (((((static_cast<int64_t>(phys) * 2 + 1) * KV + kvh) * BLOCK + offset) * D) + d);
        value += weight * pool[vi];
    }
    out[(static_cast<int64_t>(b) * H + h) * D + d] = value;
}

torch::Tensor paged_decode(
    torch::Tensor q, torch::Tensor pool, torch::Tensor table, torch::Tensor lens) {
    TORCH_CHECK(q.is_cuda() && pool.is_cuda() && table.is_cuda() && lens.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && pool.scalar_type() == torch::kFloat32, "q and pool must be float32");
    TORCH_CHECK(table.scalar_type() == torch::kInt64 && lens.scalar_type() == torch::kInt64, "table/lens must be int64");
    TORCH_CHECK(q.dim() == 3 && pool.dim() == 5 && table.dim() == 2 && lens.dim() == 1, "invalid ranks");
    TORCH_CHECK(pool.size(1) == 2 && q.size(0) == table.size(0) && q.size(0) == lens.size(0), "shape mismatch");
    TORCH_CHECK(q.size(2) == pool.size(4), "head dimension mismatch");
    TORCH_CHECK(q.size(1) % pool.size(2) == 0, "GQA head ratio must be integral");
    TORCH_CHECK(q.is_contiguous() && pool.is_contiguous() && table.is_contiguous() && lens.is_contiguous(), "contiguous tensors required");
    const int B = static_cast<int>(q.size(0));
    const int H = static_cast<int>(q.size(1));
    const int KV = static_cast<int>(pool.size(2));
    const int BLOCK = static_cast<int>(pool.size(3));
    const int D = static_cast<int>(q.size(2));
    const int MAX_BLOCKS = static_cast<int>(table.size(1));
    int threads = 32;
    while (threads < D && threads < 1024) threads <<= 1;
    auto out = torch::empty_like(q);
    auto stream = at::cuda::getCurrentCUDAStream(q.get_device());
    paged_decode_kernel<<<B * H, threads, 0, stream.stream()>>>(
        q.data_ptr<float>(), pool.data_ptr<float>(), table.data_ptr<int64_t>(),
        lens.data_ptr<int64_t>(), out.data_ptr<float>(), B, H, KV, D, BLOCK, MAX_BLOCKS);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paged_decode", &paged_decode, "minimal paged decode kernel (CUDA)");
}