// Fused inference for the pinned LuxTTS ZipVoice flow decoder on SM 7.5.
// Optional. The regular ONNX graph remains the portable implementation.
// The binary layout is defined by call/tools/lux_cuda.py. All weights are
// public. The fixed scratch space belongs to one serial speech worker.
//
// Matrices are row-major. cuBLAS computes their transposed products using
// column-major operands. Only linear projections use padded row counts.
// No padding enters an attention sum, convolution or emitted frame.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
using H = __half;
static const int M = 1260, CAP = 1280, D = 512, B = 256;
static int round_up(int n) {
    return (n + 31) & ~31;
}
static void cl(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
static void bl(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(cublasGetStatusString(e));
}
#define TID int(blockIdx.x * blockDim.x + threadIdx.x)
#define GRID(n) (((n) + B - 1) / B)
__device__ float f(H x) {
    return __half2float(x);
}
__device__ H h(float x) {
    return __float2half(x);
}
__device__ float sigmoid(float x) {
    return 1.0f / (1 + __expf(-x));
}
__device__ float swoosh(float x, float shift, float offset) {
    float d = x - shift;
    return fmaxf(d, 0.0f) + log1pf(__expf(-fabsf(d))) - 0.08f * x - offset;
}
__device__ float warp_sum(float v) {
    for (int i = 16; i > 0; i >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, i);
    return v;
}
__device__ float warp_max(float v) {
    for (int i = 16; i > 0; i >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, i));
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float sums[B / 32];
    v = warp_sum(v);
    if (threadIdx.x % 32 == 0)
        sums[threadIdx.x / 32] = v;
    __syncthreads();
    int t = threadIdx.x % 32;
    return warp_sum(t < B / 32 ? sums[t] : 0.f);
}
__device__ float block_max(float v) {
    __shared__ float maxima[B / 32];
    v = warp_max(v);
    if (threadIdx.x % 32 == 0)
        maxima[threadIdx.x / 32] = v;
    __syncthreads();
    int t = threadIdx.x % 32;
    return warp_max(t < B / 32 ? maxima[t] : -1e20f);
}
__global__ void pack_in(H *out, const float *in, int n) {
    int i = TID;
    if (i < n * 100) {
        int base = (i / 100) * 300 + (i % 100);
        out[base] = h(in[i]);
        out[base + 100] = h(in[n * 100 + i]);
        out[base + 200] = h(in[n * 200 + i]);
    }
}
__global__ void pack_out(float *out, const H *src, const H *b, int n) {
    int i = TID;
    if (i < 100 * n)
        out[i] = f(__hadd(src[i], b[i % 100]));
}
__global__ void bias(H *v, const H *b, int dim, int count) {
    int i = TID;
    if (i < count)
        v[i] = __hadd(v[i], b[i % dim]);
}
__global__ void add(H *v, const H *x, const H *b, const H *t, int count) {
    int i = TID;
    if (i < count) {
        H y = __hadd(v[i], __hadd(x[i], b[i % D]));
        v[i] = t ? __hadd(y, t[i % D]) : y;
    }
}
__global__ void activate(H *v, const H *b, int dim, int count) {
    int i = TID;
    if (i < count)
        v[i] = h(swoosh(f(__hadd(v[i], b[i % dim])), 4.f, .035f));
}
__global__ void interpolate(H *v, const H *skip, const H *scale, int count) {
    int i = TID;
    if (i < count)
        v[i] = h(f(skip[i]) + (f(v[i]) - f(skip[i])) * f(scale[i % D]));
}
__global__ void pool(H *v, const H *src, const H *scales, int n, int factor, int count) {
    int i = TID;
    if (i < count) {
        float sum = 0;
        int time = i / D, c = i % D;
        for (int j = 0; j < factor; j++)
            sum += f(src[min(time * factor + j, n - 1) * D + c]) * f(scales[j]);
        v[i] = h(sum);
    }
}
__global__ void combine(H *v, const H *sm, const H *scales, int factor, int count) {
    int i = TID;
    if (i < count) {
        float orig = f(v[i]);
        v[i] = h(orig + (f(sm[i / D / factor * D + i % D]) - orig) * f(scales[i % D]));
    }
}
__global__ void normalize(H *dst, const H *src, const H *skip, const H *b, const H *scale,
                          const H *mix) {
    int i = threadIdx.x, off = blockIdx.x * D + i;
    float u = f(src[off]), v = f(src[off + B]);
    float a = u - f(b[i]), c = v - f(b[i + B]);
    float alpha = rsqrtf(block_sum(a * a + c * c) / D) * f(scale[0]);
    dst[off] = h(f(skip[off]) + (u * alpha - f(skip[off])) * f(mix[i]));
    dst[off + B] = h(f(skip[off + B]) + (v * alpha - f(skip[off + B])) * f(mix[i + B]));
}
__global__ void nonlinear(H *out, H *v, const H *b, int count) {
    int i = TID;
    if (i < count) {
        int c = i % 384, base = i / 384 * 1152 + c;
        float gate = tanhf(f(__hadd(v[base], b[c])));
        out[i] = h(gate * f(__hadd(v[base + 384], b[c + 384])));
        v[base + 768] = __hadd(v[base + 768], b[c + 768]);
    }
}
__global__ void mul_gate(H *out, const H *v, int count) {
    int i = TID;
    if (i < count)
        out[i] = __hmul(out[i], v[i / 384 * 1152 + i % 384 + 768]);
}
__global__ void glu(H *dst, const H *v, const H *b, int count) {
    int i = TID;
    if (i < count) {
        int c = i % D, j = i / D * 1024 + c;
        dst[i] = h(f(__hadd(v[j], b[c])) * sigmoid(f(__hadd(v[j + D], b[c + D]))));
    }
}
__global__ void depthwise(H *dst, const H *src, const H *w, const H *b, int n, int wsize) {
    int i = TID;
    if (i < n * D) {
        float v = f(b[i % D]);
        int a = i / D - wsize / 2;
        int last = min(n - a, wsize);
        for (int j = max(-a, 0); j < last; j++)
            v += f(w[j * D + i % D]) * f(src[(a + j) * D + i % D]);
        dst[i] = h(swoosh(v, 1.f, .31326169f));
    }
}
// Combine four-head QK scores with projected relative positions and softmax.
// Each block owns one row. Five items per thread cover the 1,260-frame limit.
__global__ void attend(H *scores, const H *q, const H *pos, int n, int pitch, int limit) {
    int i = blockIdx.x, head = blockIdx.y;
    const H *u = q + i * 272 + 256 + head * 4;
    float p0 = f(u[0]), p1 = f(u[1]), p2 = f(u[2]), p3 = f(u[3]);
    int begin = (head * (2 * limit - 1) + limit - 1 - i) * 4;
    H *row = scores + (head * pitch + i) * pitch;
    float m = -1.e20f, z[5];
#pragma unroll
    for (int k = 0; k < 5; k++) {
        int j = threadIdx.x + B * k;
        float v = -1.e20f;
        if (j < n) {
            const H *w = pos + begin + 4 * j;
            v = f(row[j]) + p0 * f(w[0]) + p1 * f(w[1]) + p2 * f(w[2]) + p3 * f(w[3]);
        }
        z[k] = v;
        m = fmaxf(m, v);
    }
    m = block_max(m);
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 5; k++) {
        z[k] = __expf(z[k] - m);
        sum += z[k];
    }
    float scale = 1.f / block_sum(sum);
#pragma unroll
    for (int k = 0; k < 5; k++) {
        int j = threadIdx.x + B * k;
        if (j < pitch)
            row[j] = h(z[k] * scale);
    }
}

struct Model {
    cublasHandle_t handle{};
    cudaStream_t stream{};
    H *mem{}, *ptr{}, *weights{}, *state{}, *saved{}, *mid{}, *a{}, *b{}, *c{}, *scores{};
    float *io{};
    // Keep the small time table resident. Low-memory mode uploads one
    // layer at a time to a reusable 16 MiB window on the same stream.
    static constexpr size_t timeCount = 4 * 5 * D;
    static constexpr size_t perLayer = 8u << 20; // 16 MiB in half-precision elements
    H *host{};
    size_t weightCount = 0, window = 0, offset = 0;
    void refill() {
        if (!host)
            return;
        offset += ptr - weights;
        ptr = weights;
        window = std::min(perLayer, weightCount - offset);
        cl(cudaMemcpyAsync(weights, host + offset, window * sizeof(H), cudaMemcpyHostToDevice, stream));
    }
    int len, rows;
    const float one = 1, zero = 0;
    // On this non-Tensor-Core Turing card the generic FP16 algorithm is
    // especially slow for wide projections. Keep FP32 accumulation throughout.
    void gemm(int m, int n, int k, const H *w, int ldw, const H *x, int ldx, H *y, int ldy,
              cublasOperation_t op = CUBLAS_OP_N) {
        auto mul = [&](cublasGemmAlgo_t algorithm) {
            return cublasGemmEx(handle, op, CUBLAS_OP_N, m, n, k, &one, w, CUDA_R_16F, ldw, x,
                                CUDA_R_16F, ldx, &zero, y, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F,
                                algorithm);
        };
        const auto status = mul(m < 96 ? CUBLAS_GEMM_ALGO18 : CUBLAS_GEMM_ALGO5);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED)
            bl(mul(CUBLAS_GEMM_DEFAULT));
        else
            bl(status);
    }
    const H *take(int size) {
        const H *result = ptr;
        if (size < 0 || result - weights + size > window)
            throw std::runtime_error("incompatible weight layout");
        ptr += size;
        return result;
    }
    Model() = default;
    // Allocate the weights and every temporary once, even for long input.
    void init(const void *data, size_t bytes, bool streamed) {
        cl(cudaSetDevice(0));
        cudaDeviceProp device{};
        cl(cudaGetDeviceProperties(&device, 0));
        if (device.major != 7 || device.minor != 5)
            throw std::runtime_error("incompatible device");
        if (bytes != 237939704)
            throw std::runtime_error("incompatible weights");
        cl(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        bl(cublasCreate(&handle));
        bl(cublasSetStream(handle, stream));
        weightCount = bytes / sizeof(H) - timeCount;
        window = streamed ? perLayer : weightCount;
        size_t resident = timeCount + window + (streamed ? D : 0);
        size_t count = resident + CAP * (3 * D + 1920 * 2 + 1152 + 4 * CAP + 600);
        size_t free, total;
        cl(cudaMemGetInfo(&free, &total));
        if (free < count * 2 + ((streamed ? 96u : 160u) << 20))
            throw std::runtime_error("insufficient CUDA memory");
        cl(cudaMalloc((void **)&mem, count * 2));
        cl(cudaMemsetAsync(mem + resident, 0, (count - resident) * sizeof(H), stream));
        weights = mem + timeCount;
        ptr = mem + resident;
        state = ptr;
        ptr += CAP * D;
        saved = ptr;
        ptr += CAP * D;
        mid = ptr;
        ptr += CAP * D;
        a = ptr;
        ptr += CAP * 1920;
        b = ptr;
        ptr += CAP * 1920;
        c = ptr;
        ptr += CAP * 1152;
        scores = ptr;
        ptr += 4 * CAP * CAP;
        io = (float *)ptr;
        if (streamed) {
            cl(cudaMallocHost((void **)&host, weightCount * sizeof(H)));
            std::memcpy(host, static_cast<const H *>(data) + timeCount, weightCount * sizeof(H));
        }
        cl(cudaMemcpyAsync(mem, data, streamed ? timeCount * sizeof(H) : bytes, cudaMemcpyHostToDevice,
                           stream));
        cl(cudaStreamSynchronize(stream));
    }
    ~Model() {
        if (handle)
            cublasDestroy(handle);
        if (mem)
            cudaFree(mem);
        if (host)
            cudaFreeHost(host);
        if (stream)
            cudaStreamDestroy(stream);
    }
    const H *dense(const H *src, H *dst, int input, int output) {
        const H *w = take(input * output);
        gemm(output, rows, input, w, output, src, input, dst, output);
        return take(output);
    }
    void expand(H *dst, const H *src, int width, int dim = 512) {
        const H *v = dense(src, dst, dim, width);
        bias<<<GRID(len * width), B, 0, stream>>>(dst, v, width, len * width);
    }
    void mix(H *x, const H *v, int width, const H *time = nullptr) {
        const H *bv = dense(v, c, width, D);
        add<<<GRID(len * D), B, 0, stream>>>(x, c, bv, time, len * D);
    }
    void ff(H *x, int width) {
        const H *ba = dense(x, a, D, width);
        activate<<<GRID(len * width), B, 0, stream>>>(a, ba, width, len * width);
        mix(x, a, width);
    }
    void attention(const H *x) {
        expand(a, x, 272);
        const H *sm = take(4 * 1999 * 4);
        const H *big = take(4 * 2519 * 4);
        for (int i = 0; i < 4; ++i)
            gemm(rows, rows, 32, a + 128 + i * 32, 272, a + i * 32, 272, scores + i * rows * rows, rows,
                 CUBLAS_OP_T);
        attend<<<dim3(len, 4), B, 0, stream>>>(scores, a, len > 1000 ? big : sm, len, rows,
                                               len > 1000 ? 1260 : 1000);
    }
    void nonlinear_attention(H *x) {
        const H *ba = dense(x, a, D, 1152);
        nonlinear<<<GRID(len * 384), B, 0, stream>>>(b, a, ba, len * 384);
        gemm(384, rows, len, b, 384, scores, rows, c, 384);
        mul_gate<<<GRID(len * 384), B, 0, stream>>>(c, a, len * 384);
        const H *bv = dense(c, b, 384, D);
        add<<<GRID(len * D), B, 0, stream>>>(x, b, bv, nullptr, len * D);
    }
    void self_attention(H *x, const H *time) {
        expand(a, x, 48);
        for (int i = 0; i < 4; ++i)
            gemm(12, rows, len, a + i * 12, 48, scores + i * rows * rows, rows, b + i * 12, 48);
        mix(x, b, 48, time);
    }
    void conv(H *x, int kernel) {
        const H *ba = dense(x, a, D, 1024);
        glu<<<GRID(len * D), B, 0, stream>>>(b, a, ba, len * D);
        const H *w = take(kernel * D);
        const H *bv = take(D);
        depthwise<<<GRID(len * D), B, 0, stream>>>(a, b, w, bv, len, kernel);
        mix(x, a, D);
    }
    // A Zipformer layer shares attention weights between three attention
    // operations. Each residual and its activation stay on the same stream.
    void layer(H *x, const H *time, int k) {
        auto grid = GRID(len * D);
        attention(x);
        cl(cudaMemcpyAsync(saved, x, len * D * 2, cudaMemcpyDeviceToDevice, stream));
        bias<<<grid, B, 0, stream>>>(x, time, D, len * D);
        ff(x, 1152);
        nonlinear_attention(x);
        self_attention(x, time);
        conv(x, k);
        ff(x, 1536);
        const H *m = take(D);
        interpolate<<<grid, B, 0, stream>>>(x, saved, m, len * D);
        self_attention(x, time);
        conv(x, k);
        ff(x, 1920);
        const H *v = take(D);
        const H *s = take(8);
        const H *blend = take(D);
        normalize<<<len, B, 0, stream>>>(x, x, saved, v, s, blend);
    }
    // Apply five encoders at their own resolutions, interpolating each
    // downsampled group with the full-resolution skip connection.
    void execute(int frames, int time) {
        const int layers[] = {2, 2, 4, 4, 4};
        const int scales[] = {1, 2, 4, 2, 1};
        ptr = weights;
        offset = 0;
        refill();
        const H *embedding = mem + time * 5 * D;
        rows = round_up(frames);
        len = frames;
        pack_in<<<GRID(frames * 100), B, 0, stream>>>(a, io, frames);
        expand(state, a, D, 300);
        for (int stage = 0; stage < 5; stage++) {
            if (stage)
                refill();
            int r = scales[stage];
            len = (frames + r - 1) / r;
            rows = round_up(len);
            H *x = state;
            const H *blend = nullptr;
            if (r > 1) {
                const H *v = take(8);
                blend = take(D);
                if (host) {
                    // The skip connection needs its scale after all the
                    // layers, when the original window has been overwritten.
                    H *skip = weights + perLayer;
                    cl(cudaMemcpyAsync(skip, blend, D * sizeof(H), cudaMemcpyDeviceToDevice, stream));
                    blend = skip;
                }
                x = mid;
                pool<<<GRID(len * D), B, 0, stream>>>(x, state, v, frames, r, len * D);
            }
            for (int l = 0; l < layers[stage]; ++l) {
                if (l)
                    refill();
                layer(x, embedding + stage * D, 32 / r - 1);
            }
            if (r > 1)
                combine<<<GRID(frames * D), B, 0, stream>>>(state, x, blend, r, frames * D);
        }
        const H *bv = dense(state, a, D, 100);
        if (offset + (ptr - weights) != weightCount)
            throw std::runtime_error("incorrect size");
        pack_out<<<GRID(frames * 100), B, 0, stream>>>(io, a, bv, frames);
    }
    void run(int n, int time, const float *x, const float *text, const float *ref, float *out) {
        if (n <= 0 || n > M || time < 0 || time >= 4)
            throw std::runtime_error("unsupported input");
        int bytes = n * 100 * sizeof(float);
        cl(cudaMemcpyAsync(io, x, bytes, cudaMemcpyHostToDevice, stream));
        cl(cudaMemcpyAsync(io + n * 100, text, bytes, cudaMemcpyHostToDevice, stream));
        cl(cudaMemcpyAsync(io + n * 200, ref, bytes, cudaMemcpyHostToDevice, stream));
        execute(n, time);
        cl(cudaGetLastError());
        cl(cudaMemcpyAsync(out, io, bytes, cudaMemcpyDeviceToHost, stream));
        cl(cudaStreamSynchronize(stream));
    }
};
static Model *create(const void *p, size_t bytes, bool streamed) {
    Model *result = nullptr;
    try {
        result = new Model();
        result->init(p, bytes, streamed);
        return result;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "init %s\n", e.what());
        delete result;
        return nullptr;
    }
}
extern "C" Model *create_engine(const void *p, size_t bytes) {
    return create(p, bytes, false);
}
extern "C" Model *create_streamed_engine(const void *p, size_t bytes) {
    return create(p, bytes, true);
}
extern "C" int predict(Model *m, int n, int t, const float *x, const float *text, const float *ref,
                       float *out) {
    try {
        m->run(n, t, x, text, ref, out);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "run %s\n", e.what());
        return 1;
    }
}
extern "C" void destroy_engine(Model *m) {
    delete m;
}
