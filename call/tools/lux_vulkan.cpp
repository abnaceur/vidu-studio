// Optional, small VRAM implementation of the pinned ZipVoice inference graph.
// The public weight layout and the C interface match lux_cuda.py and lux_flow.cu.
// Record the graph once per length. Replay it for each of the four flow steps,
// moving only the input, time embedding and output through coherent host memory.
#include "lux_vulkan.hpp"
#include "large.h"
#include "lux_operations.inc"
#include "ops.h"
#include "qk.h"
#include "small.h"
#include <array>
static constexpr int D = 512, CAP = 1280, B = 256;
static int divide(int n, int d) {
    return (n + d - 1) / d;
}
struct Model : Commands {
    static constexpr int bytes = 237939704, timeSize = 5 * D, header = 4 * timeSize, chunk = 1 << 20,
                         weightCount = bytes / 2;
    // All offsets in the work buffer count half elements. The dense input
    // and output are staged over temporary activations before and after use.
    static constexpr int embedding = 0, skip = timeSize, stage = skip + D, state = stage + 2 * chunk,
                         saved = state + CAP * D, mid = saved + CAP * D, a = mid + CAP * D,
                         b = a + CAP * 1920, c = b + CAP * D, scores = c + CAP * D,
                         arena = scores + 4 * CAP * CAP, io = b / 2, scratch = bytes + 2 * timeSize;
    Pipeline mat, big, attentionOps, other;
    int frames = 0, len, rows, source, base, window;
    std::array<uint16_t, header> times;
    void load(const void *data, size_t size) {
        if (size != bytes)
            throw std::runtime_error("Invalid model size");
        init(arena * 2, scratch + CAP * 300 * 4);
        std::memcpy(times.data(), data, header * 2);
        std::memcpy(upload.data, data, bytes);
        mat = shader(small);
        big = shader(large);
        attentionOps = shader(qk);
        other = shader(ops);
    }
    // Return a device offset into one of two 2 MiB staging windows. The graph
    // requests weights in file order. At most the preceding window is still
    // referenced when we switch (biases and position tables can straddle a switch).
    int take(int size) {
        if (size < 0 || size > chunk || source + size > weightCount)
            throw std::runtime_error("Invalid weights");
        if (source + size > base + chunk) {
            // Alternate chunks so consecutive biases or position tables stay live.
            base = source;
            window = window == stage ? stage + chunk : stage;
            copy(upload, source * 2, work, window * 2, std::min(chunk, weightCount - source) * 2);
        }
        int address = window + source - base;
        source += size;
        return address;
    }
    void op(int mode, int count, int dst, int x, int y = 0, int z = 0, int u = 0) {
        dispatch(other, divide(count, B), 1, {mode, count, dst, x, y, z, u, 0});
    }
    void mm(int x, int w, int y, int m, int n, int k, int ldx, int ldw, int ldy, int sx = 0, int sw = 0,
            int sy = 0, bool trans = false) {
        bool wide = n >= 128 && !trans;
        int tile = wide ? 128 : 64;
        dispatch(trans  ? attentionOps
                 : wide ? big
                        : mat,
                 divide(n, tile), divide(m, tile), {x, w, y, m, n, k, ldx, ldw, ldy, sx, sw, sy},
                 sy ? 4 : 1);
    }
    int dense(int x, int y, int in, int out) {
        int w = take(in * out);
        mm(x, w, y, len, out, in, in, out, out);
        return take(out);
    }
    void expand(int dst, int x, int width, int dim = D) {
        int bias = dense(x, dst, dim, width);
        op(ADD_BIAS, len * width, dst, bias, width);
    }
    void mix(int x, int v, int width, int time = -1) {
        int bias = dense(v, c, width, D);
        op(RESIDUAL, len * D, x, c, bias, time);
    }
    void ff(int x, int width) {
        int bias = dense(x, a, D, width);
        op(SWOOSH, len * width, a, bias, width);
        mix(x, a, width);
    }
    void attention(int x) {
        expand(a, x, 272);
        int p1 = take(4 * 1999 * 4), p2 = take(4 * 2519 * 4);
        mm(a, a + 128, scores, len, rows, 32, 272, 272, rows, 32, 32, rows * rows, true);
        dispatch(other, len, 4,
                 {ATTENTION, len, scores, a, len > 1000 ? p2 : p1, len > 1000 ? 1260 : 1000, rows, 0});
    }
    void nonlinear(int x) {
        int bias = dense(x, a, D, 1152);
        op(NONLINEAR_GATE, len * 384, b, a, bias);
        mm(scores, b, c, len, 384, len, rows, 384, 384);
        op(NONLINEAR_SCALE, len * 384, c, a);
        int bv = dense(c, b, 384, D);
        op(RESIDUAL, len * D, x, b, bv, -1);
    }
    void self_attention(int x, int time) {
        expand(a, x, 48);
        mm(scores, a, b, len, 12, len, rows, 48, 48, rows * rows, 12, 12);
        mix(x, b, 48, time);
    }
    void conv(int x, int kernel) {
        int bias = dense(x, a, D, 1024);
        op(CONV_GATE, len * D, b, a, bias);
        int w = take(kernel * D), bv = take(D);
        op(CONVOLUTION, len * D, a, b, w, bv, kernel);
        mix(x, a, D);
    }
    void layer(int x, int time, int kernel) {
        attention(x);
        copy(work, x * 2, work, saved * 2, len * D * 2);
        op(ADD_BIAS, len * D, x, time, D);
        ff(x, 1152);
        nonlinear(x);
        self_attention(x, time);
        conv(x, kernel);
        ff(x, 1536);
        int bypass = take(D);
        op(BYPASS, len * D, x, saved, bypass);
        self_attention(x, time);
        conv(x, kernel);
        ff(x, 1920);
        int v = take(D), scale = take(8), blend = take(D);
        dispatch(other, len, 1, {NORMALIZE, len, x, saved, v, scale, blend, 0});
    }
    void record(int n) {
        // Encoder blocks and downsampling factors of the five ZipVoice stacks.
        const int counts[] = {2, 2, 4, 4, 4}, scales[] = {1, 2, 4, 2, 1};
        begin();
        vkCmdFillBuffer(cmd, work.buffer, 0, VK_WHOLE_SIZE, 0);
        barrier();
        copy(upload, bytes, work, embedding * 2, 2 * timeSize);
        copy(upload, scratch, work, io * 4, n * 300 * 4);
        source = header;
        base = -chunk;
        window = stage + chunk;
        len = n;
        op(INPUT_FEATURES, n * 100, a, io);
        expand(state, a, D, 300);
        for (int i = 0; i < 5; i++) {
            int r = scales[i];
            len = divide(n, r);
            rows = 32 * divide(len, 32);
            int x = state;
            if (r > 1) {
                int v = take(8), blend = take(D);
                copy(work, blend * 2, work, skip * 2, D * 2);
                x = mid;
                op(DOWNSAMPLE, len * D, x, state, v, n, r);
            }
            for (int l = 0; l < counts[i]; l++)
                layer(x, embedding + i * D, 32 / r - 1);
            if (r > 1)
                op(UPSAMPLE, n * D, state, x, skip, r);
        }
        int bv = dense(state, a, D, 100);
        if (source != weightCount)
            throw std::runtime_error("Invalid graph length");
        op(OUTPUT_FEATURES, n * 100, io, a, bv);
        copy(work, io * 4, upload, scratch, n * 100 * 4);
        finish();
        frames = n;
    }
    void run(int n, int step, const float *x, const float *text, const float *ref, float *out) {
        if (n < 1 || n > 1260 || step < 0 || step > 3)
            throw std::runtime_error("Invalid input size");
        if (frames != n)
            record(n);
        int length = n * 100 * 4;
        std::memcpy(upload.data + bytes, times.data() + step * timeSize, 2 * timeSize);
        std::memcpy(upload.data + scratch, x, length);
        std::memcpy(upload.data + scratch + length, text, length);
        std::memcpy(upload.data + scratch + 2 * length, ref, length);
        submit();
        std::memcpy(out, upload.data + scratch, length);
    }
};
extern "C" Model *create_engine(const void *data, size_t bytes) {
    Model *net = nullptr;
    try {
        net = new Model();
        net->load(data, bytes);
        return net;
    } catch (const std::exception &e) {
        fprintf(stderr, "Vulkan init: %s\n", e.what());
        delete net;
        return nullptr;
    }
}
extern "C" int predict(Model *model, int n, int t, const float *x, const float *text, const float *ref,
                       float *out) {
    try {
        model->run(n, t, x, text, ref, out);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "Vulkan run: %s\n", e.what());
        return 1;
    }
}
extern "C" void destroy_engine(Model *m) {
    delete m;
}
