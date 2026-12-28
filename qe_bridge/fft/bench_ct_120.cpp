#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_mm.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_permute.h"
#include "aclnnop/aclnn_sub.h"

constexpr double TWO_PI = 6.283185307179586476925286766559;

#define CHECK_ACL(call)                                                        \
    do {                                                                       \
        aclError _rc = (call);                                                 \
        if (_rc != ACL_SUCCESS) {                                              \
            std::cerr << "[CT-BENCH] " << #call << " failed rc=" << _rc << "\n"; \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static aclTensor *mk_nd(void *p, const std::vector<int64_t> &shape)
{
    std::vector<int64_t> stride(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, stride.data(),
                           0, ACL_FORMAT_ND, shape.data(), shape.size(), p);
}

// Block DFT matrix W_blk = [[W_re, W_im], [-W_im, W_re]] of shape [2n, 2n]
// [X_re, X_im] @ W_blk = [X_re*W_re - X_im*W_im, X_re*W_im + X_im*W_re]
static std::vector<float> build_w_blk(int64_t n, double sign)
{
    int64_t n2 = 2 * n;
    std::vector<float> w(static_cast<size_t>(n2 * n2));
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t k = 0; k < n; ++k) {
            double ang = sign * TWO_PI * j * k / n;
            float re = static_cast<float>(std::cos(ang));
            float im = static_cast<float>(std::sin(ang));
            w[j * n2 + k] = re;
            w[j * n2 + (n + k)] = im;
            w[(n + j) * n2 + k] = -im;
            w[(n + j) * n2 + (n + k)] = re;
        }
    }
    return w;
}

static void build_tw_factor(int64_t n1, int64_t n2, double sign,
                            std::vector<float> &twRe, std::vector<float> &twIm)
{
    int64_t n = n1 * n2;
    twRe.resize(static_cast<size_t>(n));
    twIm.resize(static_cast<size_t>(n));
    // Layout [j2, k1]
    for (int64_t j2 = 0; j2 < n2; ++j2) {
        for (int64_t k1 = 0; k1 < n1; ++k1) {
            double ang = sign * TWO_PI * j2 * k1 / n;
            twRe[j2 * n1 + k1] = static_cast<float>(std::cos(ang));
            twIm[j2 * n1 + k1] = static_cast<float>(std::sin(ang));
        }
    }
}

struct Ctx {
    aclrtStream stream = nullptr;
    aclrtEvent evS = nullptr, evE = nullptr;
    aclScalar *one = nullptr;
    void *ws = nullptr;
    size_t wsCap = 0;

    void ensureWs(size_t need)
    {
        if (need <= wsCap) return;
        if (ws) aclrtFree(ws);
        CHECK_ACL(aclrtMalloc(&ws, need, ACL_MEM_MALLOC_HUGE_FIRST));
        wsCap = need;
    }

    void mm(void *a, void *b, void *c, int64_t M, int64_t K, int64_t N)
    {
        aclTensor *tA = mk_nd(a, {M, K});
        aclTensor *tB = mk_nd(b, {K, N});
        aclTensor *tC = mk_nd(c, {M, N});
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMmGetWorkspaceSize(tA, tB, tC, 0, &sz, &ex));
        ensureWs(sz);
        CHECK_ACL(aclnnMm(ws, sz, ex, stream));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    }

    void perm(void *src, void *dst, const std::vector<int64_t> &inS,
              const std::vector<int64_t> &p)
    {
        std::vector<int64_t> outS(inS.size());
        for (size_t i = 0; i < p.size(); ++i) outS[i] = inS[p[i]];
        aclTensor *tIn = mk_nd(src, inS);
        aclTensor *tOut = mk_nd(dst, outS);
        aclIntArray *arr = aclCreateIntArray(p.data(), p.size());
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnPermuteGetWorkspaceSize(tIn, arr, tOut, &sz, &ex));
        ensureWs(sz);
        CHECK_ACL(aclnnPermute(ws, sz, ex, stream));
        aclDestroyIntArray(arr); aclDestroyTensor(tIn); aclDestroyTensor(tOut);
    }

    void mul(void *a, void *b, void *o, const std::vector<int64_t> &sa,
             const std::vector<int64_t> &sb)
    {
        aclTensor *tA = mk_nd(a, sa), *tB = mk_nd(b, sb), *tO = mk_nd(o, sa);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMulGetWorkspaceSize(tA, tB, tO, &sz, &ex));
        ensureWs(sz);
        CHECK_ACL(aclnnMul(ws, sz, ex, stream));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tO);
    }

    void addsub(void *a, void *b, void *o, const std::vector<int64_t> &s, bool isSub)
    {
        aclTensor *tA = mk_nd(a, s), *tB = mk_nd(b, s), *tO = mk_nd(o, s);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        if (isSub) {
            CHECK_ACL(aclnnSubGetWorkspaceSize(tA, tB, one, tO, &sz, &ex));
            ensureWs(sz);
            CHECK_ACL(aclnnSub(ws, sz, ex, stream));
        } else {
            CHECK_ACL(aclnnAddGetWorkspaceSize(tA, tB, one, tO, &sz, &ex));
            ensureWs(sz);
            CHECK_ACL(aclnnAdd(ws, sz, ex, stream));
        }
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tO);
    }
};

static void compute_err(const std::vector<float> &ref, const std::vector<float> &got,
                        double &maxAbs, double &relErr)
{
    double maxRef = 0.0;
    maxAbs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        if (d > maxAbs) maxAbs = d;
        double a = std::abs(static_cast<double>(ref[i]));
        if (a > maxRef) maxRef = a;
    }
    relErr = (maxRef > 0.0) ? (maxAbs / maxRef) : 0.0;
}

int main(int argc, char **argv)
{
    // Default matches bench_c_super32.in nr3=120: M = 288 * 45 * 45 = 583200
    const int64_t M = (argc > 1) ? std::atoll(argv[1]) : 583200;
    const int64_t N = 120;
    const double SIGN = +1.0; // inverse FFT (+i*2pi*j*k/N)
    const int WARMUP = 5, ITERS = 20;

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    Ctx ctx;
    CHECK_ACL(aclrtCreateStream(&ctx.stream));
    CHECK_ACL(aclrtCreateEvent(&ctx.evS));
    CHECK_ACL(aclrtCreateEvent(&ctx.evE));
    float oneVal = 1.0f;
    ctx.one = aclCreateScalar(&oneVal, ACL_FLOAT);

    const size_t elems = static_cast<size_t>(M) * 2 * N;
    const size_t halfElems = static_cast<size_t>(M) * N;
    const size_t bytes = elems * sizeof(float);
    const size_t halfBytes = halfElems * sizeof(float);

    std::vector<float> hIn(elems);
    for (size_t i = 0; i < elems; ++i) {
        hIn[i] = static_cast<float>(std::sin(0.013 * (i % 997)) * 0.5);
    }

    void *dIn = nullptr, *dA = nullptr, *dB = nullptr, *dT1 = nullptr, *dT2 = nullptr;
    CHECK_ACL(aclrtMalloc(&dIn, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dA, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dB, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dT1, halfBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&dT2, halfBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(dIn, bytes, hIn.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- 1) Dense N=120 baseline ----
    auto wDense = build_w_blk(N, SIGN);
    void *dWDense = nullptr;
    CHECK_ACL(aclrtMalloc(&dWDense, wDense.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(dWDense, wDense.size() * sizeof(float), wDense.data(),
                          wDense.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));

    for (int i = 0; i < WARMUP; ++i) ctx.mm(dIn, dWDense, dA, M, 2 * N, 2 * N);
    CHECK_ACL(aclrtSynchronizeStream(ctx.stream));
    CHECK_ACL(aclrtRecordEvent(ctx.evS, ctx.stream));
    for (int i = 0; i < ITERS; ++i) ctx.mm(dIn, dWDense, dA, M, 2 * N, 2 * N);
    CHECK_ACL(aclrtRecordEvent(ctx.evE, ctx.stream));
    CHECK_ACL(aclrtSynchronizeEvent(ctx.evE));
    float denseMs = 0.0f;
    CHECK_ACL(aclrtEventElapsedTime(&denseMs, ctx.evS, ctx.evE));
    denseMs /= ITERS;

    std::vector<float> hRef(elems);
    CHECK_ACL(aclrtMemcpy(hRef.data(), bytes, dA, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // Quick row-0 CPU FP64 check against dense
    double maxCpu = 0.0;
    for (int64_t k = 0; k < N; ++k) {
        double sr = 0.0, si = 0.0;
        for (int64_t j = 0; j < N; ++j) {
            double xr = hIn[j], xi = hIn[N + j];
            double ang = SIGN * TWO_PI * j * k / N;
            double c = std::cos(ang), s = std::sin(ang);
            sr += xr * c - xi * s;
            si += xr * s + xi * c;
        }
        maxCpu = std::max(maxCpu, std::abs(sr - hRef[k]));
        maxCpu = std::max(maxCpu, std::abs(si - hRef[N + k]));
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "M=" << M << " N=" << N << " (iters=" << ITERS << ", row0 dense vs FP64 max_abs="
              << std::scientific << std::setprecision(2) << maxCpu << std::fixed << std::setprecision(4) << ")\n";
    std::cout << "-------------------------------------------------------------------\n";
    std::cout << "Method       | dev_ms  | speedup | max_abs_err | rel_err   | GFLOP\n";
    std::cout << "-------------------------------------------------------------------\n";
    double denseGflop = 8.0 * M * N * N / 1e9;
    std::cout << "dense  120   | " << std::setw(7) << denseMs << " |  1.00x  |   (ref)     |   (ref)   | "
              << std::setw(5) << denseGflop << "\n";

    // ---- 2) 2D Cooley-Tukey factor sweep ----
    std::pair<int64_t, int64_t> factors[] = {{12, 10}, {15, 8}, {20, 6}};
    for (auto [n1, n2] : factors) {
        auto w1 = build_w_blk(n1, SIGN);
        auto w2 = build_w_blk(n2, SIGN);
        std::vector<float> twRe, twIm;
        build_tw_factor(n1, n2, SIGN, twRe, twIm);

        void *dW1 = nullptr, *dW2 = nullptr, *dTwRe = nullptr, *dTwIm = nullptr;
        CHECK_ACL(aclrtMalloc(&dW1, w1.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dW2, w2.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dTwRe, twRe.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dTwIm, twIm.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(dW1, w1.size() * sizeof(float), w1.data(), w1.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dW2, w2.size() * sizeof(float), w2.data(), w2.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dTwRe, twRe.size() * sizeof(float), twRe.data(), twRe.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dTwIm, twIm.size() * sizeof(float), twIm.data(), twIm.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));

        auto run_ct = [&]() {
            // [M, 2, n1, n2] -> [M, n2, 2, n1]
            ctx.perm(dIn, dA, {M, 2, n1, n2}, {0, 3, 1, 2});
            // Step 1: [M*n2, 2*n1] @ W_blk(n1) -> [M, n2, 2, n1]
            ctx.mm(dA, dW1, dB, M * n2, 2 * n1, 2 * n1);
            // Split real/imag: [M, n2, 2, n1] -> [2, M, n2, n1]
            ctx.perm(dB, dA, {M, n2, 2, n1}, {2, 0, 1, 3});
            char *pA = static_cast<char *>(dA);
            char *pB = static_cast<char *>(dB);
            void *xRe = pA, *xIm = pA + halfBytes;
            void *yRe = pB, *yIm = pB + halfBytes;
            // Step 2: complex twiddle multiply
            ctx.mul(xRe, dTwRe, dT1, {M, n2, n1}, {1, n2, n1});
            ctx.mul(xIm, dTwIm, dT2, {M, n2, n1}, {1, n2, n1});
            ctx.addsub(dT1, dT2, yRe, {M, n2, n1}, true);
            ctx.mul(xRe, dTwIm, dT1, {M, n2, n1}, {1, n2, n1});
            ctx.mul(xIm, dTwRe, dT2, {M, n2, n1}, {1, n2, n1});
            ctx.addsub(dT1, dT2, yIm, {M, n2, n1}, false);
            // Merge & transpose for Step 3: [2, M, n2, n1] -> [M, n1, 2, n2]
            ctx.perm(dB, dA, {2, M, n2, n1}, {1, 3, 0, 2});
            // Step 3: [M*n1, 2*n2] @ W_blk(n2) -> [M, k1, 2, k2]
            ctx.mm(dA, dW2, dB, M * n1, 2 * n2, 2 * n2);
            // Natural output order: [M, k1, 2, k2] -> [M, 2, k2, k1] == [M, 2, N]
            ctx.perm(dB, dA, {M, n1, 2, n2}, {0, 2, 3, 1});
        };

        for (int i = 0; i < WARMUP; ++i) run_ct();
        CHECK_ACL(aclrtSynchronizeStream(ctx.stream));
        CHECK_ACL(aclrtRecordEvent(ctx.evS, ctx.stream));
        for (int i = 0; i < ITERS; ++i) run_ct();
        CHECK_ACL(aclrtRecordEvent(ctx.evE, ctx.stream));
        CHECK_ACL(aclrtSynchronizeEvent(ctx.evE));
        float ctMs = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&ctMs, ctx.evS, ctx.evE));
        ctMs /= ITERS;

        std::vector<float> hGot(elems);
        CHECK_ACL(aclrtMemcpy(hGot.data(), bytes, dA, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
        double maxAbs = 0.0, relErr = 0.0;
        compute_err(hRef, hGot, maxAbs, relErr);
        double ctGflop = 8.0 * M * (n1 + n2) * N / 1e9;

        std::cout << "CT " << std::setw(2) << n1 << "x" << std::setw(2) << n2 << "     | "
                  << std::setw(7) << ctMs << " | "
                  << std::setw(5) << (denseMs / ctMs) << "x  | "
                  << std::scientific << std::setprecision(2) << std::setw(11) << maxAbs << " | "
                  << std::setw(9) << relErr << " | "
                  << std::fixed << std::setprecision(2) << std::setw(5) << ctGflop << "\n";
        std::cout << std::fixed << std::setprecision(4);

        aclrtFree(dW1); aclrtFree(dW2); aclrtFree(dTwRe); aclrtFree(dTwIm);
    }

    std::cout << "-------------------------------------------------------------------\n";
    aclrtFree(dWDense); aclrtFree(dIn); aclrtFree(dA); aclrtFree(dB); aclrtFree(dT1); aclrtFree(dT2);
    if (ctx.ws) aclrtFree(ctx.ws);
    aclDestroyScalar(ctx.one);
    aclrtDestroyEvent(ctx.evS); aclrtDestroyEvent(ctx.evE);
    aclrtDestroyStream(ctx.stream);
    aclFinalize();
    return 0;
}
