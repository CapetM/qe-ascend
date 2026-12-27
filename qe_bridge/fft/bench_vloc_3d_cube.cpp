#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_mm.h"
#include "aclnnop/aclnn_permute.h"
#include "aclnnop/aclnn_sub.h"

constexpr double TWO_PI = 6.283185307179586476925286766559;

#define ACL_CHECK(call)                                                      \
    do {                                                                     \
        aclError _rc = (call);                                               \
        if (_rc != ACL_SUCCESS) {                                            \
            std::cerr << "[ACL Error] " << #call << " rc=" << _rc << "\n";   \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

struct OpBuf {
    void *ws = nullptr;
    size_t cap = 0;
    void ensure(size_t need)
    {
        if (need <= cap) return;
        if (ws) aclrtFree(ws);
        ACL_CHECK(aclrtMalloc(&ws, need, ACL_MEM_MALLOC_HUGE_FIRST));
        cap = need;
    }
    ~OpBuf() { if (ws) aclrtFree(ws); }
};

static aclTensor *mk2d(void *p, int64_t r, int64_t c)
{
    int64_t shape[2] = {r, c};
    int64_t stride[2] = {c, 1};
    return aclCreateTensor(shape, 2, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 2, p);
}

static aclTensor *mk4d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3)
{
    int64_t shape[4] = {d0, d1, d2, d3};
    int64_t stride[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return aclCreateTensor(shape, 4, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 4, p);
}

static void build_twiddle(int64_t n, double sign, double scale,
                          std::vector<float> &wRe, std::vector<float> &wIm)
{
    wRe.resize(n * n);
    wIm.resize(n * n);
    for (int64_t k = 0; k < n; ++k) {
        for (int64_t j = 0; j < n; ++j) {
            double ang = sign * TWO_PI * k * j / n;
            wRe[k * n + j] = static_cast<float>(std::cos(ang) * scale);
            wIm[k * n + j] = static_cast<float>(std::sin(ang) * scale);
        }
    }
}

static void run_mm(void *a, void *b, void *c, int64_t M, int64_t K, int64_t N,
                   OpBuf &ws, aclrtStream s)
{
    aclTensor *tA = mk2d(a, M, K), *tB = mk2d(b, K, N), *tC = mk2d(c, M, N);
    uint64_t sz = 0;
    aclOpExecutor *ex = nullptr;
    ACL_CHECK(aclnnMmGetWorkspaceSize(tA, tB, tC, 0, &sz, &ex));
    ws.ensure(sz);
    ACL_CHECK(aclnnMm(ws.ws, sz, ex, s));
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
}

static void run_sub(void *a, void *b, void *out, int64_t M, int64_t N,
                    aclScalar *one, OpBuf &ws, aclrtStream s)
{
    aclTensor *tA = mk2d(a, M, N), *tB = mk2d(b, M, N), *tO = mk2d(out, M, N);
    uint64_t sz = 0;
    aclOpExecutor *ex = nullptr;
    ACL_CHECK(aclnnSubGetWorkspaceSize(tA, tB, one, tO, &sz, &ex));
    ws.ensure(sz);
    ACL_CHECK(aclnnSub(ws.ws, sz, ex, s));
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tO);
}

static void run_add(void *a, void *b, void *out, int64_t M, int64_t N,
                    aclScalar *one, OpBuf &ws, aclrtStream s)
{
    aclTensor *tA = mk2d(a, M, N), *tB = mk2d(b, M, N), *tO = mk2d(out, M, N);
    uint64_t sz = 0;
    aclOpExecutor *ex = nullptr;
    ACL_CHECK(aclnnAddGetWorkspaceSize(tA, tB, one, tO, &sz, &ex));
    ws.ensure(sz);
    ACL_CHECK(aclnnAdd(ws.ws, sz, ex, s));
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tO);
}

static void run_dft_axis(void *xRe, void *xIm, void *wRe, void *wIm,
                         void *t1, void *t2, void *yRe, void *yIm,
                         int64_t M, int64_t N, aclScalar *one, OpBuf &ws, aclrtStream s)
{
    run_mm(xRe, wRe, t1, M, N, N, ws, s);
    run_mm(xIm, wIm, t2, M, N, N, ws, s);
    run_sub(t1, t2, yRe, M, N, one, ws, s);

    run_mm(xRe, wIm, t1, M, N, N, ws, s);
    run_mm(xIm, wRe, t2, M, N, N, ws, s);
    run_add(t1, t2, yIm, M, N, one, ws, s);
}

static void run_perm(void *src, void *dst,
                     int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                     int64_t p0, int64_t p1, int64_t p2, int64_t p3,
                     OpBuf &ws, aclrtStream s)
{
    int64_t inS[4] = {s0, s1, s2, s3};
    int64_t perms[4] = {p0, p1, p2, p3};
    aclTensor *tIn = mk4d(src, s0, s1, s2, s3);
    aclTensor *tOut = mk4d(dst, inS[p0], inS[p1], inS[p2], inS[p3]);
    aclIntArray *arr = aclCreateIntArray(perms, 4);
    uint64_t sz = 0;
    aclOpExecutor *ex = nullptr;
    ACL_CHECK(aclnnPermuteGetWorkspaceSize(tIn, arr, tOut, &sz, &ex));
    ws.ensure(sz);
    ACL_CHECK(aclnnPermute(ws.ws, sz, ex, s));
    aclDestroyIntArray(arr); aclDestroyTensor(tIn); aclDestroyTensor(tOut);
}

static void run_mul_v(void *xRe, void *xIm, void *v, void *yRe, void *yIm,
                      int64_t B, int64_t d1, int64_t d2, int64_t d3,
                      OpBuf &ws, aclrtStream s)
{
    aclTensor *tXr = mk4d(xRe, B, d1, d2, d3);
    aclTensor *tXi = mk4d(xIm, B, d1, d2, d3);
    aclTensor *tV = mk4d(v, 1, d1, d2, d3);
    aclTensor *tYr = mk4d(yRe, B, d1, d2, d3);
    aclTensor *tYi = mk4d(yIm, B, d1, d2, d3);
    uint64_t sz = 0; aclOpExecutor *ex = nullptr;
    ACL_CHECK(aclnnMulGetWorkspaceSize(tXr, tV, tYr, &sz, &ex));
    ws.ensure(sz);
    ACL_CHECK(aclnnMul(ws.ws, sz, ex, s));
    ACL_CHECK(aclnnMulGetWorkspaceSize(tXi, tV, tYi, &sz, &ex));
    ws.ensure(sz);
    ACL_CHECK(aclnnMul(ws.ws, sz, ex, s));
    aclDestroyTensor(tXr); aclDestroyTensor(tXi); aclDestroyTensor(tV);
    aclDestroyTensor(tYr); aclDestroyTensor(tYi);
}

static void ref_dft1d(std::vector<double> &re, std::vector<double> &im,
                      int64_t n, int64_t batch, double sign, double scale)
{
    std::vector<double> oRe(n), oIm(n);
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t j = 0; j < n; ++j) {
            double sr = 0.0, si = 0.0;
            for (int64_t k = 0; k < n; ++k) {
                double ang = sign * TWO_PI * k * j / n;
                double c = std::cos(ang), s = std::sin(ang);
                double ar = re[b * n + k], ai = im[b * n + k];
                sr += ar * c - ai * s;
                si += ar * s + ai * c;
            }
            oRe[j] = sr * scale;
            oIm[j] = si * scale;
        }
        for (int64_t j = 0; j < n; ++j) {
            re[b * n + j] = oRe[j];
            im[b * n + j] = oIm[j];
        }
    }
}

int main()
{
    const int64_t B = 12, N1 = 24, N2 = 24, N3 = 60;
    const int64_t N3D = N1 * N2 * N3;
    const size_t totalElems = B * N3D;
    const size_t bytes = totalElems * sizeof(float);
    const size_t vBytes = N3D * sizeof(float);

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    aclrtEvent ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    ACL_CHECK(aclrtCreateEvent(&ev0));
    ACL_CHECK(aclrtCreateEvent(&ev1));
    ACL_CHECK(aclrtCreateEvent(&ev2));
    ACL_CHECK(aclrtCreateEvent(&ev3));

    float oneVal = 1.0f;
    aclScalar *one = aclCreateScalar(&oneVal, ACL_FLOAT);

    // Pinned host buffers
    float *hInRe = nullptr, *hInIm = nullptr, *hOutRe = nullptr, *hOutIm = nullptr, *hV = nullptr;
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&hInRe), bytes));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&hInIm), bytes));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&hOutRe), bytes));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&hOutIm), bytes));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(&hV), vBytes));

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < totalElems; ++i) {
        hInRe[i] = dist(rng);
        hInIm[i] = dist(rng);
    }
    // Non-trivial smooth potential stored in [N3, N2, N1] order (matches post-permute layout)
    for (int64_t z = 0; z < N3; ++z)
        for (int64_t y = 0; y < N2; ++y)
            for (int64_t x = 0; x < N1; ++x)
                hV[(z * N2 + y) * N1 + x] = 0.25f + 0.5f * std::sin(TWO_PI * x / N1) * std::cos(TWO_PI * z / N3);

    void *dARe, *dAIm, *dBRe, *dBIm, *dT1, *dT2, *dV;
    ACL_CHECK(aclrtMalloc(&dARe, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dAIm, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBRe, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBIm, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dT1, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dT2, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dV, vBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(dV, vBytes, hV, vBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    auto upload_w = [&](int64_t n, double sign, double scale, void *&dr, void *&di) {
        std::vector<float> wr, wi;
        build_twiddle(n, sign, scale, wr, wi);
        size_t wb = wr.size() * sizeof(float);
        ACL_CHECK(aclrtMalloc(&dr, wb, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMalloc(&di, wb, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpy(dr, wb, wr.data(), wb, ACL_MEMCPY_HOST_TO_DEVICE));
        ACL_CHECK(aclrtMemcpy(di, wb, wi.data(), wb, ACL_MEMCPY_HOST_TO_DEVICE));
    };
    void *wZir, *wZii, *wYir, *wYii, *wXir, *wXii;
    void *wZfr, *wZfi, *wYfr, *wYfi, *wXfr, *wXfi;
    upload_w(N3, +1.0, 1.0, wZir, wZii);
    upload_w(N2, +1.0, 1.0, wYir, wYii);
    upload_w(N1, +1.0, 1.0, wXir, wXii);
    upload_w(N1, -1.0, 1.0 / N1, wXfr, wXfi);
    upload_w(N2, -1.0, 1.0 / N2, wYfr, wYfi);
    upload_w(N3, -1.0, 1.0 / N3, wZfr, wZfi);

    OpBuf ws;
    auto run_vloc_3d = [&]() {
        // invFFT_z: [B, N1, N2, N3]
        run_dft_axis(dARe, dAIm, wZir, wZii, dT1, dT2, dBRe, dBIm, B * N1 * N2, N3, one, ws, stream);
        // -> [B, N1, N3, N2]
        run_perm(dBRe, dARe, B, N1, N2, N3, 0, 1, 3, 2, ws, stream);
        run_perm(dBIm, dAIm, B, N1, N2, N3, 0, 1, 3, 2, ws, stream);
        // invFFT_y: [B, N1, N3, N2]
        run_dft_axis(dARe, dAIm, wYir, wYii, dT1, dT2, dBRe, dBIm, B * N1 * N3, N2, one, ws, stream);
        // -> [B, N3, N1, N2] -> [B, N3, N2, N1]
        run_perm(dBRe, dARe, B, N1, N3, N2, 0, 2, 3, 1, ws, stream);
        run_perm(dBIm, dAIm, B, N1, N3, N2, 0, 2, 3, 1, ws, stream);
        // invFFT_x: [B, N3, N2, N1]
        run_dft_axis(dARe, dAIm, wXir, wXii, dT1, dT2, dBRe, dBIm, B * N3 * N2, N1, one, ws, stream);
        // Multiply by real potential V (layout [1, N3, N2, N1])
        run_mul_v(dBRe, dBIm, dV, dARe, dAIm, B, N3, N2, N1, ws, stream);
        // fwFFT_x: [B, N3, N2, N1]
        run_dft_axis(dARe, dAIm, wXfr, wXfi, dT1, dT2, dBRe, dBIm, B * N3 * N2, N1, one, ws, stream);
        // -> [B, N1, N3, N2]
        run_perm(dBRe, dARe, B, N3, N2, N1, 0, 3, 1, 2, ws, stream);
        run_perm(dBIm, dAIm, B, N3, N2, N1, 0, 3, 1, 2, ws, stream);
        // fwFFT_y: [B, N1, N3, N2]
        run_dft_axis(dARe, dAIm, wYfr, wYfi, dT1, dT2, dBRe, dBIm, B * N1 * N3, N2, one, ws, stream);
        // -> [B, N1, N2, N3]
        run_perm(dBRe, dARe, B, N1, N3, N2, 0, 1, 3, 2, ws, stream);
        run_perm(dBIm, dAIm, B, N1, N3, N2, 0, 1, 3, 2, ws, stream);
        // fwFFT_z: [B, N1, N2, N3]
        run_dft_axis(dARe, dAIm, wZfr, wZfi, dT1, dT2, dBRe, dBIm, B * N1 * N2, N3, one, ws, stream);
    };

    // Warmup
    for (int i = 0; i < 3; ++i) {
        ACL_CHECK(aclrtMemcpyAsync(dARe, bytes, hInRe, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(dAIm, bytes, hInIm, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        run_vloc_3d();
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    const int reps = 10;
    float sumH2D = 0, sumDev = 0, sumD2H = 0;
    for (int i = 0; i < reps; ++i) {
        ACL_CHECK(aclrtRecordEvent(ev0, stream));
        ACL_CHECK(aclrtMemcpyAsync(dARe, bytes, hInRe, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtMemcpyAsync(dAIm, bytes, hInIm, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream));
        ACL_CHECK(aclrtRecordEvent(ev1, stream));
        run_vloc_3d();
        ACL_CHECK(aclrtRecordEvent(ev2, stream));
        ACL_CHECK(aclrtMemcpyAsync(hOutRe, bytes, dBRe, bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL_CHECK(aclrtMemcpyAsync(hOutIm, bytes, dBIm, bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream));
        ACL_CHECK(aclrtRecordEvent(ev3, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        float a = 0, b = 0, c = 0;
        ACL_CHECK(aclrtEventElapsedTime(&a, ev0, ev1));
        ACL_CHECK(aclrtEventElapsedTime(&b, ev1, ev2));
        ACL_CHECK(aclrtEventElapsedTime(&c, ev2, ev3));
        sumH2D += a; sumDev += b; sumD2H += c;
    }

    // Verify band 0 completely against FP64 reference!
    std::vector<double> rRe(N3D), rIm(N3D);
    for (int64_t i = 0; i < N3D; ++i) { rRe[i] = hInRe[i]; rIm[i] = hInIm[i]; }
    ref_dft1d(rRe, rIm, N3, N1 * N2, +1.0, 1.0);
    auto perm_cpu = [&](std::vector<double> &src, int64_t s0, int64_t s1, int64_t s2, int64_t p0, int64_t p1, int64_t p2) {
        int64_t inS[3] = {s0, s1, s2};
        int64_t oS[3] = {inS[p0], inS[p1], inS[p2]};
        std::vector<double> dst(N3D);
        for (int64_t i0 = 0; i0 < s0; ++i0)
            for (int64_t i1 = 0; i1 < s1; ++i1)
                for (int64_t i2 = 0; i2 < s2; ++i2) {
                    int64_t idx[3] = {i0, i1, i2};
                    dst[(idx[p0] * oS[1] + idx[p1]) * oS[2] + idx[p2]] = src[(i0 * s1 + i1) * s2 + i2];
                }
        src.swap(dst);
    };
    perm_cpu(rRe, N1, N2, N3, 0, 2, 1); perm_cpu(rIm, N1, N2, N3, 0, 2, 1);
    ref_dft1d(rRe, rIm, N2, N1 * N3, +1.0, 1.0);
    perm_cpu(rRe, N1, N3, N2, 1, 2, 0); perm_cpu(rIm, N1, N3, N2, 1, 2, 0);
    ref_dft1d(rRe, rIm, N1, N3 * N2, +1.0, 1.0);
    // Multiply potential using exact matching index [z, y, x]
    for (int64_t z = 0; z < N3; ++z)
        for (int64_t y = 0; y < N2; ++y)
            for (int64_t x = 0; x < N1; ++x) {
                int64_t i = (z * N2 + y) * N1 + x;
                double vv = 0.25 + 0.5 * std::sin(TWO_PI * x / N1) * std::cos(TWO_PI * z / N3);
                rRe[i] *= vv; rIm[i] *= vv;
            }
    ref_dft1d(rRe, rIm, N1, N3 * N2, -1.0, 1.0 / N1);
    perm_cpu(rRe, N3, N2, N1, 2, 0, 1); perm_cpu(rIm, N3, N2, N1, 2, 0, 1);
    ref_dft1d(rRe, rIm, N2, N1 * N3, -1.0, 1.0 / N2);
    perm_cpu(rRe, N1, N3, N2, 0, 2, 1); perm_cpu(rIm, N1, N3, N2, 0, 2, 1);
    ref_dft1d(rRe, rIm, N3, N1 * N2, -1.0, 1.0 / N3);

    double maxErr = 0.0, maxRef = 0.0;
    for (int64_t i = 0; i < N3D; ++i) {
        maxErr = std::max(maxErr, std::abs(hOutRe[i] - rRe[i]));
        maxErr = std::max(maxErr, std::abs(hOutIm[i] - rIm[i]));
        maxRef = std::max(maxRef, std::max(std::abs(rRe[i]), std::abs(rIm[i])));
    }

    float aH2D = sumH2D / reps, aDev = sumDev / reps, aD2H = sumD2H / reps;
    std::cout << "=== Full 12-Band 3D vloc_psi (invFFT3D -> *V -> fwFFT3D) on Ascend 910C ===" << std::endl;
    std::cout << std::fixed << std::setprecision(3)
              << "H2D (3.32 MB):     " << aH2D << " ms\n"
              << "Device 3D vloc:    " << aDev << " ms  (" << (aDev / B) << " ms/band)\n"
              << "D2H (3.32 MB):     " << aD2H << " ms\n"
              << "Total end-to-end:  " << (aH2D + aDev + aD2H) << " ms  (vs 16-core CPU vloc_psi = 1.390 ms/call)\n"
              << std::scientific << std::setprecision(2)
              << "Band 0 max_abs_err=" << maxErr << "  rel_err=" << (maxErr / maxRef) << std::endl;

    aclDestroyScalar(one);
    aclrtFreeHost(hInRe); aclrtFreeHost(hInIm); aclrtFreeHost(hOutRe); aclrtFreeHost(hOutIm); aclrtFreeHost(hV);
    aclrtFree(dARe); aclrtFree(dAIm); aclrtFree(dBRe); aclrtFree(dBIm); aclrtFree(dT1); aclrtFree(dT2); aclrtFree(dV);
    aclrtFree(wZir); aclrtFree(wZii); aclrtFree(wYir); aclrtFree(wYii); aclrtFree(wXir); aclrtFree(wXii);
    aclrtFree(wZfr); aclrtFree(wZfi); aclrtFree(wYfr); aclrtFree(wYfi); aclrtFree(wXfr); aclrtFree(wXfi);
    aclrtDestroyEvent(ev0); aclrtDestroyEvent(ev1); aclrtDestroyEvent(ev2); aclrtDestroyEvent(ev3);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
