#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_mm.h"
#include "aclnnop/aclnn_permute.h"
#include "aclnnop/aclnn_sub.h"

constexpr double TWO_PI = 6.283185307179586476925286766559;

#define CHECK_ACL(call)                                                      \
    do {                                                                     \
        aclError _rc = (call);                                               \
        if (_rc != ACL_SUCCESS) {                                            \
            std::cerr << "[QECANN-VLOC] " << #call << " rc=" << _rc << "\n"; \
            return static_cast<int>(_rc);                                    \
        }                                                                    \
    } while (0)

namespace {

inline aclTensor *mk2d(void *p, int64_t r, int64_t c)
{
    int64_t shape[2] = {r, c};
    int64_t stride[2] = {c, 1};
    return aclCreateTensor(shape, 2, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 2, p);
}

inline aclTensor *mk4d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3)
{
    int64_t shape[4] = {d0, d1, d2, d3};
    int64_t stride[4] = {d1 * d2 * d3, d2 * d3, d3, 1};
    return aclCreateTensor(shape, 4, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 4, p);
}

inline aclTensor *mk5d(void *p, int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4)
{
    int64_t shape[5] = {d0, d1, d2, d3, d4};
    int64_t stride[5] = {d1 * d2 * d3 * d4, d2 * d3 * d4, d3 * d4, d4, 1};
    return aclCreateTensor(shape, 5, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 5, p);
}

void build_twiddle(int64_t n, double sign, double scale,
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

// Block matrix W_blk = [[W_re, W_im], [-W_im, W_re]] of shape [2n, 2n]
// so [X_re, X_im] @ W_blk = [X_re*W_re - X_im*W_im, X_re*W_im + X_im*W_re].
void build_twiddle_blk(int64_t n, double sign, double scale, std::vector<float> &wBlk)
{
    std::vector<float> wr, wi;
    build_twiddle(n, sign, scale, wr, wi);
    int64_t n2 = 2 * n;
    wBlk.resize(static_cast<size_t>(n2 * n2));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            float re = wr[r * n + c];
            float im = wi[r * n + c];
            wBlk[r * n2 + c] = re;
            wBlk[r * n2 + (n + c)] = im;
            wBlk[(n + r) * n2 + c] = -im;
            wBlk[(n + r) * n2 + (n + c)] = re;
        }
    }
}

struct VlocState {
    std::mutex mu;
    bool initialized = false;
    int devId = 0;
    uint64_t calls = 0;
    uint64_t steadyCalls = 0;
    uint64_t vCacheHits = 0;
    bool vValid = false;
    size_t vCacheN = 0;
    float totalDevMs = 0.0f;
    double steadyDevMs = 0.0;
    double steadyCopyMs = 0.0;
    double steadyAclMs = 0.0;
    double steadyTotMs = 0.0;

    aclrtStream stream = nullptr;
    aclrtEvent evS = nullptr, evE = nullptr;
    aclScalar *one = nullptr;

    void *ws = nullptr;
    size_t wsCap = 0;

    // Cached FFT dims (C row-major [D1, D2, D3] = Fortran [nr3, nr2, nr1])
    int64_t cD1 = 0, cD2 = 0, cD3 = 0;
    void *w1ir = nullptr, *w1ii = nullptr, *w1fr = nullptr, *w1fi = nullptr;
    void *w2ir = nullptr, *w2ii = nullptr, *w2fr = nullptr, *w2fi = nullptr;
    void *w3ir = nullptr, *w3ii = nullptr, *w3fr = nullptr, *w3fi = nullptr;
    void *w1ib = nullptr, *w1fb = nullptr;
    void *w2ib = nullptr, *w2fb = nullptr;
    void *w3ib = nullptr, *w3fb = nullptr;

    // Cached batch/grid buffers
    size_t capElems = 0;
    size_t capBlk = 0;
    size_t capV = 0;
    float *hInRe = nullptr, *hInIm = nullptr, *hOutRe = nullptr, *hOutIm = nullptr, *hV = nullptr;
    float *hBlkIn = nullptr, *hBlkOut = nullptr;
    void *dARe = nullptr, *dAIm = nullptr, *dBRe = nullptr, *dBIm = nullptr;
    void *dBlkA = nullptr, *dBlkB = nullptr;
    void *dT1 = nullptr, *dT2 = nullptr;
    void *dVraw = nullptr, *dVperm = nullptr;

    int ensureWs(size_t need)
    {
        if (need <= wsCap) return 0;
        if (ws) aclrtFree(ws);
        CHECK_ACL(aclrtMalloc(&ws, need, ACL_MEM_MALLOC_HUGE_FIRST));
        wsCap = need;
        return 0;
    }

    int init()
    {
        if (initialized) return 0;
        aclError rc = aclInit(nullptr);
        if (rc != ACL_SUCCESS && rc != 100002) {
            std::cerr << "[QECANN-VLOC] aclInit rc=" << rc << "\n";
            return static_cast<int>(rc);
        }
        uint32_t devCount = 1;
        if (aclrtGetDeviceCount(&devCount) != ACL_SUCCESS || devCount == 0) devCount = 1;
        const char *lrankEnv = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
        int lrank = lrankEnv ? std::atoi(lrankEnv) : 0;
        devId = lrank % static_cast<int>(devCount);
        CHECK_ACL(aclrtSetDevice(devId));
        CHECK_ACL(aclrtCreateStream(&stream));
        CHECK_ACL(aclrtCreateEvent(&evS));
        CHECK_ACL(aclrtCreateEvent(&evE));
        float oneVal = 1.0f;
        one = aclCreateScalar(&oneVal, ACL_FLOAT);
        initialized = true;
        return 0;
    }

    void freeTwiddles()
    {
        auto f = [](void *&p) { if (p) { aclrtFree(p); p = nullptr; } };
        f(w1ir); f(w1ii); f(w1fr); f(w1fi);
        f(w2ir); f(w2ii); f(w2fr); f(w2fi);
        f(w3ir); f(w3ii); f(w3fr); f(w3fi);
        f(w1ib); f(w1fb); f(w2ib); f(w2fb); f(w3ib); f(w3fb);
        cD1 = cD2 = cD3 = 0;
    }

    int uploadTw(int64_t n, double sign, double scale, void *&dr, void *&di)
    {
        std::vector<float> wr, wi;
        build_twiddle(n, sign, scale, wr, wi);
        size_t wb = wr.size() * sizeof(float);
        CHECK_ACL(aclrtMalloc(&dr, wb, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&di, wb, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(dr, wb, wr.data(), wb, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(di, wb, wi.data(), wb, ACL_MEMCPY_HOST_TO_DEVICE));
        return 0;
    }

    int uploadTwBlk(int64_t n, double sign, double scale, void *&db)
    {
        std::vector<float> wb;
        build_twiddle_blk(n, sign, scale, wb);
        size_t bytes = wb.size() * sizeof(float);
        CHECK_ACL(aclrtMalloc(&db, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(db, bytes, wb.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        return 0;
    }

    int ensureDims(int64_t d1, int64_t d2, int64_t d3)
    {
        if (d1 == cD1 && d2 == cD2 && d3 == cD3) return 0;
        freeTwiddles();
        if (uploadTw(d1, +1.0, 1.0, w1ir, w1ii) ||
            uploadTw(d1, -1.0, 1.0 / d1, w1fr, w1fi) ||
            uploadTw(d2, +1.0, 1.0, w2ir, w2ii) ||
            uploadTw(d2, -1.0, 1.0 / d2, w2fr, w2fi) ||
            uploadTw(d3, +1.0, 1.0, w3ir, w3ii) ||
            uploadTw(d3, -1.0, 1.0 / d3, w3fr, w3fi) ||
            uploadTwBlk(d1, +1.0, 1.0, w1ib) ||
            uploadTwBlk(d1, -1.0, 1.0 / d1, w1fb) ||
            uploadTwBlk(d2, +1.0, 1.0, w2ib) ||
            uploadTwBlk(d2, -1.0, 1.0 / d2, w2fb) ||
            uploadTwBlk(d3, +1.0, 1.0, w3ib) ||
            uploadTwBlk(d3, -1.0, 1.0 / d3, w3fb)) {
            freeTwiddles();
            return -2;
        }
        cD1 = d1; cD2 = d2; cD3 = d3;
        return 0;
    }

    int ensureBufs(size_t needElems, size_t needV)
    {
        if (needElems > capElems) {
            auto fh = [](float *&p) { if (p) { aclrtFreeHost(p); p = nullptr; } };
            auto fd = [](void *&p) { if (p) { aclrtFree(p); p = nullptr; } };
            fh(hInRe); fh(hInIm); fh(hOutRe); fh(hOutIm);
            fd(dARe); fd(dAIm); fd(dBRe); fd(dBIm); fd(dT1); fd(dT2);
            size_t b = needElems * sizeof(float);
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hInRe), b));
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hInIm), b));
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hOutRe), b));
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hOutIm), b));
            CHECK_ACL(aclrtMalloc(&dARe, b, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dAIm, b, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dBRe, b, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dBIm, b, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dT1, b, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dT2, b, ACL_MEM_MALLOC_HUGE_FIRST));
            capElems = needElems;
        }
        if (needV > capV) {
            if (hV) aclrtFreeHost(hV);
            if (dVraw) aclrtFree(dVraw);
            if (dVperm) aclrtFree(dVperm);
            size_t vb = needV * sizeof(float);
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hV), vb));
            CHECK_ACL(aclrtMalloc(&dVraw, vb, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dVperm, vb, ACL_MEM_MALLOC_HUGE_FIRST));
            capV = needV;
            vValid = false;
        }
        return 0;
    }

    int mm(void *a, void *b, void *c, int64_t M, int64_t K, int64_t N)
    {
        aclTensor *tA = mk2d(a, M, K), *tB = mk2d(b, K, N), *tC = mk2d(c, M, N);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMmGetWorkspaceSize(tA, tB, tC, 0, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnMm(ws, sz, ex, stream));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        return 0;
    }

    int sub(void *a, void *b, void *o, int64_t M, int64_t N)
    {
        aclTensor *tA = mk2d(a, M, N), *tB = mk2d(b, M, N), *tO = mk2d(o, M, N);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnSubGetWorkspaceSize(tA, tB, one, tO, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnSub(ws, sz, ex, stream));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tO);
        return 0;
    }

    int add(void *a, void *b, void *o, int64_t M, int64_t N)
    {
        aclTensor *tA = mk2d(a, M, N), *tB = mk2d(b, M, N), *tO = mk2d(o, M, N);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnAddGetWorkspaceSize(tA, tB, one, tO, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnAdd(ws, sz, ex, stream));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tO);
        return 0;
    }

    int dftAxis(void *xRe, void *xIm, void *wRe, void *wIm, void *yRe, void *yIm, int64_t M, int64_t N)
    {
        if (mm(xRe, wRe, dT1, M, N, N) || mm(xIm, wIm, dT2, M, N, N) || sub(dT1, dT2, yRe, M, N)) return -4;
        if (mm(xRe, wIm, dT1, M, N, N) || mm(xIm, wRe, dT2, M, N, N) || add(dT1, dT2, yIm, M, N)) return -4;
        return 0;
    }

    int perm(void *src, void *dst,
             int64_t s0, int64_t s1, int64_t s2, int64_t s3,
             int64_t p0, int64_t p1, int64_t p2, int64_t p3)
    {
        int64_t inS[4] = {s0, s1, s2, s3};
        int64_t perms[4] = {p0, p1, p2, p3};
        aclTensor *tIn = mk4d(src, s0, s1, s2, s3);
        aclTensor *tOut = mk4d(dst, inS[p0], inS[p1], inS[p2], inS[p3]);
        aclIntArray *arr = aclCreateIntArray(perms, 4);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnPermuteGetWorkspaceSize(tIn, arr, tOut, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnPermute(ws, sz, ex, stream));
        aclDestroyIntArray(arr); aclDestroyTensor(tIn); aclDestroyTensor(tOut);
        return 0;
    }

    int mulV(void *xRe, void *xIm, void *v, void *yRe, void *yIm,
             int64_t B, int64_t d1, int64_t d2, int64_t d3)
    {
        aclTensor *tXr = mk4d(xRe, B, d1, d2, d3);
        aclTensor *tXi = mk4d(xIm, B, d1, d2, d3);
        aclTensor *tV = mk4d(v, 1, d1, d2, d3);
        aclTensor *tYr = mk4d(yRe, B, d1, d2, d3);
        aclTensor *tYi = mk4d(yIm, B, d1, d2, d3);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMulGetWorkspaceSize(tXr, tV, tYr, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnMul(ws, sz, ex, stream));
        CHECK_ACL(aclnnMulGetWorkspaceSize(tXi, tV, tYi, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnMul(ws, sz, ex, stream));
        aclDestroyTensor(tXr); aclDestroyTensor(tXi); aclDestroyTensor(tV);
        aclDestroyTensor(tYr); aclDestroyTensor(tYi);
        return 0;
    }

    int ensureBlkBufs(size_t needBlkElems, size_t needV)
    {
        if (needBlkElems > capBlk) {
            auto fh = [](float *&p) { if (p) { aclrtFreeHost(p); p = nullptr; } };
            auto fd = [](void *&p) { if (p) { aclrtFree(p); p = nullptr; } };
            fh(hBlkIn); fh(hBlkOut);
            fd(dBlkA); fd(dBlkB);
            size_t b = needBlkElems * sizeof(float);
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hBlkIn), b));
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hBlkOut), b));
            CHECK_ACL(aclrtMalloc(&dBlkA, b, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dBlkB, b, ACL_MEM_MALLOC_HUGE_FIRST));
            capBlk = needBlkElems;
        }
        if (needV > capV) {
            if (hV) aclrtFreeHost(hV);
            if (dVraw) aclrtFree(dVraw);
            if (dVperm) aclrtFree(dVperm);
            size_t vb = needV * sizeof(float);
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hV), vb));
            CHECK_ACL(aclrtMalloc(&dVraw, vb, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMalloc(&dVperm, vb, ACL_MEM_MALLOC_HUGE_FIRST));
            capV = needV;
            vValid = false;
        }
        return 0;
    }

    int perm5(void *src, void *dst,
              int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t s4,
              int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t p4)
    {
        int64_t inS[5] = {s0, s1, s2, s3, s4};
        int64_t perms[5] = {p0, p1, p2, p3, p4};
        aclTensor *tIn = mk5d(src, s0, s1, s2, s3, s4);
        aclTensor *tOut = mk5d(dst, inS[p0], inS[p1], inS[p2], inS[p3], inS[p4]);
        aclIntArray *arr = aclCreateIntArray(perms, 5);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnPermuteGetWorkspaceSize(tIn, arr, tOut, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnPermute(ws, sz, ex, stream));
        aclDestroyIntArray(arr); aclDestroyTensor(tIn); aclDestroyTensor(tOut);
        return 0;
    }

    int mulV5(void *x, void *v, void *y, int64_t B, int64_t d1, int64_t d2, int64_t d3)
    {
        aclTensor *tX = mk5d(x, B, d1, d2, 2, d3);
        aclTensor *tV = mk5d(v, 1, d1, d2, 1, d3);
        aclTensor *tY = mk5d(y, B, d1, d2, 2, d3);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMulGetWorkspaceSize(tX, tV, tY, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnMul(ws, sz, ex, stream));
        aclDestroyTensor(tX); aclDestroyTensor(tV); aclDestroyTensor(tY);
        return 0;
    }
};

VlocState g_vloc;

void print_summary_atexit()
{
    if (g_vloc.calls > 0) {
        std::cout << "[QECANN-VLOC-SUMMARY] dev=" << g_vloc.devId
                  << " calls=" << g_vloc.calls
                  << " v_hits=" << g_vloc.vCacheHits
                  << " avg_dev_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyDevMs / g_vloc.steadyCalls : g_vloc.totalDevMs)
                  << " avg_acl_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyAclMs / g_vloc.steadyCalls : 0.0)
                  << " avg_copy_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyCopyMs / g_vloc.steadyCalls : 0.0)
                  << " avg_tot_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyTotMs / g_vloc.steadyCalls : 0.0)
                  << std::endl;
    }
}

struct AtExitReg { AtExitReg() { std::atexit(print_summary_atexit); } } g_atexit_reg;

} // namespace

extern "C" {

// Fortran column-major (nr1, nr2, nr3, m) == C row-major [m, nr3, nr2, nr1].
// Performs invFFT3D (unnormalized, +1) -> *= v(r) -> fwFFT3D (normalized 1/(nr1*nr2*nr3), -1).
int qecann_vloc_psi_3d(
    int32_t m, int32_t nr1, int32_t nr2, int32_t nr3,
    const float *in_re, const float *in_im,
    const float *v_r,
    float *out_re, float *out_im)
{
    if (m <= 0 || nr1 <= 0 || nr2 <= 0 || nr3 <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_vloc.mu);
    if (g_vloc.init() != 0) return -1;

    int64_t B = m, D1 = nr3, D2 = nr2, D3 = nr1;
    size_t n3d = static_cast<size_t>(D1) * D2 * D3;
    size_t elems = static_cast<size_t>(B) * n3d;
    size_t bytes = elems * sizeof(float);
    size_t vBytes = n3d * sizeof(float);

    if (g_vloc.ensureDims(D1, D2, D3) != 0) return -2;
    if (g_vloc.ensureBufs(elems, n3d) != 0) return -2;

    auto t0 = std::chrono::steady_clock::now();
    std::memcpy(g_vloc.hInRe, in_re, bytes);
    std::memcpy(g_vloc.hInIm, in_im, bytes);
    bool vChanged = !g_vloc.vValid || g_vloc.vCacheN != n3d || std::memcmp(g_vloc.hV, v_r, vBytes) != 0;
    if (vChanged) {
        std::memcpy(g_vloc.hV, v_r, vBytes);
    }
    auto t1 = std::chrono::steady_clock::now();

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dARe, bytes, g_vloc.hInRe, bytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dAIm, bytes, g_vloc.hInIm, bytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    if (vChanged) {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dVraw, vBytes, g_vloc.hV, vBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    }

    CHECK_ACL(aclrtRecordEvent(g_vloc.evS, g_vloc.stream));

    // Permute v only when potential changed: [1, D1, D2, D3] -> [1, D3, D2, D1]
    if (vChanged) {
        if (g_vloc.perm(g_vloc.dVraw, g_vloc.dVperm, 1, D1, D2, D3, 0, 3, 2, 1)) return -5;
        g_vloc.vValid = true;
        g_vloc.vCacheN = n3d;
    } else {
        g_vloc.vCacheHits++;
    }

    // invFFT3D: D3 -> D2 -> D1
    if (g_vloc.dftAxis(g_vloc.dARe, g_vloc.dAIm, g_vloc.w3ir, g_vloc.w3ii, g_vloc.dBRe, g_vloc.dBIm, B * D1 * D2, D3)) return -5;
    if (g_vloc.perm(g_vloc.dBRe, g_vloc.dARe, B, D1, D2, D3, 0, 1, 3, 2) ||
        g_vloc.perm(g_vloc.dBIm, g_vloc.dAIm, B, D1, D2, D3, 0, 1, 3, 2)) return -5;
    if (g_vloc.dftAxis(g_vloc.dARe, g_vloc.dAIm, g_vloc.w2ir, g_vloc.w2ii, g_vloc.dBRe, g_vloc.dBIm, B * D1 * D3, D2)) return -5;
    if (g_vloc.perm(g_vloc.dBRe, g_vloc.dARe, B, D1, D3, D2, 0, 2, 3, 1) ||
        g_vloc.perm(g_vloc.dBIm, g_vloc.dAIm, B, D1, D3, D2, 0, 2, 3, 1)) return -5;
    if (g_vloc.dftAxis(g_vloc.dARe, g_vloc.dAIm, g_vloc.w1ir, g_vloc.w1ii, g_vloc.dBRe, g_vloc.dBIm, B * D3 * D2, D1)) return -5;

    // Real-space multiplication: psi *= v (both in [B, D3, D2, D1])
    if (g_vloc.mulV(g_vloc.dBRe, g_vloc.dBIm, g_vloc.dVperm, g_vloc.dARe, g_vloc.dAIm, B, D3, D2, D1)) return -5;

    // fwFFT3D: D1 -> D2 -> D3
    if (g_vloc.dftAxis(g_vloc.dARe, g_vloc.dAIm, g_vloc.w1fr, g_vloc.w1fi, g_vloc.dBRe, g_vloc.dBIm, B * D3 * D2, D1)) return -5;
    if (g_vloc.perm(g_vloc.dBRe, g_vloc.dARe, B, D3, D2, D1, 0, 3, 1, 2) ||
        g_vloc.perm(g_vloc.dBIm, g_vloc.dAIm, B, D3, D2, D1, 0, 3, 1, 2)) return -5;
    if (g_vloc.dftAxis(g_vloc.dARe, g_vloc.dAIm, g_vloc.w2fr, g_vloc.w2fi, g_vloc.dBRe, g_vloc.dBIm, B * D1 * D3, D2)) return -5;
    if (g_vloc.perm(g_vloc.dBRe, g_vloc.dARe, B, D1, D3, D2, 0, 1, 3, 2) ||
        g_vloc.perm(g_vloc.dBIm, g_vloc.dAIm, B, D1, D3, D2, 0, 1, 3, 2)) return -5;
    if (g_vloc.dftAxis(g_vloc.dARe, g_vloc.dAIm, g_vloc.w3fr, g_vloc.w3fi, g_vloc.dBRe, g_vloc.dBIm, B * D1 * D2, D3)) return -5;

    CHECK_ACL(aclrtRecordEvent(g_vloc.evE, g_vloc.stream));

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.hOutRe, bytes, g_vloc.dBRe, bytes, ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    CHECK_ACL(aclrtMemcpyAsync(g_vloc.hOutIm, bytes, g_vloc.dBIm, bytes, ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));
    auto t2 = std::chrono::steady_clock::now();

    float ms = 0.0f;
    aclrtEventElapsedTime(&ms, g_vloc.evS, g_vloc.evE);
    std::memcpy(out_re, g_vloc.hOutRe, bytes);
    std::memcpy(out_im, g_vloc.hOutIm, bytes);
    auto t3 = std::chrono::steady_clock::now();

    double copyInMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double aclMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double copyOutMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double totMs = std::chrono::duration<double, std::milli>(t3 - t0).count();

    g_vloc.calls++;
    g_vloc.totalDevMs += ms;
    if (g_vloc.calls > 1) {
        g_vloc.steadyCalls++;
        g_vloc.steadyDevMs += ms;
        g_vloc.steadyCopyMs += (copyInMs + copyOutMs);
        g_vloc.steadyAclMs += aclMs;
        g_vloc.steadyTotMs += totMs;
    }

    const char *verb = std::getenv("QECANN_VLOC_VERBOSE");
    if (g_vloc.calls == 1 || (verb && verb[0] == '1')) {
        std::cout << "[QECANN-VLOC] dev=" << g_vloc.devId << " call #" << g_vloc.calls
                  << " m=" << m << " grid=(" << nr1 << "," << nr2 << "," << nr3 << ")"
                  << " dev_ms=" << ms << " copy_ms=" << (copyInMs + copyOutMs)
                  << " tot_ms=" << totMs << std::endl;
    }
    return 0;
}

void qecann_vloc_print_stats()
{
    std::lock_guard<std::mutex> lk(g_vloc.mu);
    print_summary_atexit();
}

// Batched 3D inverse FFT + real-space charge density accumulation:
// rho_r[ir] += sum_{b=0..m-1} wg[b] * (|invFFT3D(psi_b)[ir]|^2)
// Fortran column-major (nr1, nr2, nr3, m) == C row-major [m, nr3, nr2, nr1].
int qecann_sum_band_3d(
    int32_t m, int32_t nr1, int32_t nr2, int32_t nr3,
    const float *in_re, const float *in_im,
    const double *wg,
    double *rho_r)
{
    if (m <= 0 || nr1 <= 0 || nr2 <= 0 || nr3 <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_vloc.mu);
    if (g_vloc.init() != 0) return -1;

    int64_t B = m, D1 = nr3, D2 = nr2, D3 = nr1;
    size_t n3d = static_cast<size_t>(D1) * D2 * D3;
    size_t rowsPerBand = static_cast<size_t>(D1) * D2;
    size_t blkPerBand = 2 * n3d;
    size_t blkElems = static_cast<size_t>(B) * blkPerBand;
    size_t blkBytes = blkElems * sizeof(float);

    if (g_vloc.ensureDims(D1, D2, D3) != 0) return -2;
    if (g_vloc.ensureBlkBufs(blkElems, n3d) != 0) return -2;

    // Pack separate in_re/in_im [B, D1, D2, D3] -> fused [B, D1, D2, 2, D3]
    const size_t d3s = static_cast<size_t>(D3);
    const size_t rowBytes = d3s * sizeof(float);
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        const float *re = in_re + static_cast<size_t>(b) * n3d;
        const float *im = in_im + static_cast<size_t>(b) * n3d;
        float *blk = g_vloc.hBlkIn + static_cast<size_t>(b) * blkPerBand;
        for (size_t r = 0; r < rowsPerBand; ++r) {
            std::memcpy(blk + r * 2 * d3s, re + r * d3s, rowBytes);
            std::memcpy(blk + r * 2 * d3s + d3s, im + r * d3s, rowBytes);
        }
    }

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dBlkA, blkBytes, g_vloc.hBlkIn, blkBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));

    // 6-op fused 5D block-aclnnMm invFFT3D: D3 -> D2 -> D1 -> restore [B, D1, D2, 2, D3]
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w3ib, g_vloc.dBlkB, B * D1 * D2, 2 * D3, 2 * D3)) return -5;
    if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D1, D2, 2, D3, 0, 1, 4, 3, 2)) return -5;
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w2ib, g_vloc.dBlkB, B * D1 * D3, 2 * D2, 2 * D2)) return -5;
    if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D1, D3, 2, D2, 0, 2, 4, 3, 1)) return -5;
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w1ib, g_vloc.dBlkB, B * D3 * D2, 2 * D1, 2 * D1)) return -5;
    if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D3, D2, 2, D1, 0, 4, 2, 3, 1)) return -5;

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.hBlkOut, blkBytes, g_vloc.dBlkA, blkBytes, ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));

    for (int64_t b = 0; b < B; ++b) {
        double w = wg[b];
        if (w == 0.0) continue;
        const float *oblk = g_vloc.hBlkOut + static_cast<size_t>(b) * blkPerBand;
        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < rowsPerBand; ++r) {
            const float *re = oblk + r * 2 * d3s;
            const float *im = re + d3s;
            double *dst = rho_r + r * d3s;
            for (size_t c = 0; c < d3s; ++c) {
                double xr = static_cast<double>(re[c]);
                double xi = static_cast<double>(im[c]);
                dst[c] += w * (xr * xr + xi * xi);
            }
        }
    }
    return 0;
}

// Zero-copy-staging sparse entry point:
// Scatters Fortran complex(dp) psi(lda, m) directly into ACL pinned FP32 hInRe/hInIm
// using 1-based igk(1:n) and nl(:), runs 3D Cube Core invFFT -> *v -> fwFFT,
// and gathers directly back into Fortran complex(dp) hpsi(lda, m) += ...
// Eliminates BOTH Fortran qec_ire/ore staging arrays AND C++ 280 MB std::memcpy.
int qecann_vloc_psi_3d_sparse(
    int32_t lda, int32_t n, int32_t m,
    int32_t nr1, int32_t nr2, int32_t nr3,
    const int32_t *igk, const int32_t *nl,
    const double *psi_interleaved,
    const double *v_r_dp,
    double *hpsi_interleaved)
{
    if (m <= 0 || n <= 0 || nr1 <= 0 || nr2 <= 0 || nr3 <= 0) return 0;
    std::lock_guard<std::mutex> lk(g_vloc.mu);
    if (g_vloc.init() != 0) return -1;

    int64_t B = m, D1 = nr3, D2 = nr2, D3 = nr1;
    size_t n3d = static_cast<size_t>(D1) * D2 * D3;
    size_t blkPerBand = 2 * n3d;
    size_t blkElems = static_cast<size_t>(B) * blkPerBand;
    size_t blkBytes = blkElems * sizeof(float);
    size_t vBytes = n3d * sizeof(float);

    if (g_vloc.ensureDims(D1, D2, D3) != 0) return -2;
    if (g_vloc.ensureBlkBufs(blkElems, n3d) != 0) return -2;

    static std::vector<int32_t> idxBlk;
    static std::vector<double> vCacheD;

    auto t0 = std::chrono::steady_clock::now();
    idxBlk.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        int32_t k0 = nl[igk[i] - 1] - 1;
        int32_t row = k0 / static_cast<int32_t>(D3);
        int32_t col = k0 - row * static_cast<int32_t>(D3);
        idxBlk[i] = row * static_cast<int32_t>(2 * D3) + col;
    }

    const int32_t *idxPtr = idxBlk.data();
    const size_t stridePsi = static_cast<size_t>(lda) * 2;
    const int32_t d3i = static_cast<int32_t>(D3);
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        float *blk = g_vloc.hBlkIn + static_cast<size_t>(b) * blkPerBand;
        std::memset(blk, 0, blkPerBand * sizeof(float));
        const double *pb = psi_interleaved + static_cast<size_t>(b) * stridePsi;
        for (int32_t i = 0; i < n; ++i) {
            int32_t off = idxPtr[i];
            blk[off] = static_cast<float>(pb[2 * i]);
            blk[off + d3i] = static_cast<float>(pb[2 * i + 1]);
        }
    }

    bool vChanged = !g_vloc.vValid || g_vloc.vCacheN != n3d ||
                    vCacheD.size() != n3d ||
                    std::memcmp(vCacheD.data(), v_r_dp, n3d * sizeof(double)) != 0;
    if (vChanged) {
        vCacheD.assign(v_r_dp, v_r_dp + n3d);
        #pragma omp parallel for schedule(static)
        for (size_t j = 0; j < n3d; ++j) {
            g_vloc.hV[j] = static_cast<float>(v_r_dp[j]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dBlkA, blkBytes, g_vloc.hBlkIn, blkBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    if (vChanged) {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dVraw, vBytes, g_vloc.hV, vBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    }

    CHECK_ACL(aclrtRecordEvent(g_vloc.evS, g_vloc.stream));

    if (vChanged) {
        if (g_vloc.perm(g_vloc.dVraw, g_vloc.dVperm, 1, D1, D2, D3, 0, 3, 2, 1)) return -5;
        g_vloc.vValid = true;
        g_vloc.vCacheN = n3d;
    } else {
        g_vloc.vCacheHits++;
    }

    // 11-op fused 5D block-aclnnMm pipeline on [B, D1, D2, 2, D3]
    // invFFT3D: D3 -> D2 -> D1
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w3ib, g_vloc.dBlkB, B * D1 * D2, 2 * D3, 2 * D3)) return -5;
    if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D1, D2, 2, D3, 0, 1, 4, 3, 2)) return -5;
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w2ib, g_vloc.dBlkB, B * D1 * D3, 2 * D2, 2 * D2)) return -5;
    if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D1, D3, 2, D2, 0, 2, 4, 3, 1)) return -5;
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w1ib, g_vloc.dBlkB, B * D3 * D2, 2 * D1, 2 * D1)) return -5;

    // Real-space multiplication: psi *= v (both in [B, D3, D2, 2/1, D1])
    if (g_vloc.mulV5(g_vloc.dBlkB, g_vloc.dVperm, g_vloc.dBlkA, B, D3, D2, D1)) return -5;

    // fwFFT3D: D1 -> D2 -> D3
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w1fb, g_vloc.dBlkB, B * D3 * D2, 2 * D1, 2 * D1)) return -5;
    if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D3, D2, 2, D1, 0, 4, 1, 3, 2)) return -5;
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w2fb, g_vloc.dBlkB, B * D1 * D3, 2 * D2, 2 * D2)) return -5;
    if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D1, D3, 2, D2, 0, 1, 4, 3, 2)) return -5;
    if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w3fb, g_vloc.dBlkB, B * D1 * D2, 2 * D3, 2 * D3)) return -5;

    CHECK_ACL(aclrtRecordEvent(g_vloc.evE, g_vloc.stream));

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.hBlkOut, blkBytes, g_vloc.dBlkB, blkBytes, ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));
    auto t2 = std::chrono::steady_clock::now();

    float ms = 0.0f;
    aclrtEventElapsedTime(&ms, g_vloc.evS, g_vloc.evE);

    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        const float *oblk = g_vloc.hBlkOut + static_cast<size_t>(b) * blkPerBand;
        double *hb = hpsi_interleaved + static_cast<size_t>(b) * stridePsi;
        for (int32_t i = 0; i < n; ++i) {
            int32_t off = idxPtr[i];
            hb[2 * i] += static_cast<double>(oblk[off]);
            hb[2 * i + 1] += static_cast<double>(oblk[off + d3i]);
        }
    }
    auto t3 = std::chrono::steady_clock::now();

    double packMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double aclMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double unpackMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
    double totMs = std::chrono::duration<double, std::milli>(t3 - t0).count();

    g_vloc.calls++;
    g_vloc.totalDevMs += ms;
    if (g_vloc.calls > 1) {
        g_vloc.steadyCalls++;
        g_vloc.steadyDevMs += ms;
        g_vloc.steadyCopyMs += (packMs + unpackMs);
        g_vloc.steadyAclMs += aclMs;
        g_vloc.steadyTotMs += totMs;
    }

    const char *verb = std::getenv("QECANN_VLOC_VERBOSE");
    if (g_vloc.calls == 1 || (verb && verb[0] == '1')) {
        std::cout << "[QECANN-VLOC] dev=" << g_vloc.devId << " call #" << g_vloc.calls
                  << " m=" << m << " grid=(" << nr1 << "," << nr2 << "," << nr3 << ")"
                  << " dev_ms=" << ms << " pack_ms=" << (packMs + unpackMs)
                  << " tot_ms=" << totMs << std::endl;
    }
    return 0;
}

} // extern "C"
