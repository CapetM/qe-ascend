#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_index_select.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_mm.h"
#include "aclnnop/aclnn_permute.h"
#include "aclnnop/aclnn_scatter.h"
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

inline aclTensor *mk2dT(void *p, int64_t r, int64_t c)
{
    // Zero-copy transposed view of row-major [c, r] as [r, c]
    int64_t shape[2] = {r, c};
    int64_t stride[2] = {1, r};
    int64_t storage[1] = {r * c};
    return aclCreateTensor(shape, 2, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, storage, 1, p);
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

inline aclTensor *mk1dI64(void *p, int64_t n)
{
    int64_t shape[1] = {n};
    int64_t stride[1] = {1};
    return aclCreateTensor(shape, 1, ACL_INT64, stride, 0, ACL_FORMAT_ND, shape, 1, p);
}

inline aclTensor *mk2dI64(void *p, int64_t r, int64_t c)
{
    int64_t shape[2] = {r, c};
    int64_t stride[2] = {c, 1};
    return aclCreateTensor(shape, 2, ACL_INT64, stride, 0, ACL_FORMAT_ND, shape, 2, p);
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
    aclrtStream pStream[4] = {nullptr, nullptr, nullptr, nullptr};
    aclrtEvent evS = nullptr, evE = nullptr;
    aclScalar *one = nullptr;

    void *ws = nullptr;
    size_t wsCap = 0;
    void *pWs[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t pWsCap[4] = {0, 0, 0, 0};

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

    // ZGEMM (calbec_k / add_vuspsi_k / cegterg) buffers & vkb cache
    uint64_t cbCalls = 0, cbHits = 0, avCalls = 0, avHits = 0, cegCalls = 0;
    double cbTotMs = 0.0, avTotMs = 0.0, cegTotMs = 0.0;
    int64_t cVkbN = 0, cVkbK = 0;
    bool vkbCValid = false, vkbNValid = false;
    struct VkbHash { uint64_t h1 = 0, h2 = 0; int64_t n = 0, nkb = 0; bool operator==(const VkbHash &o) const { return h1 == o.h1 && h2 == o.h2 && n == o.n && nkb == o.nkb; } };
    VkbHash vkbHashC, vkbHashN;
    size_t capVkbC = 0, capVkbN = 0, capZgA = 0, capZgB = 0, capZgC = 0;
    float *hZgA = nullptr, *hZgB = nullptr, *hZgC = nullptr, *hVkbTmp = nullptr;
    size_t capVkbTmp = 0;
    void *dVkbC = nullptr, *dVkbN = nullptr, *dZgA = nullptr, *dZgB = nullptr, *dZgC = nullptr;

    // Compact G-space device scatter/gather buffers & cached index tables
    size_t capCpt = 0, capIdx1 = 0, capIdx2 = 0;
    float *hCpt = nullptr;
    int64_t *hIdx2 = nullptr;
    void *dCpt = nullptr, *dIdx1 = nullptr, *dIdx2 = nullptr;
    std::vector<int64_t> idxCache1;
    int64_t idxCacheB = 0;

    // Custom AscendC fused 40-core zero-fill + UB row-buffered MTE3 scatter
    using AscendcZeroScatterFn = int (*)(
        void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
        void *, void *, void *, void *, void *, void *, void *);
    void *scatLib = nullptr;
    AscendcZeroScatterFn scatFn = nullptr;
    void *hScatTile = nullptr, *dScatTile = nullptr;
    size_t capRowIdx = 0, capRowOff = 0, capColIdx = 0;
    void *dRowIdx = nullptr, *dRowOff = nullptr, *dColIdx = nullptr;
    uint64_t scatCalls = 0;
    std::vector<int32_t> scatCacheIdx;
    int64_t scatCacheD1 = 0, scatCacheD2 = 0, scatCacheD3 = 0;
    uint32_t scatNumRows = 0;
    std::vector<int32_t> scatPerm;

    int ensureCompact(size_t needCpt)
    {
        if (needCpt <= capCpt) return 0;
        if (hCpt) aclrtFreeHost(hCpt);
        if (dCpt) aclrtFree(dCpt);
        size_t b = needCpt * sizeof(float);
        CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hCpt), b));
        CHECK_ACL(aclrtMalloc(&dCpt, b, ACL_MEM_MALLOC_HUGE_FIRST));
        capCpt = needCpt;
        return 0;
    }

    int ensureIdx(const std::vector<int64_t> &idx1, int64_t B)
    {
        size_t n2 = idx1.size();
        if (idxCache1 == idx1 && B <= idxCacheB) return 0;
        if (n2 > capIdx1) {
            if (dIdx1) aclrtFree(dIdx1);
            CHECK_ACL(aclrtMalloc(&dIdx1, n2 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
            capIdx1 = n2;
        }
        size_t need2 = static_cast<size_t>(B) * n2;
        if (need2 > capIdx2) {
            if (hIdx2) aclrtFreeHost(hIdx2);
            if (dIdx2) aclrtFree(dIdx2);
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hIdx2), need2 * sizeof(int64_t)));
            CHECK_ACL(aclrtMalloc(&dIdx2, need2 * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST));
            capIdx2 = need2;
        }
        #pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < B; ++b) {
            std::memcpy(hIdx2 + static_cast<size_t>(b) * n2, idx1.data(), n2 * sizeof(int64_t));
        }
        CHECK_ACL(aclrtMemcpyAsync(dIdx1, n2 * sizeof(int64_t), hIdx2, n2 * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        CHECK_ACL(aclrtMemcpyAsync(dIdx2, need2 * sizeof(int64_t), hIdx2, need2 * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        idxCache1 = idx1;
        idxCacheB = B;
        return 0;
    }

    // Host staging vectors (hRowIdx/hRowOff/hColIdx) are static pageable buffers and MUST only be
    // rewritten after g_vloc.stream has been synchronized (guaranteed by caller lock + stream sync).
    int ensureScatterRows(const std::vector<int32_t> &idxBlk, int64_t D1, int64_t D2, int64_t D3)
    {
        if (scatCacheD1 == D1 && scatCacheD2 == D2 && scatCacheD3 == D3 && scatCacheIdx == idxBlk) return 0;
        const int32_t n = static_cast<int32_t>(idxBlk.size());
        const int32_t d3x2 = static_cast<int32_t>(2 * D3);
        const size_t totalRows = static_cast<size_t>(D1) * static_cast<size_t>(D2);
        // Keep D3 <= 4088 so max row span (<= D3) + align8 offset (<= 7) stays strictly < SCAT_ELEM_CHUNK (4096).
        if (n <= 0 || totalRows == 0 || D3 <= 0 || D3 > 4088) return -1;

        static std::vector<int32_t> rowCnt, rowCur;
        rowCnt.assign(totalRows, 0);
        for (int32_t i = 0; i < n; ++i) {
            int32_t r = idxBlk[static_cast<size_t>(i)] / d3x2;
            rowCnt[static_cast<size_t>(r)]++;
        }

        static std::vector<int32_t> hRowIdx, hRowOff, hColIdx;
        hRowIdx.clear();
        hRowOff.clear();
        rowCur.assign(totalRows, 0);
        int32_t acc = 0;
        for (size_t r = 0; r < totalRows; ++r) {
            int32_t c = rowCnt[r];
            if (c > 0) {
                hRowIdx.push_back(static_cast<int32_t>(r));
                hRowOff.push_back(acc);
                rowCur[r] = acc;
                acc += c;
            }
        }
        const uint32_t numRows = static_cast<uint32_t>(hRowIdx.size());
        hRowOff.push_back(acc);

        scatPerm.resize(static_cast<size_t>(n));
        hColIdx.assign(static_cast<size_t>(n) + 4096u, 0);
        for (int32_t i = 0; i < n; ++i) {
            int32_t off = idxBlk[static_cast<size_t>(i)];
            int32_t r = off / d3x2;
            int32_t col = off - r * d3x2;
            int32_t pos = rowCur[static_cast<size_t>(r)]++;
            scatPerm[static_cast<size_t>(pos)] = i;
            hColIdx[static_cast<size_t>(pos)] = col;
        }
        hRowIdx.resize(static_cast<size_t>(numRows) + 16u, 0);
        hRowOff.resize(static_cast<size_t>(numRows) + 16u, acc);

        size_t needR = hRowIdx.size();
        size_t needO = hRowOff.size();
        size_t needC = hColIdx.size();
        if (needR > capRowIdx) {
            if (dRowIdx) aclrtFree(dRowIdx);
            CHECK_ACL(aclrtMalloc(&dRowIdx, needR * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
            capRowIdx = needR;
        }
        if (needO > capRowOff) {
            if (dRowOff) aclrtFree(dRowOff);
            CHECK_ACL(aclrtMalloc(&dRowOff, needO * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
            capRowOff = needO;
        }
        if (needC > capColIdx) {
            if (dColIdx) aclrtFree(dColIdx);
            CHECK_ACL(aclrtMalloc(&dColIdx, needC * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
            capColIdx = needC;
        }
        CHECK_ACL(aclrtMemcpyAsync(dRowIdx, needR * sizeof(int32_t), hRowIdx.data(), needR * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        CHECK_ACL(aclrtMemcpyAsync(dRowOff, needO * sizeof(int32_t), hRowOff.data(), needO * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream));
        CHECK_ACL(aclrtMemcpyAsync(dColIdx, needC * sizeof(int32_t), hColIdx.data(), needC * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream));

        scatCacheIdx = idxBlk;
        scatCacheD1 = D1;
        scatCacheD2 = D2;
        scatCacheD3 = D3;
        scatNumRows = numRows;
        return 0;
    }

    int ensureZgB(size_t needB)
    {
        if (needB <= capZgB) return 0;
        if (hZgB) aclrtFreeHost(hZgB);
        if (dZgB) aclrtFree(dZgB);
        size_t b = needB * sizeof(float);
        CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hZgB), b));
        CHECK_ACL(aclrtMalloc(&dZgB, b, ACL_MEM_MALLOC_HUGE_FIRST));
        capZgB = needB;
        return 0;
    }

    int ensureZgBufs(size_t needA, size_t needC)
    {
        if (needA > capZgA) {
            if (hZgA) aclrtFreeHost(hZgA);
            if (dZgA) aclrtFree(dZgA);
            size_t b = needA * sizeof(float);
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hZgA), b));
            CHECK_ACL(aclrtMalloc(&dZgA, b, ACL_MEM_MALLOC_HUGE_FIRST));
            capZgA = needA;
        }
        if (needC > capZgC) {
            if (hZgC) aclrtFreeHost(hZgC);
            if (dZgC) aclrtFree(dZgC);
            size_t b = needC * sizeof(float);
            CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hZgC), b));
            CHECK_ACL(aclrtMalloc(&dZgC, b, ACL_MEM_MALLOC_HUGE_FIRST));
            capZgC = needC;
        }
        return 0;
    }

    int ensureVkbTmp(size_t need)
    {
        if (need <= capVkbTmp) return 0;
        if (hVkbTmp) aclrtFreeHost(hVkbTmp);
        CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&hVkbTmp), need * sizeof(float)));
        capVkbTmp = need;
        return 0;
    }

    int ensureWs(size_t need)
    {
        if (need <= wsCap) return 0;
        if (ws) aclrtFree(ws);
        CHECK_ACL(aclrtMalloc(&ws, need, ACL_MEM_MALLOC_HUGE_FIRST));
        wsCap = need;
        return 0;
    }

    int ensureWsOn(int s, size_t need)
    {
        if (s == 0) return ensureWs(need);
        if (need <= pWsCap[s]) return 0;
        if (pWs[s]) aclrtFree(pWs[s]);
        CHECK_ACL(aclrtMalloc(&pWs[s], need, ACL_MEM_MALLOC_HUGE_FIRST));
        pWsCap[s] = need;
        return 0;
    }

    int ensurePipeStreams(int n)
    {
        pStream[0] = stream;
        for (int s = 1; s < n && s < 4; ++s) {
            if (!pStream[s]) CHECK_ACL(aclrtCreateStream(&pStream[s]));
        }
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
        bool devSet = false;
        const char *devEnv = std::getenv("QECANN_DEV_ID");
        if (devEnv && devEnv[0] != '\0') {
            char *endp = nullptr;
            long v = std::strtol(devEnv, &endp, 10);
            if (endp != devEnv && *endp == '\0' && v >= 0) {
                devId = static_cast<int>(v % static_cast<long>(devCount));
                devSet = true;
            }
        }
        if (!devSet) {
            const char *lrankEnv = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
            if (!lrankEnv) lrankEnv = std::getenv("MPI_LOCALRANKID");
            if (!lrankEnv) lrankEnv = std::getenv("SLURM_LOCALID");
            if (!lrankEnv) lrankEnv = std::getenv("PMI_LOCAL_RANK");
            int lrank = lrankEnv ? std::atoi(lrankEnv) : 0;
            if (lrank < 0) lrank = 0;
            devId = lrank % static_cast<int>(devCount);
        }
        CHECK_ACL(aclrtSetDevice(devId));
        CHECK_ACL(aclrtCreateStream(&stream));
        CHECK_ACL(aclrtCreateEvent(&evS));
        CHECK_ACL(aclrtCreateEvent(&evE));
        float oneVal = 1.0f;
        one = aclCreateScalar(&oneVal, ACL_FLOAT);
        {
            Dl_info dli{};
            std::string scatPath = "libqecann_scatter.so";
            if (dladdr(reinterpret_cast<void *>(&build_twiddle), &dli) && dli.dli_fname) {
                std::string p(dli.dli_fname);
                auto pos = p.find_last_of('/');
                if (pos != std::string::npos) scatPath = p.substr(0, pos + 1) + "libqecann_scatter.so";
            }
            scatLib = dlopen(scatPath.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!scatLib) scatLib = dlopen("libqecann_scatter.so", RTLD_NOW | RTLD_LOCAL);
            const char *dlErr = scatLib ? nullptr : dlerror();
            if (scatLib) {
                scatFn = reinterpret_cast<AscendcZeroScatterFn>(dlsym(scatLib, "qecann_ascendc_zero_scatter_rows"));
                if (scatFn) {
                    if (aclrtMallocHost(&hScatTile, 32) != ACL_SUCCESS ||
                        aclrtMalloc(&dScatTile, 32, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                        scatFn = nullptr;
                    }
                }
            }
            const char *ce = std::getenv("QECANN_COMPACT");
            int cm = (ce && ce[0] != '\0') ? std::atoi(ce) : 3;
            if (cm >= 3 && !scatFn) {
                std::cerr << "[QECANN-VLOC] WARNING: libqecann_scatter.so unavailable ("
                          << (dlErr ? dlErr : "symbol/alloc failed")
                          << "); falling back to QECANN_COMPACT=1 host scatter\n";
            }
        }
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

    int mmNT(void *a, void *b, void *c, int64_t M, int64_t K, int64_t N)
    {
        // Computes C[M, N] = A[M, K] @ B[N, K]^T without copying or permuting B
        aclTensor *tA = mk2d(a, M, K), *tB = mk2dT(b, K, N), *tC = mk2d(c, M, N);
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

    int mul2d(void *a, void *b, void *o, int64_t M, int64_t N)
    {
        aclTensor *tA = mk2d(a, M, N), *tB = mk2d(b, M, N), *tO = mk2d(o, M, N);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMulGetWorkspaceSize(tA, tB, tO, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnMul(ws, sz, ex, stream));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tO);
        return 0;
    }

    int scatter2d(void *zeroSelf, void *idx2, void *src, void *out, int64_t B, int64_t cols, int64_t n2)
    {
        aclTensor *tSelf = mk2d(zeroSelf, B, cols);
        aclTensor *tIdx = mk2dI64(idx2, B, n2);
        aclTensor *tSrc = mk2d(src, B, n2);
        aclTensor *tOut = mk2d(out, B, cols);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnScatterGetWorkspaceSize(tSelf, 1, tIdx, tSrc, 0, tOut, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnScatter(ws, sz, ex, stream));
        aclDestroyTensor(tSelf); aclDestroyTensor(tIdx); aclDestroyTensor(tSrc); aclDestroyTensor(tOut);
        return 0;
    }

    int indexSelect2d(void *src, void *idx1, void *out, int64_t B, int64_t cols, int64_t n2)
    {
        aclTensor *tSrc = mk2d(src, B, cols);
        aclTensor *tIdx = mk1dI64(idx1, n2);
        aclTensor *tOut = mk2d(out, B, n2);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnIndexSelectGetWorkspaceSize(tSrc, 1, tIdx, tOut, &sz, &ex));
        if (ensureWs(sz) != 0) return -3;
        CHECK_ACL(aclnnIndexSelect(ws, sz, ex, stream));
        aclDestroyTensor(tSrc); aclDestroyTensor(tIdx); aclDestroyTensor(tOut);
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

    int mmOn(int s, void *a, void *b, void *c, int64_t M, int64_t K, int64_t N)
    {
        aclTensor *tA = mk2d(a, M, K), *tB = mk2d(b, K, N), *tC = mk2d(c, M, N);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMmGetWorkspaceSize(tA, tB, tC, 0, &sz, &ex));
        if (ensureWsOn(s, sz) != 0) return -3;
        void *w = (s == 0) ? ws : pWs[s];
        CHECK_ACL(aclnnMm(w, sz, ex, pStream[s]));
        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
        return 0;
    }

    int perm5On(int s, void *src, void *dst,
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
        if (ensureWsOn(s, sz) != 0) return -3;
        void *w = (s == 0) ? ws : pWs[s];
        CHECK_ACL(aclnnPermute(w, sz, ex, pStream[s]));
        aclDestroyIntArray(arr); aclDestroyTensor(tIn); aclDestroyTensor(tOut);
        return 0;
    }

    int mulV5On(int s, void *x, void *v, void *y, int64_t B, int64_t d1, int64_t d2, int64_t d3)
    {
        aclTensor *tX = mk5d(x, B, d1, d2, 2, d3);
        aclTensor *tV = mk5d(v, 1, d1, d2, 1, d3);
        aclTensor *tY = mk5d(y, B, d1, d2, 2, d3);
        uint64_t sz = 0; aclOpExecutor *ex = nullptr;
        CHECK_ACL(aclnnMulGetWorkspaceSize(tX, tV, tY, &sz, &ex));
        if (ensureWsOn(s, sz) != 0) return -3;
        void *w = (s == 0) ? ws : pWs[s];
        CHECK_ACL(aclnnMul(w, sz, ex, pStream[s]));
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
                  << " asc_scat_calls=" << g_vloc.scatCalls
                  << " avg_dev_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyDevMs / g_vloc.steadyCalls : g_vloc.totalDevMs)
                  << " avg_acl_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyAclMs / g_vloc.steadyCalls : 0.0)
                  << " avg_copy_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyCopyMs / g_vloc.steadyCalls : 0.0)
                  << " avg_tot_ms=" << (g_vloc.steadyCalls ? g_vloc.steadyTotMs / g_vloc.steadyCalls : 0.0)
                  << std::endl;
    }
    if (g_vloc.cbCalls > 0 || g_vloc.avCalls > 0 || g_vloc.cegCalls > 0) {
        std::cout << "[QECANN-ZGEMM-SUMMARY] dev=" << g_vloc.devId
                  << " cb_calls=" << g_vloc.cbCalls << " cb_hits=" << g_vloc.cbHits
                  << " avg_cb_ms=" << (g_vloc.cbCalls ? g_vloc.cbTotMs / g_vloc.cbCalls : 0.0)
                  << " av_calls=" << g_vloc.avCalls << " av_hits=" << g_vloc.avHits
                  << " avg_av_ms=" << (g_vloc.avCalls ? g_vloc.avTotMs / g_vloc.avCalls : 0.0)
                  << " ceg_calls=" << g_vloc.cegCalls
                  << " avg_ceg_ms=" << (g_vloc.cegCalls ? g_vloc.cegTotMs / g_vloc.cegCalls : 0.0)
                  << std::endl;
    }
}

struct AtExitReg { AtExitReg() { std::atexit(print_summary_atexit); } } g_atexit_reg;

static VlocState::VkbHash hash_vkb_full(const double *vkb, int64_t lda, int64_t n, int64_t nkb)
{
    // SIMD-friendly deterministic full-buffer 128-bit hash (called under g_vloc.mu)
    static std::vector<uint64_t> colH1;
    static std::vector<uint64_t> colH2;
    if (colH1.size() < static_cast<size_t>(nkb)) {
        colH1.resize(static_cast<size_t>(nkb));
        colH2.resize(static_cast<size_t>(nkb));
    }
    #pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < nkb; ++j) {
        const char *bytes = reinterpret_cast<const char *>(vkb + static_cast<size_t>(j * lda) * 2);
        const int64_t words = 2 * n;
        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        uint64_t x0 = 0, x1 = 0, x2 = 0, x3 = 0;
        int64_t w = 0;
        for (; w + 3 < words; w += 4) {
            uint64_t v0, v1, v2, v3;
            std::memcpy(&v0, bytes + static_cast<size_t>(w) * 8, 8);
            std::memcpy(&v1, bytes + static_cast<size_t>(w + 1) * 8, 8);
            std::memcpy(&v2, bytes + static_cast<size_t>(w + 2) * 8, 8);
            std::memcpy(&v3, bytes + static_cast<size_t>(w + 3) * 8, 8);
            s0 += v0; s1 += v1; s2 += v2; s3 += v3;
            x0 ^= v0; x1 ^= v1; x2 ^= v2; x3 ^= v3;
        }
        for (; w < words; ++w) {
            uint64_t v;
            std::memcpy(&v, bytes + static_cast<size_t>(w) * 8, 8);
            s0 += v; x0 ^= v;
        }
        uint64_t h1 = (s0 * 0x9e3779b97f4a7c15ULL) ^ (s1 * 0xbf58476d1ce4e5b9ULL) ^
                      (s2 * 0x94d049bb133111ebULL) ^ (s3 * 0x2545f4914f6cdd1dULL);
        uint64_t h2 = (x0 * 0xbf58476d1ce4e5b9ULL) ^ (x1 * 0x94d049bb133111ebULL) ^
                      (x2 * 0x2545f4914f6cdd1dULL) ^ (x3 * 0x9e3779b97f4a7c15ULL);
        colH1[static_cast<size_t>(j)] = h1;
        colH2[static_cast<size_t>(j)] = h2;
    }
    uint64_t f1 = 14695981039346656037ULL, f2 = 0xcbf29ce484222325ULL;
    for (int64_t j = 0; j < nkb; ++j) {
        f1 = (f1 ^ colH1[static_cast<size_t>(j)]) * 1099511628211ULL;
        f2 = (f2 ^ colH2[static_cast<size_t>(j)]) * 0x9e3779b97f4a7c15ULL;
    }
    return {f1, f2, n, nkb};
}

static bool zgemm_enabled()
{
    const char *e = std::getenv("QECANN_ZGEMM");
    return !(e && e[0] == '0');
}

// QECANN_COMPACT: 0 = host scatter+gather, 1 = host scatter + device gather, 2 = aclnnScatter + gather, 3 (default) = AscendC 40-core fused zero+scatter + device gather
static int compact_mode()
{
    const char *e = std::getenv("QECANN_COMPACT");
    if (!e || e[0] == '\0') return 3;
    return std::atoi(e);
}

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

    // Tile large batches to cap pinned host/HBM allocation on 64-128+ atom grids
    const char *mbEnv = std::getenv("QECANN_MAX_BATCH");
    int32_t maxB = mbEnv ? std::atoi(mbEnv) : 160;
    size_t n3dCheck = static_cast<size_t>(nr1) * static_cast<size_t>(nr2) * static_cast<size_t>(nr3);
    if (maxB > 0 && n3dCheck > 200000 && m > maxB) {
        for (int32_t off = 0; off < m; off += maxB) {
            int32_t cnt = std::min(maxB, m - off);
            int rc = qecann_sum_band_3d(
                cnt, nr1, nr2, nr3,
                in_re + static_cast<size_t>(off) * n3dCheck,
                in_im + static_cast<size_t>(off) * n3dCheck,
                wg + off, rho_r);
            if (rc != 0) return rc;
        }
        return 0;
    }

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

    // Single OpenMP region keeping rho_r row hot in L1 across all bands
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rowsPerBand; ++r) {
        double *dst = rho_r + r * d3s;
        for (int64_t b = 0; b < B; ++b) {
            double w = wg[b];
            if (w == 0.0) continue;
            const float *re = g_vloc.hBlkOut + static_cast<size_t>(b) * blkPerBand + r * 2 * d3s;
            const float *im = re + d3s;
            for (size_t c = 0; c < d3s; ++c) {
                double xr = static_cast<double>(re[c]);
                double xi = static_cast<double>(im[c]);
                dst[c] += w * (xr * xr + xi * xi);
            }
        }
    }
    return 0;
}

// Zero-copy-staging sparse sum_band_k entry point:
// Scatters occupied bands directly from Fortran complex(dp) evc(lda, m) into pinned FP32 hBlkIn,
// skipping zero-weight unoccupied bands, runs 6-op fused invFFT3D, and accumulates rho_r.
int qecann_sum_band_3d_sparse(
    int32_t lda, int32_t n, int32_t m,
    int32_t nr1, int32_t nr2, int32_t nr3,
    const int32_t *igk, const int32_t *nl,
    const double *psi_interleaved,
    const double *wg,
    double *rho_r)
{
    if (m <= 0 || n <= 0 || nr1 <= 0 || nr2 <= 0 || nr3 <= 0) return 0;

    // Collect only occupied bands (wg != 0)
    std::vector<int32_t> active;
    active.reserve(static_cast<size_t>(m));
    for (int32_t b = 0; b < m; ++b) {
        if (wg[b] != 0.0) active.push_back(b);
    }
    if (active.empty()) return 0;

    std::lock_guard<std::mutex> lk(g_vloc.mu);
    if (g_vloc.init() != 0) return -1;

    int64_t D1 = nr3, D2 = nr2, D3 = nr1;
    size_t n3d = static_cast<size_t>(D1) * D2 * D3;
    size_t rowsPerBand = static_cast<size_t>(D1) * D2;
    size_t blkPerBand = 2 * n3d;
    const size_t d3s = static_cast<size_t>(D3);
    const int32_t d3i = static_cast<int32_t>(D3);
    const size_t stridePsi = static_cast<size_t>(lda) * 2;

    const char *mbEnv = std::getenv("QECANN_MAX_BATCH");
    int32_t maxB = mbEnv ? std::atoi(mbEnv) : 160;
    if (maxB <= 0 || n3d <= 200000) maxB = static_cast<int32_t>(active.size());

    if (g_vloc.ensureDims(D1, D2, D3) != 0) return -2;

    static std::vector<int32_t> idxBlk;
    idxBlk.resize(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        int32_t k0 = nl[igk[i] - 1] - 1;
        int32_t row = k0 / d3i;
        int32_t col = k0 - row * d3i;
        idxBlk[i] = row * (2 * d3i) + col;
    }
    const int32_t *idxPtr = idxBlk.data();

    const int cMode = compact_mode();
    const bool useAscendcScatter = (cMode >= 3 && g_vloc.scatFn != nullptr && D3 <= 4088 && (blkPerBand % 8 == 0));
    const bool useAclnnScatter = (cMode == 2);
    static std::vector<int64_t> sbIdx1;
    if (useAscendcScatter) {
        if (g_vloc.ensureScatterRows(idxBlk, D1, D2, D3) != 0) return -2;
    } else if (useAclnnScatter) {
        sbIdx1.resize(static_cast<size_t>(2 * n));
        for (int32_t i = 0; i < n; ++i) {
            sbIdx1[static_cast<size_t>(i)] = static_cast<int64_t>(idxPtr[i]);
            sbIdx1[static_cast<size_t>(n + i)] = static_cast<int64_t>(idxPtr[i] + d3i);
        }
    }

    // Atomic multi-tile commit: stage into rhoDelta so a mid-tile failure never double-counts on CPU fallback
    const bool multiTile = (active.size() > static_cast<size_t>(maxB));
    static std::vector<double> rhoDelta;
    double *rhoTarget = rho_r;
    if (multiTile) {
        rhoDelta.assign(n3d, 0.0);
        rhoTarget = rhoDelta.data();
    }

    for (size_t off = 0; off < active.size(); off += static_cast<size_t>(maxB)) {
        int64_t B = static_cast<int64_t>(std::min<size_t>(static_cast<size_t>(maxB), active.size() - off));
        size_t blkElems = static_cast<size_t>(B) * blkPerBand;
        size_t blkBytes = blkElems * sizeof(float);
        if (g_vloc.ensureBlkBufs(blkElems, n3d) != 0) return -2;

        if (useAscendcScatter) {
            size_t n2s = 2 * static_cast<size_t>(n);
            size_t srcStride = (n2s + 7u) & ~7u;
            size_t scatElems = static_cast<size_t>(B) * srcStride;
            if (g_vloc.ensureCompact(scatElems + 8192u) != 0) return -2;
            const int32_t *permPtr = g_vloc.scatPerm.data();
            #pragma omp parallel for schedule(static)
            for (int64_t bi = 0; bi < B; ++bi) {
                int32_t b = active[off + static_cast<size_t>(bi)];
                float *dst = g_vloc.hCpt + static_cast<size_t>(bi) * srcStride;
                const double *pb = psi_interleaved + static_cast<size_t>(b) * stridePsi;
                for (int32_t t = 0; t < n; ++t) {
                    int32_t i = permPtr[t];
                    dst[2 * t] = static_cast<float>(pb[2 * i]);
                    dst[2 * t + 1] = static_cast<float>(pb[2 * i + 1]);
                }
                for (size_t pad = n2s; pad < srcStride; ++pad) dst[pad] = 0.0f;
            }
            CHECK_ACL(aclrtMemcpyAsync(g_vloc.dCpt, scatElems * sizeof(float), g_vloc.hCpt,
                                       scatElems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
            if (g_vloc.scatFn(g_vloc.stream, static_cast<uint32_t>(B), static_cast<uint32_t>(n),
                              g_vloc.scatNumRows, static_cast<uint32_t>(D3), static_cast<uint32_t>(blkPerBand),
                              g_vloc.dCpt, g_vloc.dRowIdx, g_vloc.dRowOff, g_vloc.dColIdx,
                              g_vloc.dBlkA, g_vloc.hScatTile, g_vloc.dScatTile) != 0) return -5;
            g_vloc.scatCalls++;
        } else if (useAclnnScatter) {
            int64_t n2 = 2 * static_cast<int64_t>(n);
            size_t cptElems = static_cast<size_t>(B) * static_cast<size_t>(n2);
            if (g_vloc.ensureCompact(cptElems) != 0) return -2;
            if (g_vloc.ensureIdx(sbIdx1, B) != 0) return -2;
            #pragma omp parallel for schedule(static)
            for (int64_t bi = 0; bi < B; ++bi) {
                int32_t b = active[off + static_cast<size_t>(bi)];
                float *row = g_vloc.hCpt + static_cast<size_t>(bi) * n2;
                const double *pb = psi_interleaved + static_cast<size_t>(b) * stridePsi;
                for (int32_t i = 0; i < n; ++i) {
                    row[i] = static_cast<float>(pb[2 * i]);
                    row[n + i] = static_cast<float>(pb[2 * i + 1]);
                }
            }
            CHECK_ACL(aclrtMemcpyAsync(g_vloc.dCpt, cptElems * sizeof(float), g_vloc.hCpt,
                                       cptElems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
            CHECK_ACL(aclrtMemsetAsync(g_vloc.dBlkB, blkBytes, 0, blkBytes, g_vloc.stream));
            if (g_vloc.scatter2d(g_vloc.dBlkB, g_vloc.dIdx2, g_vloc.dCpt, g_vloc.dBlkA, B, static_cast<int64_t>(blkPerBand), n2)) return -5;
        } else {
            #pragma omp parallel for schedule(static)
            for (int64_t bi = 0; bi < B; ++bi) {
                int32_t b = active[off + static_cast<size_t>(bi)];
                float *blk = g_vloc.hBlkIn + static_cast<size_t>(bi) * blkPerBand;
                std::memset(blk, 0, blkPerBand * sizeof(float));
                const double *pb = psi_interleaved + static_cast<size_t>(b) * stridePsi;
                for (int32_t i = 0; i < n; ++i) {
                    int32_t idx = idxPtr[i];
                    blk[idx] = static_cast<float>(pb[2 * i]);
                    blk[idx + d3i] = static_cast<float>(pb[2 * i + 1]);
                }
            }
            CHECK_ACL(aclrtMemcpyAsync(g_vloc.dBlkA, blkBytes, g_vloc.hBlkIn, blkBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
        }
        if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w3ib, g_vloc.dBlkB, B * D1 * D2, 2 * D3, 2 * D3)) return -5;
        if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D1, D2, 2, D3, 0, 1, 4, 3, 2)) return -5;
        if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w2ib, g_vloc.dBlkB, B * D1 * D3, 2 * D2, 2 * D2)) return -5;
        if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D1, D3, 2, D2, 0, 2, 4, 3, 1)) return -5;
        if (g_vloc.mm(g_vloc.dBlkA, g_vloc.w1ib, g_vloc.dBlkB, B * D3 * D2, 2 * D1, 2 * D1)) return -5;
        if (g_vloc.perm5(g_vloc.dBlkB, g_vloc.dBlkA, B, D3, D2, 2, D1, 0, 4, 2, 3, 1)) return -5;
        // Device-side |psi|^2 weighted reduction: cuts D2H traffic & CPU work by B (up to 160x)
        if (g_vloc.ensureZgBufs(static_cast<size_t>(B), 1) != 0) return -2;
        for (int64_t bi = 0; bi < B; ++bi) {
            g_vloc.hZgA[bi] = static_cast<float>(wg[active[off + static_cast<size_t>(bi)]]);
        }
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dZgA, static_cast<size_t>(B) * sizeof(float), g_vloc.hZgA,
                                   static_cast<size_t>(B) * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
        if (g_vloc.mul2d(g_vloc.dBlkA, g_vloc.dBlkA, g_vloc.dBlkB, B, static_cast<int64_t>(blkPerBand))) return -5;
        if (g_vloc.mm(g_vloc.dZgA, g_vloc.dBlkB, g_vloc.dBlkA, 1, B, static_cast<int64_t>(blkPerBand))) return -5;
        size_t redBytes = blkPerBand * sizeof(float);
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.hBlkOut, redBytes, g_vloc.dBlkA, redBytes, ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
        CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));

        #pragma omp parallel for schedule(static)
        for (size_t r = 0; r < rowsPerBand; ++r) {
            const float *re2 = g_vloc.hBlkOut + r * 2 * d3s;
            const float *im2 = re2 + d3s;
            double *dst = rhoTarget + r * d3s;
            for (size_t c = 0; c < d3s; ++c) {
                dst[c] += static_cast<double>(re2[c]) + static_cast<double>(im2[c]);
            }
        }
    }
    if (multiTile) {
        #pragma omp parallel for schedule(static)
        for (size_t j = 0; j < n3d; ++j) rho_r[j] += rhoDelta[j];
    }
    return 0;
}

static double g_ceg_ethr = 1.0;
void qecann_set_ceg_ethr(double ethr) { g_ceg_ethr = ethr; }

struct EthrProfile {
    const char *name;
    double vlocMin;
    double calbecMin;
    double cegMin;
};

static const EthrProfile &get_ethr_profile() {
    static const EthrProfile p = []() {
        const char *profEnv = std::getenv("QECANN_PROFILE");
        bool fast = (profEnv && std::string(profEnv) == "fast");
        EthrProfile cfg{
            fast ? "fast" : "safe",
            1.0e-11,
            fast ? 1.0e-10 : 0.5,
            fast ? 1.0e-10 : 0.5,
        };
        auto parseEthr = [](const char *name, double &dst) {
            const char *e = std::getenv(name);
            if (!e || !*e) return;
            char *endp = nullptr;
            double v = std::strtod(e, &endp);
            if (endp == e || *endp != '\0' || !(v >= 0.0)) {
                std::fprintf(stderr, "[QECANN] WARNING: ignoring invalid %s='%s' (keeping %.1e)\n", name, e, dst);
                return;
            }
            dst = v;
        };
        parseEthr("QECANN_VLOC_MIN_ETHR", cfg.vlocMin);
        parseEthr("QECANN_CALBEC_MIN_ETHR", cfg.calbecMin);
        parseEthr("QECANN_CEGTERG_MIN_ETHR", cfg.cegMin);
        std::fprintf(stderr,
            "[QECANN] profile=%s vloc_min_ethr=%.1e calbec_min_ethr=%.1e cegterg_min_ethr=%.1e\n",
            cfg.name, cfg.vlocMin, cfg.calbecMin, cfg.cegMin);
        return cfg;
    }();
    return p;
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
    // For USPP ultra-tight late-BFGS steps (ethr < 1e-11), fall back to exact CPU FP64
    // so FP32 residual noise cannot cause linear dependence in Davidson ZPOTRF while
    // keeping >95% of vloc_psi calls on 910C. NC always passes g_ceg_ethr = 1.0.
    double vMinEthr = get_ethr_profile().vlocMin;
    if (vMinEthr > 0.0 && g_ceg_ethr < vMinEthr) return 1;

    // Cap per-call batch size on large grids so one-time wfcinit (e.g. m=576 on 96x96x60)
    // does not allocate multi-GB pinned host/HBM buffers and waste seconds in aclrtMallocHost.
    const char *mbEnv = std::getenv("QECANN_MAX_BATCH");
    int32_t maxB = mbEnv ? std::atoi(mbEnv) : 160;
    size_t n3dCheck = static_cast<size_t>(nr1) * static_cast<size_t>(nr2) * static_cast<size_t>(nr3);
    if (maxB > 0 && n3dCheck > 200000 && m > maxB) {
        // Atomic multi-tile commit: accumulate into hpsiDelta so a later tile failure never double-counts on CPU fallback
        const size_t stridePsi = static_cast<size_t>(lda) * 2;
        std::vector<double> hpsiDelta(static_cast<size_t>(m) * stridePsi, 0.0);
        for (int32_t off = 0; off < m; off += maxB) {
            int32_t cnt = std::min(maxB, m - off);
            int rc = qecann_vloc_psi_3d_sparse(
                lda, n, cnt, nr1, nr2, nr3, igk, nl,
                psi_interleaved + static_cast<size_t>(off) * stridePsi,
                v_r_dp,
                hpsiDelta.data() + static_cast<size_t>(off) * stridePsi);
            if (rc != 0) return rc;
        }
        const size_t n2 = static_cast<size_t>(n) * 2;
        #pragma omp parallel for schedule(static)
        for (int32_t b = 0; b < m; ++b) {
            double *dst = hpsi_interleaved + static_cast<size_t>(b) * stridePsi;
            const double *src = hpsiDelta.data() + static_cast<size_t>(b) * stridePsi;
            for (size_t k = 0; k < n2; ++k) dst[k] += src[k];
        }
        return 0;
    }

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

    const char *chunksEnv = std::getenv("QECANN_CHUNKS");
    int chunks = chunksEnv ? std::atoi(chunksEnv) : 1;
    if (chunks < 1) chunks = 1;
    if (chunks > 4) chunks = 4;
    if (chunks > B) chunks = static_cast<int>(B);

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

    if (chunks > 1) {
        if (g_vloc.ensurePipeStreams(chunks) != 0) return -2;
        if (vChanged) {
            CHECK_ACL(aclrtMemcpyAsync(g_vloc.dVraw, vBytes, g_vloc.hV, vBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
            if (g_vloc.perm(g_vloc.dVraw, g_vloc.dVperm, 1, D1, D2, D3, 0, 3, 2, 1)) return -5;
            CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));
            g_vloc.vValid = true;
            g_vloc.vCacheN = n3d;
        } else {
            g_vloc.vCacheHits++;
        }

        auto t1 = std::chrono::steady_clock::now();
        int64_t bOff[4], bCnt[4];
        size_t eOff[4], eBytes[4];
        int64_t cur = 0;
        for (int s = 0; s < chunks; ++s) {
            bOff[s] = cur;
            bCnt[s] = (B - cur) / (chunks - s);
            cur += bCnt[s];
            eOff[s] = static_cast<size_t>(bOff[s]) * blkPerBand;
            eBytes[s] = static_cast<size_t>(bCnt[s]) * blkPerBand * sizeof(float);
        }

        // Pipelined launch: pack(s) -> H2D(s) -> 11-op NPU(s) -> D2H(s) on independent streams
        for (int s = 0; s < chunks; ++s) {
            #pragma omp parallel for schedule(static)
            for (int64_t bb = 0; bb < bCnt[s]; ++bb) {
                int64_t b = bOff[s] + bb;
                float *blk = g_vloc.hBlkIn + static_cast<size_t>(b) * blkPerBand;
                std::memset(blk, 0, blkPerBand * sizeof(float));
                const double *pb = psi_interleaved + static_cast<size_t>(b) * stridePsi;
                for (int32_t i = 0; i < n; ++i) {
                    int32_t off = idxPtr[i];
                    blk[off] = static_cast<float>(pb[2 * i]);
                    blk[off + d3i] = static_cast<float>(pb[2 * i + 1]);
                }
            }
            char *dA = static_cast<char *>(g_vloc.dBlkA) + eOff[s] * sizeof(float);
            char *dB = static_cast<char *>(g_vloc.dBlkB) + eOff[s] * sizeof(float);
            int64_t Bc = bCnt[s];
            CHECK_ACL(aclrtMemcpyAsync(dA, eBytes[s], g_vloc.hBlkIn + eOff[s], eBytes[s], ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.pStream[s]));
            if (g_vloc.mmOn(s, dA, g_vloc.w3ib, dB, Bc * D1 * D2, 2 * D3, 2 * D3)) return -5;
            if (g_vloc.perm5On(s, dB, dA, Bc, D1, D2, 2, D3, 0, 1, 4, 3, 2)) return -5;
            if (g_vloc.mmOn(s, dA, g_vloc.w2ib, dB, Bc * D1 * D3, 2 * D2, 2 * D2)) return -5;
            if (g_vloc.perm5On(s, dB, dA, Bc, D1, D3, 2, D2, 0, 2, 4, 3, 1)) return -5;
            if (g_vloc.mmOn(s, dA, g_vloc.w1ib, dB, Bc * D3 * D2, 2 * D1, 2 * D1)) return -5;
            if (g_vloc.mulV5On(s, dB, g_vloc.dVperm, dA, Bc, D3, D2, D1)) return -5;
            if (g_vloc.mmOn(s, dA, g_vloc.w1fb, dB, Bc * D3 * D2, 2 * D1, 2 * D1)) return -5;
            if (g_vloc.perm5On(s, dB, dA, Bc, D3, D2, 2, D1, 0, 4, 1, 3, 2)) return -5;
            if (g_vloc.mmOn(s, dA, g_vloc.w2fb, dB, Bc * D1 * D3, 2 * D2, 2 * D2)) return -5;
            if (g_vloc.perm5On(s, dB, dA, Bc, D1, D3, 2, D2, 0, 1, 4, 3, 2)) return -5;
            if (g_vloc.mmOn(s, dA, g_vloc.w3fb, dB, Bc * D1 * D2, 2 * D3, 2 * D3)) return -5;
            CHECK_ACL(aclrtMemcpyAsync(g_vloc.hBlkOut + eOff[s], eBytes[s], dB, eBytes[s], ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.pStream[s]));
        }

        // Overlap unpack(s) with remaining streams still executing
        for (int s = 0; s < chunks; ++s) {
            CHECK_ACL(aclrtSynchronizeStream(g_vloc.pStream[s]));
            #pragma omp parallel for schedule(static)
            for (int64_t bb = 0; bb < bCnt[s]; ++bb) {
                int64_t b = bOff[s] + bb;
                const float *oblk = g_vloc.hBlkOut + static_cast<size_t>(b) * blkPerBand;
                double *hb = hpsi_interleaved + static_cast<size_t>(b) * stridePsi;
                for (int32_t i = 0; i < n; ++i) {
                    int32_t off = idxPtr[i];
                    hb[2 * i] += static_cast<double>(oblk[off]);
                    hb[2 * i + 1] += static_cast<double>(oblk[off + d3i]);
                }
            }
        }
        auto t3 = std::chrono::steady_clock::now();
        double totMs = std::chrono::duration<double, std::milli>(t3 - t0).count();
        double pipeMs = std::chrono::duration<double, std::milli>(t3 - t1).count();
        g_vloc.calls++;
        if (g_vloc.calls > 1) {
            g_vloc.steadyCalls++;
            g_vloc.steadyAclMs += pipeMs;
            g_vloc.steadyTotMs += totMs;
        }
        const char *verb = std::getenv("QECANN_VLOC_VERBOSE");
        if (g_vloc.calls == 1 || (verb && verb[0] == '1')) {
            std::cout << "[QECANN-VLOC] dev=" << g_vloc.devId << " call #" << g_vloc.calls
                      << " chunks=" << chunks << " m=" << m
                      << " grid=(" << nr1 << "," << nr2 << "," << nr3 << ")"
                      << " tot_ms=" << totMs << std::endl;
        }
        return 0;
    }

    const int cMode = compact_mode();
    const bool useAscendcScatter = (cMode >= 3 && g_vloc.scatFn != nullptr && D3 <= 4088 && (blkPerBand % 8 == 0));
    const bool useAclnnScatter = (cMode == 2);
    const bool useGather = (cMode >= 1);
    int64_t n2 = 2 * static_cast<int64_t>(n);
    size_t n2s = static_cast<size_t>(n2);
    size_t srcStride = (n2s + 7u) & ~7u;
    size_t cptElems = static_cast<size_t>(B) * n2s;
    size_t cptBytes = cptElems * sizeof(float);
    size_t scatElems = static_cast<size_t>(B) * srcStride;
    size_t scatBytes = scatElems * sizeof(float);

    if (useGather) {
        static std::vector<int64_t> vlIdx1;
        vlIdx1.resize(n2s);
        for (int32_t i = 0; i < n; ++i) {
            vlIdx1[static_cast<size_t>(i)] = static_cast<int64_t>(idxPtr[i]);
            vlIdx1[static_cast<size_t>(n + i)] = static_cast<int64_t>(idxPtr[i] + d3i);
        }
        if (g_vloc.ensureCompact((useAscendcScatter ? (scatElems + 8192u) : cptElems)) != 0) return -2;
        if (g_vloc.ensureIdx(vlIdx1, useAclnnScatter ? B : 1) != 0) return -2;
    }
    if (useAscendcScatter) {
        if (g_vloc.ensureScatterRows(idxBlk, D1, D2, D3) != 0) return -2;
    }

    if (useAscendcScatter) {
        const int32_t *permPtr = g_vloc.scatPerm.data();
        #pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < B; ++b) {
            float *dst = g_vloc.hCpt + static_cast<size_t>(b) * srcStride;
            const double *pb = psi_interleaved + static_cast<size_t>(b) * stridePsi;
            for (int32_t t = 0; t < n; ++t) {
                int32_t i = permPtr[t];
                dst[2 * t] = static_cast<float>(pb[2 * i]);
                dst[2 * t + 1] = static_cast<float>(pb[2 * i + 1]);
            }
            for (size_t pad = n2s; pad < srcStride; ++pad) dst[pad] = 0.0f;
        }
    } else if (useAclnnScatter) {
        #pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < B; ++b) {
            float *row = g_vloc.hCpt + static_cast<size_t>(b) * n2s;
            const double *pb = psi_interleaved + static_cast<size_t>(b) * stridePsi;
            for (int32_t i = 0; i < n; ++i) {
                row[i] = static_cast<float>(pb[2 * i]);
                row[n + i] = static_cast<float>(pb[2 * i + 1]);
            }
        }
    } else {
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
    }
    auto t1 = std::chrono::steady_clock::now();

    if (useAscendcScatter) {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dCpt, scatBytes, g_vloc.hCpt, scatBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    } else if (useAclnnScatter) {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dCpt, cptBytes, g_vloc.hCpt, cptBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    } else {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dBlkA, blkBytes, g_vloc.hBlkIn, blkBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    }
    if (vChanged) {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dVraw, vBytes, g_vloc.hV, vBytes, ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    }

    CHECK_ACL(aclrtRecordEvent(g_vloc.evS, g_vloc.stream));

    if (useAscendcScatter) {
        if (g_vloc.scatFn(g_vloc.stream, static_cast<uint32_t>(B), static_cast<uint32_t>(n),
                          g_vloc.scatNumRows, static_cast<uint32_t>(D3), static_cast<uint32_t>(blkPerBand),
                          g_vloc.dCpt, g_vloc.dRowIdx, g_vloc.dRowOff, g_vloc.dColIdx,
                          g_vloc.dBlkA, g_vloc.hScatTile, g_vloc.dScatTile) != 0) return -5;
        g_vloc.scatCalls++;
    } else if (useAclnnScatter) {
        CHECK_ACL(aclrtMemsetAsync(g_vloc.dBlkB, blkBytes, 0, blkBytes, g_vloc.stream));
        if (g_vloc.scatter2d(g_vloc.dBlkB, g_vloc.dIdx2, g_vloc.dCpt, g_vloc.dBlkA, B, static_cast<int64_t>(blkPerBand), n2)) return -5;
    }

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

    if (useGather) {
        if (g_vloc.indexSelect2d(g_vloc.dBlkB, g_vloc.dIdx1, g_vloc.dCpt, B, static_cast<int64_t>(blkPerBand), n2)) return -5;
    }

    CHECK_ACL(aclrtRecordEvent(g_vloc.evE, g_vloc.stream));

    if (useGather) {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.hCpt, cptBytes, g_vloc.dCpt, cptBytes, ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    } else {
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.hBlkOut, blkBytes, g_vloc.dBlkB, blkBytes, ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    }
    CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));
    auto t2 = std::chrono::steady_clock::now();

    float ms = 0.0f;
    aclrtEventElapsedTime(&ms, g_vloc.evS, g_vloc.evE);

    if (useGather) {
        #pragma omp parallel for schedule(static)
        for (int64_t b = 0; b < B; ++b) {
            const float *row = g_vloc.hCpt + static_cast<size_t>(b) * n2;
            double *hb = hpsi_interleaved + static_cast<size_t>(b) * stridePsi;
            for (int32_t i = 0; i < n; ++i) {
                hb[2 * i] += static_cast<double>(row[i]);
                hb[2 * i + 1] += static_cast<double>(row[n + i]);
            }
        }
    } else {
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

// Offloads calbec_k: betapsi(nkb, m) = beta(npwx, nkb)^H * psi(npwx, m)
// Returns 0 on NPU success, >0 to fall back to CPU ZGEMM, <0 on ACL error.
int qecann_calbec_k(
    int32_t npwx, int32_t npw, int32_t nkb, int32_t m,
    const double *beta_dp, const double *psi_dp, double *betapsi_dp)
{
    if (!zgemm_enabled() || m < 8 || nkb < 16 || npw < 256) return 1;
    // Keep USPP calbec_k (used directly by S|psi>) in FP64 by default (ethr < 0.5);
    // NC calculations pass g_ceg_ethr = 1.0 and stay 100% on 910C Cube Core.
    double cbMinEthr = get_ethr_profile().calbecMin;
    if (cbMinEthr > 0.0 && g_ceg_ethr < cbMinEthr) return 1;
    std::lock_guard<std::mutex> lk(g_vloc.mu);
    if (g_vloc.init() != 0) return 1;

    auto t0 = std::chrono::steady_clock::now();
    int64_t M = m, K = npw, N = nkb, lda = npwx;
    size_t vkbElems = static_cast<size_t>(2 * K) * static_cast<size_t>(2 * N);
    size_t aElems = static_cast<size_t>(M) * static_cast<size_t>(2 * K);
    size_t cElems = static_cast<size_t>(M) * static_cast<size_t>(2 * N);
    if (g_vloc.ensureZgBufs(aElems, cElems) != 0) return -2;

    auto h = hash_vkb_full(beta_dp, lda, K, N);
    bool hit = g_vloc.vkbCValid && g_vloc.vkbHashC == h;
    if (!hit) {
        if (vkbElems > g_vloc.capVkbC) {
            if (g_vloc.dVkbC) aclrtFree(g_vloc.dVkbC);
            CHECK_ACL(aclrtMalloc(&g_vloc.dVkbC, vkbElems * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
            g_vloc.capVkbC = vkbElems;
        }
        if (g_vloc.ensureVkbTmp(vkbElems) != 0) return -2;
        float *B = g_vloc.hVkbTmp;
        const int64_t n2 = 2 * N;
        // B_blk = [[B_re, -B_im], [B_im, B_re]] of shape [2*npw, 2*nkb]
        #pragma omp parallel for schedule(static)
        for (int64_t p = 0; p < K; ++p) {
            float *rTop = B + static_cast<size_t>(p) * n2;
            float *rBot = B + static_cast<size_t>(K + p) * n2;
            for (int64_t j = 0; j < N; ++j) {
                size_t off = static_cast<size_t>(j * lda + p) * 2;
                float re = static_cast<float>(beta_dp[off]);
                float im = static_cast<float>(beta_dp[off + 1]);
                rTop[j] = re;
                rTop[N + j] = -im;
                rBot[j] = im;
                rBot[N + j] = re;
            }
        }
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dVkbC, vkbElems * sizeof(float), B,
                                   vkbElems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
        g_vloc.vkbHashC = h;
        g_vloc.vkbCValid = true;
    } else {
        g_vloc.cbHits++;
    }

    // Pack P_blk = [P_re, P_im] of shape [m, 2*npw]
    const int64_t k2 = 2 * K;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < M; ++b) {
        float *row = g_vloc.hZgA + static_cast<size_t>(b) * k2;
        const double *pb = psi_dp + static_cast<size_t>(b * lda) * 2;
        for (int64_t p = 0; p < K; ++p) {
            row[p] = static_cast<float>(pb[2 * p]);
            row[K + p] = static_cast<float>(pb[2 * p + 1]);
        }
    }

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dZgA, aElems * sizeof(float), g_vloc.hZgA,
                               aElems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    if (g_vloc.mm(g_vloc.dZgA, g_vloc.dVkbC, g_vloc.dZgC, M, 2 * K, 2 * N) != 0) return -5;
    CHECK_ACL(aclrtMemcpyAsync(g_vloc.hZgC, cElems * sizeof(float), g_vloc.dZgC,
                               cElems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));

    const int64_t n2 = 2 * N;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < M; ++b) {
        const float *row = g_vloc.hZgC + static_cast<size_t>(b) * n2;
        double *cb = betapsi_dp + static_cast<size_t>(b * N) * 2;
        for (int64_t j = 0; j < N; ++j) {
            cb[2 * j] = static_cast<double>(row[j]);
            cb[2 * j + 1] = static_cast<double>(row[N + j]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    g_vloc.cbCalls++;
    g_vloc.cbTotMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

// Offloads add_vuspsi_k: hpsi(lda, m) += vkb(lda, nkb) * ps(nkb, m)
// Returns 0 on NPU success, >0 to fall back to CPU ZGEMM, <0 on ACL error.
int qecann_add_vuspsi_k(
    int32_t lda_i, int32_t n_i, int32_t m_i, int32_t nkb_i,
    const double *vkb_dp, const double *ps_dp, double *hpsi_dp)
{
    if (!zgemm_enabled() || m_i < 8 || nkb_i < 16 || n_i < 256) return 1;
    double avMinEthr = get_ethr_profile().vlocMin;
    if (avMinEthr > 0.0 && g_ceg_ethr < avMinEthr) return 1;
    std::lock_guard<std::mutex> lk(g_vloc.mu);
    if (g_vloc.init() != 0) return 1;

    auto t0 = std::chrono::steady_clock::now();
    int64_t M = m_i, K = nkb_i, N = n_i, lda = lda_i;
    size_t vkbElems = static_cast<size_t>(2 * K) * static_cast<size_t>(2 * N);
    size_t aElems = static_cast<size_t>(M) * static_cast<size_t>(2 * K);
    size_t cElems = static_cast<size_t>(M) * static_cast<size_t>(2 * N);
    if (g_vloc.ensureZgBufs(aElems, cElems) != 0) return -2;

    auto h = hash_vkb_full(vkb_dp, lda, N, K);
    bool hit = g_vloc.vkbNValid && g_vloc.vkbHashN == h;
    if (!hit) {
        if (vkbElems > g_vloc.capVkbN) {
            if (g_vloc.dVkbN) aclrtFree(g_vloc.dVkbN);
            CHECK_ACL(aclrtMalloc(&g_vloc.dVkbN, vkbElems * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
            g_vloc.capVkbN = vkbElems;
        }
        if (g_vloc.ensureVkbTmp(vkbElems) != 0) return -2;
        float *V = g_vloc.hVkbTmp;
        const int64_t n2 = 2 * N;
        // V_blk = [[V_re^T, V_im^T], [-V_im^T, V_re^T]] of shape [2*nkb, 2*n]
        #pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < K; ++j) {
            float *rTop = V + static_cast<size_t>(j) * n2;
            float *rBot = V + static_cast<size_t>(K + j) * n2;
            const double *vj = vkb_dp + static_cast<size_t>(j * lda) * 2;
            for (int64_t p = 0; p < N; ++p) {
                float re = static_cast<float>(vj[2 * p]);
                float im = static_cast<float>(vj[2 * p + 1]);
                rTop[p] = re;
                rTop[N + p] = im;
                rBot[p] = -im;
                rBot[N + p] = re;
            }
        }
        CHECK_ACL(aclrtMemcpyAsync(g_vloc.dVkbN, vkbElems * sizeof(float), V,
                                   vkbElems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
        g_vloc.vkbHashN = h;
        g_vloc.vkbNValid = true;
    } else {
        g_vloc.avHits++;
    }

    // Pack PS_blk = [ps_re, ps_im] of shape [m, 2*nkb]
    const int64_t k2 = 2 * K;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < M; ++b) {
        float *row = g_vloc.hZgA + static_cast<size_t>(b) * k2;
        const double *pb = ps_dp + static_cast<size_t>(b * K) * 2;
        for (int64_t j = 0; j < K; ++j) {
            row[j] = static_cast<float>(pb[2 * j]);
            row[K + j] = static_cast<float>(pb[2 * j + 1]);
        }
    }

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dZgA, aElems * sizeof(float), g_vloc.hZgA,
                               aElems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    if (g_vloc.mm(g_vloc.dZgA, g_vloc.dVkbN, g_vloc.dZgC, M, 2 * K, 2 * N) != 0) return -5;
    CHECK_ACL(aclrtMemcpyAsync(g_vloc.hZgC, cElems * sizeof(float), g_vloc.dZgC,
                               cElems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));

    const int64_t n2 = 2 * N;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < M; ++b) {
        const float *row = g_vloc.hZgC + static_cast<size_t>(b) * n2;
        double *hb = hpsi_dp + static_cast<size_t>(b * lda) * 2;
        for (int64_t p = 0; p < N; ++p) {
            hb[2 * p] += static_cast<double>(row[p]);
            hb[2 * p + 1] += static_cast<double>(row[N + p]);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    g_vloc.avCalls++;
    g_vloc.avTotMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

// Offloads large Davidson (cegterg) ZGEMM calls:
//   C(m, n) = alpha * op(A) * op(B) + beta * C(m, n)
// Supports transa in {'C','N'}, transb == 'N', alpha == (1,0), beta in {(0,0),(1,0)}.
// Uses dedicated dZgB/hZgB buffers so vkb HBM caches (dVkbC/dVkbN) remain untouched.
// Returns 0 on NPU success, >0 to fall back to CPU ZGEMM, <0 on ACL error.
// g_ceg_ethr and qecann_set_ceg_ethr are defined above qecann_vloc_psi_3d_sparse.

int qecann_zgemm_ceg(
    int32_t ta, int32_t tb,
    int32_t m_i, int32_t n_i, int32_t k_i,
    double ar, double ai,
    const double *a_dp, int32_t lda_i,
    const double *b_dp, int32_t ldb_i,
    double br, double bi,
    double *c_dp, int32_t ldc_i)
{
    if (!zgemm_enabled()) return 1;
    const char *cegEnv = std::getenv("QECANN_CEGTERG_ZGEMM");
    if (cegEnv && cegEnv[0] == '0') return 1;
    // Keep USPP Davidson subspace rotations in FP64 by default (ethr < 0.5) so psi and spsi
    // remain strictly S-consistent across multi-step BFGS relax; NC (ethr = 1.0) stays on 910C.
    double minEthr = get_ethr_profile().cegMin;
    if (minEthr > 0.0 && g_ceg_ethr < minEthr) return 1;

    char ca = static_cast<char>(ta >= 'a' && ta <= 'z' ? ta - 32 : ta);
    char cb = static_cast<char>(tb >= 'a' && tb <= 'z' ? tb - 32 : tb);
    if ((ca != 'C' && ca != 'N') || cb != 'N') return 1;
    if (ar != 1.0 || ai != 0.0) return 1;
    bool betaOne = (br == 1.0 && bi == 0.0);
    bool betaZero = (br == 0.0 && bi == 0.0);
    if (!betaOne && !betaZero) return 1;

    if (m_i < 16 || n_i < 16 || k_i < 16) return 1;
    const char *minEnv = std::getenv("QECANN_CEGTERG_MIN_MNK");
    int64_t minMnk = minEnv ? std::atoll(minEnv) : 50000000LL;
    int64_t M = m_i, N = n_i, K = k_i;
    if (M * N * K < minMnk) return 1;

    std::lock_guard<std::mutex> lk(g_vloc.mu);
    if (g_vloc.init() != 0) return 1;

    auto t0 = std::chrono::steady_clock::now();
    int64_t lda = lda_i, ldb = ldb_i, ldc = ldc_i;
    // Split-real layout: 100% sequential CPU reads & 50% less PCIe traffic for A
    // hZgA = [B_re(N,K), B_im(N,K)], hZgB = [A_re, A_im] (size 2*M*K)
    // dZgC = [C_re(N,M), C_im(N,M), T1(N,M), T2(N,M)]
    size_t nk = static_cast<size_t>(N) * static_cast<size_t>(K);
    size_t mk = static_cast<size_t>(M) * static_cast<size_t>(K);
    size_t nm = static_cast<size_t>(N) * static_cast<size_t>(M);
    if (g_vloc.ensureZgBufs(2 * nk, 4 * nm) != 0) return -2;
    if (g_vloc.ensureZgB(2 * mk) != 0) return -2;

    // Pack B (K, N) col-major -> B_re[N, K], B_im[N, K] sequentially
    float *hBre = g_vloc.hZgA;
    float *hBim = g_vloc.hZgA + nk;
    #pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < N; ++j) {
        float *rr = hBre + static_cast<size_t>(j) * K;
        float *ri = hBim + static_cast<size_t>(j) * K;
        const double *bj = b_dp + static_cast<size_t>(j * ldb) * 2;
        for (int64_t p = 0; p < K; ++p) {
            rr[p] = static_cast<float>(bj[2 * p]);
            ri[p] = static_cast<float>(bj[2 * p + 1]);
        }
    }

    // Pack A sequentially (stride-1 reads for both 'C' and 'N'!)
    float *hAre = g_vloc.hZgB;
    float *hAim = g_vloc.hZgB + mk;
    if (ca == 'C') {
        // A is (K, M) col-major -> A_re[M, K], A_im[M, K]
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < M; ++i) {
            float *rr = hAre + static_cast<size_t>(i) * K;
            float *ri = hAim + static_cast<size_t>(i) * K;
            const double *aiPtr = a_dp + static_cast<size_t>(i * lda) * 2;
            for (int64_t p = 0; p < K; ++p) {
                rr[p] = static_cast<float>(aiPtr[2 * p]);
                ri[p] = static_cast<float>(aiPtr[2 * p + 1]);
            }
        }
    } else {
        // A is (M, K) col-major -> A_re[K, M], A_im[K, M]
        #pragma omp parallel for schedule(static)
        for (int64_t p = 0; p < K; ++p) {
            float *rr = hAre + static_cast<size_t>(p) * M;
            float *ri = hAim + static_cast<size_t>(p) * M;
            const double *ap = a_dp + static_cast<size_t>(p * lda) * 2;
            for (int64_t i = 0; i < M; ++i) {
                rr[i] = static_cast<float>(ap[2 * i]);
                ri[i] = static_cast<float>(ap[2 * i + 1]);
            }
        }
    }

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dZgA, 2 * nk * sizeof(float), g_vloc.hZgA,
                               2 * nk * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));
    CHECK_ACL(aclrtMemcpyAsync(g_vloc.dZgB, 2 * mk * sizeof(float), g_vloc.hZgB,
                               2 * mk * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, g_vloc.stream));

    char *dBre = static_cast<char *>(g_vloc.dZgA);
    char *dBim = dBre + nk * sizeof(float);
    char *dAre = static_cast<char *>(g_vloc.dZgB);
    char *dAim = dAre + mk * sizeof(float);
    char *dCre = static_cast<char *>(g_vloc.dZgC);
    char *dCim = dCre + nm * sizeof(float);
    char *dT1  = dCim + nm * sizeof(float);
    char *dT2  = dT1  + nm * sizeof(float);

    if (ca == 'C') {
        // C_re = B_re * A_re^T + B_im * A_im^T; C_im = B_im * A_re^T - B_re * A_im^T
        if (g_vloc.mmNT(dBre, dAre, dT1, N, K, M) || g_vloc.mmNT(dBim, dAim, dT2, N, K, M) ||
            g_vloc.add(dT1, dT2, dCre, N, M)) return -5;
        if (g_vloc.mmNT(dBim, dAre, dT1, N, K, M) || g_vloc.mmNT(dBre, dAim, dT2, N, K, M) ||
            g_vloc.sub(dT1, dT2, dCim, N, M)) return -5;
    } else {
        // C_re = B_re * A_re - B_im * A_im; C_im = B_re * A_im + B_im * A_re
        if (g_vloc.mm(dBre, dAre, dT1, N, K, M) || g_vloc.mm(dBim, dAim, dT2, N, K, M) ||
            g_vloc.sub(dT1, dT2, dCre, N, M)) return -5;
        if (g_vloc.mm(dBre, dAim, dT1, N, K, M) || g_vloc.mm(dBim, dAre, dT2, N, K, M) ||
            g_vloc.add(dT1, dT2, dCim, N, M)) return -5;
    }

    CHECK_ACL(aclrtMemcpyAsync(g_vloc.hZgC, 2 * nm * sizeof(float), dCre,
                               2 * nm * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST, g_vloc.stream));
    CHECK_ACL(aclrtSynchronizeStream(g_vloc.stream));

    const float *hCre = g_vloc.hZgC;
    const float *hCim = g_vloc.hZgC + nm;
    if (betaOne) {
        #pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < N; ++j) {
            const float *rr = hCre + static_cast<size_t>(j) * M;
            const float *ri = hCim + static_cast<size_t>(j) * M;
            double *cj = c_dp + static_cast<size_t>(j * ldc) * 2;
            for (int64_t i = 0; i < M; ++i) {
                cj[2 * i] += static_cast<double>(rr[i]);
                cj[2 * i + 1] += static_cast<double>(ri[i]);
            }
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < N; ++j) {
            const float *rr = hCre + static_cast<size_t>(j) * M;
            const float *ri = hCim + static_cast<size_t>(j) * M;
            double *cj = c_dp + static_cast<size_t>(j * ldc) * 2;
            for (int64_t i = 0; i < M; ++i) {
                cj[2 * i] = static_cast<double>(rr[i]);
                cj[2 * i + 1] = static_cast<double>(ri[i]);
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    g_vloc.cegCalls++;
    g_vloc.cegTotMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

} // extern "C"
