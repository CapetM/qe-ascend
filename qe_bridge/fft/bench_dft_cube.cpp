#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mm.h"

constexpr double TWO_PI = 6.283185307179586476925286766559;

#define ACL_CHECK(call)                                                     \
    do {                                                                    \
        aclError _rc = (call);                                              \
        if (_rc != ACL_SUCCESS) {                                           \
            std::cerr << "[ACL Error] " << #call << " rc=" << _rc << "\n";  \
            return 1;                                                       \
        }                                                                   \
    } while (0)

static aclTensor *create_2d_tensor(void *devPtr, int64_t rows, int64_t cols, aclDataType dt)
{
    int64_t shape[2] = {rows, cols};
    int64_t strides[2] = {cols, 1};
    return aclCreateTensor(shape, 2, dt, strides, 0, aclFormat::ACL_FORMAT_ND, shape, 2, devPtr);
}

static int run_cube_dft(const char *label, uint32_t batch, uint32_t n, int dir, float scale,
                        int8_t cubeMathType, aclrtStream stream, aclrtEvent evS, aclrtEvent evE)
{
    int64_t M = batch;
    int64_t K = 2 * n;
    int64_t N = 2 * n;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hXre(batch * n), hXim(batch * n);
    std::vector<float> hA(M * K), hB(K * N), hC(M * N, 0.0f);

    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t k = 0; k < n; ++k) {
            float xr = dist(rng), xi = dist(rng);
            hXre[b * n + k] = xr;
            hXim[b * n + k] = xi;
            hA[static_cast<size_t>(b) * K + k] = xr;
            hA[static_cast<size_t>(b) * K + (n + k)] = -xi;
        }
    }

    // Block twiddle B = [[W_re, W_im], [W_im, -W_re]] * scale
    double sign = (dir >= 0 ? 1.0 : -1.0);
    for (uint32_t k = 0; k < n; ++k) {
        for (uint32_t j = 0; j < n; ++j) {
            double ang = sign * TWO_PI * static_cast<double>(k) * static_cast<double>(j) / static_cast<double>(n);
            float wr = static_cast<float>(std::cos(ang) * scale);
            float wi = static_cast<float>(std::sin(ang) * scale);
            hB[static_cast<size_t>(k) * N + j] = wr;
            hB[static_cast<size_t>(k) * N + (n + j)] = wi;
            hB[static_cast<size_t>(n + k) * N + j] = wi;
            hB[static_cast<size_t>(n + k) * N + (n + j)] = -wr;
        }
    }

    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *workspace = nullptr;
    size_t bA = hA.size() * sizeof(float);
    size_t bB = hB.size() * sizeof(float);
    size_t bC = hC.size() * sizeof(float);
    ACL_CHECK(aclrtMalloc(&dA, bA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dB, bB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dC, bC, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(dA, bA, hA.data(), bA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dB, bB, hB.data(), bB, ACL_MEMCPY_HOST_TO_DEVICE));

    aclTensor *tA = create_2d_tensor(dA, M, K, ACL_FLOAT);
    aclTensor *tB = create_2d_tensor(dB, K, N, ACL_FLOAT);
    aclTensor *tC = create_2d_tensor(dC, M, N, ACL_FLOAT);

    uint64_t wsSize = 0;
    aclOpExecutor *exec = nullptr;
    ACL_CHECK(aclnnMmGetWorkspaceSize(tA, tB, tC, cubeMathType, &wsSize, &exec));
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // Warmup (note: executor must be freshly fetched per aclnnMm call in CANN)
    ACL_CHECK(aclnnMm(workspace, wsSize, exec, stream));
    ACL_CHECK(aclrtSynchronizeStream(stream));
    for (int i = 0; i < 4; ++i) {
        ACL_CHECK(aclnnMmGetWorkspaceSize(tA, tB, tC, cubeMathType, &wsSize, &exec));
        ACL_CHECK(aclnnMm(workspace, wsSize, exec, stream));
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    const int reps = 20;
    float totalMs = 0.0f;
    for (int i = 0; i < reps; ++i) {
        ACL_CHECK(aclnnMmGetWorkspaceSize(tA, tB, tC, cubeMathType, &wsSize, &exec));
        ACL_CHECK(aclrtRecordEvent(evS, stream));
        ACL_CHECK(aclnnMm(workspace, wsSize, exec, stream));
        ACL_CHECK(aclrtRecordEvent(evE, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        float ms = 0.0f;
        ACL_CHECK(aclrtEventElapsedTime(&ms, evS, evE));
        totalMs += ms;
    }
    float avgMs = totalMs / static_cast<float>(reps);
    ACL_CHECK(aclrtMemcpy(hC.data(), bC, dC, bC, ACL_MEMCPY_DEVICE_TO_HOST));

    // Verify first 8 sticks against FP64 reference
    double maxErr = 0.0;
    uint32_t checkB = std::min(batch, 8u);
    for (uint32_t b = 0; b < checkB; ++b) {
        for (uint32_t j = 0; j < n; ++j) {
            double sr = 0.0, si = 0.0;
            for (uint32_t k = 0; k < n; ++k) {
                double ang = sign * TWO_PI * static_cast<double>(k) * static_cast<double>(j) / static_cast<double>(n);
                double c = std::cos(ang), s = std::sin(ang);
                double ar = hXre[b * n + k], ai = hXim[b * n + k];
                sr += ar * c - ai * s;
                si += ar * s + ai * c;
            }
            sr *= scale; si *= scale;
            maxErr = std::max(maxErr, std::abs(hC[static_cast<size_t>(b) * N + j] - sr));
            maxErr = std::max(maxErr, std::abs(hC[static_cast<size_t>(b) * N + n + j] - si));
        }
    }

    std::cout << label
              << " cubeType=" << static_cast<int>(cubeMathType)
              << " [" << M << "x" << K << "]x[" << K << "x" << N << "]"
              << " kernel_ms=" << std::fixed << std::setprecision(4) << avgMs
              << " per_band_ms=" << std::fixed << std::setprecision(4) << (avgMs / 12.0f)
              << " max_abs_err=" << std::scientific << std::setprecision(2) << maxErr
              << std::endl;

    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    if (workspace) aclrtFree(workspace);
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC);
    return 0;
}

int main()
{
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    aclrtEvent evS = nullptr, evE = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    ACL_CHECK(aclrtCreateEvent(&evS));
    ACL_CHECK(aclrtCreateEvent(&evE));

    std::cout << "=== Ascend 910C Cube Core (aclnnMm) 1-Call Complex DFT1D (QE 24x24x60, nbnd=12) ===" << std::endl;
    for (int8_t mt : {int8_t(0), int8_t(1)}) {
        run_cube_dft("invFFT_z 12b", 12 * 24 * 24, 60, +1, 1.0f, mt, stream, evS, evE);
        run_cube_dft("invFFT_y 12b", 12 * 24 * 60, 24, +1, 1.0f, mt, stream, evS, evE);
        run_cube_dft("invFFT_x 12b", 12 * 24 * 60, 24, +1, 1.0f, mt, stream, evS, evE);
    }

    aclrtDestroyEvent(evS);
    aclrtDestroyEvent(evE);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
