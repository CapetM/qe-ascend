#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

extern "C" {
int qecann_dft1d_batch(uint32_t batch, uint32_t n, int dir, float scale,
                       const float *in_re, const float *in_im,
                       float *out_re, float *out_im,
                       int warmup, int repeat, float *avg_kernel_ms);
int qecann_vloc_mul(uint32_t total_elems, float *psi_re, float *psi_im, const float *v,
                    int warmup, int repeat, float *avg_kernel_ms);
void qecann_fft_finalize();
}

static void run_dft_case(const char *label, uint32_t batch, uint32_t n, int dir, float scale)
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> inRe(batch * n), inIm(batch * n), outRe(batch * n), outIm(batch * n);
    for (size_t i = 0; i < inRe.size(); ++i) {
        inRe[i] = dist(rng);
        inIm[i] = dist(rng);
    }

    float ms = 0.0f;
    int rc = qecann_dft1d_batch(batch, n, dir, scale, inRe.data(), inIm.data(),
                                outRe.data(), outIm.data(), 5, 20, &ms);

    // Check first 8 sticks against FP64 reference
    double maxErr = 0.0;
    double sign = (dir >= 0 ? 1.0 : -1.0);
    uint32_t checkB = std::min(batch, 8u);
    for (uint32_t b = 0; b < checkB; ++b) {
        for (uint32_t j = 0; j < n; ++j) {
            double sr = 0.0, si = 0.0;
            for (uint32_t k = 0; k < n; ++k) {
                double ang = sign * 6.283185307179586476925286766559 * k * j / n;
                double c = std::cos(ang), s = std::sin(ang);
                double ar = inRe[b * n + k], ai = inIm[b * n + k];
                sr += ar * c - ai * s;
                si += ar * s + ai * c;
            }
            sr *= scale; si *= scale;
            double er = std::abs(outRe[b * n + j] - sr);
            double ei = std::abs(outIm[b * n + j] - si);
            maxErr = std::max(maxErr, std::max(er, ei));
        }
    }
    std::cout << label << " rc=" << rc
              << " batch=" << batch << " N=" << n
              << " kernel_ms=" << std::fixed << std::setprecision(4) << ms
              << " max_abs_err=" << std::scientific << std::setprecision(2) << maxErr
              << std::endl;
}

int main()
{
    std::cout << "=== QE (24, 24, 60) Smooth Grid Ascend 910C Operator Benchmark ===" << std::endl;
    std::cout << "--- Single band (1x) ---" << std::endl;
    run_dft_case("invFFT_z 1b", 24 * 24, 60, +1, 1.0f);
    run_dft_case("invFFT_y 1b", 24 * 60, 24, +1, 1.0f);
    run_dft_case("invFFT_x 1b", 24 * 60, 24, +1, 1.0f);
    run_dft_case("fwFFT_z  1b", 24 * 24, 60, -1, 1.0f / 60.0f);

    std::cout << "--- 12 bands batched (QE nbnd=12) ---" << std::endl;
    run_dft_case("invFFT_z 12b", 12 * 24 * 24, 60, +1, 1.0f);
    run_dft_case("invFFT_y 12b", 12 * 24 * 60, 24, +1, 1.0f);
    run_dft_case("invFFT_x 12b", 12 * 24 * 60, 24, +1, 1.0f);

    uint32_t n3d = 24 * 24 * 60;
    std::vector<float> pr(n3d, 1.25f), pi(n3d, -0.75f), v(n3d, 0.5f);
    float vms = 0.0f;
    qecann_vloc_mul(n3d, pr.data(), pi.data(), v.data(), 5, 20, &vms);
    double ref_pr = 1.25 * std::pow(0.5, 25);
    double ref_pi = -0.75 * std::pow(0.5, 25);
    std::cout << "vloc_mul (34560) kernel_ms=" << std::fixed << std::setprecision(4) << vms
              << " err=" << std::scientific << std::setprecision(2)
              << std::max(std::abs(pr[0] - ref_pr), std::abs(pi[0] - ref_pi)) << std::endl;

    qecann_fft_finalize();
    return 0;
}
