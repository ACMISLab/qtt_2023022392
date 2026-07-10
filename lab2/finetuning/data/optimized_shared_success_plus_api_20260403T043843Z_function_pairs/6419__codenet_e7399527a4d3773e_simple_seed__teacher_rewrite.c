/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6419
 * Dataset record id: teacher::codenet_e7399527a4d3773e_simple_seed::skeleton_first_v1
 * sample_id: codenet_e7399527a4d3773e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double codenet_simple_seed_fp_v1_simple_seed(int N, double X, const double *restrict cxs) {
    if (N <= 0) return 0.0;

    double ans = 1.0 / 0.0;
    for (int k = 1; k <= N; ++k) {
        double cAns = X * (double)k;
        int iters = (N + k - 1) / k;

        for (int i = 0; i < iters; ++i) {
            long long b = (long long)N - (long long)k * (long long)i - 1;
            double clen = (b - k >= 0) ? (cxs[b] - cxs[b - k]) : cxs[b];
            double w = (i == 0) ? 5.0 : (2.0 * (double)(i + 1) + 1.0);
            cAns += clen * w;
        }

        if (cAns < ans) ans = cAns;
    }

    return ans + X * (double)N;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(int N, double X, const double *restrict cxs)
{
    if (N <= 0) return 0.0;

    const long long Nm1 = (long long)N - 1;
    double ans = 1.0 / 0.0;

    for (int k = 1; k <= N; ++k) {
        double cAns = X * (double)k;

        const int main_iters = (N - 1) / k;
        const long long kk = (long long)k;

        {
            const long long b0 = Nm1;
            const double clen0 = (b0 - kk >= 0) ? (cxs[b0] - cxs[b0 - kk]) : cxs[b0];
            cAns += clen0 * 5.0;
        }

        if (main_iters > 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(main_iters - 1));
            const ptrdiff_t stride_bytes = -(ptrdiff_t)k * (ptrdiff_t)sizeof(double);
            const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);

            vfloat64m1_t vacc = vzero;

            int i = 1;
            for (; i + (int)vl <= main_iters; i += (int)vl) {
                const long long b_start = Nm1 - (long long)k * (long long)i;

                const vfloat64m1_t vb = __riscv_vlse64_v_f64m1(cxs + b_start, stride_bytes, vl);
                const vfloat64m1_t vbk = __riscv_vlse64_v_f64m1(cxs + (b_start - kk), stride_bytes, vl);
                const vfloat64m1_t vclen = __riscv_vfsub_vv_f64m1(vb, vbk, vl);

                const vuint64m1_t vi = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);
                const vfloat64m1_t vif = __riscv_vfcvt_f_xu_v_f64m1(vi, vl);
                const vfloat64m1_t vw =
                    __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vif, 2.0, vl), 3.0, vl);

                vacc = __riscv_vfmacc_vv_f64m1(vacc, vclen, vw, vl);
            }

            const vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vl);
            cAns += __riscv_vfmv_f_s_f64m1_f64(vsum);

            for (; i < main_iters; ++i) {
                const long long b = Nm1 - (long long)k * (long long)i;
                const double clen = cxs[b] - cxs[b - kk];
                const double w = 2.0 * (double)i + 3.0;
                cAns += clen * w;
            }
        } else if (main_iters == 1) {
            /* no vector body; scalar remainder handles i=1 */
        }

        if (main_iters > 0) {
            const long long r = Nm1 - (long long)k * (long long)main_iters;
            cAns += cxs[r] * (2.0 * (double)main_iters + 3.0);
        }

        if (cAns < ans) ans = cAns;
    }

    return ans + X * (double)N;
}
