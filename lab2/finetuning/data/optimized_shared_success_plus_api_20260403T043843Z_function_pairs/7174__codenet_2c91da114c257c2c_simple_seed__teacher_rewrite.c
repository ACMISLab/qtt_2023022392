/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7174
 * Dataset record id: teacher::codenet_2c91da114c257c2c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2c91da114c257c2c_simple_seed
 * split: val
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
void codenet_simple_seed_fp_v1_simple_seed(int N,
                                          const double *restrict T,
                                          const double *restrict V,
                                          double *restrict ans,
                                          int tsum2)
{
    double s = 0.0;

    for (int i = 0; i < N; ++i) {
        double t = s + T[i];
        int s2 = (int)(s * 2.0 + (s >= 0.0 ? 0.5 : -0.5));
        int t2 = (int)(t * 2.0 + (t >= 0.0 ? 0.5 : -0.5));
        double vi = V[i];

        for (int k = 0; k <= tsum2; ++k) {
            double x = 0.5 * (double)k;
            double best = ans[k];

            double c1 = vi + s - x;
            best = (k <= s2 && c1 < best) ? c1 : best;

            double c2 = vi + x - t;
            best = (k >= t2 && c2 < best) ? c2 : best;

            best = (k >= s2 && k <= t2 && vi < best) ? vi : best;

            ans[k] = best;
        }

        s = t;
    }

    double ss = 0.0;
    (void)ss;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(int N,
                                          const double *restrict T,
                                          const double *restrict V,
                                          double *restrict ans,
                                          int tsum2)
{
    double s = 0.0;

    if (N <= 0 || tsum2 < 0) {
        double ss = 0.0;
        (void)ss;
        return;
    }

    for (int i = 0; i < N; ++i) {
        double t = s + T[i];
        int s2 = (int)(s * 2.0 + (s >= 0.0 ? 0.5 : -0.5));
        int t2 = (int)(t * 2.0 + (t >= 0.0 ? 0.5 : -0.5));
        double vi = V[i];

        double vi_plus_s = vi + s;
        double vi_minus_t = vi - t;

        for (int k = 0; k <= tsum2;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(tsum2 + 1 - k));

            vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            vuint64m1_t kk = __riscv_vadd_vx_u64m1(vid, (uint64_t)k, vl);

            vfloat64m1_t kf = __riscv_vfcvt_f_xu_v_f64m1(kk, vl);
            vfloat64m1_t x = __riscv_vfmul_vf_f64m1(kf, 0.5, vl);

            vfloat64m1_t best = __riscv_vle64_v_f64m1(ans + k, vl);

            vfloat64m1_t vc1 = __riscv_vfsub_vv_f64m1(__riscv_vfmv_v_f_f64m1(vi_plus_s, vl), x, vl);
            if (s2 >= 0) {
                vbool64_t m1 = __riscv_vmsleu_vx_u64m1_b64(kk, (uint64_t)s2, vl);
                best = __riscv_vfmin_vv_f64m1_m(m1, best, vc1, vl);
            }

            vfloat64m1_t vc2 = __riscv_vfadd_vv_f64m1(__riscv_vfmv_v_f_f64m1(vi_minus_t, vl), x, vl);
            if (t2 <= 0) {
                best = __riscv_vfmin_vv_f64m1(best, vc2, vl);
            } else {
                vbool64_t m2 = __riscv_vmsgeu_vx_u64m1_b64(kk, (uint64_t)t2, vl);
                best = __riscv_vfmin_vv_f64m1_m(m2, best, vc2, vl);
            }

            if (t2 >= 0) {
                uint64_t low = (s2 <= 0) ? 0u : (uint64_t)s2;
                uint64_t high = (uint64_t)t2;
                if (low <= high) {
                    vbool64_t mlo = (low == 0u) ? __riscv_vmsne_vx_u64m1_b64(kk, (uint64_t)-1, vl)
                                               : __riscv_vmsgeu_vx_u64m1_b64(kk, low, vl);
                    vbool64_t mhi = __riscv_vmsleu_vx_u64m1_b64(kk, high, vl);
                    vbool64_t m3 = __riscv_vmand_mm_b64(mlo, mhi, vl);
                    best = __riscv_vfmin_vf_f64m1_m(m3, best, vi, vl);
                }
            }

            __riscv_vse64_v_f64m1(ans + k, best, vl);
            k += (int)vl;
        }

        s = t;
    }

    double ss = 0.0;
    (void)ss;
}
