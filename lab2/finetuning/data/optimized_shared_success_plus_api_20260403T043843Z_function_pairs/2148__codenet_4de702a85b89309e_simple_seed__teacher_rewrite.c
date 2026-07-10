/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2148
 * Dataset record id: teacher::codenet_4de702a85b89309e_simple_seed::grounded_direct_v1
 * sample_id: codenet_4de702a85b89309e_simple_seed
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
long long codenet_simple_seed_fp_v1(const float *restrict a, const float *restrict b, int len, long long n)
{
    long long res = n;

    long long m0 = n & 1023LL;
    double scale0 = 1.0 + (double)m0 * 1e-6;
    double bestScore = 0.0;
    for (int i = 0; i < len; ++i) {
        double v = (double)a[i] * scale0 + (double)b[i];
        bestScore += v * v;
    }

    long long tenPower = 1LL;
    while (n / tenPower >= 1LL) {
        tenPower *= 10LL;
        long long cand = tenPower * (n / tenPower + 1LL) - 1LL;

        long long m = cand & 1023LL;
        double scale = 1.0 + (double)m * 1e-6;
        double score = 0.0;
        for (int i = 0; i < len; ++i) {
            double v = (double)a[i] * scale + (double)b[i];
            score += v * v;
        }

        if (bestScore > score) {
            res = cand;
            bestScore = score;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long codenet_simple_seed_fp_v1(const float *restrict a, const float *restrict b, int len, long long n)
{
    long long res = n;

    long long m0 = n & 1023LL;
    double scale0 = 1.0 + (double)m0 * 1e-6;
    double bestScore = 0.0;
    size_t vlmax = 0;
    if (len > 0) {
        vlmax = __riscv_vsetvl_e32m1((size_t)len);
    }

    if (len > 0) {
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
        for (int i = 0; i < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
            vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);

            vfloat64m2_t va64 = __riscv_vfwcvt_f_f_v_f64m2(va, vl);
            vfloat64m2_t vb64 = __riscv_vfwcvt_f_f_v_f64m2(vb, vl);
            vfloat64m2_t vv = __riscv_vfmacc_vf_f64m2(vb64, scale0, va64, vl);
            vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vv, vv, vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, vsq, vl);

            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
        bestScore = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    long long tenPower = 1LL;
    while (n / tenPower >= 1LL) {
        tenPower *= 10LL;
        long long cand = tenPower * (n / tenPower + 1LL) - 1LL;

        long long m = cand & 1023LL;
        double scale = 1.0 + (double)m * 1e-6;
        double score = 0.0;

        if (len > 0) {
            vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
            for (int i = 0; i < len; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
                vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
                vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);

                vfloat64m2_t va64 = __riscv_vfwcvt_f_f_v_f64m2(va, vl);
                vfloat64m2_t vb64 = __riscv_vfwcvt_f_f_v_f64m2(vb, vl);
                vfloat64m2_t vv = __riscv_vfmacc_vf_f64m2(vb64, scale, va64, vl);
                vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vv, vv, vl);
                vacc = __riscv_vfadd_vv_f64m2(vacc, vsq, vl);

                i += (int)vl;
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
            score = __riscv_vfmv_f_s_f64m1_f64(vred);
        }

        if (bestScore > score) {
            res = cand;
            bestScore = score;
        }
    }

    return res;
}
