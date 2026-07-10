/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3600
 * Dataset record id: teacher::codenet_8a6b7ab876480ca2_variant_a::grounded_direct_v1
 * sample_id: codenet_8a6b7ab876480ca2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
double find_strided_clip_level(const double *arr, int n, int stride, double target, double guess0, double guess1, int max_iter, double tolerance)
{
    if (arr == 0 || n <= 0 || stride <= 0 || max_iter <= 0 || tolerance < 0.0) {
        return -1.0;
    }

    int iter = 0;
    while (iter < max_iter) {
        double f0 = -target;
        double f1 = -target;

        int i = 0;
        while (i < n) {
            long offset = (long)i * (long)stride;
            double v = arr[offset];

            if (v > guess0) {
                f0 += v - guess0;
            }
            if (v > guess1) {
                f1 += v - guess1;
            }
            i++;
        }

        double denom = f1 - f0;
        double abs_denom = denom < 0.0 ? -denom : denom;
        if (abs_denom < 1e-15) {
            break;
        }

        double next = guess1 - f1 * (guess1 - guess0) / denom;
        double diff = next - guess1;
        if (diff < 0.0) {
            diff = -diff;
        }

        guess0 = guess1;
        guess1 = next;

        if (diff < tolerance) {
            return guess1;
        }

        iter++;
    }

    return guess1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double find_strided_clip_level(const double *arr, int n, int stride, double target, double guess0, double guess1, int max_iter, double tolerance)
{
    if (arr == 0 || n <= 0 || stride <= 0 || max_iter <= 0 || tolerance < 0.0) {
        return -1.0;
    }

    int iter = 0;
    while (iter < max_iter) {
        double f0 = -target;
        double f1 = -target;

        long stride_bytes = (long)stride * (long)sizeof(double);
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vsum0 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vsum1 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        size_t i = 0;
        while (i + vlmax <= (size_t)n) {
            const double *base = arr + (long)i * (long)stride;
            vfloat64m1_t v = __riscv_vlse64_v_f64m1(base, stride_bytes, vlmax);

            vfloat64m1_t diff0 = __riscv_vfsub_vf_f64m1(v, guess0, vlmax);
            vbool64_t m0 = __riscv_vmfgt_vf_f64m1_b64(v, guess0, vlmax);
            diff0 = __riscv_vmerge_vvm_f64m1(diff0, vzero, m0, vlmax);

            vfloat64m1_t diff1 = __riscv_vfsub_vf_f64m1(v, guess1, vlmax);
            vbool64_t m1 = __riscv_vmfgt_vf_f64m1_b64(v, guess1, vlmax);
            diff1 = __riscv_vmerge_vvm_f64m1(diff1, vzero, m1, vlmax);

            vsum0 = __riscv_vfadd_vv_f64m1(vsum0, diff0, vlmax);
            vsum1 = __riscv_vfadd_vv_f64m1(vsum1, diff1, vlmax);
            i += vlmax;
        }

        vfloat64m1_t red0 = __riscv_vfredusum_vs_f64m1_f64m1(vsum0, vzero, vlmax);
        vfloat64m1_t red1 = __riscv_vfredusum_vs_f64m1_f64m1(vsum1, vzero, vlmax);
        f0 += __riscv_vfmv_f_s_f64m1_f64(red0);
        f1 += __riscv_vfmv_f_s_f64m1_f64(red1);

        size_t rem = (size_t)n - i;
        if (rem) {
            size_t vl = __riscv_vsetvl_e64m1(rem);
            vfloat64m1_t tsum0 = __riscv_vfmv_v_f_f64m1(0.0, vl);
            vfloat64m1_t tsum1 = __riscv_vfmv_v_f_f64m1(0.0, vl);
            vfloat64m1_t tzero = __riscv_vfmv_v_f_f64m1(0.0, vl);

            const double *base = arr + (long)i * (long)stride;
            vfloat64m1_t v = __riscv_vlse64_v_f64m1(base, stride_bytes, vl);

            vfloat64m1_t diff0 = __riscv_vfsub_vf_f64m1(v, guess0, vl);
            vbool64_t m0 = __riscv_vmfgt_vf_f64m1_b64(v, guess0, vl);
            diff0 = __riscv_vmerge_vvm_f64m1(diff0, tzero, m0, vl);

            vfloat64m1_t diff1 = __riscv_vfsub_vf_f64m1(v, guess1, vl);
            vbool64_t m1 = __riscv_vmfgt_vf_f64m1_b64(v, guess1, vl);
            diff1 = __riscv_vmerge_vvm_f64m1(diff1, tzero, m1, vl);

            tsum0 = __riscv_vfadd_vv_f64m1(tsum0, diff0, vl);
            tsum1 = __riscv_vfadd_vv_f64m1(tsum1, diff1, vl);

            vfloat64m1_t tred0 = __riscv_vfredusum_vs_f64m1_f64m1(tsum0, tzero, vl);
            vfloat64m1_t tred1 = __riscv_vfredusum_vs_f64m1_f64m1(tsum1, tzero, vl);
            f0 += __riscv_vfmv_f_s_f64m1_f64(tred0);
            f1 += __riscv_vfmv_f_s_f64m1_f64(tred1);
        }

        double denom = f1 - f0;
        double abs_denom = denom < 0.0 ? -denom : denom;
        if (abs_denom < 1e-15) {
            break;
        }

        double next = guess1 - f1 * (guess1 - guess0) / denom;
        double diff = next - guess1;
        if (diff < 0.0) {
            diff = -diff;
        }

        guess0 = guess1;
        guess1 = next;

        if (diff < tolerance) {
            return guess1;
        }

        iter++;
    }

    return guess1;
}
