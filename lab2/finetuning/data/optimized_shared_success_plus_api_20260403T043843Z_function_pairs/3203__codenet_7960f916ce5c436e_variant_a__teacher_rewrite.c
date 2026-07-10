/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3203
 * Dataset record id: teacher::codenet_7960f916ce5c436e_variant_a::grounded_direct_v1
 * sample_id: codenet_7960f916ce5c436e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
double apply_stride_binomial_update(const double *src, double *dst, int len, int stride, int n, int r, double threshold) {
    if (!src || !dst || len <= 0 || stride <= 0 || n < 0 || r < 0 || r > n) {
        return 0.0;
    }

    for (int i = 0; i < len; ++i) {
        dst[i] = src[i];
    }

    int k = r;
    if (k > n - k) {
        k = n - k;
    }

    double coeff = 1.0;
    if (k > 0) {
        double numerator = (double)n;
        double denominator = (double)k;

        for (int i = n - 1; i >= n - k + 1; --i) {
            numerator *= (double)i;
        }

        for (int i = 1; i < k; ++i) {
            denominator *= (double)i;
        }

        coeff = numerator / denominator;
    }

    double running_sum = 0.0;
    int count = 0;
    for (int idx = 0; idx < len; idx += stride) {
        double v = *(src + idx);
        running_sum += v;
        double running_mean = running_sum / (double)(count + 1);

        if (v > running_mean + threshold) {
            *(dst + idx) = v - coeff * 0.001;
        } else {
            *(dst + idx) = v + coeff * 0.0005;
        }
        count++;
    }

    double reduced = 0.0;
    for (int i = 0; i < len; ++i) {
        reduced += dst[i];
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double apply_stride_binomial_update(const double *src, double *dst, int len, int stride, int n, int r, double threshold)
{
    if (!src || !dst || len <= 0 || stride <= 0 || n < 0 || r < 0 || r > n) {
        return 0.0;
    }

    size_t ulen = (size_t)len;
    size_t off = 0;
    while (off < ulen) {
        size_t vl = __riscv_vsetvl_e64m8(ulen - off);
        vfloat64m8_t v = __riscv_vle64_v_f64m8(src + off, vl);
        __riscv_vse64_v_f64m8(dst + off, v, vl);
        off += vl;
    }

    int k = r;
    if (k > n - k) {
        k = n - k;
    }

    double coeff = 1.0;
    if (k > 0) {
        double numerator = (double)n;
        double denominator = (double)k;

        for (int i = n - 1; i >= n - k + 1; --i) {
            numerator *= (double)i;
        }

        for (int i = 1; i < k; ++i) {
            denominator *= (double)i;
        }

        coeff = numerator / denominator;
    }

    const double coeff_dec = coeff * 0.001;
    const double coeff_inc = coeff * 0.0005;

    double running_sum = 0.0;
    int count = 0;
    for (int idx = 0; idx < len; idx += stride) {
        double v = src[idx];
        running_sum += v;
        double running_mean = running_sum / (double)(count + 1);

        if (v > running_mean + threshold) {
            dst[idx] = v - coeff_dec;
        } else {
            dst[idx] = v + coeff_inc;
        }
        count++;
    }

    size_t vlmax = __riscv_vsetvl_e64m1(ulen);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= ulen; i += vlmax) {
        vfloat64m1_t v = __riscv_vle64_v_f64m1(dst + i, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vlmax);
    }

    size_t remain = ulen - i;
    if (remain) {
        size_t vl = __riscv_vsetvl_e64m1(remain);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(dst + i, vl);
        vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, v, vl);
        (void)__riscv_vsetvl_e64m1(vlmax);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
