/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4227
 * Dataset record id: teacher::codenet_a22ef87a65f48333_variant_a::grounded_direct_v1
 * sample_id: codenet_a22ef87a65f48333_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int build_stride_profile(const int *src, int n, int stride, int threshold, long long *profile, long long *total)
{
    if (src == 0 || profile == 0 || total == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long th = threshold < 0 ? -(long long)threshold : (long long)threshold;
    int out_len = 0;
    long long sum = 0;

    for (int i = 0; i < n; i += stride) {
        long long v = src[i];
        long long abs_v = v < 0 ? -v : v;
        long long mapped;

        if (abs_v > th) {
            long long d = abs_v - th;
            mapped = d * d;
        } else if (out_len > 0) {
            mapped = profile[out_len - 1] + abs_v;
        } else {
            mapped = abs_v;
        }

        if ((out_len & 1) != 0 && mapped > th) {
            mapped -= th;
        }

        profile[out_len] = mapped;
        sum += mapped;
        out_len++;
    }

    *total = sum;
    return out_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_profile(const int *src, int n, int stride, int threshold, long long *profile, long long *total)
{
    if (src == 0 || profile == 0 || total == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long th = threshold < 0 ? -(long long)threshold : (long long)threshold;
    int out_len = 0;

    for (int i = 0; i < n; i += stride) {
        long long v = src[i];
        long long abs_v = v < 0 ? -v : v;
        long long mapped;

        if (abs_v > th) {
            long long d = abs_v - th;
            mapped = d * d;
        } else if (out_len > 0) {
            mapped = profile[out_len - 1] + abs_v;
        } else {
            mapped = abs_v;
        }

        if ((out_len & 1) != 0 && mapped > th) {
            mapped -= th;
        }

        profile[out_len] = mapped;
        out_len++;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)out_len);
    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int idx = 0; idx < out_len;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(out_len - idx));
        vint64m1_t v = __riscv_vle64_v_i64m1((const int64_t *)(profile + idx), vl);
        vsum = __riscv_vadd_vv_i64m1(vsum, v, vl);
        idx += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum, vzero, vlmax);
    *total = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    return out_len;
}
