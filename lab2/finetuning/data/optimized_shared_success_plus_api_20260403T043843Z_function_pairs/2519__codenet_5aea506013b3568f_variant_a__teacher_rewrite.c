/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2519
 * Dataset record id: teacher::codenet_5aea506013b3568f_variant_a::grounded_direct_v1
 * sample_id: codenet_5aea506013b3568f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int stride_selective_insert_reduce(const int *src, int n, int stride, int *best, int k, int clip, long long *out_sum) {
    int count = 0;
    int idx = 0;
    long long sum = 0;

    if (out_sum != 0) {
        *out_sum = 0;
    }
    if (src == 0 || best == 0 || out_sum == 0 || n <= 0 || k <= 0 || stride <= 0) {
        return 0;
    }

    while (idx < n) {
        int value = src[idx];

        if (count < k) {
            int j = count - 1;
            while (j >= 0 && value < best[j]) {
                best[j + 1] = best[j];
                j--;
            }
            best[j + 1] = value;
            count++;
        } else if (value < best[k - 1]) {
            int j = k - 2;
            while (j >= 0 && value < best[j]) {
                best[j + 1] = best[j];
                j--;
            }
            best[j + 1] = value;
        }

        idx += stride;
    }

    idx = 0;
    while (idx < count) {
        int v = best[idx];
        sum += (v < clip) ? v : clip;
        idx++;
    }

    *out_sum = sum;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_selective_insert_reduce(const int *src, int n, int stride, int *best, int k, int clip, long long *out_sum)
{
    int count = 0;
    long long sum = 0;

    if (out_sum != 0) {
        *out_sum = 0;
    }
    if (src == 0 || best == 0 || out_sum == 0 || n <= 0 || k <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0; idx < n; idx += stride) {
        int value = src[idx];

        if (count < k) {
            int j = count - 1;
            while (j >= 0 && value < best[j]) {
                best[j + 1] = best[j];
                j--;
            }
            best[j + 1] = value;
            count++;
        } else if (value < best[k - 1]) {
            int j = k - 2;
            while (j >= 0 && value < best[j]) {
                best[j + 1] = best[j];
                j--;
            }
            best[j + 1] = value;
        }
    }

    if (count > 0) {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vbest = __riscv_vle32_v_i32m1((const int32_t *)(best + i), vl);
            vint32m1_t vclip = __riscv_vmin_vx_i32m1(vbest, clip, vl);
            vint64m2_t w = __riscv_vwadd_vx_i64m2(vclip, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
            i += (int)vl;
        }

        __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        sum = __riscv_vmv_x_s_i64m1_i64(red);
    }

    *out_sum = sum;
    return count;
}
