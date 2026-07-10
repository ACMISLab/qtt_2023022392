/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1338
 * Dataset record id: teacher::codenet_2fd00440459faf11_variant_a::grounded_direct_v1
 * sample_id: codenet_2fd00440459faf11_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int partition_stride_monotonic_score(const int *src, int n, int stride, int pivot,
                                     int *left, int left_cap, int *right, int right_cap) {
    if (n <= 0 || stride <= 0 || left_cap < 0 || right_cap < 0) {
        return 0;
    }

    int l = 0;
    int r = 0;
    int penalty = 0;

    for (int i = 0; i < n; i += stride) {
        int v = src[i];

        if (v <= pivot) {
            if (l < left_cap) {
                left[l] = v;
                if (l > 0 && left[l] < left[l - 1]) {
                    penalty += left[l - 1] - left[l];
                    left[l] = left[l - 1];
                }
                l++;
            } else {
                penalty += pivot - v;
            }
        } else {
            if (r < right_cap) {
                right[r] = v;
                if (r > 0 && right[r] < right[r - 1]) {
                    penalty += right[r - 1] - right[r];
                    right[r] = right[r - 1];
                }
                r++;
            } else {
                penalty += v - pivot;
            }
        }
    }

    int score = 0;
    int k = 0;
    while (k < l && k < r) {
        score += right[k] - left[k];
        k++;
    }

    for (int i = k; i < l; ++i) {
        score -= left[i];
    }
    for (int i = k; i < r; ++i) {
        score += right[i];
    }

    return score - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_monotonic_score(const int *src, int n, int stride, int pivot, int *left, int left_cap, int *right, int right_cap)
{
    if (n <= 0 || stride <= 0 || left_cap < 0 || right_cap < 0) {
        return 0;
    }

    int l = 0;
    int r = 0;
    int penalty = 0;

    for (int i = 0; i < n; i += stride) {
        int v = src[i];

        if (v <= pivot) {
            if (l < left_cap) {
                int cur = v;
                if (l > 0 && cur < left[l - 1]) {
                    penalty += left[l - 1] - cur;
                    cur = left[l - 1];
                }
                left[l++] = cur;
            } else {
                penalty += pivot - v;
            }
        } else {
            if (r < right_cap) {
                int cur = v;
                if (r > 0 && cur < right[r - 1]) {
                    penalty += right[r - 1] - cur;
                    cur = right[r - 1];
                }
                right[r++] = cur;
            } else {
                penalty += v - pivot;
            }
        }
    }

    int64_t sum_left = 0;
    if (l > 0) {
        const int32_t *p = (const int32_t *)left;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        int idx = 0;
        while (idx < l) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
            vint64m2_t w = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
            idx += (int)vl;
        }
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        __riscv_vse64_v_i64m1(&sum_left, red, 1);
    }

    int64_t sum_right = 0;
    if (r > 0) {
        const int32_t *p = (const int32_t *)right;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)r);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        int idx = 0;
        while (idx < r) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r - idx));
            vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
            vint64m2_t w = __riscv_vwadd_vx_i64m2(v, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, w, vl);
            idx += (int)vl;
        }
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        __riscv_vse64_v_i64m1(&sum_right, red, 1);
    }

    int64_t score = sum_right - sum_left;
    return (int)(score - (int64_t)penalty);
}
