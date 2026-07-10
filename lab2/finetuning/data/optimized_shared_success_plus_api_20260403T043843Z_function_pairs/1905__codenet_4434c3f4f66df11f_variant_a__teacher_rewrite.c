/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1905
 * Dataset record id: teacher::codenet_4434c3f4f66df11f_variant_a::grounded_direct_v1
 * sample_id: codenet_4434c3f4f66df11f_variant_a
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
int strided_gain_score(const int *arr, int n, int stride, int threshold) {
    if (arr == 0 || n <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int sum_selected = 0;
    int best_gain = -1000000000;
    int has_pair = 0;

    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int min_seen = *(arr + offset);

        for (int i = offset + stride; i < n; i += stride) {
            int value = *(arr + i);
            int gain = value - min_seen;
            has_pair = 1;

            if (gain > best_gain) {
                best_gain = gain;
            }
            if (gain > threshold) {
                sum_selected += gain;
            }
            if (value < min_seen) {
                min_seen = value;
            }
        }
    }

    if (!has_pair || best_gain <= 0) {
        return sum_selected;
    }
    return sum_selected + best_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_gain_score(const int *arr, int n, int stride, int threshold)
{
    if (arr == 0 || n <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (stride >= n) {
        return 0;
    }

    const int sentinel = -1000000000;
    int sum_selected = 0;
    int best_gain = sentinel;

    for (int base = 0; base < stride; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - base));
        vint32m1_t v_min = __riscv_vle32_v_i32m1((const int32_t *)(arr + base), vl);
        vint32m1_t v_best = __riscv_vmv_v_x_i32m1(sentinel, vl);
        vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int idx = base + stride; idx < n; idx += stride) {
            int remaining = n - idx;
            if (remaining <= 0) {
                break;
            }
            size_t vl_step = (size_t)remaining < vl ? (size_t)remaining : vl;

            vint32m1_t v_val = __riscv_vle32_v_i32m1((const int32_t *)(arr + idx), vl_step);
            vint32m1_t v_gain = __riscv_vsub_vv_i32m1(v_val, v_min, vl_step);

            v_best = __riscv_vmax_vv_i32m1(v_best, v_gain, vl_step);

            vbool32_t m_add = __riscv_vmsgt_vx_i32m1_b32(v_gain, threshold, vl_step);
            v_sum = __riscv_vadd_vv_i32m1_m(m_add, v_sum, v_gain, vl_step);

            v_min = __riscv_vmin_vv_i32m1(v_min, v_val, vl_step);
        }

        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_sum_red = __riscv_vredsum_vs_i32m1_i32m1(v_sum, v_zero, vl);
        int32_t sum_chunk = 0;
        __riscv_vse32_v_i32m1(&sum_chunk, v_sum_red, 1);
        sum_selected += (int)sum_chunk;

        vint32m1_t v_best_init = __riscv_vmv_v_x_i32m1(sentinel, vl);
        vint32m1_t v_best_red = __riscv_vredmax_vs_i32m1_i32m1(v_best, v_best_init, vl);
        int32_t best_chunk = 0;
        __riscv_vse32_v_i32m1(&best_chunk, v_best_red, 1);
        if ((int)best_chunk > best_gain) {
            best_gain = (int)best_chunk;
        }

        base += (int)vl;
    }

    if (best_gain <= 0) {
        return sum_selected;
    }
    return sum_selected + best_gain;
}
