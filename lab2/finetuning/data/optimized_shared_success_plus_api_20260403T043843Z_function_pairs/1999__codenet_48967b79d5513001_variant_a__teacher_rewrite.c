/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1999
 * Dataset record id: teacher::codenet_48967b79d5513001_variant_a::grounded_direct_v1
 * sample_id: codenet_48967b79d5513001_variant_a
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
int select_stride_window_score(const int *data, int n, int stride, int window, int threshold, int *best_index) {
    if (stride <= 0) {
        stride = 1;
    }
    if (window <= 0) {
        window = 1;
    }

    int best_score = 0;
    int best_pos = -1;
    int initialized = 0;

    for (int start = 0; start < n; start += stride) {
        int score = 0;
        int end = start + window;
        if (end > n) {
            end = n;
        }

        for (int i = start; i < end; ++i) {
            int v = data[i];
            if (v >= threshold) {
                score += v - threshold;
            } else {
                score -= threshold - v;
            }
        }

        if (!initialized || score > best_score) {
            best_score = score;
            best_pos = start;
            initialized = 1;
        }
    }

    if (best_index != 0) {
        *best_index = best_pos;
    }
    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_window_score(const int *data, int n, int stride, int window, int threshold, int *best_index)
{
    if (stride <= 0) {
        stride = 1;
    }
    if (window <= 0) {
        window = 1;
    }

    int best_score = 0;
    int best_pos = -1;
    int initialized = 0;

    for (int start = 0; start < n; start += stride) {
        int end = start + window;
        if (end > n) {
            end = n;
        }

        int len = end - start;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + start + i), vl);
            v = __riscv_vsub_vx_i32m1(v, threshold, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t sum_buf[1];
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(sum_buf, vred, vl1);
        int score = (int)sum_buf[0];

        if (!initialized || score > best_score) {
            best_score = score;
            best_pos = start;
            initialized = 1;
        }
    }

    if (best_index != 0) {
        *best_index = best_pos;
    }
    return best_score;
}
