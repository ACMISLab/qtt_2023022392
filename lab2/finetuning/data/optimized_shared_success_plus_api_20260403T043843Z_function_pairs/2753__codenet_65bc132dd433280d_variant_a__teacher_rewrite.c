/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2753
 * Dataset record id: teacher::codenet_65bc132dd433280d_variant_a::grounded_direct_v1
 * sample_id: codenet_65bc132dd433280d_variant_a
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
int select_and_reduce_strided(const int *input, int n, int stride, int threshold, int *buffer) {
    if (!input || !buffer || n <= 0 || stride <= 0) {
        return 0;
    }
    if (threshold < 0) {
        threshold = 0;
    }

    int out_len = 0;
    int running_penalty = 0;
    int score = 0;

    for (int i = 0; i < n; i += stride) {
        const int *p = input + i;
        int v = *p - running_penalty;

        if (v >= threshold) {
            buffer[out_len++] = v;
            score += v;
            running_penalty = (running_penalty + 1) / 2;
        } else {
            running_penalty += (threshold - v);
            if (running_penalty > threshold * 4) {
                running_penalty = threshold * 4;
            }
        }
    }

    for (int i = 1; i < out_len; ++i) {
        if (buffer[i] < buffer[i - 1]) {
            buffer[i] = buffer[i - 1] - 1;
        }
        if (buffer[i] < 0) {
            buffer[i] = 0;
        }
        score -= buffer[i] / 3;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_and_reduce_strided(const int *input, int n, int stride, int threshold, int *buffer)
{
    if (!input || !buffer || n <= 0 || stride <= 0) {
        return 0;
    }
    if (threshold < 0) {
        threshold = 0;
    }

    int out_len = 0;
    int running_penalty = 0;
    int score = 0;

    for (int i = 0; i < n; i += stride) {
        int v = input[i] - running_penalty;
        if (v >= threshold) {
            buffer[out_len++] = v;
            score += v;
            running_penalty = (running_penalty + 1) / 2;
        } else {
            running_penalty += (threshold - v);
            if (running_penalty > threshold * 4) {
                running_penalty = threshold * 4;
            }
        }
    }

    for (int i = 1; i < out_len; ++i) {
        int v = buffer[i];
        if (v < buffer[i - 1]) {
            v = buffer[i - 1] - 1;
        }
        if (v < 0) {
            v = 0;
        }
        buffer[i] = v;
    }

    if (out_len > 1) {
        size_t n_pen = (size_t)(out_len - 1);
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        size_t vec_n = (n_pen / vlmax) * vlmax;

        const int32_t *p = (const int32_t *)(buffer + 1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (size_t off = 0; off < vec_n; off += vlmax) {
            (void)__riscv_vsetvl_e32m1(vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1(p + off, vlmax);
            v = __riscv_vdiv_vx_i32m1(v, 3, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

        int32_t pen_vec = 0;
        __riscv_vse32_v_i32m1(&pen_vec, vsum, (size_t)1);

        int pen_tail = 0;
        for (size_t k = vec_n; k < n_pen; ++k) {
            pen_tail += buffer[1 + (int)k] / 3;
        }
        score -= (int)pen_vec + pen_tail;
    }

    return score;
}
