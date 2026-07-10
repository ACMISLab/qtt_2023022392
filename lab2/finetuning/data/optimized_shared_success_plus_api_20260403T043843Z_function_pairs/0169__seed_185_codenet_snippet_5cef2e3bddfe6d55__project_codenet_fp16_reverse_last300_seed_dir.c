/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0169
 * Dataset record id: seed_185_codenet_snippet_5cef2e3bddfe6d55
 * sample_id: seed_185_codenet_snippet_5cef2e3bddfe6d55
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
float seed_fn_185_codenet_snip(int n, int front, const _Float16 *restrict arr, const float *restrict prev_row, float *restrict curr_row) {
    for (int i = 0; i <= n; ++i) {
        curr_row[i] = 0.0f;
    }
    float a = (float)arr[n - 1];
    for (int i = n; i > 0; --i) {
        float base = prev_row[i - 1];
        curr_row[i] += base * a;
        curr_row[i - 1] += base * (1.0f - a);
    }
    return curr_row[front];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_185_codenet_snip(int n, int front, const _Float16 *restrict arr, const float *restrict prev_row, float *restrict curr_row) {
    const float a = (float)arr[n - 1];
    const float one_minus_a = 1.0f - a;

    if (n <= 0) {
        curr_row[0] = 0.0f;
        return curr_row[front];
    }

    curr_row[0] = prev_row[0] * one_minus_a;

    if (n > 1) {
        size_t k = 1;
        while (k <= (size_t)(n - 1)) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - 1) - k + 1);
            vfloat32m1_t v_hi = __riscv_vle32_v_f32m1(prev_row + k, vl);
            vfloat32m1_t v_lo = __riscv_vle32_v_f32m1(prev_row + (k - 1), vl);
            vfloat32m1_t v_acc = __riscv_vfmul_vf_f32m1(v_hi, one_minus_a, vl);
            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, a, v_lo, vl);
            __riscv_vse32_v_f32m1(curr_row + k, v_acc, vl);
            k += vl;
        }
    }

    curr_row[n] = prev_row[n - 1] * a;
    return curr_row[front];
}
