/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0242
 * Dataset record id: seed_260_codenet_snippet_232f2b4bd256fffc
 * sample_id: seed_260_codenet_snippet_232f2b4bd256fffc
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
float seed_fn_260_codenet_snip(const _Float16 *restrict v, int n, int k) {
    if (n <= 0 || k <= 0) {
        return 0.0f;
    }
    if (k > n) {
        k = n;
    }
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        float vi = 0.5f * (float)v[i];
        sum += vi;
    }
    float max_sum = sum;
    for (int i = k; i < n; ++i) {
        float add = 0.5f * (float)v[i];
        float sub = 0.5f * (float)v[i - k];
        sum += add - sub;
        if (sum > max_sum) {
            max_sum = sum;
        }
    }
    return max_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_260_codenet_snip(const _Float16 *restrict v, int n, int k) {
    if (n <= 0 || k <= 0) {
        return 0.0f;
    }
    if (k > n) {
        k = n;
    }
    float w[n];
    size_t i = 0;
    while (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)n - i);
        vfloat16m1_t vh = __riscv_vle16_v_f16m1(v + i, vl);
        vfloat32m2_t vf = __riscv_vfwcvt_f_f_v_f32m2(vh, vl);
        vf = __riscv_vfmul_vf_f32m2(vf, 0.5f, vl);
        __riscv_vse32_v_f32m2(w + i, vf, vl);
        i += vl;
    }
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += w[i];
    }
    float max_sum = sum;
    for (int i = k; i < n; ++i) {
        sum += w[i] - w[i - k];
        if (sum > max_sum) {
            max_sum = sum;
        }
    }
    return max_sum;
}
