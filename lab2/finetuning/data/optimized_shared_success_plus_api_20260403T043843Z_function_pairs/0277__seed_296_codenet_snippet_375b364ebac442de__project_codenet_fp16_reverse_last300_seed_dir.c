/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0277
 * Dataset record id: seed_296_codenet_snippet_375b364ebac442de
 * sample_id: seed_296_codenet_snippet_375b364ebac442de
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
double seed_fn_296_codenet_snip(const _Float16 *restrict z, int n, int p) {
    if (p < 1) {
        p = 1;
    }
    float d = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = (float)z[i];
        float t = 1.0f;
        for (int k = 0; k < p; ++k) {
            t *= v;
        }
        d += t;
    }
    if (d <= 0.0f) {
        return 0.0;
    }
    float r = d > 1.0f ? d : 1.0f;
    for (int it = 0; it < 8; ++it) {
        float denom = 1.0f;
        for (int k = 1; k < p; ++k) {
            denom *= r;
        }
        if (denom != 0.0f) {
            r = ((float)(p - 1) * r + d / denom) / (float)p;
        }
    }
    return (double)r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_296_codenet_snip(const _Float16 *restrict z, int n, int p) {
    if (p < 1) {
        p = 1;
    }
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t vsum = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(n - i));

        vfloat16m1_t vz16 = __riscv_vle16_v_f16m1(z + i, vl);
        vfloat32m2_t vz32 = __riscv_vfwcvt_f_f_v_f32m2(vz16, vl);

        vfloat32m2_t t = __riscv_vfmv_v_f_f32m2(1.0f, vl);
        for (int k = 0; k < p; ++k) {
            t = __riscv_vfmul_vv_f32m2(t, vz32, vl);
        }
        vsum = __riscv_vfadd_vv_f32m2(vsum, t, vl);
        i += (int)vl;
    }

    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m2_f32m1(vsum, v0, vlmax);
    float d = __riscv_vfmv_f_s_f32m1_f32(red);
    if (d <= 0.0f) {
        return 0.0;
    }
    float r = d > 1.0f ? d : 1.0f;
    for (int it = 0; it < 8; ++it) {
        float denom = 1.0f;
        for (int k = 1; k < p; ++k) {
            denom *= r;
        }
        if (denom != 0.0f) {
            r = ((float)(p - 1) * r + d / denom) / (float)p;
        }
    }
    return (double)r;
}
