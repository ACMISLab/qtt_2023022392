/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0187
 * Dataset record id: seed_205_codenet_snippet_2ad820f7847f36c4
 * sample_id: seed_205_codenet_snippet_2ad820f7847f36c4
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
int seed_fn_205_codenet_snip(const _Float16 *restrict row_i, const _Float16 *restrict row_j, int d) {
    float ans = 0.0f;
    for (int idx = 0; idx < d; idx++) {
        float vi = (float)row_i[idx];
        float vj = (float)row_j[idx];
        float diff = vi - vj;
        ans += diff * diff;
    }
    if (ans <= 0.0f) {
        return 1;
    }
    float root = ans > 1.0f ? ans : 1.0f;
    for (int it = 0; it < 6; it++) {
        root = 0.5f * (root + ans / root);
    }
    int ans2 = (int)root;
    float frac = root - (float)ans2;
    if (frac < 0.0f) {
        frac = -frac;
    }
    return frac < 0.001f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_205_codenet_snip(const _Float16 *restrict row_i, const _Float16 *restrict row_j, int d) {
    if (d <= 0) {
        return 1;
    }

    const size_t n = (size_t)d;
    const size_t vlmax = __riscv_vsetvl_e16m1(n);
    vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    for (size_t idx = 0; idx < n;) {
        const size_t vl = __riscv_vsetvl_e16m1(n - idx);

        const vfloat16m1_t vi_h = __riscv_vle16_v_f16m1(row_i + idx, vl);
        const vfloat16m1_t vj_h = __riscv_vle16_v_f16m1(row_j + idx, vl);

        const vfloat32m2_t vi = __riscv_vfwcvt_f_f_v_f32m2(vi_h, vl);
        const vfloat32m2_t vj = __riscv_vfwcvt_f_f_v_f32m2(vj_h, vl);
        const vfloat32m2_t diff = __riscv_vfsub_vv_f32m2(vi, vj, vl);
        vacc = __riscv_vfmacc_vv_f32m2(vacc, diff, diff, vl);
        idx += vl;
    }

    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m2_f32m1(vacc, vzero, vlmax);
    const float ans = __riscv_vfmv_f_s_f32m1_f32(vsum);
    if (ans <= 0.0f) {
        return 1;
    }
    float root = ans > 1.0f ? ans : 1.0f;
    for (int it = 0; it < 6; it++) {
        root = 0.5f * (root + ans / root);
    }
    int ans2 = (int)root;
    float frac = root - (float)ans2;
    if (frac < 0.0f) {
        frac = -frac;
    }
    return frac < 0.001f;
}
