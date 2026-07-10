/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0185
 * Dataset record id: seed_203_codenet_snippet_30cc55231bf52eca
 * sample_id: seed_203_codenet_snippet_30cc55231bf52eca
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
float seed_fn_203_codenet_snip(const _Float16 *restrict a, const _Float16 *restrict b, int k) {
    float best = 0.0f;
    for (int i = 0; i < k; ++i) {
        float diff = (float)a[i] - (float)b[i];
        if (diff < 0.0f) {
            diff = -diff;
        }
        if (diff > best) {
            best = diff;
        }
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_203_codenet_snip(const _Float16 *restrict a, const _Float16 *restrict b, int k) {
    if (k <= 0) {
        return 0.0f;
    }

    const size_t n = (size_t)k;
    const size_t vlmax = __riscv_vsetvl_e16m1(n);
    vfloat32m2_t vmax = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e16m1(n - i);

        const vfloat16m1_t a_h = __riscv_vle16_v_f16m1(a + i, vl);
        const vfloat16m1_t b_h = __riscv_vle16_v_f16m1(b + i, vl);

        const vfloat32m2_t av = __riscv_vfwcvt_f_f_v_f32m2(a_h, vl);
        const vfloat32m2_t bv = __riscv_vfwcvt_f_f_v_f32m2(b_h, vl);
        const vfloat32m2_t diff = __riscv_vfsub_vv_f32m2(av, bv, vl);
        const vfloat32m2_t adiff = __riscv_vfabs_v_f32m2(diff, vl);
        vmax = __riscv_vfmax_vv_f32m2(vmax, adiff, vl);
        i += vl;
    }

    const vfloat32m1_t init = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const vfloat32m1_t red = __riscv_vfredmax_vs_f32m2_f32m1(vmax, init, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}
