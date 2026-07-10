/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0184
 * Dataset record id: seed_202_codenet_snippet_2768b7ac3ce2f5f5
 * sample_id: seed_202_codenet_snippet_2768b7ac3ce2f5f5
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
float seed_fn_202_codenet_snip(const _Float16 *restrict p_1, const _Float16 *restrict p_2, int d) {
    float sum = 0.0f;
    for (int i = 0; i < d; i++) {
        float l = (float)p_1[i];
        float r = (float)p_2[i];
        float diff = r - l;
        sum += diff * diff;
    }
    if (sum <= 0.0f) {
        return 0.0f;
    }
    float y = sum > 1.0f ? sum : 1.0f;
    for (int k = 0; k < 6; k++) {
        y = 0.5f * (y + sum / y);
    }
    return y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_202_codenet_snip(const _Float16 *restrict p_1, const _Float16 *restrict p_2, int d) {
    if (d <= 0) {
        return 0.0f;
    }

    const size_t n = (size_t)d;
    const size_t vlmax = __riscv_vsetvl_e16m1(n);
    vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

    for (size_t i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e16m1(n - i);

        const vfloat16m1_t l_h = __riscv_vle16_v_f16m1(p_1 + i, vl);
        const vfloat16m1_t r_h = __riscv_vle16_v_f16m1(p_2 + i, vl);

        const vfloat32m2_t l = __riscv_vfwcvt_f_f_v_f32m2(l_h, vl);
        const vfloat32m2_t r = __riscv_vfwcvt_f_f_v_f32m2(r_h, vl);
        const vfloat32m2_t diff = __riscv_vfsub_vv_f32m2(r, l, vl);
        vacc = __riscv_vfmacc_vv_f32m2(vacc, diff, diff, vl);
        i += vl;
    }

    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m2_f32m1(vacc, vzero, vlmax);
    const float sum = __riscv_vfmv_f_s_f32m1_f32(vsum);
    if (sum <= 0.0f) {
        return 0.0f;
    }
    float y = sum > 1.0f ? sum : 1.0f;
    for (int k = 0; k < 6; k++) {
        y = 0.5f * (y + sum / y);
    }
    return y;
}
