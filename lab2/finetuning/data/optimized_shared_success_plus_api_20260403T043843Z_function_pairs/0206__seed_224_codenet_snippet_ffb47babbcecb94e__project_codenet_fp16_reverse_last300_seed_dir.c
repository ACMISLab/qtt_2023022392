/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0206
 * Dataset record id: seed_224_codenet_snippet_ffb47babbcecb94e
 * sample_id: seed_224_codenet_snippet_ffb47babbcecb94e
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
float seed_fn_224_codenet_snip(const _Float16 *restrict d, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float di = (float)d[i];
        for (int j = i + 1; j < n; j++) {
            sum += di * (float)d[j];
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_224_codenet_snip(const _Float16 *restrict d, int n) {
    float sum = 0.0f;
    if (n <= 1) return 0.0f;

    for (int i = 0; i < n - 1; i++) {
        const _Float16 di16 = d[i];
        const float di = (float)di16;

        int j = i + 1;
        size_t vl = __riscv_vsetvl_e16m4((size_t)(n - j));
        vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vl);

        int vec_end = n - (int)vl;
        for (; j <= vec_end; j += (int)vl) {
            vfloat16m4_t vj16 = __riscv_vle16_v_f16m4(d + j, vl);
            vacc = __riscv_vfwmacc_vf_f32m8(vacc, di16, vj16, vl);
        }

        (void)__riscv_vsetvl_e32m1(1);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m8_f32m1(vacc, vzero, vl);
        sum += __riscv_vfmv_f_s_f32m1_f32(vsum);

        for (; j < n; j++) {
            sum += di * (float)d[j];
        }
    }
    return sum;
}
