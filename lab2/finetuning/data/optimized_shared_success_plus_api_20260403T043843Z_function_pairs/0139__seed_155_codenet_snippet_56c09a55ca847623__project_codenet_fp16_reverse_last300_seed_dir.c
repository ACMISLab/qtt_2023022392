/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0139
 * Dataset record id: seed_155_codenet_snippet_56c09a55ca847623
 * sample_id: seed_155_codenet_snippet_56c09a55ca847623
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
void seed_fn_155_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    int w = n + 1;
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        dp[i] = 0.0f;
    }
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        dp[i * w] = (1.0f - pi) * dp[(i - 1) * w];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_155_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    const size_t w = (size_t)n + 1;

    dp[0] = 1.0f;

    size_t j = 1;
    while (j < w) {
        size_t vl = __riscv_vsetvl_e32m8(w - j);
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + j, vz, vl);
        j += vl;
    }

    float prev = 1.0f;
    size_t i = 1;
    const ptrdiff_t stride = (ptrdiff_t)(w * sizeof(float));
    while (i < w) {
        size_t vl = __riscv_vsetvl_e16m2(w - i);
        vfloat16m2_t vpi16 = __riscv_vle16_v_f16m2(arr + (i - 1), vl);
        vfloat32m4_t vpi = __riscv_vfwcvt_f_f_v_f32m4(vpi16, vl);
        vl = __riscv_vsetvl_e32m4(vl);

        vfloat32m4_t vf = __riscv_vfrsub_vf_f32m4(vpi, 1.0f, vl);
        vfloat32m4_t vp = vf;
        const vfloat32m4_t vone = __riscv_vfmv_v_f_f32m4(1.0f, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vfloat32m4_t vshift = __riscv_vslideup_vx_f32m4(vone, vp, offset, vl);
            vp = __riscv_vfmul_vv_f32m4(vp, vshift, vl);
        }

        vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vp, prev, vl);
        __riscv_vsse32_v_f32m4(dp + i * w, stride, vout, vl);

        prev = dp[(i + vl - 1) * w];
        i += vl;
    }
}
