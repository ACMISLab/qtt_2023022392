/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0092
 * Dataset record id: seed_105_codenet_snippet_9cecd05f593fa637
 * sample_id: seed_105_codenet_snippet_9cecd05f593fa637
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
void seed_fn_105_codenet_snip(const _Float16 *restrict in, float *restrict dp, int ms) {
    int span = ms > 0 ? ms : 1;
    for (int i = 0; i < ms; ++i) {
        float xi = (float)in[i % span];
        for (int j = 0; j < ms; ++j) {
            float xj = (float)in[j % span];
            for (int k = 0; k < ms; ++k) {
                float xk = (float)in[k % span];
                int idx = ((i * ms) + j) * ms + k;
                float base = (xi + xj + xk) / 3.0f;
                dp[idx] = base + 0.125f * (xi - xk);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_105_codenet_snip(const _Float16 *restrict in, float *restrict dp, int ms) {
    if (ms <= 0) {
        return;
    }

    for (int i = 0; i < ms; ++i) {
        const float xi = (float)in[i];
        for (int j = 0; j < ms; ++j) {
            const float sum_xy = xi + (float)in[j];
            float *out = dp + ((i * ms) + j) * ms;

            for (int k = 0; k < ms;) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(ms - k));
                const vfloat16mf2_t xk_h = __riscv_vle16_v_f16mf2(in + k, vl);
                const vfloat32m1_t xk = __riscv_vfwcvt_f_f_v_f32m1(xk_h, vl);

                const vfloat32m1_t sum3 = __riscv_vfadd_vf_f32m1(xk, sum_xy, vl);
                const vfloat32m1_t base = __riscv_vfdiv_vf_f32m1(sum3, 3.0f, vl);
                const vfloat32m1_t diff = __riscv_vfsub_vv_f32m1(__riscv_vfmv_v_f_f32m1(xi, vl), xk, vl);
                const vfloat32m1_t outv =
                    __riscv_vfadd_vv_f32m1(base, __riscv_vfmul_vf_f32m1(diff, 0.125f, vl), vl);

                __riscv_vse32_v_f32m1(out + k, outv, vl);
                k += (int)vl;
            }
        }
    }
}
