/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0093
 * Dataset record id: seed_106_codenet_snippet_7b67e7ae5452b5fa
 * sample_id: seed_106_codenet_snippet_7b67e7ae5452b5fa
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
void seed_fn_106_codenet_snip(const _Float16 *restrict in, float *restrict dp, int ms) {
    int span = ms > 0 ? ms : 1;
    for (int i = 0; i < ms; ++i) {
        float xi = (float)in[i % span];
        for (int j = 0; j < ms; ++j) {
            float xj = (float)in[j % span];
            for (int k = 0; k < ms; ++k) {
                float xk = (float)in[k % span];
                int idx = ((i * ms) + j) * ms + k;
                float ridge = 0.5f * (xi + xj);
                float tail = xk - xj;
                dp[idx] = ridge + 0.25f * tail;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_106_codenet_snip(const _Float16 *restrict in, float *restrict dp, int ms) {
    if (ms <= 0) {
        return;
    }

    for (int i = 0; i < ms; ++i) {
        float xi = (float)in[i];
        int row_i = i * ms;
        for (int j = 0; j < ms; ++j) {
            float xj = (float)in[j];
            float ridge = 0.5f * (xi + xj);
            int base = (row_i + j) * ms;

            int k = 0;
            while (k < ms) {
                size_t vl = __riscv_vsetvl_e16mf2((size_t)(ms - k));
                vfloat16mf2_t vxk16 = __riscv_vle16_v_f16mf2(in + k, vl);
                vfloat32m1_t vxk = __riscv_vfwcvt_f_f_v_f32m1(vxk16, vl);

                vfloat32m1_t tail = __riscv_vfsub_vf_f32m1(vxk, xj, vl);
                vfloat32m1_t scaled = __riscv_vfmul_vf_f32m1(tail, 0.25f, vl);
                vfloat32m1_t out = __riscv_vfadd_vf_f32m1(scaled, ridge, vl);

                __riscv_vse32_v_f32m1(dp + base + k, out, vl);
                k += (int)vl;
            }
        }
    }
}
