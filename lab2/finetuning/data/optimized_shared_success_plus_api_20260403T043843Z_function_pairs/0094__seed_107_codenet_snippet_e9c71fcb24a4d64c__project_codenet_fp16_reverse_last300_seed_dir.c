/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0094
 * Dataset record id: seed_107_codenet_snippet_e9c71fcb24a4d64c
 * sample_id: seed_107_codenet_snippet_e9c71fcb24a4d64c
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
void seed_fn_107_codenet_snip(const _Float16 *restrict in, int *restrict sushi, float *restrict dp, int n, int ms) {
    int span_n = n > 0 ? n : 1;
    for (int t = 0; t < n; ++t) {
        float x = (float)in[t % span_n];
        int k = (int)x;
        if (k >= 1 && k <= 3) {
            sushi[k] += 1;
        }
    }

    float scale = (float)(sushi[1] + 2 * sushi[2] + 3 * sushi[3] + 1);
    int span_ms = ms > 0 ? ms : 1;
    for (int i = 0; i < ms; ++i) {
        float xi = (float)in[i % span_ms];
        for (int j = 0; j < ms; ++j) {
            float xj = (float)in[j % span_ms];
            for (int k = 0; k < ms; ++k) {
                float xk = (float)in[k % span_ms];
                int idx = ((i * ms) + j) * ms + k;
                dp[idx] = ((float)i * xi + (float)j * xj + (float)k * xk) / (scale + (float)(i + j + k));
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_107_codenet_snip(const _Float16 *restrict in, int *restrict sushi, float *restrict dp, int n, int ms) {
    if (n > 0) {
        for (int t = 0; t < n; ++t) {
            float x = (float)in[t];
            int k = (int)x;
            if ((unsigned)(k - 1) < 3u) {
                sushi[k] += 1;
            }
        }
    }

    float scale = (float)(sushi[1] + 2 * sushi[2] + 3 * sushi[3] + 1);
    if (ms <= 0) {
        return;
    }

    for (int i = 0; i < ms; ++i) {
        float xi = (float)in[i];
        float fi = (float)i;
        int row_i = i * ms;
        for (int j = 0; j < ms; ++j) {
            float xj = (float)in[j];
            float fj = (float)j;
            float base = fi * xi + fj * xj;
            int sum_ij = i + j;
            int base_idx = (row_i + j) * ms;

            int k = 0;
            while (k < ms) {
                size_t vl = __riscv_vsetvl_e16mf2((size_t)(ms - k));
                vfloat16mf2_t xk16 = __riscv_vle16_v_f16mf2(in + k, vl);
                vfloat32m1_t xk32 = __riscv_vfwcvt_f_f_v_f32m1(xk16, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vk_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
                vfloat32m1_t vk_f = __riscv_vfcvt_f_xu_v_f32m1(vk_u, vl);

                vfloat32m1_t num = __riscv_vfmul_vv_f32m1(vk_f, xk32, vl);
                num = __riscv_vfadd_vf_f32m1(num, base, vl);

                vuint32m1_t sum_u = __riscv_vadd_vx_u32m1(vk_u, (uint32_t)sum_ij, vl);
                vfloat32m1_t sum_f = __riscv_vfcvt_f_xu_v_f32m1(sum_u, vl);
                vfloat32m1_t den = __riscv_vfadd_vf_f32m1(sum_f, scale, vl);

                vfloat32m1_t out = __riscv_vfdiv_vv_f32m1(num, den, vl);
                __riscv_vse32_v_f32m1(dp + base_idx + k, out, vl);
                k += (int)vl;
            }
        }
    }
}
