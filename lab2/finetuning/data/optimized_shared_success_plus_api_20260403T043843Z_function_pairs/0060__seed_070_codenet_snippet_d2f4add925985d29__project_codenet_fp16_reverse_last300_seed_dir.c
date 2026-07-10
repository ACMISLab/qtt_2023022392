/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0060
 * Dataset record id: seed_070_codenet_snippet_d2f4add925985d29
 * sample_id: seed_070_codenet_snippet_d2f4add925985d29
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
float seed_fn_070_codenet_snip(float *restrict u, const _Float16 *restrict v, const _Float16 *restrict t, int n) {
    for (int i = 0; i <= n + 1; ++i) {
        float vi = (float)v[i];
        u[i] = vi;
    }
    for (int i = 1; i <= n; ++i) {
        if (u[i + 1] < u[i]) {
            u[i] = u[i + 1];
        }
        for (int j = i; j >= 1; --j) {
            float tj = (float)t[j];
            float diff = u[j] - u[j - 1];
            if (diff < 0.0f) {
                diff = -diff;
            }
            if (diff <= tj) {
                break;
            }
            if (u[j - 1] + tj < u[j]) {
                u[j] = u[j - 1] + tj;
                break;
            }
            u[j - 1] = u[j] + tj;
        }
    }
    float ans = 0.0f;
    for (int i = 0; i <= n; ++i) {
        ans += 0.5f * (u[i] + u[i + 1]);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_070_codenet_snip(float *restrict u, const _Float16 *restrict v, const _Float16 *restrict t, int n) {
    int lim = n + 1;
    if (lim >= 0) {
        size_t len = (size_t)lim + 1u;
        for (size_t i = 0; i < len;) {
            size_t vl = __riscv_vsetvl_e16mf2(len - i);
            vfloat16mf2_t hv = __riscv_vle16_v_f16mf2(v + i, vl);
            vfloat32m1_t fv = __riscv_vfwcvt_f_f_v_f32m1(hv, vl);
            __riscv_vse32_v_f32m1(u + i, fv, vl);
            i += vl;
        }
    }
    for (int i = 1; i <= n; ++i) {
        if (u[i + 1] < u[i]) {
            u[i] = u[i + 1];
        }
        float uj = u[i];
        for (int j = i; j >= 1; --j) {
            float tj = (float)t[j];
            float ujm1 = u[j - 1];
            float diff = uj - ujm1;
            if (diff < 0.0f) {
                diff = -diff;
            }
            if (diff <= tj) {
                break;
            }
            if (ujm1 + tj < uj) {
                uj = ujm1 + tj;
                u[j] = uj;
                break;
            }
            uj = uj + tj;
            u[j - 1] = uj;
        }
    }

    float ans = 0.0f;
    if (n >= 0) {
        size_t count = (size_t)n + 1u;
        size_t vlmax = __riscv_vsetvl_e32m1(count);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        for (size_t i = 0; i < count;) {
            size_t vl = __riscv_vsetvl_e32m1(count - i);
            vfloat32m1_t a = __riscv_vle32_v_f32m1(u + i, vl);
            vfloat32m1_t b = __riscv_vle32_v_f32m1(u + i + 1, vl);
            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a, b, vl);
            vfloat32m1_t area = __riscv_vfmul_vf_f32m1(sum, 0.5f, vl);
            vacc = __riscv_vfadd_vv_f32m1(vacc, area, vl);
            i += vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        ans = __riscv_vfmv_f_s_f32m1_f32(vred);
    }
    return ans;
}
