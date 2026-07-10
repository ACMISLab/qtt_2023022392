/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0213
 * Dataset record id: seed_231_codenet_snippet_9c774a6b614d8dd5
 * sample_id: seed_231_codenet_snippet_9c774a6b614d8dd5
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
float seed_fn_231_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict per, int n, int perm_count) {
    float ans = 0.0f;
    int cnt = 0;
    for (int p = 0; p < perm_count; ++p) {
        for (int i = 1; i < n; ++i) {
            int idx0 = per[p * n + i - 1];
            int idx1 = per[p * n + i];
            float x0 = (float)x[idx0];
            float y0 = (float)y[idx0];
            float x1 = (float)x[idx1];
            float y1 = (float)y[idx1];
            float dx = x1 - x0;
            float dy = y1 - y0;
            ans += __builtin_sqrtf(dx * dx + dy * dy);
        }
        cnt++;
    }
    return cnt > 0 ? ans / (float)cnt : 0.0f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_231_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y,
                              const int *restrict per, int n, int perm_count) {
    if (perm_count <= 0) {
        return 0.0f;
    }
    if (n <= 1) {
        return 0.0f;
    }

    const size_t seg_count = (size_t)(n - 1);
    const size_t vlmax = __riscv_vsetvl_e32m1(seg_count);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int p = 0; p < perm_count; ++p) {
        const int *row = per + (size_t)p * (size_t)n;
        size_t s = 0;
        while (s < seg_count) {
            const size_t vl = __riscv_vsetvl_e32m1(seg_count - s);

            const unsigned int *idxp0 = (const unsigned int *)(row + s);
            const unsigned int *idxp1 = (const unsigned int *)(row + s + 1);
            vuint32m1_t idx0 = __riscv_vle32_v_u32m1(idxp0, vl);
            vuint32m1_t idx1 = __riscv_vle32_v_u32m1(idxp1, vl);

            vuint32m1_t off0 = __riscv_vsll_vx_u32m1(idx0, 1, vl);
            vuint32m1_t off1 = __riscv_vsll_vx_u32m1(idx1, 1, vl);

            vfloat16mf2_t x0h = __riscv_vluxei32_v_f16mf2(x, off0, vl);
            vfloat16mf2_t y0h = __riscv_vluxei32_v_f16mf2(y, off0, vl);
            vfloat16mf2_t x1h = __riscv_vluxei32_v_f16mf2(x, off1, vl);
            vfloat16mf2_t y1h = __riscv_vluxei32_v_f16mf2(y, off1, vl);

            vfloat32m1_t x0 = __riscv_vfwcvt_f_f_v_f32m1(x0h, vl);
            vfloat32m1_t y0 = __riscv_vfwcvt_f_f_v_f32m1(y0h, vl);
            vfloat32m1_t x1 = __riscv_vfwcvt_f_f_v_f32m1(x1h, vl);
            vfloat32m1_t y1 = __riscv_vfwcvt_f_f_v_f32m1(y1h, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(x1, x0, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(y1, y0, vl);
            vfloat32m1_t sq = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            sq = __riscv_vfmacc_vv_f32m1(sq, dy, dy, vl);
            vfloat32m1_t dist = __riscv_vfsqrt_v_f32m1(sq, vl);

            vacc = __riscv_vfadd_vv_f32m1(vacc, dist, vl);
            s += vl;
        }
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float ans = __riscv_vfmv_f_s_f32m1_f32(vred);
    return ans / (float)perm_count;
}
