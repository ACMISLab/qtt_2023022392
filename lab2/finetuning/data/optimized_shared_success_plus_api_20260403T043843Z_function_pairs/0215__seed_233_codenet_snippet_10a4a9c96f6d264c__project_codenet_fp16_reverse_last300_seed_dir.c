/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0215
 * Dataset record id: seed_233_codenet_snippet_10a4a9c96f6d264c
 * sample_id: seed_233_codenet_snippet_10a4a9c96f6d264c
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
double seed_fn_233_codenet_snip(const _Float16 *restrict X, const _Float16 *restrict Y, const int *restrict v, int n, int perm_count) {
    long long cnt = 0;
    long double ans = 0.0L;
    for (int p = 0; p < perm_count; ++p) {
        for (int i = 1; i < n; ++i) {
            int i0 = v[p * n + i - 1];
            int i1 = v[p * n + i];
            float x0 = (float)X[i0];
            float x1 = (float)X[i1];
            float y0 = (float)Y[i0];
            float y1 = (float)Y[i1];
            float dx = x0 - x1;
            float dy = y0 - y1;
            ans += (long double)__builtin_sqrtf(dx * dx + dy * dy);
        }
        cnt++;
    }
    if (cnt == 0) {
        return 0.0;
    }
    return (double)(ans / (long double)cnt);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_233_codenet_snip(const _Float16 *restrict X, const _Float16 *restrict Y,
                               const int *restrict v, int n, int perm_count) {
    if (perm_count <= 0) {
        return 0.0;
    }
    if (n <= 1) {
        return 0.0;
    }

    const size_t seg_count = (size_t)(n - 1);
    const size_t vlmax = __riscv_vsetvl_e64m2(seg_count);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int p = 0; p < perm_count; ++p) {
        const int *row = v + (size_t)p * (size_t)n;
        size_t s = 0;
        while (s < seg_count) {
            const size_t vl = __riscv_vsetvl_e64m2(seg_count - s);

            const unsigned int *idxp0 = (const unsigned int *)(row + s);
            const unsigned int *idxp1 = (const unsigned int *)(row + s + 1);
            vuint32m1_t i0 = __riscv_vle32_v_u32m1(idxp0, vl);
            vuint32m1_t i1 = __riscv_vle32_v_u32m1(idxp1, vl);

            vuint32m1_t off0 = __riscv_vsll_vx_u32m1(i0, 1, vl);
            vuint32m1_t off1 = __riscv_vsll_vx_u32m1(i1, 1, vl);

            vfloat16mf2_t x0h = __riscv_vluxei32_v_f16mf2(X, off0, vl);
            vfloat16mf2_t y0h = __riscv_vluxei32_v_f16mf2(Y, off0, vl);
            vfloat16mf2_t x1h = __riscv_vluxei32_v_f16mf2(X, off1, vl);
            vfloat16mf2_t y1h = __riscv_vluxei32_v_f16mf2(Y, off1, vl);

            vfloat32m1_t x0 = __riscv_vfwcvt_f_f_v_f32m1(x0h, vl);
            vfloat32m1_t y0 = __riscv_vfwcvt_f_f_v_f32m1(y0h, vl);
            vfloat32m1_t x1 = __riscv_vfwcvt_f_f_v_f32m1(x1h, vl);
            vfloat32m1_t y1 = __riscv_vfwcvt_f_f_v_f32m1(y1h, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(x0, x1, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(y0, y1, vl);
            vfloat32m1_t sq = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            sq = __riscv_vfmacc_vv_f32m1(sq, dy, dy, vl);
            vfloat32m1_t dist = __riscv_vfsqrt_v_f32m1(sq, vl);

            vfloat64m2_t dist64 = __riscv_vfwcvt_f_f_v_f64m2(dist, vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, dist64, vl);
            s += vl;
        }
    }

    (void)__riscv_vsetvl_e64m1(1);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    const size_t vlred = __riscv_vsetvl_e64m2(vlmax);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlred);
    const double sum = __riscv_vfmv_f_s_f64m1_f64(vres);

    const long double ans = (long double)sum;
    return (double)(ans / (long double)perm_count);
}
