/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0214
 * Dataset record id: seed_232_codenet_snippet_8f5dc73fd4afdf2a
 * sample_id: seed_232_codenet_snippet_8f5dc73fd4afdf2a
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
int seed_fn_232_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict idx, int n, int perm_count, float *restrict sums_out) {
    int cnt = 0;
    for (int p = 0; p < perm_count; ++p) {
        float sum = 0.0f;
        for (int i = 0; i < n - 1; ++i) {
            int a = idx[p * n + i];
            int b = idx[p * n + i + 1];
            float ax = (float)x[a];
            float ay = (float)y[a];
            float bx = (float)x[b];
            float by = (float)y[b];
            float dx = ax - bx;
            float dy = ay - by;
            sum += __builtin_sqrtf(dx * dx + dy * dy);
        }
        sums_out[p] = sum;
        cnt++;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_232_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y,
                            const int *restrict idx, int n, int perm_count,
                            float *restrict sums_out) {
    if (perm_count <= 0) {
        return 0;
    }

    if (n <= 1) {
        for (int p = 0; p < perm_count; ++p) {
            sums_out[p] = 0.0f;
        }
        return perm_count;
    }

    const size_t seg_count = (size_t)(n - 1);
    const size_t vlmax = __riscv_vsetvl_e32m1(seg_count);

    for (int p = 0; p < perm_count; ++p) {
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        const int *row = idx + (size_t)p * (size_t)n;
        size_t s = 0;
        while (s < seg_count) {
            const size_t vl = __riscv_vsetvl_e32m1(seg_count - s);

            const unsigned int *idxp0 = (const unsigned int *)(row + s);
            const unsigned int *idxp1 = (const unsigned int *)(row + s + 1);
            vuint32m1_t a = __riscv_vle32_v_u32m1(idxp0, vl);
            vuint32m1_t b = __riscv_vle32_v_u32m1(idxp1, vl);

            vuint32m1_t offa = __riscv_vsll_vx_u32m1(a, 1, vl);
            vuint32m1_t offb = __riscv_vsll_vx_u32m1(b, 1, vl);

            vfloat16mf2_t axh = __riscv_vluxei32_v_f16mf2(x, offa, vl);
            vfloat16mf2_t ayh = __riscv_vluxei32_v_f16mf2(y, offa, vl);
            vfloat16mf2_t bxh = __riscv_vluxei32_v_f16mf2(x, offb, vl);
            vfloat16mf2_t byh = __riscv_vluxei32_v_f16mf2(y, offb, vl);

            vfloat32m1_t ax = __riscv_vfwcvt_f_f_v_f32m1(axh, vl);
            vfloat32m1_t ay = __riscv_vfwcvt_f_f_v_f32m1(ayh, vl);
            vfloat32m1_t bx = __riscv_vfwcvt_f_f_v_f32m1(bxh, vl);
            vfloat32m1_t by = __riscv_vfwcvt_f_f_v_f32m1(byh, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(ax, bx, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(ay, by, vl);
            vfloat32m1_t sq = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            sq = __riscv_vfmacc_vv_f32m1(sq, dy, dy, vl);
            vfloat32m1_t dist = __riscv_vfsqrt_v_f32m1(sq, vl);

            vacc = __riscv_vfadd_vv_f32m1(vacc, dist, vl);
            s += vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        sums_out[p] = __riscv_vfmv_f_s_f32m1_f32(vred);
    }

    return perm_count;
}
