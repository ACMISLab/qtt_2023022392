/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0231
 * Dataset record id: seed_249_codenet_snippet_8e9b04a4797720e9
 * sample_id: seed_249_codenet_snippet_8e9b04a4797720e9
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
double seed_fn_249_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict perm_table, int n, int perm_count, int *restrict cnt_out) {
    double sum = 0.0;
    int cnt = 0;
    for (int p = 0; p < perm_count; p++) {
        int base = p * n;
        cnt++;
        for (int i = 0; i < n - 1; i++) {
            int ii = perm_table[base + i];
            int jj = perm_table[base + i + 1];
            float xii = (float)x[ii];
            float xjj = (float)x[jj];
            float yii = (float)y[ii];
            float yjj = (float)y[jj];
            float dx = xii - xjj;
            float dy = yii - yjj;
            float s = dx * dx + dy * dy;
            float r = s > 0.0f ? s : 0.0f;
            for (int k = 0; k < 4; k++) {
                r = 0.5f * (r + s / (r + 1.0e-12f));
            }
            sum += (double)r;
        }
    }
    if (cnt_out) {
        cnt_out[0] = cnt;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_249_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, const int *restrict perm_table, int n, int perm_count, int *restrict cnt_out) {
    double sum = 0.0;
    int cnt = 0;

    if (perm_count <= 0) {
        if (cnt_out) cnt_out[0] = 0;
        return 0.0;
    }
    if (n <= 1) {
        cnt = perm_count;
        if (cnt_out) cnt_out[0] = cnt;
        return 0.0;
    }

    const uint32_t *pt = (const uint32_t *)perm_table;
    const int edges = n - 1;

    for (int p = 0; p < perm_count; p++) {
        const uint32_t *row = pt + (ptrdiff_t)p * (ptrdiff_t)n;
        cnt++;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)edges);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        int i = 0;
        while (i < edges) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(edges - i));

            vuint32m1_t vii = __riscv_vle32_v_u32m1(row + i, vl);
            vuint32m1_t vjj = __riscv_vle32_v_u32m1(row + i + 1, vl);

            vuint32m1_t offi = __riscv_vsll_vx_u32m1(vii, 1, vl);
            vuint32m1_t offj = __riscv_vsll_vx_u32m1(vjj, 1, vl);

            vfloat16mf2_t xii16 = __riscv_vluxei32_v_f16mf2(x, offi, vl);
            vfloat16mf2_t xjj16 = __riscv_vluxei32_v_f16mf2(x, offj, vl);
            vfloat16mf2_t yii16 = __riscv_vluxei32_v_f16mf2(y, offi, vl);
            vfloat16mf2_t yjj16 = __riscv_vluxei32_v_f16mf2(y, offj, vl);

            vfloat32m1_t xii = __riscv_vfwcvt_f_f_v_f32m1(xii16, vl);
            vfloat32m1_t xjj = __riscv_vfwcvt_f_f_v_f32m1(xjj16, vl);
            vfloat32m1_t yii = __riscv_vfwcvt_f_f_v_f32m1(yii16, vl);
            vfloat32m1_t yjj = __riscv_vfwcvt_f_f_v_f32m1(yjj16, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(xii, xjj, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(yii, yjj, vl);

            vfloat32m1_t s = __riscv_vfmul_vv_f32m1(dx, dx, vl);
            s = __riscv_vfmacc_vv_f32m1(s, dy, dy, vl);

            vfloat32m1_t r = __riscv_vfmax_vf_f32m1(s, 0.0f, vl);
            for (int k = 0; k < 4; k++) {
                vfloat32m1_t denom = __riscv_vfadd_vf_f32m1(r, 1.0e-12f, vl);
                vfloat32m1_t q = __riscv_vfdiv_vv_f32m1(s, denom, vl);
                vfloat32m1_t rq = __riscv_vfadd_vv_f32m1(r, q, vl);
                r = __riscv_vfmul_vf_f32m1(rq, 0.5f, vl);
            }

            vfloat64m2_t r64 = __riscv_vfwcvt_f_f_v_f64m2(r, vl);
            vl = __riscv_vsetvl_e64m2(vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, r64, vl);

            i += (int)vl;
        }

        vfloat64m1_t red = __riscv_vfredosum_vs_f64m2_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
        sum += __riscv_vfmv_f_s_f64m1_f64(red);
    }

    if (cnt_out) cnt_out[0] = cnt;
    return sum;
}
