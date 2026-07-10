/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0216
 * Dataset record id: seed_234_codenet_snippet_9a15d036ed6faeb2
 * sample_id: seed_234_codenet_snippet_9a15d036ed6faeb2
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
double seed_fn_234_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py, const int *restrict order, int n, int perm_count) {
    int cnt = 0;
    double ans = 0.0;
    for (int p = 0; p < perm_count; ++p) {
        double dis = 0.0;
        for (int i = 0; i < n - 1; ++i) {
            int u = order[p * n + i];
            int v = order[p * n + i + 1];
            int a = (int)((float)px[u] - (float)px[v]);
            int b = (int)((float)py[u] - (float)py[v]);
            dis += (double)__builtin_sqrtf((float)(a * a + b * b));
        }
        ans += dis;
        cnt++;
    }
    return cnt > 0 ? ans / (double)cnt : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double seed_fn_234_codenet_snip(const _Float16 *restrict px, const _Float16 *restrict py,
                               const int *restrict order, int n, int perm_count) {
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
        const int *row = order + (size_t)p * (size_t)n;
        size_t s = 0;
        while (s < seg_count) {
            const size_t vl = __riscv_vsetvl_e64m2(seg_count - s);

            const unsigned int *idxp0 = (const unsigned int *)(row + s);
            const unsigned int *idxp1 = (const unsigned int *)(row + s + 1);
            vuint32m1_t u = __riscv_vle32_v_u32m1(idxp0, vl);
            vuint32m1_t v = __riscv_vle32_v_u32m1(idxp1, vl);

            vuint32m1_t offu = __riscv_vsll_vx_u32m1(u, 1, vl);
            vuint32m1_t offv = __riscv_vsll_vx_u32m1(v, 1, vl);

            vfloat16mf2_t pxu_h = __riscv_vluxei32_v_f16mf2(px, offu, vl);
            vfloat16mf2_t pyu_h = __riscv_vluxei32_v_f16mf2(py, offu, vl);
            vfloat16mf2_t pxv_h = __riscv_vluxei32_v_f16mf2(px, offv, vl);
            vfloat16mf2_t pyv_h = __riscv_vluxei32_v_f16mf2(py, offv, vl);

            vfloat32m1_t pxu = __riscv_vfwcvt_f_f_v_f32m1(pxu_h, vl);
            vfloat32m1_t pyu = __riscv_vfwcvt_f_f_v_f32m1(pyu_h, vl);
            vfloat32m1_t pxv = __riscv_vfwcvt_f_f_v_f32m1(pxv_h, vl);
            vfloat32m1_t pyv = __riscv_vfwcvt_f_f_v_f32m1(pyv_h, vl);

            vfloat32m1_t dx = __riscv_vfsub_vv_f32m1(pxu, pxv, vl);
            vfloat32m1_t dy = __riscv_vfsub_vv_f32m1(pyu, pyv, vl);

            vint32m1_t a = __riscv_vfcvt_rtz_x_f_v_i32m1(dx, vl);
            vint32m1_t b = __riscv_vfcvt_rtz_x_f_v_i32m1(dy, vl);

            vint32m1_t aa = __riscv_vmul_vv_i32m1(a, a, vl);
            vint32m1_t bb = __riscv_vmul_vv_i32m1(b, b, vl);
            vint32m1_t ss = __riscv_vadd_vv_i32m1(aa, bb, vl);

            vfloat32m1_t sf = __riscv_vfcvt_f_x_v_f32m1(ss, vl);
            vfloat32m1_t dist = __riscv_vfsqrt_v_f32m1(sf, vl);
            vfloat64m2_t dist64 = __riscv_vfwcvt_f_f_v_f64m2(dist, vl);

            vacc = __riscv_vfadd_vv_f64m2(vacc, dist64, vl);
            s += vl;
        }
    }

    (void)__riscv_vsetvl_e64m1(1);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    const size_t vlred = __riscv_vsetvl_e64m2(vlmax);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlred);
    const double ans = __riscv_vfmv_f_s_f64m1_f64(vres);

    return ans / (double)perm_count;
}
