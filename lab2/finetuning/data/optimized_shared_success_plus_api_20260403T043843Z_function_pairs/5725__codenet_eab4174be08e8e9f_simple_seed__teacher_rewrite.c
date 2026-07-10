/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5725
 * Dataset record id: teacher::codenet_eab4174be08e8e9f_simple_seed::grounded_direct_v1
 * sample_id: codenet_eab4174be08e8e9f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double rvv_seed_permutation_path_len_fp(const float *restrict x,
                                        const float *restrict y,
                                        int n,
                                        int perm_count,
                                        int *out_cnt)
{
    extern double sqrt(double);

    if (n <= 1) {
        if (out_cnt) *out_cnt = 0;
        return 0.0;
    }

    double len = 0.0;
    int cnt = 0;

    int iters = (perm_count > 0) ? perm_count : 1;
    for (int k = 0; k < iters; ++k) {
        int base = k * n;
        for (int i = 0; i < n - 1; ++i) {
            double dx = (double)x[base + i + 1] - (double)x[base + i];
            double dy = (double)y[base + i + 1] - (double)y[base + i];
            len += sqrt(dx * dx + dy * dy);
        }
        cnt++;
    }

    if (out_cnt) *out_cnt = cnt;
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_permutation_path_len_fp(const float *restrict x, const float *restrict y, int n, int perm_count, int *out_cnt)
{
    if (n <= 1) {
        if (out_cnt) *out_cnt = 0;
        return 0.0;
    }

    double len = 0.0;
    int cnt = 0;

    int iters = (perm_count > 0) ? perm_count : 1;
    for (int k = 0; k < iters; ++k) {
        int base = k * n;
        const float *xb = x + base;
        const float *yb = y + base;

        int i = 0;
        int n_edges = n - 1;

        size_t vl_acc = __riscv_vsetvl_e32m1((size_t)n_edges);
        vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vl_acc);

        while (i < n_edges) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n_edges - i));

            vfloat32m1_t vx0f = __riscv_vle32_v_f32m1(xb + i, vl);
            vfloat32m1_t vx1f = __riscv_vle32_v_f32m1(xb + i + 1, vl);
            vfloat32m1_t vy0f = __riscv_vle32_v_f32m1(yb + i, vl);
            vfloat32m1_t vy1f = __riscv_vle32_v_f32m1(yb + i + 1, vl);

            vfloat64m2_t vx0 = __riscv_vfwcvt_f_f_v_f64m2(vx0f, vl);
            vfloat64m2_t vx1 = __riscv_vfwcvt_f_f_v_f64m2(vx1f, vl);
            vfloat64m2_t vy0 = __riscv_vfwcvt_f_f_v_f64m2(vy0f, vl);
            vfloat64m2_t vy1 = __riscv_vfwcvt_f_f_v_f64m2(vy1f, vl);

            vfloat64m2_t vdx = __riscv_vfsub_vv_f64m2(vx1, vx0, vl);
            vfloat64m2_t vdy = __riscv_vfsub_vv_f64m2(vy1, vy0, vl);

            vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vdx, vdx, vl);
            vsq = __riscv_vfadd_vv_f64m2(vsq, __riscv_vfmul_vv_f64m2(vdy, vdy, vl), vl);

            vfloat64m2_t vdist = __riscv_vfsqrt_v_f64m2(vsq, vl);
            vsum = __riscv_vfadd_vv_f64m2_tu(vsum, vsum, vdist, vl);

            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vl_acc);
        len += __riscv_vfmv_f_s_f64m1_f64(vred);

        cnt++;
    }

    if (out_cnt) *out_cnt = cnt;
    return len;
}
