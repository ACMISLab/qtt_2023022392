/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2384
 * Dataset record id: teacher::codenet_567fcfa7019fdf67_simple_seed::grounded_direct_v1
 * sample_id: codenet_567fcfa7019fdf67_simple_seed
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
void dfs_path_sum_fp(int n, const int *restrict perm, const float *restrict x, const float *restrict y, double *restrict sum, int *restrict cnt) {
    double acc = *sum;
    int c = *cnt + 1;
    for (int i = 0; i < n - 1; ++i) {
        int ii = perm[i];
        int jj = perm[i + 1];
        float dx = x[ii] - x[jj];
        float dy = y[ii] - y[jj];
        float d2 = dx * dx + dy * dy;
        acc += (double)__builtin_sqrtf(d2);
    }
    *sum = acc;
    *cnt = c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs_path_sum_fp(int n, const int *restrict perm, const float *restrict x, const float *restrict y, double *restrict sum, int *restrict cnt)
{
    double acc = *sum;
    int c = *cnt + 1;

    int m = n - 1;
    if (m > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vacc = vzero;

        size_t n_full = ((size_t)m / vlmax) * vlmax;
        size_t i = 0;
        for (; i < n_full; i += vlmax) {
            vuint32m1_t vi = __riscv_vle32_v_u32m1((const uint32_t *)(perm + i), vlmax);
            vuint32m1_t vj = __riscv_vle32_v_u32m1((const uint32_t *)(perm + i + 1), vlmax);

            vuint32m1_t off_i = __riscv_vsll_vx_u32m1(vi, 2, vlmax);
            vuint32m1_t off_j = __riscv_vsll_vx_u32m1(vj, 2, vlmax);

            vfloat32m1_t vxi = __riscv_vluxei32_v_f32m1(x, off_i, vlmax);
            vfloat32m1_t vxj = __riscv_vluxei32_v_f32m1(x, off_j, vlmax);
            vfloat32m1_t vyi = __riscv_vluxei32_v_f32m1(y, off_i, vlmax);
            vfloat32m1_t vyj = __riscv_vluxei32_v_f32m1(y, off_j, vlmax);

            vfloat32m1_t vdx = __riscv_vfsub_vv_f32m1(vxi, vxj, vlmax);
            vfloat32m1_t vdy = __riscv_vfsub_vv_f32m1(vyi, vyj, vlmax);

            vfloat32m1_t vd2 = __riscv_vfmul_vv_f32m1(vdx, vdx, vlmax);
            vd2 = __riscv_vfmacc_vv_f32m1(vd2, vdy, vdy, vlmax);

            vacc = __riscv_vfadd_vv_f32m1(vacc, __riscv_vfsqrt_v_f32m1(vd2, vlmax), vlmax);
        }

        vfloat32m1_t red = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float sum_f = 0.0f;
        __riscv_vse32_v_f32m1(&sum_f, red, vl1);
        acc += (double)sum_f;

        for (int ii = (int)n_full; ii < m; ++ii) {
            int i0 = perm[ii];
            int i1 = perm[ii + 1];
            float dx = x[i0] - x[i1];
            float dy = y[i0] - y[i1];
            float d2 = dx * dx + dy * dy;
            acc += (double)__builtin_sqrtf(d2);
        }
    }

    *sum = acc;
    *cnt = c;
}
