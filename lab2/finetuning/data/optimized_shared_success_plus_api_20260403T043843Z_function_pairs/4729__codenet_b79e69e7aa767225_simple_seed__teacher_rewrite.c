/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4729
 * Dataset record id: teacher::codenet_b79e69e7aa767225_simple_seed::grounded_direct_v1
 * sample_id: codenet_b79e69e7aa767225_simple_seed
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
double rvv_seed_pathlen_sum(const double *restrict xs,
                            const double *restrict ys,
                            const int *restrict a,
                            int n)
{
    double sqrt(double);

    double ans = 0.0;
    for (int i = 0; i < n - 1; ++i) {
        int i0 = a[i] - 1;
        int i1 = a[i + 1] - 1;
        double dx = xs[i1] - xs[i0];
        double dy = ys[i1] - ys[i0];
        ans += sqrt(dx * dx + dy * dy);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_pathlen_sum(const double *restrict xs, const double *restrict ys, const int *restrict a, int n)
{
    double sqrt(double);

    if (n <= 1) return 0.0;

    const size_t m = (size_t)(n - 1);
    size_t vlmax = __riscv_vsetvl_e64m1(m);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (size_t i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e64m1(m - i);

        vuint32mf2_t idx0 = __riscv_vle32_v_u32mf2((const uint32_t *)(a + i), vl);
        vuint32mf2_t idx1 = __riscv_vle32_v_u32mf2((const uint32_t *)(a + i + 1), vl);
        idx0 = __riscv_vsub_vx_u32mf2(idx0, 1u, vl);
        idx1 = __riscv_vsub_vx_u32mf2(idx1, 1u, vl);

        vuint32mf2_t off0 = __riscv_vsll_vx_u32mf2(idx0, 3, vl);
        vuint32mf2_t off1 = __riscv_vsll_vx_u32mf2(idx1, 3, vl);

        vfloat64m1_t x0 = __riscv_vluxei32_v_f64m1(xs, off0, vl);
        vfloat64m1_t x1 = __riscv_vluxei32_v_f64m1(xs, off1, vl);
        vfloat64m1_t y0 = __riscv_vluxei32_v_f64m1(ys, off0, vl);
        vfloat64m1_t y1 = __riscv_vluxei32_v_f64m1(ys, off1, vl);

        vfloat64m1_t dx = __riscv_vfsub_vv_f64m1(x1, x0, vl);
        vfloat64m1_t dy = __riscv_vfsub_vv_f64m1(y1, y0, vl);

        vfloat64m1_t d2 = __riscv_vfmul_vv_f64m1(dx, dx, vl);
        d2 = __riscv_vfmacc_vv_f64m1(d2, dy, dy, vl);
        vfloat64m1_t dist = __riscv_vfsqrt_v_f64m1(d2, vl);

        vsum = __riscv_vfadd_vv_f64m1(vsum, dist, vl);
        i += vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
