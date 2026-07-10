/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1133
 * Dataset record id: teacher::codenet_27e459615d9b2300_simple_seed::grounded_direct_v1
 * sample_id: codenet_27e459615d9b2300_simple_seed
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
int rvv_seed_path_distance_sums_fp(int n,
                                  const int *restrict idx,
                                  const double *restrict px,
                                  const double *restrict py,
                                  int iters,
                                  double *restrict sums)
{
    int cnt = 0;
    if (iters <= 0) return 0;

    do {
        double sum = 0.0;
        for (int i = 0; i < n - 1; i++) {
            int a = idx[i];
            int b = idx[i + 1];
            double dx = px[a] - px[b];
            double dy = py[a] - py[b];
            sum += __builtin_sqrt(dx * dx + dy * dy);
        }
        sums[cnt] = sum;
        cnt++;
    } while (cnt < iters);

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_seed_path_distance_sums_fp(int n,
                                  const int *restrict idx,
                                  const double *restrict px,
                                  const double *restrict py,
                                  int iters,
                                  double *restrict sums)
{
    if (iters <= 0) {
        return 0;
    }

    double total = 0.0;
    if (n > 1) {
        const int end = n - 1;

        size_t vlmax = __riscv_vsetvl_e64m1((size_t)end);
        const int vec_len = (int)vlmax;
        const int vec_end = end - (end % vec_len);

        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int i = 0; i < vec_end; i += vec_len) {
            (void)__riscv_vsetvl_e32mf2(vlmax);
            vuint32mf2_t a_idx = __riscv_vle32_v_u32mf2((const uint32_t *)(idx + i), vlmax);
            vuint32mf2_t b_idx = __riscv_vle32_v_u32mf2((const uint32_t *)(idx + i + 1), vlmax);
            vuint32mf2_t off_a = __riscv_vsll_vx_u32mf2(a_idx, 3, vlmax);
            vuint32mf2_t off_b = __riscv_vsll_vx_u32mf2(b_idx, 3, vlmax);

            (void)__riscv_vsetvl_e64m1(vlmax);
            vfloat64m1_t pxa = __riscv_vluxei32_v_f64m1(px, off_a, vlmax);
            vfloat64m1_t pxb = __riscv_vluxei32_v_f64m1(px, off_b, vlmax);
            vfloat64m1_t pya = __riscv_vluxei32_v_f64m1(py, off_a, vlmax);
            vfloat64m1_t pyb = __riscv_vluxei32_v_f64m1(py, off_b, vlmax);

            vfloat64m1_t dx = __riscv_vfsub_vv_f64m1(pxa, pxb, vlmax);
            vfloat64m1_t dy = __riscv_vfsub_vv_f64m1(pya, pyb, vlmax);
            vfloat64m1_t dx2 = __riscv_vfmul_vv_f64m1(dx, dx, vlmax);
            vfloat64m1_t dy2 = __riscv_vfmul_vv_f64m1(dy, dy, vlmax);
            vfloat64m1_t dist2 = __riscv_vfadd_vv_f64m1(dx2, dy2, vlmax);
            vfloat64m1_t dist = __riscv_vfsqrt_v_f64m1(dist2, vlmax);

            vsum = __riscv_vfadd_vv_f64m1(vsum, dist, vlmax);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        __riscv_vse64_v_f64m1(&total, vred, (size_t)1);

        for (int i = vec_end; i < end; i++) {
            int a = idx[i];
            int b = idx[i + 1];
            double dx = px[a] - px[b];
            double dy = py[a] - py[b];
            total += __builtin_sqrt(dx * dx + dy * dy);
        }
    }

    for (int cnt = 0; cnt < iters; ++cnt) {
        sums[cnt] = total;
    }

    return iters;
}
