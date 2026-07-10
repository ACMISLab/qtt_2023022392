/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7122
 * Dataset record id: teacher::codenet_d9b83feba52ca544_simple_seed::grounded_direct_v1
 * sample_id: codenet_d9b83feba52ca544_simple_seed
 * split: val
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
int rvv_seed_sum_perm_dist_fp(const float *restrict perm_points, int perm_count, int n, double *restrict out_total)
{
    extern float fabsf(float);

    int cnt = 0;
    double total = 0.0;

    if (!perm_points || perm_count <= 0 || n <= 1) {
        if (out_total) *out_total = 0.0;
        return 0;
    }

    for (int perm = 0; perm < perm_count; ++perm) {
        int base = perm * n;
        for (int i = 1; i < n; ++i) {
            float a = perm_points[base + i];
            float b = perm_points[base + i - 1];
            total += (double)fabsf(a - b);
        }
        cnt++;
    }

    if (out_total) *out_total = total;
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_seed_sum_perm_dist_fp(const float *restrict perm_points,
                              int perm_count,
                              int n,
                              double *restrict out_total) {
    int cnt = 0;
    double total = 0.0;

    if (!perm_points || perm_count <= 0 || n <= 1) {
        if (out_total) {
            *out_total = 0.0;
        }
        return 0;
    }

    size_t len = (size_t)(n - 1);
    size_t vlmax = __riscv_vsetvl_e32m1(len);

    for (int perm = 0; perm < perm_count; ++perm) {
        int base = perm * n;

        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        for (size_t off = 0; off < len;) {
            size_t vl = __riscv_vsetvl_e32m1(len - off);

            const float *p0 = perm_points + base + (int)off;
            const float *p1 = p0 + 1;

            vfloat32m1_t vb = __riscv_vle32_v_f32m1(p0, vl);
            vfloat32m1_t va = __riscv_vle32_v_f32m1(p1, vl);

            vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(va, vb, vl);
            vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vl);
            vfloat64m2_t vabsd = __riscv_vfwcvt_f_f_v_f64m2(vabs, vl);

            vacc = __riscv_vfadd_vv_f64m2_tu(vacc, vacc, vabsd, vl);
            off += vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredosum_vs_f64m2_f64m1(vacc, vzero, vlmax);
        total += __riscv_vfmv_f_s_f64m1_f64(vred);
        cnt++;
    }

    if (out_total) {
        *out_total = total;
    }
    return cnt;
}
