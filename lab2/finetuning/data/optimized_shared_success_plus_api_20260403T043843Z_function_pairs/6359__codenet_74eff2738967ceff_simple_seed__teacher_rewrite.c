/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6359
 * Dataset record id: teacher::codenet_74eff2738967ceff_simple_seed::skeleton_first_v1
 * sample_id: codenet_74eff2738967ceff_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int seed_simple_fp(double *a, const double *v, const double *t, int n, double x, double y1){
    int idx = 0;
    a[idx++] = v[0];
    a[idx++] = y1;
    double tsum = 0.0;
    for(int k = 1; k <= n + 1; ++k){
        tsum += t[k - 1];
        double y2 = -(x - tsum) + v[k];
        a[idx++] = y2;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_simple_fp(double *a, const double *v, const double *t, int n, double x, double y1)
{
    int idx = 0;
    a[idx++] = v[0];
    a[idx++] = y1;

    int count = n + 1;
    if (count <= 0) {
        return idx;
    }

    double carry = 0.0;
    int i = 0;

    while (i < count) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - i));

        vfloat64m1_t vt = __riscv_vle64_v_f64m1(t + i, vl);
        vfloat64m1_t vv = __riscv_vle64_v_f64m1(v + 1 + i, vl);

        vfloat64m1_t vprefix = vt;
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vfloat64m1_t vshift = __riscv_vslideup_vx_f64m1(vzero, vprefix, off, vl);
            vprefix = __riscv_vfadd_vv_f64m1(vprefix, vshift, vl);
        }

        vfloat64m1_t vtmp = __riscv_vfadd_vf_f64m1(vprefix, carry - x, vl);
        vfloat64m1_t vy = __riscv_vfadd_vv_f64m1(vtmp, vv, vl);
        __riscv_vse64_v_f64m1(a + idx + i, vy, vl);

        vfloat64m1_t vlast = __riscv_vslidedown_vx_f64m1(vprefix, vl - 1, vl);
        carry += __riscv_vfmv_f_s_f64m1_f64(vlast);

        i += (int)vl;
    }

    return idx + count;
}
