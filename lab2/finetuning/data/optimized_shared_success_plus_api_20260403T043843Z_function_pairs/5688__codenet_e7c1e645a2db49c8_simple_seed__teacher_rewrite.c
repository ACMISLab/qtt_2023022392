/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5688
 * Dataset record id: teacher::codenet_e7c1e645a2db49c8_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7c1e645a2db49c8_simple_seed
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
int simple_seed(const double *a, const double *b, double *c, int n, int k, double mid) {
    double sum = 0.0;
    int m = n - k;
    for (int i = 0; i < n; ++i) {
        double v = a[i] - mid * b[i];
        c[i] = v;
        if (i < m) sum += v;
    }
    return sum >= 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const double *a, const double *b, double *c, int n, int k, double mid)
{
    if (n <= 0) {
        return 1;
    }

    double sum = 0.0;
    int m = n - k;
    int sum_limit = m <= 0 ? 0 : (m < n ? m : n);

    int i = 0;
    if (sum_limit > 0) {
        size_t vlmax = __riscv_vsetvlmax_e64m1();
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (; i < sum_limit; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(sum_limit - i));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
            vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);
            vfloat64m1_t vv =
                __riscv_vfsub_vv_f64m1(va, __riscv_vfmul_vf_f64m1(vb, mid, vl), vl);
            __riscv_vse64_v_f64m1(c + i, vv, vl);
            vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, vv, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);
        vfloat64m1_t vv =
            __riscv_vfsub_vv_f64m1(va, __riscv_vfmul_vf_f64m1(vb, mid, vl), vl);
        __riscv_vse64_v_f64m1(c + i, vv, vl);
        i += (int)vl;
    }

    return sum >= 0.0;
}
