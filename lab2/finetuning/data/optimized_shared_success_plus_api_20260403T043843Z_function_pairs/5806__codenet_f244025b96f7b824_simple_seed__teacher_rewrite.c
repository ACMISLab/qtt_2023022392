/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5806
 * Dataset record id: teacher::codenet_f244025b96f7b824_simple_seed::grounded_direct_v1
 * sample_id: codenet_f244025b96f7b824_simple_seed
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
double dp0_prefix_prob(int n, const double *p, double *dp0){
    int m = n;
    if (m < 0) m = 0;
    dp0[0] = 1.0;
    for (int i = 1; i <= m; ++i) {
        double pi = p[i];
        dp0[i] = dp0[i - 1] * (1.0 - pi);
    }
    return dp0[m];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dp0_prefix_prob(int n, const double *p, double *dp0)
{
    int m = n;
    if (m < 0) m = 0;

    dp0[0] = 1.0;
    if (m == 0) return dp0[0];

    int i = 1;
    double carry = 1.0;

    while (i <= m) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - i + 1));

        vfloat64m1_t vp = __riscv_vle64_v_f64m1(p + i, vl);
        vfloat64m1_t vf = __riscv_vfrsub_vf_f64m1(vp, 1.0, vl);

        vfloat64m1_t vscan = vf;
        vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);

        for (size_t off = 1; off < vl; off <<= 1) {
            vfloat64m1_t vtmp = __riscv_vslideup_vx_f64m1(vone, vscan, off, vl);
            vscan = __riscv_vfmul_vv_f64m1(vscan, vtmp, vl);
        }

        vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vscan, carry, vl);
        __riscv_vse64_v_f64m1(dp0 + i, vout, vl);

        vfloat64m1_t vlast = __riscv_vslidedown_vx_f64m1(vscan, vl - 1, vl);
        double last = __riscv_vfmv_f_s_f64m1_f64(vlast);
        carry *= last;

        i += (int)vl;
    }

    return dp0[m];
}
