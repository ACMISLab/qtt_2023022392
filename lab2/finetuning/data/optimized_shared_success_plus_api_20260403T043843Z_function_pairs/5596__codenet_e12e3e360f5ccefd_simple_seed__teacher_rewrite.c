/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5596
 * Dataset record id: teacher::codenet_e12e3e360f5ccefd_simple_seed::grounded_direct_v1
 * sample_id: codenet_e12e3e360f5ccefd_simple_seed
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
double rvv_lp_norm_fp_simple_seed(const double *restrict x, const double *restrict y, int n, double p)
{
    if (n <= 0 || p == 0.0) return 0.0;

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        d = (d < 0.0) ? -d : d;
        sum += pow(d, p);
    }
    return pow(sum, 1.0 / p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_lp_norm_fp_simple_seed(const double *restrict x,
                                  const double *restrict y, int n, double p)
{
    if (n <= 0 || p == 0.0) {
        return 0.0;
    }

    if (p == 2.0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)n);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vacc = vzero;

        int i = 0;
        while (i < n) {
            uint64_t remaining = (uint64_t)(n - i);
            vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vl);

            vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1_m(m, y + i, vl);

            vx = __riscv_vmerge_vvm_f64m1(vzero, vx, m, vl);
            vy = __riscv_vmerge_vvm_f64m1(vzero, vy, m, vl);

            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
            vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);

            i += (int)vl;
        }

        size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vl1);
        vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vinit, vl);

        double sum = 0.0;
        __riscv_vse64_v_f64m1(&sum, vres, vl1);
        return sqrt(sum);
    }

    if (p == 1.0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)n);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vacc = vzero;

        int i = 0;
        while (i < n) {
            uint64_t remaining = (uint64_t)(n - i);
            vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vl);

            vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1_m(m, y + i, vl);

            vx = __riscv_vmerge_vvm_f64m1(vzero, vx, m, vl);
            vy = __riscv_vmerge_vvm_f64m1(vzero, vy, m, vl);

            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
            vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vabs, vl);

            i += (int)vl;
        }

        size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vl1);
        vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vinit, vl);

        double sum = 0.0;
        __riscv_vse64_v_f64m1(&sum, vres, vl1);
        return sum;
    }

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        d = (d < 0.0) ? -d : d;
        sum += pow(d, p);
    }
    return pow(sum, 1.0 / p);
}
