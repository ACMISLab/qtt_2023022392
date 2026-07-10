/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5865
 * Dataset record id: teacher::codenet_f6d6cf89049144ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6d6cf89049144ca_simple_seed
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
void codenet_simple_seed_fp_v1(const double *restrict x, const double *restrict y, int n, double *restrict out) {
    extern double fabs(double);
    extern double sqrt(double);
    extern double cbrt(double);

    double total1 = 0.0;
    double total2 = 0.0;
    double total3 = 0.0;
    double total4 = 0.0;

    for (int i = 0; i < n; i++) {
        double tmp = fabs(y[i] - x[i]);
        total1 += tmp;
        double t2 = tmp * tmp;
        total2 += t2;
        total3 += t2 * tmp;
        total4 = (total4 < tmp) ? tmp : total4;
    }

    total2 = sqrt(total2);
    total3 = cbrt(total3);

    out[0] = total1;
    out[1] = total2;
    out[2] = total3;
    out[3] = total4;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const double *restrict x, const double *restrict y, int n, double *restrict out)
{
double fabs(double);
double sqrt(double);
double cbrt(double);

    double total1 = 0.0;
    double total2 = 0.0;
    double total3 = 0.0;
    double total4 = 0.0;

    if (n > 0) {
        const size_t vl = __riscv_vsetvl_e64m1((size_t)n);

        vfloat64m1_t vsum1 = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vsum2 = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vsum3 = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vmaxv = __riscv_vfmv_v_f_f64m1(0.0, vl);

        const size_t vec_end = (size_t)n - ((size_t)n % vl);
        for (size_t i = 0; i < vec_end; i += vl) {
            const vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            const vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);

            const vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vy, vx, vl);
            const vfloat64m1_t vabsd = __riscv_vfabs_v_f64m1(vdiff, vl);

            vsum1 = __riscv_vfadd_vv_f64m1(vsum1, vabsd, vl);

            const vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vabsd, vabsd, vl);
            vsum2 = __riscv_vfadd_vv_f64m1(vsum2, vsq, vl);

            const vfloat64m1_t vcube = __riscv_vfmul_vv_f64m1(vsq, vabsd, vl);
            vsum3 = __riscv_vfadd_vv_f64m1(vsum3, vcube, vl);

            vmaxv = __riscv_vfmax_vv_f64m1(vmaxv, vabsd, vl);
        }

        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);

        const vfloat64m1_t rsum1 = __riscv_vfredusum_vs_f64m1_f64m1(vsum1, vzero, vl);
        const vfloat64m1_t rsum2 = __riscv_vfredusum_vs_f64m1_f64m1(vsum2, vzero, vl);
        const vfloat64m1_t rsum3 = __riscv_vfredusum_vs_f64m1_f64m1(vsum3, vzero, vl);
        const vfloat64m1_t rmax = __riscv_vfredmax_vs_f64m1_f64m1(vmaxv, vzero, vl);

        const size_t vl1 = __riscv_vsetvl_e64m1(1);
        __riscv_vse64_v_f64m1(&total1, rsum1, vl1);
        __riscv_vse64_v_f64m1(&total2, rsum2, vl1);
        __riscv_vse64_v_f64m1(&total3, rsum3, vl1);
        __riscv_vse64_v_f64m1(&total4, rmax, vl1);

        for (int i = (int)vec_end; i < n; i++) {
            double tmp = fabs(y[i] - x[i]);
            total1 += tmp;
            double t2 = tmp * tmp;
            total2 += t2;
            total3 += t2 * tmp;
            total4 = (total4 < tmp) ? tmp : total4;
        }
    }

    total2 = sqrt(total2);
    total3 = cbrt(total3);

    out[0] = total1;
    out[1] = total2;
    out[2] = total3;
    out[3] = total4;
}
