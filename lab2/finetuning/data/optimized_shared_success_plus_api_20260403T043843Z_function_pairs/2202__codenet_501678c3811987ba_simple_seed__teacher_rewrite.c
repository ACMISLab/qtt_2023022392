/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2202
 * Dataset record id: teacher::codenet_501678c3811987ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_501678c3811987ba_simple_seed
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
double mean(int n, double *restrict p) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += p[i];
    }
    return sum / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double mean(int n, double *restrict p)
{
    if (n <= 0) {
        return 0.0 / (double)n;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    if ((size_t)n <= vlmax) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vacc = __riscv_vle64_v_f64m1(p, vl);
        vfloat64m1_t vred =
            __riscv_vfredusum_vs_f64m1_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, vl), vl);
        double sum;
        __riscv_vse64_v_f64m1(&sum, vred, __riscv_vsetvl_e64m1(1));
        return sum / (double)n;
    }

    size_t vl = vlmax;
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);
    int step = (int)vl;

    int i = 0;
    int vec_end = n - (n % step);
    for (; i < vec_end; i += step) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(p + i, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
    }

    vfloat64m1_t vred =
        __riscv_vfredusum_vs_f64m1_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, vl), vl);
    double sum;
    __riscv_vse64_v_f64m1(&sum, vred, __riscv_vsetvl_e64m1(1));

    for (; i < n; ++i) {
        sum += p[i];
    }

    return sum / (double)n;
}
