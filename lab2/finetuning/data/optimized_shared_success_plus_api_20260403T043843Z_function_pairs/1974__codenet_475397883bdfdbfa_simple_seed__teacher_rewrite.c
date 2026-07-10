/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1974
 * Dataset record id: teacher::codenet_475397883bdfdbfa_simple_seed::grounded_direct_v1
 * sample_id: codenet_475397883bdfdbfa_simple_seed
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
double sum_distance_values(const double *d, int V) {
    double total = 0.0;
    for (int i = V - 1; i >= 0; --i) {
        total += d[i];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sum_distance_values(const double *d, int V)
{
    if (V <= 0) return 0.0;

    int i = V;
    size_t vl = __riscv_vsetvl_e64m1((size_t)i);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

    while (i >= (int)vl) {
        i -= (int)vl;
        vfloat64m1_t v = __riscv_vle64_v_f64m1(d + i, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
    double total = 0.0;
    __riscv_vse64_v_f64m1(&total, vsum, 1);

    for (int j = i - 1; j >= 0; --j) {
        total += d[j];
    }

    return total;
}
