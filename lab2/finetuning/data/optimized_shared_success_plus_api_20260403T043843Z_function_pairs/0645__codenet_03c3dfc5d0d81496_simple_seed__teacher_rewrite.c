/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0645
 * Dataset record id: teacher::codenet_03c3dfc5d0d81496_simple_seed::grounded_direct_v1
 * sample_id: codenet_03c3dfc5d0d81496_simple_seed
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
double kai(int n, int len, double *restrict out) {
    double p = 1.0;
    for (int i = 0; i < n; ++i) p *= 0.5;
    double pp = (1.0 - p) / p;
    double t = p * pp;
    double r = 1.0 + t + t * pp;
    for (int i = 0; i < len; ++i) out[i] = r;
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double kai(int n, int len, double *restrict out) {
    double p = 1.0;
    for (int i = 0; i < n; ++i) p *= 0.5;
    double pp = (1.0 - p) / p;
    double t = p * pp;
    double r = 1.0 + t + t * pp;

    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(len - i));
        vfloat64m1_t vr = __riscv_vfmv_v_f_f64m1(r, vl);
        __riscv_vse64_v_f64m1(out + i, vr, vl);
        i += (int)vl;
    }

    return r;
}
