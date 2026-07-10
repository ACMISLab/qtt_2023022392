/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4190
 * Dataset record id: teacher::codenet_a0c2e2bff836baf0_simple_seed::grounded_direct_v1
 * sample_id: codenet_a0c2e2bff836baf0_simple_seed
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
double codenet_simple_seed_fp_v1(double *restrict out, const double *restrict in, int n, int num, int K)
{
    double res = 1.0;
    while (num < K) {
        res *= 0.5;
        num *= 2;
    }
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * res;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(double *restrict out, const double *restrict in, int n, int num, int K)
{
    double res = 1.0;
    while (num < K) {
        res *= 0.5;
        num *= 2;
    }

    if (n <= 0) {
        return res;
    }

    if (res == 1.0) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
            __riscv_vse64_v_f64m1(out + i, vin, vl);
            i += (int)vl;
        }
        return res;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
        vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vin, res, vl);
        __riscv_vse64_v_f64m1(out + i, vout, vl);
        i += (int)vl;
    }

    return res;
}
