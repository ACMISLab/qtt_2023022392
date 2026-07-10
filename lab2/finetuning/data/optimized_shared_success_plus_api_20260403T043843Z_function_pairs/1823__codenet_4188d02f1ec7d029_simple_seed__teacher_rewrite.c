/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1823
 * Dataset record id: teacher::codenet_4188d02f1ec7d029_simple_seed::grounded_direct_v1
 * sample_id: codenet_4188d02f1ec7d029_simple_seed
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
void init_f(int max_n, double *restrict fact, double *restrict factinv) {
    if (max_n > 0) {
        fact[0] = 1.0;
        for (int i = 0; i < max_n - 1; ++i) {
            fact[i + 1] = fact[i] * (double)(i + 1);
        }
        factinv[max_n - 1] = 1.0 / fact[max_n - 1];
        for (int i = max_n - 2; i >= 0; --i) {
            factinv[i] = factinv[i + 1] * (double)(i + 1);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_f(int max_n, double *restrict fact, double *restrict factinv)
{
    if (max_n > 0) {
        fact[0] = 1.0;
        for (int i = 0; i < max_n - 1; ++i) {
            fact[i + 1] = fact[i] * (double)(i + 1);
        }

        size_t i = 0;
        size_t n = (size_t)max_n;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1(n - i);
            vfloat64m1_t vf = __riscv_vle64_v_f64m1(fact + i, vl);
            vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
            vfloat64m1_t vinv = __riscv_vfdiv_vv_f64m1(vone, vf, vl);
            __riscv_vse64_v_f64m1(factinv + i, vinv, vl);
            i += vl;
        }
    }
}
