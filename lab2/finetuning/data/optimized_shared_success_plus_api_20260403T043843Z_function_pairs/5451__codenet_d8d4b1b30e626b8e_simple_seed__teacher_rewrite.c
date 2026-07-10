/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5451
 * Dataset record id: teacher::codenet_d8d4b1b30e626b8e_simple_seed::grounded_direct_v1
 * sample_id: codenet_d8d4b1b30e626b8e_simple_seed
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
void powi_array_inplace(double *x, double *out, int n, long long ntimes) {
    if (n <= 0) return;
    for (int i = 0; i < n; ++i) out[i] = 1.0;
    if (ntimes <= 0) return;
    while (ntimes > 0) {
        double use = (ntimes & 1LL) ? 1.0 : 0.0;
        for (int i = 0; i < n; ++i) {
            out[i] = out[i] * (1.0 + use * (x[i] - 1.0));
            x[i] = x[i] * x[i];
        }
        ntimes >>= 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void powi_array_inplace(double *x, double *out, int n, long long ntimes)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
        __riscv_vse64_v_f64m1(out + i, vone, vl);
        i += (int)vl;
    }
    if (ntimes <= 0) return;

    while (ntimes > 0) {
        if (ntimes & 1LL) {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
                vfloat64m1_t vout = __riscv_vle64_v_f64m1(out + i, vl);
                vout = __riscv_vfmul_vv_f64m1(vout, vx, vl);
                __riscv_vse64_v_f64m1(out + i, vout, vl);
                __riscv_vse64_v_f64m1(x + i, __riscv_vfmul_vv_f64m1(vx, vx, vl), vl);
                i += (int)vl;
            }
        } else {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
                __riscv_vse64_v_f64m1(x + i, __riscv_vfmul_vv_f64m1(vx, vx, vl), vl);
                i += (int)vl;
            }
        }

        ntimes >>= 1;
    }
}
