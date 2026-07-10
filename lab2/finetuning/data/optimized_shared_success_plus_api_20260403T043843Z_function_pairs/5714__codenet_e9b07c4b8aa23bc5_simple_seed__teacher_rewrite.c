/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5714
 * Dataset record id: teacher::codenet_e9b07c4b8aa23bc5_simple_seed::grounded_direct_v1
 * sample_id: codenet_e9b07c4b8aa23bc5_simple_seed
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
void fexp(double *restrict a, int b, double *restrict out, int n) {
    for (int i = 0; i < n; ++i) out[i] = 1.0;

    unsigned int bb = (unsigned int)b;
    while (bb) {
        for (int i = 0; i < n; ++i) {
            out[i] = (bb & 1u) ? (out[i] * a[i]) : out[i];
            a[i] = a[i] * a[i];
        }
        bb >>= 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fexp(double *restrict a, int b, double *restrict out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
        __riscv_vse64_v_f64m1(out + i, vone, vl);
        i += (int)vl;
    }

    unsigned int bb = (unsigned int)b;
    while (bb) {
        if (bb & 1u) {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
                vfloat64m1_t vout = __riscv_vle64_v_f64m1(out + i, vl);
                vout = __riscv_vfmul_vv_f64m1(vout, va, vl);
                va = __riscv_vfmul_vv_f64m1(va, va, vl);
                __riscv_vse64_v_f64m1(out + i, vout, vl);
                __riscv_vse64_v_f64m1(a + i, va, vl);
                i += (int)vl;
            }
        } else {
            for (int i = 0; i < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
                vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
                va = __riscv_vfmul_vv_f64m1(va, va, vl);
                __riscv_vse64_v_f64m1(a + i, va, vl);
                i += (int)vl;
            }
        }

        bb >>= 1;
    }
}
