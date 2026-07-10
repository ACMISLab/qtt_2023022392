/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0632
 * Dataset record id: teacher::codenet_02920361b40e7a79_simple_seed::grounded_direct_v1
 * sample_id: codenet_02920361b40e7a79_simple_seed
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
void combination(const double *a, const double *b, double *out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void combination(const double *a, const double *b, double *out, int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));
        vfloat64m2_t va = __riscv_vle64_v_f64m2(a + i, vl);
        vfloat64m2_t vb = __riscv_vle64_v_f64m2(b + i, vl);
        __riscv_vse64_v_f64m2(out + i, __riscv_vfmul_vv_f64m2(va, vb, vl), vl);
        i += (int)vl;
    }
}
