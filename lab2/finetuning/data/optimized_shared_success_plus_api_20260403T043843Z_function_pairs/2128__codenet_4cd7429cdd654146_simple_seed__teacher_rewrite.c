/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2128
 * Dataset record id: teacher::codenet_4cd7429cdd654146_simple_seed::grounded_direct_v1
 * sample_id: codenet_4cd7429cdd654146_simple_seed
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
void powe_scale(double *restrict out, const double *restrict in, int n, int r) {
    double c = 1.0;
    for (int k = 0; k < r; ++k) {
        c /= 2.0;
    }
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * c;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void powe_scale(double *restrict out, const double *restrict in, int n, int r)
{
    double c = 1.0;
    for (int k = 0; k < r; ++k) {
        c /= 2.0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m4((size_t)(n - i));
        vfloat64m4_t vx = __riscv_vle64_v_f64m4(in + i, vl);
        vfloat64m4_t vy = __riscv_vfmul_vf_f64m4(vx, c, vl);
        __riscv_vse64_v_f64m4(out + i, vy, vl);
        i += (int)vl;
    }
}
