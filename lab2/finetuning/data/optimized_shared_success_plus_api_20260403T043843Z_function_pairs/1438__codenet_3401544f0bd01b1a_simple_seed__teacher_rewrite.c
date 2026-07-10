/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1438
 * Dataset record id: teacher::codenet_3401544f0bd01b1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_3401544f0bd01b1a_simple_seed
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
double fac(int n, const float *restrict in, float *restrict out) {
    int ret = 1;
    for (int i = 1; i <= n; ++i) ret *= i;
    const float f = (float)(double)ret;
    for (int i = 0; i < n; ++i) out[i] = in[i] * f;
    return (double)ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double fac(int n, const float *restrict in, float *restrict out)
{
    int ret = 1;
    for (int i = 1; i <= n; ++i) ret *= i;

    const float f = (float)(double)ret;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(in + i, vl);
        vfloat32m8_t vy = __riscv_vfmul_vf_f32m8(vx, f, vl);
        __riscv_vse32_v_f32m8(out + i, vy, vl);
        i += (int)vl;
    }

    return (double)ret;
}
