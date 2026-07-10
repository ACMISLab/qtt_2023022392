/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2683
 * Dataset record id: teacher::codenet_62aaabc68677bf75_simple_seed::grounded_direct_v1
 * sample_id: codenet_62aaabc68677bf75_simple_seed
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
double ruizyo(double m, const float *restrict in, float *restrict out, int n) {
    double ret = 1.0;
    for (double i = 0.0; i < m; i += 1.0) {
        ret *= 2.0;
    }

    float f = (float)ret;
    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * f;
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double ruizyo(double m, const float *restrict in, float *restrict out, int n)
{
    double ret = 1.0;
    for (double i = 0.0; i < m; i += 1.0) {
        ret *= 2.0;
    }

    float f = (float)ret;
    const float *pin = in;
    float *pout = out;
    int remaining = n;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(pin, vl);
        vfloat32m1_t vy = __riscv_vfmul_vf_f32m1(vx, f, vl);
        __riscv_vse32_v_f32m1(pout, vy, vl);
        pin += vl;
        pout += vl;
        remaining -= (int)vl;
    }

    return ret;
}
