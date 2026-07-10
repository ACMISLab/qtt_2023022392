/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1562
 * Dataset record id: teacher::codenet_37c9c2bc2db436cf_simple_seed::grounded_direct_v1
 * sample_id: codenet_37c9c2bc2db436cf_simple_seed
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
void nCk_scale_float(float *restrict y, const float *restrict x, int len, int n, int k) {
    double res = 1.0;
    for (int i = 0; i < n; i++) {
        res *= 0.5;
    }
    for (int i = 0; i < k; i++) {
        res *= (double)(n - i);
        res /= (double)(i + 1);
    }
    float scale = (float)res;
    for (int i = 0; i < len; i++) {
        y[i] = x[i] * scale;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void nCk_scale_float(float *restrict y, const float *restrict x, int len, int n, int k)
{
    double res = 1.0;
    for (int i = 0; i < n; i++) {
        res *= 0.5;
    }
    for (int i = 0; i < k; i++) {
        res *= (double)(n - i);
        res /= (double)(i + 1);
    }
    float scale = (float)res;

    if (len <= 0) {
        return;
    }

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - i));
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(x + i, vl);
        vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vx, scale, vl);
        __riscv_vse32_v_f32m8(y + i, vout, vl);
        i += (int)vl;
    }
}
