/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2828
 * Dataset record id: teacher::codenet_67e00aa88a59aa7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_67e00aa88a59aa7d_simple_seed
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
void expectation_add_bias_f32(int p, const float *restrict x, float *restrict y, int n) {
    double A = 0.0;
    for (int i = 1; i <= p; i++) {
        A += (double)i;
    }
    A /= (double)p;

    const float bias = (float)A;
    for (int i = 0; i < n; ++i) {
        y[i] = x[i] + bias;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void expectation_add_bias_f32(int p, const float *restrict x, float *restrict y, int n)
{
    double A = 0.0;
    for (int i = 1; i <= p; i++) {
        A += (double)i;
    }
    A /= (double)p;

    const float bias = (float)A;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(x + i, vl);
        vfloat32m8_t vout = __riscv_vfadd_vf_f32m8(vx, bias, vl);
        __riscv_vse32_v_f32m8(y + i, vout, vl);
        i += (int)vl;
    }
}
