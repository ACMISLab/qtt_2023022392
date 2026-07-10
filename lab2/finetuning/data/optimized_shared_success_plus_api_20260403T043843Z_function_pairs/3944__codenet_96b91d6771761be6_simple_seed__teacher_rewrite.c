/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3944
 * Dataset record id: teacher::codenet_96b91d6771761be6_simple_seed::grounded_direct_v1
 * sample_id: codenet_96b91d6771761be6_simple_seed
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
int C(int n, int k, const float *restrict in, float *restrict out, int len) {
    double res = 1.0;
    for (int i = 1; i <= k; ++i)
        res = res * (double)(n - k + i) / (double)i;

    float scale = (float)res;
    for (int j = 0; j < len; ++j)
        out[j] = in[j] * scale;

    return (int)(res + 0.01);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int C(int n, int k, const float *restrict in, float *restrict out, int len)
{
    double res = 1.0;
    for (int i = 1; i <= k; ++i)
        res = res * (double)(n - k + i) / (double)i;

    float scale = (float)res;

    const float *pin = in;
    float *pout = out;
    size_t remaining = (len > 0) ? (size_t)len : 0u;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vfloat32m8_t vin = __riscv_vle32_v_f32m8(pin, vl);
        vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vin, scale, vl);
        __riscv_vse32_v_f32m8(pout, vout, vl);
        pin += vl;
        pout += vl;
        remaining -= vl;
    }

    return (int)(res + 0.01);
}
