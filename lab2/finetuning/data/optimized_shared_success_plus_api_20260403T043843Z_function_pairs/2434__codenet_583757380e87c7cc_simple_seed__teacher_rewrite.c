/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2434
 * Dataset record id: teacher::codenet_583757380e87c7cc_simple_seed::grounded_direct_v1
 * sample_id: codenet_583757380e87c7cc_simple_seed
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
void rvv_seed_scale_by_digit_sum_f32(float *restrict out, const float *restrict in, int n, long long num)
{
    long long tmp = num;
    long long sum = 0;
    while (tmp != 0) {
        sum += tmp % 10;
        tmp /= 10;
    }

    long double tmp2 = ((long double)num) / sum;
    float scale = (float)tmp2;

    for (int i = 0; i < n; ++i) {
        out[i] = in[i] * scale;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_scale_by_digit_sum_f32(float *restrict out, const float *restrict in, int n, long long num)
{
    long long tmp = num;
    long long sum = 0;
    while (tmp != 0) {
        sum += tmp % 10;
        tmp /= 10;
    }

    long double tmp2 = ((long double)num) / (long double)sum;
    float scale = (float)tmp2;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t vin = __riscv_vle32_v_f32m4(in + i, vl);
        vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vin, scale, vl);
        __riscv_vse32_v_f32m4(out + i, vout, vl);
        i += (int)vl;
    }
}
