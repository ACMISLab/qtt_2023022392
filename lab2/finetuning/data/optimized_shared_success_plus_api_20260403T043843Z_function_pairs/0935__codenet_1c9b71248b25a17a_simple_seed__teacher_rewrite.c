/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0935
 * Dataset record id: teacher::codenet_1c9b71248b25a17a_simple_seed::grounded_direct_v1
 * sample_id: codenet_1c9b71248b25a17a_simple_seed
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
double codenet_simple_seed_fp_v1(const float *restrict x, float *restrict y, int n, int res, double goukei)
{
    double keisan = 1.0;
    for (int j = 0; j < res; ++j) {
        keisan /= 2.0;
    }

    double add = keisan / (double)n;
    goukei += add;

    for (int i = 0; i < n; ++i) {
        y[i] = x[i] + (float)add;
    }

    return goukei;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(const float *restrict x, float *restrict y, int n, int res, double goukei)
{
    double keisan = 1.0;
    for (int j = 0; j < res; ++j) {
        keisan /= 2.0;
    }

    double add = keisan / (double)n;
    goukei += add;

    float addf = (float)add;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vfloat32m8_t vx = __riscv_vle32_v_f32m8(x + i, vl);
        vx = __riscv_vfadd_vf_f32m8(vx, addf, vl);
        __riscv_vse32_v_f32m8(y + i, vx, vl);
        i += (int)vl;
    }

    return goukei;
}
