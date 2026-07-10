/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2429
 * Dataset record id: teacher::codenet_5814eb548a6cc2f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_5814eb548a6cc2f2_simple_seed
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
float simple_seed_fp(float *dst, const float *src, int n, float scale, float add) {
    int i = 0;
    float sum = 0.0f;
    while (i < n) {
        float x = src[i];
        x = x * scale + add;
        dst[i] = x;
        sum += x;
        i++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_seed_fp(float *dst, const float *src, int n, float scale, float add)
{
    if (n <= 0) {
        return 0.0f;
    }

    int i = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(src + i, vl);
        vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vx, scale, vl);
        vout = __riscv_vfadd_vf_f32m1(vout, add, vl);

        __riscv_vse32_v_f32m1(dst + i, vout, vl);

        vacc = __riscv_vfadd_vv_f32m1(vacc, vout, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float sum = 0.0f;
    __riscv_vse32_v_f32m1(&sum, vred, 1);
    return sum;
}
