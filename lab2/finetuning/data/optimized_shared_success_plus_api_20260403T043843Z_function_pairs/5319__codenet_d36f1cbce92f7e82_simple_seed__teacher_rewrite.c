/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5319
 * Dataset record id: teacher::codenet_d36f1cbce92f7e82_simple_seed::grounded_direct_v1
 * sample_id: codenet_d36f1cbce92f7e82_simple_seed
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
void simple_seed_fp(float *dst, const float *src, int n) {
    for (int i = 0; i < n; ++i) {
        float x = src[i];
        float y = x * 1.25f - 0.75f;
        y = (y < -1.0f) ? -1.0f : y;
        y = (y > 1.0f) ? 1.0f : y;
        dst[i] = y;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fp(float *dst, const float *src, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(src + i, vl);

        vfloat32m1_t vy = __riscv_vfmul_vf_f32m1(vx, 1.25f, vl);
        vy = __riscv_vfadd_vf_f32m1(vy, -0.75f, vl);

        vy = __riscv_vfmax_vf_f32m1(vy, -1.0f, vl);
        vy = __riscv_vfmin_vf_f32m1(vy, 1.0f, vl);

        __riscv_vse32_v_f32m1(dst + i, vy, vl);
        i += (int)vl;
    }
}
