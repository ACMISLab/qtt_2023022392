/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0667
 * Dataset record id: teacher::codenet_0645c68e89732648_simple_seed::grounded_direct_v1
 * sample_id: codenet_0645c68e89732648_simple_seed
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
void saxpy_inplace(float *y, const float *x, float a, int n) {
    int i = 0;
    while (i < n) {
        y[i] = a * x[i] + y[i];
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void saxpy_inplace(float *y, const float *x, float a, int n)
{
    if (n <= 0) {
        return;
    }

    size_t i = 0;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m4(nn - i);
        vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
        vfloat32m4_t vy = __riscv_vle32_v_f32m4(y + i, vl);
        vfloat32m4_t vout = __riscv_vfmacc_vf_f32m4(vy, a, vx, vl);
        __riscv_vse32_v_f32m4(y + i, vout, vl);
        i += vl;
    }
}
