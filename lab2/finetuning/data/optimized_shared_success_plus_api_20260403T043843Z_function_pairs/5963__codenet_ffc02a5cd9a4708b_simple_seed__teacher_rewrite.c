/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5963
 * Dataset record id: teacher::codenet_ffc02a5cd9a4708b_simple_seed::grounded_direct_v1
 * sample_id: codenet_ffc02a5cd9a4708b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
void print2(const float *restrict array, float *restrict output, int height, int width) {
    int n = height * width;
    for (int i = 0; i < n; ++i) {
        output[i] = array[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void print2(const float *restrict array, float *restrict output, int height, int width)
{
    int n = height * width;
    if (n <= 0) {
        return;
    }

    size_t i = 0;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32m1(nn - i);
        vfloat32m1_t v = __riscv_vle32_v_f32m1(array + i, vl);
        __riscv_vse32_v_f32m1(output + i, v, vl);
        i += vl;
    }
}
