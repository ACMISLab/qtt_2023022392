/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0759
 * Dataset record id: teacher::codenet_0e499665d8594ea8_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e499665d8594ea8_simple_seed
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
void print2(const float *restrict array, int height, int width, float *restrict out) {
    int n = height * width;
    for (int i = 0; i < n; ++i) {
        out[i] = array[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void print2(const float *restrict array, int height, int width, float *restrict out)
{
    int n = height * width;
    if (n <= 0) return;

    const float *restrict src = array;
    float *restrict dst = out;

    size_t remaining = (size_t)n;
    size_t offset = 0;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(src + offset, vl);
        __riscv_vse32_v_f32m8(dst + offset, v, vl);
        offset += vl;
        remaining -= vl;
    }
}
