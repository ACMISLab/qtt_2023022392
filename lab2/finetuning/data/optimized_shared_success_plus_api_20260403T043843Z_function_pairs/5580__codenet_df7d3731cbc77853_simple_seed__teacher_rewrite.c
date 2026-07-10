/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5580
 * Dataset record id: teacher::codenet_df7d3731cbc77853_simple_seed::grounded_direct_v1
 * sample_id: codenet_df7d3731cbc77853_simple_seed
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
void init_padded_buffers(int inputH, int inputW, float *d, float *a) {
    int h = inputH;
    int w = inputW;
    int total = (h + 2) * (w + 2);
    for (int i = 0; i < total; ++i) {
        d[i] = 0.0f;
        a[i] = 0.0f;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_padded_buffers(int inputH, int inputW, float *d, float *a)
{
    int h = inputH;
    int w = inputW;
    int total = (h + 2) * (w + 2);
    if (total <= 0) return;

    size_t n = (size_t)total;

    for (size_t idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(d + idx, z, vl);
        __riscv_vse32_v_f32m1(a + idx, z, vl);
        idx += vl;
    }
}
