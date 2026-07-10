/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4585
 * Dataset record id: teacher::codenet_b168e95cd6ab3021_simple_seed::grounded_direct_v1
 * sample_id: codenet_b168e95cd6ab3021_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void init_step(int h, int w, int inf, int *step) {
    for (int i = 0; i < h; ++i) {
        int base = i * w;
        for (int j = 0; j < w; ++j) {
            step[base + j] = inf;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_step(int h, int w, int inf, int *step)
{
    for (int i = 0; i < h; ++i) {
        int *dst = step + i * w;
        for (int j = 0; j < w; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(inf, vl);
            __riscv_vse32_v_i32m1(dst + j, vfill, vl);
            j += (int)vl;
        }
    }
}
