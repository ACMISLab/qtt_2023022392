/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1808
 * Dataset record id: teacher::codenet_4104b7c37e47bd14_simple_seed::grounded_direct_v1
 * sample_id: codenet_4104b7c37e47bd14_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void update_tmp_counts(int *tmp, int C, int R, int mask) {
    for (int j = 0; j < C; j++) {
        if ((mask >> j) & 1) {
            for (int k = 0; k < R; k++) {
                tmp[j * R + k] += 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_tmp_counts(int *tmp, int C, int R, int mask)
{
    if (C <= 0 || R <= 0 || mask == 0) return;

    for (int j = 0; j < C; j++) {
        if ((mask >> j) & 1) {
            int32_t *base = (int32_t *)tmp + (size_t)j * (size_t)R;
            int k = 0;
            while (k < R) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(R - k));
                vint32m1_t v = __riscv_vle32_v_i32m1(base + k, vl);
                v = __riscv_vadd_vx_i32m1(v, 1, vl);
                __riscv_vse32_v_i32m1(base + k, v, vl);
                k += (int)vl;
            }
        }
    }
}
