/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2011
 * Dataset record id: teacher::codenet_4908602b95e90dab_simple_seed::grounded_direct_v1
 * sample_id: codenet_4908602b95e90dab_simple_seed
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
void init_matrix(int h, int w, int d[h][w]) {
    for (int i = 0; i < h; i++) {
        for (int j = 0; j < w; j++) {
            d[i][j] = 1000000009;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_matrix(int h, int w, int d[h][w])
{
    const int32_t value = 1000000009;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
    vint32m1_t vfill = __riscv_vmv_v_x_i32m1(value, vlmax);

    for (int i = 0; i < h; i++) {
        int32_t *row = (int32_t *)d[i];
        int j = 0;
        for (; j + (int)vlmax <= w; j += (int)vlmax) {
            __riscv_vse32_v_i32m1(row + j, vfill, vlmax);
        }
        if (j < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
            __riscv_vse32_v_i32m1(row + j, vfill, vl);
        }
    }
}
