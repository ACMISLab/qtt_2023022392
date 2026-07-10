/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5024
 * Dataset record id: teacher::codenet_c4c3a5af16bd0d5a_simple_seed::grounded_direct_v1
 * sample_id: codenet_c4c3a5af16bd0d5a_simple_seed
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
void fill_infty(int h, int w, int infty, int *d, int cols) {
    for (int i = 1; i <= h; i++) {
        for (int j = 1; j <= w; j++) {
            d[i * cols + j] = infty;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_infty(int h, int w, int infty, int *d, int cols)
{
    for (int i = 1; i <= h; i++) {
        int *row = d + i * cols + 1;
        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(w - j));
            vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)infty, vl);
            __riscv_vse32_v_i32m8((int32_t *)(row + j), v, vl);
            j += (int)vl;
        }
    }
}
