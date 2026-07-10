/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3268
 * Dataset record id: teacher::codenet_7bc1e722cbdb88eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_7bc1e722cbdb88eb_simple_seed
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
void fill_matrix_with_constant(int h, int w, int d[h][w]) {
    int i, j;
    for (i = 0; i < h; ++i) {
        for (j = 0; j < w; ++j) {
            d[i][j] = 1000000;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_matrix_with_constant(int h, int w, int d[h][w])
{
    if (h <= 0 || w <= 0) {
        return;
    }

    size_t n = (size_t)h * (size_t)w;
    int32_t *p = (int32_t *)&d[0][0];

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t v = __riscv_vmv_v_x_i32m1(1000000, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        __riscv_vse32_v_i32m1(p + i, v, vl);
        i += vl;
    }
}
