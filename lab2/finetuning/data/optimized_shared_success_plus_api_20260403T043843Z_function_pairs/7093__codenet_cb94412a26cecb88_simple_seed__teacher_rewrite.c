/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7093
 * Dataset record id: teacher::codenet_cb94412a26cecb88_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb94412a26cecb88_simple_seed
 * split: val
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
void fill_matrix_with_inf(int h, int w, int d[h][w], int INF) {
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < w; ++j)
            d[i][j] = INF;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_matrix_with_inf(int h, int w, int d[h][w], int INF)
{
    if (h <= 0 || w <= 0) return;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vfill = __riscv_vmv_v_x_i32m1((int32_t)INF, vlmax);

    for (int i = 0; i < h; ++i) {
        int32_t *row = (int32_t *)&d[i][0];
        int j = 0;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - j));
            __riscv_vse32_v_i32m1(row + j, vfill, vl);
            j += (int)vl;
        }
    }
}
