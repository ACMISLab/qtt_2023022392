/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3583
 * Dataset record id: teacher::codenet_894f3a2a40b49269_simple_seed::grounded_direct_v1
 * sample_id: codenet_894f3a2a40b49269_simple_seed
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
void init_distance_grid(int h, int w, int d[h + 1][w + 1], int sx, int sy) {
    int i, j;
    for (i = 1; i <= h; i++) {
        for (j = 1; j <= w; j++) {
            d[i][j] = -1;
        }
    }
    d[sx][sy] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_grid(int h, int w, int d[h + 1][w + 1], int sx, int sy)
{
    for (int i = 1; i <= h; i++) {
        int32_t *row = (int32_t *)&d[i][1];
        int remaining = w;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(row + offset, vneg1, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }
    d[sx][sy] = 0;
}
