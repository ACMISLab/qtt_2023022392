/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3785
 * Dataset record id: teacher::codenet_917c6e20e45cd9c3_simple_seed::grounded_direct_v1
 * sample_id: codenet_917c6e20e45cd9c3_simple_seed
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
int get_dis_cell(int h, int w, int dis[h][w], int reached[h][w], int x, int y) {
    if (reached[x][y]) {
        return dis[x][y];
    } else {
        for (int i = 0; i < h; i++) {
            for (int j = 0; j < w; j++) {
                reached[i][j] = 0;
            }
        }
        reached[x][y] = 1;
        return dis[x][y];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_dis_cell(int h, int w, int dis[h][w], int reached[h][w], int x, int y)
{
    if (reached[x][y]) {
        return dis[x][y];
    }

    int *p = &reached[0][0];
    size_t n = (size_t)h * (size_t)w;
    for (size_t idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(p + idx), vz, vl);
        idx += vl;
    }

    reached[x][y] = 1;
    return dis[x][y];
}
