/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1212
 * Dataset record id: teacher::codenet_2b18350b5b6f8f27_simple_seed::grounded_direct_v1
 * sample_id: codenet_2b18350b5b6f8f27_simple_seed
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
int init_distance_seed(int W, int H, int sx, int sy, int d[21][21]) {
    int count = 1;
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < H; ++j) {
            d[i][j] = 1000000;
        }
    }
    d[sx][sy] = 0;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_distance_seed(int W, int H, int sx, int sy, int d[21][21])
{
    int count = 1;
    for (int i = 0; i < W; ++i) {
        int32_t *row = (int32_t *)&d[i][0];
        int j = 0;
        while (j < H) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - j));
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)1000000, vl);
            __riscv_vse32_v_i32m1(row + j, v, vl);
            j += (int)vl;
        }
    }
    d[sx][sy] = 0;
    return count;
}
