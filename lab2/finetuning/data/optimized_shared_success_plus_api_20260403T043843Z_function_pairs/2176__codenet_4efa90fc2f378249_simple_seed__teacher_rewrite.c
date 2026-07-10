/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2176
 * Dataset record id: teacher::codenet_4efa90fc2f378249_simple_seed::grounded_direct_v1
 * sample_id: codenet_4efa90fc2f378249_simple_seed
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
void init_dis(int H, int W, int dis[H][W], int inf, int start_i, int start_j) {
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            dis[i][j] = inf;
        }
    }
    dis[start_i][start_j] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dis(int H, int W, int dis[H][W], int inf, int start_i, int start_j)
{
    for (int i = 0; i < H; ++i) {
        int *row = dis[i];
        int remaining = W;
        for (int j = 0; remaining > 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + j), v, vl);
            j += (int)vl;
            remaining -= (int)vl;
        }
    }
    dis[start_i][start_j] = 0;
}
