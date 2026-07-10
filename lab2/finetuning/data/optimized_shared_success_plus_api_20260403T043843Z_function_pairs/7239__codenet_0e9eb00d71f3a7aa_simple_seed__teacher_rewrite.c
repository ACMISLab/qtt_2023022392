/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7239
 * Dataset record id: teacher::codenet_0e9eb00d71f3a7aa_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e9eb00d71f3a7aa_simple_seed
 * split: test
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
void init_grid_distance(int *d, int H, int W, int sx, int sy, int INF) {
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            d[i * W + j] = INF;
        }
    }
    d[sy * W + sx] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_grid_distance(int *d, int H, int W, int sx, int sy, int INF)
{
    if (H > 0 && W > 0) {
        int32_t *row = (int32_t *)d;
        for (int i = 0; i < H; ++i) {
            size_t remaining = (size_t)W;
            int32_t *p = row;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
                __riscv_vse32_v_i32m1(p, v, vl);
                p += vl;
                remaining -= vl;
            }
            row += W;
        }
    }
    d[sy * W + sx] = 0;
}
