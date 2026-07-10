/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5676
 * Dataset record id: teacher::codenet_e6f93e5b56900156_simple_seed::grounded_direct_v1
 * sample_id: codenet_e6f93e5b56900156_simple_seed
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
void init_distance_map(int *d, int H, int W, int inf, int sx, int sy) {
    for (int i = 0; i < H; ++i) {
        int base = i * W;
        for (int j = 0; j < W; ++j) {
            d[base + j] = inf;
        }
    }
    if ((unsigned)sx < (unsigned)H && (unsigned)sy < (unsigned)W) {
        d[sx * W + sy] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_map(int *d, int H, int W, int inf, int sx, int sy)
{
    for (int i = 0; i < H; ++i) {
        int *row = d + (ptrdiff_t)i * (ptrdiff_t)W;
        int remaining = W;
        while (remaining > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            const vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1((int32_t *)row, vinf, vl);
            row += (int)vl;
            remaining -= (int)vl;
        }
    }

    if ((unsigned)sx < (unsigned)H && (unsigned)sy < (unsigned)W) {
        d[sx * W + sy] = 0;
    }
}
