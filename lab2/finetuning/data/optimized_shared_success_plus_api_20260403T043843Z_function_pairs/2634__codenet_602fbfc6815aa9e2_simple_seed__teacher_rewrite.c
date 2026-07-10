/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2634
 * Dataset record id: teacher::codenet_602fbfc6815aa9e2_simple_seed::grounded_direct_v1
 * sample_id: codenet_602fbfc6815aa9e2_simple_seed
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
void initialize_distance(int *d, int H, int W, int sx, int sy, int inf) {
    int i;
    int total = H * W;
    for (i = 0; i < total; ++i) {
        d[i] = inf;
    }
    if (sx >= 0 && sx < H && sy >= 0 && sy < W) {
        d[sx * W + sy] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void initialize_distance(int *d, int H, int W, int sx, int sy, int inf)
{
    int total = H * W;
    int remaining = total;
    int *ptr = d;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1((int32_t *)ptr, vinf, vl);
        ptr += (int)vl;
        remaining -= (int)vl;
    }

    if (sx >= 0 && sx < H && sy >= 0 && sy < W) {
        d[sx * W + sy] = 0;
    }
}
