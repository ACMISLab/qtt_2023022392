/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7146
 * Dataset record id: teacher::codenet_ede39ecb26f9e3b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_ede39ecb26f9e3b7_simple_seed
 * split: val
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
void init_distance_grid(int *d, int H, int W, int sx, int sy) {
    int n = H * W;
    for (int i = 0; i < n; ++i) {
        d[i] = -1;
    }
    if (sx >= 0 && sx < H && sy >= 0 && sy < W) {
        d[sx * W + sy] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_grid(int *d, int H, int W, int sx, int sy)
{
    int n = H * W;
    int i = 0;

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8(-1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), v, vl);
        i += (int)vl;
    }

    if (sx >= 0 && sx < H && sy >= 0 && sy < W) {
        d[sx * W + sy] = 0;
    }
}
