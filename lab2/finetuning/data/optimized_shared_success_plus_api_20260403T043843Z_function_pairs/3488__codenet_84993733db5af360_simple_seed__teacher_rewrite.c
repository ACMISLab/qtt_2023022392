/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3488
 * Dataset record id: teacher::codenet_84993733db5af360_simple_seed::grounded_direct_v1
 * sample_id: codenet_84993733db5af360_simple_seed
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
int bfs(int sx, int sy, int width, int height, int *dist) {
    int n = width * height;
    for (int i = 0; i < n; i++) {
        dist[i] = 1000000000;
    }
    if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
        dist[sy * width + sx] = 0;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int sx, int sy, int width, int height, int *dist)
{
    int n = width * height;
    if (n > 0) {
        int32_t *dist32 = (int32_t *)dist;
        size_t nn = (size_t)n;
        size_t vlmax = __riscv_vsetvlmax_e32m8();
        vint32m8_t vfill_max = __riscv_vmv_v_x_i32m8(1000000000, vlmax);

        size_t i = 0;
        for (; i + vlmax <= nn; i += vlmax) {
            __riscv_vse32_v_i32m8(dist32 + i, vfill_max, vlmax);
        }
        if (i < nn) {
            size_t vl = __riscv_vsetvl_e32m8(nn - i);
            vint32m8_t vfill = __riscv_vmv_v_x_i32m8(1000000000, vl);
            __riscv_vse32_v_i32m8(dist32 + i, vfill, vl);
        }
    }

    if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
        dist[sy * width + sx] = 0;
    }
    return 0;
}
