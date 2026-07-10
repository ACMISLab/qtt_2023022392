/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3733
 * Dataset record id: teacher::codenet_8fc48dccbdb24464_simple_seed::grounded_direct_v1
 * sample_id: codenet_8fc48dccbdb24464_simple_seed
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
void codenet_simple_reset_dist_source(int *dist, int H, int W, int sx, int sy) {
    int total = H * W;
    for (int idx = 0; idx < total; ++idx) {
        *(dist + idx) = 1000000;
    }
    *(dist + sx * W + sy) = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_reset_dist_source(int *dist, int H, int W, int sx, int sy)
{
    int total = H * W;
    int32_t *dst = (int32_t *)(void *)dist;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(1000000, vl);
        __riscv_vse32_v_i32m1(dst + idx, v, vl);
        idx += (int)vl;
    }
    dist[sx * W + sy] = 0;
}
