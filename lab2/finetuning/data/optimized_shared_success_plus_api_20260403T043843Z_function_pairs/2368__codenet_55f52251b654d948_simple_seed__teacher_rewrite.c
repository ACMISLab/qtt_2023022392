/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2368
 * Dataset record id: teacher::codenet_55f52251b654d948_simple_seed::grounded_direct_v1
 * sample_id: codenet_55f52251b654d948_simple_seed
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
int init_bfs_distance(int *dist, int h, int w, int sx, int sy, int inf_value) {
    int total = h * w;
    for (int i = 0; i < total; ++i) {
        *(dist + i) = inf_value;
    }
    if ((unsigned)sx >= (unsigned)w || (unsigned)sy >= (unsigned)h) {
        return -1;
    }
    dist[sy * w + sx] = 0;
    return sy * w + sx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_bfs_distance(int *dist, int h, int w, int sx, int sy, int inf_value) {
    int total = h * w;
    if (total > 0) {
        size_t remaining = (size_t)total;
        size_t idx = 0;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(inf_value, vl);
            __riscv_vse32_v_i32m1(dist + idx, vfill, vl);
            idx += vl;
            remaining -= vl;
        }
    }

    if ((unsigned)sx >= (unsigned)w || (unsigned)sy >= (unsigned)h) {
        return -1;
    }
    dist[sy * w + sx] = 0;
    return sy * w + sx;
}
