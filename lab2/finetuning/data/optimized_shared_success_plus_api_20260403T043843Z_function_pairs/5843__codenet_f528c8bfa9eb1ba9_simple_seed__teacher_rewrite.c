/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5843
 * Dataset record id: teacher::codenet_f528c8bfa9eb1ba9_simple_seed::grounded_direct_v1
 * sample_id: codenet_f528c8bfa9eb1ba9_simple_seed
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
void init_dist_and_dirs(int h, int w, int inf, int *dist, int *dx, int *dy) {
    for (int i = 0; i < h * w; ++i) {
        dist[i] = inf;
    }
    dx[0] = 1;
    dx[1] = 0;
    dx[2] = -1;
    dx[3] = 0;
    dy[0] = 0;
    dy[1] = 1;
    dy[2] = 0;
    dy[3] = -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dist_and_dirs(int h, int w, int inf, int *dist, int *dx, int *dy)
{
    int n = h * w;
    int i = 0;
    int32_t *dist32 = (int32_t *)dist;
    const int32_t inf32 = (int32_t)inf;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(inf32, vl);
        __riscv_vse32_v_i32m1(dist32 + i, v, vl);
        i += (int)vl;
    }

    dx[0] = 1;
    dx[1] = 0;
    dx[2] = -1;
    dx[3] = 0;
    dy[0] = 0;
    dy[1] = 1;
    dy[2] = 0;
    dy[3] = -1;
}
